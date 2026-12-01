"""FinSight web UI (Streamlit). Talks to the FastAPI service at FINSIGHT_API_URL."""

from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("FINSIGHT_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="FinSight · Ask SEC filings", page_icon="📊", layout="wide")


def api(method: str, path: str, timeout: float = 600, **kwargs):
    with httpx.Client(base_url=API_URL, timeout=timeout) as client:
        response = client.request(method, path, **kwargs)
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"{response.status_code}: {detail}")
    return response.json()


@st.cache_data(ttl=15, show_spinner=False)
def load_health() -> dict | None:
    try:
        return api("GET", "/health", timeout=10)
    except Exception:
        return None


@st.cache_data(ttl=15, show_spinner=False)
def load_documents() -> list[dict]:
    try:
        return api("GET", "/documents", timeout=10)
    except Exception:
        return []


def refresh() -> None:
    load_health.clear()
    load_documents.clear()


def md_escape(text: str) -> str:
    # Streamlit renders $...$ as LaTeX, which mangles financial figures.
    return text.replace("$", r"\$")


def render_answer(answer: str) -> str:
    return md_escape(answer)


def example_questions(documents: list[dict]) -> list[str]:
    latest: dict[str, dict] = {}
    for doc in documents:
        current = latest.get(doc["company_id"])
        if current is None or (doc.get("fiscal_year") or 0) > (current.get("fiscal_year") or 0):
            latest[doc["company_id"]] = doc
    docs = list(latest.values())
    if not docs:
        return []
    first = docs[0]
    year = f" in fiscal {first['fiscal_year']}" if first.get("fiscal_year") else ""
    questions = [
        f"What was {first['company']}'s total revenue{year}, and how did it change year over year?",
        f"What are the most significant risk factors {first['company']} discloses?",
    ]
    if len(docs) > 1:
        questions.append(
            f"Compare research and development spending of {docs[0]['company']} "
            f"and {docs[1]['company']}."
        )
    else:
        questions.append(f"How much cash did {first['company']} return to shareholders{year}?")
    return questions


# --------------------------------------------------------------------------- sidebar
health = load_health()
documents = load_documents()

with st.sidebar:
    st.title("📊 FinSight")
    if health is None:
        st.error(f"API not reachable at {API_URL}. Start it with `finsight serve`.")
        st.stop()
    st.caption(
        f"{health['documents']} filings · {health['chunks']:,} chunks  \n"
        f"Generator: `{health['generator']}`"
    )

    companies = {d["company_id"]: d["company"] for d in documents}
    years = sorted({d["fiscal_year"] for d in documents if d.get("fiscal_year")}, reverse=True)
    st.subheader("Filters")
    st.caption("Leave empty to let FinSight detect companies and years from your question.")
    selected_companies = st.multiselect(
        "Companies", options=list(companies), format_func=lambda c: companies[c]
    )
    selected_years = st.multiselect("Fiscal years", options=years)

    with st.expander("Retrieval settings"):
        mode = st.radio("Retrieval", ["hybrid", "dense", "bm25"], horizontal=True)
        rerank = st.toggle("Cross-encoder reranking", value=True)
        decompose = st.toggle("Split comparisons per company", value=True)
        top_k = st.slider("Sources given to the model", 2, 12, 6)

    with st.expander("➕ Add filings"):
        st.markdown("**From SEC EDGAR**")
        with st.form("edgar"):
            ticker = st.text_input("Ticker", placeholder="AAPL")
            col1, col2 = st.columns(2)
            form_type = col1.selectbox("Form", ["10-K", "10-Q"])
            count = col2.number_input("Latest N", 1, 5, 1)
            if st.form_submit_button("Fetch & index") and ticker:
                with st.spinner(f"Downloading and indexing {ticker.upper()}..."):
                    try:
                        results = api(
                            "POST",
                            "/ingest/edgar",
                            json={"ticker": ticker.strip(), "form": form_type, "count": count},
                        )
                        for r in results:
                            st.success(f"{r['doc_id']}: {r['chunks']} chunks in {r['seconds']}s")
                        refresh()
                    except Exception as exc:
                        st.error(str(exc))
        st.markdown("**Upload a PDF / HTML filing**")
        with st.form("upload"):
            upload = st.file_uploader("File", type=["pdf", "htm", "html", "txt"])
            company = st.text_input("Company name")
            col1, col2, col3 = st.columns(3)
            up_ticker = col1.text_input("Ticker")
            up_year = col2.number_input("Fiscal year", 1990, 2100, 2024)
            doc_type = col3.selectbox("Type", ["10-K", "10-Q", "8-K", "Earnings", "Other"])
            if st.form_submit_button("Index file") and upload and company:
                with st.spinner(f"Indexing {upload.name}..."):
                    try:
                        result = api(
                            "POST",
                            "/ingest/file",
                            files={"file": (upload.name, upload.getvalue())},
                            data={
                                "company": company,
                                "ticker": up_ticker,
                                "fiscal_year": str(up_year),
                                "doc_type": doc_type,
                            },
                        )
                        st.success(f"{result['doc_id']}: {result['chunks']} chunks")
                        refresh()
                    except Exception as exc:
                        st.error(str(exc))

    with st.expander(f"📚 Indexed filings ({len(documents)})"):
        if documents:
            frame = pd.DataFrame(documents)[
                ["company", "doc_type", "fiscal_year", "pages", "chunks"]
            ]
            st.dataframe(frame, hide_index=True, width="stretch")

# ------------------------------------------------------------------------------ main
st.title("Ask questions about SEC filings")
st.caption(
    "Hybrid retrieval (BM25 + dense) → cross-encoder reranking → answers with page-level citations."
)

if not documents:
    st.info(
        "No filings indexed yet. Use **➕ Add filings** in the sidebar (e.g. ticker `AAPL`), "
        "or run `finsight edgar AAPL MSFT NVDA` in a terminal."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

pending = None
examples = example_questions(documents)
if examples and not st.session_state.messages:
    st.markdown("**Try one of these:**")
    for column, question in zip(st.columns(len(examples)), examples, strict=True):
        if column.button(question, width="stretch"):
            pending = question


def show_result(result: dict) -> None:
    st.markdown(render_answer(result["answer"]))
    for warning in result.get("warnings", []):
        st.caption(f"⚠️ {warning}")
    if result.get("citations"):
        st.markdown("**Sources**")
        for citation in result["citations"]:
            with st.expander(f"[{citation['ref']}] {citation['label']}"):
                text = citation["text"]
                if " | " in text:
                    st.code(text, language=None, wrap_lines=True)
                else:
                    st.markdown(md_escape(text))
                if citation.get("source_url"):
                    st.markdown(f"[Open filing]({citation['source_url']})")
    with st.expander("🔎 How this answer was built"):
        plan = result["plan"]
        for sub in plan["sub_queries"]:
            filters = {k: v for k, v in sub["filter"].items() if v}
            st.markdown(f"- **{sub['label']}** — filters: `{filters or 'none'}`")
        for note in plan.get("notes", []):
            st.caption(f"ℹ️ {note}")
        rows = [
            {
                "#": i,
                "source": hit["chunk"]["company"]
                + f" {hit['chunk']['doc_type']} FY{hit['chunk'].get('fiscal_year') or '?'}"
                + f" p.{hit['chunk']['page_start']}",
                "section": hit["chunk"].get("section") or "",
                "type": hit["chunk"]["chunk_type"],
                "dense rank": hit.get("dense_rank"),
                "bm25 rank": hit.get("sparse_rank"),
                "rerank score": round(hit["rerank_score"], 3)
                if hit.get("rerank_score") is not None
                else None,
            }
            for i, hit in enumerate(result["contexts"], start=1)
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        timings = {
            k.removesuffix("_ms"): v for k, v in result["timings_ms"].items() if k != "total_ms"
        }
        st.caption(
            f"Total {result['timings_ms'].get('total_ms', 0):,.0f} ms · "
            + " · ".join(f"{k} {v:,.0f} ms" for k, v in timings.items())
            + f" · generator `{result['generator']}`"
        )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(md_escape(message["content"]))
        else:
            show_result(message["result"])

question = st.chat_input("e.g. How did Apple's gross margin change in fiscal 2026?") or pending
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(md_escape(question))
    with st.chat_message("assistant"):
        with st.spinner("Searching filings..."):
            try:
                result = api(
                    "POST",
                    "/query",
                    json={
                        "question": question,
                        "company_ids": selected_companies or None,
                        "fiscal_years": selected_years or None,
                        "retrieval_mode": mode,
                        "rerank": rerank,
                        "decompose": decompose,
                        "top_k": top_k,
                    },
                )
            except Exception as exc:
                st.error(str(exc))
                st.stop()
        show_result(result)
    st.session_state.messages.append({"role": "assistant", "result": result})
