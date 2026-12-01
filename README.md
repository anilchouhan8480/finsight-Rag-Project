# FinSight — cited answers from SEC filings

[![CI](https://github.com/<your-username>/finsight/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/finsight/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**FinSight answers questions about 10-K / 10-Q filings with page-level citations — and measures
how well it does it.** It is a production-style Retrieval-Augmented Generation (RAG) system built
around the problems that break naive "chat with your PDF" pipelines on financial documents:
borderless numeric tables, dozens of near-identical filings in one index, and answers that must be
exact numbers you can verify.

![FinSight UI](docs/screenshot.png)

## Results

**Benchmark:** all 150 questions of the [FinanceBench](https://github.com/patronus-ai/financebench)
open-source set, with **all 84 filings in one shared index** (35,293 chunks). This is the
realistic, hard setting: the FinanceBench authors report that GPT-4-Turbo used with a retrieval
system *"incorrectly answered or refused to answer 81% of questions"*. Retrieval is scored at
the page level: does the context passed to the LLM (6 chunks) contain an annotated evidence page
from the right filing?

| Configuration | Evidence Hit@6 | Evidence Recall@6 | MRR | Right filing | p50 latency* |
|---|---:|---:|---:|---:|---:|
| `dense` (bge-small) | 40.7% | 37.3% | 0.251 | 89.3% | 55 ms |
| `bm25` | 21.3% | 21.0% | 0.147 | 73.3% | 18 ms |
| `hybrid` (BM25 + dense, RRF) | 39.3% | 36.3% | 0.227 | 87.3% | 77 ms |
| `dense+filters` | 52.0% | 48.3% | 0.347 | 96.0% | 331 ms |
| `hybrid+filters` | 51.3% | 45.3% | 0.302 | 96.0% | 383 ms |
| `hybrid+filters+rerank` | 48.0% | 44.0% | 0.299 | 96.0% | 1,485 ms |
| `hybrid+filters+statements` | 58.7% | 53.7% | 0.315 | 96.0% | 438 ms |
| **`full`** (+ rerank + statements) | **60.0%** | **55.0%** | **0.320** | **96.7%** | 1,561 ms |

Evidence Hit@6 by FinanceBench question type:

| Configuration | Metrics / line items (n=50) | Domain-relevant (n=50) | Novel (n=50) |
|---|---:|---:|---:|
| `dense` | 44% | 28% | 50% |
| `dense+filters` | 68% | 36% | 52% |
| `hybrid+filters` | 62% | 40% | 52% |
| `hybrid+filters+statements` | 74% | 48% | 54% |
| **`full`** | **76%** | **54%** | 50% |

**What the ablation shows**

- **Evidence Hit@6 goes from 40.7% to 60.0%** (×1.5) over the dense-only baseline, and the
  right filing is in the context for 96.7% of questions.
- Naive RAG over a shared index mostly fails by retrieving *the right kind of passage from the
  wrong filing*: metadata routing alone lifts Hit@6 from 39% to 51% (right filing 87% → 96%).
- Statement routing is the biggest win on line-item questions (62% → 74%).
- BM25 does not pay for itself on FinanceBench's long, instruction-style questions
  (`dense+filters` ≈ `hybrid+filters`): it helps qualitative questions (+4 points) and short
  keyword queries (hand-verified demo set: 90% → 100%), but hurts line-item questions.
- The generic cross-encoder helps only together with statement routing, at ~4× the latency.

<sub>* Laptop CPU (Intel i7-13800H) with embedded Qdrant. Embedded mode evaluates payload filters in
Python (≈0.3 s at 35k chunks); the Qdrant server in `docker compose` uses payload indexes instead.
Full report: [`reports/financebench.md`](reports/financebench.md).</sub>

### End-to-end answers with a small local LLM

The same 150 questions answered by the `full` pipeline with **`qwen2.5:3b`** (Ollama, laptop
CPU). This is deliberately a small generator, chosen to show where the remaining errors come from:

| Generator | Numeric match* | Numeric sentences cited | Abstained | p50 latency |
|---|---:|---:|---:|---:|
| `qwen2.5:3b` (local, CPU) | 23.1% | 76.4% | 38.0% | 6.3 s |

The evidence page was retrieved for 71 of the 117 questions with a numeric answer. The 3B model
reported the right figure for 19 of those and declined to answer 21. The small generator, not
retrieval, is now the weakest link. Its misses include multi-step calculations such as ratios
and growth rates. On the hand-verified [demo set](reports/demo.md), the same model gets 10/10
figures right, with citations. To benchmark a stronger model (for example with a free Groq or
Gemini key), run `finsight eval --dataset financebench --configs full --generate --judge`.

<sub>* Automatic and lenient: does the answer contain the reference figure (unit-aware)? It is not
comparable to the human-graded correctness reported in the FinanceBench paper.</sub>

## What's inside

| Stage | What FinSight does | Why it matters |
|---|---|---|
| **Parsing** | Layout-aware PDF parser rebuilds borderless tables from word coordinates (`Net sales \| $383,285 \| $394,328`); EDGAR HTML/iXBRL parser splits printed pages and drops hidden XBRL | Plain text extraction emits one cell per line, destroying the rows the answer lives in |
| **Structure** | 10-K/10-Q section detection (`Item 7. MD&A`, `Item 8`), primary-statement tagging (income statement, balance sheet, cash flow), running header/footer removal | Enables filtering, routing and precise citations |
| **Chunking** | Paragraph-aligned chunks with overlap, atomic tables that keep their caption, contextual headers (*company · form · fiscal year · section*) | "Revenue increased 12%" is useless unless the chunk knows *whose* revenue |
| **Retrieval** | BM25 (implemented from scratch) + dense `bge-small` vectors in Qdrant, fused with Reciprocal Rank Fusion (implemented from scratch) | Exact terms (`PP&E`, `1,577`) and paraphrases (*capex* ↔ *purchases of property*) both matter |
| **Query planning** | Detects companies and fiscal years → metadata filters (with year relaxation); decomposes comparisons into per-company sub-queries with a balanced context | 84 filings in one index means the wrong company's numbers are one cosine away |
| **Statement routing** | Line-item questions get a reserved context slot for the statement that contains the metric | Rerankers trained on web passages underrate dense numeric tables |
| **Reranking + abstention** | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) rescoring; refuses to answer when the best evidence is weak | "I could not find this" beats a confident hallucination |
| **Generation** | Any OpenAI-compatible LLM (OpenAI, Groq, Gemini, Ollama, OpenRouter, vLLM) with `[n]` citations that are validated against the sources; LLM-free extractive mode for offline use | Every number is traceable to a page |
| **Evaluation** | FinanceBench loader, page-level retrieval metrics, unit-aware numeric matching, LLM-as-judge correctness/faithfulness, ablation runner, CI quality gate | Every design decision above is measured, not assumed |
| **Serving** | FastAPI (OpenAPI docs), Streamlit UI, Typer CLI, Docker Compose with Qdrant, JSONL query traces | Runs on a laptop CPU; deploys as three containers |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A["SEC EDGAR HTML / PDF"] --> B["Layout-aware parser<br/>tables rebuilt as rows"]
        B --> C["Section + statement tagging"]
        C --> D["Chunker<br/>atomic tables, contextual headers"]
        D --> E[("Qdrant<br/>bge-small vectors + metadata")]
        D --> F[("BM25 inverted index<br/>(rebuilt from Qdrant)")]
    end
    subgraph Query
        Q["Question"] --> P["Planner<br/>company/year filters,<br/>comparison split, statement intent"]
        P --> R1["Dense search"]
        P --> R2["BM25 search"]
        R1 --> RRF["Reciprocal Rank Fusion"]
        R2 --> RRF
        RRF --> X["Cross-encoder rerank"]
        X --> S["Context assembly<br/>per-company interleave + statement slots"]
        S --> G{"Evidence strong enough?"}
        G -- no --> N["Abstain"]
        G -- yes --> L["LLM answer with [n] citations"]
        L --> V["Citation validation"] --> U["API / UI / CLI"]
    end
    E -.-> R1
    F -.-> R2
```

## Quickstart

**Requirements:** Python 3.10+ (CPU is enough; ~150 MB of ONNX models are downloaded on first use).

```bash
git clone https://github.com/<your-username>/finsight.git && cd finsight
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"

# 1. Index the two latest 10-Ks of Apple, Microsoft and NVIDIA straight from SEC EDGAR
finsight edgar AAPL MSFT NVDA --count 2

# 2. Ask from the terminal
finsight ask "Compare Apple and Microsoft R&D spending in fiscal 2026"

# 3. Or run the API + web UI
finsight serve                       # http://127.0.0.1:8000/docs
streamlit run ui/app.py              # http://localhost:8501
```

### Use an LLM (recommended)

Out of the box FinSight runs **without any API key** in *extractive* mode (it returns the most
relevant cited sentences and table rows). For generated answers, point it at any
OpenAI-compatible provider — e.g. a free [Groq](https://console.groq.com) or
[Gemini](https://aistudio.google.com/apikey) key, or a local [Ollama](https://ollama.com) model:

```bash
# .env
LLM_PROVIDER=groq            # openai | groq | gemini | ollama | openrouter | custom
GROQ_API_KEY=...             # or LLM_API_KEY=...
# LLM_MODEL=llama-3.3-70b-versatile   (optional override)
```

### Docker

```bash
docker compose up --build    # Qdrant + API (:8000) + UI (:8501)
docker compose exec api finsight edgar AAPL MSFT NVDA --count 2
```

## Usage

**CLI**

| Command | What it does |
|---|---|
| `finsight edgar AAPL MSFT --count 2` | Download the latest filings from SEC EDGAR and index them |
| `finsight ingest report.pdf --company "Acme Inc." --ticker ACME --year 2024` | Index a local PDF/HTML filing |
| `finsight ask "..." [--company aapl] [--year 2026] [--mode bm25] [--no-rerank]` | Cited answer + sources table + timings |
| `finsight docs` / `finsight remove <doc_id>` | List / delete indexed filings |
| `finsight eval --dataset data/eval/demo_questions.jsonl` | Run the evaluation ladder and write a report |
| `finsight financebench download` / `ingest` | Fetch and index the FinanceBench benchmark |
| `finsight serve` / `finsight warmup` / `finsight config` | API server / pre-download models / show config |

**REST API** (`finsight serve`, interactive docs at `/docs`)

| Endpoint | Description |
|---|---|
| `POST /query` | `{"question": "...", "company_ids": [...], "fiscal_years": [...], "retrieval_mode": "hybrid", "rerank": true}` → answer, citations, sources, query plan, timings |
| `POST /retrieve` | Same request, retrieval only (useful for debugging and evaluation) |
| `POST /ingest/edgar` | `{"ticker": "AAPL", "count": 1, "form": "10-K"}` |
| `POST /ingest/file` | Multipart upload of a PDF/HTML filing with company metadata |
| `GET /documents`, `DELETE /documents/{doc_id}`, `GET /health` | Catalog and health |

## Evaluation

FinSight ships with an evaluation harness so that every component can be justified with numbers.

- **Datasets:** [FinanceBench](https://github.com/patronus-ai/financebench) (150 expert-written
  questions over 84 public filings, with annotated evidence pages) and
  [`data/eval/demo_questions.jsonl`](data/eval/demo_questions.jsonl) (10 hand-verified questions
  over the demo corpus).
- **Retrieval metrics:** a retrieved chunk is relevant if it comes from the gold filing *and* spans
  an annotated evidence page. Reported: Evidence Hit@k, Recall@k, MRR, right-filing rate.
- **Answer metrics:** unit- and format-aware numeric match (`$1,577 million` = `$1.58 billion` =
  `1577.00`), token F1, citation coverage of numeric sentences, abstention rate, and optional
  LLM-as-judge correctness and faithfulness.
- **Ablation ladder:** `dense → bm25 → hybrid → +filters → +rerank / +statements → full`.
- **CI quality gate:** [`tests/test_eval_gate.py`](tests/test_eval_gate.py) runs the full pipeline
  on synthetic filings and fails the build if evidence retrieval regresses.

Reproduce the benchmark (in a separate collection so it doesn't mix with your demo filings):

```bash
export COLLECTION=financebench QDRANT_PATH=data/qdrant-financebench   # PowerShell: $env:COLLECTION=...
finsight financebench download          # 150 questions, 84 PDFs (~160 MB)
finsight financebench ingest            # ~30-45 min on a laptop CPU
finsight eval --dataset financebench    # retrieval ablation -> reports/latest.md
finsight eval --dataset financebench --configs full --generate --judge   # needs an LLM
```

## Design decisions and lessons learned

1. **Parse tables as rows, not as text.** FinanceBench's own evidence text for 3M's cash-flow
   statement comes out one cell per line (`Net income…\n$\n5,363\n$\n4,869`). FinSight rebuilds
   each visual line from word coordinates and turns wide gaps into cell separators, so the same
   page becomes `Net income including noncontrolling interest | $5,363 | $4,869 | $5,058`.
   A 160-page 10-K parses in about one second on a laptop CPU with no layout model; heavier
   ML parsers (Docling, Unstructured) are a fair alternative when GPUs are available.
2. **Fix the PDF before tuning the retriever.** Some EDGAR-to-PDF renderers place a word's last
   letter separately (`Incom e`, `Shee t`, `Flow s`), which silently broke BM25 matches and
   statement detection. Measuring glyph gaps (1.2–1.6 pt vs. ~2.0 pt for real spaces) gave a
   safe rule: merge a lone trailing letter only when the gap is narrower than a normal space.
3. **Section detection is a sequence problem.** A greedy "latest heading wins" tracker latched
   onto a stray `ITEM 8 … (continued)` line on 3M's table of contents and labelled ~84% of the
   filing as Item 8. Keeping the *longest increasing subsequence* of candidate headings (in
   10-K item order) recovers the real structure and ignores cross-references.
4. **Make every chunk self-describing.** Chunks are indexed with a contextual header —
   *company · form · fiscal year · section* — and tables keep their caption. In a shared index
   of 84 filings, "Revenue increased 12%" is otherwise indistinguishable across companies.
5. **Route with metadata before ranking.** Most shared-index failures were the right kind of
   passage from the wrong company or year. Detecting companies and fiscal years in the question
   and filtering first was the largest single gain (+12 points Hit@6). If a fiscal year is not
   indexed, the filter relaxes to the next filings, since a 10-K also reports prior years.
6. **Use domain structure where generic models are blind.** Error analysis showed line-item
   questions missing the primary statement tables. Tagging statements at ingestion and
   reserving a context slot for the one a question needs fixed 12 questions and broke 1.
7. **A generic reranker is not a free win.** The MS MARCO cross-encoder fixed 11 questions but
   broke 16 on its own — it prefers prose to numeric tables — while adding ~1.2 s per query on
   CPU. It pays off only combined with statement routing (60.0% vs. 58.7% Hit@6), so it is a
   latency/quality switch (`RERANKER_PROVIDER=none`), not a default truth.
8. **One source of truth.** The BM25 index (implemented from scratch, with a tokenizer that
   keeps `r&d`, `pp&e` and `1,577.5` intact and splits `FY23` into `fy 2023`) is rebuilt from
   Qdrant payloads at startup and updated on ingestion, so there is no second index to keep in
   sync. Reciprocal Rank Fusion combines ranks, so BM25 and cosine scores never need calibrating.
9. **CPU-friendly inference.** Texts are embedded in length-sorted batches so short chunks are
   not padded to 512 tokens; on a laptop CPU, unsorted batches of 32 were ~4× slower than
   batches of 8.
10. **Never show an unverifiable number, but don't over-abstain.** Citations to sources that
    don't exist are removed, and sentences a small model forgot to cite are linked to the source
    containing the same figures. A fixed reranker threshold skipped 18 FinanceBench questions,
    10 of which already had the evidence in context. So for questions routed to specific filings,
    the LLM (instructed to say "I could not find this") makes the call, and the threshold only
    guards off-topic questions.

## Configuration

All settings are environment variables (or a `.env` file in the working directory).

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `none` | `none` (extractive), `openai`, `groq`, `gemini`, `ollama`, `openrouter`, `custom` |
| `LLM_MODEL` / `LLM_API_KEY` / `LLM_BASE_URL` | provider preset | Override model, key (or `OPENAI_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) and endpoint |
| `QDRANT_URL` / `QDRANT_API_KEY` | – | Use a Qdrant server; when unset, Qdrant runs embedded under `DATA_DIR/qdrant` |
| `QDRANT_PATH` / `COLLECTION` | `DATA_DIR/qdrant` / `finsight` | Embedded storage path (`:memory:` for ephemeral) and collection name |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `fastembed` / `BAAI/bge-small-en-v1.5` | Also `openai` (with `EMBEDDING_API_KEY`) or `hashing` (offline tests) |
| `RERANKER_PROVIDER` / `RERANKER_MODEL` | `fastembed` / `Xenova/ms-marco-MiniLM-L-6-v2` | Set `RERANKER_PROVIDER=none` to disable |
| `TOP_K` / `CANDIDATES_K` / `RERANK_CANDIDATES` | `6` / `40` / `30` | Sources given to the LLM / candidates per retriever / cross-encoder budget |
| `ABSTAIN_THRESHOLD` | `0.02` | Skip generation when the best reranker probability is lower (`0` disables). Applies to questions not routed to a specific filing, or when no LLM is configured |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` / `MAX_TABLE_WORDS` | `300` / `50` / `450` | Chunking, in words |
| `ONNX_THREADS` | all cores | ONNX Runtime threads for embedding and reranking |
| `SEC_USER_AGENT` | `FinSight research finsight@example.com` | The SEC asks for a contact in the User-Agent — set your own email |
| `DATA_DIR` / `TRACE_FILE` | `data` / – | Data root; append one JSON trace line per query |

## Project structure

```
src/finsight/
├── ingest/        pdf_parser.py · html_parser.py · sections.py · chunker.py · edgar.py
├── index/         bm25.py · embeddings.py · vector_store.py
├── retrieval/     fusion.py · hybrid.py · reranker.py · query_analysis.py
├── generation/    prompts.py · llm.py · citations.py
├── eval/          datasets.py · financebench.py · metrics.py · judge.py · runner.py
├── api/main.py    FastAPI service
├── statements.py  financial-statement tagging and routing
├── pipeline.py    orchestration: plan → retrieve → rerank → assemble → generate → cite
├── config.py      typed settings
└── cli.py         Typer CLI
ui/app.py          Streamlit UI
tests/             unit, API, end-to-end and evaluation-gate tests (fully offline)
```

## Testing

```bash
pytest          # offline: synthetic 10-K PDFs, hashing embedder, in-memory Qdrant
ruff check . && ruff format --check .
```

## Limitations and roadmap

- Answers are only as good as the LLM; small local models struggle with multi-step arithmetic.
  A natural next step is tool use (a calculator / pandas over extracted tables) for derived metrics.
- Scanned (image-only) PDFs are not supported (no OCR).
- Ideas: LLM query rewriting / HyDE, a finance-tuned reranker, streaming responses,
  OpenTelemetry/Langfuse tracing, per-user collections and auth.

## Acknowledgements

- [FinanceBench](https://arxiv.org/abs/2311.11944) (Islam et al., 2023) by Patronus AI.
- Filings from [SEC EDGAR](https://www.sec.gov/edgar) — please respect the SEC's
  [fair access policy](https://www.sec.gov/os/webmaster-faq#developers).
- [Qdrant](https://qdrant.tech), [FastEmbed](https://github.com/qdrant/fastembed),
  [PyMuPDF](https://pymupdf.readthedocs.io) (AGPL-3.0), FastAPI and Streamlit.

## License

[MIT](LICENSE)
