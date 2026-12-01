"""FinanceBench (Islam et al., 2023) open-source split: 150 expert-written questions over
84 public filings, each annotated with its answer and evidence page(s).

https://github.com/patronus-ai/financebench
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx

from finsight.eval.datasets import EvalExample, load_jsonl, save_jsonl
from finsight.models import DocumentMeta

BASE_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QUESTIONS_URL = f"{BASE_URL}/data/financebench_open_source.jsonl"
DOCUMENTS_URL = f"{BASE_URL}/data/financebench_document_information.jsonl"
PDF_URL = BASE_URL + "/pdfs/{doc_name}.pdf"


def _fetch_jsonl(client: httpx.Client, url: str) -> list[dict]:
    response = client.get(url)
    response.raise_for_status()
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def _spread(items: list, limit: int | None) -> list:
    """Evenly spaced subset, so a small sample still covers many companies."""
    if not limit or limit >= len(items):
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def to_example(row: dict) -> EvalExample:
    evidence = row.get("evidence") or []
    return EvalExample(
        id=row["financebench_id"],
        question=row["question"],
        answer=row["answer"],
        doc_ids=sorted(
            {e.get("doc_name") or row["doc_name"] for e in evidence} or {row["doc_name"]}
        ),
        # FinanceBench page numbers are 0-based; FinSight cites 1-based PDF pages.
        evidence_pages=sorted({int(e["evidence_page_num"]) + 1 for e in evidence}),
        company=row.get("company"),
        question_type=row.get("question_type"),
        justification=row.get("justification"),
    )


def download(
    dest: Path,
    limit: int | None = None,
    doc_types: set[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[str]:
    """Download questions, document metadata and the PDFs they need. Returns the doc names."""
    (dest / "pdfs").mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        documents = {d["doc_name"]: d for d in _fetch_jsonl(client, DOCUMENTS_URL)}
        rows = _fetch_jsonl(client, QUESTIONS_URL)
        if doc_types:
            wanted = {t.lower() for t in doc_types}
            rows = [r for r in rows if documents[r["doc_name"]]["doc_type"].lower() in wanted]
        rows = _spread(rows, limit)
        save_jsonl([to_example(r) for r in rows], dest / "questions.jsonl")

        doc_names = sorted({r["doc_name"] for r in rows})
        with (dest / "documents.jsonl").open("w", encoding="utf-8") as handle:
            for name in doc_names:
                handle.write(json.dumps(documents[name]) + "\n")

        for name in doc_names:
            path = dest / "pdfs" / f"{name}.pdf"
            if path.exists() and path.stat().st_size > 0:
                continue
            if progress:
                progress(name)
            with client.stream("GET", PDF_URL.format(doc_name=name)) as response:
                response.raise_for_status()
                with path.open("wb") as handle:
                    for block in response.iter_bytes():
                        handle.write(block)
    return doc_names


def load_documents(dest: Path) -> dict[str, DocumentMeta]:
    metas = {}
    with (dest / "documents.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            metas[doc["doc_name"]] = DocumentMeta(
                doc_id=doc["doc_name"],
                company=doc["company"],
                doc_type=doc["doc_type"],
                fiscal_year=int(doc["doc_period"]) if doc.get("doc_period") else None,
                source_url=doc.get("doc_link"),
            )
    return metas


def load_examples(dest: Path) -> list[EvalExample]:
    return load_jsonl(dest / "questions.jsonl")
