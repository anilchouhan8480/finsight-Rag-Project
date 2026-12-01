"""End-to-end RAG pipeline: ingest -> plan -> retrieve -> rerank -> generate -> cite -> trace."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from finsight.config import Settings, get_settings
from finsight.generation import (
    NOT_FOUND,
    ExtractiveGenerator,
    Generator,
    build_generator,
    parse_citations,
)
from finsight.generation.citations import attribute_citations
from finsight.index import Embedder, VectorStore, build_embedder
from finsight.ingest import Chunker, ParsedDocument, parse_file
from finsight.models import (
    AnswerResult,
    Citation,
    DocumentInfo,
    DocumentMeta,
    IngestResult,
    QueryPlan,
    ScoredChunk,
    SearchFilter,
)
from finsight.retrieval import (
    HybridRetriever,
    QueryAnalyzer,
    Reranker,
    RetrievalMode,
    build_reranker,
)

ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class PipelineOptions:
    retrieval_mode: RetrievalMode = "hybrid"
    rerank: bool = True
    decompose: bool = True
    auto_filter: bool = True
    statement_routing: bool = True
    top_k: int | None = None
    candidates_k: int | None = None


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def interleave(ranked_lists: list[list[ScoredChunk]], budget: int) -> list[ScoredChunk]:
    """Round-robin merge so that every sub-query (e.g. each company) gets a share of the context."""
    picked: list[ScoredChunk] = []
    seen: set[str] = set()
    depth = 0
    while len(picked) < budget and any(depth < len(ranked) for ranked in ranked_lists):
        for ranked in ranked_lists:
            if depth < len(ranked) and len(picked) < budget:
                hit = ranked[depth]
                if hit.chunk.chunk_id not in seen:
                    seen.add(hit.chunk.chunk_id)
                    picked.append(hit)
        depth += 1
    return picked


def reserve_slots(
    contexts: list[ScoredChunk], pinned: list[ScoredChunk], budget: int
) -> list[ScoredChunk]:
    """Guarantee ``pinned`` chunks a place in the context by replacing the lowest-ranked ones."""
    present = {hit.chunk.chunk_id for hit in contexts}
    missing: list[ScoredChunk] = []
    for hit in pinned:
        if hit.chunk.chunk_id not in present:
            present.add(hit.chunk.chunk_id)
            missing.append(hit)
    if not missing:
        return contexts
    return contexts[: max(budget - len(missing), 0)] + missing


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker | None,
        generator: Generator,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.generator = generator
        self.chunker = Chunker(
            settings.chunk_size, settings.chunk_overlap, settings.max_table_words
        )
        self.store.ensure_collection(embedder.dim)
        self.retriever = HybridRetriever(store, embedder, rrf_k=settings.rrf_k)
        self.retriever.load_from_store()
        self._write_lock = threading.Lock()
        self._trace_lock = threading.Lock()
        self._documents: list[DocumentInfo] = []
        self.analyzer = QueryAnalyzer([])
        self._refresh_catalog()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAGPipeline:
        settings = settings or get_settings()
        return cls(
            settings=settings,
            store=VectorStore.from_settings(settings),
            embedder=build_embedder(settings),
            reranker=build_reranker(settings),
            generator=build_generator(settings),
        )

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------ catalog
    def _refresh_catalog(self) -> None:
        stats: dict[str, dict[str, Any]] = {}
        for chunk in self.retriever.chunks.values():
            entry = stats.get(chunk.doc_id)
            if entry is None:
                entry = stats[chunk.doc_id] = {
                    "doc_id": chunk.doc_id,
                    "company": chunk.company,
                    "company_id": chunk.company_id,
                    "ticker": chunk.ticker,
                    "doc_type": chunk.doc_type,
                    "fiscal_year": chunk.fiscal_year,
                    "source_url": chunk.source_url,
                    "chunks": 0,
                    "tables": 0,
                    "pages": 0,
                }
            entry["chunks"] += 1
            entry["tables"] += int(chunk.chunk_type == "table")
            entry["pages"] = max(entry["pages"], chunk.page_end)
        self._documents = sorted(
            (DocumentInfo(**entry) for entry in stats.values()),
            key=lambda d: (d.company.lower(), d.fiscal_year or 0, d.doc_id),
        )
        self.analyzer = QueryAnalyzer(self._documents)

    def documents(self) -> list[DocumentInfo]:
        return list(self._documents)

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self._documents),
            "chunks": len(self.retriever.chunks),
            "embedding_model": self.embedder.name,
            "reranker": self.reranker.name if self.reranker else None,
            "generator": self.generator.name,
        }

    # ---------------------------------------------------------------- ingestion
    def ingest(
        self, parsed: ParsedDocument, meta: DocumentMeta, progress: ProgressCallback | None = None
    ) -> IngestResult:
        start = time.perf_counter()
        chunks = self.chunker.chunk(parsed, meta)
        if not chunks:
            raise ValueError(f"No content could be extracted from {meta.doc_id}")
        texts = [chunk.embed_text for chunk in chunks]
        # Embed in length-sorted batches: chunks of similar length pad less, which matters a lot
        # for transformer encoders on CPU. Vectors are written back in the original order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.zeros((len(texts), self.embedder.dim), dtype=np.float32)
        batch_size = 32
        for offset in range(0, len(order), batch_size):
            batch = order[offset : offset + batch_size]
            vectors[batch] = self.embedder.embed_documents([texts[i] for i in batch])
            if progress:
                progress(min(offset + batch_size, len(texts)), len(texts))

        with self._write_lock:
            replaced = self.retriever.remove_document(meta.doc_id) > 0
            self.store.delete_document(meta.doc_id)
            self.store.upsert(chunks, vectors)
            self.retriever.add_chunks(chunks)
            self._refresh_catalog()
        return IngestResult(
            doc_id=meta.doc_id,
            company=meta.company,
            doc_type=meta.doc_type,
            fiscal_year=meta.fiscal_year,
            pages=parsed.num_pages,
            chunks=len(chunks),
            tables=sum(chunk.chunk_type == "table" for chunk in chunks),
            replaced=replaced,
            seconds=round(time.perf_counter() - start, 2),
        )

    def ingest_file(
        self, path: str | Path, meta: DocumentMeta, progress: ProgressCallback | None = None
    ) -> IngestResult:
        return self.ingest(parse_file(path), meta, progress)

    def delete_document(self, doc_id: str) -> bool:
        with self._write_lock:
            removed = self.retriever.remove_document(doc_id)
            self.store.delete_document(doc_id)
            self._refresh_catalog()
        return removed > 0

    # ---------------------------------------------------------------- retrieval
    def retrieve(
        self,
        question: str,
        options: PipelineOptions | None = None,
        flt: SearchFilter | None = None,
    ) -> tuple[QueryPlan, list[ScoredChunk], dict[str, float]]:
        opts = options or PipelineOptions()
        top_k = opts.top_k or self.settings.top_k
        candidates_k = opts.candidates_k or self.settings.candidates_k
        timings: dict[str, float] = {}

        start = time.perf_counter()
        plan = self.analyzer.plan(
            question, flt, decompose=opts.decompose, auto_filter=opts.auto_filter
        )
        timings["plan_ms"] = _elapsed_ms(start)

        start = time.perf_counter()
        ranked: list[list[ScoredChunk]] = []
        for index, sub in enumerate(plan.sub_queries):
            hits = self.retriever.search(sub.text, sub.filter, opts.retrieval_mode, candidates_k)
            if not hits and flt is None and not sub.filter.is_empty():
                plan.notes.append(f"No matches for '{sub.label}'; searched all filings instead.")
                hits = self.retriever.search(sub.text, None, opts.retrieval_mode, candidates_k)
            for hit in hits:
                hit.sub_query = index
            ranked.append(hits)
        timings["retrieve_ms"] = _elapsed_ms(start)

        if opts.rerank and self.reranker is not None:
            start = time.perf_counter()
            # A fixed cross-encoder budget is shared by the sub-queries, so decomposed
            # comparisons cost about the same latency as single questions.
            limit = max(10, self.settings.rerank_candidates // len(plan.sub_queries))
            ranked = [
                self.reranker.rerank(sub.text, hits[:limit])
                for sub, hits in zip(plan.sub_queries, ranked, strict=True)
            ]
            timings["rerank_ms"] = _elapsed_ms(start)

        n = len(plan.sub_queries)
        budget = top_k if n == 1 else min(max(top_k, 3 * n), 12)
        contexts = interleave(ranked, budget)
        if opts.statement_routing and plan.statements:
            start = time.perf_counter()
            contexts = reserve_slots(contexts, self._statement_hits(plan), budget)
            timings["statements_ms"] = _elapsed_ms(start)
        return plan, contexts, timings

    def _statement_hits(self, plan: QueryPlan) -> list[ScoredChunk]:
        """Best-matching primary-statement table per sub-query (only for a known company)."""
        per_query = 2 if len(plan.sub_queries) == 1 else 1
        hits: list[ScoredChunk] = []
        for index, sub in enumerate(plan.sub_queries):
            if not (sub.filter.company_ids or sub.filter.doc_ids):
                continue
            for statement in plan.statements[:per_query]:
                flt = sub.filter.model_copy(update={"statements": [statement]})
                for hit in self.retriever.sparse_search(sub.text, flt, 1):
                    hit.sub_query = index
                    hits.append(hit)
        return hits

    # --------------------------------------------------------------- answering
    def answer(
        self,
        question: str,
        options: PipelineOptions | None = None,
        flt: SearchFilter | None = None,
    ) -> AnswerResult:
        total_start = time.perf_counter()
        plan, contexts, timings = self.retrieve(question, options, flt)
        warnings: list[str] = []
        if isinstance(self.generator, ExtractiveGenerator):
            warnings.append(
                "No LLM configured (LLM_PROVIDER=none): showing extractive evidence "
                "instead of a generated answer."
            )

        def finish(
            answer: str, abstained: bool, citations: list[Citation], generator: str
        ) -> AnswerResult:
            timings["total_ms"] = _elapsed_ms(total_start)
            result = AnswerResult(
                question=question,
                answer=answer,
                abstained=abstained,
                citations=citations,
                contexts=contexts,
                plan=plan,
                generator=generator,
                warnings=warnings,
                timings_ms=timings,
            )
            self._trace(result)
            return result

        if not contexts:
            return finish(NOT_FOUND, True, [], "none")
        rerank_scores = [h.rerank_score for h in contexts if h.rerank_score is not None]
        threshold = self.settings.abstain_threshold
        # Early abstention guards against off-topic questions. When the question was routed to
        # specific filings and an LLM can judge the evidence (it is instructed to say "not
        # found"), the generator decides instead: cross-encoder scores are poorly calibrated
        # for long, instruction-style questions even when the evidence is present.
        routed = any(sub.filter.company_ids or sub.filter.doc_ids for sub in plan.sub_queries)
        can_judge = not isinstance(self.generator, ExtractiveGenerator)
        if (
            rerank_scores
            and threshold > 0
            and max(rerank_scores) < threshold
            and not (routed and can_judge)
        ):
            warnings.append(
                f"Best evidence score {max(rerank_scores):.3f} is below the abstention "
                f"threshold {threshold}; not calling the generator."
            )
            return finish(NOT_FOUND, True, [], "none")

        start = time.perf_counter()
        generator_name = self.generator.name
        try:
            raw = self.generator.generate(question, contexts)
        except Exception as exc:
            if isinstance(self.generator, ExtractiveGenerator):
                raise
            warnings.append(
                f"LLM call failed ({type(exc).__name__}: {exc}); showing extractive evidence."
            )
            raw = ExtractiveGenerator().generate(question, contexts)
            generator_name = "extractive (fallback)"
        timings["generate_ms"] = _elapsed_ms(start)

        answer, citations, invalid = parse_citations(raw, contexts)
        if invalid:
            warnings.append(f"Removed citations to non-existent sources: {invalid}")
        abstained = NOT_FOUND.lower().rstrip(".") in answer.lower()
        if not abstained and not isinstance(self.generator, ExtractiveGenerator):
            repaired, changed = attribute_citations(answer, contexts)
            if changed:
                answer, citations, _ = parse_citations(repaired, contexts)
                warnings.append(
                    "Some citations were normalized or attributed automatically by matching "
                    "figures and wording to the retrieved passages."
                )
        return finish(answer, abstained, citations, generator_name)

    def _trace(self, result: AnswerResult) -> None:
        path = self.settings.trace_file
        if not path:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": result.question,
            "generator": result.generator,
            "abstained": result.abstained,
            "timings_ms": result.timings_ms,
            "sub_queries": [sub.label for sub in result.plan.sub_queries],
            "notes": result.plan.notes,
            "sources": [
                {"chunk_id": h.chunk.chunk_id, "score": round(h.score, 4), "rerank": h.rerank_score}
                for h in result.contexts
            ],
            "citations": [c.ref for c in result.citations],
            "warnings": result.warnings,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._trace_lock, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
