"""Hybrid retrieval: dense vectors (Qdrant) + BM25, fused with Reciprocal Rank Fusion.

Qdrant is the single source of truth. The BM25 index and an in-memory chunk map are rebuilt from
the stored payloads at startup and updated incrementally on ingestion, so there is no second
index to keep in sync on disk.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Literal

from finsight.index.bm25 import BM25Index
from finsight.index.embeddings import Embedder
from finsight.index.vector_store import VectorStore
from finsight.models import Chunk, ScoredChunk, SearchFilter
from finsight.retrieval.fusion import reciprocal_rank_fusion

RetrievalMode = Literal["dense", "bm25", "hybrid"]


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder, rrf_k: int = 60) -> None:
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self._lock = threading.RLock()
        self._chunks: dict[str, Chunk] = {}
        self._bm25 = BM25Index()

    @property
    def chunks(self) -> dict[str, Chunk]:
        return self._chunks

    def load_from_store(self) -> int:
        with self._lock:
            self._chunks = {chunk.chunk_id: chunk for chunk in self.store.iter_chunks()}
            self._rebuild_bm25()
            return len(self._chunks)

    def _rebuild_bm25(self) -> None:
        bm25 = BM25Index()
        for chunk_id in sorted(self._chunks):
            bm25.add(chunk_id, self._chunks[chunk_id].embed_text)
        self._bm25 = bm25

    def add_chunks(self, chunks: Iterable[Chunk]) -> None:
        with self._lock:
            for chunk in chunks:
                if chunk.chunk_id in self._chunks:
                    raise ValueError(
                        f"Duplicate chunk id {chunk.chunk_id}; remove the document first"
                    )
                self._chunks[chunk.chunk_id] = chunk
                self._bm25.add(chunk.chunk_id, chunk.embed_text)

    def remove_document(self, doc_id: str) -> int:
        with self._lock:
            stale = [cid for cid, chunk in self._chunks.items() if chunk.doc_id == doc_id]
            for chunk_id in stale:
                del self._chunks[chunk_id]
            if stale:
                self._rebuild_bm25()
            return len(stale)

    def dense_search(self, query: str, flt: SearchFilter | None, k: int) -> list[ScoredChunk]:
        vector = self.embedder.embed_query(query)
        results = []
        for rank, (chunk_id, score) in enumerate(self.store.search(vector, flt, k), start=1):
            chunk = self._chunks.get(chunk_id)
            if chunk is not None:
                results.append(ScoredChunk(chunk=chunk, score=score, dense_rank=rank))
        return results

    def sparse_search(self, query: str, flt: SearchFilter | None, k: int) -> list[ScoredChunk]:
        with self._lock:
            bm25, chunks = self._bm25, self._chunks
            allowed = None
            if flt is not None and not flt.is_empty():
                allowed = {i for i, cid in enumerate(bm25.ids) if flt.matches(chunks[cid])}
                if not allowed:
                    return []
            hits = bm25.search(query, k=k, allowed=allowed)
        return [
            ScoredChunk(chunk=chunks[cid], score=score, sparse_rank=rank)
            for rank, (cid, score) in enumerate(hits, start=1)
        ]

    def search(
        self,
        query: str,
        flt: SearchFilter | None = None,
        mode: RetrievalMode = "hybrid",
        k: int = 40,
    ) -> list[ScoredChunk]:
        if mode == "dense":
            return self.dense_search(query, flt, k)
        if mode == "bm25":
            return self.sparse_search(query, flt, k)

        dense = self.dense_search(query, flt, k)
        sparse = self.sparse_search(query, flt, k)
        dense_rank = {hit.chunk.chunk_id: hit.dense_rank for hit in dense}
        sparse_rank = {hit.chunk.chunk_id: hit.sparse_rank for hit in sparse}
        by_id = {hit.chunk.chunk_id: hit.chunk for hit in [*dense, *sparse]}
        fused = reciprocal_rank_fusion(
            [[h.chunk.chunk_id for h in dense], [h.chunk.chunk_id for h in sparse]], k=self.rrf_k
        )
        return [
            ScoredChunk(
                chunk=by_id[chunk_id],
                score=score,
                dense_rank=dense_rank.get(chunk_id),
                sparse_rank=sparse_rank.get(chunk_id),
            )
            for chunk_id, score in fused[:k]
        ]
