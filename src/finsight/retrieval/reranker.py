"""Second-stage reranking with a cross-encoder.

Bi-encoders embed query and passage independently; a cross-encoder reads them together, which is
far more precise but too slow for the whole corpus, so it only rescores the fused candidates.
Scores are squashed with a sigmoid into [0, 1] so they can drive the abstention threshold.
"""

from __future__ import annotations

import math
from typing import Protocol

from finsight.config import Settings
from finsight.models import ScoredChunk


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]: ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 50.0), -50.0)))


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
        batch_size: int = 8,
        threads: int | None = None,
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir, threads=threads)
        self._batch_size = batch_size

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        if not hits:
            return []
        documents = [hit.chunk.embed_text for hit in hits]
        # Length-sorted batches minimize padding; scores are mapped back to the original order.
        order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
        sorted_scores = self._model.rerank(
            query, [documents[i] for i in order], batch_size=self._batch_size
        )
        scores = [0.0] * len(documents)
        for position, score in zip(order, sorted_scores, strict=True):
            scores[position] = float(score)
        rescored = [
            hit.model_copy(update={"rerank_score": _sigmoid(score)})
            for hit, score in zip(hits, scores, strict=True)
        ]
        return sorted(rescored, key=lambda hit: -(hit.rerank_score or 0.0))


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_provider == "none":
        return None
    cache_dir = settings.resolved_model_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    return CrossEncoderReranker(
        settings.reranker_model, cache_dir=str(cache_dir), threads=settings.onnx_threads
    )
