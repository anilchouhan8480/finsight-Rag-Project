"""Embedding backends behind one small interface.

* ``FastEmbedEmbedder``: local ONNX models (default ``BAAI/bge-small-en-v1.5``), no GPU or torch.
* ``OpenAIEmbedder``: any OpenAI-compatible embeddings endpoint.
* ``HashingEmbedder``: deterministic feature hashing; lets tests and CI run the full pipeline
  without downloading a model.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from itertools import pairwise
from typing import Protocol

import numpy as np

from finsight.config import Settings
from finsight.index.bm25 import tokenize

# BGE English models retrieve better when short queries carry this instruction.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


class HashingEmbedder:
    def __init__(self, dim: int = 384) -> None:
        self.name = f"hashing-{dim}"
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        features = tokens + [f"{a} {b}" for a, b in pairwise(tokens)]
        vector = np.zeros(self._dim, dtype=np.float32)
        for feature in features:
            h = zlib.crc32(feature.encode("utf-8"))
            vector[h % self._dim] += 1.0 if (h >> 16) & 1 else -1.0
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return _normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vector(text))


class FastEmbedEmbedder:
    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
        batch_size: int = 8,
        threads: int | None = None,
    ) -> None:
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=threads)
        self._batch_size = batch_size
        lowered = model_name.lower()
        self._query_prefix = BGE_QUERY_INSTRUCTION if "bge" in lowered and "-en" in lowered else ""
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed_query("dimension probe").shape[-1])
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = list(self._model.embed(list(texts), batch_size=self._batch_size))
        if not vectors:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        vector = next(iter(self._model.embed([self._query_prefix + text])))
        return _normalize(np.asarray(vector, dtype=np.float32))


class OpenAIEmbedder:
    def __init__(
        self, model: str, api_key: str | None, base_url: str | None = None, batch_size: int = 128
    ) -> None:
        from openai import OpenAI

        self.name = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._batch_size = batch_size
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed_query("dimension probe").shape[-1])
        return self._dim

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            response = self._client.embeddings.create(model=self.name, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return _normalize(np.asarray(vectors, dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts) if texts else np.zeros((0, self.dim), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder()
    if settings.embedding_provider == "openai":
        model = settings.embedding_model
        if model.startswith("BAAI/"):
            model = "text-embedding-3-small"
        return OpenAIEmbedder(
            model=model,
            api_key=settings.embedding_api_key or settings.openai_api_key,
            base_url=settings.embedding_base_url,
        )
    cache_dir = settings.resolved_model_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    return FastEmbedEmbedder(
        settings.embedding_model,
        cache_dir=str(cache_dir),
        batch_size=settings.embedding_batch_size,
        threads=settings.onnx_threads,
    )
