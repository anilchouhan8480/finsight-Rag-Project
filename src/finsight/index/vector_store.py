"""Qdrant-backed vector store (embedded on disk, in memory, or a remote server)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from finsight.config import Settings
from finsight.models import Chunk, SearchFilter

_PAYLOAD_INDEXES = {
    "company_id": models.PayloadSchemaType.KEYWORD,
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
    "statement": models.PayloadSchemaType.KEYWORD,
}


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"finsight:{chunk_id}"))


def to_qdrant_filter(flt: SearchFilter | None) -> models.Filter | None:
    if flt is None or flt.is_empty():
        return None
    must: list[models.Condition] = []
    for key, values in (
        ("company_id", flt.company_ids),
        ("fiscal_year", flt.fiscal_years),
        ("doc_type", flt.doc_types),
        ("doc_id", flt.doc_ids),
        ("statement", flt.statements),
    ):
        if values:
            must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(values))))
    return models.Filter(must=must)


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, remote: bool = False) -> None:
        self.client = client
        self.collection = collection
        self.remote = remote

    @classmethod
    def from_settings(cls, settings: Settings) -> VectorStore:
        if settings.qdrant_url:
            client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
            return cls(client, settings.collection, remote=True)
        if settings.resolved_qdrant_path == ":memory:":
            client = QdrantClient(location=":memory:")
        else:
            path = Path(settings.resolved_qdrant_path)
            path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(path))
        return cls(client, settings.collection)

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, dim: int) -> None:
        if self.exists():
            params = self.client.get_collection(self.collection).config.params.vectors
            size = getattr(params, "size", None)
            if size is not None and size != dim:
                raise ValueError(
                    f"Collection '{self.collection}' stores {size}-d vectors but the embedder "
                    f"produces {dim}-d vectors. Use a different COLLECTION or re-ingest."
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        # Payload indexes speed up filtered search on a server; embedded mode ignores them.
        if self.remote:
            for field, schema in _PAYLOAD_INDEXES.items():
                self.client.create_payload_index(
                    self.collection, field_name=field, field_schema=schema
                )

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray, batch_size: int = 256) -> None:
        for start in range(0, len(chunks), batch_size):
            points = [
                models.PointStruct(
                    id=point_id(chunk.chunk_id),
                    vector=vector.tolist(),
                    payload=chunk.model_dump(),
                )
                for chunk, vector in zip(
                    chunks[start : start + batch_size],
                    vectors[start : start + batch_size],
                    strict=True,
                )
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    def search(
        self, vector: np.ndarray, flt: SearchFilter | None, limit: int
    ) -> list[tuple[str, float]]:
        response = self.client.query_points(
            self.collection,
            query=vector.tolist(),
            query_filter=to_qdrant_filter(flt),
            limit=limit,
            with_payload=["chunk_id"],
        )
        return [(point.payload["chunk_id"], point.score) for point in response.points]

    def iter_chunks(self, batch_size: int = 1000) -> Iterator[Chunk]:
        if not self.exists():
            return
        offset = None
        while True:
            records, offset = self.client.scroll(
                self.collection, limit=batch_size, offset=offset, with_payload=True
            )
            for record in records:
                yield Chunk.model_validate(record.payload)
            if offset is None:
                break

    def delete_document(self, doc_id: str) -> None:
        if not self.exists():
            return
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            ),
            wait=True,
        )

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count if self.exists() else 0

    def close(self) -> None:
        if not getattr(self, "_closed", False):
            self._closed = True
            self.client.close()
