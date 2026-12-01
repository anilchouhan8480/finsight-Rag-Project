"""Core data models shared by ingestion, retrieval, generation, the API and evaluation."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def slugify(value: str) -> str:
    value = value.lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", "-", value).strip("-")


def normalize_doc_type(value: str) -> str:
    """``10k`` / ``10-K`` / ``10 k`` -> ``10-K``; anything else is kept as given."""
    compact = value.strip().upper().replace(" ", "")
    match = re.fullmatch(r"(10|8|20|40|6)-?([KQF])(/A)?", compact)
    if match:
        return f"{match.group(1)}-{match.group(2)}{match.group(3) or ''}"
    return value.strip()


class DocumentMeta(BaseModel):
    """Metadata describing one filing; ``company_id`` and ``doc_id`` are derived when omitted."""

    company: str
    ticker: str | None = None
    company_id: str = ""
    doc_id: str = ""
    doc_type: str = "10-K"
    fiscal_year: int | None = None
    source_url: str | None = None
    filed_at: str | None = None

    @field_validator("doc_type")
    @classmethod
    def _normalize_doc_type(cls, value: str) -> str:
        return normalize_doc_type(value)

    @model_validator(mode="after")
    def _derive_ids(self) -> DocumentMeta:
        if self.ticker:
            self.ticker = self.ticker.strip().upper()
        if not self.company_id:
            self.company_id = slugify(self.ticker or self.company)
        if not self.doc_id:
            parts = [self.company_id, slugify(self.doc_type)]
            if self.fiscal_year:
                parts.append(str(self.fiscal_year))
            self.doc_id = "-".join(parts)
        return self


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    company: str
    company_id: str
    ticker: str | None = None
    doc_type: str
    fiscal_year: int | None = None
    source_url: str | None = None
    section: str | None = None
    section_title: str | None = None
    page_start: int
    page_end: int
    chunk_type: Literal["text", "table"] = "text"
    # Primary financial statement a table belongs to ("income_statement", "balance_sheet",
    # "cash_flow", ...), detected from its caption at ingestion time.
    statement: str | None = None
    text: str
    # Contextual header (company / filing / section) prepended for embedding and BM25 so that
    # chunks remain self-describing when many filings share one index.
    header: str = ""

    @property
    def embed_text(self) -> str:
        return f"{self.header}\n{self.text}" if self.header else self.text

    @property
    def page_label(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"

    @property
    def source_label(self) -> str:
        period = f" FY{self.fiscal_year}" if self.fiscal_year else ""
        section = f" · {self.section}" if self.section else ""
        return f"{self.company} {self.doc_type}{period} · {self.page_label}{section}"

    def covers_page(self, page: int) -> bool:
        return self.page_start <= page <= self.page_end


class SearchFilter(BaseModel):
    company_ids: list[str] | None = None
    fiscal_years: list[int] | None = None
    doc_types: list[str] | None = None
    doc_ids: list[str] | None = None
    statements: list[str] | None = None

    def is_empty(self) -> bool:
        return not (
            self.company_ids or self.fiscal_years or self.doc_types or self.doc_ids
            or self.statements
        )  # fmt: skip

    def matches(self, chunk: Chunk) -> bool:
        if self.company_ids and chunk.company_id not in self.company_ids:
            return False
        if self.fiscal_years and chunk.fiscal_year not in self.fiscal_years:
            return False
        if self.doc_types and chunk.doc_type not in self.doc_types:
            return False
        if self.statements and chunk.statement not in self.statements:
            return False
        return not (self.doc_ids and chunk.doc_id not in self.doc_ids)


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None
    sub_query: int = 0


class SubQuery(BaseModel):
    text: str
    filter: SearchFilter = Field(default_factory=SearchFilter)
    label: str = ""


class QueryPlan(BaseModel):
    question: str
    sub_queries: list[SubQuery]
    companies: list[str] = Field(default_factory=list)
    years: list[int] = Field(default_factory=list)
    # Primary financial statements the question's metric lives in (e.g. "cash_flow").
    statements: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    ref: int
    chunk_id: str
    doc_id: str
    company: str
    doc_type: str
    fiscal_year: int | None = None
    section: str | None = None
    page_start: int
    page_end: int
    source_url: str | None = None
    label: str
    text: str

    @classmethod
    def from_chunk(cls, ref: int, chunk: Chunk) -> Citation:
        return cls(
            ref=ref,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            company=chunk.company,
            doc_type=chunk.doc_type,
            fiscal_year=chunk.fiscal_year,
            section=chunk.section,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            source_url=chunk.source_url,
            label=chunk.source_label,
            text=chunk.text,
        )


class AnswerResult(BaseModel):
    question: str
    answer: str
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[ScoredChunk] = Field(default_factory=list)
    plan: QueryPlan
    generator: str
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class DocumentInfo(BaseModel):
    doc_id: str
    company: str
    company_id: str
    ticker: str | None = None
    doc_type: str
    fiscal_year: int | None = None
    source_url: str | None = None
    chunks: int
    tables: int
    pages: int


class IngestResult(BaseModel):
    doc_id: str
    company: str
    doc_type: str
    fiscal_year: int | None = None
    pages: int
    chunks: int
    tables: int
    replaced: bool = False
    seconds: float
