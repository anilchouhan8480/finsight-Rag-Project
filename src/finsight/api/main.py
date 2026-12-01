"""FastAPI service exposing ingestion, retrieval and cited question answering."""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from finsight import __version__
from finsight.ingest import SUPPORTED_SUFFIXES
from finsight.ingest.edgar import EdgarClient
from finsight.models import (
    AnswerResult,
    DocumentInfo,
    DocumentMeta,
    IngestResult,
    QueryPlan,
    ScoredChunk,
    SearchFilter,
)
from finsight.pipeline import PipelineOptions, RAGPipeline

MAX_UPLOAD_BYTES = 60 * 1024 * 1024


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    company_ids: list[str] | None = None
    fiscal_years: list[int] | None = None
    doc_types: list[str] | None = None
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    rerank: bool = True
    decompose: bool = True
    auto_filter: bool = True
    statement_routing: bool = True
    top_k: int | None = Field(default=None, ge=1, le=20)

    def options(self) -> PipelineOptions:
        return PipelineOptions(
            retrieval_mode=self.retrieval_mode,
            rerank=self.rerank,
            decompose=self.decompose,
            auto_filter=self.auto_filter,
            statement_routing=self.statement_routing,
            top_k=self.top_k,
        )

    def search_filter(self) -> SearchFilter | None:
        flt = SearchFilter(
            company_ids=self.company_ids or None,
            fiscal_years=self.fiscal_years or None,
            doc_types=self.doc_types or None,
        )
        return None if flt.is_empty() else flt


class RetrieveResponse(BaseModel):
    plan: QueryPlan
    contexts: list[ScoredChunk]
    timings_ms: dict[str, float]


class EdgarIngestRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10, pattern=r"^[A-Za-z.\-]+$")
    count: int = Field(default=1, ge=1, le=5)
    form: Literal["10-K", "10-Q"] = "10-K"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return cleaned or "upload"


def create_app(pipeline_factory: Callable[[], RAGPipeline] | None = None) -> FastAPI:
    factory = pipeline_factory or RAGPipeline.from_settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = factory()
        try:
            yield
        finally:
            app.state.pipeline.close()

    app = FastAPI(
        title="FinSight API",
        version=__version__,
        description="Cited question answering over SEC filings (hybrid retrieval + reranking).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    def get_pipeline(request: Request) -> RAGPipeline:
        return request.app.state.pipeline

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "version": __version__, **get_pipeline(request).stats()}

    @app.get("/documents", response_model=list[DocumentInfo])
    def documents(request: Request) -> list[DocumentInfo]:
        return get_pipeline(request).documents()

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str, request: Request) -> dict:
        if not get_pipeline(request).delete_document(doc_id):
            raise HTTPException(status_code=404, detail=f"Unknown document '{doc_id}'")
        return {"deleted": doc_id}

    @app.post("/query", response_model=AnswerResult)
    def query(body: QueryRequest, request: Request) -> AnswerResult:
        pipeline = get_pipeline(request)
        if not pipeline.documents():
            raise HTTPException(
                status_code=409, detail="No documents indexed yet. Ingest a filing first."
            )
        return pipeline.answer(body.question, body.options(), body.search_filter())

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(body: QueryRequest, request: Request) -> RetrieveResponse:
        plan, contexts, timings = get_pipeline(request).retrieve(
            body.question, body.options(), body.search_filter()
        )
        return RetrieveResponse(plan=plan, contexts=contexts, timings_ms=timings)

    @app.post("/ingest/file", response_model=IngestResult)
    def ingest_file(
        request: Request,
        file: UploadFile = File(...),
        company: str = Form(..., min_length=1),
        ticker: str | None = Form(None),
        fiscal_year: int | None = Form(None),
        doc_type: str = Form("10-K"),
    ) -> IngestResult:
        pipeline = get_pipeline(request)
        filename = _safe_filename(file.filename or "upload")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(status_code=415, detail=f"Unsupported file type '{suffix}'")
        upload_dir = pipeline.settings.data_dir / "raw" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        destination = upload_dir / filename
        written, too_large = 0, False
        with destination.open("wb") as handle:
            while block := file.file.read(1024 * 1024):
                written += len(block)
                if written > MAX_UPLOAD_BYTES:
                    too_large = True
                    break
                handle.write(block)
        if too_large:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail="File too large (max 60 MB)")
        meta = DocumentMeta(
            company=company, ticker=ticker or None, fiscal_year=fiscal_year, doc_type=doc_type
        )
        try:
            return pipeline.ingest_file(destination, meta)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/ingest/edgar", response_model=list[IngestResult])
    def ingest_edgar(body: EdgarIngestRequest, request: Request) -> list[IngestResult]:
        pipeline = get_pipeline(request)
        target = pipeline.settings.data_dir / "raw" / "edgar" / body.ticker.upper()
        results = []
        try:
            with EdgarClient(pipeline.settings.sec_user_agent) as client:
                for filing in client.latest_filings(body.ticker, body.form, body.count):
                    path = client.download(filing, target)
                    results.append(pipeline.ingest_file(path, filing.to_meta()))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"SEC EDGAR request failed: {exc}") from exc
        return results

    return app


app = create_app()
