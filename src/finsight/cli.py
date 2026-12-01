"""FinSight command-line interface."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

app = typer.Typer(
    help="FinSight: cited question answering over SEC filings.",
    no_args_is_help=True,
    add_completion=False,
)
financebench_app = typer.Typer(help="FinanceBench benchmark utilities.", no_args_is_help=True)
app.add_typer(financebench_app, name="financebench")
console = Console()


def _pipeline():
    from finsight.pipeline import RAGPipeline

    with console.status("Loading models and index..."):
        return RAGPipeline.from_settings()


def _progress() -> Progress:
    return Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


def _ingest_with_progress(pipeline, path: Path, meta) -> None:
    with _progress() as progress:
        task = progress.add_task(f"Embedding {meta.doc_id}", total=None)

        def on_progress(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total)

        result = pipeline.ingest_file(path, meta, progress=on_progress)
    verb = "Re-indexed" if result.replaced else "Indexed"
    console.print(
        f"[green]✓[/] {verb} [bold]{result.doc_id}[/]: {result.pages} pages → "
        f"{result.chunks} chunks ({result.tables} tables) in {result.seconds}s"
    )


@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(exists=True, help="PDF / HTML / TXT files.")],
    company: Annotated[str, typer.Option(help="Company name, e.g. 'Apple Inc.'")],
    ticker: Annotated[str | None, typer.Option(help="Ticker symbol, e.g. AAPL.")] = None,
    year: Annotated[int | None, typer.Option(help="Fiscal year of the filing.")] = None,
    doc_type: Annotated[str, typer.Option(help="10-K, 10-Q, 8-K, Earnings, ...")] = "10-K",
    doc_id: Annotated[str | None, typer.Option(help="Custom document id.")] = None,
) -> None:
    """Index local filings with the metadata you provide."""
    from finsight.models import DocumentMeta

    if doc_id and len(paths) > 1:
        raise typer.BadParameter("--doc-id can only be used with a single file")
    pipeline = _pipeline()
    try:
        for path in paths:
            meta = DocumentMeta(
                company=company,
                ticker=ticker,
                fiscal_year=year,
                doc_type=doc_type,
                doc_id=doc_id or "",
            )
            if len(paths) > 1:
                meta = meta.model_copy(update={"doc_id": f"{meta.doc_id}-{path.stem.lower()}"})
            _ingest_with_progress(pipeline, path, meta)
    finally:
        pipeline.close()


@app.command()
def edgar(
    tickers: Annotated[list[str], typer.Argument(help="Ticker symbols, e.g. AAPL MSFT NVDA.")],
    count: Annotated[int, typer.Option(help="Latest N filings per ticker.")] = 1,
    form: Annotated[str, typer.Option(help="10-K or 10-Q.")] = "10-K",
    download_only: Annotated[bool, typer.Option(help="Download without indexing.")] = False,
) -> None:
    """Download filings from SEC EDGAR and index them."""
    from finsight.config import get_settings
    from finsight.ingest.edgar import EdgarClient

    settings = get_settings()
    pipeline = None if download_only else _pipeline()
    try:
        with EdgarClient(settings.sec_user_agent) as client:
            for ticker in tickers:
                for filing in client.latest_filings(ticker, form, count):
                    target = settings.data_dir / "raw" / "edgar" / ticker.upper()
                    path = client.download(filing, target)
                    console.print(
                        f"[cyan]↓[/] {filing.company} {filing.form} FY{filing.fiscal_year} "
                        f"(filed {filing.filing_date}) → {path}"
                    )
                    if pipeline is not None:
                        _ingest_with_progress(pipeline, path, filing.to_meta())
    finally:
        if pipeline is not None:
            pipeline.close()


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Your question.")],
    company: Annotated[
        list[str] | None, typer.Option(help="Restrict to company ids (see `finsight docs`).")
    ] = None,
    year: Annotated[list[int] | None, typer.Option(help="Restrict to fiscal years.")] = None,
    mode: Annotated[str, typer.Option(help="dense | bm25 | hybrid")] = "hybrid",
    rerank: Annotated[bool, typer.Option(help="Cross-encoder reranking.")] = True,
    top_k: Annotated[int | None, typer.Option(help="Sources passed to the generator.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the raw JSON result.")] = False,
) -> None:
    """Ask a question and get a cited answer."""
    from finsight.models import SearchFilter
    from finsight.pipeline import PipelineOptions

    pipeline = _pipeline()
    try:
        flt = SearchFilter(company_ids=company or None, fiscal_years=year or None)
        options = PipelineOptions(retrieval_mode=mode, rerank=rerank, top_k=top_k)
        with console.status("Retrieving and answering..."):
            result = pipeline.answer(question, options, None if flt.is_empty() else flt)
    finally:
        pipeline.close()

    if as_json:
        console.print_json(result.model_dump_json())
        return
    console.print(Panel(Markdown(result.answer), title="Answer", subtitle=result.generator))
    for warning in result.warnings:
        console.print(f"[yellow]! {warning}[/]")
    for note in result.plan.notes:
        console.print(f"[dim]• {note}[/]")
    table = Table(title="Sources", show_lines=False)
    table.add_column("#", justify="right")
    table.add_column("Source")
    table.add_column("Rerank", justify="right")
    table.add_column("Excerpt", overflow="fold")
    cited = {c.ref for c in result.citations}
    for i, hit in enumerate(result.contexts, start=1):
        marker = f"[bold green]{i}[/]" if i in cited else str(i)
        score = f"{hit.rerank_score:.2f}" if hit.rerank_score is not None else "–"
        excerpt = hit.chunk.text.replace("\n", " ")[:160]
        table.add_row(marker, hit.chunk.source_label, score, excerpt)
    console.print(table)
    plan = " | ".join(sub.label for sub in result.plan.sub_queries)
    timings = ", ".join(f"{k.removesuffix('_ms')} {v:.0f}ms" for k, v in result.timings_ms.items())
    console.print(f"[dim]Plan: {plan}\nTimings: {timings}[/]")


@app.command()
def docs() -> None:
    """List indexed documents."""
    pipeline = _pipeline()
    try:
        documents = pipeline.documents()
    finally:
        pipeline.close()
    if not documents:
        console.print("No documents indexed yet. Try: [bold]finsight edgar AAPL MSFT[/]")
        return
    table = Table(title=f"{len(documents)} indexed filings")
    for column in ("doc_id", "company", "company_id", "form", "FY", "pages", "chunks", "tables"):
        table.add_column(column)
    for d in documents:
        table.add_row(
            d.doc_id, d.company, d.company_id, d.doc_type, str(d.fiscal_year or "–"),
            str(d.pages), str(d.chunks), str(d.tables),
        )  # fmt: skip
    console.print(table)


@app.command()
def remove(doc_id: Annotated[str, typer.Argument(help="Document id to delete.")]) -> None:
    """Remove a document from the index."""
    pipeline = _pipeline()
    try:
        removed = pipeline.delete_document(doc_id)
    finally:
        pipeline.close()
    console.print(
        f"[green]Removed {doc_id}[/]" if removed else f"[red]Unknown document {doc_id}[/]"
    )


@app.command("eval")
def evaluate_command(
    dataset: Annotated[
        str, typer.Option(help="'financebench' or a path to a JSONL file of EvalExample rows.")
    ] = "financebench",
    configs: Annotated[
        str, typer.Option(help="Comma-separated ablation configs, or 'all'.")
    ] = "all",
    limit: Annotated[int | None, typer.Option(help="Evaluate the first N examples.")] = None,
    generate: Annotated[bool, typer.Option(help="Also generate answers (needs an LLM).")] = False,
    judge: Annotated[bool, typer.Option(help="LLM-as-judge correctness and faithfulness.")] = False,
    out: Annotated[Path, typer.Option(help="Report directory.")] = Path("reports"),
) -> None:
    """Run the evaluation ladder and write a markdown/JSON report."""
    from finsight.config import get_settings
    from finsight.eval import financebench
    from finsight.eval.datasets import load_jsonl
    from finsight.eval.runner import ABLATIONS, evaluate, markdown_table, write_report
    from finsight.generation.llm import build_llm_client

    settings = get_settings()
    if dataset == "financebench":
        examples = financebench.load_examples(settings.data_dir / "financebench")
    else:
        examples = load_jsonl(dataset)
    pipeline = _pipeline()
    try:
        indexed = {d.doc_id for d in pipeline.documents()}
        usable = [e for e in examples if not e.doc_ids or set(e.doc_ids) <= indexed]
        skipped = len(examples) - len(usable)
        usable = usable[:limit] if limit else usable
        if not usable:
            console.print("[red]No evaluable examples: ingest the dataset's documents first.[/]")
            raise typer.Exit(1)
        if skipped:
            console.print(
                f"[yellow]Skipping {skipped} examples whose documents are not indexed.[/]"
            )
        judge_client = build_llm_client(settings) if judge else None
        if judge and judge_client is None:
            raise typer.BadParameter("--judge needs LLM_PROVIDER to be configured")
        config_list = (
            list(ABLATIONS)
            if configs.strip() == "all"
            else [c.strip() for c in configs.split(",") if c.strip()]
        )
        with _progress() as progress:
            task = progress.add_task("Evaluating", total=len(usable) * len(config_list))
            runs = evaluate(
                pipeline,
                usable,
                config_list,
                generate=generate or judge,
                judge=judge_client,
                on_step=lambda name: progress.update(task, advance=1, description=name),
            )
        meta = {
            "dataset": dataset,
            "examples": len(usable),
            "documents indexed": len(indexed),
            "embedding": settings.embedding_model,
            "reranker": settings.reranker_model,
            "generator": pipeline.generator.name if (generate or judge) else "retrieval only",
            "top_k": settings.top_k,
        }
        run_dir = write_report(runs, out, meta)
    finally:
        pipeline.close()
    console.print(Markdown(markdown_table(runs)))
    console.print(f"[green]Report written to {run_dir}[/]")


@financebench_app.command("download")
def financebench_download(
    limit: Annotated[int | None, typer.Option(help="Evenly spaced subset of N questions.")] = None,
    doc_types: Annotated[
        str | None, typer.Option(help="Comma-separated doc types, e.g. '10k,10q'.")
    ] = None,
) -> None:
    """Download FinanceBench questions and the PDFs they reference."""
    from finsight.config import get_settings
    from finsight.eval import financebench

    dest = get_settings().data_dir / "financebench"
    types = {t.strip() for t in doc_types.split(",")} if doc_types else None
    with console.status("Downloading FinanceBench...") as status:
        names = financebench.download(
            dest,
            limit=limit,
            doc_types=types,
            progress=lambda n: status.update(f"Downloading {n}.pdf"),
        )
    questions = len(financebench.load_examples(dest))
    console.print(f"[green]✓[/] {questions} questions and {len(names)} filings in {dest}")


@financebench_app.command("ingest")
def financebench_ingest() -> None:
    """Index the downloaded FinanceBench PDFs (already indexed ones are skipped)."""
    from finsight.config import get_settings
    from finsight.eval import financebench

    dest = get_settings().data_dir / "financebench"
    metas = financebench.load_documents(dest)
    pipeline = _pipeline()
    try:
        indexed = {d.doc_id for d in pipeline.documents()}
        todo = [m for m in metas.values() if m.doc_id not in indexed]
        console.print(f"{len(indexed & set(metas))} already indexed, {len(todo)} to go")
        for i, meta in enumerate(todo, start=1):
            console.print(f"[dim]({i}/{len(todo)})[/]")
            try:
                _ingest_with_progress(pipeline, dest / "pdfs" / f"{meta.doc_id}.pdf", meta)
            except ValueError as exc:
                console.print(f"[red]Skipped {meta.doc_id}: {exc}[/]")
    finally:
        pipeline.close()


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
    reload: Annotated[bool, typer.Option()] = False,
) -> None:
    """Start the REST API (OpenAPI docs at /docs)."""
    import uvicorn

    uvicorn.run("finsight.api.main:app", host=host, port=port, reload=reload)


@app.command()
def warmup() -> None:
    """Download the embedding and reranker models ahead of time."""
    from finsight.config import get_settings
    from finsight.index.embeddings import build_embedder
    from finsight.retrieval.reranker import build_reranker

    settings = get_settings()
    with console.status("Downloading models..."):
        embedder = build_embedder(settings)
        _ = embedder.dim
        build_reranker(settings)
    console.print(f"[green]✓[/] Models ready in {settings.resolved_model_cache_dir}")


@app.command()
def config() -> None:
    """Show the effective configuration (secrets masked)."""
    from finsight.config import get_settings

    data = get_settings().model_dump(mode="json")
    for key, value in data.items():
        if key.endswith("_api_key") and value:
            data[key] = "***"
    console.print_json(json.dumps(data))


if __name__ == "__main__":
    app()
