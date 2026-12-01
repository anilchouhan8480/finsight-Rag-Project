"""Ablation runner: evaluates pipeline configurations side by side and writes a report."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from finsight.eval.datasets import EvalExample
from finsight.eval.judge import judge_correctness, judge_faithfulness
from finsight.eval.metrics import citation_coverage, numeric_match, retrieval_metrics, token_f1
from finsight.generation.llm import LLMClient
from finsight.pipeline import PipelineOptions, RAGPipeline

# A ladder: each configuration adds one technique on top of the previous one.
_BASELINE = {"decompose": False, "auto_filter": False, "statement_routing": False, "rerank": False}
ABLATIONS: dict[str, PipelineOptions] = {
    "dense": PipelineOptions(retrieval_mode="dense", **_BASELINE),
    "bm25": PipelineOptions(retrieval_mode="bm25", **_BASELINE),
    "hybrid": PipelineOptions(retrieval_mode="hybrid", **_BASELINE),
    "dense+filters": PipelineOptions(retrieval_mode="dense", rerank=False, statement_routing=False),
    "hybrid+filters": PipelineOptions(rerank=False, statement_routing=False),
    "hybrid+filters+rerank": PipelineOptions(rerank=True, statement_routing=False),
    "hybrid+filters+statements": PipelineOptions(rerank=False, statement_routing=True),
    "full": PipelineOptions(rerank=True, statement_routing=True),
}

METRIC_LABELS = {
    "page_hit": "Evidence Hit@k",
    "page_recall": "Evidence Recall@k",
    "mrr": "MRR",
    "doc_hit": "Right filing@k",
    "numeric_match": "Numeric match",
    "judge_correct": "Correct (LLM judge)",
    "faithfulness": "Faithfulness",
    "cited_numbers": "Cited numbers",
    "abstained": "Abstained",
    "token_f1": "Token F1",
    "latency_p50_ms": "p50 latency (ms)",
    "latency_p95_ms": "p95 latency (ms)",
}


@dataclass
class EvalRun:
    config: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, float | None] = field(default_factory=dict)


def _mean(values: list[Any]) -> float | None:
    numbers = [float(v) for v in values if v is not None]
    return round(sum(numbers) / len(numbers), 4) if numbers else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    summary: dict[str, float | None] = {"n": len(rows)}
    for key in (
        "page_hit", "page_recall", "mrr", "doc_hit", "numeric_match", "token_f1",
        "cited_numbers", "abstained", "judge_correct", "faithfulness",
    ):  # fmt: skip
        if any(key in row for row in rows):
            summary[key] = _mean([row.get(key) for row in rows])
    latencies = sorted(row["latency_ms"] for row in rows)
    if latencies:
        summary["latency_p50_ms"] = round(statistics.median(latencies), 1)
        summary["latency_p95_ms"] = round(
            latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 1
        )
    return summary


def evaluate(
    pipeline: RAGPipeline,
    examples: list[EvalExample],
    configs: list[str],
    generate: bool = False,
    judge: LLMClient | None = None,
    on_step: Callable[[str], None] | None = None,
) -> list[EvalRun]:
    runs = []
    for name in configs:
        if name not in ABLATIONS:
            raise ValueError(f"Unknown config '{name}'. Choose from {list(ABLATIONS)}")
        options = ABLATIONS[name]
        run = EvalRun(config=name)
        for example in examples:
            start = time.perf_counter()
            row: dict[str, Any] = {"id": example.id, "config": name, "question": example.question}
            if generate:
                result = pipeline.answer(example.question, options)
                hits = result.contexts
                row.update(
                    answer=result.answer,
                    reference=example.answer,
                    abstained=float(result.abstained),
                    numeric_match=numeric_match(result.answer, example.answer),
                    token_f1=round(token_f1(result.answer, example.answer), 4),
                    cited_numbers=citation_coverage(result.answer),
                )
            else:
                _, hits, _ = pipeline.retrieve(example.question, options)
            row["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            chunks = [hit.chunk for hit in hits]
            row.update(retrieval_metrics(chunks, example))
            row["retrieved"] = [f"{c.doc_id}#p{c.page_start}-{c.page_end}" for c in chunks]
            if generate and judge is not None:
                row.update(
                    judge_correctness(judge, example.question, example.answer, row["answer"])
                )
                row.update(judge_faithfulness(judge, row["answer"], hits))
            run.rows.append(row)
            if on_step:
                on_step(name)
        run.summary = summarize(run.rows)
        runs.append(run)
    return runs


def _fmt(key: str, value: float | None) -> str:
    if value is None:
        return "–"
    if key.startswith("latency"):
        return f"{value:,.0f}"
    if key == "mrr":
        return f"{value:.3f}"
    return f"{100 * value:.1f}%"


def markdown_table(runs: list[EvalRun]) -> str:
    keys = [k for k in METRIC_LABELS if any(run.summary.get(k) is not None for run in runs)]
    header = "| Configuration | " + " | ".join(METRIC_LABELS[k] for k in keys) + " |"
    divider = "|---|" + "---:|" * len(keys)
    lines = [header, divider]
    for run in runs:
        cells = " | ".join(_fmt(k, run.summary.get(k)) for k in keys)
        lines.append(f"| `{run.config}` | {cells} |")
    return "\n".join(lines)


def write_report(runs: list[EvalRun], out_dir: Path, meta: dict[str, Any]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / "runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for run in runs:
            for row in run.rows:
                handle.write(json.dumps(row) + "\n")
    summary = {"meta": meta, "summary": {run.config: run.summary for run in runs}}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    details = "\n".join(f"- **{k}**: {v}" for k, v in meta.items())
    report = f"# FinSight evaluation report\n\n{details}\n\n{markdown_table(runs)}\n"
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "latest.md").write_text(report, encoding="utf-8")
    return run_dir
