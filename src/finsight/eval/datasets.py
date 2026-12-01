"""Evaluation datasets (JSONL) and the example schema."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, Field


class EvalExample(BaseModel):
    id: str
    question: str
    answer: str
    doc_ids: list[str] = Field(default_factory=list)
    # 1-based page numbers (as shown in a PDF viewer) of the gold evidence within ``doc_ids``.
    evidence_pages: list[int] = Field(default_factory=list)
    company: str | None = None
    question_type: str | None = None
    justification: str | None = None


def load_jsonl(path: str | Path) -> list[EvalExample]:
    examples = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(EvalExample.model_validate_json(line))
    return examples


def save_jsonl(examples: Iterable[EvalExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.model_dump(exclude_none=True)) + "\n")
