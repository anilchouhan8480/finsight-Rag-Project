"""Evaluation metrics.

Retrieval is scored at the page level: a retrieved chunk is relevant when it comes from the gold
filing and spans an annotated evidence page. Answers are scored with a unit-aware numeric match
(financial answers are mostly numbers), SQuAD-style token F1, and citation coverage.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Sequence

from finsight.eval.datasets import EvalExample
from finsight.generation.citations import CITATION_RE
from finsight.models import Chunk

_NUMBER_RE = re.compile(
    r"(?P<open>\()?(?P<sign>-)?\$?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\)?\s*(?P<unit>%|(?:percent|billion|bn|million|mn|mm|thousand)\b)?",
    re.I,
)
_SCALES = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "mm": 1e6, "thousand": 1e3}
_SCALE_FACTORS = (1.0, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9)


def extract_numbers(text: str) -> list[float]:
    """Numbers in reading order, scaled by unit words; bare years (1990-2049) are skipped."""
    values = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group("num")
        value = float(raw.replace(",", ""))
        unit = (match.group("unit") or "").lower()
        is_year = re.fullmatch(r"(199\d|20[0-4]\d)", raw) is not None and not unit
        if is_year:
            continue
        if match.group("open") or match.group("sign"):
            value = -value
        values.append(value * _SCALES.get(unit, 1.0))
    return values


def _close(a: float, b: float, rel_tol: float) -> bool:
    a, b = abs(a), abs(b)
    if b == 0:
        return a == 0
    return any(abs(a * factor - b) <= rel_tol * b for factor in _SCALE_FACTORS)


def numeric_match(prediction: str, reference: str, rel_tol: float = 0.01) -> bool | None:
    """Does the prediction contain the reference's primary number (unit/scale aware)?

    Returns ``None`` when the reference contains no number, so the metric is only averaged over
    numeric questions. Signs are ignored ("(1,577)" in a cash-flow statement is capex of 1,577).
    """
    reference_numbers = extract_numbers(reference)
    if not reference_numbers:
        return None
    target = reference_numbers[0]
    return any(_close(value, target, rel_tol) for value in extract_numbers(prediction))


def _normalize_tokens(text: str) -> list[str]:
    text = CITATION_RE.sub(" ", text.lower())
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    return [t for t in text.split() if t not in {"a", "an", "the"}]


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = _normalize_tokens(prediction), _normalize_tokens(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def citation_coverage(answer: str) -> float | None:
    """Share of sentences containing a number that also carry a citation marker."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if re.search(r"\d", s)]
    sentences = [s for s in sentences if re.search(r"\d", CITATION_RE.sub("", s))]
    if not sentences:
        return None
    return sum(bool(CITATION_RE.search(s)) for s in sentences) / len(sentences)


def _relevant(chunk: Chunk, example: EvalExample) -> bool:
    if example.doc_ids and chunk.doc_id not in example.doc_ids:
        return False
    return any(chunk.covers_page(page) for page in example.evidence_pages)


def retrieval_metrics(contexts: Sequence[Chunk], example: EvalExample) -> dict[str, float | None]:
    if not example.evidence_pages:
        return {"page_hit": None, "page_recall": None, "mrr": None, "doc_hit": None}
    ranks = [i for i, chunk in enumerate(contexts, start=1) if _relevant(chunk, example)]
    covered = {
        page
        for page in example.evidence_pages
        for chunk in contexts
        if (not example.doc_ids or chunk.doc_id in example.doc_ids) and chunk.covers_page(page)
    }
    doc_hit = (
        any(chunk.doc_id in example.doc_ids for chunk in contexts) if example.doc_ids else None
    )
    return {
        "page_hit": float(bool(ranks)),
        "page_recall": len(covered) / len(set(example.evidence_pages)),
        "mrr": 1.0 / ranks[0] if ranks else 0.0,
        "doc_hit": None if doc_hit is None else float(doc_hit),
    }
