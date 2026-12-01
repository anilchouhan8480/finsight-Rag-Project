"""Parser output shared by the PDF and HTML parsers, plus page-level cleanup helpers."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeVar

T = TypeVar("T")

_PAGE_NUMBER_RE = re.compile(r"^(page\s*)?[-–—]?\s*\d{1,3}\s*[-–—]?$|^[ivxlc]{1,6}$", re.I)


@dataclass
class Block:
    kind: Literal["text", "table"]
    text: str


@dataclass
class Page:
    number: int
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)


@dataclass
class ParsedDocument:
    pages: list[Page]
    title: str | None = None
    source_format: str = "pdf"

    @property
    def num_pages(self) -> int:
        return max((page.number for page in self.pages), default=0)

    @property
    def word_count(self) -> int:
        return sum(len(page.text.split()) for page in self.pages)


def _normalize_boilerplate(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text.lower())).strip()


def strip_repeating_edges(
    pages: Sequence[list[T]], text_of: Callable[[T], str], edge: int = 2
) -> None:
    """Remove running headers/footers and bare page numbers, in place.

    A unit (line or block) is boilerplate when it sits in the first/last ``edge`` positions of a
    page and its digit-normalized text repeats at the edges of many pages
    (e.g. "Apple Inc. | 2023 Form 10-K | 17").
    """
    if len(pages) < 4:
        return
    counts: Counter[str] = Counter()
    for units in pages:
        edges = {_normalize_boilerplate(text_of(u)) for u in units[:edge] + units[-edge:]}
        counts.update(edges)
    threshold = max(3, int(0.4 * len(pages)))
    repeating = {t for t, c in counts.items() if c >= threshold and 0 < len(t) <= 120}

    for units in pages:
        n = len(units)
        keep = []
        for i, unit in enumerate(units):
            at_edge = i < edge or i >= n - edge
            text = text_of(unit).strip()
            if at_edge and (
                _normalize_boilerplate(text) in repeating or _PAGE_NUMBER_RE.match(text)
            ):
                continue
            keep.append(unit)
        units[:] = keep
