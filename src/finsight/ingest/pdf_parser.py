"""Layout-aware PDF parsing with PyMuPDF.

Financial statements in 10-K PDFs are mostly *borderless* tables. Plain text extraction emits one
cell per line ("Net sales", "$", "383,285", ...), which destroys the row structure that both
retrieval and the LLM need. Instead we rebuild visual lines from word coordinates, turn wide
horizontal gaps into " | " cell separators, and group runs of numeric rows into table blocks.
This runs in milliseconds per page on CPU, with no layout model.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import pymupdf

from finsight.ingest.document import Block, Page, ParsedDocument, strip_repeating_edges

NUMERIC_CELL_RE = re.compile(r"^\(?[$€£]?\(?-?\d[\d,]*(\.\d+)?\)?%?\)?$|^[—–\-]+$")
_GLUE_RIGHT = {"$", "(", "$(", "($", "€", "£"}
_GLUE_LEFT = {")", "%", ")%", "%)"}
# Some EDGAR-to-PDF renderers position a word's last letter separately ("Incom e", "Flow s").
_SPLIT_LETTER_RE = re.compile(r"^[b-hj-z][.,;:)]?$")
_SPLIT_LETTER_MAX_GAP = 0.22  # fraction of the word height; normal word spacing is ~0.23+


def is_numeric_cell(cell: str) -> bool:
    return bool(NUMERIC_CELL_RE.match(cell.replace(" ", "")))


@dataclass
class _Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass
class _Line:
    words: list[_Word]
    cells: list[str]

    @property
    def y0(self) -> float:
        return min(w.y0 for w in self.words)

    @property
    def y1(self) -> float:
        return max(w.y1 for w in self.words)

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 1.0)

    @property
    def plain(self) -> str:
        return " ".join(self.cells)

    @property
    def row(self) -> str:
        return " | ".join(self.cells)

    @property
    def is_table_row(self) -> bool:
        return len(self.cells) >= 2 and any(is_numeric_cell(c) for c in self.cells[1:])


def _merge_split_letters(words: list[_Word]) -> list[_Word]:
    merged: list[_Word] = []
    for word in words:
        if merged and _SPLIT_LETTER_RE.match(word.text):
            prev = merged[-1]
            height = max(prev.y1 - prev.y0, 1.0)
            if prev.text[-1:].isalpha() and word.x0 - prev.x1 < _SPLIT_LETTER_MAX_GAP * height:
                merged[-1] = _Word(prev.x0, prev.y0, word.x1, prev.y1, prev.text + word.text)
                continue
        merged.append(word)
    return merged


def _group_lines(words: list[_Word]) -> list[list[_Word]]:
    ordered = sorted(words, key=lambda w: ((w.y0 + w.y1) / 2, w.x0))
    lines: list[list[_Word]] = []
    anchor_center = anchor_height = 0.0
    for word in ordered:
        center, height = (word.y0 + word.y1) / 2, max(word.y1 - word.y0, 1.0)
        if lines and abs(center - anchor_center) <= max(1.5, 0.45 * min(height, anchor_height)):
            lines[-1].append(word)
        else:
            lines.append([word])
            anchor_center, anchor_height = center, height
    return [_merge_split_letters(sorted(line, key=lambda w: w.x0)) for line in lines]


def _tidy_cell(text: str) -> str:
    text = re.sub(r"([$€£(])\s+(?=[\d(])", r"\1", text)
    text = re.sub(r"(?<=\d)\s+(?=[)%])", "", text)
    return text.strip()


def _split_cells(words: list[_Word]) -> list[str]:
    heights = sorted(w.y1 - w.y0 for w in words)
    gap_threshold = max(6.0, 0.9 * heights[len(heights) // 2])
    cells: list[list[str]] = [[words[0].text]]
    for prev, word in pairwise(words):
        glued = prev.text in _GLUE_RIGHT or word.text in _GLUE_LEFT
        if word.x0 - prev.x1 > gap_threshold and not glued:
            cells.append([word.text])
        else:
            cells[-1].append(word.text)
    return [_tidy_cell(" ".join(cell)) for cell in cells]


def _is_row_label(line: _Line) -> bool:
    return not line.is_table_row and len(line.plain.split()) <= 14


def _table_row_follows(lines: list[_Line], index: int, lookahead: int = 2) -> bool:
    return any(line.is_table_row for line in lines[index + 1 : index + 1 + lookahead])


def _lines_to_blocks(lines: list[_Line]) -> list[Block]:
    blocks: list[Block] = []
    paragraph: list[_Line] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(Block("text", "\n".join(line.plain for line in paragraph)))
            paragraph.clear()

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.is_table_row:
            rows, j = [line], i + 1
            while j < n:
                cur, prev = lines[j], rows[-1]
                close = cur.y0 - prev.y1 < 2.5 * max(prev.height, cur.height)
                if close and (
                    cur.is_table_row or (_is_row_label(cur) and _table_row_follows(lines, j))
                ):
                    rows.append(cur)
                    j += 1
                else:
                    break
            if sum(r.is_table_row for r in rows) >= 2:
                flush_paragraph()
                blocks.append(Block("table", "\n".join(r.row for r in rows)))
                i = j
                continue
        if paragraph and line.y0 - paragraph[-1].y1 > max(3.0, 0.6 * paragraph[-1].height):
            flush_paragraph()
        paragraph.append(line)
        i += 1
    flush_paragraph()
    return blocks


def _page_words(page: pymupdf.Page) -> list[_Word]:
    words = []
    matrix = page.rotation_matrix if page.rotation else None
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        text = unicodedata.normalize("NFKC", text).strip()
        if not text:
            continue
        if matrix is not None:
            rect = pymupdf.Rect(x0, y0, x1, y1) * matrix
            x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
        words.append(_Word(x0, y0, x1, y1, text))
    return words


def parse_pdf(source: str | Path | bytes) -> ParsedDocument:
    if isinstance(source, (bytes, bytearray)):
        doc = pymupdf.open(stream=bytes(source), filetype="pdf")
    else:
        doc = pymupdf.open(str(source))
    with doc:
        page_lines: list[list[_Line]] = []
        for page in doc:
            words = _page_words(page)
            page_lines.append([_Line(ws, _split_cells(ws)) for ws in _group_lines(words)])
        title = (doc.metadata or {}).get("title") or None

    strip_repeating_edges(page_lines, text_of=lambda line: line.plain)
    pages = [
        Page(number=i + 1, blocks=_lines_to_blocks(lines))
        for i, lines in enumerate(page_lines)
        if lines
    ]
    pages = [page for page in pages if page.blocks]
    if not pages:
        raise ValueError("No extractable text found in the PDF (is it a scanned document?)")
    return ParsedDocument(pages=pages, title=title, source_format="pdf")
