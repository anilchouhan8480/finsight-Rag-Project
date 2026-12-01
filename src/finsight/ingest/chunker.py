"""Section- and table-aware chunking.

* Text is packed paragraph-by-paragraph up to ``chunk_size`` words with a paragraph-aligned
  overlap, and never crosses a section boundary.
* Tables are atomic chunks (split by rows with the header repeated only when very large) and
  carry the short text that precedes them (heading / caption such as "Consolidated Statements
  of Operations (In millions)"), so a table is never separated from what it measures.
* Every chunk gets a contextual header (company · form · fiscal year · section) that is
  embedded/indexed with the text but kept separate for display.
"""

from __future__ import annotations

import re

from finsight.ingest.document import ParsedDocument
from finsight.ingest.sections import Section, find_section_headings, is_toc_page
from finsight.models import Chunk, DocumentMeta
from finsight.statements import classify_statement

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"“])")
_CAPTION_MAX_WORDS = 30


def build_header(meta: DocumentMeta, section: Section | None) -> str:
    company = f"{meta.company} ({meta.ticker})" if meta.ticker else meta.company
    parts = [company, meta.doc_type]
    if meta.fiscal_year:
        parts.append(f"fiscal year {meta.fiscal_year}")
    if section:
        parts.append(f"{section.label}. {section.title}")
    return " · ".join(parts)


def _join_lines(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower() and text[-2:-1].isalpha():
            text = text[:-1] + line
        else:
            text = f"{text} {line}" if text else line
    return text


def _split_long(text: str, size: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries (hard word split as a last resort)."""
    pieces: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in _SENTENCE_SPLIT.split(text):
        words = sentence.split()
        while len(words) > size:
            if current:
                pieces.append(" ".join(current))
                current, count = [], 0
            pieces.append(" ".join(words[:size]))
            words = words[size:]
        if count + len(words) > size and current:
            pieces.append(" ".join(current))
            current, count = [], 0
        current.extend(words)
        count += len(words)
    if current:
        pieces.append(" ".join(current))
    return pieces


class Chunker:
    def __init__(
        self,
        chunk_size: int = 300,
        overlap: int = 50,
        max_table_words: int = 450,
        min_chunk_words: int = 30,
    ):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_table_words = max_table_words
        self.min_chunk_words = min_chunk_words

    def split_table(self, text: str) -> list[str]:
        rows = [row for row in text.split("\n") if row.strip()]
        if len(text.split()) <= self.max_table_words or len(rows) < 2:
            return ["\n".join(rows)]
        header, pieces, current, count = rows[0], [], [], 0
        for row in rows:
            words = len(row.split())
            if current and count + words > self.max_table_words:
                pieces.append("\n".join(current))
                current, count = [header], len(header.split())
            current.append(row)
            count += words
        if current:
            pieces.append("\n".join(current))
        return pieces

    def chunk(self, doc: ParsedDocument, meta: DocumentMeta) -> list[Chunk]:
        chunks: list[Chunk] = []
        buffer: list[tuple[str, int]] = []
        buffer_words = 0
        caption: str | None = None
        # Section of the text currently buffered; only advanced after the buffer is flushed.
        section: Section | None = None

        def emit(text: str, kind: str, first_page: int, last_page: int) -> None:
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}:{len(chunks):05d}",
                    doc_id=meta.doc_id,
                    company=meta.company,
                    company_id=meta.company_id,
                    ticker=meta.ticker,
                    doc_type=meta.doc_type,
                    fiscal_year=meta.fiscal_year,
                    source_url=meta.source_url,
                    section=section.label if section else None,
                    section_title=section.title if section else None,
                    page_start=first_page,
                    page_end=last_page,
                    chunk_type=kind,
                    statement=classify_statement(text) if kind == "table" else None,
                    text=text,
                    header=build_header(meta, section),
                )
            )

        def flush(keep_overlap: bool) -> None:
            nonlocal buffer, buffer_words
            if not buffer:
                return
            emit("\n".join(p for p, _ in buffer), "text", buffer[0][1], buffer[-1][1])
            carried: list[tuple[str, int]] = []
            if keep_overlap and self.overlap:
                words = 0
                for paragraph, page in reversed(buffer):
                    n = len(paragraph.split())
                    if words + n > self.overlap:
                        if not carried:
                            tail = " ".join(paragraph.split()[-self.overlap :])
                            carried.insert(0, (tail, page))
                            words = len(tail.split())
                        break
                    carried.insert(0, (paragraph, page))
                    words += n
            buffer = carried
            buffer_words = sum(len(p.split()) for p, _ in carried)

        def add_paragraph(paragraph: str, page: int) -> None:
            nonlocal buffer_words
            for piece in _split_long(paragraph, self.chunk_size):
                n = len(piece.split())
                if buffer and buffer_words + n > self.chunk_size:
                    flush(keep_overlap=True)
                buffer.append((piece, page))
                buffer_words += n

        headings = self._find_headings(doc, meta)
        for page in doc.pages:
            for block_index, block in enumerate(page.blocks):
                if block.kind == "table":
                    first_page = page.number
                    if buffer and buffer_words < self.min_chunk_words:
                        # Short text before a table (heading, caption) becomes its preamble.
                        preamble = [paragraph for paragraph, _ in buffer]
                        first_page = buffer[0][1]
                        buffer.clear()
                        buffer_words = 0
                    else:
                        # The short paragraph right before a table is its caption.
                        if caption and buffer and buffer[-1][0] == caption:
                            buffer.pop()
                            buffer_words -= len(caption.split())
                        flush(keep_overlap=False)
                        preamble = [caption] if caption else []
                    for i, piece in enumerate(self.split_table(block.text)):
                        body = "\n".join([*preamble, piece])
                        emit(body, "table", first_page if i == 0 else page.number, page.number)
                    continue

                pending: list[str] = []
                for line_index, raw_line in enumerate(block.text.split("\n")):
                    line = raw_line.strip()
                    if not line:
                        continue
                    new_section = headings.get((page.number, block_index, line_index))
                    if new_section:
                        if pending:
                            add_paragraph(_join_lines(pending), page.number)
                            pending = []
                        flush(keep_overlap=False)
                        section = new_section
                    pending.append(line)
                if pending:
                    paragraph = _join_lines(pending)
                    add_paragraph(paragraph, page.number)
                    is_caption = len(paragraph.split()) <= _CAPTION_MAX_WORDS
                    caption = paragraph if is_caption else None
        flush(keep_overlap=False)
        return chunks

    @staticmethod
    def _find_headings(doc: ParsedDocument, meta: DocumentMeta) -> dict:
        keyed_lines = []
        for page in doc.pages:
            # TOC pages are skipped; table rows count too ("Item | Title | Page" layouts).
            if is_toc_page(page.text.split("\n")):
                continue
            for block_index, block in enumerate(page.blocks):
                if block.kind != "text":
                    continue
                for line_index, line in enumerate(block.text.split("\n")):
                    keyed_lines.append(((page.number, block_index, line_index), line.strip()))
        return find_section_headings(meta.doc_type, keyed_lines)
