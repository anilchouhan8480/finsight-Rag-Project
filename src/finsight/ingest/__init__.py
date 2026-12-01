"""Document ingestion: parsing, chunking and SEC EDGAR download."""

from __future__ import annotations

import re
from pathlib import Path

from finsight.ingest.chunker import Chunker
from finsight.ingest.document import Block, Page, ParsedDocument
from finsight.ingest.html_parser import parse_html
from finsight.ingest.pdf_parser import parse_pdf

SUPPORTED_SUFFIXES = {".pdf", ".htm", ".html", ".xhtml", ".txt", ".md"}


def parse_text(text: str) -> ParsedDocument:
    """Plain text; form feeds (``\\f``) separate pages, blank lines separate paragraphs."""
    pages = []
    for number, raw in enumerate(text.split("\f"), start=1):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        if paragraphs:
            pages.append(Page(number=number, blocks=[Block("text", p) for p in paragraphs]))
    if not pages:
        raise ValueError("The text document is empty")
    return ParsedDocument(pages=pages, source_format="text")


def parse_file(path: str | Path) -> ParsedDocument:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in {".htm", ".html", ".xhtml"}:
        return parse_html(path)
    if suffix in {".txt", ".md"}:
        return parse_text(path.read_text(encoding="utf-8", errors="replace"))
    raise ValueError(f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}")


__all__ = [
    "SUPPORTED_SUFFIXES",
    "Chunker",
    "ParsedDocument",
    "parse_file",
    "parse_html",
    "parse_pdf",
]
