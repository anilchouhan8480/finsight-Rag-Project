"""Parser for SEC EDGAR HTML / inline-XBRL filings.

EDGAR filings are single HTML files with CSS page breaks between printed pages. We walk the DOM
once, emitting paragraphs and tables in reading order, split pages on ``page-break-*`` styles,
drop hidden inline-XBRL metadata, and flatten financial tables into ``label | value | value`` rows
(the same representation the PDF parser produces).
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag, XMLParsedAsHTMLWarning
from bs4.element import CData, Declaration, Doctype, ProcessingInstruction

from finsight.ingest.document import Block, Page, ParsedDocument, strip_repeating_edges
from finsight.ingest.pdf_parser import is_numeric_cell

_BLOCK_TAGS = {
    "p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "center", "section",
    "article", "blockquote", "pre", "dl", "dt", "dd", "form", "header", "footer", "hr",
}  # fmt: skip
_SKIP_TAGS = {"script", "style", "head", "title", "meta", "link", "noscript"}
_SKIP_STRINGS = (Comment, CData, Declaration, Doctype, ProcessingInstruction)
_BREAK_BEFORE = re.compile(r"(?:page-)?break-before\s*:\s*(?:always|page)", re.I)
_BREAK_AFTER = re.compile(r"(?:page-)?break-after\s*:\s*(?:always|page)", re.I)
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)
_GLUE_RIGHT = {"$", "(", "$(", "($", "€", "£"}
_GLUE_LEFT = {")", "%", ")%", "%)"}
_SYNTHETIC_PAGE_WORDS = 600


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u200b", "")
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def _merge_cells(cells: list[str]) -> list[str]:
    merged: list[str] = []
    for cell in cells:
        if not cell:
            continue
        if (merged and cell in _GLUE_LEFT) or (merged and merged[-1] in _GLUE_RIGHT):
            merged[-1] += cell
        else:
            merged.append(cell)
    return merged


class _Walker:
    def __init__(self) -> None:
        self.pages: list[list[Block]] = [[]]
        self.buffer: list[str] = []

    def flush(self) -> None:
        text = _clean("".join(self.buffer))
        self.buffer = []
        if text:
            self.pages[-1].append(Block("text", text))

    def page_break(self) -> None:
        self.flush()
        if self.pages[-1]:
            self.pages.append([])

    def walk(self, node: Tag) -> None:
        for child in node.children:
            if isinstance(child, _SKIP_STRINGS):
                continue
            if isinstance(child, NavigableString):
                self.buffer.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = (child.name or "").lower()
            if name in _SKIP_TAGS or name == "ix:header":
                continue
            style = child.get("style") or ""
            if isinstance(style, list):
                style = " ".join(style)
            if _HIDDEN.search(style):
                continue
            if _BREAK_BEFORE.search(style):
                self.page_break()
            if name == "table":
                self.flush()
                self.table(child)
            elif name == "br":
                self.buffer.append("\n")
            elif name in _BLOCK_TAGS:
                self.flush()
                self.walk(child)
                self.flush()
            else:
                self.walk(child)
            if _BREAK_AFTER.search(style):
                self.page_break()

    def table(self, table: Tag) -> None:
        rows: list[list[str]] = []
        for tr in table.find_all("tr"):
            if tr.find_parent("table") is not table:
                continue
            cells = [
                _clean(td.get_text(" ")).replace("\n", " ")
                for td in tr.find_all(["td", "th"], recursive=False)
            ]
            merged = _merge_cells(cells)
            if merged:
                rows.append(merged)
        if not rows:
            return
        numeric = any(is_numeric_cell(cell) for row in rows for cell in row[1:])
        multi_column = len(rows) >= 3 and sum(len(r) for r in rows) / len(rows) >= 2
        if numeric or multi_column:
            self.pages[-1].append(Block("table", "\n".join(" | ".join(r) for r in rows)))
        else:
            # Layout tables (bullets, signatures, cover-page boxes) are really prose.
            for row in rows:
                self.pages[-1].append(Block("text", " ".join(row)))


def _synthetic_pages(blocks: list[Block]) -> list[list[Block]]:
    pages: list[list[Block]] = [[]]
    words = 0
    for block in blocks:
        if words >= _SYNTHETIC_PAGE_WORDS:
            pages.append([])
            words = 0
        pages[-1].append(block)
        words += len(block.text.split())
    return pages


def parse_html(source: str | bytes | Path) -> ParsedDocument:
    if isinstance(source, Path):
        source = source.read_bytes()
    # Inline-XBRL filings carry an XML declaration but are meant to be read as HTML.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(source, "lxml")
    for hidden in soup.find_all(style=_HIDDEN):
        if not getattr(hidden, "decomposed", False):
            hidden.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None

    walker = _Walker()
    walker.walk(soup.body or soup)
    walker.flush()
    raw_pages = [blocks for blocks in walker.pages if blocks]
    # Some filings have no CSS page breaks; fall back to fixed-size pseudo-pages for citations.
    if len(raw_pages) == 1 and sum(len(b.text.split()) for b in raw_pages[0]) > 1500:
        raw_pages = _synthetic_pages(raw_pages[0])

    strip_repeating_edges(raw_pages, text_of=lambda block: block.text)
    pages = [Page(number=i + 1, blocks=blocks) for i, blocks in enumerate(raw_pages) if blocks]
    if not pages:
        raise ValueError("No text found in the HTML document")
    return ParsedDocument(pages=pages, title=title, source_format="html")
