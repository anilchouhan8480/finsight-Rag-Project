from itertools import pairwise

from finsight.ingest import Chunker, parse_file
from finsight.ingest.document import Block, Page, ParsedDocument
from finsight.models import DocumentMeta

META = DocumentMeta(company="Acme Robotics Inc.", ticker="ACME", fiscal_year=2023)


def _doc(*pages: list[Block]) -> ParsedDocument:
    return ParsedDocument(pages=[Page(number=i, blocks=b) for i, b in enumerate(pages, start=1)])


def test_text_chunks_respect_size_and_overlap():
    paragraphs = [Block("text", " ".join(f"p{i}w{j}" for j in range(40))) for i in range(20)]
    chunks = Chunker(chunk_size=100, overlap=40).chunk(_doc(paragraphs), META)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 100 for c in chunks)
    for previous, current in pairwise(chunks):
        # Paragraph-aligned overlap: the next chunk starts with the previous chunk's tail.
        assert current.text.split("\n")[0] in previous.text


def test_tables_are_atomic_and_keep_their_caption_and_heading(filing_pdfs):
    path, filing = filing_pdfs[0]
    chunks = Chunker().chunk(parse_file(path), filing.meta)
    table = next(c for c in chunks if c.chunk_type == "table" and "Net sales" in c.text)
    assert table.text.startswith("Item 8. Financial Statements")
    assert "CONSOLIDATED STATEMENTS OF OPERATIONS (In millions)" in table.text
    assert table.section == "Item 8"
    assert table.page_start == table.page_end == 6
    # The caption is not duplicated into a separate text chunk.
    assert not any("CONSOLIDATED" in c.text for c in chunks if c.chunk_type == "text")


def test_sections_and_contextual_header(filing_pdfs):
    path, filing = filing_pdfs[0]
    chunks = Chunker().chunk(parse_file(path), filing.meta)
    mdna = next(c for c in chunks if "Research and development expense" in c.text)
    assert (mdna.section, mdna.page_start) == ("Item 7", 5)
    assert mdna.header == (
        "Acme Robotics Inc. (ACME) · 10-K · fiscal year 2023 · "
        "Item 7. Management's Discussion and Analysis (MD&A)"
    )
    assert mdna.embed_text.startswith(mdna.header)
    assert [c.chunk_id for c in chunks] == sorted(c.chunk_id for c in chunks)


def test_large_tables_are_split_with_repeated_header():
    rows = ["Segment | 2023 | 2022"] + [f"Line item {i} | {i},000 | {i},500" for i in range(60)]
    chunker = Chunker(max_table_words=100)
    pieces = chunker.split_table("\n".join(rows))
    assert len(pieces) > 1
    assert all(piece.startswith("Segment | 2023 | 2022") for piece in pieces)
    body_rows = [r for p in pieces for r in p.split("\n")[1:]]
    assert body_rows == rows[1:]
