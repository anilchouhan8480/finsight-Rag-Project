"""Shared fixtures: synthetic 10-K PDFs and an offline pipeline (hashing embedder, no LLM)."""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import pytest

from finsight.config import Settings
from finsight.models import DocumentMeta
from finsight.pipeline import RAGPipeline

LINE_HEIGHT = 13


@dataclass(frozen=True)
class FakeFiling:
    company: str
    ticker: str
    year: int
    revenue: int
    rd: int
    net_income: int
    business: str
    risk: str

    @property
    def meta(self) -> DocumentMeta:
        return DocumentMeta(company=self.company, ticker=self.ticker, fiscal_year=self.year)


FILINGS = [
    FakeFiling(
        "Acme Robotics Inc.", "ACME", 2023, 12_345, 1_234, 2_001,
        "Acme Robotics designs autonomous warehouse robots and fleet software for logistics.",
        "Our robots depend on a limited number of suppliers of lithium battery cells.",
    ),
    FakeFiling(
        "Acme Robotics Inc.", "ACME", 2022, 11_002, 1_101, 1_802,
        "Acme Robotics designs autonomous warehouse robots and fleet software for logistics.",
        "Our robots depend on a limited number of suppliers of lithium battery cells.",
    ),
    FakeFiling(
        "Globex Corporation", "GLBX", 2023, 54_321, 4_321, 7_654,
        "Globex manufactures industrial chemicals and specialty coatings across 40 countries.",
        "Fluctuations in foreign currency exchange rates could reduce our reported revenue.",
    ),
]  # fmt: skip


class PdfWriter:
    """Tiny helper to lay out text on PDF pages like a real filing."""

    def __init__(self, header: str) -> None:
        self.doc = pymupdf.open()
        self.header = header
        self.page = None
        self.y = 0.0

    def new_page(self) -> None:
        self.page = self.doc.new_page(width=612, height=792)
        number = self.doc.page_count
        self.page.insert_text((72, 40), self.header, fontsize=8)
        self.page.insert_text((300, 770), str(number), fontsize=8)
        self.y = 80.0

    def paragraph(self, text: str, width: int = 95) -> None:
        for line in textwrap.wrap(text, width=width):
            self.page.insert_text((72, self.y), line, fontsize=10)
            self.y += LINE_HEIGHT
        self.y += 10

    def row(self, cells: list[tuple[float, str]]) -> None:
        for x, text in cells:
            self.page.insert_text((x, self.y), text, fontsize=10)
        self.y += LINE_HEIGHT

    def save(self, path: Path) -> Path:
        self.doc.save(path)
        self.doc.close()
        return path


def build_10k_pdf(filing: FakeFiling, path: Path) -> Path:
    prev = filing.year - 1
    pdf = PdfWriter(f"{filing.company} | {filing.year} Form 10-K")

    pdf.new_page()  # 1: cover
    pdf.paragraph("UNITED STATES SECURITIES AND EXCHANGE COMMISSION")
    pdf.paragraph(f"FORM 10-K for the fiscal year ended December 31, {filing.year}")
    pdf.paragraph(f"{filing.company} (ticker {filing.ticker})")

    pdf.new_page()  # 2: table of contents laid out as "title ... page"
    pdf.paragraph("TABLE OF CONTENTS")
    for title, page in [
        ("Item 1. Business", "3"),
        ("Item 1A. Risk Factors", "4"),
        ("Item 7. Management's Discussion and Analysis", "5"),
        ("Item 8. Financial Statements and Supplementary Data", "6"),
    ]:
        pdf.row([(72, title), (500, page)])

    pdf.new_page()  # 3
    pdf.paragraph("Item 1. Business")
    pdf.paragraph(filing.business + " " + "We sell through direct sales teams and partners. " * 6)

    pdf.new_page()  # 4
    pdf.paragraph("Item 1A. Risk Factors")
    pdf.paragraph(filing.risk + " " + "Such events could harm our results of operations. " * 6)

    pdf.new_page()  # 5
    pdf.paragraph("Item 7. Management's Discussion and Analysis")
    pdf.paragraph(
        f"Research and development expense was ${filing.rd:,} million in {filing.year}, "
        f"reflecting continued investment in new product platforms."
    )
    pdf.paragraph(f"Total net sales were ${filing.revenue:,} million in fiscal {filing.year}.")

    pdf.new_page()  # 6
    pdf.paragraph("Item 8. Financial Statements and Supplementary Data")
    pdf.paragraph("CONSOLIDATED STATEMENTS OF OPERATIONS (In millions)")
    pdf.row([(380, str(filing.year)), (470, str(prev))])
    pdf.row(
        [(72, "Net sales"), (370, "$"), (390, f"{filing.revenue:,}"), (460, "$"), (480, "9,999")]
    )
    pdf.row([(72, "Research and development"), (390, f"{filing.rd:,}"), (480, "999")])
    pdf.row([(72, "Net income"), (390, f"{filing.net_income:,}"), (480, "(123)")])
    return pdf.save(path)


@pytest.fixture(scope="session")
def filing_pdfs(tmp_path_factory) -> list[tuple[Path, FakeFiling]]:
    folder = tmp_path_factory.mktemp("filings")
    return [(build_10k_pdf(f, folder / f"{f.ticker}_{f.year}.pdf"), f) for f in FILINGS]


def offline_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "embedding_provider": "hashing",
        "reranker_provider": "none",
        "llm_provider": "none",
        "qdrant_path": ":memory:",
        "data_dir": tmp_path,
        "abstain_threshold": 0.0,
        **overrides,
    }
    return Settings(_env_file=None, **values)


@pytest.fixture
def make_pipeline(tmp_path, filing_pdfs) -> Callable[..., RAGPipeline]:
    created: list[RAGPipeline] = []

    def factory(ingest: bool = True, **overrides) -> RAGPipeline:
        pipeline = RAGPipeline.from_settings(offline_settings(tmp_path, **overrides))
        if ingest:
            for path, filing in filing_pdfs:
                pipeline.ingest_file(path, filing.meta)
        created.append(pipeline)
        return pipeline

    yield factory
    for pipeline in created:
        pipeline.close()
