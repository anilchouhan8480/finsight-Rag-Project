"""Minimal SEC EDGAR client: ticker -> CIK -> latest filings -> primary HTML document.

The SEC asks automated clients to send a descriptive User-Agent and to stay under 10 requests
per second; both are enforced here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx

from finsight.models import DocumentMeta

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: int
    company: str
    form: str
    accession: str
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik,
            accession=self.accession.replace("-", ""),
            document=self.primary_document,
        )

    @property
    def fiscal_year(self) -> int:
        period = date.fromisoformat(self.report_date)
        # 52/53-week fiscal years ending in the first days of January belong to the prior year.
        return period.year - 1 if period.month == 1 and period.day <= 7 else period.year

    def to_meta(self) -> DocumentMeta:
        return DocumentMeta(
            company=self.company,
            ticker=self.ticker,
            doc_type=self.form,
            fiscal_year=self.fiscal_year,
            source_url=self.url,
            filed_at=self.filing_date,
        )


def display_name(name: str) -> str:
    return name.title() if name.isupper() else name


class EdgarClient:
    def __init__(self, user_agent: str, timeout: float = 30.0, min_interval: float = 0.15):
        self._http = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout,
            follow_redirects=True,
        )
        self._min_interval = min_interval
        self._last_request = 0.0
        self._tickers: dict[str, tuple[int, str]] | None = None

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def _get(self, url: str) -> httpx.Response:
        wait = self._min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        response = self._http.get(url)
        self._last_request = time.monotonic()
        response.raise_for_status()
        return response

    def lookup(self, ticker: str) -> tuple[int, str]:
        if self._tickers is None:
            data = self._get(TICKERS_URL).json()
            self._tickers = {
                row["ticker"].upper(): (int(row["cik_str"]), row["title"]) for row in data.values()
            }
        try:
            return self._tickers[ticker.upper()]
        except KeyError:
            raise ValueError(f"Unknown ticker: {ticker}") from None

    def latest_filings(self, ticker: str, form: str = "10-K", count: int = 1) -> list[Filing]:
        cik, title = self.lookup(ticker)
        data = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        recent = data["filings"]["recent"]
        company = display_name(data.get("name") or title)
        filings: list[Filing] = []
        for i, filing_form in enumerate(recent["form"]):
            if filing_form != form:
                continue
            filings.append(
                Filing(
                    ticker=ticker.upper(),
                    cik=cik,
                    company=company,
                    form=filing_form,
                    accession=recent["accessionNumber"][i],
                    filing_date=recent["filingDate"][i],
                    report_date=recent["reportDate"][i] or recent["filingDate"][i],
                    primary_document=recent["primaryDocument"][i],
                )
            )
            if len(filings) >= count:
                break
        if not filings:
            raise ValueError(f"No {form} filings found for {ticker}")
        return filings

    def download(self, filing: Filing, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = (
            dest_dir
            / f"{filing.ticker}_{filing.form}_{filing.fiscal_year}_{filing.primary_document}"
        )
        if not path.exists():
            path.write_bytes(self._get(filing.url).content)
        return path
