"""Query understanding: company and fiscal-year detection, metadata filters, decomposition.

* Companies are matched against the catalog of indexed filings (legal-suffix-free names,
  "&"/"and" variants, distinctive first words, and case-sensitive tickers).
* Years: "FY2023", "FY23", "fiscal 2022", or bare years. If the exact fiscal year is not
  indexed, the filter relaxes to the next filings (a 10-K reports 2-3 prior years too).
* Comparisons across companies are decomposed into one filtered sub-query per company so that
  each company is guaranteed a share of the context window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from finsight.models import DocumentInfo, QueryPlan, SearchFilter, SubQuery
from finsight.statements import detect_statements

_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "companies", "ltd", "limited",
    "plc", "llc", "lp", "holdings", "holding", "group", "nv", "sa", "ag", "se", "the", "/de/",
}  # fmt: skip
_GENERIC_FIRST_WORDS = {
    "american", "general", "united", "first", "national", "international", "global", "new",
    "best", "foot", "bank", "advanced", "texas", "southern", "northern", "western", "eastern",
}  # fmt: skip
_TICKER_STOPLIST = {
    "A", "AN", "ALL", "ARE", "IT", "ON", "BIG", "KEY", "NOW", "LOW", "CAT", "CAR", "ANY", "ONE",
    "SEE", "WELL", "BE", "FOR", "HAS", "CEO", "CFO", "EPS", "USA", "US", "GAAP", "SEC", "FY",
}  # fmt: skip

FY_RE = re.compile(r"\b(?:fy|fiscal(?:\s+year)?|cy|calendar\s+year)\s*'?(\d{4}|\d{2})\b", re.I)
YEAR_RE = re.compile(r"(?<![\d,.$])(19[89]\d|20[0-4]\d)(?!\d|,\d)")


def company_aliases(name: str) -> set[str]:
    words = re.sub(r"[.,()]", " ", name.lower()).split()
    while words and words[-1] in _LEGAL_SUFFIXES:
        words.pop()
    if words and words[0] == "the":
        words = words[1:]
    if not words:
        return {name.lower().strip()}
    full = " ".join(words)
    aliases = {full}
    if "&" in full:
        aliases |= {full.replace("&", "and"), full.replace(" & ", "&")}
    if " and " in full:
        aliases.add(full.replace(" and ", " & "))
    if "-" in full:
        aliases |= {full.replace("-", " "), full.replace("-", "")}
    first = words[0]
    if len(words) > 1 and len(first) >= 4 and first not in _GENERIC_FIRST_WORDS:
        aliases.add(first)
    return {alias for alias in aliases if len(alias) >= 2}


def _alias_pattern(alias: str) -> re.Pattern[str]:
    body = r"[\s\-]+".join(re.escape(word) for word in alias.split())
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])", re.I)


@dataclass
class _Company:
    company_id: str
    name: str
    ticker: str | None
    years: set[int] = field(default_factory=set)
    patterns: list[re.Pattern[str]] = field(default_factory=list)


def detect_years(text: str) -> list[int]:
    years = set()
    for match in FY_RE.finditer(text):
        value = match.group(1)
        years.add(int(value) if len(value) == 4 else 2000 + int(value))
    years.update(int(m.group(1)) for m in YEAR_RE.finditer(text))
    return sorted(years)


class QueryAnalyzer:
    def __init__(self, documents: list[DocumentInfo]) -> None:
        self._companies: dict[str, _Company] = {}
        for doc in documents:
            company = self._companies.setdefault(
                doc.company_id, _Company(doc.company_id, doc.company, doc.ticker)
            )
            if doc.fiscal_year:
                company.years.add(doc.fiscal_year)
        for company in self._companies.values():
            company.patterns = [_alias_pattern(a) for a in sorted(company_aliases(company.name))]
            if (
                company.ticker
                and len(company.ticker) >= 2
                and company.ticker not in _TICKER_STOPLIST
            ):
                ticker = re.escape(company.ticker)
                company.patterns.append(re.compile(rf"(?<![A-Za-z0-9]){ticker}(?![A-Za-z0-9])"))

    def company_name(self, company_id: str) -> str:
        company = self._companies.get(company_id)
        return company.name if company else company_id

    def detect_companies(self, text: str) -> list[str]:
        positions: list[tuple[int, str]] = []
        for company in self._companies.values():
            starts = [m.start() for p in company.patterns if (m := p.search(text))]
            if starts:
                positions.append((min(starts), company.company_id))
        return [company_id for _, company_id in sorted(positions)]

    def available_years(self, company_ids: list[str] | None) -> set[int]:
        ids = company_ids or list(self._companies)
        return set().union(*(self._companies[c].years for c in ids if c in self._companies))

    def _resolve_years(
        self, years: list[int], company_ids: list[str] | None, notes: list[str]
    ) -> list[int] | None:
        if not years:
            return None
        available = self.available_years(company_ids)
        chosen: set[int] = set()
        for year in years:
            if year in available:
                chosen.add(year)
                continue
            later = sorted(fy for fy in available if year < fy <= year + 2)
            if later:
                chosen.add(later[0])
                notes.append(
                    f"No FY{year} filing indexed; using FY{later[0]}, which also reports {year}."
                )
        if not chosen:
            notes.append(
                f"No filings indexed for {', '.join(map(str, years))}; searching all years."
            )
            return None
        return sorted(chosen)

    def plan(
        self,
        question: str,
        user_filter: SearchFilter | None = None,
        decompose: bool = True,
        auto_filter: bool = True,
    ) -> QueryPlan:
        base = user_filter or SearchFilter()
        companies = self.detect_companies(question)
        years = detect_years(question)
        statements = detect_statements(question)
        notes: list[str] = []
        if not auto_filter:
            return QueryPlan(
                question=question,
                sub_queries=[SubQuery(text=question, filter=base, label="all filings")],
                companies=companies,
                years=years,
                statements=statements,
            )

        company_ids = base.company_ids or companies or None

        def make_filter(ids: list[str] | None) -> SearchFilter:
            fiscal_years = base.fiscal_years or self._resolve_years(years, ids, notes)
            return SearchFilter(
                company_ids=ids,
                fiscal_years=fiscal_years,
                doc_types=base.doc_types,
                doc_ids=base.doc_ids,
            )

        def make_label(ids: list[str] | None, flt: SearchFilter) -> str:
            label = ", ".join(self.company_name(c) for c in ids) if ids else "all filings"
            if flt.fiscal_years:
                label += " · " + ", ".join(f"FY{y}" for y in flt.fiscal_years)
            return label

        if decompose and company_ids and len(company_ids) > 1:
            sub_queries = []
            for company_id in company_ids:
                flt = make_filter([company_id])
                sub_queries.append(
                    SubQuery(text=question, filter=flt, label=make_label([company_id], flt))
                )
        else:
            flt = make_filter(company_ids)
            sub_queries = [SubQuery(text=question, filter=flt, label=make_label(company_ids, flt))]
        return QueryPlan(
            question=question,
            sub_queries=sub_queries,
            companies=companies,
            years=years,
            statements=statements,
            notes=list(dict.fromkeys(notes)),
        )
