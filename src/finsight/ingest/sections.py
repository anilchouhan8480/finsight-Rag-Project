"""Detects SEC filing section headings ("Item 7. Management's Discussion ...").

Detection is two-pass: every line shaped like an item heading becomes a candidate, then the
longest subsequence of candidates in strictly increasing item order is kept. This discards
outliers such as a table-of-contents fragment ("ITEM 8 ... (continued)") or a cross-reference
that happens to start a line, which a greedy left-to-right tracker would lock onto.
Table-of-contents pages are skipped entirely.
"""

from __future__ import annotations

import re
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

TEN_K_ITEMS: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis (MD&A)",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}
TEN_K_ORDER = list(TEN_K_ITEMS)

TEN_Q_ITEMS: dict[tuple[int, str], str] = {
    (1, "1"): "Financial Statements",
    (1, "2"): "Management's Discussion and Analysis (MD&A)",
    (1, "3"): "Quantitative and Qualitative Disclosures About Market Risk",
    (1, "4"): "Controls and Procedures",
    (2, "1"): "Legal Proceedings",
    (2, "1A"): "Risk Factors",
    (2, "2"): "Unregistered Sales of Equity Securities and Use of Proceeds",
    (2, "3"): "Defaults Upon Senior Securities",
    (2, "4"): "Mine Safety Disclosures",
    (2, "5"): "Other Information",
    (2, "6"): "Exhibits",
}
TEN_Q_ORDER = list(TEN_Q_ITEMS)

ITEM_RE = re.compile(r"^\s*items?\s*(\d{1,2}[a-c]?)\b\s*[.:\-–—]?\s*(.*)$", re.I)
PART_RE = re.compile(r"^\s*part\s+(iv|i{1,3})\b", re.I)
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
MAX_HEADING_CHARS = 200


@dataclass(frozen=True)
class Section:
    item: str
    title: str

    @property
    def label(self) -> str:
        return f"Item {self.item}"


def _looks_like_title(rest: str) -> bool:
    rest = rest.strip(" .:-–—|\"'“”")
    return not rest or rest[0].isupper() or rest[0].isdigit()


def match_item(line: str) -> tuple[str, str] | None:
    """Return ``(item, trailing_text)`` if the line is shaped like an item heading."""
    if len(line) > MAX_HEADING_CHARS:
        return None
    match = ITEM_RE.match(line)
    if not match or not _looks_like_title(match.group(2)):
        return None
    return match.group(1).upper(), match.group(2).strip()


def is_toc_page(lines: Iterable[str], threshold: int = 4) -> bool:
    return sum(1 for line in lines if match_item(line)) >= threshold


def form_kind(doc_type: str) -> str | None:
    kind = doc_type.upper().replace(" ", "")
    if kind.startswith("10-K"):
        return "10-K"
    if kind.startswith("10-Q"):
        return "10-Q"
    return None


def find_section_headings(
    doc_type: str, lines: Iterable[tuple[Hashable, str]]
) -> dict[Hashable, Section]:
    """Map line keys to the sections they open, given ``(key, line)`` pairs in reading order."""
    kind = form_kind(doc_type)
    if kind is None:
        return {}
    part = 1
    candidates: list[tuple[Hashable, int, Section]] = []
    for key, line in lines:
        part_match = PART_RE.match(line)
        if part_match:
            part = _ROMAN[part_match.group(1).lower()]
            continue
        matched = match_item(line)
        if not matched:
            continue
        item = matched[0]
        if kind == "10-K" and item in TEN_K_ITEMS:
            candidates.append((key, TEN_K_ORDER.index(item), Section(item, TEN_K_ITEMS[item])))
        elif kind == "10-Q" and (part, item) in TEN_Q_ITEMS:
            position = TEN_Q_ORDER.index((part, item))
            candidates.append((key, position, Section(item, TEN_Q_ITEMS[(part, item)])))
    return {key: section for key, _, section in _longest_increasing(candidates)}


def _longest_increasing(
    candidates: list[tuple[Hashable, int, Section]],
) -> list[tuple[Hashable, int, Section]]:
    """O(n^2) longest strictly-increasing subsequence by position, earliest occurrences first."""
    n = len(candidates)
    if n == 0:
        return []
    length = [1] * n
    previous = [-1] * n
    for i in range(n):
        for j in range(i):
            if candidates[j][1] < candidates[i][1] and length[j] + 1 > length[i]:
                length[i], previous[i] = length[j] + 1, j
    best = max(range(n), key=lambda i: (length[i], -i))
    chain = []
    while best != -1:
        chain.append(candidates[best])
        best = previous[best]
    return chain[::-1]
