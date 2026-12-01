"""Primary financial statements: table classification (ingestion) and metric intent (queries).

Line-item questions ("FY2018 capital expenditure", "total revenue", "quick ratio") are answered
from the income statement, balance sheet or cash-flow statement. Generic retrievers and
MS MARCO-style rerankers underrate these dense numeric tables, so FinSight tags them at
ingestion time and reserves context slots for the statement a question needs.
"""

from __future__ import annotations

import re

INCOME_STATEMENT = "income_statement"
BALANCE_SHEET = "balance_sheet"
CASH_FLOW = "cash_flow"

_TITLES: list[tuple[str, re.Pattern[str]]] = [
    (
        "comprehensive_income",
        re.compile(r"statements?\s+of\s+(consolidated\s+)?comprehensive\s+(income|loss)", re.I),
    ),
    (
        "equity",
        re.compile(
            r"statements?\s+of\s+(consolidated\s+)?(changes\s+in\s+)?"
            r"((stock|share)\s?(holders|owners)['’]?\s+)?equity",
            re.I,
        ),
    ),
    (
        INCOME_STATEMENT,
        re.compile(
            r"statements?\s+of\s+(consolidated\s+)?(operations|income|earnings)\b"
            r"|income\s+statements?\b",
            re.I,
        ),
    ),
    (
        BALANCE_SHEET,
        re.compile(
            r"balance\s+sheets?\b|statements?\s+of\s+financial\s+(position|condition)", re.I
        ),
    ),
    (
        CASH_FLOW,
        re.compile(
            r"statements?\s+of\s+(consolidated\s+)?cash\s*flows?|cash\s+flows?\s+statements?",
            re.I,
        ),
    ),
]

_INTENTS: list[tuple[str, re.Pattern[str]]] = [
    (
        CASH_FLOW,
        re.compile(
            r"cash\s+flows?|operating\s+activities|investing\s+activities|financing\s+activities"
            r"|capital\s+expenditures?|capex|purchases?\s+of\s+(property|pp&e)|free\s+cash"
            r"|dividends?\s+paid|repurchases?|buybacks?|depreciation\s+and\s+amortization",
            re.I,
        ),
    ),
    (
        BALANCE_SHEET,
        re.compile(
            r"total\s+assets|total\s+liabilities|(stock|share)holders['’]?\s+equity|total\s+equity"
            r"|cash\s+and\s+cash\s+equivalents|inventor(y|ies)|accounts\s+receivable|receivables"
            r"|accounts\s+payable|payables|\bdebt\b|working\s+capital|current\s+(assets|liabilities)"
            r"|(quick|current|leverage|debt[-\s]to[-\s]equity)\s+ratio|goodwill"
            r"|property,?\s+plant|pp&e|days\s+payable|\bdpo\b|return\s+on\s+(assets|equity)"
            r"|\broa\b|\broe\b|turnover",
            re.I,
        ),
    ),
    (
        INCOME_STATEMENT,
        re.compile(
            r"revenues?|net\s+sales|\bsales\b|cost\s+of\s+(goods|sales|revenue)|\bcogs\b"
            r"|gross\s+(profit|margin)|operating\s+(income|profit|expenses?|margin)"
            r"|net\s+(income|earnings|profit|loss)|earnings\s+per\s+share|\beps\b|r&d"
            r"|research\s+and\s+development|sg&a|selling,?\s+general|interest\s+expense"
            r"|income\s+tax|ebitda?|\bmargins?\b|days\s+payable|\bdpo\b|turnover|return\s+on",
            re.I,
        ),
    ),
]


def classify_statement(table_text: str) -> str | None:
    """Identify a primary statement from the caption lines that precede a table's rows."""
    preamble = []
    for line in table_text.split("\n"):
        if " | " in line:
            break
        preamble.append(line)
    caption = " ".join(preamble[-4:])
    for name, pattern in _TITLES:
        if pattern.search(caption):
            return name
    return None


def detect_statements(question: str, limit: int = 2) -> list[str]:
    """Statements a metric question needs, ordered by where the metric is mentioned."""
    found = []
    for name, pattern in _INTENTS:
        match = pattern.search(question)
        if match:
            found.append((match.start(), name))
    return [name for _, name in sorted(found)][:limit]
