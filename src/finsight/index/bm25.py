"""Okapi BM25, implemented from scratch with an incremental inverted index.

The tokenizer is tuned for financial text: it keeps numbers ("1,577", "12.5") and ampersand
terms ("r&d", "pp&e", "s&p") as single tokens, splits "FY2023" into "fy" + "2023", applies a
light plural stemmer, and drops stop words.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[&.,'][a-z0-9]+)*")
_FISCAL_RE = re.compile(r"^(fy|cy|q[1-4])(\d{2}|\d{4})$")

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be been before being below
    between both but by can could did do does doing during each few for from further had has
    have having he her here hers him his how i if in into is it its itself just me more most
    my no nor not now of off on once only or other our ours out over own same she should so
    some such than that the their theirs them then there these they this those through to too
    under until up very was we were what when where which while who whom why will with would
    you your yours""".split()  # noqa: SIM905
)


def _stem(token: str) -> str:
    if any(ch.isdigit() for ch in token) or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(text.lower().replace("’", "'")):
        if token.endswith("'s"):
            token = token[:-2]
        fiscal = _FISCAL_RE.match(token)
        if fiscal:
            prefix, year = fiscal.groups()
            tokens.extend([prefix, year if len(year) == 4 else f"20{year}"])
            continue
        if token in STOPWORDS or (len(token) == 1 and not token.isdigit()):
            continue
        tokens.append(_stem(token))
    return tokens


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self.lengths: list[int] = []
        self.postings: dict[str, dict[int, int]] = {}
        self.total_length = 0

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, doc_id: str, text: str) -> None:
        index = len(self.ids)
        tokens = tokenize(text)
        self.ids.append(doc_id)
        self.lengths.append(len(tokens))
        self.total_length += len(tokens)
        for term, count in Counter(tokens).items():
            self.postings.setdefault(term, {})[index] = count

    def idf(self, term: str) -> float:
        n = len(self.ids)
        df = len(self.postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(
        self, query: str, k: int = 10, allowed: set[int] | None = None
    ) -> list[tuple[str, float]]:
        """Top-k ``(doc_id, score)``; ``allowed`` restricts scoring to those row indices."""
        if not self.ids:
            return []
        avg_length = self.total_length / len(self.ids) or 1.0
        scores: dict[int, float] = {}
        for term in sorted(set(tokenize(query))):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for index, tf in postings.items():
                if allowed is not None and index not in allowed:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / avg_length)
                scores[index] = scores.get(index, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.ids[index], score) for index, score in ranked]
