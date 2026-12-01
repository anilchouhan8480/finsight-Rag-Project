"""Prompt templates for grounded, cited answers."""

from __future__ import annotations

from finsight.models import ScoredChunk

NOT_FOUND = "I could not find this in the indexed filings."

SYSTEM_PROMPT = f"""You are FinSight, a meticulous equity-research assistant. You answer questions \
about company filings (10-K, 10-Q, 8-K, earnings releases) using ONLY the numbered sources provided.

Rules:
1. Ground every factual statement in the sources and cite it with the source number in square \
brackets, e.g. [2] or [1][3]. Never cite a source that does not support the statement.
2. Quote figures exactly as reported, with units and periods (e.g. "$29,915 million in fiscal \
2023"). Respect the unit line of tables ("in millions", "in thousands").
3. For derived metrics (growth rates, margins, ratios), show the formula with the cited inputs, \
then the result.
4. If the sources do not contain the information needed, reply exactly: "{NOT_FOUND}" \
You may add one sentence describing what related information the sources do contain.
5. Never use outside knowledge and never invent numbers.
6. Lead with the direct answer, then supporting detail. Stay under 200 words unless a \
comparison needs more."""


def format_sources(contexts: list[ScoredChunk]) -> str:
    return "\n\n".join(
        f"[{i}] {hit.chunk.source_label}\n{hit.chunk.text}" for i, hit in enumerate(contexts, 1)
    )


def build_messages(question: str, contexts: list[ScoredChunk]) -> list[dict[str, str]]:
    # The citation rule is repeated at the end: smaller models follow the latest instruction.
    user = (
        f"Sources:\n\n{format_sources(contexts)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the sources above. End every sentence that states a fact with the "
        "number of the source it came from, e.g. [1] or [2][3]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
