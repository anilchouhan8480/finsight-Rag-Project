"""LLM-as-judge metrics (optional; used when an LLM provider is configured).

* correctness: does the answer agree with the reference (numbers up to rounding/units)?
* faithfulness: what fraction of the answer's claims are supported by the retrieved sources?
  (the same idea as RAGAS faithfulness, in a single call).
"""

from __future__ import annotations

import json
import re

from finsight.generation.llm import LLMClient
from finsight.generation.prompts import format_sources
from finsight.models import ScoredChunk

CORRECTNESS_PROMPT = """You are grading an answer to a financial question against a reference.

Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

The candidate is correct if it reaches the same conclusion and its key numbers match the \
reference up to rounding (units may differ, e.g. $1,577 million = $1.58 billion). A refusal or \
"not found" is incorrect.
Respond with JSON only: {{"correct": true or false, "reason": "<one sentence>"}}"""

FAITHFULNESS_PROMPT = """Check whether an answer is supported by the provided sources.

Sources:
{sources}

Answer:
{answer}

Split the answer into atomic factual claims (ignore citations and hedging) and check each one \
against the sources only.
Respond with JSON only: {{"claims": <int>, "supported": <int>, "unsupported": ["<claim>", ...]}}"""


def _parse_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def judge_correctness(client: LLMClient, question: str, reference: str, candidate: str) -> dict:
    prompt = CORRECTNESS_PROMPT.format(question=question, reference=reference, candidate=candidate)
    data = _parse_json(client.chat([{"role": "user", "content": prompt}], max_tokens=200)) or {}
    correct = data.get("correct")
    return {
        "judge_correct": float(correct) if isinstance(correct, bool) else None,
        "judge_reason": data.get("reason"),
    }


def judge_faithfulness(client: LLMClient, answer: str, contexts: list[ScoredChunk]) -> dict:
    prompt = FAITHFULNESS_PROMPT.format(sources=format_sources(contexts), answer=answer)
    data = _parse_json(client.chat([{"role": "user", "content": prompt}], max_tokens=400)) or {}
    claims, supported = data.get("claims"), data.get("supported")
    if isinstance(claims, int) and isinstance(supported, int) and claims > 0:
        return {"faithfulness": min(supported / claims, 1.0)}
    return {"faithfulness": None}
