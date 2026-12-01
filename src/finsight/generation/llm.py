"""Answer generators.

``LLMGenerator`` talks to any OpenAI-compatible endpoint (OpenAI, Groq, Gemini, Ollama,
OpenRouter, vLLM, ...). ``ExtractiveGenerator`` needs no LLM: it returns the most relevant cited
sentences and table rows, so the whole system runs offline and in CI.
"""

from __future__ import annotations

import math
import re
from typing import Protocol

from finsight.config import Settings
from finsight.generation.prompts import NOT_FOUND, build_messages
from finsight.index.bm25 import tokenize
from finsight.models import ScoredChunk

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"“$])")
_YEAR_HEADER_RE = re.compile(r"\b(19|20)\d{2}\b")


class Generator(Protocol):
    name: str

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str: ...


class LLMClient:
    """Thin wrapper over an OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str | None,
        api_key: str | None,
        temperature: float = 0.0,
        max_tokens: int = 700,
        timeout: float = 60.0,
    ) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError(
                f"No API key for LLM provider '{provider}'. Set LLM_API_KEY "
                "(or the provider's own variable, e.g. GROQ_API_KEY)."
            )
        self.provider = provider
        self.model = model
        self.name = f"{provider}:{model}"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        limit = max_tokens or self.max_tokens
        # OpenAI's newer models only accept max_completion_tokens; other providers use max_tokens.
        token_arg = "max_completion_tokens" if self.provider == "openai" else "max_tokens"
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            **{token_arg: limit},
        )
        return (response.choices[0].message.content or "").strip()


class LLMGenerator:
    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.name = client.name

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str:
        return self.client.chat(build_messages(question, contexts))


def _units(hit: ScoredChunk) -> list[str]:
    chunk = hit.chunk
    if chunk.chunk_type != "table":
        return [s.strip() for s in _SENTENCE_RE.split(chunk.text.replace("\n", " ")) if s.strip()]
    rows = [row.strip() for row in chunk.text.split("\n") if row.strip()]
    header = next((r for r in rows[:4] if " | " in r and _YEAR_HEADER_RE.search(r)), None)
    # Label-only rows ("Operating expenses:") carry no answer; keep rows with figures.
    return [
        f"{row} (columns: {header})" if header else row
        for row in rows
        if row != header and re.search(r"\d", row)
    ]


class ExtractiveGenerator:
    """Selects the sentences / table rows that best match the question, with citations.

    Query terms are weighted by their rarity across the candidate units (a local IDF), so
    distinctive words ("research", "development") outweigh ones that appear everywhere in a
    filing ("fiscal", "2026").
    """

    name = "extractive"

    def __init__(self, max_units: int = 3, max_chars: int = 400) -> None:
        self.max_units = max_units
        self.max_chars = max_chars

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str:
        query_terms = set(tokenize(question))
        units = [
            (ref, unit, set(tokenize(unit)))
            for ref, hit in enumerate(contexts, start=1)
            for unit in _units(hit)
        ]
        units = [(ref, unit, terms) for ref, unit, terms in units if terms]
        if not units:
            return NOT_FOUND
        df = {t: sum(t in terms for _, _, terms in units) for t in query_terms}
        weight = {t: math.log(1 + len(units) / df[t]) for t in query_terms if df[t]}

        candidates: list[tuple[float, int, str]] = []
        for ref, unit, terms in units:
            matched = query_terms & terms
            if not matched:
                continue
            score = sum(weight[t] for t in matched) / math.sqrt(len(terms)) + 0.3 / ref
            if re.search(r"\d", unit):
                score += 0.1
            candidates.append((score, ref, unit))
        if not candidates:
            return NOT_FOUND
        candidates.sort(key=lambda c: -c[0])
        picked: list[tuple[int, str]] = []
        for _, ref, unit in candidates:
            if all(unit != text for _, text in picked):
                picked.append((ref, unit))
            if len(picked) == self.max_units:
                break
        lines = []
        for ref, unit in picked:
            text = unit if len(unit) <= self.max_chars else unit[: self.max_chars].rstrip() + "..."
            lines.append(f"- {text} [{ref}]")
        return "Most relevant evidence from the filings:\n" + "\n".join(lines)


def build_llm_client(settings: Settings) -> LLMClient | None:
    if settings.llm_provider == "none":
        return None
    model = settings.resolved_llm_model
    if not model:
        raise ValueError("LLM_MODEL is required for LLM_PROVIDER=custom")
    return LLMClient(
        provider=settings.llm_provider,
        model=model,
        base_url=settings.resolved_llm_base_url,
        api_key=settings.resolved_llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_s,
    )


def build_generator(settings: Settings) -> Generator:
    client = build_llm_client(settings)
    return LLMGenerator(client) if client else ExtractiveGenerator()
