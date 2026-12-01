"""Answer generation: prompts, LLM clients, extractive fallback and citation handling."""

from finsight.generation.citations import parse_citations
from finsight.generation.llm import (
    ExtractiveGenerator,
    Generator,
    LLMClient,
    LLMGenerator,
    build_generator,
    build_llm_client,
)
from finsight.generation.prompts import NOT_FOUND, build_messages

__all__ = [
    "NOT_FOUND",
    "ExtractiveGenerator",
    "Generator",
    "LLMClient",
    "LLMGenerator",
    "build_generator",
    "build_llm_client",
    "build_messages",
    "parse_citations",
]
