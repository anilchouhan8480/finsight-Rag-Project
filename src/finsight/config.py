"""Runtime configuration, loaded from environment variables and an optional ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["none", "openai", "groq", "gemini", "ollama", "openrouter", "custom"]

# OpenAI-compatible endpoints: one client implementation covers every provider.
LLM_PRESETS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "ollama": ("http://localhost:11434/v1", "llama3.1"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    data_dir: Path = Path("data")

    # Vector store: remote Qdrant when ``qdrant_url`` is set, otherwise embedded on disk.
    # ``qdrant_path=":memory:"`` gives an ephemeral in-process store (used by tests).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str | None = None
    collection: str = "finsight"

    embedding_provider: Literal["fastembed", "openai", "hashing"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    reranker_provider: Literal["fastembed", "none"] = "fastembed"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path | None = None
    embedding_batch_size: int = 8
    # ONNX Runtime threads for embedding/reranking; None lets ONNX Runtime use every core.
    onnx_threads: int | None = None

    llm_provider: LLMProvider = "none"
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    # Provider-specific keys (environment or .env), used when LLM_API_KEY is not set.
    openai_api_key: str | None = None
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    llm_temperature: float = 0.0
    llm_timeout_s: float = 60.0
    llm_max_tokens: int = 700

    chunk_size: int = 300
    chunk_overlap: int = 50
    max_table_words: int = 450

    candidates_k: int = 40
    # The cross-encoder rescores only the best fused candidates (it dominates query latency).
    rerank_candidates: int = 30
    top_k: int = 6
    rrf_k: int = 60
    abstain_threshold: float = 0.02

    sec_user_agent: str = "FinSight research finsight@example.com"
    trace_file: Path | None = None

    @property
    def resolved_qdrant_path(self) -> str:
        return self.qdrant_path or str(self.data_dir / "qdrant")

    @property
    def resolved_model_cache_dir(self) -> Path:
        return self.model_cache_dir or self.data_dir / "models"

    @property
    def resolved_llm_base_url(self) -> str | None:
        if self.llm_base_url:
            return self.llm_base_url
        preset = LLM_PRESETS.get(self.llm_provider)
        return preset[0] if preset else None

    @property
    def resolved_llm_model(self) -> str | None:
        if self.llm_model:
            return self.llm_model
        preset = LLM_PRESETS.get(self.llm_provider)
        return preset[1] if preset else None

    @property
    def resolved_llm_api_key(self) -> str | None:
        if self.llm_api_key:
            return self.llm_api_key
        provider_key = getattr(self, f"{self.llm_provider}_api_key", None)
        if provider_key:
            return provider_key
        # Local servers such as Ollama accept any non-empty key.
        if self.llm_provider in ("ollama", "custom"):
            return "not-needed"
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
