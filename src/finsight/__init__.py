"""FinSight: production-style RAG over SEC filings."""

import os

__version__ = "0.1.0"

# Hugging Face caching works without symlinks on Windows; silence the noisy warning about it.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
