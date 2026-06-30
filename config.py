"""
config.py
---------
Single source of truth for every tunable knob in the platform.

Previously these constants were scattered across pipeline.py and app.py. Pulling
them into one Pydantic model makes them:
  * discoverable   - one place to read the whole configuration
  * overridable    - every field reads an env var, so you can retune without
                     touching code (e.g. RIP_LLM_MODEL=qwen3:8b streamlit run app.py)
  * testable       - the eval harness imports the same settings the app uses

No extra dependency: defaults are resolved from the environment at import time
using os.getenv, so plain `pydantic` (already required) is enough.
"""

from __future__ import annotations

import os

from pydantic import BaseModel


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    # --- LLM (Ollama) -------------------------------------------------------
    llm_model: str = os.getenv("RIP_LLM_MODEL", "qwen3:4b")
    llm_temperature: float = float(os.getenv("RIP_LLM_TEMPERATURE", "0.1"))
    keep_alive: str = os.getenv("RIP_KEEP_ALIVE", "10m")
    jd_max_tokens: int = int(os.getenv("RIP_JD_MAX_TOKENS", "300"))
    analyze_max_tokens: int = int(os.getenv("RIP_ANALYZE_MAX_TOKENS", "450"))

    # --- Embeddings + vector store -----------------------------------------
    embed_model: str = os.getenv("RIP_EMBED_MODEL", "all-MiniLM-L6-v2")
    collection_name: str = os.getenv("RIP_COLLECTION", "resumes")
    chroma_persist: bool = _env_bool("RIP_CHROMA_PERSIST", False)
    chroma_path: str = os.getenv("RIP_CHROMA_PATH", ".chroma")

    # --- Chunking / retrieval ----------------------------------------------
    chunk_size: int = int(os.getenv("RIP_CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("RIP_CHUNK_OVERLAP", "100"))
    jd_query_chars: int = int(os.getenv("RIP_JD_QUERY_CHARS", "2000"))
    analyze_chars: int = int(os.getenv("RIP_ANALYZE_CHARS", "3000"))

    # --- Concurrency --------------------------------------------------------
    # NOTE: raising this only speeds things up if the Ollama server is allowed
    # to process requests in parallel, i.e. you started it with
    # OLLAMA_NUM_PARALLEL=4 (or higher). Otherwise Ollama serialises the calls
    # internally and threads just wait their turn.
    max_workers: int = int(os.getenv("RIP_MAX_WORKERS", "4"))

    # --- Defaults surfaced in the UI ---------------------------------------
    default_top_k: int = int(os.getenv("RIP_TOP_K", "3"))
    default_weight_semantic: float = float(os.getenv("RIP_WEIGHT_SEMANTIC", "0.5"))

    # --- Logging ------------------------------------------------------------
    log_level: str = os.getenv("RIP_LOG_LEVEL", "INFO")


settings = Settings()
