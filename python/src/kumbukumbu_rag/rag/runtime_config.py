"""
Runtime RAG configuration: env-var getters, embedding model registry, and quality settings.
"""

import os
from typing import Any, Dict

DEFAULTS: Dict[str, Any] = {
    "RAG_DEFAULT_K": 4,
    "RAG_QUALITY_MODE": "hybrid",  # none|hybrid|full
    "RAG_ENABLE_CACHE": "true",
    "RAG_SEMANTIC_SIMILARITY_THRESHOLD": 0.85,
}


def _env(name: str) -> str:
    """The variable, or its default — as the string the environment would give."""
    return os.environ.get(name, str(DEFAULTS[name]))


TRUE_SET = {"1", "true", "yes", "on"}


def get_rag_config() -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    cfg["k"] = int(_env("RAG_DEFAULT_K"))
    cfg["quality_mode"] = _env("RAG_QUALITY_MODE").lower()
    cfg["enable_cache"] = _env("RAG_ENABLE_CACHE").lower() in TRUE_SET
    try:
        cfg["similarity_threshold"] = float(_env("RAG_SEMANTIC_SIMILARITY_THRESHOLD"))
    except ValueError:
        cfg["similarity_threshold"] = DEFAULTS["RAG_SEMANTIC_SIMILARITY_THRESHOLD"]
    return cfg


def get_context_enrichment_config() -> Dict[str, Any]:
    """Return context enrichment configuration from environment.

    Defaults to disabled to preserve performance and ensure that tests for
    backward-compat behavior see enrichment turned off unless explicitly
    enabled via RAG_ENABLE_CONTEXT_ENRICHMENT.
    """
    enabled = str(os.environ.get("RAG_ENABLE_CONTEXT_ENRICHMENT", "false")).lower() in TRUE_SET
    return {"enabled": enabled}


# Embedding model registry (simple in-memory mapping for tests)
EMBEDDING_MODEL_REGISTRY: Dict[str, str] = {}

# Configuration des embeddings
# ENTERPRISE OPTIMIZATION: Ultra-fast model for sub-2s response times
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 10x faster than mpnet-base-v2


def register_embedding_model(domain: str, model_name: str) -> None:
    """Register an embedding model for a domain."""
    if not domain:
        raise ValueError("domain is required")
    EMBEDDING_MODEL_REGISTRY[domain.lower()] = model_name


def get_embedding_model_for_domain(domain: str) -> str:
    """Get embedding model for domain, falling back to default."""
    if not domain:
        return EMBEDDING_MODEL
    return EMBEDDING_MODEL_REGISTRY.get(domain.lower(), EMBEDDING_MODEL)


def get_all_embedding_models() -> Dict[str, str]:
    """Return a copy of the current embedding model registry."""
    return dict(EMBEDDING_MODEL_REGISTRY)


def get_late_chunking_config() -> Dict[str, Any]:
    """Config for late chunking tests (from env, with sane defaults)."""
    pooling = os.environ.get("RAG_LATE_CHUNKING_POOLING", "mean").lower()
    if pooling not in {"mean", "max", "attn"}:
        pooling = "mean"
    try:
        context_window = int(os.environ.get("RAG_SENTENCE_CONTEXT_WINDOW", "1"))
    except ValueError:
        context_window = 1
    return {"pooling": pooling, "sentence_context_window": max(0, context_window)}
