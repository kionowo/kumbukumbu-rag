"""
RAG configuration — re-exports from ``runtime_config`` and ``path_config``.

This module is kept for backward compatibility. New code should import
directly from ``runtime_config`` (env-var getters, embedding model registry)
or ``path_config`` (path templates, constants, directory helpers).
"""

# --- path_config exports (path templates, constants, directory helpers) ---
from .path_config import (  # noqa: F401
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_DOMAINS,
    DOMAIN_CONFIG,
    LEGACY_NEW_DOCUMENTS_PATH,
    LEGACY_RAG_DATA_PATH,
    RERANK_K,
    SEARCH_K,
    USE_RERANKING,
    ensure_rag_directories,
    find_documents_in_legacy_paths,
    get_default_rag_path,
    get_documents_path,
    get_domain_config,
    get_new_documents_path,
    get_rag_data_path,
    get_vectorstore_path,
)

# --- runtime_config exports (env-var getters, embedding model registry) ---
from .runtime_config import (  # noqa: F401
    DEFAULTS,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_REGISTRY,
    TRUE_SET,
    get_all_embedding_models,
    get_context_enrichment_config,
    get_embedding_model_for_domain,
    get_late_chunking_config,
    get_rag_config,
    register_embedding_model,
)
