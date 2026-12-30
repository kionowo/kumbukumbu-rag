"""
Kumbukumbu RAG - Retrieval-Augmented Generation for Python.

A high-performance RAG system with Rust core and Python bindings.
"""

__version__ = "0.1.0"

try:
    # Low-level Rust extension module built with PyO3.
    from kumbukumbu_rag import kumbukumbu_rag as _core

    __rust_version__ = _core.__version__

    # Re-export core classes for convenient access from Python.
    Chunk = _core.Chunk
    Chunker = _core.Chunker
    SearchResult = _core.SearchResult
    VectorStore = _core.VectorStore
    EmbeddingProvider = _core.EmbeddingProvider
    Cache = _core.Cache
    CacheMetrics = _core.CacheMetrics
    KumbukumbuError = _core.KumbukumbuError
except ImportError:  # pragma: no cover - extension may not be built in some environments
    _core = None
    __rust_version__ = None
    Chunk = None
    Chunker = None
    SearchResult = None
    VectorStore = None
    EmbeddingProvider = None
    Cache = None
    CacheMetrics = None
    KumbukumbuError = None

from .rag.enterprise_cache import EnterpriseCache

# High-level Python API wrapping the Rust core.
from .rag_service import (
    ChunkingSettings,
    DocumentInput,
    DocumentProcessor,
    EmbeddingConfig,
    QueryConfig,
    QueryEngine,
    QueryResult,
    RAGService,
    RAGServiceConfig,
    RAGServiceError,
    VectorStoreAdapter,
    VectorStoreBackend,
    VectorStoreConfig,
)

__all__ = [
    "__version__",
    "__rust_version__",
    "Chunk",
    "Chunker",
    "SearchResult",
    "VectorStore",
    "EmbeddingProvider",
    "Cache",
    "CacheMetrics",
    "KumbukumbuError",
    # High-level API
    "ChunkingSettings",
    "EmbeddingConfig",
    "VectorStoreBackend",
    "VectorStoreConfig",
    "QueryConfig",
    "RAGServiceConfig",
    "DocumentInput",
    "QueryResult",
    "VectorStoreAdapter",
    "DocumentProcessor",
    "QueryEngine",
    "RAGService",
    "RAGServiceError",
    "EnterpriseCache",
]
