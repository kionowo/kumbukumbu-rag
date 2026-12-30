"""Shared pytest configuration and fixtures for all tests."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Generator, List

import pytest

# ============================================================================
# Sample Data Fixtures
# ============================================================================


@pytest.fixture
def sample_documents() -> List[Dict[str, Any]]:
    """Sample documents for testing."""
    return [
        {
            "id": "doc-1",
            "text": "Kumbukumbu is a fast RAG system with Rust core and Python bindings.",
            "metadata": {"source": "docs", "type": "introduction"},
        },
        {
            "id": "doc-2",
            "text": (
                "The chunking module supports multiple strategies: fixed size, sentence-based, "
                "paragraph-based, semantic, and hierarchical chunking."
            ),
            "metadata": {"source": "docs", "type": "feature"},
        },
        {
            "id": "doc-3",
            "text": (
                "Vector search includes cosine similarity, dot product, L2, and L2-squared distance metrics. "
                "Maximum Marginal Relevance (MMR) reranking improves result diversity."
            ),
            "metadata": {"source": "docs", "type": "feature"},
        },
        {
            "id": "doc-4",
            "text": (
                "Embeddings are generated using OpenAI's API. Local models via Candle are supported "
                "with CPU and GPU backends."
            ),
            "metadata": {"source": "docs", "type": "feature"},
        },
        {
            "id": "doc-5",
            "text": (
                "The multi-level cache system consists of L1 (LRU in-memory) and L2 (Redis). "
                "Query and result caching significantly improves performance."
            ),
            "metadata": {"source": "docs", "type": "feature"},
        },
    ]


@pytest.fixture
def long_text() -> str:
    """Long text for testing chunking strategies."""
    return """
    Kumbukumbu is a high-performance Retrieval-Augmented Generation (RAG) system built with Rust and Python.
    It provides fast, efficient document retrieval and embedding generation.

    The system architecture consists of several key components:

    1. Chunking Module - Breaks documents into manageable pieces using multiple strategies.
    2. Vector Store - Stores and retrieves embeddings using efficient similarity search.
    3. Embedding Provider - Generates embeddings using OpenAI API or local models.
    4. Caching System - Multi-level cache (L1 LRU + L2 Redis) for performance optimization.

    Each component is thoroughly tested and optimized for high throughput.
    The Python API provides easy integration while the Rust core ensures speed and reliability.

    Performance benchmarks show consistent sub-millisecond latency for retrieval operations.
    The system can handle millions of documents with minimal memory overhead.

    Key features include:
    - Multiple chunking strategies (fixed, sentence, paragraph, semantic, hierarchical)
    - Hybrid search combining vector similarity and BM25 ranking
    - MMR reranking for diversity-aware results
    - Multi-level caching for query and result caching
    - Async API for non-blocking operations
    - Full Python type hints for IDE integration

    The system is production-ready and used in various enterprise applications.
    It scales horizontally across multiple machines and supports distributed deployments.
    """


@pytest.fixture
def sample_texts() -> List[str]:
    """Sample texts for embedding tests."""
    return [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Python is a popular programming language for data science.",
        "Neural networks are inspired by biological neurons.",
        "Cloud computing provides on-demand compute resources.",
    ]


@pytest.fixture
def sample_vectors() -> List[List[float]]:
    """Sample vectors for vector store tests."""
    return [
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4, 0.5, 0.6],
        [0.3, 0.4, 0.5, 0.6, 0.7],
        [0.4, 0.5, 0.6, 0.7, 0.8],
        [0.5, 0.6, 0.7, 0.8, 0.9],
    ]


@pytest.fixture
def query_vector() -> List[float]:
    """Query vector for search tests."""
    return [0.15, 0.25, 0.35, 0.45, 0.55]


# ============================================================================
# Rust Bindings - Optional (skip tests that need them if unavailable)
# ============================================================================
# Tests that need Rust bindings are marked with @pytest.mark.requires_rust
# and will be skipped automatically when bindings are not built.
# Build bindings with: maturin develop

_RUST_AVAILABLE = False
try:
    from kumbukumbu_rag.kumbukumbu_rag import (
        Chunk,
        Chunker,
        EmbeddingProvider,
        SearchResult,
        VectorStore,
    )

    _RUST_AVAILABLE = True
except ImportError:
    Chunk = None  # type: ignore[assignment,misc]
    Chunker = None  # type: ignore[assignment,misc]
    SearchResult = None  # type: ignore[assignment,misc]
    VectorStore = None  # type: ignore[assignment,misc]
    EmbeddingProvider = None  # type: ignore[assignment,misc]

# ============================================================================
# Rust Bindings Fixtures
# ============================================================================

_requires_rust = pytest.mark.skipif(
    not _RUST_AVAILABLE,
    reason="Rust bindings not available (run: maturin develop)",
)


@pytest.fixture
def chunker():
    """Provide a real Rust Chunker instance."""
    pytest.importorskip("kumbukumbu_rag.kumbukumbu_rag", reason="Rust bindings not built")
    return Chunker(strategy="sentence", min_chunk_size=200, max_chunk_size=800, overlap=50, similarity_threshold=0.7)


@pytest.fixture
def vector_store():
    """Provide a real Rust VectorStore instance."""
    pytest.importorskip("kumbukumbu_rag.kumbukumbu_rag", reason="Rust bindings not built")
    return VectorStore(dimension=384, metric="cosine")


# ============================================================================
# Embedding Backend Fixture
# ============================================================================


@pytest.fixture
def embedding_backend() -> "EmbeddingProvider":
    """Provide a real Rust-backed embedding provider using OpenAI API or local model.

    This fixture validates required environment variables and fails fast with
    clear error messages if configuration is missing.

    Environment Variables
    ----------------------
    OPENAI_API_KEY : str, required unless LOCAL_EMBEDDING_MODEL_PATH is set
        OpenAI API key for accessing text-embedding-3-small model.
        Format: sk_test_... or sk_live_...

    LOCAL_EMBEDDING_MODEL_PATH : str, optional
        Path to local embedding model (for air-gapped environments).
        When set, uses local model instead of OpenAI API.

    Returns
    -------
    EmbeddingProvider
        Configured with OpenAI text-embedding-3-small (1536 dims), or the local
        ONNX model in LOCAL_EMBEDDING_MODEL_PATH (384 dims for all-MiniLM-L6-v2;
        LOCAL_EMBEDDING_DIMS overrides it for another model).

    Raises
    ------
    RuntimeError
        If neither OPENAI_API_KEY nor LOCAL_EMBEDDING_MODEL_PATH is configured.
        Provides clear guidance on setting up environment variables.

    Examples
    --------
    Run tests with OpenAI embeddings:
    ```bash
    export OPENAI_API_KEY=sk_test_abc123
    pytest python/tests/ -m requires_openai
    ```

    Run tests with local model:
    ```bash
    export LOCAL_EMBEDDING_MODEL_PATH=/path/to/model
    pytest python/tests/
    ```
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    local_model_path = os.environ.get("LOCAL_EMBEDDING_MODEL_PATH")

    if not api_key and not local_model_path:
        pytest.skip(
            "\n"
            "No embedding provider configured. Please set one of:\n"
            "\n"
            "Option 1: Use OpenAI API (Recommended for CI/CD)\n"
            "  export OPENAI_API_KEY=sk_test_...\n"
            "  pytest python/tests/ -m requires_openai\n"
            "\n"
            "Option 2: Use local embedding model (Air-gapped environments)\n"
            "  export LOCAL_EMBEDDING_MODEL_PATH=/path/to/model   # holds\n"
            "      model.onnx and tokenizer.json\n"
            "  export LOCAL_EMBEDDING_DIMS=384                    # 384 for\n"
            "      all-MiniLM-L6-v2; set it to match another model\n"
            "  export ORT_DYLIB_PATH=/path/to/libonnxruntime.so   # 1.25 or\n"
            "      LATER. Against 1.23 the loader deadlocks while building the\n"
            "      session, before it reads the model, instead of reporting a\n"
            "      version it cannot use: the process sits at 0 %% CPU and never\n"
            "      finishes starting.\n"
            "  pytest python/tests/\n"
            "\n"
            "To obtain an OpenAI API key:\n"
            "  1. Visit https://platform.openai.com/api-keys\n"
            "  2. Create a new API key\n"
            "  3. Copy the key and set it as OPENAI_API_KEY\n"
            "\n"
            "Cost: ~$0.02 per 1M tokens (typical test suite <$1)\n"
        )

    if local_model_path:
        # Use local model for air-gapped environments
        import pathlib

        model_path = pathlib.Path(local_model_path)
        if not model_path.exists():
            raise RuntimeError(
                f"LOCAL_EMBEDDING_MODEL_PATH points to non-existent path: {local_model_path}\n"
                f"Please verify the path exists and is accessible."
            )

        # `EmbeddingProvider(...)` builds an OpenAI client whatever it is given.
        # This branch used to call it with an empty base_url and the model
        # directory in the `model` field, so an air-gapped run issued an HTTP
        # request against nothing and failed with "builder error". The engine
        # has had a local ONNX provider all along; `local()` reaches it.
        dims = int(os.environ.get("LOCAL_EMBEDDING_DIMS", "384"))
        return EmbeddingProvider.local(str(model_path), dims=dims)

    # Use OpenAI API
    return EmbeddingProvider(
        base_url="https://api.openai.com",
        model="text-embedding-3-small",
        api_key=api_key,
        dims=1536,
    )


# ============================================================================
# Temporary Directory Fixture
# ============================================================================


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def data_dir(temp_dir: Path) -> Path:
    """Create data directory with sample files."""
    data_path = temp_dir / "data"
    data_path.mkdir(exist_ok=True)

    # Create sample document files
    (data_path / "doc1.txt").write_text("Sample document 1 with some content.", encoding="utf-8")
    (data_path / "doc2.txt").write_text("Sample document 2 with different content.", encoding="utf-8")
    (data_path / "doc3.json").write_text(json.dumps({"title": "Doc 3", "content": "JSON document"}), encoding="utf-8")

    return data_path


# ============================================================================
# Environment Fixtures
# ============================================================================


@pytest.fixture
def clean_env() -> Generator[None, None, None]:
    """Provide clean environment variables for testing."""
    original_env = dict(os.environ)
    # Clear RAG-related env vars
    for key in list(os.environ.keys()):
        if "KUMBUKUMBU" in key or "RAG" in key:
            del os.environ[key]

    yield

    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


# ============================================================================
# Pytest Hooks
# ============================================================================


def pytest_configure(config):
    """Configure pytest plugins and options."""
    # Ensure coverage is only reported for source code
    if hasattr(config, "_cov"):
        config._cov.cov_controller.cov_conf.source = ["python/src/kumbukumbu_rag"]


def pytest_collection_modifyitems(config, items):
    """Add markers to tests based on file paths and names."""
    for item in items:
        # Add unit marker
        if "tests/unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        # Add integration marker
        elif "tests/integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        # Add e2e marker
        elif "tests/e2e" in str(item.fspath):
            item.add_marker(pytest.mark.e2e)
        # Add benchmark marker
        if "benchmark" in item.name:
            item.add_marker(pytest.mark.benchmark)
        # Add memory marker
        if "memory" in item.name:
            item.add_marker(pytest.mark.memory)
        # Add slow marker
        if "slow" in item.name:
            item.add_marker(pytest.mark.slow)
        # Auto-skip requires_rust tests when Rust bindings unavailable
        if not _RUST_AVAILABLE and "requires_rust" in [m.name for m in item.iter_markers()]:
            item.add_marker(pytest.mark.skip(reason="Rust bindings not available"))
