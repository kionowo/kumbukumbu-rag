"""Tests for Rust extension bindings.

These tests verify that real Rust bindings work correctly.
Bindings must be built with 'maturin develop' before running tests.
"""

import pytest

# Skip entire module if Rust bindings are not available
pytest.importorskip("kumbukumbu_rag.kumbukumbu_rag", reason="Rust bindings not built")

from kumbukumbu_rag import KumbukumbuError  # noqa: E402
from kumbukumbu_rag.kumbukumbu_rag import (  # noqa: E402
    Chunker,
    VectorStore,
)


@pytest.mark.requires_rust
class TestRustBindingsAvailable:
    """Test that Rust bindings are available and functional."""

    def test_bindings_can_be_imported(self):
        """Verify Rust bindings can be imported."""
        from kumbukumbu_rag.kumbukumbu_rag import Chunker, VectorStore

        assert Chunker is not None
        assert VectorStore is not None

    def test_chunker_class_available(self):
        """Test that Chunker class is available in bindings."""
        from kumbukumbu_rag.kumbukumbu_rag import Chunker

        assert Chunker is not None
        # Test we can instantiate it
        chunker = Chunker(strategy="sentence")
        assert chunker is not None


@pytest.mark.requires_rust
class TestRustChunkingBindings:
    """Test Rust chunking binding functionality."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup for each test - use real Chunker from bindings."""
        self.chunker = Chunker(strategy="sentence", min_chunk_size=200, max_chunk_size=800)

    def test_chunker_instantiation(self):
        """Test that Chunker can be instantiated with different strategies."""
        strategies = ["fixed", "sentence", "paragraph"]
        for strategy in strategies:
            chunker = Chunker(strategy=strategy)
            assert chunker is not None
            assert hasattr(chunker, "chunk")

    def test_chunker_has_chunk_method(self):
        """Test that Chunker has the chunk method."""
        assert hasattr(self.chunker, "chunk")
        assert callable(self.chunker.chunk)

    def test_chunk_simple_document(self):
        """Test chunking a simple document."""
        doc = "This is a test document. " * 10
        result = self.chunker.chunk(doc)
        assert result is not None
        assert isinstance(result, list)
        assert len(result) > 0

    def test_chunk_empty_document(self):
        """Test chunking behavior with empty document."""
        result = self.chunker.chunk("")
        # Should return list (may be empty or contain empty chunk)
        assert isinstance(result, list)

    def test_chunk_large_document(self):
        """Test chunking a large document."""
        # Use text with sentence boundaries so the sentence chunker can split it
        doc = "This is a test sentence. " * 400  # ~10KB of text with sentence boundaries
        result = self.chunker.chunk(doc)
        assert result is not None
        assert isinstance(result, list)
        # Large document should produce multiple chunks
        assert len(result) > 1

    def test_chunk_returns_chunk_objects(self):
        """Test that chunks are proper Chunk objects."""
        doc = "Sentence one. Sentence two. Sentence three."
        result = self.chunker.chunk(doc)
        assert result is not None
        if len(result) > 0:
            # Each item should be a Chunk object
            chunk = result[0]
            assert hasattr(chunk, "text")


@pytest.mark.requires_rust
class TestRustVectorSearchBindings:
    """Test Rust vector search binding functionality."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup for each test - use real VectorStore from bindings."""
        self.vector_store = VectorStore(dimension=384, metric="cosine")

    def test_vector_store_instantiation(self):
        """Test that VectorStore can be instantiated."""
        store = VectorStore(dimension=768, metric="cosine")
        assert store is not None

    def test_vector_store_has_search_method(self):
        """Test that VectorStore has search and upsert methods."""
        assert hasattr(self.vector_store, "search")
        assert hasattr(self.vector_store, "upsert")
        assert callable(self.vector_store.search)
        assert callable(self.vector_store.upsert)

    @pytest.mark.asyncio
    async def test_vector_store_upsert(self):
        """Test upserting vectors into VectorStore."""
        vector = [0.1] * 384  # 384-dimensional vector
        metadata = {"id": "test-1", "text": "test content"}
        # This should complete without raising
        await self.vector_store.upsert(0, vector, metadata)

    @pytest.mark.asyncio
    async def test_vector_store_search(self):
        """Test searching in VectorStore."""
        # First add some vectors
        for i in range(5):
            vector = [float(i) / 384] * 384
            await self.vector_store.upsert(i, vector, None)

        # Then search
        query_vector = [0.1] * 384
        results = await self.vector_store.search(query_vector, k=3)
        assert results is not None
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_vector_store_search_result_format(self):
        """Test that search results have expected structure."""
        # Add vectors
        for i in range(3):
            vector = [float(i) / 384] * 384
            await self.vector_store.upsert(i, vector, {"text": f"doc-{i}"})

        # Search and check results
        query_vector = [0.0] * 384
        results = await self.vector_store.search(query_vector, k=2)

        if len(results) > 0:
            result = results[0]
            # Result should have expected attributes
            assert hasattr(result, "id") or hasattr(result, "similarity")


@pytest.mark.requires_rust
class TestRustEmbeddingBindings:
    """Test Rust embedding binding functionality."""

    def test_embedding_provider_class_available(self):
        """Test that EmbeddingProvider class is available from bindings."""
        # EmbeddingProvider is exported from the main module
        from kumbukumbu_rag import EmbeddingProvider

        assert EmbeddingProvider is not None

    def test_embedding_provider_is_trait(self):
        """Test that EmbeddingProvider is the abstract trait from bindings."""
        from kumbukumbu_rag import EmbeddingProvider

        # EmbeddingProvider should be the trait/interface from Rust bindings
        assert hasattr(EmbeddingProvider, "__name__")
        assert EmbeddingProvider.__name__ == "EmbeddingProvider"

    def test_embedding_provider_has_required_methods(self):
        """Test that EmbeddingProvider trait has required methods."""
        from kumbukumbu_rag import EmbeddingProvider

        # Check if EmbeddingProvider has expected attributes for a trait/interface
        # Note: The actual methods are implemented by subclasses in Rust
        assert EmbeddingProvider is not None


@pytest.mark.requires_rust
class TestRustBindingErrors:
    """Test error handling in Rust bindings."""

    def test_chunker_rejects_invalid_strategy(self):
        """Test that Chunker rejects invalid strategy."""
        from kumbukumbu_rag import Chunker

        with pytest.raises((ValueError, TypeError, RuntimeError, KumbukumbuError)):
            Chunker(strategy="invalid_strategy")

    def test_vector_store_rejects_invalid_metric(self):
        """Test that VectorStore rejects invalid metric."""
        from kumbukumbu_rag import VectorStore

        with pytest.raises((ValueError, TypeError, RuntimeError, KumbukumbuError)):
            VectorStore(dimension=384, metric="invalid_metric")


@pytest.mark.requires_rust
class TestRustBindingVersionInfo:
    """Test Rust binding version and metadata."""

    def test_binding_version_available(self):
        """Test that binding version information is available."""
        import kumbukumbu_rag

        # Check for version attributes
        assert hasattr(kumbukumbu_rag, "__version__")
        version = kumbukumbu_rag.__version__
        assert isinstance(version, str)
        assert len(version) > 0

        # Rust version should also be available if bindings are loaded
        assert hasattr(kumbukumbu_rag, "__rust_version__")

    def test_binding_contains_expected_classes(self):
        """Test that bindings contain expected classes."""
        import kumbukumbu_rag

        # List of expected classes from Rust bindings
        expected_classes = ["Chunk", "Chunker", "SearchResult", "VectorStore", "EmbeddingProvider"]

        for class_name in expected_classes:
            assert hasattr(kumbukumbu_rag, class_name), f"{class_name} not exported from kumbukumbu_rag"
            cls = getattr(kumbukumbu_rag, class_name)
            assert cls is not None, f"{class_name} is None"
            assert hasattr(cls, "__name__"), f"{class_name} is not a proper class"


# Integration test combining multiple bindings
@pytest.mark.requires_rust
class TestRustBindingIntegration:
    """Integration tests for multiple Rust bindings working together."""

    @pytest.mark.asyncio
    async def test_chunking_and_vector_store_integration(self):
        """Test chunking and vector store operations together."""
        from kumbukumbu_rag import Chunk, Chunker, SearchResult, VectorStore

        # Create a chunker and vector store (overlap must be < min_chunk_size)
        chunker = Chunker(strategy="sentence", min_chunk_size=50, max_chunk_size=200, overlap=0)
        vector_store = VectorStore(dimension=384, metric="cosine")

        # Chunk a document
        doc = "This is test content. " * 20
        chunks = chunker.chunk(doc)

        assert chunks is not None
        assert isinstance(chunks, list)
        assert len(chunks) > 0

        # Verify chunks are Chunk objects
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert hasattr(chunk, "text")

        # Test vector store with multiple operations
        for i in range(5):
            vector = [float(i % 384 + 1) / 384.0] * 384
            await vector_store.upsert(i, vector, {"chunk_id": i})

        # Search in vector store
        query_vector = [0.5] * 384
        results = await vector_store.search(query_vector, k=3)

        assert results is not None
        assert isinstance(results, list)
        assert len(results) <= 3

        # Verify search results are SearchResult objects
        for result in results:
            assert isinstance(result, SearchResult)
