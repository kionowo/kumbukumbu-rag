"""Integration tests for RAG workflow components."""

import pytest

from kumbukumbu_rag import (
    ChunkingSettings,
    DocumentInput,
    EmbeddingConfig,
    RAGService,
    RAGServiceConfig,
    VectorStoreBackend,
    VectorStoreConfig,
)


@pytest.mark.integration
# The vector store's width comes from the provider, never written again here.
# It was `dimension=1536` in thirteen places — OpenAI's width — so a run with
# the local model built 384-wide vectors for a 1536-wide store and every one of
# these tests failed on the mismatch. One value, one source.


class TestRAGWorkflow:
    """Test complete RAG workflow."""

    @pytest.mark.asyncio
    async def test_ingestion_and_retrieval(self, embedding_backend, sample_documents):
        """Test document ingestion and retrieval workflow."""
        config = RAGServiceConfig(
            chunking=ChunkingSettings(strategy="sentence", min_chunk_size=50, max_chunk_size=200, overlap=10),
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # Ingest documents
        await rag.ingest([DocumentInput(**doc) for doc in sample_documents])

        # Query
        results = await rag.query("RAG system", k=3)

        assert len(results) > 0
        assert all(hasattr(r, "text") for r in results)
        assert all(hasattr(r, "score") for r in results)
        assert all(0 <= r.score <= 1 for r in results)

    @pytest.mark.asyncio
    async def test_multiple_ingestions(self, embedding_backend):
        """Test multiple document ingestions."""
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # First batch
        batch1 = [DocumentInput(id=f"doc-{i}", text=f"Document {i} about machine learning") for i in range(5)]
        await rag.ingest(batch1)

        # Second batch
        batch2 = [DocumentInput(id=f"doc-{i+5}", text=f"Document {i+5} about neural networks") for i in range(5)]
        await rag.ingest(batch2)

        # Query should find results from both batches
        results = await rag.query("machine learning", k=5)
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_query_with_filters(self, embedding_backend, sample_documents):
        """Test query with metadata filtering."""
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # Ingest documents
        await rag.ingest([DocumentInput(**doc) for doc in sample_documents])

        # Query with filters
        results = await rag.query("system", k=5, filters={"type": "introduction"})

        # Should filter results
        assert all(r.metadata.get("type") == "introduction" for r in results)

    @pytest.mark.asyncio
    async def test_chunking_strategies(self, embedding_backend):
        """Test different chunking strategies."""
        text = "Sentence one. Sentence two. Sentence three. Sentence four."

        strategies = ["fixed", "sentence", "paragraph"]
        results = {}

        for strategy in strategies:
            config = RAGServiceConfig(
                chunking=ChunkingSettings(strategy=strategy, min_chunk_size=10, max_chunk_size=100, overlap=5),
                vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
            )

            rag = RAGService(config, embedding_backend=embedding_backend)

            await rag.ingest([DocumentInput(id="doc-1", text=text)])
            results_list = await rag.query("sentence", k=10)

            results[strategy] = len(results_list)

        # Different strategies should produce results
        for strategy, count in results.items():
            assert count > 0, f"Strategy {strategy} produced no results"


@pytest.mark.integration
class TestRAGComponentInteraction:
    """Test interactions between RAG components."""

    @pytest.mark.asyncio
    async def test_embedding_chunking_integration(self, embedding_backend):
        """Test embedding generation for chunked documents."""
        config = RAGServiceConfig(
            chunking=ChunkingSettings(strategy="sentence", min_chunk_size=50, max_chunk_size=100, overlap=10),
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        doc = DocumentInput(
            id="test",
            text="This is a test. It has multiple sentences. Each will be embedded.",
        )

        await rag.ingest([doc])
        results = await rag.query("test", k=5)

        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_metadata_preservation(self, embedding_backend):
        """Test metadata preservation through pipeline."""
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        metadata = {"source": "test_source", "category": "test_category", "version": 1}
        doc = DocumentInput(id="doc-1", text="Test document", metadata=metadata)

        await rag.ingest([doc])
        results = await rag.query("document", k=5)

        assert len(results) > 0
        # Check if metadata is in the results
        for result in results:
            assert "source" in result.metadata or "category" in result.metadata


@pytest.mark.integration
class TestRAGServiceConfiguration:
    """Test RAGService with various configurations."""

    @pytest.mark.asyncio
    async def test_minimal_configuration(self, embedding_backend):
        """Test RAGService with minimal configuration."""
        config = RAGServiceConfig()
        rag = RAGService(config, embedding_backend=embedding_backend)

        assert rag is not None

    @pytest.mark.asyncio
    async def test_custom_configuration(self, embedding_backend):
        """Test RAGService with fully customized configuration."""
        config = RAGServiceConfig(
            chunking=ChunkingSettings(strategy="fixed", min_chunk_size=150, max_chunk_size=600, overlap=30),
            embedding=EmbeddingConfig(dims=8),
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims, metric="cosine"
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)
        assert rag is not None

        # Test it works
        doc = DocumentInput(id="test", text="Test text for chunking")
        await rag.ingest([doc])
        results = await rag.query("test", k=5)
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_configuration_with_reranking(self, embedding_backend):
        """Test configuration with reranking enabled."""
        from kumbukumbu_rag import QueryConfig

        config = RAGServiceConfig(
            query=QueryConfig(default_k=10, enable_rerank=True, score_threshold=0.3),
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)
        assert rag is not None


@pytest.mark.integration
class TestRAGMetadataRoundTrip:
    """Test metadata round-trip through ingest and query."""

    @pytest.mark.asyncio
    async def test_metadata_survives_roundtrip(self, embedding_backend):
        """Metadata stored during ingestion should be accessible in query results."""
        config = RAGServiceConfig(
            chunking=ChunkingSettings(strategy="sentence", min_chunk_size=10, max_chunk_size=500, overlap=5),
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        metadata = {"source": "test_file", "category": "demo", "priority": 1}
        doc = DocumentInput(id="meta-doc", text="Metadata round trip test document.", metadata=metadata)

        await rag.ingest([doc])
        results = await rag.query("metadata round trip", k=3)

        assert len(results) > 0
        result = results[0]
        # Payload must be a dict (not a string)
        assert isinstance(result.metadata, dict), f"Expected dict metadata, got {type(result.metadata)}"
        assert result.metadata.get("source") == "test_file"
        assert result.metadata.get("category") == "demo"

    @pytest.mark.asyncio
    async def test_query_payload_normalization_string(self, embedding_backend):
        """QueryEngine should safely handle non-dict payloads without crashing."""
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        doc = DocumentInput(id="norm-doc", text="Payload normalization test.")
        await rag.ingest([doc])

        # Should not raise even if underlying store returns unexpected payload types
        results = await rag.query("normalization", k=3)
        assert all(isinstance(r.metadata, dict) for r in results)


@pytest.mark.integration
@pytest.mark.slow
class TestRAGPerformance:
    """Test RAG performance with realistic data."""

    @pytest.mark.asyncio
    async def test_large_document_batch(self, embedding_backend):
        """Test ingestion and retrieval with large document batch."""
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # Create 100 documents
        docs = [
            DocumentInput(
                id=f"doc-{i}",
                text=f"This is document {i} with unique content about topic {i % 10}",
                metadata={"category": f"cat-{i % 5}", "index": i},
            )
            for i in range(100)
        ]

        await rag.ingest(docs)

        # Query should work efficiently
        results = await rag.query("document unique content", k=10)
        assert len(results) > 0
        assert len(results) <= 10

    @pytest.mark.asyncio
    async def test_query_result_ranking(self, embedding_backend, sample_documents):
        """Test that query results are properly ranked."""
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=embedding_backend.dims),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        await rag.ingest([DocumentInput(**doc) for doc in sample_documents])

        results = await rag.query("RAG system", k=5)

        # Results should be ordered by relevance (descending scores)
        if len(results) > 1:
            for i in range(len(results) - 1):
                # Scores should be monotonically decreasing or equal
                assert results[i].score >= results[i + 1].score
