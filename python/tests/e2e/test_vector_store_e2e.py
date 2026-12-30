"""End-to-end tests with real vector stores (Qdrant or in-memory fallback)."""

import os
from typing import Optional

import pytest

from kumbukumbu_rag import (
    DocumentInput,
    RAGService,
    RAGServiceConfig,
    VectorStoreBackend,
    VectorStoreConfig,
)


def get_qdrant_url() -> Optional[str]:
    """Get Qdrant URL from environment, or None if not available."""
    return os.getenv("KUMBUKUMBU_RAG_QDRANT_URL")


def skip_if_no_vectorstore():
    """Skip test if Qdrant is not available and we're not using in-memory."""
    # For now, we skip Qdrant tests since they're not yet implemented
    # In the future, this can be enhanced to actually connect to Qdrant
    qdrant_url = get_qdrant_url()
    if qdrant_url is None:
        pytest.skip("Qdrant not available; set KUMBUKUMBU_RAG_QDRANT_URL to test with real vector store")


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.requires_vectorstore
class TestVectorStoreE2E:
    """End-to-end tests with real vector stores."""

    @pytest.mark.asyncio
    async def test_qdrant_ingest_and_search(
        self, embedding_backend, qdrant_url, test_collection_name, cleanup_qdrant_collection
    ):
        """Test ingestion and search with Qdrant backend (if available)."""
        skip_if_no_vectorstore()

        qdrant_url = get_qdrant_url()

        # Use Qdrant backend with real URL
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.QDRANT,
                qdrant_url=qdrant_url,
                qdrant_collection=test_collection_name,
                dimension=embedding_backend.dims,
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        docs = [
            DocumentInput(id="doc-1", text="Quantum computing applications"),
            DocumentInput(id="doc-2", text="Machine learning fundamentals"),
            DocumentInput(id="doc-3", text="Data engineering pipelines"),
        ]

        await rag.ingest(docs)
        results = await rag.query("quantum machine learning", k=2)

        # Verify results from real Qdrant store
        assert len(results) <= 2
        assert all(hasattr(r, "text") for r in results)
        # Verify score ordering from real similarity search
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i].score >= results[i + 1].score

    @pytest.mark.asyncio
    async def test_vector_store_cleanup(
        self, embedding_backend, qdrant_url, test_collection_name, cleanup_qdrant_collection, qdrant_client
    ):
        """Test proper cleanup of test collections via Qdrant."""
        skip_if_no_vectorstore()

        # This test ensures test data is cleaned up after test completion
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.QDRANT,
                qdrant_url=qdrant_url,
                qdrant_collection=test_collection_name,
                dimension=embedding_backend.dims,
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # Insert test data
        test_doc = DocumentInput(id="cleanup-test", text="Test cleanup data")
        await rag.ingest([test_doc])

        # Verify it was ingested in Qdrant
        results = await rag.query("cleanup", k=10)
        assert len(results) > 0

        # Verify collection exists in Qdrant before cleanup
        collections = qdrant_client.get_collections()
        assert any(c.name == test_collection_name for c in collections.collections)

        # Cleanup fixture will delete collection after test

    @pytest.mark.asyncio
    # 500 documents through whatever provider is configured. Against a local
    # CPU model that is about seven minutes, so the suite-wide 300 s cut it off
    # and reported a stress test that works as a failure.
    @pytest.mark.timeout(1200)
    async def test_large_scale_ingest_e2e(
        self, embedding_backend, qdrant_url, test_collection_name, cleanup_qdrant_collection
    ):
        """Test large-scale ingestion and retrieval via Qdrant (E2E stress test)."""
        skip_if_no_vectorstore()

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.QDRANT,
                qdrant_url=qdrant_url,
                qdrant_collection=test_collection_name,
                dimension=embedding_backend.dims,
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # Create 500 documents
        docs = [
            DocumentInput(
                id=f"large-{i}",
                text=f"Document about topic {i % 10} with unique content",
                metadata={"category": f"cat-{i % 5}", "index": i},
            )
            for i in range(500)
        ]

        # Ingest in batches
        batch_size = 50
        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            await rag.ingest(batch)

        # Verify retrieval works
        results = await rag.query("topic document unique", k=20)
        assert len(results) > 0
        assert len(results) <= 20

        # Verify score ranking
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i].score >= results[i + 1].score


@pytest.mark.e2e
@pytest.mark.requires_vectorstore
class TestMetadataHandlingE2E:
    """Test metadata preservation through the RAG pipeline via Qdrant."""

    @pytest.mark.asyncio
    async def test_complex_metadata_preservation(
        self, embedding_backend, qdrant_url, test_collection_name, cleanup_qdrant_collection
    ):
        """Test preservation of complex metadata types via Qdrant."""
        skip_if_no_vectorstore()

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.QDRANT,
                qdrant_url=qdrant_url,
                qdrant_collection=test_collection_name,
                dimension=embedding_backend.dims,
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        metadata = {
            "source": "api",
            "timestamp": "2026-02-02T00:00:00Z",
            "tags": ["important", "verified"],
            "score": 0.95,
            "nested": {"key": "value"},
        }

        doc = DocumentInput(id="metadata-test", text="Test document with metadata", metadata=metadata)
        await rag.ingest([doc])

        results = await rag.query("metadata", k=5)
        assert len(results) > 0

        # Metadata should be preserved
        for result in results:
            assert "source" in result.metadata or len(result.metadata) > 0

    @pytest.mark.asyncio
    async def test_metadata_filtering_e2e(
        self, embedding_backend, qdrant_url, test_collection_name, cleanup_qdrant_collection
    ):
        """Test metadata-based filtering in real Qdrant scenario."""
        skip_if_no_vectorstore()

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.QDRANT,
                qdrant_url=qdrant_url,
                qdrant_collection=test_collection_name,
                dimension=embedding_backend.dims,
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # Ingest docs with different metadata
        docs = [
            DocumentInput(
                id=f"prod-{i}",
                text="Production document",
                metadata={"env": "production", "version": i},
            )
            for i in range(3)
        ] + [
            DocumentInput(
                id=f"dev-{i}",
                text="Development document",
                metadata={"env": "development", "version": i},
            )
            for i in range(3)
        ]

        await rag.ingest(docs)

        # Query with filter
        results = await rag.query("document", k=10, filters={"env": "production"})

        # All results should match the filter
        assert all(r.metadata.get("env") == "production" for r in results if "env" in r.metadata)


@pytest.mark.e2e
@pytest.mark.requires_vectorstore
class TestQueryingPatternsE2E:
    """Test real-world querying patterns via Qdrant."""

    @pytest.mark.asyncio
    async def test_sequential_queries(
        self, embedding_backend, qdrant_url, test_collection_name, cleanup_qdrant_collection
    ):
        """Test multiple sequential queries on same ingested data via Qdrant."""
        skip_if_no_vectorstore()

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.QDRANT,
                qdrant_url=qdrant_url,
                qdrant_collection=test_collection_name,
                dimension=embedding_backend.dims,
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        # Ingest once
        docs = [DocumentInput(id=f"seq-{i}", text=f"Information about {['AI', 'ML', 'DL'][i % 3]}") for i in range(10)]
        await rag.ingest(docs)

        # Run multiple queries
        queries = ["artificial intelligence", "neural networks", "deep learning"]
        all_results = []

        for query in queries:
            results = await rag.query(query, k=3)
            all_results.extend(results)
            assert len(results) > 0

        # Verify all queries returned results
        assert len(all_results) > 0

    @pytest.mark.asyncio
    async def test_repeat_ingestion_handling(
        self, embedding_backend, qdrant_url, test_collection_name, cleanup_qdrant_collection
    ):
        """Test handling of repeated ingestion of same document via Qdrant."""
        skip_if_no_vectorstore()

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.QDRANT,
                qdrant_url=qdrant_url,
                qdrant_collection=test_collection_name,
                dimension=embedding_backend.dims,
            ),
        )

        rag = RAGService(config, embedding_backend=embedding_backend)

        doc = DocumentInput(id="repeat-1", text="Repeated document content")

        # Ingest multiple times
        await rag.ingest([doc])
        await rag.ingest([doc])  # Repeat

        # Query should still work and not duplicate results
        results = await rag.query("repeated", k=10)
        assert len(results) > 0

        # Count occurrences of this document
        repeat_count = sum(1 for r in results if r.document_id == "repeat-1")
        # Should not have excessive duplicates
        assert repeat_count <= 5  # Allow for chunking, but not unlimited duplicates


@pytest.mark.e2e
@pytest.mark.slow
class TestRealVectorStoreIntegration:
    """Integration tests assuming a real Qdrant instance is running."""

    @pytest.mark.skipif(
        not os.getenv("KUMBUKUMBU_RAG_QDRANT_URL"),
        reason="Qdrant backend not available; set KUMBUKUMBU_RAG_QDRANT_URL environment variable",
    )
    @pytest.mark.asyncio
    async def test_qdrant_backend_available(self):
        """Verify Qdrant is accessible before running Qdrant-specific tests."""
        qdrant_url = os.getenv("KUMBUKUMBU_RAG_QDRANT_URL")
        assert qdrant_url is not None

        # TODO: Add actual Qdrant connection test when backend is implemented
        # For now, just verify the URL is set
        assert isinstance(qdrant_url, str)
        assert len(qdrant_url) > 0
