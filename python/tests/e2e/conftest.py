"""E2E test configuration and fixtures for vector store testing.

Provides setup/teardown for E2E tests including Qdrant client management
and vector store cleanup.
"""

import os
from typing import Optional

import pytest


@pytest.fixture(scope="session")
def qdrant_url() -> Optional[str]:
    """Get Qdrant URL from environment."""
    return os.getenv("KUMBUKUMBU_RAG_QDRANT_URL")


@pytest.fixture(scope="session")
def qdrant_api_key() -> Optional[str]:
    """Get Qdrant API key from environment (if required)."""
    return os.getenv("QDRANT_API_KEY")


@pytest.fixture
def vector_store_config():
    """Provide default vector store configuration for E2E tests."""
    return {
        "backend": "in_memory",  # Default to in-memory for tests
        "dimension": 8,  # Small dimension for tests
        "similarity_metric": "cosine",
    }


@pytest.fixture
def sample_e2e_documents():
    """Provide sample documents for E2E testing."""
    return [
        {
            "id": "doc-1",
            "text": "Quantum computing uses quantum bits for computation",
            "metadata": {"source": "physics", "year": 2024},
        },
        {
            "id": "doc-2",
            "text": "Machine learning algorithms learn from data patterns",
            "metadata": {"source": "ai", "year": 2024},
        },
        {
            "id": "doc-3",
            "text": "Neural networks are inspired by biological brains",
            "metadata": {"source": "ai", "year": 2024},
        },
        {
            "id": "doc-4",
            "text": "Deep learning uses multiple layers for representation",
            "metadata": {"source": "ai", "year": 2023},
        },
        {
            "id": "doc-5",
            "text": "Classical computing uses bits for information",
            "metadata": {"source": "physics", "year": 2024},
        },
    ]


@pytest.fixture
def qdrant_client(qdrant_url):
    """
    Provide a Qdrant client for tests.

    Only available if KUMBUKUMBU_RAG_QDRANT_URL is set in environment.
    """
    if not qdrant_url:
        pytest.skip("Qdrant not available; set KUMBUKUMBU_RAG_QDRANT_URL to test")
        return None

    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=qdrant_url, timeout=60)

        # Verify connection
        try:
            client.get_collections()
        except Exception as e:
            pytest.skip(f"Cannot connect to Qdrant at {qdrant_url}: {e}")

        return client
    except ImportError:
        pytest.skip("qdrant-client not installed")
        return None


@pytest.fixture
def test_collection_name(request):
    """Generate unique collection name for test."""
    # Use test name to create unique collection
    test_name = request.node.name.lower().replace("[", "_").replace("]", "")
    return f"test_{test_name}"


@pytest.fixture
def cleanup_qdrant_collection(qdrant_client, test_collection_name):
    """Fixture to clean up Qdrant collections after tests."""
    yield  # Test runs here

    # Cleanup after test
    if qdrant_client:
        try:
            qdrant_client.delete_collection(collection_name=test_collection_name)
        except Exception:
            # Collection might not exist or client unavailable, that's ok
            pass


@pytest.fixture
def large_document_set():
    """Generate a large set of documents for stress testing."""
    documents = []
    topics = [
        "machine learning",
        "data science",
        "artificial intelligence",
        "neural networks",
        "deep learning",
        "computer vision",
        "nlp",
    ]

    for i in range(500):
        topic = topics[i % len(topics)]
        doc = {
            "id": f"doc-{i}",
            "text": f"Document {i} about {topic}. " + "Content " * (i % 10 + 1),
            "metadata": {
                "topic": topic,
                "index": i,
                "category": f"cat-{i % 5}",
            },
        }
        documents.append(doc)

    return documents


@pytest.fixture
def metadata_test_documents():
    """Documents with various metadata types for testing."""
    return [
        {
            "id": "meta-1",
            "text": "Test document with metadata",
            "metadata": {
                "string_field": "value",
                "int_field": 42,
                "float_field": 3.14,
                "bool_field": True,
                "list_field": ["a", "b", "c"],
                "nested": {"inner": "value"},
            },
        },
        {
            "id": "meta-2",
            "text": "Another test with different metadata",
            "metadata": {
                "source": "api",
                "timestamp": "2024-02-02T00:00:00Z",
                "tags": ["important", "verified"],
            },
        },
    ]


@pytest.fixture
def query_test_cases():
    """Provide test cases for querying."""
    return [
        {
            "query": "quantum computing",
            "expected_topics": ["quantum", "computing", "quantum computing"],
        },
        {
            "query": "neural networks learning",
            "expected_topics": ["neural", "network", "learning"],
        },
        {
            "query": "machine learning algorithms",
            "expected_topics": ["machine", "learning", "algorithm"],
        },
    ]


@pytest.fixture
def benchmark_documents():
    """Large document set for benchmark tests."""
    base_content = "This is a benchmark document. " * 50
    return [base_content for _ in range(1000)]


# Session-level marker for E2E tests
def pytest_configure(config):
    """Configure E2E specific markers."""
    config.addinivalue_line("markers", "e2e_slow: marks tests as slow end-to-end tests")
    config.addinivalue_line("markers", "e2e_stress: marks tests as stress tests for E2E")
