"""Integration tests for vector store backends (Pinecone and Weaviate).

Tests use mocks to verify adapter logic without actual services.
"""

import sys
from unittest.mock import MagicMock

import pytest

# Mock optional dependencies before importing backend classes.
# pinecone and weaviate are imported *locally* inside __init__ methods,
# so injecting into sys.modules is the correct approach.
_mock_pinecone = MagicMock()
_mock_weaviate = MagicMock()
_mock_weaviate_auth = MagicMock()
sys.modules["pinecone"] = _mock_pinecone
sys.modules["weaviate"] = _mock_weaviate
sys.modules["weaviate.auth"] = _mock_weaviate_auth

from kumbukumbu_rag.rag_service import (  # noqa: E402 — after the sys.modules stand-ins above
    PineconeBackend,
    VectorStoreAdapter,
    VectorStoreBackend,
    VectorStoreConfig,
    WeaviateBackend,
    _validate_pinecone_config,
    _validate_weaviate_config,
)


@pytest.fixture(autouse=True)
def _ensure_backend_mocks():
    """Re-install the pinecone/weaviate mocks before EACH test.

    The mocks are injected into ``sys.modules`` once at import time, but other
    test modules (e.g. ``unit/test_rag_service.py``) install-then-``del`` their
    own ``pinecone``/``weaviate`` fakes during their tests. Depending on
    collection/run order that can leave these entries deleted by the time this
    module's tests run, so the local ``import pinecone`` inside the backend
    __init__ raises ModuleNotFoundError. Re-installing per test makes this
    module order-independent; the prior state is restored afterwards so we don't
    pollute anyone else.
    """
    keys = ("pinecone", "weaviate", "weaviate.auth")
    prev = {k: sys.modules.get(k) for k in keys}
    sys.modules["pinecone"] = _mock_pinecone
    sys.modules["weaviate"] = _mock_weaviate
    sys.modules["weaviate.auth"] = _mock_weaviate_auth
    try:
        yield
    finally:
        for k in keys:
            if prev[k] is not None:
                sys.modules[k] = prev[k]
            else:
                sys.modules.pop(k, None)


# Configuration Validation Tests


def test_validate_pinecone_config_missing_api_key():
    """Test Pinecone validation fails without API key."""
    config = VectorStoreConfig(
        backend=VectorStoreBackend.PINECONE,
        pinecone_environment="us-west4-gcp",
        index_name="test-index",
    )
    with pytest.raises(ValueError, match="pinecone_api_key"):
        _validate_pinecone_config(config)


def test_validate_pinecone_config_valid():
    """Test Pinecone validation succeeds with all required fields."""
    config = VectorStoreConfig(
        backend=VectorStoreBackend.PINECONE,
        pinecone_api_key="test-key",
        pinecone_environment="us-west4-gcp",
        index_name="test-index",
    )
    # Should not raise
    _validate_pinecone_config(config)


def test_validate_weaviate_config_missing_url():
    """Test Weaviate validation fails without URL."""
    config = VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        class_name="Document",
    )
    with pytest.raises(ValueError, match="weaviate_url"):
        _validate_weaviate_config(config)


def test_validate_weaviate_config_valid():
    """Test Weaviate validation succeeds with required fields."""
    config = VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        weaviate_url="http://localhost:8080",
        class_name="Document",
    )
    # Should not raise
    _validate_weaviate_config(config)


# Pinecone Backend Tests


def test_pinecone_backend_init():
    """Test PineconeBackend initialization (Pinecone v3 client API)."""
    mock_index = MagicMock()
    mock_pc_instance = MagicMock()
    mock_pc_instance.Index.return_value = mock_index
    _mock_pinecone.reset_mock()
    _mock_pinecone.Pinecone.return_value = mock_pc_instance

    config = VectorStoreConfig(
        backend=VectorStoreBackend.PINECONE,
        pinecone_api_key="test-key",
        pinecone_environment="us-west4-gcp",
        index_name="test-index",
        dimension=1536,
    )

    backend = PineconeBackend(config)

    assert backend.index_name == "test-index"
    # v3 API: `Pinecone(api_key=…)` then `.Index(name)`. The legacy v2
    # `pinecone.init()` no longer exists in the source; assert against
    # the actual v3 surface instead.
    _mock_pinecone.Pinecone.assert_called_once_with(api_key="test-key")
    mock_pc_instance.Index.assert_called_once_with("test-index")


def test_pinecone_backend_upsert_embeddings():
    """Test PineconeBackend upsert_embeddings."""
    mock_index = MagicMock()
    _mock_pinecone.reset_mock()
    _mock_pinecone.Pinecone.return_value.Index.return_value = mock_index

    config = VectorStoreConfig(
        backend=VectorStoreBackend.PINECONE,
        pinecone_api_key="test-key",
        pinecone_environment="us-west4-gcp",
        index_name="test-index",
    )

    backend = PineconeBackend(config)

    ids = [1, 2, 3]
    vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    metadatas = [{"doc": "a"}, {"doc": "b"}, {"doc": "c"}]

    import asyncio

    asyncio.run(backend.upsert_embeddings(ids, vectors, metadatas))

    assert mock_index.upsert.called


def test_pinecone_backend_search():
    """Test PineconeBackend search."""
    mock_index = MagicMock()
    _mock_pinecone.reset_mock()
    _mock_pinecone.Pinecone.return_value.Index.return_value = mock_index
    mock_index.query.return_value = {
        "matches": [
            {"id": "1", "score": 0.95, "metadata": {"doc": "a"}},
            {"id": "2", "score": 0.87, "metadata": {"doc": "b"}},
        ]
    }

    config = VectorStoreConfig(
        backend=VectorStoreBackend.PINECONE,
        pinecone_api_key="test-key",
        pinecone_environment="us-west4-gcp",
        index_name="test-index",
    )

    backend = PineconeBackend(config)

    query_vector = [0.1, 0.2, 0.3]
    import asyncio

    results = asyncio.run(backend.search(query_vector, k=2))

    assert len(results) == 2
    assert results[0].id == 1
    assert results[0].score == 0.95


# Weaviate Backend Tests


def test_weaviate_backend_init():
    """Test WeaviateBackend initialization."""
    mock_client = MagicMock()
    mock_client.is_ready.return_value = True
    _mock_weaviate.Client.return_value = mock_client

    config = VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        weaviate_url="http://localhost:8080",
        class_name="Document",
        dimension=1536,
    )

    backend = WeaviateBackend(config)

    assert backend.class_name == "Document"
    mock_client.is_ready.assert_called_once()


def test_weaviate_backend_upsert_embeddings():
    """Test WeaviateBackend upsert_embeddings."""
    mock_client = MagicMock()
    mock_client.is_ready.return_value = True
    _mock_weaviate.Client.return_value = mock_client

    config = VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        weaviate_url="http://localhost:8080",
        class_name="Document",
    )

    backend = WeaviateBackend(config)

    ids = [1, 2, 3]
    vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    metadatas = [{"text": "doc a"}, {"text": "doc b"}, {"text": "doc c"}]

    import asyncio

    asyncio.run(backend.upsert_embeddings(ids, vectors, metadatas))

    # upsert_embeddings commits via the Weaviate BATCH API (one batched commit),
    # not a per-vector data_object.create round-trip. The objects are staged with
    # ``batch.add_data_object`` inside ``with client.batch as batch:``.
    batch_ctx = mock_client.batch.__enter__.return_value
    assert batch_ctx.add_data_object.call_count == 3
    assert mock_client.data_object.create.call_count == 0


def test_weaviate_backend_search():
    """Test WeaviateBackend search."""
    mock_client = MagicMock()
    mock_client.is_ready.return_value = True

    # The implementation chains: .get().with_additional().with_near_vector().with_limit().do()
    mock_query_builder = MagicMock()
    mock_client.query.get.return_value = mock_query_builder
    mock_query_builder.with_additional.return_value = mock_query_builder
    mock_query_builder.with_near_vector.return_value = mock_query_builder
    mock_query_builder.with_limit.return_value = mock_query_builder
    mock_query_builder.do.return_value = {
        "data": {
            "Get": {
                "Document": [
                    {"id": "1", "text": "doc a", "_additional": {"distance": 0.05}},
                    {"id": "2", "text": "doc b", "_additional": {"distance": 0.13}},
                ]
            }
        }
    }
    _mock_weaviate.Client.return_value = mock_client

    config = VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        weaviate_url="http://localhost:8080",
        class_name="Document",
    )

    backend = WeaviateBackend(config)

    query_vector = [0.1, 0.2, 0.3]
    import asyncio

    results = asyncio.run(backend.search(query_vector, k=2))

    assert len(results) == 2
    assert results[0].id == 1
    assert results[0].score == pytest.approx(0.95)


# VectorStoreAdapter Integration Tests


def test_vectorstore_adapter_pinecone_init():
    """Test VectorStoreAdapter with Pinecone backend."""
    mock_index = MagicMock()
    _mock_pinecone.reset_mock()
    _mock_pinecone.Pinecone.return_value.Index.return_value = mock_index

    config = VectorStoreConfig(
        backend=VectorStoreBackend.PINECONE,
        pinecone_api_key="test-key",
        pinecone_environment="us-west4-gcp",
        index_name="test-index",
        dimension=1536,
    )

    adapter = VectorStoreAdapter(config)

    assert adapter.backend == VectorStoreBackend.PINECONE
    assert isinstance(adapter._store, PineconeBackend)


def test_vectorstore_adapter_weaviate_init():
    """Test VectorStoreAdapter with Weaviate backend."""
    mock_client = MagicMock()
    mock_client.is_ready.return_value = True
    _mock_weaviate.Client.return_value = mock_client

    config = VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        weaviate_url="http://localhost:8080",
        class_name="Document",
        dimension=1536,
    )

    adapter = VectorStoreAdapter(config)

    assert adapter.backend == VectorStoreBackend.WEAVIATE
    assert isinstance(adapter._store, WeaviateBackend)


# Error Handling Tests


def test_weaviate_backend_connection_error():
    """Test WeaviateBackend handles connection errors."""
    mock_client = MagicMock()
    mock_client.is_ready.return_value = False
    _mock_weaviate.Client.return_value = mock_client

    config = VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        weaviate_url="http://invalid-host:8080",
        class_name="Document",
    )

    with pytest.raises(RuntimeError, match="not ready"):
        WeaviateBackend(config)


def test_vector_store_metric_validation():
    """Test metric validation in VectorStoreConfig."""
    with pytest.raises(ValueError, match="metric"):
        VectorStoreConfig(metric="invalid_metric")

    # Valid metrics should work
    config = VectorStoreConfig(metric="cosine")
    assert config.metric == "cosine"

    config = VectorStoreConfig(metric="euclidean")
    assert config.metric == "euclidean"


# ---------------------------------------------------------------------------
# C1 — purge_stale_versions must never delete other tenants' same-doc vectors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_purge_stale_versions_never_deletes_other_tenants():
    """Two tenants share the same document_id; one re-ingests. The other
    tenant's vectors must survive (tenant-scoped enumerable delete)."""
    from kumbukumbu_rag.rag_service import (
        VectorStoreAdapter,
        VectorStoreConfig,
        _FallbackVectorStore,
    )

    adapter = VectorStoreAdapter(VectorStoreConfig(dimension=4))
    adapter._store = _FallbackVectorStore(dimension=4)

    # Tenant A: two chunks of document "shared", version v1.
    await adapter.upsert_embeddings(
        [1, 2],
        [[0.1] * 4, [0.2] * 4],
        [
            {"document_id": "shared", "tenant_id": "A", "app_id": "x", "document_version": "v1", "text": "a1"},
            {"document_id": "shared", "tenant_id": "A", "app_id": "x", "document_version": "v1", "text": "a2"},
        ],
    )
    # Tenant B: one chunk of the SAME document_id.
    await adapter.upsert_embeddings(
        [99],
        [[0.9] * 4],
        [{"document_id": "shared", "tenant_id": "B", "app_id": "x", "document_version": "vb", "text": "b1"}],
    )

    # Tenant A re-ingests → purge A's superseded version (keep only new v2 ids).
    await adapter.purge_stale_versions(
        "shared",
        keep_ids={7},
        keep_version="v2",
        tenant_filter={"tenant_id": "A", "app_id": "x"},
    )

    # A's v1 chunks are gone; tenant B's chunk is untouched.
    remaining = set(adapter.find_ids_by_document("shared"))
    assert remaining == {99}, f"tenant B's vectors were wrongly deleted: {remaining}"


@pytest.mark.asyncio
async def test_purge_refuses_when_cannot_tenant_scope():
    """When a backend can neither express exclude_version NOR enumerate by
    metadata, a tenant-scoped purge must FAIL CLOSED, not delete unscoped."""
    from kumbukumbu_rag.rag_service import (
        VectorStoreAdapter,
        VectorStoreBackend,
        VectorStoreConfig,
    )

    class _NoScopeStore:
        def find_ids_by_document(self, document_id):
            return [1, 2, 3]  # spans multiple tenants, undistinguishable here

        async def delete_by_document(self, document_id, *, tenant_filter=None):
            raise TypeError("this backend has no exclude_version support")

        async def delete_by_ids(self, ids):
            raise AssertionError("must NOT delete unscoped ids across tenants")

    adapter = VectorStoreAdapter.__new__(VectorStoreAdapter)
    adapter.config = VectorStoreConfig(
        backend=VectorStoreBackend.QDRANT,
        qdrant_url="http://x",
        qdrant_collection="c",
        dimension=4,
    )
    adapter._backend = VectorStoreBackend.QDRANT
    adapter._store = _NoScopeStore()

    with pytest.raises(RuntimeError, match="[Rr]efusing an unscoped cross-tenant delete"):
        await adapter.purge_stale_versions(
            "doc",
            keep_ids=set(),
            keep_version="v2",
            tenant_filter={"tenant_id": "A"},
        )
