"""Regression tests for tenant-scoped RAG chunk identity and deletion.

Guards against cross-tenant overwrites/deletes when two tenants ingest the
same ``document_id`` into a shared physical store:

- ``_stable_chunk_id`` must fold tenant_id/app_id into the identity.
- ``delete_by_document`` must honour a tenant filter.
- A full DocumentProcessor re-ingest for one tenant must not touch another
  tenant's chunks for the same document id.
"""

from __future__ import annotations

import pytest

from kumbukumbu_rag.rag_service import (
    ChunkingSettings,
    DocumentInput,
    DocumentProcessor,
    VectorStoreAdapter,
    VectorStoreBackend,
    VectorStoreConfig,
    _FallbackVectorStore,
    _stable_chunk_id,
)


class _FakeEmbedding:
    @property
    def dims(self) -> int:
        return 8

    async def embed(self, texts):
        return [[0.1] * 8 for _ in texts]


def test_stable_chunk_id_is_tenant_scoped():
    a = _stable_chunk_id("doc1", 0, "tenantA", "app1")
    b = _stable_chunk_id("doc1", 0, "tenantB", "app1")
    c = _stable_chunk_id("doc1", 0, "tenantA", "app2")
    assert a != b  # different tenant -> different id
    assert a != c  # different app -> different id
    # identity is stable for the same (tenant, app, doc, idx)
    assert a == _stable_chunk_id("doc1", 0, "tenantA", "app1")


@pytest.mark.asyncio
async def test_fallback_delete_by_document_respects_tenant_filter():
    store = _FallbackVectorStore(dimension=8)
    await store.upsert(1, [0.0] * 8, {"document_id": "doc1", "tenant_id": "A", "app_id": "x"})
    await store.upsert(2, [0.0] * 8, {"document_id": "doc1", "tenant_id": "B", "app_id": "x"})

    await store.delete_by_document("doc1", tenant_filter={"tenant_id": "A", "app_id": "x"})

    assert 1 not in store._storage  # tenant A's chunk removed
    assert 2 in store._storage  # tenant B's chunk untouched


def _shared_inmemory_adapter() -> VectorStoreAdapter:
    adapter = VectorStoreAdapter(VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=8))
    # Force the introspectable pure-Python store regardless of Rust availability.
    adapter._store = _FallbackVectorStore(dimension=8)
    return adapter


class _MetadataOnlyStore:
    """A store that lacks ``delete_by_document`` but exposes a metadata index.

    Represents the dangerous fallback case: without tenant-aware filtering, a
    document_id-only delete would wipe every tenant's chunks for that id.
    """

    def __init__(self):
        self._storage = {}

    async def upsert(self, id_, vector, metadata=None):
        self._storage[id_] = (vector, metadata or {})

    async def delete(self, id_):
        self._storage.pop(id_, None)

    def find_ids_by_metadata(self, key, value):
        return [vid for vid, (_v, md) in self._storage.items() if md.get(key) == value]


@pytest.mark.asyncio
async def test_fallback_delete_is_tenant_scoped_for_metadata_only_store():
    adapter = VectorStoreAdapter(VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=8))
    store = _MetadataOnlyStore()
    adapter._store = store
    assert not hasattr(store, "delete_by_document")  # forces the fallback path

    await store.upsert(1, [0.0] * 8, {"document_id": "doc1", "tenant_id": "A", "app_id": "x"})
    await store.upsert(2, [0.0] * 8, {"document_id": "doc1", "tenant_id": "B", "app_id": "x"})

    await adapter.delete_by_document("doc1", tenant_filter={"tenant_id": "A", "app_id": "x"})

    assert 1 not in store._storage  # tenant A's chunk removed
    assert 2 in store._storage  # tenant B's chunk untouched (not unscoped-wiped)


@pytest.mark.asyncio
async def test_fallback_delete_fails_closed_without_metadata_lookup():
    """When candidate ids are found but the backend cannot filter deletion by
    tenant/app (no delete_by_document, no find_ids_by_metadata), the tenant
    -scoped delete must fail closed rather than wipe across tenants."""

    class _OpaqueStore:
        async def delete(self, id_):  # pragma: no cover - must never be reached
            raise AssertionError("unscoped delete must not happen")

    adapter = VectorStoreAdapter(VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=8))
    adapter._store = _OpaqueStore()
    # Force the dangerous case: ids surface, but the store offers no metadata
    # index to scope them.
    adapter.find_ids_by_document = lambda doc_id: [1, 2]

    with pytest.raises(RuntimeError, match="cross-tenant"):
        await adapter.delete_by_document("doc1", tenant_filter={"tenant_id": "A"})


@pytest.mark.asyncio
async def test_two_tenants_same_document_id_do_not_collide():
    shared = _shared_inmemory_adapter()
    chunking = ChunkingSettings()

    proc_a = DocumentProcessor(
        chunking=chunking,
        embedding_backend=_FakeEmbedding(),
        vectorstore=shared,
        tenant_id="A",
        app_id="x",
    )
    proc_b = DocumentProcessor(
        chunking=chunking,
        embedding_backend=_FakeEmbedding(),
        vectorstore=shared,
        tenant_id="B",
        app_id="x",
    )

    await proc_a.ingest([DocumentInput(id="doc1", text="hello world from tenant A")])
    await proc_b.ingest([DocumentInput(id="doc1", text="hello world from tenant B")])

    store = shared._store
    tenants = {md.get("tenant_id") for (_v, md) in store._storage.values()}
    assert tenants == {"A", "B"}, "both tenants' chunks must coexist (no overwrite)"

    # Re-ingesting tenant A must neither delete nor overwrite tenant B's chunks.
    before_b = {vid for vid, (_v, md) in store._storage.items() if md.get("tenant_id") == "B"}
    await proc_a.ingest([DocumentInput(id="doc1", text="hello world from tenant A v2")])
    after_b = {vid for vid, (_v, md) in store._storage.items() if md.get("tenant_id") == "B"}
    assert before_b == after_b and before_b, "tenant B's chunks must survive A's re-ingest"
