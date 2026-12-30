"""C9 — semantic sidecars stay bounded to live entries.
C10 — clear_cache removes on-disk files; reads return defensive copies."""

from __future__ import annotations

import pytest

from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache


def _valid(answer):
    return {"answer": answer, "success": True}


@pytest.mark.asyncio
async def test_semantic_sidecars_bounded_to_live_entries(tmp_path, monkeypatch):
    import sys
    import types

    fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")
    fake.get_embeddings_model = lambda: type("E", (), {"embed_query": lambda self, q: [float(len(q)), 1.0]})()
    sys.modules["kumbukumbu_rag.rag.embeddings"] = fake
    try:
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "c"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
            max_semantic_cache_size=10,
        )
        # Insert far more than the semantic cache bound.
        for i in range(60):
            await cache.cache_query_response(
                f"question number {i}",
                _valid(f"a{i}"),
                context={"domain": "d", "i": i},
            )
        # The semantic cache is LRU-bounded; the sidecars must never exceed it.
        assert len(cache.semantic_cache) <= 10
        assert len(cache.semantic_index) <= len(cache.semantic_cache)
        assert len(cache.semantic_context) <= len(cache.semantic_cache)
        # No dead keys: every sidecar key has a live semantic_cache entry.
        live = set(cache.semantic_cache)
        assert set(cache.semantic_index) <= live
        assert set(cache.semantic_context) <= live
    finally:
        del sys.modules["kumbukumbu_rag.rag.embeddings"]


@pytest.mark.asyncio
async def test_clear_cache_removes_disk_files(tmp_path):
    cache = EnterpriseCache(
        cache_dir=str(tmp_path / "c"),
        enable_disk_cache=True,
        enable_semantic_cache=False,
    )
    await cache.cache_query_response("q1", _valid("answer one"))
    # It is on disk now.
    assert any((tmp_path / "c").glob("query_*.json"))

    cache.clear_cache("query")
    # Disk files gone → a fresh read cannot resurrect the cleared entry.
    assert not any((tmp_path / "c").glob("query_*.json"))
    got = cache.get_cached_response("q1")
    assert got is None


@pytest.mark.asyncio
async def test_reads_return_defensive_copies(tmp_path):
    cache = EnterpriseCache(
        cache_dir=str(tmp_path / "c"),
        enable_disk_cache=False,
        enable_semantic_cache=False,
    )
    await cache.cache_query_response("q1", _valid("shared"))
    first = cache.get_cached_response("q1")
    # Mutate the returned payload as RAGPipeline.query does.
    first["cache_hit"] = True
    first["answer"] = "MUTATED"
    # A second read must be pristine — the cached entry was not corrupted.
    second = cache.get_cached_response("q1")
    assert second["answer"] == "shared"
    assert "cache_hit" not in second
