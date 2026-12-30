"""Async embedding path (event-loop safety + single-flight) and disk-cache
capacity/cleanup contract for EnterpriseCache."""

import asyncio
import json
import os
import sys
import time
import types

import pytest

from kumbukumbu_rag.rag import enterprise_cache as ec_mod
from kumbukumbu_rag.rag.enterprise_cache import CacheEntry, EnterpriseCache


def _install_fake_embeddings(model):
    fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")
    fake.get_embeddings_model = lambda: model
    sys.modules["kumbukumbu_rag.rag.embeddings"] = fake


def _remove_fake_embeddings():
    sys.modules.pop("kumbukumbu_rag.rag.embeddings", None)


@pytest.fixture
def fake_embeddings():
    """Install a fake embeddings module; yield a mutable holder for the model."""
    holder = types.SimpleNamespace(model=None)
    fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")
    fake.get_embeddings_model = lambda: holder.model
    sys.modules["kumbukumbu_rag.rag.embeddings"] = fake
    try:
        yield holder
    finally:
        _remove_fake_embeddings()


def _semantic_cache(tmp_path, **kw):
    return EnterpriseCache(
        cache_dir=str(tmp_path / "cache"),
        enable_disk_cache=False,
        enable_semantic_cache=True,
        similarity_threshold=0.85,
        **kw,
    )


class TestAsyncEmbedEventLoop:
    @pytest.mark.asyncio
    async def test_slow_sync_embedder_does_not_block_loop(self, tmp_path, fake_embeddings):
        """A blocking embed_query runs off-loop: a witness coroutine keeps
        progressing while the semantic lookup embeds."""

        class SlowEmbedder:
            def embed_query(self, q):
                time.sleep(0.4)
                return [1.0, 0.0, 0.0]

        fake_embeddings.model = SlowEmbedder()
        cache = _semantic_cache(tmp_path)

        ticks = 0
        stop = asyncio.Event()

        async def witness():
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0.005)

        witness_task = asyncio.create_task(witness())
        try:
            await cache._check_semantic_cache(cache._normalize_query("some query"))
        finally:
            stop.set()
            await witness_task
        # A blocked loop would leave the witness at ~1 tick.
        assert ticks >= 20

    @pytest.mark.asyncio
    async def test_single_flight_embeds_once_under_concurrency(self, tmp_path, fake_embeddings):
        calls = 0

        class CountingEmbedder:
            def embed_query(self, q):
                nonlocal calls
                calls += 1
                time.sleep(0.05)
                return [0.5, 0.5, 0.0]

        fake_embeddings.model = CountingEmbedder()
        cache = _semantic_cache(tmp_path)
        norm = cache._normalize_query("same question")

        results = await asyncio.gather(*[cache._embed_query_cached_async(norm) for _ in range(8)])
        assert calls == 1
        assert all(r == [0.5, 0.5, 0.0] for r in results)
        # No in-flight leak once the computation is done.
        assert cache._embed_inflight == {}

    @pytest.mark.asyncio
    async def test_async_backend_preferred_over_sync(self, tmp_path, fake_embeddings):
        used = {"async": 0, "sync": 0}

        class AsyncEmbedder:
            async def aembed_query(self, q):
                used["async"] += 1
                return [0.0, 1.0, 0.0]

            def embed_query(self, q):
                used["sync"] += 1
                return [9.0, 9.0, 9.0]

        fake_embeddings.model = AsyncEmbedder()
        cache = _semantic_cache(tmp_path)
        emb = await cache._embed_query_cached_async(cache._normalize_query("q"))
        assert emb == [0.0, 1.0, 0.0]
        assert used == {"async": 1, "sync": 0}

    @pytest.mark.asyncio
    async def test_inflight_cleared_on_error_and_retry_possible(self, tmp_path, fake_embeddings):
        class FailingEmbedder:
            def embed_query(self, q):
                raise RuntimeError("model down")

        fake_embeddings.model = FailingEmbedder()
        cache = _semantic_cache(tmp_path)
        norm = cache._normalize_query("q")

        with pytest.raises(RuntimeError):
            await cache._embed_query_cached_async(norm)
        assert cache._embed_inflight == {}

        class OkEmbedder:
            def embed_query(self, q):
                return [1.0]

        fake_embeddings.model = OkEmbedder()
        assert await cache._embed_query_cached_async(norm) == [1.0]

    @pytest.mark.asyncio
    async def test_write_path_indexes_via_async_embed(self, tmp_path, fake_embeddings):
        """cache_query_response populates the semantic index without a prior
        read, through the async embed path."""

        class Embedder:
            def embed_query(self, q):
                return [0.1, 0.2]

        fake_embeddings.model = Embedder()
        cache = _semantic_cache(tmp_path)
        await cache.cache_query_response("hello world", {"answer": "hi", "success": True})
        assert len(cache.semantic_index) == 1


def _write_entry_file(cache_dir, name, *, timestamp, ttl, payload="x" * 64):
    entry = CacheEntry(data=payload, timestamp=timestamp, ttl=ttl)
    (cache_dir / name).write_text(ec_mod._serialize_cache_entry(entry), encoding="utf-8")


class TestDiskCacheLimits:
    def test_init_purges_expired_and_corrupt_orphans(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        _write_entry_file(cache_dir, "query_dead.json", timestamp=time.time() - 7200, ttl=60.0)
        _write_entry_file(cache_dir, "query_live.json", timestamp=time.time(), ttl=3600.0)
        (cache_dir / "query_partial.json").write_text('{"data": "trunca', encoding="utf-8")

        EnterpriseCache(cache_dir=str(cache_dir), enable_semantic_cache=False)

        names = {p.name for p in cache_dir.glob("*.json")}
        assert "query_dead.json" not in names
        assert "query_partial.json" not in names
        assert "query_live.json" in names

    def test_file_count_cap_evicts_lru(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache = EnterpriseCache(
            cache_dir=str(cache_dir),
            enable_semantic_cache=False,
            max_disk_files=3,
        )
        now = time.time()
        for i in range(6):
            entry = CacheEntry(data=f"v{i}", timestamp=now, ttl=3600.0)
            cache._save_to_disk(f"k{i}", entry, "query")
            path = cache_dir / f"query_k{i}.json"
            # Stagger mtimes so LRU order is deterministic (k0 oldest).
            os.utime(path, (now - 100 + i, now - 100 + i))

        cache._cleanup_disk_cache()
        names = sorted(p.name for p in cache_dir.glob("*.json"))
        assert names == ["query_k3.json", "query_k4.json", "query_k5.json"]

    def test_byte_cap_evicts_until_under_limit(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache = EnterpriseCache(
            cache_dir=str(cache_dir),
            enable_semantic_cache=False,
            max_disk_bytes=1000,
        )
        now = time.time()
        for i in range(8):
            entry = CacheEntry(data="p" * 300, timestamp=now, ttl=3600.0)
            cache._save_to_disk(f"k{i}", entry, "query")
            path = cache_dir / f"query_k{i}.json"
            os.utime(path, (now - 100 + i, now - 100 + i))

        cache._cleanup_disk_cache()
        remaining = list(cache_dir.glob("*.json"))
        assert remaining, "byte cap must not wipe everything"
        assert sum(p.stat().st_size for p in remaining) <= 1000
        # Newest file survives.
        assert (cache_dir / "query_k7.json").exists()

    def test_atomic_write_leaves_no_partial_file(self, tmp_path, monkeypatch):
        cache_dir = tmp_path / "cache"
        cache = EnterpriseCache(cache_dir=str(cache_dir), enable_semantic_cache=False)

        def broken_replace(src, dst):
            raise OSError("simulated crash at publish")

        monkeypatch.setattr(ec_mod.os, "replace", broken_replace)
        entry = CacheEntry(data="payload", timestamp=time.time(), ttl=3600.0)
        cache._save_to_disk("k", entry, "query")  # logs a warning, no raise

        assert not (cache_dir / "query_k.json").exists()
        assert list(cache_dir.glob("*.tmp")) == []

    @pytest.mark.asyncio
    async def test_async_save_is_atomic_and_readable(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache = EnterpriseCache(cache_dir=str(cache_dir), enable_semantic_cache=False)
        entry = CacheEntry(data={"a": 1}, timestamp=time.time(), ttl=3600.0)
        await cache._save_to_disk_async("k", entry, "query")
        assert list(cache_dir.glob("*.tmp")) == []
        loaded = json.loads((cache_dir / "query_k.json").read_text(encoding="utf-8"))
        assert loaded["data"] == {"a": 1}

    def test_env_overrides_for_caps(self, tmp_path, monkeypatch):
        monkeypatch.setenv("KUMBUKUMBU_RAG_CACHE_MAX_DISK_BYTES", "12345")
        monkeypatch.setenv("KUMBUKUMBU_RAG_CACHE_MAX_DISK_FILES", "7")
        monkeypatch.setenv("KUMBUKUMBU_RAG_CACHE_DISK_CLEANUP_INTERVAL_S", "1.5")
        cache = EnterpriseCache(cache_dir=str(tmp_path / "c"), enable_semantic_cache=False)
        assert cache.max_disk_bytes == 12345
        assert cache.max_disk_files == 7
        assert cache.disk_cleanup_interval_s == 1.5

    def test_kwargs_override_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("KUMBUKUMBU_RAG_CACHE_MAX_DISK_FILES", "7")
        cache = EnterpriseCache(cache_dir=str(tmp_path / "c"), enable_semantic_cache=False, max_disk_files=2)
        assert cache.max_disk_files == 2

    @pytest.mark.asyncio
    async def test_background_cleanup_runs_and_cancels_cleanly(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache = EnterpriseCache(
            cache_dir=str(cache_dir),
            enable_semantic_cache=False,
            disk_cleanup_interval_s=0.05,
        )
        # Drop an already-expired orphan AFTER init so only the periodic task
        # can purge it.
        _write_entry_file(cache_dir, "query_stale.json", timestamp=time.time() - 7200, ttl=1.0)

        cache.start_disk_cleanup_task()
        deadline = time.time() + 2.0
        while (cache_dir / "query_stale.json").exists() and time.time() < deadline:
            await asyncio.sleep(0.02)
        assert not (cache_dir / "query_stale.json").exists()

        task = cache._disk_cleanup_task
        await cache.close()
        assert task.done()
        assert cache._disk_cleanup_task is None
        await cache.close()  # idempotent

    @pytest.mark.asyncio
    async def test_pipeline_initialize_starts_and_close_stops_cleanup(self, tmp_path, monkeypatch):
        from kumbukumbu_rag.rag.pipeline import RAGPipeline

        monkeypatch.chdir(tmp_path)  # default cache_dir is relative
        pipe = RAGPipeline(llm_service=None, enable_cache=True)
        await pipe.initialize()
        task = pipe.cache._disk_cleanup_task
        assert task is not None and not task.done()
        await pipe.close()
        assert task.done()
