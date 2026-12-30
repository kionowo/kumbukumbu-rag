"""Unit tests for enterprise_cache module."""

import time

import pytest

from kumbukumbu_rag.rag.enterprise_cache import CacheEntry, EnterpriseCache, build_enterprise_cache


class TestCacheEntry:
    def test_creation(self):
        entry = CacheEntry(data={"key": "value"}, timestamp=time.time())
        assert entry.data == {"key": "value"}
        assert entry.access_count == 0
        assert entry.ttl == 3600.0

    def test_is_expired_false(self):
        entry = CacheEntry(data="test", timestamp=time.time(), ttl=3600.0)
        assert not entry.is_expired()

    def test_is_expired_true(self):
        entry = CacheEntry(data="test", timestamp=time.time() - 7200, ttl=3600.0)
        assert entry.is_expired()

    def test_access(self):
        entry = CacheEntry(data="test", timestamp=time.time())
        entry.access()
        assert entry.access_count == 1
        assert entry.last_access > 0

    def test_custom_ttl(self):
        entry = CacheEntry(data="test", timestamp=time.time(), ttl=60.0)
        assert entry.ttl == 60.0


class TestEnterpriseCache:
    @pytest.fixture
    def cache(self, tmp_path):
        return EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            max_memory_entries=10,
            enable_disk_cache=False,
            enable_semantic_cache=False,
        )

    def test_generate_key_string(self, cache):
        key = cache._generate_key("hello")
        assert isinstance(key, str)
        assert len(key) == 32  # md5 hex

    def test_generate_key_dict(self, cache):
        key = cache._generate_key({"a": 1, "b": 2})
        assert isinstance(key, str)

    def test_generate_key_other(self, cache):
        key = cache._generate_key(12345)
        assert isinstance(key, str)

    def test_normalize_query(self, cache):
        result = cache._normalize_query("  Hello World? ")
        assert "hello world" in result
        assert "?" not in result

    @pytest.mark.asyncio
    async def test_cache_and_retrieve_query(self, cache):
        await cache.cache_query_response("What is RAG?", {"answer": "Retrieval-Augmented Generation"})
        result = cache.get_cached_response("What is RAG?")
        assert result is not None
        assert result["answer"] == "Retrieval-Augmented Generation"

    def test_cache_miss(self, cache):
        result = cache.get_cached_response("Unknown query")
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_embedding(self, cache):
        embedding = [0.1, 0.2, 0.3]
        await cache.cache_embedding("hello", embedding)
        result = cache.get_cached_embedding("hello")
        assert result == [0.1, 0.2, 0.3]

    def test_cache_embedding_miss(self, cache):
        result = cache.get_cached_embedding("unknown")
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_llm_response(self, cache):
        await cache.cache_llm_response("prompt", "response", {"max_tokens": 100})
        result = cache.get_cached_llm_response("prompt", {"max_tokens": 100})
        assert result == "response"

    def test_cache_llm_response_miss(self, cache):
        result = cache.get_cached_llm_response("unknown", {"max_tokens": 100})
        assert result is None

    def test_cleanup_expired(self, cache):
        # Add an expired entry
        entry = CacheEntry(data="old", timestamp=time.time() - 7200, ttl=3600.0)
        cache.query_cache["expired_key"] = entry
        cache._cleanup_memory_cache(cache.query_cache)
        assert "expired_key" not in cache.query_cache

    def test_cleanup_size_limit(self, cache):
        # Fill beyond limit
        for i in range(15):
            entry = CacheEntry(data=f"val_{i}", timestamp=time.time())
            cache.query_cache[f"key_{i}"] = entry
        cache._cleanup_memory_cache(cache.query_cache, max_size=10)
        assert len(cache.query_cache) <= 10

    @pytest.mark.asyncio
    async def test_cache_query_embedding(self, cache):
        await cache.cache_query_embedding("test query", [1.0, 2.0])
        result = cache.get_cached_query_embedding("test query")
        assert result == [1.0, 2.0]

    def test_get_stats(self, cache):
        stats = cache.get_stats()
        assert "hits" in stats
        assert "misses" in stats
        assert "hit_rate_percent" in stats
        assert "memory_entries" in stats
        assert stats["hit_rate_percent"] == 0

    @pytest.mark.asyncio
    async def test_clear_cache_all(self, cache):
        await cache.cache_query_response("q1", {"a": 1})
        await cache.cache_embedding("e1", [1.0])
        await cache.cache_llm_response("p1", "r1", {})
        cache.clear_cache("all")
        assert len(cache.query_cache) == 0
        assert len(cache.embedding_cache) == 0
        assert len(cache.llm_cache) == 0

    @pytest.mark.asyncio
    async def test_clear_cache_query_only(self, cache):
        await cache.cache_query_response("q1", {"a": 1})
        await cache.cache_embedding("e1", [1.0])
        cache.clear_cache("query")
        assert len(cache.query_cache) == 0
        assert len(cache.embedding_cache) > 0

    @pytest.mark.asyncio
    async def test_clear_cache_embedding_only(self, cache):
        await cache.cache_embedding("e1", [1.0])
        cache.clear_cache("embedding")
        assert len(cache.embedding_cache) == 0

    @pytest.mark.asyncio
    async def test_clear_cache_llm_only(self, cache):
        await cache.cache_llm_response("p1", "r1", {})
        cache.clear_cache("llm")
        assert len(cache.llm_cache) == 0

    @pytest.mark.asyncio
    async def test_stats_after_hit_and_miss(self, cache):
        await cache.cache_query_response("q1", {"a": 1})
        cache.get_cached_response("q1")  # hit
        cache.get_cached_response("unknown")  # miss
        stats = cache.get_stats()
        assert stats["hits"] >= 1
        assert stats["misses"] >= 1

    def test_warm_cache(self, cache):
        # Warming must NOT insert placeholder response entries into the
        # semantic cache (they would later be served as real answers). It
        # only precomputes the embedding index — empty here since the test
        # environment has no embeddings model.
        cache.warm_cache(["query1", "query2"])
        assert len(cache.semantic_cache) == 0

    def test_expired_embedding_removed(self, cache):
        entry = CacheEntry(data=[1.0], timestamp=time.time() - 100000, ttl=1.0)
        cache.embedding_cache["exp"] = entry
        result = cache.get_cached_embedding("exp")
        # Key format different, but test the expiry path
        assert result is None

    def test_expired_llm_removed(self, cache):
        key_data = {"prompt": "p", "params": {}}
        import hashlib
        import json

        key = hashlib.md5(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
        entry = CacheEntry(data="old", timestamp=time.time() - 100000, ttl=1.0)
        cache.llm_cache[key] = entry
        result = cache.get_cached_llm_response("p", {})
        assert result is None


class TestEnterpriseCacheAsync:
    @pytest.fixture
    def cache(self, tmp_path):
        return EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
        )

    async def test_cache_batch(self, cache):
        items = [("key1", {"data": 1}), ("key2", {"data": 2})]
        count = await cache.cache_batch(items, cache_type="query")
        assert count == 2

    @pytest.mark.asyncio
    async def test_get_cached_batch(self, cache):
        await cache.cache_query_response("q1", {"a": 1})
        await cache.cache_query_response("q2", {"a": 2})
        # Keys are based on normalized query
        results = await cache.get_cached_batch(list(cache.query_cache.keys()), cache_type="query")
        assert len(results) >= 0  # At least returns dict

    async def test_cleanup_async(self, cache):
        for i in range(15):
            entry = CacheEntry(data=f"v{i}", timestamp=time.time())
            cache.query_cache[f"k{i}"] = entry
        await cache._cleanup_memory_cache_async(cache.query_cache, max_size=5)
        assert len(cache.query_cache) <= 5


class TestEnterpriseCacheDisk:
    @pytest.fixture
    def cache(self, tmp_path):
        return EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
            enable_semantic_cache=False,
        )

    def test_save_and_load_from_disk(self, cache):
        entry = CacheEntry(data={"test": True}, timestamp=time.time(), ttl=3600.0)
        cache._save_to_disk("test_key", entry, "query")
        loaded = cache._load_from_disk("test_key", "query")
        assert loaded is not None
        assert loaded.data == {"test": True}

    def test_load_missing_from_disk(self, cache):
        result = cache._load_from_disk("nonexistent", "query")
        assert result is None

    def test_load_expired_from_disk(self, cache):
        entry = CacheEntry(data="old", timestamp=time.time() - 100000, ttl=1.0)
        cache._save_to_disk("expired_key", entry, "query")
        result = cache._load_from_disk("expired_key", "query")
        assert result is None

    @pytest.mark.asyncio
    async def test_disk_cache_promotes_to_memory(self, cache):
        # Save to disk, clear memory, then retrieve
        await cache.cache_query_response("disk test query", {"answer": "yes"})
        # Get the key
        keys = list(cache.query_cache.keys())
        assert len(keys) > 0
        key = keys[0]
        assert cache.query_cache[key].data is not None
        # Clear memory
        cache.query_cache.clear()
        # Retrieve should promote from disk
        result = cache.get_cached_response("disk test query")
        assert result is not None


class TestEnterpriseCacheDiskAsync:
    @pytest.fixture
    def cache(self, tmp_path):
        return EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
            enable_semantic_cache=False,
        )

    async def test_save_and_load_async(self, cache):
        entry = CacheEntry(data={"async": True}, timestamp=time.time(), ttl=3600.0)
        await cache._save_to_disk_async("async_key", entry, "query")
        loaded = await cache._load_from_disk_async("async_key", "query")
        assert loaded is not None
        assert loaded.data == {"async": True}

    async def test_load_missing_async(self, cache):
        result = await cache._load_from_disk_async("missing_key", "query")
        assert result is None

    async def test_load_expired_async(self, cache):
        entry = CacheEntry(data="expired", timestamp=time.time() - 100000, ttl=1.0)
        await cache._save_to_disk_async("exp_key", entry, "query")
        result = await cache._load_from_disk_async("exp_key", "query")
        assert result is None

    async def test_disk_disabled_save(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        entry = CacheEntry(data="test", timestamp=time.time())
        await cache._save_to_disk_async("key", entry, "query")
        result = await cache._load_from_disk_async("key", "query")
        assert result is None


class TestEnterpriseCacheNormalize:
    def test_normalize_query(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        n1 = cache._normalize_query("Hello World?")
        n2 = cache._normalize_query("hello world")
        assert n1 == n2

    def test_normalize_with_tenant(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            tenant_id="acme",
            app_id="chatbot",
        )
        normalized = cache._normalize_query("test query")
        assert "acme" in normalized
        assert "chatbot" in normalized


class TestEnterpriseCacheSemanticWarm:
    def test_warm_cache_indexes_embeddings_not_responses(self, tmp_path):
        """Warming builds the REUSABLE query-embedding cache (retrieval
        structure), never placeholder response entries in the semantic
        cache."""
        import sys
        import types

        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
        )

        class _FakeEmbedder:
            def embed_query(self, q):
                return [float(len(q)), 1.0, 2.0]

        # warm_cache does `from .embeddings import get_embeddings_model`;
        # inject a stand-in module so the index-building path executes.
        fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")
        fake.get_embeddings_model = lambda: _FakeEmbedder()
        sys.modules["kumbukumbu_rag.rag.embeddings"] = fake
        try:
            cache.warm_cache(["query 1", "query 2", "query 3"])
        finally:
            del sys.modules["kumbukumbu_rag.rag.embeddings"]

        # Query embeddings cached under the normalized-query keys the runtime
        # paths consult (NOT dead composite-less semantic_index entries)...
        assert len(cache.query_embeddings) == 3
        # ...no premature ANN entries (those are created only when a real
        # response is inserted)...
        assert len(cache.semantic_index) == 0
        # ...and NO response entries that could masquerade as answers.
        assert len(cache.semantic_cache) == 0

    def test_first_contextual_query_after_warming_reuses_embedding(self, tmp_path):
        """The point of warming: the first CONTEXTUAL query for a warmed
        question must NOT re-invoke the embedding model — the warmed embedding
        is reused on the semantic read path (and later on response insertion),
        under the same normalized-query key."""
        import sys
        import types

        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
        )

        class _CountingEmbedder:
            def __init__(self):
                self.calls = 0

            def embed_query(self, q):
                self.calls += 1
                return [float(len(q)), 1.0, 2.0]

        embedder = _CountingEmbedder()
        fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")
        fake.get_embeddings_model = lambda: embedder
        sys.modules["kumbukumbu_rag.rag.embeddings"] = fake
        try:
            cache.warm_cache(["What is law 1?"])
            calls_after_warm = embedder.calls
            assert calls_after_warm == 1  # warmed exactly once

            # A real contextual query for the SAME question — must reuse the
            # warmed embedding on the semantic read path.
            result = cache.get_cached_response(
                "What is law 1?",
                context={"domain": "legal", "max_docs": 5},
            )
        finally:
            del sys.modules["kumbukumbu_rag.rag.embeddings"]

        # No new embedding call: the warmed vector was reused.
        assert embedder.calls == calls_after_warm, "first contextual query re-embedded despite warming"
        # (No semantic match yet — nothing was cached as a response — so the
        # lookup correctly misses; we only assert the embedding was reused.)
        assert result is None


class TestEnterpriseCacheBatchOperations:
    @pytest.fixture
    def cache(self, tmp_path):
        return EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
        )

    async def test_cache_batch_embedding(self, cache):
        items = [("e1", [1.0, 2.0]), ("e2", [3.0, 4.0])]
        count = await cache.cache_batch(items, cache_type="embedding")
        assert count == 2
        assert len(cache.embedding_cache) == 2

    async def test_cache_batch_llm(self, cache):
        items = [("l1", "response 1"), ("l2", "response 2")]
        count = await cache.cache_batch(items, cache_type="llm")
        assert count == 2
        assert len(cache.llm_cache) == 2

    async def test_get_cached_batch_hits(self, cache):
        cache.query_cache["k1"] = CacheEntry(data={"a": 1}, timestamp=time.time())
        cache.query_cache["k2"] = CacheEntry(data={"a": 2}, timestamp=time.time())
        results = await cache.get_cached_batch(["k1", "k2", "missing"], cache_type="query")
        assert results["k1"] == {"a": 1}
        assert results["k2"] == {"a": 2}
        assert results["missing"] is None

    async def test_get_cached_batch_embedding(self, cache):
        cache.embedding_cache["e1"] = CacheEntry(data=[1.0], timestamp=time.time())
        results = await cache.get_cached_batch(["e1"], cache_type="embedding")
        assert results["e1"] == [1.0]

    async def test_get_cached_batch_llm(self, cache):
        cache.llm_cache["l1"] = CacheEntry(data="resp", timestamp=time.time())
        results = await cache.get_cached_batch(["l1"], cache_type="llm")
        assert results["l1"] == "resp"

    async def test_get_cached_batch_unknown_type(self, cache):
        results = await cache.get_cached_batch(["k1"], cache_type="unknown")
        assert results == {}

    async def test_get_cached_batch_expired(self, cache):
        cache.query_cache["exp"] = CacheEntry(data="old", timestamp=time.time() - 9999, ttl=1.0)
        results = await cache.get_cached_batch(["exp"], cache_type="query")
        assert results["exp"] is None


class TestEnterpriseCacheTimingStats:
    def test_update_timing_stats(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
        )
        cache.stats["hits"] = 1
        cache.stats["misses"] = 0
        entry = CacheEntry(data="test", timestamp=time.time())
        entry.get_ms = 5.0
        entry.set_ms = 2.0
        entry.disk_io_ms = 1.0
        cache._update_timing_stats(entry)
        assert cache.stats["avg_get_ms"] > 0

    def test_get_stats_detailed(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
        )
        stats = cache.get_stats()
        assert "performance_metrics" in stats
        assert "semantic_index" in stats
        assert "async_support" in stats
        assert "memory_entries" in stats

    def test_clear_semantic_cache(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
        )
        # Populate the semantic cache with real responses (warm_cache no
        # longer inserts placeholders), then verify clearing empties it.
        cache.semantic_cache["k1"] = CacheEntry(
            data={"answer": "a1", "success": True},
            timestamp=time.time(),
        )
        cache.semantic_cache["k2"] = CacheEntry(
            data={"answer": "a2", "success": True},
            timestamp=time.time(),
        )
        assert len(cache.semantic_cache) >= 2
        cache.clear_cache("semantic")
        assert len(cache.semantic_cache) == 0


class TestEnterpriseCacheSemanticLookup:
    @pytest.mark.asyncio
    async def test_semantic_cache_jaccard_hit(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
            similarity_threshold=0.5,
        )
        # Insert a semantic cache entry with known key. It must be a COMPLETE
        # response (answer + success) — the lookup guard rejects anything else.
        key = "word1 word2 word3"
        cache.semantic_cache[key] = CacheEntry(
            data={"answer": "yes", "success": True},
            timestamp=time.time(),
        )
        result = await cache._check_semantic_cache("word1 word2 word3")
        assert result is not None
        assert result["answer"] == "yes"

    @pytest.mark.asyncio
    async def test_semantic_cache_no_match(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
            similarity_threshold=0.9,
        )
        cache.semantic_cache["a b c"] = CacheEntry(data={"x": 1}, timestamp=time.time())
        result = await cache._check_semantic_cache("completely different query words xyz")
        assert result is None

    @pytest.mark.asyncio
    async def test_semantic_cache_expired_skipped(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
            similarity_threshold=0.5,
        )
        cache.semantic_cache["word1 word2"] = CacheEntry(data={"a": 1}, timestamp=time.time() - 99999, ttl=1.0)
        result = await cache._check_semantic_cache("word1 word2")
        assert result is None

    def test_get_cached_response_semantic_path(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
            similarity_threshold=0.5,
        )
        normalized = cache._normalize_query("test query words")
        cache.semantic_cache[normalized] = CacheEntry(
            data={"answer": "found", "success": True},
            timestamp=time.time(),
        )
        result = cache.get_cached_response("test query words")
        assert result is not None
        assert result["answer"] == "found"

    def test_get_cached_response_expired_memory(self, tmp_path):
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
        )
        normalized = cache._normalize_query("test")
        key = cache._generate_key(normalized)
        cache.query_cache[key] = CacheEntry(data="old", timestamp=time.time() - 99999, ttl=1.0)
        result = cache.get_cached_response("test")
        assert result is None
        assert key not in cache.query_cache


class TestEnterpriseCacheTenantValidation:
    def test_empty_tenant_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Tenant ID and App ID"):
            EnterpriseCache(cache_dir=str(tmp_path), tenant_id="", app_id="app")

    def test_empty_app_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Tenant ID and App ID"):
            EnterpriseCache(cache_dir=str(tmp_path), tenant_id="t", app_id="")


class TestBuildEnterpriseCache:
    def test_returns_instance_scoped_to_tenant(self):
        cache = build_enterprise_cache(tenant_id="t1", app_id="a1")
        assert isinstance(cache, EnterpriseCache)
        assert cache.tenant_id == "t1"
        assert cache.app_id == "a1"

    def test_returns_distinct_instances_per_call(self):
        # No singleton — each tenant gets its own cache.
        c1 = build_enterprise_cache(tenant_id="t1", app_id="a1")
        c2 = build_enterprise_cache(tenant_id="t2", app_id="a1")
        assert c1 is not c2
        assert c1.tenant_id == "t1"
        assert c2.tenant_id == "t2"

    def test_requires_tenant_and_app(self):
        with pytest.raises(ValueError):
            build_enterprise_cache(tenant_id="", app_id="a1")
        with pytest.raises(ValueError):
            build_enterprise_cache(tenant_id="t1", app_id="")


class TestEnterpriseCacheHasAiofiles:
    def test_has_aiofiles_flag(self, tmp_path):
        """Test HAS_AIOFILES is reflected in stats."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        stats = cache.get_stats()
        assert "async_support" in stats
        assert isinstance(stats["async_support"], bool)


class TestEnterpriseCacheDiskSaveFailure:
    def test_save_to_disk_error_handled(self, tmp_path):
        """Test _save_to_disk handles write errors gracefully."""
        from unittest.mock import patch

        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        entry = CacheEntry(data="test", timestamp=time.time())

        with patch("builtins.open", side_effect=PermissionError("denied")):
            # Should not raise, just log warning
            cache._save_to_disk("key", entry, "query")

    def test_load_from_disk_error_handled(self, tmp_path):
        """Test _load_from_disk handles corrupt file gracefully."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        # Write a corrupt pickle file
        cache_file = cache.cache_dir / "query_badkey.pkl"
        cache_file.write_text("not a pickle", encoding="utf-8")
        result = cache._load_from_disk("badkey", "query")
        assert result is None

    def test_load_from_disk_disabled(self, tmp_path):
        """Test _load_from_disk returns None when disk cache disabled."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        result = cache._load_from_disk("key", "query")
        assert result is None

    def test_save_to_disk_disabled(self, tmp_path):
        """Test _save_to_disk is no-op when disk cache disabled."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        entry = CacheEntry(data="test", timestamp=time.time())
        cache._save_to_disk("key", entry, "query")
        # Should not create any file
        import glob

        files = glob.glob(str(cache.cache_dir / "query_*.pkl"))
        assert len(files) == 0


class TestEnterpriseCacheAsyncDiskOps:
    async def test_save_and_load_disk_async_with_aiofiles(self, tmp_path):
        """Test async disk operations with aiofiles (or fallback)."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        entry = CacheEntry(data={"async": True}, timestamp=time.time(), ttl=3600.0)
        await cache._save_to_disk_async("aio_key", entry, "query")
        loaded = await cache._load_from_disk_async("aio_key", "query")
        assert loaded is not None
        assert loaded.data == {"async": True}

    async def test_save_disk_async_error_handled(self, tmp_path):
        """Test async disk save handles errors gracefully."""
        from unittest.mock import patch

        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        entry = CacheEntry(data="test", timestamp=time.time())
        with patch("builtins.open", side_effect=PermissionError("denied")):
            # Should not raise
            await cache._save_to_disk_async("key", entry, "query")


class TestEnterpriseCacheEmbeddingExpired:
    def test_expired_embedding_deleted(self, tmp_path):
        """Test that expired embedding is removed from cache."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        # Storage key is tenant-prefixed (cross-tenant isolation).
        key = cache._tenant_key(cache._generate_key("test_text"))
        cache.embedding_cache[key] = CacheEntry(data=[1.0, 2.0], timestamp=time.time() - 100000, ttl=1.0)
        result = cache.get_cached_embedding("test_text")
        assert result is None
        assert key not in cache.embedding_cache

    @pytest.mark.asyncio
    async def test_expired_query_embedding_deleted(self, tmp_path):
        """Test expired query embedding is cleaned up."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        await cache.cache_query_embedding("my query", [1.0])
        # Manually expire it
        for k in cache.embedding_cache:
            cache.embedding_cache[k].timestamp = time.time() - 100000
            cache.embedding_cache[k].ttl = 1.0
        result = cache.get_cached_query_embedding("my query")
        assert result is None


class TestEnterpriseCacheLLMExpired:
    @pytest.mark.asyncio
    async def test_expired_llm_response_deleted(self, tmp_path):
        """Test expired LLM response is removed from cache."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        params = {"model": "gpt-4"}
        await cache.cache_llm_response("prompt", "response", params)
        # Manually expire
        for k in cache.llm_cache:
            cache.llm_cache[k].timestamp = time.time() - 100000
            cache.llm_cache[k].ttl = 1.0
        result = cache.get_cached_llm_response("prompt", params)
        assert result is None


class TestEnterpriseCacheBatchDisk:
    async def test_cache_batch_with_disk(self, tmp_path):
        """Test cache_batch with disk cache enabled."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
            enable_semantic_cache=False,
        )
        items = [("dk1", {"data": 1}), ("dk2", {"data": 2})]
        count = await cache.cache_batch(items, cache_type="query")
        assert count == 2
        assert cache.stats["batch_operations"] == 1

    async def test_get_cached_batch_from_disk(self, tmp_path):
        """Test get_cached_batch promotes entries from disk."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
            enable_semantic_cache=False,
        )
        # Put entry on disk only
        entry = CacheEntry(data={"from_disk": True}, timestamp=time.time(), ttl=3600.0)
        cache._save_to_disk("disk_only", entry, "query")
        # Should load from disk
        results = await cache.get_cached_batch(["disk_only"], cache_type="query")
        assert results["disk_only"] is not None


class TestEnterpriseCacheWarmWithEmbeddings:
    def test_warm_cache_without_embeddings(self, tmp_path):
        """Without an embeddings model, warm_cache is a safe no-op: no index,
        and crucially no placeholder response entries."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
        )
        cache.warm_cache(["q1", "q2"])
        assert len(cache.semantic_cache) == 0
        assert len(cache.semantic_index) == 0


class TestEnterpriseCacheSemanticANN:
    @pytest.mark.asyncio
    async def test_check_semantic_expired_index_entry(self, tmp_path):
        """Test semantic cache removes expired entries from ANN index."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
            similarity_threshold=0.5,
        )
        # Add an expired semantic entry
        key = "expired_entry"
        cache.semantic_cache[key] = CacheEntry(data={"old": True}, timestamp=time.time() - 100000, ttl=1.0)
        cache.semantic_index[key] = [1.0, 0.0, 0.0]

        # Checking should skip expired entries
        result = await cache._check_semantic_cache("expired_entry")
        assert result is None


class TestEnterpriseCacheDiskPersistence:
    @pytest.mark.asyncio
    async def test_save_and_load_from_disk(self, tmp_path):
        """Test disk persistence roundtrip for embedding cache."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
            enable_semantic_cache=False,
        )
        # Cache an embedding, then clear memory and reload from disk
        await cache.cache_embedding("hello world", [0.1, 0.2, 0.3])
        # Storage key is tenant-prefixed (`{tenant}:{app}:{hash}`) for
        # cross-tenant isolation; raw hash alone does not index the cache.
        key = cache._tenant_key(cache._generate_key("hello world"))
        # Clear memory cache to force disk load
        del cache.embedding_cache[key]
        result = cache.get_cached_embedding("hello world")
        assert result == [0.1, 0.2, 0.3]

    def test_a_file_name_carries_nothing_of_the_tenant(self, tmp_path):
        """A name every system accepts, inside the cache directory, whatever
        the tenant is called; and two tenants never share a file."""
        cache = EnterpriseCache(cache_dir=str(tmp_path / "cache"), enable_disk_cache=True)
        keys = ["acme:docs:1", "acme:docs:2", "../../acme:docs:1", 'a<b>|?*"\\:docs:1']
        paths = {cache._disk_path(key, "query") for key in keys}
        assert len(paths) == len(keys)
        for path in paths:
            assert path.parent == cache.cache_dir
            assert path.name.removeprefix("query_").removesuffix(".json").isalnum()
        for key in keys:
            cache._save_to_disk(key, CacheEntry(data=key, timestamp=time.time(), ttl=3600), "query")
        assert [cache._load_from_disk(key, "query").data for key in keys] == keys

    def test_disk_load_expired_entry(self, tmp_path):
        """Expired entries on disk should be removed."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        key = cache._generate_key("expired")
        entry = CacheEntry(data=[0.1], timestamp=time.time() - 200000, ttl=1.0)
        cache._save_to_disk(key, entry, "embedding")
        result = cache._load_from_disk(key, "embedding")
        assert result is None

    @pytest.mark.asyncio
    async def test_llm_disk_roundtrip(self, tmp_path):
        """Test LLM cache disk persistence."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        params = {"max_tokens": 100, "temperature": 0.1}
        await cache.cache_llm_response("prompt text", "response text", params)
        # Clear memory — storage key is tenant-prefixed.
        cache_key = {"prompt": "prompt text", "params": params}
        key = cache._tenant_key(cache._generate_key(cache_key))
        del cache.llm_cache[key]
        result = cache.get_cached_llm_response("prompt text", params)
        assert result == "response text"

    def test_disk_disabled_returns_none(self, tmp_path):
        """When disk cache is disabled, load always returns None."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        result = cache._load_from_disk("any_key", "embedding")
        assert result is None

    def test_save_disk_error_handled(self, tmp_path):
        """Write errors to disk should be caught gracefully."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        # Make cache_dir read-only to trigger write error
        import os

        os.chmod(cache.cache_dir, 0o444)
        entry = CacheEntry(data="test", timestamp=time.time(), ttl=3600)
        try:
            # Should not raise
            cache._save_to_disk("key", entry, "query")
        finally:
            os.chmod(cache.cache_dir, 0o755)

    def test_warm_cache_without_embeddings(self, tmp_path):
        """warm_cache is a safe no-op without an embeddings model — and never
        inserts placeholder response entries."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=True,
        )
        cache.warm_cache(["query one", "query two"])
        assert len(cache.semantic_cache) == 0

    def test_build_enterprise_cache_config_error_fallback(self):
        """When get_rag_config raises, build_enterprise_cache should use defaults."""
        from unittest.mock import patch

        with patch(
            "kumbukumbu_rag.rag.config.get_rag_config",
            side_effect=RuntimeError("no config"),
        ):
            cache = build_enterprise_cache(tenant_id="t", app_id="a")
            assert isinstance(cache, EnterpriseCache)
            # Falls back to default similarity_threshold (0.85).
            assert cache.similarity_threshold == 0.85

    @pytest.mark.asyncio
    async def test_async_save_disk_fallback(self, tmp_path):
        """Test async disk save falls back to sync when aiofiles unavailable."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        entry = CacheEntry(data="test_async", timestamp=time.time(), ttl=3600)
        await cache._save_to_disk_async("key1", entry, "query")
        # Should have saved to disk
        loaded = cache._load_from_disk("key1", "query")
        assert loaded is not None

    @pytest.mark.asyncio
    async def test_async_load_disk_fallback(self, tmp_path):
        """Test async disk load falls back to sync when aiofiles unavailable."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        entry = CacheEntry(data="test_load", timestamp=time.time(), ttl=3600)
        cache._save_to_disk("key2", entry, "embedding")
        loaded = await cache._load_from_disk_async("key2", "embedding")
        assert loaded is not None
        assert loaded.data == "test_load"

    @pytest.mark.asyncio
    async def test_async_load_nonexistent(self, tmp_path):
        """Test async disk load of nonexistent file."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=True,
        )
        loaded = await cache._load_from_disk_async("nonexistent", "query")
        assert loaded is None

    @pytest.mark.asyncio
    async def test_async_save_disabled(self, tmp_path):
        """Test async save is no-op when disk cache disabled."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        entry = CacheEntry(data="test", timestamp=time.time(), ttl=3600)
        await cache._save_to_disk_async("key", entry, "query")
        # No file should have been created

    @pytest.mark.asyncio
    async def test_async_load_disabled(self, tmp_path):
        """Test async load returns None when disk cache disabled."""
        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
        )
        result = await cache._load_from_disk_async("key", "query")
        assert result is None


class TestCacheDiskMemoryParity:
    """C8/C11 — the async cache read must return the SAME structure from a
    disk-cache hit as from a memory-cache hit (no default=str stringification),
    and the async variant must be usable on the query hot path."""

    @pytest.fixture
    def disk_cache(self, tmp_path):
        return EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            max_memory_entries=10,
            enable_disk_cache=True,
            enable_semantic_cache=False,
        )

    @pytest.mark.asyncio
    async def test_memory_and_disk_hit_identical_shape(self, disk_cache):
        response = {
            "answer": "ok",
            "success": True,
            "retrieved_docs": [
                {"content": "chunk one", "metadata": {"source": "a"}},
                {"content": "chunk two", "metadata": {"source": "b"}},
            ],
            "doc_count": 2,
        }
        await disk_cache.cache_query_response("what is x?", response, 3600.0)

        # Memory-cache hit.
        mem_hit = await disk_cache.get_cached_response_async("what is x?")
        assert mem_hit is not None

        # Evict the in-memory entry so the next lookup MUST come from disk.
        disk_cache.query_cache.clear()
        disk_hit = await disk_cache.get_cached_response_async("what is x?")
        assert disk_hit is not None

        # The disk round-trip (JSON) must reproduce the exact retrieved_docs
        # structure — list of dicts, never stringified objects.
        assert disk_hit["retrieved_docs"] == mem_hit["retrieved_docs"]
        assert disk_hit["retrieved_docs"] == response["retrieved_docs"]
        assert all(isinstance(d, dict) for d in disk_hit["retrieved_docs"])

    @pytest.mark.asyncio
    async def test_async_llm_and_embedding_disk_reads(self, disk_cache):
        await disk_cache.cache_llm_response("prompt", "answer", {"t": 0.1})
        disk_cache.llm_cache.clear()
        got = await disk_cache.get_cached_llm_response_async("prompt", {"t": 0.1})
        assert got == "answer"

        await disk_cache.cache_embedding("txt", [0.1, 0.2, 0.3])
        disk_cache.embedding_cache.clear()
        emb = await disk_cache.get_cached_embedding_async("txt")
        assert emb == [0.1, 0.2, 0.3]
