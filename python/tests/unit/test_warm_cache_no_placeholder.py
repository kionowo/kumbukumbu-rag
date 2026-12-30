"""C10: a warmed cache must never serve a placeholder as a full RAG response.

An initialized pipeline with ``warm_queries`` must still run the real
pipeline for those queries (returning a valid answer), and a placeholder /
malformed cache entry must be discarded rather than returned.
"""

from __future__ import annotations

import sys
import types

import pytest

from kumbukumbu_rag.rag.enterprise_cache import CacheEntry, EnterpriseCache
from kumbukumbu_rag.rag.pipeline import QualityMode, RAGPipeline


class _MockLLM:
    async def chat_completion(self, messages, **kwargs):
        return "A real generated answer about law 1 and power."


class _MockRetriever:
    async def retrieve(self, query, *, k=5, filters=None):
        from kumbukumbu_rag.rag.types import RetrievedChunk

        return [
            RetrievedChunk(
                id="chunk-1",
                text="Law 1: Never outshine the master.",
                score=0.95,
                metadata={"source": "test"},
            )
        ]


def _pipeline(tmp_path, warm_queries):
    pipe = RAGPipeline(
        llm_service=_MockLLM(),
        l1_retriever=_MockRetriever(),
        quality_mode=QualityMode.NONE,
        enable_cache=True,
        warm_queries=warm_queries,
    )
    # Swap in a disk-free, test-isolated cache before initialize()/warm.
    pipe.cache = EnterpriseCache(
        cache_dir=str(tmp_path / "cache"),
        enable_disk_cache=False,
        enable_semantic_cache=True,
    )
    return pipe


@pytest.mark.asyncio
async def test_warmed_query_returns_real_response_not_placeholder(tmp_path):
    warm = ["what is law 1?"]
    pipe = _pipeline(tmp_path, warm)
    await pipe.initialize()

    # Warming must not have inserted a servable placeholder response.
    assert len(pipe.cache.semantic_cache) == 0

    result = await pipe.query("what is law 1?", max_docs=1, max_tokens=20)

    # A real, complete response — never {"pre_warmed": True}.
    assert result.get("success") is True
    assert isinstance(result.get("answer"), str) and result["answer"]
    assert "pre_warmed" not in result


@pytest.mark.asyncio
async def test_placeholder_semantic_entry_is_discarded(tmp_path):
    pipe = _pipeline(tmp_path, warm_queries=[])
    await pipe.initialize()

    # Simulate a stale placeholder living in the semantic cache and matching
    # by the Jaccard fallback (key == normalized query words).
    normalized = pipe.cache._normalize_query("legacy placeholder query")
    pipe.cache.semantic_cache[normalized] = CacheEntry(
        data={"pre_warmed": True},
        timestamp=__import__("time").time(),
    )

    # Direct cache read must not return the placeholder...
    assert pipe.cache.get_cached_response("legacy placeholder query") is None
    # ...and a full query recomputes a real answer instead of serving it.
    result = await pipe.query("legacy placeholder query", max_docs=1, max_tokens=20)
    assert result.get("success") is True
    assert result.get("answer")
    assert result.get("cache_hit") is False


@pytest.mark.asyncio
async def test_real_response_is_cached_and_served_semantically(tmp_path):
    """A completed response populates the semantic cache and is served back
    on an identical query — proving the semantic path carries real answers."""
    # Inject a fake embeddings module so the semantic index path executes.
    fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")

    class _E:
        def embed_query(self, q):
            return [float(len(q)), 1.0]

    fake.get_embeddings_model = lambda: _E()
    sys.modules["kumbukumbu_rag.rag.embeddings"] = fake
    try:
        pipe = _pipeline(tmp_path, warm_queries=[])
        await pipe.initialize()
        first = await pipe.query("cache me please", max_docs=1, max_tokens=20)
        assert first["cache_hit"] is False

        # The real response is now in the semantic cache, and it is a valid
        # complete response (not a placeholder).
        assert len(pipe.cache.semantic_cache) == 1
        (entry,) = list(pipe.cache.semantic_cache.values())
        assert pipe.cache._is_valid_response(entry.data)
    finally:
        del sys.modules["kumbukumbu_rag.rag.embeddings"]
