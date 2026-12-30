"""C2: semantic cache must not reuse an answer across different retrieval/
generation contexts (domain, quality mode, limits), even for an identical
question with an identical embedding.
"""

from __future__ import annotations

import sys
import types

import pytest

from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache


class _ConstEmbedder:
    """Every query embeds to the SAME vector — so any context gate, not the
    embedding, is what separates entries."""

    def embed_query(self, q):
        return [1.0, 0.0, 0.0]


@pytest.fixture(autouse=True)
def _fake_embeddings():
    fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")
    fake.get_embeddings_model = lambda: _ConstEmbedder()
    sys.modules["kumbukumbu_rag.rag.embeddings"] = fake
    yield
    del sys.modules["kumbukumbu_rag.rag.embeddings"]


def _cache(tmp_path):
    return EnterpriseCache(
        cache_dir=str(tmp_path / "c"),
        enable_disk_cache=False,
        enable_semantic_cache=True,
        similarity_threshold=0.5,
    )


def _resp(answer):
    return {"answer": answer, "success": True}


@pytest.mark.asyncio
async def test_same_question_different_domain_not_shared(tmp_path):
    c = _cache(tmp_path)
    await c.cache_query_response(
        "what is the rule?",
        _resp("legal answer"),
        context={"domain": "legal", "quality_mode": "hybrid"},
    )
    # Same question + same embedding, DIFFERENT domain → must miss.
    hit = c.get_cached_response(
        "what is the rule?",
        context={"domain": "medical", "quality_mode": "hybrid"},
    )
    assert hit is None
    # Same domain → hits and returns the right answer.
    hit_same = c.get_cached_response(
        "what is the rule?",
        context={"domain": "legal", "quality_mode": "hybrid"},
    )
    assert hit_same is not None and hit_same["answer"] == "legal answer"


@pytest.mark.asyncio
async def test_same_question_different_quality_mode_not_shared(tmp_path):
    c = _cache(tmp_path)
    await c.cache_query_response(
        "explain X",
        _resp("full-mode answer"),
        context={"domain": "d", "quality_mode": "full"},
    )
    assert (
        c.get_cached_response(
            "explain X",
            context={"domain": "d", "quality_mode": "none"},
        )
        is None
    )


@pytest.mark.asyncio
async def test_same_question_different_limits_not_shared(tmp_path):
    c = _cache(tmp_path)
    await c.cache_query_response(
        "explain X",
        _resp("k5 answer"),
        context={"domain": "d", "max_docs": 5, "max_tokens": 100},
    )
    assert (
        c.get_cached_response(
            "explain X",
            context={"domain": "d", "max_docs": 2, "max_tokens": 100},
        )
        is None
    )


@pytest.mark.asyncio
async def test_context_gate_applies_to_jaccard_fallback(tmp_path):
    # No embeddings model → the ANN path fails and the Jaccard fallback runs;
    # the context gate must still separate domains.
    del sys.modules["kumbukumbu_rag.rag.embeddings"]  # force ANN failure
    try:
        c = _cache(tmp_path)
        await c.cache_query_response(
            "same words here",
            _resp("A"),
            context={"domain": "a"},
        )
        assert (
            c.get_cached_response(
                "same words here",
                context={"domain": "b"},
            )
            is None
        )
    finally:
        fake = types.ModuleType("kumbukumbu_rag.rag.embeddings")
        fake.get_embeddings_model = lambda: _ConstEmbedder()
        sys.modules["kumbukumbu_rag.rag.embeddings"] = fake


@pytest.mark.asyncio
async def test_sidecar_context_map_bounded_to_semantic_cache(tmp_path):
    c = _cache(tmp_path)
    c.max_semantic_cache_size = 3
    for i in range(10):
        await c.cache_query_response(
            f"q{i}",
            _resp(f"a{i}"),
            context={"domain": "d", "n": i},
        )
    # semantic_context never outgrows semantic_cache after pruning.
    assert len(c.semantic_context) <= len(c.semantic_cache)
