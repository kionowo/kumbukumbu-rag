"""Integration tests for the Rust core Python bindings.

These tests assume the extension module has been built and the
`kumbukumbu_rag` Python package is importable.
"""

from __future__ import annotations

import os
from typing import List

import pytest

import kumbukumbu_rag


def test_chunker_basic() -> None:
    """Chunker should split text and return non-empty chunk list."""

    chunker = kumbukumbu_rag.Chunker()
    chunks = chunker.chunk("Hello world. This is a test document.")

    assert isinstance(chunks, list)
    assert chunks
    first = chunks[0]
    assert isinstance(first.text, str)
    assert isinstance(first.chunk_id, str)


@pytest.mark.asyncio
async def test_vector_store_in_memory_roundtrip() -> None:
    """VectorStore should support basic upsert/search/count operations."""

    store = kumbukumbu_rag.VectorStore(dimension=2)

    await store.upsert(1, [1.0, 0.0], {"text": "hello"})
    await store.upsert(2, [0.0, 1.0], {"text": "world"})

    count = await store.count()
    assert count == 2

    results: List[kumbukumbu_rag.SearchResult] = await store.search([1.0, 0.0], 1)
    assert results
    assert results[0].id == 1
    assert isinstance(results[0].score, float)


@pytest.mark.asyncio
async def test_metadata_roundtrip_structured() -> None:
    """Metadata stored via upsert should be returned as a structured dict by search."""

    store = kumbukumbu_rag.VectorStore(dimension=2)

    metadata = {"document_id": "doc-1", "text": "hello world", "version": 3, "active": True}
    await store.upsert(1, [1.0, 0.0], metadata)

    results = await store.search([1.0, 0.0], 1)
    assert results
    payload = results[0].payload

    # Payload must come back as a dict, not a JSON string
    assert isinstance(payload, dict), f"Expected dict payload, got {type(payload)}: {payload!r}"
    assert payload["document_id"] == "doc-1"
    assert payload["text"] == "hello world"
    assert payload["version"] == 3
    assert payload["active"] is True


@pytest.mark.asyncio
async def test_metadata_roundtrip_none_payload() -> None:
    """Upsert without metadata should return None payload from search."""

    store = kumbukumbu_rag.VectorStore(dimension=2)

    await store.upsert(1, [1.0, 0.0], None)

    results = await store.search([1.0, 0.0], 1)
    assert results
    assert results[0].payload is None


@pytest.mark.asyncio
async def test_embedding_provider_constructible() -> None:
    """EmbeddingProvider can be instantiated without performing network calls.

    This only validates configuration wiring; the `embed` method is not
    invoked here because it would require a live OpenAI-compatible endpoint.
    """

    provider = kumbukumbu_rag.EmbeddingProvider(
        base_url="https://api.openai.com", model="text-embedding-3-small", api_key="sk-test", dims=1536
    )

    assert provider.dims == 1536
    assert isinstance(provider.name, str)


@pytest.mark.asyncio
async def test_cache_metrics_snapshot() -> None:
    """Cache should expose metrics even if Redis is unavailable.

    This test only constructs the Cache if `KUMBUKUMBU_RAG_REDIS_URL` is configured, to
    avoid requiring Redis in all environments.
    """

    redis_url = os.getenv("KUMBUKUMBU_RAG_REDIS_URL")
    if not redis_url:
        pytest.skip("KUMBUKUMBU_RAG_REDIS_URL not set; skipping cache integration test")

    cache = kumbukumbu_rag.Cache(
        l1_capacity=16,
        redis_url=redis_url,
        redis_prefix="test_py",
        default_ttl_seconds=1,
    )

    await cache.set("k", "v", 1)
    value = await cache.get("k")
    assert value == "v"

    metrics = cache.metrics()
    assert isinstance(metrics.l1_hits, int)
    assert isinstance(metrics.total_gets, int)
