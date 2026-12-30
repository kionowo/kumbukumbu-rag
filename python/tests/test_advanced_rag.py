"""Integration tests for advanced RAG capabilities.

These tests exercise the optional plugin-style features built on top of the
basic :class:`kumbukumbu_rag.RAGService`:

- Graph-enhanced retrieval using an in-memory knowledge graph backend
- Streaming retrieval with incremental events
- LLM-based contextual compression
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pytest

from kumbukumbu_rag import (
    ChunkingSettings,
    DocumentInput,
    EmbeddingConfig,
    QueryConfig,
    QueryResult,
    RAGService,
    RAGServiceConfig,
    VectorStoreBackend,
    VectorStoreConfig,
)
from kumbukumbu_rag.graph_retriever import (
    GraphRetrievalConfig,
    InMemoryGraphBackend,
    graph_enhanced_query,
)
from kumbukumbu_rag.query_context_compressor import ContextCompressionConfig, ContextCompressor
from kumbukumbu_rag.rag.knowledge_graph import Entity, EntityType, KnowledgeGraph, Relationship, RelationType
from kumbukumbu_rag.streaming import RAGEventEmitter, stream_query_results


class DummyEmbeddingBackend:
    """Deterministic embedding backend used for tests.

    Embeds text as a single scalar equal to its length, ensuring dimension 1.
    """

    def __init__(self) -> None:
        self._dims = 1

    @property
    def dims(self) -> int:
        return self._dims

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return [[float(len(t))] for t in texts]


@pytest.mark.asyncio
async def test_graph_enhanced_query_adds_neighbors_metadata() -> None:
    """Graph-enhanced query should annotate results with graph_neighbors."""

    config = RAGServiceConfig(
        chunking=ChunkingSettings(strategy="sentence", min_chunk_size=4, max_chunk_size=50, overlap=0),
        embedding=EmbeddingConfig(model="dummy", dims=1),
        vectorstore=VectorStoreConfig(
            backend=VectorStoreBackend.IN_MEMORY,
            dimension=1,
            metric="cosine",
        ),
        query=QueryConfig(default_k=3, score_threshold=None, enable_rerank=False),
    )

    rag = RAGService(config, embedding_backend=DummyEmbeddingBackend())

    await rag.ingest(
        [
            DocumentInput(id="doc-1", text="alpha text", metadata={"domain": "a"}),
            DocumentInput(id="doc-2", text="beta text", metadata={"domain": "b"}),
        ]
    )

    # Build a simple in-memory knowledge graph linking doc-1 -> doc-2
    kg = KnowledgeGraph()
    e1 = kg.upsert_entity(Entity(id="doc-1", name="Doc 1", type=EntityType.CONCEPT))
    e2 = kg.upsert_entity(Entity(id="doc-2", name="Doc 2", type=EntityType.CONCEPT))
    kg.add_relationship(
        Relationship(source=e1.id, target=e2.id, relation=RelationType.RELATED_TO, evidence="test"),
    )

    backend = InMemoryGraphBackend(graph=kg)

    enhanced: List[QueryResult] = await graph_enhanced_query(
        rag_service=rag,
        graph_backend=backend,
        query="text",
        k=2,
        config=GraphRetrievalConfig(max_hops=1, graph_weight=0.5),
    )

    assert enhanced
    # Each result should have a graph_neighbors list in metadata
    assert all("graph_neighbors" in r.metadata for r in enhanced)


@pytest.mark.asyncio
async def test_stream_query_results_emits_events() -> None:
    """Streaming helper should emit retrieval events and still return results."""

    config = RAGServiceConfig(
        chunking=ChunkingSettings(),
        embedding=EmbeddingConfig(model="dummy", dims=1),
        vectorstore=VectorStoreConfig(
            backend=VectorStoreBackend.IN_MEMORY,
            dimension=1,
            metric="cosine",
        ),
        query=QueryConfig(default_k=3, score_threshold=None, enable_rerank=False),
    )

    rag = RAGService(config, embedding_backend=DummyEmbeddingBackend())

    await rag.ingest([DocumentInput(id="doc-1", text="hello world", metadata={"tag": "x"})])

    events: List[Dict[str, Any]] = []

    def writer(event: Dict[str, Any]) -> None:
        events.append(event)

    emitter = RAGEventEmitter(writer=writer)
    results = await stream_query_results(rag, "hello", k=1, emitter=emitter)

    assert results
    # We expect at least retrieval_start and documents_found events
    event_types = {e["type"] for e in events}
    assert "retrieval_start" in event_types
    assert "documents_found" in event_types
    assert any(e["type"] == "document_retrieved" for e in events)


@pytest.mark.asyncio
async def test_context_compressor_uses_llm_when_enabled() -> None:
    """ContextCompressor should call the LLM service when enabled."""

    class DummyLLM:
        def __init__(self) -> None:
            self.calls: List[str] = []

        async def generate_response(self, prompt: str) -> str:  # pragma: no cover - trivial
            self.calls.append(prompt)
            return "compressed context"

    llm = DummyLLM()
    compressor = ContextCompressor(
        config=ContextCompressionConfig(enabled=True, max_chunks=5),
        llm_service=llm,
    )

    results = [
        QueryResult(document_id="d1", chunk_id="c1", text="chunk one", score=1.0, metadata={}),
        QueryResult(document_id="d2", chunk_id="c2", text="chunk two", score=0.9, metadata={}),
    ]

    out = await compressor.compress_from_results("test query", results)

    assert out == "compressed context"
    assert llm.calls, "LLM service should have been invoked when compression is enabled"


@pytest.mark.asyncio
async def test_context_compressor_fallback_when_disabled() -> None:
    """When disabled, compressor should just join texts without using LLM."""

    class DummyLLMNoop:
        async def generate_response(self, prompt: str) -> str:  # pragma: no cover
            raise AssertionError("Should not be called when compression disabled")

    compressor = ContextCompressor(
        config=ContextCompressionConfig(enabled=False, max_chunks=2),
        llm_service=DummyLLMNoop(),
    )

    results = [
        QueryResult(document_id="d1", chunk_id="c1", text="chunk one", score=1.0, metadata={}),
        QueryResult(document_id="d2", chunk_id="c2", text="chunk two", score=0.9, metadata={}),
    ]

    out = await compressor.compress_from_results("test query", results)
    assert "chunk one" in out and "chunk two" in out
