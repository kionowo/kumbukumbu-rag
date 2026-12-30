"""C12: batched graph-neighbor retrieval.

graph_enhanced_query must resolve all result-node neighborhoods with the
fewest round-trips (one batched call on a batching backend; bounded-
concurrency fan-out otherwise), and forward GraphRetrievalConfig.max_hops.
"""

from __future__ import annotations

import asyncio

import pytest

from kumbukumbu_rag.graph_retriever import (
    GraphNode,
    GraphRetrievalConfig,
    InMemoryGraphBackend,
    gather_neighbors,
    graph_enhanced_query,
)
from kumbukumbu_rag.rag.knowledge_graph import (
    Entity,
    EntityType,
    KnowledgeGraph,
    Relationship,
    RelationType,
)

# ── Instrumented backends ───────────────────────────────────────────


class _CountingBatchBackend:
    """Batching backend: one `neighbors_batch` call for all node ids."""

    def __init__(self) -> None:
        self.batch_calls = 0
        self.single_calls = 0
        self.last_max_hops = None
        self.last_per_source_limit = None

    async def neighbors(self, node_id, *, max_hops=1, per_source_limit=None):
        self.single_calls += 1
        self.last_max_hops = max_hops
        self.last_per_source_limit = per_source_limit
        return [GraphNode(id=f"{node_id}-n")]

    async def neighbors_batch(self, node_ids, *, max_hops=1, per_source_limit=None):
        self.batch_calls += 1
        self.last_max_hops = max_hops
        self.last_per_source_limit = per_source_limit
        return {nid: [GraphNode(id=f"{nid}-n")] for nid in node_ids}


class _CountingSingleBackend:
    """Non-batching backend: only `neighbors`. Tracks concurrency."""

    def __init__(self, delay=0.0) -> None:
        self.single_calls = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.delay = delay

    async def neighbors(self, node_id, *, max_hops=1, per_source_limit=None):
        self.single_calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1
        return [GraphNode(id=f"{node_id}-n")]


class _FakeRAGService:
    """Returns k results with distinct document ids."""

    def __init__(self, k):
        self._k = k

    async def query(self, query, k=None):
        from kumbukumbu_rag.rag_service import QueryResult

        n = k or self._k
        return [
            QueryResult(document_id=f"d{i}", chunk_id=f"c{i}", text=f"t{i}", score=1.0, metadata={}) for i in range(n)
        ]


# ── gather_neighbors ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_gather_uses_single_batch_call_when_available():
    backend = _CountingBatchBackend()
    result = await gather_neighbors(backend, [f"d{i}" for i in range(10)])
    assert backend.batch_calls == 1
    assert backend.single_calls == 0  # never fell back to per-node
    assert len(result) == 10


@pytest.mark.asyncio
async def test_gather_bounded_concurrency_fallback():
    backend = _CountingSingleBackend(delay=0.02)
    ids = [f"d{i}" for i in range(20)]
    result = await gather_neighbors(backend, ids, concurrency=4)
    assert backend.single_calls == 20
    assert len(result) == 20
    assert backend.max_in_flight > 1  # concurrent, not sequential
    assert backend.max_in_flight <= 4  # bounded


@pytest.mark.asyncio
async def test_gather_forwards_max_hops():
    backend = _CountingBatchBackend()
    await gather_neighbors(backend, ["d0"], max_hops=3)
    assert backend.last_max_hops == 3


# ── request-count benchmark across increasing k ─────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("k", [1, 5, 20, 50])
async def test_batching_backend_is_one_request_regardless_of_k(k):
    backend = _CountingBatchBackend()
    rag = _FakeRAGService(k)
    results = await graph_enhanced_query(rag, backend, "q", k=k)
    assert len(results) == k
    # A k-result query is ONE neighbor round-trip, not k of them.
    assert backend.batch_calls == 1
    assert backend.single_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("k", [1, 5, 20])
async def test_non_batching_backend_bounded_concurrency(k):
    backend = _CountingSingleBackend(delay=0.005)
    rag = _FakeRAGService(k)
    await graph_enhanced_query(rag, backend, "q", k=k)
    assert backend.single_calls == k
    if k > 4:
        assert backend.max_in_flight > 1  # overlapped, not sequential


@pytest.mark.asyncio
async def test_graph_enhanced_query_forwards_config_max_hops():
    backend = _CountingBatchBackend()
    rag = _FakeRAGService(3)
    await graph_enhanced_query(
        rag,
        backend,
        "q",
        k=3,
        config=GraphRetrievalConfig(max_hops=2),
    )
    assert backend.last_max_hops == 2


# ── InMemory backend batched API parity ─────────────────────────────


@pytest.mark.asyncio
async def test_in_memory_neighbors_batch_matches_single():
    kg = KnowledgeGraph()
    kg.upsert_entity(Entity(id="a", name="Alice", type=EntityType.PERSON))
    kg.upsert_entity(Entity(id="b", name="Bob", type=EntityType.PERSON))
    kg.upsert_entity(Entity(id="c", name="Carol", type=EntityType.PERSON))
    kg.add_relationship(Relationship(source="a", target="b", relation=RelationType.MENTIONS, evidence="t"))
    kg.add_relationship(Relationship(source="a", target="c", relation=RelationType.MENTIONS, evidence="t"))
    backend = InMemoryGraphBackend(graph=kg)

    batched = await backend.neighbors_batch(["a", "b"])
    assert {n.id for n in batched["a"]} == {"b", "c"}
    assert batched["b"] == await backend.neighbors("b")
