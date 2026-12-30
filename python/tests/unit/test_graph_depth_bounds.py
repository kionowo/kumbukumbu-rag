"""C8: graph traversal depth is strictly bounded and per-source neighbor
cardinality is capped on dense graphs.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kumbukumbu_rag.graph_retriever import (
    _MAX_HOPS_CAP,
    GraphRetrievalConfig,
    InMemoryGraphBackend,
    Neo4jGraphBackend,
    gather_neighbors,
)
from kumbukumbu_rag.rag.knowledge_graph import (
    Entity,
    EntityType,
    KnowledgeGraph,
    Relationship,
    RelationType,
)

# ── depth bounds ────────────────────────────────────────────────────


def test_config_rejects_excessive_depth():
    with pytest.raises(ValidationError):
        GraphRetrievalConfig(max_hops=_MAX_HOPS_CAP + 1)


def test_config_rejects_zero_depth():
    with pytest.raises(ValidationError):
        GraphRetrievalConfig(max_hops=0)


def test_config_accepts_depth_at_cap():
    cfg = GraphRetrievalConfig(max_hops=_MAX_HOPS_CAP)
    assert cfg.max_hops == _MAX_HOPS_CAP


def test_hop_bound_rejects_excessive_depth():
    with pytest.raises(ValueError):
        Neo4jGraphBackend._hop_bound(_MAX_HOPS_CAP + 5)


def test_hop_bound_rejects_below_one():
    with pytest.raises(ValueError):
        Neo4jGraphBackend._hop_bound(0)


def test_neighbor_cap_rejects_below_one():
    with pytest.raises(ValueError):
        Neo4jGraphBackend._neighbor_cap(0)


# ── per-source neighbor cap on a dense graph ────────────────────────


def _dense_star(hub: str, n_spokes: int) -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.upsert_entity(Entity(id=hub, name=hub, type=EntityType.PERSON))
    for i in range(n_spokes):
        sid = f"s{i}"
        kg.upsert_entity(Entity(id=sid, name=sid, type=EntityType.PERSON))
        kg.add_relationship(Relationship(source=hub, target=sid, relation=RelationType.MENTIONS, evidence="t"))
    return kg


@pytest.mark.asyncio
async def test_per_source_limit_caps_dense_hub():
    backend = InMemoryGraphBackend(graph=_dense_star("hub", 500))
    neighbors = await backend.neighbors("hub", per_source_limit=50)
    assert len(neighbors) == 50


@pytest.mark.asyncio
async def test_gather_neighbors_bounds_cardinality_on_dense_graph():
    backend = InMemoryGraphBackend(graph=_dense_star("hub", 1000))
    result = await gather_neighbors(backend, ["hub"], per_source_limit=25)
    assert len(result["hub"]) == 25


@pytest.mark.asyncio
async def test_batch_result_cardinality_bounded_across_multiple_hubs():
    kg = KnowledgeGraph()
    for h in ("hubA", "hubB"):
        kg.upsert_entity(Entity(id=h, name=h, type=EntityType.PERSON))
        for i in range(200):
            sid = f"{h}-s{i}"
            kg.upsert_entity(Entity(id=sid, name=sid, type=EntityType.PERSON))
            kg.add_relationship(Relationship(source=h, target=sid, relation=RelationType.MENTIONS, evidence="t"))
    backend = InMemoryGraphBackend(graph=kg)
    result = await backend.neighbors_batch(["hubA", "hubB"], per_source_limit=10)
    assert len(result["hubA"]) == 10
    assert len(result["hubB"]) == 10
