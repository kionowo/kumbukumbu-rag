"""Unit tests for rag/knowledge_graph.py module."""

from kumbukumbu_rag.rag.knowledge_graph import (
    Entity,
    EntityType,
    KnowledgeGraph,
    Relationship,
    RelationType,
)


class TestEntityType:
    def test_values(self):
        assert EntityType.PERSON == "person"
        assert EntityType.ORG == "organization"
        assert EntityType.CONCEPT == "concept"
        assert EntityType.LAW == "law"


class TestRelationType:
    def test_values(self):
        assert RelationType.MENTIONS == "mentions"
        assert RelationType.DEFINES == "defines"
        assert RelationType.RELATED_TO == "related_to"
        assert RelationType.REFERENCES == "references"


class TestEntity:
    def test_creation(self):
        e = Entity(id="e1", name="Test Entity")
        assert e.id == "e1"
        assert e.name == "Test Entity"
        assert e.type == EntityType.CONCEPT

    def test_custom_type(self):
        e = Entity(id="e1", name="Org", type=EntityType.ORG)
        assert e.type == EntityType.ORG


class TestRelationship:
    def test_creation(self):
        r = Relationship(source="e1", target="e2", relation=RelationType.MENTIONS)
        assert r.source == "e1"
        assert r.target == "e2"
        assert r.relation == RelationType.MENTIONS
        assert r.evidence is None

    def test_with_evidence(self):
        r = Relationship(source="e1", target="e2", relation=RelationType.DEFINES, evidence="page 5")
        assert r.evidence == "page 5"


class TestKnowledgeGraph:
    def test_empty_graph(self):
        kg = KnowledgeGraph()
        assert len(kg.entities) == 0
        assert len(kg.edges) == 0

    def test_upsert_entity(self):
        kg = KnowledgeGraph()
        e = Entity(id="e1", name="Test")
        result = kg.upsert_entity(e)
        assert result.id == "e1"
        assert "e1" in kg.entities

    def test_upsert_overwrites(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="e1", name="V1"))
        kg.upsert_entity(Entity(id="e1", name="V2"))
        assert kg.entities["e1"].name == "V2"

    def test_add_relationship(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="A"))
        kg.upsert_entity(Entity(id="b", name="B"))
        rel = Relationship(source="a", target="b", relation=RelationType.RELATED_TO)
        kg.add_relationship(rel)
        assert len(kg.edges) == 1

    def test_get_neighbors(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="A"))
        kg.upsert_entity(Entity(id="b", name="B"))
        kg.upsert_entity(Entity(id="c", name="C"))
        kg.add_relationship(Relationship(source="a", target="b", relation=RelationType.MENTIONS))
        kg.add_relationship(Relationship(source="a", target="c", relation=RelationType.REFERENCES))
        neighbors = kg.get_neighbors("a")
        assert len(neighbors) == 2
        neighbor_ids = {e.id for e, _ in neighbors}
        assert "b" in neighbor_ids
        assert "c" in neighbor_ids

    def test_get_neighbors_no_edges(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="A"))
        neighbors = kg.get_neighbors("a")
        assert neighbors == []

    def test_get_neighbors_missing_target(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="A"))
        # Add edge to non-existent entity
        kg.add_relationship(Relationship(source="a", target="missing", relation=RelationType.MENTIONS))
        neighbors = kg.get_neighbors("a")
        assert neighbors == []

    def test_query_by_name(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="Alpha"))
        kg.upsert_entity(Entity(id="b", name="Beta"))
        kg.upsert_entity(Entity(id="c", name="AlphaGo"))
        results = kg.query("alpha")
        assert len(results) == 2

    def test_query_case_insensitive(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="HELLO"))
        results = kg.query("hello")
        assert len(results) == 1

    def test_query_empty_string(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="Test"))
        results = kg.query("")
        assert len(results) == 1  # Empty matches everything
