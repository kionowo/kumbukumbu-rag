"""Unit tests for the test-fixture GraphRetriever (under tests/fixtures/).

This exercises the test-only GraphRetriever fixture under
tests/fixtures/, not the production retriever. The production graph
retriever lives at the package root in kumbukumbu_rag.graph_retriever;
never point these tests at it.
"""

from kumbukumbu_rag.rag.knowledge_graph import Entity, KnowledgeGraph, Relationship, RelationType
from tests.fixtures.graph_retriever import GraphRetriever


class TestGraphRetriever:
    def _make_graph(self):
        graph = KnowledgeGraph()
        e1 = Entity(id="1", name="Python", entity_type="language")
        e2 = Entity(id="2", name="Django", entity_type="framework")
        e3 = Entity(id="3", name="Flask", entity_type="framework")
        graph.upsert_entity(e1)
        graph.upsert_entity(e2)
        graph.upsert_entity(e3)
        graph.add_relationship(Relationship(source="1", target="2", relation=RelationType.RELATED_TO))
        graph.add_relationship(Relationship(source="1", target="3", relation=RelationType.RELATED_TO))
        return graph

    def test_invoke_with_match(self):
        graph = self._make_graph()
        retriever = GraphRetriever(graph=graph)
        docs = retriever.invoke("Python")
        assert len(docs) >= 1
        assert "Python" in docs[0].page_content
        assert "entity_id" in docs[0].metadata

    def test_invoke_no_match(self):
        graph = self._make_graph()
        retriever = GraphRetriever(graph=graph)
        docs = retriever.invoke("nonexistent_xyz")
        assert docs == []

    def test_invoke_neighbors_listed(self):
        graph = self._make_graph()
        retriever = GraphRetriever(graph=graph)
        docs = retriever.invoke("Python")
        content = docs[0].page_content
        assert "Django" in content or "Flask" in content

    def test_invoke_partial_match(self):
        graph = self._make_graph()
        retriever = GraphRetriever(graph=graph)
        docs = retriever.invoke("Djan")
        assert len(docs) >= 1
