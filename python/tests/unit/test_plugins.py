"""Unit tests for graph_retriever and streaming plugins."""

from typing import Any, Dict, List

import pytest

from kumbukumbu_rag.graph_retriever import (
    GraphBackendType,
    GraphNode,
    GraphRetrievalConfig,
    InMemoryGraphBackend,
    NetworkXGraphBackend,
)
from kumbukumbu_rag.rag.knowledge_graph import Entity, EntityType, KnowledgeGraph, Relationship, RelationType
from kumbukumbu_rag.streaming import RAGEventEmitter, RAGStreamEvent


class TestGraphNode:
    """Test GraphNode data model."""

    @pytest.mark.unit
    def test_graph_node_creation(self):
        """Test GraphNode creation."""
        node = GraphNode(
            id="node-1",
            labels=["Person", "Expert"],
            properties={"name": "John", "expertise": "ML"},
        )

        assert node.id == "node-1"
        assert node.labels == ["Person", "Expert"]
        assert node.properties["name"] == "John"

    @pytest.mark.unit
    def test_graph_node_defaults(self):
        """Test GraphNode with default values."""
        node = GraphNode(id="node-2")

        assert node.id == "node-2"
        assert node.labels == []
        assert node.properties == {}


class TestGraphBackendType:
    """Test GraphBackendType enum."""

    @pytest.mark.unit
    def test_graph_backend_types(self):
        """Test available graph backend types."""
        assert GraphBackendType.IN_MEMORY.value == "in_memory"
        assert GraphBackendType.NETWORKX.value == "networkx"
        assert GraphBackendType.NEO4J.value == "neo4j"


class TestInMemoryGraphBackend:
    """Test InMemoryGraphBackend."""

    @pytest.mark.unit
    async def test_in_memory_backend_neighbors_single_hop(self):
        """Test InMemoryGraphBackend neighbors with single hop."""
        kg = KnowledgeGraph()
        e1 = kg.upsert_entity(Entity(id="e1", name="Entity 1", type=EntityType.CONCEPT))
        e2 = kg.upsert_entity(Entity(id="e2", name="Entity 2", type=EntityType.CONCEPT))
        kg.add_relationship(Relationship(source=e1.id, target=e2.id, relation=RelationType.RELATED_TO, evidence="test"))

        backend = InMemoryGraphBackend(graph=kg)
        neighbors = await backend.neighbors("e1", max_hops=1)

        assert len(neighbors) > 0
        assert any(n.id == "e2" for n in neighbors)

    @pytest.mark.unit
    async def test_in_memory_backend_rejects_multihop(self):
        """Test InMemoryGraphBackend rejects max_hops > 1."""
        kg = KnowledgeGraph()
        backend = InMemoryGraphBackend(graph=kg)

        with pytest.raises(NotImplementedError, match="only supports max_hops=1"):
            await backend.neighbors("test", max_hops=2)

    @pytest.mark.unit
    async def test_in_memory_backend_nonexistent_node(self):
        """Test InMemoryGraphBackend with nonexistent node."""
        kg = KnowledgeGraph()
        backend = InMemoryGraphBackend(graph=kg)

        neighbors = await backend.neighbors("nonexistent", max_hops=1)
        assert neighbors == []


class TestNetworkXGraphBackend:
    """Test NetworkXGraphBackend."""

    @pytest.mark.unit
    async def test_networkx_backend_creation(self):
        """Test NetworkXGraphBackend creation."""
        pytest.importorskip("networkx")
        import networkx as nx

        graph = nx.Graph()
        graph.add_node("a", label="Node A")
        graph.add_node("b", label="Node B")
        graph.add_edge("a", "b")

        backend = NetworkXGraphBackend.from_graph(graph)
        assert backend is not None

    @pytest.mark.unit
    async def test_networkx_backend_neighbors(self):
        """Test NetworkXGraphBackend neighbors."""
        pytest.importorskip("networkx")
        import networkx as nx

        graph = nx.Graph()
        graph.add_node("a", label="Node A")
        graph.add_node("b", label="Node B")
        graph.add_edge("a", "b")

        backend = NetworkXGraphBackend.from_graph(graph)
        neighbors = await backend.neighbors("a", max_hops=1)

        assert len(neighbors) == 1
        assert neighbors[0].id == "b"

    @pytest.mark.unit
    async def test_networkx_backend_rejects_multihop(self):
        """Test NetworkXGraphBackend rejects max_hops > 1."""
        pytest.importorskip("networkx")
        import networkx as nx

        graph = nx.Graph()
        graph.add_node("a")

        backend = NetworkXGraphBackend.from_graph(graph)

        with pytest.raises(NotImplementedError, match="only supports max_hops=1"):
            await backend.neighbors("a", max_hops=2)


class TestGraphRetrievalConfig:
    """Test GraphRetrievalConfig."""

    @pytest.mark.unit
    def test_graph_retrieval_config_defaults(self):
        """Test default GraphRetrievalConfig."""
        config = GraphRetrievalConfig()

        assert config.max_hops == 1
        assert config.graph_weight == 0.2

    @pytest.mark.unit
    def test_graph_retrieval_config_custom(self):
        """Test custom GraphRetrievalConfig."""
        config = GraphRetrievalConfig(max_hops=2, graph_weight=0.5)

        assert config.max_hops == 2
        assert config.graph_weight == 0.5


class TestRAGEventEmitter:
    """Test RAGEventEmitter."""

    @pytest.mark.unit
    def test_event_emitter_creation(self):
        """Test RAGEventEmitter creation."""
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        assert emitter.writer is not None
        assert emitter.events_emitted == 0

    @pytest.mark.unit
    def test_event_emitter_no_writer(self):
        """Test RAGEventEmitter without writer."""
        emitter = RAGEventEmitter()

        # Should not raise
        emitter.emit("test_event", {"data": "test"})
        assert emitter.events_emitted == 0

    @pytest.mark.unit
    def test_event_emitter_emit(self):
        """Test RAGEventEmitter emit."""
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        emitter.emit("test_event", {"message": "test"})

        assert len(events) == 1
        assert events[0]["type"] == "test_event"
        assert events[0]["data"]["message"] == "test"
        assert "timestamp" in events[0]
        assert emitter.events_emitted == 1

    @pytest.mark.unit
    def test_event_emitter_retrieval_start(self):
        """Test RAGEventEmitter retrieval_start helper."""
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        emitter.retrieval_start("test query")

        assert len(events) == 1
        assert events[0]["type"] == "retrieval_start"
        assert events[0]["data"]["query"] == "test query"
        assert events[0]["data"]["stage"] == "retrieval"

    @pytest.mark.unit
    def test_event_emitter_documents_found(self):
        """Test RAGEventEmitter documents_found helper."""
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        emitter.documents_found(5, "query")

        assert len(events) == 1
        assert events[0]["type"] == "documents_found"
        assert events[0]["data"]["count"] == 5

    @pytest.mark.unit
    def test_event_emitter_document_retrieved(self):
        """Test RAGEventEmitter document_retrieved helper."""
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        emitter.document_retrieved(
            doc_index=0,
            content_preview="Sample content",
            score=0.95,
            metadata={"source": "test"},
        )

        assert len(events) == 1
        assert events[0]["type"] == "document_retrieved"
        assert events[0]["data"]["index"] == 0
        assert events[0]["data"]["score"] == 0.95

    @pytest.mark.unit
    def test_event_emitter_error(self):
        """Test RAGEventEmitter error helper."""
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        emitter.error("Test error", stage="retrieval", details={"code": 500})

        assert len(events) == 1
        assert events[0]["type"] == "error"
        assert events[0]["data"]["message"] == "Test error"
        assert events[0]["data"]["stage"] == "retrieval"

    @pytest.mark.unit
    def test_event_emitter_metrics(self):
        """Test RAGEventEmitter metrics helper."""
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        metrics = {"latency_ms": 100, "results_count": 5}
        emitter.metrics(metrics)

        assert len(events) == 1
        assert events[0]["type"] == "metrics"
        assert events[0]["data"]["latency_ms"] == 100


class TestRAGStreamEvent:
    """Test RAGStreamEvent."""

    @pytest.mark.unit
    def test_rag_stream_event_creation(self):
        """Test RAGStreamEvent creation."""
        import datetime

        event = RAGStreamEvent(
            event_type="test",
            data={"message": "test"},
            timestamp=datetime.datetime.now(),
        )

        assert event.event_type == "test"
        assert event.data["message"] == "test"

    @pytest.mark.unit
    def test_rag_stream_event_to_dict(self):
        """Test RAGStreamEvent to_dict conversion."""
        import datetime

        now = datetime.datetime.now(datetime.timezone.utc)
        event = RAGStreamEvent(
            event_type="test_event",
            data={"value": 42},
            timestamp=now,
        )

        event_dict = event.to_dict()

        assert event_dict["type"] == "test_event"
        assert event_dict["data"]["value"] == 42
        assert "timestamp" in event_dict


class TestPluginIntegration:
    """Test plugin integration."""

    @pytest.mark.unit
    async def test_graph_and_streaming_together(self):
        """Test graph retriever and streaming plugins work together."""
        # Create graph backend
        kg = KnowledgeGraph()
        graph_backend = InMemoryGraphBackend(graph=kg)

        # Create event emitter
        events: List[Dict[str, Any]] = []
        emitter = RAGEventEmitter(writer=lambda e: events.append(e))

        # Test graph backend with events
        emitter.retrieval_start("test query")
        neighbors = await graph_backend.neighbors("test", max_hops=1)
        emitter.documents_found(len(neighbors), "test query")

        assert len(events) == 2
        assert events[0]["type"] == "retrieval_start"
        assert events[1]["type"] == "documents_found"
