"""Unit tests for graph_retriever.py module."""

import pytest

from kumbukumbu_rag.graph_retriever import (
    GraphBackendType,
    GraphNode,
    GraphRetrievalConfig,
    InMemoryGraphBackend,
    Neo4jGraphBackend,
    NetworkXGraphBackend,
    graph_enhanced_query,
)
from kumbukumbu_rag.rag.knowledge_graph import (
    Entity,
    EntityType,
    KnowledgeGraph,
    Relationship,
    RelationType,
)
from kumbukumbu_rag.rag_service import RAGService, RAGServiceConfig, VectorStoreBackend, VectorStoreConfig


class TestGraphBackendType:
    def test_types(self):
        assert GraphBackendType.IN_MEMORY == "in_memory"
        assert GraphBackendType.NETWORKX == "networkx"
        assert GraphBackendType.NEO4J == "neo4j"


class TestGraphNode:
    def test_creation(self):
        node = GraphNode(id="n1", labels=["person"], properties={"name": "Alice"})
        assert node.id == "n1"
        assert node.labels == ["person"]
        assert node.properties["name"] == "Alice"

    def test_defaults(self):
        node = GraphNode(id="n1")
        assert node.labels == []
        assert node.properties == {}


class TestGraphRetrievalConfig:
    def test_defaults(self):
        config = GraphRetrievalConfig()
        assert config.max_hops == 1
        assert config.graph_weight == 0.2

    def test_custom(self):
        config = GraphRetrievalConfig(max_hops=2, graph_weight=0.5)
        assert config.max_hops == 2
        assert config.graph_weight == 0.5


class TestInMemoryGraphBackend:
    def _build_graph(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="a", name="Alice", type=EntityType.PERSON))
        kg.upsert_entity(Entity(id="b", name="Bob", type=EntityType.PERSON))
        kg.add_relationship(Relationship(source="a", target="b", relation=RelationType.MENTIONS, evidence="test"))
        return kg

    async def test_neighbors(self):
        kg = self._build_graph()
        backend = InMemoryGraphBackend(graph=kg)
        neighbors = await backend.neighbors("a")
        assert len(neighbors) == 1
        assert neighbors[0].id == "b"

    async def test_neighbors_no_edges(self):
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="x", name="X"))
        backend = InMemoryGraphBackend(graph=kg)
        neighbors = await backend.neighbors("x")
        assert neighbors == []

    async def test_multihop_raises(self):
        kg = self._build_graph()
        backend = InMemoryGraphBackend(graph=kg)
        with pytest.raises(NotImplementedError):
            await backend.neighbors("a", max_hops=2)


class TestNetworkXGraphBackend:
    def test_from_graph(self):
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a", label="person")
        g.add_node("b", label="concept")
        g.add_edge("a", "b")
        backend = NetworkXGraphBackend.from_graph(g)
        assert backend.graph is g

    async def test_neighbors(self):
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a", label="person")
        g.add_node("b", label="concept")
        g.add_edge("a", "b")
        backend = NetworkXGraphBackend(graph=g)
        neighbors = await backend.neighbors("a")
        assert len(neighbors) == 1
        assert neighbors[0].id == "b"

    async def test_neighbors_missing_node(self):
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a")
        backend = NetworkXGraphBackend(graph=g)
        neighbors = await backend.neighbors("nonexistent")
        assert neighbors == []

    async def test_multihop_raises(self):
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a")
        backend = NetworkXGraphBackend(graph=g)
        with pytest.raises(NotImplementedError):
            await backend.neighbors("a", max_hops=2)


class TestNeo4jGraphBackend:
    def test_config(self):
        from unittest.mock import MagicMock, patch

        import kumbukumbu_rag.graph_retriever as gr_mod

        # Driver is now built at construction time, so a stand-in
        # GraphDatabase must be patched in before instantiation.
        with patch.object(gr_mod, "GraphDatabase", MagicMock()):
            backend = Neo4jGraphBackend(uri="bolt://localhost:7687", user="neo4j", password="pass")
        assert backend.uri == "bolt://localhost:7687"
        assert backend.label == "Document"
        assert backend.id_property == "id"


class _FakeEmbedding:
    @property
    def dims(self):
        return 5

    async def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in texts]


class TestGraphEnhancedQuery:
    async def test_empty_results(self):
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        kg = KnowledgeGraph()
        backend = InMemoryGraphBackend(graph=kg)
        results = await graph_enhanced_query(svc, backend, "hello")
        assert results == []

    async def test_with_results(self):
        from kumbukumbu_rag.rag_service import DocumentInput

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        await svc.ingest(
            [
                DocumentInput(id="d1", text="Alice is a person. She knows Bob.", metadata={}),
            ]
        )
        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="d1", name="Alice", type=EntityType.PERSON))
        kg.upsert_entity(Entity(id="d2", name="Bob", type=EntityType.PERSON))
        kg.add_relationship(Relationship(source="d1", target="d2", relation=RelationType.MENTIONS, evidence="test"))
        backend = InMemoryGraphBackend(graph=kg)
        results = await graph_enhanced_query(svc, backend, "Alice", k=2)
        assert isinstance(results, list)
        if results:
            assert results[0].metadata.get("graph_neighbors") is not None

    async def test_with_custom_config(self):
        from kumbukumbu_rag.rag_service import DocumentInput

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        await svc.ingest([DocumentInput(id="d1", text="Test content.", metadata={})])
        kg = KnowledgeGraph()
        backend = InMemoryGraphBackend(graph=kg)
        grc = GraphRetrievalConfig(graph_weight=0.5)
        results = await graph_enhanced_query(svc, backend, "test", config=grc)
        assert isinstance(results, list)


class TestNetworkXGraphBackendLabels:
    async def test_list_labels(self):
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a", label=["person", "employee"])
        g.add_node("b", label="concept")
        g.add_edge("a", "b")
        backend = NetworkXGraphBackend(graph=g)
        neighbors = await backend.neighbors("a")
        assert len(neighbors) == 1
        # b has string label
        assert neighbors[0].labels == ["concept"]

    async def test_no_labels(self):
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a")
        g.add_node("b")  # no label attr
        g.add_edge("a", "b")
        backend = NetworkXGraphBackend(graph=g)
        neighbors = await backend.neighbors("a")
        assert len(neighbors) == 1
        assert neighbors[0].labels == []


class TestNetworkXGraphBackendFromGraphNoNx:
    def test_from_graph_when_nx_none(self, monkeypatch):
        """Test from_graph raises when networkx is not installed."""
        import kumbukumbu_rag.graph_retriever as gr_mod

        original_nx = gr_mod.nx
        monkeypatch.setattr(gr_mod, "nx", None)
        try:
            with pytest.raises(RuntimeError, match="networkx is not installed"):
                NetworkXGraphBackend.from_graph(object())
        finally:
            monkeypatch.setattr(gr_mod, "nx", original_nx)


class TestNetworkXGraphBackendNeighborsDetailed:
    async def test_neighbors_tuple_labels(self):
        """Test neighbors when label attr is a tuple (not list)."""
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a")
        g.add_node("b", label=("role1", "role2"))
        g.add_edge("a", "b")
        backend = NetworkXGraphBackend(graph=g)
        neighbors = await backend.neighbors("a")
        assert len(neighbors) == 1
        assert neighbors[0].labels == ["role1", "role2"]

    async def test_neighbors_properties_dict(self):
        """Test neighbors include full node properties."""
        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")
        g = nx.Graph()
        g.add_node("a")
        g.add_node("b", label="concept", weight=0.5, category="test")
        g.add_edge("a", "b")
        backend = NetworkXGraphBackend(graph=g)
        neighbors = await backend.neighbors("a")
        assert neighbors[0].properties["weight"] == 0.5
        assert neighbors[0].properties["category"] == "test"


class TestNeo4jGraphBackendNeighbors:
    async def test_neighbors_mocked(self):
        """Test Neo4j neighbors using mocked driver."""
        from unittest.mock import MagicMock, patch

        mock_node = MagicMock()
        mock_node.labels = ["Document"]
        mock_node.__iter__ = MagicMock(return_value=iter([("id", "n1"), ("name", "Alice")]))
        mock_node.__getitem__ = lambda self, k: {"id": "n1", "name": "Alice"}[k]
        mock_node.get = lambda k, d=None: {"id": "n1", "name": "Alice"}.get(k, d)

        mock_record = MagicMock()
        mock_record.__getitem__ = lambda self, k: mock_node

        mock_session = MagicMock()
        mock_session.run.return_value = [mock_record]
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)

        mock_driver = MagicMock()
        mock_driver.session.return_value = mock_session

        import kumbukumbu_rag.graph_retriever as gr_mod

        mock_gd = MagicMock()
        mock_gd.driver.return_value = mock_driver

        # Driver is built at construction time now, so construct inside the
        # patch context.
        with patch.object(gr_mod, "GraphDatabase", mock_gd):
            backend = Neo4jGraphBackend(uri="bolt://localhost:7687", user="neo4j", password="pass")
            results = await backend.neighbors("test_id")

        assert isinstance(results, list)
        mock_gd.driver.assert_called_once_with("bolt://localhost:7687", auth=("neo4j", "pass"))
        # The shared driver is closed on cleanup (__del__), not per call.
        backend.__del__()
        mock_driver.close.assert_called()

    async def test_neighbors_driver_close_on_error(self):
        """Test that the shared driver is closed on cleanup even after a failed query."""
        from unittest.mock import MagicMock, patch

        mock_session = MagicMock()
        mock_session.run.side_effect = RuntimeError("query error")
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)

        mock_driver = MagicMock()
        mock_driver.session.return_value = mock_session

        import kumbukumbu_rag.graph_retriever as gr_mod

        mock_gd = MagicMock()
        mock_gd.driver.return_value = mock_driver

        with patch.object(gr_mod, "GraphDatabase", mock_gd):
            backend = Neo4jGraphBackend(uri="bolt://localhost:7687", user="neo4j", password="pass")
            with pytest.raises(RuntimeError, match="query error"):
                await backend.neighbors("test_id")

        # The shared driver is closed on cleanup (__del__), even after a
        # failed query.
        backend.__del__()
        mock_driver.close.assert_called()


class TestGraphEnhancedQueryWithResults:
    async def test_results_boosted_by_neighbors(self):
        """Test that graph neighbors boost scores."""
        from kumbukumbu_rag.rag_service import DocumentInput

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        await svc.ingest(
            [
                DocumentInput(id="d1", text="Alice is a person.", metadata={}),
                DocumentInput(id="d2", text="Bob is a person.", metadata={}),
            ]
        )

        kg = KnowledgeGraph()
        kg.upsert_entity(Entity(id="d1", name="Alice", type=EntityType.PERSON))
        kg.upsert_entity(Entity(id="nb1", name="Neighbor1", type=EntityType.PERSON))
        kg.upsert_entity(Entity(id="nb2", name="Neighbor2", type=EntityType.PERSON))
        kg.add_relationship(Relationship(source="d1", target="nb1", relation=RelationType.MENTIONS, evidence="e1"))
        kg.add_relationship(Relationship(source="d1", target="nb2", relation=RelationType.MENTIONS, evidence="e2"))

        backend = InMemoryGraphBackend(graph=kg)
        grc = GraphRetrievalConfig(graph_weight=0.3)
        results = await graph_enhanced_query(svc, backend, "Alice", k=5, config=grc)

        assert len(results) > 0
        # Results with neighbors should have boosted scores
        for r in results:
            if r.metadata.get("graph_neighbors"):
                assert r.score > 0
                assert len(r.metadata["graph_neighbors"]) > 0

    async def test_results_sorted_and_truncated(self):
        """Test k parameter truncates results."""
        from kumbukumbu_rag.rag_service import DocumentInput

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        await svc.ingest([DocumentInput(id=f"d{i}", text=f"Document {i} content.", metadata={}) for i in range(5)])

        kg = KnowledgeGraph()
        backend = InMemoryGraphBackend(graph=kg)
        results = await graph_enhanced_query(svc, backend, "Document", k=2)
        assert len(results) <= 2


class TestNetworkXGraphBackendAdvanced:
    @pytest.mark.asyncio
    async def test_max_hops_greater_than_1_raises(self):
        nx = pytest.importorskip("networkx")
        g = nx.Graph()
        g.add_node("a")
        backend = NetworkXGraphBackend.from_graph(g)
        with pytest.raises(NotImplementedError, match="max_hops=1"):
            await backend.neighbors("a", max_hops=2)

    @pytest.mark.asyncio
    async def test_nonexistent_node(self):
        nx = pytest.importorskip("networkx")
        g = nx.Graph()
        g.add_node("a")
        backend = NetworkXGraphBackend.from_graph(g)
        result = await backend.neighbors("nonexistent")
        assert result == []


class TestNeo4jGraphBackendWithDriver:
    @pytest.mark.asyncio
    async def test_neighbors_with_mock_driver(self):
        """Test Neo4jGraphBackend.neighbors with a mocked neo4j driver."""
        from unittest.mock import MagicMock, patch

        fake_driver = MagicMock()
        fake_session = MagicMock()
        fake_node = MagicMock()
        fake_node.labels = ["Document"]
        fake_node.__iter__ = MagicMock(return_value=iter([("id", "n1"), ("text", "hello")]))
        fake_record = {"node": fake_node}
        fake_session.run.return_value = [fake_record]
        fake_driver.session.return_value.__enter__ = MagicMock(return_value=fake_session)
        fake_driver.session.return_value.__exit__ = MagicMock(return_value=False)
        fake_driver.close = MagicMock()

        import kumbukumbu_rag.graph_retriever as gr_mod

        mock_gd = MagicMock()
        mock_gd.driver.return_value = fake_driver

        # Driver is built at construction time from the module-level
        # GraphDatabase, so patch it before instantiating.
        with patch.object(gr_mod, "GraphDatabase", mock_gd):
            backend = Neo4jGraphBackend(
                uri="bolt://localhost:7687",
                user="neo4j",
                password="test",
            )
            results = await backend.neighbors("n1")
            assert isinstance(results, list)
