"""Verification tests for plugin fixes without Rust dependencies.

These tests verify that:
1. InMemoryGraphBackend rejects max_hops > 1
2. NetworkXGraphBackend rejects max_hops > 1
3. Neo4jGraphBackend closes driver properly
4. stream_query_results_iter is documented as incremental
"""

import pytest

from kumbukumbu_rag.graph_retriever import (
    InMemoryGraphBackend,
    NetworkXGraphBackend,
)
from kumbukumbu_rag.rag.knowledge_graph import KnowledgeGraph


def test_in_memory_graph_backend_rejects_multihop():
    """InMemoryGraphBackend should raise NotImplementedError for max_hops > 1."""
    kg = KnowledgeGraph()
    backend = InMemoryGraphBackend(graph=kg)

    with pytest.raises(NotImplementedError, match="only supports max_hops=1"):
        import asyncio

        asyncio.run(backend.neighbors("test_id", max_hops=2))


def test_in_memory_graph_backend_supports_single_hop():
    """InMemoryGraphBackend should work for max_hops=1 (default)."""
    kg = KnowledgeGraph()
    backend = InMemoryGraphBackend(graph=kg)

    # Should not raise for max_hops=1
    import asyncio

    result = asyncio.run(backend.neighbors("test_id", max_hops=1))
    assert isinstance(result, list)


def test_networkx_graph_backend_rejects_multihop():
    """NetworkXGraphBackend should raise NotImplementedError for max_hops > 1."""
    pytest.importorskip("networkx")
    import networkx as nx

    graph = nx.Graph()
    graph.add_node("a", label="test")
    graph.add_node("b", label="test")
    graph.add_edge("a", "b")

    backend = NetworkXGraphBackend(graph=graph)

    with pytest.raises(NotImplementedError, match="only supports max_hops=1"):
        import asyncio

        asyncio.run(backend.neighbors("a", max_hops=2))


def test_networkx_graph_backend_supports_single_hop():
    """NetworkXGraphBackend should work for max_hops=1 (default)."""
    pytest.importorskip("networkx")
    import networkx as nx

    graph = nx.Graph()
    graph.add_node("a", label="node_a")
    graph.add_node("b", label="node_b")
    graph.add_edge("a", "b")

    backend = NetworkXGraphBackend(graph=graph)

    # Should not raise for max_hops=1
    import asyncio

    result = asyncio.run(backend.neighbors("a", max_hops=1))
    assert isinstance(result, list)
    assert len(result) == 1  # Should have neighbor "b"
    assert result[0].id == "b"


def test_stream_query_results_iter_has_incremental_docstring():
    """stream_query_results_iter should have docstring indicating incremental behavior."""
    from kumbukumbu_rag.streaming import stream_query_results_iter

    docstring = stream_query_results_iter.__doc__
    assert docstring is not None
    # Docstring should mention incremental or yielding
    assert "incremental" in docstring.lower() or "yield" in docstring.lower()


def test_neo4j_resource_cleanup_code_present():
    """Neo4jGraphBackend builds the driver once and closes it in __del__."""
    import inspect

    from kumbukumbu_rag.graph_retriever import Neo4jGraphBackend

    # Driver + executor are constructed once at init, not per call.
    init_source = inspect.getsource(Neo4jGraphBackend.model_post_init)
    assert "GraphDatabase.driver" in init_source, "driver should be built in model_post_init"
    assert "ThreadPoolExecutor" in init_source, "executor should be built in model_post_init"

    # Driver is released in __del__, not in neighbors().
    del_source = inspect.getsource(Neo4jGraphBackend.__del__)
    assert "close()" in del_source, "__del__ should close the driver"
