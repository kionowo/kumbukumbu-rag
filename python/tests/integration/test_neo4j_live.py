"""The Neo4j backend against a real one:
``docker run -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:5-community`` and
``KUMBUKUMBU_RAG_NEO4J_URL=bolt://localhost:7687 KUMBUKUMBU_RAG_NEO4J_PASSWORD=password``.
"""

import os

import pytest
from pydantic import ValidationError

from kumbukumbu_rag.graph_retriever import Neo4jGraphBackend, gather_neighbors


@pytest.mark.parametrize("name", ["Doc) DETACH DELETE n //`", "", "a\\u0060"])
def test_a_label_cannot_become_a_query(name):
    for field in ("label", "id_property"):
        with pytest.raises(ValidationError):
            Neo4jGraphBackend(uri="bolt://localhost:1", user="u", password="p", **{field: name})


def test_the_password_is_not_in_what_is_logged():
    backend = Neo4jGraphBackend(uri="bolt://localhost:1", user="u", password="hidden")
    assert "hidden" not in repr(backend)
    backend.close()
    backend.close()


async def test_neighbors_stay_within_the_scope():
    url = os.environ.get("KUMBUKUMBU_RAG_NEO4J_URL") or pytest.skip("no Neo4j")
    login = {"uri": url, "user": "neo4j", "password": os.environ["KUMBUKUMBU_RAG_NEO4J_PASSWORD"]}
    label = "My Document"
    a = Neo4jGraphBackend(**login, label=label, scope={"tenant_id": "a"})
    everyone = Neo4jGraphBackend(**login, label=label)
    # doc-1 of a - a2 - b1 - a3: a3 is only reached through b's node.
    with a._driver_instance.session() as session:
        session.run(
            f"MATCH (n:`{label}`) DETACH DELETE n "
            "WITH count(*) AS _ "
            f"CREATE (:`{label}` {{id: 'doc-1', tenant_id: 'a'}})-[:R]->(:`{label}` {{id: 'a2', tenant_id: 'a'}})"
            f"-[:R]->(:`{label}` {{id: 'b1', tenant_id: 'b'}})-[:R]->(:`{label}` {{id: 'a3', tenant_id: 'a'}}), "
            f"(:`{label}` {{id: 'doc-1', tenant_id: 'b'}})-[:R]->(:`{label}` {{id: 'b2', tenant_id: 'b'}})"
        ).consume()
    try:
        assert {n.id for n in await a.neighbors("doc-1", max_hops=3)} == {"a2"}
        found = await gather_neighbors(a, ["doc-1", "a2", "b1"], max_hops=1)
        assert {k: {n.id for n in v} for k, v in found.items()} == {"doc-1": {"a2"}, "a2": {"doc-1"}, "b1": set()}
        assert {n.id for n in await everyone.neighbors("doc-1", max_hops=1)} == {"a2", "b2"}
    finally:
        a.close()
        everyone.close()
