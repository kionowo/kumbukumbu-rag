"""Graph-based retrieval utilities for advanced RAG.

This module provides optional, graph-enhanced retrieval on top of the basic
vector-based RAG implementation. It is intentionally lightweight and can be
used as a plugin with :class:`kumbukumbu_rag.RAGService`.

The design keeps dependencies optional:
- NetworkX integration is available when ``networkx`` is installed.
- Neo4j integration is available when the ``neo4j`` driver is installed.
- A built-in in-memory knowledge graph backend is always available.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Sequence

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from .rag.knowledge_graph import KnowledgeGraph
from .rag_service import _positive_int_env

# Bounded concurrency for the neighbor fan-out when a backend cannot batch
# server-side. Prevents a large ``k`` from turning into an unbounded burst of
# concurrent RPCs. Env-overridable.
_NEIGHBOR_FANOUT_CONCURRENCY = _positive_int_env(("KUMBUKUMBU_RAG_GRAPH_NEIGHBOR_CONCURRENCY",), 8)

# HARD upper bound on traversal depth. A large variable-length path bound
# (``[*1..N]``) can trigger explosive expansion on a dense graph, so depth is
# capped both at the config boundary (Field le=) and again in
# ``Neo4jGraphBackend._hop_bound`` before it reaches the Cypher string.
_MAX_HOPS_CAP = _positive_int_env(("KUMBUKUMBU_RAG_GRAPH_MAX_HOPS",), 3)

# Cap on neighbors returned PER SOURCE node — enforced in-query (Cypher LIMIT)
# before collection so result cardinality stays bounded on dense graphs.
_DEFAULT_PER_SOURCE_LIMIT = _positive_int_env(("KUMBUKUMBU_RAG_GRAPH_NEIGHBOR_LIMIT",), 100)


async def gather_neighbors(
    backend: "GraphBackend",
    node_ids: Sequence[str],
    *,
    max_hops: int = 1,
    per_source_limit: int = _DEFAULT_PER_SOURCE_LIMIT,
    concurrency: int = _NEIGHBOR_FANOUT_CONCURRENCY,
) -> Dict[str, List["GraphNode"]]:
    """Fetch neighborhoods for many nodes with the fewest round-trips.

    Uses the backend's ``neighbors_batch`` (one server-side query for all
    ids) when available; otherwise falls back to a BOUNDED-concurrency fan-out
    over ``neighbors`` — never a strictly-sequential await-per-node chain, and
    never an unbounded burst. ``per_source_limit`` caps how many neighbors a
    single source node may return so a dense hub can't blow up the result.
    Returns ``{node_id: [neighbors...]}``.
    """
    unique_ids = list(dict.fromkeys(str(n) for n in node_ids))
    if not unique_ids:
        return {}

    batch = getattr(backend, "neighbors_batch", None)
    if callable(batch):
        found: Dict[str, List[GraphNode]] = await batch(
            unique_ids,
            max_hops=max_hops,
            per_source_limit=per_source_limit,
        )
        return found

    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _one(nid: str) -> tuple[str, List["GraphNode"]]:
        async with semaphore:
            return nid, await backend.neighbors(
                nid,
                max_hops=max_hops,
                per_source_limit=per_source_limit,
            )

    pairs = await asyncio.gather(*(_one(nid) for nid in unique_ids))
    return dict(pairs)


try:  # Optional NetworkX support
    import networkx as nx  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    nx = None  # type: ignore[assignment]

try:  # Optional Neo4j support
    from neo4j import GraphDatabase  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    GraphDatabase = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:  # pragma: no cover - type checking only
    from .rag_service import QueryResult, RAGService


class GraphBackendType(str, Enum):
    """Supported knowledge-graph backend types."""

    IN_MEMORY = "in_memory"
    NETWORKX = "networkx"
    NEO4J = "neo4j"


class GraphNode(BaseModel):
    """Normalized representation of a graph node.

    Attributes
    ----------
    id:
        Unique identifier of the node.
    labels:
        Optional list of labels / types associated with the node.
    properties:
        Arbitrary key/value properties.
    """

    id: str
    labels: List[str] = Field(default_factory=list)
    properties: Dict[str, Any] = Field(default_factory=dict)


class GraphBackend(Protocol):
    """Abstract interface for graph backends used by advanced RAG.

    Backends implement a single-node neighbor lookup and a BATCHED lookup for
    many nodes at once. :func:`gather_neighbors` prefers ``neighbors_batch``
    (one round-trip for all ids) and falls back to a bounded-concurrency
    fan-out over ``neighbors`` for backends that only implement the single
    form.
    """

    async def neighbors(  # pragma: no cover - protocol
        self,
        node_id: str,
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> List[GraphNode]: ...

    async def neighbors_batch(  # pragma: no cover - protocol
        self,
        node_ids: Sequence[str],
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> Dict[str, List[GraphNode]]: ...


class InMemoryGraphBackend(BaseModel):
    """Graph backend backed by :class:`rag.knowledge_graph.KnowledgeGraph`.

    This is always available and used in tests and simple scenarios.
    """

    graph: KnowledgeGraph

    async def neighbors(
        self,
        node_id: str,
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> List[GraphNode]:
        """Return direct neighbors of a node (capped at ``per_source_limit``)."""
        if max_hops > 1:
            raise NotImplementedError("InMemoryGraphBackend only supports max_hops=1")
        result: List[GraphNode] = []
        for ent, rel in self.graph.get_neighbors(node_id):
            result.append(
                GraphNode(
                    id=ent.id,
                    labels=[ent.type.value],
                    properties={
                        "name": ent.name,
                        "relation": rel.relation.value,
                        "evidence": rel.evidence,
                    },
                )
            )
            if per_source_limit is not None and len(result) >= per_source_limit:
                break
        return result

    async def neighbors_batch(
        self,
        node_ids: Sequence[str],
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> Dict[str, List[GraphNode]]:
        """In-process lookup — no RPC, so resolve each id locally in one pass."""
        return {
            nid: await self.neighbors(
                nid,
                max_hops=max_hops,
                per_source_limit=per_source_limit,
            )
            for nid in node_ids
        }


class NetworkXGraphBackend(BaseModel):
    """Graph backend using a NetworkX graph.

    The user must pass a pre-constructed NetworkX graph where nodes are
    identified by string IDs.
    """

    graph: Any
    label_attr: str = "label"

    @classmethod
    def from_graph(cls, graph: Any, label_attr: str = "label") -> "NetworkXGraphBackend":
        if nx is None:
            raise RuntimeError("networkx is not installed; install it or use InMemoryGraphBackend instead.")
        return cls(graph=graph, label_attr=label_attr)

    async def neighbors(
        self,
        node_id: str,
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> List[GraphNode]:
        """Return direct neighbors of a node (capped at ``per_source_limit``)."""
        if max_hops > 1:
            raise NotImplementedError("NetworkXGraphBackend only supports max_hops=1")
        if nx is None:  # pragma: no cover - defensive
            raise RuntimeError("networkx is not available")

        if node_id not in self.graph:
            return []

        out: List[GraphNode] = []
        for n in self.graph.neighbors(node_id):
            data = self.graph.nodes[n] or {}
            labels = []
            label_val = data.get(self.label_attr)
            if isinstance(label_val, str):
                labels = [label_val]
            elif isinstance(label_val, (list, tuple)):
                labels = [str(v) for v in label_val]
            out.append(GraphNode(id=str(n), labels=labels, properties=dict(data)))
            if per_source_limit is not None and len(out) >= per_source_limit:
                break
        return out

    async def neighbors_batch(
        self,
        node_ids: Sequence[str],
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> Dict[str, List[GraphNode]]:
        """In-process graph — resolve each id locally in one pass (no RPC)."""
        return {
            nid: await self.neighbors(
                nid,
                max_hops=max_hops,
                per_source_limit=per_source_limit,
            )
            for nid in node_ids
        }


class Neo4jGraphBackend(BaseModel):
    """Graph backend using a Neo4j database.

    This is a thin, optional wrapper around the official Neo4j driver. It is
    designed for simple neighborhood exploration and does not attempt to
    expose the full Cypher surface.

    ``scope`` holds the properties every node must have, the neighbors and the
    nodes on the way included: ``{"tenant_id": "acme"}`` in a database several
    tenants share, where one tenant's ``doc-1`` is otherwise the others' too.
    """

    uri: str
    user: str
    password: str = Field(repr=False)
    database: Optional[str] = None
    label: str = "Document"
    id_property: str = "id"
    scope: Dict[str, Any] = Field(default_factory=dict)

    # Constructed once in :meth:`model_post_init` and released in
    # :meth:`__del__`; never re-created per ``neighbors`` call.
    _driver_instance: Any = PrivateAttr(default=None)
    _executor: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        """Construct the Neo4j driver and a shared thread pool once.

        Both the driver and the executor are created here — at construction
        time — and reused across every :meth:`neighbors` call, instead of
        being created and torn down on each call. They are released in
        :meth:`__del__`.
        """
        if GraphDatabase is None:  # pragma: no cover - optional dependency
            raise RuntimeError("neo4j driver is not installed; install it to use Neo4jGraphBackend.")
        self._driver_instance = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        self._executor = ThreadPoolExecutor(max_workers=1)

    @field_validator("label", "id_property")
    @classmethod
    def _quotable(cls, name: str) -> str:
        """Both are written into the query, between backquotes."""
        if not name or "`" in name or "\\" in name:
            raise ValueError(f"not a label or a property name: {name!r}")
        return name

    _IN_SCOPE = "WHERE all(x IN nodes(p) WHERE all(k IN keys($scope) WHERE x[k] = $scope[k])) "

    def close(self) -> None:
        """Release the driver and the thread. Safe to call repeatedly."""
        self.__del__()

    @staticmethod
    def _hop_bound(max_hops: int) -> int:
        """Validate the traversal depth against the HARD cap. Cypher cannot
        parameterize the ``*1..N`` bound, so it is formatted into the query
        string — coerce to an int and reject anything outside ``[1, cap]`` so
        an unbounded/explosive depth can never reach the query text."""
        hops = int(max_hops)
        if hops < 1:
            raise ValueError(f"max_hops must be >= 1, got {max_hops}")
        if hops > _MAX_HOPS_CAP:
            raise ValueError(f"max_hops {hops} exceeds the hard cap {_MAX_HOPS_CAP} " "(KUMBUKUMBU_RAG_GRAPH_MAX_HOPS)")
        return hops

    @staticmethod
    def _neighbor_cap(per_source_limit: Optional[int]) -> int:
        cap = _DEFAULT_PER_SOURCE_LIMIT if per_source_limit is None else int(per_source_limit)
        if cap < 1:
            raise ValueError(f"per_source_limit must be >= 1, got {per_source_limit}")
        return cap

    async def neighbors(
        self,
        node_id: str,
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> List[GraphNode]:
        # Undirected neighborhood up to ``max_hops``, capped per source in-query.
        hops = self._hop_bound(max_hops)
        cap = self._neighbor_cap(per_source_limit)
        cypher = (
            "MATCH p = (n:`{label}` {{`{id_prop}`: $id}})-[*1..{hops}]-(m) "
            + self._IN_SCOPE
            + "RETURN DISTINCT m AS node LIMIT $cap"
        ).format(label=self.label, id_prop=self.id_property, hops=hops)

        # Use sync driver in a thread; async driver wiring is overkill here.
        def _run_query() -> List[GraphNode]:
            with self._driver_instance.session(database=self.database) as session:  # type: ignore[arg-type]
                records = session.run(cypher, id=node_id, cap=cap, scope=self.scope)
                out: List[GraphNode] = []
                for record in records:
                    node = record["node"]
                    labels = list(getattr(node, "labels", []))
                    props = dict(node)
                    out.append(GraphNode(id=str(props.get(self.id_property)), labels=labels, properties=props))
                return out

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, _run_query)

    async def neighbors_batch(
        self,
        node_ids: Sequence[str],
        *,
        max_hops: int = 1,
        per_source_limit: Optional[int] = None,
    ) -> Dict[str, List[GraphNode]]:
        """Resolve every node's neighborhood in ONE parameterized query.

        ``UNWIND $ids`` fans the id list out server-side and the source id is
        carried back per row, so a k-result query is a single round-trip
        instead of k sequential ones. ``max_hops`` is honored via the validated
        variable-length path bound, and a per-source ``LIMIT`` inside a ``CALL``
        subquery caps expansion BEFORE collection so a dense hub can't blow up.
        """
        ids = list(dict.fromkeys(str(n) for n in node_ids))
        if not ids:
            return {}
        hops = self._hop_bound(max_hops)
        cap = self._neighbor_cap(per_source_limit)
        cypher = (
            "UNWIND $ids AS sid "
            "CALL {{ WITH sid "
            "MATCH p = (n:`{label}` {{`{id_prop}`: sid}})-[*1..{hops}]-(m) "
            + self._IN_SCOPE
            + "RETURN DISTINCT m AS m LIMIT $cap }} "
            "RETURN sid AS source, collect(m) AS nodes"
        ).format(label=self.label, id_prop=self.id_property, hops=hops)

        def _run_query() -> Dict[str, List[GraphNode]]:
            result: Dict[str, List[GraphNode]] = {nid: [] for nid in ids}
            with self._driver_instance.session(database=self.database) as session:  # type: ignore[arg-type]
                for record in session.run(cypher, ids=ids, cap=cap, scope=self.scope):
                    source = str(record["source"])
                    nodes: List[GraphNode] = []
                    for node in record["nodes"]:
                        labels = list(getattr(node, "labels", []))
                        props = dict(node)
                        nodes.append(
                            GraphNode(
                                id=str(props.get(self.id_property)),
                                labels=labels,
                                properties=props,
                            )
                        )
                    result[source] = nodes
            return result

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, _run_query)

    def __del__(self) -> None:
        """Release the shared driver and thread pool."""
        driver, self._driver_instance = getattr(self, "_driver_instance", None), None
        if driver is not None:
            try:
                driver.close()
            except Exception:  # pragma: no cover - best-effort cleanup
                pass
        executor, self._executor = getattr(self, "_executor", None), None
        if executor is not None:
            try:
                executor.shutdown(wait=False)
            except Exception:  # pragma: no cover - best-effort cleanup
                pass


class GraphRetrievalConfig(BaseModel):
    """Configuration for graph-enhanced retrieval."""

    # Depth is bounded at BOTH ends: >=1 and <= the hard cap, rejected here at
    # the config boundary and again in Neo4jGraphBackend._hop_bound.
    max_hops: int = Field(default=1, ge=1, le=_MAX_HOPS_CAP)
    graph_weight: float = 0.2
    # Max neighbors returned per source node (enforced in-query for Neo4j).
    per_source_limit: int = Field(default=_DEFAULT_PER_SOURCE_LIMIT, ge=1)


async def graph_enhanced_query(
    rag_service: "RAGService",
    graph_backend: GraphBackend,
    query: str,
    *,
    k: Optional[int] = None,
    config: Optional[GraphRetrievalConfig] = None,
) -> List["QueryResult"]:
    """Run a RAG query enhanced by knowledge-graph traversal.

    Parameters
    ----------
    rag_service:
        Instance of :class:`kumbukumbu_rag.RAGService`.
    graph_backend:
        Backend implementing :class:`GraphBackend` (e.g. :class:`InMemoryGraphBackend`).
    query:
        Natural-language query.
    k:
        Maximum number of results to return. Defaults to the RAG service's
        configuration when omitted.
    config:
        Optional :class:`GraphRetrievalConfig` controlling traversal depth and
        graph weighting.
    """

    if config is None:
        config = GraphRetrievalConfig()

    # Import for type checking only; at runtime RAGService is already available.
    from .rag_service import QueryResult  # type: ignore

    base_results: List[QueryResult] = await rag_service.query(query, k=k)
    if not base_results:
        return base_results

    # One batched neighbor lookup for ALL result nodes (single round-trip on
    # a batching backend; bounded-concurrency fan-out otherwise) instead of a
    # sequential await-per-node chain. ``config.max_hops`` is forwarded so the
    # configured traversal depth is actually applied.
    node_ids = [str(res.document_id or res.chunk_id) for res in base_results]
    neighbors_by_node = await gather_neighbors(
        graph_backend,
        node_ids,
        max_hops=config.max_hops,
        per_source_limit=config.per_source_limit,
    )

    enhanced: List[QueryResult] = []

    for res in base_results:
        node_id = str(res.document_id or res.chunk_id)
        neighbors = neighbors_by_node.get(node_id, [])
        boost = config.graph_weight * min(len(neighbors), 5)

        meta = dict(res.metadata)
        meta["graph_neighbors"] = [n.model_dump() for n in neighbors]

        enhanced.append(
            QueryResult(
                document_id=res.document_id,
                chunk_id=res.chunk_id,
                text=res.text,
                score=res.score + boost,
                metadata=meta,
            )
        )

    # Sort by new score and truncate to k if provided
    enhanced.sort(key=lambda r: r.score, reverse=True)
    if k is not None:
        enhanced = enhanced[:k]

    return enhanced
