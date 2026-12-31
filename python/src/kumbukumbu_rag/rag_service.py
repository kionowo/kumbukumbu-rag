"""High-level RAG service API wrapping the Rust core.

This module provides a user-friendly, async-first Python API on top of the
Rust `kumbukumbu-rag-core` crate, exposed via the `kumbukumbu_rag` extension
module. It is intentionally minimal and does **not** depend on LangChain or
other heavy frameworks, making it suitable for high-performance services.

Typical usage
-------------

.. code-block:: python

    import asyncio
    from kumbukumbu_rag import RAGService, RAGServiceConfig

    async def main() -> None:
        config = RAGServiceConfig()
        rag = RAGService(config)

        await rag.ingest([
            {"id": "doc-1", "text": "Kumbukumbu is a fast RAG system.", "metadata": {"source": "demo"}},
        ])

        results = await rag.query("What is Kumbukumbu?", k=3)
        for r in results:
            print(r.score, r.text)

    asyncio.run(main())

For tests or offline usage you can inject a custom (dummy) embedding backend
instead of the remote OpenAI provider.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import uuid
import weakref
from bisect import bisect_right
from enum import Enum
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Protocol, Sequence
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator

if TYPE_CHECKING:  # pragma: no cover
    from .rag.types import RetrievedChunk

from . import Chunker, EmbeddingProvider, KumbukumbuError, VectorStore

logger = logging.getLogger(__name__)

# What the Rust core raises. Without the compiled extension there is no such
# class, and ``except None`` is itself an error.
_CORE_ERRORS: tuple = (KumbukumbuError,) if KumbukumbuError is not None else ()


def _positive_int_env(names: Sequence[str], default: int) -> int:
    """The first of ``names`` set to a positive integer, else ``default``."""
    for name in names:
        try:
            value = int(os.environ.get(name, ""))
        except ValueError:
            continue
        if value > 0:
            return value
    return default


# Synchronous vector-store SDKs (Pinecone / Weaviate / Qdrant) do blocking
# network I/O. Calling them directly from ``async def`` methods stalls the whole
# event loop, so every such call is offloaded to a worker thread with BOUNDED
# concurrency — one slow vector request must not exhaust the thread pool or block
# unrelated coroutines. Env-tunable.
# ``KK_…`` is the name it had in 0.1.0.
_VECTOR_OP_CONCURRENCY = _positive_int_env(("KUMBUKUMBU_RAG_VECTOR_OP_CONCURRENCY", "KK_RAG_VECTOR_OP_CONCURRENCY"), 8)


async def _run_blocking(sem: "asyncio.Semaphore", fn, /, *args, **kwargs):
    """Run a blocking SDK call in a worker thread, bounded by ``sem``."""
    async with sem:
        return await asyncio.to_thread(fn, *args, **kwargs)


# ---------------------------------------------------------------------------
# Pure-Python fallbacks when Rust bindings are not available
# ---------------------------------------------------------------------------


class _FallbackVectorStore:
    """Pure-Python in-memory vector store used when Rust bindings are unavailable."""

    def __init__(self, dimension: int, metric: str = "cosine"):
        self.dimension = dimension
        self.metric = metric
        self._storage: Dict[int, tuple] = {}

    async def delete(self, id_: int) -> None:
        self._storage.pop(id_, None)

    def find_ids_by_metadata(self, key: str, value: Any) -> List[int]:
        """Return all vector IDs whose metadata matches key=value."""
        ids = []
        for vid, (_vector, metadata) in self._storage.items():
            if metadata.get(key) == value:
                ids.append(vid)
        return ids

    async def delete_by_document(
        self,
        document_id: str,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Delete vectors whose metadata has document_id=value AND matches
        every key in ``tenant_filter`` (when provided). The tenant filter
        prevents one tenant's re-ingest from deleting another tenant's chunks
        that happen to share the same ``document_id``."""
        for vid in self.find_ids_by_metadata("document_id", document_id):
            _vector, metadata = self._storage.get(vid, (None, {}))
            if tenant_filter and any(metadata.get(key) != val for key, val in tenant_filter.items()):
                continue
            self._storage.pop(vid, None)

    async def upsert(self, id_: int, vector: List[float], metadata: Dict[str, Any] | None = None) -> None:
        self._storage[id_] = (vector, metadata or {})

    def _score(self, a: Sequence[float], b: Sequence[float]) -> float:
        if self.metric == "euclidean":
            return -float(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)) ** 0.5)
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        if self.metric == "dot_product":
            return float(dot)
        norms = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
        return float(dot / norms) if norms else 0.0

    async def search(self, query_vector: List[float], k: int, filter: Optional[Dict[str, Any]] = None) -> List[Any]:
        results = []
        for id_, (vector, metadata) in self._storage.items():
            if filter and any(key not in metadata or metadata[key] != value for key, value in filter.items()):
                continue
            score = self._score(query_vector, vector)
            results.append(SimpleNamespace(id=id_, score=score, similarity=score, payload=metadata, metadata=metadata))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]


class _FallbackChunk:
    """Pure-Python chunk object used when Rust bindings are unavailable."""

    def __init__(self, text: str):
        self.text = text


class _FallbackChunker:
    """Pure-Python chunker used when Rust bindings are unavailable."""

    def __init__(
        self,
        strategy: str,
        min_chunk_size: int,
        max_chunk_size: int,
        overlap: int = 0,
        similarity_threshold: float = 0.7,
    ):
        self.strategy = strategy
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def chunk(self, text: str) -> List[Any]:
        """Passages of the text as written, of ``max_chunk_size`` characters at most."""
        # Where the text may be cut: after a sentence, else after a word.
        sentences = [m.end() for m in re.finditer(r"[.!?\u2026]+\s+", text)] if self.strategy != "fixed" else []
        words = [m.end() for m in re.finditer(r"\s+", text)] if self.strategy != "fixed" else []
        chunks: List[Any] = []
        start = 0
        while start < len(text):
            limit = start + self.max_chunk_size
            end = len(text) if limit >= len(text) else limit
            if end < len(text):
                end = next(
                    (
                        cuts[i - 1]
                        for cuts in (sentences, words)
                        if (i := bisect_right(cuts, limit)) and cuts[i - 1] > start
                    ),
                    limit,
                )
            passage = text[start:end].strip()
            if passage:
                chunks.append(_FallbackChunk(passage))
            start = end
        return chunks


# ---------------------------------------------------------------------------
# Configuration models
# ---------------------------------------------------------------------------


class ChunkingSettings(BaseModel):
    """Configuration for Rust-based chunking.

    Attributes
    ----------
    strategy:
        One of ``"fixed"``, ``"sentence"``, ``"paragraph"``, ``"semantic"``,
        or ``"hierarchical"``.
    min_chunk_size:
        What a chunk aims at, in characters; the last of a text can be shorter.
        With ``"fixed"``, the size of every chunk.
    max_chunk_size:
        The size no chunk exceeds, in characters.
    overlap:
        Characters two neighbouring chunks share (fixed / hierarchical). Must be
        under ``min_chunk_size``.
    similarity_threshold:
        With ``"semantic"``, how much the words of two neighbouring sentences must
        have in common to stay together (0.0–1.0).
    """

    strategy: str = Field("sentence", description="Chunking strategy name")
    min_chunk_size: int = 200
    max_chunk_size: int = 800
    overlap: int = 50
    similarity_threshold: float = 0.7

    @field_validator("strategy")
    @classmethod
    def _validate_strategy(cls, v: str) -> str:
        allowed = {"fixed", "sentence", "paragraph", "semantic", "hierarchical"}
        if v not in allowed:
            raise ValueError(f"Unsupported chunking strategy: {v!r} (allowed: {sorted(allowed)})")
        return v


class EmbeddingConfig(BaseModel):
    """Configuration for the embedding provider.

    By default this is used to construct a Rust-backed ``EmbeddingProvider``.
    Tests and advanced users can inject a custom backend instead.
    """

    base_url: str = "https://api.openai.com"
    model: str = "text-embedding-3-small"
    # Kept out of ``repr``, which ends up in logs.
    api_key: Optional[str] = Field(default=None, repr=False)
    dims: int = 1536


class VectorStoreBackend(str, Enum):
    """Supported vector store backends for :class:`VectorStoreAdapter`."""

    IN_MEMORY = "in_memory"
    QDRANT = "qdrant"
    PINECONE = "pinecone"
    WEAVIATE = "weaviate"


class VectorStoreConfig(BaseModel):
    """Configuration for :class:`VectorStoreAdapter`.

    Supports multiple vector store backends: in_memory (Rust-backed), Pinecone, Weaviate, and Qdrant.
    """

    backend: VectorStoreBackend = VectorStoreBackend.IN_MEMORY
    #: Vector width. `None` takes it from the embedding provider, which is the
    #: only party that knows. It used to default to 1536 — OpenAI's width — so a
    #: service built with any other provider and no explicit dimension was
    #: refused with a mismatch the caller had not caused and could not have
    #: predicted from the defaults.
    dimension: Optional[int] = None
    metric: str = "cosine"

    # Qdrant-specific
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = Field(default=None, repr=False)
    qdrant_collection: Optional[str] = None

    # Pinecone-specific. The key falls back to $PINECONE_API_KEY.
    pinecone_api_key: Optional[str] = Field(default=None, repr=False)
    #: No longer used: Pinecone finds an index by its name.
    pinecone_environment: Optional[str] = None
    index_name: Optional[str] = None

    # Weaviate-specific
    weaviate_url: Optional[str] = None
    #: Where its gRPC port listens, when it is not 50051 on the same host.
    weaviate_grpc_url: Optional[str] = None
    weaviate_api_key: Optional[str] = Field(default=None, repr=False)
    class_name: Optional[str] = None

    # Multi-tenancy isolation
    tenant_id: Optional[str] = None
    app_id: Optional[str] = None
    # Generic namespace for multi-tenancy (derived from tenant_id if not set)
    namespace: Optional[str] = None

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, v: str) -> str:
        allowed = {"cosine", "euclidean", "dot_product"}
        if v not in allowed:
            raise ValueError(f"Unsupported metric: {v!r} (allowed: {sorted(allowed)})")
        return v


class QueryConfig(BaseModel):
    """Configuration for :class:`QueryEngine`.

    Attributes
    ----------
    default_k:
        Default number of results to return.
    score_threshold:
        Optional minimum score; results below this are dropped.
    enable_rerank:
        When ``True``, two results with the same score come longest first. It
        runs no reranking model.
    """

    default_k: int = 5
    score_threshold: Optional[float] = None
    enable_rerank: bool = False


class RAGServiceConfig(BaseModel):
    """Top-level configuration for :class:`RAGService`.

    You can construct it directly or subclass/compose it in application code.

    Attributes
    ----------
    tenant_id:
        Mandatory tenant identifier for multi-tenant isolation.
    app_id:
        Mandatory application identifier for multi-tenant isolation.
    """

    tenant_id: str = Field(default="default_tenant", description="Tenant identifier for multi-tenancy")
    app_id: str = Field(default="default_app", description="Application identifier")
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vectorstore: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    query: QueryConfig = Field(default_factory=QueryConfig)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class DocumentInput(BaseModel):
    """A document to ingest into the RAG system.

    Attributes
    ----------
    id:
        Stable identifier for the document.
    text:
        Raw document text.
    metadata:
        Arbitrary JSON-serialisable metadata.
    """

    id: str = Field(min_length=1, description="Non-empty stable identifier for the document")
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QueryResult(BaseModel):
    """Result returned by :meth:`RAGService.query`.

    Attributes
    ----------
    document_id:
        ID of the originating document (if known).
    chunk_id:
        Identifier of the matched chunk.
    text:
        Chunk text.
    score:
        Similarity score (higher is better).
    metadata:
        Metadata associated with the chunk.
    """

    document_id: Optional[str]
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Embedding backend protocol
# ---------------------------------------------------------------------------


class AsyncEmbeddingBackend(Protocol):
    """Protocol for async embedding backends used by :class:`DocumentProcessor`.

    Any object implementing this protocol can be plugged into
    :class:`RAGService`, including the Rust-backed :class:`EmbeddingProvider`
    or lightweight test doubles.
    """

    @property
    def dims(self) -> int:  # pragma: no cover - simple protocol declaration
        ...

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:  # pragma: no cover
        ...


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


def _validate_pinecone_config(config: VectorStoreConfig) -> None:
    """Validate Pinecone configuration."""
    if not (config.pinecone_api_key or os.environ.get("PINECONE_API_KEY")):
        raise ValueError(
            "Pinecone backend requires 'pinecone_api_key'. "
            "Set it via environment variable PINECONE_API_KEY or VectorStoreConfig.pinecone_api_key"
        )
    if not config.index_name:
        raise ValueError("Pinecone backend requires 'index_name' in VectorStoreConfig")


def _validate_weaviate_config(config: VectorStoreConfig) -> None:
    """Validate Weaviate configuration."""
    if not config.weaviate_url:
        raise ValueError(
            "Weaviate backend requires 'weaviate_url' (e.g., 'http://localhost:8080'). "
            "Set it via VectorStoreConfig.weaviate_url"
        )
    if not config.class_name:
        raise ValueError("Weaviate backend requires 'class_name' in VectorStoreConfig")


# ---------------------------------------------------------------------------
# What the remote backends share
# ---------------------------------------------------------------------------


def _check_lengths(ids: Sequence[int], vectors: Sequence[Any], metadatas: Optional[Sequence[Any]]) -> None:
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have the same length")
    if metadatas is not None and len(metadatas) != len(ids):
        raise ValueError("metadatas length must match ids if provided")


def _combined_filter(
    tenant_filter: Optional[Dict[str, Any]], metadata_filter: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Both filters in one. The tenant's comes last: a caller's own
    ``tenant_id`` filter must not replace it."""
    return {**(metadata_filter or {}), **(tenant_filter or {})}


def _check_scalar_filter(backend: str, key: str, value: Any) -> None:
    if not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"{backend} filters on text, numbers and booleans, not on {key}={value!r}")


# ---------------------------------------------------------------------------
# Pinecone backend
# ---------------------------------------------------------------------------


def _field(record: Any, name: str, default: Any = None) -> Any:
    """A field of a Pinecone answer: a dict or an object, by client version."""
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _pinecone_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """``metadata`` as Pinecone takes it: text, numbers, booleans and lists of
    text. The rest is kept as JSON under one key, which cannot be filtered on."""
    plain: Dict[str, Any] = {}
    rest: Dict[str, Any] = {}
    for key, value in metadata.items():
        fits = isinstance(value, (str, int, float, bool)) or (
            isinstance(value, list) and all(isinstance(v, str) for v in value)
        )
        (plain if fits else rest)[key] = value
    if rest:
        plain[_PINECONE_REST] = json.dumps(rest)
    return plain


def _from_pinecone_metadata(stored: Any) -> Dict[str, Any]:
    metadata = dict(stored or {})
    rest = metadata.pop(_PINECONE_REST, None)
    if rest is not None:
        metadata.update(json.loads(rest))
    # Pinecone gives every number back as a float.
    for key in ("chunk_index", "total_chunks"):
        if isinstance(metadata.get(key), float):
            metadata[key] = int(metadata[key])
    return metadata


_PINECONE_REST = "_json"


class PineconeBackend:
    """Adapter for Pinecone vector store."""

    def __init__(self, config: VectorStoreConfig) -> None:
        """Initialize Pinecone backend.

        Parameters
        ----------
        config:
            VectorStoreConfig with Pinecone-specific settings.

        Raises
        ------
        ValueError:
            If required Pinecone configuration is missing.
        ImportError:
            If pinecone library is not installed.
        """
        _validate_pinecone_config(config)
        self.config = config
        self.index_name = config.index_name

        try:
            from pinecone import Pinecone  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Pinecone backend requires the 'pinecone' library. "
                "Install it with: pip install kumbukumbu-rag[pinecone]"
            ) from e

        pc = Pinecone(api_key=config.pinecone_api_key or os.environ.get("PINECONE_API_KEY"))
        self._index = pc.Index(str(self.index_name))
        self._sem = asyncio.Semaphore(_VECTOR_OP_CONCURRENCY)
        self._deletes_by_filter = True

    async def upsert_embeddings(
        self,
        ids: Sequence[int],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        """Upsert embeddings to Pinecone.

        Parameters
        ----------
        ids:
            Vector IDs.
        vectors:
            Embedding vectors.
        metadatas:
            Optional metadata for each vector.
        """
        _check_lengths(ids, vectors, metadatas)

        # Prepare vectors for Pinecone (as (id, vector, metadata) tuples)
        vectors_to_upsert = []
        for i, (vec_id, vec) in enumerate(zip(ids, vectors, strict=False)):
            metadata = _pinecone_metadata(metadatas[i]) if metadatas else {}
            vectors_to_upsert.append((str(vec_id), list(vec), metadata))

        # Upsert in batches
        batch_size = 100
        for j in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[j : j + batch_size]
            try:
                await _run_blocking(self._sem, self._index.upsert, vectors=batch, namespace=self.config.namespace or "")
            except Exception as exc:
                raise RuntimeError(f"Failed to upsert vectors to Pinecone: {exc}") from exc

    def find_ids_by_document(self, document_id: str) -> List[int]:
        """Return vector IDs whose metadata contains document_id.

        .. deprecated::
            The previous implementation issued a *dummy zero-vector query*
            to discover matching IDs, which is semantically incorrect — a
            zero vector has no meaningful nearest neighbours, so results
            depended on Pinecone's arbitrary tie-breaking rather than the
            metadata filter alone. Use :meth:`delete_by_document` instead,
            which deletes by metadata filter in a single server-side
            operation with no query at all. This method now logs a warning
            and returns an empty list.
        """
        logger.warning(
            "PineconeBackend.find_ids_by_document is deprecated and returns []; "
            "use delete_by_document (metadata-filtered server-side delete) instead."
        )
        return []

    async def delete_by_document(
        self,
        document_id: str,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        exclude_version: Optional[str] = None,
    ) -> None:
        """Delete vectors for a document using metadata filter (no query needed).

        ``tenant_filter`` (e.g. ``{"tenant_id": ..., "app_id": ...}``) is ANDed
        into the metadata filter so the delete only touches the caller's own
        chunks, never another tenant's chunks for the same ``document_id``.

        ``exclude_version`` scopes the delete to versions OTHER than the given
        one (``document_version != exclude_version``). Versioned staging uses
        this to remove the superseded version while preserving the just-upserted
        new version, which shares the same ``document_id``.
        """
        match_filter: Dict[str, Any] = {"document_id": {"$eq": document_id}}
        if tenant_filter:
            for key, val in tenant_filter.items():
                match_filter[key] = {"$eq": val}
        if exclude_version is not None:
            match_filter["document_version"] = {"$ne": exclude_version}
        try:
            await _run_blocking(self._sem, self._delete_where, match_filter)
        except Exception as exc:
            raise RuntimeError(f"Failed to delete vectors for document {document_id!r} from Pinecone: {exc}") from exc

    def _delete_where(self, match_filter: Dict[str, Any]) -> None:
        namespace = self.config.namespace or ""
        if self._deletes_by_filter:
            try:
                self._index.delete(filter=match_filter, namespace=namespace)
                return
            except Exception as exc:
                # A serverless index refuses it. Found by a query, then: the filter
                # selects them, whatever the vector is close to.
                if "filter" not in str(exc).lower() or not self.config.dimension:
                    raise
                self._deletes_by_filter = False
        page = 10_000
        while True:
            found = self._index.query(
                vector=[1.0] + [0.0] * (int(self.config.dimension or 1) - 1),
                top_k=page,
                filter=match_filter,
                namespace=namespace,
                include_values=False,
                include_metadata=False,
            )
            ids = [str(_field(match, "id")) for match in _field(found, "matches", None) or []]
            for start in range(0, len(ids), 1000):
                self._index.delete(ids=ids[start : start + 1000], namespace=namespace)
            if len(ids) < page:
                return

    async def delete_by_ids(self, ids: Sequence[int]) -> None:
        """Delete vectors from Pinecone by their IDs."""
        if not ids:
            return
        str_ids = [str(i) for i in ids]
        batch_size = 100
        for j in range(0, len(str_ids), batch_size):
            batch = str_ids[j : j + batch_size]
            try:
                await _run_blocking(self._sem, self._index.delete, ids=batch, namespace=self.config.namespace or "")
            except Exception as exc:
                raise RuntimeError(f"Failed to delete vectors from Pinecone: {exc}") from exc

    async def existing_ids(self, ids: Sequence[int]) -> "set[int]":
        """Those of ``ids`` that are stored."""
        found: set[int] = set()
        for start in range(0, len(ids), 100):
            batch = [str(i) for i in ids[start : start + 100]]
            answer = await _run_blocking(self._sem, self._index.fetch, ids=batch, namespace=self.config.namespace or "")
            found.update(int(i) for i in _field(answer, "vectors", None) or {})
        return found

    async def search(
        self,
        query_vector: Sequence[float],
        k: int,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """Search Pinecone with server-side tenant + exact metadata filters."""
        query_kwargs: Dict[str, Any] = dict(
            vector=list(query_vector),
            top_k=k,
            namespace=self.config.namespace or "",
            include_metadata=True,
        )
        combined = _combined_filter(tenant_filter, metadata_filter)
        for key, value in combined.items():
            _check_scalar_filter("Pinecone", key, value)
        if combined:
            query_kwargs["filter"] = {key: {"$eq": value} for key, value in combined.items()}
        try:
            response = await _run_blocking(self._sem, self._index.query, **query_kwargs)
        except Exception as exc:
            raise RuntimeError(f"Failed to search Pinecone index: {exc}") from exc

        results = []
        for match in _field(response, "matches", None) or []:
            score = float(_field(match, "score", 0.0) or 0.0)
            if self.config.metric == "euclidean":
                # A squared distance, where lower is closer.
                score = -(max(score, 0.0) ** 0.5)
            results.append(
                SimpleNamespace(
                    id=int(_field(match, "id")),
                    score=score,
                    payload=_from_pinecone_metadata(_field(match, "metadata")),
                )
            )
        return results


# ---------------------------------------------------------------------------
# Weaviate backend
# ---------------------------------------------------------------------------


class WeaviateBackend:
    """Adapter for Weaviate 1.27 and later, by its v4 Python client.

    The collection has a schema of its own, made when it does not exist: the
    metadata of a chunk is kept whole as JSON, and as ``key=value`` marks to
    filter on. So two documents may give one key two types, which a property of
    its own would refuse, and an identifier is matched whole, where Weaviate's
    default takes ``doc-1`` for a part of ``doc-1-b``.
    """

    _IDENTITY = ("document_id", "document_version", "tenant_id", "app_id")

    def __init__(self, config: VectorStoreConfig) -> None:
        """Connect, and make the collection if it does not exist.

        Raises
        ------
        ValueError:
            If required Weaviate configuration is missing, or the collection was
            not made by this package.
        ImportError:
            If the weaviate-client library is not installed.
        """
        _validate_weaviate_config(config)
        self.config = config
        self.class_name = str(config.class_name)

        try:
            import weaviate  # type: ignore
            from weaviate.classes.init import Auth  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Weaviate backend requires the 'weaviate-client' library (4.16 or later). "
                "Install it with: pip install kumbukumbu-rag[weaviate]"
            ) from e

        auth = Auth.api_key(config.weaviate_api_key) if config.weaviate_api_key else None
        http = urlsplit(str(config.weaviate_url))
        if not http.hostname:
            raise ValueError(f"weaviate_url is not an address: {config.weaviate_url!r}")
        try:
            if config.weaviate_grpc_url is None and http.hostname.endswith((".weaviate.cloud", ".weaviate.network")):
                self._client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=str(config.weaviate_url), auth_credentials=Auth.api_key(config.weaviate_api_key or "")
                )
            else:
                grpc = urlsplit(config.weaviate_grpc_url) if config.weaviate_grpc_url else http
                grpc_port = grpc.port if config.weaviate_grpc_url else 50051
                self._client = weaviate.connect_to_custom(
                    http_host=http.hostname,
                    http_port=http.port or (443 if http.scheme == "https" else 80),
                    http_secure=http.scheme == "https",
                    grpc_host=grpc.hostname or http.hostname,
                    grpc_port=grpc_port or (443 if grpc.scheme == "https" else 80),
                    grpc_secure=grpc.scheme == "https",
                    auth_credentials=auth,
                )
        except Exception as exc:
            raise RuntimeError(f"Failed to connect to Weaviate: {exc}") from exc
        try:
            self._collection = self._open_collection()
        except BaseException:
            self._client.close()
            raise
        self._sem = asyncio.Semaphore(_VECTOR_OP_CONCURRENCY)

    def _open_collection(self) -> Any:
        from weaviate.classes.config import Configure, DataType, Property, Tokenization, VectorDistances

        if not self._client.collections.exists(self.class_name):
            exact: Dict[str, Any] = {"tokenization": Tokenization.FIELD, "index_searchable": False}
            distance = {
                "cosine": VectorDistances.COSINE,
                "euclidean": VectorDistances.L2_SQUARED,
                "dot_product": VectorDistances.DOT,
            }[self.config.metric]
            try:
                self._client.collections.create(
                    self.class_name,
                    properties=[
                        *(Property(name=name, data_type=DataType.TEXT, **exact) for name in self._IDENTITY),
                        Property(name="vector_id", data_type=DataType.TEXT, **exact),
                        Property(name="marks", data_type=DataType.TEXT_ARRAY, **exact),
                        Property(
                            name="payload", data_type=DataType.TEXT, index_filterable=False, index_searchable=False
                        ),
                    ],
                    vector_config=Configure.Vectors.self_provided(
                        vector_index_config=Configure.VectorIndex.hnsw(distance_metric=distance)
                    ),
                )
            except Exception:
                # Another process may have made it in the meantime.
                if not self._client.collections.exists(self.class_name):
                    raise
        collection = self._client.collections.get(self.class_name)
        properties = {p.name: p for p in collection.config.get().properties}
        wrong = [
            name
            for name in (*self._IDENTITY, "vector_id", "marks", "payload")
            if name not in properties or (name != "payload" and properties[name].tokenization != Tokenization.FIELD)
        ]
        if wrong:
            raise ValueError(
                f"The Weaviate collection {self.class_name!r} was not made by kumbukumbu-rag "
                f"({', '.join(wrong)} missing or tokenized): give another class_name."
            )
        return collection

    def close(self) -> None:
        """Close the connection."""
        self._client.close()

    @staticmethod
    def _uuid(vec_id: int) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"vector-{vec_id}"))

    @staticmethod
    def _mark(key: str, value: Any) -> str:
        # 1 and 1.0 are one number.
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return f"{key}={json.dumps(value)}"

    async def upsert_embeddings(
        self,
        ids: Sequence[int],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        """Write vectors, in place of those stored under the same ids."""
        _check_lengths(ids, vectors, metadatas)
        from weaviate.classes.data import DataObject

        objects = []
        for i, (vec_id, vector) in enumerate(zip(ids, vectors, strict=True)):
            metadata = metadatas[i] if metadatas else {}
            properties: Dict[str, Any] = {
                "vector_id": str(vec_id),
                "payload": json.dumps(metadata),
                "marks": [self._mark(k, v) for k, v in metadata.items() if isinstance(v, (str, int, float, bool))],
            }
            # The text is what one looks for, not what one filters on.
            properties["marks"] = [m for m in properties["marks"] if not m.startswith("text=")]
            properties.update({k: str(metadata[k]) for k in self._IDENTITY if metadata.get(k) is not None})
            objects.append(DataObject(properties=properties, uuid=self._uuid(vec_id), vector=list(vector)))

        for start in range(0, len(objects), 100):
            try:
                written = await _run_blocking(
                    self._sem, self._collection.data.insert_many, objects[start : start + 100]
                )
            except Exception as exc:
                raise RuntimeError(f"Failed to upsert vectors to Weaviate: {exc}") from exc
            # An object it refuses is reported here, not raised.
            if written.errors:
                first = next(iter(written.errors.values()))
                raise RuntimeError(
                    f"Failed to upsert vectors to Weaviate: {len(written.errors)} refused, "
                    f"the first with: {first.message}"
                )

    def _where(self, equal: Dict[str, Any]) -> Any:
        """The filter of what holds every key and value of ``equal``."""
        from weaviate.classes.query import Filter

        conditions = []
        for key, value in equal.items():
            _check_scalar_filter("Weaviate", key, value)
            if key in self._IDENTITY and isinstance(value, str):
                conditions.append(Filter.by_property(key).equal(value))
            elif key == "text":
                raise ValueError("Weaviate does not filter on a chunk's text")
            else:
                conditions.append(Filter.by_property("marks").contains_all([self._mark(key, value)]))
        return Filter.all_of(conditions) if conditions else None

    def _delete_where(self, where: Any) -> None:
        # One call deletes 10,000 objects at most.
        while True:
            done = self._collection.data.delete_many(where=where)
            if done.failed:
                raise RuntimeError(f"{done.failed} objects could not be deleted")
            if not done.successful:
                return

    async def delete_by_document(
        self,
        document_id: str,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        exclude_version: Optional[str] = None,
    ) -> None:
        """Delete the vectors of a document, within ``tenant_filter``.

        ``exclude_version`` keeps the vectors of that version: versioned staging
        removes the superseded ones, and not the ones just written.
        """
        from weaviate.classes.query import Filter

        where = self._where({"document_id": document_id, **(tenant_filter or {})})
        if exclude_version is not None:
            where = Filter.all_of([where, Filter.by_property("document_version").not_equal(str(exclude_version))])
        try:
            await _run_blocking(self._sem, self._delete_where, where)
        except Exception as exc:
            raise RuntimeError(f"Failed to delete vectors for document {document_id!r} from Weaviate: {exc}") from exc

    async def delete_by_ids(self, ids: Sequence[int]) -> None:
        """Delete vectors from Weaviate by their IDs."""
        from weaviate.classes.query import Filter

        for start in range(0, len(ids), 100):
            batch = [self._uuid(i) for i in ids[start : start + 100]]
            try:
                await _run_blocking(self._sem, self._delete_where, Filter.by_id().contains_any(batch))
            except Exception as exc:
                raise RuntimeError(f"Failed to delete vectors from Weaviate: {exc}") from exc

    async def existing_ids(self, ids: Sequence[int]) -> "set[int]":
        """Those of ``ids`` that are stored."""
        from weaviate.classes.query import Filter

        found: set[int] = set()
        for start in range(0, len(ids), 100):
            batch = [self._uuid(i) for i in ids[start : start + 100]]
            answer = await _run_blocking(
                self._sem,
                self._collection.query.fetch_objects,
                filters=Filter.by_id().contains_any(batch),
                limit=len(batch),
                return_properties=["vector_id"],
            )
            found.update(int(o.properties["vector_id"]) for o in answer.objects)
        return found

    async def search(
        self,
        query_vector: Sequence[float],
        k: int,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """Search Weaviate with server-side tenant + exact metadata filters."""
        from weaviate.classes.query import MetadataQuery

        where = self._where(_combined_filter(tenant_filter, metadata_filter))
        try:
            answer = await _run_blocking(
                self._sem,
                self._collection.query.near_vector,
                near_vector=list(query_vector),
                limit=k,
                filters=where,
                return_metadata=MetadataQuery(distance=True),
                return_properties=["vector_id", "payload"],
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to search Weaviate: {exc}") from exc

        def _score(distance: float) -> float:
            if self.config.metric == "cosine":
                return 1.0 - distance
            if self.config.metric == "euclidean":
                return -float(max(distance, 0.0) ** 0.5)
            return -distance  # the negated dot product

        return [
            SimpleNamespace(
                id=int(o.properties["vector_id"]),
                score=_score(float(o.metadata.distance or 0.0)),
                payload=json.loads(o.properties["payload"]),
            )
            for o in answer.objects
        ]


class _QdrantBackend:
    """Qdrant vector store backend using the qdrant-client library."""

    def __init__(self, config: VectorStoreConfig):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is required for the Qdrant backend. Install it with: pip install kumbukumbu-rag[qdrant]"
            ) from exc

        url = config.qdrant_url
        if not url:
            raise RuntimeError("qdrant_url is required for the Qdrant backend")

        self._metric = config.metric
        self._client = QdrantClient(url=url, api_key=config.qdrant_api_key, timeout=60)
        self._collection = config.qdrant_collection or "kumbukumbu_default"
        if config.dimension is None:
            raise RuntimeError("dimension is required for the Qdrant backend")
        self._dimension: int = config.dimension

        metric_map = {
            "cosine": Distance.COSINE,
            "euclidean": Distance.EUCLID,
            "dot_product": Distance.DOT,
        }
        distance = metric_map.get(config.metric, Distance.COSINE)

        if not self._client.collection_exists(self._collection):
            try:
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config=VectorParams(size=self._dimension, distance=distance),
                )
            except Exception:
                # Another process may have made it in the meantime.
                if not self._client.collection_exists(self._collection):
                    raise
        self._sem = asyncio.Semaphore(_VECTOR_OP_CONCURRENCY)

    def close(self) -> None:
        """Close the connection."""
        self._client.close()

    @staticmethod
    def _condition(key: str, value: Any) -> Any:
        """What holds ``value`` under ``key``, a top-level key whatever it is
        made of. A number is matched whether it was stored as 1 or as 1.0."""
        from qdrant_client.models import FieldCondition, MatchValue, Range

        _check_scalar_filter("Qdrant", key, value)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            key = f'"{key}"'
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return FieldCondition(key=key, range=Range(gte=value, lte=value))
        return FieldCondition(key=key, match=MatchValue(value=value))

    def find_ids_by_document(self, document_id: str) -> List[int]:
        """Query Qdrant for point IDs whose payload contains document_id."""
        try:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            result = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                ),
                limit=10_000,
                with_payload=False,
                with_vectors=False,
            )
            points, _next_page = result
            return [int(p.id) for p in points]
        except Exception:
            return []

    async def delete_by_document(
        self,
        document_id: str,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        exclude_version: Optional[str] = None,
    ) -> None:
        """Delete vectors for a document using a payload filter.

        ``tenant_filter`` adds ``must`` conditions so the delete is scoped to
        the caller's tenant/app and never removes another tenant's chunks
        sharing the same ``document_id``.

        ``exclude_version`` adds a ``must_not`` condition on ``document_version``
        so the delete removes every OTHER version but keeps the just-upserted
        one (versioned staging cleanup), all server-side.
        """
        try:
            from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

            must = [FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            if tenant_filter:
                for key, val in tenant_filter.items():
                    must.append(FieldCondition(key=key, match=MatchValue(value=val)))
            must_not: Optional[List[Any]] = None
            if exclude_version is not None:
                must_not = [
                    FieldCondition(
                        key="document_version",
                        match=MatchValue(value=str(exclude_version)),
                    )
                ]
            # `wait=False` for the cleanup of an ingest: queued, not flushed to
            # disk before answering. A document deleted on request is waited for.
            #
            # The client waits by default, which costs 165 ms per call against a
            # local Qdrant — and this runs ONCE PER DOCUMENT, on the cleanup half
            # of versioned staging. Nothing waits on it: the caller retries it,
            # logs if it never lands, and the next ingest of the same document
            # re-runs the same "delete every version but the current one" purge
            # and heals it. Qdrant applies operations on a shard in the order it
            # receives them, so the upsert that precedes this one is already
            # ahead of it in the queue.
            #
            # The upsert keeps waiting, deliberately: staging has to KNOW the
            # replacement landed before anything is removed.
            await _run_blocking(
                self._sem,
                self._client.delete,
                collection_name=self._collection,
                wait=exclude_version is None,
                points_selector=FilterSelector(filter=Filter(must=must, must_not=must_not)),
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to delete vectors for document {document_id!r} from Qdrant: {exc}") from exc

    async def delete_by_ids(self, ids: Sequence[int]) -> None:
        """Delete vectors from Qdrant by their IDs."""
        if not ids:
            return
        from qdrant_client.models import PointIdsList

        await _run_blocking(
            self._sem,
            self._client.delete,
            collection_name=self._collection,
            points_selector=PointIdsList(points=[int(i) for i in ids]),
        )

    async def upsert_embeddings(
        self,
        ids: Sequence[int],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        from qdrant_client.models import PointStruct

        _check_lengths(ids, vectors, metadatas)
        points = []
        for idx, (point_id, vec) in enumerate(zip(ids, vectors, strict=True)):
            payload = metadatas[idx] if metadatas is not None else None
            points.append(PointStruct(id=point_id, vector=list(vec), payload=payload))

        await _run_blocking(self._sem, self._client.upsert, collection_name=self._collection, points=points)

    async def existing_ids(self, ids: Sequence[int]) -> "set[int]":
        """Those of ``ids`` that are stored."""
        records = await _run_blocking(
            self._sem,
            self._client.retrieve,
            collection_name=self._collection,
            ids=[int(i) for i in ids],
            with_payload=False,
            with_vectors=False,
        )
        return {int(record.id) for record in records}

    async def search(
        self,
        query_vector: Sequence[float],
        k: int,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        from qdrant_client.models import Filter

        query_kwargs: Dict[str, Any] = dict(
            collection_name=self._collection,
            query=list(query_vector),
            limit=k,
        )
        combined = _combined_filter(tenant_filter, metadata_filter)
        if combined:
            query_kwargs["query_filter"] = Filter(must=[self._condition(key, val) for key, val in combined.items()])
        answer = await _run_blocking(self._sem, self._client.query_points, **query_kwargs)
        # With the Euclidean metric Qdrant gives the distance, where lower is closer.
        sign = -1.0 if self._metric == "euclidean" else 1.0
        return [SimpleNamespace(id=hit.id, score=sign * hit.score, payload=hit.payload) for hit in answer.points]


# ---------------------------------------------------------------------------
# VectorStore adapter
# ---------------------------------------------------------------------------


class VectorStoreAdapter:
    """Adapter over different vector store backends.

    Parameters
    ----------
    config:
        :class:`VectorStoreConfig` instance describing the backend.

    Notes
    -----
    ``in_memory`` uses the Rust-backed :class:`kumbukumbu_rag.VectorStore` and
    keeps nothing after the process ends. The others need their client library.
    Whatever the backend and the metric, a higher score is a closer match; with
    ``euclidean`` it is the distance, negated.
    """

    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self._backend = config.backend

        self._store: Any
        if self._backend is VectorStoreBackend.IN_MEMORY:
            # Uses the Rust-backed VectorStore exposed via PyO3, falling back
            # to a pure-Python implementation when Rust is not available.
            if config.dimension is None:
                raise RuntimeError("dimension is required for the in-memory backend")
            if VectorStore is not None:
                self._store = VectorStore(
                    dimension=config.dimension,
                    metric="l2" if config.metric == "euclidean" else config.metric,
                )
            else:
                self._store = _FallbackVectorStore(dimension=config.dimension, metric=config.metric)
        elif self._backend is VectorStoreBackend.QDRANT:
            self._store = _QdrantBackend(config)
        elif self._backend is VectorStoreBackend.PINECONE:
            self._store = PineconeBackend(config)
        elif self._backend is VectorStoreBackend.WEAVIATE:
            self._store = WeaviateBackend(config)
        else:  # pragma: no cover - defensive
            raise RuntimeError(f"Unknown vector store backend: {self._backend}")

    @property
    def backend(self) -> VectorStoreBackend:
        return self._backend

    @property
    def corpus_id(self) -> str:
        """Names the corpus stored here. Another store has another one, and so has
        an in-memory store after a restart: it is empty then."""
        corpus = self.__dict__.get("_corpus_id")
        if corpus is None:
            config = self.config
            place: Sequence[Optional[str]]
            if self._backend is VectorStoreBackend.QDRANT:
                place = (config.qdrant_url, config.qdrant_collection)
            elif self._backend is VectorStoreBackend.PINECONE:
                place = (config.index_name, config.namespace)
            elif self._backend is VectorStoreBackend.WEAVIATE:
                place = (config.weaviate_url, config.class_name)
            else:
                place = (uuid.uuid4().hex,)
            corpus = self._corpus_id = json.dumps([self._backend.value, *place])
        return str(corpus)

    def document_lock(self, *key: Optional[str]) -> asyncio.Lock:
        """The lock of one document. Two ingests of it at once would each remove
        what the other wrote."""
        locks = self.__dict__.setdefault("_document_locks", weakref.WeakValueDictionary())
        lock: Optional[asyncio.Lock] = locks.get(key)
        if lock is None:
            lock = locks[key] = asyncio.Lock()
        return lock

    async def existing_ids(self, ids: Sequence[int]) -> "set[int]":
        """Those of ``ids`` that are stored."""
        if self._backend is VectorStoreBackend.IN_MEMORY:
            storage = getattr(self._store, "_storage", None)
            if storage is not None:
                return {i for i in ids if i in storage}
            return set(self._store.existing_ids([int(i) for i in ids]))
        found: set[int] = await self._store.existing_ids(ids)
        return found

    async def close(self) -> None:
        """Close the connection of a remote backend."""
        close = getattr(self._store, "close", None)
        if callable(close):
            await asyncio.to_thread(close)

    async def upsert_embeddings(
        self,
        ids: Sequence[int],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        """Upsert a batch of embeddings into the underlying store.

        Parameters
        ----------
        ids:
            Integer IDs (will typically be per-chunk IDs generated by the
            ingestion pipeline).
        vectors:
            Embedding vectors; must all have the same dimensionality.
        metadatas:
            Optional list of JSON-serialisable metadata dicts.
        """

        _check_lengths(ids, vectors, metadatas)

        if self._backend is VectorStoreBackend.IN_MEMORY:
            for idx, (i, vec) in enumerate(zip(ids, vectors, strict=True)):
                metadata_json = None
                if metadatas is not None:
                    metadata_json = json.loads(json.dumps(metadatas[idx]))
                await self._store.upsert(int(i), list(vec), metadata_json)
        elif self._backend in (VectorStoreBackend.QDRANT, VectorStoreBackend.PINECONE, VectorStoreBackend.WEAVIATE):
            await self._store.upsert_embeddings(ids, vectors, metadatas)
        else:  # pragma: no cover - currently unreachable
            raise RuntimeError(f"Backend {self._backend} does not support upsert_embeddings yet")

    async def delete_by_ids(self, ids: Sequence[int]) -> None:
        """Delete vectors by their IDs.

        Parameters
        ----------
        ids:
            Integer IDs of vectors to remove.
        """
        if not ids:
            return
        if self._backend is VectorStoreBackend.IN_MEMORY:
            for i in ids:
                await self._store.delete(int(i))
        elif self._backend in (
            VectorStoreBackend.QDRANT,
            VectorStoreBackend.PINECONE,
            VectorStoreBackend.WEAVIATE,
        ):
            await self._store.delete_by_ids(ids)

    async def delete_by_document(
        self,
        document_id: str,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Delete all vectors for a document using backend-native metadata filter.

        This is more efficient than ``find_ids_by_document`` +
        ``delete_by_ids`` because persistent backends can filter and delete
        in a single server-side operation (no dummy-vector query needed).

        ``tenant_filter`` is forwarded to the backend so deletion is scoped to
        the caller's tenant/app — re-ingesting a ``document_id`` for one tenant
        must not delete another tenant's chunks for the same id.
        """
        fn = getattr(self._store, "delete_by_document", None)
        if callable(fn):
            await fn(document_id, tenant_filter=tenant_filter)
            return

        await self.delete_by_ids(self._scoped_ids(document_id, tenant_filter))

    def _scoped_ids(self, document_id: str, tenant_filter: Optional[Dict[str, Any]]) -> List[int]:
        """The ids of a document within ``tenant_filter``, on a store that cannot
        delete by filter itself.

        Two tenants may use one ``document_id``. A store that cannot tell their
        chunks apart is refused rather than asked for all of them.
        """
        by_filter = getattr(self._store, "find_ids", None)
        if callable(by_filter):
            return list(by_filter({"document_id": document_id, **(tenant_filter or {})}))
        ids = self.find_ids_by_document(document_id)
        if not ids or not tenant_filter:
            return ids
        by_key = getattr(self._store, "find_ids_by_metadata", None)
        if not callable(by_key):
            raise RuntimeError(
                "Cannot tenant-scope a deletion on this backend: it has neither "
                "delete_by_document(tenant_filter=..., exclude_version=...) nor "
                "find_ids_by_metadata. Refusing an unscoped cross-tenant delete."
            )
        for key, val in tenant_filter.items():
            allowed = set(by_key(key, val))
            ids = [i for i in ids if i in allowed]
        return ids

    def find_ids_by_document(self, document_id: str) -> List[int]:
        """Return vector IDs associated with a given document_id.

        Each backend queries its own metadata/payload index so that stale
        chunk discovery does **not** depend on process-local state and
        survives restarts.
        """
        if self._backend is VectorStoreBackend.IN_MEMORY:
            ids: List[int] = self._store.find_ids_by_metadata("document_id", document_id)
            return ids
        elif self._backend in (
            VectorStoreBackend.QDRANT,
            VectorStoreBackend.PINECONE,
            VectorStoreBackend.WEAVIATE,
        ):
            fn = getattr(self._store, "find_ids_by_document", None)
            return fn(document_id) if callable(fn) else []
        return []

    async def purge_stale_versions(
        self,
        document_id: str,
        *,
        keep_ids: "set[int]",
        keep_version: Optional[str] = None,
        tenant_filter: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Delete a document's superseded-version vectors, keeping ``keep_ids``.

        This is the CLEANUP half of versioned staging: the replacement was
        already upserted under a new version, so here we remove the OLD version's
        vectors WITHOUT touching the just-staged new ones.

        Restart-safe: existing IDs are discovered from backend metadata
        (``find_ids_by_document``), not from process-local state. When the
        backend cannot enumerate IDs (e.g. Pinecone), it deletes by metadata
        filter EXCLUDING the kept version so the new vectors survive.
        """
        keep = set(keep_ids)

        # PREFERRED: a backend-native, server-side version-excluding delete
        # (document_id + tenant_filter + document_version != keep_version). This
        # is a single scoped operation with NO cross-tenant risk — Pinecone,
        # Qdrant and Weaviate all support ``exclude_version``. Used whenever we
        # know the version being kept.
        native = getattr(self._store, "delete_by_document", None)
        if callable(native) and keep_version is not None:
            try:
                await native(
                    document_id,
                    tenant_filter=tenant_filter,
                    exclude_version=keep_version,
                )
                return
            except TypeError:
                # Backend's delete_by_document predates ``exclude_version`` —
                # fall through to the enumerable path (which fails closed if it
                # cannot tenant-scope).
                pass

        # ENUMERABLE fallback (in-memory stores): the document's ids, within the
        # tenant, less the ones to keep.
        stale = [i for i in self._scoped_ids(document_id, tenant_filter) if i not in keep]
        if stale:
            await self.delete_by_ids(stale)

    async def search(
        self,
        query_vector: Sequence[float],
        k: int,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """Search for nearest neighbours, applying exact metadata filters.

        Both ``tenant_filter`` and the caller's exact ``metadata_filter`` are
        enforced BEFORE the top-``k`` cut so a valid corpus row is never dropped
        just because it ranked outside the unfiltered global neighbours:

        Each store ranks only what holds both. :class:`QueryEngine` checks the
        results again.
        """

        if self._backend is VectorStoreBackend.IN_MEMORY:
            combined = _combined_filter(tenant_filter, metadata_filter)
            hits: List[Any] = await self._store.search(list(query_vector), k, combined or None)
            return hits
        elif self._backend in (VectorStoreBackend.QDRANT, VectorStoreBackend.PINECONE, VectorStoreBackend.WEAVIATE):
            remote: List[Any] = await self._store.search(
                query_vector,
                k,
                tenant_filter=tenant_filter,
                metadata_filter=metadata_filter,
            )
            return remote
        raise RuntimeError(f"Backend {self._backend} does not support search yet")  # pragma: no cover


# ---------------------------------------------------------------------------
# Document ingestion
# ---------------------------------------------------------------------------


def _stable_chunk_id(
    doc_id: str,
    chunk_index: int,
    tenant_id: Optional[str] = None,
    app_id: Optional[str] = None,
    version: Optional[str] = None,
) -> int:
    """Generate a stable 64-bit integer ID for a document chunk.

    IDs are derived from ``(tenant_id, app_id, doc_id, version, chunk_index)``
    using a hash function so that repeated ingestions of the same document do not
    overwrite each other unintentionally.

    Including ``tenant_id``/``app_id`` is what keeps the identity
    **tenant-scoped**: two tenants ingesting the same ``document_id`` produce
    distinct chunk IDs, so one tenant's re-ingest can never collide with —
    and thereby overwrite — another tenant's chunks.

    Including ``version`` is what enables VERSIONED STAGING: a re-ingest whose
    content changed produces a different version, hence different chunk IDs, so
    the replacement is upserted ALONGSIDE the current version and the stale
    vectors are removed only after the switch. Identical content yields the same
    version (and IDs), so a no-op re-ingest overwrites in place idempotently.
    """

    # The document id may hold a ``:``, as an address does. In the tenant and the
    # application it is escaped, or ``a`` / ``b:c`` and ``a:b`` / ``c`` would be one.
    scope = ":".join((part or "").replace("\\", "\\\\").replace(":", "\\:") for part in (tenant_id, app_id))
    raw = f"{scope}:{doc_id}:{version or ''}:{chunk_index}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def _ingest_embed_batch_size() -> int:
    """Bounded embed/upsert batch size for ingestion (env-configurable)."""
    return _positive_int_env(("KUMBUKUMBU_RAG_INGEST_EMBED_BATCH",), 64)


# Bounded retry for stale-version cleanup (env-configurable). Reduces the window
# where a transient backend hiccup leaves a superseded version visible.
_STALE_PURGE_ATTEMPTS = _positive_int_env(("KUMBUKUMBU_RAG_STALE_PURGE_ATTEMPTS",), 2)


class DocumentProcessor:
    """Ingestion pipeline built on top of Rust chunking and embeddings.

    This class is usually used indirectly via :class:`RAGService`.
    """

    def __init__(
        self,
        *,
        chunking: ChunkingSettings,
        embedding_backend: AsyncEmbeddingBackend,
        vectorstore: VectorStoreAdapter,
        tenant_id: Optional[str] = None,
        app_id: Optional[str] = None,
    ) -> None:
        self._chunking = chunking
        self._embedding = embedding_backend
        self._vectorstore = vectorstore
        self._tenant_id = tenant_id
        self._app_id = app_id
        # Chunk IDs per document, only for a store that cannot find them itself.
        self._doc_chunk_ids: Dict[str, List[int]] = {}
        #: How many documents were written or removed: tells an answer kept from
        #: before a change from one of the corpus as it is.
        self.changes = 0

        # Use Rust Chunker when available, otherwise fall back to pure-Python.
        self._chunker: Any
        if Chunker is not None:
            self._chunker = Chunker(
                strategy=chunking.strategy,
                min_chunk_size=chunking.min_chunk_size,
                max_chunk_size=chunking.max_chunk_size,
                overlap=chunking.overlap,
                similarity_threshold=chunking.similarity_threshold,
            )
        else:
            self._chunker = _FallbackChunker(
                strategy=chunking.strategy,
                min_chunk_size=chunking.min_chunk_size,
                max_chunk_size=chunking.max_chunk_size,
                overlap=chunking.overlap,
                similarity_threshold=chunking.similarity_threshold,
            )

    async def ingest(self, documents: Iterable[DocumentInput]) -> None:
        """Ingest documents with versioned staging and bounded, streaming batches.

        Parameters
        ----------
        documents:
            Iterable of :class:`DocumentInput` instances. Consumed LAZILY — the
            whole corpus is never materialized; documents are processed one at a
            time and each document's chunks are embedded/upserted in bounded
            batches (``KUMBUKUMBU_RAG_INGEST_EMBED_BATCH``).

        Per document the sequence is (versioned staging):

        1. Chunk the document and derive a content-hash ``version``.
        2. Embed + upsert the replacement chunks under the NEW version (their IDs
           include the version, so they do not overwrite the current version).
        3. Only once every batch is written, delete the previous version's.

        A failure, or a cancellation, therefore leaves the current version fully
        queryable: what was written of the new one is removed, and nothing of the
        current one is, even when both have the same text. A document with no text
        left is removed.
        """
        tenant_filter: Optional[Dict[str, Any]] = None
        if self._tenant_id and self._app_id:
            tenant_filter = {"tenant_id": self._tenant_id, "app_id": self._app_id}

        # Iterate LAZILY — do NOT list() the corpus. Each document is fully
        # processed (and its memory released) before the next is pulled.
        for doc in documents:
            await self._ingest_one(doc, tenant_filter)

    async def _ingest_one(self, doc: DocumentInput, tenant_filter: Optional[Dict[str, Any]]) -> None:
        """Stage, verify, switch, and clean up a single document version."""
        lock = getattr(self._vectorstore, "document_lock", None)
        async with lock(self._tenant_id, self._app_id, doc.id) if callable(lock) else contextlib.nullcontext():
            try:
                await self._replace(doc, tenant_filter)
            finally:
                self.changes += 1

    async def delete(self, document_id: str) -> None:
        """Remove every chunk of a document, within the tenant and application."""
        tenant_filter: Optional[Dict[str, Any]] = None
        if self._tenant_id and self._app_id:
            tenant_filter = {"tenant_id": self._tenant_id, "app_id": self._app_id}
        lock = getattr(self._vectorstore, "document_lock", None)
        async with lock(self._tenant_id, self._app_id, document_id) if callable(lock) else contextlib.nullcontext():
            try:
                await self._vectorstore.delete_by_document(document_id, tenant_filter=tenant_filter)
                self._doc_chunk_ids.pop(document_id, None)
            finally:
                self.changes += 1

    async def _replace(self, doc: DocumentInput, tenant_filter: Optional[Dict[str, Any]]) -> None:
        try:
            # On a thread: a long text takes a while to cut.
            chunks = list(await asyncio.to_thread(self._chunker.chunk, doc.text))
        except Exception as exc:
            raise RuntimeError(f"Chunking failed for document {doc.id!r}: {exc}") from exc

        if not chunks:
            # Emptied: what it said before must not be found any more.
            await self._vectorstore.delete_by_document(doc.id, tenant_filter=tenant_filter)
            self._doc_chunk_ids.pop(doc.id, None)
            return

        # Content-hash version: identical content → same version (idempotent
        # in-place overwrite); changed content → new version (staged alongside).
        version = self._document_version(chunks)

        chunk_texts: List[str] = []
        chunk_metadatas: List[Dict[str, Any]] = []
        chunk_ids: List[int] = []
        chunk_index_counter = 0
        for ch in chunks:
            md = dict(doc.metadata)
            # RESERVED identity fields are set UNCONDITIONALLY from server-derived
            # values, after copying user metadata — never ``setdefault``. With
            # setdefault, a document whose metadata carried a forged
            # ``tenant_id``/``app_id`` was indexed under ANOTHER tenant's scope
            # (cross-tenant RAG poisoning: the victim's tenant-filtered queries
            # returned the attacker's chunk), and a forged ``document_id``/
            # ``document_version``/chunk fields could corrupt stale-version
            # cleanup. User metadata may add anything EXCEPT these keys.
            server_chunk_id = getattr(ch, "chunk_id", None)
            if server_chunk_id is not None:
                md["chunk_id"] = server_chunk_id
            else:
                md.pop("chunk_id", None)
            server_chunk_index = getattr(ch, "chunk_index", None)
            local_idx = int(server_chunk_index if server_chunk_index is not None else chunk_index_counter)
            md["chunk_index"] = local_idx
            server_total = getattr(ch, "total_chunks", None)
            if server_total is not None:
                md["total_chunks"] = server_total
            else:
                md.pop("total_chunks", None)
            md["document_id"] = doc.id
            md["document_version"] = version
            if self._tenant_id:
                md["tenant_id"] = self._tenant_id
            if self._app_id:
                md["app_id"] = self._app_id
            md["text"] = ch.text
            cid = _stable_chunk_id(doc.id, local_idx, self._tenant_id, self._app_id, version=version)
            chunk_ids.append(cid)
            chunk_texts.append(ch.text)
            chunk_metadatas.append(md)
            chunk_index_counter += 1

        # The chunks already stored under these ids: the same text, ingested again,
        # is written over itself. A failure must not remove those.
        existing_ids = getattr(self._vectorstore, "existing_ids", None)
        already = set(self._doc_chunk_ids.get(doc.id, []))
        if callable(existing_ids):
            already = await existing_ids(chunk_ids)

        # STAGE: embed + upsert the replacement under the new version, in bounded
        # batches. Nothing is deleted yet, so the current version stays live.
        batch_size = _ingest_embed_batch_size()
        tried: List[int] = []
        try:
            for start in range(0, len(chunk_ids), batch_size):
                b_ids = chunk_ids[start : start + batch_size]
                b_embeddings = await self._embedding.embed(chunk_texts[start : start + batch_size])
                if len(b_embeddings) != len(b_ids):
                    raise RuntimeError(
                        f"Embedding count {len(b_embeddings)} does not match chunk id "
                        f"count {len(b_ids)} for document {doc.id!r}"
                    )
                # Before the call: one that fails may have written a part.
                tried.extend(b_ids)
                await self._vectorstore.upsert_embeddings(
                    b_ids, b_embeddings, chunk_metadatas[start : start + batch_size]
                )
        except BaseException:
            # A cancellation too: half of a version must not stay beside the
            # current one, which was never touched.
            await asyncio.shield(self._rollback_staged([i for i in tried if i not in already]))
            raise

        purge = getattr(self._vectorstore, "purge_stale_versions", None)
        previous_ids: List[int] = []
        if not callable(purge):
            previous_ids = self._doc_chunk_ids.get(doc.id, [])
            self._doc_chunk_ids[doc.id] = list(chunk_ids)

        # CLEANUP: delete EVERY superseded version's vectors now that the new one
        # is live. This is the durable visibility boundary — the vector store
        # itself, NOT a process-local dict: the purge discovers the document's
        # existing vectors from backend metadata (restart-safe) and removes every
        # version except the one just staged, so the store converges to
        # "active-version only" regardless of which process serves later queries.
        # It also self-heals a PRIOR ingest whose purge failed, because it always
        # targets "all versions != the current one", not just the last version's
        # ids. Bounded retry reduces the transient-failure window.
        new_id_set = set(chunk_ids)
        cleanup_ok = False
        last_exc: Optional[Exception] = None
        for _attempt in range(_STALE_PURGE_ATTEMPTS):
            try:
                if callable(purge):
                    await purge(
                        doc.id,
                        keep_ids=new_id_set,
                        keep_version=version,
                        tenant_filter=tenant_filter,
                    )
                else:
                    # Store without version-aware purge (e.g. a test double):
                    # fall back to the process-local record of prior ids.
                    stale = [cid for cid in previous_ids if cid not in new_id_set]
                    if stale:
                        await self._vectorstore.delete_by_ids(stale)
                cleanup_ok = True
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        if not cleanup_ok:
            # Do NOT silently swallow: an un-purged prior version can be returned
            # by queries until this document is re-ingested (which will re-run
            # this same "delete all non-current versions" purge and self-heal).
            logger.error(
                "Stale-vector cleanup FAILED for document %r after %d attempts: "
                "%s. Superseded-version chunks may remain visible to queries "
                "until the next ingest of this document re-runs the purge.",
                doc.id,
                _STALE_PURGE_ATTEMPTS,
                last_exc,
            )

    def _document_version(self, chunks: List[Any]) -> str:
        """Derive a stable version token from a document's chunk texts."""
        h = hashlib.blake2b(digest_size=8)
        if ":" in f"{self._tenant_id}{self._app_id}" or "\\" in f"{self._tenant_id}{self._app_id}":
            # Their chunk ids changed after 0.1.0: another version, so that the
            # chunks under the old ids are removed as superseded.
            h.update(b"escaped scope")
        for ch in chunks:
            h.update(b"\x1f")
            h.update((getattr(ch, "text", "") or "").encode("utf-8"))
        return h.hexdigest()

    async def _rollback_staged(self, staged_ids: List[int]) -> None:
        """Remove partially-staged new-version vectors after a staging failure."""
        if not staged_ids:
            return
        try:
            await self._vectorstore.delete_by_ids(list(staged_ids))
        except Exception:
            logger.warning(
                "Rollback of %d staged vectors failed; they may linger until the "
                "next successful ingest of this document",
                len(staged_ids),
            )


# ---------------------------------------------------------------------------
# Query engine
# ---------------------------------------------------------------------------


class QueryEngine:
    """High-level query API over the vector store.

    Supports basic filtering and optional reranking hooks.
    """

    def __init__(
        self,
        *,
        embedding_backend: AsyncEmbeddingBackend,
        vectorstore: VectorStoreAdapter,
        config: QueryConfig,
        tenant_id: Optional[str] = None,
        app_id: Optional[str] = None,
    ) -> None:
        self._embedding = embedding_backend
        self._vectorstore = vectorstore
        self._config = config
        self._tenant_id = tenant_id
        self._app_id = app_id

    async def query(
        self,
        text: str,
        *,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[QueryResult]:
        """Run a semantic search query.

        Parameters
        ----------
        text:
            Natural-language query.
        k:
            Maximum number of results to return. Defaults to
            :attr:`QueryConfig.default_k`.
        filters:
            Optional exact metadata filters. Applied by the store BEFORE the
            top-k cut, so a valid corpus row matching the filter is not dropped
            just because it ranked outside the unfiltered global neighbours. The
            client-side re-check below remains as a fail-closed safety net.
        """

        if k is None:
            k = self._config.default_k
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        embeddings = await self._embedding.embed([text])
        if not embeddings:
            return []

        query_vec = embeddings[0]
        tenant_filter: Optional[Dict[str, Any]] = None
        if self._tenant_id and self._app_id:
            tenant_filter = {"tenant_id": self._tenant_id, "app_id": self._app_id}
        raw_results = await self._vectorstore.search(
            query_vec,
            k,
            tenant_filter=tenant_filter,
            metadata_filter=filters,
        )

        results: List[QueryResult] = []
        for r in raw_results:
            payload = getattr(r, "payload", None)
            if payload is None:
                payload = getattr(r, "metadata", None)
            if payload is None:
                payload = {}
            elif isinstance(payload, str):
                # Payload may arrive as a JSON string from some backends.
                try:
                    parsed = json.loads(payload)
                    payload = parsed if isinstance(parsed, dict) else {"_raw_payload": payload}
                except (TypeError, ValueError):
                    payload = {"_raw_payload": payload}
            elif not isinstance(payload, dict):
                # Coerce any other type to a safe dict.
                try:
                    payload = dict(payload)
                except (TypeError, ValueError):
                    payload = {}

            # Client-side safety net: even though persistent backends enforce
            # tenant scope server-side, defensively re-check here so an
            # in-memory or misconfigured backend cannot leak cross-tenant
            # results.
            # Strict fail-closed: when scope is set on the engine, every
            # result must carry matching tenant_id/app_id metadata. Records
            # missing either field are rejected rather than accepted.
            if self._tenant_id:
                if payload.get("tenant_id") != self._tenant_id:
                    continue
            if self._app_id:
                if payload.get("app_id") != self._app_id:
                    continue

            # Client-side filtering by exact-match on metadata keys.
            if filters:
                skip = False
                for key, value in filters.items():
                    if payload.get(key) != value:
                        skip = True
                        break
                if skip:
                    continue

            score = float(getattr(r, "score", None) or getattr(r, "similarity", 0.0))
            if self._config.score_threshold is not None and score < self._config.score_threshold:
                continue

            results.append(
                QueryResult(
                    document_id=payload.get("document_id"),
                    chunk_id=str(payload.get("chunk_id", getattr(r, "id", ""))),
                    text=str(payload.get("text") or payload.get("chunk_text") or ""),
                    score=score,
                    metadata=payload,
                )
            )

        # Optional light-weight reranking step.
        if self._config.enable_rerank and results:
            # Example strategy: sort by score (descending) and prefer longer
            # chunk texts as a tie-breaker to surface richer contexts first.
            results.sort(key=lambda r: (r.score, len(r.text)), reverse=True)

        return results[:k]


# ---------------------------------------------------------------------------
# RAG service facade
# ---------------------------------------------------------------------------


class RAGServiceError(Exception):
    """High-level error raised by :class:`RAGService`."""


class RAGService:
    """High-level RAG service wrapping the Rust core.

    This is the main entry point for Python applications.

    Parameters
    ----------
    config:
        :class:`RAGServiceConfig` instance with reasonable defaults.
    embedding_backend:
        Optional custom embedding backend implementing
        :class:`AsyncEmbeddingBackend`. When omitted, a Rust-backed
        :class:`EmbeddingProvider` is created from :class:`EmbeddingConfig`.
    vectorstore_adapter:
        Optional pre-constructed :class:`VectorStoreAdapter`.
    """

    def __init__(
        self,
        config: RAGServiceConfig,
        *,
        embedding_backend: Optional[AsyncEmbeddingBackend] = None,
        vectorstore_adapter: Optional[VectorStoreAdapter] = None,
    ) -> None:
        # Enforce mandatory tenant context
        if not config.tenant_id or not config.app_id:
            raise ValueError("Tenant ID and App ID are required for isolation")

        # A copy: what is worked out below belongs to this service. Two services
        # built from one configuration object would otherwise share a namespace.
        config = config.model_copy(deep=True)
        self.config = config
        self.tenant_id: str = config.tenant_id
        self.app_id: str = config.app_id

        # Embedding backend
        if embedding_backend is None:
            if not config.embedding.api_key:
                raise RAGServiceError(
                    "EmbeddingConfig.api_key is required when no custom embedding_backend is provided."
                )
            if EmbeddingProvider is None:
                raise RAGServiceError(
                    "The compiled extension of kumbukumbu-rag is missing: pass an embedding_backend, "
                    "or install a wheel."
                )
            provider = EmbeddingProvider(
                base_url=config.embedding.base_url,
                model=config.embedding.model,
                api_key=config.embedding.api_key,
                dims=config.embedding.dims,
            )

            class _RustEmbeddingWrapper:
                def __init__(self, inner: EmbeddingProvider) -> None:
                    self._inner = inner

                @property
                def dims(self) -> int:
                    return self._inner.dims

                async def embed(self, texts: Sequence[str]) -> List[List[float]]:
                    return await self._inner.embed(list(texts))

            self._embedding: AsyncEmbeddingBackend = _RustEmbeddingWrapper(provider)
        else:
            self._embedding = embedding_backend

        # The width, BEFORE the store is built with it. Resolving it afterwards
        # left `None` to reach the Rust constructor, which wants an integer.
        try:
            emb_dims = self._embedding.dims
        except AttributeError:
            # Custom backend may not expose dims; there is nothing to derive.
            emb_dims = None

        if config.vectorstore.dimension is None:
            if emb_dims is None:
                raise RAGServiceError(
                    "Vector store dimension is not set and the embedding backend "
                    "does not report one. Set vectorstore.dimension."
                )
            config.vectorstore.dimension = emb_dims

        # Vector store
        if vectorstore_adapter is None:
            vs_config = config.vectorstore
            self._vectorstore = VectorStoreAdapter(vs_config)
        else:
            self._vectorstore = vectorstore_adapter

        stored_dims = {
            d for d in (self.config.vectorstore.dimension, self._vectorstore.config.dimension) if d is not None
        }
        if emb_dims is not None and stored_dims != {emb_dims}:
            raise RAGServiceError(
                f"Embedding dims ({emb_dims}) do not match vector store dimension "
                f"({', '.join(map(str, sorted(stored_dims)))})."
            )

        # Propagate tenant context to vectorstore config
        if self._vectorstore.config.tenant_id is None:
            self._vectorstore.config.tenant_id = self.tenant_id
        if self._vectorstore.config.app_id is None:
            self._vectorstore.config.app_id = self.app_id
        # Derive namespace from tenant if not explicitly set. Not on an adapter
        # that was passed: several tenants may share it, and the namespace would
        # be that of whichever came first.
        if vectorstore_adapter is None and self._vectorstore.config.namespace is None:
            self._vectorstore.config.namespace = f"{self.tenant_id}:{self.app_id}"

        # Sub-components
        self._processor = DocumentProcessor(
            chunking=config.chunking,
            embedding_backend=self._embedding,
            vectorstore=self._vectorstore,
            tenant_id=self.tenant_id,
            app_id=self.app_id,
        )
        self._engine = QueryEngine(
            embedding_backend=self._embedding,
            vectorstore=self._vectorstore,
            config=config.query,
            tenant_id=self.tenant_id,
            app_id=self.app_id,
        )

    async def ingest(self, documents: Iterable[DocumentInput | Dict[str, Any]]) -> None:
        """Ingest documents into the vector store.

        ``documents`` may be either :class:`DocumentInput` instances or plain
        dicts compatible with its fields.

        The iterable is normalized LAZILY and streamed straight into the
        processor — it is never materialized into a list here, so a large (or
        unbounded) generator is consumed incrementally, matching the processor's
        own streaming ingest. Per-document validation errors still surface with
        the offending document (the generator raises when that item is pulled).
        """

        def _normalized():
            for d in documents:
                yield d if isinstance(d, DocumentInput) else DocumentInput.model_validate(d)

        await self._processor.ingest(_normalized())

    async def delete(self, document_id: str) -> None:
        """Remove a document: none of its text is found any more. A document that
        is not there is no error."""
        await self._processor.delete(document_id)

    async def close(self) -> None:
        """Close the connection to the vector store."""
        await self._vectorstore.close()

    @property
    def corpus_id(self) -> str:
        """Names the corpus searched (see :attr:`VectorStoreAdapter.corpus_id`)."""
        return self._vectorstore.corpus_id

    @property
    def corpus_version(self) -> int:
        """Changes with every document this service writes or removes."""
        return self._processor.changes

    async def query(
        self,
        text: str,
        *,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[QueryResult]:
        """Run a semantic query against the ingested corpus.

        This is a thin wrapper over :class:`QueryEngine`.
        """

        if not self.tenant_id or not self.app_id:
            raise RAGServiceError("Tenant scope missing on RAGService.query — refusing to run unscoped retrieval")
        logger.debug(
            "RAGService.query tenant_id=%s app_id=%s k=%s",
            self.tenant_id,
            self.app_id,
            k,
        )
        try:
            return await self._engine.query(text, k=k, filters=filters)
        except _CORE_ERRORS as exc:  # pragma: no cover - defensive
            raise RAGServiceError(str(exc)) from exc

    async def retrieve(
        self,
        query: str,
        *,
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List["RetrievedChunk"]:
        """Retrieve up to ``k`` chunks projected to the cross-layer shape.

        Adapter that satisfies :class:`kumbukumbu_rag.rag.retriever_protocol.Retriever`
        — letting the L2 :class:`kumbukumbu_rag.rag.pipeline.RAGPipeline`
        consume L1 retrieval directly without going through the
        LangChain retriever path.

        Returns a list of :class:`kumbukumbu_rag.rag.types.RetrievedChunk`
        projected from ``query()``'s richer :class:`QueryResult` output.
        ``id`` is the chunk_id; ``document_id`` is propagated into
        ``metadata['document_id']`` when present.
        """

        from .rag.types import RetrievedChunk  # lazy import — keeps L1 import-time lean

        results = await self.query(query, k=k, filters=filters)
        chunks: List[RetrievedChunk] = []
        for r in results:
            meta = dict(r.metadata or {})
            if r.document_id is not None:
                meta.setdefault("document_id", r.document_id)
            chunks.append(
                RetrievedChunk(
                    id=r.chunk_id,
                    text=r.text,
                    score=r.score,
                    metadata=meta,
                )
            )
        return chunks
