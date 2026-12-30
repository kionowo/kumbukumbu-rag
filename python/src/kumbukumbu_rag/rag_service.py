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
import hashlib
import logging
import os
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Protocol, Sequence

from pydantic import BaseModel, Field, field_validator

if TYPE_CHECKING:  # pragma: no cover
    from .rag.types import RetrievedChunk

from . import Chunker, EmbeddingProvider, KumbukumbuError, VectorStore

logger = logging.getLogger(__name__)

# Synchronous vector-store SDKs (Pinecone / Weaviate v3 / Qdrant) do blocking
# network I/O. Calling them directly from ``async def`` methods stalls the whole
# event loop, so every such call is offloaded to a worker thread with BOUNDED
# concurrency — one slow vector request must not exhaust the thread pool or block
# unrelated coroutines. Env-tunable.
_VECTOR_OP_CONCURRENCY = int(os.environ.get("KK_RAG_VECTOR_OP_CONCURRENCY", "8"))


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

    async def search(self, query_vector: List[float], k: int) -> List[Any]:
        if not self._storage:
            return []

        def _cosine_sim(v1: List[float], v2: List[float]) -> float:
            dot = sum(a * b for a, b in zip(v1, v2, strict=False))
            norm1 = sum(a**2 for a in v1) ** 0.5
            norm2 = sum(b**2 for b in v2) ** 0.5
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return float(dot / (norm1 * norm2))

        results = []
        for id_, (vector, metadata) in self._storage.items():
            sim = _cosine_sim(query_vector, vector)
            results.append(
                type(
                    "SearchResult",
                    (),
                    {
                        "id": id_,
                        "score": sim,
                        "similarity": sim,
                        "payload": metadata,
                        "metadata": metadata,
                    },
                )()
            )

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
        if self.strategy == "sentence":
            sentences = [s.strip() for s in text.split(".") if s.strip()]
            chunks: List[Any] = []
            current = ""
            for sent in sentences:
                if len(current) + len(sent) > self.max_chunk_size:
                    if current:
                        chunks.append(_FallbackChunk(current.strip()))
                    current = sent
                else:
                    current += (" " if current else "") + sent
            if current:
                chunks.append(_FallbackChunk(current.strip()))
            return chunks
        else:
            chunks = []
            for i in range(0, len(text), self.max_chunk_size):
                chunk_text = text[i : i + self.max_chunk_size]
                chunks.append(_FallbackChunk(chunk_text))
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
        Minimum chunk size in characters.
    max_chunk_size:
        Maximum chunk size in characters.
    overlap:
        Overlap in characters between adjacent chunks (for fixed / hierarchical).
    similarity_threshold:
        Threshold used by semantic / hierarchical strategies (0.0–1.0).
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
    api_key: Optional[str] = None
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

    # Qdrant-specific (not yet wired to Rust; kept for future use)
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_collection: Optional[str] = None

    # Pinecone-specific
    pinecone_api_key: Optional[str] = None
    pinecone_environment: Optional[str] = None
    index_name: Optional[str] = None

    # Weaviate-specific
    weaviate_url: Optional[str] = None
    weaviate_api_key: Optional[str] = None
    class_name: Optional[str] = None

    # Multi-tenancy isolation (ASMIS pattern)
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
        When ``True``, apply a lightweight reranking step on the client side
        after retrieval. This is intentionally simple but provides a clear
        hook for more advanced rerankers.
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
    if not config.pinecone_api_key:
        raise ValueError(
            "Pinecone backend requires 'pinecone_api_key'. "
            "Set it via environment variable PINECONE_API_KEY or VectorStoreConfig.pinecone_api_key"
        )
    if not config.pinecone_environment:
        raise ValueError(
            "Pinecone backend requires 'pinecone_environment' (e.g., 'us-west4-gcp'). "
            "Set it via environment variable PINECONE_ENVIRONMENT or VectorStoreConfig.pinecone_environment"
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
# Pinecone backend
# ---------------------------------------------------------------------------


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
                "Pinecone backend requires 'pinecone' library. " "Install it with: pip install 'pinecone-client>=3.0.0'"
            ) from e

        # Initialize Pinecone v3 client
        pc = Pinecone(api_key=config.pinecone_api_key)
        self._index = pc.Index(self.index_name)
        self._sem = asyncio.Semaphore(_VECTOR_OP_CONCURRENCY)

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
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("metadatas length must match ids if provided")

        # Prepare vectors for Pinecone (as (id, vector, metadata) tuples)
        vectors_to_upsert = []
        for i, (vec_id, vec) in enumerate(zip(ids, vectors, strict=False)):
            metadata = metadatas[i] if metadatas else {}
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
        import logging as _logging

        _logging.getLogger(__name__).warning(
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
            await _run_blocking(
                self._sem,
                self._index.delete,
                filter=match_filter,
                namespace=self.config.namespace or "",
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to delete vectors for document {document_id!r} from Pinecone: {exc}") from exc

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
        combined: Dict[str, Any] = {}
        for src in (tenant_filter, metadata_filter):
            if src:
                for key, val in src.items():
                    combined[key] = {"$eq": val}
        if combined:
            query_kwargs["filter"] = combined
        try:
            response = await _run_blocking(self._sem, self._index.query, **query_kwargs)
        except Exception as exc:
            raise RuntimeError(f"Failed to search Pinecone index: {exc}") from exc

        # Convert Pinecone response to standardized format
        results = []
        for match in response.get("matches", []):
            result = type(
                "SearchResult",
                (),
                {
                    "id": int(match["id"]),
                    "score": float(match.get("score", 0.0)),
                    "payload": match.get("metadata", {}),
                },
            )()
            results.append(result)
        return results


# ---------------------------------------------------------------------------
# Weaviate backend
# ---------------------------------------------------------------------------


class WeaviateBackend:
    """Adapter for Weaviate vector store."""

    def __init__(self, config: VectorStoreConfig) -> None:
        """Initialize Weaviate backend.

        Parameters
        ----------
        config:
            VectorStoreConfig with Weaviate-specific settings.

        Raises
        ------
        ValueError:
            If required Weaviate configuration is missing.
        ImportError:
            If weaviate-client library is not installed.
        """
        _validate_weaviate_config(config)
        self.config = config
        self.class_name = config.class_name

        try:
            from weaviate import Client  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Weaviate backend requires 'weaviate-client' library. " "Install it with: pip install weaviate-client"
            ) from e

        # Initialize Weaviate client
        auth_client_secret = None
        if config.weaviate_api_key:
            from weaviate.auth import AuthApiKey  # type: ignore

            auth_client_secret = AuthApiKey(api_key=config.weaviate_api_key)

        from weaviate import Client  # type: ignore

        self._client = Client(
            url=config.weaviate_url,
            auth_client_secret=auth_client_secret,
        )

        # Verify connection
        try:
            if not self._client.is_ready():
                raise RuntimeError("Weaviate server is not ready")
        except Exception as exc:
            raise RuntimeError(f"Failed to connect to Weaviate: {exc}") from exc
        self._sem = asyncio.Semaphore(_VECTOR_OP_CONCURRENCY)

    async def upsert_embeddings(
        self,
        ids: Sequence[int],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        """Upsert embeddings to Weaviate.

        Parameters
        ----------
        ids:
            Vector IDs (used as Weaviate object UUIDs).
        vectors:
            Embedding vectors.
        metadatas:
            Optional metadata for each vector.
        """
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("metadatas length must match ids if provided")

        import uuid

        # Stage all objects (cheap, non-blocking) then commit them in ONE
        # batch on a worker thread — the old code did a blocking per-vector
        # create() network round-trip inside the event loop.
        staged = []
        for i, (vec_id, vec) in enumerate(zip(ids, vectors, strict=False)):
            metadata = metadatas[i] if metadatas else {}
            properties: Dict[str, Any] = {"id": str(vec_id)}
            for key, value in metadata.items():
                properties[key] = value if isinstance(value, (str, int, float, bool)) else str(value)
            obj_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"vector-{vec_id}"))
            staged.append((properties, list(vec), obj_uuid))

        def _batch_upsert() -> None:
            self._client.batch.configure(batch_size=100)
            with self._client.batch as batch:
                for props, vec, obj_uuid in staged:
                    batch.add_data_object(
                        data_object=props,
                        class_name=self.class_name,
                        uuid=obj_uuid,
                        vector=vec,
                    )

        try:
            await _run_blocking(self._sem, _batch_upsert)
        except Exception as exc:
            raise RuntimeError(f"Failed to batch-upsert vectors to Weaviate: {exc}") from exc

    def find_ids_by_document(self, document_id: str) -> List[int]:
        """Query Weaviate for vector IDs whose properties contain document_id."""
        try:
            response = (
                self._client.query.get(
                    self.class_name,
                    ["id"],
                )
                .with_where(
                    {
                        "path": ["document_id"],
                        "operator": "Equal",
                        "valueText": document_id,
                    }
                )
                .with_limit(10_000)
                .do()
            )
            objects = response.get("data", {}).get("Get", {}).get(self.class_name, [])
            return [int(obj["id"]) for obj in objects if obj.get("id")]
        except Exception:
            return []

    async def delete_by_document(
        self,
        document_id: str,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        exclude_version: Optional[str] = None,
    ) -> None:
        """Delete vectors for a document using a where-filter (batch).

        ``tenant_filter`` is ANDed into the where-clause so the delete is
        scoped to the caller's tenant/app and cannot remove another tenant's
        chunks sharing the same ``document_id``.

        ``exclude_version`` scopes the delete to versions OTHER than the given
        one (``document_version != exclude_version``) — versioned staging uses
        this server-side filter to remove the superseded version while keeping
        the just-upserted new version (same document_id, new document_version).
        """
        operands: list[Dict[str, Any]] = [
            {
                "path": ["document_id"],
                "operator": "Equal",
                "valueText": document_id,
            }
        ]
        if tenant_filter:
            for key, val in tenant_filter.items():
                operands.append({"path": [key], "operator": "Equal", "valueText": str(val)})
        if exclude_version is not None:
            operands.append(
                {
                    "path": ["document_version"],
                    "operator": "NotEqual",
                    "valueText": str(exclude_version),
                }
            )
        where = operands[0] if len(operands) == 1 else {"operator": "And", "operands": operands}
        try:
            await _run_blocking(
                self._sem,
                self._client.batch.delete_objects,
                class_name=self.class_name,
                where=where,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to delete vectors for document {document_id!r} from Weaviate: {exc}") from exc

    async def delete_by_ids(self, ids: Sequence[int]) -> None:
        """Delete vectors from Weaviate by their IDs."""
        import uuid

        def _delete_all() -> None:
            for vec_id in ids:
                try:
                    obj_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"vector-{vec_id}"))
                    self._client.data_object.delete(
                        uuid=obj_uuid,
                        class_name=self.class_name,
                    )
                except Exception:
                    # Object may not exist; ignore for idempotency.
                    pass

        await _run_blocking(self._sem, _delete_all)

    async def search(
        self,
        query_vector: Sequence[float],
        k: int,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """Search Weaviate with server-side tenant + exact metadata filters."""
        try:
            query = (
                self._client.query.get(
                    self.class_name,
                    ["id", "text"],
                )
                .with_additional(["distance"])
                .with_near_vector({"vector": list(query_vector)})
                .with_limit(k)
            )
            operands: List[Any] = []
            for src in (tenant_filter, metadata_filter):
                if src:
                    operands.extend(
                        {"path": [key], "operator": "Equal", "valueText": str(val)} for key, val in src.items()
                    )
            if operands:
                where = operands[0] if len(operands) == 1 else {"operator": "And", "operands": operands}
                query = query.with_where(where)
            response = await _run_blocking(self._sem, query.do)
        except Exception as exc:
            raise RuntimeError(f"Failed to search Weaviate: {exc}") from exc

        # Convert Weaviate response to standardized format
        results = []
        objects = response.get("data", {}).get("Get", {}).get(self.class_name, [])
        for obj in objects:
            additional = obj.get("_additional", {})
            score = 1.0 - float(additional.get("distance", 0.0))  # Convert distance to similarity
            obj_id = int(obj.get("id", 0))

            # Extract metadata from object properties (excluding system fields)
            metadata = {k: v for k, v in obj.items() if k not in ["id", "_additional"]}

            result = type(
                "SearchResult",
                (),
                {"id": obj_id, "score": score, "payload": metadata},
            )()
            results.append(result)
        return results


class _QdrantBackend:
    """Qdrant vector store backend using the qdrant-client library."""

    def __init__(self, config: VectorStoreConfig):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is required for the Qdrant backend. " "Install it with: pip install qdrant-client"
            ) from exc

        url = config.qdrant_url
        if not url:
            raise RuntimeError("qdrant_url is required for the Qdrant backend")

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
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dimension, distance=distance),
            )
        self._sem = asyncio.Semaphore(_VECTOR_OP_CONCURRENCY)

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
            # `wait=False`: queued, not flushed to disk before answering.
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
                wait=False,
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

        points = []
        for idx, (point_id, vec) in enumerate(zip(ids, vectors, strict=False)):
            payload = metadatas[idx] if metadatas is not None else None
            points.append(PointStruct(id=point_id, vector=list(vec), payload=payload))

        await _run_blocking(self._sem, self._client.upsert, collection_name=self._collection, points=points)

    async def search(
        self,
        query_vector: Sequence[float],
        k: int,
        *,
        tenant_filter: Optional[Dict[str, Any]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        query_kwargs: Dict[str, Any] = dict(
            collection_name=self._collection,
            query=list(query_vector),
            limit=k,
        )
        must: List[Any] = []
        for src in (tenant_filter, metadata_filter):
            if src:
                must.extend(FieldCondition(key=key, match=MatchValue(value=val)) for key, val in src.items())
        if must:
            query_kwargs["query_filter"] = Filter(must=must)
        _resp = await _run_blocking(self._sem, self._client.query_points, **query_kwargs)
        hits = _resp.points

        results = []
        for hit in hits:
            result = type(
                "SearchResult",
                (),
                {"id": hit.id, "score": hit.score, "payload": hit.payload},
            )()
            results.append(result)
        return results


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
    Currently only the ``in_memory`` backend is fully implemented and uses the
    Rust-backed :class:`kumbukumbu_rag.VectorStore`. Other backends are
    structured but will raise a clear :class:`RuntimeError` if selected.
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
                self._store = VectorStore(dimension=config.dimension, metric=config.metric)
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

        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("metadatas length must match ids if provided")

        if self._backend is VectorStoreBackend.IN_MEMORY:
            import json

            for idx, (i, vec) in enumerate(zip(ids, vectors, strict=False)):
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

        # Fallback: find candidate ids then delete (in-memory Rust store, etc.).
        ids = self.find_ids_by_document(document_id)
        if not ids:
            return

        if tenant_filter:
            # NEVER perform an unscoped delete when a tenant_filter is set:
            # find_ids_by_document matches on document_id alone, so deleting
            # those ids would also remove other tenants' chunks sharing the
            # same document_id. Restrict to ids that ALSO match every
            # tenant_filter key via the store's metadata index; fail closed if
            # the backend cannot filter deletion by tenant/app.
            finder = getattr(self._store, "find_ids_by_metadata", None)
            if not callable(finder):
                raise RuntimeError(
                    "Cannot tenant-scope delete_by_document on this backend: it "
                    "has neither delete_by_document(tenant_filter=...) nor "
                    "find_ids_by_metadata. Refusing an unscoped cross-tenant "
                    "delete."
                )
            allowed = set(ids)
            for key, val in tenant_filter.items():
                allowed &= set(finder(key, val))
            ids = [i for i in ids if i in allowed]
            if not ids:
                return

        await self.delete_by_ids(ids)

    def find_ids_by_document(self, document_id: str) -> List[int]:
        """Return vector IDs associated with a given document_id.

        Each backend queries its own metadata/payload index so that stale
        chunk discovery does **not** depend on process-local state and
        survives restarts.
        """
        if self._backend is VectorStoreBackend.IN_MEMORY:
            # Works for _FallbackVectorStore; Rust VectorStore may not
            # expose this method — fall back gracefully.
            if hasattr(self._store, "find_ids_by_metadata"):
                ids: List[int] = self._store.find_ids_by_metadata("document_id", document_id)
                return ids
            return []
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

        # ENUMERABLE fallback (in-memory / fallback store): discover the
        # document's ids from metadata and delete the non-kept ones. This MUST be
        # tenant-scoped — ``find_ids_by_document`` matches on document_id alone,
        # so without a tenant filter it would return (and delete) other tenants'
        # chunks sharing the id. Fail CLOSED when a tenant_filter is required but
        # the backend cannot express it, exactly like ``delete_by_document``.
        enumerated = self.find_ids_by_document(document_id)
        if not enumerated:
            return
        if tenant_filter:
            finder = getattr(self._store, "find_ids_by_metadata", None)
            if not callable(finder):
                raise RuntimeError(
                    "Cannot tenant-scope stale-version purge on this backend: it "
                    "has neither delete_by_document(exclude_version=...) nor "
                    "find_ids_by_metadata. Refusing an unscoped cross-tenant delete."
                )
            allowed = set(enumerated)
            for key, val in tenant_filter.items():
                allowed &= set(finder(key, val))
            enumerated = [i for i in enumerated if i in allowed]
        stale = [i for i in enumerated if i not in keep]
        if stale:
            await self.delete_by_ids(stale)

    # When the in-memory backend gets a tenant_filter, it cannot pre-filter
    # at the index level, so it over-fetches and lets ``QueryEngine`` apply
    # its strict fail-closed metadata check.  The multiplier balances recall
    # (enough hits survive after filtering to still return ``k``) against
    # latency on large stores; ``OVERFETCH_CAP`` keeps the upper bound
    # bounded so a malicious or buggy ``k`` cannot scan the entire store.
    _IN_MEMORY_OVERFETCH_FACTOR = 10
    _IN_MEMORY_OVERFETCH_CAP = 1000

    @staticmethod
    def _result_metadata(result: Any) -> Dict[str, Any]:
        payload = getattr(result, "payload", None)
        if payload is None:
            payload = getattr(result, "metadata", None)
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def _result_matches(cls, result: Any, exact: Optional[Dict[str, Any]]) -> bool:
        if not exact:
            return True
        md = cls._result_metadata(result)
        return all(md.get(key) == val for key, val in exact.items())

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

        * Persistent backends (Qdrant/Pinecone/Weaviate) push BOTH filters into
          a single server-side query, returning ``k`` already-filtered hits.
        * The in-memory backend has no server-side filter, so it uses a BOUNDED,
          ADAPTIVE over-fetch: it widens the fetch (doubling, capped at
          ``_IN_MEMORY_OVERFETCH_CAP``) until at least ``k`` results survive the
          combined filter or the store/cap is exhausted. The over-fetched hits
          are returned for :class:`QueryEngine`'s authoritative fail-closed
          post-filter.
        """

        if self._backend is VectorStoreBackend.IN_MEMORY:
            if not tenant_filter and not metadata_filter:
                hits: List[Any] = await self._store.search(list(query_vector), k)
                return hits
            fetch_k = min(max(k * self._IN_MEMORY_OVERFETCH_FACTOR, k), self._IN_MEMORY_OVERFETCH_CAP)
            while True:
                raw: List[Any] = await self._store.search(list(query_vector), fetch_k)
                survivors = [
                    r
                    for r in raw
                    if self._result_matches(r, tenant_filter) and self._result_matches(r, metadata_filter)
                ]
                # Enough survivors, or the store/cap is exhausted → stop widening.
                if len(survivors) >= k or fetch_k >= self._IN_MEMORY_OVERFETCH_CAP or len(raw) < fetch_k:
                    return raw
                fetch_k = min(fetch_k * 2, self._IN_MEMORY_OVERFETCH_CAP)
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

    raw = f"{tenant_id or ''}:{app_id or ''}:{doc_id}:{version or ''}:{chunk_index}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def _ingest_embed_batch_size() -> int:
    """Bounded embed/upsert batch size for ingestion (env-configurable)."""
    raw = os.environ.get("KUMBUKUMBU_RAG_INGEST_EMBED_BATCH")
    if raw is None:
        return 64
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 64


# Bounded retry for stale-version cleanup (env-configurable). Reduces the window
# where a transient backend hiccup leaves a superseded version visible.
try:
    _STALE_PURGE_ATTEMPTS = max(1, int(os.environ.get("KUMBUKUMBU_RAG_STALE_PURGE_ATTEMPTS", "2")))
except (TypeError, ValueError):
    _STALE_PURGE_ATTEMPTS = 2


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
        # Track chunk IDs per document for replacement semantics.
        self._doc_chunk_ids: Dict[str, List[int]] = {}
        # Track the active document version so a re-ingest can stage the
        # replacement under a NEW version and delete the previous one only
        # after the switch (versioned staging).
        self._doc_active_version: Dict[str, str] = {}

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
        3. Verify every batch upserted, then atomically switch the active
           version.
        4. Only THEN delete the previous version's stale vectors.

        An upsert failure therefore leaves the current version fully queryable —
        the destructive delete never runs until the replacement is in place.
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
        try:
            chunks = list(self._chunker.chunk(doc.text))
        except Exception as exc:
            raise RuntimeError(f"Chunking failed for document {doc.id!r}: {exc}") from exc

        if not chunks:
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

        # STAGE: embed + upsert the replacement under the new version, in bounded
        # batches. Nothing is deleted yet, so the current version stays live.
        batch_size = _ingest_embed_batch_size()
        staged_ids: List[int] = []
        for start in range(0, len(chunk_ids), batch_size):
            b_ids = chunk_ids[start : start + batch_size]
            b_texts = chunk_texts[start : start + batch_size]
            b_meta = chunk_metadatas[start : start + batch_size]

            b_embeddings = await self._embedding.embed(b_texts)
            if not b_embeddings:
                if staged_ids:
                    # Empty result mid-document leaves an inconsistent partial
                    # new version — roll it back and fail (current version stays).
                    await self._rollback_staged(staged_ids)
                    raise RuntimeError(f"Embedding returned no vectors mid-document {doc.id!r}")
                # First batch empty: nothing to ingest for this document. Treat
                # as a no-op — the current version (if any) is left intact.
                return
            if len(b_embeddings) != len(b_ids):
                await self._rollback_staged(staged_ids)
                raise RuntimeError(
                    f"Embedding count {len(b_embeddings)} does not match chunk id "
                    f"count {len(b_ids)} for document {doc.id!r}"
                )

            try:
                await self._vectorstore.upsert_embeddings(b_ids, b_embeddings, b_meta)
            except Exception:
                # Staging failed — remove any partial new-version vectors and
                # re-raise. The current version was never deleted, so it stays
                # fully queryable.
                await self._rollback_staged(staged_ids)
                raise
            staged_ids.extend(b_ids)

        # VERIFY: every chunk of the new version staged successfully.
        if len(staged_ids) != len(chunk_ids):
            await self._rollback_staged(staged_ids)
            raise RuntimeError(
                f"Staging incomplete for document {doc.id!r}: " f"{len(staged_ids)}/{len(chunk_ids)} chunks upserted"
            )

        # SWITCH: the new version is now the active one. This is the atomic
        # visibility switch (metadata + tracking); queries that ran before it saw
        # the old version, queries after see the new one.
        previous_ids = list(self._doc_chunk_ids.get(doc.id, []))
        self._doc_active_version[doc.id] = version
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
        purge = getattr(self._vectorstore, "purge_stale_versions", None)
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
            Optional exact metadata filters. Applied SERVER-SIDE (persistent
            backends) or via bounded adaptive over-fetch (in-memory) BEFORE the
            top-k cut, so a valid corpus row matching the filter is not dropped
            just because it ranked outside the unfiltered global neighbours. The
            client-side re-check below remains as a fail-closed safety net.
        """

        k = k or self._config.default_k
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
                import json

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

        # Honour ``k`` AFTER tenant/score/metadata filtering: backends
        # without server-side filters (in-memory) over-fetch upstream, so
        # the raw list may be larger than ``k``.  Truncate here so callers
        # always get ``k`` post-filter.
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
        # Enforce mandatory tenant context (ASMIS pattern)
        if not config.tenant_id or not config.app_id:
            raise ValueError("Tenant ID and App ID are required for isolation")

        self.config = config
        self.tenant_id: str = config.tenant_id
        self.app_id: str = config.app_id

        # Embedding backend
        if embedding_backend is None:
            if not config.embedding.api_key:
                raise RAGServiceError(
                    "EmbeddingConfig.api_key is required when no custom embedding_backend is provided."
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

        if emb_dims is not None and emb_dims != self.config.vectorstore.dimension:
            raise RAGServiceError(
                f"Embedding dims ({emb_dims}) do not match vector store dimension "
                f"({self.config.vectorstore.dimension})."
            )

        # Propagate tenant context to vectorstore config
        if self._vectorstore.config.tenant_id is None:
            self._vectorstore.config.tenant_id = self.tenant_id
        if self._vectorstore.config.app_id is None:
            self._vectorstore.config.app_id = self.app_id
        # Derive namespace from tenant if not explicitly set
        if self._vectorstore.config.namespace is None:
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
        import logging as _logging

        _logging.getLogger(__name__).debug(
            "RAGService.query tenant_id=%s app_id=%s k=%s",
            self.tenant_id,
            self.app_id,
            k,
        )
        try:
            return await self._engine.query(text, k=k, filters=filters)
        except KumbukumbuError as exc:  # pragma: no cover - defensive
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
