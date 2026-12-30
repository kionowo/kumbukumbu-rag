from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel

__version__: str
__rust_version__: Optional[str]

class KumbukumbuError(Exception): ...

class Chunk:
    text: str
    chunk_id: str
    chunk_index: int
    total_chunks: int
    sentence_span: Optional[Tuple[int, int]]
    metadata: Dict[str, str]

class Chunker:
    def __init__(
        self,
        strategy: str = ...,
        min_chunk_size: int = ...,
        max_chunk_size: int = ...,
        overlap: int = ...,
        similarity_threshold: float = ...,
    ) -> None: ...
    def chunk(self, text: str) -> List[Chunk]: ...

class SearchResult:
    id: int
    score: float
    payload: Any | None

class VectorStore:
    def __init__(self, dimension: int, metric: str = ...) -> None: ...
    @property
    def backend(self) -> str: ...
    async def upsert(self, id: int, vector: List[float], metadata: Any | None = ...) -> None: ...
    async def delete(self, id: int) -> None: ...
    async def search(self, query: List[float], k: int) -> List[SearchResult]: ...
    async def count(self) -> int: ...
    async def clear(self) -> None: ...

class EmbeddingProvider:
    def __init__(self, base_url: str, model: str, api_key: str, dims: int) -> None: ...
    @property
    def dims(self) -> int: ...
    @property
    def name(self) -> str: ...
    async def embed(self, texts: List[str]) -> List[List[float]]: ...

class CacheMetrics:
    l1_hits: int
    l2_hits: int
    misses: int
    total_gets: int
    hit_rate: float
    avg_get_latency_ns: float
    total_get_latency_ns: int
    total_set_latency_ns: int
    l1_size: int

class Cache:
    def __init__(
        self,
        l1_capacity: int,
        redis_url: str,
        redis_prefix: str,
        default_ttl_seconds: Optional[int] = ...,
    ) -> None: ...
    async def get(self, key: str) -> Optional[str]: ...
    async def set(self, key: str, value: str, ttl_seconds: Optional[int] = ...) -> None: ...
    async def invalidate(self, key: str) -> None: ...
    async def clear(self) -> None: ...
    def metrics(self) -> CacheMetrics: ...

# High-level Python API

class ChunkingSettings(BaseModel):
    strategy: str
    min_chunk_size: int
    max_chunk_size: int
    overlap: int
    similarity_threshold: float

class EmbeddingConfig(BaseModel):
    base_url: str
    model: str
    api_key: Optional[str]
    dims: int

class VectorStoreBackend(str):
    IN_MEMORY: str
    QDRANT: str
    PINECONE: str
    WEAVIATE: str

class VectorStoreConfig(BaseModel):
    backend: VectorStoreBackend
    dimension: int
    metric: str
    qdrant_url: Optional[str]
    qdrant_api_key: Optional[str]
    qdrant_collection: Optional[str]
    index_name: Optional[str]
    namespace: Optional[str]

class QueryConfig(BaseModel):
    default_k: int
    score_threshold: Optional[float]
    enable_rerank: bool

class RAGServiceConfig(BaseModel):
    chunking: ChunkingSettings
    embedding: EmbeddingConfig
    vectorstore: VectorStoreConfig
    query: QueryConfig

class DocumentInput(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any]

class QueryResult(BaseModel):
    document_id: Optional[str]
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any]

class VectorStoreAdapter:
    backend: VectorStoreBackend
    config: VectorStoreConfig

    async def upsert_embeddings(
        self,
        ids: List[int],
        vectors: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = ...,
    ) -> None: ...
    async def search(self, query_vector: List[float], k: int) -> List[Any]: ...

class DocumentProcessor:
    async def ingest(self, documents: List[DocumentInput]) -> None: ...

class QueryEngine:
    async def query(
        self,
        text: str,
        *,
        k: Optional[int] = ...,
        filters: Optional[Dict[str, Any]] = ...,
    ) -> List[QueryResult]: ...

class RAGServiceError(Exception): ...

class RAGService:
    def __init__(
        self,
        config: RAGServiceConfig,
        *,
        embedding_backend: Any | None = ...,
        vectorstore_adapter: VectorStoreAdapter | None = ...,
    ) -> None: ...
    async def ingest(self, documents: List[DocumentInput | Dict[str, Any]]) -> None: ...
    async def query(
        self,
        text: str,
        *,
        k: Optional[int] = ...,
        filters: Optional[Dict[str, Any]] = ...,
    ) -> List[QueryResult]: ...
