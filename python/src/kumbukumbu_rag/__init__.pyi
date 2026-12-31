from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# The high-level API is Python, typed where it is written.
from .rag.enterprise_cache import EnterpriseCache as EnterpriseCache
from .rag_service import ChunkingSettings as ChunkingSettings
from .rag_service import DocumentInput as DocumentInput
from .rag_service import DocumentProcessor as DocumentProcessor
from .rag_service import EmbeddingConfig as EmbeddingConfig
from .rag_service import QueryConfig as QueryConfig
from .rag_service import QueryEngine as QueryEngine
from .rag_service import QueryResult as QueryResult
from .rag_service import RAGService as RAGService
from .rag_service import RAGServiceConfig as RAGServiceConfig
from .rag_service import RAGServiceError as RAGServiceError
from .rag_service import VectorStoreAdapter as VectorStoreAdapter
from .rag_service import VectorStoreBackend as VectorStoreBackend
from .rag_service import VectorStoreConfig as VectorStoreConfig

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
    async def search(
        self, query: List[float], k: int, filter: Optional[Dict[str, Any]] = ...
    ) -> List[SearchResult]: ...
    def find_ids_by_metadata(self, key: str, value: Any) -> List[int]: ...
    def find_ids(self, filter: Dict[str, Any]) -> List[int]: ...
    def existing_ids(self, ids: List[int]) -> List[int]: ...
    async def count(self) -> int: ...
    async def clear(self) -> None: ...

class EmbeddingProvider:
    def __init__(self, base_url: str, model: str, api_key: str, dims: int) -> None: ...
    @staticmethod
    def local(model_dir: str, dims: int = ..., max_seq_length: int = ...) -> EmbeddingProvider: ...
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
