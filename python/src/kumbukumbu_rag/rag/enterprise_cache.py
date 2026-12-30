"""
Enterprise Caching System - Multi-level caching for sub-second RAG performance
"""

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import os
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

logger = logging.getLogger(__name__)


# Disk-cache capacity and cleanup bounds. Named defaults, overridable per
# instance via constructor kwargs and globally via environment variables.
DISK_CACHE_MAX_BYTES_DEFAULT = 256 * 1024 * 1024
DISK_CACHE_MAX_FILES_DEFAULT = 10_000
DISK_CACHE_CLEANUP_INTERVAL_S_DEFAULT = 300.0
# Orphaned ``*.tmp`` files (interrupted atomic writes) older than this are
# swept by the disk cleanup.
DISK_CACHE_TMP_MAX_AGE_S_DEFAULT = 600.0

_ENV_DISK_MAX_BYTES = "KUMBUKUMBU_RAG_CACHE_MAX_DISK_BYTES"
_ENV_DISK_MAX_FILES = "KUMBUKUMBU_RAG_CACHE_MAX_DISK_FILES"
_ENV_DISK_CLEANUP_INTERVAL_S = "KUMBUKUMBU_RAG_CACHE_DISK_CLEANUP_INTERVAL_S"
_ENV_DISK_TMP_MAX_AGE_S = "KUMBUKUMBU_RAG_CACHE_DISK_TMP_MAX_AGE_S"


def _positive_env(name: str, default, cast):
    """Read a positive number from the environment, falling back to ``default``
    on absence, parse failure, or a non-positive value."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = cast(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r — using default %s", name, raw, default)
        return default
    if value <= 0:
        logger.warning("Non-positive %s=%r — using default %s", name, raw, default)
        return default
    return value


def _serialize_cache_entry(entry: "CacheEntry") -> str:
    """Serialize a CacheEntry to a JSON string.

    No ``default=str`` coercion: cached payloads must already be JSON-native so
    the disk round-trip reproduces the SAME structure a memory-cache hit returns.
    A non-serializable payload raises here (caught by the best-effort disk-write
    wrapper, which logs and skips the disk copy) instead of being silently
    stringified into a divergent shape.
    """
    return json.dumps(
        {
            "data": entry.data,
            "timestamp": entry.timestamp,
            "access_count": entry.access_count,
            "last_access": entry.last_access,
            "ttl": entry.ttl,
            "get_ms": entry.get_ms,
            "set_ms": entry.set_ms,
            "disk_io_ms": entry.disk_io_ms,
        }
    )


def _deserialize_cache_entry(raw: str) -> "CacheEntry":
    """Deserialize a JSON string into a CacheEntry."""
    obj = json.loads(raw)
    return CacheEntry(
        data=obj["data"],
        timestamp=float(obj["timestamp"]),
        access_count=int(obj.get("access_count", 0)),
        last_access=float(obj.get("last_access", 0.0)),
        ttl=float(obj.get("ttl", 3600.0)),
        get_ms=float(obj.get("get_ms", 0.0)),
        set_ms=float(obj.get("set_ms", 0.0)),
        disk_io_ms=float(obj.get("disk_io_ms", 0.0)),
    )


# Try to import aiofiles for async I/O
try:
    import aiofiles

    HAS_AIOFILES = True
except ImportError:  # pragma: no cover - aiofiles is installed in dev environment
    HAS_AIOFILES = False
    logger.warning("aiofiles not available - disk cache operations will be synchronous")


@dataclass
class CacheEntry:
    """Cache entry with metadata and performance metrics"""

    data: Any
    timestamp: float
    access_count: int = 0
    last_access: float = 0.0
    ttl: float = 3600.0  # 1 hour default
    get_ms: float = 0.0  # Time to retrieve from cache (ms)
    set_ms: float = 0.0  # Time to store in cache (ms)
    disk_io_ms: float = 0.0  # Time for disk I/O (ms)

    def is_expired(self) -> bool:
        """Check if cache entry is expired"""
        return time.time() - self.timestamp > self.ttl

    def access(self):
        """Mark entry as accessed"""
        self.access_count += 1
        self.last_access = time.time()


class EnterpriseCache:
    """
    Multi-level enterprise caching system for RAG performance optimization.

    Features:
    - Query response caching (exact matches)
    - Semantic similarity caching (similar queries) with ANN optimization
    - Document embedding caching
    - LLM response caching
    - Automatic cache warming
    - Batch operations for efficient bulk processing
    - Async I/O for non-blocking disk operations
    - LRU eviction strategy with performance metrics
    """

    def __init__(
        self,
        cache_dir: str = "data/rag/enterprise_cache",
        max_memory_entries: int = 1000,
        enable_disk_cache: bool = True,
        enable_semantic_cache: bool = True,
        similarity_threshold: float = 0.85,
        max_semantic_cache_size: int = 500,
        tenant_id: str = "default_tenant",
        app_id: str = "default_app",
        max_disk_bytes: Optional[int] = None,
        max_disk_files: Optional[int] = None,
        disk_cleanup_interval_s: Optional[float] = None,
        disk_tmp_max_age_s: Optional[float] = None,
    ):
        # Enforce mandatory tenant context (ASMIS pattern)
        if not tenant_id or not app_id:
            raise ValueError("Tenant ID and App ID are required for isolation")
        self.tenant_id = tenant_id
        self.app_id = app_id

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.max_memory_entries = max_memory_entries
        self.max_semantic_cache_size = max_semantic_cache_size
        self.enable_disk_cache = enable_disk_cache
        self.enable_semantic_cache = enable_semantic_cache
        self.similarity_threshold = similarity_threshold

        # Disk-cache bounds: kwarg > env > named default.
        self.max_disk_bytes = (
            max_disk_bytes
            if max_disk_bytes is not None
            else _positive_env(_ENV_DISK_MAX_BYTES, DISK_CACHE_MAX_BYTES_DEFAULT, int)
        )
        self.max_disk_files = (
            max_disk_files
            if max_disk_files is not None
            else _positive_env(_ENV_DISK_MAX_FILES, DISK_CACHE_MAX_FILES_DEFAULT, int)
        )
        self.disk_cleanup_interval_s = (
            disk_cleanup_interval_s
            if disk_cleanup_interval_s is not None
            else _positive_env(_ENV_DISK_CLEANUP_INTERVAL_S, DISK_CACHE_CLEANUP_INTERVAL_S_DEFAULT, float)
        )
        self.disk_tmp_max_age_s = (
            disk_tmp_max_age_s
            if disk_tmp_max_age_s is not None
            else _positive_env(_ENV_DISK_TMP_MAX_AGE_S, DISK_CACHE_TMP_MAX_AGE_S_DEFAULT, float)
        )
        # filename -> absolute expiry epoch. Written at save time so the
        # periodic cleanup usually decides expiry from a stat() alone; orphan
        # files from a previous process are parsed once, then indexed. Pruned
        # on every unlink/cleanup, so it never outgrows the on-disk file set
        # (itself capped by max_disk_files).
        self._disk_expiry_index: Dict[str, float] = {}
        self._disk_cleanup_task: Optional[asyncio.Task] = None

        # Per-normalized-query single-flight futures for async embedding.
        # Entries exist only while a computation is in flight (popped in the
        # finally of _embed_query_cached_async) — bounded by caller concurrency.
        self._embed_inflight: Dict[str, asyncio.Future] = {}

        # Memory caches with LRU ordering
        self.query_cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.embedding_cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.llm_cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.semantic_cache: OrderedDict[str, CacheEntry] = OrderedDict()

        # Semantic ANN index (approximate nearest neighbor)
        self.semantic_index: Dict[str, List[float]] = {}  # query_key -> embedding
        # Reusable NORMALIZED-query embedding cache (query_key WITHOUT any
        # context signature). The embedding captures the QUESTION only, so it
        # is context-independent and shared by every path that needs a query
        # embedding: warm_cache pre-populates it, the semantic READ path
        # (_check_semantic_cache) and the semantic WRITE path
        # (cache_query_response) both consult it. This is what makes warming
        # pay off — a warmed query is embedded ONCE and reused at first real
        # query instead of being re-embedded under a composite key that
        # warming never wrote. LRU-bounded so it can't grow unbounded.
        self.query_embeddings: OrderedDict[str, List[float]] = OrderedDict()
        self.max_query_embeddings = max(2000, max_semantic_cache_size)
        # Canonical retrieval/generation context signature per semantic key, so
        # a semantic match is only reused when the CONTEXT (domain, quality
        # mode, limits, ...) is identical — the query embedding alone ignores
        # context and would otherwise leak answers across domains/configs.
        self.semantic_context: Dict[str, str] = {}  # query_key -> context sig

        # Cache statistics with timing metrics
        self.stats = {
            "hits": 0,
            "misses": 0,
            "semantic_hits": 0,
            "disk_hits": 0,
            "total_queries": 0,
            "avg_get_ms": 0.0,
            "avg_set_ms": 0.0,
            "avg_disk_io_ms": 0.0,
            "batch_operations": 0,
        }

        # Startup sweep: purge expired/orphaned disk entries and enforce the
        # byte/file caps before serving any request. The periodic background
        # task (start_disk_cleanup_task) keeps doing this while running.
        if self.enable_disk_cache:
            try:
                self._cleanup_disk_cache()
            except Exception as e:
                logger.warning("Initial disk-cache cleanup failed: %s", e)

        logger.info(
            f"Enterprise cache initialized: {cache_dir} (max_entries={max_memory_entries}, "
            f"semantic_cache_size={max_semantic_cache_size})"
        )

    def _generate_key(self, data: Any) -> str:
        """Generate cache key from data"""
        if isinstance(data, str):
            content = data
        elif isinstance(data, dict):
            content = json.dumps(data, sort_keys=True)
        else:
            content = str(data)

        return hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()

    def _tenant_key(self, raw_key: str) -> str:
        """Prefix a raw cache key with tenant and app identity to prevent cross-tenant leaks."""
        return f"{self.tenant_id}:{self.app_id}:{raw_key}"

    def _normalize_query(self, query: str) -> str:
        """Normalize query for better cache hits, scoped by tenant."""
        normalized = query.lower().strip().replace("?", "").replace("!", "")
        return f"{self.tenant_id}:{self.app_id}:{normalized}"

    def _cleanup_memory_cache(self, cache_dict: OrderedDict[str, CacheEntry], max_size: Optional[int] = None):
        """Remove expired entries and enforce size limits with LRU eviction"""
        if max_size is None:
            max_size = self.max_memory_entries

        # Remove expired entries
        expired_keys = [k for k, v in cache_dict.items() if v.is_expired()]
        for key in expired_keys:
            del cache_dict[key]

        # Enforce size limit (LRU eviction - remove oldest accessed items)
        while len(cache_dict) > max_size:
            # Remove the first (oldest) item from OrderedDict
            oldest_key = next(iter(cache_dict))
            del cache_dict[oldest_key]

    async def _cleanup_memory_cache_async(
        self, cache_dict: OrderedDict[str, CacheEntry], max_size: Optional[int] = None
    ):
        """Async version of cleanup - runs in background"""
        await asyncio.to_thread(self._cleanup_memory_cache, cache_dict, max_size)

    def _disk_path(self, key: str, cache_type: str) -> Path:
        """The file of an entry. The key is hashed: it holds the tenant and the
        application, whose characters a file name may not carry (Windows refuses
        the ``:`` between them)."""
        return self.cache_dir / f"{cache_type}_{hashlib.sha256(key.encode()).hexdigest()}.json"

    def _disk_tmp_path(self, cache_file: Path) -> Path:
        """Unique same-directory temp path for an atomic write. The ``.tmp``
        suffix keeps partial writes invisible to every ``*.json`` reader."""
        return cache_file.with_name(f"{cache_file.name}.{uuid.uuid4().hex}.tmp")

    def _record_disk_entry(self, cache_file: Path, entry: CacheEntry) -> None:
        self._disk_expiry_index[cache_file.name] = entry.timestamp + entry.ttl

    def _unlink_disk_entry(self, cache_file: Path) -> None:
        """Remove a disk cache file and its expiry-index entry (best-effort)."""
        try:
            cache_file.unlink(missing_ok=True)
        except OSError:
            pass
        self._disk_expiry_index.pop(cache_file.name, None)

    def _save_to_disk(self, key: str, entry: CacheEntry, cache_type: str):
        """Save cache entry to disk (synchronous, atomic tmp+rename)"""
        if not self.enable_disk_cache:
            return

        try:
            start_time = time.perf_counter()
            cache_file = self._disk_path(key, cache_type)
            tmp_file = self._disk_tmp_path(cache_file)
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    f.write(_serialize_cache_entry(entry))
                os.replace(tmp_file, cache_file)
            except BaseException:
                self._unlink_disk_entry(tmp_file)
                raise
            self._record_disk_entry(cache_file, entry)
            disk_io_ms = (time.perf_counter() - start_time) * 1000
            entry.disk_io_ms = disk_io_ms
        except Exception as e:
            logger.warning(f"Failed to save cache to disk: {e}")

    async def _save_to_disk_async(self, key: str, entry: CacheEntry, cache_type: str):
        """Save cache entry to disk (asynchronous with aiofiles, atomic tmp+rename)"""
        if not self.enable_disk_cache:
            return

        try:
            start_time = time.perf_counter()
            cache_file = self._disk_path(key, cache_type)

            if HAS_AIOFILES:
                # Use aiofiles for async I/O; publish atomically via os.replace
                # (metadata-only, cheap enough to stay on the loop).
                data = _serialize_cache_entry(entry)
                tmp_file = self._disk_tmp_path(cache_file)
                try:
                    async with aiofiles.open(tmp_file, "w", encoding="utf-8") as f:
                        await f.write(data)
                    os.replace(tmp_file, cache_file)
                except BaseException:
                    self._unlink_disk_entry(tmp_file)
                    raise
                self._record_disk_entry(cache_file, entry)
            else:
                # Fallback to thread-based async
                await asyncio.to_thread(self._save_to_disk, key, entry, cache_type)
                return

            disk_io_ms = (time.perf_counter() - start_time) * 1000
            entry.disk_io_ms = disk_io_ms
        except Exception as e:
            logger.warning(f"Failed to save cache to disk async: {e}")

    def _load_from_disk(self, key: str, cache_type: str) -> Optional[CacheEntry]:
        """Load cache entry from disk (synchronous)"""
        if not self.enable_disk_cache:
            return None

        try:
            start_time = time.perf_counter()
            cache_file = self._disk_path(key, cache_type)
            if cache_file.exists():
                with open(cache_file, "r", encoding="utf-8") as f:
                    entry = _deserialize_cache_entry(f.read())
                    if not entry.is_expired():
                        disk_io_ms = (time.perf_counter() - start_time) * 1000
                        entry.disk_io_ms = disk_io_ms
                        self.stats["disk_hits"] += 1
                        return entry
                    else:
                        # Remove expired disk cache
                        self._unlink_disk_entry(cache_file)
        except Exception as e:
            logger.warning(f"Failed to load cache from disk: {e}")

        return None

    async def _load_from_disk_async(self, key: str, cache_type: str) -> Optional[CacheEntry]:
        """Load cache entry from disk (asynchronous with aiofiles)"""
        if not self.enable_disk_cache:
            return None

        try:
            start_time = time.perf_counter()
            cache_file = self._disk_path(key, cache_type)

            if not cache_file.exists():
                return None

            if HAS_AIOFILES:
                # Use aiofiles for async I/O
                async with aiofiles.open(cache_file, "r", encoding="utf-8") as f:
                    data = await f.read()
                entry = _deserialize_cache_entry(data)
            else:
                # Fallback to thread-based async
                return await asyncio.to_thread(self._load_from_disk, key, cache_type)

            if entry and not entry.is_expired():
                disk_io_ms = (time.perf_counter() - start_time) * 1000
                entry.disk_io_ms = disk_io_ms
                self.stats["disk_hits"] += 1
                return entry
            elif entry:
                # Remove expired disk cache
                self._unlink_disk_entry(cache_file)
        except Exception as e:
            logger.warning(f"Failed to load cache from disk async: {e}")

        return None

    def _embed_query_cached(self, normalized_query: str) -> List[float]:
        """Return the embedding of a NORMALIZED query, computing it at most
        once per query across warm/read/write.

        The single embedding call-site for query text. On a hit it refreshes
        LRU order and returns the stored vector — no model call. On a miss it
        embeds once, stores under the normalized-query key, and LRU-evicts.
        Raises if the embeddings model is unavailable; every caller already
        wraps this in try/except and degrades (keyword fallback / skip index).
        """
        cached = self.query_embeddings.get(normalized_query)
        if cached is not None:
            self.query_embeddings.move_to_end(normalized_query)
            return cached
        from .embeddings import get_embeddings_model

        emb = get_embeddings_model().embed_query(normalized_query)
        self._store_query_embedding(normalized_query, emb)
        return cast(List[float], emb)

    def _store_query_embedding(self, normalized_query: str, emb: List[float]) -> None:
        """Insert into the LRU-bounded normalized-query embedding cache."""
        self.query_embeddings[normalized_query] = emb
        self.query_embeddings.move_to_end(normalized_query)
        while len(self.query_embeddings) > self.max_query_embeddings:
            self.query_embeddings.popitem(last=False)

    async def _embed_query_uncached_async(self, normalized_query: str) -> List[float]:
        """Compute one query embedding without blocking the event loop.

        Prefers a native async backend when the embedder exposes an
        ``aembed_query`` coroutine (detected by introspection); otherwise the
        synchronous ``embed_query`` runs in a worker thread. Model acquisition
        itself is also offloaded — first-call model loading can block for
        seconds.
        """
        from .embeddings import get_embeddings_model

        model = await asyncio.to_thread(get_embeddings_model)
        aembed = getattr(model, "aembed_query", None)
        if aembed is not None and inspect.iscoroutinefunction(aembed):
            return cast(List[float], await aembed(normalized_query))
        return cast(List[float], await asyncio.to_thread(model.embed_query, normalized_query))

    async def _embed_query_cached_async(self, normalized_query: str) -> List[float]:
        """Async counterpart of :meth:`_embed_query_cached` with per-query
        single-flight: concurrent misses on the SAME normalized query await one
        shared computation instead of each invoking the embedding model.

        The in-flight future map holds an entry only for the duration of its
        computation (popped in the ``finally``), so it is bounded by caller
        concurrency and cannot leak.
        """
        cached = self.query_embeddings.get(normalized_query)
        if cached is not None:
            self.query_embeddings.move_to_end(normalized_query)
            return cached

        inflight = self._embed_inflight.get(normalized_query)
        if inflight is not None:
            # shield: a cancelled WAITER must not cancel the shared future the
            # leader still intends to resolve for everyone else.
            return cast(List[float], await asyncio.shield(inflight))

        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._embed_inflight[normalized_query] = fut
        try:
            emb = await self._embed_query_uncached_async(normalized_query)
        except BaseException as e:
            if isinstance(e, asyncio.CancelledError):
                fut.cancel()
            elif not fut.done():
                fut.set_exception(e)
                fut.exception()  # mark retrieved when nobody is waiting
            raise
        else:
            self._store_query_embedding(normalized_query, emb)
            if not fut.done():
                fut.set_result(emb)
            return emb
        finally:
            self._embed_inflight.pop(normalized_query, None)

    def _composite_query_key(self, query: str, context: Optional[Dict[str, Any]]) -> str:
        """Hash query + every retrieval/generation-affecting parameter.

        ``context`` should include any input that changes the produced
        answer (domain, use_multilingual, max_docs, max_tokens,
        quality_mode, retrieval mode, etc.).  Two requests that differ
        on any of these MUST yield different cache keys, otherwise we
        serve answers computed under different settings.
        """
        normalized_query = self._normalize_query(query)
        sig = self._context_signature(context)
        if not sig:
            return self._generate_key(normalized_query)
        return self._generate_key(f"{normalized_query}|{sig}")

    @staticmethod
    def _context_signature(context: Optional[Dict[str, Any]]) -> str:
        """Canonical, order-stable signature of the retrieval/generation
        context. Empty string when no context is supplied. Two requests with
        the same signature are interchangeable; different signatures must never
        share a cached answer — including via semantic similarity."""
        if not context:
            return ""
        return json.dumps(context, sort_keys=True, separators=(",", ":"), default=str)

    async def cache_query_response(
        self,
        query: str,
        response: Dict[str, Any],
        ttl: float = 3600.0,
        *,
        context: Optional[Dict[str, Any]] = None,
    ):
        """Cache a complete query response.

        ``context`` (when provided) is folded into the cache key so two
        requests with different retrieval / generation settings do not
        share the same cached answer.  See :meth:`_composite_query_key`.

        Async because the disk write is offloaded via
        :meth:`_save_to_disk_async` — this runs on the query hot path and
        must never block the event loop.
        """
        if context is not None:
            key = self._composite_query_key(query, context)
        else:
            normalized_query = self._normalize_query(query)
            key = self._generate_key(normalized_query)

        start_time = time.perf_counter()
        # Store a COPY so a later mutation of the caller's response object (or of
        # a value returned from a cache hit) can't reach into the cached entry.
        cached_payload = copy.deepcopy(response)
        entry = CacheEntry(data=cached_payload, timestamp=time.time(), ttl=ttl)
        entry.set_ms = (time.perf_counter() - start_time) * 1000

        self.query_cache[key] = entry
        await self._save_to_disk_async(key, entry, "query")
        self._cleanup_memory_cache(self.query_cache)

        # Populate the SEMANTIC cache with the REAL response (only valid,
        # complete responses) so semantic lookups serve genuine answers — not
        # warm placeholders. The semantic key is CONTEXT-COMPOSITE so two
        # different contexts for the same question get distinct entries, and we
        # also record the context signature so the read path can reject a
        # near-embedding match whose context differs. Best-effort embedding.
        if self.enable_semantic_cache and self._is_valid_response(response):
            normalized = self._normalize_query(query)
            sem_key = self._composite_query_key(query, context)
            self.semantic_cache[sem_key] = CacheEntry(
                data=copy.deepcopy(response),
                timestamp=time.time(),
                ttl=ttl,
            )
            self.semantic_context[sem_key] = self._context_signature(context)
            if sem_key not in self.semantic_index:
                try:
                    # Reuse the normalized-query embedding (warmed or computed
                    # by a prior read) instead of re-embedding under the
                    # composite key. Await the async path — a cold embed here
                    # must not block the event loop.
                    self.semantic_index[sem_key] = await self._embed_query_cached_async(normalized)
                except Exception as e:
                    logger.debug(f"Failed to index semantic embedding: {e}")
            self._cleanup_memory_cache(self.semantic_cache, self.max_semantic_cache_size)
            self._prune_semantic_sidecars()

        logger.debug(f"Cached query response: {query[:50]}...")

    async def cache_batch(
        self, items: List[tuple[str, Dict[str, Any]]], cache_type: str = "query", ttl: float = 3600.0
    ) -> int:
        """
        Cache multiple items in batch for efficiency.

        Args:
            items: List of (key, data) tuples
            cache_type: Type of cache ("query", "embedding", "llm")
            ttl: Time to live for entries

        Returns:
            Number of items cached
        """
        self.stats["batch_operations"] += 1
        cached_count = 0

        for key, data in items:
            try:
                start_time = time.perf_counter()
                entry = CacheEntry(data=data, timestamp=time.time(), ttl=ttl)
                entry.set_ms = (time.perf_counter() - start_time) * 1000

                # Select appropriate cache
                if cache_type == "query":
                    self.query_cache[key] = entry
                elif cache_type == "embedding":
                    self.embedding_cache[key] = entry
                elif cache_type == "llm":
                    self.llm_cache[key] = entry

                # Async disk save
                await self._save_to_disk_async(key, entry, cache_type)
                cached_count += 1
            except Exception as e:
                logger.warning(f"Failed to cache batch item: {e}")

        # Cleanup after batch
        if cache_type == "query":
            await self._cleanup_memory_cache_async(self.query_cache)
        elif cache_type == "embedding":
            await self._cleanup_memory_cache_async(self.embedding_cache)
        elif cache_type == "llm":
            await self._cleanup_memory_cache_async(self.llm_cache)

        logger.info(f"Cached {cached_count}/{len(items)} batch items")
        return cached_count

    def _query_lookup_keys(self, query: str, context: Optional[Dict[str, Any]]) -> tuple[str, str]:
        """Return ``(cache_key, normalized_query)`` for a query lookup."""
        if context is not None:
            return self._composite_query_key(query, context), self._normalize_query(query)
        normalized_query = self._normalize_query(query)
        return self._generate_key(normalized_query), normalized_query

    def _query_memory_hit(self, key: str, query: str, start_time: float) -> Optional[Dict[str, Any]]:
        """Return a deepcopy of a live memory-cache entry, or None (evicting if expired)."""
        if key in self.query_cache:
            entry = self.query_cache[key]
            if not entry.is_expired():
                entry.access()
                entry.get_ms = (time.perf_counter() - start_time) * 1000
                self.stats["hits"] += 1
                self._update_timing_stats(entry)
                logger.debug(f"Cache HIT (memory): {query[:50]}...")
                # Defensive copy: the caller (RAGPipeline.query) mutates the
                # response (adds response_time / cache_hit / …); returning the
                # shared entry.data would corrupt every future hit.
                return cast(Dict[str, Any], copy.deepcopy(entry.data))
            del self.query_cache[key]
        return None

    def _promote_disk_entry(self, key: str, entry: "CacheEntry", query: str, start_time: float) -> Dict[str, Any]:
        entry.access()
        entry.get_ms = (time.perf_counter() - start_time) * 1000
        self.query_cache[key] = entry  # Promote to memory
        self.stats["hits"] += 1
        self._update_timing_stats(entry)
        logger.debug(f"Cache HIT (disk): {query[:50]}...")
        return cast(Dict[str, Any], copy.deepcopy(entry.data))

    def _semantic_result_or_miss(
        self, semantic_result: Optional[Dict[str, Any]], query: str
    ) -> Optional[Dict[str, Any]]:
        """Shared hit/miss accounting for the sync and async semantic paths."""
        if semantic_result:
            self.stats["semantic_hits"] += 1
            logger.debug(f"Cache HIT (semantic): {query[:50]}...")
            return semantic_result
        self.stats["misses"] += 1
        logger.debug(f"Cache MISS: {query[:50]}...")
        return None

    async def _query_semantic_or_miss(
        self, normalized_query: str, query: str, context: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        semantic_result = None
        if self.enable_semantic_cache:
            semantic_result = await self._check_semantic_cache(normalized_query, context)
        return self._semantic_result_or_miss(semantic_result, query)

    def _query_semantic_or_miss_sync(
        self, normalized_query: str, query: str, context: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Sync variant for :meth:`get_cached_response` (non-event-loop callers)."""
        semantic_result = None
        if self.enable_semantic_cache:
            semantic_result = self._check_semantic_cache_sync(normalized_query, context)
        return self._semantic_result_or_miss(semantic_result, query)

    def get_cached_response(
        self,
        query: str,
        *,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get cached response for query (SYNCHRONOUS).

        Retained for non-event-loop callers. Coroutine callers on the RAG hot
        path MUST use :meth:`get_cached_response_async` — this one does a
        blocking disk read on a cache miss.

        ``context`` MUST match the value passed at write time
        (:meth:`cache_query_response`); otherwise the lookup misses because the
        composite key differs.
        """
        self.stats["total_queries"] += 1
        key, normalized_query = self._query_lookup_keys(query, context)
        start_time = time.perf_counter()

        hit = self._query_memory_hit(key, query, start_time)
        if hit is not None:
            return hit

        entry = self._load_from_disk(key, "query")
        if entry:
            return self._promote_disk_entry(key, entry, query, start_time)

        return self._query_semantic_or_miss_sync(normalized_query, query, context)

    async def get_cached_response_async(
        self,
        query: str,
        *,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Async cache lookup for ``RAGPipeline.query`` — never blocks the loop.

        Identical semantics to :meth:`get_cached_response`, but the disk-cache
        read on a miss is awaited via :meth:`_load_from_disk_async` (aiofiles /
        threadpool) instead of a synchronous ``open()`` on the event loop.
        """
        self.stats["total_queries"] += 1
        key, normalized_query = self._query_lookup_keys(query, context)
        start_time = time.perf_counter()

        hit = self._query_memory_hit(key, query, start_time)
        if hit is not None:
            return hit

        entry = await self._load_from_disk_async(key, "query")
        if entry:
            return self._promote_disk_entry(key, entry, query, start_time)

        return await self._query_semantic_or_miss(normalized_query, query, context)

    async def get_cached_batch(self, keys: List[str], cache_type: str = "query") -> Dict[str, Optional[Any]]:
        """
        Retrieve multiple cached items in batch.

        Args:
            keys: List of cache keys to retrieve
            cache_type: Type of cache ("query", "embedding", "llm")

        Returns:
            Dictionary mapping keys to cached data (None if not found)
        """
        results: Dict[str, Any] = {}

        # Select appropriate cache
        if cache_type == "query":
            cache_dict = self.query_cache
        elif cache_type == "embedding":
            cache_dict = self.embedding_cache
        elif cache_type == "llm":
            cache_dict = self.llm_cache
        else:
            return results

        # Retrieve from memory cache
        for key in keys:
            if key in cache_dict:
                entry = cache_dict[key]
                if not entry.is_expired():
                    entry.access()
                    results[key] = entry.data
                    self.stats["hits"] += 1
                else:
                    del cache_dict[key]
                    results[key] = None
            else:
                # Try disk cache asynchronously
                stored = await self._load_from_disk_async(key, cache_type)
                if stored:
                    stored.access()
                    cache_dict[key] = stored  # Promote to memory
                    results[key] = stored.data
                    self.stats["hits"] += 1
                else:
                    results[key] = None
                    self.stats["misses"] += 1

        return results

    def _update_timing_stats(self, entry: CacheEntry):
        """Update average timing statistics"""
        total = self.stats["hits"] + self.stats["misses"]
        if total > 0:
            self.stats["avg_get_ms"] = (self.stats["avg_get_ms"] * (total - 1) + entry.get_ms) / total
            self.stats["avg_set_ms"] = (self.stats["avg_set_ms"] * (total - 1) + entry.set_ms) / total
            self.stats["avg_disk_io_ms"] = (self.stats["avg_disk_io_ms"] * (total - 1) + entry.disk_io_ms) / total

    async def _check_semantic_cache(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Async semantic lookup for the event-loop hot path.

        The query embedding is obtained via :meth:`_embed_query_cached_async`
        (native async backend or worker thread, single-flight per query) so a
        cold embed never blocks the loop; the in-memory similarity scan itself
        is cheap and runs inline. See :meth:`_semantic_scan` for matching
        semantics.
        """
        q_emb: Optional[List[float]] = None
        try:
            q_emb = await self._embed_query_cached_async(query)
        except Exception as e:
            logger.debug(f"Semantic cache embedding failed: {e}")
        return self._semantic_scan(query, self._context_signature(context), q_emb)

    def _check_semantic_cache_sync(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Sync semantic lookup, retained for non-event-loop callers only —
        the embedding call may block."""
        q_emb: Optional[List[float]] = None
        try:
            q_emb = self._embed_query_cached(query)
        except Exception as e:
            logger.debug(f"Semantic cache embedding failed: {e}")
        return self._semantic_scan(query, self._context_signature(context), q_emb)

    def _semantic_scan(
        self,
        query: str,
        want_sig: str,
        q_emb: Optional[List[float]],
    ) -> Optional[Dict[str, Any]]:
        """Scan cached entries for a semantically similar query (ANN first,
        keyword Jaccard fallback).

        Candidates are restricted to entries whose stored retrieval/generation
        context signature is IDENTICAL to this query's before comparing query
        embeddings — the embedding captures the question, not the context, so
        without this a same-question hit could serve an answer computed under a
        different domain, quality mode, or limit.

        ``q_emb`` is the pre-computed embedding of the (normalized) query, or
        ``None`` when embedding failed/was unavailable — then only the keyword
        fallback runs.
        """
        # Try embedding-based similarity for better accuracy
        try:
            if q_emb is None:
                raise ValueError("no query embedding available")
            import numpy as np

            q_emb_array = np.array(q_emb)

            best: Tuple[Optional[CacheEntry], float] = (None, 0.0)

            # Collect expired keys during iteration and delete them after
            # the loop — mutating ``semantic_index`` mid-iteration raises
            # ``RuntimeError: dictionary changed size during iteration``.
            expired_keys: List[str] = []

            # Use ANN index for faster similarity search
            for cached_key, cached_emb in self.semantic_index.items():
                if cached_key not in self.semantic_cache:
                    continue
                # Context gate: skip entries from a different retrieval/
                # generation context BEFORE the embedding comparison.
                if self.semantic_context.get(cached_key, "") != want_sig:
                    continue

                entry = self.semantic_cache[cached_key]
                if entry.is_expired():
                    expired_keys.append(cached_key)
                    continue

                # Cosine similarity with cached embedding
                c_emb_array = np.array(cached_emb)
                denom = (np.linalg.norm(q_emb_array) * np.linalg.norm(c_emb_array)) or 1.0
                sim = float(np.dot(q_emb_array, c_emb_array) / denom)

                if sim > best[1]:
                    best = (entry, sim)

            # Evict expired entries from ALL sidecars, not just the ANN index —
            # a leftover semantic_index/semantic_context key turns every lookup
            # into an unbounded scan over dead entries.
            for k in expired_keys:
                self.semantic_index.pop(k, None)
                self.semantic_context.pop(k, None)
                self.semantic_cache.pop(k, None)

            if best[0] and best[1] >= self.similarity_threshold and self._is_valid_response(best[0].data):
                best[0].access()
                return cast(Dict[str, Any], copy.deepcopy(best[0].data))  # defensive copy (see get_cached_response)
        except Exception as e:
            logger.debug(f"Semantic cache ANN lookup failed: {e}")

        # Fallback: keyword Jaccard similarity — same context gate applies.
        query_words = set(query.split())
        for cached_key, entry in self.semantic_cache.items():
            if entry.is_expired():
                continue
            if self.semantic_context.get(cached_key, "") != want_sig:
                continue
            cached_words = set(cached_key.split())
            similarity = len(query_words & cached_words) / max(1, len(query_words | cached_words))
            if similarity >= self.similarity_threshold and self._is_valid_response(entry.data):
                entry.access()
                return cast(Dict[str, Any], copy.deepcopy(entry.data))  # defensive copy
        return None

    def _prune_semantic_sidecars(self) -> None:
        """Drop ``semantic_index`` AND ``semantic_context`` entries whose
        ``semantic_cache`` entry was evicted/expired, so both sidecars stay
        bounded to LIVE semantic-cache entries.

        Warm-only embeddings live in the already-bounded ``query_embeddings``
        cache (not ``semantic_index``) since the warm-cache contract moved, so
        pruning ``semantic_index`` to live keys no longer drops any warm data —
        it just stops the index from accumulating dead keys forever (which
        turned every semantic read into an unbounded scan)."""
        live = set(self.semantic_cache.keys())
        for k in [k for k in self.semantic_context if k not in live]:
            self.semantic_context.pop(k, None)
        for k in [k for k in self.semantic_index if k not in live]:
            self.semantic_index.pop(k, None)

    async def cache_embedding(self, text: str, embedding: List[float], ttl: float = 86400.0):
        """Cache text embedding (24h TTL).

        Async: the disk write is offloaded via
        :meth:`_save_to_disk_async` to avoid blocking the event loop.
        """
        key = self._tenant_key(self._generate_key(text))
        entry = CacheEntry(data=embedding, timestamp=time.time(), ttl=ttl)

        self.embedding_cache[key] = entry
        await self._save_to_disk_async(key, entry, "embedding")
        self._cleanup_memory_cache(self.embedding_cache)

    def get_cached_embedding(self, text: str) -> Optional[List[float]]:
        """Get cached embedding for text"""
        key = self._tenant_key(self._generate_key(text))

        if key in self.embedding_cache:
            entry = self.embedding_cache[key]
            if not entry.is_expired():
                entry.access()
                return cast(List[float], entry.data)
            else:
                del self.embedding_cache[key]

        # Check disk cache
        stored = self._load_from_disk(key, "embedding")
        if stored:
            stored.access()
            self.embedding_cache[key] = stored
            return cast(List[float], stored.data)

        return None

    async def get_cached_embedding_async(self, text: str) -> Optional[List[float]]:
        """Async embedding cache lookup — awaits the disk read on a miss."""
        key = self._tenant_key(self._generate_key(text))

        if key in self.embedding_cache:
            entry = self.embedding_cache[key]
            if not entry.is_expired():
                entry.access()
                return cast(List[float], entry.data)
            del self.embedding_cache[key]

        stored = await self._load_from_disk_async(key, "embedding")
        if stored:
            stored.access()
            self.embedding_cache[key] = stored
            return cast(List[float], stored.data)

        return None

    # Convenience: query-specific embedding cache helpers
    async def cache_query_embedding(self, query: str, embedding: List[float], ttl: float = 86400.0):
        norm = self._normalize_query(query)
        return await self.cache_embedding(norm, embedding, ttl)

    def get_cached_query_embedding(self, query: str) -> Optional[List[float]]:
        norm = self._normalize_query(query)
        return self.get_cached_embedding(norm)

    async def get_cached_query_embedding_async(self, query: str) -> Optional[List[float]]:
        norm = self._normalize_query(query)
        return await self.get_cached_embedding_async(norm)

    async def cache_llm_response(
        self,
        prompt: str,
        response: str,
        model_params: Dict[str, Any],
        ttl: float = 3600.0,
    ):
        """Cache LLM response with parameters.

        Async: the disk write is offloaded via
        :meth:`_save_to_disk_async` to avoid blocking the event loop.
        """
        cache_key = {"prompt": prompt, "params": model_params}
        key = self._tenant_key(self._generate_key(cache_key))

        entry = CacheEntry(data=response, timestamp=time.time(), ttl=ttl)

        self.llm_cache[key] = entry
        await self._save_to_disk_async(key, entry, "llm")
        self._cleanup_memory_cache(self.llm_cache)

    def get_cached_llm_response(self, prompt: str, model_params: Dict[str, Any]) -> Optional[str]:
        """Get cached LLM response"""
        cache_key = {"prompt": prompt, "params": model_params}
        key = self._tenant_key(self._generate_key(cache_key))

        if key in self.llm_cache:
            entry = self.llm_cache[key]
            if not entry.is_expired():
                entry.access()
                return cast(str, entry.data)
            else:
                del self.llm_cache[key]

        # Check disk cache
        stored = self._load_from_disk(key, "llm")
        if stored:
            stored.access()
            self.llm_cache[key] = stored
            return cast(str, stored.data)

        return None

    async def get_cached_llm_response_async(self, prompt: str, model_params: Dict[str, Any]) -> Optional[str]:
        """Async LLM cache lookup — awaits the disk read on a miss."""
        cache_key = {"prompt": prompt, "params": model_params}
        key = self._tenant_key(self._generate_key(cache_key))

        if key in self.llm_cache:
            entry = self.llm_cache[key]
            if not entry.is_expired():
                entry.access()
                return cast(str, entry.data)
            del self.llm_cache[key]

        stored = await self._load_from_disk_async(key, "llm")
        if stored:
            stored.access()
            self.llm_cache[key] = stored
            return cast(str, stored.data)

        return None

    @staticmethod
    def _is_valid_response(data: Any) -> bool:
        """True only for a COMPLETE query response payload.

        The semantic cache must never hand back a warm placeholder or any
        partial structure as if it were a finished RAG answer. A valid
        response is a dict carrying a string ``answer`` and a ``success``
        flag (the shape ``RAGPipeline.query`` produces). This is the single
        guard used by both the read path (``_check_semantic_cache``) and the
        pipeline before it returns a hit.
        """
        return isinstance(data, dict) and isinstance(data.get("answer"), str) and "success" in data

    def warm_cache(self, common_queries: List[str]):
        """Pre-warm the reusable NORMALIZED-query embedding cache.

        Warming embeds each common query ONCE and stores it under the same
        normalized-query key the runtime paths consult (via
        :meth:`_embed_query_cached`). The first real query for a warmed
        question then reuses that embedding — in the semantic READ path AND
        when inserting the eventual response into the semantic index — instead
        of re-embedding under a composite key that warming never wrote (the
        old behaviour, which made warming pure startup overhead).

        It deliberately does NOT insert any response entry into
        ``semantic_cache`` — the previous placeholder (``{"pre_warmed":
        True}``) was later returned by ``_check_semantic_cache`` as though it
        were a completed answer. Real responses populate ``semantic_cache``
        via :meth:`cache_query_response`.
        """
        logger.info(f"Warming query-embedding cache with {len(common_queries)} common queries...")

        try:
            from .embeddings import get_embeddings_model

            get_embeddings_model()
        except Exception:
            logger.warning("Embeddings model not available for semantic cache warming")
            return

        indexed = 0
        for query in common_queries:
            normalized = self._normalize_query(query)
            try:
                # Populates self.query_embeddings under the normalized-query key
                # that the read/write paths reuse.
                self._embed_query_cached(normalized)
                indexed += 1
            except Exception as e:
                logger.debug(f"Failed to embed query for warm cache: {e}")

        logger.info(f"Cache warming complete: {indexed} query embeddings cached (no placeholder responses)")

    def get_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics with timing metrics"""
        total_requests = self.stats["total_queries"]
        hit_rate = (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0

        return {
            **self.stats,
            "hit_rate_percent": round(hit_rate, 2),
            "memory_entries": {
                "queries": len(self.query_cache),
                "embeddings": len(self.embedding_cache),
                "llm_responses": len(self.llm_cache),
                "semantic": len(self.semantic_cache),
            },
            "semantic_index": {
                "indexed_entries": len(self.semantic_index),
                "max_size": self.max_semantic_cache_size,
            },
            "performance_metrics": {
                "avg_get_ms": round(self.stats["avg_get_ms"], 3),
                "avg_set_ms": round(self.stats["avg_set_ms"], 3),
                "avg_disk_io_ms": round(self.stats["avg_disk_io_ms"], 3),
            },
            "async_support": HAS_AIOFILES,
        }

    def _read_expiry(self, path: Path) -> Optional[float]:
        """Absolute expiry epoch of an on-disk entry, or None when unreadable
        (corrupt/partial files are treated as garbage by the cleanup)."""
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            return float(obj["timestamp"]) + float(obj.get("ttl", 3600.0))
        except Exception:
            return None

    def _cleanup_disk_cache(self) -> None:
        """Purge expired/corrupt disk entries and stale ``*.tmp`` files, then
        enforce ``max_disk_files`` / ``max_disk_bytes`` with LRU eviction
        (oldest mtime first — writes refresh mtime, and disk entries are
        promoted to memory on read, so mtime tracks recency well enough).

        Runs OUTSIDE the request path: once at construction and periodically
        from the background task (:meth:`start_disk_cleanup_task`). Expiry is
        normally decided from the in-memory expiry index without opening the
        file; orphan files from a previous process are parsed once and indexed.
        """
        now = time.time()
        try:
            dir_entries = list(os.scandir(self.cache_dir))
        except OSError as e:
            logger.debug("Disk-cache cleanup scan failed: %s", e)
            return

        live: List[tuple[Path, float, int]] = []  # (path, mtime, size)
        seen_names = set()
        for de in dir_entries:
            try:
                if not de.is_file(follow_symlinks=False):
                    continue
                st = de.stat(follow_symlinks=False)
            except OSError:
                continue
            path = Path(de.path)
            if de.name.endswith(".tmp"):
                # Leftover from an interrupted atomic write.
                if now - st.st_mtime > self.disk_tmp_max_age_s:
                    self._unlink_disk_entry(path)
                continue
            if not de.name.endswith(".json"):
                continue
            expires_at = self._disk_expiry_index.get(de.name)
            if expires_at is None:
                expires_at = self._read_expiry(path)
                if expires_at is None:
                    self._unlink_disk_entry(path)
                    continue
                self._disk_expiry_index[de.name] = expires_at
            if expires_at <= now:
                self._unlink_disk_entry(path)
                continue
            seen_names.add(de.name)
            live.append((path, st.st_mtime, st.st_size))

        # Drop index entries whose files vanished (e.g. clear_cache elsewhere).
        for stale in [k for k in self._disk_expiry_index if k not in seen_names]:
            self._disk_expiry_index.pop(stale, None)

        total_bytes = sum(size for _, _, size in live)
        if len(live) <= self.max_disk_files and total_bytes <= self.max_disk_bytes:
            return
        live.sort(key=lambda item: item[1])  # oldest first
        evicted = 0
        while live and (len(live) > self.max_disk_files or total_bytes > self.max_disk_bytes):
            path, _, size = live.pop(0)
            self._unlink_disk_entry(path)
            total_bytes -= size
            evicted += 1
        logger.info(
            "Disk-cache LRU eviction: removed %d files (now %d files, %d bytes)",
            evicted,
            len(live),
            total_bytes,
        )

    def start_disk_cleanup_task(self) -> None:
        """Start the periodic disk-cleanup background task (idempotent).

        Requires a running event loop. Cancel it via :meth:`close` at
        shutdown. No-op when the disk cache is disabled.
        """
        if not self.enable_disk_cache:
            return
        if self._disk_cleanup_task is not None and not self._disk_cleanup_task.done():
            return
        self._disk_cleanup_task = asyncio.get_running_loop().create_task(self._disk_cleanup_loop())

    async def _disk_cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(self.disk_cleanup_interval_s)
            try:
                await asyncio.to_thread(self._cleanup_disk_cache)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("Periodic disk-cache cleanup failed: %s", e)

    async def close(self) -> None:
        """Cancel the background cleanup task. Safe to call repeatedly."""
        task = self._disk_cleanup_task
        self._disk_cleanup_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def _clear_disk(self, cache_type: str) -> None:
        """Remove the on-disk files for a cache type so a cleared entry cannot
        reappear from disk on the next read. Best-effort per file (missing_ok)."""
        try:
            for f in self.cache_dir.glob(f"{cache_type}_*.json"):
                self._unlink_disk_entry(f)
        except OSError as e:  # pragma: no cover - cache dir vanished
            logger.debug("clear_cache disk sweep failed for %s: %s", cache_type, e)

    def clear_cache(self, cache_type: str = "all"):
        """Clear the specified cache type — BOTH the in-memory dicts and the
        matching on-disk files, plus the semantic sidecars. The old version
        cleared only memory, so a cleared response reappeared from disk on the
        very next read."""
        if cache_type in ["all", "query"]:
            self.query_cache.clear()
            self._clear_disk("query")
        if cache_type in ["all", "embedding"]:
            self.embedding_cache.clear()
            self._clear_disk("embedding")
        if cache_type in ["all", "llm"]:
            self.llm_cache.clear()
            self._clear_disk("llm")
        if cache_type in ["all", "semantic"]:
            self.semantic_cache.clear()
            self.semantic_index.clear()
            self.semantic_context.clear()
            # semantic entries are memory-only, but a warm/derived embedding may
            # have been persisted under the query type — the query sweep above
            # (on "all") covers it; nothing extra to unlink here.

        logger.info(f"Cleared {cache_type} cache (memory + disk)")


def build_enterprise_cache(
    *,
    tenant_id: str,
    app_id: str,
    similarity_threshold: Optional[float] = None,
) -> EnterpriseCache:
    """Build a tenant-scoped enterprise cache.

    Replaces the previous module-level ``get_enterprise_cache()``
    singleton, which silently shared a single cache (keyed under
    ``default_tenant``/``default_app``) across every consumer — a
    cross-tenant leak waiting to happen.  Each consuming service must
    now own its cache instance, constructed with its own identity.
    """
    if not tenant_id or not app_id:
        raise ValueError("tenant_id and app_id are required to build a cache")
    if similarity_threshold is None:
        try:
            from .config import get_rag_config

            cfg = get_rag_config()
            similarity_threshold = cfg.get("similarity_threshold", 0.85)
        except Exception as e:
            logger.debug("Failed to load RAG config for cache, using defaults: %s", e)
            similarity_threshold = 0.85
    return EnterpriseCache(
        tenant_id=tenant_id,
        app_id=app_id,
        similarity_threshold=similarity_threshold,
    )
