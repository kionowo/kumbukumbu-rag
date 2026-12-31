"""
Configurable RAG Service - Enterprise RAG with adjustable quality detection modes
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .enterprise_cache import EnterpriseCache, build_enterprise_cache

# Batch-query bounds (env-configurable; no hardcoded caps). ``_MAX`` rejects
# oversized batches outright; ``_CONCURRENCY`` bounds how many queries run at
# once so a batch cannot launch every retrieval+LLM call simultaneously.
_BATCH_MAX_DEFAULT = 100
_BATCH_CONCURRENCY_DEFAULT = 8


def _batch_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return default


def _batch_max_size() -> int:
    return _batch_int_env("KUMBUKUMBU_RAG_BATCH_MAX", _BATCH_MAX_DEFAULT)


def _batch_concurrency() -> int:
    return _batch_int_env("KUMBUKUMBU_RAG_BATCH_CONCURRENCY", _BATCH_CONCURRENCY_DEFAULT)


if TYPE_CHECKING:  # pragma: no cover
    from .retriever_protocol import Retriever

logger = logging.getLogger(__name__)


# Anchored parser for the reflection's quality score. It reads ONLY the value
# of the labelled ``Score:`` / ``Évaluation:`` field, so a stray number in the
# free text (e.g. "8/10", where a substring scan for "10" wrongly returned a
# perfect score) cannot be mistaken for the score. Accepts ``8``, ``8.5`` and
# ``8/10`` forms; validates the value lies within the field's scale.
_QUALITY_SCORE_RE = re.compile(
    r"(?:score|[éeÉ]valuation)\s*[:=]?\s*\[?\s*" r"(\d+(?:\.\d+)?)\s*(?:/\s*(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def _normalize_docs(documents: List[Any]) -> List[Dict[str, Any]]:
    """Project retrieved documents into JSON-safe ``{content, metadata}`` dicts.

    The query response is cached both in memory (Python objects survive) and on
    disk (JSON round-trip). Storing raw Document objects meant the disk path
    stringified them (``default=str``) and returned a DIFFERENT shape than a
    memory-cache hit. Normalizing here makes the fresh response, the memory-cache
    hit and the disk-cache hit all carry the identical structure.
    """
    normalized: List[Dict[str, Any]] = []
    for doc in documents or []:
        if isinstance(doc, dict):
            content = doc.get("content", doc.get("page_content", ""))
            metadata = doc.get("metadata", {})
        else:
            content = getattr(doc, "page_content", None)
            if content is None:
                content = getattr(doc, "text", "")
            metadata = getattr(doc, "metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        normalized.append({"content": content, "metadata": metadata})
    return normalized


def _parse_quality_score(reflection: str) -> Optional[float]:
    """Return a normalized 0..1 quality score from the reflection, or None.

    Parses the anchored ``Score``/``Évaluation`` field only. Returns ``None``
    (so the caller applies a conservative default) when the field is absent or
    the value is out of range — never a silently wrong score.
    """
    if not reflection:
        return None
    m = _QUALITY_SCORE_RE.search(reflection)
    if not m:
        return None
    try:
        num = float(m.group(1))
        denom = float(m.group(2)) if m.group(2) else 10.0
    except (TypeError, ValueError):
        return None
    if denom <= 0 or num < 0 or num > denom:
        return None
    return max(0.0, min(1.0, num / denom))


# Whole words: "loi" is in "exploit", "quel" in "sequel".
_FRENCH = re.compile(
    r"\b(quel(le)?s?|lois?|pouvoirs?|pourquoi|comment|combien|est-ce|qu['’])\b|\bqu['’]", re.IGNORECASE
)


def _is_french(question: str) -> bool:
    return _FRENCH.search(question) is not None


class _ChunkAsDocument:
    """Tiny duck-typed shim that mimics LangChain Document for downstream
    prompt-building code. Used on the L1 path to project
    :class:`RetrievedChunk` into the shape the existing
    `doc.page_content[:N]` access pattern expects.

    Defined inline (not a public class) to avoid leaking a parallel
    Document type into the package's public API.
    """

    __slots__ = ("page_content", "metadata")

    def __init__(self, text: str, metadata: Dict[str, Any]) -> None:
        self.page_content = text
        self.metadata = metadata


# Performance monitoring hooks
_slow_query_threshold_ms = 2000  # Alert if query takes >2s


class QualityMode(Enum):
    """Quality detection modes"""

    NONE = "none"  # No quality detection (fastest)
    HYBRID = "hybrid"  # Post-generation heuristic check (balanced)
    FULL = "full"  # Full LLM reflection (most accurate)


class RetrievalMode(Enum):
    """Retrieval strategy modes (kept minimal for tests)."""

    STANDARD = "standard"
    GRAPH = "graph"
    HYBRID = "hybrid"


class RAGPipeline:
    """Enterprise RAG pipeline (L2): retrieval + LLM + quality + cache.

    This is the orchestration layer. For raw retrieval-only access to
    the Rust core, use :class:`kumbukumbu_rag.RAGService` (L1) directly.

    The pipeline composes:
      - a retrieval step (any object satisfying the
        :class:`kumbukumbu_rag.rag.retriever_protocol.Retriever`
        Protocol — typically L1's
        :class:`kumbukumbu_rag.RAGService`, but any custom retriever
        works)
      - an LLM call for answer generation
      - configurable quality assurance (NONE / HYBRID / FULL)
      - per-tenant enterprise cache

    **Important**: After construction, callers must
    ``await pipeline.initialize()`` before issuing queries. This warms
    the enterprise cache and mirrors the ``RAGProvider.initialize()``
    pattern in the SDK.

    Example::

        pipeline = RAGPipeline(
            llm_service=my_llm,
            l1_retriever=my_l1_retriever,
            quality_mode=QualityMode.HYBRID,
        )
        await pipeline.initialize()
        result = await pipeline.query("What is X?")

    **Cache**: an answer is reused for the same question on the same corpus, for
    a day at most. A retriever may say which corpus it searches (``corpus_id``)
    and when it changed (``corpus_version``), as :class:`~kumbukumbu_rag.RAGService`
    does; a change it reports empties the answers kept. Changes made by another
    process are not seen until the answers expire: call :meth:`clear_cache`, or
    pass ``enable_cache=False``.

    Quality Modes:
    - NONE: Maximum speed, no quality assurance
    - HYBRID: Balanced speed + quality with heuristic checks
    - FULL: Maximum quality with full LLM reflection
    """

    def __init__(
        self,
        llm_service,
        *,
        l1_retriever: "Optional[Retriever]" = None,
        quality_mode: Optional[QualityMode] = QualityMode.HYBRID,
        enable_cache: bool = True,
        retrieval_mode: Optional[RetrievalMode | str] = None,
        hierarchical_retriever: Any | None = None,
        tenant_id: str = "default_tenant",
        app_id: str = "default_app",
        warm_queries: Optional[List[str]] = None,
        cache: Optional[EnterpriseCache] = None,
        max_doc_chars: Optional[int] = 4000,
    ):
        """
        ``cache`` replaces the one the pipeline would build, for instance to give
        it an embedder or another directory; it must be of the same tenant and
        application. ``max_doc_chars`` cuts each passage given to the LLM; ``None``
        gives them whole.
        """
        # Enforce mandatory tenant context
        if not tenant_id or not app_id:
            raise ValueError("Tenant ID and App ID are required for isolation")
        self.tenant_id = tenant_id
        self.app_id = app_id
        if max_doc_chars is not None and max_doc_chars < 1:
            raise ValueError(f"max_doc_chars must be at least 1, or None: {max_doc_chars}")
        self.max_doc_chars = max_doc_chars

        self.llm_service = llm_service
        # Retrieval is Protocol-typed only. No legacy LangChain
        # `retriever=` param; consumers must pass an `l1_retriever`
        # (anything implementing :class:`Retriever`, including the
        # Rust-backed :class:`kumbukumbu_rag.RAGService`). `None` is
        # accepted at construct time to keep init cheap for tests
        # that exercise other paths; the actual retrieval call raises
        # explicitly if it isn't configured.
        self.l1_retriever = l1_retriever
        # Normalize quality_mode to enum
        self.quality_mode: QualityMode
        if isinstance(quality_mode, str):
            try:
                self.quality_mode = QualityMode(quality_mode)
            except ValueError:
                self.quality_mode = QualityMode.HYBRID
        else:
            self.quality_mode = quality_mode or QualityMode.HYBRID

        # Optional retrieval mode normalization (used by some tests only)
        if isinstance(retrieval_mode, str):
            try:
                self.retrieval_mode = RetrievalMode(retrieval_mode)
            except ValueError:
                self.retrieval_mode = RetrievalMode.STANDARD
        else:
            self.retrieval_mode = retrieval_mode or RetrievalMode.STANDARD
        if self.retrieval_mode is not RetrievalMode.STANDARD:
            logger.warning(
                "retrieval_mode=%s has no effect: the l1_retriever decides how to retrieve", self.retrieval_mode.value
            )
        self.hierarchical_retriever = hierarchical_retriever

        if cache is not None and (cache.tenant_id, cache.app_id) != (tenant_id, app_id):
            raise ValueError("cache belongs to another tenant or application")
        self.enable_cache = enable_cache
        # Per-instance cache scoped to this tenant+app — never share a
        # cache across tenants, even when the EnterpriseCache key prefix
        # would technically isolate them.
        self.cache: Optional[EnterpriseCache] = None
        if enable_cache:
            self.cache = cache or build_enterprise_cache(tenant_id=self.tenant_id, app_id=self.app_id)
        self._corpus_version: Any = None
        # Optional list of queries to pre-warm the cache with. Defaults to
        # an empty list (no warming). The pipeline is infrastructure and
        # owns no business content — callers supply domain-specific
        # warm-up queries.
        self.warm_queries: List[str] = list(warm_queries) if warm_queries else []
        self.query_count = 0
        self.slow_queries: List[Dict[str, Any]] = []  # Track slow queries
        self.quality_check_cache: Dict[str, Dict[str, Any]] = {}  # Cache quality check results

        logger.info(f"Configurable RAG service initialized - Quality mode: {self.quality_mode.value}")

    async def initialize(self) -> None:
        """Initialize the service by warming caches.

        Callers must ``await`` this method before using the service.
        This mirrors :meth:`RAGProvider.initialize` in the SDK.
        """
        if self.enable_cache:
            await self._warm_common_queries_async()
            if self.cache:
                # Periodic disk-cache cleanup (expiry purge + size caps);
                # cancelled by :meth:`close`.
                self.cache.start_disk_cleanup_task()

    async def close(self) -> None:
        """Release background resources (cache cleanup task). Idempotent."""
        if self.cache:
            await self.cache.close()

    async def _warm_common_queries_async(self):
        """Pre-warm cache with the caller-supplied ``warm_queries``.

        No-op when ``warm_queries`` is empty (the default).
        """
        common_queries = self.warm_queries
        if not common_queries:
            return
        try:
            if self.cache:
                # Run warming in thread pool to avoid blocking
                await asyncio.to_thread(self.cache.warm_cache, common_queries)
                logger.debug(f"Cache warming complete: {len(common_queries)} queries")
        except Exception as e:
            logger.warning(f"Cache warming failed: {e}")

    def _current_corpus_version(self) -> Any:
        """The retriever's ``corpus_version``. When it moved since the last call,
        the answers kept are of a corpus that is no more: they are dropped."""
        version = getattr(self.l1_retriever, "corpus_version", None)
        if not isinstance(version, (int, str)):
            return None
        if self.cache and self._corpus_version is not None and version != self._corpus_version:
            self.cache.clear_cache("query")
            self.cache.clear_cache("semantic")
        self._corpus_version = version
        return version

    def _record_slow_query(self, question: str, response_time: float):
        """Record slow queries for performance debugging"""
        if response_time > _slow_query_threshold_ms / 1000:
            self.slow_queries.append(
                {
                    "question": question[:100],
                    "response_time_ms": round(response_time * 1000, 2),
                    "timestamp": time.time(),
                }
            )
            # Keep only last 100 slow queries
            if len(self.slow_queries) > 100:
                self.slow_queries = self.slow_queries[-100:]
            logger.warning(f"Slow query detected: {response_time*1000:.0f}ms - {question[:50]}...")

    def get_slow_queries(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent slow queries for debugging"""
        return self.slow_queries[-limit:]

    async def _perform_quality_check(
        self, question: str, answer: str, documents: List[Any], doc_text: str
    ) -> Dict[str, Any]:
        """Perform quality check based on configured mode with caching"""

        if self.quality_mode == QualityMode.NONE:
            return {
                "quality_score": 1.0,  # Assume good quality
                "reflection_status": "skipped",
                "confidence": "assumed_high",
                "quality_time": 0.0,
                "method": "none",
            }

        quality_start = time.perf_counter()

        if self.quality_mode == QualityMode.HYBRID:
            # Everything the score is worked out from.
            cache_key = json.dumps([question, answer, doc_text])
            if cache_key in self.quality_check_cache:
                return {**self.quality_check_cache[cache_key], "cached": True}

            # Hybrid heuristic-based quality check
            answer_lower = answer.lower()
            query_keywords = [word for word in question.lower().split() if len(word) > 2]
            doc_keywords = [word for word in doc_text.lower().split() if len(word) > 3]

            query_keyword_matches = sum(1 for keyword in query_keywords if keyword in answer_lower)
            doc_keyword_matches = sum(1 for keyword in doc_keywords[:10] if keyword in answer_lower)

            answer_length_reasonable = 50 <= len(answer) <= 500

            quality_score = (
                (query_keyword_matches / max(len(query_keywords), 1)) * 0.4
                + (doc_keyword_matches / 10) * 0.4
                + (1 if answer_length_reasonable else 0) * 0.2
            )

            if quality_score >= 0.6:
                reflection_status = "high_quality"
                confidence = "high"
            elif quality_score >= 0.4:
                reflection_status = "acceptable_quality"
                confidence = "medium"
            else:
                reflection_status = "low_quality"
                confidence = "low"

                # Optional LLM check for very low quality
                try:
                    llm_check = await self.llm_service.chat_completion(
                        messages=[
                            {
                                "role": "user",
                                "content": f"Is this answer relevant?\nQ: {question}\nA: {answer}\nRelevant? yes/no",
                            }
                        ],
                        max_tokens=5,
                        temperature=0.1,
                    )
                    if "yes" in llm_check.lower():
                        confidence = "medium"
                except Exception as e:
                    logger.debug(f"LLM quality check skipped: {e}")

            quality_time = time.perf_counter() - quality_start

            result = {
                "quality_score": quality_score,
                "reflection_status": reflection_status,
                "confidence": confidence,
                "query_keyword_matches": query_keyword_matches,
                "doc_keyword_matches": doc_keyword_matches,
                "quality_time": quality_time,
                "method": "hybrid",
                "cached": False,
            }

            # Cache quality check result
            self.quality_check_cache[cache_key] = dict(result)
            # Keep cache size reasonable
            if len(self.quality_check_cache) > 1000:
                # Remove oldest entries
                keys_to_remove = list(self.quality_check_cache.keys())[:-500]
                for k in keys_to_remove:
                    del self.quality_check_cache[k]

            return result

        elif self.quality_mode == QualityMode.FULL:
            # Full LLM reflection
            is_french = _is_french(question)

            if is_french:
                reflection_prompt = f"""Analysez cette réponse:
Question: {question}
Documents: {doc_text}
Réponse: {answer}

La réponse est-elle:
1. Pertinente à la question? (oui/non)
2. Basée sur les documents? (oui/non)
3. Précise et factuelle? (oui/non)

Évaluation: [score 0-10]
Confiance: [faible/moyenne/élevée]"""
            else:
                reflection_prompt = f"""Analyze this response:
Question: {question}
Documents: {doc_text}
Answer: {answer}

Is the answer:
1. Relevant to the question? (yes/no)
2. Grounded in documents? (yes/no)
3. Accurate and factual? (yes/no)

Score: [0-10]
Confidence: [low/medium/high]"""

            try:
                reflection = await self.llm_service.chat_completion(
                    messages=[{"role": "user", "content": reflection_prompt}],
                    max_tokens=100,
                    temperature=0.1,
                )

                # Parse reflection response
                reflection_lower = reflection.lower()

                # Extract score from the anchored Score/Évaluation field only.
                # A conservative 0.5 default stands in when the field is missing
                # or malformed (never guess from stray digits in the text).
                parsed_score = _parse_quality_score(reflection)
                quality_score = parsed_score if parsed_score is not None else 0.5

                # Extract confidence
                if "élevée" in reflection_lower or "high" in reflection_lower:
                    confidence = "high"
                elif "moyenne" in reflection_lower or "medium" in reflection_lower:
                    confidence = "medium"
                else:
                    confidence = "low"

                # Determine status
                if quality_score >= 0.7:
                    reflection_status = "high_quality"
                elif quality_score >= 0.5:
                    reflection_status = "acceptable_quality"
                else:
                    reflection_status = "low_quality"

                quality_time = time.perf_counter() - quality_start

                return {
                    "quality_score": quality_score,
                    "reflection_status": reflection_status,
                    "confidence": confidence,
                    "reflection_text": reflection,
                    "quality_time": quality_time,
                    "method": "full_llm",
                }

            except Exception as e:
                logger.error(f"Full reflection failed: {e}")
                quality_time = time.perf_counter() - quality_start
                return {
                    "quality_score": 0.5,
                    "reflection_status": "error",
                    "confidence": "low",
                    "error": str(e),
                    "quality_time": quality_time,
                    "method": "full_llm_failed",
                }

        # set_quality_mode takes any value; one that is not a QualityMode used
        # to fall through here and return None to a caller expecting a dict.
        raise ValueError(f"unknown quality mode: {self.quality_mode!r}")

    async def batch_query(
        self,
        questions: List[str],
        use_multilingual: bool = True,
        max_docs: int = 2,
        max_tokens: int = 100,
        domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute multiple RAG queries concurrently for efficiency.

        Args:
            questions: List of questions to process
            use_multilingual: Whether to use multilingual search
            max_docs: Maximum documents to retrieve
            max_tokens: Maximum tokens to generate
            domain: Domain for RAG queries

        Returns:
            List of query results, in the SAME order as ``questions``. A failed
            item yields an error dict in its slot; the batch never fails whole.

        Concurrency is bounded by ``KUMBUKUMBU_RAG_BATCH_CONCURRENCY`` (default 8)
        so a large batch cannot launch every retrieval+LLM call at once, and the
        batch size is capped by ``KUMBUKUMBU_RAG_BATCH_MAX`` (default 100).

        Raises:
            ValueError: If ``questions`` exceeds the configured maximum.
            asyncio.CancelledError: Propagated if the batch is cancelled; in-flight
                queries are cancelled by ``asyncio.gather``.
        """
        max_size = _batch_max_size()
        if len(questions) > max_size:
            raise ValueError(
                f"batch of {len(questions)} exceeds the maximum of {max_size} "
                f"(configure via KUMBUKUMBU_RAG_BATCH_MAX)"
            )

        concurrency = min(_batch_concurrency(), len(questions) or 1)
        logger.info(
            "Processing batch of %d queries (max concurrency %d)",
            len(questions),
            concurrency,
        )
        semaphore = asyncio.Semaphore(concurrency)

        async def _bounded_query(q: str) -> Dict[str, Any]:
            # The semaphore caps how many queries hold retrieval+LLM resources at
            # once; excess queries wait here rather than all starting together.
            async with semaphore:
                return await self.query(
                    question=q,
                    use_multilingual=use_multilingual,
                    max_docs=max_docs,
                    max_tokens=max_tokens,
                    domain=domain,
                )

        tasks = [_bounded_query(q) for q in questions]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Preserve order + per-item errors. Re-raise cancellation (a
        # BaseException, not Exception) so the caller's cancel actually
        # propagates instead of being recorded as a per-item "error".
        processed_results: List[Dict[str, Any]] = []
        for i, result in enumerate(results):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, Exception):
                logger.error(f"Query {i} failed: {result}")
                processed_results.append(
                    {
                        "success": False,
                        "error": str(result),
                        "question": questions[i],
                    }
                )
            elif isinstance(result, BaseException):
                # KeyboardInterrupt, SystemExit: not a per-item failure, and
                # not a result either — it was appended as one.
                raise result
            else:
                processed_results.append(result)

        logger.info(f"Batch processing complete: {len(processed_results)} results")
        return processed_results

    @staticmethod
    def _is_valid_cached_response(data: Any) -> bool:
        """A cache hit is only usable if it is a COMPLETE response: a dict
        with a string ``answer`` and a ``success`` flag. Guards against a
        warm placeholder or partial entry being served as the answer."""
        return isinstance(data, dict) and isinstance(data.get("answer"), str) and "success" in data

    async def query(
        self,
        question: str,
        use_multilingual: bool = True,
        max_docs: int = 2,
        max_tokens: int = 100,
        domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute configurable RAG query.

        Args:
            question: User question
            use_multilingual: Whether to use multilingual search
            max_docs: Maximum documents to retrieve
            max_tokens: Maximum tokens to generate

        Returns:
            Dict with answer and metadata including quality assessment
        """
        start_time = time.perf_counter()
        self.query_count += 1
        # Capture a request-local id at entry. self.query_count is the shared
        # aggregate counter; under concurrent queries (batch_query runs query()
        # via asyncio.gather) it is mutated by other in-flight calls across every
        # await below, so reading it back on a return path would yield a wrong or
        # duplicate id. All return paths use this immutable local instead.
        query_id = self.query_count

        # Cache key context: every parameter that changes the produced
        # answer goes here.  Two requests differing on any of these MUST
        # NOT share a cached response.
        cache_context = {
            "domain": domain,
            "use_multilingual": use_multilingual,
            "max_docs": max_docs,
            "max_tokens": max_tokens,
            "quality_mode": self.quality_mode.value,
            "max_doc_chars": self.max_doc_chars,
        }
        corpus_id = getattr(self.l1_retriever, "corpus_id", None)
        if isinstance(corpus_id, str):
            cache_context["corpus"] = corpus_id
        model = getattr(self.llm_service, "model", None)
        if isinstance(model, str):
            cache_context["model"] = model
        corpus_version = self._current_corpus_version()

        # STEP 1: Check cache if enabled
        if self.enable_cache and self.cache:
            cached_response = await self.cache.get_cached_response_async(question, context=cache_context)
            # Validate the cached payload is a COMPLETE response before
            # returning it — a warm/placeholder or partial entry must fall
            # through to a real pipeline run, never be served as the answer.
            if cached_response and self._is_valid_cached_response(cached_response):
                total_time = time.perf_counter() - start_time
                cached_response["response_time"] = total_time
                cached_response["cache_hit"] = True
                cached_response["quality_mode"] = self.quality_mode.value
                cached_response["query_id"] = query_id
                return cached_response
            elif cached_response:
                logger.warning(
                    "Discarding malformed cache hit for query %r — recomputing",
                    question[:50],
                )

        # STEP 2: Execute RAG pipeline
        try:
            # Language detection
            is_french = _is_french(question)

            # Document retrieval via the L1 Retriever Protocol. The
            # legacy LangChain `retriever=` path was removed; consumers
            # who relied on multilingual query expansion or LangChain-
            # specific retrievers should adapt them to satisfy the
            # Retriever Protocol (one async `retrieve` method).
            if self.l1_retriever is None:
                raise ValueError(
                    "RAGPipeline.query: no retriever configured. Construct "
                    "with `l1_retriever=…` (anything implementing "
                    "kumbukumbu_rag.rag.retriever_protocol.Retriever, "
                    "including kumbukumbu_rag.RAGService)."
                )
            if use_multilingual:
                logger.debug(
                    "use_multilingual=True is currently a no-op on the "
                    "Retriever Protocol path; supply a multilingual-aware "
                    "Retriever implementation if expansion is required."
                )
            retrieval_start = time.perf_counter()
            chunks = await self.l1_retriever.retrieve(
                question,
                k=max_docs,
                filters={"domain": domain} if domain else None,
            )
            # Adapt RetrievedChunk → tiny shim with .page_content/.metadata
            # so the existing prompt-building code below stays unchanged.
            documents = [_ChunkAsDocument(text=c.text, metadata=dict(c.metadata)) for c in chunks]
            retrieval_time = time.perf_counter() - retrieval_start

            # Prepare prompt
            doc_text = "\n".join(
                f"{i+1}. {doc.page_content[: self.max_doc_chars]}" for i, doc in enumerate(documents[:max_docs])
            )

            if is_french:
                prompt = f"Q: {question}\nDocs: {doc_text}\nR:"
            else:
                prompt = f"Q: {question}\nDocs: {doc_text}\nA:"

            # LLM generation (skip if no llm_service)
            llm_time = 0.0
            llm_cache_hit = False
            answer = ""
            if self.llm_service is not None:
                llm_start = time.perf_counter()
                model_params: Dict[str, Any] = {"max_tokens": max_tokens, "temperature": 0.1}
                if isinstance(model, str):
                    model_params["model"] = model

                # Check LLM cache
                cached_llm_response = None
                if self.enable_cache and self.cache:
                    cached_llm_response = await self.cache.get_cached_llm_response_async(prompt, model_params)

                if cached_llm_response:
                    answer = cached_llm_response
                    llm_cache_hit = True
                else:
                    answer = await self.llm_service.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens,
                        temperature=0.1,
                    )
                    llm_cache_hit = False

                    if self.enable_cache and self.cache:
                        await self.cache.cache_llm_response(prompt, answer, model_params)

                llm_time = time.perf_counter() - llm_start

            # Quality assessment
            quality_result = await self._perform_quality_check(question, answer, documents, doc_text)

            total_time = time.perf_counter() - start_time

            # Prepare response. retrieved_docs is normalized to JSON-safe dicts
            # so the fresh, memory-cached and disk-cached responses are byte-for-
            # byte identical in shape (the disk cache round-trips through JSON).
            response = {
                "answer": answer.strip(),
                "retrieved_docs": _normalize_docs(documents),
                "doc_count": len(documents),
                "language": "french" if is_french else "english",
                "success": True,
                "query_id": query_id,
                "question": question,
                # Performance metrics
                "response_time": total_time,
                "retrieval_time": retrieval_time,
                "llm_time": llm_time,
                # Quality metrics
                **quality_result,
                # Configuration
                "quality_mode": self.quality_mode.value,
                "cache_enabled": self.enable_cache,
                "cache_hit": False,
                "llm_cache_hit": llm_cache_hit,
            }

            # Cache response if quality is acceptable, unless the corpus changed
            # while it was being written.
            if (
                self.enable_cache
                and self.cache
                and quality_result.get("quality_score", 0) >= 0.4
                and corpus_version == self._current_corpus_version()
            ):
                cache_ttl = 3600.0 if quality_result.get("quality_score", 0) < 0.7 else 86400.0
                await self.cache.cache_query_response(
                    question,
                    response,
                    cache_ttl,
                    context=cache_context,
                )

            # Record slow queries for monitoring
            self._record_slow_query(question, total_time)

            return response

        except Exception as e:
            logger.error(f"Configurable RAG query failed: {e}")
            total_time = time.perf_counter() - start_time
            self._record_slow_query(question, total_time)

            return {
                "answer": f"Error: {str(e)}",
                "retrieved_docs": [],
                "doc_count": 0,
                "success": False,
                "error": str(e),
                "query_id": query_id,
                "question": question,
                "response_time": total_time,
                "quality_mode": self.quality_mode.value,
                "cache_hit": False,
            }

    def set_quality_mode(self, mode: QualityMode):
        """Change quality detection mode"""
        self.quality_mode = mode
        logger.info(f"Quality mode changed to: {mode.value}")

    def clear_cache(self, cache_type: str = "all"):
        """Clear cache for testing or maintenance"""
        if self.enable_cache and self.cache:
            self.cache.clear_cache(cache_type)
            logger.info(f"Cleared {cache_type} cache")

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics"""
        stats: Dict[str, Any] = {
            "total_queries": self.query_count,
            "quality_mode": self.quality_mode.value,
            "cache_enabled": self.enable_cache,
            "service_type": "configurable_rag",
            "slow_queries_count": len(self.slow_queries),
            "quality_check_cache_size": len(self.quality_check_cache),
            "recent_slow_queries": self.get_slow_queries(5),
        }

        if self.enable_cache and self.cache:
            stats["cache_performance"] = self.cache.get_stats()

        return stats
