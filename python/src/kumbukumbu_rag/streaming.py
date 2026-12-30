"""Streaming utilities for advanced RAG.

This module provides a small, framework-agnostic event emitter and helpers
for streaming retrieval results from :class:`kumbukumbu_rag.RAGService`.

The design intentionally avoids hard dependencies on LangGraph; instead it
uses a simple callable writer interface that receives event dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Dict, List, Optional

if TYPE_CHECKING:  # pragma: no cover
    from .rag_service import QueryResult, RAGService


# Single canonical, framework-agnostic writer type. The LangGraph-flavoured
# emitter in ``kumbukumbu_rag.rag.streaming`` imports this same alias rather
# than redefining its own.
StreamWriter = Callable[[Dict[str, Any]], None]


@dataclass
class RAGStreamEvent:
    """Base class for RAG streaming events.

    Instances are serialised to dictionaries before being sent to the writer.
    ``timestamp`` defaults to the current UTC time when omitted.
    """

    event_type: str
    data: Dict[str, Any]
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.event_type,
            "data": self.data,
            "timestamp": self.timestamp.isoformat(),
        }


class RAGEventEmitter:
    """Emits custom streaming events during RAG execution.

    The emitter is intentionally generic and only depends on a callable writer
    that accepts a dictionary payload.
    """

    def __init__(self, writer: Optional[StreamWriter] = None) -> None:
        self.writer = writer
        self.events_emitted = 0

    def emit(self, event_type: str, data: Dict[str, Any]) -> None:
        if not self.writer:
            return
        event = RAGStreamEvent(event_type, data, datetime.now(timezone.utc))
        self.writer(event.to_dict())
        self.events_emitted += 1

    # Convenience helpers -------------------------------------------------

    def retrieval_start(self, query: str, search_type: str = "semantic") -> None:
        self.emit(
            "retrieval_start",
            {"query": query, "search_type": search_type, "stage": "retrieval"},
        )

    def documents_found(self, count: int, query: str) -> None:
        self.emit(
            "documents_found",
            {"count": count, "query": query, "stage": "retrieval"},
        )

    def document_retrieved(
        self,
        doc_index: int,
        content_preview: str,
        *,
        score: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.emit(
            "document_retrieved",
            {
                "index": doc_index,
                "preview": content_preview[:200],
                "score": score,
                "metadata": metadata or {},
                "stage": "retrieval",
            },
        )

    def error(self, error_message: str, stage: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.emit(
            "error",
            {"message": error_message, "stage": stage, "details": details or {}},
        )

    def metrics(self, metrics: Dict[str, Any]) -> None:
        self.emit("metrics", metrics)


async def stream_query_results(
    rag_service: "RAGService",
    query: str,
    *,
    k: int = 5,
    emitter: Optional[RAGEventEmitter] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> List["QueryResult"]:
    """Run a RAG query and emit incremental retrieval events.

    Parameters
    ----------
    rag_service:
        Instance of :class:`kumbukumbu_rag.RAGService`.
    query:
        Natural-language query string.
    k:
        Maximum number of results to retrieve.
    emitter:
        Optional :class:`RAGEventEmitter` used to stream events. When omitted,
        events are not emitted but the results are still returned.
    filters:
        Optional metadata filters forwarded to :meth:`RAGService.query`.
    """

    if emitter is None:
        emitter = RAGEventEmitter()

    emitter.retrieval_start(query)
    results: List[QueryResult] = await rag_service.query(query, k=k, filters=filters)
    emitter.documents_found(len(results), query)

    for idx, res in enumerate(results):
        emitter.document_retrieved(
            doc_index=idx,
            content_preview=res.text,
            score=res.score,
            metadata=res.metadata,
        )

    return results


async def stream_query_results_iter(
    rag_service: "RAGService",
    query: str,
    *,
    k: int = 5,
    emitter: Optional[RAGEventEmitter] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> AsyncIterator["QueryResult"]:
    """Async generator that yields retrieval results incrementally.

    This is an async generator variant of :func:`stream_query_results` that yields
    results one-by-one as they are emitted, rather than collecting all results
    before returning them.

    Note: The current implementation awaits the full query before yielding, but
    each result is yielded immediately after emission rather than batched.

    # TODO: This is not yet *true* incremental streaming — ``RAGService.query``
    # resolves the entire result set before the first ``yield``. Once the
    # underlying service exposes incremental retrieval, rework this to yield
    # each result as it is produced rather than after the full query completes.
    """

    if emitter is None:
        emitter = RAGEventEmitter()

    emitter.retrieval_start(query)
    results: List[QueryResult] = await rag_service.query(query, k=k, filters=filters)
    emitter.documents_found(len(results), query)

    for idx, res in enumerate(results):
        emitter.document_retrieved(
            doc_index=idx,
            content_preview=res.text,
            score=res.score,
            metadata=res.metadata,
        )
        yield res
