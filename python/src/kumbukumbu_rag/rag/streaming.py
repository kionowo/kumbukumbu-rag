"""
Custom streaming events for LangGraph RAG workflows.

This module layers LangGraph-specific streaming on top of the
framework-agnostic base in :mod:`kumbukumbu_rag.streaming`. The shared
``RAGStreamEvent`` and ``RAGEventEmitter`` base classes — plus the single
``StreamWriter`` type alias — live there; this module only adds the
LangGraph-specific reflection / generation / warning event helpers and a
logging-aware, fail-safe ``emit`` override.

Features:
- Custom event types for each RAG stage
- Progress tracking and metrics
- Real-time document retrieval updates
- LLM token streaming
- Error and warning events
"""

import logging
from typing import Any, Dict

from ..streaming import RAGEventEmitter as _BaseRAGEventEmitter  # noqa: F401 - RAGStreamEvent/StreamWriter re-exported
from ..streaming import RAGStreamEvent, StreamWriter

logger = logging.getLogger(__name__)

__all__ = ["RAGStreamEvent", "RAGEventEmitter", "StreamWriter"]


class RAGEventEmitter(_BaseRAGEventEmitter):
    """LangGraph-flavoured event emitter.

    Extends the framework-agnostic base emitter (which provides
    ``retrieval_start`` / ``documents_found`` / ``document_retrieved`` /
    ``error`` / ``metrics``) with a logging-aware, fail-safe :meth:`emit`
    (writer errors are logged, not propagated) plus the reflection and
    generation event helpers used by the LangGraph RAG workflow.
    """

    def emit(self, event_type: str, data: Dict[str, Any]) -> None:
        """Emit a custom streaming event (fail-safe + logged)."""
        if not self.writer:
            logger.debug(f"No writer available, skipping event: {event_type}")
            return

        try:
            event = RAGStreamEvent(event_type, data)
            self.writer(event.to_dict())
            self.events_emitted += 1
            logger.debug(f"✅ Emitted event: {event_type}")
        except Exception as e:
            logger.error(f"❌ Failed to emit event {event_type}: {e}")

    # LangGraph-specific event helpers ------------------------------------

    def reflection_start(self, doc_count: int) -> None:
        """Emit reflection start event."""
        self.emit("reflection_start", {"document_count": doc_count, "stage": "reflection"})

    def reflection_result(self, need_more_info: bool, reason: str) -> None:
        """Emit reflection result event."""
        self.emit("reflection_result", {"need_more_info": need_more_info, "reason": reason, "stage": "reflection"})

    def generation_start(self, doc_count: int, query: str) -> None:
        """Emit generation start event."""
        self.emit("generation_start", {"document_count": doc_count, "query": query, "stage": "generation"})

    def generation_token(self, token: str, total_tokens: int) -> None:
        """Emit token generation event."""
        self.emit("generation_token", {"token": token, "total_tokens": total_tokens, "stage": "generation"})

    def generation_complete(self, answer: str, token_count: int) -> None:
        """Emit generation complete event."""
        self.emit(
            "generation_complete", {"answer_length": len(answer), "token_count": token_count, "stage": "generation"}
        )

    def warning(self, warning_message: str, stage: str) -> None:
        """Emit warning event."""
        self.emit(
            "warning",
            {
                "message": warning_message,
                "stage": stage,
            },
        )
