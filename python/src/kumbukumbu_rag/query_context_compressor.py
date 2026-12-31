"""Query-time context compression for advanced RAG.

This module provides a lightweight, LLM-based contextual compression
helper that runs at QUERY TIME on the results returned by
:class:`kumbukumbu_rag.RAGService` (the L1 Rust-backed retriever).
It works directly with the :class:`QueryResult` data model.

Lifecycle: query-time COMPRESSION of retrieved context. Index-time
chunk enrichment is handled by the Rust core (``rust/core/src/chunking/``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Sequence

from pydantic import BaseModel, Field

if TYPE_CHECKING:  # pragma: no cover
    from .rag_service import QueryResult


class ContextCompressionConfig(BaseModel):
    """Configuration for :class:`ContextCompressor`.

    Attributes
    ----------
    enabled:
        When ``False``, compression is a no-op and input texts are joined.
    max_chunks:
        Maximum number of chunks to include in the compression prompt.
    """

    enabled: bool = False
    max_chunks: int = 10


class ContextCompressor(BaseModel):
    """LLM-based contextual compression over retrieved chunks.

    The compressor assumes an LLM service with either a ``generate_response``
    or ``chat_completion`` coroutine.
    """

    config: ContextCompressionConfig = Field(default_factory=ContextCompressionConfig)
    llm_service: Any | None = None

    async def compress_from_results(self, query: str, results: Sequence["QueryResult"]) -> str:
        """Compress a list of :class:`QueryResult` objects into a short context.

        When disabled or when no usable LLM service is provided, this method
        simply concatenates the top-N chunk texts separated by blank lines.
        """

        if not results:
            return ""

        # Simple fallback path when compression is disabled or no LLM available.
        if not self.config.enabled or self.llm_service is None:
            texts = [r.text for r in results[: self.config.max_chunks]]
            return "\n\n".join(texts)

        prompt = self._build_prompt(query, results[: self.config.max_chunks])

        # Best-effort invocation of the LLM service.
        response_text: Optional[str] = None
        if hasattr(self.llm_service, "generate_response"):
            response_text = await self.llm_service.generate_response(prompt)  # type: ignore[func-returns-value]
        elif hasattr(self.llm_service, "chat_completion"):
            response_text = await self.llm_service.chat_completion(  # type: ignore[func-returns-value]
                messages=[{"role": "user", "content": prompt}]
            )
        else:  # pragma: no cover - defensive
            texts = [r.text for r in results[: self.config.max_chunks]]
            return "\n\n".join(texts)

        # An empty summary would leave the reader nothing: the passages, then.
        summary = (response_text or "").strip()
        return summary or "\n\n".join(r.text for r in results[: self.config.max_chunks])

    @staticmethod
    def _build_prompt(query: str, results: Sequence["QueryResult"]) -> str:
        """Construct a simple compression prompt from query and results."""

        header = (
            "You are a retrieval assistant. Given a user query and several "
            "relevant text chunks, produce a concise context summary that the "
            "LLM can use to answer the query. Focus on factual details.\n\n"
        )
        lines: List[str] = [header, f"QUERY: {query}\n", "CHUNKS:"]
        for i, r in enumerate(results):
            lines.append(f"[{i}] {r.text}\n")
        lines.append("\nReturn only the compressed context, not an answer to the query.")
        return "\n".join(lines)
