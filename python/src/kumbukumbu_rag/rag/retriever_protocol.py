"""Retriever Protocol consumed by the L2 RAG pipeline.

Any object that exposes ``async retrieve(query, *, k, filters)``
returning a sequence of :class:`RetrievedChunk` satisfies this
Protocol — including the L1 Rust-backed
:class:`kumbukumbu_rag.RAGService` (via its ``retrieve()`` adapter
method) and any custom user-side retriever.

This module exists so :mod:`kumbukumbu_rag.rag.pipeline` (L2) can
declare its retrieval dependency without importing either L1 or
LangChain — the Protocol IS the contract, and runtime backends can
be swapped without touching pipeline code.
"""

from __future__ import annotations

from typing import Optional, Protocol, Sequence, runtime_checkable

from .types import RetrievedChunk


@runtime_checkable
class Retriever(Protocol):
    """Minimal retrieval contract consumed by :class:`RAGPipeline`.

    Implementations:
      - L1 ``kumbukumbu_rag.RAGService`` (Rust core, lean, secure).
      - Any user-side adapter that conforms to this signature.

    Async by design — every interesting retrieval path (vector
    search, graph traversal, hybrid) is I/O-bound; forcing async
    avoids a sync/async split in downstream consumers.
    """

    async def retrieve(
        self,
        query: str,
        *,
        k: int = 5,
        filters: Optional[dict] = None,
    ) -> Sequence[RetrievedChunk]:
        """Retrieve up to ``k`` chunks matching *query*.

        ``filters`` is an opt-in metadata filter dict whose semantics
        are backend-specific. Backends that don't support filtering
        MUST ignore the parameter and document the limitation in
        their class docstring.
        """
        ...


__all__ = ["Retriever"]
