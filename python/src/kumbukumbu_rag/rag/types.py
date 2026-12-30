"""Shared retrieval types for the kumbukumbu-rag package.

Lives in ``rag/`` so both the L1 (Rust-backed) and L2 (LangChain
pipeline) layers can depend on a common projection without one
importing the other. The single canonical type is
:class:`RetrievedChunk` — the minimal shape every retrieval call
returns.

Both layers currently expose richer per-layer types (L1's
``QueryResult`` and LangChain's ``Document``); :class:`RetrievedChunk`
is the projection they agree on for cross-layer wiring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieval hit, projected to the cross-layer shape.

    Fields:
        id: Stable identifier for the underlying chunk / document.
            For L1 this is the integer vector-store row id rendered as
            a string; for LangChain ``Document`` adapters it's
            typically ``metadata.get("id")`` or a content hash.
        text: The chunk text content.
        score: Similarity / relevance score in ``[0.0, 1.0]``. Higher
            is better. Backends that don't expose a score should
            return ``0.0`` rather than make one up.
        metadata: Free-form per-chunk metadata (source, domain,
            timestamps, …). Producers MUST NOT mutate this dict after
            construction.
    """

    id: str
    text: str
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


__all__ = ["RetrievedChunk"]
