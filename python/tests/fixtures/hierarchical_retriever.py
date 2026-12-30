"""HierarchicalRetriever built atop HierarchyBuilder output.

Provides a simple interface expected by tests, selecting chunks from a
specific section or falling back to all chunks.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, List, Optional

from langchain_core.documents import Document
from pydantic import BaseModel

from tests.fixtures.hierarchical_chunk import HierarchicalChunk, HierarchyLevel
from tests.fixtures.hierarchy_builder import HierarchyBuilder

logger = logging.getLogger(__name__)


class RetrievalMode(str):
    """Simple retrieval modes expected by tests."""

    SUMMARY = "summary"
    DETAILED = "detailed"
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"


class HierarchicalRetriever(BaseModel):
    """Retrieve chunks from a built hierarchy or a backing vectorstore."""

    builder: HierarchyBuilder = HierarchyBuilder()
    vectorstore: Any | None = None

    def build(self, document_id: str, lines: Iterable[str]) -> List[HierarchicalChunk]:
        return self.builder.build(document_id=document_id, lines=lines)

    def invoke(self, query: str, chunks: List[HierarchicalChunk] | None = None, k: int = 4) -> List[Document]:
        # Default behavior: if vectorstore exists, delegate, else use chunks
        if self.vectorstore is not None:
            try:
                return self.vectorstore.similarity_search(query, k=k)
            except Exception as e:
                logger.warning("Vector store search failed, falling back to chunks: %s", e)
        chunks = chunks or []
        chosen_section: Optional[str] = None
        for c in chunks:
            if c.hierarchy_level == HierarchyLevel.SECTION and c.content.lower() in query.lower():
                chosen_section = c.section_id
                break
        texts: List[str] = []
        for c in chunks:
            if c.hierarchy_level == HierarchyLevel.CHUNK and (chosen_section is None or c.section_id == chosen_section):
                texts.append(c.content)
        return [Document(page_content=t, metadata={"section_id": chosen_section}) for t in texts][:k]

    def retrieve(
        self,
        query: str,
        mode: str | RetrievalMode = "summary",
        chunks: List[HierarchicalChunk] | None = None,
        k: int = 4,
    ) -> List[Document]:
        mode_val = (mode.value if isinstance(mode, RetrievalMode) else str(mode or "")).lower()
        if mode_val == RetrievalMode.DETAILED:
            return self._retrieve_detailed(query, chunks, k)
        if mode_val == RetrievalMode.ZOOM_IN:
            return self._retrieve_zoom_in(query, chunks, k)
        if mode_val == RetrievalMode.ZOOM_OUT:
            return self._retrieve_zoom_out(query, chunks, k)
        return self._retrieve_summaries(query, chunks, k)

    def _retrieve_summaries(self, query: str, chunks: List[HierarchicalChunk] | None, k: int) -> List[Document]:
        return self.invoke(query, chunks, k)

    def _retrieve_detailed(self, query: str, chunks: List[HierarchicalChunk] | None, k: int) -> List[Document]:
        docs = self.invoke(query, chunks, k * 2)
        return docs[:k]

    def _retrieve_zoom_in(self, query: str, chunks: List[HierarchicalChunk] | None, k: int) -> List[Document]:
        return self.invoke(f"{query} details", chunks, k)

    def _retrieve_zoom_out(self, query: str, chunks: List[HierarchicalChunk] | None, k: int) -> List[Document]:
        return self.invoke(f"{query} overview", chunks, k)

    def get_hierarchy_path(self, chunk_id: str, chunks: List[HierarchicalChunk]) -> List[str]:
        """Return a naive path list for tests."""
        for c in chunks:
            if c.chunk_id == chunk_id:
                return [c.parent_id or "root", c.chunk_id]
        return []
