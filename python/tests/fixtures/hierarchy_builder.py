"""Simple hierarchy builder for hierarchical RAG.

Creates HierarchicalChunk objects by applying basic section detection
heuristics. The goal is to satisfy unit tests expecting a predictable
structure, while keeping the implementation straightforward.
"""

from __future__ import annotations

from typing import Iterable, List

from pydantic import BaseModel

from tests.fixtures.hierarchical_chunk import HierarchicalChunk, HierarchyConfig, HierarchyLevel


class HierarchyBuilder(BaseModel):
    """Builds a minimal hierarchy from plain text chunks.

    Methods are synchronous for simplicity; callers may wrap with asyncio
    if needed. This builder uses simple heuristics:
      - Markdown headers '#' and '##' mark sections when enabled.
      - ALL-CAPS lines can also mark sections when enabled.
    """

    config: HierarchyConfig = HierarchyConfig()

    def build(self, document_id: str, lines: Iterable[str]) -> List[HierarchicalChunk]:
        """Build a hierarchy from lines of text.

        Args:
            document_id: Stable ID for the source document.
            lines: Iterable of text lines.

        Returns:
            List of HierarchicalChunk ordered as encountered.
        """
        chunks: List[HierarchicalChunk] = []
        current_section_id: str | None = None
        section_counter = 0
        chunk_counter = 0

        # Add a document-level node
        doc_chunk = HierarchicalChunk(
            chunk_id=f"{document_id}_doc",
            content="",
            hierarchy_level=HierarchyLevel.DOCUMENT,
            parent_id=None,
            section_id=None,
            document_id=document_id,
        )
        chunks.append(doc_chunk)

        for raw in lines:
            line = (raw or "").rstrip("\n")

            is_md_header = self.config.detect_markdown_headers and (line.startswith("# ") or line.startswith("## "))
            is_all_caps = self.config.detect_all_caps_sections and (line.isupper() and 3 <= len(line) <= 120)

            if is_md_header or is_all_caps:
                section_counter += 1
                current_section_id = f"{document_id}_sec_{section_counter}"
                chunks.append(
                    HierarchicalChunk(
                        chunk_id=current_section_id,
                        content=line,
                        hierarchy_level=HierarchyLevel.SECTION,
                        parent_id=doc_chunk.chunk_id,
                        section_id=current_section_id,
                        document_id=document_id,
                    )
                )
                continue

            chunk_counter += 1
            chunks.append(
                HierarchicalChunk(
                    chunk_id=f"{document_id}_chunk_{chunk_counter}",
                    content=line,
                    hierarchy_level=HierarchyLevel.CHUNK,
                    parent_id=current_section_id or doc_chunk.chunk_id,
                    section_id=current_section_id,
                    document_id=document_id,
                )
            )

        return chunks
