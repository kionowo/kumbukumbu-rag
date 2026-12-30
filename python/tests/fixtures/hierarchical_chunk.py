"""Hierarchical chunk data models for hierarchical RAG.

Implements a lightweight structure used by hierarchy_builder and
hierarchical_retriever. Designed to satisfy unit tests and provide a
clear extension point for richer hierarchy logic later.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class HierarchyLevel(str, Enum):
    """Enumerates the hierarchy levels used by hierarchical RAG."""

    DOCUMENT = "document"
    SECTION = "section"
    CHUNK = "chunk"


class HierarchyConfig(BaseModel):
    """Configuration for hierarchy detection and building.

    Attributes:
        detect_markdown_headers: Whether to treat '#', '##', etc. as sections.
        detect_all_caps_sections: Whether ALL-CAPS lines are treated as sections.
    """

    detect_markdown_headers: bool = Field(default=True)
    detect_all_caps_sections: bool = Field(default=True)


class HierarchicalChunk(BaseModel):
    """Represents a chunk with hierarchical metadata.

    Attributes:
        chunk_id: Stable ID for this chunk.
        content: The text content of the chunk.
        hierarchy_level: The hierarchy level of this chunk.
        parent_id: Optional parent chunk ID.
        section_id: Optional section ID grouping this chunk.
        document_id: Optional original document ID.
    """

    chunk_id: str
    content: str
    hierarchy_level: HierarchyLevel
    parent_id: Optional[str] = None
    section_id: Optional[str] = None
    document_id: Optional[str] = None

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Convert this model to a metadata dictionary used on Documents.

        Returns:
            A dict suitable for storing in langchain Document.metadata.
        """
        return {
            "chunk_id": self.chunk_id,
            "hierarchy_level": self.hierarchy_level.value,
            "parent_id": self.parent_id,
            "section_id": self.section_id,
            "document_id": self.document_id,
        }
