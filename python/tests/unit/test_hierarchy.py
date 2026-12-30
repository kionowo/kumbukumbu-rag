"""Unit tests for hierarchical chunk, hierarchy builder, and hierarchical retriever."""

from tests.fixtures.hierarchical_chunk import (
    HierarchicalChunk,
    HierarchyConfig,
    HierarchyLevel,
)
from tests.fixtures.hierarchy_builder import HierarchyBuilder


class TestHierarchyLevel:
    def test_values(self):
        assert HierarchyLevel.DOCUMENT == "document"
        assert HierarchyLevel.SECTION == "section"
        assert HierarchyLevel.CHUNK == "chunk"


class TestHierarchyConfig:
    def test_defaults(self):
        config = HierarchyConfig()
        assert config.detect_markdown_headers is True
        assert config.detect_all_caps_sections is True

    def test_custom(self):
        config = HierarchyConfig(detect_markdown_headers=False, detect_all_caps_sections=False)
        assert config.detect_markdown_headers is False


class TestHierarchicalChunk:
    def test_creation(self):
        chunk = HierarchicalChunk(
            chunk_id="c1",
            content="Hello world",
            hierarchy_level=HierarchyLevel.CHUNK,
            parent_id="doc_1",
            section_id="sec_1",
            document_id="doc_1",
        )
        assert chunk.chunk_id == "c1"
        assert chunk.content == "Hello world"
        assert chunk.hierarchy_level == HierarchyLevel.CHUNK

    def test_to_metadata_dict(self):
        chunk = HierarchicalChunk(
            chunk_id="c1",
            content="Text",
            hierarchy_level=HierarchyLevel.SECTION,
            parent_id="p1",
            section_id="s1",
            document_id="d1",
        )
        md = chunk.to_metadata_dict()
        assert md["chunk_id"] == "c1"
        assert md["hierarchy_level"] == "section"
        assert md["parent_id"] == "p1"
        assert md["section_id"] == "s1"
        assert md["document_id"] == "d1"

    def test_optional_fields(self):
        chunk = HierarchicalChunk(
            chunk_id="c1",
            content="Text",
            hierarchy_level=HierarchyLevel.DOCUMENT,
        )
        assert chunk.parent_id is None
        assert chunk.section_id is None
        assert chunk.document_id is None


class TestHierarchyBuilder:
    def test_build_simple(self):
        builder = HierarchyBuilder()
        lines = ["Line 1", "Line 2", "Line 3"]
        chunks = builder.build("doc_1", lines)
        # First should be document-level
        assert chunks[0].hierarchy_level == HierarchyLevel.DOCUMENT
        assert chunks[0].document_id == "doc_1"
        # Rest should be chunk-level
        for c in chunks[1:]:
            assert c.hierarchy_level == HierarchyLevel.CHUNK

    def test_build_with_markdown_headers(self):
        builder = HierarchyBuilder()
        lines = ["# Introduction", "Some text", "## Details", "More text"]
        chunks = builder.build("doc_1", lines)
        levels = [c.hierarchy_level for c in chunks]
        assert HierarchyLevel.SECTION in levels

    def test_build_with_allcaps_sections(self):
        builder = HierarchyBuilder()
        lines = ["INTRODUCTION", "Some text", "CONCLUSION", "Final text"]
        chunks = builder.build("doc_1", lines)
        levels = [c.hierarchy_level for c in chunks]
        assert HierarchyLevel.SECTION in levels

    def test_build_disabled_headers(self):
        config = HierarchyConfig(detect_markdown_headers=False, detect_all_caps_sections=False)
        builder = HierarchyBuilder(config=config)
        lines = ["# Title", "HEADER", "text"]
        chunks = builder.build("doc_1", lines)
        # Without detection, all should be chunks (except doc node)
        for c in chunks[1:]:
            assert c.hierarchy_level == HierarchyLevel.CHUNK

    def test_parent_ids(self):
        builder = HierarchyBuilder()
        lines = ["# Section 1", "Text 1", "Text 2", "# Section 2", "Text 3"]
        chunks = builder.build("doc_1", lines)
        doc_id = chunks[0].chunk_id
        # Section chunks should have doc as parent
        sections = [c for c in chunks if c.hierarchy_level == HierarchyLevel.SECTION]
        for s in sections:
            assert s.parent_id == doc_id
        # Regular chunks after a section should reference that section
        chunk_after_section = chunks[2]  # "Text 1"
        assert chunk_after_section.section_id is not None

    def test_empty_lines(self):
        builder = HierarchyBuilder()
        chunks = builder.build("doc_1", [])
        assert len(chunks) == 1  # Just the document node

    def test_short_allcaps_ignored(self):
        builder = HierarchyBuilder()
        lines = ["AB", "Regular text"]  # "AB" is too short (< 3 chars)
        chunks = builder.build("doc_1", lines)
        for c in chunks[1:]:
            assert c.hierarchy_level == HierarchyLevel.CHUNK


class TestHierarchicalRetriever:
    def test_retrieval_mode(self):
        from tests.fixtures.hierarchical_retriever import RetrievalMode

        assert RetrievalMode.SUMMARY == "summary"
        assert RetrievalMode.DETAILED == "detailed"
        assert RetrievalMode.ZOOM_IN == "zoom_in"
        assert RetrievalMode.ZOOM_OUT == "zoom_out"

    def test_retriever_build(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        chunks = retriever.build("doc_1", ["# Section", "Chunk 1", "Chunk 2"])
        assert len(chunks) > 0

    def test_invoke_no_vectorstore(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        chunks = retriever.build("doc_1", ["# Section", "Chunk 1", "Chunk 2"])
        docs = retriever.invoke("Section", chunks=chunks)
        assert isinstance(docs, list)

    def test_invoke_empty_chunks(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        docs = retriever.invoke("query", chunks=[])
        assert docs == []

    def test_retrieve_summary_mode(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        chunks = retriever.build("doc_1", ["Text 1", "Text 2"])
        docs = retriever.retrieve("query", mode="summary", chunks=chunks)
        assert isinstance(docs, list)

    def test_retrieve_detailed_mode(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        chunks = retriever.build("doc_1", ["Text 1", "Text 2"])
        docs = retriever.retrieve("query", mode="detailed", chunks=chunks)
        assert isinstance(docs, list)

    def test_retrieve_zoom_in_mode(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        chunks = retriever.build("doc_1", ["Text 1", "Text 2"])
        docs = retriever.retrieve("query", mode="zoom_in", chunks=chunks)
        assert isinstance(docs, list)

    def test_retrieve_zoom_out_mode(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        chunks = retriever.build("doc_1", ["Text 1", "Text 2"])
        docs = retriever.retrieve("query", mode="zoom_out", chunks=chunks)
        assert isinstance(docs, list)

    def test_get_hierarchy_path(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        builder = HierarchyBuilder()
        chunks = builder.build("doc_1", ["# Section", "Chunk text"])
        retriever = HierarchicalRetriever()
        chunk_node = [c for c in chunks if c.hierarchy_level == HierarchyLevel.CHUNK][0]
        path = retriever.get_hierarchy_path(chunk_node.chunk_id, chunks)
        assert isinstance(path, list)
        assert len(path) > 0

    def test_get_hierarchy_path_missing(self):
        from tests.fixtures.hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever()
        path = retriever.get_hierarchy_path("nonexistent", [])
        assert path == []
