"""GraphRetriever — test-only fixture.

Minimal implementation that satisfies the unit tests under
``tests/unit/test_rag_graph_retriever.py`` and the
``TestGraphRetrieverBranches`` class in ``test_branch_coverage.py``.
It does NOT hit vector stores and is NOT a production retriever —
the production implementation lives at the package root in
``kumbukumbu_rag.graph_retriever`` (multi-backend NetworkX / Neo4j /
in-memory plugin).

Previously located at ``kumbukumbu_rag.rag.graph_retriever``.
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel

from kumbukumbu_rag.rag.knowledge_graph import Entity, KnowledgeGraph

try:
    from langchain_core.documents import Document  # type: ignore
except Exception:  # pragma: no cover

    class Document:  # type: ignore
        def __init__(self, page_content: str, metadata: dict | None = None):
            self.page_content = page_content
            self.metadata = metadata or {}


class GraphRetriever(BaseModel):
    """Retrieves neighboring entity information as Documents."""

    graph: KnowledgeGraph

    def invoke(self, query: str) -> List[Document]:  # mimic LC retriever API
        # Find entities whose name contains the query
        matches: List[Entity] = self.graph.query(query)
        docs: List[Document] = []
        for ent in matches:
            # Summarize neighbors into document content
            neighbors = self.graph.get_neighbors(ent.id)
            neighbor_names = ", ".join(n.name for n, _ in neighbors)
            content = f"Entity: {ent.name}\nNeighbors: {neighbor_names}".strip()
            docs.append(Document(page_content=content, metadata={"entity_id": ent.id}))
        return docs
