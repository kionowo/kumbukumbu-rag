=====================================
Quick Start
=====================================

Installation
============

With Python 3.12, 3.13 or 3.14:

.. code-block:: bash

   pip install kumbukumbu-rag

From a clone, with a Rust toolchain:

.. code-block:: bash

   git clone https://github.com/kionowo/kumbukumbu-rag
   cd kumbukumbu-rag
   pip install .

Basic Usage
===========

Here's a complete, runnable example. It injects a dummy embedding backend so
the snippet does not require any remote API credentials:

.. code-block:: python

   import asyncio
   from typing import List, Sequence

   from kumbukumbu_rag import (
       RAGService, RAGServiceConfig, DocumentInput,
       VectorStoreBackend, VectorStoreConfig,
   )


   class DummyEmbeddingBackend:
       """Deterministic in-memory embedding backend (example only)."""

       def __init__(self, dims: int = 16) -> None:
           self._dims = dims

       @property
       def dims(self) -> int:
           return self._dims

       async def embed(self, texts: Sequence[str]) -> List[List[float]]:
           out: List[List[float]] = []
           for t in texts:
               vec = [0.0] * self._dims
               for i, ch in enumerate(t.encode("utf-8")):
                   vec[i % self._dims] += float(ch) / 255.0
               out.append(vec)
           return out


   async def main() -> None:
       backend = DummyEmbeddingBackend(dims=16)

       config = RAGServiceConfig(
           tenant_id="acme",
           app_id="docs",
           vectorstore=VectorStoreConfig(
               backend=VectorStoreBackend.IN_MEMORY,
               dimension=backend.dims,
               metric="cosine",
           ),
       )
       rag = RAGService(config, embedding_backend=backend)

       documents = [
           DocumentInput(
               id="doc-1",
               text="Kumbukumbu is a high-performance RAG system.",
               metadata={"source": "readme"},
           ),
           DocumentInput(
               id="doc-2",
               text="It uses Rust for performance and Python for ease of use.",
               metadata={"source": "readme"},
           ),
       ]

       await rag.ingest(documents)

       results = await rag.query("What is Kumbukumbu?", k=5)
       for result in results:
           print(f"Score: {result.score:.4f}")
           print(f"Text: {result.text}")
           print(f"Metadata: {result.metadata}\n")


   asyncio.run(main())

Configuration
=============

Customize behavior with configuration. ``tenant_id`` and ``app_id`` are
mandatory — :class:`RAGService` refuses to construct without them:

.. code-block:: python

   from kumbukumbu_rag import (
       RAGServiceConfig,
       ChunkingSettings,
       VectorStoreConfig,
       VectorStoreBackend,
       QueryConfig,
   )

   config = RAGServiceConfig(
       tenant_id="acme",
       app_id="docs",
       chunking=ChunkingSettings(
           strategy="semantic",           # fixed | sentence | paragraph | semantic | hierarchical
           max_chunk_size=800,
           similarity_threshold=0.7,
       ),
       vectorstore=VectorStoreConfig(
           backend=VectorStoreBackend.IN_MEMORY,
           dimension=1536,
           metric="cosine",               # cosine | euclidean | dot_product
       ),
       query=QueryConfig(
           default_k=10,
           score_threshold=None,
           enable_rerank=True,
       ),
   )

Common Operations
=================

Ingesting Documents
-------------------

.. code-block:: python

   # Single document
   await rag.ingest([
       DocumentInput(
           id="unique-id",
           text="Your document text here",
           metadata={"category": "example"},
       )
   ])

   # Batch ingest
   documents = [
       DocumentInput(id=f"doc-{i}", text=f"Content {i}")
       for i in range(100)
   ]
   await rag.ingest(documents)

Querying
--------

.. code-block:: python

   # Basic query (uses QueryConfig.default_k when k is omitted)
   results = await rag.query("search term", k=5)

   # With metadata filters (exact match, applied before the best k are taken)
   results = await rag.query(
       "search term",
       k=5,
       filters={"category": "example"},
   )

Replacing and Deleting
----------------------

.. code-block:: python

   # The same id: the previous text is not found any more
   await rag.ingest([DocumentInput(id="unique-id", text="The new text")])

   await rag.delete("unique-id")

Processing Results
------------------

.. code-block:: python

   results = await rag.query("query", k=5)

   for result in results:
       print(f"Document ID: {result.document_id}")
       print(f"Chunk ID: {result.chunk_id}")
       print(f"Score: {result.score}")
       print(f"Text: {result.text}")
       print(f"Metadata: {result.metadata}")

Next Steps
==========

- Explore :doc:`api/python` for module-level API documentation
- Explore :doc:`api/rust` for the Rust-side API

Troubleshooting
===============

**Import Error**: Make sure you've installed the package and it's in your Python path.

**Embedding Errors**: If you do not pass ``embedding_backend`` to ``RAGService``,
``EmbeddingConfig.api_key`` is mandatory — ``RAGService`` will raise
``RAGServiceError`` otherwise.

**Dimension Mismatch**: ``EmbeddingConfig.dims`` must equal
``VectorStoreConfig.dimension``; otherwise ``RAGService`` raises
``RAGServiceError`` during construction.
