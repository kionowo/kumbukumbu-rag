# kumbukumbu-rag 0.1.0

First public release.

- **Python API**: `RAGService` ingests documents, chunks and embeds them, and
  answers queries, isolated by tenant and application. Vector stores: in
  memory, Qdrant, Pinecone, Weaviate.
- **REST server** (`kumbukumbu-rag-server`): ingestion, search, documents and
  collections, stored in Qdrant or in memory. It refuses every protected
  request until a key is set.
- **CLI** (`kumbukumbu-rag`): ingest, search, benchmark, interactive mode.
- **Rust core** (`kumbukumbu-rag-core`): five chunking strategies, vector
  search, BM25, reciprocal rank fusion, MMR, cross-encoder reranking, LRU and
  Redis cache.
- **Embeddings**: local ONNX models by default; OpenAI, Google, Mistral,
  Voyage, or a self-hosted server.

Python 3.12, 3.13 and 3.14.
