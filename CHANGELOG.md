# Changelog

## [Unreleased]

## 0.1.1

- **Server: a search result carries its whole passage.** 0.1.0 cut it to 100
  characters, too little to answer from. `KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS` sets
  a limit; `100` restores the previews of 0.1.0.
- Server and CLI report the version they were built with.
- Server: without `KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH`, only `./models/embedding`
  is tried. A directory beside the checkout no longer is.

## 0.1.0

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
