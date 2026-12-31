# Changelog

## [Unreleased]

## 0.1.1

Security and data:

- Server: **two documents with one id in the same ingest request** were both
  stored; the first stayed in search after the document was deleted, and kept the
  server from starting again. The last one is stored, as if they had
  come in two requests. Chunks left behind by 0.1.0 are removed at start.
- Server: **a tenant, application or workspace header that is not ASCII** is
  refused (400). It was taken for absent: the documents went to the default tenant,
  and a workspace opened all of them.
- Server: **stopped during an ingest, it starts again.** 0.1.0 took the chunks
  already written for an old format it could not read, and refused to start.
- Server: a client that leaves while a document is being replaced (a timeout is
  enough) no longer makes it disappear from search until a restart.
- Server: metadata keys that start with `_` are dropped. They were never given
  back, and `_collection` could pass for the document's own.
- Google Gemini embeddings and remote reranking do not follow a redirect, which
  would have taken the key or the passages to another host.

Search:

- Server: **a search result carries its whole passage.** 0.1.0 cut it to 100
  characters, too little to answer from. A document stored in one piece is cut at
  8192. `KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS` sets the limit; `100` restores the
  previews of 0.1.0.
- A reranker that fails is an error. The server answered `reranked: true` with
  every score at 0. In the core, `Reranker::try_rerank` says why, and `rerank`
  keeps the scores the results came with.
- A search that fails says why, in `error`.

Also:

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
