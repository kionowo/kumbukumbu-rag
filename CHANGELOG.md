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

Python package:

- **A document ingested again left its previous text in search**, with the
  in-memory store, which is the default. It is replaced, as with Qdrant.
- **The answer cache could give a tenant another tenant's answers**: with
  `cache_batch`, or when a `:` in one tenant's or application's name made two scopes
  one. Its files are now the tenant's own and readable by their owner only, and
  clearing a cache clears that tenant's alone.
- **An answer is dropped when its corpus changes.** `RAGPipeline` gave the text of a
  replaced or deleted document for up to a day.
- An ingest that fails or is cancelled leaves the version in place whole. Ingesting
  the same text again removed a part of it when that failed. Half of the new
  version is no longer left beside it.
- **Weaviate works**, with the v4 client. The adapter was written for the v3 one,
  and never gave a result back.
- Pinecone: replacing a document removes the old one on a serverless index, and
  metadata may hold nested values. `pinecone_environment` is no longer asked for.
- `metric="euclidean"` works in memory, and gives the nearest first on every store.
- `RAGPipeline` gives the model whole passages (`max_doc_chars`, 4000), not their
  first 150 characters.
- New: `RAGService.delete`, `RAGService.close`; extras `qdrant`, `weaviate`, `neo4j`.
- An emptied document leaves search. An embedding service that answers nothing is
  an error; the document was left out without a word.
- In memory, filters are applied before the best `k` are taken, whatever the size
  of the store.
- The semantic cache takes an `embedder`, and tells two questions apart by their
  numbers and negations. Without one it never matched anything.
- `init_domain_folders` refuses a domain that is not a folder name: with `force`, it
  could delete any directory.
- Neo4j: `scope` keeps a tenant to its own nodes; labels are quoted.
- API keys are left out of `repr`.

Chunking, in the core and the Python package (the server cuts by itself, and is
not concerned):

- **A chunk is the text as it was written.** The sentence, semantic and hierarchical
  strategies dropped punctuation: "3.14" became "3 14". Ingest again to
  repair what was stored.
- The hierarchical one lost a sentence longer than `max_chunk_size`.
- The fixed one stopped on an accented letter when there was an overlap.
- No chunk exceeds `max_chunk_size`, and sizes are characters, not bytes.

Command line:

- **`search` finds what answers.** Its vectors were for demonstration, and any query
  found any document. It uses the server's embedding settings, or matches
  words without a model, and says so.
- `ingest` applies `--chunk-size` and `--overlap`, and replaces a file ingested
  again. A file that is not text no longer loses the others.

Rust core:

- Redis cache: an entry set without a TTL ends with the default one in memory too;
  one read from Redis is not kept longer than there; a TTL under a second is
  accepted; a wildcard in the prefix means itself when clearing.
- Qdrant with the `l2` metric gives the nearest first.
- An infinite value in a vector no longer stops a search.

Also:

- A remote embedding server that answers a batch in another order no longer gives a
  text another text's vector.
- The benchmark script comparing Rust and Python chunking is gone: it measured
  nothing and printed figures written in it.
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
