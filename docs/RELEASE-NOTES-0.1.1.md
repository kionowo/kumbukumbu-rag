# kumbukumbu-rag 0.1.1

**Upgrade, whether you use the server, the Python package or the command line.**

## Server

Four defects of 0.1.0 touch your data:

- **A deleted text could still be found.** When one ingest request held two
  documents with the same id, both were stored and only the last could be
  deleted. The last one is now the only one stored, and what 0.1.0 left behind is
  removed when 0.1.1 starts on its Qdrant collection.
- **A tenant name with an accent was ignored**, and its documents went to the
  default tenant; an unreadable workspace name gave access to every workspace.
  Such a header is now refused. If your tenants have such names, look for their
  documents in `default_tenant`.
- **A server stopped during an ingest could refuse to start again.** 0.1.1 starts
  on the same Qdrant collection, with every document that was acknowledged. Send
  the interrupted ingest again.
- **A document could leave search while it was being replaced**, when the client
  gave up waiting, and come back only after a restart. The write is now carried
  through.

**A search result now carries the whole passage it found.** 0.1.0 cut it to 100
characters, too little to answer from. A passage is at most the `chunk_size` it was
ingested with, 256 characters by default; a document stored in one piece by
`POST /documents` is cut at 8192. If your client only shows previews, set
`KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS=100`.

Also:

- A reranker that fails is now an error, no longer results marked `reranked` with
  every score at 0. A failed search says why, in `error`.
- With Google Gemini or a remote reranker, a redirect is refused: it would have
  taken your key or your passages to another host.
- Metadata keys that start with `_`, which the server keeps for itself, are
  dropped.
- The server and the CLI report the version they were built with.
- Without `KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH`, the server only tries
  `./models/embedding`. The Docker images set the path: nothing changes there.

What the server stored needs no new ingestion.

## Python package

- **A replaced document was still found** with the in-memory store, the default.
- **The answer cache could mix two tenants** (batches, or a `:` in a name), and
  `RAGPipeline` went on answering from a document for up to a day after it was
  replaced or deleted. Neither happens any more. Delete the cache directory of 0.1.0
  (`data/rag/enterprise_cache`): its files are not read again.
- **The text was altered when cut into chunks**: "3.14" became "3 14". This is the
  default strategy: **ingest your documents again** to have them as written. The
  `hierarchical` strategy lost sentences longer than the limit, and `fixed` stopped
  on accented letters.
- **A failed or cancelled ingest** no longer damages the version in place.
- **Weaviate works**, with its v4 client; on a serverless Pinecone index a replaced
  document leaves.
- `RAGPipeline` gives the model whole passages, not their first 150 characters. Its
  prompts are longer: set `max_doc_chars=150` for those of 0.1.0.
- New: `await rag.delete("doc-1")`.

## Command line

**`search` now finds what answers the query.** In 0.1.0 its vectors were for
demonstration, and any query found any document. It uses the server's embedding
settings; without a model it matches words, and says so. A store made by 0.1.0 is
converted when it is opened. `--chunk-size` and `--overlap` are applied.

The [changelog](../CHANGELOG.md) has the rest.

Python 3.12, 3.13 and 3.14.
