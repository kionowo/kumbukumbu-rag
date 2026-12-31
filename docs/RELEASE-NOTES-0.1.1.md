# kumbukumbu-rag 0.1.1

**Upgrade if you run the server.** Four defects of 0.1.0 touch your data:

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

Stored documents need no new ingestion. The Python package is that of 0.1.0,
except for what it uses of the Rust core above.

Python 3.12, 3.13 and 3.14.
