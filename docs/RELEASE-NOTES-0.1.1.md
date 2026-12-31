# kumbukumbu-rag 0.1.1

**A search result now carries the whole passage it found.** The server of 0.1.0
cut it to 100 characters, too little to answer from. A passage is at most the
`chunk_size` it was ingested with, 256 characters by default, so answers grow with
the `k` and the `chunk_size` you chose. If your client only shows previews, set
`KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS=100`.

Also:

- The server and the CLI report the version they were built with.
- Without `KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH`, the server only tries
  `./models/embedding`. The Docker images set the path: nothing changes there.

Stored documents need no new ingestion. The Python package and the Rust core are
those of 0.1.0.

Python 3.12, 3.13 and 3.14.
