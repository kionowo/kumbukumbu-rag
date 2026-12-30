# kumbukumbu-rag-core

The Rust core of [Kumbukumbu RAG](https://github.com/kionowo/kumbukumbu-rag): chunking, vector and keyword search,
rank fusion, reranking, caching. The CLI, the REST server and the Python
package are built on it.

- **Chunking**: fixed size, sentence, paragraph, semantic, hierarchical.
- **Search**: in memory or [Qdrant](https://qdrant.tech), BM25, and both
  combined by reciprocal rank fusion; MMR and cross-encoder reranking.
- **Embeddings**: local ONNX models or remote services, through
  [`kumbukumbu-embeddings`](https://crates.io/crates/kumbukumbu-embeddings).
- **Cache**: LRU in memory, Redis behind it.

```rust
use kumbukumbu_rag_core::{BM25Index, Chunker, InMemoryVectorStore, SentenceChunker, VectorStore};

# tokio::runtime::Runtime::new().unwrap().block_on(async {
let chunks = SentenceChunker::new(10, 40)?
    .chunk_text("Bread needs flour, water and salt. Rust has no garbage collector.")?;
assert!(!chunks.is_empty());

// Keyword search.
let mut index = BM25Index::new();
index.index_document(1, "Bread needs flour, water and salt.");
index.index_document(2, "rust has no garbage collector");
assert_eq!(index.search("flour", 1)[0].id, 1);

// Vector search. The vectors come from the embedding provider you choose.
let store = InMemoryVectorStore::new(3);
store.upsert(1, vec![1.0, 0.0, 0.0], None).await?;
store.upsert(2, vec![0.0, 1.0, 0.0], None).await?;
assert_eq!(store.search(&[0.9, 0.1, 0.0], 1).await?[0].id, 1);
# Ok::<(), kumbukumbu_rag_core::Error>(())
# }).unwrap();
```

## License

Apache License 2.0.
