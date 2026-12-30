// The README is the crate documentation, so its example is compiled and run by
// `cargo test`.
#![doc = include_str!("../README.md")]

/// Error types and result handling for the RAG system.
///
/// Provides comprehensive error types with context for all RAG operations.
pub mod error;

/// Core data models and structures for the RAG system.
///
/// Contains the foundational types used throughout the RAG pipeline.
pub mod models;

/// Document chunking strategies for splitting documents into manageable pieces.
///
/// Supports multiple chunking strategies:
/// - **Fixed**: Split by fixed character count
/// - **Sentence**: Split on sentence boundaries
/// - **Paragraph**: Split on paragraph boundaries
/// - **Semantic**: Split based on semantic similarity
/// - **Hierarchical**: Multi-level semantic chunking
pub mod chunking;

/// Vector search and retrieval functionality for semantic search.
///
/// Implements similarity search with multiple distance metrics and advanced ranking:
/// - Distance metrics: cosine, dot product, L2, L2-squared
/// - Reranking: Maximum Marginal Relevance (MMR)
/// - Hybrid search: BM25 + vector similarity
/// - Multiple backends: in-memory, Qdrant
pub mod retrieval;

/// Embedding generation with multiple provider options.
///
/// Supports multiple embedding providers:
/// - Local ONNX models
/// - Remote services (OpenAI, Google, Mistral, Voyage, self-hosted servers)
/// - Caching wrapper for any provider
pub mod embeddings;

/// Multi-level caching system for performance optimization.
///
/// Implements a two-level cache architecture:
/// - **L1 LRU Cache**: Fast in-memory cache
/// - **L2 Redis Cache**: Distributed cache for scalability
/// - **Metrics**: Track cache performance and hit rates
pub mod cache;

/// Error types for the RAG system
///
/// See [`error`] module for detailed error handling.
pub use chunking::{
    build_chunker, validate_config, Chunker, FixedSizeChunker, HierarchicalChunker,
    ParagraphChunker, SemanticChunker, SentenceChunker,
};
/// Retrieval module - Semantic search and ranking
///
/// Supports:
/// - Multiple distance metrics (cosine, dot product, L2, L2-squared)
/// - Advanced reranking (Maximum Marginal Relevance)
/// - Hybrid search (BM25 + vector similarity)
/// - Multiple vector store backends (in-memory, Qdrant)
///
pub use embeddings::{
    space, CachedEmbeddingProvider, EmbeddingProvider, OnnxEmbeddingConfig, OnnxEmbeddingProvider,
    OpenAIEmbeddingConfig, OpenAIEmbeddingProvider, Prefixes, Protocol, Provider, Purpose,
    SpaceMismatch, SpaceVerdict,
};
pub use embeddings::{Backend, RetryConfig, Selection};
pub use error::{Error, Result};
/// Chunking module - Split documents into manageable pieces
///
/// Provides multiple chunking strategies:
/// - **Fixed**: Split by fixed character count
/// - **Sentence**: Split on sentence boundaries
/// - **Paragraph**: Split on paragraph boundaries
/// - **Semantic**: Split based on semantic similarity
/// - **Hierarchical**: Multi-level semantic chunking
///
/// See [`chunking`] module for detailed information.
pub use retrieval::{
    collection_manifest_point_id, content_version, manifest_point_id, mmr_rerank,
    mmr_rerank_from_matrix, scope_key, stable_point_id, text_checksum, BM25Index, CosineSimilarity,
    DistanceMetric, DotProduct, HybridSearch, HybridSearchConfig, InMemoryVectorStore, L2Distance,
    MMRConfig, Point, QdrantVectorStore, QdrantVectorStoreConfig, ScanOutcome, ScopeFilter,
    ScoredResult, ScrollAllResult, SimilaritySearch, VectorSearchConfig, VectorStore, KIND_CHUNK,
    KIND_COLMETA, KIND_DOCMETA,
};

pub use cache::{
    generate_cache_key, CacheLayer, CacheMetrics, CacheMetricsSnapshot, L1LruCache,
    MultiLevelCache, RedisCache,
};
/// Caching module - Multi-level performance optimization
///
/// Implements a two-level cache:
/// - **L1**: Fast in-memory LRU cache
/// - **L2**: Distributed Redis cache
/// - **Metrics**: Track cache hit rates and performance
///
/// Truncate a string to at most `max_chars` Unicode characters, appending "..."
/// if truncation occurred. This is safe for all UTF-8 inputs (no byte-index panics).
pub fn truncate_text(text: &str, max_chars: usize) -> String {
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }
    let truncated: String = text.chars().take(max_chars).collect();
    format!("{}...", truncated)
}

/// Library version
///
/// Automatically populated from `Cargo.toml` at compile time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version_exists() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_truncate_text_short_string() {
        assert_eq!(truncate_text("hello", 10), "hello");
    }

    #[test]
    fn test_truncate_text_exact_length() {
        assert_eq!(truncate_text("hello", 5), "hello");
    }

    #[test]
    fn test_truncate_text_long_string() {
        assert_eq!(truncate_text("hello world", 5), "hello...");
    }

    #[test]
    fn test_truncate_text_empty() {
        assert_eq!(truncate_text("", 5), "");
    }

    #[test]
    fn test_truncate_text_multibyte_cjk() {
        // CJK characters are 3 bytes each in UTF-8.
        let text = "\u{4F60}\u{597D}\u{4E16}\u{754C}"; // 你好世界
        assert_eq!(truncate_text(text, 2), "\u{4F60}\u{597D}...");
    }

    #[test]
    fn test_truncate_text_multibyte_emoji() {
        let text = "\u{1F600}\u{1F601}\u{1F602}"; // 😀😁😂
        assert_eq!(truncate_text(text, 2), "\u{1F600}\u{1F601}...");
    }

    #[test]
    fn test_truncate_text_mixed_ascii_and_multibyte() {
        let text = "ab\u{00E9}cd"; // abécd
        assert_eq!(truncate_text(text, 3), "ab\u{00E9}...");
    }
}
