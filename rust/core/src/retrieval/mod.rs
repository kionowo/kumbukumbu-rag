//! Vector search and retrieval module for RAG systems
//!
//! Provides:
//! - Distance metrics (cosine, dot product, L2)
//! - Similarity search with multiple distance metrics
//! - MMR (Maximal Marginal Relevance) for diversity-aware reranking
//! - Support for pluggable vector store backends
//! - BM25 keyword search
//! - Hybrid search combining vector + keyword
//! - Reranking algorithms

pub mod bm25;
pub mod distance;
pub mod hybrid;
pub mod mmr;
pub mod onnx_reranker;
pub mod reranker;
pub mod similarity;
pub mod vectorstore;

// Re-export key types for convenience
pub use bm25::{BM25Index, BM25Result};
pub use distance::{
    normalize, CosineSimilarity, DistanceError, DistanceMetric, DotProduct, L2Distance,
    L2DistanceSquared,
};
pub use hybrid::{HybridResult, HybridSearch, HybridSearchConfig};
pub use mmr::{mmr_rerank, mmr_rerank_from_matrix, MMRConfig};
pub use onnx_reranker::{OnnxCrossEncoderConfig, OnnxCrossEncoderModel};
pub use reranker::{
    CrossEncoderModel, CrossEncoderReranker, NoOpReranker, RemoteReranker, Reranker,
};
pub use similarity::{higher_first, ScoredResult, SimilaritySearch};
pub use vectorstore::{
    collection_manifest_point_id, content_version, manifest_point_id, scope_key, scope_matches,
    stable_point_id, text_checksum, InMemoryVectorStore, Point, QdrantVectorStore,
    QdrantVectorStoreConfig, ScanOutcome, ScopeFilter, ScrollAllResult, VectorStore, KIND_CHUNK,
    KIND_COLMETA, KIND_DOCMETA,
};

/// Configuration for vector search operations
#[derive(Debug, Clone)]
pub struct VectorSearchConfig {
    /// Vector dimension
    pub dimension: usize,
    /// Distance metric: "cosine", "dot_product", "l2"
    pub metric: String,
    /// Number of results to return (default: 10)
    pub k: usize,
    /// MMR lambda parameter for diversity (0.0-1.0)
    pub mmr_lambda: Option<f32>,
}

impl VectorSearchConfig {
    /// Create new config
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension,
            metric: "cosine".to_string(),
            k: 10,
            mmr_lambda: None,
        }
    }

    /// Set metric
    pub fn with_metric(mut self, metric: &str) -> Self {
        self.metric = metric.to_string();
        self
    }

    /// Set number of results
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Enable MMR with given lambda
    pub fn with_mmr(mut self, lambda: f32) -> Self {
        assert!(
            (0.0..=1.0).contains(&lambda),
            "Lambda must be between 0.0 and 1.0"
        );
        self.mmr_lambda = Some(lambda);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_search_config() {
        let config = VectorSearchConfig::new(128)
            .with_metric("cosine")
            .with_k(5)
            .with_mmr(0.6);

        assert_eq!(config.dimension, 128);
        assert_eq!(config.metric, "cosine");
        assert_eq!(config.k, 5);
        assert_eq!(config.mmr_lambda, Some(0.6));
    }

    #[test]
    fn test_distance_metrics_available() {
        let cosine = CosineSimilarity;
        assert_eq!(cosine.name(), "cosine");

        let dot = DotProduct;
        assert_eq!(dot.name(), "dot_product");

        let l2 = L2Distance;
        assert_eq!(l2.name(), "l2");
    }

    #[test]
    fn test_similarity_search_integration() {
        let mut search = SimilaritySearch::new(2);
        search.upsert(1, vec![1.0, 0.0], None).unwrap();
        search.upsert(2, vec![0.0, 1.0], None).unwrap();

        let results = search.search(&[1.0, 0.0], 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 1);
    }

    #[test]
    fn test_mmr_integration() {
        let config = MMRConfig::new(0.6, 2);
        let similarity_matrix = vec![
            vec![1.0, 0.9, 0.1],
            vec![0.9, 1.0, 0.2],
            vec![0.1, 0.2, 1.0],
        ];
        let candidate_ids = vec![1, 2];

        let result = mmr_rerank_from_matrix(0, &similarity_matrix, &candidate_ids, config);
        assert!(!result.is_empty());
    }
}
