//! Hybrid search combining vector similarity and BM25 keyword search
//!
//! Uses Reciprocal Rank Fusion (RRF) to combine results from both vector and keyword search.
//! Formula: RRF(d) = Σ (1 / (k + rank(d)))
//! where k=60 is the standard constant, and rank is 1-indexed

use super::bm25::{BM25Index, BM25Result};
use super::similarity::ScoredResult;
use std::collections::HashMap;

/// Hybrid search configuration
#[derive(Debug, Clone)]
pub struct HybridSearchConfig {
    /// Weight for vector search results [0, 1]
    pub vector_weight: f32,
    /// Weight for BM25 results [0, 1]
    pub keyword_weight: f32,
    /// RRF constant (default 60)
    pub rrf_k: u32,
}

impl Default for HybridSearchConfig {
    fn default() -> Self {
        Self {
            vector_weight: 0.6,
            keyword_weight: 0.4,
            rrf_k: 60,
        }
    }
}

impl HybridSearchConfig {
    /// Create new config
    pub fn new(vector_weight: f32, keyword_weight: f32) -> Self {
        assert!(
            (0.0..=1.0).contains(&vector_weight),
            "vector_weight must be [0, 1]"
        );
        assert!(
            (0.0..=1.0).contains(&keyword_weight),
            "keyword_weight must be [0, 1]"
        );

        Self {
            vector_weight,
            keyword_weight,
            rrf_k: 60,
        }
    }

    /// Set RRF constant
    pub fn with_rrf_k(mut self, k: u32) -> Self {
        self.rrf_k = k;
        self
    }
}

/// Result of hybrid search
#[derive(Debug, Clone)]
pub struct HybridResult {
    /// Document ID
    pub id: u64,
    /// Combined hybrid score [0, 1]
    pub score: f32,
    /// Vector similarity score
    pub vector_score: Option<f32>,
    /// BM25 keyword score
    pub keyword_score: Option<f32>,
    /// Document text (from BM25)
    pub text: Option<String>,
}

/// Hybrid search combining vector and keyword search
pub struct HybridSearch {
    /// BM25 index for keyword search
    bm25: BM25Index,
    /// Config for hybrid search
    config: HybridSearchConfig,
}

impl HybridSearch {
    /// Create new hybrid search engine
    pub fn new(config: HybridSearchConfig) -> Self {
        Self {
            bm25: BM25Index::new(),
            config,
        }
    }

    /// Index a document for BM25 keyword search
    pub fn index_document(&mut self, id: u64, text: &str) {
        self.bm25.index_document(id, text);
    }

    /// Remove a document from BM25 index
    pub fn remove_document(&mut self, id: u64) {
        self.bm25.remove_document(id);
    }

    /// Hybrid search combining vector and keyword results
    pub fn search(
        &self,
        query_text: &str,
        vector_results: Vec<ScoredResult>,
        k: usize,
    ) -> Vec<HybridResult> {
        // Get BM25 keyword results
        let keyword_results = self.bm25.search(query_text, k * 2); // Fetch more for fusion

        // Normalize and fuse results
        self.fuse_results(vector_results, keyword_results, k)
    }

    /// Fuse vector and keyword results using RRF
    fn fuse_results(
        &self,
        vector_results: Vec<ScoredResult>,
        keyword_results: Vec<BM25Result>,
        k: usize,
    ) -> Vec<HybridResult> {
        let mut fused_scores: HashMap<u64, HybridResult> = HashMap::new();

        let rrf_k = self.config.rrf_k as f32;

        // Add vector search results (with ranks)
        for (rank, result) in vector_results.iter().enumerate() {
            let rrf_score = 1.0 / (rrf_k + (rank as f32 + 1.0));
            let weighted_score = rrf_score * self.config.vector_weight;

            fused_scores.insert(
                result.id,
                HybridResult {
                    id: result.id,
                    score: weighted_score,
                    vector_score: Some(result.score),
                    keyword_score: None,
                    text: None,
                },
            );
        }

        // Add/merge BM25 keyword results
        for (rank, result) in keyword_results.iter().enumerate() {
            let rrf_score = 1.0 / (rrf_k + (rank as f32 + 1.0));
            let weighted_score = rrf_score * self.config.keyword_weight;

            fused_scores
                .entry(result.id)
                .and_modify(|h| {
                    h.score += weighted_score;
                    h.keyword_score = Some(result.score);
                    if h.text.is_none() {
                        h.text = Some(result.text.clone());
                    }
                })
                .or_insert_with(|| HybridResult {
                    id: result.id,
                    score: weighted_score,
                    vector_score: None,
                    keyword_score: Some(result.score),
                    text: Some(result.text.clone()),
                });
        }

        // Sort by combined score and return top k
        let mut results: Vec<_> = fused_scores.into_values().collect();
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(k);
        results
    }

    /// Get BM25 index document count
    pub fn doc_count(&self) -> u32 {
        self.bm25.doc_count()
    }

    /// Clear all indexed documents
    pub fn clear(&mut self) {
        self.bm25.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hybrid_search_config() {
        let config = HybridSearchConfig::new(0.6, 0.4);
        assert_eq!(config.vector_weight, 0.6);
        assert_eq!(config.keyword_weight, 0.4);
        assert_eq!(config.rrf_k, 60);
    }

    #[test]
    fn test_hybrid_search_basic() {
        let config = HybridSearchConfig::new(0.6, 0.4);
        let mut hybrid = HybridSearch::new(config);

        hybrid.index_document(1, "machine learning algorithms");
        hybrid.index_document(2, "deep learning neural networks");

        assert_eq!(hybrid.doc_count(), 2);
    }

    #[test]
    fn test_hybrid_search_fusion() {
        let config = HybridSearchConfig::new(0.5, 0.5);
        let mut hybrid = HybridSearch::new(config);

        hybrid.index_document(1, "the quick brown fox");
        hybrid.index_document(2, "the lazy dog");

        // Simulate vector results
        let vector_results = vec![
            ScoredResult {
                id: 1,
                score: 0.95,
                payload: None,
            },
            ScoredResult {
                id: 2,
                score: 0.3,
                payload: None,
            },
        ];

        let results = hybrid.search("quick brown", vector_results, 2);
        assert!(!results.is_empty());

        // First result should be ID 1 (highest combined score)
        assert_eq!(results[0].id, 1);
        assert!(results[0].vector_score.is_some());
    }

    #[test]
    fn test_hybrid_search_empty_vector_results() {
        let config = HybridSearchConfig::new(0.5, 0.5);
        let mut hybrid = HybridSearch::new(config);

        hybrid.index_document(1, "test document");

        // Debug: verify document is indexed
        assert_eq!(hybrid.doc_count(), 1, "Document should be indexed");

        let results = hybrid.search("test", vec![], 1);

        // Should still return BM25 results
        assert!(
            !results.is_empty(),
            "Should have results from BM25 search. Got {} results",
            results.len()
        );
        assert_eq!(results[0].id, 1);
        assert!(results[0].keyword_score.is_some());
        assert!(results[0].vector_score.is_none());
    }

    #[test]
    fn test_hybrid_search_remove_document() {
        let config = HybridSearchConfig::new(0.5, 0.5);
        let mut hybrid = HybridSearch::new(config);

        hybrid.index_document(1, "test");
        assert_eq!(hybrid.doc_count(), 1);

        hybrid.remove_document(1);
        assert_eq!(hybrid.doc_count(), 0);
    }

    #[test]
    fn test_hybrid_search_clear() {
        let config = HybridSearchConfig::new(0.5, 0.5);
        let mut hybrid = HybridSearch::new(config);

        hybrid.index_document(1, "test");
        hybrid.index_document(2, "test");

        hybrid.clear();
        assert_eq!(hybrid.doc_count(), 0);
    }

    #[test]
    fn test_hybrid_weight_validation() {
        assert!(std::panic::catch_unwind(|| {
            HybridSearchConfig::new(-0.1, 0.5);
        })
        .is_err());

        assert!(std::panic::catch_unwind(|| {
            HybridSearchConfig::new(0.5, 1.1);
        })
        .is_err());
    }
}
