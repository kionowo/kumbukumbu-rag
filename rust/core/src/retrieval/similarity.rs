//! In-memory similarity search engine with support for multiple distance metrics

use super::distance::{
    CosineSimilarity, DistanceMetric, DotProduct, L2Distance, L2DistanceSquared,
};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct ScoredResult {
    /// Document ID
    pub id: u64,
    /// Similarity score (higher is better for all metrics).
    /// For L2 and L2-squared, this is the **negated** distance so that higher is better.
    pub score: f32,
    /// Optional payload/metadata
    pub payload: Option<serde_json::Value>,
}

/// Orders two scores, the higher one first and a NaN last. A vector holding an
/// infinite value scores NaN, and a sort whose comparison takes NaN for equal to
/// everything may panic.
pub fn higher_first(a: f32, b: f32) -> std::cmp::Ordering {
    b.partial_cmp(&a)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// In-memory vector store for similarity search
pub struct SimilaritySearch {
    vectors: HashMap<u64, Vec<f32>>,
    payloads: HashMap<u64, serde_json::Value>,
    dimension: usize,
    metric: String,
}

impl SimilaritySearch {
    /// Create a new similarity search engine
    pub fn new(dimension: usize) -> Self {
        Self {
            vectors: HashMap::new(),
            payloads: HashMap::new(),
            dimension,
            metric: "cosine".to_string(),
        }
    }

    /// Create with specific metric
    pub fn with_metric(dimension: usize, metric: &str) -> Self {
        Self {
            vectors: HashMap::new(),
            payloads: HashMap::new(),
            dimension,
            metric: metric.to_string(),
        }
    }

    /// Insert or update a vector with optional payload
    pub fn upsert(
        &mut self,
        id: u64,
        vector: Vec<f32>,
        payload: Option<serde_json::Value>,
    ) -> crate::Result<()> {
        if vector.len() != self.dimension {
            return Err(crate::Error::from("Vector dimension mismatch"));
        }
        self.vectors.insert(id, vector);
        match payload {
            Some(p) => self.payloads.insert(id, p),
            None => self.payloads.remove(&id),
        };
        Ok(())
    }

    /// Remove a vector
    pub fn delete(&mut self, id: u64) {
        self.vectors.remove(&id);
        self.payloads.remove(&id);
    }

    /// Get number of vectors
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Search for similar vectors
    pub fn search(&self, query: &[f32], k: usize) -> Vec<ScoredResult> {
        self.search_with_threshold(query, k, None)
    }

    /// Search with optional score threshold
    pub fn search_with_threshold(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
    ) -> Vec<ScoredResult> {
        if query.len() != self.dimension {
            return vec![];
        }

        let mut results = Vec::new();

        // Calculate scores for all vectors
        for (&id, vector) in &self.vectors {
            let score = match self.metric.as_str() {
                "cosine" => CosineSimilarity.distance(query, vector).unwrap_or(-1.0),
                "dot_product" => DotProduct.distance(query, vector).unwrap_or(0.0),
                "l2" => {
                    // For L2, negate so higher scores mean closer
                    -L2Distance.distance(query, vector).unwrap_or(f32::MAX)
                }
                "l2_squared" => {
                    // Use squared L2 distance without sqrt, still negated for higher-is-better.
                    -L2DistanceSquared
                        .distance(query, vector)
                        .unwrap_or(f32::MAX)
                }
                _ => continue,
            };

            // Apply threshold if set
            if let Some(thresh) = threshold {
                if score < thresh {
                    continue;
                }
            }

            let payload = self.payloads.get(&id).cloned();
            results.push(ScoredResult { id, score, payload });
        }

        // Sort by score descending
        results.sort_by(|a, b| higher_first(a.score, b.score).then(a.id.cmp(&b.id)));
        results.truncate(k);
        results
    }

    /// Batch search multiple queries
    pub fn batch_search(&self, queries: Vec<Vec<f32>>, k: usize) -> Vec<Vec<ScoredResult>> {
        queries.iter().map(|q| self.search(q, k)).collect()
    }

    /// Get vector by ID
    pub fn get(&self, id: u64) -> Option<&Vec<f32>> {
        self.vectors.get(&id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_similarity_search_cosine() {
        let mut search = SimilaritySearch::new(3);
        search.upsert(1, vec![1.0, 0.0, 0.0], None).unwrap();
        search.upsert(2, vec![0.9, 0.1, 0.0], None).unwrap();
        search.upsert(3, vec![0.0, 1.0, 0.0], None).unwrap();

        let results = search.search(&[1.0, 0.0, 0.0], 2);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, 1); // Exact match should be first
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn test_similarity_search_with_payload() {
        let mut search = SimilaritySearch::new(2);
        let payload1 = serde_json::json!({"text": "hello"});
        search
            .upsert(1, vec![1.0, 0.0], Some(payload1.clone()))
            .unwrap();

        let results = search.search(&[1.0, 0.0], 1);
        assert_eq!(results[0].payload.clone().unwrap(), payload1);
    }

    #[test]
    fn test_similarity_search_empty() {
        let search = SimilaritySearch::new(2);
        let results = search.search(&[1.0, 0.0], 10);
        assert_eq!(results.len(), 0);
    }

    #[test]
    fn test_batch_search() {
        let mut search = SimilaritySearch::new(2);
        search.upsert(1, vec![1.0, 0.0], None).unwrap();
        search.upsert(2, vec![0.0, 1.0], None).unwrap();

        let queries = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let results = search.batch_search(queries, 1);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0][0].id, 1);
        assert_eq!(results[1][0].id, 2);
    }

    #[test]
    fn test_upsert_delete() {
        let mut search = SimilaritySearch::new(2);
        search.upsert(1, vec![1.0, 0.0], None).unwrap();
        assert_eq!(search.len(), 1);

        search.delete(1);
        assert_eq!(search.len(), 0);
    }

    #[test]
    fn test_similarity_search_l2_metric() {
        let mut search = SimilaritySearch::with_metric(2, "l2");
        search.upsert(1, vec![1.0, 0.0], None).unwrap();
        search.upsert(2, vec![0.0, 1.0], None).unwrap();

        let results = search.search(&[1.0, 0.0], 2);
        assert_eq!(results[0].id, 1);
        // L2-based scores are negative distances, so best match has highest (least negative) score.
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn test_similarity_search_l2_squared_metric() {
        let mut search = SimilaritySearch::with_metric(2, "l2_squared");
        search.upsert(1, vec![1.0, 0.0], None).unwrap();
        search.upsert(2, vec![0.0, 1.0], None).unwrap();

        let results = search.search(&[1.0, 0.0], 2);
        assert_eq!(results[0].id, 1);
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn test_upsert_dimension_mismatch_returns_error() {
        let mut search = SimilaritySearch::new(3);
        let result = search.upsert(1, vec![1.0, 0.0], None);
        assert!(result.is_err());
    }
}
