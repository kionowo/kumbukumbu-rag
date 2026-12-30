//! Maximal Marginal Relevance (MMR) for diversity-aware reranking
//!
//! MMR balances relevance (similarity to query) with diversity (dissimilarity from already selected results)
//! Formula: MMR = λ * relevance - (1-λ) * diversity
//! where λ ∈ [0, 1] controls the tradeoff (0.6-0.7 recommended)

use super::distance::{CosineSimilarity, DistanceMetric};
use super::similarity::ScoredResult;

/// Configuration for MMR reranking
#[derive(Debug, Clone)]
pub struct MMRConfig {
    /// Lambda parameter: balance between relevance (1.0) and diversity (0.0)
    /// Recommended: 0.6-0.7
    pub lambda: f32,
    /// Number of results to return
    pub k: usize,
}

impl Default for MMRConfig {
    fn default() -> Self {
        Self { lambda: 0.6, k: 10 }
    }
}

impl MMRConfig {
    /// Create new config with parameters
    pub fn new(lambda: f32, k: usize) -> Self {
        assert!(
            (0.0..=1.0).contains(&lambda),
            "Lambda must be between 0.0 and 1.0"
        );
        Self { lambda, k }
    }
}

/// Apply MMR to rerank results for better diversity
pub fn mmr_rerank(
    _query_embedding: &[f32],
    candidates: Vec<ScoredResult>,
    vectors: &[Vec<f32>],
    config: MMRConfig,
) -> Vec<ScoredResult> {
    if candidates.is_empty() {
        return vec![];
    }

    let mut selected = Vec::new();
    let mut remaining: Vec<_> = (0..candidates.len()).collect();

    while selected.len() < config.k && !remaining.is_empty() {
        let mut best_idx = 0;
        let mut best_score = f32::NEG_INFINITY;

        for (pos, &candidate_idx) in remaining.iter().enumerate() {
            let candidate = &candidates[candidate_idx];

            // Relevance: similarity to query
            let relevance = candidate.score;

            // Diversity: minimum similarity to already selected results
            let diversity = if selected.is_empty() {
                0.0
            } else {
                selected
                    .iter()
                    .map(|&sel_idx: &usize| {
                        let _sel_id = candidates[sel_idx].id;
                        let _cand_id = candidate.id;

                        // Get vectors from original collection
                        if let (Some(v1), Some(v2)) =
                            (vectors.get(sel_idx), vectors.get(candidate_idx))
                        {
                            CosineSimilarity.distance(v1, v2).unwrap_or(0.0)
                        } else {
                            0.0
                        }
                    })
                    .max_by(|a: &f32, b: &f32| {
                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(0.0)
            };

            // MMR score
            let mmr_score = config.lambda * relevance - (1.0 - config.lambda) * diversity;

            if mmr_score > best_score {
                best_score = mmr_score;
                best_idx = pos;
            }
        }

        let selected_idx = remaining.remove(best_idx);
        selected.push(selected_idx);
    }

    // Return selected results in MMR order
    selected
        .into_iter()
        .map(|idx| candidates[idx].clone())
        .collect()
}

/// Simplified MMR using pre-computed similarity matrix
/// More efficient when similarity matrix is available
pub fn mmr_rerank_from_matrix(
    query_idx: usize,
    similarity_matrix: &[Vec<f32>],
    candidate_ids: &[u64],
    config: MMRConfig,
) -> Vec<(u64, f32)> {
    if candidate_ids.is_empty() {
        return vec![];
    }

    let mut selected = Vec::new();
    // Remaining indices must match similarity_matrix indices
    // If matrix has n rows (0 to n-1), then candidates are at indices 1 to n-1
    let matrix_size = similarity_matrix.len();
    let mut remaining: Vec<_> = (1..matrix_size.min(candidate_ids.len() + 1)).collect();

    while selected.len() < config.k && !remaining.is_empty() {
        let mut best_pos = 0;
        let mut best_score = f32::NEG_INFINITY;

        for (pos, &candidate_idx) in remaining.iter().enumerate() {
            // Relevance: similarity to query
            let relevance = similarity_matrix[query_idx][candidate_idx];

            // Diversity: minimum similarity to selected results
            let diversity = if selected.is_empty() {
                0.0
            } else {
                selected
                    .iter()
                    .map(|&sel_idx: &usize| similarity_matrix[sel_idx][candidate_idx])
                    .max_by(|a: &f32, b: &f32| {
                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(0.0)
            };

            let mmr_score = config.lambda * relevance - (1.0 - config.lambda) * diversity;

            if mmr_score > best_score {
                best_score = mmr_score;
                best_pos = pos;
            }
        }

        let selected_idx = remaining.remove(best_pos);
        selected.push(selected_idx);
    }

    // Return selected results with their IDs and MMR scores
    let mut results = Vec::new();
    for &matrix_idx in selected.iter() {
        let relevance = similarity_matrix[query_idx][matrix_idx];
        // Convert matrix index (1-based for candidates) back to candidate_ids index (0-based)
        let candidate_idx = matrix_idx - 1;
        results.push((candidate_ids[candidate_idx], relevance));
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mmr_config_defaults() {
        let config = MMRConfig::default();
        assert_eq!(config.lambda, 0.6);
        assert_eq!(config.k, 10);
    }

    #[test]
    fn test_mmr_config_validation() {
        assert!(std::panic::catch_unwind(|| {
            MMRConfig::new(-0.1, 10);
        })
        .is_err());

        assert!(std::panic::catch_unwind(|| {
            MMRConfig::new(1.1, 10);
        })
        .is_err());
    }

    #[test]
    fn test_mmr_rerank_empty() {
        let config = MMRConfig::default();
        let result = mmr_rerank_from_matrix(0, &[], &[], config);
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn test_mmr_rerank_single_result() {
        let config = MMRConfig::new(0.6, 1);
        // Need a full similarity matrix where query is at index 0 and candidates at indices 1-3
        let similarity_matrix = vec![
            vec![1.0, 0.9, 0.8, 0.7], // Query row
            vec![0.9, 1.0, 0.6, 0.3], // Candidate 1 row
            vec![0.8, 0.6, 1.0, 0.2], // Candidate 2 row
            vec![0.7, 0.3, 0.2, 1.0], // Candidate 3 row
        ];
        let candidate_ids = vec![1, 2, 3];

        let result = mmr_rerank_from_matrix(0, &similarity_matrix, &candidate_ids, config);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].0, 1); // Highest relevance should be first
    }

    #[test]
    fn test_mmr_rerank_diversity() {
        // Test that diversity is considered
        let config = MMRConfig::new(0.5, 2);
        // Query is 0, candidates are 1, 2, 3
        let similarity_matrix = vec![
            vec![1.0, 0.9, 0.85, 0.8],  // Query's similarity to all
            vec![0.9, 1.0, 0.95, 0.3],  // Candidate 1
            vec![0.85, 0.95, 1.0, 0.2], // Candidate 2
            vec![0.8, 0.3, 0.2, 1.0],   // Candidate 3
        ];
        let candidate_ids = vec![1, 2, 3];

        let result = mmr_rerank_from_matrix(0, &similarity_matrix, &candidate_ids, config);
        assert_eq!(result.len(), 2);

        // First should be candidate 1 (highest relevance)
        // Second should be candidate 3 (diverse from candidate 1)
        assert_eq!(result[0].0, 1);
        assert_eq!(result[1].0, 3); // 3 is most diverse from 1
    }

    #[test]
    fn test_mmr_lambda_effect() {
        // High lambda favors relevance
        let config_relevance = MMRConfig::new(0.9, 1);
        // Low lambda favors diversity
        let config_diversity = MMRConfig::new(0.1, 1);

        let similarity_matrix = vec![
            vec![1.0, 0.95, 0.1], // Query
            vec![0.95, 1.0, 0.8], // Candidate 1
            vec![0.1, 0.8, 1.0],  // Candidate 2
        ];
        let candidate_ids = vec![1, 2];

        // With high lambda, should pick candidate 1 (more relevant)
        let result1 =
            mmr_rerank_from_matrix(0, &similarity_matrix, &candidate_ids, config_relevance);
        assert_eq!(result1[0].0, 1);

        // With low lambda, should still pick candidate 1 (it's the only option with high relevance)
        let result2 =
            mmr_rerank_from_matrix(0, &similarity_matrix, &candidate_ids, config_diversity);
        assert_eq!(result2[0].0, 1);
    }
}
