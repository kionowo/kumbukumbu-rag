//! Integration tests for vector search retrieval module

use kumbukumbu_rag_core::{
    mmr_rerank_from_matrix, CosineSimilarity, DistanceMetric, DotProduct, L2Distance, MMRConfig,
    SimilaritySearch, VectorSearchConfig,
};

#[test]
fn test_similarity_search_basic() {
    let mut search = SimilaritySearch::new(3);
    search.upsert(1, vec![1.0, 0.0, 0.0], None).unwrap();
    search.upsert(2, vec![0.9, 0.1, 0.0], None).unwrap();
    search.upsert(3, vec![0.0, 1.0, 0.0], None).unwrap();

    let results = search.search(&[1.0, 0.0, 0.0], 2);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, 1);
    assert!(results[0].score > results[1].score);
}

#[test]
fn test_cosine_vs_dot_product() {
    let cosine = CosineSimilarity;
    let dot = DotProduct;

    let v1 = vec![1.0, 0.0, 0.0];
    let v2 = vec![2.0, 0.0, 0.0];

    let cosine_result = cosine.distance(&v1, &v2).unwrap();
    let dot_result = dot.distance(&v1, &v2).unwrap();

    // Cosine should be 1.0 (same direction)
    assert!((cosine_result - 1.0).abs() < 1e-6);
    // Dot product should be 2.0
    assert!((dot_result - 2.0).abs() < 1e-6);
}

#[test]
fn test_l2_distance() {
    let l2 = L2Distance;
    let a = vec![0.0, 0.0, 0.0];
    let b = vec![3.0, 4.0, 0.0];

    let result = l2.distance(&a, &b).unwrap();
    // Should be 5.0 (3-4-5 triangle)
    assert!((result - 5.0).abs() < 1e-6);
}

#[test]
fn test_batch_search() {
    let mut search = SimilaritySearch::new(2);
    search.upsert(1, vec![1.0, 0.0], None).unwrap();
    search.upsert(2, vec![0.0, 1.0], None).unwrap();
    search.upsert(3, vec![0.7, 0.7], None).unwrap();

    let queries = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.7, 0.7]];
    let results = search.batch_search(queries, 2);

    assert_eq!(results.len(), 3);
    assert_eq!(results[0][0].id, 1);
    assert_eq!(results[1][0].id, 2);
    assert_eq!(results[2][0].id, 3);
}

#[test]
fn test_mmr_diversity() {
    // Test MMR diversity: should prefer diverse results
    let config = MMRConfig::new(0.5, 2);

    // Query: index 0
    // Similar docs: 1 and 2 both have high query similarity
    // But they're very similar to each other
    let similarity_matrix = vec![
        vec![1.0, 0.95, 0.90], // Query similarity
        vec![0.95, 1.0, 0.95], // Candidate 1
        vec![0.90, 0.95, 1.0], // Candidate 2
    ];
    let candidate_ids = vec![1, 2];

    let result = mmr_rerank_from_matrix(0, &similarity_matrix, &candidate_ids, config);
    assert_eq!(result.len(), 2);
    // Both should be selected since k=2
    assert!(result.iter().any(|(id, _)| *id == 1));
    assert!(result.iter().any(|(id, _)| *id == 2));
}

#[test]
fn test_mmr_relevance_preference() {
    // With high lambda, MMR should prefer relevance over diversity
    let config = MMRConfig::new(0.9, 1);

    let similarity_matrix = vec![
        vec![1.0, 0.95, 0.1], // Query
        vec![0.95, 1.0, 0.2], // Candidate 1 (high relevance, diverse)
        vec![0.1, 0.2, 1.0],  // Candidate 2 (low relevance)
    ];
    let candidate_ids = vec![1, 2];

    let result = mmr_rerank_from_matrix(0, &similarity_matrix, &candidate_ids, config);
    assert_eq!(result[0].0, 1); // Should select candidate 1 (most relevant)
}

#[test]
fn test_vector_config_builder() {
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
fn test_similarity_search_threshold() {
    let mut search = SimilaritySearch::new(2);
    search.upsert(1, vec![1.0, 0.0], None).unwrap();
    search.upsert(2, vec![0.5, 0.5], None).unwrap();
    search.upsert(3, vec![0.0, 1.0], None).unwrap();

    // Search with threshold
    let results = search.search_with_threshold(&[1.0, 0.0], 10, Some(0.5));

    // Results should include vectors with similarity >= 0.5
    assert!(!results.is_empty());
    for result in &results {
        assert!(result.score >= 0.5);
    }
}

#[test]
fn test_similarity_search_with_metadata() {
    let mut search = SimilaritySearch::new(2);
    let meta1 = serde_json::json!({"text": "document1", "id": "doc1"});
    let meta2 = serde_json::json!({"text": "document2", "id": "doc2"});

    search
        .upsert(1, vec![1.0, 0.0], Some(meta1.clone()))
        .unwrap();
    search
        .upsert(2, vec![0.0, 1.0], Some(meta2.clone()))
        .unwrap();

    let results = search.search(&[1.0, 0.0], 2);
    assert_eq!(results[0].payload.as_ref().unwrap()["text"], "document1");
    assert_eq!(results[1].payload.as_ref().unwrap()["text"], "document2");
}

#[test]
fn test_empty_search() {
    let search = SimilaritySearch::new(2);
    let results = search.search(&[1.0, 0.0], 10);
    assert_eq!(results.len(), 0);
}

#[test]
fn test_dimension_validation() {
    let cosine = CosineSimilarity;
    let result = cosine.distance(&[1.0, 0.0], &[1.0, 0.0, 0.0]);
    assert!(result.is_err());
}

#[test]
fn test_vector_normalization() {
    use kumbukumbu_rag_core::retrieval::normalize;

    let mut vec = vec![3.0, 4.0];
    normalize::normalize_l2(&mut vec).unwrap();

    // After normalization, should be unit length
    let norm = normalize::l2_norm(&vec).unwrap();
    assert!((norm - 1.0).abs() < 1e-6);
}

#[test]
fn test_large_vector_collection() {
    let mut search = SimilaritySearch::new(128);

    // Add many vectors
    for i in 0..1000 {
        let mut vec = vec![0.0; 128];
        vec[i % 128] = 1.0;
        search.upsert(i as u64, vec, None).unwrap();
    }

    assert_eq!(search.len(), 1000);

    // Search should still work efficiently
    let mut query = vec![0.0; 128];
    query[0] = 1.0;
    let results = search.search(&query, 10);
    assert!(results.len() <= 10);
}

#[test]
fn test_all_identical_vectors() {
    let mut search = SimilaritySearch::new(3);
    let vec = vec![1.0, 0.0, 0.0];

    search.upsert(1, vec.clone(), None).unwrap();
    search.upsert(2, vec.clone(), None).unwrap();
    search.upsert(3, vec.clone(), None).unwrap();

    let results = search.search(&vec, 3);
    assert_eq!(results.len(), 3);

    // All should have same score (perfect match)
    for result in &results {
        assert!((result.score - 1.0).abs() < 1e-6);
    }
}

#[test]
fn test_orthogonal_vectors() {
    let mut search = SimilaritySearch::new(3);
    search.upsert(1, vec![1.0, 0.0, 0.0], None).unwrap();
    search.upsert(2, vec![0.0, 1.0, 0.0], None).unwrap();
    search.upsert(3, vec![0.0, 0.0, 1.0], None).unwrap();

    let results = search.search(&[1.0, 0.0, 0.0], 3);
    assert_eq!(results.len(), 3);

    // First should be exact match
    assert!((results[0].score - 1.0).abs() < 1e-6);

    // Others should be orthogonal (score ~0)
    for result in &results[1..3] {
        assert!(result.score.abs() < 1e-6);
    }
}
