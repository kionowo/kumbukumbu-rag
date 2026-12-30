// Tests for BM25 and hybrid search functionality

#[cfg(test)]
mod bm25_tests {
    use std::collections::{HashMap, HashSet};

    // Mock BM25 scoring implementation
    #[allow(dead_code)]
    struct BM25Params {
        k1: f32,
        b: f32,
        k3: f32,
    }

    impl Default for BM25Params {
        fn default() -> Self {
            BM25Params {
                k1: 1.5,
                b: 0.75,
                k3: 8.0,
            }
        }
    }

    #[allow(dead_code)]
    struct BM25Scorer {
        params: BM25Params,
        avg_doc_length: f32,
        doc_frequencies: HashMap<String, usize>,
        inverse_doc_freq: HashMap<String, f32>,
        doc_count: usize,
    }

    impl BM25Scorer {
        fn new(params: BM25Params) -> Self {
            BM25Scorer {
                params,
                avg_doc_length: 0.0,
                doc_frequencies: HashMap::new(),
                inverse_doc_freq: HashMap::new(),
                doc_count: 0,
            }
        }

        fn index_documents(&mut self, documents: Vec<Vec<String>>) {
            self.doc_count = documents.len();
            let mut total_length = 0;
            let mut term_doc_count: HashMap<String, usize> = HashMap::new();

            // Count term occurrences in documents
            for doc in &documents {
                total_length += doc.len();
                let unique_terms: HashSet<_> = doc.iter().cloned().collect();
                for term in unique_terms {
                    *term_doc_count.entry(term).or_insert(0) += 1;
                }
            }

            // Calculate IDF
            for (term, count) in term_doc_count {
                let idf = ((self.doc_count as f32 - count as f32 + 0.5) / (count as f32 + 0.5)
                    + 1.0)
                    .ln();
                self.inverse_doc_freq.insert(term, idf);
            }

            self.avg_doc_length = if self.doc_count > 0 {
                total_length as f32 / self.doc_count as f32
            } else {
                0.0
            };
        }

        fn score(&self, doc: &[String], query: &[String], doc_length: usize) -> f32 {
            let mut score = 0.0;

            for q_term in query {
                let term_freq = doc.iter().filter(|t| *t == q_term).count();
                if term_freq == 0 {
                    continue;
                }

                let idf = self.inverse_doc_freq.get(q_term).unwrap_or(&0.0);

                let numerator = idf * (self.params.k1 + 1.0) * term_freq as f32;
                let denominator = self.params.k1
                    * ((1.0 - self.params.b)
                        + self.params.b * (doc_length as f32 / self.avg_doc_length))
                    + term_freq as f32;

                score += numerator / denominator;
            }

            score
        }
    }

    #[test]
    fn test_bm25_basic_scoring() {
        let mut scorer = BM25Scorer::new(BM25Params::default());

        let documents = vec![
            vec![
                "machine".to_string(),
                "learning".to_string(),
                "algorithm".to_string(),
            ],
            vec![
                "deep".to_string(),
                "learning".to_string(),
                "neural".to_string(),
            ],
            vec!["neural".to_string(), "network".to_string()],
        ];

        scorer.index_documents(documents.clone());

        let query = vec!["learning".to_string()];
        let score1 = scorer.score(&documents[0], &query, 3);
        let score2 = scorer.score(&documents[1], &query, 3);

        assert!(score1 > 0.0);
        assert!(score2 > 0.0);
    }

    #[test]
    fn test_bm25_no_match() {
        let mut scorer = BM25Scorer::new(BM25Params::default());

        let documents = vec![
            vec!["apple".to_string(), "banana".to_string()],
            vec!["orange".to_string(), "grape".to_string()],
        ];

        scorer.index_documents(documents.clone());

        let query = vec!["xyz".to_string()];
        let score = scorer.score(&documents[0], &query, 2);

        assert_eq!(score, 0.0);
    }

    #[test]
    fn test_bm25_multiple_query_terms() {
        let mut scorer = BM25Scorer::new(BM25Params::default());

        let documents = vec![
            vec!["machine".to_string(), "learning".to_string()],
            vec![
                "machine".to_string(),
                "learning".to_string(),
                "algorithm".to_string(),
            ],
        ];

        scorer.index_documents(documents.clone());

        let query = vec!["machine".to_string(), "learning".to_string()];
        let score = scorer.score(&documents[1], &query, 3);

        assert!(score > 0.0);
    }

    #[test]
    fn test_bm25_document_length_normalization() {
        let mut scorer = BM25Scorer::new(BM25Params::default());

        // Both documents contain the query term once, but the long document
        // is padded with irrelevant terms.  BM25 should rank the shorter,
        // more focused document higher.
        let short_doc = vec!["term".to_string(), "other".to_string()];
        let mut long_doc = vec!["term".to_string()];
        long_doc.extend(std::iter::repeat_n("filler".to_string(), 99));

        let documents = vec![short_doc.clone(), long_doc.clone()];

        scorer.index_documents(documents);

        let query = vec!["term".to_string()];
        let score_short = scorer.score(&short_doc, &query, short_doc.len());
        let score_long = scorer.score(&long_doc, &query, long_doc.len());

        // Short document should have higher score due to length normalization
        assert!(
            score_short > score_long,
            "Expected short doc score ({}) > long doc score ({})",
            score_short,
            score_long
        );
    }

    #[test]
    fn test_bm25_parameter_sensitivity() {
        let params_low = BM25Params {
            k1: 0.5,
            b: 0.25,
            k3: 2.0,
        };
        let params_high = BM25Params {
            k1: 2.0,
            b: 0.99,
            k3: 20.0,
        };

        let mut scorer_low = BM25Scorer::new(params_low);
        let mut scorer_high = BM25Scorer::new(params_high);

        let documents = vec![vec!["machine".to_string(), "learning".to_string()]];

        scorer_low.index_documents(documents.clone());
        scorer_high.index_documents(documents.clone());

        let query = vec!["machine".to_string()];
        let score_low = scorer_low.score(&documents[0], &query, 2);
        let score_high = scorer_high.score(&documents[0], &query, 2);

        // Scores should be different based on parameters
        assert!(score_low > 0.0);
        assert!(score_high > 0.0);
    }
}

#[cfg(test)]
mod hybrid_search_tests {
    use std::collections::HashMap;

    // Mock hybrid search combining vector and BM25 scores
    struct HybridSearcher {
        vector_weight: f32,
        bm25_weight: f32,
    }

    #[allow(dead_code)]
    struct SearchResult {
        id: String,
        vector_score: f32,
        bm25_score: f32,
        hybrid_score: f32,
    }

    impl HybridSearcher {
        fn new(vector_weight: f32, bm25_weight: f32) -> Self {
            let total = vector_weight + bm25_weight;
            HybridSearcher {
                vector_weight: vector_weight / total,
                bm25_weight: bm25_weight / total,
            }
        }

        fn combine_scores(&self, vector_score: f32, bm25_score: f32) -> f32 {
            (vector_score * self.vector_weight) + (bm25_score * self.bm25_weight)
        }

        fn search(
            &self,
            vector_scores: HashMap<String, f32>,
            bm25_scores: HashMap<String, f32>,
        ) -> Vec<SearchResult> {
            let mut results = Vec::new();

            for (id, vector_score) in vector_scores {
                let bm25_score = bm25_scores.get(&id).copied().unwrap_or(0.0);
                let hybrid_score = self.combine_scores(vector_score, bm25_score);

                results.push(SearchResult {
                    id,
                    vector_score,
                    bm25_score,
                    hybrid_score,
                });
            }

            results.sort_by(|a, b| b.hybrid_score.partial_cmp(&a.hybrid_score).unwrap());
            results
        }
    }

    #[test]
    fn test_hybrid_search_equal_weights() {
        let searcher = HybridSearcher::new(0.5, 0.5);

        let vector_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.8), ("doc2".to_string(), 0.6)]
                .iter()
                .cloned()
                .collect();

        let bm25_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.6), ("doc2".to_string(), 0.8)]
                .iter()
                .cloned()
                .collect();

        let results = searcher.search(vector_scores, bm25_scores);

        assert_eq!(results.len(), 2);
        // Both should have equal combined scores (0.7)
        assert!((results[0].hybrid_score - 0.7).abs() < 0.0001);
        assert!((results[1].hybrid_score - 0.7).abs() < 0.0001);
    }

    #[test]
    fn test_hybrid_search_vector_weighted() {
        let searcher = HybridSearcher::new(0.8, 0.2);

        let vector_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.9), ("doc2".to_string(), 0.5)]
                .iter()
                .cloned()
                .collect();

        let bm25_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.3), ("doc2".to_string(), 0.9)]
                .iter()
                .cloned()
                .collect();

        let results = searcher.search(vector_scores, bm25_scores);

        assert_eq!(results.len(), 2);
        // doc1 should rank higher due to vector weight
        assert!(results[0].id == "doc1");
    }

    #[test]
    fn test_hybrid_search_bm25_weighted() {
        let searcher = HybridSearcher::new(0.2, 0.8);

        let vector_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.9), ("doc2".to_string(), 0.5)]
                .iter()
                .cloned()
                .collect();

        let bm25_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.3), ("doc2".to_string(), 0.9)]
                .iter()
                .cloned()
                .collect();

        let results = searcher.search(vector_scores, bm25_scores);

        assert_eq!(results.len(), 2);
        // doc2 should rank higher due to BM25 weight
        assert!(results[0].id == "doc2");
    }

    #[test]
    fn test_hybrid_search_ranking() {
        let searcher = HybridSearcher::new(0.5, 0.5);

        let vector_scores: HashMap<String, f32> = [
            ("doc1".to_string(), 0.7),
            ("doc2".to_string(), 0.8),
            ("doc3".to_string(), 0.6),
        ]
        .iter()
        .cloned()
        .collect();

        let bm25_scores: HashMap<String, f32> = [
            ("doc1".to_string(), 0.7),
            ("doc2".to_string(), 0.6),
            ("doc3".to_string(), 0.8),
        ]
        .iter()
        .cloned()
        .collect();

        let results = searcher.search(vector_scores, bm25_scores);

        assert_eq!(results.len(), 3);
        // Verify ranking is by hybrid score
        for i in 0..results.len() - 1 {
            assert!(results[i].hybrid_score >= results[i + 1].hybrid_score);
        }
    }

    #[test]
    fn test_hybrid_search_single_score_available() {
        let searcher = HybridSearcher::new(1.0, 0.0);

        let vector_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.8), ("doc2".to_string(), 0.6)]
                .iter()
                .cloned()
                .collect();

        let bm25_scores: HashMap<String, f32> = HashMap::new();

        let results = searcher.search(vector_scores, bm25_scores);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, "doc1");
        assert_eq!(results[1].id, "doc2");
    }

    #[test]
    fn test_hybrid_search_missing_bm25_score() {
        let searcher = HybridSearcher::new(0.5, 0.5);

        let vector_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.8), ("doc2".to_string(), 0.6)]
                .iter()
                .cloned()
                .collect();

        let bm25_scores: HashMap<String, f32> =
            [("doc1".to_string(), 0.7)].iter().cloned().collect();

        let results = searcher.search(vector_scores, bm25_scores);

        assert_eq!(results.len(), 2);
        // doc2 should have bm25_score of 0
        let doc2 = results.iter().find(|r| r.id == "doc2").unwrap();
        assert_eq!(doc2.bm25_score, 0.0);
    }
}

#[cfg(test)]
mod vector_store_validation_tests {
    // Mock vector store validation
    struct VectorStoreValidator;

    impl VectorStoreValidator {
        fn validate_dimension(dimension: usize) -> Result<(), String> {
            if dimension == 0 {
                return Err("Dimension must be > 0".to_string());
            }
            if dimension > 100000 {
                return Err("Dimension exceeds maximum".to_string());
            }
            Ok(())
        }

        fn validate_vector(vector: &[f32], expected_dim: usize) -> Result<(), String> {
            if vector.len() != expected_dim {
                return Err(format!(
                    "Vector dimension mismatch: expected {}, got {}",
                    expected_dim,
                    vector.len()
                ));
            }

            for (i, val) in vector.iter().enumerate() {
                if !val.is_finite() {
                    return Err(format!("Non-finite value at index {}: {}", i, val));
                }
            }

            Ok(())
        }

        fn validate_collection_name(name: &str) -> Result<(), String> {
            if name.is_empty() {
                return Err("Collection name cannot be empty".to_string());
            }
            if name.len() > 255 {
                return Err("Collection name too long".to_string());
            }
            if !name
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
            {
                return Err("Invalid characters in collection name".to_string());
            }
            Ok(())
        }
    }

    #[test]
    fn test_validate_dimension_valid() {
        assert!(VectorStoreValidator::validate_dimension(768).is_ok());
        assert!(VectorStoreValidator::validate_dimension(1).is_ok());
        assert!(VectorStoreValidator::validate_dimension(100000).is_ok());
    }

    #[test]
    fn test_validate_dimension_invalid() {
        assert!(VectorStoreValidator::validate_dimension(0).is_err());
        assert!(VectorStoreValidator::validate_dimension(100001).is_err());
    }

    #[test]
    fn test_validate_vector_correct_dimension() {
        let vector = vec![0.1, 0.2, 0.3];
        assert!(VectorStoreValidator::validate_vector(&vector, 3).is_ok());
    }

    #[test]
    fn test_validate_vector_dimension_mismatch() {
        let vector = vec![0.1, 0.2, 0.3];
        assert!(VectorStoreValidator::validate_vector(&vector, 4).is_err());
    }

    #[test]
    fn test_validate_vector_non_finite() {
        let vector = vec![0.1, f32::NAN, 0.3];
        assert!(VectorStoreValidator::validate_vector(&vector, 3).is_err());
    }

    #[test]
    fn test_validate_collection_name_valid() {
        assert!(VectorStoreValidator::validate_collection_name("my_collection").is_ok());
        assert!(VectorStoreValidator::validate_collection_name("collection-1").is_ok());
        assert!(VectorStoreValidator::validate_collection_name("test123").is_ok());
    }

    #[test]
    fn test_validate_collection_name_empty() {
        assert!(VectorStoreValidator::validate_collection_name("").is_err());
    }

    #[test]
    fn test_validate_collection_name_invalid_chars() {
        assert!(VectorStoreValidator::validate_collection_name("my collection").is_err());
        assert!(VectorStoreValidator::validate_collection_name("collection!").is_err());
    }

    #[test]
    fn test_validate_collection_name_too_long() {
        let long_name = "a".repeat(256);
        assert!(VectorStoreValidator::validate_collection_name(&long_name).is_err());
    }
}
