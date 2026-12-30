//! Reranking algorithms for improving search result relevance
//!
//! Supports:
//! - Cross-encoder reranking (local models)
//! - Remote reranking (API-based)
//! - Custom reranking logic

use super::similarity::ScoredResult;

use serde::{Deserialize, Serialize};

/// Trait for reranking search results
pub trait Reranker: Send + Sync {
    /// Rerank results based on query
    fn rerank(&self, query: &str, results: Vec<ScoredResult>) -> Vec<ScoredResult>;

    /// Name of the reranker
    fn name(&self) -> &str;
}

/// Trait for cross-encoder models that score (query, text) pairs.
pub trait CrossEncoderModel: Send + Sync {
    fn score(&self, query: &str, text: &str) -> crate::Result<f32>;

    /// Score every (query, text) pair in one call.
    ///
    /// The default loops over [`score`](Self::score); batched backends
    /// (ONNX) override it to run a single padded inference pass.
    fn score_batch(&self, query: &str, texts: &[&str]) -> crate::Result<Vec<f32>> {
        texts.iter().map(|t| self.score(query, t)).collect()
    }
}

/// Cross-encoder reranker that delegates scoring to a provided model implementation.
pub struct CrossEncoderReranker {
    model_name: String,
    backend: Box<dyn CrossEncoderModel>,
}

impl std::fmt::Debug for CrossEncoderReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrossEncoderReranker")
            .field("model_name", &self.model_name)
            .field("backend", &"<dyn CrossEncoderModel>")
            .finish()
    }
}

impl CrossEncoderReranker {
    /// Create new cross-encoder reranker with a concrete model backend.
    pub fn new(model_name: &str, backend: Box<dyn CrossEncoderModel>) -> Self {
        Self {
            model_name: model_name.to_string(),
            backend,
        }
    }
}

impl Reranker for CrossEncoderReranker {
    fn rerank(&self, query: &str, mut results: Vec<ScoredResult>) -> Vec<ScoredResult> {
        // Batch the scorable results through ONE model call (results without
        // a text payload keep their vector score, as before). Texts are
        // copied out so the scores can be written back without aliasing.
        let scorable: Vec<(usize, String)> = results
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                r.payload
                    .as_ref()
                    .and_then(|p| p.get("text").and_then(|t| t.as_str()))
                    .map(|t| (i, t.to_string()))
            })
            .collect();

        if !scorable.is_empty() {
            let texts: Vec<&str> = scorable.iter().map(|(_, t)| t.as_str()).collect();
            if let Ok(scores) = self.backend.score_batch(query, &texts) {
                if scores.len() == scorable.len() {
                    for ((i, _), score) in scorable.iter().zip(scores) {
                        results[*i].score = score;
                    }
                }
            }
        }

        // Re-sort by new scores
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results
    }

    fn name(&self) -> &str {
        &self.model_name
    }
}

/// Remote reranker using HTTP API
#[derive(Debug, Clone)]
pub struct RemoteReranker {
    api_url: String,
    api_key: Option<String>,
}

impl RemoteReranker {
    /// Create new remote reranker
    pub fn new(api_url: &str) -> Self {
        Self {
            api_url: api_url.to_string(),
            api_key: None,
        }
    }

    /// Set API key for authentication
    pub fn with_api_key(mut self, key: &str) -> Self {
        self.api_key = Some(key.to_string());
        self
    }

    /// Perform an HTTP call to the configured API.
    ///
    /// The expected API contract is:
    /// POST { api_url }
    ///   { "query": "...", "documents": ["...", "..."] }
    /// -> { "scores": [f32, f32, ...] }
    fn call_api(&self, query: &str, texts: &[&str]) -> Vec<f32> {
        // For tests and offline usage, support a special mock scheme that does not
        // perform any real network calls.
        if self.api_url.starts_with("mock://") {
            return texts
                .iter()
                .map(|text| {
                    let q = query.to_lowercase();
                    let t = text.to_lowercase();
                    if t.contains(&q) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
        }

        #[derive(Serialize)]
        struct RequestBody<'a> {
            query: &'a str,
            documents: Vec<&'a str>,
        }

        #[derive(Deserialize)]
        struct ResponseBody {
            scores: Vec<f32>,
        }

        let client = reqwest::blocking::Client::new();

        let mut request = client.post(&self.api_url).json(&RequestBody {
            query,
            documents: texts.to_vec(),
        });

        if let Some(ref key) = self.api_key {
            // Treat api_key as bearer token by default
            request = request.bearer_auth(key);
        }

        let response = match request.send() {
            Ok(resp) => resp,
            Err(_) => return vec![0.0; texts.len()],
        };

        let response = match response.error_for_status() {
            Ok(resp) => resp,
            Err(_) => return vec![0.0; texts.len()],
        };

        let parsed: Result<ResponseBody, _> = response.json();
        match parsed {
            Ok(body) if body.scores.len() == texts.len() => body.scores,
            _ => vec![0.0; texts.len()],
        }
    }
}

impl Reranker for RemoteReranker {
    fn rerank(&self, query: &str, mut results: Vec<ScoredResult>) -> Vec<ScoredResult> {
        let texts: Vec<&str> = results
            .iter()
            .filter_map(|r| {
                r.payload
                    .as_ref()
                    .and_then(|p| p.get("text").and_then(|t| t.as_str()))
            })
            .collect();

        if texts.is_empty() {
            return results;
        }

        // Get scores from remote API
        let remote_scores = self.call_api(query, &texts);

        // Update result scores
        for (i, result) in results.iter_mut().enumerate() {
            if i < remote_scores.len() {
                result.score = remote_scores[i];
            }
        }

        // Re-sort by new scores
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results
    }

    fn name(&self) -> &str {
        "remote"
    }
}

/// No-op reranker that returns results unchanged
#[derive(Debug, Clone)]
pub struct NoOpReranker;

impl Reranker for NoOpReranker {
    fn rerank(&self, _query: &str, results: Vec<ScoredResult>) -> Vec<ScoredResult> {
        results
    }

    fn name(&self) -> &str {
        "no-op"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyModel;

    impl CrossEncoderModel for DummyModel {
        fn score(&self, query: &str, text: &str) -> crate::Result<f32> {
            let q = query.to_lowercase();
            let t = text.to_lowercase();
            Ok(if t.contains(&q) { 1.0 } else { 0.0 })
        }
    }

    #[test]
    fn test_cross_encoder_reranker() {
        let reranker = CrossEncoderReranker::new("cross-encoder-model", Box::new(DummyModel));
        assert_eq!(reranker.name(), "cross-encoder-model");

        let results = vec![ScoredResult {
            id: 1,
            score: 0.5,
            payload: Some(serde_json::json!({"text": "machine learning"})),
        }];

        let reranked = reranker.rerank("machine learning", results);
        assert_eq!(reranked.len(), 1);
        assert_eq!(reranked[0].score, 1.0); // Perfect match from dummy model
    }

    #[test]
    fn test_cross_encoder_model_scores_pairs() {
        let model = DummyModel;

        let score1 = model.score("test query", "this is a test query").unwrap();
        let score2 = model.score("test query", "completely different").unwrap();

        assert!(score1 > score2);
    }

    #[test]
    fn test_score_batch_default_matches_per_pair() {
        let model = DummyModel;
        let batch = model
            .score_batch(
                "test query",
                &["this is a test query", "completely different"],
            )
            .unwrap();
        assert_eq!(batch.len(), 2);
        assert!(batch[0] > batch[1]);
    }

    #[test]
    fn test_remote_reranker() {
        let reranker =
            RemoteReranker::new("https://api.example.com/rerank").with_api_key("test-key");

        assert_eq!(reranker.name(), "remote");
        assert_eq!(reranker.api_url, "https://api.example.com/rerank");
        assert_eq!(reranker.api_key, Some("test-key".to_string()));
    }

    #[test]
    fn test_remote_reranker_rerank_mock() {
        let reranker = RemoteReranker::new("mock://rerank");

        let results = vec![ScoredResult {
            id: 1,
            score: 0.8,
            payload: Some(serde_json::json!({"text": "query"})),
        }];

        let reranked = reranker.rerank("query", results);
        assert_eq!(reranked.len(), 1);
        // Mock implementation should give a high score for matching text
        assert!(reranked[0].score >= 1.0 - f32::EPSILON);
    }

    #[test]
    fn test_noop_reranker() {
        let reranker = NoOpReranker;
        assert_eq!(reranker.name(), "no-op");

        let results = vec![ScoredResult {
            id: 1,
            score: 0.5,
            payload: None,
        }];

        let reranked = reranker.rerank("query", results.clone());
        assert_eq!(reranked[0].score, results[0].score);
    }

    #[test]
    fn test_reranker_ordering() {
        let reranker = CrossEncoderReranker::new("test", Box::new(DummyModel));

        let results = vec![
            ScoredResult {
                id: 3,
                score: 0.3,
                payload: Some(serde_json::json!({"text": "test"})),
            },
            ScoredResult {
                id: 1,
                score: 0.9,
                payload: Some(serde_json::json!({"text": "test query"})),
            },
            ScoredResult {
                id: 2,
                score: 0.5,
                payload: Some(serde_json::json!({"text": "other"})),
            },
        ];

        let reranked = reranker.rerank("test query", results.clone());
        // After reranking, should be sorted by new scores
        assert!(reranked[0].score >= reranked[1].score);
        assert!(reranked[1].score >= reranked[2].score);
    }
}
