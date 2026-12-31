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

    /// Rerank results, or say why they could not be scored.
    ///
    /// The default calls [`rerank`](Self::rerank), which answers without scores
    /// when its model or its service fails.
    fn try_rerank(
        &self,
        query: &str,
        results: Vec<ScoredResult>,
    ) -> crate::Result<Vec<ScoredResult>> {
        Ok(self.rerank(query, results))
    }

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

/// `results` with the scores `score` gives their texts, best first. A result
/// without a text keeps the score it came with.
fn rescore(
    mut results: Vec<ScoredResult>,
    score: impl FnOnce(&[&str]) -> crate::Result<Vec<f32>>,
) -> crate::Result<Vec<ScoredResult>> {
    let (places, texts): (Vec<usize>, Vec<&str>) = results
        .iter()
        .enumerate()
        .filter_map(|(at, r)| Some((at, r.payload.as_ref()?.get("text")?.as_str()?)))
        .unzip();
    if !texts.is_empty() {
        let scores = score(&texts)?;
        if scores.len() != places.len() {
            return Err(crate::Error::QueryError(format!(
                "the reranker scored {} texts out of {}",
                scores.len(),
                places.len()
            )));
        }
        for (at, score) in places.into_iter().zip(scores) {
            results[at].score = score;
        }
    }
    best_first(&mut results);
    Ok(results)
}

fn best_first(results: &mut [ScoredResult]) {
    results.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// `try_rerank`, and the results as they were scored before when it fails.
fn rerank_or_keep(
    reranker: &impl Reranker,
    query: &str,
    mut results: Vec<ScoredResult>,
) -> Vec<ScoredResult> {
    match reranker.try_rerank(query, results.clone()) {
        Ok(reranked) => reranked,
        Err(e) => {
            tracing::warn!(reranker = reranker.name(), error = %e, "reranking failed");
            best_first(&mut results);
            results
        }
    }
}

impl Reranker for CrossEncoderReranker {
    fn rerank(&self, query: &str, results: Vec<ScoredResult>) -> Vec<ScoredResult> {
        rerank_or_keep(self, query, results)
    }

    fn try_rerank(
        &self,
        query: &str,
        results: Vec<ScoredResult>,
    ) -> crate::Result<Vec<ScoredResult>> {
        rescore(results, |texts| self.backend.score_batch(query, texts))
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
    fn call_api(&self, query: &str, texts: &[&str]) -> crate::Result<Vec<f32>> {
        // For tests and offline usage, support a special mock scheme that does not
        // perform any real network calls.
        if self.api_url.starts_with("mock://") {
            return Ok(texts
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
                .collect());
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

        let failed = |e: reqwest::Error| crate::Error::QueryError(format!("reranker: {e}"));
        // A redirect would send the query and the passages to another host.
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(failed)?;

        let mut request = client.post(&self.api_url).json(&RequestBody {
            query,
            documents: texts.to_vec(),
        });

        if let Some(ref key) = self.api_key {
            // Treat api_key as bearer token by default
            request = request.bearer_auth(key);
        }

        let response = request.send().map_err(failed)?;
        let response = response.error_for_status().map_err(failed)?;
        if response.status().is_redirection() {
            return Err(crate::Error::QueryError(format!(
                "reranker: {} answers with a redirect; configure its final address",
                self.api_url
            )));
        }
        Ok(response.json::<ResponseBody>().map_err(failed)?.scores)
    }
}

impl Reranker for RemoteReranker {
    fn rerank(&self, query: &str, results: Vec<ScoredResult>) -> Vec<ScoredResult> {
        rerank_or_keep(self, query, results)
    }

    fn try_rerank(
        &self,
        query: &str,
        results: Vec<ScoredResult>,
    ) -> crate::Result<Vec<ScoredResult>> {
        rescore(results, |texts| self.call_api(query, texts))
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

    /// A server that answers every request with `answer`; its address.
    fn answering(answer: String) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let _ = stream.read(&mut [0; 4096]);
                let _ = stream.write_all(answer.as_bytes());
            }
        });
        address
    }

    fn http(status: &str, headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\n{headers}content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn scored(id: u64, score: f32, text: Option<&str>) -> ScoredResult {
        ScoredResult {
            id,
            score,
            payload: text.map(|t| serde_json::json!({ "text": t })),
        }
    }

    #[test]
    fn a_remote_failure_is_said_and_keeps_the_scores() {
        for answer in [
            http("500 Internal Server Error", "", ""),
            http("200 OK", "", "not json"),
            http("200 OK", "", r#"{"scores":[1.0]}"#),
        ] {
            let reranker = RemoteReranker::new(&answering(answer));
            let results = vec![scored(1, 0.2, Some("a")), scored(2, 0.8, Some("b"))];
            assert!(reranker.try_rerank("q", results.clone()).is_err());
            let kept = reranker.rerank("q", results);
            assert_eq!((kept[0].id, kept[0].score), (2, 0.8));
        }
    }

    #[test]
    fn a_remote_score_goes_to_the_text_it_scores() {
        let body = r#"{"scores":[0.1,0.9]}"#;
        let reranker = RemoteReranker::new(&answering(http("200 OK", "", body)));
        let results = vec![
            scored(1, 0.5, None),
            scored(2, 0.0, Some("a")),
            scored(3, 0.0, Some("b")),
        ];
        let reranked = reranker.try_rerank("q", results).unwrap();
        let ids: Vec<u64> = reranked.iter().map(|r| r.id).collect();
        assert_eq!(ids, [3, 1, 2]);
    }

    #[test]
    fn a_redirect_does_not_take_the_passages_elsewhere() {
        let elsewhere = answering(http("200 OK", "", r#"{"scores":[1.0]}"#));
        let to = format!("location: {elsewhere}\r\n");
        let reranker = RemoteReranker::new(&answering(http("307 Temporary Redirect", &to, "")));
        let refused = reranker.try_rerank("q", vec![scored(1, 0.5, Some("a"))]);
        assert!(refused.unwrap_err().to_string().contains("redirect"));
    }
}
