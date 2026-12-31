//! Local ONNX cross-encoder backend for second-stage reranking.
//!
//! Loads a BERT-based cross-encoder (ms-marco-MiniLM-L-6-v2) exported to
//! ONNX and scores (query, passage) pairs on CPU — no external rerank API
//! in the search hot path. Plugs into [`super::CrossEncoderReranker`] through the
//! [`CrossEncoderModel`] trait.
//!
//! Mirrors the loading/inference pattern of
//! [`crate::embeddings::OnnxEmbeddingProvider`] (same `ort` + `tokenizers`
//! stack): `model.onnx` + `tokenizer.json` from a directory, padded batch,
//! `input_ids`/`attention_mask`/`token_type_ids` i64 tensors.

use std::path::PathBuf;

use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Value as OrtValue;
use tokenizers::{EncodeOptions, Tokenizer};

use super::reranker::CrossEncoderModel;
use crate::{Error, Result};

/// Configuration for the ONNX cross-encoder reranker backend.
#[derive(Debug, Clone)]
pub struct OnnxCrossEncoderConfig {
    /// Directory containing `model.onnx` and `tokenizer.json`.
    pub model_dir: PathBuf,
    /// Maximum sequence length (tokens) for the concatenated pair.
    /// Default: 512 (BERT limit; ms-marco cross-encoders are trained on it).
    pub max_seq_length: usize,
    /// Pairs scored per inference pass. Default: 32.
    pub batch_size: usize,
    /// Number of intra-op threads for ONNX Runtime. 0 = auto.
    pub num_threads: usize,
}

impl Default for OnnxCrossEncoderConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("./models/reranker"),
            max_seq_length: 512,
            batch_size: 32,
            num_threads: 0,
        }
    }
}

/// ONNX cross-encoder: tokenizes `[CLS] query [SEP] passage [SEP]` pairs,
/// runs the classifier head, and returns sigmoid(logit) per pair (bounded
/// 0..1, higher = more relevant).
pub struct OnnxCrossEncoderModel {
    session: std::sync::Mutex<Session>,
    tokenizer: Tokenizer,
    config: OnnxCrossEncoderConfig,
}

impl std::fmt::Debug for OnnxCrossEncoderModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxCrossEncoderModel")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OnnxCrossEncoderModel {
    /// Load `model.onnx` and `tokenizer.json` from `config.model_dir`.
    /// Fails fast if files are missing or the model cannot be loaded.
    pub fn new(config: OnnxCrossEncoderConfig) -> Result<Self> {
        let model_path = config.model_dir.join("model.onnx");
        let tokenizer_path = config.model_dir.join("tokenizer.json");

        if !model_path.exists() {
            return Err(Error::EmbeddingError(format!(
                "ONNX reranker model not found at {}",
                model_path.display()
            )));
        }
        if !tokenizer_path.exists() {
            return Err(Error::EmbeddingError(format!(
                "Reranker tokenizer not found at {}",
                tokenizer_path.display()
            )));
        }

        let mut builder = Session::builder()
            .map_err(|e| {
                Error::EmbeddingError(format!("Failed to create ONNX session builder: {e}"))
            })?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| Error::EmbeddingError(format!("Failed to set optimization level: {e}")))?;

        if config.num_threads > 0 {
            builder = builder
                .with_intra_threads(config.num_threads)
                .map_err(|e| Error::EmbeddingError(format!("Failed to set thread count: {e}")))?;
        }

        let session = builder.commit_from_file(&model_path).map_err(|e| {
            Error::EmbeddingError(format!(
                "Failed to load ONNX reranker from {}: {e}",
                model_path.display()
            ))
        })?;

        let tokenizer = tokenizers::from_file(&tokenizer_path).map_err(|e| {
            Error::EmbeddingError(format!(
                "Failed to load reranker tokenizer from {}: {e}",
                tokenizer_path.display()
            ))
        })?;

        tracing::info!(
            model = %model_path.display(),
            max_seq = config.max_seq_length,
            "ONNX cross-encoder reranker loaded"
        );

        Ok(Self {
            session: std::sync::Mutex::new(session),
            tokenizer,
            config,
        })
    }

    /// Tokenize (query, passage) pairs, padded to the batch max length.
    #[allow(clippy::type_complexity)]
    fn tokenize_pairs(
        &self,
        query: &str,
        texts: &[&str],
    ) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>, usize, usize)> {
        let mut encodings = Vec::with_capacity(texts.len());
        for text in texts {
            let encoding = self
                .tokenizer
                .encode((query, *text), &EncodeOptions::default())
                .wait()
                .map_err(|e| Error::EmbeddingError(format!("Reranker tokenize failed: {e}")))?
                .pop()
                .ok_or_else(|| {
                    Error::EmbeddingError("Reranker tokenizer returned no encoding".into())
                })?;
            encodings.push(encoding);
        }

        let max_len = encodings
            .iter()
            .map(|e| e.len().min(self.config.max_seq_length))
            .max()
            .unwrap_or(1);

        let batch = encodings.len();
        let mut input_ids = Vec::with_capacity(batch * max_len);
        let mut attention_mask = Vec::with_capacity(batch * max_len);
        let mut token_type_ids = Vec::with_capacity(batch * max_len);

        for enc in &encodings {
            let ids = enc.ids();
            let seq_len = ids.len().min(self.config.max_seq_length);

            // Absent means every position is real; for a pair the tokenizer
            // gives the segment ids, which the cross-encoder reads.
            // A pair cut to fit still ends with the separator the model expects.
            for (i, &id) in ids.iter().take(seq_len).enumerate() {
                let id = if i + 1 == seq_len {
                    ids[ids.len() - 1]
                } else {
                    id
                };
                input_ids.push(id as i64);
                attention_mask.push(enc.attention_mask().map_or(1, |m| m[i] as i64));
                token_type_ids.push(enc.type_ids().map_or(0, |t| t[i] as i64));
            }
            for _ in seq_len..max_len {
                input_ids.push(0i64);
                attention_mask.push(0i64);
                token_type_ids.push(0i64);
            }
        }

        Ok((input_ids, attention_mask, token_type_ids, batch, max_len))
    }

    /// Run one inference pass over a chunk of pairs, returning sigmoid(logit).
    fn infer_chunk(&self, query: &str, texts: &[&str]) -> Result<Vec<f32>> {
        let (input_ids, attention_mask, token_type_ids, batch, seq_len) =
            self.tokenize_pairs(query, texts)?;

        let shape = vec![batch as i64, seq_len as i64];
        let ids_tensor = OrtValue::from_array((shape.clone(), input_ids)).map_err(|e| {
            Error::EmbeddingError(format!("Failed to create input_ids tensor: {e}"))
        })?;
        let mask_tensor = OrtValue::from_array((shape.clone(), attention_mask)).map_err(|e| {
            Error::EmbeddingError(format!("Failed to create attention_mask tensor: {e}"))
        })?;
        let type_tensor = OrtValue::from_array((shape, token_type_ids)).map_err(|e| {
            Error::EmbeddingError(format!("Failed to create token_type_ids tensor: {e}"))
        })?;

        let mut session = self
            .session
            .lock()
            .map_err(|e| Error::EmbeddingError(format!("Reranker session lock poisoned: {e}")))?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
                "token_type_ids" => type_tensor
            ])
            .map_err(|e| Error::EmbeddingError(format!("ONNX rerank inference failed: {e}")))?;

        // Classifier head output: `logits` [batch, 1] (fall back to the first
        // output for exports that name it differently).
        let output_value = match outputs.get("logits") {
            Some(v) => v,
            None => {
                let first = outputs.iter().next().map(|(name, _)| name.to_string());
                match first {
                    Some(name) => outputs.get(&name).ok_or_else(|| {
                        Error::EmbeddingError("Failed to get reranker output tensor".to_string())
                    })?,
                    None => {
                        return Err(Error::EmbeddingError(
                            "No output tensor found in ONNX reranker model".to_string(),
                        ))
                    }
                }
            }
        };

        let (tensor_shape, tensor_data) =
            output_value.try_extract_tensor::<f32>().map_err(|e| {
                Error::EmbeddingError(format!("Failed to extract reranker logits: {e}"))
            })?;

        let shape_dims: &[i64] = tensor_shape;
        let expected: i64 = batch as i64;
        let n_logits: i64 = shape_dims.iter().product();
        if n_logits != expected {
            return Err(Error::EmbeddingError(format!(
                "Reranker logits shape mismatch: expected {batch} scores, got shape {shape_dims:?}"
            )));
        }

        Ok(tensor_data
            .iter()
            .map(|logit| Self::sigmoid(*logit))
            .collect())
    }

    /// Bound the raw relevance logit to 0..1 (monotonic — preserves ranking).
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
}

impl CrossEncoderModel for OnnxCrossEncoderModel {
    fn score(&self, query: &str, text: &str) -> Result<f32> {
        Ok(self.infer_chunk(query, &[text])?[0])
    }

    fn score_batch(&self, query: &str, texts: &[&str]) -> Result<Vec<f32>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut scores = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(self.config.batch_size.max(1)) {
            scores.extend(self.infer_chunk(query, chunk)?);
        }
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::reranker::{CrossEncoderReranker, Reranker};
    use crate::retrieval::similarity::ScoredResult;
    use std::path::Path;

    fn model_dir() -> PathBuf {
        // Prefer the env override: on WSL the repo lives on a 9p Windows
        // mount, where mmap-ing the model HANGS ONNX Runtime — copy the
        // model to an overlay-backed dir (/tmp) and point the var at it.
        if let Ok(dir) = std::env::var("KUMBUKUMBU_RAG_RERANK_MODEL_DIR") {
            return PathBuf::from(dir);
        }
        // Repo-local download location (gitignored; baked into the Docker image).
        let candidates = [
            PathBuf::from("../../models/reranker"),
            PathBuf::from("./models/reranker"),
        ];
        for p in &candidates {
            if p.join("model.onnx").exists() && p.join("tokenizer.json").exists() {
                return p.clone();
            }
        }
        candidates[0].clone()
    }

    fn has_ort_runtime() -> bool {
        std::env::var("ORT_DYLIB_PATH").is_ok()
            || Path::new("/usr/lib/libonnxruntime.so").exists()
            || Path::new("/usr/local/lib/libonnxruntime.so").exists()
    }

    fn model_available() -> bool {
        let dir = model_dir();
        dir.join("model.onnx").exists() && dir.join("tokenizer.json").exists()
    }

    #[test]
    fn test_config_defaults() {
        let config = OnnxCrossEncoderConfig::default();
        assert_eq!(config.max_seq_length, 512);
        assert_eq!(config.batch_size, 32);
        assert_eq!(config.num_threads, 0);
    }

    #[test]
    fn test_missing_model_dir() {
        let config = OnnxCrossEncoderConfig {
            model_dir: PathBuf::from("/nonexistent/reranker"),
            ..Default::default()
        };
        let result = OnnxCrossEncoderModel::new(config);
        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(err_msg.contains("not found"), "Error: {err_msg}");
    }

    #[test]
    fn test_sigmoid_bounds() {
        assert!(OnnxCrossEncoderModel::sigmoid(0.0) - 0.5 < 1e-6);
        assert!(OnnxCrossEncoderModel::sigmoid(10.0) > 0.99);
        assert!(OnnxCrossEncoderModel::sigmoid(-10.0) < 0.01);
        // Monotonic: higher logit → higher score
        assert!(OnnxCrossEncoderModel::sigmoid(2.0) > OnnxCrossEncoderModel::sigmoid(1.0));
    }

    #[test]
    #[ignore = "requires ORT runtime library and the downloaded reranker model"]
    fn test_relevance_kat() {
        // Known-answer test: the passage answering the query must outscore
        // an unrelated passage — the property the paid presets sell.
        if !has_ort_runtime() || !model_available() {
            eprintln!("Skipping: ORT runtime or reranker model unavailable");
            return;
        }
        let model = OnnxCrossEncoderModel::new(OnnxCrossEncoderConfig {
            model_dir: model_dir(),
            ..Default::default()
        })
        .expect("Failed to load reranker model");

        let query = "How many people live in Berlin?";
        let relevant = "Berlin has a population of 3,520,031 registered inhabitants.";
        let irrelevant = "The recipe calls for two cups of flour and one egg.";

        let scores = model
            .score_batch(query, &[irrelevant, relevant])
            .expect("scoring failed");
        assert_eq!(scores.len(), 2);
        assert!(
            scores[1] > scores[0],
            "relevant={} must outscore irrelevant={}",
            scores[1],
            scores[0]
        );
        for s in &scores {
            assert!((0.0..=1.0).contains(s), "sigmoid score out of bounds: {s}");
        }

        // Batch and single-pair paths must agree.
        let single = model.score(query, relevant).expect("single score failed");
        assert!((single - scores[1]).abs() < 1e-4);
    }

    #[test]
    #[ignore = "requires ORT runtime library and the downloaded reranker model"]
    fn test_full_reranker_reorders() {
        if !has_ort_runtime() || !model_available() {
            eprintln!("Skipping: ORT runtime or reranker model unavailable");
            return;
        }
        let model = OnnxCrossEncoderModel::new(OnnxCrossEncoderConfig {
            model_dir: model_dir(),
            ..Default::default()
        })
        .expect("Failed to load reranker model");
        let reranker = CrossEncoderReranker::new("onnx:ms-marco-MiniLM-L-6-v2", Box::new(model));

        // Vector order (by initial score) puts the irrelevant text first;
        // the cross-encoder must invert it.
        let results = vec![
            ScoredResult {
                id: 1,
                score: 0.9,
                payload: Some(
                    serde_json::json!({"text": "The recipe calls for two cups of flour."}),
                ),
            },
            ScoredResult {
                id: 2,
                score: 0.2,
                payload: Some(serde_json::json!({"text": "Berlin has 3.5 million inhabitants."})),
            },
        ];
        let reranked = reranker.rerank("How many people live in Berlin?", results);
        assert_eq!(reranked[0].id, 2, "relevant passage must rank first");
        assert!(reranked[0].score > reranked[1].score);
    }
}
