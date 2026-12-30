use super::{utils, Chunker};
use crate::{models::ChunkWithMetadata, Error, Result};
use std::collections::HashMap;

/// Semantic chunker that splits on similarity boundaries
/// Uses cosine similarity to find natural breaks between sentences
pub struct SemanticChunker {
    min_chunk_size: usize,
    max_chunk_size: usize,
    similarity_threshold: f32,
}

impl SemanticChunker {
    /// Create a new semantic chunker
    pub fn new(
        min_chunk_size: usize,
        max_chunk_size: usize,
        similarity_threshold: f32,
    ) -> Result<Self> {
        utils::validate_config(min_chunk_size, max_chunk_size, 0)?;

        if !(0.0..=1.0).contains(&similarity_threshold) {
            return Err(Error::ConfigError(
                "similarity_threshold must be between 0.0 and 1.0".to_string(),
            ));
        }

        Ok(SemanticChunker {
            min_chunk_size,
            max_chunk_size,
            similarity_threshold,
        })
    }

    /// Simple embedding: create a basic TF vector for similarity computation
    /// In production, would use actual embedding model
    fn embed_sentence(&self, text: &str) -> Vec<f32> {
        // Simple word frequency-based "embedding" for testing
        // Real implementation would use actual embeddings
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut vector = vec![0.0; 100]; // 100-dim simple hash vector

        for word in words {
            let hash = word.chars().fold(0usize, |acc, c| {
                acc.wrapping_mul(31).wrapping_add(c as usize)
            });
            let idx = hash % 100;
            vector[idx] += 1.0;
        }

        // Normalize
        let magnitude = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        if magnitude > 0.0 {
            vector.iter_mut().for_each(|v| *v /= magnitude);
        }

        vector
    }

    /// Compute cosine similarity between two vectors
    fn cosine_similarity(&self, vec1: &[f32], vec2: &[f32]) -> f32 {
        let dot_product: f32 = vec1.iter().zip(vec2.iter()).map(|(a, b)| a * b).sum();
        let mag1: f32 = vec1.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mag2: f32 = vec2.iter().map(|v| v * v).sum::<f32>().sqrt();

        if mag1 == 0.0 || mag2 == 0.0 {
            0.0
        } else {
            dot_product / (mag1 * mag2)
        }
    }

    /// Split text into sentences and find semantic boundaries
    fn split_on_semantic_boundaries(&self, text: &str) -> Vec<String> {
        // First split on sentence boundaries
        let sentences: Vec<&str> = text
            .split(['.', '!', '?'])
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        if sentences.is_empty() {
            return Vec::new();
        }

        let mut chunks = Vec::new();
        let mut current_chunk = Vec::new();
        let mut prev_embedding: Option<Vec<f32>> = None;

        for sentence in sentences.iter() {
            let embedding = self.embed_sentence(sentence);

            current_chunk.push(sentence.to_string());
            let chunk_text = current_chunk.join(" ");

            // Check if we should break on semantic boundary
            let should_break = if let Some(prev) = &prev_embedding {
                let similarity = self.cosine_similarity(prev, &embedding);
                // Break if similarity drops below threshold or chunk is too long
                similarity < self.similarity_threshold || chunk_text.len() >= self.max_chunk_size
            } else {
                chunk_text.len() >= self.max_chunk_size
            };

            if should_break && chunk_text.len() >= self.min_chunk_size {
                chunks.push(chunk_text);
                current_chunk = vec![sentence.to_string()];
            }

            prev_embedding = Some(embedding);

            // Force break if chunk is too large
            if current_chunk.join(" ").len() >= self.max_chunk_size {
                chunks.push(current_chunk.join(" "));
                current_chunk = Vec::new();
            }
        }

        // Add remaining chunk
        if !current_chunk.is_empty() {
            let final_chunk = current_chunk.join(" ");
            if !final_chunk.is_empty() {
                chunks.push(final_chunk);
            }
        }

        chunks
    }
}

impl Chunker for SemanticChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let chunks = self.split_on_semantic_boundaries(text);
        if chunks.is_empty() {
            return Ok(Vec::new());
        }

        let total_chunks = chunks.len();

        Ok(chunks
            .into_iter()
            .enumerate()
            .map(|(index, chunk_text)| {
                let mut metadata = HashMap::new();
                metadata.insert("strategy".to_string(), serde_json::json!("semantic"));
                metadata.insert(
                    "similarity_threshold".to_string(),
                    serde_json::json!(self.similarity_threshold),
                );

                ChunkWithMetadata {
                    text: chunk_text,
                    chunk_id: format!("chunk_{}", index),
                    chunk_index: index,
                    total_chunks,
                    sentence_span: None,
                    metadata,
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semantic_chunker_basic() {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        let text = "First sentence. Second sentence. Third sentence. Fourth sentence.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(!chunks.is_empty());
        for chunk in chunks {
            assert!(chunk.text.len() <= 300);
        }
    }

    #[test]
    fn test_semantic_chunker_similarity_threshold() {
        let chunker = SemanticChunker::new(50, 200, 0.3).unwrap();
        let text = "Hello world. This is a test. Another test here.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_semantic_chunker_empty() {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        let chunks = chunker.chunk_text("").unwrap();
        assert_eq!(chunks.len(), 0);
    }

    #[test]
    fn test_semantic_chunker_metadata() {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        let text = "First sentence. Second sentence.";
        let chunks = chunker.chunk_text(text).unwrap();

        for chunk in chunks {
            assert!(chunk.metadata.contains_key("strategy"));
            assert_eq!(chunk.metadata["strategy"], "semantic");
            assert!(chunk.metadata.contains_key("similarity_threshold"));
        }
    }

    #[test]
    fn test_cosine_similarity() {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        let vec1 = vec![1.0, 0.0, 0.0];
        let vec2 = vec![1.0, 0.0, 0.0];
        let sim = chunker.cosine_similarity(&vec1, &vec2);
        assert!((sim - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_similarity_threshold_validation() {
        // Invalid: threshold > 1.0
        assert!(SemanticChunker::new(50, 300, 1.5).is_err());

        // Invalid: threshold < 0.0
        assert!(SemanticChunker::new(50, 300, -0.1).is_err());

        // Valid: boundaries
        assert!(SemanticChunker::new(50, 300, 0.0).is_ok());
        assert!(SemanticChunker::new(50, 300, 1.0).is_ok());
    }
}
