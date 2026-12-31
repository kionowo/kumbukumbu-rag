use super::{text, utils, Chunker};
use crate::{models::ChunkWithMetadata, Error, Result};

/// Sentence chunker that also stops where the vocabulary changes.
///
/// Two neighbouring sentences are compared by the words they share, not by an
/// embedding model: it needs none, and does not see that two different words
/// mean the same thing.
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

    /// The words of a sentence, hashed into a vector: no case, no punctuation.
    fn embed_sentence(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0; 100];
        for word in text.split_whitespace() {
            let hash = word
                .chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .fold(0usize, |acc, c| {
                    acc.wrapping_mul(31).wrapping_add(c as usize)
                });
            if hash != 0 {
                vector[hash % 100] += 1.0;
            }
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
}

impl Chunker for SemanticChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        let sentences = text::sentences(text);
        let vectors: Vec<Vec<f32>> = sentences
            .iter()
            .map(|s| self.embed_sentence(s.of(text)))
            .collect();
        let packed = text::pack(
            text,
            &sentences,
            self.min_chunk_size,
            self.max_chunk_size,
            |i| {
                i > 0
                    && self.cosine_similarity(&vectors[i - 1], &vectors[i])
                        < self.similarity_threshold
            },
        );
        let mut chunks =
            utils::annotate_chunks(packed.iter().map(|c| c.of(text).to_string()).collect());
        for (chunk, span) in chunks.iter_mut().zip(&packed) {
            chunk.sentence_span = Some((span.first, span.last + 1));
            chunk
                .metadata
                .insert("strategy".to_string(), serde_json::json!("semantic"));
            chunk.metadata.insert(
                "similarity_threshold".to_string(),
                serde_json::json!(self.similarity_threshold),
            );
        }
        Ok(chunks)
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

    #[test]
    fn no_sentence_is_in_two_chunks() {
        let chunker = SemanticChunker::new(20, 80, 0.7).unwrap();
        let text =
            "Bread needs flour and water. Rust has no collector. Paris is in France! Is it 3.14?";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(chunks.len() > 1);
        let together: Vec<_> = chunks.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(together.join(" "), text);
    }

    #[test]
    fn a_break_falls_before_the_sentence_that_differs() {
        let chunker = SemanticChunker::new(10, 500, 0.3).unwrap();
        let text = "The cat eats fish. The cat eats bread. Quantum computers use qubits.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert_eq!(chunks[0].text, "The cat eats fish. The cat eats bread.");
        assert_eq!(chunks[1].text, "Quantum computers use qubits.");
    }
}
