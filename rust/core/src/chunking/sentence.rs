use super::{utils, Chunker};
use crate::{models::ChunkWithMetadata, Result};
use lazy_static::lazy_static;
use regex::Regex;
use std::collections::HashMap;

lazy_static! {
    static ref SENTENCE_REGEX: Regex = Regex::new(r"[.!?]+").unwrap();
}

/// Sentence-based chunker that packs sentences into chunks
pub struct SentenceChunker {
    min_chunk_size: usize,
    max_chunk_size: usize,
}

impl SentenceChunker {
    /// Create a new sentence chunker
    pub fn new(min_chunk_size: usize, max_chunk_size: usize) -> Result<Self> {
        utils::validate_config(min_chunk_size, max_chunk_size, 0)?;
        Ok(SentenceChunker {
            min_chunk_size,
            max_chunk_size,
        })
    }

    /// Split text into sentences on sentence terminators (. ! ?)
    fn split_sentences(&self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }

        SENTENCE_REGEX
            .split(text)
            .map(|s| {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    trimmed.to_string()
                } else {
                    String::new()
                }
            })
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// Pack sentences into chunks respecting size constraints
    fn pack_sentences(&self, sentences: &[String]) -> Vec<(String, (usize, usize))> {
        let mut chunks = Vec::new();
        let mut current_chunk = String::new();
        let mut start_idx = 0;

        for (idx, sentence) in sentences.iter().enumerate() {
            let test_chunk = if current_chunk.is_empty() {
                sentence.clone()
            } else {
                format!("{} {}", current_chunk, sentence)
            };

            if test_chunk.len() <= self.max_chunk_size {
                current_chunk = test_chunk;
            } else if current_chunk.len() >= self.min_chunk_size {
                chunks.push((current_chunk.clone(), (start_idx, idx)));
                current_chunk = sentence.clone();
                start_idx = idx;
            } else {
                current_chunk = format!("{} {}", current_chunk, sentence);
            }
        }

        if !current_chunk.is_empty() {
            chunks.push((current_chunk, (start_idx, sentences.len())));
        }

        chunks
    }
}

impl Chunker for SentenceChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let sentences = self.split_sentences(text);
        if sentences.is_empty() {
            return Ok(Vec::new());
        }

        let packed = self.pack_sentences(&sentences);
        let total_chunks = packed.len();

        Ok(packed
            .into_iter()
            .enumerate()
            .map(
                |(index, (chunk_text, (start_idx, end_idx)))| ChunkWithMetadata {
                    text: chunk_text,
                    chunk_id: format!("chunk_{}", index),
                    chunk_index: index,
                    total_chunks,
                    sentence_span: Some((start_idx, end_idx)),
                    metadata: HashMap::new(),
                },
            )
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sentence_chunker_basic() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let text = "First sentence. Second sentence. Third sentence.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(!chunks.is_empty());
        for chunk in chunks {
            assert!(chunk.text.len() <= 200);
        }
    }

    #[test]
    fn test_sentence_chunker_metadata() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let text = "First. Second. Third.";
        let chunks = chunker.chunk_text(text).unwrap();

        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.chunk_index, i);
            assert_eq!(chunk.total_chunks, chunks.len());
            assert!(chunk.sentence_span.is_some());
        }
    }

    #[test]
    fn test_sentence_split() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let text = "Hello! How are you? I am fine.";
        let sentences = chunker.split_sentences(text);
        assert_eq!(sentences.len(), 3);
    }

    #[test]
    fn test_sentence_chunker_empty() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let chunks = chunker.chunk_text("").unwrap();
        assert_eq!(chunks.len(), 0);
    }

    #[test]
    fn test_sentence_chunker_single_sentence() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let text = "This is a single sentence.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert_eq!(chunks.len(), 1);
        // After splitting on punctuation, the sentence has punctuation removed
        assert_eq!(chunks[0].text, "This is a single sentence");
    }
}
