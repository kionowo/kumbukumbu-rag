use super::{utils, Chunker};
use crate::{models::ChunkWithMetadata, Result};
use std::collections::HashMap;

/// Fixed-size chunker with configurable overlap
pub struct FixedSizeChunker {
    chunk_size: usize,
    overlap: usize,
}

impl FixedSizeChunker {
    /// Create a new fixed-size chunker
    pub fn new(chunk_size: usize, overlap: usize) -> Result<Self> {
        utils::validate_config(chunk_size, chunk_size * 2, overlap)?;
        Ok(FixedSizeChunker {
            chunk_size,
            overlap,
        })
    }

    /// Get chunk size
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Get overlap size
    pub fn overlap(&self) -> usize {
        self.overlap
    }
}

impl Chunker for FixedSizeChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let mut chunks = Vec::new();
        let text_bytes = text.as_bytes();
        let mut start = 0;

        while start < text_bytes.len() {
            let end = std::cmp::min(start + self.chunk_size, text_bytes.len());

            // Ensure we're at a valid UTF-8 boundary
            let mut chunk_end = end;
            while chunk_end > start && !text.is_char_boundary(chunk_end) {
                chunk_end -= 1;
            }

            if chunk_end == start {
                // Handle case where a single character is larger than chunk_size
                chunk_end = end;
                while chunk_end < text_bytes.len() && !text.is_char_boundary(chunk_end) {
                    chunk_end += 1;
                }
            }

            let chunk_text = &text[start..chunk_end].to_string();
            chunks.push(chunk_text.clone());

            // Move to next chunk with overlap
            if chunk_end >= text_bytes.len() {
                break;
            }

            start = chunk_end.saturating_sub(self.overlap);
            if start >= chunk_end {
                start = chunk_end;
            }
        }

        // Annotate chunks with metadata
        let total_chunks = chunks.len();
        Ok(chunks
            .into_iter()
            .enumerate()
            .map(|(index, text)| ChunkWithMetadata {
                text,
                chunk_id: format!("chunk_{}", index),
                chunk_index: index,
                total_chunks,
                sentence_span: None,
                metadata: HashMap::new(),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fixed_chunker_basic() {
        let chunker = FixedSizeChunker::new(100, 0).unwrap();
        let text = "a".repeat(250);
        let chunks = chunker.chunk_text(&text).unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].text.len(), 100);
        assert_eq!(chunks[1].text.len(), 100);
        assert_eq!(chunks[2].text.len(), 50);
    }

    #[test]
    fn test_fixed_chunker_with_overlap() {
        let chunker = FixedSizeChunker::new(50, 10).unwrap();
        let text = "a".repeat(150);
        let chunks = chunker.chunk_text(&text).unwrap();
        assert!(chunks.len() > 2);
        // With overlap, we should have more chunks
    }

    #[test]
    fn test_fixed_chunker_empty() {
        let chunker = FixedSizeChunker::new(100, 0).unwrap();
        let chunks = chunker.chunk_text("").unwrap();
        assert_eq!(chunks.len(), 0);
    }

    #[test]
    fn test_fixed_chunker_utf8() {
        let chunker = FixedSizeChunker::new(10, 0).unwrap();
        let text = "Hello 世界 World"; // Mix of ASCII and Unicode
        let chunks = chunker.chunk_text(text).unwrap();
        // Should handle UTF-8 correctly - all chunks should have valid UTF-8
        for chunk in chunks {
            assert!(!chunk.text.is_empty());
            // Text is already valid UTF-8 since we split at char boundaries
            let _: String = chunk.text.to_string();
        }
    }

    #[test]
    fn test_fixed_chunker_metadata() {
        let chunker = FixedSizeChunker::new(50, 0).unwrap();
        let text = "a".repeat(150);
        let chunks = chunker.chunk_text(&text).unwrap();

        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.chunk_index, i);
            assert_eq!(chunk.total_chunks, chunks.len());
            assert_eq!(chunk.chunk_id, format!("chunk_{}", i));
        }
    }
}
