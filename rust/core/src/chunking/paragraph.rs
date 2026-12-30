use super::Chunker;
use crate::{models::ChunkWithMetadata, Result};
use lazy_static::lazy_static;
use regex::Regex;
use std::collections::HashMap;

lazy_static! {
    static ref PARAGRAPH_REGEX: Regex = Regex::new(r"\n\s*\n").unwrap();
}

/// Paragraph-based chunker that splits on double newlines
pub struct ParagraphChunker;

impl ParagraphChunker {
    /// Create a new paragraph chunker
    pub fn new() -> Self {
        ParagraphChunker
    }
}

impl Default for ParagraphChunker {
    fn default() -> Self {
        Self::new()
    }
}

impl Chunker for ParagraphChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let paragraphs: Vec<String> = PARAGRAPH_REGEX
            .split(text)
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();

        if paragraphs.is_empty() {
            return Ok(Vec::new());
        }

        let total_chunks = paragraphs.len();

        Ok(paragraphs
            .into_iter()
            .enumerate()
            .map(|(index, chunk_text)| ChunkWithMetadata {
                text: chunk_text,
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
    fn test_paragraph_chunker_basic() {
        let chunker = ParagraphChunker::new();
        let text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].text, "First paragraph.");
        assert_eq!(chunks[1].text, "Second paragraph.");
        assert_eq!(chunks[2].text, "Third paragraph.");
    }

    #[test]
    fn test_paragraph_chunker_whitespace() {
        let chunker = ParagraphChunker::new();
        let text = "First paragraph.\n\n\n  \nSecond paragraph.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert_eq!(chunks.len(), 2);
    }

    #[test]
    fn test_paragraph_chunker_empty() {
        let chunker = ParagraphChunker::new();
        let chunks = chunker.chunk_text("").unwrap();
        assert_eq!(chunks.len(), 0);
    }

    #[test]
    fn test_paragraph_chunker_single() {
        let chunker = ParagraphChunker::new();
        let text = "Single paragraph without newlines";
        let chunks = chunker.chunk_text(text).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, text);
    }

    #[test]
    fn test_paragraph_chunker_metadata() {
        let chunker = ParagraphChunker::new();
        let text = "Para 1\n\nPara 2\n\nPara 3";
        let chunks = chunker.chunk_text(text).unwrap();

        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.chunk_index, i);
            assert_eq!(chunk.total_chunks, chunks.len());
            assert_eq!(chunk.chunk_id, format!("chunk_{}", i));
        }
    }
}
