use super::{text, utils, Chunker};
use crate::{models::ChunkWithMetadata, Result};

/// Paragraph-based chunker that splits on blank lines
pub struct ParagraphChunker {
    /// The smallest and the largest piece a paragraph is cut into.
    limits: Option<(usize, usize)>,
}

impl ParagraphChunker {
    /// One chunk per paragraph, however long.
    pub fn new() -> Self {
        ParagraphChunker { limits: None }
    }

    /// One chunk per paragraph, except that one over `max_chunk_size` characters
    /// is cut between its sentences (see [`SentenceChunker`](super::SentenceChunker)).
    pub fn with_limits(min_chunk_size: usize, max_chunk_size: usize) -> Result<Self> {
        utils::validate_config(min_chunk_size, max_chunk_size, 0)?;
        Ok(ParagraphChunker {
            limits: Some((min_chunk_size, max_chunk_size)),
        })
    }
}

impl Default for ParagraphChunker {
    fn default() -> Self {
        Self::new()
    }
}

impl Chunker for ParagraphChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        let mut chunks = Vec::new();
        for paragraph in text::paragraphs(text) {
            match self.limits {
                Some((min, max)) => chunks.extend(
                    text::pack(paragraph, &text::sentences(paragraph), min, max, |_| false)
                        .iter()
                        .map(|c| c.of(paragraph).to_string()),
                ),
                None => chunks.push(paragraph.to_string()),
            }
        }
        Ok(utils::annotate_chunks(chunks))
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
