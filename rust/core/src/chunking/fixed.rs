use super::{utils, Chunker};
use crate::{models::ChunkWithMetadata, Result};

/// Chunks of a fixed number of characters, each starting with the end of the
/// one before.
pub struct FixedSizeChunker {
    chunk_size: usize,
    overlap: usize,
}

impl FixedSizeChunker {
    /// Chunks of `chunk_size` characters, `overlap` of them shared with the
    /// previous one. `overlap` must be under `chunk_size`.
    pub fn new(chunk_size: usize, overlap: usize) -> Result<Self> {
        utils::validate_config(chunk_size, chunk_size, overlap)?;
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
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < text.len() {
            // Counted in characters, so both ends always fall between two.
            let rest = &text[start..];
            let end = rest
                .char_indices()
                .nth(self.chunk_size)
                .map_or(text.len(), |(byte, _)| start + byte);
            let chunk = &text[start..end];
            if !chunk.trim().is_empty() {
                chunks.push(chunk.to_string());
            }
            if end == text.len() {
                break;
            }
            start = chunk
                .char_indices()
                .rev()
                .take(self.overlap)
                .last()
                .map_or(end, |(byte, _)| start + byte);
        }
        Ok(utils::annotate_chunks(chunks))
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

    #[test]
    fn the_overlap_never_falls_inside_a_character() {
        // Panicked: the start of the second chunk was counted back in bytes.
        for (size, overlap) in [(20, 5), (4, 3), (1, 0), (7, 6)] {
            let chunker = FixedSizeChunker::new(size, overlap).unwrap();
            let text = "é世a😀".repeat(30);
            let chunks = chunker.chunk_text(&text).unwrap();
            let mut back = chunks[0].text.clone();
            for pair in chunks.windows(2) {
                let shared: String = pair[1].text.chars().take(overlap).collect();
                assert!(pair[0].text.ends_with(&shared));
                back.extend(pair[1].text.chars().skip(overlap));
            }
            assert_eq!(back, text);
        }
    }
}
