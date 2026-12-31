use super::{text, utils, Chunker};
use crate::{models::ChunkWithMetadata, Result};
use serde_json::json;

/// Chunker that keeps track of the section each chunk comes from.
///
/// A paragraph that fits is one chunk (`level` 0). A longer one is cut between
/// its sentences (`level` 1), each piece starting with the end of the one before.
pub struct HierarchicalChunker {
    min_chunk_size: usize,
    max_chunk_size: usize,
    overlap: usize,
}

impl HierarchicalChunker {
    /// Chunks of at most `max_chunk_size` characters, `overlap` of them at most
    /// shared by two pieces of one section.
    pub fn new(min_chunk_size: usize, max_chunk_size: usize, overlap: usize) -> Result<Self> {
        utils::validate_config(min_chunk_size, max_chunk_size, overlap)?;

        Ok(HierarchicalChunker {
            min_chunk_size,
            max_chunk_size,
            overlap,
        })
    }
}

impl Chunker for HierarchicalChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        // (text, section, position in it when the section was cut)
        let mut pieces: Vec<(String, usize, Option<usize>)> = Vec::new();
        for (section_index, section) in text::paragraphs(text).into_iter().enumerate() {
            if section.chars().count() <= self.max_chunk_size {
                pieces.push((section.to_string(), section_index, None));
                continue;
            }
            // Room is left for the overlap, so that a piece with it still fits.
            let room = self.max_chunk_size - self.overlap;
            let packed = text::pack(
                section,
                &text::sentences(section),
                self.min_chunk_size.min(room),
                room,
                |_| false,
            );
            pieces.extend(packed.iter().enumerate().map(|(i, c)| {
                let piece = text::with_overlap(section, c, self.overlap);
                (piece.to_string(), section_index, Some(i))
            }));
        }

        let total = pieces.len();
        let (texts, places): (Vec<_>, Vec<_>) = pieces
            .into_iter()
            .map(|(text, section, piece)| (text, (section, piece)))
            .unzip();
        let mut chunks = utils::annotate_chunks(texts);
        for (chunk, (section, piece)) in chunks.iter_mut().zip(places) {
            let metadata = &mut chunk.metadata;
            metadata.insert("strategy".to_string(), json!("hierarchical"));
            metadata.insert("total_chunks".to_string(), json!(total));
            metadata.insert("section_index".to_string(), json!(section));
            metadata.insert("level".to_string(), json!(usize::from(piece.is_some())));
            if let Some(piece) = piece {
                metadata.insert("chunk_index".to_string(), json!(piece));
            }
        }
        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hierarchical_chunker_basic() {
        let chunker = HierarchicalChunker::new(50, 200, 10).unwrap();
        let text = "First paragraph with some text.\n\nSecond paragraph with more content.\n\nThird paragraph.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_hierarchical_chunker_empty() {
        let chunker = HierarchicalChunker::new(50, 200, 10).unwrap();
        let chunks = chunker.chunk_text("").unwrap();
        assert_eq!(chunks.len(), 0);
    }

    #[test]
    fn test_hierarchical_chunker_single_paragraph() {
        let chunker = HierarchicalChunker::new(50, 200, 10).unwrap();
        let text = "This is a single short paragraph.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn test_hierarchical_chunker_metadata() {
        let chunker = HierarchicalChunker::new(50, 200, 10).unwrap();
        let text = "First paragraph.\n\nSecond paragraph.";
        let chunks = chunker.chunk_text(text).unwrap();

        for chunk in chunks {
            assert!(chunk.metadata.contains_key("strategy"));
            assert_eq!(chunk.metadata["strategy"], "hierarchical");
            assert!(chunk.metadata.contains_key("level"));
            assert!(chunk.metadata.contains_key("section_index"));
        }
    }

    #[test]
    fn test_hierarchical_chunker_multiple_sections() {
        let chunker = HierarchicalChunker::new(30, 150, 5).unwrap();
        let text = "Short section.\n\nAnother short section.\n\nOne more section.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(!chunks.is_empty());

        for chunk in chunks {
            assert!(chunk.text.len() <= 150);
        }
    }

    #[test]
    fn test_hierarchical_chunker_large_section() {
        let chunker = HierarchicalChunker::new(50, 100, 10).unwrap();
        let text = "This is a very long paragraph with many sentences that should be split into smaller chunks. First sentence. Second sentence. Third sentence. Fourth sentence.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(chunks.len() > 1);

        for chunk in chunks {
            assert!(chunk.text.len() <= 100);
        }
    }

    #[test]
    fn test_hierarchical_chunker_preserves_structure() {
        let chunker = HierarchicalChunker::new(20, 100, 5).unwrap();
        let text = "Para 1 text.\n\nPara 2 text.";
        let chunks = chunker.chunk_text(text).unwrap();

        // Verify section indices are tracked
        let section_indices: Vec<_> = chunks
            .iter()
            .filter_map(|c| c.metadata.get("section_index").and_then(|v| v.as_i64()))
            .collect();

        assert!(!section_indices.is_empty());
    }

    #[test]
    fn a_sentence_over_the_limit_is_cut_not_dropped() {
        let chunker = HierarchicalChunker::new(10, 60, 5).unwrap();
        let long = "A very long sentence which goes well past the limit set for one chunk of text";
        let text = format!("{long}. Short. 3.14 in the end!");
        let chunks = chunker.chunk_text(&text).unwrap();
        assert!(chunks.iter().all(|c| c.text.chars().count() <= 60));
        for word in text.split_whitespace() {
            assert!(chunks.iter().any(|c| c.text.contains(word)), "lost {word}");
        }
    }

    #[test]
    fn two_pieces_of_a_section_overlap() {
        let chunker = HierarchicalChunker::new(20, 60, 15).unwrap();
        let chunks = chunker
            .chunk_text(&"alpha beta gamma. ".repeat(20))
            .unwrap();
        for pair in chunks.windows(2) {
            let start: String = pair[1].text.chars().take(6).collect();
            assert!(pair[0].text.contains(&start));
            assert!(pair[1].text.chars().count() <= 60);
        }
    }
}
