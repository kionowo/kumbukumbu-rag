use super::{utils, Chunker};
use crate::{models::ChunkWithMetadata, Result};
use std::collections::HashMap;

/// Hierarchical chunker that preserves multi-level document structure
/// Creates chunks at paragraph level with sub-chunk references
pub struct HierarchicalChunker {
    chunk_size: usize,
    #[allow(dead_code)]
    overlap: usize,
}

impl HierarchicalChunker {
    /// Create a new hierarchical chunker
    pub fn new(min_chunk_size: usize, max_chunk_size: usize, overlap: usize) -> Result<Self> {
        utils::validate_config(min_chunk_size, max_chunk_size, overlap)?;

        Ok(HierarchicalChunker {
            chunk_size: max_chunk_size,
            overlap,
        })
    }

    /// Split text into sections (paragraphs separated by double newlines)
    fn split_sections(&self, text: &str) -> Vec<(usize, String)> {
        let mut sections = Vec::new();
        let mut current_pos = 0;

        for section in text.split("\n\n") {
            let trimmed = section.trim();
            if !trimmed.is_empty() {
                sections.push((current_pos, trimmed.to_string()));
                current_pos += section.len() + 2; // +2 for the double newline
            }
        }

        sections
    }

    /// Create hierarchical chunks from sections
    fn create_hierarchical_chunks(
        &self,
        sections: Vec<(usize, String)>,
    ) -> Vec<(String, HashMap<String, serde_json::Value>)> {
        let mut chunks = Vec::new();

        for (section_idx, (_, section_text)) in sections.iter().enumerate() {
            // If section fits in max size, use it as a chunk
            if section_text.len() <= self.chunk_size {
                let mut metadata = HashMap::new();
                metadata.insert("section_index".to_string(), serde_json::json!(section_idx));
                metadata.insert("level".to_string(), serde_json::json!(0)); // Level 0: top-level
                chunks.push((section_text.clone(), metadata));
            } else {
                // Break section into smaller hierarchical chunks
                let sentences: Vec<&str> = section_text
                    .split(['.', '!', '?'])
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect();

                let mut current_chunk = Vec::new();
                let mut chunk_count = 0;

                for sentence in sentences {
                    // Try adding this sentence
                    let mut test_chunk = current_chunk.clone();
                    test_chunk.push(sentence);
                    let test_text = test_chunk.join(". ") + ".";

                    // If it exceeds max size and we have content, finalize the current chunk
                    if test_text.len() > self.chunk_size && !current_chunk.is_empty() {
                        let chunk_text = current_chunk.join(". ") + ".";
                        if !chunk_text.is_empty() && chunk_text.len() <= self.chunk_size {
                            let mut metadata = HashMap::new();
                            metadata.insert(
                                "section_index".to_string(),
                                serde_json::json!(section_idx),
                            );
                            metadata
                                .insert("chunk_index".to_string(), serde_json::json!(chunk_count));
                            metadata.insert("level".to_string(), serde_json::json!(1));
                            chunks.push((chunk_text, metadata));
                            chunk_count += 1;
                        }
                        // Start new chunk with current sentence
                        current_chunk = vec![sentence];
                    } else {
                        // Add sentence to current chunk
                        current_chunk.push(sentence);
                    }
                }

                // Add remaining chunk
                if !current_chunk.is_empty() {
                    let chunk_text = current_chunk.join(". ") + ".";
                    if !chunk_text.is_empty() {
                        let mut metadata = HashMap::new();
                        metadata
                            .insert("section_index".to_string(), serde_json::json!(section_idx));
                        metadata.insert("chunk_index".to_string(), serde_json::json!(chunk_count));
                        metadata.insert("level".to_string(), serde_json::json!(1));
                        chunks.push((chunk_text, metadata));
                    }
                }
            }
        }

        chunks
    }
}

impl Chunker for HierarchicalChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let sections = self.split_sections(text);
        if sections.is_empty() {
            return Ok(Vec::new());
        }

        let hierarchical_chunks = self.create_hierarchical_chunks(sections);
        if hierarchical_chunks.is_empty() {
            return Ok(Vec::new());
        }

        let total_chunks = hierarchical_chunks.len();

        Ok(hierarchical_chunks
            .into_iter()
            .enumerate()
            .map(|(index, (chunk_text, mut metadata))| {
                metadata.insert("strategy".to_string(), serde_json::json!("hierarchical"));
                metadata.insert("total_chunks".to_string(), serde_json::json!(total_chunks));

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
}
