use crate::{
    models::{ChunkWithMetadata, ChunkingConfig, ChunkingStrategy},
    Error, Result,
};
use std::collections::HashMap;

/// Annotate chunks with metadata (chunk_id, index, total)
pub fn annotate_chunks(chunks: Vec<String>) -> Vec<ChunkWithMetadata> {
    let total_chunks = chunks.len();
    chunks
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
        .collect()
}

/// Validate chunking configuration with strategy-specific rules
pub fn validate_config(min_size: usize, max_size: usize, overlap: usize) -> Result<()> {
    if min_size == 0 {
        return Err(Error::ConfigError("min_chunk_size must be > 0".to_string()));
    }
    if max_size < min_size {
        return Err(Error::ConfigError(
            "max_chunk_size must be >= min_chunk_size".to_string(),
        ));
    }
    if overlap >= min_size {
        return Err(Error::ConfigError(
            "overlap must be < min_chunk_size".to_string(),
        ));
    }
    Ok(())
}

/// Validate full chunking configuration including strategy-specific fields
pub fn validate_full_config(config: &ChunkingConfig) -> Result<()> {
    // Validate basic sizes and overlap
    validate_config(config.min_chunk_size, config.max_chunk_size, config.overlap)?;

    // Validate strategy-specific fields
    if matches!(config.strategy, ChunkingStrategy::Semantic)
        && !(0.0..=1.0).contains(&config.similarity_threshold)
    {
        return Err(Error::ConfigError(
            "similarity_threshold must be between 0.0 and 1.0".to_string(),
        ));
    }

    Ok(())
}

/// Build a chunker from configuration
pub fn build_chunker(config: &ChunkingConfig) -> Result<Box<dyn super::Chunker>> {
    // Validate configuration
    validate_full_config(config)?;

    let chunker: Box<dyn super::Chunker> = match &config.strategy {
        ChunkingStrategy::Fixed => Box::new(super::FixedSizeChunker::new(
            config.min_chunk_size,
            config.overlap,
        )?),
        ChunkingStrategy::Sentence => Box::new(super::SentenceChunker::new(
            config.min_chunk_size,
            config.max_chunk_size,
        )?),
        ChunkingStrategy::Paragraph => Box::new(super::ParagraphChunker::new()),
        ChunkingStrategy::Semantic => Box::new(super::SemanticChunker::new(
            config.min_chunk_size,
            config.max_chunk_size,
            config.similarity_threshold,
        )?),
        ChunkingStrategy::Hierarchical => Box::new(super::HierarchicalChunker::new(
            config.min_chunk_size,
            config.max_chunk_size,
            config.overlap,
        )?),
    };

    Ok(chunker)
}

/// Find nearest word boundary before a given position
/// (Used for future semantic chunking enhancements)
#[allow(dead_code)]
pub fn find_word_boundary(text: &str, mut pos: usize) -> usize {
    if pos >= text.len() {
        return text.len();
    }

    // Ensure we're at a char boundary
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }

    // Search backwards for whitespace
    for (i, c) in text[..pos].char_indices().rev() {
        if c.is_whitespace() {
            return i + c.len_utf8();
        }
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_annotate_chunks() {
        let chunks = vec!["hello".to_string(), "world".to_string()];
        let annotated = annotate_chunks(chunks);
        assert_eq!(annotated.len(), 2);
        assert_eq!(annotated[0].chunk_id, "chunk_0");
        assert_eq!(annotated[0].chunk_index, 0);
        assert_eq!(annotated[0].total_chunks, 2);
        assert_eq!(annotated[1].chunk_id, "chunk_1");
        assert_eq!(annotated[1].chunk_index, 1);
    }

    #[test]
    fn test_validate_config_valid() {
        assert!(validate_config(100, 500, 50).is_ok());
    }

    #[test]
    fn test_validate_config_min_zero() {
        assert!(validate_config(0, 500, 50).is_err());
    }

    #[test]
    fn test_validate_config_max_less_than_min() {
        assert!(validate_config(500, 100, 50).is_err());
    }

    #[test]
    fn test_validate_config_overlap_too_large() {
        assert!(validate_config(100, 500, 100).is_err());
    }

    #[test]
    fn test_find_word_boundary() {
        let text = "hello world";
        let pos = find_word_boundary(text, 6); // After "world"
        assert_eq!(pos, 6); // Should be at "world"
    }
}
