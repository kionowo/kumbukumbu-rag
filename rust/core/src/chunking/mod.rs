//! Text chunking module for RAG
//!
//! Provides high-performance text chunking strategies:
//! - Fixed-size chunking with overlap
//! - Sentence-based chunking
//! - Paragraph-based chunking
//! - Semantic chunking using embeddings
//! - Hierarchical chunking for multi-level documents

mod fixed;
mod hierarchical;
mod paragraph;
mod semantic;
mod sentence;
mod utils;

pub use fixed::FixedSizeChunker;
pub use hierarchical::HierarchicalChunker;
pub use paragraph::ParagraphChunker;
pub use semantic::SemanticChunker;
pub use sentence::SentenceChunker;
pub use utils::{annotate_chunks, build_chunker, validate_config};

use crate::{models::ChunkWithMetadata, Result};

/// Trait for all chunking strategies
pub trait Chunker: Send + Sync {
    /// Chunk text into smaller pieces
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>>;
}
