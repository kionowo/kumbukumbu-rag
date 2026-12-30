use serde::{Deserialize, Serialize};

/// A document in the RAG system
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub content: String,
    pub metadata: DocumentMetadata,
}

/// Metadata associated with a document
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentMetadata {
    pub source: String,
    pub created_at: String,
    pub updated_at: String,
    pub tags: Vec<String>,
}

/// A chunk of text for embedding
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub id: String,
    pub document_id: String,
    pub text: String,
    pub embedding: Option<Vec<f32>>,
}

/// Query for RAG retrieval
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Query {
    pub text: String,
    pub k: usize,
    pub filters: Option<QueryFilters>,
}

/// Query filtering options
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryFilters {
    pub tags: Option<Vec<String>>,
    pub source: Option<String>,
}

/// Retrieved result from query
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalResult {
    pub chunks: Vec<Chunk>,
    pub scores: Vec<f32>,
}

/// Chunking strategy configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkingConfig {
    pub strategy: ChunkingStrategy,
    pub min_chunk_size: usize,
    pub max_chunk_size: usize,
    pub overlap: usize,
    pub similarity_threshold: f32,
}

/// Chunking strategy enum
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChunkingStrategy {
    Fixed,
    Sentence,
    Paragraph,
    Semantic,
    Hierarchical,
}

/// Chunk with metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkWithMetadata {
    pub text: String,
    pub chunk_id: String,
    pub chunk_index: usize,
    pub total_chunks: usize,
    pub sentence_span: Option<(usize, usize)>,
    #[serde(default)]
    pub metadata: std::collections::HashMap<String, serde_json::Value>,
}
