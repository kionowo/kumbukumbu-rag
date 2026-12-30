use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("Document error: {0}")]
    DocumentError(String),

    #[error("Embedding error: {0}")]
    EmbeddingError(String),

    #[error("Storage error: {0}")]
    StorageError(String),

    #[error("Query error: {0}")]
    QueryError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),

    #[error("ONNX error: {0}")]
    OnnxError(String),

    #[error("Unknown error: {0}")]
    Unknown(String),

    #[error("Chunking error: {0}")]
    ChunkingError(String),

    #[error("Invalid configuration: {0}")]
    ConfigError(String),
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Error::Unknown(s.to_string())
    }
}

// Bridge the shared embeddings crate's error into ours, so `provider.embed(..)?`
// still propagates cleanly through this crate's `Result`.
impl From<kumbukumbu_embeddings::Error> for Error {
    fn from(e: kumbukumbu_embeddings::Error) -> Self {
        Error::EmbeddingError(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
