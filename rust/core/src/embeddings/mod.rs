//! Embedding providers.
//!
//! The embedding implementation lives in the shared `kumbukumbu-embeddings`
//! crate (one home for the trait, the OpenAI client, the ONNX/BERT pipeline and
//! the cache, shared with kumbukumbu-asmis). This module re-exports it, so these names
//! must stay stable — downstream code imports the layer from here.

pub use kumbukumbu_embeddings::{
    CachedEmbeddingProvider, EmbeddingProvider, OnnxEmbeddingConfig, OnnxEmbeddingProvider,
    OpenAIEmbeddingConfig, OpenAIEmbeddingProvider,
};

/// Choosing a service, and saying what a text is for.
///
/// [`Provider`] names the services that serve the OpenAI embeddings shape, so
/// a deployment picks one in configuration rather than in code. [`Purpose`] and
/// [`Prefixes`] are how a model that marks a query differently from a document
/// gets told which it is being handed — a distinction this crate makes at every
/// call site, because embedding a query as a passage does not fail, it just
/// retrieves worse.
pub use kumbukumbu_embeddings::{Prefixes, Protocol, Provider, Purpose};

/// The configured choice of backend, read once by the shared crate.
pub use kumbukumbu_embeddings::{Backend, RetryConfig, Selection};

// Deciding whether a stored collection still matches the running model. Shared
// with kumbukumbu-asmis, which keeps its record in Postgres where this keeps one in a
// collection manifest — the decision is the same, the storage is not.
pub use kumbukumbu_embeddings::{space, SpaceMismatch, SpaceVerdict};

/// The embedding layer carries its OWN error type, distinct from
/// `kumbukumbu_rag_core::Error` — `EmbeddingProvider::embed` returns it. It is
/// re-exported here so implementors and callers can name it without taking a
/// direct dependency on the shared crate.
pub use kumbukumbu_embeddings::Error as EmbeddingError;
