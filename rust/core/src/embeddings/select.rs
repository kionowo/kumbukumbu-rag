//! Which embedder a program runs with, read from its environment: one rule for
//! the server and the command line.

use std::sync::Arc;

use super::{
    Backend, EmbeddingError, EmbeddingProvider, OpenAIEmbeddingProvider, RetryConfig, Selection,
};

const EMBEDDING_PREFIX: &str = "KUMBUKUMBU_RAG_EMBEDDING";

/// The variable a `KUMBUKUMBU_RAG_EMBEDDING_*` name was spelled as before the
/// shared selection, still read when the new one is unset.
fn legacy_embedding_var(var: &str) -> Option<&'static str> {
    match var.strip_prefix(EMBEDDING_PREFIX)? {
        "_MODEL_PATH" => Some("KUMBUKUMBU_EMBEDDING_MODEL_DIR"),
        "_MAX_SEQ_LENGTH" => Some("KUMBUKUMBU_EMBEDDING_MAX_SEQ"),
        "_BATCH_SIZE" => Some("KUMBUKUMBU_EMBEDDING_BATCH_SIZE"),
        _ => None,
    }
}

/// What to embed with: `None` for bag-of-words (asked BY NAME), else the
/// shared crate's [`Selection`] under `KUMBUKUMBU_RAG_EMBEDDING_*` — local
/// (default), openai, google, mistral, voyage and the self-hosted servers.
pub fn embedding_selection(
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<Selection>, EmbeddingError> {
    let named = lookup(&format!("{EMBEDDING_PREFIX}_PROVIDER"))
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if matches!(named.as_str(), "bow" | "bag_of_words" | "bagofwords") {
        return Ok(None);
    }
    let read = |var: &str| lookup(var).or_else(|| legacy_embedding_var(var).and_then(lookup));
    let mut selection = Selection::from_lookup(EMBEDDING_PREFIX, read)?;
    if selection.backend == Backend::Local
        && read(&format!("{EMBEDDING_PREFIX}_MODEL_PATH")).is_none()
    {
        // Try common locations
        let candidates = [std::path::PathBuf::from("./models/embedding")];
        if let Some(found) = candidates
            .iter()
            .find(|p| p.join("model.onnx").exists() && p.join("tokenizer.json").exists())
        {
            selection.local.model_dir = found.clone();
        }
    }
    Ok(Some(selection))
}

/// The provider of a [`Selection`]. A hosted service gets the shared backoff on
/// each HTTP request.
pub fn build_embedder(selection: &Selection) -> Result<Arc<dyn EmbeddingProvider>, EmbeddingError> {
    match selection.remote_config()? {
        Some(remote) => Ok(Arc::new(OpenAIEmbeddingProvider::new(
            remote.with_retry(RetryConfig::default()),
        ))),
        None => selection.build(),
    }
}
