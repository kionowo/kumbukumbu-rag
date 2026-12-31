//! Words hashed into a vector: no model, no network, and no meaning either.

use super::{EmbeddingError, EmbeddingProvider};

/// Matches the words two texts share, not what they mean. For tests, and for
/// whoever asks for it by name.
pub struct BowEmbeddingProvider;

/// The width of its vectors.
pub const BOW_DIMENSION: usize = 384;

#[async_trait::async_trait]
impl EmbeddingProvider for BowEmbeddingProvider {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Ok(texts.iter().map(|t| bow_embed(t)).collect())
    }

    fn dims(&self) -> usize {
        BOW_DIMENSION
    }

    fn name(&self) -> &str {
        "bow-fallback"
    }
}

/// The vector of one text. Changing it changes what stored vectors mean.
pub fn bow_embed(text: &str) -> Vec<f32> {
    use std::hash::{Hash, Hasher};
    let mut vec = vec![0.0f32; BOW_DIMENSION];
    for word in text.to_lowercase().split_whitespace() {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        word.hash(&mut hasher);
        let idx = (hasher.finish() as usize) % BOW_DIMENSION;
        vec[idx] += 1.0;
    }
    let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}
