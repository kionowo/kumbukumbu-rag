//! Distance metrics for vector similarity calculations.
//!
//! Provides cosine similarity, dot product, and L2 distance metrics
//! optimized for ML/vector search applications.

/// Result type for distance metric operations
pub type Result<T> = std::result::Result<T, DistanceError>;

/// Errors that can occur during distance calculations
#[derive(Debug, Clone)]
pub enum DistanceError {
    /// Vectors have different dimensions
    DimensionMismatch { expected: usize, actual: usize },
    /// Vector has zero magnitude (cannot normalize for cosine)
    ZeroMagnitude,
    /// Invalid distance metric configuration
    InvalidConfig(String),
}

impl std::fmt::Display for DistanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DistanceError::DimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "Dimension mismatch: expected {}, got {}",
                    expected, actual
                )
            }
            DistanceError::ZeroMagnitude => {
                write!(f, "Vector has zero magnitude")
            }
            DistanceError::InvalidConfig(msg) => {
                write!(f, "Invalid configuration: {}", msg)
            }
        }
    }
}

impl std::error::Error for DistanceError {}

/// Trait for distance metrics between vectors
pub trait DistanceMetric: Send + Sync {
    /// Calculate distance/similarity between two vectors
    /// Higher scores indicate greater similarity (except L2 where lower is better)
    fn distance(&self, a: &[f32], b: &[f32]) -> Result<f32>;

    /// Name of the distance metric
    fn name(&self) -> &str;
}

/// Cosine similarity: measures angle between vectors
/// Result: [-1.0, 1.0] where 1.0 is identical, 0.0 is orthogonal, -1.0 is opposite
/// Requires normalized vectors for best performance
#[derive(Debug, Clone, Copy)]
pub struct CosineSimilarity;

impl DistanceMetric for CosineSimilarity {
    fn distance(&self, a: &[f32], b: &[f32]) -> Result<f32> {
        if a.len() != b.len() {
            return Err(DistanceError::DimensionMismatch {
                expected: a.len(),
                actual: b.len(),
            });
        }
        if a.is_empty() {
            return Err(DistanceError::InvalidConfig(
                "Vectors cannot be empty".to_string(),
            ));
        }

        let mut dot_product = 0.0_f32;
        let mut norm_a_sq = 0.0_f32;
        let mut norm_b_sq = 0.0_f32;

        for i in 0..a.len() {
            dot_product += a[i] * b[i];
            norm_a_sq += a[i] * a[i];
            norm_b_sq += b[i] * b[i];
        }

        let norm_a = norm_a_sq.sqrt();
        let norm_b = norm_b_sq.sqrt();

        if norm_a == 0.0 || norm_b == 0.0 {
            return Err(DistanceError::ZeroMagnitude);
        }

        Ok(dot_product / (norm_a * norm_b))
    }

    fn name(&self) -> &str {
        "cosine"
    }
}

/// Dot product: inner product of vectors
/// Result: unbounded, depends on vector magnitudes
/// Suitable for normalized vectors where it equals cosine similarity
#[derive(Debug, Clone, Copy)]
pub struct DotProduct;

impl DistanceMetric for DotProduct {
    fn distance(&self, a: &[f32], b: &[f32]) -> Result<f32> {
        if a.len() != b.len() {
            return Err(DistanceError::DimensionMismatch {
                expected: a.len(),
                actual: b.len(),
            });
        }
        if a.is_empty() {
            return Err(DistanceError::InvalidConfig(
                "Vectors cannot be empty".to_string(),
            ));
        }

        let mut result = 0.0_f32;
        for i in 0..a.len() {
            result += a[i] * b[i];
        }

        Ok(result)
    }

    fn name(&self) -> &str {
        "dot_product"
    }
}

/// L2 Distance: Euclidean distance
/// Result: [0, ∞) where 0 is identical
/// IMPORTANT: Lower distances indicate greater similarity (inverse of others)
#[derive(Debug, Clone, Copy)]
pub struct L2Distance;

impl DistanceMetric for L2Distance {
    fn distance(&self, a: &[f32], b: &[f32]) -> Result<f32> {
        if a.len() != b.len() {
            return Err(DistanceError::DimensionMismatch {
                expected: a.len(),
                actual: b.len(),
            });
        }
        if a.is_empty() {
            return Err(DistanceError::InvalidConfig(
                "Vectors cannot be empty".to_string(),
            ));
        }

        let mut sum_sq = 0.0_f32;
        for i in 0..a.len() {
            let diff = a[i] - b[i];
            sum_sq += diff * diff;
        }

        Ok(sum_sq.sqrt())
    }

    fn name(&self) -> &str {
        "l2"
    }
}

/// L2 Distance Squared: faster than L2 since it skips sqrt
/// Result: [0, ∞) where 0 is identical
/// IMPORTANT: Lower distances indicate greater similarity
#[derive(Debug, Clone, Copy)]
pub struct L2DistanceSquared;

impl DistanceMetric for L2DistanceSquared {
    fn distance(&self, a: &[f32], b: &[f32]) -> Result<f32> {
        if a.len() != b.len() {
            return Err(DistanceError::DimensionMismatch {
                expected: a.len(),
                actual: b.len(),
            });
        }
        if a.is_empty() {
            return Err(DistanceError::InvalidConfig(
                "Vectors cannot be empty".to_string(),
            ));
        }

        let mut sum_sq = 0.0_f32;
        for i in 0..a.len() {
            let diff = a[i] - b[i];
            sum_sq += diff * diff;
        }

        Ok(sum_sq)
    }

    fn name(&self) -> &str {
        "l2_squared"
    }
}

/// Vector normalization utilities
pub mod normalize {
    use super::Result;

    /// Normalize vector to unit length using L2 norm
    pub fn normalize_l2(vec: &mut [f32]) -> Result<()> {
        if vec.is_empty() {
            return Err(super::DistanceError::InvalidConfig(
                "Cannot normalize empty vector".to_string(),
            ));
        }

        let mut norm_sq = 0.0_f32;
        for &v in vec.iter() {
            norm_sq += v * v;
        }

        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            return Err(super::DistanceError::ZeroMagnitude);
        }

        for v in vec.iter_mut() {
            *v /= norm;
        }

        Ok(())
    }

    /// Get the L2 norm of a vector without modifying it
    pub fn l2_norm(vec: &[f32]) -> Result<f32> {
        if vec.is_empty() {
            return Err(super::DistanceError::InvalidConfig(
                "Cannot compute norm of empty vector".to_string(),
            ));
        }

        let mut norm_sq = 0.0_f32;
        for &v in vec.iter() {
            norm_sq += v * v;
        }

        Ok(norm_sq.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_identical_vectors() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        let metric = CosineSimilarity;
        let result = metric.distance(&a, &b).unwrap();
        assert!((result - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal_vectors() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        let metric = CosineSimilarity;
        let result = metric.distance(&a, &b).unwrap();
        assert!(result.abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_opposite_vectors() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![-1.0, 0.0, 0.0];
        let metric = CosineSimilarity;
        let result = metric.distance(&a, &b).unwrap();
        assert!((result - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_normalized() {
        let a = vec![0.6, 0.8];
        let b = vec![0.6, 0.8];
        let metric = CosineSimilarity;
        let result = metric.distance(&a, &b).unwrap();
        assert!((result - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_dot_product_basic() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let metric = DotProduct;
        let result = metric.distance(&a, &b).unwrap();
        assert!((result - 32.0).abs() < 1e-6); // 1*4 + 2*5 + 3*6
    }

    #[test]
    fn test_l2_distance_identical() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![1.0, 2.0, 3.0];
        let metric = L2Distance;
        let result = metric.distance(&a, &b).unwrap();
        assert!(result.abs() < 1e-6);
    }

    #[test]
    fn test_l2_distance_basic() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        let metric = L2Distance;
        let result = metric.distance(&a, &b).unwrap();
        assert!((result - 5.0).abs() < 1e-6); // sqrt(9 + 16)
    }

    #[test]
    fn test_l2_distance_squared() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        let metric = L2DistanceSquared;
        let result = metric.distance(&a, &b).unwrap();
        assert!((result - 25.0).abs() < 1e-6); // 9 + 16
    }

    #[test]
    fn test_dimension_mismatch() {
        let a = vec![1.0, 2.0];
        let b = vec![1.0, 2.0, 3.0];
        let metric = CosineSimilarity;
        match metric.distance(&a, &b) {
            Err(DistanceError::DimensionMismatch { .. }) => {}
            _ => panic!("Expected dimension mismatch error"),
        }
    }

    #[test]
    fn test_normalize_l2() {
        let mut vec = vec![3.0, 4.0];
        normalize::normalize_l2(&mut vec).unwrap();
        assert!((vec[0] - 0.6).abs() < 1e-6);
        assert!((vec[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_l2_norm() {
        let vec = vec![3.0, 4.0];
        let norm = normalize::l2_norm(&vec).unwrap();
        assert!((norm - 5.0).abs() < 1e-6);
    }
}
