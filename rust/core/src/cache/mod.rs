//! High-performance multi-level cache module.
//!
//! Features:
//! - L1 in-memory LRU cache
//! - L2 Redis cache
//! - TTL-based expiration
//! - Content-hash based cache keys
//! - Query result caching helpers with invalidation
//! - Cache warming / preloading
//! - Basic metrics collection (hit rate, latency, size)

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blake3::Hasher as Blake3;
use lru::LruCache;
use serde::{de::DeserializeOwned, Serialize};

use crate::{Error, Result};

// -----------------------------------------------------------------------------
// Key generation
// -----------------------------------------------------------------------------

/// Generate a stable cache key by hashing the JSON serialization of `value`
/// and prefixing it with the given `namespace`.
pub fn generate_cache_key<T: Serialize>(namespace: &str, value: &T) -> Result<String> {
    let bytes = serde_json::to_vec(value).map_err(Error::SerializationError)?;

    let mut hasher = Blake3::new();
    hasher.update(&bytes);
    let hash = hasher.finalize();
    Ok(format!("{}:{}", namespace, hash.to_hex()))
}

// -----------------------------------------------------------------------------
// Cache layer trait
// -----------------------------------------------------------------------------

#[async_trait]
pub trait CacheLayer<V>: Send + Sync
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    async fn get(&self, key: &str) -> Result<Option<V>>;
    async fn set(&self, key: &str, value: V, ttl: Option<Duration>) -> Result<()>;
    async fn invalidate(&self, key: &str) -> Result<()>;
    async fn clear(&self) -> Result<()>;
}

// -----------------------------------------------------------------------------
// L1: In-memory LRU cache with TTL
// -----------------------------------------------------------------------------

#[derive(Clone)]
struct L1Entry<V> {
    value: V,
    expires_at: Option<Instant>,
}

impl<V> L1Entry<V> {
    fn is_expired(&self) -> bool {
        match self.expires_at {
            Some(t) => Instant::now() >= t,
            None => false,
        }
    }
}

pub struct L1LruCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    inner: Mutex<LruCache<String, L1Entry<V>>>,
}

impl<V> L1LruCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    /// Create a new L1 LRU cache with the given capacity (number of entries).
    pub fn new(capacity: usize) -> Self {
        use std::num::NonZeroUsize;
        let cap = NonZeroUsize::new(capacity.max(1)).unwrap();
        Self {
            inner: Mutex::new(LruCache::new(cap)),
        }
    }

    /// Return the current number of entries stored in the L1 cache.
    pub fn len(&self) -> usize {
        let cache = self.inner.lock().unwrap();
        cache.len()
    }

    /// Returns true if the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl<V> CacheLayer<V> for L1LruCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    async fn get(&self, key: &str) -> Result<Option<V>> {
        let mut cache = self.inner.lock().unwrap();
        if let Some(entry) = cache.get(key) {
            if entry.is_expired() {
                cache.pop(key);
                Ok(None)
            } else {
                Ok(Some(entry.value.clone()))
            }
        } else {
            Ok(None)
        }
    }

    async fn set(&self, key: &str, value: V, ttl: Option<Duration>) -> Result<()> {
        let mut cache = self.inner.lock().unwrap();
        let expires_at = ttl.map(|d| Instant::now() + d);
        cache.put(key.to_string(), L1Entry { value, expires_at });
        Ok(())
    }

    async fn invalidate(&self, key: &str) -> Result<()> {
        let mut cache = self.inner.lock().unwrap();
        cache.pop(key);
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        let mut cache = self.inner.lock().unwrap();
        cache.clear();
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// L2: Redis cache
// -----------------------------------------------------------------------------

pub struct RedisCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    client: redis::Client,
    key_prefix: String,
    default_ttl: Option<Duration>,
    _marker: std::marker::PhantomData<V>,
}

impl<V> RedisCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    /// Create a new Redis cache using the provided URL and key prefix.
    pub fn new(redis_url: &str, key_prefix: &str, default_ttl: Option<Duration>) -> Result<Self> {
        let client = redis::Client::open(redis_url)
            .map_err(|e| Error::StorageError(format!("Failed to open Redis client: {e}")))?;
        Ok(Self {
            client,
            key_prefix: key_prefix.to_string(),
            default_ttl,
            _marker: std::marker::PhantomData,
        })
    }

    fn namespaced_key(&self, key: &str) -> String {
        format!("{}:{}", self.key_prefix, key)
    }
}

#[async_trait]
impl<V> CacheLayer<V> for RedisCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    async fn get(&self, key: &str) -> Result<Option<V>> {
        use redis::AsyncCommands;
        let mut conn = self
            .client
            .get_multiplexed_async_connection()
            .await
            .map_err(|e| Error::StorageError(format!("Redis connection error: {e}")))?;

        let key = self.namespaced_key(key);
        let data: Option<Vec<u8>> = conn
            .get(key)
            .await
            .map_err(|e| Error::StorageError(format!("Redis GET error: {e}")))?;

        if let Some(bytes) = data {
            let value = serde_json::from_slice(&bytes).map_err(Error::SerializationError)?;
            Ok(Some(value))
        } else {
            Ok(None)
        }
    }

    async fn set(&self, key: &str, value: V, ttl: Option<Duration>) -> Result<()> {
        use redis::AsyncCommands;
        let mut conn = self
            .client
            .get_multiplexed_async_connection()
            .await
            .map_err(|e| Error::StorageError(format!("Redis connection error: {e}")))?;

        let key = self.namespaced_key(key);
        let bytes = serde_json::to_vec(&value).map_err(Error::SerializationError)?;
        let ttl = ttl.or(self.default_ttl);

        if let Some(ttl) = ttl {
            let seconds = ttl.as_secs();
            conn.set_ex::<_, _, ()>(key, bytes, seconds)
                .await
                .map_err(|e| Error::StorageError(format!("Redis SETEX error: {e}")))?;
        } else {
            conn.set::<_, _, ()>(key, bytes)
                .await
                .map_err(|e| Error::StorageError(format!("Redis SET error: {e}")))?;
        }
        Ok(())
    }

    async fn invalidate(&self, key: &str) -> Result<()> {
        use redis::AsyncCommands;
        let mut conn = self
            .client
            .get_multiplexed_async_connection()
            .await
            .map_err(|e| Error::StorageError(format!("Redis connection error: {e}")))?;

        let key = self.namespaced_key(key);
        let _: i64 = conn
            .del(key)
            .await
            .map_err(|e| Error::StorageError(format!("Redis DEL error: {e}")))?;
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        // Implemented as a best-effort namespace clear using a SCAN + DEL loop.
        use redis::AsyncCommands;
        let mut conn = self
            .client
            .get_multiplexed_async_connection()
            .await
            .map_err(|e| Error::StorageError(format!("Redis connection error: {e}")))?;

        let pattern = format!("{}:*", self.key_prefix);
        let mut cursor: u64 = 0;
        loop {
            let (next_cursor, keys): (u64, Vec<String>) = redis::cmd("SCAN")
                .cursor_arg(cursor)
                .arg("MATCH")
                .arg(&pattern)
                .query_async(&mut conn)
                .await
                .map_err(|e| Error::StorageError(format!("Redis SCAN error: {e}")))?;

            if !keys.is_empty() {
                let _: () = conn
                    .del(keys)
                    .await
                    .map_err(|e| Error::StorageError(format!("Redis DEL error: {e}")))?;
            }

            if next_cursor == 0 {
                break;
            }
            cursor = next_cursor;
        }
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
pub struct CacheMetrics {
    pub l1_hits: AtomicU64,
    pub l2_hits: AtomicU64,
    pub misses: AtomicU64,
    pub total_gets: AtomicU64,
    pub total_get_latency_ns: AtomicU64,
    pub total_set_latency_ns: AtomicU64,
    /// Approximate number of entries currently stored in L1.
    pub l1_size: AtomicU64,
}

impl CacheMetrics {
    pub fn record_get(&self, level: Option<u8>, latency: Duration, hit: bool) {
        self.total_gets.fetch_add(1, Ordering::Relaxed);
        self.total_get_latency_ns
            .fetch_add(latency.as_nanos() as u64, Ordering::Relaxed);
        if hit {
            match level {
                Some(1) => {
                    self.l1_hits.fetch_add(1, Ordering::Relaxed);
                }
                Some(2) => {
                    self.l2_hits.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_set(&self, latency: Duration) {
        self.total_set_latency_ns
            .fetch_add(latency.as_nanos() as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> CacheMetricsSnapshot {
        let l1_hits = self.l1_hits.load(Ordering::Relaxed);
        let l2_hits = self.l2_hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total_gets = self.total_gets.load(Ordering::Relaxed);
        let total_get_latency_ns = self.total_get_latency_ns.load(Ordering::Relaxed);
        let total_set_latency_ns = self.total_set_latency_ns.load(Ordering::Relaxed);
        let l1_size = self.l1_size.load(Ordering::Relaxed);

        CacheMetricsSnapshot {
            l1_hits,
            l2_hits,
            misses,
            total_gets,
            hit_rate: if total_gets > 0 {
                (l1_hits + l2_hits) as f64 / total_gets as f64
            } else {
                0.0
            },
            avg_get_latency_ns: if total_gets > 0 {
                total_get_latency_ns as f64 / total_gets as f64
            } else {
                0.0
            },
            total_get_latency_ns,
            total_set_latency_ns,
            l1_size,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CacheMetricsSnapshot {
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub misses: u64,
    pub total_gets: u64,
    pub hit_rate: f64,
    pub avg_get_latency_ns: f64,
    pub total_get_latency_ns: u64,
    pub total_set_latency_ns: u64,
    /// Approximate number of entries currently stored in L1.
    pub l1_size: u64,
}

// -----------------------------------------------------------------------------
// Multi-level cache
// -----------------------------------------------------------------------------

#[derive(Clone)]
pub struct MultiLevelCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    l1: Arc<L1LruCache<V>>,
    l2: Arc<RedisCache<V>>,
    metrics: Arc<CacheMetrics>,
    /// TTL to apply to entries promoted from L2 into L1.
    promotion_ttl: Option<Duration>,
}

impl<V> MultiLevelCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    pub fn new(
        l1_capacity: usize,
        redis_url: &str,
        redis_prefix: &str,
        default_ttl: Option<Duration>,
    ) -> Result<Self> {
        let l1 = Arc::new(L1LruCache::new(l1_capacity));
        let promotion_ttl = default_ttl;
        let l2 = Arc::new(RedisCache::new(redis_url, redis_prefix, default_ttl)?);
        Ok(Self {
            l1,
            l2,
            metrics: Arc::new(CacheMetrics::default()),
            promotion_ttl,
        })
    }

    pub fn metrics(&self) -> Arc<CacheMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Recompute and store the current L1 size in the metrics.
    fn update_l1_size_metric(&self) {
        let size = self.l1.len() as u64;
        self.metrics.l1_size.store(size, Ordering::Relaxed);
    }

    /// Get a value from the cache, checking L1 then L2.
    pub async fn get(&self, key: &str) -> Result<Option<V>> {
        let start = Instant::now();

        // L1
        if let Some(v) = self.l1.get(key).await? {
            self.metrics.record_get(Some(1), start.elapsed(), true);
            return Ok(Some(v));
        }

        // L2
        if let Some(v) = self.l2.get(key).await? {
            // Populate L1 for faster subsequent access, using the configured promotion TTL.
            self.l1.set(key, v.clone(), self.promotion_ttl).await?;
            self.update_l1_size_metric();
            self.metrics.record_get(Some(2), start.elapsed(), true);
            return Ok(Some(v));
        }

        self.metrics.record_get(None, start.elapsed(), false);
        Ok(None)
    }

    /// Set a value into both L1 and L2.
    pub async fn set(&self, key: &str, value: V, ttl: Option<Duration>) -> Result<()> {
        let start = Instant::now();
        self.l1.set(key, value.clone(), ttl).await?;
        self.update_l1_size_metric();
        self.l2.set(key, value, ttl).await?;
        self.metrics.record_set(start.elapsed());
        Ok(())
    }

    /// Invalidate a key from both levels.
    pub async fn invalidate(&self, key: &str) -> Result<()> {
        self.l1.invalidate(key).await?;
        self.update_l1_size_metric();
        self.l2.invalidate(key).await?;
        Ok(())
    }

    /// Clear all entries from both levels.
    pub async fn clear(&self) -> Result<()> {
        self.l1.clear().await?;
        self.update_l1_size_metric();
        self.l2.clear().await?;
        Ok(())
    }

    /// Get a cached value, computing and populating it on miss.
    pub async fn get_or_compute<F, Fut>(&self, key: &str, ttl: Option<Duration>, f: F) -> Result<V>
    where
        F: FnOnce() -> Fut + Send,
        Fut: std::future::Future<Output = Result<V>> + Send,
    {
        if let Some(v) = self.get(key).await? {
            return Ok(v);
        }

        let value = f().await?;
        self.set(key, value.clone(), ttl).await?;
        Ok(value)
    }

    /// Warm the cache with a set of precomputed key/value pairs.
    pub async fn warm(&self, items: &[(String, V)], ttl: Option<Duration>) -> Result<()> {
        for (key, value) in items {
            self.set(key, value.clone(), ttl).await?;
        }
        Ok(())
    }

    /// Preload the cache by computing values for the provided keys using
    /// the given loader function.
    pub async fn preload<F, Fut>(
        &self,
        keys: &[String],
        ttl: Option<Duration>,
        loader: F,
    ) -> Result<()>
    where
        F: Fn(&str) -> Fut + Send + Sync,
        Fut: std::future::Future<Output = Result<V>> + Send,
    {
        for key in keys {
            let v = loader(key).await?;
            self.set(key, v, ttl).await?;
        }
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Query result caching helpers
// -----------------------------------------------------------------------------

impl<V> MultiLevelCache<V>
where
    V: Clone + Send + Sync + Serialize + DeserializeOwned + 'static,
{
    /// Cache a query result, where the key is derived from a namespace and
    /// an arbitrary serializable input.
    pub async fn cached_query<T, F, Fut>(
        &self,
        namespace: &str,
        input: &T,
        ttl: Option<Duration>,
        loader: F,
    ) -> Result<V>
    where
        T: Serialize + Send + Sync,
        F: FnOnce() -> Fut + Send,
        Fut: std::future::Future<Output = Result<V>> + Send,
    {
        let key = generate_cache_key(namespace, input)?;
        self.get_or_compute(&key, ttl, loader).await
    }

    /// Invalidate all cached results for a particular input.
    pub async fn invalidate_query<T>(&self, namespace: &str, input: &T) -> Result<()>
    where
        T: Serialize + Send + Sync,
    {
        let key = generate_cache_key(namespace, input)?;
        self.invalidate(&key).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_l1_lru_basic() {
        let cache: L1LruCache<String> = L1LruCache::new(2);
        cache.set("a", "1".to_string(), None).await.unwrap();
        cache.set("b", "2".to_string(), None).await.unwrap();
        assert_eq!(cache.get("a").await.unwrap(), Some("1".to_string()));

        // Insert third item, should evict least recently used (b or a depending on access).
        cache.set("c", "3".to_string(), None).await.unwrap();
        let _ = cache.get("c").await.unwrap();
    }

    #[tokio::test]
    async fn test_l1_ttl_expiration() {
        let cache: L1LruCache<String> = L1LruCache::new(10);
        cache
            .set("a", "1".to_string(), Some(Duration::from_millis(10)))
            .await
            .unwrap();
        assert_eq!(cache.get("a").await.unwrap(), Some("1".to_string()));
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert_eq!(cache.get("a").await.unwrap(), None);
    }

    #[test]
    fn test_generate_cache_key() {
        let key1 = generate_cache_key("test", &"hello").unwrap();
        let key2 = generate_cache_key("test", &"hello").unwrap();
        assert_eq!(key1, key2);
        let key3 = generate_cache_key("test", &"world").unwrap();
        assert_ne!(key1, key3);
    }
}
