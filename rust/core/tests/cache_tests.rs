//! The two-level cache against a real Redis:
//! `KUMBUKUMBU_RAG_REDIS_URL=redis://127.0.0.1:6379 cargo test --test cache_tests -- --ignored`

use std::time::Duration;

use kumbukumbu_rag_core::{cache::CacheLayer, MultiLevelCache, RedisCache};

fn url() -> String {
    std::env::var("KUMBUKUMBU_RAG_REDIS_URL").expect("KUMBUKUMBU_RAG_REDIS_URL")
}

fn cache(prefix: &str, ttl: Option<Duration>) -> MultiLevelCache<String> {
    MultiLevelCache::new(16, &url(), prefix, ttl).unwrap()
}

const SHORT: Duration = Duration::from_millis(300);

#[tokio::test]
#[ignore = "needs Redis"]
async fn an_entry_ends_with_the_default_ttl_in_both_levels() {
    let cache = cache("default-ttl", Some(SHORT));
    cache.set("k", "v".into(), None).await.unwrap();
    assert_eq!(cache.get("k").await.unwrap().as_deref(), Some("v"));
    tokio::time::sleep(SHORT * 2).await;
    assert_eq!(cache.get("k").await.unwrap(), None);
}

#[tokio::test]
#[ignore = "needs Redis"]
async fn an_entry_read_from_redis_is_not_kept_longer_than_there() {
    let writer = cache("promotion", None);
    let reader = cache("promotion", Some(Duration::from_secs(3600)));
    writer.set("k", "v".into(), Some(SHORT)).await.unwrap();
    assert_eq!(reader.get("k").await.unwrap().as_deref(), Some("v"));
    tokio::time::sleep(SHORT * 2).await;
    assert_eq!(reader.get("k").await.unwrap(), None);
}

#[tokio::test]
#[ignore = "needs Redis"]
async fn clearing_a_cache_leaves_the_others() {
    let starred: RedisCache<String> = RedisCache::new(&url(), "clear*", None).unwrap();
    let other: RedisCache<String> = RedisCache::new(&url(), "clear-other", None).unwrap();
    starred.set("k", "v".into(), None).await.unwrap();
    other.set("k", "v".into(), None).await.unwrap();
    starred.clear().await.unwrap();
    assert_eq!(starred.get("k").await.unwrap(), None);
    assert_eq!(other.get("k").await.unwrap().as_deref(), Some("v"));
    other.clear().await.unwrap();
}

#[tokio::test]
#[ignore = "needs Redis"]
async fn any_ttl_is_accepted() {
    let cache = cache("any-ttl", None);
    for ttl in [Duration::ZERO, Duration::from_nanos(1), Duration::MAX] {
        cache.set("k", "v".into(), Some(ttl)).await.unwrap();
    }
    assert_eq!(cache.get("k").await.unwrap().as_deref(), Some("v"));
    cache.clear().await.unwrap();
}

#[tokio::test]
async fn a_cache_that_is_down_does_not_stop_the_answer() {
    let cache: MultiLevelCache<String> =
        MultiLevelCache::new(16, "redis://127.0.0.1:1", "down", None).unwrap();
    let value = cache
        .get_or_compute("k", None, || async { Ok("v".to_string()) })
        .await
        .unwrap();
    assert_eq!(value, "v");
}
