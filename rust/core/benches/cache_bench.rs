use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kumbukumbu_rag_core::{cache::CacheLayer, L1LruCache, MultiLevelCache};
use std::time::Duration;

/// Simple L1 cache benchmark (no Redis required).
fn bench_l1_cache(c: &mut Criterion) {
    let mut group = c.benchmark_group("l1_cache");
    group.sample_size(20);

    for &size in &[1_000usize, 10_000usize] {
        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(BenchmarkId::new("set_get", size), &size, |b, &s| {
            let rt = tokio::runtime::Runtime::new().unwrap();
            b.iter(|| {
                rt.block_on(async {
                    let cache: L1LruCache<String> = L1LruCache::new(s);
                    for i in 0..s {
                        let key = format!("key-{i}");
                        let val = format!("value-{i}");
                        cache.set(&key, val, None).await.unwrap();
                    }

                    for i in 0..s {
                        let key = format!("key-{i}");
                        let _ = cache.get(&key).await.unwrap();
                    }
                })
            })
        });
    }

    group.finish();
}

/// Multi-level cache benchmark (L1 + Redis). Requires `KUMBUKUMBU_RAG_REDIS_URL` env var.
fn bench_multi_level_cache(c: &mut Criterion) {
    let redis_url = match std::env::var("KUMBUKUMBU_RAG_REDIS_URL") {
        Ok(url) if !url.is_empty() => url,
        _ => return,
    };

    let mut group = c.benchmark_group("multi_level_cache");
    group.sample_size(10);

    let rt = tokio::runtime::Runtime::new().unwrap();

    for &size in &[1_000usize, 10_000usize] {
        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(BenchmarkId::new("set_get", size), &size, |b, &s| {
            let cache = rt.block_on(async {
                MultiLevelCache::<String>::new(
                    1_000,
                    &redis_url,
                    "cache_bench",
                    Some(Duration::from_secs(60)),
                )
                .expect("failed to create MultiLevelCache")
            });

            b.iter(|| {
                let cache = cache.clone();
                rt.block_on(async move {
                    for i in 0..s {
                        let key = format!("key-{i}");
                        let val = format!("value-{i}");
                        cache.set(&key, val.clone(), None).await.unwrap();
                    }

                    for i in 0..s {
                        let key = format!("key-{i}");
                        let _ = cache.get(&key).await.unwrap();
                    }
                })
            })
        });
    }

    group.finish();
}

criterion_group!(benches, bench_l1_cache, bench_multi_level_cache);
criterion_main!(benches);
