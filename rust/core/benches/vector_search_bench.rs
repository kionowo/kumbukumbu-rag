use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kumbukumbu_rag_core::{
    mmr_rerank_from_matrix, retrieval::distance::DistanceMetric, BM25Index, CosineSimilarity,
    DotProduct, HybridSearch, HybridSearchConfig, InMemoryVectorStore, L2Distance, MMRConfig,
    QdrantVectorStore, QdrantVectorStoreConfig,
};
use std::hint::black_box;
use tokio::runtime::Runtime;

#[allow(unused_imports)]
use kumbukumbu_rag_core::retrieval::VectorStore;

/// Generate test vectors
fn generate_vectors(dim: usize, count: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|i| {
            (0..dim)
                .map(|j| {
                    let seed = (i * dim + j) as f32;
                    (seed * 997.0) % 1000.0 / 1000.0
                })
                .collect()
        })
        .collect()
}

fn bench_distance_metrics(c: &mut Criterion) {
    let mut group = c.benchmark_group("distance_metrics");

    for dim in [128, 512, 1536].iter() {
        group.throughput(Throughput::Elements(*dim as u64));
        let vectors = generate_vectors(*dim, 100);
        let query = black_box(generate_vectors(*dim, 1)[0].clone());

        group.bench_with_input(BenchmarkId::new("cosine", dim), dim, |b, _| {
            b.iter(|| {
                vectors
                    .iter()
                    .map(|v| {
                        CosineSimilarity
                            .distance(black_box(&query), black_box(v))
                            .unwrap_or(0.0)
                    })
                    .sum::<f32>()
            })
        });

        group.bench_with_input(BenchmarkId::new("dot_product", dim), dim, |b, _| {
            b.iter(|| {
                vectors
                    .iter()
                    .map(|v| {
                        DotProduct
                            .distance(black_box(&query), black_box(v))
                            .unwrap_or(0.0)
                    })
                    .sum::<f32>()
            })
        });

        group.bench_with_input(BenchmarkId::new("l2", dim), dim, |b, _| {
            b.iter(|| {
                vectors
                    .iter()
                    .map(|v| {
                        L2Distance
                            .distance(black_box(&query), black_box(v))
                            .unwrap_or(0.0)
                    })
                    .sum::<f32>()
            })
        });
    }

    group.finish();
}

// Disabled: This benchmark creates 100,000 vectors per iteration and hangs
#[allow(dead_code)]
fn bench_similarity_search(_c: &mut Criterion) {}

fn bench_mmr_reranking(c: &mut Criterion) {
    let mut group = c.benchmark_group("mmr_reranking");

    for k in [10, 50, 100].iter() {
        let config = MMRConfig::new(0.6, *k);

        // Create similarity matrix
        let size = 100;
        let matrix: Vec<Vec<f32>> = (0..size)
            .map(|i| {
                (0..size)
                    .map(|j| {
                        if i == j {
                            1.0
                        } else {
                            0.5 * ((i as f32 - j as f32).abs().recip())
                        }
                    })
                    .collect()
            })
            .collect();

        let candidate_ids: Vec<u64> = (0..size as u64).collect();

        group.bench_with_input(BenchmarkId::new("mmr", k), k, |b, _| {
            b.iter(|| {
                mmr_rerank_from_matrix(
                    0,
                    black_box(&matrix),
                    black_box(&candidate_ids),
                    black_box(config.clone()),
                )
            })
        });
    }

    group.finish();
}

fn bench_bm25_indexing(c: &mut Criterion) {
    let mut group = c.benchmark_group("bm25_indexing");

    let documents = [
        "the quick brown fox jumps over the lazy dog",
        "a fast red fox leaps above a slow dog",
        "python machine learning algorithms for data science",
        "rust programming language systems performance",
        "vector databases for similarity search applications",
    ];

    group.bench_function("index_5_documents", |b| {
        b.iter(|| {
            let mut index = BM25Index::new();
            for (i, doc) in documents.iter().enumerate() {
                index.index_document(i as u64, black_box(doc));
            }
            index
        })
    });

    let mut index = BM25Index::new();
    for (i, doc) in documents.iter().enumerate() {
        index.index_document(i as u64, doc);
    }

    group.bench_function("search_5_documents", |b| {
        b.iter(|| index.search(black_box("fox"), 5))
    });

    group.finish();
}

fn bench_bm25_large(c: &mut Criterion) {
    let mut group = c.benchmark_group("bm25_large");
    group.sample_size(10);

    let mut index = BM25Index::new();
    for i in 0..1000 {
        let doc = format!(
            "document {} contains machine learning algorithms and data science techniques {}",
            i,
            i * 997
        );
        index.index_document(i as u64, &doc);
    }

    group.bench_function("search_1000_documents", |b| {
        b.iter(|| index.search(black_box("machine learning"), 10))
    });

    group.finish();
}

fn bench_hybrid_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("hybrid_search");
    group.sample_size(10);
    group.throughput(Throughput::Elements(100));

    let config = HybridSearchConfig::new(0.6, 0.4);
    let mut hybrid = HybridSearch::new(config);

    // Index documents
    for i in 0..100 {
        let text = format!(
            "document {} about machine learning and data science {}",
            i, i
        );
        hybrid.index_document(i as u64, &text);
    }

    let vectors = generate_vectors(512, 100);
    let query_vec = generate_vectors(512, 1)[0].clone();

    group.bench_function("hybrid_vector_bm25", |b| {
        b.iter(|| {
            let vector_results = vectors
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let sim = CosineSimilarity.distance(&query_vec, v).unwrap_or(0.0);
                    kumbukumbu_rag_core::ScoredResult {
                        id: i as u64,
                        score: sim,
                        payload: None,
                    }
                })
                .collect();

            hybrid.search(black_box("machine learning"), black_box(vector_results), 10)
        })
    });

    group.finish();
}

/// End-to-end benchmark using the VectorStore trait with the in-memory backend.
/// This approximates a full retrieval path and is used as a baseline for the
/// "100x faster than Python" latency and throughput target.
#[allow(dead_code)]
fn bench_vectorstore_in_memory(c: &mut Criterion) {
    let rt = Runtime::new().expect("failed to create Tokio runtime");
    let mut group = c.benchmark_group("vectorstore_in_memory");
    group.sample_size(10);

    for size in [1000usize, 10_000usize].iter() {
        group.throughput(Throughput::Elements(*size as u64));
        let vectors = generate_vectors(512, *size);
        let query = vectors[0].clone();

        group.bench_with_input(BenchmarkId::new("in_memory_k10", size), size, |b, _| {
            b.iter(|| {
                rt.block_on(async {
                    let store = InMemoryVectorStore::new(512);
                    for (i, vec) in vectors.iter().enumerate() {
                        store.upsert(i as u64, vec.clone(), None).await.unwrap();
                    }
                    let _ = store.search(&query, 10).await.unwrap();
                })
            })
        });
    }

    group.finish();
}

/// Qdrant-backed VectorStore benchmark. This benchmark is only active when a
/// Qdrant endpoint is provided via the `KUMBUKUMBU_RAG_QDRANT_URL` environment variable. It is
/// intended to measure end-to-end latency through a real vector database.
#[allow(dead_code)]
fn bench_vectorstore_qdrant(c: &mut Criterion) {
    let url = match std::env::var("KUMBUKUMBU_RAG_QDRANT_URL") {
        Ok(u) => u,
        Err(_) => {
            // Skip registering this benchmark if no Qdrant instance is configured.
            return;
        }
    };

    let rt = Runtime::new().expect("failed to create Tokio runtime");
    let mut group = c.benchmark_group("vectorstore_qdrant");
    group.sample_size(10);
    group.throughput(Throughput::Elements(100));

    let vectors = generate_vectors(128, 100);
    let query = vectors[0].clone();

    group.bench_function("qdrant_upsert_and_search_k10", |b| {
        b.iter(|| {
            rt.block_on(async {
                let config = QdrantVectorStoreConfig::new(&url, "kumbukumbu_bench", 128)
                    .with_metric("cosine");
                let store = QdrantVectorStore::new(config).await.unwrap();
                store.clear().await.unwrap();

                for (i, vec) in vectors.iter().enumerate() {
                    store.upsert(i as u64, vec.clone(), None).await.unwrap();
                }

                let _ = store.search(&query, 10).await.unwrap();
            })
        })
    });

    group.finish();
}

// Async benchmarks disabled due to incomplete VectorStore async infrastructure
criterion_group!(
    benches,
    bench_distance_metrics,
    bench_mmr_reranking,
    bench_bm25_indexing,
    bench_bm25_large,
    bench_hybrid_search,
    // bench_vectorstore_in_memory,
    // bench_vectorstore_qdrant,
    // bench_similarity_search - disabled (hangs with 100k vectors per iteration)
);
criterion_main!(benches);
