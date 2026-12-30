use criterion::{criterion_group, criterion_main, Criterion};
// Unused imports - benchmarks disabled
// use criterion::{black_box, BenchmarkId, Throughput};
// use kumbukumbu_rag_core::{
//     EmbeddingProvider,
//     OpenAIEmbeddingProvider, OpenAIEmbeddingConfig,
//     SentenceTransformerEmbeddingProvider, SentenceTransformerConfig,
// };

// Generate synthetic texts of approximately `len` characters.
/*
fn make_texts(count: usize, len: usize) -> Vec<String> {
    let base = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. ";
    (0..count)
        .map(|i| {
            let mut s = String::new();
            while s.len() < len {
                s.push_str(base);
            }
            s.push_str(&format!("#{i}"));
            s
        })
        .collect()
}
*/

// Benchmark OpenAI embeddings end-to-end.
//
// This benchmark is disabled unless `OPENAI_API_KEY` is set. It is intended
// to provide concrete latency/throughput numbers you can compare against a
// Python baseline to validate the 5x-faster-than-Python target.
/*
fn bench_openai_embeddings(c: &mut Criterion) {
    let api_key = match std::env::var("OPENAI_API_KEY") {
        Ok(k) if !k.is_empty() => k,
        _ => return, // skip if no key configured
    };

    let base_url = std::env::var("OPENAI_BASE_URL")
        .unwrap_or_else(|_| "https://api.openai.com".to_string());
    let model = std::env::var("OPENAI_EMBEDDING_MODEL")
        .unwrap_or_else(|_| "text-embedding-3-small".to_string());

    // Known dims for text-embedding-3-small; override via env if needed
    let dims: usize = std::env::var("OPENAI_EMBEDDING_DIMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1536);

    let config = OpenAIEmbeddingConfig::new(base_url, model, api_key, dims);
    let provider = OpenAIEmbeddingProvider::new(config);

    let mut group = c.benchmark_group("openai_embeddings");
    group.sample_size(10);

    for batch in [8usize, 32usize].iter() {
        let texts = make_texts(*batch, 256);
        group.throughput(Throughput::Elements(*batch as u64));

        let texts = texts; // move into closure
        let rt = tokio::runtime::Runtime::new().unwrap();
        group.bench_with_input(
            BenchmarkId::new("remote_batch", batch),
            batch,
            |b, _| {
                let provider = provider.clone();
                let rt = &rt;
                b.iter(|| {
                    let provider = provider.clone();
                    let texts = texts.clone();
                    rt.block_on(async move {
                        let _ = provider.embed(black_box(&texts)).await.unwrap();
                    })
                })
            },
        );
    }

    group.finish();
}
*/

// Benchmark local sentence-transformers provider (Candle-based).
//
// This benchmark is disabled unless `ST_TOKENIZER_PATH` and `ST_WEIGHTS_PATH`
// are set. It measures local embedding throughput on CPU/GPU and should be
// compared against the OpenAI benchmark and a Python baseline to assess the
// 5x-faster-than-Python goal.
/*
fn bench_sentence_transformer_embeddings(c: &mut Criterion) {
    let tokenizer_path = match std::env::var("ST_TOKENIZER_PATH") {
        Ok(p) if !p.is_empty() => p,
        _ => return,
    };
    let weights_path = match std::env::var("ST_WEIGHTS_PATH") {
        Ok(p) if !p.is_empty() => p,
        _ => return,
    };

    let dims: usize = std::env::var("ST_EMBEDDING_DIMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(768);
    let use_gpu = std::env::var("ST_USE_GPU")
        .map(|v| v == "1" || v.to_ascii_lowercase() == "true")
        .unwrap_or(false);

    let config = SentenceTransformerConfig::new(
        tokenizer_path,
        weights_path,
        use_gpu,
        dims,
        std::env::var("ST_MODEL_NAME").unwrap_or_else(|_| "sentence-transformer-local".to_string()),
    );

    let provider = match SentenceTransformerEmbeddingProvider::new(config) {
        Ok(p) => p,
        Err(_) => return,
    };

    let mut group = c.benchmark_group("sentence_transformer_embeddings");
    group.sample_size(10);

    for batch in [8usize, 32usize].iter() {
        let texts = make_texts(*batch, 256);
        group.throughput(Throughput::Elements(*batch as u64));

        let texts = texts;
        let rt = tokio::runtime::Runtime::new().unwrap();
        group.bench_with_input(
            BenchmarkId::new("local_batch", batch),
            batch,
            |b, _| {
                let provider = provider.clone();
                let rt = &rt;
                b.iter(|| {
                    let provider = provider.clone();
                    let texts = texts.clone();
                    rt.block_on(async move {
                        let _ = provider.embed(black_box(&texts)).await.unwrap();
                    })
                })
            },
        );
    }

    group.finish();
}
*/
// Benchmarks disabled due to incomplete async infrastructure
#[allow(dead_code)]
fn dummy_bench(_c: &mut Criterion) {}

criterion_group!(benches, dummy_bench);
criterion_main!(benches);
