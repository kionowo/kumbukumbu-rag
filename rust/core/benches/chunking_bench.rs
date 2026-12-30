use criterion::{criterion_group, criterion_main, Criterion};
use kumbukumbu_rag_core::{
    Chunker, FixedSizeChunker, HierarchicalChunker, ParagraphChunker, SemanticChunker,
    SentenceChunker,
};
use std::hint::black_box;

// Sample documents of various sizes
fn small_document() -> String {
    "This is a small document. It contains just a few sentences. Nothing fancy here.".to_string()
}

fn medium_document() -> String {
    "First paragraph. This is a medium-sized document with multiple paragraphs.
  
Second paragraph with more content. It has several sentences that discuss various topics.
  
Third paragraph continues with more information. The sentences are typical length.
  
Fourth paragraph concludes the document. Thanks for reading this sample text."
        .to_string()
}

fn large_document() -> String {
    let mut doc = String::new();
    for i in 0..10 {
        doc.push_str(&format!(
            "Section {}. This is paragraph number {} in our large test document. ",
            i, i
        ));
        doc.push_str("It contains multiple sentences to test chunking performance. ");
        doc.push_str("The sentences have varying lengths and complexity. ");
        doc.push_str("This helps ensure realistic performance measurements. ");
        doc.push_str("Here is another sentence for good measure. ");
        doc.push_str("And another one to round it out. ");
        doc.push_str("Finally, a closing sentence for this section.\n\n");
    }
    doc
}

fn xlarge_document() -> String {
    let medium = medium_document();
    let mut doc = String::new();
    for _ in 0..20 {
        doc.push_str(&medium);
        doc.push_str("\n\n");
    }
    doc
}

// Benchmark fixed-size chunker
fn bench_fixed_chunker(c: &mut Criterion) {
    c.bench_function("fixed_small", |b| {
        let chunker = FixedSizeChunker::new(100, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&small_document())))
    });

    c.bench_function("fixed_medium", |b| {
        let chunker = FixedSizeChunker::new(100, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&medium_document())))
    });

    c.bench_function("fixed_large", |b| {
        let chunker = FixedSizeChunker::new(100, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&large_document())))
    });

    c.bench_function("fixed_xlarge", |b| {
        let chunker = FixedSizeChunker::new(100, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&xlarge_document())))
    });
}

// Benchmark sentence chunker
fn bench_sentence_chunker(c: &mut Criterion) {
    c.bench_function("sentence_small", |b| {
        let chunker = SentenceChunker::new(50, 300).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&small_document())))
    });

    c.bench_function("sentence_medium", |b| {
        let chunker = SentenceChunker::new(50, 300).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&medium_document())))
    });

    c.bench_function("sentence_large", |b| {
        let chunker = SentenceChunker::new(50, 300).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&large_document())))
    });

    c.bench_function("sentence_xlarge", |b| {
        let chunker = SentenceChunker::new(50, 300).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&xlarge_document())))
    });
}

// Benchmark paragraph chunker
fn bench_paragraph_chunker(c: &mut Criterion) {
    c.bench_function("paragraph_small", |b| {
        let chunker = ParagraphChunker::new();
        b.iter(|| chunker.chunk_text(black_box(&small_document())))
    });

    c.bench_function("paragraph_medium", |b| {
        let chunker = ParagraphChunker::new();
        b.iter(|| chunker.chunk_text(black_box(&medium_document())))
    });

    c.bench_function("paragraph_large", |b| {
        let chunker = ParagraphChunker::new();
        b.iter(|| chunker.chunk_text(black_box(&large_document())))
    });

    c.bench_function("paragraph_xlarge", |b| {
        let chunker = ParagraphChunker::new();
        b.iter(|| chunker.chunk_text(black_box(&xlarge_document())))
    });
}

// Benchmark semantic chunker
fn bench_semantic_chunker(c: &mut Criterion) {
    c.bench_function("semantic_small", |b| {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&small_document())))
    });

    c.bench_function("semantic_medium", |b| {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&medium_document())))
    });

    c.bench_function("semantic_large", |b| {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&large_document())))
    });

    c.bench_function("semantic_xlarge", |b| {
        let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&xlarge_document())))
    });
}

// Benchmark hierarchical chunker
fn bench_hierarchical_chunker(c: &mut Criterion) {
    c.bench_function("hierarchical_small", |b| {
        let chunker = HierarchicalChunker::new(50, 300, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&small_document())))
    });

    c.bench_function("hierarchical_medium", |b| {
        let chunker = HierarchicalChunker::new(50, 300, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&medium_document())))
    });

    c.bench_function("hierarchical_large", |b| {
        let chunker = HierarchicalChunker::new(50, 300, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&large_document())))
    });

    c.bench_function("hierarchical_xlarge", |b| {
        let chunker = HierarchicalChunker::new(50, 300, 10).unwrap();
        b.iter(|| chunker.chunk_text(black_box(&xlarge_document())))
    });
}

criterion_group!(
    benches,
    bench_fixed_chunker,
    bench_sentence_chunker,
    bench_paragraph_chunker,
    bench_semantic_chunker,
    bench_hierarchical_chunker
);
criterion_main!(benches);
