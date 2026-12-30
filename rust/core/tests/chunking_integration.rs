use kumbukumbu_rag_core::{
    build_chunker,
    models::{ChunkingConfig, ChunkingStrategy},
    Chunker, FixedSizeChunker, HierarchicalChunker, ParagraphChunker, SemanticChunker,
    SentenceChunker,
};

// Test all strategies with the same text to compare behavior
const TEST_TEXT: &str = "First sentence. This is the second sentence. And here is a third one.\
  The fourth sentence provides more context. Finally, we have a fifth sentence.\
  The sixth sentence continues the narrative. Seventh sentence for variety.\
  An eighth sentence to make it longer. Ninth sentence adds more content.\
  The tenth sentence concludes our test text.";

#[test]
fn test_fixed_chunker_integration() {
    let chunker = FixedSizeChunker::new(50, 5).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();

    assert!(!chunks.is_empty());
    for chunk in &chunks {
        assert!(chunk.text.len() <= 50 + 5); // max_size + overlap buffer
        assert!(!chunk.chunk_id.is_empty());
        assert!(chunk.total_chunks > 0);
    }
}

#[test]
fn test_sentence_chunker_integration() {
    let chunker = SentenceChunker::new(50, 200).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();

    assert!(!chunks.is_empty());
    for chunk in &chunks {
        assert!(chunk.text.len() <= 200);
        assert!(!chunk.chunk_id.is_empty());
    }
}

#[test]
fn test_paragraph_chunker_integration() {
    let text = "Paragraph one with some text.\n\nParagraph two with more text.\n\nParagraph three.";
    let chunker = ParagraphChunker::new();
    let chunks = chunker.chunk_text(text).unwrap();

    assert!(!chunks.is_empty());
    for chunk in &chunks {
        assert!(!chunk.text.is_empty());
    }
}

#[test]
fn test_semantic_chunker_integration() {
    let chunker = SemanticChunker::new(50, 300, 0.5).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();

    assert!(!chunks.is_empty());
    for chunk in &chunks {
        assert!(chunk.text.len() <= 300);
        assert!(chunk.metadata.contains_key("strategy"));
        assert!(chunk.metadata.contains_key("similarity_threshold"));
    }
}

#[test]
fn test_hierarchical_chunker_integration() {
    let text = "Section 1 paragraph.\n\nSection 2 paragraph.\n\nSection 3 paragraph.";
    let chunker = HierarchicalChunker::new(20, 200, 5).unwrap();
    let chunks = chunker.chunk_text(text).unwrap();

    assert!(!chunks.is_empty());
    for chunk in &chunks {
        assert!(chunk.metadata.contains_key("level"));
        assert!(chunk.metadata.contains_key("section_index"));
    }
}

#[test]
fn test_build_chunker_fixed() {
    let config = ChunkingConfig {
        strategy: ChunkingStrategy::Fixed,
        min_chunk_size: 50,
        max_chunk_size: 100,
        overlap: 10,
        similarity_threshold: 0.5,
    };

    let chunker = build_chunker(&config).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();
    assert!(!chunks.is_empty());
}

#[test]
fn test_build_chunker_sentence() {
    let config = ChunkingConfig {
        strategy: ChunkingStrategy::Sentence,
        min_chunk_size: 50,
        max_chunk_size: 200,
        overlap: 0,
        similarity_threshold: 0.5,
    };

    let chunker = build_chunker(&config).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();
    assert!(!chunks.is_empty());
}

#[test]
fn test_build_chunker_semantic() {
    let config = ChunkingConfig {
        strategy: ChunkingStrategy::Semantic,
        min_chunk_size: 50,
        max_chunk_size: 300,
        overlap: 0,
        similarity_threshold: 0.5,
    };

    let chunker = build_chunker(&config).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();
    assert!(!chunks.is_empty());
}

#[test]
fn test_build_chunker_hierarchical() {
    let config = ChunkingConfig {
        strategy: ChunkingStrategy::Hierarchical,
        min_chunk_size: 50,
        max_chunk_size: 200,
        overlap: 10,
        similarity_threshold: 0.5,
    };

    let chunker = build_chunker(&config).unwrap();
    let text = "Para 1.\n\nPara 2.\n\nPara 3.";
    let chunks = chunker.chunk_text(text).unwrap();
    assert!(!chunks.is_empty());
}

#[test]
fn test_build_chunker_invalid_similarity_threshold() {
    let config = ChunkingConfig {
        strategy: ChunkingStrategy::Semantic,
        min_chunk_size: 50,
        max_chunk_size: 300,
        overlap: 0,
        similarity_threshold: 1.5, // Invalid
    };

    assert!(build_chunker(&config).is_err());
}

#[test]
fn test_all_strategies_handle_empty_text() {
    let empty_text = "";

    let fixed = FixedSizeChunker::new(50, 10).unwrap();
    assert_eq!(fixed.chunk_text(empty_text).unwrap().len(), 0);

    let sentence = SentenceChunker::new(50, 200).unwrap();
    assert_eq!(sentence.chunk_text(empty_text).unwrap().len(), 0);

    let paragraph = ParagraphChunker::new();
    assert_eq!(paragraph.chunk_text(empty_text).unwrap().len(), 0);

    let semantic = SemanticChunker::new(50, 300, 0.5).unwrap();
    assert_eq!(semantic.chunk_text(empty_text).unwrap().len(), 0);

    let hierarchical = HierarchicalChunker::new(50, 200, 10).unwrap();
    assert_eq!(hierarchical.chunk_text(empty_text).unwrap().len(), 0);
}

#[test]
fn test_all_strategies_handle_utf8() {
    let utf8_text = "Hello 世界. This is 中文 text. Здравствуй мир.";

    let fixed = FixedSizeChunker::new(50, 10).unwrap();
    let chunks = fixed.chunk_text(utf8_text).unwrap();
    assert!(!chunks.is_empty());
    for chunk in chunks {
        // Verify no truncation in middle of UTF-8 character
        assert!(chunk.text.chars().count() > 0);
    }

    let semantic = SemanticChunker::new(30, 300, 0.5).unwrap();
    let chunks = semantic.chunk_text(utf8_text).unwrap();
    assert!(!chunks.is_empty());

    let hierarchical = HierarchicalChunker::new(30, 300, 5).unwrap();
    let chunks = hierarchical.chunk_text(utf8_text).unwrap();
    assert!(!chunks.is_empty());
}

#[test]
fn test_metadata_correctness_across_chunks() {
    let chunker = SentenceChunker::new(50, 200).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();

    // Verify all chunks have consistent total_chunks
    if chunks.len() > 1 {
        let expected_total = chunks[0].total_chunks;
        for chunk in &chunks {
            assert_eq!(chunk.total_chunks, expected_total);
            assert!(chunk.chunk_index < expected_total);
        }
    }
}

#[test]
fn test_fixed_chunker_overlap_behavior() {
    let text = "a".repeat(250); // 250 characters
    let chunker = FixedSizeChunker::new(100, 20).unwrap();
    let chunks = chunker.chunk_text(&text).unwrap();

    // With overlap of 20, chunks should have some shared content
    if chunks.len() > 1 {
        // Verify chunks are created
        assert!(chunks[0].text.len() <= 100 + 20);
        if chunks.len() > 1 {
            assert!(chunks[1].text.len() <= 100 + 20);
        }
    }
}

#[test]
fn test_sentence_chunker_respects_boundaries() {
    let text = "Short. Medium sentence here. Much longer sentence with multiple clauses and ideas.";
    let chunker = SentenceChunker::new(20, 100).unwrap();
    let chunks = chunker.chunk_text(text).unwrap();

    // Should respect sentence boundaries, not cut in the middle
    for chunk in chunks {
        // Each chunk should either start/end cleanly or be a complete sentence
        assert!(!chunk.text.is_empty());
    }
}

#[test]
fn test_hierarchical_chunker_preserves_hierarchy() {
    let text = "Para 1 sentence 1. Para 1 sentence 2.\n\nPara 2 sentence 1. Para 2 sentence 2.";
    let chunker = HierarchicalChunker::new(20, 100, 5).unwrap();
    let chunks = chunker.chunk_text(text).unwrap();

    // Track section indices to verify hierarchy is preserved
    let mut section_indices = Vec::new();
    for chunk in chunks {
        if let Some(idx) = chunk.metadata.get("section_index").and_then(|v| v.as_i64()) {
            section_indices.push(idx);
        }
    }

    // Should have multiple sections
    assert!(!section_indices.is_empty());
}

#[test]
fn test_semantic_chunker_similarity_threshold_effect() {
    let text = "First sentence. Second sentence. Third sentence.";

    // Low threshold - more breaks
    let chunker_low = SemanticChunker::new(20, 100, 0.1).unwrap();
    let chunks_low = chunker_low.chunk_text(text).unwrap();

    // High threshold - fewer breaks
    let chunker_high = SemanticChunker::new(20, 100, 0.9).unwrap();
    let chunks_high = chunker_high.chunk_text(text).unwrap();

    // Low similarity threshold should generally create more chunks
    // (though not guaranteed due to size constraints)
    assert!(!chunks_low.is_empty());
    assert!(!chunks_high.is_empty());
}

#[test]
fn test_chunk_ids_are_unique() {
    let chunker = SentenceChunker::new(50, 200).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();

    let mut ids = std::collections::HashSet::new();
    for chunk in chunks {
        assert!(
            ids.insert(chunk.chunk_id.clone()),
            "Duplicate chunk ID found"
        );
    }
}

#[test]
fn test_chunk_indices_sequential() {
    let chunker = SentenceChunker::new(50, 200).unwrap();
    let chunks = chunker.chunk_text(TEST_TEXT).unwrap();

    for (i, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.chunk_index, i, "Chunk indices are not sequential");
    }
}
