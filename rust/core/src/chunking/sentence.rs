use super::{text, utils, Chunker};
use crate::{models::ChunkWithMetadata, Result};

/// Sentence-based chunker that packs sentences into chunks
pub struct SentenceChunker {
    min_chunk_size: usize,
    max_chunk_size: usize,
}

impl SentenceChunker {
    /// Chunks of whole sentences, `max_chunk_size` characters at most. A sentence
    /// is cut, between two words, only when it is longer than that, or to bring
    /// the chunk before it to `min_chunk_size`.
    pub fn new(min_chunk_size: usize, max_chunk_size: usize) -> Result<Self> {
        utils::validate_config(min_chunk_size, max_chunk_size, 0)?;
        Ok(SentenceChunker {
            min_chunk_size,
            max_chunk_size,
        })
    }
}

impl Chunker for SentenceChunker {
    fn chunk_text(&self, text: &str) -> Result<Vec<ChunkWithMetadata>> {
        let packed = text::pack(
            text,
            &text::sentences(text),
            self.min_chunk_size,
            self.max_chunk_size,
            |_| false,
        );
        let mut chunks =
            utils::annotate_chunks(packed.iter().map(|c| c.of(text).to_string()).collect());
        for (chunk, span) in chunks.iter_mut().zip(&packed) {
            chunk.sentence_span = Some((span.first, span.last + 1));
        }
        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sentence_chunker_basic() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let text = "First sentence. Second sentence. Third sentence.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert!(!chunks.is_empty());
        for chunk in chunks {
            assert!(chunk.text.len() <= 200);
        }
    }

    #[test]
    fn test_sentence_chunker_metadata() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let text = "First. Second. Third.";
        let chunks = chunker.chunk_text(text).unwrap();

        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.chunk_index, i);
            assert_eq!(chunk.total_chunks, chunks.len());
            assert!(chunk.sentence_span.is_some());
        }
    }

    #[test]
    fn test_sentence_chunker_empty() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let chunks = chunker.chunk_text("").unwrap();
        assert_eq!(chunks.len(), 0);
    }

    #[test]
    fn test_sentence_chunker_single_sentence() {
        let chunker = SentenceChunker::new(50, 200).unwrap();
        let text = "This is a single sentence.";
        let chunks = chunker.chunk_text(text).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, text);
    }

    #[test]
    fn a_chunk_is_the_text_as_written_and_never_over_the_limit() {
        let chunker = SentenceChunker::new(10, 60).unwrap();
        let text = "Le prix est de 3.14 euros. Voir www.exemple.com ? Oui !";
        assert_eq!(chunker.chunk_text(text).unwrap()[0].text, text);
        for chunk in chunker.chunk_text(&"mot ".repeat(500)).unwrap() {
            assert!(chunk.text.len() <= 60);
        }
    }
}
