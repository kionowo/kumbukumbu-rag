//! BM25 keyword-based full-text search implementation
//!
//! BM25 (Best Matching 25) is a probabilistic retrieval framework that ranks documents
//! by their relevance to a given search query. It's widely used in information retrieval.
//!
//! Formula: BM25(D,Q) = Σ IDF(qi) * (f(qi,D) * (k1 + 1)) / (f(qi,D) + k1 * (1 - b + b * |D| / avgdl))
//! where:
//! - IDF(qi) = log((N - df(qi) + 0.5) / (df(qi) + 0.5))
//! - f(qi,D) = term frequency in document D
//! - k1 = saturation parameter (default 1.5)
//! - b = length normalization parameter (default 0.75)
//! - |D| = document length
//! - avgdl = average document length

use super::similarity::higher_first;
use lazy_static::lazy_static;
use regex::Regex;
use std::collections::{HashMap, HashSet};

lazy_static! {
    /// Punctuation around a word. `#` stays: "C#" is not "C".
    static ref AROUND_WORD: Regex = Regex::new(r"^[\p{P}--#]+|[\p{P}--#]+$").unwrap();
}

/// Result of BM25 search
#[derive(Debug, Clone)]
pub struct BM25Result {
    /// Document ID
    pub id: u64,
    /// BM25 score (higher is better)
    pub score: f32,
    /// Document text
    pub text: String,
}

/// BM25 search index
pub struct BM25Index {
    /// Indexed documents: id -> text
    documents: HashMap<u64, String>,
    /// Document frequencies: term -> count of docs containing term
    doc_freqs: HashMap<String, u32>,
    /// Term frequencies: (doc_id, term) -> count
    term_freqs: HashMap<(u64, String), u32>,
    /// Total document count
    doc_count: u32,
    /// Sum of document lengths (for average calculation)
    total_length: u32,
    /// BM25 parameters
    k1: f32,
    b: f32,
    /// Tokenized documents for deduplication
    tokenized: HashMap<u64, Vec<String>>,
}

impl BM25Index {
    /// Create new BM25 index with default parameters
    /// k1=1.5 (saturation), b=0.75 (length normalization)
    pub fn new() -> Self {
        Self {
            documents: HashMap::new(),
            doc_freqs: HashMap::new(),
            term_freqs: HashMap::new(),
            doc_count: 0,
            total_length: 0,
            k1: 1.5,
            b: 0.75,
            tokenized: HashMap::new(),
        }
    }

    /// Create with custom BM25 parameters
    pub fn with_params(k1: f32, b: f32) -> Self {
        Self {
            documents: HashMap::new(),
            doc_freqs: HashMap::new(),
            term_freqs: HashMap::new(),
            doc_count: 0,
            total_length: 0,
            k1,
            b,
            tokenized: HashMap::new(),
        }
    }

    /// Add or update a document in the index
    pub fn index_document(&mut self, id: u64, text: &str) {
        // If document exists, remove it first
        if self.documents.contains_key(&id) {
            self.remove_document(id);
        }

        // Tokenize the document
        let tokens = tokenize(text);
        let doc_length = tokens.len() as u32;

        // Store document
        self.documents.insert(id, text.to_string());
        self.doc_count += 1;
        self.total_length += doc_length;

        // Track unique terms for IDF
        let unique_terms: HashSet<_> = tokens.iter().cloned().collect();
        for term in &unique_terms {
            *self.doc_freqs.entry(term.clone()).or_insert(0) += 1;
        }

        // Track term frequencies
        for term in tokens.clone() {
            let freq = self.term_freqs.entry((id, term)).or_insert(0);
            *freq += 1;
        }

        // Store tokenized version (all tokens, including duplicates)
        self.tokenized.insert(id, tokens);
    }

    /// Remove a document from the index
    pub fn remove_document(&mut self, id: u64) {
        if self.documents.remove(&id).is_some() {
            self.doc_count = self.doc_count.saturating_sub(1);

            // Remove from tokenized
            if let Some(tokens) = self.tokenized.remove(&id) {
                self.total_length = self.total_length.saturating_sub(tokens.len() as u32);
                // Update document frequencies (remove each unique term once)
                let unique_terms: std::collections::HashSet<_> = tokens.into_iter().collect();
                for term in unique_terms {
                    if let Some(freq) = self.doc_freqs.get_mut(&term) {
                        *freq = freq.saturating_sub(1);
                        if *freq == 0 {
                            self.doc_freqs.remove(&term);
                        }
                    }
                    self.term_freqs.remove(&(id, term));
                }
            }
        }
    }

    /// Search for documents matching the query
    pub fn search(&self, query: &str, k: usize) -> Vec<BM25Result> {
        if self.documents.is_empty() {
            return vec![];
        }

        let query_terms = tokenize(query);
        if query_terms.is_empty() {
            return vec![];
        }

        let avg_doc_length = if self.doc_count > 0 {
            self.total_length as f32 / self.doc_count as f32
        } else {
            0.0
        };

        let mut scores: Vec<(u64, f32)> = self
            .documents
            .keys()
            .map(|&doc_id| {
                let score = self.score_document(doc_id, &query_terms, avg_doc_length);
                (doc_id, score)
            })
            .filter(|(_, score)| *score > 0.0)
            .collect();

        // Sort by score descending
        scores.sort_by(|a, b| higher_first(a.1, b.1).then(a.0.cmp(&b.0)));

        // Return top k results
        scores
            .into_iter()
            .take(k)
            .map(|(doc_id, score)| BM25Result {
                id: doc_id,
                score,
                text: self.documents[&doc_id].clone(),
            })
            .collect()
    }

    /// Score a document for the given query terms
    fn score_document(&self, doc_id: u64, query_terms: &[String], avg_doc_length: f32) -> f32 {
        let doc_length = self
            .tokenized
            .get(&doc_id)
            .map(|tokens| tokens.len() as f32)
            .unwrap_or(0.0);

        let mut score = 0.0;

        for term in query_terms {
            let term_freq = self
                .term_freqs
                .get(&(doc_id, term.clone()))
                .copied()
                .unwrap_or(0) as f32;

            if term_freq == 0.0 {
                continue;
            }

            let doc_freq = self.doc_freqs.get(term).copied().unwrap_or(0) as f32;
            let idf = self.calculate_idf(doc_freq);

            let numerator = term_freq * (self.k1 + 1.0);
            let denominator =
                term_freq + self.k1 * (1.0 - self.b + self.b * (doc_length / avg_doc_length));

            score += idf * (numerator / denominator);
        }

        score
    }

    /// Calculate Inverse Document Frequency
    /// Uses a variant that always returns positive values
    /// Formula: ln((N + 1) / (df + 0.5))
    /// This ensures IDF > 0 even when df = N
    fn calculate_idf(&self, doc_freq: f32) -> f32 {
        let n = self.doc_count as f32;
        ((n + 1.0) / (doc_freq + 0.5)).ln()
    }

    /// Get number of indexed documents
    pub fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Check if a document is indexed
    pub fn contains(&self, id: u64) -> bool {
        self.documents.contains_key(&id)
    }

    /// Clear all indexed documents
    pub fn clear(&mut self) {
        self.documents.clear();
        self.doc_freqs.clear();
        self.term_freqs.clear();
        self.tokenized.clear();
        self.doc_count = 0;
        self.total_length = 0;
    }
}

impl Default for BM25Index {
    fn default() -> Self {
        Self::new()
    }
}

/// Simple tokenizer: splits on whitespace, lowercases, and drops the punctuation
/// around each word, so "flour," is found by "flour". Punctuation inside a word
/// stays ("don't", "3.14").
fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split_whitespace()
        .map(|s| AROUND_WORD.replace_all(s, "").into_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_removed_document_leaves_nothing_behind() {
        let mut index = BM25Index::new();
        index.index_document(1, "bread and butter and bread");
        index.index_document(2, "rust and steel");
        index.remove_document(1);
        let mut alone = BM25Index::new();
        alone.index_document(2, "rust and steel");
        assert_eq!(index.term_freqs, alone.term_freqs);
        assert_eq!(index.doc_freqs, alone.doc_freqs);
        assert_eq!(index.total_length, alone.total_length);
        assert!(index.search("bread", 5).is_empty());
    }

    #[test]
    fn test_bm25_basic() {
        let mut index = BM25Index::new();
        index.index_document(1, "the quick brown fox");
        index.index_document(2, "the lazy dog");

        let results = index.search("quick brown", 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 1);
    }

    #[test]
    fn punctuation_around_a_word_does_not_hide_it() {
        let mut index = BM25Index::new();
        index.index_document(1, "Bread needs flour, water (and salt).");
        index.index_document(2, "Le « pain » cuit… 面包。");
        index.index_document(3, "nothing in common");

        for (query, id) in [
            ("flour", 1),
            ("flour?", 1),
            ("salt", 1),
            ("\"water\"", 1),
            ("pain", 2),
            ("cuit", 2),
            ("面包", 2),
        ] {
            let results = index.search(query, 10);
            assert_eq!(results.len(), 1, "{query}");
            assert_eq!(results[0].id, id, "{query}");
        }

        index.remove_document(1);
        index.remove_document(2);
        index.remove_document(3);
        assert_eq!(index.total_length, 0);
    }

    #[test]
    fn what_makes_a_word_is_kept() {
        assert_eq!(
            tokenize("Don't use C++, C# or 3.14 -- $5!"),
            ["don't", "use", "c++", "c#", "or", "3.14", "$5"]
        );
        assert!(tokenize("... -- !?").is_empty());
    }

    #[test]
    fn test_bm25_ranking() {
        let mut index = BM25Index::new();
        index.index_document(1, "cat cat cat");
        index.index_document(2, "cat dog");
        index.index_document(3, "dog dog");

        let results = index.search("cat", 10);
        assert_eq!(results[0].id, 1); // Most cat's
        assert_eq!(results[1].id, 2); // One cat
    }

    #[test]
    fn test_bm25_empty() {
        let index = BM25Index::new();
        let results = index.search("query", 10);
        assert_eq!(results.len(), 0);
    }

    #[test]
    fn test_bm25_no_matches() {
        let mut index = BM25Index::new();
        index.index_document(1, "hello world");

        let results = index.search("xyz", 10);
        assert_eq!(results.len(), 0);
    }

    #[test]
    fn test_bm25_update_document() {
        let mut index = BM25Index::new();
        index.index_document(1, "old text");
        assert!(index.contains(1));

        index.index_document(1, "new text");
        assert!(index.contains(1));
        assert_eq!(index.doc_count(), 1); // Still one document
    }

    #[test]
    fn test_bm25_remove_document() {
        let mut index = BM25Index::new();
        index.index_document(1, "test");
        assert_eq!(index.doc_count(), 1);

        index.remove_document(1);
        assert_eq!(index.doc_count(), 0);
        assert!(!index.contains(1));
    }

    #[test]
    fn test_bm25_custom_params() {
        let index = BM25Index::with_params(2.0, 0.5);
        assert_eq!(index.k1, 2.0);
        assert_eq!(index.b, 0.5);
    }

    #[test]
    fn test_bm25_clear() {
        let mut index = BM25Index::new();
        index.index_document(1, "test");
        index.clear();
        assert_eq!(index.doc_count(), 0);
    }

    #[test]
    fn test_bm25_remove_zeroes_length() {
        let mut index = BM25Index::new();
        index.index_document(1, "hello world");
        assert_eq!(index.doc_count(), 1);
        assert!(index.total_length > 0);

        index.remove_document(1);
        assert_eq!(index.doc_count(), 0);
        assert_eq!(index.total_length, 0);
    }
}
