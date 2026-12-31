use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::runtime::Runtime;
use tokio::sync::Mutex;

// Core imports
use kumbukumbu_rag_core::embeddings::{
    bow_embed, build_embedder, embedding_selection, BowEmbeddingProvider, BOW_DIMENSION,
};
use kumbukumbu_rag_core::{
    Backend, Chunker, EmbeddingProvider, FixedSizeChunker, InMemoryVectorStore, Purpose,
    VectorStore as VectorStoreTrait,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Parser, Debug)]
#[command(name = "kumbukumbu-rag")]
#[command(about = "Kumbukumbu RAG - Retrieval Augmented Generation CLI", version)]
#[command(author = "Kumbukumbu Contributors")]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Verbosity level (-v for info, -vv for debug, -vvv for trace)
    #[arg(global = true, short, action = clap::ArgAction::Count)]
    verbose: u8,

    /// Path to persistent store directory.
    ///
    /// When set, the CLI saves ingested vectors and metadata to disk so they
    /// survive across process restarts.  When omitted, an ephemeral in-memory
    /// store is used (data is lost when the process exits).
    #[arg(global = true, long, value_name = "DIR", env = "KUMBUKUMBU_STORE_PATH")]
    store_path: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Persistent store snapshot
// ---------------------------------------------------------------------------

/// On-disk representation of the vector store state.
#[derive(Serialize, Deserialize)]
struct StoreSnapshot {
    dimension: usize,
    next_id: u64,
    /// What made the vectors. Absent up to 0.1.0, whose vectors meant nothing.
    #[serde(default)]
    embedder: Option<String>,
    entries: Vec<StoreEntry>,
}

#[derive(Serialize, Deserialize)]
struct StoreEntry {
    id: u64,
    vector: Vec<f32>,
    metadata: Option<serde_json::Value>,
}

fn snapshot_path(dir: &std::path::Path) -> PathBuf {
    dir.join("kumbukumbu_store.json")
}

/// Save the current vector store to disk. The file is replaced in one step: a
/// save that fails or is interrupted leaves the previous one.
fn save_store(store: &CliVectorStore, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("Cannot create store dir: {}", e))?;
    let path = snapshot_path(dir);
    let partial = dir.join(format!("kumbukumbu_store.{}.tmp", std::process::id()));
    let written = fs::File::create(&partial).and_then(|file| {
        let mut out = io::BufWriter::new(file);
        serde_json::to_writer(&mut out, &store.snapshot())?;
        out.flush()?;
        out.get_ref().sync_all()?;
        fs::rename(&partial, &path)
    });
    written.map_err(|e| {
        let _ = fs::remove_file(&partial);
        format!("Cannot write {}: {}", path.display(), e)
    })
}

/// Load a vector store from disk (an empty one if there is no file).
async fn load_store(
    dir: &Path,
    embedder: Arc<dyn EmbeddingProvider>,
) -> Result<CliVectorStore, String> {
    let path = snapshot_path(dir);
    let mut cli_store = CliVectorStore::with_embedder(embedder)?;
    if !path.exists() {
        return Ok(cli_store);
    }
    let json = fs::read_to_string(&path).map_err(|e| format!("Cannot read store file: {}", e))?;
    let snap: StoreSnapshot = serde_json::from_str(&json)
        .map_err(|e| format!("Cannot parse {}: {}", path.display(), e))?;

    let running = cli_store.recipe();
    let mut entries = snap.entries;
    match snap.embedder {
        Some(stored) if stored != running => {
            return Err(format!(
                "{} was built with {stored} and this is {running}: their vectors cannot be \
                 compared. Use the same embedding settings, or another store.",
                dir.display()
            ));
        }
        Some(_) => {}
        None => {
            // A store of 0.1.0: its text is good, its vectors are not.
            let texts: Vec<String> = entries.iter().map(StoreEntry::text).collect();
            let vectors = cli_store.embed(&texts, Purpose::Document).await?;
            for (entry, vector) in entries.iter_mut().zip(vectors) {
                entry.vector = vector;
            }
        }
    }
    cli_store.next_id = snap.next_id;
    for entry in entries {
        cli_store
            .store
            .upsert(entry.id, entry.vector, entry.metadata)
            .await
            .map_err(|e| format!("Failed to restore vector {}: {}", entry.id, e))?;
    }
    Ok(cli_store)
}

impl StoreEntry {
    fn text(&self) -> String {
        self.metadata
            .as_ref()
            .and_then(|m| m.get("text"))
            .and_then(|t| t.as_str())
            .unwrap_or_default()
            .to_string()
    }
}

/// The embedder the environment asks for, by the server's own rules. Asked for
/// nothing and with no model at hand, it matches words, and says so.
fn choose_embedder() -> Result<Arc<dyn EmbeddingProvider>, String> {
    let read = |var: &str| std::env::var(var).ok().filter(|v| !v.trim().is_empty());
    let Some(selection) = embedding_selection(&read).map_err(|e| e.to_string())? else {
        return Ok(Arc::new(BowEmbeddingProvider));
    };
    let asked = read("KUMBUKUMBU_RAG_EMBEDDING_PROVIDER").is_some()
        || read("KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH").is_some();
    if !asked
        && selection.backend == Backend::Local
        && !selection.local.model_dir.join("model.onnx").exists()
    {
        eprintln!(
            "ℹ️  No embedding model: this matches words, not meaning. Set \
             KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH or KUMBUKUMBU_RAG_EMBEDDING_PROVIDER to use one."
        );
        return Ok(Arc::new(BowEmbeddingProvider));
    }
    build_embedder(&selection).map_err(|e| format!("Embedding model: {e}"))
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Ingest documents into the vector store
    #[command(alias = "i")]
    Ingest(IngestArgs),

    /// Search the vector store
    #[command(alias = "s")]
    Search(SearchArgs),

    /// Run performance benchmarks
    #[command(alias = "b")]
    Benchmark(BenchmarkArgs),

    /// Interactive search mode
    #[command(alias = "repl", alias = "shell")]
    Interactive(InteractiveArgs),

    /// Show system and store information
    #[command(alias = "status")]
    Info,
}

#[derive(Parser, Debug)]
struct IngestArgs {
    /// File or directory path to ingest
    #[arg(value_name = "PATH")]
    path: PathBuf,

    /// Chunk size in characters
    #[arg(short, long, default_value = "256")]
    chunk_size: usize,

    /// Chunk overlap in characters
    #[arg(short, long, default_value = "50")]
    overlap: usize,

    /// Recursive ingestion for directories
    #[arg(short, long)]
    recursive: bool,

    /// File extensions to include (comma-separated)
    #[arg(short = 'e', long, default_value = "txt,md,json")]
    extensions: String,

    /// Dry run mode (show what would be ingested)
    #[arg(long)]
    dry_run: bool,
}

#[derive(Parser, Debug)]
struct SearchArgs {
    /// Search query
    #[arg(value_name = "QUERY")]
    query: String,

    /// Number of results to return
    #[arg(short = 'k', long, default_value = "5")]
    limit: usize,

    /// Similarity threshold (0.0 - 1.0)
    #[arg(long)]
    threshold: Option<f32>,

    /// Output format (json, text)
    #[arg(short = 'f', long, default_value = "text", value_parser = ["text", "json"])]
    format: String,
}

#[derive(Parser, Debug)]
struct BenchmarkArgs {
    /// Number of iterations
    #[arg(short = 'n', long, default_value = "1000")]
    iterations: usize,

    /// Document size in bytes
    #[arg(short = 's', long, default_value = "256")]
    doc_size: usize,

    /// Number of queries to run
    #[arg(short = 'q', long, default_value = "100")]
    queries: usize,

    /// Run memory benchmark
    #[arg(long)]
    memory: bool,
}

#[derive(Parser, Debug)]
struct InteractiveArgs {
    /// Store directory, when --store-path is not given ("memory" keeps nothing)
    #[arg(value_name = "STORE", default_value = "memory")]
    store: String,

    /// No effect: the dimension is the embedding model's
    #[arg(short = 'd', long, hide = true)]
    dimension: Option<usize>,
}

/// Texts sent to the embedder at once.
const EMBED_BATCH: usize = 32;

/// Wrapper around core VectorStore for async operations
struct CliVectorStore {
    store: InMemoryVectorStore,
    chunker: FixedSizeChunker,
    embedder: Arc<dyn EmbeddingProvider>,
    next_id: u64,
}

fn chunker(chunk_size: usize, overlap: usize) -> Result<FixedSizeChunker, String> {
    FixedSizeChunker::new(chunk_size, overlap).map_err(|e| {
        format!("Invalid chunking config (chunk_size {chunk_size}, overlap {overlap}): {e}")
    })
}

impl CliVectorStore {
    fn with_embedder(embedder: Arc<dyn EmbeddingProvider>) -> Result<Self, String> {
        Ok(Self {
            store: InMemoryVectorStore::new(embedder.dims()),
            chunker: chunker(256, 50)?,
            embedder,
            next_id: 1,
        })
    }

    #[cfg(test)]
    fn new(chunk_size: usize, overlap: usize) -> Result<Self, String> {
        let mut store = Self::with_embedder(Arc::new(BowEmbeddingProvider))?;
        store.chunker = chunker(chunk_size, overlap)?;
        Ok(store)
    }

    /// What makes the vectors, as the store file records it.
    fn recipe(&self) -> String {
        format!("{}/{}", self.embedder.name(), self.embedder.dims())
    }

    async fn embed(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>, String> {
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(EMBED_BATCH) {
            // Bag-of-words takes "flour," and "flour" for two words.
            let batch = if self.embedder.name() == BowEmbeddingProvider.name() {
                batch.iter().map(|t| bare_words(t)).collect()
            } else {
                batch.to_vec()
            };
            let made = self
                .embedder
                .embed_for(&batch, purpose)
                .await
                .map_err(|e| format!("Embedding failed: {e}"))?;
            if made.len() != batch.len() {
                return Err(format!(
                    "Embedding failed: {} vectors for {} texts",
                    made.len(),
                    batch.len()
                ));
            }
            vectors.extend(made);
        }
        Ok(vectors)
    }

    /// Chunk and store a document, in place of what was stored from it before.
    async fn ingest_document(
        &mut self,
        doc_id: String,
        text: String,
        metadata: HashMap<String, String>,
    ) -> Result<usize, String> {
        let chunks = self
            .chunker
            .chunk_text(&text)
            .map_err(|e| format!("Chunking error: {}", e))?;
        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let vectors = self.embed(&texts, Purpose::Document).await?;

        let source = metadata.get("source").map(|s| json!(s));
        for (id, _, stored) in self.store.entries() {
            let stored = stored.unwrap_or_default();
            // The source, for what 0.1.0 stored under another id.
            if stored["doc_id"] == json!(doc_id)
                || source.as_ref().is_some_and(|s| stored["source"] == *s)
            {
                self.store.delete(id).await.map_err(|e| e.to_string())?;
            }
        }

        let chunk_count = chunks.len();
        for (chunk, vector) in chunks.into_iter().zip(vectors) {
            let mut chunk_metadata = json!({
                "doc_id": doc_id,
                "chunk_index": chunk.chunk_index,
                "total_chunks": chunk.total_chunks,
                "text": chunk.text,  // Include text in metadata for display
            });

            // Merge user metadata into chunk metadata
            for (k, v) in &metadata {
                chunk_metadata[k] = json!(v);
            }

            self.store
                .upsert(self.next_id, vector, Some(chunk_metadata))
                .await
                .map_err(|e| format!("Upsert failed: {}", e))?;
            self.next_id += 1;
        }

        Ok(chunk_count)
    }

    /// Search using core's VectorStore with real vector similarity
    async fn search(
        &self,
        query: &str,
        limit: usize,
        threshold: Option<f32>,
    ) -> Result<Vec<SearchResult>, String> {
        // Generate embedding for query
        let query_embedding = self
            .embed(&[query.to_string()], Purpose::Query)
            .await?
            .remove(0);

        // Search in core's vector store with threshold
        let core_results = self
            .store
            .search_with_threshold(&query_embedding, limit, threshold)
            .await
            .map_err(|e| format!("Search failed: {}", e))?;

        // Map core results to SearchResult format
        let results = core_results
            .into_iter()
            .map(|scored_result| {
                // Extract text and metadata from payload
                let (text, metadata) = if let Some(payload) = scored_result.payload {
                    if let Ok(map) = serde_json::from_value::<
                        serde_json::Map<String, serde_json::Value>,
                    >(payload.clone())
                    {
                        let text = map
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();

                        let mut meta = HashMap::new();
                        for (k, v) in map.iter() {
                            if k != "text" && k != "chunk_index" && k != "total_chunks" {
                                if let Some(s) = v.as_str() {
                                    meta.insert(k.clone(), s.to_string());
                                } else {
                                    meta.insert(k.clone(), v.to_string());
                                }
                            }
                        }
                        (text, meta)
                    } else {
                        (String::new(), HashMap::new())
                    }
                } else {
                    (String::new(), HashMap::new())
                };

                SearchResult {
                    id: scored_result.id.to_string(),
                    score: scored_result.score,
                    text,
                    metadata,
                }
            })
            .collect();

        Ok(results)
    }

    /// Get vector store count
    #[allow(dead_code)]
    async fn count(&self) -> Result<u64, String> {
        self.store
            .count()
            .await
            .map_err(|e| format!("Count failed: {}", e))
    }

    /// Create a serializable snapshot of the current store state.
    fn snapshot(&self) -> StoreSnapshot {
        let entries = self
            .store
            .entries()
            .into_iter()
            .map(|(id, vector, metadata)| StoreEntry {
                id,
                vector,
                metadata,
            })
            .collect();
        StoreSnapshot {
            dimension: self.store.dimension(),
            next_id: self.next_id,
            embedder: Some(self.recipe()),
            entries,
        }
    }
}

/// `text` in lower case, without the punctuation around its words.
fn bare_words(text: &str) -> String {
    text.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '#' && c != '+'))
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() {
    let cli = Cli::parse();

    // -v decides, else RUST_LOG, else warnings. On stderr, like every message
    // that is not the answer.
    let level = match cli.verbose {
        0 => std::env::var("RUST_LOG").unwrap_or_else(|_| "warn".to_string()),
        1 => "info".to_string(),
        2 => "debug".to_string(),
        _ => "trace".to_string(),
    };
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(level))
        .with_writer(io::stderr)
        .init();

    // Create runtime for async operations
    let rt = Runtime::new().expect("Failed to create tokio runtime");
    if let Err(e) = rt.block_on(run(cli)) {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<(), String> {
    if let Commands::Benchmark(args) = cli.command {
        return handle_benchmark(args)
            .await
            .map_err(|e| format!("Benchmark error: {e}"));
    }

    let mut store_path = cli.store_path;
    if let Commands::Interactive(args) = &cli.command {
        if store_path.is_none() && args.store != "memory" {
            store_path = Some(PathBuf::from(&args.store));
        }
    }

    // Create or load shared vector store
    let embedder = choose_embedder()?;
    let store = if let Some(dir) = &store_path {
        let loaded = load_store(dir, embedder)
            .await
            .map_err(|e| format!("Store error: {e}"))?;
        // On stderr: stdout carries the answer, which `search -f json` pipes on.
        eprintln!("📂 Loaded persistent store from {}", dir.display());
        loaded
    } else {
        CliVectorStore::with_embedder(embedder)?
    };
    let store = Arc::new(Mutex::new(store));

    let changed = match cli.command {
        Commands::Ingest(args) => {
            let dry_run = args.dry_run;
            let skipped = handle_ingest(args, store.clone())
                .await
                .map_err(|e| format!("Ingest error: {e}"))?;
            if dry_run {
                return Ok(());
            }
            Some(skipped)
        }
        Commands::Search(args) => {
            handle_search(args, store.clone())
                .await
                .map_err(|e| format!("Search error: {e}"))?;
            None
        }
        Commands::Interactive(_) => handle_interactive(store.clone(), store_path.as_deref())
            .await
            .map(|()| None)
            .map_err(|e| format!("Interactive error: {e}"))?,
        Commands::Info => {
            handle_info(store.clone()).await?;
            None
        }
        Commands::Benchmark(_) => unreachable!("handled above"),
    };

    if let Some(skipped) = changed {
        save(&store, store_path.as_deref()).await?;
        if skipped > 0 {
            return Err(format!("{skipped} file(s) could not be ingested"));
        }
    }
    Ok(())
}

/// Save the store, if it has a directory to be saved in.
async fn save(store: &Mutex<CliVectorStore>, dir: Option<&Path>) -> Result<(), String> {
    if let Some(dir) = dir {
        save_store(&*store.lock().await, dir)?;
        println!("💾 Store saved to {}", dir.display());
    }
    Ok(())
}

/// Ingest one file; its chunk count and its size in bytes.
async fn ingest_file(store: &Mutex<CliVectorStore>, path: &Path) -> Result<(usize, usize), String> {
    let content =
        fs::read_to_string(path).map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;
    let size = content.len();
    // One id per file, wherever the command is run from.
    let doc_id = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let metadata = HashMap::from([
        ("source".to_string(), path.to_string_lossy().to_string()),
        ("file_size".to_string(), size.to_string()),
    ]);
    let chunks = store
        .lock()
        .await
        .ingest_document(doc_id.to_string_lossy().to_string(), content, metadata)
        .await?;
    Ok((chunks, size))
}

/// Ingest the files, and say how many could not be.
async fn handle_ingest(
    args: IngestArgs,
    store: Arc<Mutex<CliVectorStore>>,
) -> Result<usize, String> {
    println!("\n📚 Document Ingestion");
    println!("═══════════════════════════════════════════════════════════");

    let path = &args.path;
    if !path.exists() {
        return Err(format!("Path does not exist: {}", path.display()));
    }
    store.lock().await.chunker = chunker(args.chunk_size, args.overlap)?;

    let files = collect_files(path, args.recursive, &args.extensions)?;
    println!("\n📁 Found {} file(s) to process", files.len());

    let mut total_size: u64 = 0;
    let mut total_chunks = 0;
    let mut skipped = 0;

    for file_path in &files {
        if args.dry_run {
            let size = fs::metadata(file_path).map(|m| m.len()).unwrap_or(0);
            total_size += size;
            println!("  [DRY RUN] {}: {} bytes", file_path.display(), size);
            continue;
        }
        match ingest_file(&store, file_path).await {
            Ok((chunks, size)) => {
                total_size += size as u64;
                total_chunks += chunks;
                println!(
                    "  ✓ {}: {} bytes → {} chunks",
                    file_path.display(),
                    size,
                    chunks
                );
            }
            Err(e) => {
                skipped += 1;
                eprintln!("  ✗ {e}");
            }
        }
    }

    println!("\n📊 Summary:");
    println!("  Total files: {}", files.len());
    if skipped > 0 {
        println!("  Not ingested: {skipped}");
    }
    println!("  Total size: {} KB", total_size / 1024);
    println!("  Total chunks: {}", total_chunks);
    println!(
        "  Average chunk size: {} bytes",
        if total_chunks > 0 {
            total_size / total_chunks as u64
        } else {
            0
        }
    );

    if !args.dry_run && skipped == 0 {
        println!("\n✅ Ingestion completed successfully");
    }

    Ok(skipped)
}

async fn handle_search(args: SearchArgs, store: Arc<Mutex<CliVectorStore>>) -> Result<(), String> {
    // Perform real search on core's vector store
    let start = Instant::now();
    let results = {
        let store_guard = store.lock().await;
        store_guard
            .search(&args.query, args.limit, args.threshold)
            .await?
    };
    let elapsed = start.elapsed();

    if args.format == "json" {
        // Nothing but the JSON on stdout, and the whole text of each result:
        // this output is read by a program.
        let json_results: Vec<_> = results
            .iter()
            .map(|r| {
                json!({
                    "id": r.id,
                    "score": r.score,
                    "text": r.text,
                    "metadata": r.metadata
                })
            })
            .collect();
        let out = serde_json::to_string_pretty(&json_results).map_err(|e| e.to_string())?;
        println!("{out}");
        return Ok(());
    }

    println!("\n\u{1f50d} Vector Search");
    println!("═══════════════════════════════════════════════════════════");
    println!("\nQuery: {}", args.query);
    println!("Limit: {}", args.limit);
    if let Some(threshold) = args.threshold {
        println!("Threshold: {}", threshold);
    }
    println!(
        "\n🔍 Results ({} found in {:.2}ms):",
        results.len(),
        elapsed.as_secs_f64() * 1000.0
    );
    println!("───────────────────────────────────────────────────────────");
    for (idx, result) in results.iter().enumerate() {
        println!(
            "\n[{}] Score: {:.4} │ ID: {}",
            idx + 1,
            result.score,
            result.id
        );
        println!("    {}", truncate_text(&result.text, 100));
        if !result.metadata.is_empty() {
            println!("    Metadata: {:?}", result.metadata);
        }
    }

    println!("\n✅ Search completed");
    Ok(())
}

async fn handle_benchmark(args: BenchmarkArgs) -> Result<(), String> {
    println!("\n⚡ Performance Benchmark");
    println!("═══════════════════════════════════════════════════════════");
    println!("\nIterations: {}", args.iterations);
    println!("Document size: {} bytes", args.doc_size);
    println!("Queries: {}\n", args.queries);

    // Chunking benchmark using core::FixedSizeChunker
    println!("📊 Chunking Performance (core::FixedSizeChunker):");
    let content = "sample ".repeat(args.doc_size / 7);

    let chunker = FixedSizeChunker::new(256, 50).map_err(|e| format!("Chunker error: {}", e))?;

    let start = Instant::now();
    for _ in 0..args.iterations {
        let _ = chunker
            .chunk_text(&content)
            .map_err(|e| format!("Chunking failed: {}", e))?;
    }
    let chunking_time = start.elapsed();
    println!("  Time: {:.2}ms", chunking_time.as_secs_f64() * 1000.0);
    println!(
        "  Throughput: {:.0} ops/sec",
        args.iterations as f64 / chunking_time.as_secs_f64()
    );

    // Vector store benchmark
    println!("\n🔍 Vector Store Performance (InMemoryVectorStore):");
    let store = InMemoryVectorStore::new(BOW_DIMENSION);
    let vector_dimension = BOW_DIMENSION as u64;

    // Benchmark upsert operations
    println!("  Upserting {} vectors with embeddings...", args.queries);
    let start = Instant::now();
    for i in 0..args.queries {
        let text = format!("sample document {}", i);
        let embedding = bow_embed(&text);
        store
            .upsert(i as u64, embedding, None)
            .await
            .map_err(|e| format!("Upsert failed: {}", e))?;
    }
    let upsert_time = start.elapsed();
    println!("  Upsert time: {:.2}ms", upsert_time.as_secs_f64() * 1000.0);
    println!(
        "  Throughput: {:.0} upserts/sec",
        args.queries as f64 / upsert_time.as_secs_f64()
    );

    // Benchmark search operations
    println!("\n  Searching {} times...", args.queries);
    let start = Instant::now();
    for i in 0..args.queries {
        let query = format!("search query {}", i);
        let query_embedding = bow_embed(&query);
        let _ = store
            .search(&query_embedding, 5)
            .await
            .map_err(|e| format!("Search failed: {}", e))?;
    }
    let search_time = start.elapsed();
    println!("  Search time: {:.2}ms", search_time.as_secs_f64() * 1000.0);
    println!(
        "  Throughput: {:.0} searches/sec",
        args.queries as f64 / search_time.as_secs_f64()
    );

    // Get actual vector count from store
    let actual_vector_count = store
        .count()
        .await
        .map_err(|e| format!("Failed to get vector count: {}", e))?;

    // Overall performance
    println!("\n  Total vectors: {}", actual_vector_count);
    println!("  Vector dimension: {}", vector_dimension);
    let total_ops = (args.queries * 2) as f64; // upserts + searches
    let total_time = upsert_time.as_secs_f64() + search_time.as_secs_f64();
    println!(
        "  Combined throughput: {:.0} ops/sec",
        total_ops / total_time
    );

    if args.memory {
        println!("\n💾 Memory Usage:");
        // Use actual vector count from store for memory calculation
        let heap_estimate_mb = estimate_heap_size(actual_vector_count, vector_dimension);
        println!("  Vectors: {}", actual_vector_count);
        println!("  Dimension: {}", vector_dimension);
        println!("  Heap estimate: {:.2} MB", heap_estimate_mb);
        if actual_vector_count > 0 {
            println!(
                "  Per-vector: {:.2} KB",
                (heap_estimate_mb * 1024.0) / actual_vector_count as f32
            );
        }
    }

    println!("\n✅ Benchmark completed");
    Ok(())
}

async fn handle_interactive(
    store: Arc<Mutex<CliVectorStore>>,
    dir: Option<&Path>,
) -> Result<(), String> {
    let place = dir.map_or("memory".to_string(), |d| d.display().to_string());
    let dimension = store.lock().await.store.dimension();
    println!("\n╔════════════════════════════════════════════════════════════╗");
    println!("║       Kumbukumbu RAG - Interactive Search Mode             ║");
    println!("╚════════════════════════════════════════════════════════════╝");
    println!("\nStore: {place}");
    println!("Embedding Dimension: {dimension}");
    println!("\nType 'help' for available commands, 'exit' to quit\n");

    let stdin = io::stdin();
    let reader = stdin.lock();
    let lines = reader.lines();

    for line in lines {
        let input = line.map_err(|e| e.to_string())?.trim().to_string();

        if input.is_empty() {
            continue;
        }

        let parts: Vec<&str> = input.split_whitespace().collect();
        match parts.first().copied() {
            Some("search") | Some("s") => {
                if parts.len() < 2 {
                    println!("Usage: search <query> [k]");
                    continue;
                }
                // A last word that is a number is k, unless it is all there is.
                let (words, k) = match parts[parts.len() - 1].parse::<usize>() {
                    Ok(k) if parts.len() > 2 => (&parts[1..parts.len() - 1], k),
                    _ => (&parts[1..], 5),
                };
                let query = words.join(" ");

                let search_result = {
                    let store_guard = store.lock().await;
                    store_guard.search(&query, k, None).await
                };
                match search_result {
                    Ok(results) => {
                        println!(
                            "\n📋 Found {} results for '{}' (k={}):",
                            results.len(),
                            query,
                            k
                        );
                        if results.is_empty() {
                            println!("  (No results found. Try ingesting documents first.)");
                        } else {
                            for (idx, result) in results.iter().enumerate() {
                                println!(
                                    "\n  [{}] Score: {:.4} | ID: {}",
                                    idx + 1,
                                    result.score,
                                    result.id
                                );
                                println!("      {}", truncate_text(&result.text, 80));
                            }
                        }
                        println!();
                    }
                    Err(e) => println!("  ❌ Search error: {}\n", e),
                }
            }
            Some("ingest") => {
                if parts.len() < 2 {
                    println!("Usage: ingest <file>");
                    continue;
                }
                let path = input[parts[0].len()..].trim();
                match ingest_file(&store, Path::new(path)).await {
                    Ok((chunks, _)) => {
                        println!("  ✓ Ingested {chunks} chunks from {path}\n");
                        save(&store, dir).await?;
                    }
                    Err(e) => println!("  ❌ {e}\n"),
                }
            }
            Some("info") | Some("status") => {
                // Get actual vector count from store
                let count = {
                    let store_guard = store.lock().await;
                    store_guard.count().await.unwrap_or(0)
                };

                println!("\nStore Info:");
                println!("  Type: {place}");
                println!("  Dimension: {dimension}");
                println!("  Vectors: {}", count);
                if count > 0 {
                    let heap_estimate_mb = estimate_heap_size(count, dimension as u64);
                    println!("  Heap estimate: {:.2} MB", heap_estimate_mb);
                }
                println!("  Status: Running\n");
            }
            Some("help") => {
                println!("\nAvailable Commands:");
                println!("  search <query> [k]  - Search (k=results, default 5)");
                println!("  ingest <file>       - Ingest document");
                println!("  info, status        - Show store info");
                println!("  help                - Show this message");
                println!("  exit, quit          - Exit\n");
            }
            Some("exit") | Some("quit") => {
                println!("Goodbye!");
                break;
            }
            Some(cmd) => {
                println!("Unknown command: '{}'. Type 'help' for commands.\n", cmd);
            }
            None => {}
        }
    }

    Ok(())
}

async fn handle_info(store: Arc<Mutex<CliVectorStore>>) -> Result<(), String> {
    println!("\n╔════════════════════════════════════════════════════════════╗");
    println!("║        Kumbukumbu RAG - System Information                 ║");
    println!("╚════════════════════════════════════════════════════════════╝");

    println!("\n📦 Application:");
    println!("  Name: kumbukumbu-rag");
    println!("  Version: {}", env!("CARGO_PKG_VERSION"));
    println!("  Type: CLI Tool");

    println!("\n💻 System:");
    println!("  OS: {}", std::env::consts::OS);
    println!("  Architecture: {}", std::env::consts::ARCH);
    println!("  CPUs: {}", num_cpus::get());

    println!("\n✨ Features:");
    println!("  ✓ Document Ingestion (files & directories)");
    println!("  ✓ Vector Search with Ranking");
    println!("  ✓ Interactive REPL Mode");
    println!("  ✓ Performance Benchmarking");
    println!("  ✓ Memory Profiling");

    // Get live store statistics
    let (vector_count, recipe, dimension) = {
        let guard = store.lock().await;
        let count = guard.count().await.unwrap_or(0);
        (count, guard.recipe(), guard.store.dimension())
    };

    println!("\n📊 Vector Store:");
    println!("  Type: In-Memory");
    println!("  Vectors: {}", vector_count);
    println!("  Embeddings: {recipe}");
    println!("  Dimension: {dimension}");
    if vector_count > 0 {
        let heap_estimate_mb = estimate_heap_size(vector_count, dimension as u64);
        println!("  Heap estimate: {:.2} MB", heap_estimate_mb);
    }
    println!("  Status: Running");

    println!("\n📚 Commands:");
    println!("  ingest      - Add documents to vector store");
    println!("  search      - Query the vector store");
    println!("  benchmark   - Run performance tests");
    println!("  interactive - Start interactive mode");

    println!("\n🔗 Repository: https://github.com/kionowo/kumbukumbu-rag");
    println!();
    Ok(())
}

// Helper functions

fn collect_files(
    path: &PathBuf,
    recursive: bool,
    extensions: &str,
) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let exts: Vec<&str> = extensions
        .split(',')
        .map(|e| e.trim().trim_start_matches('.'))
        .collect();

    if path.is_file() {
        files.push(path.clone());
    } else if path.is_dir() {
        collect_files_recursive(path, recursive, &exts, &mut files)
            .map_err(|e| format!("Error reading directory: {}", e))?
    }

    Ok(files)
}

fn collect_files_recursive(
    dir: &PathBuf,
    recursive: bool,
    extensions: &[&str],
    files: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let mut entries = fs::read_dir(dir)
        .and_then(|entries| entries.collect::<Result<Vec<_>, _>>())
        .map_err(|e| format!("{}: {}", dir.display(), e))?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();

        if path.is_file() {
            if let Some(ext) = path.extension() {
                let ext_str = ext.to_string_lossy();
                if extensions.contains(&ext_str.as_ref()) {
                    files.push(path);
                }
            }
        } else if recursive && entry.file_type().is_ok_and(|t| t.is_dir()) {
            // A link to a directory is not followed: it can lead back up here.
            collect_files_recursive(&path, recursive, extensions, files)?;
        }
    }

    Ok(())
}

/// Truncate text to a maximum number of Unicode characters (UTF-8-safe).
/// Delegates to the shared implementation in `kumbukumbu_rag_core`.
fn truncate_text(text: &str, max_chars: usize) -> String {
    kumbukumbu_rag_core::truncate_text(text, max_chars)
}

/// Estimate heap size used by vectors in memory
///
/// Calculates based on:
/// - Vector count from VectorStore
/// - Vector dimension (float32 = 4 bytes per element)
/// - HashMap overhead per vector (~200 bytes estimated)
/// - Metadata JSON overhead (~300 bytes estimated per vector)
///
/// # Arguments
/// * `vector_count` - Number of vectors in the store
/// * `vector_dimension` - Dimensionality of each vector
///
/// # Returns
/// Estimated heap size in megabytes
fn estimate_heap_size(vector_count: u64, vector_dimension: u64) -> f32 {
    const BYTES_PER_F32: u64 = 4;
    const HASHMAP_OVERHEAD_PER_VECTOR: u64 = 200; // HashMap entry overhead
    const METADATA_OVERHEAD_PER_VECTOR: u64 = 300; // JSON metadata overhead

    let vector_data_bytes = vector_count * vector_dimension * BYTES_PER_F32;
    let hashmap_overhead = vector_count * HASHMAP_OVERHEAD_PER_VECTOR;
    let metadata_bytes = vector_count * METADATA_OVERHEAD_PER_VECTOR;

    let total_bytes = vector_data_bytes + hashmap_overhead + metadata_bytes;
    total_bytes as f32 / (1024.0 * 1024.0) // Convert to MB
}

#[derive(Debug, Clone)]
struct SearchResult {
    id: String,
    score: f32,
    text: String,
    metadata: HashMap<String, String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_vector_store_init_default_args() {
        // Default CLI arguments: chunk_size=256, overlap=50
        let store = CliVectorStore::new(256, 50);
        assert!(
            store.is_ok(),
            "CliVectorStore should initialize with default args (256, 50)"
        );
    }

    #[test]
    fn test_cli_vector_store_init_zero_overlap() {
        let store = CliVectorStore::new(256, 0);
        assert!(
            store.is_ok(),
            "CliVectorStore should initialize with zero overlap"
        );
    }

    #[test]
    fn test_cli_vector_store_init_overlap_equals_chunk_size_fails() {
        // overlap must be strictly less than chunk_size
        let store = CliVectorStore::new(256, 256);
        assert!(
            store.is_err(),
            "CliVectorStore should reject overlap == chunk_size"
        );
    }

    #[test]
    fn test_cli_vector_store_init_overlap_exceeds_chunk_size_fails() {
        let store = CliVectorStore::new(256, 512);
        assert!(
            store.is_err(),
            "CliVectorStore should reject overlap > chunk_size"
        );
    }

    #[test]
    fn test_estimate_heap_size_zero_vectors() {
        // Zero vectors should result in minimal memory
        let size = estimate_heap_size(0, 768);
        assert_eq!(size, 0.0, "Zero vectors should use no memory");
    }

    #[test]
    fn test_estimate_heap_size_single_vector() {
        // 1 vector with 768 dimensions:
        // Vector data: 768 * 4 = 3072 bytes
        // HashMap overhead: 200 bytes
        // Metadata overhead: 300 bytes
        // Total: 3572 bytes = ~0.003433 MB
        let size = estimate_heap_size(1, 768);
        let expected = 3572.0 / (1024.0 * 1024.0);
        assert!(
            (size - expected).abs() < 0.0001,
            "Single vector calculation mismatch: {} vs {}",
            size,
            expected
        );
    }

    #[test]
    fn test_estimate_heap_size_thousand_vectors() {
        // 1000 vectors with 768 dimensions:
        // Vector data: 1000 * 768 * 4 = 3,072,000 bytes
        // HashMap overhead: 1000 * 200 = 200,000 bytes
        // Metadata overhead: 1000 * 300 = 300,000 bytes
        // Total: 3,572,000 bytes = 3.40576171875 MB
        let size = estimate_heap_size(1000, 768);
        let expected = 3_572_000.0 / (1024.0 * 1024.0);
        assert!(
            (size - expected).abs() < 0.001,
            "Thousand vectors calculation mismatch: {} vs {}",
            size,
            expected
        );
    }

    #[test]
    fn test_estimate_heap_size_scales_linearly_with_count() {
        let size_100 = estimate_heap_size(100, 768);
        let size_1000 = estimate_heap_size(1000, 768);

        // 1000 vectors should be ~10x larger than 100 vectors
        let ratio = size_1000 / size_100;
        assert!(
            (ratio - 10.0).abs() < 0.01,
            "Memory should scale linearly with vector count: ratio = {}",
            ratio
        );
    }

    #[test]
    fn test_estimate_heap_size_scales_linearly_with_dimension() {
        let size_384 = estimate_heap_size(100, 384);
        let size_768 = estimate_heap_size(100, 768);

        // 768-dim should be ~2x larger than 384-dim (vector data component)
        // accounting for overhead which is constant
        let ratio = size_768 / size_384;
        // With 100 vectors:
        // 384-dim: 384*4*100 + 100*500 = 153,600 + 50,000 = 203,600 bytes
        // 768-dim: 768*4*100 + 100*500 = 307,200 + 50,000 = 357,200 bytes
        // Ratio: 357,200 / 203,600 ≈ 1.754
        assert!(
            ratio > 1.5 && ratio < 2.0,
            "Memory should scale with dimension: ratio = {}",
            ratio
        );
    }

    #[test]
    fn test_estimate_heap_size_large_dataset() {
        // Realistic large dataset: 1 million vectors, 1536 dimensions (OpenAI embeddings)
        let size_mb = estimate_heap_size(1_000_000, 1536);

        // Vector data: 1M * 1536 * 4 = 6,144,000,000 bytes ≈ 5859.375 MiB
        // HashMap overhead: 1M * 200 = 200,000,000 bytes ≈ 190.735 MiB
        // Metadata overhead: 1M * 300 = 300,000,000 bytes ≈ 286.102 MiB
        // Total: ≈ 6336.2 MiB
        let expected_mb = 6_336.2;
        assert!(
            (size_mb - expected_mb).abs() < 10.0,
            "Large dataset estimate off: {} vs {}",
            size_mb,
            expected_mb
        );
    }

    // ── Ingest & Retrieval Integration Tests ──────────────────────────

    #[tokio::test]
    async fn test_ingest_single_document_and_search() {
        let mut store = CliVectorStore::new(256, 50).unwrap();

        let mut meta = HashMap::new();
        meta.insert("source".to_string(), "unit-test".to_string());

        let chunk_count = store
            .ingest_document(
                "doc1".into(),
                "Rust is a systems programming language focused on safety and performance.".into(),
                meta,
            )
            .await
            .unwrap();

        assert!(chunk_count > 0, "Should produce at least one chunk");

        // The store should now contain vectors
        let count = store.count().await.unwrap();
        assert_eq!(
            count, chunk_count as u64,
            "Vector count should match chunk count"
        );

        // Searching for the same text should return results
        let results = store
            .search("Rust safety performance", 5, None)
            .await
            .unwrap();
        assert!(
            !results.is_empty(),
            "Search should return results after ingestion"
        );
        assert!(
            results[0].score > 0.0,
            "Top result should have positive score"
        );
    }

    #[tokio::test]
    async fn test_ingest_multiple_documents_returns_all() {
        let mut store = CliVectorStore::new(256, 50).unwrap();

        // Ingest two documents
        let c1 = store
            .ingest_document(
                "rust-doc".into(),
                "Rust is a systems programming language. It provides memory safety without garbage collection.".into(),
                HashMap::new(),
            )
            .await
            .unwrap();

        let c2 = store
            .ingest_document(
                "cooking-doc".into(),
                "To bake a chocolate cake, preheat the oven to 350 degrees. Mix flour, sugar, and cocoa powder.".into(),
                HashMap::new(),
            )
            .await
            .unwrap();

        let total = store.count().await.unwrap();
        assert_eq!(
            total,
            (c1 + c2) as u64,
            "Store should contain all chunks from both documents"
        );

        // Search should return results from both documents
        let results = store.search("any query", 20, None).await.unwrap();
        let doc_ids: std::collections::HashSet<_> = results
            .iter()
            .filter_map(|r| r.metadata.get("doc_id").cloned())
            .collect();
        assert!(
            doc_ids.contains("rust-doc"),
            "Results should include rust-doc"
        );
        assert!(
            doc_ids.contains("cooking-doc"),
            "Results should include cooking-doc"
        );
    }

    #[tokio::test]
    async fn test_ingest_metadata_preserved_in_search_results() {
        let mut store = CliVectorStore::new(256, 50).unwrap();

        let mut meta = HashMap::new();
        meta.insert("author".to_string(), "Ada Lovelace".to_string());
        meta.insert("year".to_string(), "1843".to_string());

        store
            .ingest_document(
                "notes".into(),
                "Analytical engine notes on computing machines.".into(),
                meta,
            )
            .await
            .unwrap();

        let results = store
            .search("analytical engine computing", 5, None)
            .await
            .unwrap();
        assert!(!results.is_empty());

        let top = &results[0];
        assert_eq!(
            top.metadata.get("doc_id").map(|s| s.as_str()),
            Some("notes")
        );
        assert_eq!(
            top.metadata.get("author").map(|s| s.as_str()),
            Some("Ada Lovelace")
        );
        assert_eq!(top.metadata.get("year").map(|s| s.as_str()), Some("1843"));
    }

    #[tokio::test]
    async fn test_ingest_long_document_produces_multiple_chunks() {
        let mut store = CliVectorStore::new(100, 20).unwrap(); // small chunks

        // Create a document longer than one chunk
        let long_text = "The quick brown fox jumps over the lazy dog. ".repeat(20); // ~900 chars

        let chunk_count = store
            .ingest_document("long-doc".into(), long_text, HashMap::new())
            .await
            .unwrap();

        assert!(
            chunk_count > 1,
            "Long document should be split into multiple chunks, got {}",
            chunk_count
        );

        let count = store.count().await.unwrap();
        assert_eq!(count, chunk_count as u64);
    }

    #[tokio::test]
    async fn test_search_with_threshold_filters_low_scores() {
        let mut store = CliVectorStore::new(256, 50).unwrap();

        store
            .ingest_document(
                "doc1".into(),
                "Quantum computing uses qubits and superposition.".into(),
                HashMap::new(),
            )
            .await
            .unwrap();

        // Search with a very high threshold — should filter out low-confidence matches
        let results = store
            .search("completely unrelated topic about gardening", 5, Some(0.99))
            .await
            .unwrap();
        // With a 0.99 threshold and unrelated query, we expect few or no results
        // (DummyEmbedder is hash-based so scores are somewhat random, but very high
        // thresholds should still filter aggressively)
        for r in &results {
            assert!(
                r.score >= 0.99,
                "All results should meet threshold, got {}",
                r.score
            );
        }
    }

    #[tokio::test]
    async fn test_search_empty_store_returns_nothing() {
        let store = CliVectorStore::new(256, 50).unwrap();

        let results = store.search("any query", 10, None).await.unwrap();
        assert!(results.is_empty(), "Empty store should return no results");
    }

    #[tokio::test]
    async fn test_ingest_and_snapshot_roundtrip() {
        let mut store = CliVectorStore::new(256, 50).unwrap();

        let mut meta = HashMap::new();
        meta.insert("tag".to_string(), "test".to_string());

        let chunk_count = store
            .ingest_document(
                "snap-doc".into(),
                "Snapshot persistence test content for verification.".into(),
                meta,
            )
            .await
            .unwrap();
        assert!(chunk_count > 0);

        // Take a snapshot
        let snapshot = store.snapshot();
        assert_eq!(snapshot.entries.len(), chunk_count);
        assert_eq!(snapshot.dimension, BOW_DIMENSION);
        assert_eq!(snapshot.next_id, store.next_id);

        // Verify snapshot entries have vectors and metadata
        for entry in &snapshot.entries {
            assert_eq!(
                entry.vector.len(),
                BOW_DIMENSION,
                "Each vector should have the embedder's dimension"
            );
            let meta = entry.metadata.as_ref().expect("Entry should have metadata");
            assert_eq!(
                meta.get("doc_id").and_then(|v| v.as_str()),
                Some("snap-doc")
            );
        }
    }

    // ── Heap Size Tests ─────────────────────────────────────────────────

    #[test]
    fn test_estimate_heap_size_components() {
        // Verify the calculation breaks down correctly
        let vector_count = 1000u64;
        let dimension = 512u64;

        // Manual calculation
        let vector_data = vector_count * dimension * 4;
        let hashmap_overhead = vector_count * 200;
        let metadata_overhead = vector_count * 300;
        let expected_bytes = vector_data + hashmap_overhead + metadata_overhead;
        let expected_mb = expected_bytes as f32 / (1024.0 * 1024.0);

        let actual = estimate_heap_size(vector_count, dimension);
        assert!(
            (actual - expected_mb).abs() < 0.001,
            "Component breakdown mismatch: {} vs {}",
            actual,
            expected_mb
        );
    }
}
