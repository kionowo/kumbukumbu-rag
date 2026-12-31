use clap::{Parser, Subcommand};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::{self, BufRead};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::runtime::Runtime;
use tokio::sync::Mutex;

// Core imports
use kumbukumbu_rag_core::{
    Chunker, FixedSizeChunker, InMemoryVectorStore, VectorStore as VectorStoreTrait,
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

/// Save the current vector store to disk.
fn save_store(store: &CliVectorStore, dir: &std::path::Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("Cannot create store dir: {}", e))?;
    let snap = store.snapshot();
    let json =
        serde_json::to_string_pretty(&snap).map_err(|e| format!("Serialization error: {}", e))?;
    fs::write(snapshot_path(dir), json).map_err(|e| format!("Cannot write store file: {}", e))?;
    Ok(())
}

/// Load a vector store from disk (returns None if file does not exist).
async fn load_store(
    dir: &std::path::Path,
    chunk_size: usize,
    overlap: usize,
) -> Result<CliVectorStore, String> {
    let path = snapshot_path(dir);
    if !path.exists() {
        return CliVectorStore::new(chunk_size, overlap);
    }
    let json = fs::read_to_string(&path).map_err(|e| format!("Cannot read store file: {}", e))?;
    let snap: StoreSnapshot =
        serde_json::from_str(&json).map_err(|e| format!("Cannot parse store file: {}", e))?;

    let mut cli_store = CliVectorStore::new(chunk_size, overlap)?;
    cli_store.next_id = snap.next_id;
    // Rebuild the in-memory vector store from the snapshot
    cli_store.store = InMemoryVectorStore::new(snap.dimension);
    for entry in snap.entries {
        cli_store
            .store
            .upsert(entry.id, entry.vector, entry.metadata)
            .await
            .map_err(|e| format!("Failed to restore vector {}: {}", entry.id, e))?;
    }
    Ok(cli_store)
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
    /// Store type (in-memory or path)
    #[arg(value_name = "STORE", default_value = "memory")]
    store: String,

    /// Embedding dimension
    #[arg(short = 'd', long, default_value = "768")]
    dimension: usize,
}

/// DummyEmbedder: Simple hash-based embedding for demo purposes
struct DummyEmbedder;

impl DummyEmbedder {
    /// Generate a deterministic embedding from text using hash
    fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        let hash_value = hasher.finish() as f32;

        // Create 768-dim vector seeded by hash
        let mut embedding = vec![0.0_f32; 768];
        let seed = hash_value / (u64::MAX as f32);

        for (i, elem) in embedding.iter_mut().enumerate() {
            let hash_i = ((seed * (i as f32 + 1.0)) * 2654435761.0).fract();
            *elem = (hash_i * 2.0) - 1.0; // Range [-1, 1]
        }

        // Normalize to unit vector for cosine similarity
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for elem in &mut embedding {
                *elem /= norm;
            }
        }

        embedding
    }
}

/// Wrapper around core VectorStore for async operations
struct CliVectorStore {
    store: InMemoryVectorStore,
    chunker: FixedSizeChunker,
    embedder: DummyEmbedder,
    next_id: u64,
}

impl CliVectorStore {
    fn new(chunk_size: usize, overlap: usize) -> Result<Self, String> {
        // Validate overlap before constructing the chunker: overlap must be
        // strictly less than chunk_size (the FixedSizeChunker validation rule).
        if overlap >= chunk_size {
            return Err(format!(
                "Invalid chunking config: overlap ({}) must be less than chunk_size ({})",
                overlap, chunk_size
            ));
        }
        let chunker = FixedSizeChunker::new(chunk_size, overlap)
            .map_err(|e| format!("Invalid chunking config: {}", e))?;
        Ok(Self {
            store: InMemoryVectorStore::new(768), // Default dimension
            chunker,
            embedder: DummyEmbedder,
            next_id: 1,
        })
    }

    /// Ingest document by chunking and storing with embeddings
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

        let mut chunk_count = 0;
        for chunk in chunks {
            // Generate embedding from chunk text using DummyEmbedder
            let embedding = self.embedder.embed_text(&chunk.text);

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
                .upsert(self.next_id, embedding, Some(chunk_metadata))
                .await
                .map_err(|e| format!("Upsert failed: {}", e))?;
            self.next_id += 1;
            chunk_count += 1;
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
        let query_embedding = self.embedder.embed_text(query);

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
            entries,
        }
    }
}

fn main() {
    let cli = Cli::parse();

    // Configure logging
    match cli.verbose {
        0 => std::env::set_var("RUST_LOG", "warn"),
        1 => std::env::set_var("RUST_LOG", "info"),
        2 => std::env::set_var("RUST_LOG", "debug"),
        _ => std::env::set_var("RUST_LOG", "trace"),
    }

    tracing_subscriber::fmt::init();

    // Create runtime for async operations
    let rt = Runtime::new().expect("Failed to create tokio runtime");

    // Create or load shared vector store
    let store_path = cli.store_path.clone();
    let store = if let Some(ref dir) = store_path {
        let loaded = rt
            .block_on(load_store(dir, 256, 50))
            .expect("Failed to load persistent store");
        // On stderr: stdout carries the answer, which `search -f json` pipes on.
        eprintln!("📂 Loaded persistent store from {}", dir.display());
        Arc::new(Mutex::new(loaded))
    } else {
        Arc::new(Mutex::new(
            CliVectorStore::new(256, 50).expect("Failed to initialize vector store"),
        ))
    };

    match cli.command {
        Commands::Ingest(args) => {
            if let Err(e) = rt.block_on(handle_ingest(args, store.clone())) {
                eprintln!("❌ Ingest error: {}", e);
                std::process::exit(1);
            }
            // Persist store after ingestion
            if let Some(ref dir) = store_path {
                let guard = rt.block_on(store.lock());
                if let Err(e) = save_store(&guard, dir) {
                    eprintln!("⚠️  Failed to save store: {}", e);
                } else {
                    println!("💾 Store saved to {}", dir.display());
                }
            }
        }
        Commands::Search(args) => {
            if let Err(e) = rt.block_on(handle_search(args, store.clone())) {
                eprintln!("❌ Search error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::Benchmark(args) => {
            if let Err(e) = rt.block_on(handle_benchmark(args)) {
                eprintln!("❌ Benchmark error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::Interactive(args) => {
            if let Err(e) = rt.block_on(handle_interactive(args, store.clone())) {
                eprintln!("❌ Interactive error: {}", e);
                std::process::exit(1);
            }
            // Persist store after interactive session
            if let Some(ref dir) = store_path {
                let guard = rt.block_on(store.lock());
                if let Err(e) = save_store(&guard, dir) {
                    eprintln!("⚠️  Failed to save store: {}", e);
                } else {
                    println!("💾 Store saved to {}", dir.display());
                }
            }
        }
        Commands::Info => {
            if let Err(e) = rt.block_on(handle_info(store.clone())) {
                eprintln!("❌ Info error: {}", e);
                std::process::exit(1);
            }
        }
    }
}

async fn handle_ingest(args: IngestArgs, store: Arc<Mutex<CliVectorStore>>) -> Result<(), String> {
    println!("\n📚 Document Ingestion");
    println!("═══════════════════════════════════════════════════════════");

    let path = &args.path;
    if !path.exists() {
        return Err(format!("Path does not exist: {}", path.display()));
    }

    let files = collect_files(path, args.recursive, &args.extensions)?;
    println!("\n📁 Found {} file(s) to process", files.len());

    let mut total_size: u64 = 0;
    let mut total_chunks = 0;

    for file_path in &files {
        let content = fs::read_to_string(file_path)
            .map_err(|e| format!("Cannot read {}: {}", file_path.display(), e))?;

        total_size += content.len() as u64;

        if !args.dry_run {
            // Ingest document using core's VectorStore
            let doc_id = format!(
                "{}_{}",
                file_path.file_stem().unwrap_or_default().to_string_lossy(),
                total_size
            );
            let mut metadata = HashMap::new();
            metadata.insert(
                "source".to_string(),
                file_path.to_string_lossy().to_string(),
            );
            metadata.insert("file_size".to_string(), content.len().to_string());

            let content_len = content.len();
            let chunk_count = {
                let mut store_guard = store.lock().await;
                store_guard
                    .ingest_document(doc_id, content, metadata)
                    .await?
            };
            total_chunks += chunk_count;

            println!(
                "  ✓ {}: {} bytes → {} chunks",
                file_path.display(),
                content_len,
                chunk_count
            );
        } else {
            println!(
                "  [DRY RUN] {}: {} bytes",
                file_path.display(),
                content.len()
            );
        }
    }

    println!("\n📊 Summary:");
    println!("  Total files: {}", files.len());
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

    if !args.dry_run {
        println!("\n✅ Ingestion completed successfully (using core::FixedSizeChunker)");
    }

    Ok(())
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
    let store = InMemoryVectorStore::new(768);
    let embedder = DummyEmbedder;
    let vector_dimension = 768u64;

    // Benchmark upsert operations
    println!("  Upserting {} vectors with embeddings...", args.queries);
    let start = Instant::now();
    for i in 0..args.queries {
        let text = format!("sample document {}", i);
        let embedding = embedder.embed_text(&text);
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
        let query_embedding = embedder.embed_text(&query);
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
    args: InteractiveArgs,
    store: Arc<Mutex<CliVectorStore>>,
) -> Result<(), String> {
    println!("\n╔════════════════════════════════════════════════════════════╗");
    println!("║       Kumbukumbu RAG - Interactive Search Mode             ║");
    println!("╚════════════════════════════════════════════════════════════╝");
    println!("\nStore: {}", args.store);
    println!("Embedding Dimension: {}", args.dimension);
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
                let query = parts[1..].join(" ");
                let k = parts
                    .last()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(5);

                // Perform real search using DummyEmbedder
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
                println!("\nInteractive ingest not yet implemented in async context.");
                println!("Use the main 'ingest' command from CLI instead.\n");
            }
            Some("info") | Some("status") => {
                // Get actual vector count from store
                let count = {
                    let store_guard = store.lock().await;
                    store_guard.count().await.unwrap_or(0)
                };

                println!("\nStore Info:");
                println!("  Type: {}", args.store);
                println!("  Dimension: {}", args.dimension);
                println!("  Vectors: {}", count);
                if count > 0 {
                    let heap_estimate_mb = estimate_heap_size(count, args.dimension as u64);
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
    println!("  Type: CLI Tool & REST API");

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
    println!("  ✓ REST API Server");
    println!("  ✓ Health Checks & Metrics");

    // Get live store statistics
    let vector_count = {
        let store_guard = store.lock().await;
        store_guard.count().await.unwrap_or(0)
    };

    println!("\n📊 Vector Store:");
    println!("  Type: In-Memory");
    println!("  Vectors: {}", vector_count);
    println!("  Dimension: 768");
    if vector_count > 0 {
        let heap_estimate_mb = estimate_heap_size(vector_count, 768);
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
    let exts: Vec<&str> = extensions.split(',').collect();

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
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();

        if path.is_file() {
            if let Some(ext) = path.extension() {
                let ext_str = ext.to_string_lossy();
                if extensions.contains(&ext_str.as_ref()) {
                    files.push(path);
                }
            }
        } else if path.is_dir() && recursive {
            collect_files_recursive(&path, recursive, extensions, files)?;
        }
    }

    Ok(())
}

// Note: Removed old mock implementations - now using core:
// - core::FixedSizeChunker provides real UTF-8 safe chunking
// - core::retrieval distance metrics provide cosine/dot/l2 similarity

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
        assert_eq!(snapshot.dimension, 768);
        assert_eq!(snapshot.next_id, store.next_id);

        // Verify snapshot entries have vectors and metadata
        for entry in &snapshot.entries {
            assert_eq!(
                entry.vector.len(),
                768,
                "Each vector should have 768 dimensions"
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
