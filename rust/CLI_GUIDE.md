# Kumbukumbu RAG CLI Guide

## Overview

The Kumbukumbu RAG Command-Line Interface provides powerful tools for document ingestion, vector search, and performance benchmarking. This guide covers all available commands and usage patterns.

## Installation

From a clone of the repository, with a Rust toolchain:

```bash
cargo build --manifest-path rust/Cargo.toml --release -p kumbukumbu-rag-cli
```

The binary is `rust/target/release/kumbukumbu-rag`. Each
[release](https://github.com/kionowo/kumbukumbu-rag/releases) also carries it,
built for Linux, macOS and Windows.

## Embeddings

The CLI takes the server's settings: `KUMBUKUMBU_RAG_EMBEDDING_PROVIDER` (local,
openai, google, mistral, voyage…), `KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH` for a
local ONNX model, and the others of [the deployment guide](../docs/DEPLOYMENT-GUIDE.md).
With none of them set and no model in `./models/embedding`, it matches the words of
the query, not its meaning, and says so on stderr.

A store remembers what made its vectors and is refused with anything else. One
made by 0.1.0 is converted when it is opened.

## Global Options

These options apply to all commands:

- `--store-path <DIR>` - Path to persistent store directory (env: `KUMBUKUMBU_STORE_PATH`)
- `-v, --verbose` - Increase verbosity level (can be used multiple times)

> **Important:** Without `--store-path`, the CLI uses an ephemeral in-memory store.
> Data ingested in one invocation will **not** be available in subsequent runs.
> Always pass `--store-path` (or set `KUMBUKUMBU_STORE_PATH`) for workflows that
> span multiple CLI commands.

## Quick Start

### Display Help
```bash
kumbukumbu-rag --help
kumbukumbu-rag --version
```

### System Information
```bash
kumbukumbu-rag info
```

## Commands

### 1. Ingest Command

Add documents to the vector store from files or directories.

#### Syntax
```bash
kumbukumbu-rag [--store-path <DIR>] ingest [OPTIONS] <PATH>
```

#### Arguments
- `<PATH>` - File or directory path to ingest

#### Options
- `-c, --chunk-size <SIZE>` - Chunk size in characters (default: 256)
- `-o, --overlap <SIZE>` - Chunk overlap in characters (default: 50)
- `-r, --recursive` - Recursively ingest directories
- `-e, --extensions <EXT>` - File extensions to include, comma-separated (default: txt,md,json)
- `--dry-run` - Show what would be ingested without actually ingesting
- `-v, --verbose` - Increase verbosity level (can be used multiple times)

A file ingested again replaces what was stored from it. One that cannot be read
is named, the others are kept, and the command ends with an error. Links to
directories are not followed.

#### Examples

**Ingest a single file (ephemeral):**
```bash
kumbukumbu-rag ingest documents/article.txt
```

**Ingest with persistent storage:**
```bash
kumbukumbu-rag --store-path ./data ingest documents/article.txt
```

**Ingest a directory recursively:**
```bash
kumbukumbu-rag --store-path ./data ingest ./docs -r
```

**Ingest with custom chunk size:**
```bash
kumbukumbu-rag --store-path ./data ingest ./docs -c 512 -o 100 -r
```

**Filter by file extensions:**
```bash
kumbukumbu-rag --store-path ./data ingest ./docs -e "txt,md" -r
```

**Dry run (preview what would be ingested):**
```bash
kumbukumbu-rag ingest ./docs --dry-run -r
```

**Using environment variable instead of flag:**
```bash
export KUMBUKUMBU_STORE_PATH=./data
kumbukumbu-rag ingest ./docs -r
```

**Verbose output:**
```bash
kumbukumbu-rag -v ingest ./docs -r
```

#### Output Example
```
📚 Document Ingestion
═══════════════════════════════════════════════════════════

📁 Found 3 file(s) to process

  ✓ /home/user/docs/article1.txt: 2500 bytes → 10 chunks
  ✓ /home/user/docs/article2.md: 3200 bytes → 13 chunks
  ✓ /home/user/docs/article3.json: 1500 bytes → 6 chunks

📊 Summary:
  Total files: 3
  Total size: 7 KB
  Total chunks: 29
  Average chunk size: 240 bytes

✅ Ingestion completed successfully
```

---

### 2. Search Command

Query the vector store for relevant documents.

#### Syntax
```bash
kumbukumbu-rag [--store-path <DIR>] search [OPTIONS] <QUERY>
```

#### Arguments
- `<QUERY>` - Search query text

#### Options
- `-k, --limit <K>` - Number of results to return (default: 5)
- `--threshold <THRESHOLD>` - Similarity threshold 0.0-1.0 (optional)
- `-f, --format <FORMAT>` - Output format: text or json (default: text). With
  json, stdout holds the results and nothing else, each with its whole text
- `-v, --verbose` - Increase verbosity level

#### Examples

**Simple search (reads from persistent store):**
```bash
kumbukumbu-rag --store-path ./data search "quantum computing"
```

**Search with custom result limit:**
```bash
kumbukumbu-rag search "machine learning" -k 10
```

**Search with similarity threshold:**
```bash
kumbukumbu-rag search "AI algorithms" --threshold 0.7
```

**JSON output:**
```bash
kumbukumbu-rag --store-path ./data search "neural networks" -f json > results.json
```

#### Output Example
```
🔍 Vector Search
═══════════════════════════════════════════════════════════

Query: quantum computing
Limit: 5

📋 Results (5 found in 12.34ms):
───────────────────────────────────────────────────────────

[1] Score: 0.9512 │ ID: doc-1
    Quantum computing applications and future trends...
    Metadata: {"source": "research"}

[2] Score: 0.8734 │ ID: doc-2
    Quantum algorithms and their applications...
    Metadata: {"source": "tutorial"}

✅ Search completed
```

---

### 3. Benchmark Command

Run performance benchmarks on the system.

#### Syntax
```bash
kumbukumbu-rag benchmark [OPTIONS]
```

#### Options
- `-n, --iterations <N>` - Number of iterations (default: 1000)
- `-s, --doc-size <SIZE>` - Document size in bytes (default: 256)
- `-q, --queries <Q>` - Number of queries to run (default: 100)
- `--memory` - Include memory benchmark
- `-v, --verbose` - Increase verbosity level

#### Examples

**Standard benchmark:**
```bash
kumbukumbu-rag benchmark
```

**Benchmark with custom parameters:**
```bash
kumbukumbu-rag benchmark -n 5000 -s 1024 -q 500
```

**Include memory profiling:**
```bash
kumbukumbu-rag benchmark --memory
```

#### Output Example
```
⚡ Performance Benchmark
═══════════════════════════════════════════════════════════

Iterations: 1000
Document size: 256 bytes
Queries: 100

📊 Chunking Performance:
  Time: 45.32ms
  Throughput: 22061 ops/sec

🔍 Search Performance:
  Time: 234.56ms
  Throughput: 426 queries/sec

💾 Memory Usage:
  Heap: ~64 MB

✅ Benchmark completed
```

---

### 4. Interactive Command

Start an interactive REPL (Read-Eval-Print Loop) for real-time search and ingestion.

#### Syntax
```bash
kumbukumbu-rag interactive [OPTIONS] [STORE]
```

#### Arguments
- `[STORE]` - Store directory, as `--store-path`; "memory", the default, keeps nothing

#### Options
- `-v, --verbose` - Increase verbosity level

#### Examples

**Start interactive mode with in-memory store:**
```bash
kumbukumbu-rag interactive
```

**On a store directory:**
```bash
kumbukumbu-rag interactive ./data
```

#### Interactive Commands

Once in interactive mode, you can use:

```
kumbukumbu-rag> help

Available Commands:
  search <query> [k]  - Search (k=results, default 5)
  ingest <file>       - Ingest document
  info, status        - Show store info
  help                - Show this message
  exit, quit          - Exit
```

#### Interactive Examples

```bash
kumbukumbu-rag> search quantum computing
Found 2 results:
  [1] 0.9512 - doc-1
  [2] 0.8734 - doc-2

kumbukumbu-rag> ingest documents/article.txt
✓ Ingested 10 chunks from documents/article.txt

kumbukumbu-rag> info
Store Info:
  Type: memory
  Dimension: 384
  Status: Running

kumbukumbu-rag> exit
Goodbye!
```

---

### 5. Info Command

Display system and application information.

#### Syntax
```bash
kumbukumbu-rag info
```

#### Output Example
```
╔════════════════════════════════════════════════════════════╗
║        Kumbukumbu RAG - System Information                 ║
╚════════════════════════════════════════════════════════════╝

📦 Application:
  Name: kumbukumbu-rag
  Version: 0.1.1
  Type: CLI Tool

💻 System:
  OS: linux
  Architecture: x86_64
  CPUs: 8

✨ Features:
  ✓ Document Ingestion (files & directories)
  ✓ Vector Search with Ranking
  ✓ Interactive REPL Mode
  ✓ Performance Benchmarking
  ✓ Memory Profiling

📚 Commands:
  ingest      - Add documents to vector store
  search      - Query the vector store
  benchmark   - Run performance tests
  interactive - Start interactive mode

🔗 Repository: https://github.com/kionowo/kumbukumbu-rag
```

---

## Verbosity Levels

Control logging output with the `-v` flag:

```bash
kumbukumbu-rag ingest ./docs              # No verbose output
kumbukumbu-rag -v ingest ./docs           # Info level
kumbukumbu-rag -vv ingest ./docs          # Debug level
kumbukumbu-rag -vvv ingest ./docs         # Trace level
```

---

## Advanced Usage

### Batch Processing

Process multiple directories:
```bash
for dir in docs/*; do
  kumbukumbu-rag ingest "$dir" -r
done
```

### Performance Profiling

```bash
kumbukumbu-rag benchmark -n 10000 -s 4096 --memory
```

---

## Troubleshooting

### "Path does not exist" error
```bash
# Check path exists
ls -la ./documents

# Use absolute path
kumbukumbu-rag ingest /home/user/documents
```

### Out of memory errors
- Reduce document size with `-s` flag
- Reduce iterations with `-n` flag
- Use smaller chunk sizes: `-c 128`

### Slow search performance
- Reduce number of results: `-k 3`
- Use similarity threshold: `--threshold 0.8`
- Check system resources: `kumbukumbu-rag info`

---

## Performance Tips

1. **Optimal Chunk Size**: 256-512 characters for most use cases
2. **Chunk Overlap**: 50-100 characters for semantic continuity
3. **Batch Operations**: Process multiple small files faster than one large file
4. **Search Optimization**: Use threshold to filter low-relevance results

---

## Environment Variables

| Variable | Description |
|---|---|
| `KUMBUKUMBU_STORE_PATH` | Persistent store directory (equivalent to `--store-path`) |
| `RUST_LOG` | Logging level (`warn`, `info`, `debug`, `trace`), unless `-v` is given |
| `KUMBUKUMBU_RAG_EMBEDDING_…` | The embedding model, see [Embeddings](#embeddings) |

```bash
# Persistent store via env var
export KUMBUKUMBU_STORE_PATH=./data

# Set logging level
export RUST_LOG=debug

# Run CLI — store path is picked up automatically
kumbukumbu-rag ingest ./docs -r
kumbukumbu-rag search "query"
```

---

## Examples

### Complete Workflow

```bash
# 1. Display system info
kumbukumbu-rag info

# 2. Ingest documents (with persistent storage)
kumbukumbu-rag --store-path ./data ingest ./knowledge_base -r -c 512

# 3. Search (reads from the same persistent store)
kumbukumbu-rag --store-path ./data search "machine learning"

# 4. Run benchmark
kumbukumbu-rag benchmark -n 1000

# 5. Start interactive search
kumbukumbu-rag --store-path ./data interactive

# In interactive mode:
# > search AI machine learning
# > search quantum computing 3
# > exit
```

---

## See Also

- [Server Guide](SERVER_GUIDE.md) - Running the API server

