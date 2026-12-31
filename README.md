<p align="center">
  <strong>Kumbukumbu RAG</strong><br>
  <em>High-performance Retrieval-Augmented Generation engine</em>
</p>


---

Kumbukumbu RAG is a Retrieval-Augmented Generation system with a **Rust core** (chunking, search, caching) and a **Python layer** over it. Use it from Python, from the command line, or as a REST server.

## Why Kumbukumbu RAG

| Capability | What you get |
|---|---|
| **Rust core** | Chunking, search and caching in compiled code |
| **5 chunking strategies** | Fixed, sentence, paragraph, semantic, and hierarchical splitting |
| **Hybrid retrieval** | Vector search + BM25 keyword search fused via Reciprocal Rank Fusion |
| **MMR diversity** | Maximal Marginal Relevance reranking to reduce redundant results |
| **Multi-level cache** | L1 in-memory LRU + L2 Redis with TTL, warming, and metrics |
| **Pluggable backends** | In-memory, Qdrant, Pinecone, Weaviate vector stores |
| **Embeddings** | Local ONNX models by default; OpenAI, Google, Mistral, Voyage, or a self-hosted server |
| **Cross-encoder reranking** | Local HuggingFace models or remote API rerankers |
| **Operations** | Auth, health probes, Prometheus metrics, Docker deployment |
| **Multi-tenancy** | Domain, tenant, and app-level isolation |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Access Layer                         │
│          CLI  ·  REST API (Axum)  ·  Python             │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│               Python Application Layer                  │
│  RAGService  ·  RAGPipeline  ·  Answer cache            │
│  Graph Retriever  ·  Knowledge Graph                    │
│  Streaming  ·  Context compression                      │
└───────────────────────┬─────────────────────────────────┘
                        │ PyO3 bindings (automatic fallback)
┌───────────────────────▼─────────────────────────────────┐
│                Rust Performance Core                    │
│                                                         │
│  Chunking        Retrieval         Embeddings           │
│  ┌───────────┐   ┌──────────────┐  ┌────────────────┐  │
│  │ Fixed     │   │ Similarity   │  │ Local ONNX     │  │
│  │ Sentence  │   │ BM25         │  │ Remote         │  │
│  │ Paragraph │   │ Hybrid (RRF) │  │ Cached         │  │
│  │ Semantic  │   │ MMR          │  └────────────────┘  │
│  │ Hierarch. │   │ Reranker     │                       │
│  └───────────┘   └──────────────┘  Cache                │
│                                    ┌────────────────┐   │
│  VectorStore Backends              │ L1 LRU         │   │
│  ┌──────────────────────────────┐  │ L2 Redis       │   │
│  │ InMemory · Qdrant · Pinecone│  │ Multi-Level    │   │
│  │ Weaviate                    │  │ Metrics        │   │
│  └──────────────────────────────┘  └────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

## Quick Start

### Install

```bash
pip install kumbukumbu-rag                      # Python 3.12, 3.13, 3.14
pip install "kumbukumbu-rag[qdrant]"            # or pinecone, weaviate, neo4j
```

The command line and the server are in each
[release](https://github.com/kionowo/kumbukumbu-rag/releases), for Linux, macOS
and Windows; the Rust core is
[`kumbukumbu-rag-core`](https://crates.io/crates/kumbukumbu-rag-core).

### Install from source

It needs Python 3.12, 3.13 or 3.14, and a Rust toolchain. Cargo fetches [`kumbukumbu-embeddings`](https://github.com/kionowo/kumbukumbu-embeddings)
from its public repository by git.

```bash
git clone https://github.com/kionowo/kumbukumbu-rag
cd kumbukumbu-rag
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"   # compiles the Rust bindings (maturin is the build backend)
pytest python/tests
```

The two binaries, `kumbukumbu-rag` (CLI) and `kumbukumbu-rag-server` (REST
API), build with `cargo build --release --manifest-path rust/Cargo.toml`.

---

## Usage

### Python API

```python
import asyncio
import os

from kumbukumbu_rag import (
    RAGService, RAGServiceConfig,
    ChunkingSettings, EmbeddingConfig, VectorStoreConfig,
    QueryConfig, VectorStoreBackend,
)

async def main() -> None:
    config = RAGServiceConfig(
        tenant_id="acme",
        app_id="docs",
        chunking=ChunkingSettings(
            strategy="sentence",       # fixed | sentence | paragraph | semantic | hierarchical
            max_chunk_size=800,
            overlap=50,
        ),
        vectorstore=VectorStoreConfig(
            backend=VectorStoreBackend.QDRANT,
            qdrant_url="http://localhost:6333",
            qdrant_collection="kumbukumbu_docs",
            dimension=1536,
            metric="cosine",           # cosine | euclidean | dot_product
        ),
        embedding=EmbeddingConfig(
            model="text-embedding-3-small",
            api_key=os.environ["OPENAI_API_KEY"],
            dims=1536,
        ),
        query=QueryConfig(
            default_k=5,
            score_threshold=None,
            enable_rerank=True,
        ),
    )

    rag = RAGService(config)

    # Ingest
    await rag.ingest([
        {"id": "doc1", "text": "Retrieval-augmented generation combines...", "metadata": {"source": "paper"}},
    ])

    # Query
    results = await rag.query("what is RAG?", k=5)
    for result in results:
        print(f"[{result.score:.3f}] {result.text}")

asyncio.run(main())
```

### CLI

```bash
# Ingest with persistent storage
kumbukumbu-rag --store-path ./data ingest ./documents --chunk-size 256 --overlap 50

# Search
kumbukumbu-rag --store-path ./data search "retrieval augmented generation" -k 5

# Interactive REPL
kumbukumbu-rag --store-path ./data interactive

# Run benchmarks
kumbukumbu-rag benchmark --iterations 1000

# System info
kumbukumbu-rag info
```

> **Note:** Without an embedding model the CLI matches words, not meaning, and
> says so. It takes the server's settings (`KUMBUKUMBU_RAG_EMBEDDING_PROVIDER`,
> `KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH`…).

> **Note:** Without `--store-path`, the CLI uses an ephemeral in-memory store. Data is lost when the process exits. Always use `--store-path` (or `KUMBUKUMBU_STORE_PATH`) for workflows that span multiple CLI invocations.

### REST API Server

```bash
# Production (requires API key)
KUMBUKUMBU_RAG_API_KEY=my-secret-key kumbukumbu-rag-server

# Development (no auth)
KUMBUKUMBU_RAG_ALLOW_INSECURE=true kumbukumbu-rag-server
```

#### Endpoints

Canonical API contract — everything the server implements is listed here. All
other docs (`rust/SERVER_GUIDE.md`, `docs/DEPLOYMENT-GUIDE.md`) reference this
table rather than re-specifying routes.

**Public (no auth):**

| Method | Path | Description | Response body |
|---|---|---|---|
| `GET` | `/health` | Health check | `{ "status": "healthy", "version", "uptime_seconds", "timestamp" }` |
| `GET` | `/health/live` | Liveness probe (Kubernetes) | `{ "live": true }` |
| `GET` | `/health/ready` | Readiness probe (Kubernetes) | `{ "ready": true, "checks": { "store": true, "metrics": true } }` |
| `GET` | `/metrics` | Prometheus text-format metrics | `text/plain` exposition format |
| `GET` | `/info` | System information | `{ "name", "version", "os", "arch" }` |

**Protected (require API key + tenant scope headers):**

| Method | Path | Description |
|---|---|---|
| `POST` | `/ingest` | Ingest and chunk documents |
| `POST` | `/ingest/batch` | Alias of `/ingest` (same payload) |
| `POST` | `/search` | Semantic search (tenant-scoped) |
| `POST` | `/search/{collection}` | Semantic search within a collection |
| `GET` | `/documents` | List documents (supports `limit`, `offset`) |
| `POST` | `/documents` | Upsert a document |
| `GET` | `/documents/{id}` | Get document by ID |
| `DELETE` | `/documents/{id}` | Delete document |
| `GET` | `/collections` | List collections |
| `POST` | `/collections` | Create collection |
| `GET` | `/collections/{name}` | Get collection |
| `DELETE` | `/collections/{name}` | Delete collection |
| `POST` | `/admin/reset` | Reset the in-memory store |

**Request shapes (protected endpoints):**

- `POST /ingest` body: `{ "documents": [{ "id", "text", "metadata?", "domain?", "collection?" }], "chunk_size": 256, "overlap": 50, "domain?", "collection?" }`
- `POST /ingest` response: `{ "success", "message", "documents_processed", "chunks_created" }`
- `POST /search` body: `{ "query", "k": 5, "threshold?": float, "domain?": str }`
- `POST /search` response: `{ "query", "results": [{ "id", "score", "text", "metadata" }], "latency_ms" }`

#### Authentication & Multi-Tenancy

**Trusted-caller model.** A single shared API key authenticates the *caller*;
the tenant/app come from the `x-tenant-id` / `x-app-id` headers, trusted. The
server provides native per-tenant **data isolation** (documents scoped by
tenant/app), while enforcing *who may act as which tenant* is delegated to the
caller's context — a SaaS gateway, or the operator in a single-tenant / self-
hosted deployment (the usual posture of open-source vector databases).

The server is **fail-closed** by default: if `KUMBUKUMBU_RAG_API_KEY` is unset
and `KUMBUKUMBU_RAG_ALLOW_INSECURE` is not enabled, every protected endpoint
returns `503 Service Unavailable`.

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_API_KEY` | **Yes (production)** | Shared API key authenticating the caller. Missing/wrong key → `401 Unauthorized`. |
| `KUMBUKUMBU_RAG_TRUSTED_GATEWAY` | Prod guardrail | `1` asserts a gateway (or single trusted tenant) fronts the engine. Without it, startup warns; with `KUMBUKUMBU_RAG_REQUIRE_TRUSTED_GATEWAY=1` (or `KUMBUKUMBU_RAG_ENVIRONMENT=production`) it fails closed. |
| `KUMBUKUMBU_RAG_ALLOW_INSECURE` | No | Set `true` to disable auth entirely. Responses carry `X-Tenant-Enforcement: disabled`. **Dev only.** |

Scope headers on every protected request (default `default_tenant` /
`default_app` when absent):

| Header | Purpose |
|---|---|
| `x-tenant-id` | Tenant identifier for data isolation |
| `x-app-id` | Application identifier within the tenant |

**Configuration matrix**

Production (behind a gateway / single trusted tenant):

```bash
KUMBUKUMBU_RAG_API_KEY=<shared-key> KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1 \
  kumbukumbu-rag-server
```

- The caller presents the shared key and sets `x-tenant-id` / `x-app-id`.
- The engine trusts those headers; access control is the gateway's job.

Development only (no auth at all):

```bash
KUMBUKUMBU_RAG_ALLOW_INSECURE=true kumbukumbu-rag-server
```

- Auth and tenant enforcement are fully bypassed. Responses include
  `X-Tenant-Enforcement: disabled` so clients can detect dev-mode servers.

---

## Core Concepts

### Chunking Strategies

Choose the right strategy for your document type:

| Strategy | How it works | Best for | Trade-off |
|---|---|---|---|
| **Fixed** | `min_chunk_size` characters each, with overlap | Predictable sizing, simple documents | Cuts mid-sentence |
| **Sentence** | Whole sentences, up to `max_chunk_size` | Articles, prose, general text | Default |
| **Paragraph** | One chunk per paragraph (blank lines) | Structured docs, reports | Short paragraphs stay alone |
| **Semantic** | Sentences, broken where the vocabulary changes | Topically-varied text | Compares words, not meaning; needs no model |
| **Hierarchical** | One chunk per paragraph; a long one is cut between sentences, with overlap | Long, sectioned documents | Each chunk knows its section |

Sizes are in characters. A chunk is a passage of the text as it was written, and
never exceeds `max_chunk_size`: a sentence or a paragraph over it is cut, between
two words when there is one. All strategies produce `ChunkWithMetadata` containing text, chunk ID, index, total count, sentence span, and arbitrary metadata.

### Retrieval Pipeline

```
Query → Embed → Vector Search ──┐
                                 ├── Reciprocal Rank Fusion → MMR Rerank → Results
Query → Tokenize → BM25 Search ─┘
```

**Vector search** finds semantically similar chunks using configurable distance metrics:

| Metric | Formula | Use case |
|---|---|---|
| Cosine | `dot(a,b) / (‖a‖·‖b‖)` | Normalized vectors (most common) |
| Dot Product | `a · b` | Unnormalized, fast |
| L2 | `√Σ(aᵢ - bᵢ)²` | Geometric/spatial data |
| L2 Squared | `Σ(aᵢ - bᵢ)²` | Faster L2 variant |

**BM25** provides probabilistic keyword-based retrieval with tunable `k1` (saturation, default 1.5) and `b` (length normalization, default 0.75).

**Hybrid search** combines both via Reciprocal Rank Fusion with configurable vector/keyword weights and RRF constant (default k=60).

**MMR reranking** balances relevance with diversity: `MMR = λ·relevance - (1-λ)·max_similarity_to_selected`. Set `lambda` between 0.6-0.7 for most use cases.

### Embedding Providers

| Provider | Model | Dimensions | Notes |
|---|---|---|---|
| **Local** (default) | paraphrase-multilingual-MiniLM-L12-v2 in the image | 384 | ONNX Runtime, no key, no network |
| **OpenAI** | `text-embedding-3-small` | 1536 | `OPENAI_API_KEY` |
| **Google** | `gemini-embedding-001` | 3072 | Gemini's own protocol, `GEMINI_API_KEY` |
| **Mistral** | `mistral-embed` | 1024 | `MISTRAL_API_KEY` |
| **Voyage** | `voyage-3` | 1024 | `VOYAGE_API_KEY` |
| **Self-hosted** | Ollama, LM Studio, vLLM, TEI, any compatible server | yours | Set the model and its size |

On an Intel Mac the local provider works in the Docker image only: no ONNX
Runtime recent enough is published for these machines. The remote ones work.

The server picks one with `KUMBUKUMBU_RAG_EMBEDDING_PROVIDER` (see
docs/DEPLOYMENT-GUIDE.md). There is no fallback between them: a collection is
searched only with the model that built it.

### Multi-Level Cache

```
Request → L1 (LRU, in-process, ~μs) → L2 (Redis, distributed, ~ms) → Compute
```

- **L1**: Bounded LRU with TTL. Thread-safe. Best for hot-path dedup.
- **L2**: Redis-backed with pattern-based invalidation. Shared across processes.
- **Multi-Level**: Automatic L1→L2→compute fallback with `get_or_compute()`.
- **Metrics**: Hit rate, get/set latency, L1 size — all exposed via `CacheMetricsSnapshot`.
- **Warming**: `warm()` pre-populates cache; `preload()` computes values via loader function.

Cache keys are deterministic BLAKE3 hashes of `(namespace, serialized_input)`.

---

## Vector Store Backends

### In-Memory (Default)

Fast, in-process. Best for development and testing.

```python
config = RAGServiceConfig(
    vectorstore=VectorStoreConfig(
        backend=VectorStoreBackend.IN_MEMORY,
        dimension=1536,
        metric="cosine",
    )
)
```

### Qdrant

Open-source vector database with gRPC/REST API.

```bash
pip install "kumbukumbu-rag[qdrant]"
```

```python
config = RAGServiceConfig(
    vectorstore=VectorStoreConfig(
        backend=VectorStoreBackend.QDRANT,
        qdrant_url="http://localhost:6333",
        qdrant_api_key="optional-api-key",
        qdrant_collection="my-collection",  # auto-created
        dimension=1536,
        metric="cosine",
    )
)
```

### Pinecone

Cloud-native vector database.

```bash
pip install "kumbukumbu-rag[pinecone]"
```

```python
config = RAGServiceConfig(
    vectorstore=VectorStoreConfig(
        backend=VectorStoreBackend.PINECONE,
        pinecone_api_key="your-key",          # or PINECONE_API_KEY env var
        index_name="my-index",                # must exist in Pinecone
        dimension=1536,
        metric="cosine",
        namespace="optional-namespace",
    )
)
```

### Weaviate

Open-source vector database with GraphQL API.

```bash
pip install "kumbukumbu-rag[weaviate]"
```

```python
config = RAGServiceConfig(
    vectorstore=VectorStoreConfig(
        backend=VectorStoreBackend.WEAVIATE,
        weaviate_url="http://localhost:8080",
        weaviate_api_key="optional-api-key",
        # weaviate_grpc_url="http://localhost:50051",  # when it is elsewhere
        class_name="KumbukumbuDocs",          # auto-created, with its own schema
        dimension=1536,
        metric="cosine",
    )
)
```

### What holds on all of them

- A document ingested again replaces its previous version; until the new one is
  whole, or if it fails, the previous one stays. `await rag.delete("doc1")`
  removes a document.
- Two ingests of one document wait for each other within a process. From two
  processes at once, the last to finish may remove both: give each document one writer.
- A tenant and application only see, replace and delete their own documents.
- `filters` (text, numbers, booleans) are applied by the store, before the best
  `k` are taken.
- A higher score is a closer match. With `euclidean` it is the distance, negated.

These are tested against a real Qdrant, Weaviate and Pinecone Local.

---

## Project Structure

```
kumbukumbu-rag/
├── rust/                              # Rust workspace
│   ├── core/                          # Core RAG library (kumbukumbu-rag-core)
│   │   ├── src/
│   │   │   ├── chunking/             # 5 chunking strategies
│   │   │   ├── retrieval/            # Vector search, BM25, hybrid, MMR, reranker
│   │   │   ├── embeddings/           # kumbukumbu-embeddings, re-exported
│   │   │   ├── cache/               # L1 LRU + L2 Redis multi-level cache
│   │   │   ├── models.rs            # Core data structures
│   │   │   └── error.rs             # Error types
│   │   ├── benches/                  # Criterion benchmarks
│   │   └── tests/                    # Integration tests
│   ├── python/                       # PyO3 bindings
│   ├── cli/                          # CLI binary
│   └── server/                       # REST API server (Axum)
├── python/                           # Python high-level API
│   └── src/kumbukumbu_rag/
│       ├── rag_service.py            # Main RAGService class
│       ├── streaming.py              # Streaming support
│       ├── query_context_compressor.py  # Shortens what was retrieved
│       ├── graph_retriever.py        # Knowledge graph retrieval
│       └── rag/                      # Advanced modules
├── tests/                            # Repository checks
├── docs/                             # Guides and references
├── pyproject.toml                    # Python package config
├── Makefile                          # Build automation
└── Dockerfile                        # Production image
```

---

## Rust API

`cargo doc --manifest-path rust/Cargo.toml -p kumbukumbu-rag-core --no-deps --open`
builds the reference; [`rust/core/README.md`](rust/core/README.md) has an example.

---

## Python API Surface

<details>
<summary>Expand full public API</summary>

```python
# High-level API
from kumbukumbu_rag import (
    RAGService, RAGServiceConfig,
    ChunkingSettings, EmbeddingConfig, VectorStoreConfig, QueryConfig,
    DocumentInput, QueryResult, VectorStoreAdapter,
    DocumentProcessor, QueryEngine,
    VectorStoreBackend,
    RAGServiceError,
)

# Rust bindings (auto-detected, fallback to pure Python)
from kumbukumbu_rag import (
    Chunk, Chunker, SearchResult, VectorStore,
    EmbeddingProvider, Cache, CacheMetrics, KumbukumbuError,
)
```

### Configuration Reference

```python
class ChunkingSettings(BaseModel):
    strategy: str = "sentence"          # fixed | sentence | paragraph | semantic | hierarchical
    min_chunk_size: int = 200
    max_chunk_size: int = 800
    overlap: int = 50
    similarity_threshold: float = 0.7   # semantic only

class VectorStoreConfig(BaseModel):
    backend: VectorStoreBackend         # IN_MEMORY | QDRANT | PINECONE | WEAVIATE
    dimension: Optional[int] = None     # the embedding provider's
    metric: str = "cosine"              # cosine | euclidean | dot_product
    # Backend-specific fields...

class EmbeddingConfig(BaseModel):
    base_url: str = "https://api.openai.com"
    model: str = "text-embedding-3-small"
    api_key: Optional[str] = None       # required when no custom embedding_backend is passed
    dims: int = 1536

class QueryConfig(BaseModel):
    default_k: int = 5
    score_threshold: Optional[float] = None
    enable_rerank: bool = False
```

</details>

---

## Development

### Prerequisites

- Python 3.12, 3.13 or 3.14
- Rust, through rustup: `rust/rust-toolchain.toml` names the version it installs

### Build

```bash
# Rust core
cargo build --manifest-path rust/Cargo.toml --release

# Python package, with its bindings
pip install -e ".[dev]"

# Docker, one image per Python (3.12 by default)
docker build --build-arg PYTHON_VERSION=3.14 -t kumbukumbu-rag:py3.14 .
```

### Test

```bash
# Rust
cargo test --manifest-path rust/Cargo.toml --all

# Python
pytest python/tests

# What CI checks besides
cargo clippy --manifest-path rust/Cargo.toml --all --all-targets --all-features -- -D warnings
black --check python/src/kumbukumbu_rag python/tests
isort --check-only python/src/kumbukumbu_rag python/tests
ruff check python/src/kumbukumbu_rag python/tests
mypy python/src/kumbukumbu_rag --ignore-missing-imports
```

### Benchmarks

```bash
cargo bench --manifest-path rust/core/Cargo.toml
```

Criterion benchmarks cover chunking throughput, embedding latency, vector search performance, and cache hit/miss patterns.

---

## SDK clients

Clients for the REST server:

| Language | Install | |
|---|---|---|
| Python | `pip install kumbukumbu-rag-sdk-py` | [kumbukumbu-rag-sdk-py](https://github.com/kionowo/kumbukumbu-rag-sdk-py) |
| Rust | `cargo add kumbukumbu-rag-sdk-rust` | [kumbukumbu-rag-sdk-rust](https://github.com/kionowo/kumbukumbu-rag-sdk-rust) |
| TypeScript | `npm install @kionowo/kumbukumbu-rag-sdk-ts` | [kumbukumbu-rag-sdk-ts](https://github.com/kionowo/kumbukumbu-rag-sdk-ts) |

---

## Roadmap

- [x] Qdrant backend integration
- [ ] Distributed indexing support
- [ ] Multi-modal embeddings
- [ ] Query optimization and planning
- [ ] GraphQL API
- [ ] Milvus backend support
- [ ] Chroma backend support

## License

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Support

- Issues: https://github.com/kionowo/kumbukumbu-rag/issues
- Security: see [SECURITY.md](SECURITY.md)
