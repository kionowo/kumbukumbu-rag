# Kumbukumbu RAG REST API Server Guide

## Overview

The Kumbukumbu RAG REST API Server provides HTTP endpoints for document management, ingestion, and vector search operations. Built with Axum framework for high-performance, type-safe async operations.

## Building the Server

### From Source
```bash
cd rust/server
cargo build --release
```

### Docker Build
From the root of the repository:
```bash
docker build -t kumbukumbu-rag:latest .
```

## Starting the Server

### Local Development
```bash
cargo run --release
```

### Standalone Binary
```bash
./target/release/kumbukumbu-rag-server
```

### With Environment Variables
```bash
KUMBUKUMBU_RAG_API_KEY=my-secret-key RUST_LOG=info PORT=3001 ./target/release/kumbukumbu-rag-server
```

### Development Mode (No Auth)
```bash
KUMBUKUMBU_RAG_ALLOW_INSECURE=true ./target/release/kumbukumbu-rag-server
```

## Authentication & Multi-Tenancy

**Trusted-caller model.** The server authenticates the *caller* with a single
shared API key; the tenant/app come from the `X-Tenant-Id` / `X-App-Id`
headers, **trusted**. The engine provides native per-tenant **data isolation**
(documents are scoped by tenant/app), but enforcing *who may act as which
tenant* is delegated to the caller's context — a SaaS gateway in front of it,
or the operator in a single-tenant / self-hosted deployment. This is the
usual posture of open-source vector databases.

The server is **fail-closed**: with no `KUMBUKUMBU_RAG_API_KEY` and no
`KUMBUKUMBU_RAG_ALLOW_INSECURE`, every protected endpoint (ingest, search,
documents, collections) returns `503 Service Unavailable`. Health, metrics, and
info endpoints are always public.

### Configuration

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_API_KEY` | **Yes** (production) | Shared API key that authenticates the caller. Presented via `X-API-Key` or `Authorization: Bearer`. |
| `KUMBUKUMBU_RAG_TRUSTED_GATEWAY` | Prod guardrail | Set `1` to assert a gateway (or a single trusted tenant) fronts the engine. Without it, `enforce_trusted_gateway_boundary` warns; with `KUMBUKUMBU_RAG_REQUIRE_TRUSTED_GATEWAY=1` (or `KUMBUKUMBU_RAG_ENVIRONMENT=production`) it **fails closed** at startup. |
| `KUMBUKUMBU_RAG_ALLOW_INSECURE` | No | Set `true` to bypass auth entirely. **Development only.** Responses carry `X-Tenant-Enforcement: disabled`. |

### Configuration Matrices

**Production (behind a gateway / single trusted tenant)**

```bash
KUMBUKUMBU_RAG_API_KEY=<shared-key> KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1 \
  kumbukumbu-rag-server
```

- The caller (gateway) presents the shared key + sets `X-Tenant-Id` / `X-App-Id`.
- The engine trusts those headers for scoping; access control is the gateway's job.

**Development only (no auth at all)**

```bash
KUMBUKUMBU_RAG_ALLOW_INSECURE=true kumbukumbu-rag-server
```

- Auth is fully bypassed; every protected response carries
  `X-Tenant-Enforcement: disabled` so clients can detect dev-mode servers.

### Behavior summary

- **Valid shared key** → call succeeds; tenant/app taken from the headers.
- **Missing / wrong key** → **401 Unauthorized**.
- **`KUMBUKUMBU_RAG_ALLOW_INSECURE=true`** → auth bypassed; warning header injected.
- **Nothing configured** → **503 Service Unavailable** on every protected endpoint.
- **Startup, production without a trusted-gateway assertion** → refuses to start.

### Authenticating Requests

Pass the API key via `x-api-key` header or `Authorization: Bearer <key>`:

```bash
# Trusted-caller (production)
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -H "x-api-key: tenant-a-key" \
  -H "x-tenant-id: tenant-a" \
  -H "x-app-id: app-a" \
  -d '{"documents": [{"id": "doc-1", "text": "..."}], "chunk_size": 256}'

# Bearer token (equivalent)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer tenant-a-key" \
  -H "x-tenant-id: tenant-a" \
  -H "x-app-id: app-a" \
  -d '{"query": "quantum computing", "k": 5}'
```

### Tenant Scope Headers

All protected requests carry tenant identity:

| Header | Default | Description |
|---|---|---|
| `x-tenant-id` | `default_tenant` | Tenant identifier for data isolation. |
| `x-app-id` | `default_app` | Application identifier within a tenant. |

Documents, collections, and search results are scoped per tenant/app pair. Data from one tenant is never visible to another.

## Server Configuration

### Default Settings
- **Host**: `0.0.0.0` (override with `BIND_HOST`)
- **Port**: `8000` (override with `PORT`)

### Environment Variables

The server only reads the variables listed below. Any other knob found in
older docs or examples is **not** consumed at runtime — in particular,
`WORKER_THREADS` and `REQUEST_TIMEOUT` are **not** read by the binary; use the
Tokio runtime defaults and upstream proxy timeouts instead.

```bash
# --- Authentication (see "Authentication & Multi-Tenancy" above) ---
export KUMBUKUMBU_RAG_API_KEY=my-secret-key           # shared key authenticating the caller
export KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1               # assert a gateway (or single tenant) fronts the engine
# export KUMBUKUMBU_RAG_ALLOW_INSECURE=true           # development only — disables auth entirely

# --- Networking ---
export BIND_HOST=0.0.0.0
export PORT=8000

# --- Logging ---
export RUST_LOG=info

# --- Embedding Configuration ---
# Provider: local (default), openai, google, mistral, voyage, ollama, lmstudio,
# vllm, tei, compatible. Hosted ones read their own key (OPENAI_API_KEY,
# GEMINI_API_KEY, MISTRAL_API_KEY, VOYAGE_API_KEY) or ..._EMBEDDING_API_KEY.
# Full list: docs/DEPLOYMENT-GUIDE.md.
export KUMBUKUMBU_RAG_EMBEDDING_PROVIDER=local

# Local: ONNX model directory (contains model.onnx + tokenizer.json)
# Default: auto-detected from ./models/embedding/
export KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH=/path/to/models/embedding

# Local: max tokens per text (default: 256; 128 for the multilingual MiniLM)
export KUMBUKUMBU_RAG_EMBEDDING_MAX_SEQ_LENGTH=256

# Local: batch size for inference (default: 32)
export KUMBUKUMBU_RAG_EMBEDDING_BATCH_SIZE=32

# Path to ONNX Runtime shared library (if not in LD_LIBRARY_PATH)
export ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so
```

### Embedding Provider

Local by default: an ONNX sentence-embedding model run with ONNX Runtime. The
Docker image carries `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions).
Outside the image, put a model in a directory and point
`KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH` at it. It needs two files:

- `model.onnx` (with `model.onnx.data` when the export has one)
- `tokenizer.json`

and ONNX Runtime 1.25 or newer, which `ORT_DYLIB_PATH` points at.

**On an Intel Mac**, no ONNX Runtime that recent is published: neither Microsoft
nor Homebrew builds one. There, run the Docker image, which carries its own, or
choose a remote provider. Apple Silicon, Linux and Windows are not concerned.

Without a usable model the server refuses to start. To accept keyword-like
retrieval instead, ask for it by name: `KUMBUKUMBU_RAG_EMBEDDING_PROVIDER=bow`.

## API Contract

The canonical list of routes and payloads lives in the project
[README — REST API Server / Endpoints section](../README.md#rest-api-server).
This guide mirrors it for convenience; if anything diverges, README is the
source of truth.

## Health & Monitoring

### Health Check Endpoint
```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "version": "0.1.1",
  "uptime_seconds": 3600,
  "timestamp": 1704067200,
  "qdrant": {"server": "1.21.0", "client": "1.21.0", "compatible": true}
}
```

`qdrant` is absent without Qdrant (in-memory store). The server reads Qdrant's
version once, at start: `compatible` is Qdrant's own rule (same major, minors
at most one apart), and `status` is `"degraded"` when it does not hold. The log
says `Qdrant versions agree`, or an ERROR `QDRANT VERSION DRIFT`.

A Qdrant deployed as `qdrant/qdrant:latest` moves whenever it is redeployed.
`scripts/qdrant-client-is-current.sh` says whether the client of this server is
still compatible with the latest Qdrant release. To raise the client: `qdrant-client` in `rust/Cargo.toml`,
`QDRANT_CLIENT_VERSION` in `core/src/retrieval/vectorstore.rs` (a test holds
the two together), then `cargo update -p qdrant-client`.

### Liveness Probe
```bash
GET /health/live
```

**Response:**
```json
{
  "live": true
}
```

### Readiness Probe
```bash
GET /health/ready
```

**Response (when ready):**
```json
{
  "ready": true,
  "checks": {
    "store": true,
    "metrics": true
  }
}
```

### Metrics Endpoint
```bash
GET /metrics
```

**Response:** Prometheus text-exposition format (`text/plain`):

```text
# Kumbukumbu RAG Metrics
kumbukumbu_documents_ingested{} 45
kumbukumbu_chunks_total{} 180
kumbukumbu_search_count{} 1478
kumbukumbu_search_latency_ms{} 12.34
```

### System Info
```bash
GET /info
```

**Response:**
```json
{
  "name": "kumbukumbu-rag-server",
  "version": "0.1.1",
  "os": "linux",
  "arch": "x86_64"
}
```

## API Endpoints

### 1. Document Management

#### List Documents
```bash
GET /documents?limit=50&offset=0
```

**Query Parameters:**
- `limit` (optional): Items per page (default: 50)
- `offset` (optional): Starting position (default: 0)

**Response:**
```json
{
  "documents": [
    {
      "id": "doc-1",
      "text": "Document content...",
      "metadata": {"source": "web"},
      "tenant_id": "tenant-a",
      "app_id": "app-a",
      "domain": null,
      "collection": null
    }
  ],
  "total": 12450,
  "limit": 50,
  "offset": 0
}
```

#### Get Document
```bash
GET /documents/{id}
```

**Response:** Same `Document` shape as returned by `GET /documents`.

#### Upsert Document
```bash
POST /documents
Content-Type: application/json

{
  "id": "doc-1",
  "text": "Document content...",
  "metadata": {"source": "web"},
  "domain": null,
  "collection": null
}
```

#### Delete Document
```bash
DELETE /documents/{id}
```

---

### 2. Ingestion

#### Single Document
```bash
POST /ingest
Content-Type: application/json

{
  "documents": [
    {
      "id": "doc-1",
      "text": "Document content here...",
      "metadata": {
        "source": "api",
        "category": "research"
      },
      "domain": null,
      "collection": null
    }
  ],
  "chunk_size": 256,
  "overlap": 50,
  "domain": null,
  "collection": null
}
```

**Response (HTTP 201):**
```json
{
  "success": true,
  "message": "Documents ingested successfully",
  "documents_processed": 1,
  "chunks_created": 4
}
```

#### Batch Ingestion

`POST /ingest/batch` accepts the **same payload** as `POST /ingest` (a single
`IngestRequest` with a list of documents) and returns the same response shape.
It does not accept an array of requests.

---

### 3. Search

#### Vector Search
```bash
POST /search
Content-Type: application/json

{
  "query": "quantum computing",
  "k": 5,
  "threshold": 0.7,
  "domain": null
}
```

**Response:**
```json
{
  "query": "quantum computing",
  "results": [
    {
      "id": "doc-1",
      "score": 0.9512,
      "text": "Quantum computing applications...",
      "metadata": {"source": "research"}
    },
    {
      "id": "doc-2",
      "score": 0.8734,
      "text": "Quantum algorithms...",
      "metadata": {"source": "tutorial"}
    }
  ],
  "latency_ms": 12.34
}
```

`text` is the whole passage found, at most the `chunk_size` of its ingestion. A
document stored in one piece by `POST /documents` is one passage: its text is cut
at 8192 characters. `KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS` changes that limit.

A search that fails answers with an `error` that says why.

#### Search in Collection
```bash
POST /search/{collection}
Content-Type: application/json

{
  "query": "machine learning",
  "k": 10
}
```

Response shape is identical to `POST /search`, but results are additionally
filtered by `collection` on the server side.

---

### 4. Collections

#### List Collections
```bash
GET /collections
```

**Response:**
```json
{
  "collections": [
    {
      "name": "research",
      "document_count": 1500,
      "created_at": "2025-11-01T00:00:00Z",
      "tenant_id": "tenant-a",
      "app_id": "app-a"
    }
  ]
}
```

#### Create Collection
```bash
POST /collections
Content-Type: application/json

{
  "name": "new_collection"
}
```

#### Get Collection
```bash
GET /collections/{name}
```

Returns the same `Collection` shape as the `collections` array above.

#### Delete Collection
```bash
DELETE /collections/{name}
```

---

### 5. Admin

#### Reset Store
```bash
POST /admin/reset
```

Clears in-memory documents, chunks, collections, and vectors for the
authenticated tenant/app scope.

---

## Usage Examples

### Python Client
```python
import requests
import json

BASE_URL = "http://localhost:8000"

# Check health
response = requests.get(f"{BASE_URL}/health")
print(response.json())

# Ingest documents
documents = {
    "documents": [
        {
            "id": "doc-1",
            "text": "Machine learning is a subset of AI...",
            "metadata": {"category": "ml"}
        }
    ],
    "chunk_size": 256,
    "overlap": 50
}
response = requests.post(f"{BASE_URL}/ingest", json=documents)
print(response.json())

# Search
query = {
    "query": "machine learning",
    "k": 5
}
response = requests.post(f"{BASE_URL}/search", json=query)
results = response.json()
for result in results["results"]:
    print(f"{result['id']}: {result['score']:.4f}")
```

### JavaScript Client
```javascript
const BASE_URL = "http://localhost:8000";

// Check health
async function checkHealth() {
  const response = await fetch(`${BASE_URL}/health`);
  return await response.json();
}

// Search
async function search(query, k = 5) {
  const response = await fetch(`${BASE_URL}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, k })
  });
  return await response.json();
}

// Ingest
async function ingest(documents) {
  const response = await fetch(`${BASE_URL}/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      documents,
      chunk_size: 256,
      overlap: 50
    })
  });
  return await response.json();
}
```

### cURL Examples
```bash
# Health check (no auth required)
curl http://localhost:8000/health

# Search (auth required). The shared KUMBUKUMBU_RAG_API_KEY authenticates the
# caller; x-tenant-id / x-app-id set the (trusted) scope for data isolation.
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -H "x-api-key: tenant-a-key" \
  -H "x-tenant-id: tenant-a" \
  -H "x-app-id: app-a" \
  -d '{
    "query": "quantum computing",
    "k": 5
  }'

# Ingest (auth required)
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -H "x-api-key: tenant-a-key" \
  -H "x-tenant-id: tenant-a" \
  -H "x-app-id: app-a" \
  -d '{
    "documents": [
      {
        "id": "doc-1",
        "text": "Document content..."
      }
    ],
    "chunk_size": 256
  }'

# Get metrics (no auth required)
curl http://localhost:8000/metrics
```

---

## Deployment

### Docker Deployment

#### Build Image
```bash
docker build -f Dockerfile.server -t kumbukumbu-rag:latest .
```

#### Run Container
```bash
docker run -p 3000:3000 \
  -e KUMBUKUMBU_RAG_API_KEY=my-secret-key \
  -e RUST_LOG=info \
  kumbukumbu-rag:latest
```

#### Docker Compose
```yaml
version: '3.8'

services:
  kumbukumbu-rag:
    image: kumbukumbu-rag:latest
    ports:
      - "3000:3000"
    environment:
      KUMBUKUMBU_RAG_API_KEY: "${KUMBUKUMBU_RAG_API_KEY}"  # shared caller key
      KUMBUKUMBU_RAG_TRUSTED_GATEWAY: "1"
      RUST_LOG: info
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      timeout: 5s
      retries: 3
```

Run with:
```bash
docker-compose up -d
```

---

### Systemd Service

Create `/etc/systemd/system/kumbukumbu-rag.service`:
```ini
[Unit]
Description=Kumbukumbu RAG REST API Server
After=network.target

[Service]
Type=simple
User=kumbukumbu
WorkingDirectory=/opt/kumbukumbu-rag
ExecStart=/opt/kumbukumbu-rag/kumbukumbu-rag-server
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal
Environment="KUMBUKUMBU_RAG_API_KEY=<shared-key>"
Environment="KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1"
Environment="RUST_LOG=info"

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable kumbukumbu-rag
sudo systemctl start kumbukumbu-rag
sudo systemctl status kumbukumbu-rag
```

---

## Performance Tuning

The binary currently relies on Tokio's default multi-threaded runtime and does
**not** read `WORKER_THREADS` or `REQUEST_TIMEOUT` — tune these at the OS or
upstream-proxy layer instead.

### Connection Limits
```bash
ulimit -n 65536
```

### Memory Optimization
```bash
# Rust default allocator is generally optimal,
# but you can use jemalloc for large workloads:
export LD_PRELOAD=/usr/lib/libjemalloc.so
```

---

## Monitoring

### Prometheus Metrics
Access metrics in Prometheus format:
```bash
curl http://localhost:8000/metrics
```

### Kubernetes Probes

**Liveness:**
```yaml
livenessProbe:
  httpGet:
    path: /health/live
    port: 3000
  initialDelaySeconds: 10
  periodSeconds: 10
```

**Readiness:**
```yaml
readinessProbe:
  httpGet:
    path: /health/ready
    port: 3000
  initialDelaySeconds: 5
  periodSeconds: 5
```

---

## Troubleshooting

### Port Already in Use
```bash
# Find process using port 3000
lsof -i :3000

# Kill process
kill -9 <PID>

# Or use different port
PORT=3001 cargo run --release
```

### High Memory Usage
```bash
# Reduce chunk size in ingest requests (smaller chunks = smaller per-request
# working set for embedding + vector upsert)
{
  "chunk_size": 128,
  "overlap": 25
}
```

### Slow Responses
```bash
# Check metrics
curl http://localhost:8000/metrics

# Reduce k value in search
{
  "query": "...",
  "k": 3  # Instead of 10
}

# Add threshold filter
{
  "query": "...",
  "k": 10,
  "threshold": 0.8
}
```

---

## See Also

- [CLI Guide](CLI_GUIDE.md) - Command-line interface documentation
- [README — REST API Server](../README.md#rest-api-server) - Canonical endpoint table & auth matrix
- [Deployment Guide](../docs/DEPLOYMENT-GUIDE.md) - Docker, systemd, Kubernetes
- [Contributing](../CONTRIBUTING.md) - Development workflow

