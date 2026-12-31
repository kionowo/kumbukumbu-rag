# Kumbukumbu RAG Deployment Guide

This guide covers deployment options for the Kumbukumbu RAG system using both the CLI tool and REST API server.

## Table of Contents

1. [Local Development](#local-development)
2. [Docker Deployment](#docker-deployment)
3. [Systemd Service](#systemd-service)
4. [Kubernetes Deployment](#kubernetes-deployment)
5. [Production Configuration](#production-configuration)
6. [Monitoring and Observability](#monitoring-and-observability)

---

## Local Development

### CLI Tool

#### Build the CLI
```bash
cd rust/cli
cargo build --release
./target/release/kumbukumbu-rag --version
```

#### Quick Start
```bash
# Display help
./target/release/kumbukumbu-rag --help

# Ingest documents (persistent storage)
./target/release/kumbukumbu-rag --store-path ./data ingest ./documents -r

# Search (reads from persistent store)
./target/release/kumbukumbu-rag --store-path ./data search "machine learning"

# Interactive mode
./target/release/kumbukumbu-rag --store-path ./data interactive
```

> **Note:** Without `--store-path` (or `KUMBUKUMBU_STORE_PATH` env var), data is
> ephemeral and lost when the process exits.

### REST API Server

#### Build the Server
```bash
cd rust/server
cargo build --release
./target/release/kumbukumbu-rag-server
```

#### Server Running

**Production (trusted-caller — behind a gateway / single trusted tenant):**
```bash
KUMBUKUMBU_RAG_API_KEY=<shared-key> KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1 \
  ./target/release/kumbukumbu-rag-server
```

**Development (no auth at all):**
```bash
KUMBUKUMBU_RAG_ALLOW_INSECURE=true ./target/release/kumbukumbu-rag-server
```

---

## Docker Deployment

### Building Docker Images

The `Dockerfile` at the root builds the server, the CLI and the Python package,
with the embedding and reranking models and ONNX Runtime inside:

```bash
docker build -t kumbukumbu-rag:server .
```

The image runs Python 3.12. For another supported version, pass it:
`--build-arg PYTHON_VERSION=3.13` or `3.14`.
It builds on Intel/AMD and on ARM machines, Apple Silicon included.

### Running Containers

#### Server Container
```bash
# Basic run
docker run -d \
  -p 8000:8000 \
  --name kumbukumbu-server \
  -e KUMBUKUMBU_RAG_API_KEY=<shared-key> \
  kumbukumbu-rag:server

# With logging
docker run -d \
  -p 8000:8000 \
  -e KUMBUKUMBU_RAG_API_KEY=<shared-key> \
  -e RUST_LOG=info \
  --name kumbukumbu-server \
  kumbukumbu-rag:server

# Check health
curl http://localhost:8000/health
```

### Docker Compose

```yaml
services:
  kumbukumbu-rag:
    image: kumbukumbu-rag:server
    container_name: kumbukumbu-rag-server
    ports:
      - "8000:8000"
    environment:
      KUMBUKUMBU_RAG_API_KEY: "${KUMBUKUMBU_RAG_API_KEY}"  # shared caller key
      KUMBUKUMBU_RAG_TRUSTED_GATEWAY: "1"
      RUST_LOG: "info"
    volumes:
      - rag-data:/app/data
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      timeout: 5s
      retries: 3
    restart: unless-stopped

  # Optional: Vector Store
  qdrant:
    image: qdrant/qdrant:latest
    container_name: qdrant-store
    ports:
      - "6333:6333"
    volumes:
      - qdrant-data:/qdrant/storage
    environment:
      QDRANT_API_KEY: "your-secure-key"
    restart: unless-stopped

volumes:
  rag-data:
  qdrant-data:
```

#### Run with Compose
```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f kumbukumbu-rag

# Stop services
docker-compose down

# Remove volumes
docker-compose down -v
```

---

## Systemd Service

### Create Service File

Create `/etc/systemd/system/kumbukumbu-rag.service`:

```ini
[Unit]
Description=Kumbukumbu RAG REST API Server
After=network.target
Documentation=https://github.com/kionowo/kumbukumbu-rag

[Service]
Type=simple
User=kumbukumbu
Group=kumbukumbu
WorkingDirectory=/opt/kumbukumbu-rag
ExecStart=/opt/kumbukumbu-rag/bin/kumbukumbu-rag-server
Restart=on-failure
RestartSec=5

# Security
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=/opt/kumbukumbu-rag/data

# Logging
StandardOutput=journal
StandardError=journal
SyslogIdentifier=kumbukumbu-rag

# Environment
Environment="KUMBUKUMBU_RAG_API_KEY=<shared-key>"
Environment="KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1"
Environment="RUST_LOG=info"

[Install]
WantedBy=multi-user.target
```

### Management Commands

```bash
# Enable on boot
sudo systemctl enable kumbukumbu-rag

# Start service
sudo systemctl start kumbukumbu-rag

# Check status
sudo systemctl status kumbukumbu-rag

# View logs
journalctl -u kumbukumbu-rag -f

# Stop service
sudo systemctl stop kumbukumbu-rag

# Restart service
sudo systemctl restart kumbukumbu-rag
```

---

## Kubernetes Deployment

### Deployment Manifest

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: kumbukumbu-rag
  namespace: default
spec:
  replicas: 3
  selector:
    matchLabels:
      app: kumbukumbu-rag
  template:
    metadata:
      labels:
        app: kumbukumbu-rag
    spec:
      containers:
      - name: kumbukumbu-rag
        image: kumbukumbu-rag:server
        imagePullPolicy: IfNotPresent
        ports:
        - containerPort: 8000
          name: http
        env:
        - name: KUMBUKUMBU_RAG_API_KEY
          valueFrom:
            secretKeyRef:
              name: kumbukumbu-rag-secrets
              key: api-key
        - name: KUMBUKUMBU_RAG_TRUSTED_GATEWAY
          value: "1"
        - name: RUST_LOG
          value: "info"
        resources:
          requests:
            memory: "256Mi"
            cpu: "250m"
          limits:
            memory: "512Mi"
            cpu: "500m"
        livenessProbe:
          httpGet:
            path: /health/live
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 10
          timeoutSeconds: 5
          failureThreshold: 3
        readinessProbe:
          httpGet:
            path: /health/ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
          timeoutSeconds: 3
          failureThreshold: 2
        volumeMounts:
        - name: data
          mountPath: /app/data
      volumes:
      - name: data
        emptyDir: {}
---
apiVersion: v1
kind: Service
metadata:
  name: kumbukumbu-rag-service
spec:
  selector:
    app: kumbukumbu-rag
  ports:
  - port: 80
    targetPort: 8000
    protocol: TCP
  type: LoadBalancer
```

### Deploy to Kubernetes

```bash
# Apply manifest
kubectl apply -f deployment.yaml

# Check deployment
kubectl get deployment kumbukumbu-rag
kubectl get pods -l app=kumbukumbu-rag

# View logs
kubectl logs -l app=kumbukumbu-rag -f

# Port forward for local testing
kubectl port-forward svc/kumbukumbu-rag-service 8000:80
```

---

## Production Configuration

### Database & Row-Level Security (Postgres)

Optional, and for your own application: the server keeps its documents in Qdrant
and neither reads nor writes these tables. `migrations/001_rag_schema.sql` is a
schema to keep documents and ingestion records in PostgreSQL as well, with
tenant + app isolation by Row-Level Security. RLS only protects against a
**non-superuser** role, so the application **must not** connect as a superuser
(e.g. `postgres`) — doing so silently disables every isolation policy.

The migration creates two dedicated roles:

| Role | Purpose | Connect as |
|---|---|---|
| `kumbukumbu_app` | Runtime CRUD, gated by the RLS policies (`tenant_id` **and** `app_id` must match the JWT claims). | The application / API server. |
| `kumbukumbu_admin` | Schema migrations and cross-tenant maintenance; has an explicit `USING (true)` bypass policy. | Migrations / ops only. |

Both roles are `NOSUPERUSER`. Grant `LOGIN` + a password per environment
(the migration only creates the roles and privileges):

```bash
psql -d kumbukumbu_rag -c "ALTER ROLE kumbukumbu_app   WITH LOGIN PASSWORD '…';"
psql -d kumbukumbu_rag -c "ALTER ROLE kumbukumbu_admin WITH LOGIN PASSWORD '…';"
```

`FORCE ROW LEVEL SECURITY` is enabled on every table, so the policies apply
even to the table owner. Before each query the application sets
`request.jwt.claims` (containing `tenant_id` and `app_id`); rows are only
visible/writable when both match.

### Required Python-Layer Environment Variables

The Python orchestration layer reads these (in addition to the server-binary
variables documented under *Performance Tuning* below):

| Variable | Required | Description |
|---|---|---|
| `RAG_DATA_PATH` | **Yes** (production) | On-disk RAG data root. Resolved lazily at use-time. If unset, falls back to `/data/rag` (matching `KUMBUKUMBU_DATA_DIR=/data`) with a logged warning — the fallback is for local development only, so set this explicitly in production. |
| `POSTGRES_URI` | **Yes** (when LangGraph checkpointing is used) | PostgreSQL connection string for `CheckpointManager`. There is **no default** — construction raises `ValueError` if neither `POSTGRES_URI` nor an explicit `db_uri` is provided. |

### Performance Tuning

#### Environment Variables

Every variable the server binary reads is listed below, grouped by what it
affects. `WORKER_THREADS` and `REQUEST_TIMEOUT`, seen in older examples, are
**not** read at runtime — tune them at the OS or upstream-proxy layer
instead. `KUMBUKUMBU_STORE_PATH` belongs to the CLI (`--store-path`) and is
not read by the server.

Three entries are marked **escape hatch**. Each one lets the server start in a
state it otherwise refuses to start in, and each refusal names its own variable
in the message it dies with — so an operator reading the crash log already has
the way out. They are collected here so the way out can be found *before* the
crash, and so nobody sets one without reading what it costs.

Every numeric variable here falls back to its default when the value does
not parse, silently — a typo is not refused, it is ignored.

The switches work the other way round. `1`, `true` and `yes` turn one on;
`0`, `false`, `no` and an empty value leave it off; case is ignored and
space around the value is stripped, since a trailing newline is what a
`.env` file produces. Anything else **stops the server**, quoting what was
written — each switch unlocks something the server otherwise declines to
do, so reading a value nobody can read as “off” would be a guess standing
in for your decision.

**Authentication and the trusted-caller model**

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_API_KEY` | **Yes** (production) | Shared API key authenticating the caller. Missing/wrong → `401`. |
| `KUMBUKUMBU_RAG_TRUSTED_GATEWAY` | Prod guardrail | `1` asserts a gateway (or a single trusted tenant) fronts the engine. Unset → startup warns. |
| `KUMBUKUMBU_RAG_REQUIRE_TRUSTED_GATEWAY` | No | `1` turns that warning into a refusal to start. |
| `KUMBUKUMBU_RAG_ENVIRONMENT` | No | `production`, any case, implies the variable above. Nothing else reads it — in particular a platform's own `*_ENVIRONMENT` is not consulted. |
| `KUMBUKUMBU_RAG_ALLOW_INSECURE` | No | `true` bypasses auth entirely. **Dev only.** Responses carry `X-Tenant-Enforcement: disabled`. |

**Where it listens**

| Variable | Required | Description |
|---|---|---|
| `BIND_HOST` | No | Bind address (default `0.0.0.0`). |
| `KUMBUKUMBU_RAG_HOST` | No | Read only when `BIND_HOST` is unset. Same meaning. |
| `PORT` | No | TCP port (default `8000`). A value that is not a port number is **ignored, not refused**, and the default applies — so a typo here surfaces as a service answering on the wrong port. |
| `KUMBUKUMBU_RAG_PORT` | No | Read only when `PORT` is unset. Same meaning. |
| `RUST_LOG` | No | Logging level (`warn`, `info`, `debug`, `trace`). Unset, only errors are logged. `info,ort=warn` in production: `info` alone lets ONNX Runtime write some 500 lines at every start; without `info`, `Qdrant versions agree` is not logged (a drift is, as an error). |

**The vector store**

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_QDRANT_URL` | **Yes** (production) | Qdrant gRPC endpoint. **Unset means the in-memory store**, which keeps nothing across a restart while `/health/ready` still reports `"store": true`. Use port `6334`: this client speaks gRPC, not REST on `6333`. |
| `KUMBUKUMBU_RAG_QDRANT_COLLECTION` | No | Collection name (default `kumbukumbu_rag`). |
| `KUMBUKUMBU_RAG_QDRANT_TIMEOUT_MS` | No | Client timeout, milliseconds (default `30000`). |
| `QDRANT_API_KEY` | When Qdrant requires one | Sent with every request. Empty is treated as unset. |
| `KUMBUKUMBU_RAG_ALLOW_INMEMORY_STORE` | No | **Escape hatch.** A Qdrant URL is set but the backend could not be initialised, so the server refuses to start rather than serve from a store that persists nothing. `1` accepts that store. Nothing is written to disk. |
| `KUMBUKUMBU_RAG_HYDRATE_MAX` | No | Most points read back from the collection at startup (default `1000000`). A collection larger than this hydrates incompletely, which is the refusal below. |
| `KUMBUKUMBU_RAG_ALLOW_PARTIAL_HYDRATION` | No | **Escape hatch.** Restart reconstruction stopped short of the whole collection, so the server refuses to start rather than search a half-restored index. `1` starts anyway, and `/health/ready` answers `503` until restoration completes. |

The text and metadata of the documents stay in Qdrant and are read from there
when a document is opened or listed. The server keeps only identifiers: its
memory follows the number of documents, not their size, and a restart reads no text.
While Qdrant does not answer, `/documents` answers `503`.

Server and Qdrant may both sleep when idle: the server sends Qdrant nothing
between requests, and a request or a start that finds it asleep waits up to 15
seconds for it.

**Embeddings**

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_EMBEDDING_PROVIDER` | No | `local` (default), `openai`, `google`, `mistral`, `voyage`, `ollama`, `lmstudio`, `vllm`, `tei` or `compatible`; an unknown name refuses to start. `bow` (also `bag_of_words`) replaces the model with a deterministic bag-of-words embedder, for tests and plumbing work. Vectors from different providers are not comparable, so a collection built under one is unsearchable under another (see `..._REBASELINE`). |
| `KUMBUKUMBU_RAG_EMBEDDING_API_KEY` | For hosted | Key; when unset, the service's own variable: `OPENAI_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `VOYAGE_API_KEY`. |
| `KUMBUKUMBU_RAG_EMBEDDING_MODEL` | No | Remote model; the service's default when unset, required for the self-hosted ones. |
| `KUMBUKUMBU_RAG_EMBEDDING_BASE_URL` | No | Overrides the service's URL; required for `compatible`. |
| `KUMBUKUMBU_RAG_EMBEDDING_DIMENSION` | No | Remote vector size, required when the provider table does not know the model. |
| `KUMBUKUMBU_RAG_EMBEDDING_PRIVATE_HOSTS` | No | Hosts the key may reach over plain `http://`. |
| `KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH` | No | ONNX embedding model directory (formerly `KUMBUKUMBU_EMBEDDING_MODEL_DIR`, still read). Unset → `./models/embedding` is tried. |
| `KUMBUKUMBU_RAG_EMBEDDING_MAX_SEQ_LENGTH` | No | Max tokens per text (default `256`; formerly `KUMBUKUMBU_EMBEDDING_MAX_SEQ`). |
| `KUMBUKUMBU_RAG_EMBEDDING_BATCH_SIZE` | No | Inference batch size (default `32`; formerly `KUMBUKUMBU_EMBEDDING_BATCH_SIZE`). |
| `KUMBUKUMBU_RAG_EMBEDDING_LOCAL_DIMENSION` | No | Output size of the local model (default `384`). |
| `KUMBUKUMBU_EMBEDDING_MODEL_DIR` | No | Former name of `KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH`, read when that one is unset. |
| `KUMBUKUMBU_EMBEDDING_MAX_SEQ` | No | Former name of `KUMBUKUMBU_RAG_EMBEDDING_MAX_SEQ_LENGTH`, read when that one is unset. |
| `KUMBUKUMBU_EMBEDDING_BATCH_SIZE` | No | Former name of `KUMBUKUMBU_RAG_EMBEDDING_BATCH_SIZE`, read when that one is unset. |

The provider table (default models, sizes, keys) is the one in
`kumbukumbu-embeddings`; see its README, "Choosing a backend".
| `KUMBUKUMBU_RAG_EMBEDDING_REBASELINE` | No | **Escape hatch.** The model recorded against a collection is not the one now running, so the server refuses to start: the two make vectors that sit in different regions of the space, and a search would return wrong neighbours while reporting success. `1` records the running model instead — the stored vectors stay as they are and have to be re-ingested to be worth searching. |
| `ORT_DYLIB_PATH` | No | Path to `libonnxruntime.so` when it is not on the loader path. ONNX Runtime **≥ 1.25** is required (none is published for Intel Macs: use the Docker image there); against an older one the process hangs during session construction instead of reporting a version error. The image takes it from Microsoft's signed NuGet package, pinned by SHA-512 (GitHub's release archives answer 404 since 2026-11-17). |

**Reranking** — off unless asked for

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS` | No | Characters of its passage a search result carries. Defaults to `KUMBUKUMBU_RAG_MAX_CHUNK_SIZE`, so every ingested passage is whole, which is what a language model needs, and a document stored in one piece by `POST /documents` is cut there. `0` never cuts; `100` gives the previews of 0.1.0. Reranking always reads the whole passage. |
| `KUMBUKUMBU_RAG_RERANK_PROVIDER` | No | `local` (ONNX cross-encoder), `remote` (HTTP) or `disabled`. Unset → `remote` when an API URL is set, otherwise `disabled`. |
| `KUMBUKUMBU_RAG_RERANK_MODEL_DIR` | With `local` | Cross-encoder model directory. |
| `KUMBUKUMBU_RAG_RERANK_API_URL` | With `remote` | Reranking endpoint. |
| `KUMBUKUMBU_RAG_RERANK_API_KEY` | No | Sent to that endpoint when set. |
**Ingest limits** — checked before any chunking or embedding, so an oversized
request is refused before the expensive work starts

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_MAX_DOCUMENTS` | No | Documents one ingest request may carry (default `1000`). Over it → `413`. |
| `KUMBUKUMBU_RAG_MAX_DOC_BYTES` | No | Bytes per document (default `1000000`). Over it → `413`. |
| `KUMBUKUMBU_RAG_MAX_AGGREGATE_BYTES` | No | Bytes of text across the whole request (default `10000000`). Over it → `413`. The body itself may reach three times that plus the metadata, to leave room for JSON escapes; the other routes stop at 2 MB. A proxy in front of the server needs a limit at least as high. |
| `KUMBUKUMBU_RAG_MAX_CHUNKS` | No | Chunks one request may produce (default `100000`). |
| `KUMBUKUMBU_RAG_MAX_CHUNKED_BYTES` | No | Bytes those chunks may hold together (default `50000000`). Overlap repeats the text, so a small document with a large overlap can reach it. Over it → `413`. |
| `KUMBUKUMBU_RAG_MAX_METADATA_BYTES` | No | Bytes of metadata across the whole request, as sent (default `2000000`). Over it → `413`. |
| `KUMBUKUMBU_RAG_MAX_COPIED_METADATA_BYTES` | No | Memory the metadata may take once copied to every chunk (default `200000000`). Over it → `413`. |
| `KUMBUKUMBU_RAG_MAX_CHUNK_SIZE` | No | Largest `chunk_size` a request may ask for (default `8192`). |
| `KUMBUKUMBU_RAG_EMBED_BATCH_SIZE` | No | Chunks embedded per batch (default `256`; values below `1` are raised to `1`). |
| `KUMBUKUMBU_RAG_MAX_CONCURRENT_WRITES` | No | Concurrent backend writes — upsert, delete, manifest (default `32`; raised to `1` if lower). Searches take no permit, so reads are never blocked by this. |

**The readiness probe** — what `/health/ready` does before answering

| Variable | Required | Description |
|---|---|---|
| `KUMBUKUMBU_RAG_READINESS_TTL_MS` | No | How long one backend probe result is reused (default `3000`). |
| `KUMBUKUMBU_RAG_READINESS_TIMEOUT_MS` | No | Timeout on that probe (default `2000`). A backend slower than this counts as not ready. |


**Production (trusted-caller — behind a gateway / single trusted tenant):**

```bash
export KUMBUKUMBU_RAG_API_KEY=<shared-key>
export KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1
export KUMBUKUMBU_RAG_QDRANT_URL=http://qdrant:6334   # omit this and nothing persists
export RUST_LOG=info
export BIND_HOST=0.0.0.0
export PORT=8000
```

**Development only (no auth at all — non-production):**

```bash
export KUMBUKUMBU_RAG_ALLOW_INSECURE=true
```

With no key and no insecure flag the server returns `503 Service Unavailable`
on every protected endpoint — this is the intended fail-closed default.


#### System Limits
```bash
# Set ulimit for file descriptors
ulimit -n 65536

# Set TCP backlog
sysctl -w net.core.somaxconn=65535
sysctl -w net.ipv4.tcp_max_syn_backlog=65535

# Persistent settings in /etc/security/limits.conf
kumbukumbu soft nofile 65536
kumbukumbu hard nofile 65536
```

### Reverse Proxy Setup (Nginx)

```nginx
upstream kumbukumbu_backend {
  server localhost:8000;
  server localhost:3001;
  server localhost:3002;
  keepalive 32;
}

server {
  listen 80;
  server_name rag.example.com;

  client_max_body_size 100M;

  location / {
    proxy_pass http://kumbukumbu_backend;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    
    # Timeouts
    proxy_connect_timeout 60s;
    proxy_send_timeout 60s;
    proxy_read_timeout 60s;
  }

  location /health {
    access_log off;
    proxy_pass http://kumbukumbu_backend;
  }
}
```

---

## Monitoring and Observability

### Health & Metrics Endpoints

The canonical route map and response shapes are defined in the project
[README — REST API Server / Endpoints section](../README.md#rest-api-server).
Health, liveness, readiness, metrics, and info are all documented there. The
snippets below are only quick-reference invocations:

```bash
# Basic health       -> { "status": "healthy", ... }
curl http://localhost:8000/health

# Liveness (K8s)     -> { "live": true }
curl http://localhost:8000/health/live

# Readiness (K8s)    -> { "ready": true, "checks": { ... } }
curl http://localhost:8000/health/ready

# Prometheus metrics (text/plain exposition format)
curl http://localhost:8000/metrics
```

### Log Aggregation (ELK Stack)

```yaml
# filebeat.yml
filebeat.inputs:
- type: log
  enabled: true
  paths:
    - /var/log/kumbukumbu-rag/*.log

output.elasticsearch:
  hosts: ["elasticsearch:9200"]

processors:
  - add_kubernetes_metadata:
      host: ${NODE_NAME}
```

### Prometheus Scraping

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'kumbukumbu-rag'
    metrics_path: '/metrics'
    static_configs:
      - targets: ['localhost:8000']
```

### Alerting Rules

```yaml
# alerts.yml
groups:
  - name: kumbukumbu-rag
    rules:
      - alert: HighErrorRate
        expr: rate(errors_total[5m]) > 0.05
        for: 5m
        annotations:
          summary: "High error rate detected"

      - alert: HighResponseTime
        expr: histogram_quantile(0.95, requests_duration_ms) > 5000
        for: 5m
        annotations:
          summary: "Response time is high"

      - alert: LowAvailability
        expr: up{job="kumbukumbu-rag"} == 0
        for: 1m
        annotations:
          summary: "Kumbukumbu RAG is down"
```

---

## Backup and Recovery

### Data Backup

```bash
# Backup in-memory store (periodic snapshots)
docker exec kumbukumbu-rag-server \
  tar czf /app/data/backup-$(date +%s).tar.gz /app/data

# Backup Qdrant data
docker exec qdrant-store \
  tar czf /qdrant/storage/backup-$(date +%s).tar.gz /qdrant/storage

# Copy to external storage
docker cp kumbukumbu-server:/app/data/backup.tar.gz ./backups/
```

### Recovery Procedure

```bash
# Stop services
docker-compose down

# Restore data
docker cp ./backups/backup.tar.gz kumbukumbu-server:/app/data/
docker exec kumbukumbu-server tar xzf /app/data/backup.tar.gz

# Restart
docker-compose up -d
```

---

## Scaling

### Horizontal Scaling (Docker Swarm)

```bash
# Initialize swarm
docker swarm init

# Deploy service
docker service create \
  --name kumbukumbu-rag \
  -p 8000:8000 \
  --replicas 5 \
  -e RUST_LOG=info \
  kumbukumbu-rag:server

# Scale up
docker service scale kumbukumbu-rag=10

# Check status
docker service ps kumbukumbu-rag
```

### Load Balancing

Use HAProxy or Nginx for distribution:

```bash
# With HAProxy
global
  maxconn 4096

frontend kumbukumbu_front
  bind *:8000
  default_backend kumbukumbu_backend

backend kumbukumbu_backend
  balance roundrobin
  server server1 localhost:3001
  server server2 localhost:3002
  server server3 localhost:3003
```

---

## Troubleshooting

### Common Issues

#### Service won't start
```bash
# Check logs
journalctl -u kumbukumbu-rag -n 50

# Verify port availability
netstat -tlnp | grep 8000

# Check permissions
ls -la /opt/kumbukumbu-rag/
```

#### High memory usage
```bash
# Monitor memory
docker stats kumbukumbu-server

# Limit container memory at the runtime level
docker run -m 512m ...
```

#### Connection refused
```bash
# Check if server is running
curl http://localhost:8000/health

# Check firewall
sudo ufw allow 8000

# Check network
netstat -tlnp | grep 8000
```

---

## References

- [README — REST API Server](../README.md#rest-api-server) - Canonical endpoint table & auth matrix
- [CLI Guide](../rust/CLI_GUIDE.md) - Command-line interface
- [Server Guide](../rust/SERVER_GUIDE.md) - REST API server details
- [Docker Documentation](https://docs.docker.com/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [Nginx Documentation](https://nginx.org/en/docs/)

