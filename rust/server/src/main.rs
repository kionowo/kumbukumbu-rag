use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Extension, FromRequest, Json, Path, Query, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Router,
};
use kumbukumbu_rag_core::SpaceVerdict;
use kumbukumbu_rag_core::{Backend as EmbeddingBackend, RetryConfig, Selection};
use kumbukumbu_rag_core::{EmbeddingProvider, Purpose, KIND_CHUNK, KIND_COLMETA, KIND_DOCMETA};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{RwLock, Semaphore};

/// The current time as RFC 3339, with the machine's UTC offset.
fn now_rfc3339() -> String {
    jiff::ZonedDateTime::now()
        .strftime("%Y-%m-%dT%H:%M:%S%.f%:z")
        .to_string()
}

/// Default cap on concurrent BACKEND WRITE operations (upsert/delete/manifest).
/// Bounds write pressure on the vector backend WITHOUT excluding reads
/// (searches never take a permit). Override with
/// `KUMBUKUMBU_RAG_MAX_CONCURRENT_WRITES`.
const DEFAULT_MAX_CONCURRENT_WRITES: usize = 32;

fn max_concurrent_writes() -> usize {
    env_usize(
        "KUMBUKUMBU_RAG_MAX_CONCURRENT_WRITES",
        DEFAULT_MAX_CONCURRENT_WRITES,
    )
    .max(1)
}

// ============================================================================
// Data Models
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Document {
    id: String,
    text: String,
    metadata: HashMap<String, serde_json::Value>,
    tenant_id: String,
    app_id: String,
    /// Workspace partition stamped at write time when the caller pinned
    /// ``X-Workspace-ID``.  ``None`` means tenant-wide / pre-workspace
    /// document — visible to callers that don't pin a workspace, hidden
    /// from callers that do.
    #[serde(default)]
    workspace_id: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    collection: Option<String>,
    /// Content version of the currently-published chunk set (see
    /// `content_version`). Bumped only when the document's text changes; used
    /// for versioned staging so a re-ingest writes disjoint ids before the old
    /// version is GC'd.
    #[serde(default)]
    version: Option<String>,
    /// First-ingest timestamp (RFC3339), preserved across re-ingests.
    #[serde(default)]
    created_at: Option<String>,
    /// Last-publish timestamp (RFC3339).
    #[serde(default)]
    updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IngestRequest {
    documents: Vec<DocumentInput>,
    #[serde(default = "default_chunk_size")]
    chunk_size: usize,
    #[serde(default = "default_overlap")]
    overlap: usize,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    collection: Option<String>,
}

fn default_chunk_size() -> usize {
    256
}
fn default_overlap() -> usize {
    50
}

/// A yes/no switch read from the environment, where a value that is neither
/// stops the server instead of quietly meaning "no".
///
/// `1`, `true` and `yes` turn it on; `0`, `false`, `no` and an empty value
/// leave it off. The value is trimmed and case is ignored, because a trailing
/// newline is what a `.env` file and a web console's variable field both
/// produce.
///
/// WHY A REFUSAL. Every switch read through this unlocks a state the server
/// otherwise declines to run in, so a value nobody can read is a question, not
/// a "no". `KUMBUKUMBU_RAG_ALLOW_INSECURE` is the one that made it worth a
/// function: it alone accepted only `true` or `1` and did not trim, so `yes` or
/// `"true "` left authentication ON while the operator believed they had turned
/// it off for development — and the server then answered 503 on every protected
/// endpoint, which reads like a broken build rather than a misspelt variable.
/// For the other four a misspelling was reported as the refusal it failed to
/// unlock, never as the typo that caused it.
///
/// Startup only: a panic belongs nowhere near a request.
fn env_switch(name: &str) -> bool {
    let raw = match std::env::var(name) {
        Ok(v) => v,
        Err(_) => return false,
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => true,
        "" | "0" | "false" | "no" => false,
        _ => panic!(
            "{name} is set to {raw:?}, which is neither on nor off. Write `1`, `true` \
             or `yes` to turn it on, or `0`, `false` or `no` to leave it off. Refusing \
             to start rather than reading it as off: every switch in this server \
             unlocks something it otherwise declines to do, and a guess there is not \
             the operator's decision."
        ),
    }
}

// ── Ingest request-level limits (env-tunable) ────────────────────────────────
// Enforced BEFORE any chunking/embedding so an oversized request is rejected
// (413/422) before expensive work, and never materialises an unbounded corpus.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
fn max_documents() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_DOCUMENTS", 1000)
}
fn max_doc_bytes() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_DOC_BYTES", 1_000_000)
}
fn max_aggregate_bytes() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_AGGREGATE_BYTES", 10_000_000)
}
fn max_chunk_count() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_CHUNKS", 100_000)
}
fn max_chunked_bytes() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_CHUNKED_BYTES", 50_000_000)
}
fn max_metadata_bytes() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_METADATA_BYTES", 2_000_000)
}
fn max_copied_metadata_bytes() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_COPIED_METADATA_BYTES", 200_000_000)
}
/// The largest body the ingest routes read. JSON may write a character in up to
/// three times its bytes (`\u00e9` for `é`), so a request whose text is within
/// `max_aggregate_bytes` fits however its client escapes it. Never under the 2 MB
/// that the other routes accept.
fn max_ingest_body_bytes() -> usize {
    max_aggregate_bytes()
        .saturating_mul(3)
        .saturating_add(max_metadata_bytes())
        .max(2_097_152)
}
fn max_chunk_size_limit() -> usize {
    env_usize("KUMBUKUMBU_RAG_MAX_CHUNK_SIZE", 8192)
}
fn embed_batch_size() -> usize {
    env_usize("KUMBUKUMBU_RAG_EMBED_BATCH_SIZE", 256).max(1)
}

/// What `chunk_text` makes of `text`, without making it: the number of chunks,
/// and at most how many bytes they hold together. Overlap repeats the text: at
/// one character of step, a chunk size of 8192 copies it 8192 times.
fn chunking_cost(text: &str, chunk_size: usize, overlap: usize) -> (usize, usize) {
    let step = chunk_size.saturating_sub(overlap);
    if step == 0 {
        return (1, text.len());
    }
    let chunks = text.chars().count().div_ceil(step);
    // Each character is in that many chunks at most.
    let copies = chunk_size.div_ceil(step).min(chunks);
    (chunks, text.len().saturating_mul(copies))
}

/// The memory a JSON value takes, near enough to compare with a limit. Its text
/// does not tell: `[0]` is three bytes to write and more than sixty to hold.
fn json_memory(value: &serde_json::Value) -> usize {
    use serde_json::Value;
    std::mem::size_of::<Value>()
        + match value {
            Value::String(s) => s.len(),
            Value::Array(items) => 16 + items.iter().map(json_memory).sum::<usize>(),
            Value::Object(fields) => 16 + fields.iter().map(field_memory).sum::<usize>(),
            _ => 0,
        }
}
fn field_memory((key, value): (&String, &serde_json::Value)) -> usize {
    std::mem::size_of::<String>() + key.len() + json_memory(value)
}

/// An ingest request, its metadata weighed before it is parsed. The body limit
/// leaves room for the text; metadata of that size, once parsed, would take many
/// times as much memory.
struct IngestBody(IngestRequest);

#[derive(Deserialize)]
struct IngestOutline {
    documents: Vec<DocumentOutline>,
}
#[derive(Deserialize)]
struct DocumentOutline {
    // Required here as in `DocumentInput`, so that a list of empty objects stops
    // at the first one.
    #[serde(rename = "id")]
    _id: serde::de::IgnoredAny,
    #[serde(rename = "text")]
    _text: serde::de::IgnoredAny,
    #[serde(default)]
    metadata: Option<Box<serde_json::value::RawValue>>,
}

impl<S: Send + Sync> FromRequest<S> for IngestBody {
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Response> {
        let (parts, body) = request.into_parts();
        let bytes = Bytes::from_request(Request::from_parts(parts.clone(), body), state)
            .await
            .map_err(IntoResponse::into_response)?;
        let Json(outline) =
            Json::<IngestOutline>::from_bytes(&bytes).map_err(IntoResponse::into_response)?;
        let metadata: usize = outline
            .documents
            .iter()
            .filter_map(|d| d.metadata.as_ref())
            .map(|m| m.get().len())
            .sum();
        drop(outline);
        if metadata > max_metadata_bytes() {
            let message = format!(
                "metadata size {} exceeds {} bytes",
                metadata,
                max_metadata_bytes()
            );
            return Err(ingest_refused(StatusCode::PAYLOAD_TOO_LARGE, message).into_response());
        }
        let request = Request::from_parts(parts, Body::from(bytes));
        let Json(request) = Json::from_request(request, state)
            .await
            .map_err(IntoResponse::into_response)?;
        Ok(Self(request))
    }
}

fn ingest_refused(code: StatusCode, message: String) -> (StatusCode, Json<IngestResponse>) {
    (
        code,
        Json(IngestResponse {
            success: false,
            message,
            documents_processed: 0,
            chunks_created: 0,
        }),
    )
}

/// The request without the documents another one of it replaces: an id sent twice
/// means its last text, as if it had come in two requests. Both stored, the first
/// would be out of reach of every later delete, and still be found.
fn last_of_each_id(mut request: IngestRequest) -> IngestRequest {
    let last: HashMap<String, usize> = request
        .documents
        .iter()
        .enumerate()
        .map(|(at, doc)| (doc.id.clone(), at))
        .collect();
    let mut at = 0..;
    request
        .documents
        .retain(|doc| at.next() == last.get(&doc.id).copied());
    request
}

/// Validate an ingest request against the limits. Returns the HTTP status +
/// message to reject with, or ``None`` when the request is acceptable.
fn validate_ingest(request: &IngestRequest) -> Option<(StatusCode, String)> {
    if request.documents.is_empty() {
        return Some((
            StatusCode::UNPROCESSABLE_ENTITY,
            "no documents provided".into(),
        ));
    }
    if request.documents.len() > max_documents() {
        return Some((
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "too many documents: {} > {}",
                request.documents.len(),
                max_documents()
            ),
        ));
    }
    if request.chunk_size == 0 || request.chunk_size > max_chunk_size_limit() {
        return Some((
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("chunk_size must be 1..={}", max_chunk_size_limit()),
        ));
    }
    if request.overlap >= request.chunk_size {
        return Some((
            StatusCode::UNPROCESSABLE_ENTITY,
            "overlap must be smaller than chunk_size".into(),
        ));
    }
    let mut aggregate = 0usize;
    for d in &request.documents {
        let n = d.text.len();
        if n > max_doc_bytes() {
            return Some((
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "document {:?} too large: {} > {} bytes",
                    d.id,
                    n,
                    max_doc_bytes()
                ),
            ));
        }
        aggregate = aggregate.saturating_add(n);
    }
    if aggregate > max_aggregate_bytes() {
        return Some((
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "aggregate size {} exceeds {} bytes",
                aggregate,
                max_aggregate_bytes()
            ),
        ));
    }
    // The caller chooses the overlap, so a small text can ask for gigabytes of
    // chunks. Counted before any is made.
    let (mut chunks, mut chunked, mut copied) = (0usize, 0usize, 0usize);
    for d in &request.documents {
        let (n, bytes) = chunking_cost(&d.text, request.chunk_size, request.overlap);
        chunks = chunks.saturating_add(n);
        chunked = chunked.saturating_add(bytes);
        // Every chunk carries its document's metadata and labels.
        let labels = [
            d.domain.as_ref().or(request.domain.as_ref()),
            d.collection.as_ref().or(request.collection.as_ref()),
        ];
        let carried = d.id.len()
            + labels.into_iter().flatten().map(String::len).sum::<usize>()
            + d.metadata.iter().map(field_memory).sum::<usize>();
        copied = copied.saturating_add(carried.saturating_mul(n));
    }
    if chunks > max_chunk_count() {
        return Some((
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("too many chunks: {} > {}", chunks, max_chunk_count()),
        ));
    }
    if chunked > max_chunked_bytes() {
        return Some((
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "chunks of {} with an overlap of {} would hold up to {} bytes > {}; \
                 lower the overlap",
                request.chunk_size,
                request.overlap,
                chunked,
                max_chunked_bytes()
            ),
        ));
    }
    if copied > max_copied_metadata_bytes() {
        return Some((
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "metadata copied to {} chunks would take about {} bytes > {}; \
                 shorten the metadata or raise chunk_size",
                chunks,
                copied,
                max_copied_metadata_bytes()
            ),
        ));
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DocumentInput {
    id: String,
    text: String,
    #[serde(default)]
    metadata: HashMap<String, serde_json::Value>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    collection: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IngestResponse {
    success: bool,
    message: String,
    documents_processed: usize,
    chunks_created: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SearchRequest {
    query: String,
    #[serde(default = "default_k")]
    k: usize,
    threshold: Option<f32>,
    #[serde(default)]
    domain: Option<String>,
    /// Opt-in second-stage reranking of the over-fetched candidates.
    /// Requires a reranker to be configured (see RERANK_API_URL_ENV);
    /// otherwise the request fails closed with 501.
    #[serde(default)]
    rerank: bool,
}

fn default_k() -> usize {
    5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SearchResult {
    id: String,
    score: f32,
    text: String,
    metadata: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SearchResponse {
    query: String,
    results: Vec<SearchResult>,
    latency_ms: f64,
    /// True when the results were reranked by the configured reranker.
    #[serde(default)]
    reranked: bool,
    /// Why there are no results, when the search failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn search_failed(
    code: StatusCode,
    query: String,
    error: &str,
) -> (StatusCode, Json<SearchResponse>) {
    let error = Some(error.to_string());
    (
        code,
        Json(SearchResponse {
            query,
            results: vec![],
            latency_ms: 0.0,
            reranked: false,
            error,
        }),
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HealthResponse {
    status: String,
    version: String,
    uptime_seconds: u64,
    timestamp: u64,
    /// The Qdrant server and client versions, and whether they agree; absent
    /// without Qdrant (in-memory store).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    qdrant: Option<QdrantVersions>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct QdrantVersions {
    server: String,
    client: String,
    compatible: bool,
}

/// What the start-up check found (see `check_qdrant_versions`).
static QDRANT_VERSIONS: std::sync::OnceLock<QdrantVersions> = std::sync::OnceLock::new();

/// Compare the Qdrant server with the client compiled in, once, at start.
///
/// A Qdrant run as `qdrant/qdrant:latest` moves past the client when it is
/// redeployed alone. This says so as an error and in `/health` ("status":
/// "degraded"); scripts/qdrant-client-is-current.sh checks it beforehand.
async fn check_qdrant_versions(backend: &kumbukumbu_rag_core::QdrantVectorStore) {
    use kumbukumbu_rag_core::retrieval::vectorstore::{
        qdrant_versions_compatible, QDRANT_CLIENT_VERSION,
    };
    match backend.server_version().await {
        Ok(server) => {
            let compatible = qdrant_versions_compatible(QDRANT_CLIENT_VERSION, &server);
            if compatible {
                tracing::info!(server = %server, client = QDRANT_CLIENT_VERSION, "Qdrant versions agree");
            } else {
                tracing::error!(
                    server = %server,
                    client = QDRANT_CLIENT_VERSION,
                    "QDRANT VERSION DRIFT: the server is {server} and this build's qdrant-client is \
                     {QDRANT_CLIENT_VERSION}; Qdrant supports minors at most one apart. Raise \
                     qdrant-client in rust/Cargo.toml (and QDRANT_CLIENT_VERSION) and redeploy."
                );
            }
            let _ = QDRANT_VERSIONS.set(QdrantVersions {
                server,
                client: QDRANT_CLIENT_VERSION.to_string(),
                compatible,
            });
        }
        Err(e) => tracing::warn!("Qdrant version not read: {e}"),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LivenessResponse {
    live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReadinessResponse {
    ready: bool,
    checks: HashMap<String, bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
struct MetricsResponse {
    ingested_documents: usize,
    total_chunks: usize,
    search_count: u64,
    average_search_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct InfoResponse {
    name: String,
    version: String,
    os: String,
    arch: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ListDocumentsQuery {
    limit: Option<usize>,
    offset: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ListDocumentsResponse {
    documents: Vec<Document>,
    total: usize,
    limit: usize,
    offset: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Collection {
    name: String,
    document_count: usize,
    created_at: String,
    tenant_id: String,
    app_id: String,
    /// Workspace partition stamped at create time when the caller
    /// pinned ``X-Workspace-ID``.  Same visibility semantics as
    /// ``Document.workspace_id``.
    #[serde(default)]
    workspace_id: Option<String>,
    /// The embedding recipe that built this collection's vectors —
    /// `EmbeddingProvider::name()`, carrying the model, its fingerprint, the
    /// dimensions and how a query is marked apart from a document.
    ///
    /// `None` means nothing was recorded, which the startup guard adopts rather
    /// than refuses: a collection older than the guard has vectors and no
    /// recipe to compare them with.
    ///
    /// Not serialized. It is bookkeeping, and an API response has no business
    /// naming the model behind the service.
    #[serde(default, skip_serializing)]
    embedding_recipe: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ListCollectionsResponse {
    collections: Vec<Collection>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CreateCollectionRequest {
    name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ErrorResponse {
    error: String,
}

// ============================================================================
// Tenant Scope
// ============================================================================

#[derive(Debug, Clone)]
struct TenantScope {
    tenant_id: String,
    app_id: String,
    /// Optional workspace partition, for a gateway that has one. When
    /// ``Some``, write paths stamp
    /// ``_workspace_id`` on the row payload, and read paths require
    /// the row's ``_workspace_id`` to match — both in addition to
    /// the existing ``_tenant_id`` / ``_app_id`` filtering.  When
    /// ``None``, the legacy tenant-scoped behaviour is preserved
    /// (rows tagged with any workspace_id, or none at all, are
    /// visible to the tenant-wide caller).
    workspace_id: Option<String>,
}

// ============================================================================
// Shared State
// ============================================================================

struct Metrics {
    ingested_documents: AtomicUsize,
    total_chunks: AtomicUsize,
    search_count: AtomicU64,
    /// Total search latency stored as integer microseconds to allow atomic updates.
    total_search_latency_us: AtomicU64,
    start_time: SystemTime,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            ingested_documents: AtomicUsize::new(0),
            total_chunks: AtomicUsize::new(0),
            search_count: AtomicU64::new(0),
            total_search_latency_us: AtomicU64::new(0),
            start_time: SystemTime::now(),
        }
    }
}

/// Cloneable handle to the durable vector backend.
///
/// The backend is internally `Send + Sync` and concurrency-safe (Qdrant client
/// methods are `&self`; the in-memory store uses interior mutability), so it is
/// held as a bare `Arc` with NO outer read/write lock. Handlers clone this
/// handle out of a short metadata read-lock and then perform remote vector I/O
/// WITHOUT holding any lock, so a slow/delayed backend can never block
/// unrelated metadata reads/writes and searches never wait behind a writer.
/// Write pressure is bounded by [`AppState::write_sem`], not by an exclusive
/// lock.
type Backend = Arc<dyn kumbukumbu_rag_core::VectorStore>;

/// A string field of a payload.
fn pget<'a>(payload: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    payload.get(key).and_then(|v| v.as_str())
}

/// The caller's own metadata: every field this server did not add.
fn user_meta(payload: &serde_json::Value) -> HashMap<String, serde_json::Value> {
    payload
        .as_object()
        .map(|o| {
            o.iter()
                .filter(|(k, _)| !k.starts_with('_'))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// The document a manifest holds; `None` when the point is not a manifest.
fn document_from_manifest(payload: &serde_json::Value) -> Option<Document> {
    if pget(payload, "_kind") != Some(KIND_DOCMETA) {
        return None;
    }
    Some(Document {
        id: pget(payload, "_doc_id")?.to_string(),
        text: pget(payload, "_text").unwrap_or_default().to_string(),
        metadata: user_meta(payload),
        tenant_id: pget(payload, "_tenant_id")?.to_string(),
        app_id: pget(payload, "_app_id")?.to_string(),
        workspace_id: pget(payload, "_workspace_id").map(str::to_string),
        domain: pget(payload, "_domain").map(str::to_string),
        collection: pget(payload, "_collection").map(str::to_string),
        version: pget(payload, "_version").map(str::to_string),
        created_at: pget(payload, "_created_at").map(str::to_string),
        updated_at: pget(payload, "_updated_at").map(str::to_string),
    })
}

/// A chunk point met during a restore: what tells where it belongs.
struct ChunkPt {
    id: u64,
    doc_key: String,
    /// Whether `_kind` was PRESENT (absent ⇒ legacy point, pre-`_kind`).
    has_kind: bool,
    /// Current durable `_published` marker (absent ⇒ needs migration).
    published: Option<bool>,
    /// Written by a build that writes manifests: it stamps every chunk with a
    /// `_version` and a `_published`.
    of_a_manifest: bool,
}

/// A chunk of a document that predates manifests, read whole to be migrated.
struct LegacyChunk {
    id: u64,
    payload: serde_json::Value,
}

impl From<kumbukumbu_rag_core::Point> for LegacyChunk {
    fn from(point: kumbukumbu_rag_core::Point) -> Self {
        Self {
            id: point.id,
            payload: point.payload.unwrap_or_default(),
        }
    }
}

impl LegacyChunk {
    fn number(&self, key: &str) -> Option<u64> {
        self.payload.get(key).and_then(|v| v.as_u64())
    }
    fn text_of(&self, key: &str) -> Option<String> {
        pget(&self.payload, key).map(str::to_string)
    }
}

/// What the scan of a restore gathers, point by point. Manifests and
/// collections go straight to the store.
#[derive(Default)]
struct Restored {
    referenced_ids: std::collections::HashSet<u64>,
    manifest_doc_keys: std::collections::HashSet<String>,
    chunk_points: Vec<ChunkPt>,
}

impl Restored {
    fn visit(&mut self, point: kumbukumbu_rag_core::Point, store: &mut VectorStore) {
        let Some(payload) = point.payload.as_ref() else {
            return;
        };
        let kind = pget(payload, "_kind");
        // A document or a chunk names its document, a collection itself.
        let named = if kind == Some(KIND_COLMETA) {
            "_collection"
        } else {
            "_doc_id"
        };
        let (Some(tid), Some(aid), Some(name)) = (
            pget(payload, "_tenant_id"),
            pget(payload, "_app_id"),
            pget(payload, named),
        ) else {
            return;
        };
        let workspace = pget(payload, "_workspace_id").map(str::to_string);
        let key = kumbukumbu_rag_core::scope_key(tid, aid, workspace.as_deref(), name);
        match kind {
            // Manifests are authoritative.
            Some(KIND_DOCMETA) => {
                let chunk_ids: Vec<u64> = payload
                    .get("_chunk_ids")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(parse_point_id).collect())
                    .unwrap_or_default();
                self.referenced_ids.extend(chunk_ids.iter().copied());
                store.doc_to_vectors.insert(key.clone(), chunk_ids);
                store.documents.insert(
                    key.clone(),
                    DocEntry {
                        id: name.to_string(),
                        tenant_id: tid.to_string(),
                        app_id: aid.to_string(),
                        workspace_id: workspace,
                        collection: pget(payload, "_collection").map(str::to_string),
                        created_at: pget(payload, "_created_at").map(str::to_string),
                    },
                );
                self.manifest_doc_keys.insert(key);
            }
            Some(KIND_COLMETA) => {
                store.collections.insert(
                    key,
                    Collection {
                        name: name.to_string(),
                        document_count: 0,
                        created_at: pget(payload, "_created_at")
                            .map(str::to_string)
                            .unwrap_or_else(now_rfc3339),
                        embedding_recipe: pget(payload, "_embedding_recipe").map(str::to_string),
                        tenant_id: tid.to_string(),
                        app_id: aid.to_string(),
                        workspace_id: workspace,
                    },
                );
            }
            // A chunk point, or a legacy one missing `_kind`.
            _ => self.chunk_points.push(ChunkPt {
                id: point.id,
                doc_key: key,
                has_kind: kind.is_some(),
                published: payload.get("_published").and_then(|v| v.as_bool()),
                of_a_manifest: payload.get("_version").is_some()
                    && payload.get("_published").is_some(),
            }),
        }
    }
}

/// Outcome of restart reconstruction ([`VectorStore::hydrate`]).
#[derive(Debug, Clone)]
#[allow(dead_code)] // `docs`/`chunks`/`orphans_pruned` are diagnostic (logged), not branched on
struct HydrationReport {
    /// True only when every stored point was enumerated and reconstructed.
    complete: bool,
    /// Reason when `complete == false` (truncated scroll / scroll error).
    reason: Option<String>,
    /// Documents restored from manifests + legacy chunks.
    docs: usize,
    /// Chunk points scanned.
    chunks: usize,
    /// Orphaned old-version chunk points pruned during restore.
    orphans_pruned: usize,
}

/// What the server remembers of a document: what scoping, counting and paging
/// need. Its text and metadata stay in the backend, in the document's manifest,
/// and are read from there when somebody asks for the document. Kept here, the
/// corpus of every tenant sat in this process, twice over.
#[derive(Debug, Clone)]
struct DocEntry {
    id: String,
    tenant_id: String,
    app_id: String,
    workspace_id: Option<String>,
    collection: Option<String>,
    created_at: Option<String>,
}

impl From<&Document> for DocEntry {
    fn from(doc: &Document) -> Self {
        Self {
            id: doc.id.clone(),
            tenant_id: doc.tenant_id.clone(),
            app_id: doc.app_id.clone(),
            workspace_id: doc.workspace_id.clone(),
            collection: doc.collection.clone(),
            created_at: doc.created_at.clone(),
        }
    }
}

struct VectorStore {
    documents: HashMap<String, DocEntry>,
    collections: HashMap<String, Collection>,
    /// Durable vector backend (see [`Backend`]).
    backend: Backend,
    /// Vector dimension of the active backend.
    dim: usize,
    /// Scoped document key → ORDERED vector IDs belonging to
    /// the currently-published version of the document.
    doc_to_vectors: HashMap<String, Vec<u64>>,
    /// Orphaned backend point-ids whose GC delete previously FAILED. Retried on
    /// the next publish so a transient backend error never silently leaves stale
    /// (still-searchable) vectors behind. Never discarded on success==false.
    pending_gc: Vec<u64>,
    /// False when restart reconstruction was incomplete (scroll truncated /
    /// HYDRATE_MAX exhausted). Gates readiness (503) until an operator resolves
    /// it. Always true for a fresh (non-hydrated) store.
    hydration_complete: bool,
}

fn new_backend(store: Box<dyn kumbukumbu_rag_core::VectorStore>) -> Backend {
    Arc::from(store)
}

impl Default for VectorStore {
    fn default() -> Self {
        Self::in_memory(BOW_DIMENSION)
    }
}

impl VectorStore {
    /// An in-memory store for vectors of `dim` — the running embedder's size.
    fn in_memory(dim: usize) -> Self {
        Self {
            documents: HashMap::new(),
            collections: HashMap::new(),
            backend: new_backend(Box::new(kumbukumbu_rag_core::InMemoryVectorStore::new(dim))),
            dim,
            doc_to_vectors: HashMap::new(),
            pending_gc: Vec::new(),
            hydration_complete: true,
        }
    }
}

impl VectorStore {
    /// Build a store around a specific vector backend (e.g. Qdrant), keeping the
    /// in-memory document/collection bookkeeping.
    fn with_backend(backend: Box<dyn kumbukumbu_rag_core::VectorStore>, dim: usize) -> Self {
        Self {
            documents: HashMap::new(),
            collections: HashMap::new(),
            backend: new_backend(backend),
            dim,
            doc_to_vectors: HashMap::new(),
            pending_gc: Vec::new(),
            hydration_complete: true,
        }
    }

    /// Restore durable bookkeeping from the backend after a restart, rebuilding
    /// authoritative Documents from their MANIFESTS (full text + ordered chunk
    /// ids) rather than collapsing chunks, and collections from their manifests
    /// (preserving created_at). Returns a completeness report: an incomplete
    /// scroll (HYDRATE_MAX / scroll error) is surfaced as `complete = false`,
    /// NOT a silent partial restore. Chunk points not referenced by any manifest
    /// (old-version leftovers, or a doc whose manifest is missing) are handled:
    /// legacy manifest-less docs are reconstructed best-effort; true orphans of a
    /// manifested doc are scheduled for GC.
    async fn hydrate(&mut self) -> HydrationReport {
        // Everything the passes below read, and nothing a corpus is heavy with:
        // no text, no user metadata.
        const FIELDS: [&str; 11] = [
            "_kind",
            "_tenant_id",
            "_app_id",
            "_workspace_id",
            "_doc_id",
            "_chunk_ids",
            "_collection",
            "_created_at",
            "_embedding_recipe",
            "_published",
            "_version",
        ];
        // The backend is a handle of its own, so the scan can write to `self`.
        let backend = self.backend.clone();
        let mut restored = Restored::default();
        let page = match backend
            .scan_fields(&FIELDS, &mut |point| restored.visit(point, self))
            .await
        {
            Ok(p) => p,
            Err(e) => {
                tracing::error!(error = %e, "vector backend scan failed; restore INCOMPLETE");
                self.hydration_complete = false;
                return HydrationReport {
                    complete: false,
                    reason: Some(format!("scan failed: {e}")),
                    docs: 0,
                    chunks: 0,
                    orphans_pruned: 0,
                };
            }
        };
        let complete = page.complete;
        let mut reason = page.reason.clone();

        let Restored {
            referenced_ids,
            manifest_doc_keys,
            chunk_points,
        } = restored;
        let chunk_count = chunk_points.len();

        // ── Pass 2: classify chunk points. ──
        // Track whether any durable migration write is needed so hydration is
        // NOT marked complete until it succeeds.
        let mut migration_ok = true;
        let mut orphans: Vec<u64> = Vec::new();
        // Manifested chunks whose durable markers are stale (`_kind` missing or
        // `_published != true`) — re-asserted so a crash mid-publish self-heals
        // and pre-`_published` chunks become searchable. Empty in steady state.
        let mut reconcile_ids: Vec<u64> = Vec::new();
        // Legacy (no-manifest) docs → indices into `chunk_points`, for migration.
        let mut legacy: HashMap<String, Vec<usize>> = HashMap::new();

        for (idx, c) in chunk_points.iter().enumerate() {
            if referenced_ids.contains(&c.id) {
                // Manifest is the source of truth for the published set: ensure
                // the durable markers agree so search (which pins `_kind=chunk` +
                // `_published=true`) returns exactly this doc's published chunks.
                if !c.has_kind || c.published != Some(true) {
                    reconcile_ids.push(c.id);
                }
                continue;
            }
            if manifest_doc_keys.contains(&c.doc_key) {
                // Doc has a manifest but this id isn't in it → old-version orphan.
                orphans.push(c.id);
                continue;
            }
            if c.of_a_manifest {
                // Its manifest was never written, or is gone: an ingest that was
                // interrupted and never acknowledged, or a document deleted since.
                // Unpublished, it is invisible and may belong to an ingest still
                // running elsewhere: left alone. Published, it would be found.
                // After a partial scan the manifest may just not have been met.
                if complete && c.published == Some(true) {
                    orphans.push(c.id);
                }
                continue;
            }
            // Legacy doc without a manifest: migrated below.
            legacy.entry(c.doc_key.clone()).or_default().push(idx);
        }

        // ── One-time legacy migration: for every manifest-less doc,
        // recover its FULL text ONLY from an authoritative source, synthesize a
        // docmeta manifest, and durably back-tag `_kind=chunk` + `_published=true`.
        //
        // We NEVER manufacture full text by raw-concatenating chunks in point-id
        // (or any guessed) order: the chunker overlaps chunks, so concatenation
        // silently produces corrupted, duplicated text. A document's full text is
        // recovered from exactly two authoritative sources, in priority order:
        //   1. `_doc_text` — a full-document text a legacy build stamped on the
        //      chunks; used DIRECTLY.
        //   2. A checksum-VERIFIED de-overlap reconstruction — only when EVERY
        //      chunk carries `_chunk_index`, `_chunk_size`, `_overlap` and
        //      `_text`: order by `_chunk_index`, drop the per-chunk overlap
        //      prefix, and require the de-overlapped text's BLAKE3 to equal the
        //      stored `_doc_checksum`.
        // Anything else — missing ordering/overlap/checksum, missing text, or a
        // checksum mismatch — leaves the doc MIGRATION-REQUIRED (hydration stays
        // incomplete ⇒ readiness 503) so it is re-ingested rather than published
        // as possibly-corrupted text. NOTE: the current chunker persists none of
        // `_doc_text`/`_chunk_size`/`_overlap`/`_doc_checksum`, so genuine legacy
        // pre-manifest docs correctly become migration-required until re-ingested. ──
        let now = now_rfc3339();
        let mut migration_manifests: Vec<kumbukumbu_rag_core::Point> = Vec::new();
        let mut migration_backtag: Vec<u64> = Vec::new();
        for (doc_key, idxs) in legacy {
            // Only these documents need their text now: read their points whole.
            let ids: Vec<u64> = idxs.iter().map(|&i| chunk_points[i].id).collect();
            let mut chunks: Vec<LegacyChunk> = match backend.get_points(&ids).await {
                Ok(points) if points.len() == ids.len() => {
                    points.into_iter().map(LegacyChunk::from).collect()
                }
                outcome => {
                    migration_ok = false;
                    let why = match outcome {
                        Err(e) => e.to_string(),
                        Ok(_) => "some of its points are gone".to_string(),
                    };
                    tracing::error!(doc = %doc_key, error = %why,
                        "legacy migration: reading the document's points failed");
                    reason.get_or_insert_with(|| {
                        format!("legacy doc {doc_key} could not be read: {why}")
                    });
                    continue;
                }
            };
            // (1) Authoritative full text stamped on a chunk → use directly.
            let authoritative = chunks.iter().find_map(|c| c.text_of("_doc_text"));
            let full_text: Option<String> = if let Some(t) = authoritative {
                Some(t)
            } else {
                // (2) Checksum-verified de-overlap reconstruction. Requires the
                // COMPLETE ordering + overlap + text metadata on every chunk.
                let ordered = chunks.iter().all(|c| {
                    c.number("_chunk_index").is_some()
                        && c.number("_chunk_size").is_some()
                        && c.number("_overlap").is_some()
                        && c.text_of("_text").is_some()
                });
                let checksum = chunks.iter().find_map(|c| c.text_of("_doc_checksum"));
                if ordered {
                    chunks.sort_by_key(|c| c.number("_chunk_index"));
                    // Overlap is uniform per chunker run; take it from any chunk.
                    let overlap = chunks[0].number("_overlap").unwrap_or(0) as usize;
                    let ordered_texts: Vec<String> =
                        chunks.iter().filter_map(|c| c.text_of("_text")).collect();
                    let reconstructed = deoverlap_chunks(&ordered_texts, overlap);
                    match checksum {
                        Some(sum) if sum == kumbukumbu_rag_core::text_checksum(&reconstructed) => {
                            Some(reconstructed)
                        }
                        _ => None, // no stored checksum, or a mismatch → refuse
                    }
                } else {
                    None
                }
            };
            let Some(text) = full_text else {
                migration_ok = false;
                tracing::error!(doc = %doc_key,
                    "legacy migration: no authoritative full text and no checksum-verified \
                     de-overlap reconstruction — MIGRATION-REQUIRED (readiness 503); re-ingest");
                reason.get_or_insert_with(|| {
                    format!(
                    "migration-required: legacy doc {doc_key} lacks authoritative full text or \
                     complete ordering+overlap+checksum for safe reconstruction")
                });
                continue; // never manufacture corrupted full text
            };

            // Deterministic manifest ordering: by `_chunk_index` when present,
            // else by the stable point id.
            if chunks.iter().all(|c| c.number("_chunk_index").is_some()) {
                chunks.sort_by_key(|c| c.number("_chunk_index"));
            } else {
                chunks.sort_by_key(|c| c.id);
            }
            let ordered_ids: Vec<u64> = chunks.iter().map(|c| c.id).collect();
            // Scope fields come from the first chunk's original payload.
            let payload = &chunks[0].payload;
            let doc = Document {
                id: pget(payload, "_doc_id").unwrap_or_default().to_string(),
                text: text.clone(),
                metadata: user_meta(payload),
                tenant_id: pget(payload, "_tenant_id").unwrap_or_default().to_string(),
                app_id: pget(payload, "_app_id").unwrap_or_default().to_string(),
                workspace_id: pget(payload, "_workspace_id").map(str::to_string),
                domain: pget(payload, "_domain").map(str::to_string),
                collection: pget(payload, "_collection").map(str::to_string),
                version: Some(kumbukumbu_rag_core::content_version(std::slice::from_ref(
                    &text,
                ))),
                created_at: Some(now.clone()),
                updated_at: Some(now.clone()),
            };
            migration_manifests.push(build_doc_manifest(&doc, &ordered_ids));
            migration_backtag.extend(ordered_ids.iter().copied());
            self.doc_to_vectors.insert(doc_key.clone(), ordered_ids);
            self.documents.insert(doc_key, DocEntry::from(&doc));
        }

        // Execute the durable reconciliation + migration writes. Any failure keeps
        // hydration INCOMPLETE (readiness 503) rather than serving invisible or
        // truncated documents.
        if !reconcile_ids.is_empty() {
            if let Err(e) = self
                .backend
                .set_payload(
                    reconcile_ids.clone(),
                    serde_json::json!({"_kind": KIND_CHUNK, "_published": true}),
                )
                .await
            {
                migration_ok = false;
                tracing::error!(error = %e, count = reconcile_ids.len(),
                    "hydrate: reconciling published markers failed");
                reason.get_or_insert_with(|| format!("marker reconciliation failed: {e}"));
            }
        }
        // Manifests first: a chunk marked published with no manifest is one to
        // remove, so a crash in between must not leave a migrated one that way.
        if !migration_manifests.is_empty() {
            let n = migration_manifests.len();
            if let Err(e) = self.backend.upsert_batch(migration_manifests).await {
                migration_ok = false;
                tracing::error!(error = %e, count = n,
                    "hydrate: synthesizing legacy manifests failed");
                reason.get_or_insert_with(|| format!("legacy manifest synthesis failed: {e}"));
            } else {
                tracing::info!(
                    count = n,
                    "hydrate: migrated legacy documents (manifests synthesized)"
                );
            }
        }
        if !migration_backtag.is_empty() {
            if let Err(e) = self
                .backend
                .set_payload(
                    migration_backtag.clone(),
                    serde_json::json!({"_kind": KIND_CHUNK, "_published": true}),
                )
                .await
            {
                migration_ok = false;
                tracing::error!(error = %e, count = migration_backtag.len(),
                    "hydrate: legacy chunk back-tag failed");
                reason.get_or_insert_with(|| format!("legacy back-tag failed: {e}"));
            }
        }

        // ── Derive collection entries for collections without a manifest, and
        // reconcile per-document counts. ──
        for doc in self.documents.values() {
            if let Some(col_name) = &doc.collection {
                let key = kumbukumbu_rag_core::scope_key(
                    &doc.tenant_id,
                    &doc.app_id,
                    doc.workspace_id.as_deref(),
                    col_name,
                );
                self.collections.entry(key).or_insert_with(|| Collection {
                    name: col_name.clone(),
                    document_count: 0,
                    created_at: now_rfc3339(),
                    tenant_id: doc.tenant_id.clone(),
                    app_id: doc.app_id.clone(),
                    workspace_id: doc.workspace_id.clone(),
                    // Derived from a document, so nothing recorded the recipe.
                    // The startup guard adopts it and writes the manifest this
                    // collection never had.
                    embedding_recipe: None,
                });
            }
        }
        let mut counts: HashMap<String, usize> = HashMap::new();
        for doc in self.documents.values() {
            if let Some(col_name) = &doc.collection {
                let key = kumbukumbu_rag_core::scope_key(
                    &doc.tenant_id,
                    &doc.app_id,
                    doc.workspace_id.as_deref(),
                    col_name,
                );
                *counts.entry(key).or_default() += 1;
            }
        }
        for (key, count) in counts {
            if let Some(col) = self.collections.get_mut(&key) {
                col.document_count = count;
            }
        }

        // ── Prune orphaned old-version chunks (best-effort; failures are retried
        // via pending_gc). ──
        let orphans_pruned = orphans.len();
        if !orphans.is_empty() {
            if let Err(e) = self.backend.delete_batch(orphans.clone()).await {
                tracing::warn!(error = %e, count = orphans.len(),
                    "hydrate orphan GC failed; deferring to pending_gc for retry on next publish");
                self.pending_gc.extend(orphans);
            }
        }

        // Complete only when the scroll was full AND the migration/reconciliation
        // succeeded — a partial scroll OR a failed/blocked migration gates
        // readiness at 503.
        let effective_complete = complete && migration_ok;
        self.hydration_complete = effective_complete;
        let docs = self.documents.len();
        if effective_complete {
            tracing::info!(
                docs,
                chunks = chunk_count,
                orphans_pruned,
                "restored durable state from vector backend"
            );
        } else {
            tracing::error!(docs, chunks = chunk_count, reason = ?reason,
                "durable restore INCOMPLETE — readiness will report not-ready");
        }
        HydrationReport {
            complete: effective_complete,
            reason,
            docs,
            chunks: chunk_count,
            orphans_pruned,
        }
    }

    /// Remove the metadata mappings for a scoped document key and RETURN the
    /// vector IDs that were associated with it, so the caller can delete them
    /// from the backend OUTSIDE the metadata lock. Does not touch the backend.
    fn take_vectors_for_doc(&mut self, doc_key: &str) -> Vec<u64> {
        self.doc_to_vectors.remove(doc_key).unwrap_or_default()
    }
}

#[derive(Clone)]
struct AppState {
    metrics: Arc<Metrics>,
    store: Arc<RwLock<VectorStore>>,
    embedder: Arc<dyn EmbeddingProvider>,
    /// Expected API key for authentication (empty string means unset).
    api_key: String,
    /// When true and api_key is empty, auth is bypassed (development only).
    allow_insecure: bool,
    /// Optional second-stage reranker, built once at boot from the env
    /// (see RERANK_PROVIDER_ENV). None → rerank requests 501.
    reranker: Option<Arc<dyn kumbukumbu_rag_core::retrieval::Reranker>>,
    /// Cached readiness probe result: `(taken_at, ready)`. Bounds how often a
    /// readiness poll hits the vector backend (see readiness TTL), so an
    /// orchestrator polling every second does not turn into backend traffic.
    readiness: Arc<std::sync::Mutex<Option<(std::time::Instant, bool)>>>,
    /// Bounded permit pool capping CONCURRENT backend WRITE operations
    /// (upsert/delete/manifest). Reads never take a permit, so write pressure is
    /// throttled WITHOUT excluding searches. Sized by
    /// `KUMBUKUMBU_RAG_MAX_CONCURRENT_WRITES`.
    write_sem: Arc<Semaphore>,
    /// False when startup reconstruction was incomplete and the operator opted
    /// in to continue anyway (`KUMBUKUMBU_RAG_ALLOW_PARTIAL_HYDRATION=1`).
    /// Readiness reports 503 until true, so traffic is withheld from a node that
    /// did not fully restore its durable state.
    hydration_ready: Arc<AtomicBool>,
    /// Per-canonical-doc-key async locks that SERIALIZE the stage → publish → GC
    /// section for the SAME document (so concurrent ingests of one doc publish
    /// in a well-defined order — last publish wins — and never leak a mix of two
    /// versions' visible chunks). Deletes/resets take the SAME locks (see
    /// [`delete_document_handler`], [`delete_collection_handler`],
    /// [`admin_reset_handler`]) so a concurrent ingest of an affected doc cannot
    /// interleave and leave searchable content after a successful delete/reset.
    /// Different documents keep running concurrently. Footprint is O(distinct
    /// docs), the same order as the in-memory `documents` map, so it is not a new
    /// unbounded allocation.
    ///
    /// SCOPE (flagged limitation): these locks provide atomic publication and
    /// delete/ingest serialization **WITHIN A SINGLE PROCESS ONLY**. They are
    /// plain in-memory `tokio::Mutex`es — they do NOT coordinate across
    /// replicas. Cross-replica serialization (a shared/CAS lock, a durable
    /// deletion epoch that rejects writers begun before it) is intentionally
    /// OUT OF SCOPE for this engine and is the responsibility of the fronting
    /// SaaS gateway. Deployment is therefore ASSUMED single-replica
    /// per Qdrant target until/unless a distributed coordination mechanism is
    /// introduced; running multiple replicas against one Qdrant target without
    /// external coordination can still race publish vs delete across processes.
    doc_locks: Arc<std::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>>,
}

/// `work`, carried through even when the client that asked for it is gone: the
/// server drops a request whose connection closes, and a write dropped halfway
/// leaves a document out of search, or listed without its content.
async fn to_the_end<T: Send + 'static>(
    work: impl std::future::Future<Output = T> + Send + 'static,
) -> T {
    match tokio::spawn(work).await {
        Ok(done) => done,
        Err(e) => std::panic::resume_unwind(e.into_panic()),
    }
}

/// Acquire the per-doc publish locks for `keys` (deduplicated and sorted so a
/// multi-document request can never deadlock against another). The returned
/// guards hold the critical section; drop them to release. See
/// [`AppState::doc_locks`].
async fn lock_doc_keys(state: &AppState, keys: &[String]) -> Vec<tokio::sync::OwnedMutexGuard<()>> {
    let mut uniq: Vec<String> = keys.to_vec();
    uniq.sort();
    uniq.dedup();
    let mut guards = Vec::with_capacity(uniq.len());
    for k in uniq {
        let mutex = {
            let mut reg = state.doc_locks.lock().expect("doc_locks registry poisoned");
            reg.entry(k)
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
                .clone()
        };
        guards.push(mutex.lock_owned().await);
    }
    guards
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

// ── Reranker configuration (KUMBUKUMBU_RAG_ prefix, like the rest of the server) ─
/// `local` (ONNX cross-encoder) | `remote` (HTTP scores API) | `disabled`.
/// Unset defaults to `remote` when RERANK_API_URL_ENV is set (backward
/// compatible), else `disabled`.
const RERANK_PROVIDER_ENV: &str = "KUMBUKUMBU_RAG_RERANK_PROVIDER";
const RERANK_MODEL_DIR_ENV: &str = "KUMBUKUMBU_RAG_RERANK_MODEL_DIR";
const RERANK_API_URL_ENV: &str = "KUMBUKUMBU_RAG_RERANK_API_URL";
const RERANK_API_KEY_ENV: &str = "KUMBUKUMBU_RAG_RERANK_API_KEY";
/// Default model directory (the Docker image bakes the quantized
/// ms-marco-MiniLM-L-6-v2 cross-encoder here).
const RERANK_MODEL_DIR_DEFAULT: &str = "./models/reranker";

/// Build the optional reranker from the environment. Read once at boot, not
/// per request. `provider=local` with an unloadable model FAILS STARTUP —
/// an operator who asked for local reranking must not silently get 501s.
fn create_reranker() -> Option<Arc<dyn kumbukumbu_rag_core::retrieval::Reranker>> {
    use kumbukumbu_rag_core::retrieval::{
        CrossEncoderReranker, OnnxCrossEncoderConfig, OnnxCrossEncoderModel, RemoteReranker,
    };

    let api_url = std::env::var(RERANK_API_URL_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty());
    let provider = std::env::var(RERANK_PROVIDER_ENV)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let provider = match provider.as_str() {
        "" => {
            if api_url.is_some() {
                "remote".to_string()
            } else {
                "disabled".to_string()
            }
        }
        other => other.to_string(),
    };

    match provider.as_str() {
        "disabled" => None,
        "local" => {
            let model_dir = std::env::var(RERANK_MODEL_DIR_ENV)
                .ok()
                .filter(|v| !v.trim().is_empty())
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from(RERANK_MODEL_DIR_DEFAULT));
            let config = OnnxCrossEncoderConfig {
                model_dir: model_dir.clone(),
                ..Default::default()
            };
            let model = OnnxCrossEncoderModel::new(config).unwrap_or_else(|e| {
                panic!(
                    "{RERANK_PROVIDER_ENV}=local but the ONNX cross-encoder could not \
                     be loaded from {} ({e}); fix {RERANK_MODEL_DIR_ENV} or set the \
                     provider to disabled/remote",
                    model_dir.display()
                )
            });
            tracing::info!(model_dir = %model_dir.display(), "Local ONNX cross-encoder reranker configured");
            Some(Arc::new(CrossEncoderReranker::new(
                "onnx:ms-marco-MiniLM-L-6-v2",
                Box::new(model),
            )))
        }
        "remote" => {
            let url = api_url.unwrap_or_else(|| {
                panic!("{RERANK_PROVIDER_ENV}=remote requires {RERANK_API_URL_ENV} to be set")
            });
            let mut reranker = RemoteReranker::new(&url);
            if let Some(key) = std::env::var(RERANK_API_KEY_ENV)
                .ok()
                .filter(|v| !v.trim().is_empty())
            {
                reranker = reranker.with_api_key(&key);
            }
            tracing::info!(url = %url, "Remote reranker configured");
            Some(Arc::new(reranker))
        }
        other => panic!(
            "{RERANK_PROVIDER_ENV}={other} is not a valid provider (local | remote | disabled)"
        ),
    }
}

// ============================================================================
// Bag-of-Words Embedding Provider (fallback when ONNX is unavailable)
// ============================================================================

/// Simple bag-of-words embedding provider used as fallback when the ONNX model
/// is not available. Hashes whitespace tokens into a fixed-length vector.
struct BowEmbeddingProvider;

const BOW_DIMENSION: usize = 384;

#[async_trait::async_trait]
impl EmbeddingProvider for BowEmbeddingProvider {
    async fn embed(
        &self,
        texts: &[String],
    ) -> std::result::Result<Vec<Vec<f32>>, kumbukumbu_rag_core::embeddings::EmbeddingError> {
        Ok(texts.iter().map(|t| bow_embed(t)).collect())
    }

    fn dims(&self) -> usize {
        BOW_DIMENSION
    }

    fn name(&self) -> &str {
        "bow-fallback"
    }
}

fn bow_embed(text: &str) -> Vec<f32> {
    use std::hash::{Hash, Hasher};
    let mut vec = vec![0.0f32; BOW_DIMENSION];
    for word in text.to_lowercase().split_whitespace() {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        word.hash(&mut hasher);
        let idx = (hasher.finish() as usize) % BOW_DIMENSION;
        vec[idx] += 1.0;
    }
    let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

// ============================================================================
// Auth Middleware
// ============================================================================

/// API key authentication middleware.
///
/// Reads the expected key and insecure-mode flag from `AppState` (populated
/// at startup from `KUMBUKUMBU_RAG_API_KEY` / `KUMBUKUMBU_RAG_ALLOW_INSECURE` env vars).
/// Accepts the key via `x-api-key` header or `Authorization: Bearer <key>` header.
///
/// Behaviour when the key is **empty**:
///   - If `allow_insecure` is true, auth is bypassed (development only).
///   - Otherwise the request is rejected with 503 Service Unavailable,
///     preventing accidental exposure of write/admin endpoints in production.
async fn require_api_key(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let expected = &state.api_key;

    // Trusted-caller model: a single shared key
    // authenticates the CALLER; the tenant/app come from the X-Tenant-Id /
    // X-App-Id headers, trusted. Multi-tenant access enforcement (who may act
    // as which tenant) is the SaaS gateway's job — the engine only provides
    // native per-tenant DATA isolation. See enforce_trusted_gateway_boundary.
    if expected.is_empty() {
        if state.allow_insecure {
            // dev-only: auth bypassed — inject a warning header so callers
            // know tenant enforcement is disabled.
            let mut resp = next.run(request).await;
            resp.headers_mut().insert(
                "X-Tenant-Enforcement",
                "disabled (KUMBUKUMBU_RAG_ALLOW_INSECURE=true, development mode only)"
                    .parse()
                    .unwrap(),
            );
            return resp;
        }
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(ErrorResponse {
                error: "Server misconfigured: no authentication is configured. \
                        Set KUMBUKUMBU_RAG_API_KEY, or KUMBUKUMBU_RAG_ALLOW_INSECURE=true \
                        for development."
                    .to_string(),
            }),
        )
            .into_response();
    }

    // Try x-api-key header first, then Authorization: Bearer <key>
    let provided: String = request
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .or_else(|| {
            request
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "))
                .map(|s| s.to_string())
        })
        .unwrap_or_default();

    use subtle::ConstantTimeEq;
    if provided.as_bytes().ct_eq(expected.as_bytes()).into() {
        return next.run(request).await;
    }

    (
        StatusCode::UNAUTHORIZED,
        axum::Json(ErrorResponse {
            error: "Invalid or missing API key".to_string(),
        }),
    )
        .into_response()
}

// ============================================================================
// Admin Auth Middleware
// ============================================================================

// ============================================================================
// Tenant Scope Middleware
// ============================================================================

/// Attaches the tenant, application and workspace the headers name.
///
/// They are trusted: WHO may act as which tenant is the gateway's job (see
/// `enforce_trusted_gateway_boundary`). A name that cannot be read is refused.
/// Taken for absent, it would put one tenant's documents in the default tenant,
/// or open every workspace to a caller who named one.
async fn extract_tenant_scope(mut request: Request, next: Next) -> Response {
    let mut names = [None, None, None];
    for (name, header) in names
        .iter_mut()
        .zip(["x-tenant-id", "x-app-id", "x-workspace-id"])
    {
        let Some(value) = request.headers().get(header) else {
            continue;
        };
        let Ok(value) = value.to_str() else {
            let error = format!("the {header} header must be ASCII");
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        };
        *name = Some(value.to_string()).filter(|v| !v.is_empty());
    }
    let [tenant, app, workspace] = names;
    request.extensions_mut().insert(TenantScope {
        tenant_id: tenant.unwrap_or_else(|| "default_tenant".to_string()),
        app_id: app.unwrap_or_else(|| "default_app".to_string()),
        workspace_id: workspace
            .map(|w| w.trim().to_string())
            .filter(|w| !w.is_empty()),
    });

    next.run(request).await
}

// ============================================================================
// Main Application
// ============================================================================

const EMBEDDING_PREFIX: &str = "KUMBUKUMBU_RAG_EMBEDDING";

/// The variable a `KUMBUKUMBU_RAG_EMBEDDING_*` name was spelled as before the
/// shared selection, still read when the new one is unset.
fn legacy_embedding_var(var: &str) -> Option<&'static str> {
    match var.strip_prefix(EMBEDDING_PREFIX)? {
        "_MODEL_PATH" => Some("KUMBUKUMBU_EMBEDDING_MODEL_DIR"),
        "_MAX_SEQ_LENGTH" => Some("KUMBUKUMBU_EMBEDDING_MAX_SEQ"),
        "_BATCH_SIZE" => Some("KUMBUKUMBU_EMBEDDING_BATCH_SIZE"),
        _ => None,
    }
}

/// What to embed with: `None` for bag-of-words (asked BY NAME), else the
/// shared crate's [`Selection`] under `KUMBUKUMBU_RAG_EMBEDDING_*` — local
/// (default), openai, google, mistral, voyage and the self-hosted servers.
fn embedding_selection(
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<Selection>, kumbukumbu_rag_core::embeddings::EmbeddingError> {
    let named = lookup(&format!("{EMBEDDING_PREFIX}_PROVIDER"))
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if matches!(named.as_str(), "bow" | "bag_of_words" | "bagofwords") {
        return Ok(None);
    }
    let read = |var: &str| lookup(var).or_else(|| legacy_embedding_var(var).and_then(lookup));
    let mut selection = Selection::from_lookup(EMBEDDING_PREFIX, read)?;
    if selection.backend == EmbeddingBackend::Local
        && read(&format!("{EMBEDDING_PREFIX}_MODEL_PATH")).is_none()
    {
        // Try common locations
        let candidates = [std::path::PathBuf::from("./models/embedding")];
        if let Some(found) = candidates
            .iter()
            .find(|p| p.join("model.onnx").exists() && p.join("tokenizer.json").exists())
        {
            selection.local.model_dir = found.clone();
        }
    }
    Ok(Some(selection))
}

/// Build the configured embedding provider, or refuse to start.
fn create_embedder() -> Arc<dyn EmbeddingProvider> {
    // Use the deterministic bag-of-words embedder when tests run, or when an
    // operator explicitly requests it. Loading the ONNX model (a ~90 MB tensor
    // + ONNX-Runtime init) is slow/blocking and pointless for the router's
    // plumbing tests — it was making every test that builds the app hang the
    // test binary. `cfg!(test)` only affects the test build; the production
    // binary still loads ONNX.
    let selection = match embedding_selection(&|var| std::env::var(var).ok()) {
        Ok(Some(selection)) if !cfg!(test) => selection,
        Ok(_) => return Arc::new(BowEmbeddingProvider),
        Err(e) => panic!("EMBEDDINGS: {e}"),
    };

    // A hosted service gets the shared backoff on each HTTP request.
    let built = match selection.remote_config() {
        Ok(Some(remote)) => Ok(Arc::new(kumbukumbu_rag_core::OpenAIEmbeddingProvider::new(
            remote.with_retry(RetryConfig::default()),
        )) as Arc<dyn EmbeddingProvider>),
        Ok(None) => selection.build(),
        Err(e) => Err(e),
    };
    match built {
        Ok(provider) => {
            tracing::info!(
                provider = provider.name(),
                dims = provider.dims(),
                "Using embedding provider"
            );
            provider
        }
        Err(e) if selection.backend == EmbeddingBackend::Local => {
            // Refuse, unless the caller asked for bag-of-words BY NAME
            // (KUMBUKUMBU_RAG_EMBEDDING_PROVIDER=bow, handled above).
            //
            // Hashed word counts still return results, which is what would make
            // a silent fallback invisible: a literal phrase matches, a
            // paraphrase does not, and nothing says why.
            panic!(
                "EMBEDDINGS: the ONNX embedding model could not be loaded ({e}); \
                 refusing to start on the bag-of-words fallback, which hashes \
                 words into a vector and cannot match meaning. Point \
                 KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH at a directory holding \
                 model.onnx and tokenizer.json, choose a hosted or self-hosted \
                 provider with KUMBUKUMBU_RAG_EMBEDDING_PROVIDER, or set it to \
                 bow to accept lexical-only retrieval."
            );
        }
        Err(e) => panic!("EMBEDDINGS: {e}"),
    }
}

/// Build the application router with all routes, middleware, and shared state.
/// Startup guardrail against direct exposure of the raw engine (trusted-caller
/// model). The engine authenticates the CALLER with a
/// shared key and trusts the X-Tenant-Id/X-App-Id headers; enforcing WHO may
/// act as which tenant is the SaaS gateway's job. Correct behind the gateway
/// (or single-tenant), but a raw engine exposed directly as a shared
/// multi-tenant endpoint would let any valid key act on any tenant by changing
/// the header.
///
/// - `KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1` — assert a gateway (or single trusted
///   tenant) fronts the engine; silences the notice.
/// - `KUMBUKUMBU_RAG_REQUIRE_TRUSTED_GATEWAY=1` — fail startup unless asserted.
/// - production (`KUMBUKUMBU_RAG_ENVIRONMENT=production`) with neither — fail
///   closed automatically.
fn enforce_trusted_gateway_boundary() {
    if env_switch("KUMBUKUMBU_RAG_TRUSTED_GATEWAY") {
        return;
    }
    let msg = "the RAG engine authenticates the caller with a shared key and trusts \
               X-Tenant-Id/X-App-Id headers; multi-tenant access enforcement is the SaaS \
               gateway's job, NOT this engine. Do not expose it directly as a shared \
               multi-tenant endpoint. Set KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1 once a gateway \
               (or single trusted tenant) fronts it, or KUMBUKUMBU_RAG_REQUIRE_TRUSTED_GATEWAY=1 \
               to fail closed.";
    let is_production = std::env::var("KUMBUKUMBU_RAG_ENVIRONMENT")
        .map(|v| v.trim().eq_ignore_ascii_case("production"))
        .unwrap_or(false);
    if env_switch("KUMBUKUMBU_RAG_REQUIRE_TRUSTED_GATEWAY") || is_production {
        panic!("SECURITY: {msg} (refusing to start)");
    }
    tracing::warn!("⚠️  SECURITY: {msg}");
}

#[allow(dead_code)] // used by the test suite; the binary path uses build_app_with_store
fn build_app() -> Router {
    // In-memory store — used by the test suite and any caller that doesn't
    // configure a persistent backend.
    build_app_with_store(VectorStore::default())
}

/// Build the app around a pre-constructed vector store (in-memory or Qdrant).
fn build_app_with_store(store: VectorStore) -> Router {
    let embedder = create_embedder();
    build_app_with_store_and_embedder(store, embedder)
}

/// Same, with the embedding provider supplied.
///
/// Startup needs the provider BEFORE the router, to check every collection's
/// recorded recipe against it, and constructing a second one would load an ONNX
/// model twice.
fn build_app_with_store_and_embedder(
    store: VectorStore,
    embedder: Arc<dyn EmbeddingProvider>,
) -> Router {
    let api_key = std::env::var("KUMBUKUMBU_RAG_API_KEY").unwrap_or_default();
    let allow_insecure = env_switch("KUMBUKUMBU_RAG_ALLOW_INSECURE");

    // Trusted-caller model: fail-closed against direct raw exposure unless the
    // operator asserts a gateway (or single trusted tenant) fronts the engine.
    enforce_trusted_gateway_boundary();

    let hydration_complete = store.hydration_complete;

    let state = AppState {
        metrics: Arc::new(Metrics::default()),
        store: Arc::new(RwLock::new(store)),
        embedder,
        api_key,
        allow_insecure,
        reranker: create_reranker(),
        readiness: Arc::new(std::sync::Mutex::new(None)),
        write_sem: Arc::new(Semaphore::new(max_concurrent_writes())),
        hydration_ready: Arc::new(AtomicBool::new(hydration_complete)),
        doc_locks: Arc::new(std::sync::Mutex::new(HashMap::new())),
    };

    build_router(state)
}

/// The switch an operator sets to move every collection's recorded model
/// deliberately, after re-embedding.
///
/// An environment variable and not a config field: re-baselining is an action
/// taken once, not a setting to leave on.
const EMBEDDING_REBASELINE_VAR: &str = "KUMBUKUMBU_RAG_EMBEDDING_REBASELINE";

/// Build the durable manifest point for a collection, recipe included.
///
/// Rebuilt from the in-memory `Collection` rather than patched onto whatever is
/// stored, so one code path both CREATES the manifest a derived collection
/// never had and updates the one an API-created collection has. Every key a
/// manifest carries is represented in `Collection`, so nothing is lost.
fn collection_manifest_point(key: &str, col: &Collection) -> kumbukumbu_rag_core::Point {
    let mut cm = HashMap::new();
    cm.insert("_kind".to_string(), serde_json::json!(KIND_COLMETA));
    cm.insert("_collection".to_string(), serde_json::json!(col.name));
    cm.insert("_tenant_id".to_string(), serde_json::json!(col.tenant_id));
    cm.insert("_app_id".to_string(), serde_json::json!(col.app_id));
    cm.insert("_created_at".to_string(), serde_json::json!(col.created_at));
    if let Some(ref ws) = col.workspace_id {
        cm.insert("_workspace_id".to_string(), serde_json::json!(ws));
    }
    if let Some(ref recipe) = col.embedding_recipe {
        cm.insert("_embedding_recipe".to_string(), serde_json::json!(recipe));
    }
    kumbukumbu_rag_core::Point {
        id: kumbukumbu_rag_core::collection_manifest_point_id(key),
        vector: manifest_sentinel_vector(),
        payload: serde_json::to_value(&cm).ok(),
    }
}

/// Check every collection's recorded embedding recipe against the running
/// model, once, before the server serves anything.
///
/// WHY AT STARTUP, and once. This engine runs ONE embedding provider for the
/// whole process (`AppState::embedder`), so a model change affects every
/// collection at the same moment — there is no per-collection answer to give,
/// and nothing to re-check per request.
///
/// WHY REFUSING TO START. Vectors made by two recipes are not comparable: they
/// sit in different regions of the space, so a search returns the wrong
/// neighbours and NOTHING FAILS. Serving is the harmful outcome here, and this
/// engine already refuses to start on a half-restored view for the same reason
/// — see the hydration check in `make_vector_store`. An operator who meant it
/// sets `KUMBUKUMBU_RAG_EMBEDDING_REBASELINE`.
///
/// The decision itself is `space::decide` in `kumbukumbu-embeddings`; this keeps
/// the record.
///
/// `rebaseline` is passed in rather than read here: Rust's test threads share
/// one process environment, so a guard that read the variable itself could only
/// be tested by mutating state every other test can see.
async fn verify_embedding_recipes(store: &mut VectorStore, running: &str, rebaseline: bool) {
    let backend = store.backend.clone();

    // Decide first, persist after: the decisions borrow `collections`, and
    // writing them needs an await.
    let mut to_record: Vec<String> = Vec::new();
    let mut moved: Vec<(String, String)> = Vec::new();
    let mut refused: Vec<String> = Vec::new();

    for (key, col) in store.collections.iter() {
        match kumbukumbu_rag_core::space::decide(
            col.embedding_recipe.as_deref(),
            running,
            rebaseline,
        ) {
            Ok(SpaceVerdict::Matches) => {}
            Ok(SpaceVerdict::Adopt) => to_record.push(key.clone()),
            Ok(SpaceVerdict::Rebaseline { previous }) => moved.push((key.clone(), previous)),
            // `SpaceVerdict` is `#[non_exhaustive]`: the shared crate can learn
            // an outcome this build predates, and an unknown answer about
            // whether stored vectors are comparable is not permission to search
            // them.
            Ok(other) => refused.push(format!(
                "{}: the shared crate returned a verdict this build cannot act on ({other:?})",
                col.name
            )),
            Err(mismatch) => refused.push(format!("{}: {}", col.name, mismatch.explain())),
        }
    }

    if !refused.is_empty() {
        panic!(
            "EMBEDDING RECIPE: {} collection(s) were built with a different model than the one \
             running, and refusing to start beats serving searches that quietly return the wrong \
             neighbours. Re-embed them, or set {}=1 to adopt the running model and accept that \
             the stored vectors are stale.\n  {}",
            refused.len(),
            EMBEDDING_REBASELINE_VAR,
            refused.join("\n  ")
        );
    }

    for (key, previous) in moved {
        if let Some(col) = store.collections.get_mut(&key) {
            col.embedding_recipe = Some(running.to_string());
            let point = collection_manifest_point(&key, col);
            match backend.upsert_batch(vec![point]).await {
                Ok(()) => tracing::warn!(
                    collection = %col.name, from = %previous, to = %running,
                    "re-baselined embedding recipe because {} is set; the stored vectors were \
                     made by the previous model and are NOT comparable — re-embed them",
                    EMBEDDING_REBASELINE_VAR
                ),
                Err(e) => panic!(
                    "EMBEDDING RECIPE: could not persist the re-baseline for collection {}: {e}. \
                     Refusing to start rather than running with a record that says the old model.",
                    col.name
                ),
            }
        }
    }

    for key in to_record {
        if let Some(col) = store.collections.get_mut(&key) {
            col.embedding_recipe = Some(running.to_string());
            let point = collection_manifest_point(&key, col);
            match backend.upsert_batch(vec![point]).await {
                Ok(()) => tracing::info!(
                    collection = %col.name, recipe = %running,
                    "adopted the running embedding recipe for a collection that recorded none"
                ),
                // Not fatal: adopting is the permissive branch, and a collection
                // that had no record is no worse off than before. But say it,
                // because the guard cannot protect what it cannot write down.
                Err(e) => tracing::error!(
                    collection = %col.name, error = %e,
                    "could not record the embedding recipe; this collection stays unguarded \
                     until the write succeeds"
                ),
            }
        }
    }
}

/// Construct the configured vector backend. Uses the core's Qdrant-backed store
/// when ``KUMBUKUMBU_RAG_QDRANT_URL`` is set (API key from ``QDRANT_API_KEY``,
/// collection from ``KUMBUKUMBU_RAG_QDRANT_COLLECTION``); otherwise the
/// in-memory store. A production deployment that requested Qdrant but cannot
/// connect FAILS CLOSED rather than silently falling back to a non-durable
/// store — in-memory fallback on error is allowed only outside production (or
/// with ``KUMBUKUMBU_RAG_ALLOW_INMEMORY_STORE=1``).
///
/// `dim` is the running embedder's: it was the bag-of-words constant (384),
/// which only matched because the local model is 384 too, so every hosted
/// provider's first upsert failed with a dimension mismatch.
async fn make_vector_store(dim: usize) -> VectorStore {
    let url = std::env::var("KUMBUKUMBU_RAG_QDRANT_URL")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let url = match url {
        Some(u) => u,
        None => return VectorStore::in_memory(dim),
    };

    let collection = std::env::var("KUMBUKUMBU_RAG_QDRANT_COLLECTION")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "kumbukumbu_rag".to_string());
    let mut config =
        kumbukumbu_rag_core::QdrantVectorStoreConfig::new(url.clone(), collection, dim)
            .with_metric("cosine");
    if let Some(key) = std::env::var("QDRANT_API_KEY")
        .ok()
        .filter(|v| !v.trim().is_empty())
    {
        config = config.with_api_key(key);
    }

    match kumbukumbu_rag_core::QdrantVectorStore::new(config).await {
        Ok(backend) => {
            tracing::info!("Vector backend: Qdrant at {}", url);
            check_qdrant_versions(&backend).await;
            let mut store = VectorStore::with_backend(Box::new(backend), dim);
            // Restore durable bookkeeping from the persisted manifests + chunks
            // before serving. Incomplete restoration (truncated scroll /
            // HYDRATE_MAX) is an OPERATIONAL FAILURE, not a successful partial:
            // fail startup by default so we never serve on a half-restored view.
            let report = store.hydrate().await;
            if !report.complete {
                let allow_partial = env_switch("KUMBUKUMBU_RAG_ALLOW_PARTIAL_HYDRATION");
                if !allow_partial {
                    panic!(
                        "HYDRATION: restart reconstruction was INCOMPLETE ({}); refusing to \
                         start on a partially-restored view. Raise KUMBUKUMBU_RAG_HYDRATE_MAX \
                         so the full collection is scanned, fix backend connectivity, or set \
                         KUMBUKUMBU_RAG_ALLOW_PARTIAL_HYDRATION=1 to start anyway (readiness \
                         will report 503 until restoration is complete).",
                        report.reason.as_deref().unwrap_or("unknown reason"),
                    );
                }
                tracing::error!(
                    reason = ?report.reason,
                    "KUMBUKUMBU_RAG_ALLOW_PARTIAL_HYDRATION=1: starting on an INCOMPLETE restore; \
                     readiness will report 503 until resolved"
                );
                // hydration_complete stays false → readiness gated at 503.
            }
            store
        }
        Err(e) => {
            // Refuse, everywhere, unless somebody asked for the in-memory store
            // BY NAME.
            //
            // A guard that depends on a variable being set is a guard that is
            // off by default. Asking for Qdrant and silently not using it is
            // wrong in development too — the difference is only who notices.
            let allow_inmemory = env_switch("KUMBUKUMBU_RAG_ALLOW_INMEMORY_STORE");
            if !allow_inmemory {
                let hint = if url.contains(":6333") {
                    "\n\nThe URL ends in :6333, Qdrant's REST port. This client \
                     (qdrant-client, Rust) speaks gRPC only — use :6334."
                } else {
                    ""
                };
                panic!(
                    "DURABILITY: KUMBUKUMBU_RAG_QDRANT_URL is set to {url} but the \
                     Qdrant backend could not be initialised ({e}); refusing to \
                     start on a non-durable in-memory store that would answer as \
                     though it were Qdrant. Fix connectivity, or set \
                     KUMBUKUMBU_RAG_ALLOW_INMEMORY_STORE=1 to accept a store that \
                     keeps nothing across a restart.{hint}"
                );
            }
            tracing::warn!(
                "KUMBUKUMBU_RAG_ALLOW_INMEMORY_STORE=1: Qdrant unavailable ({e}); \
                 serving from an in-memory store. NOTHING IS PERSISTED."
            );
            VectorStore::in_memory(dim)
        }
    }
}

/// Wire all routes against a pre-built ``AppState``.  Extracted so tests can
/// inject a custom embedder / store and exercise the same router the binary
/// uses, instead of duplicating the routing wiring.
fn build_router(state: AppState) -> Router {
    // Public routes (no auth required)
    let public_routes = Router::new()
        .route("/health", get(health_handler))
        .route("/health/live", get(health_live_handler))
        .route("/health/ready", get(health_ready_handler))
        .route("/metrics", get(metrics_handler))
        .route("/info", get(info_handler));

    let ingest_limit = DefaultBodyLimit::max(max_ingest_body_bytes());

    // Protected routes (require API key when KUMBUKUMBU_RAG_API_KEY is set, plus tenant scoping)
    let protected_routes = Router::new()
        .route("/ingest", post(ingest_handler).layer(ingest_limit))
        .route(
            "/ingest/batch",
            post(ingest_batch_handler).layer(ingest_limit),
        )
        .route("/search", post(search_handler))
        .route("/search/{collection}", post(search_collection_handler))
        .route("/documents", get(list_documents_handler))
        .route("/documents", post(upsert_document_handler))
        .route("/documents/{id}", get(get_document_handler))
        .route("/documents/{id}", delete(delete_document_handler))
        .route("/collections", get(list_collections_handler))
        .route("/collections", post(create_collection_handler))
        .route("/collections/{name}", get(get_collection_handler))
        .route("/collections/{name}", delete(delete_collection_handler))
        .route("/admin/reset", post(admin_reset_handler))
        .route("/admin/tenant-reset", post(admin_tenant_reset_handler))
        .layer(middleware::from_fn(extract_tenant_scope))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_api_key,
        ));

    public_routes.merge(protected_routes).with_state(state)
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    // Validate authentication configuration at startup (trusted-caller model).
    let shared_key_set = std::env::var("KUMBUKUMBU_RAG_API_KEY")
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    let allow_insecure = env_switch("KUMBUKUMBU_RAG_ALLOW_INSECURE");

    if shared_key_set {
        tracing::info!(
            "API key authentication enabled (KUMBUKUMBU_RAG_API_KEY). Tenant/app come from the \
             X-Tenant-Id / X-App-Id headers (trusted) — enforcing WHO may act as which tenant \
             is the SaaS gateway's job; the engine provides native per-tenant DATA isolation."
        );
    } else if allow_insecure {
        tracing::warn!(
            "KUMBUKUMBU_RAG_API_KEY is not set and KUMBUKUMBU_RAG_ALLOW_INSECURE=true — running \
             WITHOUT authentication (development mode only, DO NOT use in production)"
        );
    } else {
        tracing::error!(
            "No authentication is configured. Protected endpoints will return 503. \
             Set KUMBUKUMBU_RAG_API_KEY, or KUMBUKUMBU_RAG_ALLOW_INSECURE=true for development."
        );
    }

    // Bind host/port. Canonical env vars are BIND_HOST and PORT (what Compose
    // sets); the KUMBUKUMBU_RAG_HOST / KUMBUKUMBU_RAG_PORT prefixed aliases are
    // ALSO honoured for deployments that use the product-prefixed scheme. The
    // default port is 8000 — the port every Dockerfile EXPOSE / Compose publish
    // + health check targets — so a container that sets neither still matches.
    let host = std::env::var("BIND_HOST")
        .or_else(|_| std::env::var("KUMBUKUMBU_RAG_HOST"))
        .unwrap_or_else(|_| "0.0.0.0".to_string());
    let port = std::env::var("PORT")
        .or_else(|_| std::env::var("KUMBUKUMBU_RAG_PORT"))
        .ok()
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(8000);

    // Construct the vector backend: the core's Qdrant-backed store when
    // KUMBUKUMBU_RAG_QDRANT_URL is set, else the in-memory store.
    let embedder = create_embedder();
    let _ = MANIFEST_DIMENSION.set(embedder.dims());
    let mut store = make_vector_store(embedder.dims()).await;

    // Before serving: every collection's recorded embedding recipe against the
    // model actually running. One provider serves the whole process, so this is
    // one check, here, and not a per-request one.
    verify_embedding_recipes(
        &mut store,
        embedder.name(),
        env_switch(EMBEDDING_REBASELINE_VAR),
    )
    .await;

    let app = build_app_with_store_and_embedder(store, embedder);

    let addr: SocketAddr = format!("{}:{}", host, port)
        .parse()
        .expect("Invalid host:port configuration");

    tracing::info!("Server starting on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("Failed to bind to address");

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await
    .expect("Server error");
}

// ============================================================================
// Health Check Handlers
// ============================================================================

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let uptime = state
        .metrics
        .start_time
        .elapsed()
        .unwrap_or_default()
        .as_secs();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let qdrant = QDRANT_VERSIONS.get().cloned();
    let drift = qdrant.as_ref().is_some_and(|q| !q.compatible);
    Json(HealthResponse {
        status: if drift { "degraded" } else { "healthy" }.to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        uptime_seconds: uptime,
        timestamp,
        qdrant,
    })
}

async fn health_live_handler() -> Json<LivenessResponse> {
    Json(LivenessResponse { live: true })
}

/// Readiness = the process AND its required dependencies (vector backend,
/// embedding provider) are usable. Returns 503 when a required dependency is
/// unavailable, so an orchestrator stops routing traffic to a node whose Qdrant
/// is dead. Liveness (`/health/live`) stays independent and always 200.
///
/// The backend probe is bounded by a timeout and the result is cached briefly
/// (TTL) so frequent polls don't turn into backend traffic.
async fn health_ready_handler(
    State(state): State<AppState>,
) -> (StatusCode, Json<ReadinessResponse>) {
    let ttl = std::time::Duration::from_millis(env_u64("KUMBUKUMBU_RAG_READINESS_TTL_MS", 3000));

    // Hydration is a stable, in-process fact — always reflected, even on a
    // cached verdict, so a half-restored node is never reported ready.
    let hydration_ok = state.hydration_ready.load(Ordering::Relaxed);

    // Serve a fresh cached verdict without touching the backend.
    if let Ok(guard) = state.readiness.lock() {
        if let Some((taken_at, store_embed_ready)) = *guard {
            if taken_at.elapsed() < ttl {
                let ready = store_embed_ready && hydration_ok;
                return readiness_response(
                    store_embed_ready,
                    store_embed_ready,
                    hydration_ok,
                    ready,
                );
            }
        }
    }

    // Clone the backend handle out of a SHORT metadata read-lock, then probe
    // it without holding the metadata lock (and without any backend lock — the
    // backend is internally concurrency-safe).
    let backend = { state.store.read().await.backend.clone() };
    let timeout =
        std::time::Duration::from_millis(env_u64("KUMBUKUMBU_RAG_READINESS_TIMEOUT_MS", 2000));
    let probe = tokio::time::timeout(timeout, async move { backend.health().await }).await;
    let store_ok = matches!(probe, Ok(Ok(())));
    if let Err(_elapsed) = &probe {
        tracing::warn!("readiness: vector backend health probe timed out");
    }

    // Embedding provider is in-process; readiness = it advertises a dimension.
    let embed_ok = state.embedder.dims() > 0;
    let store_embed_ready = store_ok && embed_ok;
    let ready = store_embed_ready && hydration_ok;

    if let Ok(mut guard) = state.readiness.lock() {
        *guard = Some((std::time::Instant::now(), store_embed_ready));
    }

    readiness_response(store_ok, embed_ok, hydration_ok, ready)
}

fn readiness_response(
    store_ok: bool,
    embed_ok: bool,
    hydration_ok: bool,
    ready: bool,
) -> (StatusCode, Json<ReadinessResponse>) {
    let mut checks = HashMap::new();
    checks.insert("store".to_string(), store_ok);
    checks.insert("embedder".to_string(), embed_ok);
    checks.insert("hydration".to_string(), hydration_ok);
    let code = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (code, Json(ReadinessResponse { ready, checks }))
}

async fn metrics_handler(State(state): State<AppState>) -> String {
    let search_count = state.metrics.search_count.load(Ordering::Relaxed);
    let total_latency_us = state
        .metrics
        .total_search_latency_us
        .load(Ordering::Relaxed);
    let avg_latency = if search_count > 0 {
        (total_latency_us as f64 / 1000.0) / search_count as f64
    } else {
        0.0
    };

    format!(
        "# Kumbukumbu RAG Metrics\n\
        kumbukumbu_documents_ingested{{}} {}\n\
        kumbukumbu_chunks_total{{}} {}\n\
        kumbukumbu_search_count{{}} {}\n\
        kumbukumbu_search_latency_ms{{}} {:.2}\n",
        state.metrics.ingested_documents.load(Ordering::Relaxed),
        state.metrics.total_chunks.load(Ordering::Relaxed),
        search_count,
        avg_latency
    )
}

async fn info_handler() -> Json<InfoResponse> {
    Json(InfoResponse {
        name: "kumbukumbu-rag-server".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    })
}

// ============================================================================
// Ingestion Handlers
// ============================================================================

async fn ingest_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    IngestBody(request): IngestBody,
) -> (StatusCode, Json<IngestResponse>) {
    // Reject oversized / malformed requests BEFORE any expensive chunking or
    // embedding (413 too-large / 422 invalid).
    if let Some((code, message)) = validate_ingest(&request) {
        return ingest_refused(code, message);
    }

    let docs_count = request.documents.len();
    let request = last_of_each_id(request);

    // Phase 1: chunk all documents and collect texts for embedding (no lock held)
    struct ChunkInfo {
        doc_input_idx: usize,
        /// 0-based index of this chunk WITHIN its document — feeds the stable,
        /// restart-safe point ID (`stable_point_id(doc_key, chunk_index)`).
        chunk_index: usize,
        chunk_text: String,
    }
    let mut all_chunks: Vec<ChunkInfo> = Vec::new();
    for (idx, doc_input) in request.documents.iter().enumerate() {
        let chunks = chunk_text(&doc_input.text, request.chunk_size, request.overlap);
        for (chunk_index, chunk) in chunks.into_iter().enumerate() {
            all_chunks.push(ChunkInfo {
                doc_input_idx: idx,
                chunk_index,
                chunk_text: chunk,
            });
        }
    }

    let total_chunks = all_chunks.len();

    // Phase 2: embed in BOUNDED batches. Cloning one batch of texts at a time
    // (not a second full-corpus text vector) keeps peak memory bounded.
    let batch_size = embed_batch_size();
    let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(total_chunks);
    for batch in all_chunks.chunks(batch_size) {
        let texts: Vec<String> = batch.iter().map(|c| c.chunk_text.clone()).collect();
        match state.embedder.embed_for(&texts, Purpose::Document).await {
            Ok(mut e) => embeddings.append(&mut e),
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(IngestResponse {
                        success: false,
                        message: format!("Embedding failed: {e}"),
                        documents_processed: 0,
                        chunks_created: 0,
                    }),
                );
            }
        }
    }

    // ── Phase 3: VERSIONED staging. Per document, derive a content version
    // (hash of its ordered chunks). Point IDs are version-qualified, so a
    // content change yields IDs DISJOINT from the currently-published version —
    // the new version is written and published before the old one is GC'd, and
    // a transient error never deletes a reused/published id.
    let now = now_rfc3339();
    struct StagedChunk {
        vid: u64,
        /// Its document in the request, and its chunk in `all_chunks`.
        doc_idx: usize,
        chunk: usize,
    }
    struct StagedDoc {
        doc_scoped_key: String,
        doc: Document,
        collection: Option<String>,
        /// Ordered chunk ids for the manifest (published set).
        chunk_ids: Vec<u64>,
    }

    // Group chunk indices by document (they are contiguous per document).
    let mut per_doc_chunk_idxs: Vec<Vec<usize>> = vec![Vec::new(); request.documents.len()];
    for (i, c) in all_chunks.iter().enumerate() {
        per_doc_chunk_idxs[c.doc_input_idx].push(i);
    }

    let mut staged_docs: Vec<StagedDoc> = Vec::with_capacity(request.documents.len());
    let mut staged_chunks: Vec<StagedChunk> = Vec::with_capacity(all_chunks.len());
    for (doc_idx, doc_input) in request.documents.iter().enumerate() {
        let domain = doc_input.domain.clone().or_else(|| request.domain.clone());
        let collection = doc_input
            .collection
            .clone()
            .or_else(|| request.collection.clone());
        let doc_scoped_key = scoped_key(&scope, &doc_input.id);

        let idxs = &per_doc_chunk_idxs[doc_idx];
        let ordered_texts: Vec<String> = idxs
            .iter()
            .map(|&i| all_chunks[i].chunk_text.clone())
            .collect();
        let version = kumbukumbu_rag_core::content_version(&ordered_texts);

        let mut chunk_ids: Vec<u64> = Vec::with_capacity(idxs.len());
        for &i in idxs {
            let chunk_info = &all_chunks[i];
            let vid = kumbukumbu_rag_core::stable_point_id(
                &doc_scoped_key,
                &version,
                chunk_info.chunk_index,
            );
            chunk_ids.push(vid);
            staged_chunks.push(StagedChunk {
                vid,
                doc_idx,
                chunk: i,
            });
        }

        staged_docs.push(StagedDoc {
            doc_scoped_key: doc_scoped_key.clone(),
            doc: Document {
                id: doc_input.id.clone(),
                text: doc_input.text.clone(),
                metadata: doc_input.metadata.clone(),
                tenant_id: scope.tenant_id.clone(),
                app_id: scope.app_id.clone(),
                workspace_id: scope.workspace_id.clone(),
                domain,
                collection: collection.clone(),
                version: Some(version),
                created_at: None, // filled from prev/now below
                updated_at: Some(now.clone()),
            },
            collection,
            chunk_ids,
        });
    }

    let new_set: std::collections::HashSet<u64> = staged_chunks.iter().map(|c| c.vid).collect();

    // Fill created_at from any prior version (preserved across re-ingests) under
    // a SHORT read lock. The published-vids snapshot is taken later, INSIDE the
    // per-doc lock, so concurrent same-doc ingests observe each other's commits.
    let staged_docs = {
        let store = state.store.read().await;
        for sd in staged_docs.iter_mut() {
            sd.doc.created_at = store
                .documents
                .get(&sd.doc_scoped_key)
                .and_then(|d| d.created_at.clone())
                .or_else(|| Some(now.clone()));
        }
        staged_docs
    };
    let backend = { state.store.read().await.backend.clone() };

    // From here on, even if the client leaves.
    to_the_end(async move {
    // Serialize the stage → publish → GC section per document so two concurrent
    // ingests of the SAME doc cannot publish out of order (last publish wins);
    // different docs proceed concurrently. Held until the function returns.
    let doc_keys: Vec<String> = staged_docs
        .iter()
        .map(|d| d.doc_scoped_key.clone())
        .collect();
    let _publish_locks = lock_doc_keys(&state, &doc_keys).await;

    // Snapshot the currently-published vids INSIDE the lock (CAS: act on the set
    // visible at publish time, not a stale pre-lock read).
    let published_vids: std::collections::HashSet<u64> = {
        let store = state.store.read().await;
        let mut published = std::collections::HashSet::new();
        for sd in &staged_docs {
            if let Some(vids) = store.doc_to_vectors.get(&sd.doc_scoped_key) {
                published.extend(vids.iter().copied());
            }
        }
        published
    };

    // IDs that are NEW and NOT part of the currently-published version — the
    // ONLY ids safe to delete if a pre-publish step fails.
    let disposable_on_failure: Vec<u64> = new_set
        .iter()
        .copied()
        .filter(|v| !published_vids.contains(v))
        .collect();
    // Previously-published ids the new version does NOT reuse — superseded, to be
    // tombstoned (`_published=false`) then GC'd.
    let supersede: Vec<u64> = published_vids
        .iter()
        .copied()
        .filter(|v| !new_set.contains(v))
        .collect();

    // ── Phase 4: write the new version's chunk points STAGED (`_published=false`,
    // stamped by build_chunk_payload). No metadata lock; bounded by the write
    // semaphore. On failure, delete ONLY the not-yet-published ids.
    {
        // A batch at a time, built as it is sent: a point holds its chunk's text,
        // its vector and a copy of its document's metadata.
        let mut vectors = embeddings.into_iter();
        let mut written = 0usize;
        let mut outcome = Ok(());
        for batch in staged_chunks.chunks(batch_size) {
            let points = batch
                .iter()
                .zip(vectors.by_ref())
                .map(|(staged, vector)| {
                    let input = &request.documents[staged.doc_idx];
                    let doc = &staged_docs[staged.doc_idx].doc;
                    kumbukumbu_rag_core::Point {
                        id: staged.vid,
                        vector,
                        payload: build_chunk_payload(
                            &input.metadata,
                            &input.id,
                            &scope,
                            &all_chunks[staged.chunk].chunk_text,
                            doc.version.as_deref().unwrap_or_default(),
                            &doc.domain,
                            &doc.collection,
                        ),
                    }
                })
                .collect();
            written += batch.len();
            outcome = sem_upsert(&state, &backend, points).await;
            if outcome.is_err() {
                break;
            }
        }
        if let Err(e) = outcome {
            tracing::error!(error = %e, "ingest: new-version chunk upsert failed; previously-published version left intact");
            let _ = sem_delete(&state, &backend, disposable_on_failure.clone()).await;
            // Unchanged text reuses its published ids, and staging just hid those.
            let hidden: Vec<u64> = staged_chunks[..written]
                .iter()
                .map(|c| c.vid)
                .filter(|vid| published_vids.contains(vid))
                .collect();
            let _ = sem_set_payload(
                &state,
                &backend,
                hidden,
                serde_json::json!({"_published": true}),
            )
            .await;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(IngestResponse {
                    success: false,
                    message: format!("Vector upsert failed: {e}"),
                    documents_processed: 0,
                    chunks_created: 0,
                }),
            );
        }
    }

    // ── Phase 4b: PUBLISH under the per-doc lock. The old generation is
    // TOMBSTONED BEFORE the new one is published so search can NEVER observe the
    // old AND new generations as published simultaneously. This
    // opens a brief, bounded window where the document is absent from search
    // (old tombstoned, new not yet published) — an accepted short availability
    // gap in exchange for never exposing a mixed old+new view. All three steps
    // run atomically under the per-doc lock (single-process; cross-replica
    // coordination is out of scope — see AppState::doc_locks). Order:
    //   (a) mark superseded old chunks `_published=false` → durable tombstone;
    //   (b) mark new chunks `_published=true`            → they become searchable;
    //   (c) refresh each doc's authoritative manifest.
    // Search correctness no longer depends on GC (Phase 6) succeeding — the
    // `_published=false` marker is the tombstone; GC is cleanup.
    {
        let new_ids: Vec<u64> = new_set.iter().copied().collect();
        // (a) tombstone superseded old chunks FIRST. On failure the old version
        // is still published (unchanged) → prior version intact; drop staged new.
        if let Err(e) = sem_set_payload(
            &state,
            &backend,
            supersede.clone(),
            serde_json::json!({"_published": false}),
        )
        .await
        {
            tracing::error!(error = %e, "ingest: tombstoning superseded chunks failed; aborting with prior version intact");
            let _ = sem_delete(&state, &backend, disposable_on_failure.clone()).await;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(IngestResponse {
                    success: false,
                    message: format!("Publish (supersede) failed: {e}"),
                    documents_processed: 0,
                    chunks_created: 0,
                }),
            );
        }
        // (b) publish the new version. On failure the old set is already
        // tombstoned (invisible) → restore the prior version, then drop new.
        if let Err(e) = sem_set_payload(
            &state,
            &backend,
            new_ids,
            serde_json::json!({"_published": true}),
        )
        .await
        {
            tracing::error!(error = %e, "ingest: publish (mark new chunks) failed; restoring prior version");
            let _ = sem_set_payload(
                &state,
                &backend,
                supersede.clone(),
                serde_json::json!({"_published": true}),
            )
            .await;
            let _ = sem_delete(&state, &backend, disposable_on_failure.clone()).await;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(IngestResponse {
                    success: false,
                    message: format!("Publish failed: {e}"),
                    documents_processed: 0,
                    chunks_created: 0,
                }),
            );
        }
        // (c) refresh the manifests — the durable record of the published set.
        let manifests: Vec<kumbukumbu_rag_core::Point> = staged_docs
            .iter()
            .map(|sd| build_doc_manifest(&sd.doc, &sd.chunk_ids))
            .collect();
        if let Err(e) = sem_upsert(&state, &backend, manifests).await {
            tracing::error!(error = %e, "ingest: manifest publish failed; restoring prior version");
            // Best-effort rollback: drop the new chunks FIRST, THEN un-tombstone
            // the prior version, so even this error path never briefly exposes old
            // AND new as published simultaneously. If it fails too,
            // hydrate() reconciles on restart (the manifest still points to old).
            let _ = sem_delete(&state, &backend, disposable_on_failure.clone()).await;
            let _ = sem_set_payload(
                &state,
                &backend,
                supersede.clone(),
                serde_json::json!({"_published": true}),
            )
            .await;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(IngestResponse {
                    success: false,
                    message: format!("Manifest publish failed: {e}"),
                    documents_processed: 0,
                    chunks_created: 0,
                }),
            );
        }
    }

    // ── Phase 5: commit in-memory metadata under a SHORT write lock (no remote
    // I/O held). Compute orphans (prev version's ids no longer referenced) and
    // drain any previously-deferred GC.
    let orphan_vids: Vec<u64> = {
        let mut store = state.store.write().await;
        let mut orphans = std::mem::take(&mut store.pending_gc);

        for staged in &staged_docs {
            let old = store.take_vectors_for_doc(&staged.doc_scoped_key);
            for vid in old {
                if !new_set.contains(&vid) {
                    orphans.push(vid);
                }
            }
            let prev_doc = store
                .documents
                .insert(staged.doc_scoped_key.clone(), DocEntry::from(&staged.doc));

            let prev_col = prev_doc.as_ref().and_then(|d| d.collection.as_ref());
            let new_col = staged.collection.as_ref();
            if prev_col != new_col {
                if let Some(old_col_name) = prev_col {
                    if let Some(col) = store.collections.get_mut(&scoped_key(&scope, old_col_name))
                    {
                        col.document_count = col.document_count.saturating_sub(1);
                    }
                }
                if let Some(col_name) = new_col {
                    register_collection_write(&mut store, &scope, col_name, state.embedder.name());
                }
            }
        }

        for staged in &staged_docs {
            store
                .doc_to_vectors
                .insert(staged.doc_scoped_key.clone(), staged.chunk_ids.clone());
        }
        // A newly-published id must never also be treated as an orphan.
        orphans.retain(|v| !new_set.contains(v));
        orphans
    };

    // ── Phase 6: GC the previous version's now-unreferenced chunks (unlocked,
    // bounded). A failure is NOT discarded: it is logged and re-queued in
    // pending_gc for retry on the next publish, so stale vectors never silently
    // remain searchable.
    if !orphan_vids.is_empty() {
        if let Err(e) = sem_delete(&state, &backend, orphan_vids.clone()).await {
            tracing::warn!(error = %e, count = orphan_vids.len(),
                "ingest: orphan GC failed; deferring to pending_gc for retry");
            state.store.write().await.pending_gc.extend(orphan_vids);
        }
    }

    state
        .metrics
        .ingested_documents
        .fetch_add(docs_count, Ordering::Relaxed);
    state
        .metrics
        .total_chunks
        .fetch_add(total_chunks, Ordering::Relaxed);

    (
        StatusCode::CREATED,
        Json(IngestResponse {
            success: true,
            message: "Documents ingested successfully".to_string(),
            documents_processed: docs_count,
            chunks_created: total_chunks,
        }),
    )
    })
    .await
}

async fn ingest_batch_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    IngestBody(request): IngestBody,
) -> (StatusCode, Json<IngestResponse>) {
    // Same as single ingest for simplicity
    ingest_handler(State(state), Extension(scope), IngestBody(request)).await
}

// ============================================================================
// Search Handlers
// ============================================================================

/// How many characters of its passage a search result carries; 0 is all of them.
/// The default is the largest chunk an ingest may ask for, so every ingested
/// passage is whole, while a document stored in one piece by `POST /documents`
/// does not come back entire with each search that finds it.
fn search_text_chars() -> usize {
    match env_usize("KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS", max_chunk_size_limit()) {
        0 => usize::MAX,
        chars => chars,
    }
}

/// Filtered search candidate carrying the FULL chunk text. Reranking scores
/// the whole chunk; the response carries `search_text_chars` of it.
struct SearchCandidate {
    doc_id: String,
    score: f32,
    text: String,
    metadata: HashMap<String, serde_json::Value>,
}

impl SearchCandidate {
    fn into_search_result(self) -> SearchResult {
        SearchResult {
            id: self.doc_id,
            score: self.score,
            text: truncate_text(&self.text, search_text_chars()),
            metadata: self.metadata,
        }
    }
}

/// Build search candidates from already-scoped backend results. Scope/threshold
/// filtering happened server-side; here we only reconstruct the chunk text and
/// user metadata from the DURABLE payload (`_text` / `_doc_id` / non-`_` keys),
/// which is what makes results usable after a restart. When no reranker is
/// configured, `cap_to_k` stops at `k` (reranking re-scores the full pool).
fn build_candidates(
    raw: Vec<kumbukumbu_rag_core::ScoredResult>,
    k: usize,
    cap_to_k: bool,
) -> Vec<SearchCandidate> {
    let mut out = Vec::new();
    for r in raw {
        let payload = r.payload.as_ref();
        let get_str = |key: &str| {
            payload
                .and_then(|p| p.get(key))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        };
        let doc_id = get_str("_doc_id").unwrap_or_default();
        // FULL chunk text from the durable payload (reranking needs the whole
        // chunk; the response text is truncated at assembly time).
        let text = get_str("_text").unwrap_or_default();
        let mut metadata: HashMap<String, serde_json::Value> = HashMap::new();
        if let Some(obj) = payload.and_then(|p| p.as_object()) {
            for (mk, mv) in obj {
                if !mk.starts_with('_') {
                    metadata.insert(mk.clone(), mv.clone());
                }
            }
        }
        out.push(SearchCandidate {
            doc_id,
            score: r.score,
            text,
            metadata,
        });
        if cap_to_k && out.len() >= k {
            break;
        }
    }
    out
}

/// Reranker handle shared by the search handlers.
type SharedReranker = Arc<dyn kumbukumbu_rag_core::retrieval::Reranker>;

/// Resolve the reranker for a request: `Ok(None)` when reranking was not
/// requested, `Ok(Some(_))` when requested and configured, `Err(501)` when
/// requested but no reranker is configured (fail closed — paying callers must
/// not silently get un-reranked results).
fn resolve_reranker(
    state: &AppState,
    request: &SearchRequest,
) -> Result<Option<SharedReranker>, (StatusCode, Json<SearchResponse>)> {
    if !request.rerank {
        return Ok(None);
    }
    match &state.reranker {
        Some(r) => Ok(Some(r.clone())),
        None => {
            tracing::warn!(
                "rerank=true requested but no reranker is configured; \
                 set {RERANK_PROVIDER_ENV}=local (baked ONNX cross-encoder) or \
                 {RERANK_PROVIDER_ENV}=remote + {RERANK_API_URL_ENV} to enable reranking"
            );
            Err(search_failed(
                StatusCode::NOT_IMPLEMENTED,
                request.query.clone(),
                "reranking was asked for, but this server has no reranker",
            ))
        }
    }
}

/// Rerank the filtered candidates and keep the top `k`.
///
/// Both backends are blocking (`reqwest::blocking` for remote — it panics
/// inside tokio — and CPU-bound ONNX inference for local), so the rerank is
/// hopped to the blocking pool. Callers must NOT hold the store lock across
/// this await.
async fn apply_rerank(
    reranker: SharedReranker,
    query: String,
    candidates: Vec<SearchCandidate>,
    k: usize,
) -> Result<Vec<SearchResult>, ()> {
    // Candidate index rides in ScoredResult.id so the reranked order can be
    // mapped back to the candidates.
    let scored: Vec<kumbukumbu_rag_core::ScoredResult> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| kumbukumbu_rag_core::ScoredResult {
            id: i as u64,
            score: c.score,
            payload: Some(serde_json::json!({ "text": c.text })),
        })
        .collect();

    let reranked = tokio::task::spawn_blocking(move || reranker.try_rerank(&query, scored))
        .await
        .map_err(|e| tracing::error!(error = %e, "rerank task panicked or was cancelled"))?
        .map_err(|e| tracing::error!(error = %e, "reranking failed"))?;

    let mut candidates: Vec<Option<SearchCandidate>> = candidates.into_iter().map(Some).collect();
    Ok(reranked
        .into_iter()
        .take(k)
        .filter_map(|r| {
            let mut c = candidates.get_mut(r.id as usize)?.take()?;
            c.score = r.score;
            Some(c.into_search_result())
        })
        .collect())
}

async fn search_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Json(request): Json<SearchRequest>,
) -> (StatusCode, Json<SearchResponse>) {
    let start = std::time::Instant::now();

    // Fail closed BEFORE any work when reranking is requested but unavailable.
    let reranker = match resolve_reranker(&state, &request) {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    // Embed query outside the lock
    let query_embedding = match state
        .embedder
        .embed_for(std::slice::from_ref(&request.query), Purpose::Query)
        .await
    {
        Ok(mut e) if !e.is_empty() => e.remove(0),
        Ok(_) => {
            return search_failed(
                StatusCode::INTERNAL_SERVER_ERROR,
                request.query,
                "the query could not be embedded",
            )
        }
        Err(_) => {
            return search_failed(
                StatusCode::INTERNAL_SERVER_ERROR,
                request.query,
                "the query could not be embedded",
            )
        }
    };

    // Scope filter applied SERVER-SIDE: tenant/app/workspace/domain
    // are enforced BEFORE top-k, so other tenants can't crowd out valid results.
    let filter = kumbukumbu_rag_core::ScopeFilter {
        tenant_id: Some(scope.tenant_id.clone()),
        app_id: Some(scope.app_id.clone()),
        workspace_id: scope.workspace_id.clone(),
        domain: request.domain.clone(),
        collection: None,
        // Only chunk points are searchable; authoritative manifests are excluded.
        kind: Some(KIND_CHUNK.to_string()),
        // Only the CURRENTLY-PUBLISHED version: staged (pre-publish) and
        // superseded (post-publish tombstone) chunks are `_published=false` and
        // excluded server-side BEFORE top-k.
        published: Some(true),
    };

    let candidates: Vec<SearchCandidate> = {
        // Clone the backend handle out of a SHORT metadata read-lock; the remote
        // search runs WITHOUT any backend lock (the backend is concurrency-safe).
        let (backend, dim) = {
            let store = state.store.read().await;
            (store.backend.clone(), store.dim)
        };

        if dim > 0 {
            // Filtering is server-side now, so fetch k directly (over-fetch only
            // for rerank candidate quality when a reranker is configured).
            let fetch_k = if reranker.is_some() {
                request.k.saturating_mul(3)
            } else {
                request.k
            };
            let raw = match backend
                .search_scoped(&query_embedding, fetch_k, request.threshold, &filter)
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!(error = %e, "vector backend search failed");
                    return search_failed(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        request.query,
                        "the vector store could not be searched",
                    );
                }
            };
            build_candidates(raw, request.k, reranker.is_none())
        } else {
            Vec::new()
        }
    }; // no lock held across apply_rerank

    let (mut results, reranked) = match reranker {
        Some(rr) => match apply_rerank(rr, request.query.clone(), candidates, request.k).await {
            Ok(res) => (res, true),
            Err(()) => {
                return search_failed(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    request.query,
                    "the reranker failed",
                )
            }
        },
        None => (
            candidates
                .into_iter()
                .map(SearchCandidate::into_search_result)
                .collect(),
            false,
        ),
    };

    if !reranked {
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(request.k);
    }

    let latency = start.elapsed().as_secs_f64() * 1000.0;

    state.metrics.search_count.fetch_add(1, Ordering::Relaxed);
    state
        .metrics
        .total_search_latency_us
        .fetch_add((latency * 1000.0) as u64, Ordering::Relaxed);

    (
        StatusCode::OK,
        Json(SearchResponse {
            query: request.query,
            results,
            latency_ms: latency,
            reranked,
            error: None,
        }),
    )
}

async fn search_collection_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Path(collection): Path<String>,
    Json(request): Json<SearchRequest>,
) -> (StatusCode, Json<SearchResponse>) {
    let start = std::time::Instant::now();

    // Fail closed BEFORE any work when reranking is requested but unavailable.
    let reranker = match resolve_reranker(&state, &request) {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    let query_embedding = match state
        .embedder
        .embed_for(std::slice::from_ref(&request.query), Purpose::Query)
        .await
    {
        Ok(mut e) if !e.is_empty() => e.remove(0),
        Ok(_) | Err(_) => {
            return search_failed(
                StatusCode::INTERNAL_SERVER_ERROR,
                request.query,
                "the query could not be embedded",
            )
        }
    };

    // Server-side scope filter INCLUDING the collection.
    let filter = kumbukumbu_rag_core::ScopeFilter {
        tenant_id: Some(scope.tenant_id.clone()),
        app_id: Some(scope.app_id.clone()),
        workspace_id: scope.workspace_id.clone(),
        domain: request.domain.clone(),
        collection: Some(collection.clone()),
        kind: Some(KIND_CHUNK.to_string()),
        // Currently-published version only (see search_handler).
        published: Some(true),
    };

    let candidates: Vec<SearchCandidate> = {
        let (backend, dim) = {
            let store = state.store.read().await;
            (store.backend.clone(), store.dim)
        };

        if dim > 0 {
            let fetch_k = if reranker.is_some() {
                request.k.saturating_mul(3)
            } else {
                request.k
            };
            let raw = match backend
                .search_scoped(&query_embedding, fetch_k, request.threshold, &filter)
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!(error = %e, collection = %collection, "vector backend search failed");
                    return search_failed(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        request.query,
                        "the vector store could not be searched",
                    );
                }
            };
            build_candidates(raw, request.k, reranker.is_none())
        } else {
            Vec::new()
        }
    }; // no lock held across apply_rerank

    let (mut results, reranked) = match reranker {
        Some(rr) => match apply_rerank(rr, request.query.clone(), candidates, request.k).await {
            Ok(res) => (res, true),
            Err(()) => {
                return search_failed(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    request.query,
                    "the reranker failed",
                )
            }
        },
        None => (
            candidates
                .into_iter()
                .map(SearchCandidate::into_search_result)
                .collect(),
            false,
        ),
    };

    if !reranked {
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(request.k);
    }

    let latency = start.elapsed().as_secs_f64() * 1000.0;

    state.metrics.search_count.fetch_add(1, Ordering::Relaxed);
    state
        .metrics
        .total_search_latency_us
        .fetch_add((latency * 1000.0) as u64, Ordering::Relaxed);

    (
        StatusCode::OK,
        Json(SearchResponse {
            query: request.query,
            results,
            latency_ms: latency,
            reranked,
            error: None,
        }),
    )
}

// ============================================================================
// Document Handlers
// ============================================================================

async fn list_documents_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Query(q): Query<ListDocumentsQuery>,
) -> Response {
    let limit = q.limit.unwrap_or(50);
    let offset = q.offset.unwrap_or(0);

    // Choose the page from what is in memory, then read only its documents,
    // with no lock held.
    let (backend, total, page) = {
        let store = state.store.read().await;
        let mut keys: Vec<(&str, &str)> = store
            .documents
            .iter()
            .filter(|(_, doc)| {
                let tenant_ok = doc.tenant_id == scope.tenant_id && doc.app_id == scope.app_id;
                // Workspace scope: when caller pinned a workspace, only
                // matching docs are visible.  Without a pin, return
                // everything the tenant owns (legacy + cross-workspace).
                let workspace_ok = match &scope.workspace_id {
                    Some(ws) => doc.workspace_id.as_deref() == Some(ws.as_str()),
                    None => true,
                };
                tenant_ok && workspace_ok
            })
            .map(|(key, doc)| (doc.id.as_str(), key.as_str()))
            .collect();
        // The key breaks ties: one id may live in two workspaces.
        keys.sort_unstable();
        let page: Vec<u64> = keys
            .iter()
            .skip(offset)
            .take(limit)
            .map(|(_, key)| kumbukumbu_rag_core::manifest_point_id(key))
            .collect();
        (store.backend.clone(), keys.len(), page)
    };

    let mut found: HashMap<u64, Document> = match backend.get_points(&page).await {
        Ok(points) => points
            .into_iter()
            .filter_map(|p| Some((p.id, document_from_manifest(p.payload.as_ref()?)?)))
            .collect(),
        Err(e) => return backend_unreadable(e),
    };
    // One deleted since the page was chosen is simply not in it.
    let documents = page.iter().filter_map(|id| found.remove(id)).collect();

    (
        StatusCode::OK,
        Json(ListDocumentsResponse {
            documents,
            total,
            limit,
            offset,
        }),
    )
        .into_response()
}

/// The documents are in the backend: without it there is nothing to show, and
/// "not found" would be a lie.
fn backend_unreadable(e: kumbukumbu_rag_core::Error) -> Response {
    tracing::error!(error = %e, "reading documents from the vector backend failed");
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse {
            error: "The documents cannot be read right now; retry".to_string(),
        }),
    )
        .into_response()
}

async fn get_document_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Path(id): Path<String>,
) -> Response {
    let not_found = || {
        (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: "Document not found".to_string(),
            }),
        )
            .into_response()
    };
    let key = scoped_key(&scope, &id);
    let backend = {
        let store = state.store.read().await;
        // Workspace scope: when the caller pinned a workspace, refuse to
        // surface docs tagged with a different (or missing) workspace.
        // Without a pin, return what's there.
        let visible = store.documents.get(&key).is_some_and(|doc| {
            scope.workspace_id.is_none() || doc.workspace_id == scope.workspace_id
        });
        if !visible {
            return not_found();
        }
        store.backend.clone()
    };
    match backend
        .get_points(&[kumbukumbu_rag_core::manifest_point_id(&key)])
        .await
    {
        Ok(points) => points
            .first()
            .and_then(|p| document_from_manifest(p.payload.as_ref()?))
            .map(|doc| (StatusCode::OK, Json(doc)).into_response())
            .unwrap_or_else(not_found),
        Err(e) => backend_unreadable(e),
    }
}

async fn upsert_document_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Json(input): Json<DocumentInput>,
) -> Response {
    // Embed outside the lock
    let embedding = match state
        .embedder
        .embed_for(std::slice::from_ref(&input.text), Purpose::Document)
        .await
    {
        Ok(mut e) if !e.is_empty() => e.remove(0),
        Ok(_) | Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: "Embedding failed".to_string(),
                }),
            )
                .into_response();
        }
    };

    let now = now_rfc3339();
    let doc_scoped_key = scoped_key(&scope, &input.id);
    // Single-chunk document: content-derived version keeps re-upsert of the same
    // text idempotent (same id) while a change yields a disjoint id.
    let version = kumbukumbu_rag_core::content_version(std::slice::from_ref(&input.text));
    let vid = kumbukumbu_rag_core::stable_point_id(&doc_scoped_key, &version, 0);

    // Snapshot prev created_at + backend handle under a SHORT read lock.
    let (backend, prev_created_at) = {
        let store = state.store.read().await;
        (
            store.backend.clone(),
            store
                .documents
                .get(&doc_scoped_key)
                .and_then(|d| d.created_at.clone()),
        )
    };

    let document = Document {
        id: input.id.clone(),
        text: input.text.clone(),
        metadata: input.metadata.clone(),
        tenant_id: scope.tenant_id.clone(),
        app_id: scope.app_id.clone(),
        workspace_id: scope.workspace_id.clone(),
        domain: input.domain.clone(),
        collection: input.collection.clone(),
        version: Some(version.clone()),
        created_at: prev_created_at.or_else(|| Some(now.clone())),
        updated_at: Some(now.clone()),
    };

    let chunk_payload = build_chunk_payload(
        &input.metadata,
        &input.id,
        &scope,
        &input.text,
        &version,
        &input.domain,
        &input.collection,
    );

    // From here on, even if the client leaves.
    to_the_end(async move {
    // Serialize stage → publish → GC for this doc key (last publish wins). Held
    // until the function returns.
    let _publish_lock = lock_doc_keys(&state, std::slice::from_ref(&doc_scoped_key)).await;

    // Currently-published vids for this doc, snapshotted INSIDE the lock.
    let published_vids: Vec<u64> = {
        state
            .store
            .read()
            .await
            .doc_to_vectors
            .get(&doc_scoped_key)
            .cloned()
            .unwrap_or_default()
    };
    // ONLY the not-yet-published id is safe to delete on a pre-publish failure.
    let disposable: Vec<u64> = if published_vids.contains(&vid) {
        vec![]
    } else {
        vec![vid]
    };
    // Previously-published ids the new version does NOT reuse — superseded.
    let supersede: Vec<u64> = published_vids
        .iter()
        .copied()
        .filter(|v| *v != vid)
        .collect();

    // Write the staged chunk (`_published=false`, stamped by build_chunk_payload).
    if let Err(e) = sem_upsert(
        &state,
        &backend,
        vec![kumbukumbu_rag_core::Point {
            id: vid,
            vector: embedding,
            payload: chunk_payload,
        }],
    )
    .await
    {
        tracing::error!(error = %e, vector_id = vid, doc_id = %input.id,
            "upsert_document: chunk upsert failed; previously-published version left intact");
        let _ = sem_delete(&state, &backend, disposable.clone()).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Vector upsert failed: {e}"),
            }),
        )
            .into_response();
    }
    // PUBLISH (old tombstoned BEFORE new published so search never sees both
    // generations at once; brief absent-from-search gap accepted):
    // (a) tombstone superseded, (b) mark new chunk published, (c) manifest.
    // (a) tombstone superseded old chunks FIRST. On failure the prior version is
    // still published (unchanged) → intact; drop the staged new chunk.
    if let Err(e) = sem_set_payload(
        &state,
        &backend,
        supersede.clone(),
        serde_json::json!({"_published": false}),
    )
    .await
    {
        tracing::error!(error = %e, doc_id = %input.id,
            "upsert_document: tombstoning superseded chunks failed; aborting with prior version intact");
        let _ = sem_delete(&state, &backend, disposable.clone()).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Publish (supersede) failed: {e}"),
            }),
        )
            .into_response();
    }
    // (b) publish the new chunk. On failure the old set is already tombstoned →
    // restore the prior version, then drop the staged new chunk.
    if let Err(e) = sem_set_payload(
        &state,
        &backend,
        vec![vid],
        serde_json::json!({"_published": true}),
    )
    .await
    {
        tracing::error!(error = %e, vector_id = vid, doc_id = %input.id,
            "upsert_document: publish (mark chunk) failed; restoring prior version");
        let _ = sem_set_payload(
            &state,
            &backend,
            supersede.clone(),
            serde_json::json!({"_published": true}),
        )
        .await;
        let _ = sem_delete(&state, &backend, disposable.clone()).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Publish failed: {e}"),
            }),
        )
            .into_response();
    }
    let manifest = build_doc_manifest(&document, &[vid]);
    if let Err(e) = sem_upsert(&state, &backend, vec![manifest]).await {
        tracing::error!(error = %e, doc_id = %input.id,
            "upsert_document: manifest publish failed; restoring prior version");
        // Drop the new chunk FIRST, THEN un-tombstone the prior version, so this
        // error path never briefly exposes old AND new as published.
        let _ = sem_delete(&state, &backend, disposable.clone()).await;
        let _ = sem_set_payload(
            &state,
            &backend,
            supersede.clone(),
            serde_json::json!({"_published": true}),
        )
        .await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Manifest publish failed: {e}"),
            }),
        )
            .into_response();
    }

    // Commit metadata under a SHORT write lock (no remote I/O held). Prune any
    // old vectors of this doc that the new version did not reuse.
    let orphans: Vec<u64> = {
        let mut store = state.store.write().await;
        let mut orphans = std::mem::take(&mut store.pending_gc);
        let old = store.take_vectors_for_doc(&doc_scoped_key);
        orphans.extend(old.into_iter().filter(|v| *v != vid));

        let prev_doc = store
            .documents
            .insert(doc_scoped_key.clone(), DocEntry::from(&document));

        let prev_col = prev_doc.as_ref().and_then(|d| d.collection.as_ref());
        let new_col = input.collection.as_ref();
        if prev_col != new_col {
            if let Some(old_col_name) = prev_col {
                if let Some(col) = store.collections.get_mut(&scoped_key(&scope, old_col_name)) {
                    col.document_count = col.document_count.saturating_sub(1);
                }
            }
            if let Some(col_name) = new_col {
                register_collection_write(&mut store, &scope, col_name, state.embedder.name());
            }
        }

        store.doc_to_vectors.insert(doc_scoped_key, vec![vid]);
        orphans.retain(|v| *v != vid);
        orphans
    };

    if !orphans.is_empty() {
        if let Err(e) = sem_delete(&state, &backend, orphans.clone()).await {
            tracing::warn!(error = %e, count = orphans.len(),
                "upsert_document: orphan GC failed; deferring to pending_gc for retry");
            state.store.write().await.pending_gc.extend(orphans);
        }
    }

    state
        .metrics
        .ingested_documents
        .fetch_add(1, Ordering::Relaxed);

    (StatusCode::CREATED, Json(document)).into_response()
    })
    .await
}

async fn delete_document_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Path(id): Path<String>,
) -> Response {
    to_the_end(async move {
    let key = scoped_key(&scope, &id);

    // Coordinate with ingestion: take the SAME per-doc publish lock
    // ingest/upsert take, and HOLD it through backend deletion AND the metadata
    // commit. A concurrent ingest of this doc runs entirely under the same lock
    // (stage → publish → GC), so it can neither interleave with nor survive this
    // delete: whichever holds the lock first runs to completion; a delete that
    // acquires the lock after an in-flight publish removes the just-published
    // chunks too, so no successful delete response can leave searchable content.
    // In-process only — cross-replica deletion-epoch coordination is out of
    // scope (see AppState::doc_locks).
    let _publish_lock = lock_doc_keys(&state, std::slice::from_ref(&key)).await;

    // Collect the ids to delete (chunks + manifest) under a SHORT read lock,
    // WITHOUT yet mutating metadata. Deletion is durable-first: we confirm the
    // backend removal before dropping any authoritative metadata.
    let (backend, del_ids) = {
        let store = state.store.read().await;
        match store.documents.get(&key) {
            Some(doc) => {
                if let Some(ws) = &scope.workspace_id {
                    if doc.workspace_id.as_deref() != Some(ws.as_str()) {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(ErrorResponse {
                                error: "Document not found".to_string(),
                            }),
                        )
                            .into_response();
                    }
                }
            }
            _ => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(ErrorResponse {
                        error: "Document not found".to_string(),
                    }),
                )
                    .into_response()
            }
        }
        let mut ids = store.doc_to_vectors.get(&key).cloned().unwrap_or_default();
        ids.push(kumbukumbu_rag_core::manifest_point_id(&key)); // drop the manifest too
        (store.backend.clone(), ids)
    };

    // Backend deletion FIRST, result CHECKED. On failure, leave metadata intact
    // and return a RETRYABLE 503 — never a success while the vectors (and
    // therefore the searchable content) still exist.
    if let Err(e) = sem_delete(&state, &backend, del_ids).await {
        tracing::error!(error = %e, doc = %id, "delete_document: backend delete failed; failing closed (503)");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: format!("Backend deletion failed, not confirmed durable; retry: {e}"),
            }),
        )
            .into_response();
    }

    // Backend delete confirmed — now drop the authoritative metadata.
    {
        let mut store = state.store.write().await;
        if let Some(removed) = store.documents.remove(&key) {
            store.take_vectors_for_doc(&key);
            if let Some(ref col_name) = removed.collection {
                if let Some(col) = store.collections.get_mut(&scoped_key(&scope, col_name)) {
                    col.document_count = col.document_count.saturating_sub(1);
                }
            }
        }
    }

    (StatusCode::OK, Json(serde_json::json!({ "success": true }))).into_response()
    })
    .await
}

// ============================================================================
// Collection Handlers
// ============================================================================

async fn list_collections_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
) -> Json<ListCollectionsResponse> {
    let store = state.store.read().await;
    let collections = store
        .collections
        .values()
        .filter(|col| {
            let tenant_ok = col.tenant_id == scope.tenant_id && col.app_id == scope.app_id;
            let workspace_ok = match &scope.workspace_id {
                Some(ws) => col.workspace_id.as_deref() == Some(ws.as_str()),
                None => true,
            };
            tenant_ok && workspace_ok
        })
        .cloned()
        .collect();

    Json(ListCollectionsResponse { collections })
}

async fn create_collection_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Json(request): Json<CreateCollectionRequest>,
) -> Response {
    to_the_end(async move {
        let key = scoped_key(&scope, &request.name);

        // Fast conflict check + backend handle under a SHORT read lock.
        let backend = {
            let store = state.store.read().await;
            if store.collections.contains_key(&key) {
                return (
                    StatusCode::CONFLICT,
                    Json(ErrorResponse {
                        error: format!("Collection '{}' already exists", request.name),
                    }),
                )
                    .into_response();
            }
            store.backend.clone()
        };

        let collection = Collection {
            name: request.name.clone(),
            document_count: 0,
            created_at: now_rfc3339(),
            tenant_id: scope.tenant_id.clone(),
            app_id: scope.app_id.clone(),
            workspace_id: scope.workspace_id.clone(),
            embedding_recipe: Some(state.embedder.name().to_string()),
        };

        // Persist an authoritative collection MANIFEST FIRST (durable-first, so the
        // created_at timestamp survives a restart). Fail closed if it does not land.
        let mut cm = HashMap::new();
        cm.insert("_kind".to_string(), serde_json::json!(KIND_COLMETA));
        cm.insert(
            "_collection".to_string(),
            serde_json::json!(collection.name),
        );
        cm.insert(
            "_tenant_id".to_string(),
            serde_json::json!(collection.tenant_id),
        );
        cm.insert("_app_id".to_string(), serde_json::json!(collection.app_id));
        cm.insert(
            "_created_at".to_string(),
            serde_json::json!(collection.created_at),
        );
        if let Some(ref ws) = collection.workspace_id {
            cm.insert("_workspace_id".to_string(), serde_json::json!(ws));
        }
        // The recipe goes in the DURABLE manifest, not only in memory: it is what
        // the startup guard compares the running model against after a restart.
        if let Some(ref recipe) = collection.embedding_recipe {
            cm.insert("_embedding_recipe".to_string(), serde_json::json!(recipe));
        }
        let manifest = kumbukumbu_rag_core::Point {
            id: kumbukumbu_rag_core::collection_manifest_point_id(&key),
            vector: manifest_sentinel_vector(),
            payload: serde_json::to_value(&cm).ok(),
        };
        if let Err(e) = sem_upsert(&state, &backend, vec![manifest]).await {
            tracing::error!(error = %e, collection = %request.name,
            "create_collection: manifest persist failed; failing closed (503)");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse {
                    error: format!("Collection not persisted durably; retry: {e}"),
                }),
            )
                .into_response();
        }

        // Manifest durable — publish in-memory (re-check conflict to close the race).
        {
            let mut store = state.store.write().await;
            if store.collections.contains_key(&key) {
                return (
                    StatusCode::CONFLICT,
                    Json(ErrorResponse {
                        error: format!("Collection '{}' already exists", request.name),
                    }),
                )
                    .into_response();
            }
            store.collections.insert(key, collection.clone());
        }

        (StatusCode::CREATED, Json(collection)).into_response()
    })
    .await
}

async fn get_collection_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Path(name): Path<String>,
) -> Response {
    let store = state.store.read().await;

    match store.collections.get(&scoped_key(&scope, &name)) {
        Some(col) => {
            if let Some(ws) = &scope.workspace_id {
                if col.workspace_id.as_deref() != Some(ws.as_str()) {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(ErrorResponse {
                            error: "Collection not found".to_string(),
                        }),
                    )
                        .into_response();
                }
            }
            (StatusCode::OK, Json(col.clone())).into_response()
        }
        _ => (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: "Collection not found".to_string(),
            }),
        )
            .into_response(),
    }
}

async fn delete_collection_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
    Path(name): Path<String>,
) -> Response {
    to_the_end(async move {
        let key = scoped_key(&scope, &name);

        // Verify existence/scope + collect the doc keys to drop, under a SHORT read
        // lock. Metadata is NOT mutated yet — deletion is durable-first.
        let (backend, doc_keys_to_remove) = {
            let store = state.store.read().await;
            match store.collections.get(&key) {
                Some(col) => {
                    if let Some(ws) = &scope.workspace_id {
                        if col.workspace_id.as_deref() != Some(ws.as_str()) {
                            return (
                                StatusCode::NOT_FOUND,
                                Json(ErrorResponse {
                                    error: "Collection not found".to_string(),
                                }),
                            )
                                .into_response();
                        }
                    }
                }
                _ => {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(ErrorResponse {
                            error: "Collection not found".to_string(),
                        }),
                    )
                        .into_response()
                }
            }
            let doc_keys: Vec<String> = store
                .documents
                .iter()
                .filter(|(_, d)| {
                    d.tenant_id == scope.tenant_id
                        && d.app_id == scope.app_id
                        && d.collection.as_deref() == Some(name.as_str())
                        && match &scope.workspace_id {
                            Some(ws) => d.workspace_id.as_deref() == Some(ws.as_str()),
                            None => true,
                        }
                })
                .map(|(k, _)| k.clone())
                .collect();
            (store.backend.clone(), doc_keys)
        };

        // Coordinate with ingestion: hold the per-doc publish locks for
        // every affected document across the backend purge AND the metadata commit,
        // so an in-flight ingest of one of these docs cannot interleave and leave
        // searchable content behind a successful delete response. Acquired in a
        // sorted, deduplicated order (see `lock_doc_keys`) so it cannot deadlock
        // against a concurrent ingest/reset. In-process only — cross-replica
        // deletion-epoch coordination is out of scope (see AppState::doc_locks); a
        // doc created concurrently AFTER this snapshot legitimately post-dates the
        // delete.
        let _publish_locks = lock_doc_keys(&state, &doc_keys_to_remove).await;

        // Backend-native filtered deletion FIRST (chunks + doc manifests + the
        // colmeta manifest all carry `_collection`), result CHECKED. `_kind` is left
        // unconstrained so manifests go too. Fail closed (503) on backend error so
        // deleted content can never remain searchable behind a success response.
        let filter = kumbukumbu_rag_core::ScopeFilter {
            tenant_id: Some(scope.tenant_id.clone()),
            app_id: Some(scope.app_id.clone()),
            workspace_id: scope.workspace_id.clone(),
            collection: Some(name.clone()),
            ..Default::default()
        };
        if let Err(e) = sem_delete_by_filter(&state, &backend, &filter).await {
            tracing::error!(error = %e, collection = %name,
            "delete_collection: backend delete failed; failing closed (503)");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse {
                    error: format!("Backend deletion failed, not confirmed durable; retry: {e}"),
                }),
            )
                .into_response();
        }

        // Backend delete confirmed — drop the authoritative metadata.
        let removed_docs = {
            let mut store = state.store.write().await;
            for doc_key in &doc_keys_to_remove {
                store.take_vectors_for_doc(doc_key);
                store.documents.remove(doc_key);
            }
            // Without a workspace the purge above took that name in all of them.
            store.collections.retain(|_, col| {
                !(col.tenant_id == scope.tenant_id
                    && col.app_id == scope.app_id
                    && col.name == name
                    && (scope.workspace_id.is_none() || col.workspace_id == scope.workspace_id))
            });
            doc_keys_to_remove.len()
        };

        (
            StatusCode::OK,
            Json(serde_json::json!({
                "success": true,
                "documents_removed": removed_docs,
            })),
        )
            .into_response()
    })
    .await
}

// ============================================================================
// Admin Handlers
// ============================================================================

async fn admin_reset_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
) -> Response {
    to_the_end(async move { reset_scope(&state, &scope.tenant_id, Some(&scope.app_id)).await })
        .await
}

/// Clears the tenant from EVERY application, including ones only a direct
/// caller ever named: what erasing an organisation needs, since nothing else
/// can list a tenant's applications.
async fn admin_tenant_reset_handler(
    State(state): State<AppState>,
    Extension(scope): Extension<TenantScope>,
) -> Response {
    to_the_end(async move { reset_scope(&state, &scope.tenant_id, None).await }).await
}

/// One tenant's data in one application, or in all of them when `app` is None.
async fn reset_scope(state: &AppState, tenant: &str, app: Option<&str>) -> Response {
    let in_scope = |t: &str, a: &str| t == tenant && app.is_none_or(|wanted| wanted == a);
    // Snapshot the affected doc keys (this tenant/app, all workspaces) and the
    // backend handle under a SHORT read lock.
    let (backend, affected_doc_keys) = {
        let store = state.store.read().await;
        let keys: Vec<String> = store
            .documents
            .iter()
            .filter(|(_, doc)| in_scope(&doc.tenant_id, &doc.app_id))
            .map(|(k, _)| k.clone())
            .collect();
        (store.backend.clone(), keys)
    };

    // Coordinate with ingestion: hold the per-doc publish locks for
    // every affected document across the backend purge AND the metadata commit,
    // so an in-flight ingest of one of these docs cannot interleave and leave
    // searchable content behind a successful reset response. Sorted/deduplicated
    // acquisition (see `lock_doc_keys`) avoids deadlock against a concurrent
    // ingest/delete. In-process only — cross-replica deletion-epoch coordination
    // is out of scope (see AppState::doc_locks); a doc created concurrently
    // AFTER this snapshot legitimately post-dates the reset.
    let _publish_locks = lock_doc_keys(state, &affected_doc_keys).await;

    // Backend-native tenant purge FIRST (chunks + doc/collection manifests, all
    // workspaces of this tenant/app), CHECKED. `_kind` unconstrained so
    // manifests go too. Fail closed (503) so a reset that did not durably clear
    // the backend never reports success (which would leave data searchable).
    let filter = kumbukumbu_rag_core::ScopeFilter {
        tenant_id: Some(tenant.to_string()),
        app_id: app.map(str::to_string),
        ..Default::default()
    };
    if let Err(e) = sem_delete_by_filter(state, &backend, &filter).await {
        tracing::error!(error = %e, tenant = %tenant,
            "admin_reset: backend purge failed; failing closed (503)");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: format!("Backend reset not confirmed durable; retry: {e}"),
            }),
        )
            .into_response();
    }

    // Backend purge confirmed — drop the authoritative metadata for the scope.
    {
        let mut store = state.store.write().await;
        let doc_keys: Vec<String> = store
            .documents
            .iter()
            .filter(|(_, doc)| in_scope(&doc.tenant_id, &doc.app_id))
            .map(|(k, _)| k.clone())
            .collect();
        for key in &doc_keys {
            store.take_vectors_for_doc(key);
        }
        store
            .documents
            .retain(|_, doc| !in_scope(&doc.tenant_id, &doc.app_id));
        store
            .collections
            .retain(|_, col| !in_scope(&col.tenant_id, &col.app_id));
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "success": true, "message": "Store reset for tenant scope",
        })),
    )
        .into_response()
}

// ============================================================================
// Helper Functions
// ============================================================================

fn chunk_text(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let step = chunk_size.saturating_sub(overlap);

    if step == 0 {
        return vec![text.to_string()];
    }

    let chars: Vec<char> = text.chars().collect();
    let char_count = chars.len();

    if char_count == 0 {
        return chunks;
    }

    let mut i = 0;
    while i < char_count {
        let end = (i + chunk_size).min(char_count);
        let chunk: String = chars[i..end].iter().collect();
        chunks.push(chunk);
        i += step;
    }

    chunks
}

/// Exact inverse of [`chunk_text`] for a given `overlap` (in CHARS): reconstruct
/// the original document from its ORDERED chunks by keeping the first chunk whole
/// and dropping the leading `overlap` characters (which duplicate the previous
/// chunk's suffix) from every subsequent chunk. Because the chunker steps by
/// `chunk_size - overlap`, this de-overlaps rather than raw-concatenates, so
/// overlapping chunks reconstruct the ORIGINAL text — never a corrupted, doubled
/// one. Used only by the checksum-verified legacy migration path in [`VectorStore::hydrate`].
fn deoverlap_chunks(ordered: &[String], overlap: usize) -> String {
    let mut out = String::new();
    for (k, chunk) in ordered.iter().enumerate() {
        if k == 0 {
            out.push_str(chunk);
        } else {
            // Drop the leading `overlap` chars already contributed by the
            // previous chunk (a chunk shorter than `overlap` contributes nothing).
            let tail: String = chunk.chars().skip(overlap).collect();
            out.push_str(&tail);
        }
    }
    out
}

/// Create a scoped storage key from tenant scope and entity ID.
///
/// Delegates to the core canonical encoder, which threads the WORKSPACE
/// identity through an unambiguous length-prefixed encoding with an explicit
/// tenant-wide sentinel (see `kumbukumbu_rag_core::scope_key`). This is the one
/// key used for stable point IDs, the document/collection maps, the
/// get/delete handlers, and restart reconstruction — so a document in
/// workspace `w` and a tenant-wide document with the same id never collide.
///
/// NOTE: the Python pipeline has the same latent workspace-less key at
/// `python/src/kumbukumbu_rag/rag/pipeline.py:305` and `enterprise_cache.py:258`;
/// a future pass should align them with this encoder (not edited here).
/// Register a collection under `scope` if it is not registered yet, and count
/// one more document in it.
///
/// A write that NAMES a collection creates it. Before this, only
/// `POST /collections` and restart hydration ever inserted an entry: an
/// `/ingest` that named one tagged its chunks with it — so search by that
/// collection worked — and then called `get_mut` on a key that did not exist,
/// which silently did nothing. The collection was therefore invisible to
/// `GET /collections` and `DELETE /collections/{name}` answered 404 for data
/// that was plainly there, until a restart, where hydration derived the entry
/// from the documents. Data addressable by a name it could not be managed by.
fn register_collection_write(
    store: &mut VectorStore,
    scope: &TenantScope,
    col_name: &str,
    recipe: &str,
) {
    store
        .collections
        .entry(scoped_key(scope, col_name))
        .or_insert_with(|| Collection {
            name: col_name.to_string(),
            document_count: 0,
            created_at: now_rfc3339(),
            tenant_id: scope.tenant_id.clone(),
            app_id: scope.app_id.clone(),
            workspace_id: scope.workspace_id.clone(),
            // Stamped HERE, by the write that creates the entry, because the
            // vectors landing right now were made by this recipe. Left `None`,
            // it would be adopted at the next restart from whatever is running
            // THEN — blessing a model change nobody noticed.
            embedding_recipe: Some(recipe.to_string()),
        })
        .document_count += 1;
}

fn scoped_key(scope: &TenantScope, id: &str) -> String {
    kumbukumbu_rag_core::scope_key(
        &scope.tenant_id,
        &scope.app_id,
        scope.workspace_id.as_deref(),
        id,
    )
}

/// Metadata without the keys the server keeps for itself (`_…`): never given
/// back, and a `_collection` or `_workspace_id` would pass for the document's own.
fn without_reserved(
    metadata: &HashMap<String, serde_json::Value>,
) -> HashMap<String, serde_json::Value> {
    metadata
        .iter()
        .filter(|(key, _)| !key.starts_with('_'))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// Build a durable CHUNK payload: user metadata + scope tags + `_kind=chunk` +
/// `_text` + `_version`, so search results and restart reconstruction have
/// everything they need.
#[allow(clippy::too_many_arguments)]
fn build_chunk_payload(
    user_meta: &HashMap<String, serde_json::Value>,
    doc_id: &str,
    scope: &TenantScope,
    text: &str,
    version: &str,
    domain: &Option<String>,
    collection: &Option<String>,
) -> Option<serde_json::Value> {
    let mut payload = without_reserved(user_meta);
    payload.insert("_kind".to_string(), serde_json::json!(KIND_CHUNK));
    payload.insert("_doc_id".to_string(), serde_json::json!(doc_id));
    payload.insert("_tenant_id".to_string(), serde_json::json!(scope.tenant_id));
    payload.insert("_app_id".to_string(), serde_json::json!(scope.app_id));
    payload.insert("_text".to_string(), serde_json::json!(text));
    payload.insert("_version".to_string(), serde_json::json!(version));
    // Written STAGED. The publish step flips `_published` to true under the
    // per-doc lock, so a search (which pins `_published = true`) never returns a
    // chunk before its manifest is published.
    payload.insert("_published".to_string(), serde_json::json!(false));
    if let Some(ref ws) = scope.workspace_id {
        payload.insert("_workspace_id".to_string(), serde_json::json!(ws));
    }
    if let Some(ref d) = domain {
        payload.insert("_domain".to_string(), serde_json::json!(d));
    }
    if let Some(ref c) = collection {
        payload.insert("_collection".to_string(), serde_json::json!(c));
    }
    serde_json::to_value(&payload).ok()
}

/// Build the authoritative per-document MANIFEST point (id + payload). Carries
/// `_kind=docmeta`, the FULL document text, workspace, collection, version,
/// ordered chunk ids, and created/updated timestamps — the single source of
/// truth for restart reconstruction (never collapse chunks).
fn build_doc_manifest(doc: &Document, chunk_ids: &[u64]) -> kumbukumbu_rag_core::Point {
    let doc_key = kumbukumbu_rag_core::scope_key(
        &doc.tenant_id,
        &doc.app_id,
        doc.workspace_id.as_deref(),
        &doc.id,
    );
    let mut payload = without_reserved(&doc.metadata);
    payload.insert("_kind".to_string(), serde_json::json!(KIND_DOCMETA));
    payload.insert("_doc_id".to_string(), serde_json::json!(doc.id));
    payload.insert("_tenant_id".to_string(), serde_json::json!(doc.tenant_id));
    payload.insert("_app_id".to_string(), serde_json::json!(doc.app_id));
    payload.insert("_text".to_string(), serde_json::json!(doc.text));
    // Chunk ids are stored as DECIMAL STRINGS: Qdrant round-trips large payload
    // integers (> 2^53) through f64 and silently corrupts them, so a numeric
    // array would lose half a doc's chunk ids on restart. A string is exact.
    let chunk_ids_str: Vec<String> = chunk_ids.iter().map(|id| id.to_string()).collect();
    payload.insert("_chunk_ids".to_string(), serde_json::json!(chunk_ids_str));
    if let Some(ref v) = doc.version {
        payload.insert("_version".to_string(), serde_json::json!(v));
    }
    if let Some(ref ws) = doc.workspace_id {
        payload.insert("_workspace_id".to_string(), serde_json::json!(ws));
    }
    if let Some(ref d) = doc.domain {
        payload.insert("_domain".to_string(), serde_json::json!(d));
    }
    if let Some(ref c) = doc.collection {
        payload.insert("_collection".to_string(), serde_json::json!(c));
    }
    if let Some(ref t) = doc.created_at {
        payload.insert("_created_at".to_string(), serde_json::json!(t));
    }
    if let Some(ref t) = doc.updated_at {
        payload.insert("_updated_at".to_string(), serde_json::json!(t));
    }
    kumbukumbu_rag_core::Point {
        id: kumbukumbu_rag_core::manifest_point_id(&doc_key),
        // Manifests are excluded from search server-side (_kind != chunk). Use a
        // NON-zero sentinel vector: Qdrant rejects zero vectors under cosine,
        // and even if this ranks it is filtered out by the _kind predicate.
        vector: manifest_sentinel_vector(),
        payload: serde_json::to_value(&payload).ok(),
    }
}

/// Parse a manifest `_chunk_ids` entry back to a point id. Ids are stored as
/// DECIMAL STRINGS because Qdrant round-trips large payload integers (> 2^53)
/// through f64 and silently corrupts them; a string is exact. Falls back to a
/// JSON integer for the in-memory backend (lossless) and any manifest written
/// before this fix carried a small-enough id.
fn parse_point_id(v: &serde_json::Value) -> Option<u64> {
    if let Some(s) = v.as_str() {
        return s.parse().ok();
    }
    v.as_u64()
}

/// Size of the running embedder's vectors, set once at startup. One embedder
/// serves the process, and a manifest point must have its size: it was the
/// bag-of-words constant, which a hosted provider's collection refuses.
static MANIFEST_DIMENSION: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Non-zero placeholder vector for manifest points (see [`build_doc_manifest`]).
fn manifest_sentinel_vector() -> Vec<f32> {
    let mut v = vec![0.0f32; *MANIFEST_DIMENSION.get().unwrap_or(&BOW_DIMENSION)];
    v[0] = 1.0;
    v
}

/// A backend write bounded by the shared write semaphore. Never holds a
/// metadata lock; caps concurrency without excluding reads.
async fn sem_upsert(
    state: &AppState,
    backend: &Backend,
    points: Vec<kumbukumbu_rag_core::Point>,
) -> kumbukumbu_rag_core::Result<()> {
    let _permit = state
        .write_sem
        .acquire()
        .await
        .expect("write semaphore closed");
    backend.upsert_batch(points).await
}

async fn sem_delete(
    state: &AppState,
    backend: &Backend,
    ids: Vec<u64>,
) -> kumbukumbu_rag_core::Result<()> {
    if ids.is_empty() {
        return Ok(());
    }
    let _permit = state
        .write_sem
        .acquire()
        .await
        .expect("write semaphore closed");
    backend.delete_batch(ids).await
}

async fn sem_delete_by_filter(
    state: &AppState,
    backend: &Backend,
    filter: &kumbukumbu_rag_core::ScopeFilter,
) -> kumbukumbu_rag_core::Result<()> {
    let _permit = state
        .write_sem
        .acquire()
        .await
        .expect("write semaphore closed");
    backend.delete_by_filter(filter).await
}

/// A bounded `set_payload` (write-semaphore gated). Used to flip the durable
/// `_published` marker during publish. Empty id lists are a cheap no-op.
async fn sem_set_payload(
    state: &AppState,
    backend: &Backend,
    ids: Vec<u64>,
    payload: serde_json::Value,
) -> kumbukumbu_rag_core::Result<()> {
    if ids.is_empty() {
        return Ok(());
    }
    let _permit = state
        .write_sem
        .acquire()
        .await
        .expect("write semaphore closed");
    backend.set_payload(ids, payload).await
}

/// Truncate text to a maximum number of Unicode characters (UTF-8-safe).
/// Delegates to the shared implementation in `kumbukumbu_rag_core`.
fn truncate_text(text: &str, max_chars: usize) -> String {
    kumbukumbu_rag_core::truncate_text(text, max_chars)
}

// ============================================================================
// Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    // Bring the trait into scope so tests can call backend methods (count, etc.).
    use axum::body::Body;
    use http_body_util::BodyExt;
    use kumbukumbu_rag_core::VectorStore as _;
    use tower::ServiceExt;

    /// Helper: build a fresh app for each test. All tests run in insecure mode
    /// by default unless they explicitly set KUMBUKUMBU_RAG_API_KEY.
    fn test_app() -> Router {
        // Tests that need auth set KUMBUKUMBU_RAG_API_KEY themselves; others use insecure mode.
        build_app()
    }

    async fn body_json(body: Body) -> serde_json::Value {
        let bytes = body.collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn json_request(method: &str, uri: &str, body: serde_json::Value) -> axum::http::Request<Body> {
        axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .header("x-tenant-id", "default_tenant")
            .header("x-app-id", "default_app")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    }

    fn json_request_with_tenant(
        method: &str,
        uri: &str,
        body: serde_json::Value,
        tenant_id: &str,
        app_id: &str,
    ) -> axum::http::Request<Body> {
        axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .header("x-tenant-id", tenant_id)
            .header("x-app-id", app_id)
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    }

    fn get_request(uri: &str) -> axum::http::Request<Body> {
        axum::http::Request::builder()
            .method("GET")
            .uri(uri)
            .header("x-tenant-id", "default_tenant")
            .header("x-app-id", "default_app")
            .body(Body::empty())
            .unwrap()
    }

    fn get_request_with_tenant(
        uri: &str,
        tenant_id: &str,
        app_id: &str,
    ) -> axum::http::Request<Body> {
        axum::http::Request::builder()
            .method("GET")
            .uri(uri)
            .header("x-tenant-id", tenant_id)
            .header("x-app-id", app_id)
            .body(Body::empty())
            .unwrap()
    }

    fn delete_request_with_tenant(
        uri: &str,
        tenant_id: &str,
        app_id: &str,
    ) -> axum::http::Request<Body> {
        axum::http::Request::builder()
            .method("DELETE")
            .uri(uri)
            .header("x-tenant-id", tenant_id)
            .header("x-app-id", app_id)
            .body(Body::empty())
            .unwrap()
    }

    // ====================================================================
    // Authentication contract tests
    // ====================================================================

    #[tokio::test]
    #[serial_test::serial]
    async fn auth_accepts_x_api_key_header() {
        std::env::set_var("KUMBUKUMBU_RAG_API_KEY", "test-secret-key");
        let app = test_app();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/documents")
            .header("x-api-key", "test-secret-key")
            .header("x-tenant-id", "t1")
            .header("x-app-id", "a1")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn auth_accepts_authorization_bearer_header() {
        std::env::set_var("KUMBUKUMBU_RAG_API_KEY", "test-bearer-key");
        let app = test_app();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/documents")
            .header("authorization", "Bearer test-bearer-key")
            .header("x-tenant-id", "t1")
            .header("x-app-id", "a1")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn auth_rejects_wrong_key() {
        std::env::set_var("KUMBUKUMBU_RAG_API_KEY", "correct-key");
        let app = test_app();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/documents")
            .header("x-api-key", "wrong-key")
            .header("x-tenant-id", "t1")
            .header("x-app-id", "a1")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn auth_rejects_missing_key() {
        std::env::set_var("KUMBUKUMBU_RAG_API_KEY", "some-key");
        let app = test_app();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/documents")
            .header("x-tenant-id", "t1")
            .header("x-app-id", "a1")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn auth_insecure_mode_bypasses_check() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        let req = get_request("/documents");
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn auth_x_api_key_preferred_over_bearer() {
        // When both headers are present, x-api-key takes precedence
        std::env::set_var("KUMBUKUMBU_RAG_API_KEY", "the-key");
        let app = test_app();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/documents")
            .header("x-api-key", "the-key")
            .header("authorization", "Bearer wrong-key")
            .header("x-tenant-id", "t1")
            .header("x-app-id", "a1")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
    }

    // ====================================================================
    // Tenant/app isolation tests
    // ====================================================================

    #[tokio::test]
    #[serial_test::serial]
    async fn tenant_isolation_ingest_and_list() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Tenant A ingests a document
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "shared-id", "text": "Tenant A data"}]
            }),
            "tenant-a",
            "app-a",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        // Tenant B ingests a document with the SAME ID
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "shared-id", "text": "Tenant B data"}]
            }),
            "tenant-b",
            "app-b",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        // Tenant A lists documents — should only see its own
        let req = get_request_with_tenant("/documents", "tenant-a", "app-a");
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["total"], 1);
        assert_eq!(body["documents"][0]["text"], "Tenant A data");

        // Tenant B lists documents — should only see its own
        let req = get_request_with_tenant("/documents", "tenant-b", "app-b");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["total"], 1);
        assert_eq!(body["documents"][0]["text"], "Tenant B data");

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn tenant_cannot_get_other_tenants_document() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Tenant A ingests
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "secret-doc", "text": "Classified"}]
            }),
            "tenant-a",
            "app-a",
        );
        app.clone().oneshot(req).await.unwrap();

        // Tenant B tries to GET that document
        let req = get_request_with_tenant("/documents/secret-doc", "tenant-b", "app-b");
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn tenant_cannot_delete_other_tenants_document() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Tenant A ingests
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "precious", "text": "Do not delete"}]
            }),
            "tenant-a",
            "app-a",
        );
        app.clone().oneshot(req).await.unwrap();

        // Tenant B tries to DELETE
        let req = delete_request_with_tenant("/documents/precious", "tenant-b", "app-b");
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // Verify Tenant A's doc is still there
        let req = get_request_with_tenant("/documents/precious", "tenant-a", "app-a");
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn tenant_search_only_returns_own_documents() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Tenant A ingests
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "doc-a", "text": "machine learning algorithms"}]
            }),
            "tenant-a",
            "app-a",
        );
        app.clone().oneshot(req).await.unwrap();

        // Tenant B ingests
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "doc-b", "text": "machine learning models"}]
            }),
            "tenant-b",
            "app-b",
        );
        app.clone().oneshot(req).await.unwrap();

        // Tenant A searches — should only find its own doc
        let req = json_request_with_tenant(
            "POST",
            "/search",
            serde_json::json!({"query": "machine learning", "k": 10}),
            "tenant-a",
            "app-a",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["id"], "doc-a");

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn admin_tenant_reset_clears_every_app_and_only_that_tenant() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        for (tenant, app_id) in [("gone", "app-a"), ("gone", "app-b"), ("kept", "app-a")] {
            let req = json_request_with_tenant(
                "POST",
                "/collections",
                serde_json::json!({"name": "col"}),
                tenant,
                app_id,
            );
            app.clone().oneshot(req).await.unwrap();
        }

        let req = json_request_with_tenant(
            "POST",
            "/admin/tenant-reset",
            serde_json::json!({}),
            "gone",
            "any-app",
        );
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        for (tenant, app_id, wanted) in [
            ("gone", "app-a", StatusCode::NOT_FOUND),
            ("gone", "app-b", StatusCode::NOT_FOUND),
            ("kept", "app-a", StatusCode::OK),
        ] {
            let req = get_request_with_tenant("/collections/col", tenant, app_id);
            let response = app.clone().oneshot(req).await.unwrap();
            assert_eq!(response.status(), wanted);
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn admin_reset_only_clears_own_tenant() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Tenant A and B each ingest a doc
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({"documents": [{"id": "a-doc", "text": "A"}]}),
            "tenant-a",
            "app-a",
        );
        app.clone().oneshot(req).await.unwrap();

        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({"documents": [{"id": "b-doc", "text": "B"}]}),
            "tenant-b",
            "app-b",
        );
        app.clone().oneshot(req).await.unwrap();

        // Tenant A resets
        let req = json_request_with_tenant(
            "POST",
            "/admin/reset",
            serde_json::json!({}),
            "tenant-a",
            "app-a",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Tenant A should have no docs
        let req = get_request_with_tenant("/documents", "tenant-a", "app-a");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["total"], 0);

        // Tenant B should still have its doc
        let req = get_request_with_tenant("/documents", "tenant-b", "app-b");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["total"], 1);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Domain/collection scoped query tests
    // ====================================================================

    #[tokio::test]
    #[serial_test::serial]
    async fn domain_scoped_search_filters_correctly() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Ingest docs in different domains
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [
                    {"id": "d1", "text": "rust programming language", "domain": "tech"},
                    {"id": "d2", "text": "rust the video game", "domain": "gaming"},
                ]
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        // Search in "tech" domain only
        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "rust", "k": 10, "domain": "tech"}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["id"], "d1");

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn collection_scoped_search_filters_correctly() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Ingest docs in different collections
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [
                    {"id": "c1", "text": "hello world", "collection": "greetings"},
                    {"id": "c2", "text": "hello earth", "collection": "science"},
                ]
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        // Search in "greetings" collection only
        let req = json_request(
            "POST",
            "/search/greetings",
            serde_json::json!({"query": "hello", "k": 10}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["id"], "c1");

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn collection_document_count_updates_on_ingest_and_delete() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Create a collection
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "test-col"}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        // Ingest a doc into that collection
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "cd1", "text": "in collection"}],
                "collection": "test-col"
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        // Check collection count is 1
        let req = get_request("/collections/test-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        // Delete the doc
        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri("/documents/cd1")
            .header("x-tenant-id", "default_tenant")
            .header("x-app-id", "default_app")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Check collection count is 0
        let req = get_request("/collections/test-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 0);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn tenant_collection_isolation() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Tenant A creates a collection
        let req = json_request_with_tenant(
            "POST",
            "/collections",
            serde_json::json!({"name": "shared-name"}),
            "tenant-a",
            "app-a",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        // Tenant B tries to get that collection — should not find it
        let req = get_request_with_tenant("/collections/shared-name", "tenant-b", "app-b");
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // Tenant B creates its own collection with the same name — should succeed
        let req = json_request_with_tenant(
            "POST",
            "/collections",
            serde_json::json!({"name": "shared-name"}),
            "tenant-b",
            "app-b",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        // Both tenants should see exactly one collection in their list
        let req = get_request_with_tenant("/collections", "tenant-a", "app-a");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["collections"].as_array().unwrap().len(), 1);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Vector cleanup on delete, upsert, and reset
    // ====================================================================

    #[tokio::test]
    #[serial_test::serial]
    async fn search_returns_zero_hits_after_delete() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Ingest a document
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "del-doc", "text": "unique searchable content alpha beta gamma"}]
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        // Verify it appears in search
        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "unique searchable content alpha beta gamma", "k": 10}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert!(
            !body["results"].as_array().unwrap().is_empty(),
            "should find doc before delete"
        );

        // Delete it
        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri("/documents/del-doc")
            .header("x-tenant-id", "default_tenant")
            .header("x-app-id", "default_app")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Search again — should return zero hits for this doc
        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "unique searchable content alpha beta gamma", "k": 10}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let results = body["results"].as_array().unwrap();
        for r in results {
            assert_ne!(
                r["id"], "del-doc",
                "deleted doc should not appear in search"
            );
        }

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn search_returns_new_content_after_upsert_replacement() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Ingest original document
        let req = json_request(
            "POST",
            "/documents",
            serde_json::json!({"id": "ups-doc", "text": "original content foxtrot whiskey"}),
        );
        app.clone().oneshot(req).await.unwrap();

        // Upsert replacement with different text
        let req = json_request(
            "POST",
            "/documents",
            serde_json::json!({"id": "ups-doc", "text": "replaced content zulu yankee"}),
        );
        app.clone().oneshot(req).await.unwrap();

        // Search for old content — should not find it
        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "original content foxtrot whiskey", "k": 10}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let results = body["results"].as_array().unwrap();
        for r in results {
            if r["id"] == "ups-doc" {
                // If it appears, the text should be the new content, not old
                assert!(
                    !r["text"].as_str().unwrap_or("").contains("original"),
                    "old content should not be searchable after upsert"
                );
            }
        }

        // Search for new content — should find it
        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "replaced content zulu yankee", "k": 10}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let results = body["results"].as_array().unwrap();
        let found = results.iter().any(|r| r["id"] == "ups-doc");
        assert!(found, "new content should be searchable after upsert");

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn search_returns_zero_hits_after_tenant_reset() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Tenant A ingests
        let req = json_request_with_tenant(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "rst-doc", "text": "reset test data november oscar"}]
            }),
            "tenant-rst",
            "app-rst",
        );
        app.clone().oneshot(req).await.unwrap();

        // Verify search finds it
        let req = json_request_with_tenant(
            "POST",
            "/search",
            serde_json::json!({"query": "reset test data november oscar", "k": 10}),
            "tenant-rst",
            "app-rst",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert!(
            !body["results"].as_array().unwrap().is_empty(),
            "should find doc before reset"
        );

        // Reset tenant
        let req = json_request_with_tenant(
            "POST",
            "/admin/reset",
            serde_json::json!({}),
            "tenant-rst",
            "app-rst",
        );
        app.clone().oneshot(req).await.unwrap();

        // Search again — should return zero hits
        let req = json_request_with_tenant(
            "POST",
            "/search",
            serde_json::json!({"query": "reset test data november oscar", "k": 10}),
            "tenant-rst",
            "app-rst",
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let results = body["results"].as_array().unwrap();
        assert!(
            results.is_empty(),
            "search should return zero hits after tenant reset"
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Collection creation conflict detection
    // ====================================================================

    #[tokio::test]
    #[serial_test::serial]
    async fn create_collection_returns_conflict_on_duplicate() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Create a collection
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "dup-col"}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        // Try to create the same collection again — should get 409 Conflict
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "dup-col"}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let body = body_json(resp.into_body()).await;
        assert!(body["error"].as_str().unwrap().contains("already exists"));

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn create_collection_conflict_preserves_document_count() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Create a collection and ingest a doc into it
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "cnt-col"}),
        );
        app.clone().oneshot(req).await.unwrap();
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "cnt-d1", "text": "test"}],
                "collection": "cnt-col"
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        // Verify count is 1
        let req = get_request("/collections/cnt-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        // Try to re-create — should fail with conflict
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "cnt-col"}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // Verify count is still 1 (not reset to 0)
        let req = get_request("/collections/cnt-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Collection document_count reconciliation tests
    // ====================================================================

    #[tokio::test]
    #[serial_test::serial]
    async fn reingest_same_id_same_collection_does_not_double_count() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Create collection
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "stable-col"}),
        );
        app.clone().oneshot(req).await.unwrap();

        // Ingest doc into collection
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "repeat-doc", "text": "first version"}],
                "collection": "stable-col"
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        // Verify count is 1
        let req = get_request("/collections/stable-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        // Re-ingest same doc ID into same collection
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "repeat-doc", "text": "second version"}],
                "collection": "stable-col"
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        // Count should still be 1, not 2
        let req = get_request("/collections/stable-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    /// A write that names a collection creates it, so it can be listed and
    /// deleted by that name straight away.
    ///
    /// It could not be. `/ingest` tagged the chunks with the collection — so a
    /// scoped search found them — and then incremented a counter on an entry
    /// nothing had inserted, which did nothing at all. The collection was
    /// missing from `GET /collections`, and `DELETE /collections/{name}`
    /// answered 404 for data that was plainly there. Only a restart made it
    /// appear, because hydration derives entries from the documents. Cleaning
    /// up meant deleting document by document.
    #[tokio::test]
    #[serial_test::serial]
    async fn ingest_registers_the_collection_it_names() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // No POST /collections first: the ingest alone must register it.
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{"id": "reg-d1", "text": "a document that names a collection"}],
                "collection": "reg-col",
            }),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        let req = get_request("/collections");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        let names: Vec<&str> = body["collections"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"reg-col"), "listed collections: {names:?}");

        // And it can be deleted by that name, without a restart in between.
        let req = Request::builder()
            .method("DELETE")
            .uri("/collections/reg-col")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn upsert_into_collection_increments_count() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Create collection
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "ups-col"}),
        );
        app.clone().oneshot(req).await.unwrap();

        // Upsert new doc into collection
        let req = json_request(
            "POST",
            "/documents",
            serde_json::json!({"id": "ups-d1", "text": "upsert content", "collection": "ups-col"}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        // Count should be 1
        let req = get_request("/collections/ups-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        // Upsert same doc again (same collection) — count stays 1
        let req = json_request(
            "POST",
            "/documents",
            serde_json::json!({"id": "ups-d1", "text": "updated content", "collection": "ups-col"}),
        );
        app.clone().oneshot(req).await.unwrap();

        let req = get_request("/collections/ups-col");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn upsert_moving_between_collections() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        // Create two collections
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "col-src"}),
        );
        app.clone().oneshot(req).await.unwrap();
        let req = json_request(
            "POST",
            "/collections",
            serde_json::json!({"name": "col-dst"}),
        );
        app.clone().oneshot(req).await.unwrap();

        // Upsert doc into col-src
        let req = json_request(
            "POST",
            "/documents",
            serde_json::json!({"id": "move-doc", "text": "moving doc", "collection": "col-src"}),
        );
        app.clone().oneshot(req).await.unwrap();

        // col-src=1, col-dst=0
        let req = get_request("/collections/col-src");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        let req = get_request("/collections/col-dst");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 0);

        // Upsert same doc into col-dst (move)
        let req = json_request(
            "POST",
            "/documents",
            serde_json::json!({"id": "move-doc", "text": "moved doc", "collection": "col-dst"}),
        );
        app.clone().oneshot(req).await.unwrap();

        // col-src=0, col-dst=1
        let req = get_request("/collections/col-src");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 0);

        let req = get_request("/collections/col-dst");
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["document_count"], 1);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn mixed_type_metadata_round_trips() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": [{
                    "id": "meta-test",
                    "text": "metadata test",
                    "metadata": {
                        "string_val": "hello",
                        "int_val": 42,
                        "bool_val": true,
                        "nested": {"key": "value"}
                    }
                }]
            }),
        );
        app.clone().oneshot(req).await.unwrap();

        let req = get_request("/documents/meta-test");
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["metadata"]["string_val"], "hello");
        assert_eq!(body["metadata"]["int_val"], 42);
        assert_eq!(body["metadata"]["bool_val"], true);
        assert_eq!(body["metadata"]["nested"]["key"], "value");

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Tenant credential binding tests
    // ====================================================================

    #[tokio::test]
    #[serial_test::serial]
    async fn insecure_mode_returns_enforcement_warning_header() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();

        let req = get_request("/documents");
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers().get("X-Tenant-Enforcement").is_some(),
            "insecure mode should return X-Tenant-Enforcement warning header"
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn insecure_mode_honours_the_spellings_it_used_to_drop() {
        // This switch alone accepted only `true` or `1`, and did not trim. An
        // operator who wrote `yes`, or whose console appended a space, got
        // authentication left ON and a 503 on every protected endpoint — which
        // reads like a broken build, not like a misspelt variable.
        for spelling in ["yes", "true ", "TRUE", "1"] {
            std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
            std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", spelling);
            let app = test_app();

            let resp = app.oneshot(get_request("/documents")).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "{spelling:?} should have turned the bypass on; a 503 here means \
                 the operator's value was read as off"
            );
            assert!(
                resp.headers().get("X-Tenant-Enforcement").is_some(),
                "{spelling:?} bypassed auth without saying so in a header"
            );
        }

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ========================================================================
    // Vector-write rollback regression
    //
    // When ``vector_store.upsert`` fails mid-request, the handler must leave
    // the in-memory store EXACTLY as it was before the request started:
    // no new documents, no
    // doc_to_vectors entries, and the previously inserted vectors of the
    // same request must be deleted from the underlying vector store.
    // ========================================================================

    /// Embedder that returns vectors of a wrong dimension on demand.  Pairing
    /// it with the default ``InMemoryVectorStore`` (constructed with
    /// ``BOW_DIMENSION = 384``) makes ``vector_store.upsert`` fail with
    /// "Vector dimension mismatch", which is the failure surface the
    /// handlers must roll back from.
    struct WrongDimEmbedder;

    #[async_trait::async_trait]
    impl EmbeddingProvider for WrongDimEmbedder {
        async fn embed(
            &self,
            texts: &[String],
        ) -> std::result::Result<Vec<Vec<f32>>, kumbukumbu_rag_core::embeddings::EmbeddingError>
        {
            // Fixed length 4 — different from BOW_DIMENSION.
            Ok(texts.iter().map(|_| vec![0.1f32; 4]).collect())
        }
        fn dims(&self) -> usize {
            4
        }
        fn name(&self) -> &str {
            "wrong-dim-test"
        }
    }

    fn faulty_app_state() -> AppState {
        AppState {
            metrics: Arc::new(Metrics::default()),
            store: Arc::new(RwLock::new(VectorStore::default())),
            embedder: Arc::new(WrongDimEmbedder),
            api_key: String::new(),
            allow_insecure: true,
            reranker: None,
            readiness: Arc::new(std::sync::Mutex::new(None)),
            write_sem: Arc::new(Semaphore::new(max_concurrent_writes())),
            hydration_ready: Arc::new(AtomicBool::new(true)),
            doc_locks: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    fn ingest_request(docs: serde_json::Value) -> axum::http::Request<Body> {
        json_request(
            "POST",
            "/ingest",
            serde_json::json!({
                "documents": docs,
                "chunk_size": 256,
                "overlap": 50,
            }),
        )
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn ingest_rolls_back_on_vector_upsert_failure() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        let state = faulty_app_state();
        let store_arc = state.store.clone();
        let app = build_router(state);

        let req = ingest_request(serde_json::json!([
            { "id": "d1", "text": "alpha beta gamma", "metadata": {} },
            { "id": "d2", "text": "delta epsilon zeta", "metadata": {} },
        ]));
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

        // Assert: NO partial state survived the failure.
        let store = store_arc.read().await;
        assert!(
            store.documents.is_empty(),
            "documents must not be committed when a vector upsert fails"
        );
        assert!(
            store.doc_to_vectors.is_empty(),
            "doc_to_vectors must not be committed when a vector upsert fails"
        );
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn upsert_document_rolls_back_on_vector_upsert_failure() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        let state = faulty_app_state();
        let store_arc = state.store.clone();
        let app = build_router(state);

        let req = json_request(
            "POST",
            "/documents",
            serde_json::json!({
                "id": "doc-x",
                "text": "some payload",
                "metadata": {},
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

        let store = store_arc.read().await;
        assert!(
            store.documents.is_empty(),
            "documents must not be committed when upsert fails"
        );
        assert!(
            store.doc_to_vectors.is_empty(),
            "doc_to_vectors must not be committed when upsert fails"
        );
    }

    // ====================================================================
    // Ingestion must NOT hold the metadata lock across remote
    // vector I/O — unrelated requests progress while the backend is delayed.
    // ====================================================================

    /// A backend whose vector writes are artificially slow, to prove the
    /// metadata lock is not held across remote I/O.
    struct SlowBackend {
        delay: std::time::Duration,
    }

    #[async_trait::async_trait]
    impl kumbukumbu_rag_core::VectorStore for SlowBackend {
        async fn upsert(
            &self,
            _id: u64,
            _v: Vec<f32>,
            _m: Option<serde_json::Value>,
        ) -> kumbukumbu_rag_core::Result<()> {
            tokio::time::sleep(self.delay).await;
            Ok(())
        }
        async fn upsert_batch(
            &self,
            _points: Vec<kumbukumbu_rag_core::Point>,
        ) -> kumbukumbu_rag_core::Result<()> {
            tokio::time::sleep(self.delay).await;
            Ok(())
        }
        async fn delete(&self, _id: u64) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        async fn search(
            &self,
            _q: &[f32],
            _k: usize,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            Ok(vec![])
        }
        async fn search_with_threshold(
            &self,
            _q: &[f32],
            _k: usize,
            _t: Option<f32>,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            Ok(vec![])
        }
        async fn count(&self) -> kumbukumbu_rag_core::Result<u64> {
            Ok(0)
        }
        async fn clear(&self) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        fn backend_name(&self) -> &str {
            "slow-test"
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn ingest_does_not_block_unrelated_requests_while_backend_delayed() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        let delay = std::time::Duration::from_millis(500);
        let store = VectorStore::with_backend(Box::new(SlowBackend { delay }), BOW_DIMENSION);
        let state = AppState {
            metrics: Arc::new(Metrics::default()),
            store: Arc::new(RwLock::new(store)),
            embedder: Arc::new(BowEmbeddingProvider),
            api_key: String::new(),
            allow_insecure: true,
            reranker: None,
            readiness: Arc::new(std::sync::Mutex::new(None)),
            write_sem: Arc::new(Semaphore::new(max_concurrent_writes())),
            hydration_ready: Arc::new(AtomicBool::new(true)),
            doc_locks: Arc::new(std::sync::Mutex::new(HashMap::new())),
        };
        let app = build_router(state);

        // Kick off an ingest that will stall for `delay` inside the backend.
        let app_bg = app.clone();
        let ingest = tokio::spawn(async move {
            let req = json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "slow", "text": "hello world"}]}),
            );
            app_bg.oneshot(req).await.unwrap()
        });

        // Let the ingest reach the slow backend upsert.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // An unrelated metadata read must return promptly — NOT blocked for the
        // full backend delay (which it would be if the write held the lock).
        let t = std::time::Instant::now();
        let resp = app
            .clone()
            .oneshot(get_request("/documents"))
            .await
            .unwrap();
        let elapsed = t.elapsed();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            elapsed < std::time::Duration::from_millis(250),
            "metadata read blocked by slow vector backend ({elapsed:?}) — the lock is held across remote I/O"
        );

        // The ingest still completes successfully.
        let ing = ingest.await.unwrap();
        assert_eq!(ing.status(), StatusCode::CREATED);
    }

    // ====================================================================
    // Readiness reflects backend health (503 when down); liveness
    // stays independent.
    // ====================================================================

    /// Backend whose health probe always fails (simulates a dead Qdrant).
    struct UnhealthyBackend;

    #[async_trait::async_trait]
    impl kumbukumbu_rag_core::VectorStore for UnhealthyBackend {
        async fn upsert(
            &self,
            _id: u64,
            _v: Vec<f32>,
            _m: Option<serde_json::Value>,
        ) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        async fn delete(&self, _id: u64) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        async fn search(
            &self,
            _q: &[f32],
            _k: usize,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            Ok(vec![])
        }
        async fn search_with_threshold(
            &self,
            _q: &[f32],
            _k: usize,
            _t: Option<f32>,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            Ok(vec![])
        }
        async fn count(&self) -> kumbukumbu_rag_core::Result<u64> {
            Ok(0)
        }
        async fn health(&self) -> kumbukumbu_rag_core::Result<()> {
            Err(kumbukumbu_rag_core::Error::from("backend down"))
        }
        async fn clear(&self) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        fn backend_name(&self) -> &str {
            "unhealthy-test"
        }
    }

    fn state_with_backend(backend: Box<dyn kumbukumbu_rag_core::VectorStore>) -> AppState {
        AppState {
            metrics: Arc::new(Metrics::default()),
            store: Arc::new(RwLock::new(VectorStore::with_backend(
                backend,
                BOW_DIMENSION,
            ))),
            embedder: Arc::new(BowEmbeddingProvider),
            api_key: String::new(),
            allow_insecure: true,
            reranker: None,
            readiness: Arc::new(std::sync::Mutex::new(None)),
            write_sem: Arc::new(Semaphore::new(max_concurrent_writes())),
            hydration_ready: Arc::new(AtomicBool::new(true)),
            doc_locks: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn readiness_ok_with_healthy_backend() {
        let app = build_router(state_with_backend(Box::new(
            kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION),
        )));
        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/health/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["ready"], true);
        assert_eq!(body["checks"]["store"], true);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn readiness_503_when_backend_unhealthy_but_liveness_ok() {
        let app = build_router(state_with_backend(Box::new(UnhealthyBackend)));

        // Readiness returns 503 so an orchestrator stops routing traffic.
        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/health/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["ready"], false);
        assert_eq!(body["checks"]["store"], false);

        // Liveness is independent and stays 200 (the process is up).
        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/health/live")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_search_result_carries_as_much_text_as_configured() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();
        let passage = "é word ".repeat(30);
        let ingest = serde_json::json!({
            "documents": [{"id": "long", "text": passage, "collection": "c"}]
        });
        let req = json_request_with_tenant("POST", "/ingest", ingest, "t", "a");
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        let mut texts = Vec::new();
        for setting in [None, Some("7"), Some("0")] {
            match setting {
                Some(chars) => std::env::set_var("KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS", chars),
                None => std::env::remove_var("KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS"),
            }
            for route in ["/search", "/search/c"] {
                let query = serde_json::json!({"query": "word", "k": 1});
                let req = json_request_with_tenant("POST", route, query, "t", "a");
                let resp = app.clone().oneshot(req).await.unwrap();
                let body = body_json(resp.into_body()).await;
                texts.push(body["results"][0]["text"].as_str().unwrap().to_string());
            }
        }
        std::env::remove_var("KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS");
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");

        assert_eq!(texts[0].trim(), passage.trim());
        assert_eq!(texts[2], "é word ...");
        assert_eq!(texts[4].trim(), passage.trim());
        assert_eq!(
            (&texts[1], &texts[3], &texts[5]),
            (&texts[0], &texts[2], &texts[4])
        );
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_document_stored_whole_does_not_come_back_whole() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::remove_var("KUMBUKUMBU_RAG_SEARCH_TEXT_CHARS");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();
        let document = serde_json::json!({"id": "big", "text": "word ".repeat(20_000)});
        let req = json_request_with_tenant("POST", "/documents", document, "t", "a");
        assert_eq!(
            app.clone().oneshot(req).await.unwrap().status(),
            StatusCode::CREATED
        );
        let query = serde_json::json!({"query": "word", "k": usize::MAX});
        let req = json_request_with_tenant("POST", "/search", query, "t", "a");
        let body = body_json(app.oneshot(req).await.unwrap().into_body()).await;
        let text = body["results"][0]["text"].as_str().unwrap();
        assert_eq!(text.chars().count(), 8192 + "...".len());
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn an_id_sent_twice_keeps_its_last_text_and_can_be_deleted() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();
        let found = |app: Router| async move {
            let query = serde_json::json!({"query": "first second", "k": 10});
            let req = json_request_with_tenant("POST", "/search", query, "t", "a");
            let body = body_json(app.oneshot(req).await.unwrap().into_body()).await;
            let results = body["results"].as_array().unwrap().iter();
            results
                .map(|r| r["text"].as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        };
        let ingest = serde_json::json!({"documents": [
            {"id": "d", "text": "first"}, {"id": "d", "text": "second"}
        ]});
        let req = json_request_with_tenant("POST", "/ingest", ingest, "t", "a");
        assert_eq!(
            app.clone().oneshot(req).await.unwrap().status(),
            StatusCode::CREATED
        );
        assert_eq!(found(app.clone()).await, ["second"]);

        let req =
            json_request_with_tenant("DELETE", "/documents/d", serde_json::json!({}), "t", "a");
        assert_eq!(
            app.clone().oneshot(req).await.unwrap().status(),
            StatusCode::OK
        );
        assert!(found(app).await.is_empty());
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_scope_that_cannot_be_read_is_refused() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();
        for header in ["x-tenant-id", "x-app-id", "x-workspace-id"] {
            let mut req = get_request("/documents");
            let name = axum::http::HeaderValue::from_bytes("café".as_bytes()).unwrap();
            req.headers_mut().insert(header, name);
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let body = body_json(resp.into_body()).await;
            assert!(body["error"].as_str().unwrap().contains(header));
        }
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn metadata_cannot_pass_for_the_documents_own_scope() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();
        let ingest = serde_json::json!({"documents": [{
            "id": "d", "text": "word", "metadata": {"_collection": "c", "kept": 1}
        }]});
        let req = json_request_with_tenant("POST", "/ingest", ingest, "t", "a");
        app.clone().oneshot(req).await.unwrap();
        let query = serde_json::json!({"query": "word"});
        let req = json_request_with_tenant("POST", "/search/c", query.clone(), "t", "a");
        let body = body_json(app.clone().oneshot(req).await.unwrap().into_body()).await;
        assert!(body["results"].as_array().unwrap().is_empty());
        let req = json_request_with_tenant("POST", "/search", query, "t", "a");
        let body = body_json(app.oneshot(req).await.unwrap().into_body()).await;
        assert_eq!(
            body["results"][0]["metadata"],
            serde_json::json!({"kept": 1})
        );
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    /// An ingest killed before its manifest, and a chunk whose document is gone.
    #[tokio::test]
    #[serial_test::serial]
    async fn chunks_without_a_manifest_do_not_keep_the_server_from_starting() {
        let flaky = Arc::new(FlakyBackend::new());
        let backend: Backend = flaky.clone();
        let scope = TenantScope {
            tenant_id: "t".to_string(),
            app_id: "a".to_string(),
            workspace_id: None,
        };
        let point = |id, doc: &str, published: bool| {
            let mut payload =
                build_chunk_payload(&HashMap::new(), doc, &scope, "word", "v1", &None, &None)
                    .unwrap();
            payload["_published"] = published.into();
            kumbukumbu_rag_core::Point {
                id,
                vector: manifest_sentinel_vector(),
                payload: Some(payload),
            }
        };
        let points = vec![point(1, "interrupted", false), point(2, "deleted", true)];
        backend.upsert_batch(points).await.unwrap();

        // A manifest may be among what a partial scan did not see.
        flaky.partial_scan.store(true, Ordering::Relaxed);
        let mut store = vs_with_backend_arc(backend.clone());
        assert!(!store.hydrate().await.complete);
        assert_eq!(backend.get_points(&[2]).await.unwrap().len(), 1);

        flaky.partial_scan.store(false, Ordering::Relaxed);
        let mut store = vs_with_backend_arc(backend.clone());
        assert!(store.hydrate().await.complete);
        assert!(store.documents.is_empty());
        assert_eq!(backend.get_points(&[2]).await.unwrap().len(), 0);
        assert_eq!(backend.get_points(&[1]).await.unwrap().len(), 1);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_document_survives_a_client_that_leaves_while_it_is_replaced() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        for route in ["/ingest", "/documents"] {
            let flaky = Arc::new(FlakyBackend::new());
            let app = build_router(state_from_store(vs_with_backend_arc(flaky.clone())));
            let write = |text: &str| {
                let document = serde_json::json!({"id": "d", "text": text});
                let body = match route {
                    "/ingest" => serde_json::json!({ "documents": [document] }),
                    _ => document,
                };
                json_request_with_tenant("POST", route, body, "t", "a")
            };
            app.clone().oneshot(write("word old")).await.unwrap();

            flaky.publish_ms.store(60, Ordering::Relaxed);
            let leaving = app.clone().oneshot(write("word new"));
            let gone = tokio::time::timeout(std::time::Duration::from_millis(90), leaving).await;
            assert!(gone.is_err(), "the request was to be dropped halfway");
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;

            let query = serde_json::json!({"query": "word"});
            let req = json_request_with_tenant("POST", "/search", query, "t", "a");
            let body = body_json(app.oneshot(req).await.unwrap().into_body()).await;
            assert_eq!(body["results"][0]["text"], "word new", "{route}: {body}");
        }
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ── Ingest request-level limits reject before expensive work ──
    fn _doc(id: &str, text: &str) -> DocumentInput {
        DocumentInput {
            id: id.into(),
            text: text.into(),
            metadata: HashMap::new(),
            domain: None,
            collection: None,
        }
    }
    fn _ingest_req(docs: Vec<DocumentInput>, chunk_size: usize, overlap: usize) -> IngestRequest {
        IngestRequest {
            documents: docs,
            chunk_size,
            overlap,
            domain: None,
            collection: None,
        }
    }

    #[test]
    #[serial_test::serial]
    fn ingest_rejects_empty() {
        assert!(matches!(
            validate_ingest(&_ingest_req(vec![], 256, 50)),
            Some((StatusCode::UNPROCESSABLE_ENTITY, _))
        ));
    }

    #[test]
    #[serial_test::serial]
    fn ingest_rejects_overlap_ge_chunk_size() {
        let r = _ingest_req(vec![_doc("d", "hi")], 100, 100);
        assert!(matches!(
            validate_ingest(&r),
            Some((StatusCode::UNPROCESSABLE_ENTITY, _))
        ));
    }

    #[test]
    #[serial_test::serial]
    fn ingest_accepts_valid_request() {
        let r = _ingest_req(vec![_doc("a", "hello world")], 256, 50);
        assert!(validate_ingest(&r).is_none());
    }

    #[test]
    #[serial_test::serial]
    fn ingest_rejects_too_many_documents() {
        std::env::set_var("KUMBUKUMBU_RAG_MAX_DOCUMENTS", "2");
        let r = _ingest_req(
            vec![_doc("a", "x"), _doc("b", "y"), _doc("c", "z")],
            256,
            50,
        );
        let v = validate_ingest(&r);
        std::env::remove_var("KUMBUKUMBU_RAG_MAX_DOCUMENTS");
        assert!(matches!(v, Some((StatusCode::PAYLOAD_TOO_LARGE, _))));
    }

    #[test]
    #[serial_test::serial]
    fn ingest_rejects_oversized_document() {
        std::env::set_var("KUMBUKUMBU_RAG_MAX_DOC_BYTES", "4");
        let r = _ingest_req(vec![_doc("a", "toolong")], 256, 50);
        let v = validate_ingest(&r);
        std::env::remove_var("KUMBUKUMBU_RAG_MAX_DOC_BYTES");
        assert!(matches!(v, Some((StatusCode::PAYLOAD_TOO_LARGE, _))));
    }

    /// 146 KB made the server hold 1.2 GB: the chunks were counted once made.
    #[test]
    #[serial_test::serial]
    fn ingest_rejects_an_overlap_that_multiplies_the_text() {
        let r = _ingest_req(vec![_doc("a", &"a".repeat(150_000))], 8192, 8191);
        assert!(matches!(
            validate_ingest(&r),
            Some((StatusCode::PAYLOAD_TOO_LARGE, _))
        ));
        // Under the number of chunks allowed, but 480 MB of them.
        let r = _ingest_req(vec![_doc("a", &"a".repeat(60_000))], 8192, 8191);
        let (code, message) = validate_ingest(&r).expect("refused");
        assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(message.contains("lower the overlap"), "{message}");
        // Spread over many documents, it is the same request.
        let docs = (0..100).map(|i| _doc(&i.to_string(), &"a".repeat(1_000)));
        assert!(validate_ingest(&_ingest_req(docs.collect(), 1000, 999)).is_some());
    }

    #[test]
    #[serial_test::serial]
    fn ingest_accepts_the_largest_ordinary_request() {
        let docs = (0..10).map(|i| _doc(&i.to_string(), &"a".repeat(1_000_000)));
        let mut r = _ingest_req(docs.collect(), 256, 50);
        for d in &mut r.documents {
            for i in 0..20 {
                d.metadata.insert(format!("field_{i}"), "a value".into());
            }
        }
        assert_eq!(validate_ingest(&r), None);
    }

    /// The estimate refuses requests, so it must never be under the truth.
    #[test]
    fn chunking_cost_bounds_what_chunk_text_makes() {
        for text in [
            "",
            "a",
            "hello world",
            "é日本語🙂 mixed",
            &"ab ".repeat(200),
        ] {
            for size in [1, 2, 3, 7, 64, 256, 8192] {
                for overlap in [0, 1, size / 2, size - 1] {
                    if overlap >= size {
                        continue;
                    }
                    let made = chunk_text(text, size, overlap);
                    let (count, bytes) = chunking_cost(text, size, overlap);
                    assert_eq!(count, made.len(), "{text:?} {size} {overlap}");
                    let real: usize = made.iter().map(String::len).sum();
                    assert!(real <= bytes, "{text:?} {size} {overlap}: {real} > {bytes}");
                }
            }
        }
    }

    fn _ingest_http(body: String) -> axum::http::Request<Body> {
        axum::http::Request::post("/ingest")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap()
    }
    fn _ingest_json(docs: usize, text: &str, metadata: &str) -> String {
        let docs: Vec<String> = (0..docs)
            .map(|i| format!(r#"{{"id":"{i}","text":"{text}","metadata":{metadata}}}"#))
            .collect();
        format!(
            r#"{{"documents":[{}],"chunk_size":8192,"overlap":0}}"#,
            docs.join(",")
        )
    }

    /// The server stopped at 2 MB, its library's default, under the documented 10.
    #[tokio::test]
    #[serial_test::serial]
    async fn ingest_takes_the_documented_10_mb_and_no_more() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();
        // As plain text, then with every character escaped: a 30 MB body.
        for text in ["a".repeat(1_000_000), r"\u00e9".repeat(500_000)] {
            let req = _ingest_http(_ingest_json(10, &text, "{}"));
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::CREATED);
        }
        let req = _ingest_http(_ingest_json(11, &"a".repeat(1_000_000), "{}"));
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = body_json(resp.into_body()).await;
        assert!(body["message"].as_str().unwrap().contains("aggregate"));
        // Over what the route reads at all.
        let req = _ingest_http(" ".repeat(max_ingest_body_bytes() + 1));
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    /// The other routes have no use for a large body.
    #[tokio::test]
    #[serial_test::serial]
    async fn search_still_stops_at_2_mb() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let mut req = _ingest_http(" ".repeat(2_100_000));
        *req.uri_mut() = "/search".parse().unwrap();
        let resp = test_app().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn ingest_weighs_metadata_before_parsing_it() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let metadata = format!(r#"{{"m":[{}0]}}"#, "[0],".repeat(300_000));
        let req = _ingest_http(_ingest_json(2, "hello", &metadata));
        let resp = test_app().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = body_json(resp.into_body()).await;
        assert!(body["message"]
            .as_str()
            .unwrap()
            .starts_with("metadata size"));
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    /// The two readings must refuse a malformed body as the single one did.
    #[tokio::test]
    #[serial_test::serial]
    async fn ingest_answers_a_malformed_body_as_before() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = test_app();
        for (body, code) in [
            ("{", StatusCode::BAD_REQUEST),
            (
                r#"{"documents":[{"id":"a"}]}"#,
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
            (
                r#"{"documents":[{"id":1,"text":"a"}]}"#,
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
            (
                r#"{"documents":[{"id":"a","text":"a","metadata":null}]}"#,
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
        ] {
            let resp = app
                .clone()
                .oneshot(_ingest_http(body.into()))
                .await
                .unwrap();
            assert_eq!(resp.status(), code, "{body}");
        }
        let mut req = _ingest_http(_ingest_json(1, "a", "{}"));
        req.headers_mut().remove("content-type");
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    /// Each chunk holds a copy: 100 KB of metadata on 50 000 chunks is 5 GB.
    #[test]
    #[serial_test::serial]
    fn ingest_rejects_metadata_that_the_chunks_multiply() {
        let refused = |r: &IngestRequest| {
            let (code, message) = validate_ingest(r).expect("refused");
            assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
            assert!(message.contains("shorten the metadata"), "{message}");
        };
        let mut r = _ingest_req(vec![_doc("a", &"a".repeat(50_000))], 1, 0);
        assert_eq!(validate_ingest(&r), None);
        r.documents[0]
            .metadata
            .insert("m".into(), "a".repeat(100_000).into());
        refused(&r);
        r.documents[0].metadata.clear();
        r.domain = Some("a".repeat(100_000));
        refused(&r);
    }

    #[test]
    #[serial_test::serial]
    fn ingest_rejects_oversized_aggregate() {
        std::env::set_var("KUMBUKUMBU_RAG_MAX_AGGREGATE_BYTES", "5");
        let r = _ingest_req(vec![_doc("a", "abc"), _doc("b", "def")], 256, 50);
        let v = validate_ingest(&r);
        std::env::remove_var("KUMBUKUMBU_RAG_MAX_AGGREGATE_BYTES");
        assert!(matches!(v, Some((StatusCode::PAYLOAD_TOO_LARGE, _))));
    }

    // ====================================================================
    // Search reranking (rerank flag, 501 fail-closed, mock reranker)
    // ====================================================================

    /// Build an insecure test state with an injected (optional) reranker,
    /// bypassing the env-driven `create_reranker()` boot path.
    fn rerank_test_state(
        reranker: Option<Arc<dyn kumbukumbu_rag_core::retrieval::Reranker>>,
    ) -> AppState {
        AppState {
            metrics: Arc::new(Metrics::default()),
            store: Arc::new(RwLock::new(VectorStore::default())),
            embedder: Arc::new(BowEmbeddingProvider),
            api_key: String::new(),
            allow_insecure: true,
            reranker,
            readiness: Arc::new(std::sync::Mutex::new(None)),
            write_sem: Arc::new(Semaphore::new(max_concurrent_writes())),
            hydration_ready: Arc::new(AtomicBool::new(true)),
            doc_locks: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    /// Two docs whose vector order differs from the mock rerank order:
    /// - "vec-top" shares 3 of 4 query tokens in a short doc (high cosine)
    ///   but does NOT contain the full query string (mock score 0.0);
    /// - "mock-top" contains the exact query phrase (mock score 1.0) but is
    ///   diluted with unrelated tokens (lower cosine).
    async fn ingest_rerank_fixture(app: &Router, collection: Option<&str>) {
        let mut d1 = serde_json::json!({"id": "vec-top", "text": "alpha beta gamma epsilon"});
        let mut d2 = serde_json::json!({
            "id": "mock-top",
            "text": "some filler intro alpha beta gamma delta plus many extra totally unrelated padding words",
        });
        if let Some(c) = collection {
            d1["collection"] = serde_json::json!(c);
            d2["collection"] = serde_json::json!(c);
        }
        let req = json_request(
            "POST",
            "/ingest",
            serde_json::json!({"documents": [d1, d2]}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn search_without_rerank_flag_is_unchanged() {
        // A reranker IS configured, but rerank is not requested (field absent)
        // → identical to today's behaviour, reranked=false.
        let state = rerank_test_state(Some(Arc::new(
            kumbukumbu_rag_core::retrieval::RemoteReranker::new("mock://rerank"),
        )));
        let app = build_router(state);
        ingest_rerank_fixture(&app, None).await;

        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "alpha beta gamma delta", "k": 5}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["reranked"], false);
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        // Vector order: the short high-overlap doc wins.
        assert_eq!(results[0]["id"], "vec-top");
        assert_eq!(results[1]["id"], "mock-top");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn search_rerank_without_configured_reranker_fails_closed_501() {
        let state = rerank_test_state(None);
        let app = build_router(state);
        ingest_rerank_fixture(&app, None).await;

        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "alpha beta gamma delta", "k": 5, "rerank": true}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["reranked"], false);
        assert!(body["results"].as_array().unwrap().is_empty());

        // The collection route fails closed the same way.
        let req = json_request(
            "POST",
            "/search/whatever",
            serde_json::json!({"query": "alpha beta gamma delta", "k": 5, "rerank": true}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn search_rerank_with_mock_reranker_inverts_vector_order() {
        let state = rerank_test_state(Some(Arc::new(
            kumbukumbu_rag_core::retrieval::RemoteReranker::new("mock://rerank"),
        )));
        let app = build_router(state);
        ingest_rerank_fixture(&app, None).await;

        // Baseline: vector order puts "vec-top" first.
        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "alpha beta gamma delta", "k": 2}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["results"][0]["id"], "vec-top");

        // Reranked: mock scores 1.0 for the doc containing the query string,
        // 0.0 otherwise → order inverts.
        let req = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "alpha beta gamma delta", "k": 2, "rerank": true}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["reranked"], true);
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["id"], "mock-top");
        assert_eq!(results[1]["id"], "vec-top");
        assert!(results[0]["score"].as_f64().unwrap() > results[1]["score"].as_f64().unwrap());
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn search_collection_rerank_with_mock_reranker() {
        let state = rerank_test_state(Some(Arc::new(
            kumbukumbu_rag_core::retrieval::RemoteReranker::new("mock://rerank"),
        )));
        let app = build_router(state);
        ingest_rerank_fixture(&app, Some("col-a")).await;

        let req = json_request(
            "POST",
            "/search/col-a",
            serde_json::json!({"query": "alpha beta gamma delta", "k": 2, "rerank": true}),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp.into_body()).await;
        assert_eq!(body["reranked"], true);
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["id"], "mock-top");
    }

    // ====================================================================
    // Test doubles + helpers (all in-memory, no live backend).
    // ====================================================================

    /// A backend that DELEGATES to an interior in-memory store but can be told
    /// to fail upserts and/or deletes on demand — for fault-injection.
    struct FlakyBackend {
        inner: kumbukumbu_rag_core::InMemoryVectorStore,
        fail_upsert: AtomicBool,
        fail_delete: AtomicBool,
        fail_read: AtomicBool,
        /// Batches written before one fails; `usize::MAX` never does.
        batches_left: AtomicUsize,
        /// How long each publication step takes.
        publish_ms: AtomicUsize,
        partial_scan: AtomicBool,
    }
    impl FlakyBackend {
        fn new() -> Self {
            Self {
                inner: kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION),
                fail_upsert: AtomicBool::new(false),
                fail_delete: AtomicBool::new(false),
                fail_read: AtomicBool::new(false),
                batches_left: AtomicUsize::new(usize::MAX),
                publish_ms: AtomicUsize::new(0),
                partial_scan: AtomicBool::new(false),
            }
        }
    }
    #[async_trait::async_trait]
    impl kumbukumbu_rag_core::VectorStore for FlakyBackend {
        async fn upsert(
            &self,
            id: u64,
            v: Vec<f32>,
            m: Option<serde_json::Value>,
        ) -> kumbukumbu_rag_core::Result<()> {
            if self.fail_upsert.load(Ordering::Relaxed) {
                return Err(kumbukumbu_rag_core::Error::from("injected upsert failure"));
            }
            self.inner.upsert(id, v, m).await
        }
        async fn upsert_batch(
            &self,
            points: Vec<kumbukumbu_rag_core::Point>,
        ) -> kumbukumbu_rag_core::Result<()> {
            if self.fail_upsert.load(Ordering::Relaxed) {
                return Err(kumbukumbu_rag_core::Error::from("injected upsert failure"));
            }
            if self.batches_left.fetch_sub(1, Ordering::Relaxed) == 0 {
                return Err(kumbukumbu_rag_core::Error::from("injected batch failure"));
            }
            self.inner.upsert_batch(points).await
        }
        async fn get_points(
            &self,
            ids: &[u64],
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::Point>> {
            if self.fail_read.load(Ordering::Relaxed) {
                return Err(kumbukumbu_rag_core::Error::from("injected read failure"));
            }
            self.inner.get_points(ids).await
        }
        async fn delete(&self, id: u64) -> kumbukumbu_rag_core::Result<()> {
            if self.fail_delete.load(Ordering::Relaxed) {
                return Err(kumbukumbu_rag_core::Error::from("injected delete failure"));
            }
            self.inner.delete(id).await
        }
        async fn delete_batch(&self, ids: Vec<u64>) -> kumbukumbu_rag_core::Result<()> {
            if self.fail_delete.load(Ordering::Relaxed) {
                return Err(kumbukumbu_rag_core::Error::from("injected delete failure"));
            }
            self.inner.delete_batch(ids).await
        }
        async fn delete_by_filter(
            &self,
            f: &kumbukumbu_rag_core::ScopeFilter,
        ) -> kumbukumbu_rag_core::Result<()> {
            if self.fail_delete.load(Ordering::Relaxed) {
                return Err(kumbukumbu_rag_core::Error::from("injected delete failure"));
            }
            self.inner.delete_by_filter(f).await
        }
        async fn set_payload(
            &self,
            ids: Vec<u64>,
            payload: serde_json::Value,
        ) -> kumbukumbu_rag_core::Result<()> {
            if self.fail_upsert.load(Ordering::Relaxed) {
                return Err(kumbukumbu_rag_core::Error::from("injected upsert failure"));
            }
            let pause = self.publish_ms.load(Ordering::Relaxed) as u64;
            tokio::time::sleep(std::time::Duration::from_millis(pause)).await;
            self.inner.set_payload(ids, payload).await
        }
        async fn search(
            &self,
            q: &[f32],
            k: usize,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            self.inner.search(q, k).await
        }
        async fn search_with_threshold(
            &self,
            q: &[f32],
            k: usize,
            t: Option<f32>,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            self.inner.search_with_threshold(q, k, t).await
        }
        async fn search_scoped(
            &self,
            q: &[f32],
            k: usize,
            t: Option<f32>,
            f: &kumbukumbu_rag_core::ScopeFilter,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            self.inner.search_scoped(q, k, t, f).await
        }
        async fn scroll_all(
            &self,
        ) -> kumbukumbu_rag_core::Result<kumbukumbu_rag_core::ScrollAllResult> {
            let mut all = self.inner.scroll_all().await?;
            all.complete &= !self.partial_scan.load(Ordering::Relaxed);
            Ok(all)
        }
        async fn count(&self) -> kumbukumbu_rag_core::Result<u64> {
            self.inner.count().await
        }
        async fn clear(&self) -> kumbukumbu_rag_core::Result<()> {
            self.inner.clear().await
        }
        fn backend_name(&self) -> &str {
            "flaky-test"
        }
    }

    /// A backend whose scroll is always TRUNCATED (complete=false) — simulates
    /// KUMBUKUMBU_RAG_HYDRATE_MAX exhaustion for the hydration-completeness gate.
    struct TruncatingBackend;
    #[async_trait::async_trait]
    impl kumbukumbu_rag_core::VectorStore for TruncatingBackend {
        async fn upsert(
            &self,
            _id: u64,
            _v: Vec<f32>,
            _m: Option<serde_json::Value>,
        ) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        async fn delete(&self, _id: u64) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        async fn search(
            &self,
            _q: &[f32],
            _k: usize,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            Ok(vec![])
        }
        async fn search_with_threshold(
            &self,
            _q: &[f32],
            _k: usize,
            _t: Option<f32>,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            Ok(vec![])
        }
        async fn scroll_all(
            &self,
        ) -> kumbukumbu_rag_core::Result<kumbukumbu_rag_core::ScrollAllResult> {
            Ok(kumbukumbu_rag_core::ScrollAllResult {
                points: vec![],
                complete: false,
                reason: Some("HYDRATE_MAX".into()),
            })
        }
        async fn count(&self) -> kumbukumbu_rag_core::Result<u64> {
            Ok(0)
        }
        async fn clear(&self) -> kumbukumbu_rag_core::Result<()> {
            Ok(())
        }
        fn backend_name(&self) -> &str {
            "truncating-test"
        }
    }

    // ---- The embedding recipe a collection was built with -------------------
    //
    // Vectors made by two different models are not comparable: they sit in
    // different regions of the space, so a search returns the wrong neighbours
    // and nothing fails. These check the record is kept, survives a restart,
    // and that a change is refused rather than served.

    /// A collection, created through the API, over a backend a "restart" reuses.
    async fn collection_over(backend: Backend, name: &str) {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let app = build_router(state_from_store(vs_with_backend_arc(backend)));
        let resp = app
            .oneshot(json_request(
                "POST",
                "/collections",
                serde_json::json!({"name": name}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
    }

    /// What a fresh process sees over the same backend.
    async fn after_restart(backend: Backend) -> VectorStore {
        let mut restored = vs_with_backend_arc(backend);
        restored.hydrate().await;
        restored
    }

    fn only_recipe(store: &VectorStore) -> Option<String> {
        assert_eq!(
            store.collections.len(),
            1,
            "expected exactly one collection"
        );
        store
            .collections
            .values()
            .next()
            .unwrap()
            .embedding_recipe
            .clone()
    }

    #[tokio::test]
    async fn the_recipe_that_built_a_collection_survives_a_restart() {
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        collection_over(backend.clone(), "rec-1").await;

        // In the manifest, not just in memory: a fresh store reads it back.
        let restored = after_restart(backend).await;

        assert_eq!(only_recipe(&restored).as_deref(), Some("bow-fallback"));
    }

    #[tokio::test]
    async fn the_same_model_is_let_through() {
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        collection_over(backend.clone(), "rec-2").await;
        let mut restored = after_restart(backend).await;

        verify_embedding_recipes(&mut restored, "bow-fallback", false).await;

        assert_eq!(only_recipe(&restored).as_deref(), Some("bow-fallback"));
    }

    #[tokio::test]
    #[should_panic(expected = "EMBEDDING RECIPE")]
    async fn a_different_model_refuses_to_start() {
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        collection_over(backend.clone(), "rec-3").await;
        let mut restored = after_restart(backend).await;

        // Serving here would answer every search with the wrong neighbours and
        // report nothing, so refusing to start is the lesser harm.
        verify_embedding_recipes(&mut restored, "onnx:e5@cd34/pre(passage: |query: )", false).await;
    }

    #[tokio::test]
    async fn a_rebaseline_moves_the_record_and_writes_it_down() {
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        collection_over(backend.clone(), "rec-4").await;
        let mut restored = after_restart(backend.clone()).await;

        verify_embedding_recipes(
            &mut restored,
            "remote:https://api.mistral.ai/mistral-embed@1024",
            true,
        )
        .await;

        // Durable, not just in this process: the NEXT restart must agree, or
        // the one after it would refuse what this one blessed.
        let again = after_restart(backend).await;
        assert_eq!(
            only_recipe(&again).as_deref(),
            Some("remote:https://api.mistral.ai/mistral-embed@1024")
        );
    }

    #[tokio::test]
    async fn an_adopted_recipe_is_written_down_so_the_next_restart_can_compare() {
        // A collection older than this guard — or derived from a document that
        // named it — has vectors and no recipe. It is adopted rather than
        // refused. The adoption has to PERSIST: if it did not, every restart
        // would adopt whatever was running then, and the guard would never
        // catch anything on that collection.
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        collection_over(backend.clone(), "rec-5").await;
        let mut restored = after_restart(backend.clone()).await;

        // Forget the recipe, as a pre-guard manifest would have it.
        for col in restored.collections.values_mut() {
            col.embedding_recipe = None;
        }
        verify_embedding_recipes(&mut restored, "bow-fallback", false).await;

        let again = after_restart(backend.clone()).await;
        assert_eq!(
            only_recipe(&again).as_deref(),
            Some("bow-fallback"),
            "the adoption did not reach the manifest, so nothing was learned"
        );
    }

    #[tokio::test]
    #[should_panic(expected = "EMBEDDING RECIPE")]
    async fn a_change_after_an_adoption_is_caught() {
        // The other half of the test above: writing the adopted recipe down is
        // only worth doing if it then CATCHES a change. Same sequence, one more
        // restart, a different model.
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        collection_over(backend.clone(), "rec-6").await;

        let mut pre_guard = after_restart(backend.clone()).await;
        for col in pre_guard.collections.values_mut() {
            col.embedding_recipe = None;
        }
        verify_embedding_recipes(&mut pre_guard, "bow-fallback", false).await;

        let mut next = after_restart(backend).await;
        verify_embedding_recipes(&mut next, "onnx:e5@cd34/sym", false).await;
    }

    /// Build a VectorStore around a SHARED backend Arc (so a "restart" can build
    /// a second store over the same durable backend and hydrate from it).
    fn vs_with_backend_arc(backend: Backend) -> VectorStore {
        VectorStore {
            documents: HashMap::new(),
            collections: HashMap::new(),
            backend,
            dim: BOW_DIMENSION,
            doc_to_vectors: HashMap::new(),
            pending_gc: Vec::new(),
            hydration_complete: true,
        }
    }

    fn state_from_store(store: VectorStore) -> AppState {
        let hydration = store.hydration_complete;
        AppState {
            metrics: Arc::new(Metrics::default()),
            store: Arc::new(RwLock::new(store)),
            embedder: Arc::new(BowEmbeddingProvider),
            api_key: String::new(),
            allow_insecure: true,
            reranker: None,
            readiness: Arc::new(std::sync::Mutex::new(None)),
            write_sem: Arc::new(Semaphore::new(max_concurrent_writes())),
            hydration_ready: Arc::new(AtomicBool::new(hydration)),
            doc_locks: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    fn req_ws(
        method: &str,
        uri: &str,
        body: serde_json::Value,
        tenant: &str,
        app: &str,
        ws: Option<&str>,
    ) -> axum::http::Request<Body> {
        let mut b = axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .header("x-tenant-id", tenant)
            .header("x-app-id", app);
        if let Some(w) = ws {
            b = b.header("x-workspace-id", w);
        }
        b.body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    }
    fn get_ws(uri: &str, tenant: &str, app: &str, ws: Option<&str>) -> axum::http::Request<Body> {
        let mut b = axum::http::Request::builder()
            .method("GET")
            .uri(uri)
            .header("x-tenant-id", tenant)
            .header("x-app-id", app);
        if let Some(w) = ws {
            b = b.header("x-workspace-id", w);
        }
        b.body(Body::empty()).unwrap()
    }
    fn del_ws(uri: &str, tenant: &str, app: &str, ws: Option<&str>) -> axum::http::Request<Body> {
        let mut b = axum::http::Request::builder()
            .method("DELETE")
            .uri(uri)
            .header("x-tenant-id", tenant)
            .header("x-app-id", app);
        if let Some(w) = ws {
            b = b.header("x-workspace-id", w);
        }
        b.body(Body::empty()).unwrap()
    }

    // ====================================================================
    // Same doc id + collection in TWO workspaces stay independent across
    // search / get / list / re-ingest / delete / restart.
    // ====================================================================
    #[tokio::test]
    #[serial_test::serial]
    async fn workspace_isolation_no_cross_overwrite_and_restart() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");

        // Shared in-memory backend simulates the durable store across "restart".
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        let app = build_router(state_from_store(vs_with_backend_arc(backend.clone())));

        // SAME doc id + SAME collection id in two workspaces.
        for (ws, text) in [
            ("w1", "workspace one alpha content"),
            ("w2", "workspace two beta content"),
        ] {
            let r = req_ws(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "shared", "text": text, "collection": "col"}]}),
                "t",
                "a",
                Some(ws),
            );
            assert_eq!(
                app.clone().oneshot(r).await.unwrap().status(),
                StatusCode::CREATED
            );
        }

        // GET is workspace-scoped: each sees its own text.
        let b = body_json(
            app.clone()
                .oneshot(get_ws("/documents/shared", "t", "a", Some("w1")))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(b["text"], "workspace one alpha content");
        let b = body_json(
            app.clone()
                .oneshot(get_ws("/documents/shared", "t", "a", Some("w2")))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(b["text"], "workspace two beta content");

        // LIST is workspace-scoped: exactly one doc each.
        let b = body_json(
            app.clone()
                .oneshot(get_ws("/documents", "t", "a", Some("w1")))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(b["total"], 1);

        // SEARCH is workspace-scoped.
        let r = req_ws(
            "POST",
            "/search",
            serde_json::json!({"query": "beta content", "k": 10}),
            "t",
            "a",
            Some("w2"),
        );
        let b = body_json(app.clone().oneshot(r).await.unwrap().into_body()).await;
        let res = b["results"].as_array().unwrap();
        assert_eq!(res.len(), 1);
        assert!(res[0]["text"].as_str().unwrap().contains("workspace two"));

        // DELETE in w1 must NOT touch w2.
        assert_eq!(
            app.clone()
                .oneshot(del_ws("/documents/shared", "t", "a", Some("w1")))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            app.clone()
                .oneshot(get_ws("/documents/shared", "t", "a", Some("w1")))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            app.clone()
                .oneshot(get_ws("/documents/shared", "t", "a", Some("w2")))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        // "RESTART": build a fresh store over the same backend and hydrate.
        let mut restored = vs_with_backend_arc(backend.clone());
        let report = restored.hydrate().await;
        assert!(report.complete);
        let app2 = build_router(state_from_store(restored));
        // w2's doc (full text + collection) survived; w1's is gone.
        let b = body_json(
            app2.clone()
                .oneshot(get_ws("/documents/shared", "t", "a", Some("w2")))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(b["text"], "workspace two beta content");
        assert_eq!(
            app2.clone()
                .oneshot(get_ws("/documents/shared", "t", "a", Some("w1")))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Fault-injected upsert failure BEFORE publish leaves the
    // previously-published version intact (no data loss); idempotent retry;
    // concurrent same-doc ingests converge.
    // ====================================================================
    #[tokio::test]
    #[serial_test::serial]
    async fn upsert_failure_before_publish_preserves_prior_version() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        let fb = Arc::new(FlakyBackend::new());
        let app = build_router(state_from_store(vs_with_backend_arc(fb.clone())));

        // Publish v1.
        let r = json_request(
            "POST",
            "/ingest",
            serde_json::json!({"documents": [{"id": "d", "text": "alpha one unique searchable"}]}),
        );
        assert_eq!(
            app.clone().oneshot(r).await.unwrap().status(),
            StatusCode::CREATED
        );

        // Inject failure and try to publish v2 (different content → disjoint ids).
        fb.fail_upsert.store(true, Ordering::Relaxed);
        let r = json_request(
            "POST",
            "/ingest",
            serde_json::json!({"documents": [{"id": "d", "text": "beta two totally different"}]}),
        );
        assert_eq!(
            app.clone().oneshot(r).await.unwrap().status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );

        // v1 is STILL searchable — the failed upsert deleted nothing published.
        fb.fail_upsert.store(false, Ordering::Relaxed);
        let r = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": "alpha one unique searchable", "k": 5}),
        );
        let b = body_json(app.clone().oneshot(r).await.unwrap().into_body()).await;
        assert!(
            b["results"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x["id"] == "d"),
            "prior version must survive a failed re-ingest"
        );
        // And the doc still reads v1 content.
        let b = body_json(
            app.clone()
                .oneshot(get_request("/documents/d"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(b["text"], "alpha one unique searchable");
    }

    /// The same text again reuses its published ids: staging them hides them, and
    /// a batch that fails halfway must not leave the document unsearchable.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_reingest_that_fails_halfway_leaves_the_document_searchable() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_EMBED_BATCH_SIZE", "2");
        let fb = Arc::new(FlakyBackend::new());
        let app = build_router(state_from_store(vs_with_backend_arc(fb.clone())));
        let words: Vec<String> = (0..40).map(|i| format!("word{i}")).collect();
        let ingest = || {
            json_request(
                "POST",
                "/ingest",
                serde_json::json!({
                    "documents": [{"id": "d", "text": words.join(" ")}],
                    "chunk_size": 40, "overlap": 0
                }),
            )
        };
        let r = app.clone().oneshot(ingest()).await.unwrap();
        assert_eq!(r.status(), StatusCode::CREATED);
        let published = || async {
            let all = fb.inner.scroll_all().await.unwrap();
            all.points
                .iter()
                .filter(|p| p.payload.as_ref().unwrap()["_published"] == true)
                .count()
        };
        let before = published().await;
        assert!(before > 4, "several batches: {before}");

        fb.batches_left.store(1, Ordering::Relaxed);
        let r = app.clone().oneshot(ingest()).await.unwrap();
        std::env::remove_var("KUMBUKUMBU_RAG_EMBED_BATCH_SIZE");
        assert_eq!(r.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(published().await, before);
    }

    /// Text and metadata are read from the backend, for the page asked and no
    /// more; a backend that does not answer is a 503, never "not found".
    #[tokio::test]
    #[serial_test::serial]
    async fn documents_are_read_from_the_backend() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        let fb = Arc::new(FlakyBackend::new());
        let app = build_router(state_from_store(vs_with_backend_arc(fb.clone())));
        let docs: Vec<_> = (0..5)
            .map(|i| {
                serde_json::json!({
                    "id": format!("d{i}"), "text": format!("text of {i}"),
                    "metadata": {"n": i}, "collection": "c", "domain": "dom"
                })
            })
            .collect();
        let r = json_request("POST", "/ingest", serde_json::json!({"documents": docs}));
        let r = app.clone().oneshot(r).await.unwrap();
        assert_eq!(r.status(), StatusCode::CREATED);

        let get = |uri: &'static str| app.clone().oneshot(get_request(uri));
        let b = body_json(get("/documents/d3").await.unwrap().into_body()).await;
        assert_eq!(b["text"], "text of 3");
        assert_eq!(b["metadata"], serde_json::json!({"n": 3}));
        assert_eq!(
            (&b["collection"], &b["domain"]),
            (&"c".into(), &"dom".into())
        );
        assert!(b["version"].is_string() && b["created_at"].is_string());

        let r = get("/documents?limit=2&offset=1").await.unwrap();
        let b = body_json(r.into_body()).await;
        assert_eq!(b["total"], 5);
        let page: Vec<_> = b["documents"].as_array().unwrap().iter().collect();
        assert_eq!(page.len(), 2);
        assert_eq!(
            (&page[0]["id"], &page[1]["id"]),
            (&"d1".into(), &"d2".into())
        );
        assert_eq!(page[1]["text"], "text of 2");

        fb.fail_read.store(true, Ordering::Relaxed);
        for uri in ["/documents/d3", "/documents"] {
            let r = get(uri).await.unwrap();
            assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        }
        let r = get("/documents/nobody").await.unwrap();
        assert_eq!(r.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn idempotent_reingest_and_concurrent_converge() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let fb = Arc::new(FlakyBackend::new());
        let app = build_router(state_from_store(vs_with_backend_arc(fb.clone())));

        // Response-loss-after-commit ⇒ client retries identical content. Same
        // ids ⇒ idempotent: one doc, backend point count stable.
        for _ in 0..3 {
            let r = json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "d", "text": "same content here"}]}),
            );
            assert_eq!(
                app.clone().oneshot(r).await.unwrap().status(),
                StatusCode::CREATED
            );
        }
        let b = body_json(
            app.clone()
                .oneshot(get_request("/documents"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(b["total"], 1);
        // 1 chunk + 1 manifest = 2 points, never multiplied by the retries.
        assert_eq!(fb.count().await.unwrap(), 2);

        // Two concurrent ingests of the SAME doc (different content) converge to
        // a single consistent doc.
        let a1 = app.clone();
        let a2 = app.clone();
        let f1 = tokio::spawn(async move {
            a1.oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "c", "text": "concurrent version one"}]}),
            ))
            .await
            .unwrap()
        });
        let f2 = tokio::spawn(async move {
            a2.oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "c", "text": "concurrent version two"}]}),
            ))
            .await
            .unwrap()
        });
        assert_eq!(f1.await.unwrap().status(), StatusCode::CREATED);
        assert_eq!(f2.await.unwrap().status(), StatusCode::CREATED);
        // Exactly one doc "c"; its stored text is consistent with what search returns.
        let g = body_json(
            app.clone()
                .oneshot(get_request("/documents/c"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        let stored = g["text"].as_str().unwrap().to_string();
        let r = json_request(
            "POST",
            "/search",
            serde_json::json!({"query": stored.clone(), "k": 5}),
        );
        let b = body_json(app.clone().oneshot(r).await.unwrap().into_body()).await;
        assert!(
            b["results"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x["id"] == "c"),
            "converged doc must be searchable and consistent"
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // On backend delete failure the handler fails CLOSED (503) and the doc
    // stays consistently present/searchable; after a successful delete it's gone.
    // ====================================================================
    #[tokio::test]
    #[serial_test::serial]
    async fn delete_fails_closed_then_succeeds() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let fb = Arc::new(FlakyBackend::new());
        let app = build_router(state_from_store(vs_with_backend_arc(fb.clone())));

        let r = json_request(
            "POST",
            "/ingest",
            serde_json::json!({"documents": [{"id": "d", "text": "deletable content xyz"}]}),
        );
        assert_eq!(
            app.clone().oneshot(r).await.unwrap().status(),
            StatusCode::CREATED
        );

        // Backend delete fails ⇒ handler returns retryable 503, NOT 200.
        fb.fail_delete.store(true, Ordering::Relaxed);
        let resp = app
            .clone()
            .oneshot(get_request_delete("/documents/d"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        // Doc is still consistently present AND searchable (nothing half-deleted).
        assert_eq!(
            app.clone()
                .oneshot(get_request("/documents/d"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        let b = body_json(
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "deletable content xyz", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(
            b["results"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x["id"] == "d"),
            "a doc whose durable delete failed must remain searchable"
        );

        // Now the delete succeeds ⇒ gone from get AND search.
        fb.fail_delete.store(false, Ordering::Relaxed);
        assert_eq!(
            app.clone()
                .oneshot(get_request_delete("/documents/d"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            app.clone()
                .oneshot(get_request("/documents/d"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let b = body_json(
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "deletable content xyz", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(
            !b["results"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x["id"] == "d"),
            "content must be gone from search after a confirmed delete"
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    fn get_request_delete(uri: &str) -> axum::http::Request<Body> {
        axum::http::Request::builder()
            .method("DELETE")
            .uri(uri)
            .header("x-tenant-id", "default_tenant")
            .header("x-app-id", "default_app")
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn collection_delete_fails_closed() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let fb = Arc::new(FlakyBackend::new());
        let app = build_router(state_from_store(vs_with_backend_arc(fb.clone())));

        app.clone()
            .oneshot(json_request(
                "POST",
                "/collections",
                serde_json::json!({"name": "c"}),
            ))
            .await
            .unwrap();
        app.clone()
            .oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "d", "text": "in c"}], "collection": "c"}),
            ))
            .await
            .unwrap();

        fb.fail_delete.store(true, Ordering::Relaxed);
        let resp = app
            .clone()
            .oneshot(get_request_delete("/collections/c"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        // Collection still present (metadata intact) after the failed purge.
        assert_eq!(
            app.clone()
                .oneshot(get_request("/collections/c"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Server-level restart reconstruction + HYDRATE_MAX gate.
    // ====================================================================
    #[tokio::test]
    #[serial_test::serial]
    async fn restart_reconstructs_docs_collections_cleanup_delete_reset() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        let app = build_router(state_from_store(vs_with_backend_arc(backend.clone())));

        // Collection with a timestamp, and a multi-chunk doc (full text).
        app.clone()
            .oneshot(json_request(
                "POST",
                "/collections",
                serde_json::json!({"name": "col"}),
            ))
            .await
            .unwrap();
        let long_text = "chunk boundary alpha ".repeat(40); // > chunk_size ⇒ multiple chunks
        app.clone().oneshot(json_request("POST", "/ingest", serde_json::json!({
            "documents": [{"id": "big", "text": long_text, "collection": "col"}], "chunk_size": 64, "overlap": 8
        }))).await.unwrap();
        let created_at = {
            let b = body_json(
                app.clone()
                    .oneshot(get_request("/collections/col"))
                    .await
                    .unwrap()
                    .into_body(),
            )
            .await;
            b["created_at"].as_str().unwrap().to_string()
        };

        // "Restart": fresh store over the same backend + hydrate.
        let mut restored = vs_with_backend_arc(backend.clone());
        assert!(restored.hydrate().await.complete);
        let app = build_router(state_from_store(restored));

        // Full document text + all chunk ids reconstructed from the manifest.
        let b = body_json(
            app.clone()
                .oneshot(get_request("/documents/big"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(
            b["text"], long_text,
            "full document text must survive restart via the manifest"
        );
        // Collection metadata + timestamp preserved (not regenerated).
        let b = body_json(
            app.clone()
                .oneshot(get_request("/collections/col"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(
            b["created_at"], created_at,
            "collection created_at must be preserved across restart"
        );
        assert_eq!(b["document_count"], 1);

        // Shorter re-ingestion cleans up the old (larger) version's chunks.
        let before = backend.count().await.unwrap();
        app.clone()
            .oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({
                    "documents": [{"id": "big", "text": "tiny", "collection": "col"}]
                }),
            ))
            .await
            .unwrap();
        let after = backend.count().await.unwrap();
        assert!(
            after < before,
            "re-ingest to shorter content must GC old chunks ({before} -> {after})"
        );
        let b = body_json(
            app.clone()
                .oneshot(get_request("/documents/big"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(b["text"], "tiny");

        // Delete then tenant reset both clear cleanly post-restart.
        assert_eq!(
            app.clone()
                .oneshot(get_request_delete("/documents/big"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            app.clone()
                .oneshot(json_request("POST", "/admin/reset", serde_json::json!({})))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            backend.count().await.unwrap(),
            0,
            "reset must purge every backend point for the tenant"
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn incomplete_hydration_gates_readiness_503() {
        // A truncated scroll ⇒ hydrate reports incomplete ⇒ readiness 503 even
        // though the (fake) backend health is fine; liveness stays independent.
        let mut store = vs_with_backend_arc(Arc::new(TruncatingBackend));
        let report = store.hydrate().await;
        assert!(
            !report.complete,
            "truncated scroll must be reported incomplete"
        );
        assert!(!store.hydration_complete);

        let app = build_router(state_from_store(store));
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method("GET")
                    .uri("/health/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let b = body_json(resp.into_body()).await;
        assert_eq!(b["ready"], false);
        assert_eq!(b["checks"]["hydration"], false);
        // Liveness independent.
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("GET")
                    .uri("/health/live")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ====================================================================
    // Searches keep returning while a write waits on a SLOW backend.
    // ====================================================================
    #[tokio::test]
    #[serial_test::serial]
    async fn search_not_blocked_by_slow_write() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        let delay = std::time::Duration::from_millis(500);
        let app = build_router(state_from_store(vs_with_backend_arc(Arc::new(
            SlowBackend { delay },
        ))));

        // Stall a write inside the slow backend.
        let bg = app.clone();
        let ingest = tokio::spawn(async move {
            bg.oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "s", "text": "hello world"}]}),
            ))
            .await
            .unwrap()
        });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // A concurrent SEARCH must return promptly — reads never wait on writes.
        let t = std::time::Instant::now();
        let resp = app
            .clone()
            .oneshot(json_request(
                "POST",
                "/search",
                serde_json::json!({"query": "anything", "k": 5}),
            ))
            .await
            .unwrap();
        let elapsed = t.elapsed();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            elapsed < std::time::Duration::from_millis(250),
            "search blocked by in-flight slow write ({elapsed:?})"
        );
        assert_eq!(ingest.await.unwrap().status(), StatusCode::CREATED);
    }

    // ====================================================================
    // Live: server-level restart against a REAL Qdrant — exercises the
    // manifest publish/hydrate path end-to-end. Gated on KUMBUKUMBU_RAG_QDRANT_URL.
    // ====================================================================
    async fn qdrant_backend_or_skip(coll: &str) -> Option<Backend> {
        let url = match std::env::var("KUMBUKUMBU_RAG_QDRANT_URL") {
            Ok(u) if !u.trim().is_empty() => u,
            _ => return None,
        };
        let cfg = kumbukumbu_rag_core::QdrantVectorStoreConfig::new(url, coll, BOW_DIMENSION)
            .with_metric("cosine");
        let store = kumbukumbu_rag_core::QdrantVectorStore::new(cfg)
            .await
            .ok()?;
        store.clear().await.ok()?;
        Some(Arc::new(store))
    }

    #[tokio::test]
    #[ignore]
    #[serial_test::serial]
    async fn live_qdrant_server_restart_roundtrip() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let Some(backend) = qdrant_backend_or_skip("kumbukumbu_server_restart_test").await else {
            return;
        };

        let app = build_router(state_from_store(vs_with_backend_arc(backend.clone())));
        app.clone()
            .oneshot(json_request(
                "POST",
                "/collections",
                serde_json::json!({"name": "col"}),
            ))
            .await
            .unwrap();
        let long_text = "server restart alpha beta ".repeat(30);
        app.clone().oneshot(json_request("POST", "/ingest", serde_json::json!({
            "documents": [{"id": "big", "text": long_text, "collection": "col"}], "chunk_size": 64, "overlap": 8
        }))).await.unwrap();
        let created_at = body_json(
            app.clone()
                .oneshot(get_request("/collections/col"))
                .await
                .unwrap()
                .into_body(),
        )
        .await["created_at"]
            .as_str()
            .unwrap()
            .to_string();

        // Restart: a brand-new Qdrant client over the same collection + hydrate.
        let backend2 = qdrant_reopen("kumbukumbu_server_restart_test").await;
        let mut restored = vs_with_backend_arc(backend2.clone());
        assert!(restored.hydrate().await.complete);
        let app = build_router(state_from_store(restored));

        let b = body_json(
            app.clone()
                .oneshot(get_request("/documents/big"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(
            b["text"], long_text,
            "full doc text restored from manifest on real Qdrant"
        );
        let b = body_json(
            app.clone()
                .oneshot(get_request("/collections/col"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(
            b["created_at"], created_at,
            "collection timestamp preserved on real Qdrant"
        );

        // Search excludes manifests (only the chunk _kind is returned).
        let b = body_json(
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "server restart alpha", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(b["results"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["id"] == "big"));

        // Delete + reset clear the backend fully.
        assert_eq!(
            app.clone()
                .oneshot(get_request_delete("/documents/big"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            app.clone()
                .oneshot(json_request("POST", "/admin/reset", serde_json::json!({})))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(backend2.count().await.unwrap(), 0);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    async fn qdrant_reopen(coll: &str) -> Backend {
        let url = std::env::var("KUMBUKUMBU_RAG_QDRANT_URL").unwrap();
        let cfg = kumbukumbu_rag_core::QdrantVectorStoreConfig::new(url, coll, BOW_DIMENSION)
            .with_metric("cosine");
        Arc::new(
            kumbukumbu_rag_core::QdrantVectorStore::new(cfg)
                .await
                .unwrap(),
        )
    }

    // ── Live: upgrade a PRE-MANIFEST *real Qdrant* collection. Exercises the
    // string-chunk-id round-trip that the in-memory backend can't surface (Qdrant
    // corrupts large numeric payload ids). Gated on KUMBUKUMBU_RAG_QDRANT_URL. ──
    #[tokio::test]
    #[ignore]
    #[serial_test::serial]
    async fn live_qdrant_legacy_migration_and_restart() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let coll = "kumbukumbu_legacy_migration_test";
        let Some(backend) = qdrant_backend_or_skip(coll).await else {
            return;
        };

        // Seed legacy chunks (no `_kind`, no manifest) with big stable-style ids
        // (> 2^53) so the migrated manifest's chunk ids MUST survive the round-trip.
        // Full de-overlap + checksum metadata so the strict migration reconstructs
        // and verifies (overlap=0 ⇒ de-overlap is an ordered concat here).
        let full = "first half tokenssecond half tokens";
        let checksum = kumbukumbu_rag_core::text_checksum(full);
        for (id, idx, t) in [
            (16426393672231308861u64, 1u64, "second half tokens"),
            (15505542532639038895u64, 0u64, "first half tokens"),
        ] {
            let payload = serde_json::json!({
                "_tenant_id": "lt", "_app_id": "la", "_doc_id": "legacydoc",
                "_chunk_index": idx, "_chunk_size": 20u64, "_overlap": 0u64,
                "_text": t, "_doc_checksum": checksum,
            });
            backend
                .upsert(id, bow_embed(t), Some(payload))
                .await
                .unwrap();
        }
        assert_eq!(backend.count().await.unwrap(), 2, "no manifest yet");

        // Migrate on hydrate.
        let mut store = vs_with_backend_arc(backend.clone());
        assert!(
            store.hydrate().await.complete,
            "live legacy migration must complete"
        );
        assert_eq!(backend.count().await.unwrap(), 3, "manifest synthesized");
        let app = build_router(state_from_store(store));
        let g = body_json(
            app.clone()
                .oneshot(get_ws("/documents/legacydoc", "lt", "la", None))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(
            g["text"], "first half tokenssecond half tokens",
            "full text reconstructed on real Qdrant"
        );
        let s = body_json(
            app.clone()
                .oneshot(req_ws(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "first half tokens", "k": 5}),
                    "lt",
                    "la",
                    None,
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(s["results"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["id"] == "legacydoc"));

        // RESTART: reopen the same Qdrant collection + hydrate. The synthesized
        // manifest's (large) chunk ids must round-trip so the chunks are NOT
        // re-orphaned/deleted, and the doc stays whole.
        let backend2 = qdrant_reopen(coll).await;
        let mut restored = vs_with_backend_arc(backend2.clone());
        assert!(restored.hydrate().await.complete);
        let before = backend2.count().await.unwrap();
        assert_eq!(
            before, 3,
            "restart must NOT lose migrated chunks to id-precision corruption"
        );
        let app = build_router(state_from_store(restored));
        let g = body_json(
            app.clone()
                .oneshot(get_ws("/documents/legacydoc", "lt", "la", None))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(g["text"], "first half tokenssecond half tokens");

        // Delete + reset clear the backend fully.
        assert_eq!(
            app.clone()
                .oneshot(del_ws("/documents/legacydoc", "lt", "la", None))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            app.clone()
                .oneshot(req_ws(
                    "POST",
                    "/admin/reset",
                    serde_json::json!({}),
                    "lt",
                    "la",
                    None
                ))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(backend2.count().await.unwrap(), 0);
        backend2.clear().await.unwrap();

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Durable published marker: a failed GC of the superseded version
    // leaves those chunks PRESENT but EXCLUDED (the `_published=false`
    // tombstone), never stale-visible; a restart re-derives and retries the GC.
    // ====================================================================
    #[tokio::test]
    #[serial_test::serial]
    async fn failed_gc_leaves_superseded_excluded_then_restart_redrives() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let fb = Arc::new(FlakyBackend::new());
        let backend: Backend = fb.clone();
        let app = build_router(state_from_store(vs_with_backend_arc(backend.clone())));

        // Publish v1.
        app.clone()
            .oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "d", "text": "alpha uniquetokenone"}]}),
            ))
            .await
            .unwrap();

        // GC of the old version will FAIL; publish of v2 still succeeds.
        fb.fail_delete.store(true, Ordering::Relaxed);
        let resp = app
            .clone()
            .oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "d", "text": "beta uniquetokentwo"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::CREATED,
            "publish succeeds even though the old-version GC fails"
        );

        // The old (superseded) chunk is STILL PRESENT in the backend...
        let count_with_tombstone = backend.count().await.unwrap();
        // ...but its content is never returned (marker tombstone): no result
        // carries the superseded v1 text, even searching for it directly.
        let b = body_json(
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "alpha uniquetokenone", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(
            b["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|r| !r["text"].as_str().unwrap_or("").contains("alpha")),
            "superseded chunk content must be excluded despite GC failure"
        );
        // The new version IS visible and consistent.
        let b = body_json(
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "beta uniquetokentwo", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(b["results"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x["id"] == "d"));
        let g = body_json(
            app.clone()
                .oneshot(get_request("/documents/d"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(g["text"], "beta uniquetokentwo");

        // "Restart": fresh store over the same backend. GC now works. hydrate()
        // re-derives the orphaned old-version chunk from the manifest and GCs it.
        fb.fail_delete.store(false, Ordering::Relaxed);
        let mut restored = vs_with_backend_arc(backend.clone());
        assert!(restored.hydrate().await.complete);
        let count_after_restart = backend.count().await.unwrap();
        assert!(count_after_restart < count_with_tombstone,
            "restart must re-derive + GC the superseded chunk ({count_with_tombstone} -> {count_after_restart})");
        // The restored view still serves exactly the published version.
        let app2 = build_router(state_from_store(restored));
        let g = body_json(
            app2.clone()
                .oneshot(get_request("/documents/d"))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(g["text"], "beta uniquetokentwo");
        let b = body_json(
            app2.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "alpha uniquetokenone", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(
            b["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|r| !r["text"].as_str().unwrap_or("").contains("alpha")),
            "old version content stays gone after restart"
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // A staged (pre-publish) chunk carrying `_published=false` is invisible to
    // search even though it is the closest vector; flipping the marker publishes
    // it. Drives the backend directly to interleave staging vs publication.
    #[tokio::test]
    #[serial_test::serial]
    async fn staged_chunk_invisible_until_marker_flipped() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        let app = build_router(state_from_store(vs_with_backend_arc(backend.clone())));

        // Publish v1 through the handler.
        app.clone().oneshot(json_request("POST", "/ingest",
            serde_json::json!({"documents": [{"id": "d", "text": "published searchable content"}]}))).await.unwrap();

        // Stage a chunk directly in the backend (as an in-flight ingest would):
        // same scope, SAME vector as the query, but `_published=false`.
        let q = bow_embed("published searchable content");
        let staged = serde_json::json!({
            "_kind": KIND_CHUNK, "_published": false,
            "_tenant_id": "default_tenant", "_app_id": "default_app",
            "_doc_id": "d", "_text": "staged not yet published",
        });
        backend
            .upsert(999_999, q.clone(), Some(staged))
            .await
            .unwrap();

        // Search returns ONLY the published chunk — the staged one is excluded
        // server-side before top-k despite being an exact vector match.
        let b = body_json(
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "published searchable content", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        let res = b["results"].as_array().unwrap();
        assert!(
            res.iter().all(|r| r["text"] != "staged not yet published"),
            "a staged (_published=false) chunk must never surface in search"
        );

        // Flip the marker (publish) → now it is returned.
        backend
            .set_payload(vec![999_999], serde_json::json!({"_published": true}))
            .await
            .unwrap();
        let b = body_json(
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "published searchable content", "k": 5}),
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(
            b["results"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["text"] == "staged not yet published"),
            "flipping _published=true publishes the chunk"
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // ====================================================================
    // Upgrade from a PRE-MANIFEST collection (legacy points with no `_kind`
    // and no manifest). hydrate() must migrate: order chunks, reconstruct full
    // text, synthesize a manifest, back-tag `_kind`/`_published`. Then search /
    // get / list / re-ingest / delete all behave.
    // ====================================================================
    /// Upsert a legacy chunk point (pre-`_kind`, pre-manifest) straight into the
    /// backend, as an old build would have written it.
    async fn upsert_legacy_chunk(
        backend: &Backend,
        id: u64,
        doc_id: &str,
        chunk_index: u64,
        text: Option<&str>,
    ) {
        let mut payload = serde_json::json!({
            "_tenant_id": "lt", "_app_id": "la", "_doc_id": doc_id, "_chunk_index": chunk_index,
        });
        if let Some(t) = text {
            payload
                .as_object_mut()
                .unwrap()
                .insert("_text".into(), serde_json::json!(t));
        }
        let vector = bow_embed(text.unwrap_or("legacy"));
        backend.upsert(id, vector, Some(payload)).await.unwrap();
    }

    /// Seed a legacy (pre-manifest) document whose chunks carry the COMPLETE
    /// de-overlap + checksum metadata hydrate() needs for safe reconstruction:
    /// `_chunk_index`, `_chunk_size`, `_overlap`, `_text` on every chunk plus the
    /// authoritative `_doc_checksum` (BLAKE3 of the full text). Chunks are made
    /// with the real `chunk_text` (so they genuinely OVERLAP), and their point
    /// ids DESCEND while `_chunk_index` ascends — proving hydrate orders by index,
    /// not by point id. Returns the chunk count.
    async fn seed_reconstructable_legacy_doc(
        backend: &Backend,
        doc_id: &str,
        full_text: &str,
        chunk_size: usize,
        overlap: usize,
    ) -> usize {
        let chunks = chunk_text(full_text, chunk_size, overlap);
        let checksum = kumbukumbu_rag_core::text_checksum(full_text);
        for (k, chunk) in chunks.iter().enumerate() {
            let payload = serde_json::json!({
                "_tenant_id": "lt", "_app_id": "la", "_doc_id": doc_id,
                "_chunk_index": k as u64, "_chunk_size": chunk_size as u64, "_overlap": overlap as u64,
                "_text": chunk, "_doc_checksum": checksum,
            });
            backend
                .upsert(900_000 - k as u64, bow_embed(chunk), Some(payload))
                .await
                .unwrap();
        }
        chunks.len()
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn legacy_migration_reconstructs_and_publishes() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        // OVERLAPPING legacy chunks (real chunker output) with full de-overlap +
        // checksum metadata: hydrate must de-overlap (NOT raw-concat) and verify.
        let full_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        let n = seed_reconstructable_legacy_doc(&backend, "legacydoc", full_text, 30, 5).await;
        assert!(
            n >= 2,
            "test fixture must produce multiple overlapping chunks"
        );
        assert_eq!(backend.count().await.unwrap(), n as u64, "no manifest yet");

        // Migrate on hydrate.
        let mut store = vs_with_backend_arc(backend.clone());
        let report = store.hydrate().await;
        assert!(
            report.complete,
            "checksum-verified de-overlap reconstruction must complete hydration"
        );
        // A docmeta manifest was synthesized (n chunks + 1 manifest).
        assert_eq!(
            backend.count().await.unwrap(),
            n as u64 + 1,
            "manifest synthesized during migration"
        );

        let app = build_router(state_from_store(store));
        // Full text reconstructed by ORDERED de-overlap — equals the original
        // exactly (never the corrupted raw concatenation of overlapping chunks).
        let g = body_json(
            app.clone()
                .oneshot(get_ws("/documents/legacydoc", "lt", "la", None))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(g["text"], full_text);
        // List sees exactly one doc.
        let l = body_json(
            app.clone()
                .oneshot(get_ws("/documents", "lt", "la", None))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(l["total"], 1);
        // Search now returns the (back-tagged, published) legacy chunks.
        let s = body_json(
            app.clone()
                .oneshot(req_ws(
                    "POST",
                    "/search",
                    serde_json::json!({"query": "alpha beta gamma", "k": 5}),
                    "lt",
                    "la",
                    None,
                ))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert!(
            s["results"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["id"] == "legacydoc"),
            "migrated legacy chunks must be searchable"
        );

        // Re-ingest shorter content cleans up the old (larger) chunk set.
        let before = backend.count().await.unwrap();
        app.clone()
            .oneshot(req_ws(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [{"id": "legacydoc", "text": "tiny"}]}),
                "lt",
                "la",
                None,
            ))
            .await
            .unwrap();
        assert!(
            backend.count().await.unwrap() < before,
            "shorter re-ingest GCs the migrated legacy chunks"
        );
        let g = body_json(
            app.clone()
                .oneshot(get_ws("/documents/legacydoc", "lt", "la", None))
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        assert_eq!(g["text"], "tiny");

        // Delete clears it.
        assert_eq!(
            app.clone()
                .oneshot(del_ws("/documents/legacydoc", "lt", "la", None))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            app.clone()
                .oneshot(get_ws("/documents/legacydoc", "lt", "la", None))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // Overlapping legacy chunks WITHOUT de-overlap metadata (only `_chunk_index`
    // + `_text`) must NOT be raw-concatenated into corrupted text — the doc is
    // left migration-required (readiness 503), never published.
    #[tokio::test]
    #[serial_test::serial]
    async fn legacy_overlapping_without_metadata_is_migration_required() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        // Real overlapping chunks, but stamped with ONLY index + text.
        let full = "alpha beta gamma delta epsilon zeta eta theta";
        let chunks = chunk_text(full, 20, 8);
        assert!(chunks.len() >= 2);
        for (k, c) in chunks.iter().enumerate() {
            upsert_legacy_chunk(&backend, 7000 + k as u64, "ov", k as u64, Some(c)).await;
        }
        let n = chunks.len();

        let mut store = vs_with_backend_arc(backend.clone());
        let report = store.hydrate().await;
        assert!(
            !report.complete,
            "overlapping chunks without overlap+checksum ⇒ migration-required"
        );
        // No manifest synthesized, no corrupted text published.
        assert_eq!(
            backend.count().await.unwrap(),
            n as u64,
            "must NOT synthesize a manifest"
        );

        let app = build_router(state_from_store(store));
        // Doc is not published (not in the documents map) and readiness is 503.
        assert_eq!(
            app.clone()
                .oneshot(get_ws("/documents/ov", "lt", "la", None))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("GET")
                    .uri("/health/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    // Chunks carrying size+overlap+checksum+text but NO `_chunk_index` cannot be
    // safely ordered ⇒ migration-required.
    #[tokio::test]
    #[serial_test::serial]
    async fn legacy_missing_chunk_index_is_migration_required() {
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        let full = "alpha beta gamma delta epsilon zeta eta theta iota";
        let chunks = chunk_text(full, 30, 5);
        let checksum = kumbukumbu_rag_core::text_checksum(full);
        for (k, c) in chunks.iter().enumerate() {
            // NOTE: deliberately NO `_chunk_index`.
            let payload = serde_json::json!({
                "_tenant_id": "lt", "_app_id": "la", "_doc_id": "noidx",
                "_chunk_size": 30u64, "_overlap": 5u64, "_text": c, "_doc_checksum": checksum,
            });
            backend
                .upsert(8000 + k as u64, bow_embed(c), Some(payload))
                .await
                .unwrap();
        }
        let mut store = vs_with_backend_arc(backend.clone());
        assert!(
            !store.hydrate().await.complete,
            "missing _chunk_index ⇒ migration-required"
        );
        assert!(!store.hydration_complete);
    }

    // Full de-overlap metadata present but the stored checksum DOES NOT match the
    // reconstruction ⇒ refuse to publish (migration-required).
    #[tokio::test]
    #[serial_test::serial]
    async fn legacy_checksum_mismatch_is_migration_required() {
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        let full = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
        let chunks = chunk_text(full, 30, 5);
        for (k, c) in chunks.iter().enumerate() {
            let payload = serde_json::json!({
                "_tenant_id": "lt", "_app_id": "la", "_doc_id": "badsum",
                "_chunk_index": k as u64, "_chunk_size": 30u64, "_overlap": 5u64,
                "_text": c, "_doc_checksum": "deadbeef_not_the_real_checksum",
            });
            backend
                .upsert(8500 + k as u64, bow_embed(c), Some(payload))
                .await
                .unwrap();
        }
        let mut store = vs_with_backend_arc(backend.clone());
        assert!(
            !store.hydrate().await.complete,
            "checksum mismatch ⇒ migration-required"
        );
        assert!(!store.hydration_complete);
        // Nothing published.
        assert!(store.documents.is_empty());
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn legacy_unreconstructable_text_is_migration_required_503() {
        // A legacy chunk WITHOUT `_text` cannot be reconstructed → hydration must
        // stay INCOMPLETE (migration-required) and readiness must report 503,
        // never silently publish a truncated document.
        let backend: Backend =
            Arc::new(kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION));
        upsert_legacy_chunk(&backend, 6001, "brokendoc", 0, None).await;

        let mut store = vs_with_backend_arc(backend.clone());
        let report = store.hydrate().await;
        assert!(
            !report.complete,
            "unreconstructable legacy doc ⇒ migration-required"
        );
        assert!(!store.hydration_complete);

        let app = build_router(state_from_store(store));
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("GET")
                    .uri("/health/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let b = body_json(resp.into_body()).await;
        assert_eq!(b["checks"]["hydration"], false);
    }

    // ====================================================================
    // Manifest `_chunk_ids` survive as decimal STRINGS through
    // build_doc_manifest → parse_point_id at i64::MAX, i64::MAX+1 (=2^63) and
    // u64::MAX — no f64 truncation. (build_doc_manifest already stores strings
    // and parse_point_id already parses them; these tests LOCK that contract.)
    // ====================================================================
    fn boundary_doc() -> Document {
        Document {
            id: "d".into(),
            text: "t".into(),
            metadata: HashMap::new(),
            tenant_id: "tt".into(),
            app_id: "aa".into(),
            workspace_id: None,
            domain: None,
            collection: None,
            version: Some("v".into()),
            created_at: None,
            updated_at: None,
        }
    }

    #[test]
    fn chunk_ids_roundtrip_decimal_string_boundaries() {
        let ids: Vec<u64> = vec![
            i64::MAX as u64,       // 2^63 - 1
            (i64::MAX as u64) + 1, // 2^63
            u64::MAX,              // 2^64 - 1
            9_007_199_254_740_993, // 2^53 + 1 (first int f64 cannot represent)
        ];
        let manifest = build_doc_manifest(&boundary_doc(), &ids);
        let payload = manifest.payload.expect("manifest payload");
        let arr = payload["_chunk_ids"].as_array().expect("_chunk_ids array");
        // Serialized as decimal STRINGS (not JSON numbers), so Qdrant's f64
        // payload round-trip cannot corrupt them.
        for v in arr {
            assert!(
                v.is_string(),
                "_chunk_ids entries must be decimal strings, got {v:?}"
            );
        }
        let parsed: Vec<u64> = arr
            .iter()
            .map(|v| parse_point_id(v).expect("parse id"))
            .collect();
        assert_eq!(parsed, ids, "every boundary id must round-trip exactly");
    }

    // ── Live: a manifest whose `_chunk_ids` include u64::MAX is
    // upserted into a REAL Qdrant, then hydrated after a simulated restart; the
    // ids must survive exactly (the f64 corruption only a real backend surfaces).
    // Gated on KUMBUKUMBU_RAG_QDRANT_URL. ──
    #[tokio::test]
    #[ignore]
    #[serial_test::serial]
    async fn live_qdrant_chunk_ids_survive_restart_u64_max() {
        let coll = "kumbukumbu_chunkid_boundary_test";
        let Some(backend) = qdrant_backend_or_skip(coll).await else {
            return;
        };
        let doc_key = kumbukumbu_rag_core::scope_key("tt", "aa", None, "d");
        let ids: Vec<u64> = vec![i64::MAX as u64, (i64::MAX as u64) + 1, u64::MAX];

        let manifest = build_doc_manifest(&boundary_doc(), &ids);
        backend.upsert_batch(vec![manifest]).await.unwrap();

        // "Restart": reopen the same collection with a fresh client + hydrate.
        let backend2 = qdrant_reopen(coll).await;
        let mut restored = vs_with_backend_arc(backend2.clone());
        let _ = restored.hydrate().await;
        let got = restored
            .doc_to_vectors
            .get(&doc_key)
            .cloned()
            .unwrap_or_default();
        assert_eq!(
            got, ids,
            "u64 chunk ids must survive the Qdrant restart round-trip exactly"
        );
        backend2.clear().await.unwrap();
    }

    // ====================================================================
    // A delete/reset must SERIALIZE with a concurrent ingest of an
    // affected doc via the SAME per-doc publish lock, so no successful delete
    // response leaves searchable content (in-process; cross-replica epoch
    // coordination is out of scope — see AppState::doc_locks).
    // ====================================================================

    /// Backend delegating to an interior in-memory store that can be told to
    /// STALL its staging writes (`upsert`/`upsert_batch`) for a fixed delay, to
    /// pause an ingest INSIDE its per-doc locked section. Deletes / set_payload
    /// are NOT gated, so the delete half of the race runs at full speed once it
    /// wins the lock.
    struct GatedBackend {
        inner: kumbukumbu_rag_core::InMemoryVectorStore,
        gate_ms: AtomicU64,
    }
    impl GatedBackend {
        fn new() -> Self {
            Self {
                inner: kumbukumbu_rag_core::InMemoryVectorStore::new(BOW_DIMENSION),
                gate_ms: AtomicU64::new(0),
            }
        }
        async fn gate(&self) {
            let ms = self.gate_ms.load(Ordering::Relaxed);
            if ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
            }
        }
    }
    #[async_trait::async_trait]
    impl kumbukumbu_rag_core::VectorStore for GatedBackend {
        async fn upsert(
            &self,
            id: u64,
            v: Vec<f32>,
            m: Option<serde_json::Value>,
        ) -> kumbukumbu_rag_core::Result<()> {
            self.gate().await;
            self.inner.upsert(id, v, m).await
        }
        async fn upsert_batch(
            &self,
            points: Vec<kumbukumbu_rag_core::Point>,
        ) -> kumbukumbu_rag_core::Result<()> {
            self.gate().await;
            self.inner.upsert_batch(points).await
        }
        async fn delete(&self, id: u64) -> kumbukumbu_rag_core::Result<()> {
            self.inner.delete(id).await
        }
        async fn delete_batch(&self, ids: Vec<u64>) -> kumbukumbu_rag_core::Result<()> {
            self.inner.delete_batch(ids).await
        }
        async fn delete_by_filter(
            &self,
            f: &kumbukumbu_rag_core::ScopeFilter,
        ) -> kumbukumbu_rag_core::Result<()> {
            self.inner.delete_by_filter(f).await
        }
        async fn set_payload(
            &self,
            ids: Vec<u64>,
            payload: serde_json::Value,
        ) -> kumbukumbu_rag_core::Result<()> {
            self.inner.set_payload(ids, payload).await
        }
        async fn search(
            &self,
            q: &[f32],
            k: usize,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            self.inner.search(q, k).await
        }
        async fn search_with_threshold(
            &self,
            q: &[f32],
            k: usize,
            t: Option<f32>,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            self.inner.search_with_threshold(q, k, t).await
        }
        async fn search_scoped(
            &self,
            q: &[f32],
            k: usize,
            t: Option<f32>,
            f: &kumbukumbu_rag_core::ScopeFilter,
        ) -> kumbukumbu_rag_core::Result<Vec<kumbukumbu_rag_core::ScoredResult>> {
            self.inner.search_scoped(q, k, t, f).await
        }
        async fn scroll_all(
            &self,
        ) -> kumbukumbu_rag_core::Result<kumbukumbu_rag_core::ScrollAllResult> {
            self.inner.scroll_all().await
        }
        async fn count(&self) -> kumbukumbu_rag_core::Result<u64> {
            self.inner.count().await
        }
        async fn clear(&self) -> kumbukumbu_rag_core::Result<()> {
            self.inner.clear().await
        }
        fn backend_name(&self) -> &str {
            "gated-test"
        }
    }

    /// Drive the shared interleave: publish v1 of doc `d` (optionally into a
    /// collection), then stall a re-ingest of `d` inside its per-doc lock and
    /// return the app + the in-flight ingest handle + gated backend so the caller
    /// can fire the delete/reset that must serialize behind it.
    async fn ingest_stalled_reingest(
        collection: Option<&str>,
    ) -> (
        Router,
        Backend,
        tokio::task::JoinHandle<axum::response::Response>,
    ) {
        let gated = Arc::new(GatedBackend::new());
        let backend: Backend = gated.clone();
        let app = build_router(state_from_store(vs_with_backend_arc(backend.clone())));

        let mut v1 = serde_json::json!({"id": "d", "text": "first version alpha uniqueone"});
        if let Some(c) = collection {
            app.clone()
                .oneshot(json_request(
                    "POST",
                    "/collections",
                    serde_json::json!({"name": c}),
                ))
                .await
                .unwrap();
            v1["collection"] = serde_json::json!(c);
        }
        app.clone()
            .oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [v1]}),
            ))
            .await
            .unwrap();

        // Gate ON: the next ingest stalls inside its locked staging write.
        gated.gate_ms.store(150, Ordering::Relaxed);
        let a1 = app.clone();
        let coll_owned = collection.map(str::to_string);
        let ingest = tokio::spawn(async move {
            let mut v2 = serde_json::json!({"id": "d", "text": "second version beta uniquetwo"});
            if let Some(c) = coll_owned {
                v2["collection"] = serde_json::json!(c);
            }
            a1.oneshot(json_request(
                "POST",
                "/ingest",
                serde_json::json!({"documents": [v2]}),
            ))
            .await
            .unwrap()
        });
        // Let the ingest acquire d's lock and enter the gated staging upsert.
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        (app, backend, ingest)
    }

    async fn assert_d_gone(app: &Router, backend: &Backend) {
        assert_eq!(
            app.clone()
                .oneshot(get_request("/documents/d"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        for q in [
            "first version alpha uniqueone",
            "second version beta uniquetwo",
        ] {
            let b = body_json(
                app.clone()
                    .oneshot(json_request(
                        "POST",
                        "/search",
                        serde_json::json!({"query": q, "k": 10}),
                    ))
                    .await
                    .unwrap()
                    .into_body(),
            )
            .await;
            assert!(
                b["results"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|r| r["id"] != "d"),
                "no version of a deleted doc may remain searchable (query {q:?})"
            );
        }
        assert_eq!(
            backend.count().await.unwrap(),
            0,
            "backend fully purged for the doc"
        );
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn delete_document_serializes_behind_inflight_ingest() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let (app, backend, ingest) = ingest_stalled_reingest(None).await;

        // Delete blocks on d's lock until the in-flight publish finishes, then
        // removes the just-published content.
        let del = app
            .clone()
            .oneshot(get_request_delete("/documents/d"))
            .await
            .unwrap();
        assert_eq!(
            del.status(),
            StatusCode::OK,
            "delete serializes behind the in-flight ingest and succeeds"
        );
        assert_eq!(ingest.await.unwrap().status(), StatusCode::CREATED);
        assert_d_gone(&app, &backend).await;

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn delete_collection_serializes_behind_inflight_ingest() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let (app, backend, ingest) = ingest_stalled_reingest(Some("c")).await;

        let del = app
            .clone()
            .oneshot(get_request_delete("/collections/c"))
            .await
            .unwrap();
        assert_eq!(
            del.status(),
            StatusCode::OK,
            "collection delete serializes behind the in-flight ingest"
        );
        assert_eq!(ingest.await.unwrap().status(), StatusCode::CREATED);
        assert_eq!(
            app.clone()
                .oneshot(get_request("/collections/c"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_d_gone(&app, &backend).await;

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn admin_reset_serializes_behind_inflight_ingest() {
        std::env::remove_var("KUMBUKUMBU_RAG_API_KEY");
        std::env::set_var("KUMBUKUMBU_RAG_ALLOW_INSECURE", "true");
        let (app, backend, ingest) = ingest_stalled_reingest(None).await;

        let reset = app
            .clone()
            .oneshot(json_request("POST", "/admin/reset", serde_json::json!({})))
            .await
            .unwrap();
        assert_eq!(
            reset.status(),
            StatusCode::OK,
            "reset serializes behind the in-flight ingest"
        );
        assert_eq!(ingest.await.unwrap().status(), StatusCode::CREATED);
        assert_d_gone(&app, &backend).await;

        std::env::remove_var("KUMBUKUMBU_RAG_ALLOW_INSECURE");
    }
    // ── env_switch ──────────────────────────────────────────────────────────
    // Each test uses a variable name of its own: Rust test threads share one
    // process environment, so a shared name would make these flaky against
    // each other rather than against the code.

    #[test]
    #[serial_test::serial]
    fn a_switch_reads_the_spellings_a_deployment_actually_writes() {
        let var = "KUMBUKUMBU_RAG_TEST_SWITCH_SPELLINGS";

        assert!(!env_switch(var), "unset must be off");
        // A trailing newline is what a `.env` file produces, and a trailing
        // space is what a console's variable field produces.
        for on in ["1", "true", "TRUE", "Yes", " yes\n", "true "] {
            std::env::set_var(var, on);
            assert!(env_switch(var), "{on:?} should turn it on");
        }
        for off in ["0", "false", "FALSE", "no", "", " "] {
            std::env::set_var(var, off);
            assert!(!env_switch(var), "{off:?} should leave it off");
        }
        std::env::remove_var(var);
    }

    #[test]
    #[should_panic(expected = "neither on nor off")]
    fn a_switch_value_that_is_neither_stops_the_server() {
        // Reading an unreadable value as "off" is a guess, and every switch
        // here unlocks something the server otherwise declines to do.
        let var = "KUMBUKUMBU_RAG_TEST_SWITCH_NONSENSE";
        std::env::set_var(var, "maybe");
        let _ = env_switch(var);
    }

    #[test]
    #[serial_test::serial]
    fn the_refusal_quotes_what_was_written_not_what_it_was_folded_to() {
        // An operator who wrote `Enabled` has to see `Enabled` in the message,
        // or the refusal is about a value they never typed.
        let var = "KUMBUKUMBU_RAG_TEST_SWITCH_ECHO";
        std::env::set_var(var, " Enabled ");
        let said = std::panic::catch_unwind(|| env_switch(var))
            .expect_err("an unreadable value must refuse");
        let said = said
            .downcast_ref::<String>()
            .expect("the refusal carries a message");
        assert!(said.contains(" Enabled "), "{said}");
        assert!(said.contains(var), "{said}");
        std::env::remove_var(var);
    }
}

#[cfg(test)]
mod embedding_selection_tests {
    use super::*;
    use std::collections::HashMap;

    fn select(vars: &[(&str, &str)]) -> Option<Selection> {
        let map: HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        embedding_selection(&|k| map.get(k).cloned()).expect("valid configuration")
    }

    #[test]
    fn bag_of_words_is_only_ever_asked_for_by_name() {
        assert!(select(&[("KUMBUKUMBU_RAG_EMBEDDING_PROVIDER", "bow")]).is_none());
        assert_eq!(select(&[]).unwrap().backend, EmbeddingBackend::Local);
    }

    #[test]
    fn the_names_from_before_still_reach_the_local_model() {
        let s = select(&[
            ("KUMBUKUMBU_EMBEDDING_MODEL_DIR", "/app/models/embedding"),
            ("KUMBUKUMBU_EMBEDDING_MAX_SEQ", "128"),
            ("KUMBUKUMBU_EMBEDDING_BATCH_SIZE", "8"),
        ])
        .unwrap();
        assert_eq!(
            s.local.model_dir,
            std::path::PathBuf::from("/app/models/embedding")
        );
        assert_eq!((s.local.max_seq_length, s.local.batch_size), (128, 8));

        let s = select(&[
            ("KUMBUKUMBU_EMBEDDING_MODEL_DIR", "/old"),
            ("KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH", "/new"),
        ])
        .unwrap();
        assert_eq!(
            s.local.model_dir,
            std::path::PathBuf::from("/new"),
            "the new name wins"
        );
    }

    #[test]
    fn a_hosted_provider_is_chosen_by_name_with_its_own_key() {
        for (name, key, dims) in [
            ("openai", "OPENAI_API_KEY", 1536),
            ("google", "GEMINI_API_KEY", 3072),
            ("mistral", "MISTRAL_API_KEY", 1024),
            ("voyage", "VOYAGE_API_KEY", 1024),
        ] {
            let s = select(&[("KUMBUKUMBU_RAG_EMBEDDING_PROVIDER", name), (key, "k")]).unwrap();
            assert_eq!(s.remote_config().unwrap().unwrap().dims, dims, "{name}");
        }
    }

    #[test]
    fn an_unknown_provider_is_refused() {
        let map: HashMap<String, String> = [(
            "KUMBUKUMBU_RAG_EMBEDDING_PROVIDER".to_string(),
            "cohere".to_string(),
        )]
        .into();
        let e = embedding_selection(&|k| map.get(k).cloned()).unwrap_err();
        assert!(e.to_string().contains("unknown embedding provider"), "{e}");
    }
}
