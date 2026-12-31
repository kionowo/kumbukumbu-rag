//! VectorStore trait for pluggable vector database backends

use crate::retrieval::{higher_first, ScoredResult};
use async_trait::async_trait;
use serde_json::Value;

use qdrant_client::qdrant::{
    Condition, CreateCollectionBuilder, Distance as QdrantDistance, Filter, PointStruct,
    SearchPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::Payload as QdrantPayload;
use qdrant_client::{Qdrant, QdrantError};

/// A vector point: stable numeric ID, embedding, and optional durable payload.
///
/// The payload is written INTO the backing store (e.g. Qdrant) so it survives a
/// restart — chunk text (`_text`), the owning document id (`_doc_id`) and the
/// tenant/app/workspace/domain/collection scope tags all live here, which is
/// what makes search results reconstructable after a process/Qdrant restart.
#[derive(Debug, Clone)]
pub struct Point {
    /// Stable, collision-resistant point ID (see [`stable_point_id`]).
    pub id: u64,
    /// Embedding vector.
    pub vector: Vec<f32>,
    /// Durable payload (metadata + scope tags + `_text`).
    pub payload: Option<Value>,
}

/// Payload `_kind` tag distinguishing durable point roles. Search filters pin
/// [`KIND_CHUNK`] so authoritative manifest points are never returned as
/// results; deletion filters leave `_kind` unconstrained so a scope purge
/// removes chunks AND their manifests in one pass.
pub const KIND_CHUNK: &str = "chunk";
/// Per-document authoritative manifest (full text + ordered chunk ids + version).
pub const KIND_DOCMETA: &str = "docmeta";
/// Per-collection authoritative manifest (name + created_at + scope).
pub const KIND_COLMETA: &str = "colmeta";

/// Server-side scope filter applied BEFORE top-k selection.
///
/// Each `Some` field becomes a `must` payload-match condition. A `None` field
/// is unconstrained. Keys map to the `_tenant_id` / `_app_id` / `_workspace_id`
/// / `_domain` / `_collection` / `_kind` payload tags written at ingest time.
#[derive(Debug, Clone, Default)]
pub struct ScopeFilter {
    /// Require `_tenant_id` to equal this value.
    pub tenant_id: Option<String>,
    /// Require `_app_id` to equal this value.
    pub app_id: Option<String>,
    /// Require `_workspace_id` to equal this value.
    pub workspace_id: Option<String>,
    /// Require `_domain` to equal this value.
    pub domain: Option<String>,
    /// Require `_collection` to equal this value.
    pub collection: Option<String>,
    /// Require `_kind` to equal this value. Search pins this to
    /// [`KIND_CHUNK`] so manifest points never surface as results; deletion
    /// leaves it `None` so a purge also removes the manifests.
    pub kind: Option<String>,
    /// Require the durable `_published` marker to equal this value. Search pins
    /// this to `Some(true)` so STAGED (`false`) and SUPERSEDED (`false`) chunks
    /// are excluded SERVER-SIDE before top-k; a chunk with no `_published`
    /// marker is treated as NOT published (must be migrated/back-tagged first).
    /// Deletion/purge leaves it `None` so tombstoned (`false`) chunks are still
    /// removed.
    pub published: Option<bool>,
}

impl ScopeFilter {
    /// An empty filter that matches every point (no scoping).
    pub fn none() -> Self {
        Self::default()
    }

    /// True when no field constrains the result set.
    pub fn is_unconstrained(&self) -> bool {
        self.string_fields().iter().all(|(_, v)| v.is_none()) && self.published.is_none()
    }

    /// The `(payload_key, value)` pairs for every STRING scope field, in ONE
    /// place so the Qdrant server-side filter ([`QdrantVectorStore::build_filter`])
    /// and the in-memory predicate ([`scope_matches`]) enforce the IDENTICAL
    /// field set and can never drift by a field. The non-string `published`
    /// marker is applied alongside this list, identically, in both paths.
    fn string_fields(&self) -> [(&'static str, &Option<String>); 6] {
        [
            ("_tenant_id", &self.tenant_id),
            ("_app_id", &self.app_id),
            ("_workspace_id", &self.workspace_id),
            ("_domain", &self.domain),
            ("_collection", &self.collection),
            ("_kind", &self.kind),
        ]
    }
}

/// Length-prefix one field into a canonical scope key.
///
/// `None` is encoded as a bare `-` tag; a present value as `=<len>:<value>`.
/// Because the length is emitted before the raw bytes and `None` has no `=`,
/// no value (including the empty string, encoded `=0:`) can ever collide with
/// another field or with the tenant-wide sentinel — unlike delimiter
/// concatenation, where a `:` inside an id would forge a different scope.
fn push_scope_field(out: &mut String, tag: char, value: Option<&str>) {
    out.push(tag);
    match value {
        None => out.push('-'),
        Some(v) => {
            out.push('=');
            out.push_str(&v.len().to_string());
            out.push(':');
            out.push_str(v);
        }
    }
}

/// Canonical, unambiguous scope key for a document/collection/entity id.
///
/// Includes the full tenant / app / **workspace** / id field-set with an
/// explicit sentinel for a tenant-wide (`workspace = None`) record that no
/// real workspace string — the empty string included — can reproduce. This is
/// the single key used for stable point IDs, the in-memory document/collection
/// maps, the get/delete handlers, and restart reconstruction, so a document
/// scoped to workspace `w` and a tenant-wide document with the same id can
/// never overwrite one another.
pub fn scope_key(tenant_id: &str, app_id: &str, workspace_id: Option<&str>, id: &str) -> String {
    let mut s = String::with_capacity(tenant_id.len() + app_id.len() + id.len() + 16);
    push_scope_field(&mut s, 't', Some(tenant_id));
    push_scope_field(&mut s, 'a', Some(app_id));
    push_scope_field(&mut s, 'w', workspace_id);
    push_scope_field(&mut s, 'k', Some(id));
    s
}

/// Deterministic content version for an ordered chunk sequence: the BLAKE3 hex
/// digest of the length-prefixed chunk texts. Identical content re-ingested
/// yields the SAME version (idempotent, stable point IDs); any change to the
/// text or chunk order yields a DIFFERENT version, so the new version's point
/// IDs are disjoint from the previous version's — a versioned staging write
/// never clobbers the still-published version's vectors.
pub fn content_version(chunks: &[String]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(chunks.len() as u64).to_le_bytes());
    for c in chunks {
        hasher.update(&(c.len() as u64).to_le_bytes());
        hasher.update(c.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

/// Authoritative document checksum: the BLAKE3 hex digest of the FULL document
/// text. Used to VERIFY a de-overlapped legacy reconstruction before publishing
/// it — a reconstruction whose checksum does not match the stored `_doc_checksum`
/// is refused (the document is left migration-required) so a mis-ordered or
/// mis-de-overlapped concatenation can never be published as authoritative text.
pub fn text_checksum(text: &str) -> String {
    blake3::hash(text.as_bytes()).to_hex().to_string()
}

/// Derive a stable, collision-resistant chunk point ID from the scoped document
/// key, the content `version`, and the chunk index. Deterministic: re-ingesting
/// identical content produces the SAME ids (idempotent overwrite), while a
/// content change bumps `version` so the new ids are disjoint from the old
/// version's (versioned staging — see [`content_version`]). A process restart
/// regenerates the same ids instead of resetting a counter. Uses BLAKE3 folded
/// to the 64-bit id space Qdrant uses natively.
pub fn stable_point_id(doc_key: &str, version: &str, chunk_index: usize) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"chunk\0");
    hasher.update(&(doc_key.len() as u64).to_le_bytes());
    hasher.update(doc_key.as_bytes());
    hasher.update(&(version.len() as u64).to_le_bytes());
    hasher.update(version.as_bytes());
    hasher.update(&(chunk_index as u64).to_le_bytes());
    let hash = hasher.finalize();
    let bytes = hash.as_bytes();
    u64::from_le_bytes(bytes[..8].try_into().expect("blake3 digest >= 8 bytes"))
}

/// Stable point ID for a document's authoritative manifest — one per document,
/// independent of version so publishing a new version atomically OVERWRITES the
/// single manifest point. Domain-separated from [`stable_point_id`] so a
/// manifest id can never collide with a chunk id.
pub fn manifest_point_id(doc_key: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"docmeta\0");
    hasher.update(&(doc_key.len() as u64).to_le_bytes());
    hasher.update(doc_key.as_bytes());
    let hash = hasher.finalize();
    let bytes = hash.as_bytes();
    u64::from_le_bytes(bytes[..8].try_into().expect("blake3 digest >= 8 bytes"))
}

/// Stable point ID for a collection's authoritative manifest — one per
/// scoped collection key, domain-separated from chunk and document ids.
pub fn collection_manifest_point_id(collection_key: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"colmeta\0");
    hasher.update(&(collection_key.len() as u64).to_le_bytes());
    hasher.update(collection_key.as_bytes());
    let hash = hasher.finalize();
    let bytes = hash.as_bytes();
    u64::from_le_bytes(bytes[..8].try_into().expect("blake3 digest >= 8 bytes"))
}

/// Return true when `payload` satisfies every `Some` field of `filter`.
/// Used by the in-memory backend (and the default `search_scoped`) to apply
/// scope filtering BEFORE top-k ranking; the Qdrant backend pushes the same
/// predicate server-side via a payload [`Filter`].
pub fn scope_matches(payload: Option<&Value>, filter: &ScopeFilter) -> bool {
    let get = |key: &str| payload.and_then(|p| p.get(key)).and_then(|v| v.as_str());
    // Drive the string fields from the SAME shared list the Qdrant filter uses,
    // so the two enforcement paths cannot diverge.
    for (key, field) in filter.string_fields() {
        if let Some(v) = field {
            if get(key) != Some(v.as_str()) {
                return false;
            }
        }
    }
    // The durable `_published` marker, applied identically to the Qdrant path.
    // A missing marker is treated as NOT published (legacy chunks must be
    // migrated/back-tagged before they satisfy `published = Some(true)`).
    if let Some(want) = filter.published {
        let got = payload
            .and_then(|p| p.get("_published"))
            .and_then(|v| v.as_bool());
        if got.unwrap_or(false) != want {
            return false;
        }
    }
    true
}

/// Result of a full-collection scroll. `complete == false` means the scan was
/// truncated (e.g. hit `KUMBUKUMBU_RAG_HYDRATE_MAX`) or otherwise did not
/// enumerate every point — restart reconstruction built from it is PARTIAL and
/// callers must treat it as an operational failure, not a successful restore.
#[derive(Debug, Clone, Default)]
pub struct ScrollAllResult {
    /// The points enumerated so far.
    pub points: Vec<Point>,
    /// True only when every stored point was returned.
    pub complete: bool,
    /// Human-readable reason when `complete == false`.
    pub reason: Option<String>,
}

/// How a scan of every point ended (see [`VectorStore::scan_fields`]).
#[derive(Debug, Clone, Default)]
pub struct ScanOutcome {
    /// True only when every stored point was visited.
    pub complete: bool,
    /// Human-readable reason when `complete == false`.
    pub reason: Option<String>,
}

/// Trait for pluggable vector store backends.
///
/// Mutation methods take `&self` (NOT `&mut self`): the Qdrant backend is
/// internally `Send + Sync` and concurrency-safe, so callers never need an
/// outer process-wide write lock that would exclude concurrent searches. The
/// in-memory backend achieves the same with interior mutability. Write
/// back-pressure is a caller concern (a bounded semaphore), not an exclusive
/// lock.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Upsert a vector with optional metadata
    async fn upsert(&self, id: u64, vector: Vec<f32>, metadata: Option<Value>)
        -> crate::Result<()>;

    /// Upsert many points in ONE backend round-trip. Callers perform this while
    /// holding no metadata lock, so a slow/delayed backend does not block
    /// unrelated requests. Default loops [`upsert`](Self::upsert); the Qdrant
    /// backend overrides it with a single `UpsertPoints` request.
    async fn upsert_batch(&self, points: Vec<Point>) -> crate::Result<()> {
        for p in points {
            self.upsert(p.id, p.vector, p.payload).await?;
        }
        Ok(())
    }

    /// Delete a vector by ID
    async fn delete(&self, id: u64) -> crate::Result<()>;

    /// Delete many points in ONE backend round-trip. Default loops
    /// [`delete`](Self::delete); the Qdrant backend overrides it with a single
    /// `DeletePoints` request.
    async fn delete_batch(&self, ids: Vec<u64>) -> crate::Result<()> {
        for id in ids {
            self.delete(id).await?;
        }
        Ok(())
    }

    /// Backend-native filtered deletion: remove every point whose durable
    /// payload matches `filter`. Preferred for scope purges (delete-collection,
    /// tenant reset) because it does not require the caller to enumerate ids and
    /// it removes chunks AND their manifests in one confirmed round-trip. The
    /// default scrolls + deletes by id (correct but not selective); the Qdrant
    /// backend overrides it with a server-side `DeletePoints` by `Filter`.
    async fn delete_by_filter(&self, filter: &ScopeFilter) -> crate::Result<()> {
        let page = self.scroll_all().await?;
        let ids: Vec<u64> = page
            .points
            .into_iter()
            .filter(|p| scope_matches(p.payload.as_ref(), filter))
            .map(|p| p.id)
            .collect();
        self.delete_batch(ids).await
    }

    /// Merge `payload`'s keys into the DURABLE payload of each id (Qdrant
    /// `set_payload` semantics: the provided keys are overwritten, all other
    /// existing keys are preserved). Used to flip the `_published` marker at
    /// publish time (stage → publish → GC) and to back-tag `_kind`/`_published`
    /// on legacy points during the one-time migration.
    ///
    /// Default is a no-op so minimal test doubles compile; PERSISTENT backends
    /// (in-memory, Qdrant) MUST override it so the marker survives a restart —
    /// search correctness (excluding staged/superseded chunks) depends on it.
    async fn set_payload(&self, ids: Vec<u64>, payload: Value) -> crate::Result<()> {
        let _ = (ids, payload);
        Ok(())
    }

    /// Search for similar vectors
    async fn search(&self, query: &[f32], k: usize) -> crate::Result<Vec<ScoredResult>>;

    /// Search with score threshold
    async fn search_with_threshold(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
    ) -> crate::Result<Vec<ScoredResult>>;

    /// Scope-filtered search: the scope predicate is applied BEFORE top-k
    /// selection, so results from other tenants/apps/workspaces cannot crowd
    /// out the requested scope's matches. The default fetches then filters
    /// (correct but not selective); real backends override — Qdrant pushes a
    /// payload filter server-side, the in-memory store filters before ranking.
    async fn search_scoped(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
        filter: &ScopeFilter,
    ) -> crate::Result<Vec<ScoredResult>> {
        let raw = self.search_with_threshold(query, k, threshold).await?;
        Ok(raw
            .into_iter()
            .filter(|r| scope_matches(r.payload.as_ref(), filter))
            .take(k)
            .collect())
    }

    /// Get number of vectors
    async fn count(&self) -> crate::Result<u64>;

    /// Lightweight, bounded liveness probe of the backend dependency. Used by
    /// readiness checks to return 503 when the backing store is unreachable.
    /// Default is a no-op `Ok(())` (in-process backends are always ready);
    /// the Qdrant backend performs a timeout-protected count.
    async fn health(&self) -> crate::Result<()> {
        Ok(())
    }

    /// Enumerate every stored point (id + payload) so the caller can restore
    /// durable bookkeeping after a restart, together with a completeness flag.
    /// Default returns an empty, COMPLETE result; the Qdrant and in-memory
    /// backends override it. A truncated scan MUST set `complete = false` so
    /// the caller treats the restore as incomplete rather than a successful
    /// partial.
    async fn scroll_all(&self) -> crate::Result<ScrollAllResult> {
        Ok(ScrollAllResult {
            points: Vec::new(),
            complete: true,
            reason: None,
        })
    }

    /// The points stored under `ids`, payloads included, in no particular
    /// order; an unknown id is simply absent. The vectors may be left empty.
    /// The default reads everything (correct but not selective); the Qdrant and
    /// in-memory backends look the ids up.
    async fn get_points(&self, ids: &[u64]) -> crate::Result<Vec<Point>> {
        let wanted: std::collections::HashSet<u64> = ids.iter().copied().collect();
        let all = self.scroll_all().await?;
        Ok(all
            .points
            .into_iter()
            .filter(|p| wanted.contains(&p.id))
            .collect())
    }

    /// Visit every stored point with only the named top-level payload `fields`,
    /// one at a time: what a restart needs of a corpus is small beside its text,
    /// and holding all of it at once is what a restart must not do. Same
    /// completeness contract as [`scroll_all`](Self::scroll_all), which the
    /// default is built on; Qdrant selects the fields server-side, page by page.
    async fn scan_fields(
        &self,
        fields: &[&str],
        visit: &mut (dyn FnMut(Point) + Send),
    ) -> crate::Result<ScanOutcome> {
        let all = self.scroll_all().await?;
        for mut point in all.points {
            if let Some(Value::Object(payload)) = point.payload.as_mut() {
                payload.retain(|key, _| fields.contains(&key.as_str()));
            }
            point.vector = Vec::new();
            visit(point);
        }
        Ok(ScanOutcome {
            complete: all.complete,
            reason: all.reason,
        })
    }

    /// Clear all vectors
    async fn clear(&self) -> crate::Result<()>;

    /// Get backend name
    fn backend_name(&self) -> &str;
}

/// Mutable interior of the in-memory store, guarded so the trait's mutation
/// methods can take `&self` (interior mutability) — no outer write lock is
/// needed to satisfy `&mut self`, so searches (`&self`) run concurrently with
/// writes at the caller layer.
#[derive(Default)]
struct InMemInner {
    vectors: std::collections::HashMap<u64, Vec<f32>>,
    metadata: std::collections::HashMap<u64, Value>,
}

/// In-memory vector store implementation
pub struct InMemoryVectorStore {
    inner: std::sync::RwLock<InMemInner>,
    dimension: usize,
    metric: String,
}

impl InMemoryVectorStore {
    /// Create new in-memory store
    pub fn new(dimension: usize) -> Self {
        Self {
            inner: std::sync::RwLock::new(InMemInner::default()),
            dimension,
            metric: "cosine".to_string(),
        }
    }

    /// Create with specific metric
    pub fn with_metric(dimension: usize, metric: &str) -> Self {
        Self {
            inner: std::sync::RwLock::new(InMemInner::default()),
            dimension,
            metric: metric.to_string(),
        }
    }

    /// Return the configured vector dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Snapshot stored entries as owned `(id, vector, optional metadata)`
    /// tuples. Owned (not borrowed) because the backing maps live behind
    /// interior mutability. Useful for persisting the store.
    pub fn entries(&self) -> Vec<(u64, Vec<f32>, Option<Value>)> {
        let inner = self.inner.read().expect("in-memory store lock poisoned");
        inner
            .vectors
            .iter()
            .map(|(&id, vec)| (id, vec.clone(), inner.metadata.get(&id).cloned()))
            .collect()
    }

    /// The ids whose payload holds every one of `fields`.
    pub fn ids_where(&self, fields: &serde_json::Map<String, Value>) -> Vec<u64> {
        let inner = self.inner.read().expect("in-memory store lock poisoned");
        inner
            .metadata
            .iter()
            .filter(|(_, payload)| holds(Some(payload), fields))
            .map(|(&id, _)| id)
            .collect()
    }

    /// Whether a vector is stored under `id`.
    pub fn contains(&self, id: u64) -> bool {
        let inner = self.inner.read().expect("in-memory store lock poisoned");
        inner.vectors.contains_key(&id)
    }

    /// Those of `ids` whose payload holds every one of `fields`.
    pub fn ids_among(
        &self,
        ids: impl IntoIterator<Item = u64>,
        fields: &serde_json::Map<String, Value>,
    ) -> Vec<u64> {
        let inner = self.inner.read().expect("in-memory store lock poisoned");
        ids.into_iter()
            .filter(|id| {
                inner
                    .metadata
                    .get(id)
                    .is_some_and(|p| holds(Some(p), fields))
            })
            .collect()
    }

    /// The `k` nearest among the points whose payload holds every one of `fields`.
    pub fn search_where(
        &self,
        query: &[f32],
        k: usize,
        fields: &serde_json::Map<String, Value>,
    ) -> crate::Result<Vec<ScoredResult>> {
        self.rank(query, k, None, |payload| holds(payload, fields))
    }

    fn rank(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
        keep: impl Fn(Option<&Value>) -> bool,
    ) -> crate::Result<Vec<ScoredResult>> {
        if query.len() != self.dimension {
            return Err(crate::Error::from("Query dimension mismatch"));
        }

        use crate::retrieval::distance::{
            CosineSimilarity, DistanceMetric, DotProduct, L2Distance, L2DistanceSquared,
        };

        let inner = self.inner.read().expect("in-memory store lock poisoned");
        let mut results = Vec::new();

        for (&id, vector) in &inner.vectors {
            // Asked BEFORE scoring/ranking, so that points left out can never
            // crowd out the ones asked for.
            let payload = inner.metadata.get(&id);
            if !keep(payload) {
                continue;
            }

            let score = match self.metric.as_str() {
                "cosine" => CosineSimilarity.distance(query, vector).unwrap_or(-1.0),
                "dot_product" => DotProduct.distance(query, vector).unwrap_or(0.0),
                "l2" => -L2Distance.distance(query, vector).unwrap_or(f32::MAX),
                "l2_squared" => -L2DistanceSquared
                    .distance(query, vector)
                    .unwrap_or(f32::MAX),
                _ => continue,
            };

            if let Some(thresh) = threshold {
                if score < thresh {
                    continue;
                }
            }

            results.push(ScoredResult {
                id,
                score,
                payload: payload.cloned(),
            });
        }

        results.sort_by(|a, b| higher_first(a.score, b.score).then(a.id.cmp(&b.id)));
        results.truncate(k);
        Ok(results)
    }
}

/// Whether `payload` holds every one of `fields`. 1 and 1.0 are one number.
fn holds(payload: Option<&Value>, fields: &serde_json::Map<String, Value>) -> bool {
    fields.iter().all(|(key, wanted)| {
        let found = payload.and_then(|p| p.get(key));
        match (found.and_then(Value::as_f64), wanted.as_f64()) {
            (Some(found), Some(wanted)) => found == wanted,
            _ => found == Some(wanted),
        }
    })
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn upsert(
        &self,
        id: u64,
        vector: Vec<f32>,
        metadata: Option<Value>,
    ) -> crate::Result<()> {
        if vector.len() != self.dimension {
            return Err(crate::Error::from("Vector dimension mismatch"));
        }
        let mut inner = self.inner.write().expect("in-memory store lock poisoned");
        inner.vectors.insert(id, vector);
        // As Qdrant does, the payload is replaced with the vector: none given is
        // none kept.
        match metadata {
            Some(m) => inner.metadata.insert(id, m),
            None => inner.metadata.remove(&id),
        };
        Ok(())
    }

    async fn delete(&self, id: u64) -> crate::Result<()> {
        let mut inner = self.inner.write().expect("in-memory store lock poisoned");
        inner.vectors.remove(&id);
        inner.metadata.remove(&id);
        Ok(())
    }

    async fn delete_by_filter(&self, filter: &ScopeFilter) -> crate::Result<()> {
        let mut inner = self.inner.write().expect("in-memory store lock poisoned");
        let doomed: Vec<u64> = inner
            .vectors
            .keys()
            .copied()
            .filter(|id| scope_matches(inner.metadata.get(id), filter))
            .collect();
        for id in doomed {
            inner.vectors.remove(&id);
            inner.metadata.remove(&id);
        }
        Ok(())
    }

    async fn set_payload(&self, ids: Vec<u64>, payload: Value) -> crate::Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let Some(obj) = payload.as_object() else {
            return Ok(());
        };
        let mut inner = self.inner.write().expect("in-memory store lock poisoned");
        for id in ids {
            if !inner.vectors.contains_key(&id) {
                continue; // set_payload only touches existing points
            }
            let entry = inner
                .metadata
                .entry(id)
                .or_insert_with(|| Value::Object(Default::default()));
            if let Some(m) = entry.as_object_mut() {
                for (k, v) in obj {
                    m.insert(k.clone(), v.clone());
                }
            }
        }
        Ok(())
    }

    async fn search(&self, query: &[f32], k: usize) -> crate::Result<Vec<ScoredResult>> {
        self.search_with_threshold(query, k, None).await
    }

    async fn search_with_threshold(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
    ) -> crate::Result<Vec<ScoredResult>> {
        self.search_scoped(query, k, threshold, &ScopeFilter::none())
            .await
    }

    async fn search_scoped(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
        filter: &ScopeFilter,
    ) -> crate::Result<Vec<ScoredResult>> {
        self.rank(query, k, threshold, |payload| {
            scope_matches(payload, filter)
        })
    }

    async fn get_points(&self, ids: &[u64]) -> crate::Result<Vec<Point>> {
        let inner = self.inner.read().expect("in-memory store lock poisoned");
        Ok(ids
            .iter()
            .filter(|id| inner.vectors.contains_key(id))
            .map(|id| Point {
                id: *id,
                vector: Vec::new(),
                payload: inner.metadata.get(id).cloned(),
            })
            .collect())
    }

    async fn scroll_all(&self) -> crate::Result<ScrollAllResult> {
        let inner = self.inner.read().expect("in-memory store lock poisoned");
        let points = inner
            .vectors
            .iter()
            .map(|(&id, vector)| Point {
                id,
                vector: vector.clone(),
                payload: inner.metadata.get(&id).cloned(),
            })
            .collect();
        Ok(ScrollAllResult {
            points,
            complete: true,
            reason: None,
        })
    }

    async fn count(&self) -> crate::Result<u64> {
        let inner = self.inner.read().expect("in-memory store lock poisoned");
        Ok(inner.vectors.len() as u64)
    }

    async fn clear(&self) -> crate::Result<()> {
        let mut inner = self.inner.write().expect("in-memory store lock poisoned");
        inner.vectors.clear();
        inner.metadata.clear();
        Ok(())
    }

    fn backend_name(&self) -> &str {
        "in-memory"
    }
}

/// Configuration for QdrantVectorStore
#[derive(Debug, Clone)]
pub struct QdrantVectorStoreConfig {
    /// Qdrant gRPC/HTTP endpoint, e.g. "http://localhost:6334"
    pub url: String,
    /// Optional API key for Qdrant Cloud or secured instances
    pub api_key: Option<String>,
    /// Collection name to use in Qdrant
    pub collection_name: String,
    /// Vector dimension
    pub dimension: usize,
    /// Distance metric: "cosine", "dot_product", or "l2"
    pub metric: String,
}

impl QdrantVectorStoreConfig {
    /// Create new configuration with required fields
    pub fn new(
        url: impl Into<String>,
        collection_name: impl Into<String>,
        dimension: usize,
    ) -> Self {
        Self {
            url: url.into(),
            api_key: None,
            collection_name: collection_name.into(),
            dimension,
            metric: "cosine".to_string(),
        }
    }

    /// Set API key
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set metric
    pub fn with_metric(mut self, metric: &str) -> Self {
        self.metric = metric.to_string();
        self
    }
}

/// The `qdrant-client` this crate is built with. A test holds it to
/// `Cargo.lock`, so it cannot say one version while another is compiled in.
pub const QDRANT_CLIENT_VERSION: &str = "1.21.0";

/// Qdrant's own rule for a client and a server: the same major, and minors at
/// most one apart. The servers run `qdrant/qdrant:latest`, so the server moves
/// whenever its service is redeployed; this is what says the client has to.
pub fn qdrant_versions_compatible(client: &str, server: &str) -> bool {
    fn major_minor(v: &str) -> Option<(u64, u64)> {
        let mut parts = v.trim().trim_start_matches('v').split('.');
        Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
    }
    match (major_minor(client), major_minor(server)) {
        (Some((cmaj, cmin)), Some((smaj, smin))) => cmaj == smaj && cmin.abs_diff(smin) <= 1,
        _ => false,
    }
}

/// Qdrant-backed VectorStore implementation
pub struct QdrantVectorStore {
    client: Qdrant,
    config: QdrantVectorStoreConfig,
}

/// How long to wait before each new attempt at a Qdrant that does not answer.
/// It wakes in a few seconds: asked every second, up to 15.
const QDRANT_WAKE_DELAYS_MS: [u64; 16] = [
    250, 750, 1_000, 1_000, 1_000, 1_000, 1_000, 1_000, 1_000, 1_000, 1_000, 1_000, 1_000, 1_000,
    1_000, 1_000,
];

/// Run `request` again while Qdrant cannot be reached: it may be asleep, and a
/// platform starts it on the first connection, which it refuses meanwhile. Every
/// request made here can be repeated: points are written, marked and deleted by
/// id. Any other failure is returned at once.
async fn awake<T, F>(request: impl Fn() -> F) -> Result<T, QdrantError>
where
    F: std::future::Future<Output = Result<T, QdrantError>>,
{
    for delay in QDRANT_WAKE_DELAYS_MS {
        match request().await {
            Err(e) if unreachable(&e) => {
                tracing::debug!(error = %e, "Qdrant does not answer; waiting for it");
                tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
            }
            outcome => return outcome,
        }
    }
    request().await
}

/// The client says "Internal" when it could not connect at all, gRPC
/// "Unavailable" (14) when an open connection turned out to be dead, and
/// "Cancelled" (1) or "transport error" when one was accepted and dropped by
/// whatever stands in front of a server still starting.
fn unreachable(error: &QdrantError) -> bool {
    match error {
        QdrantError::ResponseError { status } => {
            matches!(status.code() as i32, 1 | 14)
                || status.message().starts_with("Failed to connect")
                || status.message() == "transport error"
        }
        _ => false,
    }
}

impl QdrantVectorStore {
    /// The version the Qdrant server reports (its health check).
    pub async fn server_version(&self) -> crate::Result<String> {
        self.client
            .health_check()
            .await
            .map(|reply| reply.version)
            .map_err(|e| crate::Error::StorageError(format!("Qdrant health check failed: {e}")))
    }

    /// Create a new QdrantVectorStore and ensure the collection exists
    pub async fn new(config: QdrantVectorStoreConfig) -> crate::Result<Self> {
        let mut builder = Qdrant::from_url(&config.url);
        if let Some(ref key) = config.api_key {
            builder = builder.api_key(key.clone());
        }
        // Per-request timeout. The default is generous because collection
        // creation can be slow on some storage (e.g. networked/overlay disks);
        // tunable via env so operators can tighten or loosen it.
        let timeout_ms: u64 = std::env::var("KUMBUKUMBU_RAG_QDRANT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30_000);
        builder = builder.timeout(std::time::Duration::from_millis(timeout_ms));
        // Pings only while a request is open. The client's default sends one
        // every 10 seconds for ever, and a platform that puts idle services to
        // sleep then never sees this one idle, nor Qdrant.
        builder.set_keep_alive_while_idle(false);

        let client = builder.build().map_err(|e| {
            crate::Error::StorageError(format!("Failed to build Qdrant client: {e}"))
        })?;

        // Ensure collection exists with correct vector configuration
        let distance = match config.metric.as_str() {
            "cosine" => QdrantDistance::Cosine,
            "dot_product" => QdrantDistance::Dot,
            "l2" => QdrantDistance::Euclid,
            other => {
                return Err(crate::Error::ConfigError(format!(
                    "Unsupported Qdrant distance metric: {other}"
                )))
            }
        };

        // Create collection if it does not exist yet
        let collections = awake(|| client.list_collections()).await.map_err(|e| {
            crate::Error::StorageError(format!("Qdrant list_collections failed: {e}"))
        })?;

        let exists = collections
            .collections
            .iter()
            .any(|c| c.name == config.collection_name);

        if !exists {
            awake(|| {
                client.create_collection(
                    CreateCollectionBuilder::new(&config.collection_name).vectors_config(
                        VectorParamsBuilder::new(config.dimension as u64, distance),
                    ),
                )
            })
            .await
            .map_err(|e| {
                crate::Error::StorageError(format!("Qdrant create_collection failed: {e}"))
            })?;
        }

        Ok(Self { client, config })
    }

    /// Build a Qdrant payload [`Filter`] from a [`ScopeFilter`]; `None` when the
    /// scope is unconstrained (so no filter is attached to the search).
    fn build_filter(filter: &ScopeFilter) -> Option<Filter> {
        let mut conds: Vec<Condition> = Vec::new();
        // Drive every string condition from the SAME shared list as the
        // in-memory predicate (`scope_matches`) so the two paths enforce the
        // identical field set — including `_kind`.
        for (key, field) in filter.string_fields() {
            if let Some(v) = field {
                conds.push(Condition::matches(key, v.clone()));
            }
        }
        // The durable `_published` marker, applied identically to the in-memory
        // path. Legacy points lacking `_published` are excluded by this `must`
        // match, exactly like a missing `_kind`.
        if let Some(want) = filter.published {
            conds.push(Condition::matches("_published", want));
        }
        if conds.is_empty() {
            None
        } else {
            Some(Filter::must(conds))
        }
    }

    /// Shared search path. When `filter` is `Some`, the scope predicate is
    /// pushed to Qdrant as a payload filter so top-k is computed server-side
    /// over the requested scope only (other tenants cannot crowd out results).
    async fn search_impl(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
        filter: Option<&ScopeFilter>,
    ) -> crate::Result<Vec<ScoredResult>> {
        if query.len() != self.config.dimension {
            return Err(crate::Error::ConfigError(format!(
                "Query dimension mismatch: expected {}, got {}",
                self.config.dimension,
                query.len()
            )));
        }

        let mut search =
            SearchPointsBuilder::new(&self.config.collection_name, query.to_vec(), k as u64)
                .with_payload(true);

        if let Some(scope) = filter {
            if let Some(f) = Self::build_filter(scope) {
                search = search.filter(f);
            }
        }

        let response = awake(|| self.client.search_points(search.clone()))
            .await
            .map_err(|e| crate::Error::StorageError(format!("Qdrant search_points failed: {e}")))?;

        let mut results = Vec::new();
        for point in response.result {
            let id = match point.id.and_then(|p| p.point_id_options) {
                Some(qdrant_client::qdrant::point_id::PointIdOptions::Num(v)) => v,
                _ => continue,
            };

            // Qdrant gives the distance itself, where lower is closer. Scores
            // here are higher when closer, as in the in-memory store.
            let score = if self.config.metric == "l2" {
                -point.score
            } else {
                point.score
            };
            let payload_json = serde_json::to_value(point.payload)
                .unwrap_or_else(|_| Value::Object(Default::default()));

            if let Some(thresh) = threshold {
                if score < thresh {
                    continue;
                }
            }

            results.push(ScoredResult {
                id,
                score,
                payload: Some(payload_json),
            });
        }

        results.sort_by(|a, b| higher_first(a.score, b.score));
        Ok(results)
    }
}

/// A Qdrant point as this crate's, without its vector; `None` for a UUID id,
/// which nothing here writes.
fn as_point(
    id: Option<qdrant_client::qdrant::PointId>,
    payload: impl serde::Serialize,
) -> Option<Point> {
    use qdrant_client::qdrant::point_id::PointIdOptions;
    match id.and_then(|p| p.point_id_options) {
        Some(PointIdOptions::Num(id)) => Some(Point {
            id,
            vector: Vec::new(),
            payload: serde_json::to_value(payload).ok(),
        }),
        _ => None,
    }
}

impl QdrantVectorStore {
    /// Visit every point with the payload `selector` lets through.
    async fn scan(
        &self,
        selector: qdrant_client::qdrant::with_payload_selector::SelectorOptions,
        visit: &mut (dyn FnMut(Point) + Send),
    ) -> crate::Result<ScanOutcome> {
        use qdrant_client::qdrant::ScrollPointsBuilder;

        // Safety cap so a pathologically large collection can't exhaust memory
        // during restore. Tunable via env for large corpora.
        let max_points: usize = std::env::var("KUMBUKUMBU_RAG_HYDRATE_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1_000_000);

        let mut seen = 0usize;
        let mut offset: Option<qdrant_client::qdrant::PointId> = None;
        loop {
            let mut builder = ScrollPointsBuilder::new(&self.config.collection_name)
                .limit(256)
                .with_payload(selector.clone())
                .with_vectors(false);
            if let Some(o) = offset.clone() {
                builder = builder.offset(o);
            }
            let resp = awake(|| self.client.scroll(builder.clone()))
                .await
                .map_err(|e| crate::Error::StorageError(format!("Qdrant scroll failed: {e}")))?;

            for point in resp
                .result
                .into_iter()
                .filter_map(|pt| as_point(pt.id, pt.payload))
            {
                seen += 1;
                visit(point);
            }

            match resp.next_page_offset {
                // Stopping at the cap with more to read is an INCOMPLETE scan:
                // said as such, never a silently truncated "successful" restore.
                Some(_) if seen >= max_points => {
                    let reason = format!(
                        "scroll_all hit KUMBUKUMBU_RAG_HYDRATE_MAX ({max_points}); scan truncated"
                    );
                    tracing::warn!(max = max_points, "Qdrant {reason}");
                    return Ok(ScanOutcome {
                        complete: false,
                        reason: Some(reason),
                    });
                }
                Some(o) => offset = Some(o),
                None => break,
            }
        }
        Ok(ScanOutcome {
            complete: true,
            reason: None,
        })
    }
}

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn upsert(
        &self,
        id: u64,
        vector: Vec<f32>,
        metadata: Option<Value>,
    ) -> crate::Result<()> {
        if vector.len() != self.config.dimension {
            return Err(crate::Error::ConfigError(format!(
                "Vector dimension mismatch: expected {}, got {}",
                self.config.dimension,
                vector.len()
            )));
        }

        let payload_value = metadata.unwrap_or_else(|| Value::Object(Default::default()));
        let payload: QdrantPayload = payload_value
            .try_into()
            .map_err(|e| crate::Error::StorageError(format!("Payload conversion error: {e}")))?;

        let points = vec![PointStruct::new(id, vector, payload)];

        use qdrant_client::qdrant::UpsertPointsBuilder;
        // wait(true): the point must be committed before a subsequent publish
        // set_payload (or a search) can observe it — the publish protocol depends
        // on this ordering.
        let request = UpsertPointsBuilder::new(&self.config.collection_name, points).wait(true);
        awake(|| self.client.upsert_points(request.clone()))
            .await
            .map_err(|e| crate::Error::StorageError(format!("Qdrant upsert_points failed: {e}")))?;

        Ok(())
    }

    async fn delete(&self, id: u64) -> crate::Result<()> {
        use qdrant_client::qdrant::{DeletePointsBuilder, PointsIdsList};

        let points_list = PointsIdsList {
            ids: vec![id.into()],
        };

        let request = DeletePointsBuilder::new(&self.config.collection_name)
            .points(points_list)
            .wait(true);
        awake(|| self.client.delete_points(request.clone()))
            .await
            .map_err(|e| crate::Error::StorageError(format!("Qdrant delete_points failed: {e}")))?;

        Ok(())
    }

    async fn delete_by_filter(&self, filter: &ScopeFilter) -> crate::Result<()> {
        use qdrant_client::qdrant::DeletePointsBuilder;

        // Server-side filtered deletion: one confirmed round-trip removes every
        // matching point (chunks AND manifests). Refuse an unconstrained filter
        // so a caller bug can never wipe the whole collection through this path.
        let Some(qfilter) = Self::build_filter(filter) else {
            return Err(crate::Error::ConfigError(
                "delete_by_filter refused: unconstrained scope filter".to_string(),
            ));
        };
        let request = DeletePointsBuilder::new(&self.config.collection_name)
            .points(qfilter)
            .wait(true);
        awake(|| self.client.delete_points(request.clone()))
            .await
            .map_err(|e| {
                crate::Error::StorageError(format!("Qdrant delete_by_filter failed: {e}"))
            })?;
        Ok(())
    }

    async fn set_payload(&self, ids: Vec<u64>, payload: Value) -> crate::Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        use qdrant_client::qdrant::{
            points_selector::PointsSelectorOneOf, PointsIdsList, SetPayloadPointsBuilder,
        };
        let qpayload: QdrantPayload = payload
            .try_into()
            .map_err(|e| crate::Error::StorageError(format!("Payload conversion error: {e}")))?;
        let selector = PointsSelectorOneOf::Points(PointsIdsList {
            ids: ids.into_iter().map(Into::into).collect(),
        });
        let request = SetPayloadPointsBuilder::new(&self.config.collection_name, qpayload)
            .points_selector(selector)
            .wait(true);
        awake(|| self.client.set_payload(request.clone()))
            .await
            .map_err(|e| crate::Error::StorageError(format!("Qdrant set_payload failed: {e}")))?;
        Ok(())
    }

    async fn search(&self, query: &[f32], k: usize) -> crate::Result<Vec<ScoredResult>> {
        self.search_with_threshold(query, k, None).await
    }

    async fn search_with_threshold(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
    ) -> crate::Result<Vec<ScoredResult>> {
        self.search_impl(query, k, threshold, None).await
    }

    async fn search_scoped(
        &self,
        query: &[f32],
        k: usize,
        threshold: Option<f32>,
        filter: &ScopeFilter,
    ) -> crate::Result<Vec<ScoredResult>> {
        self.search_impl(query, k, threshold, Some(filter)).await
    }

    async fn upsert_batch(&self, points: Vec<Point>) -> crate::Result<()> {
        if points.is_empty() {
            return Ok(());
        }
        let mut structs = Vec::with_capacity(points.len());
        for p in points {
            if p.vector.len() != self.config.dimension {
                return Err(crate::Error::ConfigError(format!(
                    "Vector dimension mismatch: expected {}, got {}",
                    self.config.dimension,
                    p.vector.len()
                )));
            }
            let payload_value = p
                .payload
                .unwrap_or_else(|| Value::Object(Default::default()));
            let payload: QdrantPayload = payload_value.try_into().map_err(|e| {
                crate::Error::StorageError(format!("Payload conversion error: {e}"))
            })?;
            structs.push(PointStruct::new(p.id, p.vector, payload));
        }

        use qdrant_client::qdrant::UpsertPointsBuilder;
        let request = UpsertPointsBuilder::new(&self.config.collection_name, structs).wait(true);
        awake(|| self.client.upsert_points(request.clone()))
            .await
            .map_err(|e| {
                crate::Error::StorageError(format!("Qdrant upsert_points (batch) failed: {e}"))
            })?;
        Ok(())
    }

    async fn delete_batch(&self, ids: Vec<u64>) -> crate::Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        use qdrant_client::qdrant::{DeletePointsBuilder, PointsIdsList};

        let points_list = PointsIdsList {
            ids: ids.into_iter().map(Into::into).collect(),
        };
        let request = DeletePointsBuilder::new(&self.config.collection_name)
            .points(points_list)
            .wait(true);
        awake(|| self.client.delete_points(request.clone()))
            .await
            .map_err(|e| {
                crate::Error::StorageError(format!("Qdrant delete_points (batch) failed: {e}"))
            })?;
        Ok(())
    }

    async fn health(&self) -> crate::Result<()> {
        use qdrant_client::qdrant::CountPointsBuilder;
        // Lightweight, bounded probe: an inexact count round-trips to Qdrant
        // without scanning. Wrapped in a hard timeout so a dead/slow Qdrant
        // surfaces as an error (→ 503) instead of hanging the readiness check.
        let fut = self
            .client
            .count(CountPointsBuilder::new(&self.config.collection_name).exact(false));
        match tokio::time::timeout(std::time::Duration::from_secs(2), fut).await {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(e)) => Err(crate::Error::StorageError(format!(
                "Qdrant health probe failed: {e}"
            ))),
            Err(_) => Err(crate::Error::StorageError(
                "Qdrant health probe timed out".to_string(),
            )),
        }
    }

    async fn get_points(&self, ids: &[u64]) -> crate::Result<Vec<Point>> {
        use qdrant_client::qdrant::GetPointsBuilder;

        // A manifest holds a whole document: a few per message, not a page of
        // them in one, and all the messages at once.
        let reads = ids.chunks(16).map(|some| {
            let request = GetPointsBuilder::new(
                &self.config.collection_name,
                some.iter().map(|id| (*id).into()).collect::<Vec<_>>(),
            )
            .with_payload(true)
            .with_vectors(false);
            awake(move || self.client.get_points(request.clone()))
        });
        let mut out = Vec::with_capacity(ids.len());
        for response in futures_util::future::join_all(reads).await {
            let response = response.map_err(|e| {
                crate::Error::StorageError(format!("Qdrant get_points failed: {e}"))
            })?;
            out.extend(
                response
                    .result
                    .into_iter()
                    .filter_map(|pt| as_point(pt.id, pt.payload)),
            );
        }
        Ok(out)
    }

    async fn scan_fields(
        &self,
        fields: &[&str],
        visit: &mut (dyn FnMut(Point) + Send),
    ) -> crate::Result<ScanOutcome> {
        use qdrant_client::qdrant::{
            with_payload_selector::SelectorOptions, PayloadIncludeSelector,
        };
        let only = PayloadIncludeSelector {
            fields: fields.iter().map(|f| f.to_string()).collect(),
        };
        self.scan(SelectorOptions::Include(only), visit).await
    }

    async fn scroll_all(&self) -> crate::Result<ScrollAllResult> {
        use qdrant_client::qdrant::with_payload_selector::SelectorOptions;
        let mut points = Vec::new();
        let outcome = self
            .scan(SelectorOptions::Enable(true), &mut |point| {
                points.push(point)
            })
            .await?;
        Ok(ScrollAllResult {
            points,
            complete: outcome.complete,
            reason: outcome.reason,
        })
    }

    async fn count(&self) -> crate::Result<u64> {
        let info = awake(|| self.client.collection_info(&self.config.collection_name))
            .await
            .map_err(|e| {
                crate::Error::StorageError(format!("Qdrant collection_info failed: {e}"))
            })?;

        Ok(info.result.unwrap_or_default().points_count.unwrap_or(0) as u64)
    }

    async fn clear(&self) -> crate::Result<()> {
        // Delete and recreate the collection for a clean slate
        awake(|| self.client.delete_collection(&self.config.collection_name))
            .await
            .map_err(|e| {
                crate::Error::StorageError(format!("Qdrant delete_collection failed: {e}"))
            })?;

        // Recreate collection
        let distance = match self.config.metric.as_str() {
            "cosine" => QdrantDistance::Cosine,
            "dot_product" => QdrantDistance::Dot,
            "l2" => QdrantDistance::Euclid,
            other => {
                return Err(crate::Error::ConfigError(format!(
                    "Unsupported Qdrant distance metric: {other}"
                )))
            }
        };

        self.client
            .create_collection(
                CreateCollectionBuilder::new(&self.config.collection_name).vectors_config(
                    VectorParamsBuilder::new(self.config.dimension as u64, distance),
                ),
            )
            .await
            .map_err(|e| {
                crate::Error::StorageError(format!("Qdrant create_collection failed: {e}"))
            })?;

        Ok(())
    }

    fn backend_name(&self) -> &str {
        "qdrant"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_infinite_vector_does_not_break_the_ranking() {
        // Its score is NaN; a sort that takes NaN for equal to all may panic.
        let store = InMemoryVectorStore::new(1);
        for id in 0..200u64 {
            let value = if id % 3 == 0 { f32::INFINITY } else { 1.0 };
            store.upsert(id, vec![value], None).await.unwrap();
        }
        let found = store.search(&[1.0], 200).await.unwrap();
        assert!(!found[0].score.is_nan() && found[199].score.is_nan());
        assert_eq!(found[0].id, 1);
    }

    #[tokio::test]
    async fn a_vector_written_again_without_a_payload_has_none() {
        let store = InMemoryVectorStore::new(1);
        let old = serde_json::json!({"text": "old"});
        store.upsert(1, vec![1.0], Some(old)).await.unwrap();
        store.upsert(1, vec![1.0], None).await.unwrap();
        assert!(store.search(&[1.0], 1).await.unwrap()[0].payload.is_none());
    }

    #[tokio::test]
    async fn a_search_by_fields_ranks_only_what_holds_them() {
        let store = InMemoryVectorStore::new(2);
        for id in 0..50u64 {
            let payload = serde_json::json!({"tenant": if id == 7 {"a"} else {"b"}, "n": id});
            let vector = vec![if id == 7 { 0.1 } else { 1.0 }, 1.0 - 0.01 * id as f32];
            store.upsert(id, vector, Some(payload)).await.unwrap();
        }
        let fields = |v: Value| v.as_object().unwrap().clone();
        let a = fields(serde_json::json!({"tenant": "a"}));
        let found = store.search_where(&[1.0, 0.0], 3, &a).unwrap();
        assert_eq!(found.iter().map(|r| r.id).collect::<Vec<_>>(), [7]);
        assert_eq!(store.ids_where(&a), [7]);
        assert_eq!(store.ids_among([6, 7, 99], &a), [7]);
        assert_eq!(store.ids_where(&fields(serde_json::json!({"n": 3.0}))), [3]);
        assert!(store
            .ids_where(&fields(serde_json::json!({"other": null})))
            .is_empty());
    }

    /// Qdrant asleep: nothing listens, then it does. The client's own error is
    /// used, so a change of its wording fails here.
    #[tokio::test]
    async fn a_request_waits_for_a_qdrant_that_is_waking() {
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", free.local_addr().unwrap());
        drop(free);
        let client = Qdrant::from_url(&url)
            .skip_compatibility_check()
            .build()
            .unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let answer = awake(|| async {
            if calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2 {
                client.list_collections().await.map(|_| "listed")
            } else {
                Ok("awake")
            }
        })
        .await;
        assert_eq!(answer.unwrap(), "awake");
        assert_eq!(calls.into_inner(), 3);
    }

    #[tokio::test]
    async fn a_connection_dropped_at_once_is_waited_for_too() {
        let front = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", front.local_addr().unwrap());
        tokio::spawn(async move { while front.accept().await.is_ok() {} });
        let client = Qdrant::from_url(&url)
            .skip_compatibility_check()
            .build()
            .unwrap();
        let error = client.list_collections().await.unwrap_err();
        assert!(unreachable(&error), "{error}");
    }

    #[tokio::test]
    async fn a_refusal_is_not_waited_for() {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let answer: Result<(), _> = awake(|| async {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Err(QdrantError::ConversionError("no".to_string()))
        })
        .await;
        assert!(answer.is_err());
        assert_eq!(calls.into_inner(), 1);
    }

    #[test]
    fn the_client_version_said_is_the_one_compiled_in() {
        let lock = include_str!("../../../Cargo.lock");
        let entry = lock
            .split("[[package]]")
            .find(|p| p.contains("name = \"qdrant-client\""))
            .expect("qdrant-client is in Cargo.lock");
        assert!(
            entry.contains(&format!("version = \"{QDRANT_CLIENT_VERSION}\"")),
            "QDRANT_CLIENT_VERSION ({QDRANT_CLIENT_VERSION}) is not the qdrant-client in Cargo.lock"
        );
    }

    #[test]
    fn a_client_and_server_are_compatible_by_qdrants_rule() {
        assert!(qdrant_versions_compatible("1.20.0", "1.20.3"));
        assert!(qdrant_versions_compatible("1.20.0", "v1.21.0"));
        assert!(qdrant_versions_compatible("1.20.0", "1.19.2"));
        assert!(
            !qdrant_versions_compatible("1.16.0", "1.20.0"),
            "what production logged"
        );
        assert!(!qdrant_versions_compatible("1.20.0", "2.0.0"));
        assert!(!qdrant_versions_compatible("1.20.0", "dev"));
    }

    // NOTE: Qdrant integration tests are provided as #[ignore] stubs since they
    // require a running Qdrant instance. Enable and configure KUMBUKUMBU_RAG_QDRANT_URL to run.

    #[tokio::test]
    #[ignore]
    async fn test_qdrant_vector_store_upsert_and_search() {
        let url = std::env::var("KUMBUKUMBU_RAG_QDRANT_URL")
            .unwrap_or_else(|_| "http://localhost:6334".to_string());
        let config = QdrantVectorStoreConfig::new(url, "kumbukumbu_test", 2).with_metric("cosine");

        let store = QdrantVectorStore::new(config).await.unwrap();
        store.clear().await.unwrap();

        store
            .upsert(
                1,
                vec![1.0, 0.0],
                Some(serde_json::json!({"text": "hello"})),
            )
            .await
            .unwrap();
        let results = store.search(&[1.0, 0.0], 1).await.unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 1);
    }

    #[tokio::test]
    async fn test_in_memory_store_upsert() {
        let store = InMemoryVectorStore::new(2);
        store.upsert(1, vec![1.0, 0.0], None).await.unwrap();
        assert_eq!(store.count().await.unwrap(), 1);
    }

    #[tokio::test]
    async fn test_in_memory_store_search() {
        let store = InMemoryVectorStore::new(2);
        store.upsert(1, vec![1.0, 0.0], None).await.unwrap();
        store.upsert(2, vec![0.0, 1.0], None).await.unwrap();

        let results = store.search(&[1.0, 0.0], 1).await.unwrap();
        assert_eq!(results[0].id, 1);
    }

    #[tokio::test]
    async fn test_in_memory_store_delete() {
        let store = InMemoryVectorStore::new(2);
        store.upsert(1, vec![1.0, 0.0], None).await.unwrap();
        store.delete(1).await.unwrap();
        assert_eq!(store.count().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn test_in_memory_store_clear() {
        let store = InMemoryVectorStore::new(2);
        store.upsert(1, vec![1.0, 0.0], None).await.unwrap();
        store.upsert(2, vec![0.0, 1.0], None).await.unwrap();
        store.clear().await.unwrap();
        assert_eq!(store.count().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn test_in_memory_store_l2_metric() {
        let store = InMemoryVectorStore::with_metric(2, "l2");
        store.upsert(1, vec![1.0, 0.0], None).await.unwrap();
        store.upsert(2, vec![0.0, 1.0], None).await.unwrap();

        let results = store.search(&[1.0, 0.0], 2).await.unwrap();
        assert_eq!(results[0].id, 1);
        assert!(results[0].score > results[1].score);
    }

    #[tokio::test]
    async fn test_in_memory_store_l2_squared_metric() {
        let store = InMemoryVectorStore::with_metric(2, "l2_squared");
        store.upsert(1, vec![1.0, 0.0], None).await.unwrap();
        store.upsert(2, vec![0.0, 1.0], None).await.unwrap();

        let results = store.search(&[1.0, 0.0], 2).await.unwrap();
        assert_eq!(results[0].id, 1);
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn test_stable_point_id_is_deterministic_and_distinct() {
        // Same (doc, version, chunk) → same id (idempotent re-ingest / restart-safe).
        assert_eq!(
            stable_point_id("dk", "v1", 0),
            stable_point_id("dk", "v1", 0)
        );
        // Different chunk index, doc, or VERSION → different id.
        assert_ne!(
            stable_point_id("dk", "v1", 0),
            stable_point_id("dk", "v1", 1)
        );
        assert_ne!(
            stable_point_id("dk", "v1", 0),
            stable_point_id("dk2", "v1", 0)
        );
        assert_ne!(
            stable_point_id("dk", "v1", 0),
            stable_point_id("dk", "v2", 0)
        );
        // Manifest id is domain-separated from any chunk id.
        assert_ne!(manifest_point_id("dk"), stable_point_id("dk", "v1", 0));
        assert_ne!(collection_manifest_point_id("ck"), manifest_point_id("ck"));
    }

    #[test]
    fn test_scope_key_workspace_sentinel_no_collision() {
        // Tenant-wide (None) must not equal a real workspace — including "".
        let tenant_wide = scope_key("t", "a", None, "doc");
        let empty_ws = scope_key("t", "a", Some(""), "doc");
        let real_ws = scope_key("t", "a", Some("w"), "doc");
        assert_ne!(tenant_wide, empty_ws);
        assert_ne!(tenant_wide, real_ws);
        assert_ne!(empty_ws, real_ws);
        // Length-prefix defeats delimiter forgery: a ':' inside an id cannot
        // masquerade as a different scope split.
        assert_ne!(
            scope_key("t", "a", None, "x:y"),
            scope_key("t", "a:x", None, "y")
        );
        assert_ne!(
            scope_key("t", "a", Some("w"), "d"),
            scope_key("t", "a", Some("wd"), "")
        );
    }

    #[test]
    fn test_content_version_stable_and_change_sensitive() {
        let a = vec!["hello".to_string(), "world".to_string()];
        let b = vec!["hello".to_string(), "world".to_string()];
        let c = vec!["hello".to_string(), "planet".to_string()];
        let reordered = vec!["world".to_string(), "hello".to_string()];
        assert_eq!(content_version(&a), content_version(&b));
        assert_ne!(content_version(&a), content_version(&c));
        assert_ne!(content_version(&a), content_version(&reordered));
    }

    #[tokio::test]
    async fn test_in_memory_delete_by_filter() {
        let store = InMemoryVectorStore::new(2);
        store
            .upsert(
                1,
                vec![1.0, 0.0],
                Some(serde_json::json!({"_tenant_id": "A", "_kind": "chunk"})),
            )
            .await
            .unwrap();
        store
            .upsert(
                2,
                vec![0.0, 1.0],
                Some(serde_json::json!({"_tenant_id": "A", "_kind": "docmeta"})),
            )
            .await
            .unwrap();
        store
            .upsert(
                3,
                vec![0.5, 0.5],
                Some(serde_json::json!({"_tenant_id": "B", "_kind": "chunk"})),
            )
            .await
            .unwrap();
        // Purge tenant A (both chunk AND manifest) — kind left unconstrained.
        let filter = ScopeFilter {
            tenant_id: Some("A".into()),
            ..Default::default()
        };
        store.delete_by_filter(&filter).await.unwrap();
        assert_eq!(store.count().await.unwrap(), 1);
        let all = store.scroll_all().await.unwrap();
        assert!(all.complete);
        assert_eq!(all.points[0].id, 3);
    }

    #[tokio::test]
    async fn a_scan_visits_every_point_with_the_named_fields_only() {
        let store = InMemoryVectorStore::new(2);
        for id in 1..=3u64 {
            let payload = serde_json::json!({"_kind": "chunk", "_text": "long", "n": id});
            store
                .upsert(id, vec![1.0, 0.0], Some(payload))
                .await
                .unwrap();
        }
        let mut seen = Vec::new();
        let outcome = store
            .scan_fields(&["_kind"], &mut |p| seen.push(p))
            .await
            .unwrap();
        assert!(outcome.complete);
        assert_eq!(seen.len(), 3);
        assert!(seen
            .iter()
            .all(|p| p.payload == Some(serde_json::json!({"_kind": "chunk"}))));

        let mut got = store.get_points(&[3, 9, 1]).await.unwrap();
        got.sort_by_key(|p| p.id);
        let ids: Vec<u64> = got.iter().map(|p| p.id).collect();
        assert_eq!(ids, [1, 3]);
        assert_eq!(got[0].payload.as_ref().unwrap()["_text"], "long");
    }

    #[tokio::test]
    async fn test_in_memory_health_and_scroll_roundtrip() {
        let store = InMemoryVectorStore::new(2);
        assert!(store.health().await.is_ok());
        let payload = serde_json::json!({"_doc_id": "d1", "_text": "hello"});
        store
            .upsert(7, vec![1.0, 0.0], Some(payload.clone()))
            .await
            .unwrap();
        let all = store.scroll_all().await.unwrap();
        assert!(all.complete);
        assert_eq!(all.points.len(), 1);
        assert_eq!(all.points[0].id, 7);
        assert_eq!(all.points[0].payload.as_ref().unwrap()["_text"], "hello");
    }

    // A globally-closer vector belongs to ANOTHER tenant; the
    // requesting tenant must still receive exactly its own top-k.
    #[tokio::test]
    async fn test_in_memory_scope_filter_excludes_other_tenant() {
        let store = InMemoryVectorStore::new(2);
        // Tenant B owns the vector that is globally closest to the query.
        store
            .upsert(
                1,
                vec![1.0, 0.0],
                Some(serde_json::json!({"_tenant_id": "B", "_app_id": "app"})),
            )
            .await
            .unwrap();
        // Tenant A owns two slightly-farther vectors.
        store
            .upsert(
                2,
                vec![0.9, 0.1],
                Some(serde_json::json!({"_tenant_id": "A", "_app_id": "app"})),
            )
            .await
            .unwrap();
        store
            .upsert(
                3,
                vec![0.8, 0.2],
                Some(serde_json::json!({"_tenant_id": "A", "_app_id": "app"})),
            )
            .await
            .unwrap();

        let filter = ScopeFilter {
            tenant_id: Some("A".into()),
            app_id: Some("app".into()),
            ..Default::default()
        };
        let results = store
            .search_scoped(&[1.0, 0.0], 2, None, &filter)
            .await
            .unwrap();

        // Exactly tenant A's top-k — tenant B's closer vector is filtered out
        // BEFORE ranking, so it cannot crowd out A's results.
        assert_eq!(results.len(), 2);
        for r in &results {
            assert!(r.id != 1, "tenant B's point must not appear");
            assert_eq!(r.payload.as_ref().unwrap()["_tenant_id"], "A");
        }
        assert_eq!(results[0].id, 2);
    }

    // ── Restart durability against a REAL Qdrant instance. ──
    // Covers ingest → "restart" (fresh client, same collection) → search
    // reconstructs text from durable payload → re-ingest is idempotent (stable
    // ids, no duplicate points) → delete → clear. Gated on KUMBUKUMBU_RAG_QDRANT_URL.
    #[tokio::test]
    #[ignore]
    async fn test_qdrant_restart_durability_and_stable_ids() {
        let url = match std::env::var("KUMBUKUMBU_RAG_QDRANT_URL") {
            Ok(u) if !u.trim().is_empty() => u,
            _ => return, // skip when no Qdrant configured
        };
        let coll = "kumbukumbu_restart_test";
        let cfg = || QdrantVectorStoreConfig::new(url.clone(), coll, 2).with_metric("cosine");

        let store = QdrantVectorStore::new(cfg()).await.unwrap();
        store.clear().await.unwrap();

        let doc_key = scope_key("t", "a", None, "doc1");
        let version = content_version(&["durable chunk text".to_string()]);
        let id = stable_point_id(&doc_key, &version, 0);
        let payload = serde_json::json!({
            "_tenant_id": "t", "_app_id": "a", "_doc_id": "doc1", "_text": "durable chunk text",
            "_kind": KIND_CHUNK,
        });
        store
            .upsert_batch(vec![Point {
                id,
                vector: vec![1.0, 0.0],
                payload: Some(payload.clone()),
            }])
            .await
            .unwrap();

        // "Restart": drop the store and build a fresh client over the same collection.
        drop(store);
        let store2 = QdrantVectorStore::new(cfg()).await.unwrap();
        assert!(store2.health().await.is_ok());

        // Read whole by id; scanned without the text.
        let got = store2.get_points(&[id, id ^ 1]).await.unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!((got[0].id, got[0].payload.as_ref()), (id, Some(&payload)));
        let mut seen = Vec::new();
        let outcome = store2
            .scan_fields(&["_kind", "_doc_id"], &mut |p| seen.push(p))
            .await
            .unwrap();
        assert!(outcome.complete);
        assert_eq!(
            seen[0].payload,
            Some(serde_json::json!({"_kind": KIND_CHUNK, "_doc_id": "doc1"}))
        );

        // Search reconstructs text from the durable payload after restart, and
        // the chunk-kind filter is honoured server-side.
        let filter = ScopeFilter {
            tenant_id: Some("t".into()),
            app_id: Some("a".into()),
            kind: Some(KIND_CHUNK.into()),
            ..Default::default()
        };
        let hits = store2
            .search_scoped(&[1.0, 0.0], 5, None, &filter)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);
        assert_eq!(
            hits[0].payload.as_ref().unwrap()["_text"],
            "durable chunk text"
        );

        // Re-ingest same (doc, version, chunk) → SAME id → idempotent overwrite.
        let store3 = QdrantVectorStore::new(cfg()).await.unwrap();
        store3
            .upsert_batch(vec![Point {
                id,
                vector: vec![1.0, 0.0],
                payload: Some(payload),
            }])
            .await
            .unwrap();
        assert_eq!(
            store3.count().await.unwrap(),
            1,
            "stable ids must not duplicate on re-ingest"
        );

        // Scope filter excludes other tenants.
        let other = ScopeFilter {
            tenant_id: Some("other".into()),
            app_id: Some("a".into()),
            ..Default::default()
        };
        assert!(store3
            .search_scoped(&[1.0, 0.0], 5, None, &other)
            .await
            .unwrap()
            .is_empty());

        // Backend-native filtered deletion removes the point (fail-closed path).
        let purge = ScopeFilter {
            tenant_id: Some("t".into()),
            app_id: Some("a".into()),
            ..Default::default()
        };
        store3.delete_by_filter(&purge).await.unwrap();
        assert_eq!(store3.count().await.unwrap(), 0);
        store3.clear().await.unwrap();
    }

    // ── The durable `_published` marker excludes staged/superseded
    // chunks BEFORE top-k, in both the in-memory and (below) Qdrant paths. ──
    #[tokio::test]
    async fn test_scope_filter_published_marker_excludes_staged_and_superseded() {
        let store = InMemoryVectorStore::new(2);
        // Published chunk.
        store
            .upsert(
                1,
                vec![1.0, 0.0],
                Some(serde_json::json!({"_kind": "chunk", "_published": true})),
            )
            .await
            .unwrap();
        // Staged (false) chunk — closer to the query than the published one.
        store
            .upsert(
                2,
                vec![1.0, 0.0],
                Some(serde_json::json!({"_kind": "chunk", "_published": false})),
            )
            .await
            .unwrap();
        // Legacy chunk with NO marker — treated as NOT published.
        store
            .upsert(
                3,
                vec![1.0, 0.0],
                Some(serde_json::json!({"_kind": "chunk"})),
            )
            .await
            .unwrap();

        let filter = ScopeFilter {
            kind: Some(KIND_CHUNK.into()),
            published: Some(true),
            ..Default::default()
        };
        let hits = store
            .search_scoped(&[1.0, 0.0], 10, None, &filter)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1, "only the published chunk is returned");
        assert_eq!(hits[0].id, 1);

        // scope_matches agrees with the server-side predicate for every case.
        let p_true = serde_json::json!({"_kind": "chunk", "_published": true});
        let p_false = serde_json::json!({"_kind": "chunk", "_published": false});
        let p_none = serde_json::json!({"_kind": "chunk"});
        assert!(scope_matches(Some(&p_true), &filter));
        assert!(!scope_matches(Some(&p_false), &filter));
        assert!(!scope_matches(Some(&p_none), &filter));
    }

    #[tokio::test]
    async fn test_in_memory_set_payload_merges_and_preserves() {
        let store = InMemoryVectorStore::new(2);
        store
            .upsert(
                1,
                vec![1.0, 0.0],
                Some(serde_json::json!({"_kind": "chunk", "_published": false, "keep": "me"})),
            )
            .await
            .unwrap();
        // Flip only `_published`; other keys must be preserved (merge semantics).
        store
            .set_payload(vec![1], serde_json::json!({"_published": true}))
            .await
            .unwrap();
        let all = store.scroll_all().await.unwrap();
        let p = all.points[0].payload.as_ref().unwrap();
        assert_eq!(p["_published"], true);
        assert_eq!(p["keep"], "me");
        assert_eq!(p["_kind"], "chunk");
        // set_payload on a non-existent id is a no-op (does not create a point).
        store
            .set_payload(vec![999], serde_json::json!({"x": 1}))
            .await
            .unwrap();
        assert_eq!(store.count().await.unwrap(), 1);
    }

    // ── Live Qdrant: with highly-ranked docmeta + colmeta + chunk
    // points, a chunk-only search returns EXACTLY the chunk points and preserves
    // top-k cardinality; kind-constrained deletion removes only chunks while an
    // unconstrained scope deletion removes the manifests too. Gated on
    // KUMBUKUMBU_RAG_QDRANT_URL. ──
    #[tokio::test]
    #[ignore]
    async fn test_qdrant_kind_filter_and_scoped_deletion() {
        let url = match std::env::var("KUMBUKUMBU_RAG_QDRANT_URL") {
            Ok(u) if !u.trim().is_empty() => u,
            _ => return,
        };
        let coll = "kumbukumbu_kind_filter_test";
        let cfg = QdrantVectorStoreConfig::new(url, coll, 2).with_metric("cosine");
        let store = QdrantVectorStore::new(cfg).await.unwrap();
        store.clear().await.unwrap();

        // Two chunk points, plus a docmeta and a colmeta manifest — ALL with the
        // exact query vector so they are the top-ranked candidates.
        let base = |kind: &str| {
            serde_json::json!({
                "_tenant_id": "t", "_app_id": "a", "_kind": kind, "_published": true, "_text": "hit",
            })
        };
        store
            .upsert_batch(vec![
                Point {
                    id: 1,
                    vector: vec![1.0, 0.0],
                    payload: Some(base(KIND_CHUNK)),
                },
                Point {
                    id: 2,
                    vector: vec![1.0, 0.0],
                    payload: Some(base(KIND_CHUNK)),
                },
                Point {
                    id: 3,
                    vector: vec![1.0, 0.0],
                    payload: Some(base(KIND_DOCMETA)),
                },
                Point {
                    id: 4,
                    vector: vec![1.0, 0.0],
                    payload: Some(base(KIND_COLMETA)),
                },
            ])
            .await
            .unwrap();

        // Chunk-only search returns EXACTLY the two chunk points (manifests, though
        // highly ranked, are filtered server-side by the `_kind` predicate).
        let chunk_filter = ScopeFilter {
            tenant_id: Some("t".into()),
            app_id: Some("a".into()),
            kind: Some(KIND_CHUNK.into()),
            published: Some(true),
            ..Default::default()
        };
        let hits = store
            .search_scoped(&[1.0, 0.0], 10, None, &chunk_filter)
            .await
            .unwrap();
        assert_eq!(hits.len(), 2, "exactly the chunk points, no manifests");
        assert!(hits.iter().all(|h| h.id == 1 || h.id == 2));

        // Kind-constrained filtered deletion removes ONLY chunks; manifests remain.
        store.delete_by_filter(&chunk_filter).await.unwrap();
        assert_eq!(
            store.count().await.unwrap(),
            2,
            "only the 2 manifests survive a kind-constrained delete"
        );

        // Unconstrained scope deletion (kind = None) removes the manifests too.
        let scope_purge = ScopeFilter {
            tenant_id: Some("t".into()),
            app_id: Some("a".into()),
            ..Default::default()
        };
        store.delete_by_filter(&scope_purge).await.unwrap();
        assert_eq!(
            store.count().await.unwrap(),
            0,
            "unconstrained scope delete removes manifests"
        );
        store.clear().await.unwrap();
    }
}
