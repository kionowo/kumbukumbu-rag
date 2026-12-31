use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use pyo3_async_runtimes::tokio::future_into_py;

use kumbukumbu_rag_core as core;

use core::cache::{CacheMetricsSnapshot, MultiLevelCache};
use core::embeddings::{
    EmbeddingProvider as RustEmbeddingProvider, OnnxEmbeddingConfig, OnnxEmbeddingProvider,
    OpenAIEmbeddingConfig, OpenAIEmbeddingProvider,
};
use core::error::Error as CoreError;
use core::models::{ChunkWithMetadata, ChunkingConfig, ChunkingStrategy};
use core::retrieval::vectorstore::InMemoryVectorStore;
use core::retrieval::{ScoredResult, VectorStore as RustVectorStore};

pyo3::create_exception!(kumbukumbu_rag, KumbukumbuError, PyException);

type PyResult<T> = std::result::Result<T, PyErr>;

fn map_core_error(err: CoreError) -> PyErr {
    KumbukumbuError::new_err(err.to_string())
}

/// Embedding providers live in the shared `kumbukumbu-embeddings` crate and
/// carry its own error type, distinct from the rag core's.
fn map_embedding_error(err: kumbukumbu_rag_core::embeddings::EmbeddingError) -> PyErr {
    KumbukumbuError::new_err(err.to_string())
}

// -----------------------------------------------------------------------------
// Chunk and Chunker bindings
// -----------------------------------------------------------------------------

#[pyclass(name = "Chunk")]
#[derive(Debug, Clone)]
pub struct PyChunk {
    #[pyo3(get)]
    pub text: String,
    #[pyo3(get)]
    pub chunk_id: String,
    #[pyo3(get)]
    pub chunk_index: usize,
    #[pyo3(get)]
    pub total_chunks: usize,
    #[pyo3(get)]
    pub sentence_span: Option<(usize, usize)>,
    /// Metadata values are stringified JSON for simplicity.
    #[pyo3(get)]
    pub metadata: HashMap<String, String>,
}

impl From<ChunkWithMetadata> for PyChunk {
    fn from(c: ChunkWithMetadata) -> Self {
        let metadata = c
            .metadata
            .into_iter()
            .map(|(k, v)| (k, v.to_string()))
            .collect();
        Self {
            text: c.text,
            chunk_id: c.chunk_id,
            chunk_index: c.chunk_index,
            total_chunks: c.total_chunks,
            sentence_span: c.sentence_span,
            metadata,
        }
    }
}

#[pyclass(name = "Chunker")]
pub struct PyChunker {
    inner: Box<dyn core::chunking::Chunker>,
}

#[pymethods]
impl PyChunker {
    #[new]
    #[pyo3(signature = (strategy = "sentence", min_chunk_size = 200, max_chunk_size = 800, overlap = 50, similarity_threshold = 0.7))]
    fn new(
        strategy: &str,
        min_chunk_size: usize,
        max_chunk_size: usize,
        overlap: usize,
        similarity_threshold: f32,
    ) -> PyResult<Self> {
        let strategy_enum = match strategy {
            "fixed" => ChunkingStrategy::Fixed,
            "sentence" => ChunkingStrategy::Sentence,
            "paragraph" => ChunkingStrategy::Paragraph,
            "semantic" => ChunkingStrategy::Semantic,
            "hierarchical" => ChunkingStrategy::Hierarchical,
            other => {
                return Err(KumbukumbuError::new_err(format!(
                    "Unknown chunking strategy: {} (expected one of fixed, sentence, paragraph, semantic, hierarchical)",
                    other
                )));
            }
        };

        let config = ChunkingConfig {
            strategy: strategy_enum,
            min_chunk_size,
            max_chunk_size,
            overlap,
            similarity_threshold,
        };

        let inner = core::chunking::build_chunker(&config).map_err(map_core_error)?;
        Ok(Self { inner })
    }

    /// Chunk text into smaller pieces.
    pub fn chunk(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyChunk>> {
        // Other Python threads run meanwhile: a long document takes a while.
        let chunks = py
            .detach(|| self.inner.chunk_text(text))
            .map_err(map_core_error)?;
        Ok(chunks.into_iter().map(PyChunk::from).collect())
    }
}

// -----------------------------------------------------------------------------
// VectorStore bindings (in-memory backend)
// -----------------------------------------------------------------------------

#[pyclass(name = "SearchResult")]
#[derive(Debug, Clone)]
pub struct PySearchResult {
    #[pyo3(get)]
    pub id: u64,
    #[pyo3(get)]
    pub score: f32,
    /// Structured payload from the underlying store, returned as a Python object.
    /// For dict metadata this will be a Python dict; otherwise a primitive or None.
    pub payload_value: Option<serde_json::Value>,
}

#[pymethods]
impl PySearchResult {
    /// Return the stored payload as a native Python object (dict, list, str, …).
    #[getter]
    fn payload(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.payload_value {
            None => Ok(py.None()),
            Some(v) => json_value_to_py(py, v),
        }
    }
}

/// Convert a Python object into JSON, by Python's own `json.dumps`. NaN and
/// infinity, which JSON does not have, are refused.
fn py_to_json_value(py: Python<'_>, object: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let json: String = py
        .import("json")?
        .call_method1("dumps", (object,))
        .map_err(|e| {
            KumbukumbuError::new_err(format!(
                "metadata must be JSON-serializable (e.g. a dict of primitives): {e}"
            ))
        })?
        .extract()?;
    serde_json::from_str(&json)
        .map_err(|e| KumbukumbuError::new_err(format!("metadata is not valid JSON: {e}")))
}

/// The same, for the fields a search or a lookup asks for.
fn py_to_fields(
    py: Python<'_>,
    object: &Bound<'_, PyAny>,
) -> PyResult<serde_json::Map<String, serde_json::Value>> {
    match py_to_json_value(py, object)? {
        serde_json::Value::Object(fields) => Ok(fields),
        _ => Err(KumbukumbuError::new_err("filter must be a dict")),
    }
}

/// Convert a serde_json::Value into a native Python object.
fn json_value_to_py(py: Python<'_>, v: &serde_json::Value) -> PyResult<Py<PyAny>> {
    // Leverage PyO3's built-in serde support: pythonize the Value via json.loads.
    // This is simple, correct, and handles all JSON types including nested structures.
    let json_str = serde_json::to_string(v)
        .map_err(|e| KumbukumbuError::new_err(format!("Failed to serialize payload: {}", e)))?;
    let json_mod = py.import("json")?;
    let obj = json_mod.call_method1("loads", (json_str,))?;
    Ok(obj.unbind())
}

impl From<ScoredResult> for PySearchResult {
    fn from(r: ScoredResult) -> Self {
        Self {
            id: r.id,
            score: r.score,
            payload_value: r.payload,
        }
    }
}

/// The metadata key the Python package keeps a chunk's document under.
const DOCUMENT_ID: &str = "document_id";

#[pyclass(name = "VectorStore")]
pub struct PyVectorStore {
    inner: Arc<InMemoryVectorStore>,
    /// The ids written for each document, so that finding them does not read the
    /// whole store: every ingest does it. An id here may have been deleted since.
    documents: Arc<Mutex<HashMap<String, HashSet<u64>>>>,
}

impl PyVectorStore {
    fn ids_holding(&self, fields: &serde_json::Map<String, serde_json::Value>) -> Vec<u64> {
        let Some(document) = fields.get(DOCUMENT_ID).and_then(|d| d.as_str()) else {
            return self.inner.ids_where(fields);
        };
        let mut documents = self.documents.lock().expect("lock poisoned");
        let Some(written) = documents.get(document) else {
            return Vec::new();
        };
        // What is gone from the store, and only that, is forgotten here too.
        let only_document =
            serde_json::Map::from_iter([(DOCUMENT_ID.to_string(), fields[DOCUMENT_ID].clone())]);
        let left = self
            .inner
            .ids_among(written.iter().copied(), &only_document);
        let found = self.inner.ids_among(left.iter().copied(), fields);
        if left.is_empty() {
            documents.remove(document);
        } else {
            documents.insert(document.to_string(), left.into_iter().collect());
        }
        found
    }
}

#[pymethods]
impl PyVectorStore {
    /// Create a new in-memory vector store.
    ///
    /// Parameters
    /// ----------
    /// dimension: int
    ///     Embedding dimension for stored vectors.
    /// metric: str, optional
    ///     Distance metric ("cosine", "dot_product", "l2", or "l2_squared").
    #[new]
    #[pyo3(signature = (dimension, metric = "cosine"))]
    fn new(dimension: usize, metric: &str) -> PyResult<Self> {
        // Validate metric early so Python callers see a clear exception rather than
        // silently receiving empty search results for unsupported metrics.
        let supported = ["cosine", "dot_product", "l2", "l2_squared"];
        if !supported.contains(&metric) {
            return Err(KumbukumbuError::new_err(format!(
                "Unsupported distance metric: '{}' (expected one of: {})",
                metric,
                supported.join(", "),
            )));
        }

        Ok(Self {
            inner: Arc::new(InMemoryVectorStore::with_metric(dimension, metric)),
            documents: Arc::default(),
        })
    }

    /// Backend name (currently "in-memory").
    #[getter]
    fn backend(&self) -> &'static str {
        "in-memory"
    }

    /// Upsert a vector with optional JSON-serializable metadata.
    #[pyo3(signature = (id, vector, metadata = None))]
    fn upsert<'py>(
        &'py self,
        py: Python<'py>,
        id: u64,
        vector: Vec<f32>,
        metadata: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.inner.clone();
        let metadata = metadata.map(|m| py_to_json_value(py, &m)).transpose()?;
        let document = metadata
            .as_ref()
            .and_then(|m| m.get(DOCUMENT_ID))
            .and_then(|d| d.as_str())
            .map(str::to_string);
        let documents = self.documents.clone();
        future_into_py(py, async move {
            store
                .upsert(id, vector, metadata)
                .await
                .map_err(map_core_error)?;
            // After the write: an id not in the store yet would be forgotten.
            if let Some(document) = document {
                let mut documents = documents.lock().expect("lock poisoned");
                documents.entry(document).or_default().insert(id);
            }
            Ok(())
        })
    }

    /// Delete a vector by id.
    fn delete<'py>(&'py self, py: Python<'py>, id: u64) -> PyResult<Bound<'py, PyAny>> {
        let store = self.inner.clone();
        future_into_py(
            py,
            async move { store.delete(id).await.map_err(map_core_error) },
        )
    }

    /// The ids of the vectors whose metadata holds `value` under `key`.
    fn find_ids_by_metadata(
        &self,
        py: Python<'_>,
        key: String,
        value: Bound<'_, PyAny>,
    ) -> PyResult<Vec<u64>> {
        let fields = serde_json::Map::from_iter([(key, py_to_json_value(py, &value)?)]);
        Ok(py.detach(|| self.ids_holding(&fields)))
    }

    /// Those of `ids` that are stored.
    fn existing_ids(&self, ids: Vec<u64>) -> Vec<u64> {
        ids.into_iter()
            .filter(|id| self.inner.contains(*id))
            .collect()
    }

    /// The ids of the vectors whose metadata holds every key and value of `filter`.
    fn find_ids(&self, py: Python<'_>, filter: Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
        let fields = py_to_fields(py, &filter)?;
        Ok(py.detach(|| self.ids_holding(&fields)))
    }

    /// Search for similar vectors, among those whose metadata holds every key and
    /// value of `filter` when it is given.
    #[pyo3(signature = (query, k, filter = None))]
    fn search<'py>(
        &'py self,
        py: Python<'py>,
        query: Vec<f32>,
        k: usize,
        filter: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.inner.clone();
        let fields = filter
            .map(|f| py_to_fields(py, &f))
            .transpose()?
            .unwrap_or_default();
        future_into_py(py, async move {
            let results = store
                .search_where(&query, k, &fields)
                .map_err(map_core_error)?;
            Ok(results
                .into_iter()
                .map(PySearchResult::from)
                .collect::<Vec<_>>())
        })
    }

    /// Count stored vectors.
    fn count<'py>(&'py self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let store = self.inner.clone();
        future_into_py(
            py,
            async move { store.count().await.map_err(map_core_error) },
        )
    }

    /// Clear all vectors from the store.
    fn clear<'py>(&'py self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let store = self.inner.clone();
        future_into_py(
            py,
            async move { store.clear().await.map_err(map_core_error) },
        )
    }
}

// -----------------------------------------------------------------------------
// EmbeddingProvider bindings (OpenAI and local ONNX backends)
// -----------------------------------------------------------------------------

// Clippy would have the ONNX variant boxed: it holds a loaded model, 1168
// bytes against 120 for the other. It costs nothing here. This value is
// wrapped in an `Arc` the moment it is built — once, at construction — so it
// already lives on the heap, it is never moved, and there is never an array of
// them. Boxing would add a second indirection inside the first for no gain.
#[allow(clippy::large_enum_variant)]
enum EmbeddingBackend {
    OpenAI(OpenAIEmbeddingProvider),
    /// A model loaded from disk, no network. The engine has had this provider
    /// all along and Python could not reach it: the constructor below built an
    /// OpenAI client whatever it was given, so a caller asking for a local model
    /// got an HTTP request against an empty base URL.
    Onnx(OnnxEmbeddingProvider),
}

#[pyclass(name = "EmbeddingProvider")]
pub struct PyEmbeddingProvider {
    inner: Arc<EmbeddingBackend>,
}

#[pymethods]
impl PyEmbeddingProvider {
    /// Create an OpenAI embeddings provider.
    ///
    /// Parameters
    /// ----------
    /// base_url: str
    ///     Base URL for the OpenAI-compatible API.
    /// model: str
    ///     Embedding model name.
    /// api_key: str
    ///     API key for authentication.
    /// dims: int
    ///     Expected embedding dimensionality.
    #[new]
    fn new(base_url: String, model: String, api_key: String, dims: usize) -> Self {
        let config = OpenAIEmbeddingConfig::new(base_url, model, api_key, dims);
        let provider = OpenAIEmbeddingProvider::new(config);
        Self {
            inner: Arc::new(EmbeddingBackend::OpenAI(provider)),
        }
    }

    /// Create a provider that runs a model from disk, with no network.
    ///
    /// Parameters
    /// ----------
    /// model_dir: str
    ///     Directory holding `model.onnx` and `tokenizer.json`.
    /// dims: int
    ///     Output dimension of that model. It is validated against the model's
    ///     actual output, so a wrong value fails here rather than producing
    ///     vectors of a width the store will reject later.
    /// max_seq_length: int
    ///     Tokens per text before truncation. 256 suits all-MiniLM-L6-v2.
    #[staticmethod]
    #[pyo3(signature = (model_dir, dims = 384, max_seq_length = 256))]
    fn local(model_dir: String, dims: usize, max_seq_length: usize) -> PyResult<Self> {
        let config = OnnxEmbeddingConfig {
            model_dir: std::path::PathBuf::from(model_dir),
            embedding_dim: dims,
            max_seq_length,
            ..Default::default()
        };
        let provider = OnnxEmbeddingProvider::new(config)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(EmbeddingBackend::Onnx(provider)),
        })
    }

    /// Embedding dimensionality.
    #[getter]
    fn dims(&self) -> usize {
        match &*self.inner {
            EmbeddingBackend::OpenAI(p) => p.dims(),
            EmbeddingBackend::Onnx(p) => p.dims(),
        }
    }

    /// Human-readable provider name.
    #[getter]
    fn name(&self) -> String {
        match &*self.inner {
            EmbeddingBackend::OpenAI(p) => p.name().to_string(),
            EmbeddingBackend::Onnx(p) => p.name().to_string(),
        }
    }

    /// Generate embeddings for a batch of texts.
    fn embed<'py>(&'py self, py: Python<'py>, texts: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        future_into_py(py, async move {
            let embeddings = match &*inner {
                EmbeddingBackend::OpenAI(p) => {
                    p.embed(&texts).await.map_err(map_embedding_error)?
                }
                EmbeddingBackend::Onnx(p) => p.embed(&texts).await.map_err(map_embedding_error)?,
            };
            Ok(embeddings)
        })
    }
}

// -----------------------------------------------------------------------------
// Cache bindings (MultiLevelCache<String>)
// -----------------------------------------------------------------------------

#[pyclass(name = "Cache")]
pub struct PyCache {
    inner: Arc<MultiLevelCache<String>>,
}

#[pyclass(name = "CacheMetrics")]
#[derive(Debug, Clone)]
pub struct PyCacheMetrics {
    #[pyo3(get)]
    pub l1_hits: u64,
    #[pyo3(get)]
    pub l2_hits: u64,
    #[pyo3(get)]
    pub misses: u64,
    #[pyo3(get)]
    pub total_gets: u64,
    #[pyo3(get)]
    pub hit_rate: f64,
    #[pyo3(get)]
    pub avg_get_latency_ns: f64,
    #[pyo3(get)]
    pub total_get_latency_ns: u64,
    #[pyo3(get)]
    pub total_set_latency_ns: u64,
    #[pyo3(get)]
    pub l1_size: u64,
}

impl From<CacheMetricsSnapshot> for PyCacheMetrics {
    fn from(s: CacheMetricsSnapshot) -> Self {
        Self {
            l1_hits: s.l1_hits,
            l2_hits: s.l2_hits,
            misses: s.misses,
            total_gets: s.total_gets,
            hit_rate: s.hit_rate,
            avg_get_latency_ns: s.avg_get_latency_ns,
            total_get_latency_ns: s.total_get_latency_ns,
            total_set_latency_ns: s.total_set_latency_ns,
            l1_size: s.l1_size,
        }
    }
}

#[pymethods]
impl PyCache {
    /// Create a new multi-level cache for string values.
    ///
    /// Parameters
    /// ----------
    /// l1_capacity: int
    ///     Maximum number of entries to store in L1.
    /// redis_url: str
    ///     Redis connection URL.
    /// redis_prefix: str
    ///     Namespace prefix for keys stored in Redis.
    /// default_ttl_seconds: int, optional
    ///     Default TTL in seconds to apply to both L1 and L2.
    #[new]
    #[pyo3(signature = (l1_capacity, redis_url, redis_prefix, default_ttl_seconds = None))]
    fn new(
        l1_capacity: usize,
        redis_url: String,
        redis_prefix: String,
        default_ttl_seconds: Option<u64>,
    ) -> PyResult<Self> {
        let ttl = default_ttl_seconds.map(Duration::from_secs);
        let inner = MultiLevelCache::new(l1_capacity, &redis_url, &redis_prefix, ttl)
            .map_err(map_core_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Get a value by key.
    fn get<'py>(&'py self, py: Python<'py>, key: String) -> PyResult<Bound<'py, PyAny>> {
        let cache = self.inner.clone();
        future_into_py(py, async move {
            let value = cache.get(&key).await.map_err(map_core_error)?;
            Ok(value)
        })
    }

    /// Set a value with optional TTL in seconds.
    #[pyo3(signature = (key, value, ttl_seconds = None))]
    fn set<'py>(
        &'py self,
        py: Python<'py>,
        key: String,
        value: String,
        ttl_seconds: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cache = self.inner.clone();
        future_into_py(py, async move {
            let ttl = ttl_seconds.map(Duration::from_secs);
            cache.set(&key, value, ttl).await.map_err(map_core_error)?;
            Ok(())
        })
    }

    /// Invalidate a key.
    fn invalidate<'py>(&'py self, py: Python<'py>, key: String) -> PyResult<Bound<'py, PyAny>> {
        let cache = self.inner.clone();
        future_into_py(py, async move {
            cache.invalidate(&key).await.map_err(map_core_error)?;
            Ok(())
        })
    }

    /// Clear all entries.
    fn clear<'py>(&'py self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cache = self.inner.clone();
        future_into_py(py, async move {
            cache.clear().await.map_err(map_core_error)?;
            Ok(())
        })
    }

    /// Snapshot cache metrics.
    fn metrics(&self) -> PyCacheMetrics {
        let snapshot = self.inner.metrics().snapshot();
        PyCacheMetrics::from(snapshot)
    }
}

/// RAG module bindings for Python
#[pymodule]
fn kumbukumbu_rag(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    m.add_class::<PyChunk>()?;
    m.add_class::<PyChunker>()?;
    m.add_class::<PySearchResult>()?;
    m.add_class::<PyVectorStore>()?;
    m.add_class::<PyEmbeddingProvider>()?;
    m.add_class::<PyCache>()?;
    m.add_class::<PyCacheMetrics>()?;

    m.add("KumbukumbuError", py.get_type::<KumbukumbuError>())?;

    Ok(())
}
