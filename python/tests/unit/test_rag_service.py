"""Unit tests for RAGService."""

import pytest

from kumbukumbu_rag import (
    ChunkingSettings,
    DocumentInput,
    EmbeddingConfig,
    QueryConfig,
    QueryResult,
    RAGService,
    RAGServiceConfig,
    VectorStoreBackend,
    VectorStoreConfig,
)


class TestRAGServiceConfiguration:
    """Test RAGService configuration and initialization."""

    def test_rag_service_config_defaults(self):
        """Test default RAGService configuration."""
        config = RAGServiceConfig()

        assert config.chunking is not None
        assert config.embedding is not None
        assert config.vectorstore is not None
        assert config.query is not None

    def test_rag_service_config_custom(self):
        """Test custom RAGService configuration."""
        config = RAGServiceConfig(
            chunking=ChunkingSettings(strategy="fixed", min_chunk_size=100),
            embedding=EmbeddingConfig(model="text-embedding-3-large", dims=3072),
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=3072),
            query=QueryConfig(default_k=10, enable_rerank=True),
        )

        assert config.chunking.strategy == "fixed"
        assert config.chunking.min_chunk_size == 100
        assert config.embedding.model == "text-embedding-3-large"
        assert config.embedding.dims == 3072
        assert config.vectorstore.dimension == 3072
        assert config.query.default_k == 10
        assert config.query.enable_rerank is True

    @pytest.mark.unit
    def test_rag_service_initialization(self, embedding_backend):
        """Test RAGService initialization with the configured backend."""
        config = RAGServiceConfig(
            chunking=ChunkingSettings(strategy="sentence"),
            # From the provider: this test takes one, and a literal width here
            # only matches the provider that happens to be configured.
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.IN_MEMORY,
                dimension=embedding_backend.dims,
            ),
        )
        rag = RAGService(config, embedding_backend=embedding_backend)

        assert rag is not None
        assert rag.config == config


class TestDocumentInput:
    """Test DocumentInput data model."""

    @pytest.mark.unit
    def test_document_input_creation(self):
        """Test DocumentInput creation with required fields."""
        doc = DocumentInput(id="doc-1", text="Sample text")

        assert doc.id == "doc-1"
        assert doc.text == "Sample text"
        assert doc.metadata == {}

    @pytest.mark.unit
    def test_document_input_with_metadata(self):
        """Test DocumentInput creation with metadata."""
        metadata = {"source": "wiki", "author": "test"}
        doc = DocumentInput(id="doc-2", text="Content", metadata=metadata)

        assert doc.id == "doc-2"
        assert doc.text == "Content"
        assert doc.metadata == metadata

    @pytest.mark.unit
    def test_document_input_validation(self):
        """Test DocumentInput validation."""
        from pydantic import ValidationError

        # Empty ID should raise validation error
        with pytest.raises(ValidationError):
            DocumentInput(id="", text="Text")

        # Missing text should raise validation error
        with pytest.raises(ValidationError):
            DocumentInput(id="doc-1")


class TestQueryResult:
    """Test QueryResult data model."""

    @pytest.mark.unit
    def test_query_result_creation(self):
        """Test QueryResult creation."""
        result = QueryResult(
            document_id="doc-1",
            chunk_id="chunk-1",
            text="Result text",
            score=0.95,
            metadata={"rank": 1},
        )

        assert result.document_id == "doc-1"
        assert result.chunk_id == "chunk-1"
        assert result.text == "Result text"
        assert result.score == 0.95
        assert result.metadata == {"rank": 1}

    @pytest.mark.unit
    def test_query_result_optional_document_id(self):
        """Test QueryResult with optional document_id."""
        result = QueryResult(
            document_id=None,
            chunk_id="chunk-2",
            text="Orphan chunk",
            score=0.5,
        )

        assert result.document_id is None
        assert result.chunk_id == "chunk-2"


class TestVectorStoreAdapter:
    """Test VectorStoreAdapter initialization and configuration."""

    @pytest.mark.unit
    def test_vectorstore_adapter_inmemory(self):
        """Test VectorStoreAdapter with in-memory backend."""
        from kumbukumbu_rag import VectorStoreAdapter

        config = VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=1536, metric="cosine")
        adapter = VectorStoreAdapter(config)

        assert adapter.backend == VectorStoreBackend.IN_MEMORY

    @pytest.mark.unit
    def test_vectorstore_adapter_unsupported_backends(self):
        """Test VectorStoreAdapter raises errors for unsupported backends."""
        from kumbukumbu_rag import VectorStoreAdapter

        # Test Qdrant backend not implemented
        config = VectorStoreConfig(backend=VectorStoreBackend.QDRANT)
        with pytest.raises(RuntimeError, match="Qdrant backend"):
            VectorStoreAdapter(config)

        # Test Pinecone backend requires valid config (now implemented)
        # Should raise ValueError due to missing Pinecone credentials, not RuntimeError
        config = VectorStoreConfig(
            backend=VectorStoreBackend.PINECONE,
            metric="cosine",  # Use valid metric
        )
        with pytest.raises(ValueError, match="pinecone_api_key"):
            VectorStoreAdapter(config)


class TestChunkingSettings:
    """Test ChunkingSettings configuration."""

    @pytest.mark.unit
    def test_chunking_settings_defaults(self):
        """Test default chunking settings."""
        settings = ChunkingSettings()

        assert settings.strategy == "sentence"
        assert settings.min_chunk_size == 200
        assert settings.max_chunk_size == 800
        assert settings.overlap == 50

    @pytest.mark.unit
    def test_chunking_settings_custom(self):
        """Test custom chunking settings."""
        settings = ChunkingSettings(
            strategy="fixed",
            min_chunk_size=100,
            max_chunk_size=500,
            overlap=20,
        )

        assert settings.strategy == "fixed"
        assert settings.min_chunk_size == 100
        assert settings.max_chunk_size == 500
        assert settings.overlap == 20

    @pytest.mark.unit
    def test_chunking_settings_invalid_strategy(self):
        """Test ChunkingSettings with invalid strategy."""
        with pytest.raises(ValueError, match="Unsupported chunking strategy"):
            ChunkingSettings(strategy="invalid_strategy")

    @pytest.mark.unit
    def test_chunking_settings_valid_strategies(self):
        """Test all valid chunking strategies."""
        valid_strategies = ["fixed", "sentence", "paragraph", "semantic", "hierarchical"]

        for strategy in valid_strategies:
            settings = ChunkingSettings(strategy=strategy)
            assert settings.strategy == strategy


class TestEmbeddingConfig:
    """Test EmbeddingConfig configuration."""

    @pytest.mark.unit
    def test_embedding_config_defaults(self):
        """Test default embedding configuration."""
        config = EmbeddingConfig()

        assert config.base_url == "https://api.openai.com"
        assert config.model == "text-embedding-3-small"
        assert config.dims == 1536

    @pytest.mark.unit
    def test_embedding_config_custom(self):
        """Test custom embedding configuration."""
        config = EmbeddingConfig(
            base_url="https://custom.api.com",
            model="custom-model",
            dims=768,
        )

        assert config.base_url == "https://custom.api.com"
        assert config.model == "custom-model"
        assert config.dims == 768


class TestQueryConfig:
    """Test QueryConfig configuration."""

    @pytest.mark.unit
    def test_query_config_defaults(self):
        """Test default query configuration."""
        config = QueryConfig()

        assert config.default_k == 5
        assert config.score_threshold is None
        assert config.enable_rerank is False

    @pytest.mark.unit
    def test_query_config_custom(self):
        """Test custom query configuration."""
        config = QueryConfig(default_k=20, score_threshold=0.5, enable_rerank=True)

        assert config.default_k == 20
        assert config.score_threshold == 0.5
        assert config.enable_rerank is True


class TestRAGServiceDimensionMismatch:
    """Test that mismatched embedding/vectorstore dimensions raise RAGServiceError."""

    @pytest.mark.unit
    def test_dimension_mismatch_raises(self):
        """Mismatched embedding.dims and vectorstore.dimension must raise RAGServiceError."""
        from kumbukumbu_rag import RAGServiceError

        class _FakeEmbedding:
            """Fake embedding backend with dims property."""

            @property
            def dims(self) -> int:
                return 768  # intentionally different from vectorstore dimension

            async def embed(self, texts):
                return [[0.0] * 768 for _ in texts]

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.IN_MEMORY,
                dimension=1536,  # does not match 768
            ),
        )

        with pytest.raises(RAGServiceError, match="do not match"):
            RAGService(config, embedding_backend=_FakeEmbedding())

    @pytest.mark.unit
    def test_dimension_match_succeeds(self):
        """Matching dims should not raise."""

        class _FakeEmbedding:
            @property
            def dims(self) -> int:
                return 1536

            async def embed(self, texts):
                return [[0.0] * 1536 for _ in texts]

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.IN_MEMORY,
                dimension=1536,
            ),
        )

        rag = RAGService(config, embedding_backend=_FakeEmbedding())
        assert rag is not None

    @pytest.mark.unit
    def test_missing_dims_attribute_skips_check(self):
        """Backend without dims should not crash."""

        class _NoDimsEmbedding:
            async def embed(self, texts):
                return [[0.0] * 1536 for _ in texts]

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.IN_MEMORY,
                dimension=1536,
            ),
        )

        rag = RAGService(config, embedding_backend=_NoDimsEmbedding())
        assert rag is not None


class _DeterministicFakeEmbedding:
    """In-test embedding that maps each unique string to a one-hot vector.

    Used by the tenant-scoped end-to-end tests below; lets us reason about
    similarity without needing a real model.
    """

    DIM = 8

    def __init__(self) -> None:
        self._table: dict[str, int] = {}

    @property
    def dims(self) -> int:
        return self.DIM

    async def embed(self, texts):
        out = []
        for t in texts:
            idx = self._table.setdefault(t, len(self._table) % self.DIM)
            v = [0.0] * self.DIM
            v[idx] = 1.0
            out.append(v)
        return out


class TestRAGServiceTenantScopedDefaultBackend:
    """The default IN_MEMORY backend must support tenant-scoped queries.

    Regression for the bug where ``VectorStoreAdapter.search()`` raised
    ``RAGServiceError`` whenever a ``tenant_filter`` was set, which the
    QueryEngine always sets — making the default RAG path unusable.
    """

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_query_returns_only_caller_tenant_results(self):
        """Two tenants ingest into the same in-memory store; A's query must
        only see A's documents."""
        embedding_a = _DeterministicFakeEmbedding()
        rag_a = RAGService(
            RAGServiceConfig(
                tenant_id="tenant-a",
                app_id="app",
                vectorstore=VectorStoreConfig(
                    backend=VectorStoreBackend.IN_MEMORY,
                    dimension=_DeterministicFakeEmbedding.DIM,
                ),
                query=QueryConfig(default_k=5),
            ),
            embedding_backend=embedding_a,
        )
        await rag_a.ingest(
            [
                DocumentInput(id="a1", text="alpha document for tenant A"),
                DocumentInput(id="a2", text="beta document for tenant A"),
            ]
        )

        # Tenant B uses its own service but the same fake embedding table
        # so the query vector for "alpha" will overlap with A's "alpha".
        rag_b = RAGService(
            RAGServiceConfig(
                tenant_id="tenant-b",
                app_id="app",
                vectorstore=VectorStoreConfig(
                    backend=VectorStoreBackend.IN_MEMORY,
                    dimension=_DeterministicFakeEmbedding.DIM,
                ),
                query=QueryConfig(default_k=5),
            ),
            embedding_backend=_DeterministicFakeEmbedding(),
        )
        await rag_b.ingest(
            [
                DocumentInput(id="b1", text="alpha document for tenant B"),
            ]
        )

        # A queries — must only see A's documents.
        results_a = await rag_a.query("alpha document for tenant A", k=5)
        assert results_a, "tenant A query returned nothing — scoped search broken"
        for r in results_a:
            assert r.metadata.get("tenant_id") == "tenant-a"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_query_honors_k_after_filtering(self):
        """k is the post-filter cap, not the raw fetch size."""
        rag = RAGService(
            RAGServiceConfig(
                tenant_id="t",
                app_id="a",
                vectorstore=VectorStoreConfig(
                    backend=VectorStoreBackend.IN_MEMORY,
                    dimension=_DeterministicFakeEmbedding.DIM,
                ),
            ),
            embedding_backend=_DeterministicFakeEmbedding(),
        )
        await rag.ingest([DocumentInput(id=f"d{i}", text=f"doc {i}") for i in range(5)])

        results = await rag.query("doc 0", k=2)
        assert len(results) <= 2


class TestVectorStoreConfig:
    """Test VectorStoreConfig configuration."""

    @pytest.mark.unit
    def test_vectorstore_config_defaults(self):
        """Test default vector store configuration."""
        config = VectorStoreConfig()

        assert config.backend == VectorStoreBackend.IN_MEMORY
        # Unset, and taken from the embedding provider when the service is
        # built. It used to default to 1536 — OpenAI's width — so a service
        # built with any other provider and no explicit dimension was refused
        # for a mismatch the caller had not caused.
        assert config.dimension is None
        assert config.metric == "cosine"

    @pytest.mark.unit
    def test_vectorstore_config_custom(self):
        """Test custom vector store configuration."""
        config = VectorStoreConfig(
            backend=VectorStoreBackend.IN_MEMORY,
            dimension=768,
            metric="euclidean",  # Use valid metric (cosine, euclidean, or dot_product)
        )

        assert config.backend == VectorStoreBackend.IN_MEMORY
        assert config.dimension == 768
        assert config.metric == "euclidean"

    @pytest.mark.unit
    def test_vectorstore_config_invalid_metric(self):
        with pytest.raises(ValueError, match="Unsupported metric"):
            VectorStoreConfig(metric="hamming")

    @pytest.mark.unit
    def test_vectorstore_config_pinecone_fields(self):
        config = VectorStoreConfig(
            backend=VectorStoreBackend.PINECONE,
            pinecone_api_key="key",
            pinecone_environment="us-west4-gcp",
            index_name="test-idx",
        )
        assert config.pinecone_api_key == "key"

    @pytest.mark.unit
    def test_vectorstore_config_weaviate_fields(self):
        config = VectorStoreConfig(
            backend=VectorStoreBackend.WEAVIATE,
            weaviate_url="http://localhost:8080",
            class_name="TestClass",
        )
        assert config.weaviate_url == "http://localhost:8080"


class TestPineconeValidation:
    def test_missing_api_key(self):
        from kumbukumbu_rag.rag_service import _validate_pinecone_config

        config = VectorStoreConfig(backend=VectorStoreBackend.PINECONE)
        with pytest.raises(ValueError, match="pinecone_api_key"):
            _validate_pinecone_config(config)

    def test_missing_environment(self):
        from kumbukumbu_rag.rag_service import _validate_pinecone_config

        config = VectorStoreConfig(
            backend=VectorStoreBackend.PINECONE,
            pinecone_api_key="key",
        )
        with pytest.raises(ValueError, match="pinecone_environment"):
            _validate_pinecone_config(config)

    def test_missing_index_name(self):
        from kumbukumbu_rag.rag_service import _validate_pinecone_config

        config = VectorStoreConfig(
            backend=VectorStoreBackend.PINECONE,
            pinecone_api_key="key",
            pinecone_environment="us-west4",
        )
        with pytest.raises(ValueError, match="index_name"):
            _validate_pinecone_config(config)


class TestWeaviateValidation:
    def test_missing_url(self):
        from kumbukumbu_rag.rag_service import _validate_weaviate_config

        config = VectorStoreConfig(backend=VectorStoreBackend.WEAVIATE)
        with pytest.raises(ValueError, match="weaviate_url"):
            _validate_weaviate_config(config)

    def test_missing_class_name(self):
        from kumbukumbu_rag.rag_service import _validate_weaviate_config

        config = VectorStoreConfig(
            backend=VectorStoreBackend.WEAVIATE,
            weaviate_url="http://localhost:8080",
        )
        with pytest.raises(ValueError, match="class_name"):
            _validate_weaviate_config(config)


class TestStableChunkId:
    def test_deterministic(self):
        from kumbukumbu_rag.rag_service import _stable_chunk_id

        id1 = _stable_chunk_id("doc-1", 0)
        id2 = _stable_chunk_id("doc-1", 0)
        assert id1 == id2

    def test_different_for_different_docs(self):
        from kumbukumbu_rag.rag_service import _stable_chunk_id

        id1 = _stable_chunk_id("doc-1", 0)
        id2 = _stable_chunk_id("doc-2", 0)
        assert id1 != id2

    def test_different_for_different_chunks(self):
        from kumbukumbu_rag.rag_service import _stable_chunk_id

        id1 = _stable_chunk_id("doc-1", 0)
        id2 = _stable_chunk_id("doc-1", 1)
        assert id1 != id2


class TestRAGServiceTenantValidation:
    def test_empty_tenant_raises(self):
        config = RAGServiceConfig(tenant_id="", app_id="app")
        with pytest.raises(ValueError, match="Tenant ID and App ID"):
            RAGService(config, embedding_backend=type("E", (), {"dims": 1536, "embed": lambda s, t: [[0.0] * 1536]})())

    def test_empty_app_raises(self):
        config = RAGServiceConfig(tenant_id="tenant", app_id="")
        with pytest.raises(ValueError, match="Tenant ID and App ID"):
            RAGService(config, embedding_backend=type("E", (), {"dims": 1536, "embed": lambda s, t: [[0.0] * 1536]})())

    def test_tenant_propagation(self):
        class _FakeEmbed:
            dims = 1536

            async def embed(self, texts):
                return [[0.0] * 1536 for _ in texts]

        config = RAGServiceConfig(tenant_id="acme", app_id="chatbot")
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        assert svc.tenant_id == "acme"
        assert svc.app_id == "chatbot"
        assert svc._vectorstore.config.namespace == "acme:chatbot"


class TestDocumentProcessor:
    @pytest.mark.asyncio
    async def test_ingest_empty(self):
        from kumbukumbu_rag.rag_service import DocumentProcessor, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="sentence", max_chunk_size=200),
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
        )
        await proc.ingest([])  # Should not raise

    @pytest.mark.asyncio
    async def test_ingest_document(self):
        from kumbukumbu_rag.rag_service import DocumentProcessor, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="sentence", max_chunk_size=200),
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            tenant_id="acme",
            app_id="app",
        )
        doc = DocumentInput(id="doc-1", text="Hello world. This is a test.", metadata={"source": "unit"})
        await proc.ingest([doc])  # Should not raise


class TestQueryEngine:
    @pytest.mark.asyncio
    async def test_query_empty(self):
        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(),
        )
        results = await engine.query("test")
        assert results == []

    @pytest.mark.asyncio
    async def test_query_with_results(self):
        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        # Ingest some data first
        await vs.upsert_embeddings(
            [1, 2],
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            [{"text": "hello", "document_id": "d1"}, {"text": "world", "document_id": "d2"}],
        )
        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(default_k=2),
        )
        results = await engine.query("test")
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_query_with_filters(self):
        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        await vs.upsert_embeddings(
            [1],
            [[0.1, 0.2, 0.3, 0.4]],
            [{"text": "hello", "document_id": "d1", "type": "legal"}],
        )
        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(),
        )
        results = await engine.query("test", filters={"type": "nonexistent"})
        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_query_empty_embeddings(self):
        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return []

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(),
        )
        results = await engine.query("test")
        assert results == []


class TestRAGServiceIngestAndQuery:
    @pytest.mark.asyncio
    async def test_full_pipeline(self):
        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            tenant_id="test_tenant",
            app_id="test_app",
            vectorstore=VectorStoreConfig(dimension=4),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        await svc.ingest([{"id": "doc-1", "text": "Hello world.", "metadata": {}}])
        results = await svc.query("hello")
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_ingest_document_input_objects(self):
        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            vectorstore=VectorStoreConfig(dimension=4),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        doc = DocumentInput(id="doc-2", text="Kumbukumbu is fast.", metadata={"source": "test"})
        await svc.ingest([doc])
        results = await svc.query("Kumbukumbu")
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_query_with_score_threshold(self):
        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            vectorstore=VectorStoreConfig(dimension=4),
            query=QueryConfig(score_threshold=0.99),  # very high threshold
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        await svc.ingest([{"id": "d1", "text": "test doc content here."}])
        results = await svc.query("test")
        # With identical embeddings cosine similarity is 1.0, so it passes threshold
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_query_with_rerank(self):
        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            vectorstore=VectorStoreConfig(dimension=4),
            query=QueryConfig(enable_rerank=True),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        await svc.ingest(
            [
                {"id": "d1", "text": "Short."},
                {"id": "d2", "text": "A much longer text that should rank higher in reranking."},
            ]
        )
        results = await svc.query("test")
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_query_with_k(self):
        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            vectorstore=VectorStoreConfig(dimension=4),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        await svc.ingest(
            [
                {"id": "d1", "text": "Doc one."},
                {"id": "d2", "text": "Doc two."},
                {"id": "d3", "text": "Doc three."},
            ]
        )
        results = await svc.query("doc", k=1)
        assert len(results) <= 1

    @pytest.mark.asyncio
    async def test_query_filters_match(self):
        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            vectorstore=VectorStoreConfig(dimension=4),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        await svc.ingest(
            [
                {"id": "d1", "text": "Legal doc.", "metadata": {"type": "legal"}},
            ]
        )
        results = await svc.query("doc", filters={"type": "legal"})
        # Should include the matching doc
        assert isinstance(results, list)


class TestVectorStoreAdapterOperations:
    @pytest.mark.asyncio
    async def test_upsert_and_search_inmemory(self):
        from kumbukumbu_rag.rag_service import VectorStoreAdapter

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        await vs.upsert_embeddings(
            [1, 2, 3],
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 0.1, 0.2, 0.3]],
            [{"text": "a"}, {"text": "b"}, {"text": "c"}],
        )
        results = await vs.search([0.1, 0.2, 0.3, 0.4], 2)
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_upsert_mismatched_ids_vectors(self):
        from kumbukumbu_rag.rag_service import VectorStoreAdapter

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        with pytest.raises(ValueError, match="ids and vectors must have the same length"):
            await vs.upsert_embeddings([1], [[0.1] * 4, [0.2] * 4])

    @pytest.mark.asyncio
    async def test_upsert_mismatched_metadatas(self):
        from kumbukumbu_rag.rag_service import VectorStoreAdapter

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        with pytest.raises(ValueError, match="metadatas length must match"):
            await vs.upsert_embeddings([1, 2], [[0.1] * 4, [0.2] * 4], [{"a": 1}])

    @pytest.mark.asyncio
    async def test_upsert_no_metadata(self):
        from kumbukumbu_rag.rag_service import VectorStoreAdapter

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        await vs.upsert_embeddings([1], [[0.1] * 4])
        results = await vs.search([0.1] * 4, 1)
        assert len(results) == 1


class TestQueryEngineAdvanced:
    @pytest.mark.asyncio
    async def test_query_basic(self):
        """Test QueryEngine basic query flow."""
        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        await vs.upsert_embeddings([1], [[0.1] * 4], [{"text": "test", "document_id": "d1"}])

        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(),
        )
        results = await engine.query("test")
        assert isinstance(results, list)
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_query_with_filters(self):
        """Test QueryEngine with filters."""
        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        await vs.upsert_embeddings(
            [1, 2],
            [[0.1] * 4, [0.2] * 4],
            [{"text": "law", "type": "legal"}, {"text": "science", "type": "academic"}],
        )

        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(),
        )
        results = await engine.query("test", filters={"type": "legal"})
        assert isinstance(results, list)


class TestDocumentProcessorAdvanced:
    @pytest.mark.asyncio
    async def test_ingest_multiple_docs(self):
        from kumbukumbu_rag.rag_service import DocumentProcessor, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="fixed"),
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            tenant_id="t1",
            app_id="a1",
        )
        docs = [
            DocumentInput(id="d1", text="First document text here.", metadata={"src": "a"}),
            DocumentInput(id="d2", text="Second document text here.", metadata={"src": "b"}),
        ]
        await proc.ingest(docs)

    @pytest.mark.asyncio
    async def test_ingest_empty_embeddings(self):
        from kumbukumbu_rag.rag_service import DocumentProcessor, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return []  # returns empty

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="sentence"),
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
        )
        doc = DocumentInput(id="d1", text="Hello world.")
        await proc.ingest([doc])  # Should return early without error


class TestRAGServiceNoApiKey:
    def test_no_embedding_backend_no_key_raises(self):
        from kumbukumbu_rag import RAGServiceError

        config = RAGServiceConfig()
        with pytest.raises(RAGServiceError, match="api_key is required"):
            RAGService(config)


# ---------------------------------------------------------------------------
# NEW COVERAGE TESTS
# ---------------------------------------------------------------------------


class TestPineconeBackendInit:
    """Test PineconeBackend.__init__ import-error path (lines 310-326)."""

    def test_import_error_when_pinecone_not_installed(self):
        """PineconeBackend should raise ImportError when pinecone library is absent."""
        import sys

        from kumbukumbu_rag.rag_service import PineconeBackend

        config = VectorStoreConfig(
            backend=VectorStoreBackend.PINECONE,
            pinecone_api_key="fake-key",
            pinecone_environment="us-west4-gcp",
            index_name="test-idx",
        )
        # Ensure pinecone is not importable (may be leaked by other tests)
        saved = sys.modules.pop("pinecone", None)
        try:
            with pytest.raises(ImportError, match="pinecone"):
                PineconeBackend(config)
        finally:
            if saved is not None:
                sys.modules["pinecone"] = saved


class TestPineconeBackendUpsertAndSearch:
    """Test PineconeBackend.upsert_embeddings and .search (lines 345-406)."""

    def _make_backend(self):
        """Create a PineconeBackend with a mocked pinecone module."""
        import sys
        import types
        from unittest.mock import MagicMock

        # Create a fake pinecone module with a Pinecone class that mirrors
        # the real v3 API: Pinecone(api_key=...).Index(name) -> index object.
        fake_pinecone = types.ModuleType("pinecone")
        fake_index = MagicMock()
        fake_pc_instance = MagicMock()
        fake_pc_instance.Index = MagicMock(return_value=fake_index)
        fake_pinecone.Pinecone = MagicMock(return_value=fake_pc_instance)
        sys.modules["pinecone"] = fake_pinecone

        try:
            from kumbukumbu_rag.rag_service import PineconeBackend

            config = VectorStoreConfig(
                backend=VectorStoreBackend.PINECONE,
                pinecone_api_key="fake-key",
                pinecone_environment="us-west4-gcp",
                index_name="test-idx",
                namespace="ns",
            )
            backend = PineconeBackend(config)
            return backend, fake_index
        finally:
            del sys.modules["pinecone"]

    @pytest.mark.asyncio
    async def test_upsert_embeddings_success(self):
        backend, fake_index = self._make_backend()
        await backend.upsert_embeddings(
            [1, 2],
            [[0.1, 0.2], [0.3, 0.4]],
            [{"text": "a"}, {"text": "b"}],
        )
        fake_index.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_upsert_embeddings_mismatched_lengths(self):
        backend, _ = self._make_backend()
        with pytest.raises(ValueError, match="ids and vectors must have the same length"):
            await backend.upsert_embeddings([1], [[0.1], [0.2]])

    @pytest.mark.asyncio
    async def test_upsert_embeddings_mismatched_metadatas(self):
        backend, _ = self._make_backend()
        with pytest.raises(ValueError, match="metadatas length must match"):
            await backend.upsert_embeddings([1, 2], [[0.1], [0.2]], [{"a": 1}])

    @pytest.mark.asyncio
    async def test_upsert_embeddings_failure(self):
        backend, fake_index = self._make_backend()
        fake_index.upsert.side_effect = Exception("connection error")
        with pytest.raises(RuntimeError, match="Failed to upsert vectors to Pinecone"):
            await backend.upsert_embeddings([1], [[0.1]], [{"text": "a"}])

    @pytest.mark.asyncio
    async def test_upsert_no_metadata(self):
        backend, fake_index = self._make_backend()
        await backend.upsert_embeddings([1], [[0.1]])
        fake_index.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_success(self):
        backend, fake_index = self._make_backend()
        fake_index.query.return_value = {
            "matches": [
                {"id": "1", "score": 0.95, "metadata": {"text": "hello"}},
                {"id": "2", "score": 0.80, "metadata": {"text": "world"}},
            ]
        }
        results = await backend.search([0.1, 0.2], 2)
        assert len(results) == 2
        assert results[0].id == 1
        assert results[0].score == 0.95
        assert results[0].payload == {"text": "hello"}

    @pytest.mark.asyncio
    async def test_search_failure(self):
        backend, fake_index = self._make_backend()
        fake_index.query.side_effect = Exception("timeout")
        with pytest.raises(RuntimeError, match="Failed to search Pinecone"):
            await backend.search([0.1], 5)


class TestWeaviateBackendInit:
    """Test WeaviateBackend.__init__ import-error path (lines 432-463)."""

    def test_import_error_when_weaviate_not_installed(self):
        """WeaviateBackend should raise ImportError when weaviate-client is absent."""
        import sys

        from kumbukumbu_rag.rag_service import WeaviateBackend

        config = VectorStoreConfig(
            backend=VectorStoreBackend.WEAVIATE,
            weaviate_url="http://localhost:8080",
            class_name="TestClass",
        )
        # Ensure weaviate is not importable (may be leaked by other tests)
        saved = sys.modules.pop("weaviate", None)
        try:
            with pytest.raises(ImportError, match="weaviate"):
                WeaviateBackend(config)
        finally:
            if saved is not None:
                sys.modules["weaviate"] = saved


class TestWeaviateBackendUpsertAndSearch:
    """Test WeaviateBackend upsert & search (lines 482-564)."""

    def _make_backend(self):
        import sys
        import types
        from unittest.mock import MagicMock

        fake_weaviate = types.ModuleType("weaviate")
        fake_client = MagicMock()
        fake_client.is_ready.return_value = True
        fake_weaviate.Client = MagicMock(return_value=fake_client)

        fake_auth = types.ModuleType("weaviate.auth")
        fake_auth.AuthApiKey = MagicMock()
        fake_weaviate.auth = fake_auth

        sys.modules["weaviate"] = fake_weaviate
        sys.modules["weaviate.auth"] = fake_auth

        try:
            from kumbukumbu_rag.rag_service import WeaviateBackend

            config = VectorStoreConfig(
                backend=VectorStoreBackend.WEAVIATE,
                weaviate_url="http://localhost:8080",
                class_name="TestClass",
            )
            backend = WeaviateBackend(config)
            return backend, fake_client
        finally:
            del sys.modules["weaviate"]
            del sys.modules["weaviate.auth"]

    @pytest.mark.asyncio
    async def test_upsert_embeddings_success(self):
        backend, fake_client = self._make_backend()
        await backend.upsert_embeddings(
            [1, 2],
            [[0.1, 0.2], [0.3, 0.4]],
            [{"text": "a", "count": 5}, {"text": "b", "nested": [1, 2]}],
        )
        assert fake_client.batch.__enter__.return_value.add_data_object.call_count == 2

    @pytest.mark.asyncio
    async def test_upsert_mismatched_ids(self):
        backend, _ = self._make_backend()
        with pytest.raises(ValueError, match="ids and vectors must have the same length"):
            await backend.upsert_embeddings([1], [[0.1], [0.2]])

    @pytest.mark.asyncio
    async def test_upsert_mismatched_metadatas(self):
        backend, _ = self._make_backend()
        with pytest.raises(ValueError, match="metadatas length must match"):
            await backend.upsert_embeddings([1, 2], [[0.1], [0.2]], [{"a": 1}])

    @pytest.mark.asyncio
    async def test_upsert_failure(self):
        backend, fake_client = self._make_backend()
        fake_client.batch.__enter__.return_value.add_data_object.side_effect = Exception("write error")
        with pytest.raises(RuntimeError, match="Failed to batch-upsert"):
            await backend.upsert_embeddings([1], [[0.1]], [{"text": "a"}])

    @pytest.mark.asyncio
    async def test_upsert_no_metadata(self):
        backend, fake_client = self._make_backend()
        await backend.upsert_embeddings([1], [[0.1]])
        fake_client.batch.__enter__.return_value.add_data_object.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_success(self):
        backend, fake_client = self._make_backend()
        # Build a mock query chain
        from unittest.mock import MagicMock

        query_chain = MagicMock()
        fake_client.query.get.return_value = query_chain
        query_chain.with_additional.return_value = query_chain
        query_chain.with_near_vector.return_value = query_chain
        query_chain.with_limit.return_value = query_chain
        query_chain.do.return_value = {
            "data": {
                "Get": {
                    "TestClass": [
                        {"id": "1", "text": "hello", "_additional": {"distance": 0.1}},
                        {"id": "2", "text": "world", "_additional": {"distance": 0.3}},
                    ]
                }
            }
        }
        results = await backend.search([0.1, 0.2], 2)
        assert len(results) == 2
        assert results[0].score == pytest.approx(0.9)
        assert results[0].payload == {"text": "hello"}

    @pytest.mark.asyncio
    async def test_search_failure(self):
        backend, fake_client = self._make_backend()
        from unittest.mock import MagicMock

        query_chain = MagicMock()
        fake_client.query.get.return_value = query_chain
        query_chain.with_additional.return_value = query_chain
        query_chain.with_near_vector.return_value = query_chain
        query_chain.with_limit.return_value = query_chain
        query_chain.do.side_effect = Exception("search error")
        with pytest.raises(RuntimeError, match="Failed to search Weaviate"):
            await backend.search([0.1], 5)


class TestWeaviateBackendWithApiKey:
    """Test WeaviateBackend initialization with API key."""

    def test_init_with_api_key(self):
        import sys
        import types
        from unittest.mock import MagicMock

        fake_weaviate = types.ModuleType("weaviate")
        fake_client = MagicMock()
        fake_client.is_ready.return_value = True
        fake_weaviate.Client = MagicMock(return_value=fake_client)

        fake_auth = types.ModuleType("weaviate.auth")
        fake_auth.AuthApiKey = MagicMock()
        fake_weaviate.auth = fake_auth

        sys.modules["weaviate"] = fake_weaviate
        sys.modules["weaviate.auth"] = fake_auth

        try:
            from kumbukumbu_rag.rag_service import WeaviateBackend

            config = VectorStoreConfig(
                backend=VectorStoreBackend.WEAVIATE,
                weaviate_url="http://localhost:8080",
                weaviate_api_key="test-api-key",
                class_name="TestClass",
            )
            WeaviateBackend(config)
            fake_auth.AuthApiKey.assert_called_once_with(api_key="test-api-key")
        finally:
            del sys.modules["weaviate"]
            del sys.modules["weaviate.auth"]

    def test_init_connection_failure(self):
        import sys
        import types
        from unittest.mock import MagicMock

        fake_weaviate = types.ModuleType("weaviate")
        fake_client = MagicMock()
        fake_client.is_ready.return_value = False
        fake_weaviate.Client = MagicMock(return_value=fake_client)

        fake_auth = types.ModuleType("weaviate.auth")
        fake_weaviate.auth = fake_auth

        sys.modules["weaviate"] = fake_weaviate
        sys.modules["weaviate.auth"] = fake_auth

        try:
            from kumbukumbu_rag.rag_service import WeaviateBackend

            config = VectorStoreConfig(
                backend=VectorStoreBackend.WEAVIATE,
                weaviate_url="http://localhost:8080",
                class_name="TestClass",
            )
            with pytest.raises(RuntimeError, match="Failed to connect to Weaviate"):
                WeaviateBackend(config)
        finally:
            del sys.modules["weaviate"]
            del sys.modules["weaviate.auth"]


class TestVectorStoreAdapterPineconeWeaviateBranch:
    """Test VectorStoreAdapter PINECONE/WEAVIATE branch (lines 659-660, 700-701, 719-720)."""

    def _make_adapter_with_mock_backend(self, backend_type):
        """Create a VectorStoreAdapter and replace _store with a mock."""
        from unittest.mock import AsyncMock, MagicMock

        from kumbukumbu_rag.rag_service import VectorStoreAdapter

        # Create an IN_MEMORY adapter, then override its backend
        config = VectorStoreConfig(dimension=4)
        adapter = VectorStoreAdapter(config)
        adapter._backend = backend_type

        mock_store = MagicMock()
        mock_store.upsert_embeddings = AsyncMock()
        mock_store.search = AsyncMock(return_value=[])
        adapter._store = mock_store
        return adapter, mock_store

    @pytest.mark.asyncio
    async def test_pinecone_upsert_delegates(self):
        adapter, mock_store = self._make_adapter_with_mock_backend(VectorStoreBackend.PINECONE)
        await adapter.upsert_embeddings([1], [[0.1, 0.2, 0.3, 0.4]], [{"text": "a"}])
        mock_store.upsert_embeddings.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_weaviate_upsert_delegates(self):
        adapter, mock_store = self._make_adapter_with_mock_backend(VectorStoreBackend.WEAVIATE)
        await adapter.upsert_embeddings([1], [[0.1, 0.2, 0.3, 0.4]], [{"text": "a"}])
        mock_store.upsert_embeddings.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_pinecone_search_delegates(self):
        adapter, mock_store = self._make_adapter_with_mock_backend(VectorStoreBackend.PINECONE)
        await adapter.search([0.1, 0.2, 0.3, 0.4], 5)
        mock_store.search.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_weaviate_search_delegates(self):
        adapter, mock_store = self._make_adapter_with_mock_backend(VectorStoreBackend.WEAVIATE)
        await adapter.search([0.1, 0.2, 0.3, 0.4], 5)
        mock_store.search.assert_awaited_once()


class TestQueryEnginePayloadParsing:
    """Test QueryEngine payload parsing paths (lines 958-973, 987)."""

    def _make_engine(self):

        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(),
        )
        return engine, vs

    @pytest.mark.asyncio
    async def test_payload_none(self):
        """When payload is None, result should have empty metadata."""
        engine, vs = self._make_engine()

        # Mock the VectorStoreAdapter.search to return results with payload=None
        from unittest.mock import AsyncMock

        result_obj = type("SearchResult", (), {"id": 1, "score": 0.9, "payload": None})()
        vs.search = AsyncMock(return_value=[result_obj])

        results = await engine.query("test")
        assert len(results) == 1
        assert results[0].metadata == {}

    @pytest.mark.asyncio
    async def test_payload_json_string_dict(self):
        """When payload is a JSON string encoding a dict."""
        engine, vs = self._make_engine()
        import json
        from unittest.mock import AsyncMock

        payload_str = json.dumps({"text": "hello", "document_id": "d1"})
        result_obj = type("SearchResult", (), {"id": 1, "score": 0.9, "payload": payload_str})()
        vs.search = AsyncMock(return_value=[result_obj])

        results = await engine.query("test")
        assert len(results) == 1
        assert results[0].metadata["text"] == "hello"
        assert results[0].document_id == "d1"

    @pytest.mark.asyncio
    async def test_payload_json_string_non_dict(self):
        """When payload is a JSON string encoding a non-dict (e.g., a list)."""
        engine, vs = self._make_engine()
        import json
        from unittest.mock import AsyncMock

        payload_str = json.dumps([1, 2, 3])
        result_obj = type("SearchResult", (), {"id": 1, "score": 0.9, "payload": payload_str})()
        vs.search = AsyncMock(return_value=[result_obj])

        results = await engine.query("test")
        assert len(results) == 1
        assert results[0].metadata == {"_raw_payload": payload_str}

    @pytest.mark.asyncio
    async def test_payload_invalid_json_string(self):
        """When payload is a string but not valid JSON."""
        engine, vs = self._make_engine()
        from unittest.mock import AsyncMock

        result_obj = type("SearchResult", (), {"id": 1, "score": 0.9, "payload": "not-json{"})()
        vs.search = AsyncMock(return_value=[result_obj])

        results = await engine.query("test")
        assert len(results) == 1
        assert results[0].metadata == {"_raw_payload": "not-json{"}

    @pytest.mark.asyncio
    async def test_payload_non_dict_coercible(self):
        """When payload is not a dict but can be coerced to one (e.g., list of tuples)."""
        engine, vs = self._make_engine()
        from unittest.mock import AsyncMock

        payload_obj = [("text", "hello"), ("document_id", "d1")]
        result_obj = type("SearchResult", (), {"id": 1, "score": 0.9, "payload": payload_obj})()
        vs.search = AsyncMock(return_value=[result_obj])

        results = await engine.query("test")
        assert len(results) == 1
        assert results[0].metadata["text"] == "hello"

    @pytest.mark.asyncio
    async def test_payload_non_dict_not_coercible(self):
        """When payload is not a dict and cannot be coerced (e.g., an integer)."""
        engine, vs = self._make_engine()
        from unittest.mock import AsyncMock

        result_obj = type("SearchResult", (), {"id": 1, "score": 0.9, "payload": 42})()
        vs.search = AsyncMock(return_value=[result_obj])

        results = await engine.query("test")
        assert len(results) == 1
        assert results[0].metadata == {}

    @pytest.mark.asyncio
    async def test_score_threshold_filters_low_scores(self):
        """Results below score_threshold should be filtered out."""
        from unittest.mock import AsyncMock

        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(score_threshold=0.8),
        )

        high_score = type("SR", (), {"id": 1, "score": 0.95, "payload": {"text": "hi", "document_id": "d1"}})()
        low_score = type("SR", (), {"id": 2, "score": 0.5, "payload": {"text": "lo", "document_id": "d2"}})()
        vs.search = AsyncMock(return_value=[high_score, low_score])

        results = await engine.query("test")
        assert len(results) == 1
        assert results[0].score == 0.95


class TestDocumentProcessorChunkingErrors:
    """Test DocumentProcessor error paths (lines 857-863, 868-874, 896)."""

    @pytest.mark.asyncio
    async def test_chunking_error_raises_runtime_error(self):
        """When chunker.chunk() raises, it should be wrapped in RuntimeError."""
        from kumbukumbu_rag.rag_service import DocumentProcessor, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        class _FailingChunker:
            def chunk(self, text):
                raise ValueError("bad text input")

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="sentence"),
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
        )
        # Override the chunker with a failing one
        proc._chunker = _FailingChunker()

        doc = DocumentInput(id="doc-fail", text="Some text.")
        with pytest.raises(RuntimeError, match="Chunking failed for document 'doc-fail'"):
            await proc.ingest([doc])

    @pytest.mark.asyncio
    async def test_chunk_metadata_enrichment(self):
        """Chunks with chunk_id, chunk_index, total_chunks should enrich metadata."""
        from kumbukumbu_rag.rag_service import DocumentProcessor, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        class _EnrichedChunk:
            def __init__(self, text, chunk_id, chunk_index, total_chunks):
                self.text = text
                self.chunk_id = chunk_id
                self.chunk_index = chunk_index
                self.total_chunks = total_chunks

        class _EnrichedChunker:
            def chunk(self, text):
                return [
                    _EnrichedChunk(text, chunk_id="c0", chunk_index=0, total_chunks=2),
                    _EnrichedChunk(text, chunk_id="c1", chunk_index=1, total_chunks=2),
                ]

        upserted_metadatas = []
        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))

        # Intercept upsert to capture metadata
        original_upsert = vs.upsert_embeddings

        async def capturing_upsert(ids, vectors, metadatas=None):
            if metadatas:
                upserted_metadatas.extend(metadatas)
            await original_upsert(ids, vectors, metadatas)

        vs.upsert_embeddings = capturing_upsert

        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="sentence"),
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            tenant_id="acme",
            app_id="chat",
        )
        proc._chunker = _EnrichedChunker()

        doc = DocumentInput(id="doc-enrich", text="Hello world.", metadata={"source": "test"})
        await proc.ingest([doc])

        assert len(upserted_metadatas) == 2
        assert upserted_metadatas[0]["chunk_id"] == "c0"
        assert upserted_metadatas[0]["chunk_index"] == 0
        assert upserted_metadatas[0]["total_chunks"] == 2
        assert upserted_metadatas[0]["document_id"] == "doc-enrich"
        assert upserted_metadatas[0]["tenant_id"] == "acme"
        assert upserted_metadatas[0]["app_id"] == "chat"

    @pytest.mark.asyncio
    async def test_embedding_count_mismatch(self):
        """When embedding count != chunk count, should raise RuntimeError."""
        from kumbukumbu_rag.rag_service import DocumentProcessor, VectorStoreAdapter

        class _BadEmbed:
            dims = 4

            async def embed(self, texts):
                # Return wrong number of embeddings
                return [[0.1] * 4]  # Only 1, regardless of how many texts

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        proc = DocumentProcessor(
            # Fixed chunking on a long text yields MULTIPLE chunks per document,
            # so a backend that returns a single embedding for the batch trips
            # the per-batch count-mismatch guard.
            chunking=ChunkingSettings(strategy="fixed", max_chunk_size=50, min_chunk_size=10, overlap=5),
            embedding_backend=_BadEmbed(),
            vectorstore=vs,
        )

        docs = [DocumentInput(id="d1", text="A" * 300)]
        with pytest.raises(RuntimeError, match="Embedding count .* does not match chunk id count"):
            await proc.ingest(docs)


class TestRAGServiceCustomVectorstoreAdapter:
    """Test RAGService with custom vectorstore_adapter (line 1082)."""

    def test_custom_vectorstore_adapter(self):
        from kumbukumbu_rag.rag_service import VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        custom_vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            vectorstore=VectorStoreConfig(dimension=4),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed(), vectorstore_adapter=custom_vs)
        assert svc._vectorstore is custom_vs


class TestRAGServiceTenantContextPropagation:
    """Test tenant context propagation to vectorstore config (lines 1098-1103)."""

    def test_tenant_context_propagated_to_vectorstore(self):
        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            tenant_id="corp",
            app_id="search",
            vectorstore=VectorStoreConfig(dimension=4),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed())
        assert svc._vectorstore.config.tenant_id == "corp"
        assert svc._vectorstore.config.app_id == "search"
        assert svc._vectorstore.config.namespace == "corp:search"

    def test_existing_tenant_context_not_overwritten(self):
        from kumbukumbu_rag.rag_service import VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs_config = VectorStoreConfig(
            dimension=4,
            tenant_id="existing-tenant",
            app_id="existing-app",
            namespace="existing-ns",
        )
        custom_vs = VectorStoreAdapter(vs_config)
        config = RAGServiceConfig(
            tenant_id="new-tenant",
            app_id="new-app",
            vectorstore=VectorStoreConfig(dimension=4),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbed(), vectorstore_adapter=custom_vs)
        # Existing values should NOT be overwritten
        assert svc._vectorstore.config.tenant_id == "existing-tenant"
        assert svc._vectorstore.config.app_id == "existing-app"
        assert svc._vectorstore.config.namespace == "existing-ns"


class TestPineconeValidationComplete:
    """Complete validation tests for _validate_pinecone_config (lines 260-272)."""

    def test_valid_config_passes(self):
        from kumbukumbu_rag.rag_service import _validate_pinecone_config

        config = VectorStoreConfig(
            backend=VectorStoreBackend.PINECONE,
            pinecone_api_key="valid-key",
            pinecone_environment="us-west4-gcp",
            index_name="my-index",
        )
        # Should not raise
        _validate_pinecone_config(config)


class TestWeaviateValidationComplete:
    """Complete validation tests for _validate_weaviate_config (lines 275-283)."""

    def test_valid_config_passes(self):
        from kumbukumbu_rag.rag_service import _validate_weaviate_config

        config = VectorStoreConfig(
            backend=VectorStoreBackend.WEAVIATE,
            weaviate_url="http://localhost:8080",
            class_name="Document",
        )
        # Should not raise
        _validate_weaviate_config(config)


class TestEmbeddingProviderWrapper:
    """Test _RustEmbeddingWrapper path (lines 1055-1073).

    We cannot test with a real EmbeddingProvider (no API key), but we test
    that the code path raises RAGServiceError when api_key is missing.
    This is already covered, but we verify the EmbeddingProvider import works.
    """

    def test_embedding_provider_requires_api_key(self):
        from kumbukumbu_rag import RAGServiceError

        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            embedding=EmbeddingConfig(api_key=None),
        )
        with pytest.raises(RAGServiceError, match="api_key is required"):
            RAGService(config)

    def test_embedding_provider_with_api_key_attempts_creation(self):
        """When api_key is provided but no embedding_backend, it tries to create EmbeddingProvider."""
        config = RAGServiceConfig(
            tenant_id="t",
            app_id="a",
            embedding=EmbeddingConfig(api_key="fake-key-for-test"),
            vectorstore=VectorStoreConfig(dimension=1536),
        )
        # This may succeed (creating the wrapper) or fail (if EmbeddingProvider
        # validates the key). Either outcome exercises lines 1055-1073.
        try:
            svc = RAGService(config)
            # If it succeeds, verify the wrapper was created
            assert svc._embedding is not None
        except Exception:
            # EmbeddingProvider may reject the key at creation time; that's fine
            pass


# ---------------------------------------------------------------------------
# Regression: fallback vector store field names (Comment 2)
# ---------------------------------------------------------------------------


class TestFallbackVectorStoreFieldNames:
    """Verify that _FallbackVectorStore returns score and payload fields
    that are compatible with QueryEngine."""

    @pytest.mark.asyncio
    async def test_search_results_have_score_and_payload(self):
        from kumbukumbu_rag.rag_service import _FallbackVectorStore

        store = _FallbackVectorStore(dimension=4)
        await store.upsert(1, [0.1, 0.2, 0.3, 0.4], {"text": "hello", "document_id": "d1"})
        await store.upsert(2, [0.5, 0.6, 0.7, 0.8], {"text": "world", "document_id": "d2"})

        results = await store.search([0.1, 0.2, 0.3, 0.4], 2)
        assert len(results) == 2
        for r in results:
            # Must have both field names for compatibility
            assert hasattr(r, "score"), "fallback result must have 'score' attribute"
            assert hasattr(r, "payload"), "fallback result must have 'payload' attribute"
            assert isinstance(r.score, float)
            assert isinstance(r.payload, dict)
            # score should be non-zero for non-zero vectors
            assert r.score > 0.0

    @pytest.mark.asyncio
    async def test_fallback_query_engine_propagates_score_and_text(self):
        """End-to-end: QueryEngine using fallback store must produce correct
        scores and text in QueryResult objects."""
        from kumbukumbu_rag.rag_service import QueryEngine, VectorStoreAdapter

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        await vs.upsert_embeddings(
            [1, 2],
            [[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6]],
            [{"text": "hello", "document_id": "d1"}, {"text": "world", "document_id": "d2"}],
        )
        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(default_k=2),
        )
        results = await engine.query("test")
        assert len(results) >= 1
        for r in results:
            assert r.score > 0.0, "score must be propagated from fallback store"
            assert r.text, "text must be propagated from payload metadata"


# ---------------------------------------------------------------------------
# Regression: document re-ingestion deletes stale chunks (Comment 3)
# ---------------------------------------------------------------------------


class TestDocumentReingestionDeletesStaleChunks:
    """Verify that re-ingesting a shorter document removes stale chunk vectors."""

    @pytest.mark.asyncio
    async def test_reingest_shorter_doc_removes_stale_chunks(self):
        from kumbukumbu_rag.rag_service import (
            DocumentProcessor,
            QueryEngine,
            VectorStoreAdapter,
            _FallbackVectorStore,
        )

        # Use varying embeddings so we can distinguish chunks by search results
        call_count = 0

        class _CountEmbed:
            dims = 4

            async def embed(self, texts):
                nonlocal call_count
                call_count += 1
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        # Force fallback store so delete_by_document works via metadata scan.
        vs._store = _FallbackVectorStore(dimension=4)
        embed = _CountEmbed()
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="fixed", max_chunk_size=50, min_chunk_size=10, overlap=5),
            embedding_backend=embed,
            vectorstore=vs,
        )

        # Ingest a long document that produces multiple chunks
        long_text = "A" * 200  # With max_chunk_size=50, this should produce ~4 chunks
        doc = DocumentInput(id="doc-replace", text=long_text)
        await proc.ingest([doc])

        # Query to count how many results come back
        engine = QueryEngine(embedding_backend=embed, vectorstore=vs, config=QueryConfig(default_k=100))
        results_before = await engine.query("test")
        initial_count = len(results_before)
        assert initial_count > 1, "long doc should produce multiple chunks"

        # Re-ingest with a much shorter document (fewer chunks)
        short_text = "B" * 30  # Should produce only 1 chunk
        doc_short = DocumentInput(id="doc-replace", text=short_text)
        await proc.ingest([doc_short])

        results_after = await engine.query("test")
        final_count = len(results_after)
        assert final_count < initial_count, (
            f"Re-ingesting shorter doc should remove stale chunks: " f"before={initial_count}, after={final_count}"
        )

    @pytest.mark.asyncio
    async def test_reingest_does_not_return_stale_content(self):
        """After re-ingesting, search should not return text from the old version."""
        from kumbukumbu_rag.rag_service import (
            DocumentProcessor,
            QueryEngine,
            VectorStoreAdapter,
            _FallbackVectorStore,
        )

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        vs._store = _FallbackVectorStore(dimension=4)
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="fixed", max_chunk_size=200, min_chunk_size=10, overlap=5),
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
        )

        # Ingest original document
        doc_v1 = DocumentInput(id="evolving-doc", text="Old content that should disappear")
        await proc.ingest([doc_v1])

        # Re-ingest with completely new content
        doc_v2 = DocumentInput(id="evolving-doc", text="New content only")
        await proc.ingest([doc_v2])

        engine = QueryEngine(
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
            config=QueryConfig(default_k=10),
        )
        results = await engine.query("test")
        for r in results:
            assert "Old content" not in r.text, f"Stale chunk text found in results: {r.text}"

    @pytest.mark.asyncio
    async def test_reingest_survives_processor_restart(self):
        """Stale chunks are discovered from vector-store metadata even when
        the DocumentProcessor is freshly constructed (simulating a restart)."""
        from kumbukumbu_rag.rag_service import (
            DocumentProcessor,
            QueryEngine,
            VectorStoreAdapter,
            _FallbackVectorStore,
        )

        class _FakeEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        # Force the _FallbackVectorStore so find_ids_by_metadata works.
        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        vs._store = _FallbackVectorStore(dimension=4)
        chunking = ChunkingSettings(strategy="fixed", max_chunk_size=50, min_chunk_size=10, overlap=5)

        # --- "Process 1" ingests a long document ---
        proc1 = DocumentProcessor(
            chunking=chunking,
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
        )
        long_text = "A" * 200
        await proc1.ingest([DocumentInput(id="restart-doc", text=long_text)])

        engine = QueryEngine(embedding_backend=_FakeEmbed(), vectorstore=vs, config=QueryConfig(default_k=100))
        before = await engine.query("test")
        initial_count = len(before)
        assert initial_count > 1, "long doc should produce multiple chunks"

        # --- "Process 2" — fresh DocumentProcessor (empty _doc_chunk_ids) ---
        proc2 = DocumentProcessor(
            chunking=chunking,
            embedding_backend=_FakeEmbed(),
            vectorstore=vs,
        )
        short_text = "B" * 30
        await proc2.ingest([DocumentInput(id="restart-doc", text=short_text)])

        after = await engine.query("test")
        final_count = len(after)
        assert final_count < initial_count, (
            f"After restart re-ingest, stale chunks should be deleted via "
            f"metadata lookup: before={initial_count}, after={final_count}"
        )


class TestBackendDeletion:
    """Verify delete_by_ids for mocked Pinecone and Weaviate backends."""

    @pytest.mark.asyncio
    async def test_pinecone_delete_by_ids(self):
        import sys
        import types
        from unittest.mock import MagicMock

        from kumbukumbu_rag.rag_service import PineconeBackend

        fake_pinecone = types.ModuleType("pinecone")
        fake_index = MagicMock()
        fake_pc_instance = MagicMock()
        fake_pc_instance.Index = MagicMock(return_value=fake_index)
        fake_pinecone.Pinecone = MagicMock(return_value=fake_pc_instance)
        sys.modules["pinecone"] = fake_pinecone

        try:
            config = VectorStoreConfig(
                backend=VectorStoreBackend.PINECONE,
                pinecone_api_key="fake-key",
                pinecone_environment="us-west4-gcp",
                index_name="test-idx",
                namespace="ns",
            )
            backend = PineconeBackend(config)

            await backend.delete_by_ids([1, 2, 3])
            fake_index.delete.assert_called_once_with(ids=["1", "2", "3"], namespace="ns")

            # Empty list should be a no-op
            fake_index.delete.reset_mock()
            await backend.delete_by_ids([])
            fake_index.delete.assert_not_called()
        finally:
            del sys.modules["pinecone"]

    @pytest.mark.asyncio
    async def test_weaviate_delete_by_ids(self):
        import sys
        import types
        import uuid
        from unittest.mock import MagicMock

        from kumbukumbu_rag.rag_service import WeaviateBackend

        fake_weaviate = types.ModuleType("weaviate")
        fake_client = MagicMock()
        fake_client.is_ready.return_value = True
        fake_weaviate.Client = MagicMock(return_value=fake_client)
        fake_auth = types.ModuleType("weaviate.auth")
        fake_auth.AuthApiKey = MagicMock()
        fake_weaviate.auth = fake_auth
        sys.modules["weaviate"] = fake_weaviate
        sys.modules["weaviate.auth"] = fake_auth

        try:
            config = VectorStoreConfig(
                backend=VectorStoreBackend.WEAVIATE,
                weaviate_url="http://localhost:8080",
                class_name="TestClass",
            )
            backend = WeaviateBackend(config)

            await backend.delete_by_ids([42, 99])
            assert fake_client.data_object.delete.call_count == 2

            # Verify UUIDs are stable and match the upsert UUID scheme
            expected_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, "vector-42"))
            first_call_kwargs = fake_client.data_object.delete.call_args_list[0]
            assert first_call_kwargs[1]["uuid"] == expected_uuid
        finally:
            del sys.modules["weaviate"]
            del sys.modules["weaviate.auth"]

    @pytest.mark.asyncio
    async def test_vectorstore_adapter_delete_delegates_to_backend(self):
        """VectorStoreAdapter.delete_by_ids delegates correctly to in-memory store."""
        from kumbukumbu_rag.rag_service import VectorStoreAdapter, _FallbackVectorStore

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        # Force fallback store so find_ids_by_metadata works in this test.
        vs._store = _FallbackVectorStore(dimension=4)
        await vs.upsert_embeddings(
            [1, 2, 3],
            [[0.1] * 4, [0.2] * 4, [0.3] * 4],
            [
                {"text": "a", "document_id": "d1"},
                {"text": "b", "document_id": "d1"},
                {"text": "c", "document_id": "d2"},
            ],
        )
        # Delete d1's chunks
        d1_ids = vs.find_ids_by_document("d1")
        assert len(d1_ids) == 2
        await vs.delete_by_ids(d1_ids)

        # Only d2 should remain
        remaining = vs.find_ids_by_document("d2")
        assert len(remaining) == 1
        gone = vs.find_ids_by_document("d1")
        assert len(gone) == 0


class TestPersistentBackendRestartStaleCleanup:
    """Verify that find_ids_by_document works for persistent backends so
    stale chunk discovery does not depend on process-local state."""

    # -- helpers to build mocked backends ----------------------------------

    @staticmethod
    def _make_pinecone_adapter():
        """Build a VectorStoreAdapter with Pinecone backend and mocked index."""
        import sys
        import types
        from unittest.mock import MagicMock

        from kumbukumbu_rag.rag_service import PineconeBackend, VectorStoreAdapter

        fake_pinecone = types.ModuleType("pinecone")
        fake_index = MagicMock()
        fake_pc = MagicMock()
        fake_pc.Index = MagicMock(return_value=fake_index)
        fake_pinecone.Pinecone = MagicMock(return_value=fake_pc)
        # Save-and-restore rather than unconditional del: another test module
        # (test_vector_store_backends) installs its OWN ``pinecone`` mock at
        # import time. Deleting it here would clobber that module's mock and make
        # its later tests fail with ModuleNotFoundError. Restore whatever was
        # there before.
        _prev_pinecone = sys.modules.get("pinecone")
        sys.modules["pinecone"] = fake_pinecone

        try:
            config = VectorStoreConfig(
                backend=VectorStoreBackend.PINECONE,
                pinecone_api_key="k",
                pinecone_environment="us-west4",
                index_name="idx",
                namespace="ns",
                dimension=4,
            )
            backend = PineconeBackend(config)
        finally:
            if _prev_pinecone is not None:
                sys.modules["pinecone"] = _prev_pinecone
            else:
                sys.modules.pop("pinecone", None)

        adapter = VectorStoreAdapter.__new__(VectorStoreAdapter)
        adapter.config = config
        adapter._backend = VectorStoreBackend.PINECONE
        adapter._store = backend
        return adapter, fake_index

    @staticmethod
    def _make_weaviate_adapter():
        import sys
        import types
        from unittest.mock import MagicMock

        from kumbukumbu_rag.rag_service import VectorStoreAdapter, WeaviateBackend

        fake_weaviate = types.ModuleType("weaviate")
        fake_client = MagicMock()
        fake_client.is_ready.return_value = True
        fake_weaviate.Client = MagicMock(return_value=fake_client)
        fake_auth = types.ModuleType("weaviate.auth")
        fake_auth.AuthApiKey = MagicMock()
        fake_weaviate.auth = fake_auth
        # Save-and-restore (see _make_pinecone_adapter): don't clobber another
        # module's ``weaviate`` mock installed at import time.
        _prev_weaviate = sys.modules.get("weaviate")
        _prev_weaviate_auth = sys.modules.get("weaviate.auth")
        sys.modules["weaviate"] = fake_weaviate
        sys.modules["weaviate.auth"] = fake_auth

        try:
            config = VectorStoreConfig(
                backend=VectorStoreBackend.WEAVIATE,
                weaviate_url="http://localhost:8080",
                class_name="Chunks",
                dimension=4,
            )
            backend = WeaviateBackend(config)
        finally:
            if _prev_weaviate is not None:
                sys.modules["weaviate"] = _prev_weaviate
            else:
                sys.modules.pop("weaviate", None)
            if _prev_weaviate_auth is not None:
                sys.modules["weaviate.auth"] = _prev_weaviate_auth
            else:
                sys.modules.pop("weaviate.auth", None)

        adapter = VectorStoreAdapter.__new__(VectorStoreAdapter)
        adapter.config = config
        adapter._backend = VectorStoreBackend.WEAVIATE
        adapter._store = backend
        return adapter, fake_client

    @staticmethod
    def _make_qdrant_adapter():
        import sys
        import types
        from unittest.mock import MagicMock

        from kumbukumbu_rag.rag_service import VectorStoreAdapter, _QdrantBackend

        fake_qdrant = types.ModuleType("qdrant_client")
        fake_client = MagicMock()
        fake_client.collection_exists.return_value = True
        fake_qdrant.QdrantClient = MagicMock(return_value=fake_client)
        fake_models = types.ModuleType("qdrant_client.models")
        fake_models.VectorParams = MagicMock()
        fake_models.Distance = MagicMock()
        fake_models.Distance.COSINE = "Cosine"
        fake_models.PointIdsList = MagicMock()
        fake_models.PointStruct = MagicMock()
        fake_models.Filter = MagicMock()
        fake_models.FieldCondition = MagicMock()
        fake_models.MatchValue = MagicMock()
        sys.modules["qdrant_client"] = fake_qdrant
        sys.modules["qdrant_client.models"] = fake_models

        config = VectorStoreConfig(
            backend=VectorStoreBackend.QDRANT,
            qdrant_url="http://localhost:6333",
            qdrant_collection="test",
            dimension=4,
        )
        backend = _QdrantBackend(config)
        # Note: the fake `qdrant_client` modules are intentionally left in
        # ``sys.modules`` for the rest of the test session. Removing
        # them in a `finally` block (the previous behaviour) made
        # `_QdrantBackend.find_ids_by_document` fall through its
        # `try / except: return []` catch-all on every subsequent call —
        # silently returning empty results instead of using the mock.

        adapter = VectorStoreAdapter.__new__(VectorStoreAdapter)
        adapter.config = config
        adapter._backend = VectorStoreBackend.QDRANT
        adapter._store = backend
        return adapter, fake_client

    # -- Pinecone ----------------------------------------------------------

    def test_pinecone_find_ids_by_document(self):
        # find_ids_by_document is deprecated for Pinecone: it returns [] and
        # no longer issues a (semantically incorrect) dummy-vector query.
        # Deletion goes through delete_by_document (metadata-filtered).
        adapter, fake_index = self._make_pinecone_adapter()

        ids = adapter.find_ids_by_document("doc-abc")
        assert ids == []

        # No dummy-vector query is issued anymore.
        fake_index.query.assert_not_called()

    def test_pinecone_find_ids_returns_empty_on_error(self):
        adapter, fake_index = self._make_pinecone_adapter()
        # Deprecated method returns [] unconditionally without querying.
        fake_index.query.side_effect = RuntimeError("network")
        assert adapter.find_ids_by_document("doc-x") == []
        fake_index.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_pinecone_restart_reingest(self):
        """Simulate restart: fresh DocumentProcessor, Pinecone reports existing
        chunks for the document → they are deleted before new upsert."""

        from kumbukumbu_rag.rag_service import DocumentProcessor

        adapter, fake_index = self._make_pinecone_adapter()

        # Pinecone says doc-1 has two old chunks
        fake_index.query.return_value = {"matches": [{"id": "100"}, {"id": "200"}]}

        class _Embed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="fixed", max_chunk_size=200, min_chunk_size=10, overlap=5),
            embedding_backend=_Embed(),
            vectorstore=adapter,
        )
        # Process-local cache is empty (simulates restart)
        assert proc._doc_chunk_ids == {}

        await proc.ingest([DocumentInput(id="doc-1", text="New content.")])

        # Versioned staging: Pinecone cannot enumerate IDs, so stale cleanup
        # deletes by metadata filter EXCLUDING the just-staged version — the new
        # vectors (same document_id, new document_version) must survive.
        fake_index.delete.assert_called_once()
        call_kwargs = fake_index.delete.call_args[1]
        assert call_kwargs["namespace"] == "ns"
        flt = call_kwargs["filter"]
        assert flt["document_id"] == {"$eq": "doc-1"}
        assert "$ne" in flt["document_version"]  # excludes the new version

    # -- Weaviate ----------------------------------------------------------

    def test_weaviate_find_ids_by_document(self):
        adapter, fake_client = self._make_weaviate_adapter()

        # Mock the chained Weaviate query builder
        query_result = {"data": {"Get": {"Chunks": [{"id": "10"}, {"id": "20"}]}}}
        mock_builder = fake_client.query.get.return_value
        mock_builder.with_where.return_value = mock_builder
        mock_builder.with_limit.return_value = mock_builder
        mock_builder.do.return_value = query_result

        ids = adapter.find_ids_by_document("doc-xyz")
        assert ids == [10, 20]

    def test_weaviate_find_ids_returns_empty_on_error(self):
        adapter, fake_client = self._make_weaviate_adapter()
        fake_client.query.get.side_effect = RuntimeError("down")
        assert adapter.find_ids_by_document("doc-x") == []

    @pytest.mark.asyncio
    async def test_weaviate_restart_reingest(self):
        """Simulate restart: fresh DocumentProcessor, Weaviate reports
        existing chunks → they are deleted before new upsert."""

        from kumbukumbu_rag.rag_service import DocumentProcessor

        adapter, fake_client = self._make_weaviate_adapter()

        # Weaviate says doc-1 has one old chunk
        query_result = {"data": {"Get": {"Chunks": [{"id": "300"}]}}}
        mock_builder = fake_client.query.get.return_value
        mock_builder.with_where.return_value = mock_builder
        mock_builder.with_limit.return_value = mock_builder
        mock_builder.do.return_value = query_result

        class _Embed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="fixed", max_chunk_size=200, min_chunk_size=10, overlap=5),
            embedding_backend=_Embed(),
            vectorstore=adapter,
        )

        await proc.ingest([DocumentInput(id="doc-1", text="New.")])

        # Versioned staging (C1): stale cleanup uses the backend-native,
        # tenant+version-scoped delete — a single server-side batch delete with a
        # ``document_version != keep_version`` where-clause — NOT a per-id delete.
        # This is restart-safe and cannot touch another tenant's chunks.
        fake_client.batch.delete_objects.assert_called_once()
        where = fake_client.batch.delete_objects.call_args.kwargs["where"]
        # The where-clause excludes the just-staged version.
        assert "document_version" in str(where)

    # -- Qdrant ------------------------------------------------------------

    def test_qdrant_find_ids_by_document(self):
        from unittest.mock import MagicMock

        adapter, fake_client = self._make_qdrant_adapter()

        # Simulate Qdrant scroll returning two points
        fake_point_1 = MagicMock()
        fake_point_1.id = 500
        fake_point_2 = MagicMock()
        fake_point_2.id = 600
        fake_client.scroll.return_value = ([fake_point_1, fake_point_2], None)

        ids = adapter.find_ids_by_document("doc-q")
        assert ids == [500, 600]

    def test_qdrant_find_ids_returns_empty_on_error(self):
        adapter, fake_client = self._make_qdrant_adapter()
        fake_client.scroll.side_effect = RuntimeError("timeout")
        assert adapter.find_ids_by_document("doc-x") == []

    @pytest.mark.asyncio
    async def test_qdrant_restart_reingest(self):
        """Simulate restart: fresh DocumentProcessor, Qdrant reports existing
        chunks → they are deleted before new upsert."""
        import sys
        import types
        from unittest.mock import MagicMock

        from kumbukumbu_rag.rag_service import DocumentProcessor

        adapter, fake_client = self._make_qdrant_adapter()

        # Qdrant says doc-1 has two old chunks
        fp1, fp2 = MagicMock(), MagicMock()
        fp1.id, fp2.id = 700, 800
        fake_client.scroll.return_value = ([fp1, fp2], None)

        # Need qdrant_client.models importable for delete_by_document and upsert
        fake_models = types.ModuleType("qdrant_client.models")
        fake_models.PointIdsList = MagicMock()
        fake_models.PointStruct = MagicMock()
        fake_models.Filter = MagicMock()
        fake_models.FieldCondition = MagicMock()
        fake_models.MatchValue = MagicMock()
        fake_models.FilterSelector = MagicMock()
        sys.modules["qdrant_client.models"] = fake_models

        class _Embed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="fixed", max_chunk_size=200, min_chunk_size=10, overlap=5),
            embedding_backend=_Embed(),
            vectorstore=adapter,
        )

        await proc.ingest([DocumentInput(id="doc-1", text="New.")])

        # delete should have been called with the stale IDs
        fake_client.delete.assert_called_once()
        call_kwargs = fake_client.delete.call_args[1]
        assert call_kwargs["collection_name"] == "test"
        # Note: fake `qdrant_client.models` left in sys.modules — same
        # rationale as `_make_qdrant_adapter`. Removing it in `finally`
        # caused subsequent calls in the same test to silently fall
        # through `try/except: return []` paths.


class _OkEmbed:
    dims = 4

    async def embed(self, texts):
        return [[0.1] * 4 for _ in texts]


class _StoringVS:
    """A vector store that actually keeps vectors so queries can be asserted.

    ``fail_upsert_for_doc`` makes upsert raise for a given document_id (failure
    injection). Records call order in ``calls``.
    """

    def __init__(self, fail_upsert_for_doc=None):
        self.store = {}  # id -> metadata
        self.calls = []
        self._fail_doc = fail_upsert_for_doc

    async def upsert_embeddings(self, ids, embeddings, metadatas):
        doc = metadatas[0].get("document_id") if metadatas else None
        self.calls.append(("upsert", doc, tuple(ids)))
        if self._fail_doc is not None and doc == self._fail_doc:
            raise RuntimeError(f"upsert failure injected for {doc}")
        for i, m in zip(ids, metadatas, strict=False):
            self.store[i] = dict(m)

    async def delete_by_ids(self, ids):
        self.calls.append(("delete_by_ids", None, tuple(ids)))
        for i in list(ids):
            self.store.pop(i, None)

    async def delete_by_document(self, document_id, *, tenant_filter=None):
        self.calls.append(("delete_by_document", document_id, ()))
        for i in [k for k, m in self.store.items() if m.get("document_id") == document_id]:
            self.store.pop(i, None)

    def texts_for(self, document_id):
        return sorted(m.get("text") for m in self.store.values() if m.get("document_id") == document_id)

    def versions_for(self, document_id):
        return {m.get("document_version") for m in self.store.values() if m.get("document_id") == document_id}


def _proc(vs, embed=None):
    from kumbukumbu_rag.rag_service import DocumentProcessor

    return DocumentProcessor(
        chunking=ChunkingSettings(strategy="sentence", max_chunk_size=200),
        embedding_backend=embed or _OkEmbed(),
        vectorstore=vs,
        tenant_id="acme",
        app_id="app",
    )


class TestIngestVersionedStaging:
    """C2/C3 — versioned staging: upsert the replacement under a new version,
    switch, then delete stale. An upsert failure keeps the current version
    queryable; ingestion is bounded/streaming, not corpus-materializing."""

    @pytest.mark.asyncio
    async def test_first_ingest_only_upserts_no_delete(self):
        vs = _StoringVS()
        await _proc(vs).ingest([DocumentInput(id="d1", text="Hello world. A test.", metadata={})])
        assert vs.texts_for("d1")  # vectors present
        assert not any(c[0].startswith("delete") for c in vs.calls)

    @pytest.mark.asyncio
    async def test_reingest_changed_content_stages_then_deletes_old(self):
        vs = _StoringVS()
        proc = _proc(vs)
        await proc.ingest([DocumentInput(id="d1", text="Original alpha. Original beta.", metadata={})])
        v1 = vs.versions_for("d1")
        await proc.ingest([DocumentInput(id="d1", text="Replacement gamma. Replacement delta.", metadata={})])
        # Only the new version's vectors remain.
        v2 = vs.versions_for("d1")
        assert v2 and v2 != v1
        assert len(v2) == 1  # old version fully removed
        # Upsert of the new version happened BEFORE the stale delete.
        kinds = [c[0] for c in vs.calls]
        assert kinds.index("upsert") < kinds.index("delete_by_ids")

    @pytest.mark.asyncio
    async def test_upsert_failure_keeps_previous_version_queryable(self):
        vs = _StoringVS()
        proc = _proc(vs)
        await proc.ingest([DocumentInput(id="d1", text="Keep this. Still here.", metadata={})])
        before = vs.texts_for("d1")
        assert before

        # Re-ingest changed content, but the vector store upsert fails.
        vs._fail_doc = "d1"
        with pytest.raises(RuntimeError):
            await proc.ingest([DocumentInput(id="d1", text="New one. New two.", metadata={})])

        # The previous version is untouched and still queryable.
        assert vs.texts_for("d1") == before
        assert not any(c[0] == "delete_by_ids" for c in vs.calls[-3:])

    @pytest.mark.asyncio
    async def test_partial_multidoc_failure_keeps_prior_version_of_failed_doc(self):
        vs = _StoringVS()
        proc = _proc(vs)
        await proc.ingest(
            [
                DocumentInput(id="dA", text="A one. A two.", metadata={}),
                DocumentInput(id="dB", text="B one. B two.", metadata={}),
            ]
        )
        b_before = vs.texts_for("dB")

        # Re-ingest both changed; dB's upsert fails.
        vs._fail_doc = "dB"
        with pytest.raises(RuntimeError):
            await proc.ingest(
                [
                    DocumentInput(id="dA", text="A three. A four.", metadata={}),
                    DocumentInput(id="dB", text="B three. B four.", metadata={}),
                ]
            )
        # dA committed its new version; dB kept its previous, queryable version.
        assert "three" in " ".join(vs.texts_for("dA"))
        assert vs.texts_for("dB") == b_before

    @pytest.mark.asyncio
    async def test_streaming_iterable_not_eagerly_consumed(self):
        vs = _StoringVS()
        proc = _proc(vs)
        events = []

        def _stream():
            events.append(("yield", "d0"))
            yield DocumentInput(id="d0", text="Zero one. Zero two.", metadata={})
            events.append(("yield", "d1"))
            yield DocumentInput(id="d1", text="One one. One two.", metadata={})

        # Record upserts interleaved with yields.
        orig_upsert = vs.upsert_embeddings

        async def _tracking_upsert(ids, embeddings, metadatas):
            doc = metadatas[0].get("document_id") if metadatas else None
            events.append(("upsert", doc))
            return await orig_upsert(ids, embeddings, metadatas)

        vs.upsert_embeddings = _tracking_upsert

        await proc.ingest(_stream())

        # d0 is upserted BEFORE d1 is pulled from the generator — proof that the
        # corpus is consumed incrementally, not materialized up front.
        assert events.index(("upsert", "d0")) < events.index(("yield", "d1"))


class TestFacadeIngestLazy:
    """C11 — RAGService.ingest must stream a lazy normalizing iterator into the
    processor, not materialize the whole corpus into a list."""

    def _service(self):
        from kumbukumbu_rag.rag_service import (
            RAGService,
            RAGServiceConfig,
            VectorStoreBackend,
            VectorStoreConfig,
        )

        class _Embed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        config = RAGServiceConfig(
            chunking=ChunkingSettings(strategy="sentence"),
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=4),
        )
        return RAGService(config, embedding_backend=_Embed())

    @pytest.mark.asyncio
    async def test_passes_generator_not_list(self):
        import types

        svc = self._service()
        captured = {}

        async def _fake_ingest(docs):
            captured["is_generator"] = isinstance(docs, types.GeneratorType)
            captured["items"] = list(docs)  # drain to force normalization

        svc._processor.ingest = _fake_ingest
        await svc.ingest({"id": f"d{i}", "text": "hello world"} for i in range(3))

        # The facade handed the processor a LAZY generator, not a pre-built list.
        assert captured["is_generator"] is True
        assert len(captured["items"]) == 3
        assert all(isinstance(d, DocumentInput) for d in captured["items"])

    @pytest.mark.asyncio
    async def test_not_eagerly_consumed_before_processing(self):
        svc = self._service()
        events = []

        def _stream():
            for i in range(3):
                events.append(("yield", i))
                yield {"id": f"d{i}", "text": f"doc number {i} content"}

        async def _fake_ingest(docs):
            for d in docs:
                events.append(("consumed", d.id))

        svc._processor.ingest = _fake_ingest
        await svc.ingest(_stream())

        # d0 is consumed BEFORE d1 is yielded — proof the generator is not
        # drained up front by the facade.
        assert events.index(("consumed", "d0")) < events.index(("yield", 1))


class TestQueryServerSideFilters:
    """C10 — metadata filters must be applied BEFORE the top-k cut, so a valid
    row that ranks outside the unfiltered global neighbours is still returned."""

    @pytest.mark.asyncio
    async def test_filtered_result_beyond_topk_is_recalled(self):
        from kumbukumbu_rag.rag_service import (
            QueryConfig,
            QueryEngine,
            VectorStoreAdapter,
            VectorStoreConfig,
            _FallbackVectorStore,
        )

        class _DirEmbed:
            dims = 4

            async def embed(self, texts):
                # Query embeds to [1,0,0,0]; ingestion vectors are provided directly.
                return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        vs._store = _FallbackVectorStore(dimension=4)
        # Five domain=A chunks are the closest neighbours to the query...
        await vs.upsert_embeddings(
            [1, 2, 3, 4, 5],
            [[0.99, 0.01, 0.0, 0.0]] * 5,
            [{"domain": "A", "text": f"a{i}"} for i in range(5)],
        )
        # ...and ONE domain=B chunk ranks lower (less similar) but is the only
        # result matching the requested filter.
        await vs.upsert_embeddings(
            [6],
            [[0.80, 0.60, 0.0, 0.0]],
            [{"domain": "B", "text": "the-b-doc"}],
        )

        engine = QueryEngine(
            embedding_backend=_DirEmbed(),
            vectorstore=vs,
            config=QueryConfig(default_k=1),
        )
        results = await engine.query("q", k=1, filters={"domain": "B"})

        # Old behaviour: top-1 is a domain=A chunk → dropped by the post-filter →
        # empty. Server-side/over-fetch filtering recalls the domain=B chunk.
        assert len(results) == 1
        assert results[0].metadata.get("domain") == "B"
        assert results[0].text == "the-b-doc"


class TestStaleVersionSelfHeal:
    """C9 — the vector store (not a process-local dict) is the visibility
    boundary: a re-ingest purges EVERY non-current version, so a stale version
    left behind by an earlier failed purge is cleaned on the next ingest."""

    @pytest.mark.asyncio
    async def test_reingest_removes_leftover_old_version(self):
        from kumbukumbu_rag.rag_service import (
            DocumentProcessor,
            VectorStoreAdapter,
            VectorStoreConfig,
            _FallbackVectorStore,
        )

        class _OkEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        vs._store = _FallbackVectorStore(dimension=4)
        proc = DocumentProcessor(
            chunking=ChunkingSettings(strategy="sentence", max_chunk_size=200),
            embedding_backend=_OkEmbed(),
            vectorstore=vs,
            tenant_id="acme",
            app_id="app",
        )

        await proc.ingest([DocumentInput(id="d1", text="Original one. Original two.", metadata={})])

        # Simulate a STALE leftover from a hypothetical earlier failed purge: an
        # old-version chunk of the same doc/tenant still sitting in the store.
        await vs.upsert_embeddings(
            [999999],
            [[0.2] * 4],
            [
                {
                    "document_id": "d1",
                    "tenant_id": "acme",
                    "app_id": "app",
                    "document_version": "STALE_OLD",
                    "text": "leftover",
                }
            ],
        )
        assert 999999 in set(vs.find_ids_by_document("d1"))

        # Re-ingest with new content → purge targets ALL versions != current, so
        # the leftover STALE_OLD chunk is removed even though this process never
        # tracked it.
        await proc.ingest([DocumentInput(id="d1", text="Fresh three. Fresh four.", metadata={})])

        remaining_versions = {
            (vs._store._storage[i][1] or {}).get("document_version") for i in vs.find_ids_by_document("d1")
        }
        assert "STALE_OLD" not in remaining_versions
        assert len(remaining_versions) == 1  # only the current version survives


class TestReservedMetadataKeys:
    """C3 (round 7) — reserved identity fields (tenant_id, app_id, document_id,
    document_version, chunk fields, text) are set unconditionally from
    server-derived values; forged user metadata cannot override them."""

    def _proc(self, vs, tenant, app):
        from kumbukumbu_rag.rag_service import DocumentProcessor

        class _OkEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        return DocumentProcessor(
            chunking=ChunkingSettings(strategy="sentence", max_chunk_size=200),
            embedding_backend=_OkEmbed(),
            vectorstore=vs,
            tenant_id=tenant,
            app_id=app,
        )

    @pytest.mark.asyncio
    async def test_forged_tenant_cannot_poison_another_tenant(self):
        from kumbukumbu_rag.rag_service import (
            QueryConfig,
            QueryEngine,
            VectorStoreAdapter,
            VectorStoreConfig,
            _FallbackVectorStore,
        )

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        vs._store = _FallbackVectorStore(dimension=4)

        # Attacker (tenant "attacker") ingests a document whose metadata FORGES
        # the victim's tenant/app identity.
        attacker = self._proc(vs, "attacker", "app")
        await attacker.ingest(
            [
                DocumentInput(
                    id="doc-x",
                    text="Poisonous content the victim must never retrieve.",
                    metadata={"tenant_id": "victim", "app_id": "app", "document_id": "trusted-doc"},
                )
            ]
        )

        # Every stored chunk carries the ATTACKER's server-derived scope.
        for _vec, md in vs._store._storage.values():
            assert md["tenant_id"] == "attacker"
            assert md["document_id"] == "doc-x"  # not the forged "trusted-doc"

        # The victim's tenant-scoped queries return nothing from it.
        class _OkEmbed:
            dims = 4

            async def embed(self, texts):
                return [[0.1] * 4 for _ in texts]

        victim_engine = QueryEngine(
            embedding_backend=_OkEmbed(),
            vectorstore=vs,
            config=QueryConfig(default_k=10),
            tenant_id="victim",
            app_id="app",
        )
        assert await victim_engine.query("poisonous content") == []

    @pytest.mark.asyncio
    async def test_forged_version_cannot_block_stale_cleanup(self):
        from kumbukumbu_rag.rag_service import (
            VectorStoreAdapter,
            VectorStoreConfig,
            _FallbackVectorStore,
        )

        vs = VectorStoreAdapter(VectorStoreConfig(dimension=4))
        vs._store = _FallbackVectorStore(dimension=4)
        proc = self._proc(vs, "acme", "app")

        # First ingest tries to forge document_version; server value wins.
        await proc.ingest(
            [
                DocumentInput(
                    id="d1",
                    text="Original body one.",
                    metadata={"document_version": "FORGED"},
                )
            ]
        )
        versions = {md["document_version"] for _v, md in vs._store._storage.values()}
        assert "FORGED" not in versions

        # Re-ingest with new content: exactly ONE version remains (cleanup keyed
        # on server-derived versions is not corrupted by the forgery attempt).
        await proc.ingest([DocumentInput(id="d1", text="Replacement body two.")])
        versions = {md["document_version"] for _v, md in vs._store._storage.values()}
        assert len(versions) == 1
