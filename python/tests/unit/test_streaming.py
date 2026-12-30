"""Unit tests for streaming.py module."""

from datetime import datetime, timezone

from kumbukumbu_rag.rag_service import RAGService, RAGServiceConfig, VectorStoreBackend, VectorStoreConfig
from kumbukumbu_rag.streaming import (
    RAGEventEmitter,
    RAGStreamEvent,
    stream_query_results,
    stream_query_results_iter,
)


class TestRAGStreamEvent:
    def test_creation(self):
        now = datetime.now(timezone.utc)
        event = RAGStreamEvent(event_type="test", data={"key": "val"}, timestamp=now)
        assert event.event_type == "test"
        assert event.data == {"key": "val"}

    def test_to_dict(self):
        now = datetime.now(timezone.utc)
        event = RAGStreamEvent(event_type="retrieval_start", data={"query": "hello"}, timestamp=now)
        d = event.to_dict()
        assert d["type"] == "retrieval_start"
        assert d["data"]["query"] == "hello"
        assert "timestamp" in d


class TestRAGEventEmitter:
    def test_no_writer(self):
        emitter = RAGEventEmitter()
        emitter.emit("test", {"data": 1})
        assert emitter.events_emitted == 0

    def test_with_writer(self):
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.emit("test", {"data": 1})
        assert emitter.events_emitted == 1
        assert len(events) == 1
        assert events[0]["type"] == "test"

    def test_retrieval_start(self):
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.retrieval_start("hello", search_type="semantic")
        assert events[0]["type"] == "retrieval_start"
        assert events[0]["data"]["query"] == "hello"

    def test_documents_found(self):
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.documents_found(5, "query")
        assert events[0]["type"] == "documents_found"
        assert events[0]["data"]["count"] == 5

    def test_document_retrieved(self):
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.document_retrieved(0, "preview text", score=0.9, metadata={"src": "test"})
        assert events[0]["type"] == "document_retrieved"
        assert events[0]["data"]["score"] == 0.9

    def test_document_retrieved_long_preview(self):
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        long_text = "x" * 500
        emitter.document_retrieved(0, long_text)
        assert len(events[0]["data"]["preview"]) <= 200

    def test_error_event(self):
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.error("something failed", "retrieval", details={"code": 500})
        assert events[0]["type"] == "error"
        assert events[0]["data"]["message"] == "something failed"

    def test_metrics_event(self):
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.metrics({"latency_ms": 42})
        assert events[0]["type"] == "metrics"


class _FakeEmbedding:
    @property
    def dims(self):
        return 5

    async def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in texts]


class TestStreamQueryResults:
    async def test_stream_query_results(self):
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        results = await stream_query_results(svc, "hello", k=3, emitter=emitter)
        assert isinstance(results, list)
        # Should have retrieval_start and documents_found events
        event_types = [e["type"] for e in events]
        assert "retrieval_start" in event_types
        assert "documents_found" in event_types

    async def test_stream_query_results_no_emitter(self):
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        results = await stream_query_results(svc, "hello")
        assert isinstance(results, list)

    async def test_stream_query_results_iter(self):
        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        results = []
        async for r in stream_query_results_iter(svc, "hello", k=3, emitter=emitter):
            results.append(r)
        assert isinstance(results, list)


class TestStreamQueryResultsWithDocuments:
    async def test_stream_with_ingested_docs(self):
        """Test streaming with actual documents to cover document_retrieved."""
        from kumbukumbu_rag.rag_service import DocumentInput

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        await svc.ingest(
            [
                DocumentInput(id="d1", text="Hello world document content.", metadata={"src": "test"}),
                DocumentInput(id="d2", text="Another document for testing.", metadata={"src": "test2"}),
            ]
        )

        events = []
        emitter = RAGEventEmitter(writer=events.append)
        results = await stream_query_results(svc, "hello", k=2, emitter=emitter)

        event_types = [e["type"] for e in events]
        assert "retrieval_start" in event_types
        assert "documents_found" in event_types
        if results:
            assert "document_retrieved" in event_types
            # Check document_retrieved events have correct data
            doc_events = [e for e in events if e["type"] == "document_retrieved"]
            for de in doc_events:
                assert "index" in de["data"]
                assert "preview" in de["data"]
                assert "score" in de["data"]

    async def test_stream_iter_with_ingested_docs(self):
        """Test streaming iterator with actual documents, covering yield path."""
        from kumbukumbu_rag.rag_service import DocumentInput

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        await svc.ingest(
            [
                DocumentInput(id="d1", text="Content for streaming test.", metadata={}),
            ]
        )

        events = []
        emitter = RAGEventEmitter(writer=events.append)
        results = []
        async for r in stream_query_results_iter(svc, "content", k=3, emitter=emitter):
            results.append(r)

        event_types = [e["type"] for e in events]
        assert "retrieval_start" in event_types
        assert "documents_found" in event_types
        if results:
            assert "document_retrieved" in event_types
            # Each yielded result should have been emitted
            doc_events = [e for e in events if e["type"] == "document_retrieved"]
            assert len(doc_events) == len(results)

    async def test_stream_iter_no_emitter(self):
        """Test stream_query_results_iter with no emitter (default emitter)."""
        from kumbukumbu_rag.rag_service import DocumentInput

        config = RAGServiceConfig(
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=5),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        await svc.ingest(
            [
                DocumentInput(id="d1", text="Test document.", metadata={}),
            ]
        )

        results = []
        async for r in stream_query_results_iter(svc, "test", k=2):
            results.append(r)
        assert isinstance(results, list)


class TestRAGEventEmitterEdgeCases:
    def test_error_no_details(self):
        """Test error event with no details parameter."""
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.error("fail", "processing")
        assert events[0]["data"]["details"] == {}

    def test_document_retrieved_no_metadata(self):
        """Test document_retrieved with no metadata."""
        events = []
        emitter = RAGEventEmitter(writer=events.append)
        emitter.document_retrieved(0, "preview", score=0.5)
        assert events[0]["data"]["metadata"] == {}
        assert events[0]["data"]["score"] == 0.5
