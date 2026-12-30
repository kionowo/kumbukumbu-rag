"""Unit tests for rag/streaming.py module (RAG submodule)."""

from unittest.mock import MagicMock

from kumbukumbu_rag.rag.streaming import RAGEventEmitter, RAGStreamEvent


class TestRAGStreamEvent:
    def test_creation(self):
        event = RAGStreamEvent("test_event", {"key": "value"})
        assert event.event_type == "test_event"
        assert event.data == {"key": "value"}
        assert event.timestamp is not None

    def test_to_dict(self):
        event = RAGStreamEvent("retrieval_start", {"query": "test"})
        d = event.to_dict()
        assert d["type"] == "retrieval_start"
        assert d["data"]["query"] == "test"
        assert "timestamp" in d

    def test_custom_timestamp(self):
        from datetime import datetime, timezone

        ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
        event = RAGStreamEvent("test", {}, timestamp=ts)
        assert event.timestamp == ts


class TestRAGEventEmitter:
    def test_init_no_writer(self):
        emitter = RAGEventEmitter()
        assert emitter.writer is None
        assert emitter.events_emitted == 0

    def test_emit_no_writer(self):
        emitter = RAGEventEmitter()
        emitter.emit("test", {"data": 1})
        assert emitter.events_emitted == 0  # No writer, nothing emitted

    def test_emit_with_writer(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.emit("test_event", {"key": "value"})
        assert emitter.events_emitted == 1
        writer.assert_called_once()
        call_arg = writer.call_args[0][0]
        assert call_arg["type"] == "test_event"

    def test_emit_writer_error(self):
        writer = MagicMock(side_effect=RuntimeError("write fail"))
        emitter = RAGEventEmitter(writer=writer)
        emitter.emit("test", {})  # Should not raise
        assert emitter.events_emitted == 0

    def test_retrieval_start(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.retrieval_start("test query", "semantic")
        assert emitter.events_emitted == 1
        data = writer.call_args[0][0]["data"]
        assert data["query"] == "test query"
        assert data["search_type"] == "semantic"

    def test_documents_found(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.documents_found(5, "test query")
        data = writer.call_args[0][0]["data"]
        assert data["count"] == 5

    def test_document_retrieved(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.document_retrieved(0, "preview text", score=0.95, metadata={"source": "test"})
        data = writer.call_args[0][0]["data"]
        assert data["index"] == 0
        assert data["score"] == 0.95

    def test_document_retrieved_long_preview(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.document_retrieved(0, "x" * 500)
        data = writer.call_args[0][0]["data"]
        assert len(data["preview"]) <= 200

    def test_reflection_start(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.reflection_start(3)
        data = writer.call_args[0][0]["data"]
        assert data["document_count"] == 3

    def test_reflection_result(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.reflection_result(True, "Need more info")
        data = writer.call_args[0][0]["data"]
        assert data["need_more_info"] is True

    def test_generation_start(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.generation_start(2, "test query")
        data = writer.call_args[0][0]["data"]
        assert data["document_count"] == 2

    def test_generation_token(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.generation_token("hello", 5)
        data = writer.call_args[0][0]["data"]
        assert data["token"] == "hello"
        assert data["total_tokens"] == 5

    def test_generation_complete(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.generation_complete("Full answer here", 25)
        data = writer.call_args[0][0]["data"]
        assert data["answer_length"] == len("Full answer here")
        assert data["token_count"] == 25

    def test_error(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.error("Something failed", "retrieval", {"code": 500})
        data = writer.call_args[0][0]["data"]
        assert data["message"] == "Something failed"
        assert data["stage"] == "retrieval"
        assert data["details"]["code"] == 500

    def test_warning(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.warning("Slow query", "retrieval")
        data = writer.call_args[0][0]["data"]
        assert data["message"] == "Slow query"

    def test_metrics(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.metrics({"total_time_ms": 150, "doc_count": 3})
        data = writer.call_args[0][0]["data"]
        assert data["total_time_ms"] == 150

    def test_multiple_events(self):
        writer = MagicMock()
        emitter = RAGEventEmitter(writer=writer)
        emitter.retrieval_start("q")
        emitter.documents_found(3, "q")
        emitter.generation_complete("answer", 10)
        assert emitter.events_emitted == 3
