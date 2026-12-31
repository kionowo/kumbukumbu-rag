"""Unit tests for context_enrichment.py module."""

from kumbukumbu_rag.query_context_compressor import ContextCompressionConfig, ContextCompressor
from kumbukumbu_rag.rag_service import QueryResult


class TestContextCompressionConfig:
    def test_defaults(self):
        config = ContextCompressionConfig()
        assert config.enabled is False
        assert config.max_chunks == 10

    def test_custom(self):
        config = ContextCompressionConfig(enabled=True, max_chunks=5)
        assert config.enabled is True
        assert config.max_chunks == 5


class TestContextCompressor:
    def _make_results(self, texts):
        return [QueryResult(document_id=f"d{i}", chunk_id=f"c{i}", text=t, score=0.9) for i, t in enumerate(texts)]

    async def test_compress_empty(self):
        compressor = ContextCompressor()
        result = await compressor.compress_from_results("query", [])
        assert result == ""

    async def test_compress_disabled(self):
        compressor = ContextCompressor(config=ContextCompressionConfig(enabled=False))
        results = self._make_results(["text1", "text2"])
        output = await compressor.compress_from_results("query", results)
        assert "text1" in output
        assert "text2" in output

    async def test_compress_no_llm(self):
        compressor = ContextCompressor(config=ContextCompressionConfig(enabled=True))
        results = self._make_results(["chunk1", "chunk2"])
        output = await compressor.compress_from_results("query", results)
        assert "chunk1" in output

    async def test_compress_with_generate_response_llm(self):
        class _MockLLM:
            async def generate_response(self, prompt):
                return "compressed context"

        compressor = ContextCompressor(
            config=ContextCompressionConfig(enabled=True),
            llm_service=_MockLLM(),
        )
        results = self._make_results(["chunk1"])
        output = await compressor.compress_from_results("query", results)
        assert output == "compressed context"

    async def test_compress_with_chat_completion_llm(self):
        class _MockLLM:
            async def chat_completion(self, messages):
                return "chat compressed"

        compressor = ContextCompressor(
            config=ContextCompressionConfig(enabled=True),
            llm_service=_MockLLM(),
        )
        results = self._make_results(["chunk1"])
        output = await compressor.compress_from_results("query", results)
        assert output == "chat compressed"

    async def test_compress_max_chunks(self):
        compressor = ContextCompressor(config=ContextCompressionConfig(enabled=False, max_chunks=2))
        results = self._make_results(["t1", "t2", "t3", "t4"])
        output = await compressor.compress_from_results("query", results)
        # Only first 2 chunks
        assert "t1" in output
        assert "t2" in output
        assert "t3" not in output

    def test_build_prompt(self):
        results = [
            QueryResult(document_id="d1", chunk_id="c1", text="chunk text", score=0.9),
        ]
        prompt = ContextCompressor._build_prompt("my query", results)
        assert "my query" in prompt
        assert "chunk text" in prompt
        assert "QUERY:" in prompt
        assert "CHUNKS:" in prompt


async def test_an_empty_summary_leaves_the_passages():
    from types import SimpleNamespace

    from kumbukumbu_rag.query_context_compressor import ContextCompressionConfig, ContextCompressor

    class _Silent:
        async def generate_response(self, prompt):
            return " "

    compressor = ContextCompressor(config=ContextCompressionConfig(enabled=True), llm_service=_Silent())
    results = [SimpleNamespace(text="one"), SimpleNamespace(text="two")]
    assert await compressor.compress_from_results("q", results) == "one\n\ntwo"
