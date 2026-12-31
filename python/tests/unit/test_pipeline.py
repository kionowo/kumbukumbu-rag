"""Unit tests for rag/pipeline.py module (L2 enterprise RAG pipeline)."""

from unittest.mock import MagicMock

import pytest

from kumbukumbu_rag.rag.pipeline import QualityMode, RAGPipeline, RetrievalMode, _normalize_docs, _parse_quality_score


class _MockLLM:
    async def chat_completion(self, messages, **kwargs):
        return "This is a test answer about law 1 and power."


class _MockRetriever:
    """Mock satisfying the L1 Retriever Protocol (single async retrieve)."""

    async def retrieve(self, query, *, k=5, filters=None):
        from kumbukumbu_rag.rag.types import RetrievedChunk

        return [
            RetrievedChunk(
                id="chunk-1",
                text="Law 1: Never outshine the master.",
                score=0.95,
                metadata={"source": "test"},
            )
        ]


class TestQualityMode:
    def test_values(self):
        assert QualityMode.NONE.value == "none"
        assert QualityMode.HYBRID.value == "hybrid"
        assert QualityMode.FULL.value == "full"


class TestRetrievalMode:
    def test_values(self):
        assert RetrievalMode.STANDARD.value == "standard"
        assert RetrievalMode.GRAPH.value == "graph"
        assert RetrievalMode.HYBRID.value == "hybrid"


class TestRAGPipelineInit:
    def test_default_init(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        assert svc.quality_mode == QualityMode.NONE
        assert svc.enable_cache is False
        assert svc.query_count == 0

    def test_string_quality_mode(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode="hybrid",
            enable_cache=False,
        )
        assert svc.quality_mode == QualityMode.HYBRID

    def test_invalid_string_quality_mode(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode="invalid",
            enable_cache=False,
        )
        assert svc.quality_mode == QualityMode.HYBRID  # fallback

    def test_string_retrieval_mode(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
            retrieval_mode="graph",
        )
        assert svc.retrieval_mode == RetrievalMode.GRAPH

    def test_invalid_retrieval_mode(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
            retrieval_mode="invalid",
        )
        assert svc.retrieval_mode == RetrievalMode.STANDARD

    def test_none_quality_mode(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=None,
            enable_cache=False,
        )
        assert svc.quality_mode == QualityMode.HYBRID


class TestRAGPipelineQualityMethods:
    def test_set_quality_mode(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        svc.set_quality_mode(QualityMode.FULL)
        assert svc.quality_mode == QualityMode.FULL

    def test_get_slow_queries_empty(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        assert svc.get_slow_queries() == []

    def test_record_slow_query(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        svc._record_slow_query("test query", 5.0)  # 5 seconds > threshold
        assert len(svc.slow_queries) == 1

    def test_record_fast_query_not_tracked(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        svc._record_slow_query("test query", 0.1)  # 100ms < threshold
        assert len(svc.slow_queries) == 0


class TestRAGPipelinePerformance:
    def test_get_performance_stats(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        stats = svc.get_performance_stats()
        assert stats["total_queries"] == 0
        assert stats["quality_mode"] == "none"
        assert stats["service_type"] == "configurable_rag"


class TestRAGPipelineQualityCheck:
    async def test_quality_check_none_mode(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        result = await svc._perform_quality_check("q", "answer", [], "docs")
        assert result["quality_score"] == 1.0
        assert result["method"] == "none"

    async def test_quality_check_hybrid_mode(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=None,
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        result = await svc._perform_quality_check(
            "what is law 1", "Law 1 is about power and mastery", [], "law 1 power master"
        )
        assert "quality_score" in result
        assert result["method"] == "hybrid"

    async def test_quality_check_caching(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        await svc._perform_quality_check("q", "a" * 100, [], "docs text")
        result2 = await svc._perform_quality_check("q", "a" * 100, [], "docs text")
        assert result2.get("cached") is True


class TestRAGPipelineQuery:
    async def test_query_no_llm(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert result["query_id"] == 1

    async def test_query_error_handling(self):
        class _BadRetriever:
            async def retrieve(self, query, *, k=5, filters=None):
                raise RuntimeError("retriever error")

        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=_BadRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        result = await svc.query("test", use_multilingual=False)
        assert result["success"] is False
        assert "error" in result


class TestRAGPipelineBatchQuery:
    async def test_batch_query(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        results = await svc.batch_query(
            ["q1", "q2"],
            use_multilingual=False,
            max_docs=1,
        )
        assert len(results) == 2

    async def test_batch_query_with_error(self):
        class _BadRetriever:
            async def retrieve(self, query, *, k=5, filters=None):
                raise RuntimeError("fail")

        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=_BadRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        results = await svc.batch_query(["q1"], use_multilingual=False)
        assert len(results) == 1


class TestRAGPipelineConcurrentQueryIds:
    """Under concurrent execution each query must own a stable, distinct
    query_id captured at entry, not re-read from the shared aggregate counter
    after awaits. Uses staggered retriever delays so completion order is
    deliberately shuffled relative to start order."""

    @pytest.mark.asyncio
    async def test_concurrent_batch_ids_distinct_and_mapped(self, monkeypatch):
        import asyncio

        from kumbukumbu_rag.rag.types import RetrievedChunk

        # Allow every question to run concurrently so the counter is genuinely
        # shared/mutated across all in-flight awaits.
        monkeypatch.setenv("KUMBUKUMBU_RAG_BATCH_CONCURRENCY", "16")
        monkeypatch.setenv("KUMBUKUMBU_RAG_BATCH_MAX", "100")

        class _StaggeredRetriever:
            """Sleeps a per-question duration so the LATER-started queries
            finish FIRST — if the id were re-read after this await, ids would
            collide / be misattributed."""

            async def retrieve(self, query, *, k=5, filters=None):
                # question format "q{n}" → invert n into the delay so the
                # completion order reverses the start order.
                n = int(query[1:])
                await asyncio.sleep(0.005 * (10 - n))
                return [
                    RetrievedChunk(
                        id=f"chunk-{n}",
                        text=f"Doc for {query}.",
                        score=0.9,
                        metadata={"source": "test", "q": query},
                    )
                ]

        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=_StaggeredRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )

        questions = [f"q{i}" for i in range(10)]
        results = await svc.batch_query(questions, use_multilingual=False, max_docs=1)

        assert len(results) == 10
        assert all(r["success"] for r in results)

        # Every id is distinct.
        ids = [r["query_id"] for r in results]
        assert len(set(ids)) == len(ids)

        # Each id maps back to its ORIGINATING question. batch_query preserves
        # input order, so result[i] must be the answer to questions[i], and its
        # id must be the entry-order id (1-based, monotonic with start order).
        id_to_question = {}
        for i, r in enumerate(results):
            assert r["question"] == questions[i]
            qid = r["query_id"]
            assert qid not in id_to_question, "duplicate id across questions"
            id_to_question[qid] = r["question"]

        # ids are assigned at entry in start order → q0..q9 map to 1..10.
        assert id_to_question == {i + 1: f"q{i}" for i in range(10)}
        assert svc.query_count == 10


class TestRAGPipelineClearCache:
    def test_clear_cache_no_cache(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        # Should not raise
        svc.clear_cache()


class TestRAGPipelineFullQualityCheck:
    async def test_quality_check_full_mode(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=None,
            quality_mode=QualityMode.FULL,
            enable_cache=False,
        )
        result = await svc._perform_quality_check("what is law 1", "Law 1 is about power", [], "law 1 power master")
        assert "quality_score" in result
        assert result["method"] == "full_llm"

    async def test_quality_check_full_mode_french(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=None,
            quality_mode=QualityMode.FULL,
            enable_cache=False,
        )
        result = await svc._perform_quality_check(
            "quelle est la loi 1", "La loi 1 concerne le pouvoir", [], "loi 1 pouvoir"
        )
        assert "quality_score" in result

    async def test_quality_check_full_mode_error(self):
        class _FailLLM:
            async def chat_completion(self, messages, **kwargs):
                raise RuntimeError("LLM down")

        svc = RAGPipeline(
            llm_service=_FailLLM(),
            l1_retriever=None,
            quality_mode=QualityMode.FULL,
            enable_cache=False,
        )
        result = await svc._perform_quality_check("q", "a", [], "docs")
        assert result["method"] == "full_llm_failed"
        assert result["quality_score"] == 0.5

    async def test_quality_check_hybrid_low_quality(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=None,
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        # Short answer with no keyword overlap = low quality
        result = await svc._perform_quality_check(
            "quantum physics theory", "x", [], "completely different topic about cooking"
        )
        assert result["quality_score"] < 0.6


class TestRAGPipelineQueryWithLLM:
    async def test_query_with_llm(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert "answer" in result

    async def test_query_with_quality_check(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True

    async def test_query_tracks_count(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        await svc.query("q1", use_multilingual=False)
        await svc.query("q2", use_multilingual=False)
        assert svc.query_count == 2

    async def test_slow_query_limit(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        for i in range(105):
            svc._record_slow_query(f"query {i}", 5.0)
        assert len(svc.slow_queries) == 100

    async def test_get_slow_queries_with_limit(self):
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        for i in range(20):
            svc._record_slow_query(f"query {i}", 5.0)
        assert len(svc.get_slow_queries(5)) == 5


class TestRAGPipelineTenantInit:
    def test_empty_tenant_raises(self):
        with pytest.raises(ValueError, match="Tenant ID and App ID"):
            RAGPipeline(
                llm_service=None,
                l1_retriever=None,
                quality_mode=QualityMode.NONE,
                enable_cache=False,
                tenant_id="",
                app_id="app",
            )

    def test_empty_app_raises(self):
        with pytest.raises(ValueError, match="Tenant ID and App ID"):
            RAGPipeline(
                llm_service=None,
                l1_retriever=None,
                quality_mode=QualityMode.NONE,
                enable_cache=False,
                tenant_id="tenant",
                app_id="",
            )


class TestRAGPipelineQueryAux:
    """Tests for cache + domain plumbing.

    The earlier ``TestRAGPipelineQueryWithMultilingual`` class has been
    removed: ``use_multilingual=True`` was a LangChain-track feature
    (``get_relevant_documents`` with cross-language query expansion)
    that no longer exists on the Protocol-only retrieval path. The
    flag is still accepted for source compatibility but is a no-op
    on this code path.
    """

    async def test_query_with_cache_enabled(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        svc.cache.clear_cache("all")  # ensure no stale data
        import uuid

        unique_q = f"unique query {uuid.uuid4().hex}"
        result = await svc.query(unique_q, use_multilingual=False, max_docs=1)
        assert result["success"] is True
        # Cache may or may not hit due to semantic similarity; just verify it ran
        assert "cache_hit" in result

    @pytest.mark.asyncio
    async def test_query_cache_hit(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        # Manually seed cache under the SAME composite key the query path
        # builds, so the lookup is a deterministic in-memory hit (not
        # dependent on leftover on-disk cache state).
        seed_context = {
            "domain": None,
            "use_multilingual": False,
            "max_docs": 2,
            "max_tokens": 100,
            "quality_mode": svc.quality_mode.value,
            "max_doc_chars": svc.max_doc_chars,
        }
        await svc.cache.cache_query_response(
            "what is law 1",
            {"answer": "cached", "success": True},
            context=seed_context,
        )
        result = await svc.query("what is law 1", use_multilingual=False)
        assert result["cache_hit"] is True

    async def test_query_with_domain(self):
        # Domain is propagated as a ``filters={"domain": …}`` kwarg
        # to the Retriever. The Protocol-shape mock receives it and
        # returns its canned RetrievedChunk list.
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        result = await svc.query("test", use_multilingual=False, domain="law")
        assert result["success"] is True

    @pytest.mark.asyncio
    async def test_query_llm_cache_hit(self):
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        # Seed LLM cache
        prompt_key = "Q: what is law 1\nDocs: 1. Law 1: Never outshine the master.\nA:"
        await svc.cache.cache_llm_response(prompt_key, "cached llm answer", {"max_tokens": 100, "temperature": 0.1})
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True


class TestRAGPipelineQualityChecks:
    @pytest.mark.asyncio
    async def test_hybrid_quality_check(self):
        """Test quality check with HYBRID mode."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert "quality_score" in result
        assert "reflection_status" in result
        assert "confidence" in result

    @pytest.mark.asyncio
    async def test_full_quality_check(self):
        """Test quality check with FULL mode (LLM reflection)."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.FULL,
            enable_cache=False,
        )
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert "quality_score" in result

    @pytest.mark.asyncio
    async def test_full_quality_check_french(self):
        """Test FULL quality check with French question."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.FULL,
            enable_cache=False,
        )
        result = await svc.query("quelle est la loi 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True

    @pytest.mark.asyncio
    async def test_batch_query(self):
        """Test batch_query method."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        results = await svc.batch_query(["law 1", "law 2"], use_multilingual=False)
        assert len(results) == 2
        assert all(r["success"] for r in results)

    @pytest.mark.asyncio
    async def test_batch_query_with_error(self):
        """Test batch_query handles individual query failures."""

        class _FailRetriever:
            async def retrieve(self, query, *, k=5, filters=None):
                raise RuntimeError("search failed")

        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_FailRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        results = await svc.batch_query(["law 1"], use_multilingual=False)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_cache_warming_with_cache(self):
        """Test _warm_common_queries_async runs without error when cache is enabled."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        # Ensure warm_cache thread pool finishes
        await svc._warm_common_queries_async()
        assert svc.cache is not None

    @pytest.mark.asyncio
    async def test_hybrid_low_quality_triggers_llm_check(self):
        """Test HYBRID mode with low quality triggers LLM check."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        # Query with no keyword overlap to trigger low quality path
        result = await svc.query("xyzzy something unrelated", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert "quality_score" in result

    @pytest.mark.asyncio
    async def test_hybrid_high_quality(self):
        """Test HYBRID quality check yields high quality when keywords match well."""

        # LLM returns answer with ALL query keywords + many doc keywords
        class _HighMatchLLM:
            async def chat_completion(self, messages, **kwargs):
                # 50+ chars, contains query keywords and doc keywords
                return (
                    "The law about never outshining the master means you should always power down "
                    "and never outshine the master in all situations"
                )

        class _HighMatchRetriever:
            async def retrieve(self, query, *, k=5, filters=None):
                from kumbukumbu_rag.rag.types import RetrievedChunk

                return [
                    RetrievedChunk(
                        id="1",
                        text="Law 1: Never outshine the master power law.",
                        score=0.9,
                        metadata={"source": "test"},
                    )
                ]

        svc = RAGPipeline(
            llm_service=_HighMatchLLM(),
            l1_retriever=_HighMatchRetriever(),
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        result = await svc.query("law never outshine master power", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert result["confidence"] == "high"
        assert result["reflection_status"] == "high_quality"

    @pytest.mark.asyncio
    async def test_hybrid_acceptable_quality(self):
        """Test HYBRID quality check yields acceptable quality (0.4 <= score < 0.6)."""

        class _MediumMatchLLM:
            async def chat_completion(self, messages, **kwargs):
                # answer contains 1/3 query keywords + reasonable length → score ~0.4-0.5
                return (
                    "The master said something in a very long answer that spans more than fifty "
                    "characters but is still reasonable in length"
                )

        class _MediumRetriever:
            async def retrieve(self, query, *, k=5, filters=None):
                from kumbukumbu_rag.rag.types import RetrievedChunk

                return [RetrievedChunk(id="1", text="xyz abc.", score=0.5, metadata={"source": "test"})]

        svc = RAGPipeline(
            llm_service=_MediumMatchLLM(),
            l1_retriever=_MediumRetriever(),
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        # 3 keywords, answer contains "master" (1/3 = 0.33), no doc matches, reasonable length
        # score = 0.33 * 0.4 + 0 + 0.2 = 0.333 → low quality. Let me use 2 matches:
        # query "master said power" → answer has "master" and "said" (2/3 = 0.67)
        # score = 0.67 * 0.4 + 0 + 0.2 = 0.467 → acceptable!
        result = await svc.query("master said power", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert result["reflection_status"] == "acceptable_quality"
        assert result["confidence"] == "medium"

    @pytest.mark.asyncio
    async def test_full_quality_parses_score(self):
        """Test FULL quality check parsing score from LLM reflection."""

        class _FullReflectionLLM:
            call_count = 0

            async def chat_completion(self, messages, **kwargs):
                self.call_count += 1
                if self.call_count == 1:
                    # First call: answer generation
                    return "The law says never outshine the master power"
                else:
                    # Second call: reflection
                    return "Quality: 8/10\nConfidence: élevée\nThe answer correctly references the law."

        svc = RAGPipeline(
            llm_service=_FullReflectionLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.FULL,
            enable_cache=False,
        )
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert "quality_score" in result

    @pytest.mark.asyncio
    async def test_clear_cache_with_cache_enabled(self):
        """Test clear_cache when cache is enabled."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        svc.clear_cache("all")
        # No error

    @pytest.mark.asyncio
    async def test_performance_stats_with_cache(self):
        """Test get_performance_stats includes cache stats when cache enabled."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        stats = svc.get_performance_stats()
        assert "cache_performance" in stats

    @pytest.mark.asyncio
    async def test_query_stores_llm_response_in_cache(self):
        """Test that query caches LLM response when cache is enabled."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        svc.cache.clear_cache("all")
        import uuid

        q = f"unique_{uuid.uuid4().hex[:8]}"
        result = await svc.query(q, use_multilingual=False, max_docs=1)
        assert result["success"] is True


class TestRAGPipelineLLMCacheHit:
    @pytest.mark.asyncio
    async def test_llm_cache_hit_exact_prompt(self):
        """Test LLM cache hit path (covers lines 459-461)."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
        )
        svc.cache.clear_cache("all")
        # First query to populate cache
        result1 = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result1["success"] is True
        # Second identical query should hit LLM cache
        result2 = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result2["success"] is True
        # Either full cache hit or LLM cache hit
        assert result2.get("cache_hit") is True or result2.get("llm_cache_hit") is True


class TestRAGPipelineHybridLLMCheckYes:
    @pytest.mark.asyncio
    async def test_hybrid_llm_check_returns_yes(self):
        """Test HYBRID quality check when LLM says 'yes' (covers line 201)."""

        class _YesLLM:
            call_count = 0

            async def chat_completion(self, messages, **kwargs):
                self.call_count += 1
                if self.call_count == 1:
                    return "x"  # Short, no keyword overlap → low quality → triggers LLM check
                else:
                    return "yes"  # LLM check says "yes" → confidence = "medium"

        svc = RAGPipeline(
            llm_service=_YesLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        # Use keywords that won't match the answer "x"
        result = await svc.query("quantum physics theory", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        # The LLM check returning "yes" should set confidence to "medium"
        assert result.get("confidence") == "medium"


class TestRAGPipelineCacheTrim:
    @pytest.mark.asyncio
    async def test_quality_check_cache_trim(self):
        """Test quality check cache trimming when > 1000 entries (covers lines 224-226)."""
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.HYBRID,
            enable_cache=False,
        )
        # Fill quality_check_cache beyond 1000 entries
        for i in range(1010):
            svc.quality_check_cache[f"key_{i}:answer"] = {"quality_score": 0.5}
        # Now run a quality check that will add one more entry and trigger trim
        result = await svc._perform_quality_check("trim test question", "a" * 100, [], "some docs")
        assert result["method"] == "hybrid"
        # Cache should be trimmed to ~500
        assert len(svc.quality_check_cache) <= 501


class TestRAGPipelineFullQualityScoreParsing:
    @pytest.mark.asyncio
    async def test_full_quality_acceptable_score(self):
        """Test FULL quality check medium confidence + acceptable score (covers lines 285, 293)."""

        class _MediumReflectionLLM:
            call_count = 0

            async def chat_completion(self, messages, **kwargs):
                self.call_count += 1
                if self.call_count == 1:
                    return "The law says something about mastery and power."
                else:
                    # Score 5/10 = 0.5 (acceptable, not high), confidence "medium"
                    return "Score: 5\nConfidence: medium\nThe answer is somewhat relevant."

        svc = RAGPipeline(
            llm_service=_MediumReflectionLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.FULL,
            enable_cache=False,
        )
        result = await svc.query("what is law 1", use_multilingual=False, max_docs=1)
        assert result["success"] is True
        assert result["confidence"] == "medium"
        assert result["reflection_status"] == "acceptable_quality"


class TestRAGPipelineBatchQueryException:
    @pytest.mark.asyncio
    async def test_batch_query_with_real_exception(self):
        """Test batch_query when query() itself raises (covers lines 361-362)."""
        from unittest.mock import patch

        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        # Patch query to raise on certain inputs
        original_query = svc.query

        async def _patched_query(question, **kwargs):
            if question == "crash":
                raise RuntimeError("unexpected crash")
            return await original_query(question, **kwargs)

        with patch.object(svc, "query", side_effect=_patched_query):
            results = await svc.batch_query(["law 1", "crash"], use_multilingual=False)
        assert len(results) == 2
        # First should succeed, second should be error
        assert results[0]["success"] is True
        assert results[1]["success"] is False
        assert "unexpected crash" in results[1]["error"]


class TestRAGPipelineWarmCacheAsync:
    @pytest.mark.asyncio
    async def test_warm_common_queries_error(self):
        """Test _warm_common_queries_async error handling (covers lines 112-113)."""

        # Supply warm_queries so _warm_common_queries_async actually reaches
        # the warm_cache call (it is a no-op when warm_queries is empty),
        # genuinely exercising the error-handling branch.
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=True,
            warm_queries=["test query"],
        )
        svc.cache.warm_cache = MagicMock(side_effect=RuntimeError("warm fail"))
        # Should not raise - error is caught
        await svc._warm_common_queries_async()

    @pytest.mark.asyncio
    async def test_warm_common_queries_no_cache(self):
        """Test _warm_common_queries_async when cache is None (covers line 108)."""
        svc = RAGPipeline(
            llm_service=_MockLLM(),
            l1_retriever=_MockRetriever(),
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        svc.cache = None
        await svc._warm_common_queries_async()


# ---------------------------------------------------------------------------
# Review-round regressions: quality-score parsing, batch bounds, doc shape
# ---------------------------------------------------------------------------


class TestParseQualityScore:
    """The score must come from the anchored Score/Évaluation field, not
    a substring scan that reads '8/10' as a perfect 10."""

    def test_english_fraction_is_numerator_not_ten(self):
        # The old substring scan matched "10" inside "8/10" → 1.0. Correct: 0.8.
        assert _parse_quality_score("Score: 8/10\nConfidence: high") == pytest.approx(0.8)

    def test_french_fraction(self):
        assert _parse_quality_score("Évaluation: 8/10\nConfiance: élevée") == pytest.approx(0.8)

    def test_perfect_score(self):
        assert _parse_quality_score("Score: 10/10") == pytest.approx(1.0)

    def test_zero_score(self):
        assert _parse_quality_score("Score: 0/10") == pytest.approx(0.0)

    def test_bare_number_on_ten_scale(self):
        assert _parse_quality_score("Score: 7") == pytest.approx(0.7)

    def test_unrelated_numbers_without_label_return_none(self):
        # A response that mentions numbers but has no Score/Évaluation field.
        assert _parse_quality_score("The 48 laws mention power 10 times.") is None

    def test_out_of_range_returns_none(self):
        assert _parse_quality_score("Score: 47") is None

    def test_empty_returns_none(self):
        assert _parse_quality_score("") is None


class TestNormalizeDocs:
    """`retrieved_docs` must be JSON-safe dicts so memory-cache and
    disk-cache hits carry the identical shape."""

    def test_object_docs_become_dicts(self):
        class _Doc:
            def __init__(self, text, md):
                self.page_content = text
                self.metadata = md

        out = _normalize_docs([_Doc("hello", {"source": "a"})])
        assert out == [{"content": "hello", "metadata": {"source": "a"}}]
        import json

        json.dumps(out)  # must be JSON-serializable

    def test_dict_docs_passthrough(self):
        out = _normalize_docs([{"content": "x", "metadata": {"k": 1}}])
        assert out == [{"content": "x", "metadata": {"k": 1}}]

    def test_text_attr_and_missing_metadata(self):
        class _Chunk:
            text = "body"
            metadata = None

        out = _normalize_docs([_Chunk()])
        assert out == [{"content": "body", "metadata": {}}]


class TestBatchQueryBounds:
    """`batch_query` must cap concurrency and reject oversized batches."""

    @pytest.mark.asyncio
    async def test_rejects_oversized_batch(self, monkeypatch):
        monkeypatch.setenv("KUMBUKUMBU_RAG_BATCH_MAX", "3")
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )
        with pytest.raises(ValueError):
            await svc.batch_query(["q"] * 4)

    @pytest.mark.asyncio
    async def test_concurrency_is_bounded(self, monkeypatch):
        monkeypatch.setenv("KUMBUKUMBU_RAG_BATCH_CONCURRENCY", "2")
        monkeypatch.setenv("KUMBUKUMBU_RAG_BATCH_MAX", "100")
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )

        import asyncio

        state = {"live": 0, "peak": 0}

        async def _fake_query(question, **kwargs):
            state["live"] += 1
            state["peak"] = max(state["peak"], state["live"])
            await asyncio.sleep(0.02)
            state["live"] -= 1
            return {"success": True, "question": question}

        svc.query = _fake_query
        results = await svc.batch_query([f"q{i}" for i in range(8)])
        assert len(results) == 8
        assert state["peak"] <= 2

    @pytest.mark.asyncio
    async def test_preserves_order_and_per_item_errors(self, monkeypatch):
        monkeypatch.setenv("KUMBUKUMBU_RAG_BATCH_CONCURRENCY", "4")
        svc = RAGPipeline(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
        )

        async def _fake_query(question, **kwargs):
            if question == "boom":
                raise RuntimeError("kaboom")
            return {"success": True, "question": question}

        svc.query = _fake_query
        results = await svc.batch_query(["a", "boom", "c"])
        assert results[0]["question"] == "a" and results[0]["success"] is True
        assert results[1]["success"] is False and "kaboom" in results[1]["error"]
        assert results[2]["question"] == "c" and results[2]["success"] is True
