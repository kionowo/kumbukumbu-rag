"""Unit tests for multi-tenant isolation (ASMIS pattern).

Validates that all key RAG components enforce mandatory tenant_id and app_id.
"""

import pytest

from kumbukumbu_rag import (
    RAGService,
    RAGServiceConfig,
    VectorStoreBackend,
    VectorStoreConfig,
)


class _FakeEmbedding:
    @property
    def dims(self) -> int:
        return 1536

    async def embed(self, texts):
        return [[0.0] * 1536 for _ in texts]


class TestRAGServiceTenantIsolation:
    """Tenant isolation at the RAGService level."""

    def test_default_tenant_context(self):
        config = RAGServiceConfig()
        assert config.tenant_id == "default_tenant"
        assert config.app_id == "default_app"

    def test_custom_tenant_context(self):
        config = RAGServiceConfig(tenant_id="acme", app_id="chatbot")
        assert config.tenant_id == "acme"
        assert config.app_id == "chatbot"

    def test_empty_tenant_id_raises(self):
        config = RAGServiceConfig(tenant_id="", app_id="app")
        with pytest.raises(ValueError, match="Tenant ID and App ID are required"):
            RAGService(config, embedding_backend=_FakeEmbedding())

    def test_empty_app_id_raises(self):
        config = RAGServiceConfig(tenant_id="tenant", app_id="")
        with pytest.raises(ValueError, match="Tenant ID and App ID are required"):
            RAGService(config, embedding_backend=_FakeEmbedding())

    def test_tenant_propagated_to_service(self):
        config = RAGServiceConfig(
            tenant_id="acme",
            app_id="chatbot",
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=1536),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        assert svc.tenant_id == "acme"
        assert svc.app_id == "chatbot"

    def test_namespace_derived_from_tenant(self):
        config = RAGServiceConfig(
            tenant_id="acme",
            app_id="chatbot",
            vectorstore=VectorStoreConfig(backend=VectorStoreBackend.IN_MEMORY, dimension=1536),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        assert svc._vectorstore.config.namespace == "acme:chatbot"

    def test_explicit_namespace_preserved(self):
        config = RAGServiceConfig(
            tenant_id="acme",
            app_id="chatbot",
            vectorstore=VectorStoreConfig(
                backend=VectorStoreBackend.IN_MEMORY,
                dimension=1536,
                namespace="custom-ns",
            ),
        )
        svc = RAGService(config, embedding_backend=_FakeEmbedding())
        assert svc._vectorstore.config.namespace == "custom-ns"

    def test_vectorstore_config_tenant_fields(self):
        config = VectorStoreConfig(tenant_id="t1", app_id="a1")
        assert config.tenant_id == "t1"
        assert config.app_id == "a1"


class TestConfigurableRAGServiceTenantIsolation:
    """Tenant isolation at the configurable RAG service level."""

    def test_default_tenant(self):
        from kumbukumbu_rag.rag.pipeline import QualityMode
        from kumbukumbu_rag.rag.pipeline import RAGPipeline as CRAGService

        svc = CRAGService(llm_service=None, l1_retriever=None, quality_mode=QualityMode.NONE, enable_cache=False)
        assert svc.tenant_id == "default_tenant"
        assert svc.app_id == "default_app"

    def test_custom_tenant(self):
        from kumbukumbu_rag.rag.pipeline import QualityMode
        from kumbukumbu_rag.rag.pipeline import RAGPipeline as CRAGService

        svc = CRAGService(
            llm_service=None,
            l1_retriever=None,
            quality_mode=QualityMode.NONE,
            enable_cache=False,
            tenant_id="acme",
            app_id="chatbot",
        )
        assert svc.tenant_id == "acme"
        assert svc.app_id == "chatbot"

    def test_empty_tenant_raises(self):
        from kumbukumbu_rag.rag.pipeline import QualityMode
        from kumbukumbu_rag.rag.pipeline import RAGPipeline as CRAGService

        with pytest.raises(ValueError, match="Tenant ID and App ID are required"):
            CRAGService(
                llm_service=None,
                l1_retriever=None,
                quality_mode=QualityMode.NONE,
                enable_cache=False,
                tenant_id="",
                app_id="app",
            )


class TestEnterpriseCacheTenantIsolation:
    """Tenant isolation at the enterprise cache level."""

    def test_default_tenant(self, tmp_path):
        from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache

        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
        )
        assert cache.tenant_id == "default_tenant"
        assert cache.app_id == "default_app"

    def test_custom_tenant(self, tmp_path):
        from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache

        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
            tenant_id="acme",
            app_id="chatbot",
        )
        assert cache.tenant_id == "acme"
        assert cache.app_id == "chatbot"

    def test_empty_tenant_raises(self, tmp_path):
        from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache

        with pytest.raises(ValueError, match="Tenant ID and App ID are required"):
            EnterpriseCache(
                cache_dir=str(tmp_path / "cache"),
                tenant_id="",
                app_id="app",
            )

    def test_cache_keys_scoped_by_tenant(self, tmp_path):
        from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache

        cache = EnterpriseCache(
            cache_dir=str(tmp_path / "cache"),
            enable_disk_cache=False,
            enable_semantic_cache=False,
            tenant_id="acme",
            app_id="chatbot",
        )
        normalized = cache._normalize_query("hello world")
        assert "acme" in normalized
        assert "chatbot" in normalized


class TestEnterpriseCacheCrossTenantAndContextIsolation:
    """Regression tests for the cache-scoping bug.

    Two independent failure modes were possible before:
      1. A single global cache singleton served every tenant (the per-key
         tenant prefix used the SINGLETON's tenant — defaulting to
         ``default_tenant`` — instead of the caller's identity).
      2. The cache key was derived from the question alone, so requests
         differing on ``domain`` / ``use_multilingual`` / ``max_docs`` /
         ``max_tokens`` / ``quality_mode`` returned the same answer.
    """

    async def test_two_tenants_do_not_share_cached_responses(self, tmp_path):
        from kumbukumbu_rag.rag.enterprise_cache import build_enterprise_cache

        cache_a = build_enterprise_cache(tenant_id="acme", app_id="chatbot")
        cache_b = build_enterprise_cache(tenant_id="globex", app_id="chatbot")

        await cache_a.cache_query_response(
            "what is the policy?",
            {"answer": "ACME's policy"},
            ttl=60,
        )

        # Globex must NOT see Acme's cached answer for the same question.
        assert cache_b.get_cached_response("what is the policy?") is None
        # Acme still sees its own.
        hit = cache_a.get_cached_response("what is the policy?")
        assert hit is not None and hit["answer"] == "ACME's policy"

    async def test_different_settings_do_not_share_cached_responses(self):
        from kumbukumbu_rag.rag.enterprise_cache import build_enterprise_cache

        cache = build_enterprise_cache(tenant_id="acme", app_id="chatbot")

        ctx_legal = {
            "domain": "legal",
            "use_multilingual": True,
            "max_docs": 2,
            "max_tokens": 100,
            "quality_mode": "hybrid",
        }
        ctx_finance = {**ctx_legal, "domain": "finance"}
        ctx_more_docs = {**ctx_legal, "max_docs": 10}

        await cache.cache_query_response(
            "what is the policy?",
            {"answer": "legal answer"},
            ttl=60,
            context=ctx_legal,
        )

        # Same question, different domain → no shared cache entry.
        assert cache.get_cached_response("what is the policy?", context=ctx_finance) is None
        # Same question, different max_docs → no shared cache entry.
        assert cache.get_cached_response("what is the policy?", context=ctx_more_docs) is None
        # Same question, same context → hit.
        hit = cache.get_cached_response("what is the policy?", context=ctx_legal)
        assert hit is not None and hit["answer"] == "legal answer"
