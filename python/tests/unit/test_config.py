"""Unit tests for rag/config.py module."""

import os

import pytest

from kumbukumbu_rag.rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_DOMAINS,
    DOMAIN_CONFIG,
    EMBEDDING_MODEL_REGISTRY,
    RERANK_K,
    SEARCH_K,
    ensure_rag_directories,
    find_documents_in_legacy_paths,
    get_all_embedding_models,
    get_context_enrichment_config,
    get_documents_path,
    get_domain_config,
    get_embedding_model_for_domain,
    get_late_chunking_config,
    get_new_documents_path,
    get_rag_config,
    get_vectorstore_path,
    register_embedding_model,
)


class TestGetRagConfig:
    def test_defaults(self, clean_env):
        cfg = get_rag_config()
        assert cfg["k"] == 4
        assert cfg["quality_mode"] == "hybrid"
        assert cfg["enable_cache"] is True
        assert cfg["similarity_threshold"] == 0.85

    def test_custom_k(self, clean_env):
        os.environ["RAG_DEFAULT_K"] = "10"
        cfg = get_rag_config()
        assert cfg["k"] == 10

    def test_custom_quality_mode(self, clean_env):
        os.environ["RAG_QUALITY_MODE"] = "full"
        cfg = get_rag_config()
        assert cfg["quality_mode"] == "full"

    def test_cache_disabled(self, clean_env):
        os.environ["RAG_ENABLE_CACHE"] = "false"
        cfg = get_rag_config()
        assert cfg["enable_cache"] is False

    def test_invalid_similarity_threshold(self, clean_env):
        os.environ["RAG_SEMANTIC_SIMILARITY_THRESHOLD"] = "not_a_number"
        cfg = get_rag_config()
        assert cfg["similarity_threshold"] == 0.85  # fallback

    def test_custom_similarity_threshold(self, clean_env):
        os.environ["RAG_SEMANTIC_SIMILARITY_THRESHOLD"] = "0.75"
        cfg = get_rag_config()
        assert cfg["similarity_threshold"] == 0.75


class TestContextEnrichmentConfig:
    def test_default_disabled(self, clean_env):
        cfg = get_context_enrichment_config()
        assert cfg["enabled"] is False

    def test_enabled(self, clean_env):
        os.environ["RAG_ENABLE_CONTEXT_ENRICHMENT"] = "true"
        cfg = get_context_enrichment_config()
        assert cfg["enabled"] is True


class TestLateChunkingConfig:
    def test_defaults(self, clean_env):
        cfg = get_late_chunking_config()
        assert cfg["pooling"] == "mean"
        assert cfg["sentence_context_window"] == 1

    def test_custom_pooling(self, clean_env):
        os.environ["RAG_LATE_CHUNKING_POOLING"] = "max"
        cfg = get_late_chunking_config()
        assert cfg["pooling"] == "max"

    def test_attn_pooling(self, clean_env):
        os.environ["RAG_LATE_CHUNKING_POOLING"] = "attn"
        cfg = get_late_chunking_config()
        assert cfg["pooling"] == "attn"

    def test_invalid_pooling_fallback(self, clean_env):
        os.environ["RAG_LATE_CHUNKING_POOLING"] = "invalid"
        cfg = get_late_chunking_config()
        assert cfg["pooling"] == "mean"

    def test_custom_context_window(self, clean_env):
        os.environ["RAG_SENTENCE_CONTEXT_WINDOW"] = "3"
        cfg = get_late_chunking_config()
        assert cfg["sentence_context_window"] == 3

    def test_invalid_context_window(self, clean_env):
        os.environ["RAG_SENTENCE_CONTEXT_WINDOW"] = "not_int"
        cfg = get_late_chunking_config()
        assert cfg["sentence_context_window"] == 1

    def test_negative_context_window(self, clean_env):
        os.environ["RAG_SENTENCE_CONTEXT_WINDOW"] = "-5"
        cfg = get_late_chunking_config()
        assert cfg["sentence_context_window"] == 0


class TestEmbeddingModelRegistry:
    def setup_method(self):
        EMBEDDING_MODEL_REGISTRY.clear()

    def test_register_and_get(self):
        register_embedding_model("legal", "sentence-transformers/all-mpnet-base-v2")
        assert get_embedding_model_for_domain("legal") == "sentence-transformers/all-mpnet-base-v2"

    def test_case_insensitive(self):
        register_embedding_model("LEGAL", "model-a")
        assert get_embedding_model_for_domain("legal") == "model-a"

    def test_fallback_default(self):
        result = get_embedding_model_for_domain("unknown_domain")
        assert result == "sentence-transformers/all-MiniLM-L6-v2"

    def test_empty_domain_returns_default(self):
        result = get_embedding_model_for_domain("")
        assert result == "sentence-transformers/all-MiniLM-L6-v2"

    def test_register_empty_domain_raises(self):
        with pytest.raises(ValueError, match="domain is required"):
            register_embedding_model("", "model")

    def test_get_all(self):
        register_embedding_model("a", "model-a")
        register_embedding_model("b", "model-b")
        all_models = get_all_embedding_models()
        assert "a" in all_models
        assert "b" in all_models
        assert len(all_models) == 2


class TestDomainConfig:
    def test_known_domain(self):
        cfg = get_domain_config("framework")
        assert "CHUNK_SIZE" in cfg

    def test_unknown_domain_defaults(self):
        cfg = get_domain_config("unknown_domain")
        assert cfg["CHUNK_SIZE"] == CHUNK_SIZE
        assert cfg["CHUNK_OVERLAP"] == CHUNK_OVERLAP
        assert cfg["SEARCH_K"] == SEARCH_K
        assert cfg["RERANK_K"] == RERANK_K


class TestPaths:
    def test_vectorstore_path(self):
        path = get_vectorstore_path("legal")
        assert "vectorstore_legal" in path

    def test_new_documents_path(self):
        path = get_new_documents_path("legal")
        assert "legal" in path

    def test_ensure_rag_directories(self, tmp_path, monkeypatch):
        # `ensure_rag_directories` and `get_documents_path` both resolve
        # the RAG data path lazily via ``get_rag_data_path`` on the source
        # module. The cleanest override is the ``RAG_DATA_PATH`` env var,
        # which that getter reads on every call.
        monkeypatch.setenv("RAG_DATA_PATH", str(tmp_path / "rag"))
        result = ensure_rag_directories()
        assert result is True
        assert (tmp_path / "rag" / "documents").exists()
        assert (tmp_path / "rag" / "processed").exists()
        assert (tmp_path / "rag" / "vectorstore").exists()
        assert (tmp_path / "rag" / "cache").exists()

    def test_get_documents_path(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAG_DATA_PATH", str(tmp_path / "rag"))
        path = get_documents_path()
        assert "documents" in path

    def test_find_documents_in_legacy_paths(self):
        result = find_documents_in_legacy_paths()
        assert isinstance(result, list)


class TestConstants:
    def test_default_domains(self):
        assert isinstance(DEFAULT_DOMAINS, list)
        assert "framework" in DEFAULT_DOMAINS

    def test_domain_config_dict(self):
        assert isinstance(DOMAIN_CONFIG, dict)
