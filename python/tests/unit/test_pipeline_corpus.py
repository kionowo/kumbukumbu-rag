"""The pipeline answers from the corpus as it is, and from whole passages."""

import pytest

from kumbukumbu_rag import RAGService, RAGServiceConfig, VectorStoreConfig
from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache
from kumbukumbu_rag.rag.pipeline import QualityMode, RAGPipeline, _is_french


class _Embedding:
    dims = 2

    async def embed(self, texts):
        return [[1.0, float(len(t) % 5)] for t in texts]


class _Echo:
    """Answers with the prompt it is given."""

    def __init__(self, model="m1"):
        self.model = model
        self.asked = 0

    async def chat_completion(self, messages, **kwargs):
        self.asked += 1
        return messages[0]["content"]


def _service(tenant="acme", vectorstore=None):
    config = RAGServiceConfig(
        tenant_id=tenant,
        app_id="docs",
        vectorstore=vectorstore or VectorStoreConfig(dimension=2),
        chunking={"max_chunk_size": 800},
    )
    return RAGService(config, embedding_backend=_Embedding())


@pytest.fixture
def pipeline(tmp_path):
    def make(retriever, llm=None, **options):
        return RAGPipeline(
            llm_service=llm or _Echo(),
            l1_retriever=retriever,
            quality_mode=QualityMode.NONE,
            tenant_id="acme",
            app_id="docs",
            cache=EnterpriseCache(cache_dir=str(tmp_path / "cache"), tenant_id="acme", app_id="docs"),
            **options,
        )

    return make


async def test_an_answer_does_not_outlive_the_document_it_came_from(pipeline):
    rag = _service()
    pipe = pipeline(rag)
    await rag.ingest([{"id": "d", "text": "The code is 1234."}])
    assert "1234" in (await pipe.query("the code?"))["answer"]
    assert (await pipe.query("the code?"))["cache_hit"] is True

    await rag.ingest([{"id": "d", "text": "The code is 5678."}])
    answer = (await pipe.query("the code?"))["answer"]
    assert "5678" in answer and "1234" not in answer

    await rag.delete("d")
    assert "5678" not in (await pipe.query("the code?"))["answer"]


async def test_an_answer_made_during_a_change_is_not_kept(pipeline):
    rag = _service()

    class _Changing(_Echo):
        async def chat_completion(self, messages, **kwargs):
            await rag.ingest([{"id": "d", "text": "The code is 5678."}])
            return await super().chat_completion(messages)

    await rag.ingest([{"id": "d", "text": "The code is 1234."}])
    pipe = pipeline(rag, _Changing())
    assert "1234" in (await pipe.query("the code?"))["answer"]
    assert "5678" in (await pipe.query("the code?"))["answer"]


async def test_another_corpus_or_model_has_its_own_answers(pipeline):
    """They share the cache directory; an in-memory corpus after a restart is another."""
    first, second = _service(), _service()
    await first.ingest([{"id": "d", "text": "From the first."}])
    await second.ingest([{"id": "d", "text": "From the second."}])
    assert "first" in (await pipeline(first).query("where from?"))["answer"]
    assert "second" in (await pipeline(second).query("where from?"))["answer"]
    other_model = _Echo("m2")
    assert (await pipeline(first, other_model).query("where from?"))["cache_hit"] is False
    assert other_model.asked == 1


async def test_the_model_reads_the_whole_passage(pipeline):
    rag = _service()
    text = "Filler words here. " * 30 + "The answer is forty-two."
    await rag.ingest([{"id": "d", "text": text}])
    assert "forty-two" in (await pipeline(rag).query("the answer?"))["answer"]
    assert "forty-two" not in (await pipeline(rag, max_doc_chars=100).query("the answer?"))["answer"]


async def test_the_quality_of_one_answer_is_not_given_to_another():
    pipe = RAGPipeline(llm_service=None, quality_mode=QualityMode.HYBRID, enable_cache=False)
    start = "bread needs flour and water, as everyone knows well: "
    good = await pipe._perform_quality_check("bread flour", start + "good", [], "bread needs flour and water")
    again = await pipe._perform_quality_check("bread flour", start + "good", [], "bread needs flour and water")
    other = await pipe._perform_quality_check("bread flour", start + "x" * 900, [], "bread needs flour and water")
    assert (good["cached"], again["cached"], other["cached"]) == (False, True, False)
    assert other["quality_score"] < good["quality_score"]
    pipe.set_quality_mode(QualityMode.NONE)
    assert (await pipe._perform_quality_check("bread flour", start + "good", [], ""))["method"] == "none"


def test_a_cache_of_another_tenant_is_refused(tmp_path):
    cache = EnterpriseCache(cache_dir=str(tmp_path), tenant_id="other", app_id="docs")
    with pytest.raises(ValueError, match="another tenant"):
        RAGPipeline(llm_service=None, tenant_id="acme", app_id="docs", cache=cache)


def test_french_is_told_by_whole_words():
    assert _is_french("Quelle est la loi ?") and _is_french("qu'est-ce que c'est")
    assert not _is_french("how to exploit a sequel")


def test_services_built_from_one_configuration_do_not_share_it():
    shared = VectorStoreConfig(dimension=2)
    a, b = _service("a", shared), _service("b", shared)
    assert [s._vectorstore.config.namespace for s in (a, b)] == ["a:docs", "b:docs"]
    assert shared.namespace is None


def test_no_key_in_what_is_logged():
    config = RAGServiceConfig(
        embedding={"api_key": "sk-hidden"},
        vectorstore={"qdrant_api_key": "sk-hidden", "pinecone_api_key": "sk-hidden", "weaviate_api_key": "sk-hidden"},
    )
    assert "sk-hidden" not in f"{config!r} {config}"
    assert config.embedding.api_key == "sk-hidden"


async def test_metadata_json_cannot_hold_is_refused_not_dropped():
    with pytest.raises(Exception, match="JSON"):
        await _service().ingest([{"id": "d", "text": "Text.", "metadata": {"score": float("nan")}}])


async def test_k_is_at_least_one():
    rag = _service()
    with pytest.raises(ValueError, match="k must be"):
        await rag.query("q", k=0)


@pytest.mark.parametrize("strategy", ["fixed", "sentence", "paragraph", "semantic", "hierarchical"])
def test_without_the_extension_the_text_is_still_cut_as_written(strategy):
    from kumbukumbu_rag.rag_service import _FallbackChunker

    text = "It costs 3.14 euros. See www.example.com! " * 20 + "word " * 100 + "x" * 200
    chunks = [c.text for c in _FallbackChunker(strategy, 10, 60).chunk(text)]
    assert all(0 < len(c) <= 60 for c in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())
    if strategy != "fixed":
        assert chunks[0] == "It costs 3.14 euros. See www.example.com!"


async def test_the_fallback_store_ranks_by_its_metric():
    from kumbukumbu_rag.rag_service import _FallbackVectorStore

    for metric, first in (("cosine", 1), ("dot_product", 2), ("euclidean", 1)):
        store = _FallbackVectorStore(2, metric)
        await store.upsert(1, [1.0, 0.0], {"a": 1})
        await store.upsert(2, [5.0, 5.0], {"a": 1})
        await store.upsert(3, [1.0, 0.0], {"a": 2})
        assert [r.id for r in await store.search([1.0, 0.0], 5, {"a": 1})][0] == first
