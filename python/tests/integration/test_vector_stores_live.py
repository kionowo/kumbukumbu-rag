"""One contract, every vector store: what RAGService promises holds on each.

In memory it always runs. The others run against a real service, named by:

- ``KUMBUKUMBU_RAG_QDRANT_HTTP_URL``: ``docker run -p 6333:6333 qdrant/qdrant``
- ``KUMBUKUMBU_RAG_WEAVIATE_URL`` (and ``KUMBUKUMBU_RAG_WEAVIATE_GRPC_URL``)
- ``PINECONE_CONTROLLER_HOST``: Pinecone Local, or ``PINECONE_API_KEY`` for the cloud
"""

import asyncio
import json
import os
import sys
import urllib.request
import uuid

import pytest

from kumbukumbu_rag import RAGService, RAGServiceConfig, VectorStoreConfig, rag_service

WORDS = "alpha beta gamma delta old new shared secret one two three four".split()


class WordEmbedding:
    """One dimension per known word, and one that is never zero."""

    dims = len(WORDS) + 1

    def __init__(self):
        self.fail_on_call = None
        self.calls = 0

    async def embed(self, texts):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise OSError("the network is gone")
        return [[0.1] + [float(t.lower().count(w)) for w in WORDS] for t in texts]


def _forget_fakes():
    """Other modules leave stand-ins for these clients in ``sys.modules``."""
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in ("qdrant_client", "weaviate", "pinecone"):
            if name.split(".")[0] == name and getattr(module, "__file__", None) is None:
                for other in [n for n in sys.modules if n.split(".")[0] == name]:
                    del sys.modules[other]


def _pinecone_api(path, body=None):
    """By hand: Pinecone Local neither reads nor writes what the latest client does."""
    request = urllib.request.Request(
        os.environ.get("PINECONE_CONTROLLER_HOST", "https://api.pinecone.io") + path,
        headers={
            "Api-Key": os.environ.get("PINECONE_API_KEY", "pclocal"),
            "Content-Type": "application/json",
            "X-Pinecone-API-Version": "2025-01",
        },
        data=json.dumps(body).encode() if body else None,
    )
    with urllib.request.urlopen(request, timeout=30) as answer:
        return json.load(answer)


def _pinecone_index_host(name):
    return _pinecone_api(f"/indexes/{name}")["host"].removeprefix("http://")


def _store_config(backend, metric):
    name = f"Contract{uuid.uuid4().hex[:10]}"
    if backend == "in_memory":
        return dict(backend=backend, metric=metric)
    if backend == "qdrant":
        url = os.environ.get("KUMBUKUMBU_RAG_QDRANT_HTTP_URL") or pytest.skip("no Qdrant")
        return dict(backend=backend, metric=metric, qdrant_url=url, qdrant_collection=name)
    if backend == "weaviate":
        url = os.environ.get("KUMBUKUMBU_RAG_WEAVIATE_URL") or pytest.skip("no Weaviate")
        grpc = os.environ.get("KUMBUKUMBU_RAG_WEAVIATE_GRPC_URL")
        return dict(backend=backend, metric=metric, weaviate_url=url, weaviate_grpc_url=grpc, class_name=name)
    if not (os.environ.get("PINECONE_CONTROLLER_HOST") or os.environ.get("PINECONE_API_KEY")):
        pytest.skip("no Pinecone")
    key = os.environ.get("PINECONE_API_KEY", "pclocal")
    index = name.lower()
    _pinecone_api(
        "/indexes",
        {
            "name": index,
            "dimension": WordEmbedding.dims,
            "metric": "dotproduct" if metric == "dot_product" else metric,
            "spec": {"serverless": {"cloud": "aws", "region": "us-east-1"}},
        },
    )
    return dict(backend=backend, metric=metric, index_name=index, pinecone_api_key=key)


@pytest.fixture(params=["in_memory", "qdrant", "weaviate", "pinecone"])
def service(request, monkeypatch):
    """Makes services on one store, for the tenants and settings asked for."""
    _forget_fakes()
    if request.param == "pinecone" and os.environ.get("PINECONE_CONTROLLER_HOST", "").startswith("http://"):
        from pinecone import Pinecone

        # The client takes every index for an https one; Pinecone Local's are not.
        by_host = Pinecone.Index
        monkeypatch.setattr(
            Pinecone, "Index", lambda self, name: by_host(self, host=f"http://{_pinecone_index_host(name)}")
        )
    adapters = {}

    def make(tenant="acme", app="docs", metric="cosine", embedding=None, **settings):
        if metric not in adapters:
            config = VectorStoreConfig(dimension=WordEmbedding.dims, **_store_config(request.param, metric))
            adapters[metric] = rag_service.VectorStoreAdapter(config)
        config = RAGServiceConfig(
            tenant_id=tenant,
            app_id=app,
            vectorstore=VectorStoreConfig(dimension=WordEmbedding.dims),
            chunking=settings or {"min_chunk_size": 5, "max_chunk_size": 40, "overlap": 0},
        )
        return RAGService(config, embedding_backend=embedding or WordEmbedding(), vectorstore_adapter=adapters[metric])

    yield make
    for adapter in adapters.values():
        asyncio.run(adapter.close())


async def _texts(service, query, k=50, **kwargs):
    return [r.text for r in await service.query(query, k=k, **kwargs)]


async def _settles(check, seconds=10.0):
    """Qdrant and Pinecone apply a cleanup a moment after they accept it."""
    deadline = asyncio.get_running_loop().time() + seconds
    while not await check():
        assert asyncio.get_running_loop().time() < deadline, "never settled"
        await asyncio.sleep(0.05)


async def test_a_replaced_document_leaves_nothing_behind(service):
    rag = service()
    await rag.ingest([{"id": "d", "text": "Old secret alpha. Old secret beta. Old secret gamma."}])
    await rag.ingest([{"id": "d", "text": "New delta."}])

    async def only_new():
        return await _texts(rag, "old secret") == ["New delta."]

    await _settles(only_new)


async def test_a_deleted_or_emptied_document_is_not_found(service):
    rag = service()
    await rag.ingest([{"id": i, "text": f"Alpha {i}."} for i in ("one", "one-two", "three")])

    async def all_there():
        return len(await _texts(rag, "alpha")) == 3

    await _settles(all_there)
    await rag.delete("one")
    await rag.ingest([{"id": "three", "text": "  "}])

    async def one_left():
        # "one-two" holds "one" as a word: it is another document all the same.
        return await _texts(rag, "alpha") == ["Alpha one-two."]

    await _settles(one_left)
    await rag.delete("never there")


async def test_tenants_see_and_delete_only_their_own(service):
    ours, theirs = service("acme"), service("acme corp")
    twins = [service("a", "b:c"), service("a:b", "c")]
    for i, rag in enumerate([ours, theirs, *twins]):
        await rag.ingest([{"id": "shared", "text": f"Shared {WORDS[i]}.", "metadata": {"tenant_id": "acme"}}])
    for i, rag in enumerate([ours, theirs, *twins]):

        async def its_own(rag=rag, i=i):
            return await _texts(rag, "shared") == [f"Shared {WORDS[i]}."]

        await _settles(its_own)
    await ours.delete("shared")

    async def gone():
        return await _texts(ours, "shared") == []

    await _settles(gone)
    assert await _texts(theirs, "shared") == ["Shared beta."]


async def test_a_failure_keeps_the_version_in_place(service, monkeypatch):
    monkeypatch.setenv("KUMBUKUMBU_RAG_INGEST_EMBED_BATCH", "1")
    embedding = WordEmbedding()
    rag = service(embedding=embedding)
    first = "Old alpha beta gamma delta one. Old two three four alpha beta. Old gamma."
    await rag.ingest([{"id": "d", "text": first}])

    async def whole():
        return " ".join(sorted(await _texts(rag, "old"))) == " ".join(sorted(before))

    before = [c.text for c in rag._processor._chunker.chunk(first)]
    assert len(before) >= 2
    await _settles(whole)

    # Another text, then the very same one, whose chunks are written over
    # themselves: the network goes after the first chunk.
    for text in ("New one two three four. New alpha beta gamma delta. New one.", first):
        embedding.fail_on_call = embedding.calls + 2
        with pytest.raises(OSError):
            await rag.ingest([{"id": "d", "text": text}])
        await _settles(whole)

    # And a caller that gives up.
    async def stuck(texts):
        if embedding.calls >= limit:
            await asyncio.sleep(60)
        return await WordEmbedding.embed(embedding, texts)

    limit = embedding.calls + 1
    monkeypatch.setattr(embedding, "embed", stuck)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            rag.ingest([{"id": "d", "text": "New one two three four. New alpha beta gamma delta. New one."}]), 3
        )
    monkeypatch.undo()
    await _settles(whole)


async def test_filters_are_applied_before_the_cut(service):
    rag = service()
    near = [{"id": f"n{i}", "text": "Alpha alpha alpha.", "metadata": {"kind": "near", "n": i}} for i in range(30)]
    far = {
        "id": "far",
        "text": "Beta alpha.",
        "metadata": {"kind": "far away", "n": 99, "ok": True, "x.y": 1.5, "nested": {"a": [1, None]}, "none": None},
    }
    await rag.ingest([*near, far])
    for filters in ({"kind": "far away"}, {"n": 99}, {"n": 99.0, "ok": True}, {"x.y": 1.5}):

        async def found(filters=filters):
            return await _texts(rag, "alpha", k=1, filters=filters) == ["Beta alpha."]

        await _settles(found)
    assert await _texts(rag, "alpha", filters={"kind": "far"}) == []
    assert await _texts(rag, "alpha", filters={"tenant_id": "someone else"}) == []

    metadata = (await rag.query("beta", k=1, filters={"n": 99}))[0].metadata
    assert {k: metadata[k] for k in far["metadata"]} == far["metadata"]
    assert (metadata["document_id"], metadata["chunk_index"], metadata["total_chunks"]) == ("far", 0, 1)


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "dot_product"])
async def test_the_nearest_comes_first_with_the_same_score_everywhere(service, metric):
    rag = service(metric=metric)
    await rag.ingest(
        [{"id": "far", "text": "Beta beta."}, {"id": "near", "text": "Alpha."}, {"id": "mid", "text": "Alpha beta."}]
    )
    expected = {
        # Against [0.1, alpha=1].
        "cosine": [1.0, 0.7089, 0.00496],
        "euclidean": [0.0, -1.0, -(5**0.5)],
        "dot_product": [1.01, 1.01, 0.01],
    }[metric]

    async def three():
        return len(await rag.query("alpha", k=5)) == 3

    await _settles(three)
    results = await rag.query("alpha", k=5)
    assert [r.score for r in results] == pytest.approx(expected, abs=2e-3)
    assert results[-1].document_id == "far"


async def test_two_ingests_of_a_document_at_once_leave_one_version(service):
    rag = service()
    for _ in range(3):
        await asyncio.gather(*(rag.ingest([{"id": "d", "text": f"Alpha {w}."}]) for w in WORDS[:4]))

        async def one():
            return len(await _texts(rag, "alpha")) == 1

        await _settles(one)


async def test_more_chunks_than_a_batch(service):
    rag = service(min_chunk_size=5, max_chunk_size=12, overlap=0)
    text = " ".join(f"Alpha {i}." for i in range(250))
    await rag.ingest([{"id": "long", "text": text}])

    async def all_of_them():
        return len(await _texts(rag, "alpha", k=400)) == 250

    await _settles(all_of_them, 30)
    await rag.delete("long")

    async def none():
        return await _texts(rag, "alpha", k=400) == []

    await _settles(none, 30)
