"""What the cache keeps for one tenant is that tenant's alone, and stays within
its limits. Every cache here shares one directory, as they do by default."""

import asyncio
import os
import stat
import sys

import pytest

from kumbukumbu_rag.rag.enterprise_cache import EnterpriseCache


@pytest.fixture
def cache_of(tmp_path):
    return lambda tenant="acme", app="docs", **kw: EnterpriseCache(
        cache_dir=str(tmp_path / "cache"), tenant_id=tenant, app_id=app, **kw
    )


ANSWER = {"answer": "ours", "success": True}


@pytest.mark.parametrize("other", [("a:b", "c"), ("a", "b"), ("A", "b:c")])
async def test_another_scope_reads_nothing(cache_of, other):
    ours = cache_of("a", "b:c")
    await ours.cache_query_response("q", ANSWER)
    await ours.cache_embedding("q", [1.0])
    await ours.cache_llm_response("q", "ours", {})
    for kind in ("query", "embedding", "llm"):
        await ours.cache_batch([("k", "ours")], cache_type=kind)

    theirs = cache_of(*other)
    assert await theirs.get_cached_response_async("q") is None
    assert theirs.get_cached_embedding("q") is None
    assert theirs.get_cached_llm_response("q", {}) is None
    for kind in ("query", "embedding", "llm"):
        assert await theirs.get_cached_batch(["k"], cache_type=kind) == {"k": None}

    # And clearing theirs leaves ours, which a restart finds again.
    theirs.clear_cache()
    again = cache_of("a", "b:c")
    assert (await again.get_cached_response_async("q")) == ANSWER
    assert (await again.get_cached_batch(["k"], cache_type="llm")) == {"k": "ours"}


async def test_the_least_recently_used_goes_first(cache_of):
    cache = cache_of(max_memory_entries=2, enable_disk_cache=False)
    for q in ("one", "two"):
        await cache.cache_query_response(q, ANSWER)
    assert cache.get_cached_response("one")
    await cache.cache_query_response("three", ANSWER)
    assert cache.get_cached_response("one") and cache.get_cached_response("two") is None


async def test_reading_from_disk_does_not_outgrow_the_memory_limit(cache_of):
    writer = cache_of()
    for i in range(20):
        await writer.cache_query_response(f"q{i}", ANSWER)
        await writer.cache_embedding(f"q{i}", [1.0])
    reader = cache_of(max_memory_entries=5)
    for i in range(20):
        assert reader.get_cached_response(f"q{i}")
        assert reader.get_cached_embedding(f"q{i}")
    assert len(reader.query_cache) == len(reader.embedding_cache) == 5


async def test_what_is_given_back_is_a_copy(cache_of):
    cache = cache_of(enable_disk_cache=False)
    given = {"answer": ["a"]}
    await cache.cache_batch([("k", given)])
    given["answer"].append("b")
    (await cache.get_cached_batch(["k"]))["k"]["answer"].append("c")
    assert (await cache.get_cached_batch(["k"])) == {"k": {"answer": ["a"]}}
    await cache.cache_embedding("t", [1.0])
    cache.get_cached_embedding("t").append(2.0)
    assert cache.get_cached_embedding("t") == [1.0]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
async def test_only_the_owner_reads_the_files(cache_of):
    cache = cache_of()
    await cache.cache_query_response("q", ANSWER)
    (file,) = cache.cache_dir.glob("*.json")
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert stat.S_IMODE(cache.cache_dir.stat().st_mode) == 0o700


async def test_a_directory_that_cannot_be_made_leaves_the_cache_in_memory(tmp_path):
    (tmp_path / "file").write_text("", encoding="utf-8")
    cache = EnterpriseCache(cache_dir=os.path.join(tmp_path, "file", "cache"))
    await cache.cache_query_response("q", ANSWER)
    assert cache.get_cached_response("q") == ANSWER


async def test_a_caller_that_leaves_does_not_take_the_others_along(cache_of):
    class Slow:
        async def aembed_query(self, q):
            await asyncio.sleep(0.05)
            return [1.0]

    cache = cache_of(enable_disk_cache=False, embedder=Slow())
    leaves = asyncio.create_task(cache.get_cached_response_async("q"))
    await asyncio.sleep(0.01)
    stays = asyncio.create_task(cache.get_cached_response_async("q"))
    await asyncio.sleep(0.01)
    leaves.cancel()
    assert await stays is None
    with pytest.raises(asyncio.CancelledError):
        await leaves
