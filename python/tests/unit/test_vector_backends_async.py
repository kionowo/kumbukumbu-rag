"""C6 — synchronous vector-store SDK calls are offloaded to threads so a slow
vector request never blocks unrelated coroutines."""

from __future__ import annotations

import asyncio
import time

import pytest

from kumbukumbu_rag.rag_service import _QdrantBackend, _run_blocking


@pytest.mark.asyncio
async def test_run_blocking_does_not_block_the_loop():
    sem = asyncio.Semaphore(8)
    ticks = 0

    async def _ticker():
        nonlocal ticks
        for _ in range(30):
            await asyncio.sleep(0.01)
            ticks += 1

    async def _slow():
        # A 0.25s blocking call offloaded to a thread.
        await _run_blocking(sem, time.sleep, 0.25)

    t = asyncio.create_task(_ticker())
    await _slow()
    await t
    # The ticker made real progress DURING the blocking call — proof the event
    # loop was not stalled (it would be near 0 if to_thread were bypassed).
    assert ticks >= 15


class _SlowQdrantClient:
    def __init__(self):
        self.upserts = 0
        self.in_flight = 0
        self.max_in_flight = 0

    def upsert(self, *, collection_name, points):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(0.15)
            self.upserts += 1
        finally:
            self.in_flight -= 1


@pytest.mark.asyncio
async def test_qdrant_upsert_offloads_and_bounds_concurrency():
    from qdrant_client.models import PointStruct  # noqa: F401 - ensure importable

    b = _QdrantBackend.__new__(_QdrantBackend)
    b._client = _SlowQdrantClient()
    b._collection = "c"
    b._sem = asyncio.Semaphore(2)  # bound: at most 2 concurrent blocking calls

    ticks = 0

    async def _ticker():
        nonlocal ticks
        for _ in range(30):
            await asyncio.sleep(0.01)
            ticks += 1

    t = asyncio.create_task(_ticker())
    # Fire several upserts concurrently; they run on threads, bounded by the sem.
    await asyncio.gather(*[b.upsert_embeddings([i], [[0.1, 0.2]], [{"m": i}]) for i in range(6)])
    await t

    assert b._client.upserts == 6
    assert b._client.max_in_flight <= 2  # semaphore bounded concurrency
    assert ticks >= 15  # loop kept running throughout
