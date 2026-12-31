"""The checkpointer must be bound to the POOL (pool-aware ownership), not
to a single connection leased from the pool and retained after it is returned."""

from __future__ import annotations

import asyncio

import pytest

from kumbukumbu_rag.rag import checkpointing as cp


class _FakePool:
    def __init__(self, **kwargs):
        self.opened = False
        self.leased = 0  # times a connection was borrowed via .connection()

    async def open(self, wait=True):
        self.opened = True

    def connection(self):
        # If the fixed code borrows a connection to construct the saver, this
        # counter would go up — the test asserts it stays zero.
        self.leased += 1

        class _Ctx:
            async def __aenter__(self_inner):
                return object()

            async def __aexit__(self_inner, *exc):
                return False

        return _Ctx()

    async def close(self):
        pass


class _FakeSaver:
    def __init__(self, conn):
        self.conn = conn  # what the saver was bound to

    async def setup(self):
        pass


@pytest.mark.asyncio
async def test_checkpointer_bound_to_pool_not_leased_connection(monkeypatch):
    created = {}

    def _pool_factory(**kwargs):
        created["pool"] = _FakePool(**kwargs)
        return created["pool"]

    monkeypatch.setattr(cp, "AsyncConnectionPool", _pool_factory)
    monkeypatch.setattr(cp, "AsyncPostgresSaver", _FakeSaver)

    mgr = cp.CheckpointManager(db_uri="postgresql://x/y", pool_size=2)
    await mgr.initialize()

    pool = created["pool"]
    # The saver is bound to the POOL object itself (pool-aware), so it acquires
    # and releases a connection per operation.
    assert mgr.checkpointer.conn is pool
    # It did NOT borrow a connection at construction time and retain it.
    assert pool.leased == 0


async def test_two_callers_at_once_open_one_pool(monkeypatch):
    pools = []

    class _SlowPool(_FakePool):
        async def open(self, wait=True):
            await asyncio.sleep(0.01)

    monkeypatch.setattr(cp, "AsyncConnectionPool", lambda **kw: pools.append(_SlowPool(**kw)) or pools[-1])
    monkeypatch.setattr(cp, "AsyncPostgresSaver", _FakeSaver)
    mgr = cp.CheckpointManager(db_uri="postgresql://x/y", pool_size=2)
    await asyncio.gather(mgr.initialize(), mgr.initialize())
    assert len(pools) == 1
