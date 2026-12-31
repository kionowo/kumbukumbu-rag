"""Unit tests for rag/checkpointing.py module."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

try:
    from kumbukumbu_rag.rag import checkpointing
    from kumbukumbu_rag.rag.checkpointing import CheckpointManager

    _IMPORT_OK = True
except ImportError:
    _IMPORT_OK = False

pytestmark = pytest.mark.skipif(not _IMPORT_OK, reason="psycopg_pool not installed")

# No default connection string exists anymore — callers must provide one.
_TEST_URI = "postgresql://test:5432/db"


class TestCheckpointManagerInit:
    def test_missing_uri_raises(self):
        # No db_uri and no POSTGRES_URI env → explicit failure (no default).
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="POSTGRES_URI"):
                CheckpointManager()

    def test_custom_uri(self):
        cm = CheckpointManager(db_uri="postgresql://custom:5432/test")
        assert cm.db_uri == "postgresql://custom:5432/test"

    def test_custom_pool_settings(self):
        cm = CheckpointManager(db_uri=_TEST_URI, pool_size=5, max_overflow=10, timeout=15.0)
        assert cm.pool_size == 5
        assert cm.max_overflow == 10
        assert cm.timeout == 15.0

    def test_env_var_uri(self):
        with patch.dict("os.environ", {"POSTGRES_URI": "postgresql://env:5432/db"}):
            cm = CheckpointManager()
            assert cm.db_uri == "postgresql://env:5432/db"


class TestCheckpointManagerCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_no_pool(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        await cm.cleanup()
        assert cm._initialized is False
        assert cm.pool is None
        assert cm.checkpointer is None

    @pytest.mark.asyncio
    async def test_cleanup_with_pool(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        mock_pool = AsyncMock()
        cm.pool = mock_pool
        cm._initialized = True
        cm.checkpointer = MagicMock()
        await cm.cleanup()
        mock_pool.close.assert_called_once()
        assert cm._initialized is False

    @pytest.mark.asyncio
    async def test_cleanup_pool_error(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        cm.pool = AsyncMock()
        cm.pool.close.side_effect = RuntimeError("close error")
        cm._initialized = True
        await cm.cleanup()
        assert cm._initialized is False


class TestCheckpointManagerHealthCheck:
    @pytest.mark.asyncio
    async def test_health_no_pool(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        result = await cm.health_check()
        assert result["status"] == "unhealthy"

    @pytest.mark.asyncio
    async def test_health_with_pool(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        cm.pool = MagicMock()
        cm._initialized = True
        cm.pool.get_stats.return_value = {"pool_available": 3, "pool_size": 10}
        result = await cm.health_check()
        assert result["status"] == "healthy"
        # psycopg's "available" are the idle ones.
        assert (result["connections_used"], result["connections_available"]) == (7, 3)

    @pytest.mark.asyncio
    async def test_health_pool_error(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        cm.pool = MagicMock()
        cm.pool.get_stats.side_effect = RuntimeError("stats error")
        result = await cm.health_check()
        assert result["status"] == "unhealthy"


class TestCheckpointManagerGetCheckpointer:
    @pytest.mark.asyncio
    async def test_no_checkpointer_raises(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        cm._initialized = True
        cm.checkpointer = None
        with pytest.raises(RuntimeError, match="not initialized"):
            async with cm.get_checkpointer():
                pass

    @pytest.mark.asyncio
    async def test_yields_checkpointer(self):
        cm = CheckpointManager(db_uri=_TEST_URI)
        cm._initialized = True
        cm.checkpointer = MagicMock()
        async with cm.get_checkpointer() as cp:
            assert cp is cm.checkpointer


class TestTheSharedManager:
    """`get_checkpoint_manager` — the process-wide instance."""

    def test_it_is_built_once(self, monkeypatch):
        monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@localhost:5432/test_db")
        checkpointing._checkpoint_manager = None

        assert checkpointing.get_checkpoint_manager() is checkpointing.get_checkpoint_manager()

    def test_it_refuses_to_invent_a_connection_string(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        checkpointing._checkpoint_manager = None

        with pytest.raises(ValueError, match="POSTGRES_URI"):
            checkpointing.get_checkpoint_manager()
