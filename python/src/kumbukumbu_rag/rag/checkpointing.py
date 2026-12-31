"""
PostgreSQL checkpointing for LangGraph RAG workflows.

This module provides persistent state management using PostgreSQL,
enabling conversation resumption, state inspection, and debugging.

Features:
- Async PostgreSQL connection pooling with psycopg
- Automatic schema setup and migration
- Thread-safe checkpoint management
- Connection health monitoring
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages PostgreSQL checkpointing for LangGraph workflows."""

    def __init__(
        self,
        db_uri: Optional[str] = None,
        pool_size: int = 10,
        max_overflow: int = 20,
        timeout: float = 30.0,
    ):
        """
        Initialize checkpoint manager with connection pooling.

        Args:
            db_uri: PostgreSQL connection string (defaults to env var POSTGRES_URI)
            pool_size: Base connection pool size
            max_overflow: Maximum additional connections
            timeout: Connection timeout in seconds
        """
        uri = db_uri or os.getenv("POSTGRES_URI")
        if not uri:
            raise ValueError(
                "POSTGRES_URI is required: pass db_uri explicitly or set the "
                "POSTGRES_URI environment variable. There is no default "
                "connection string."
            )
        self.db_uri: str = uri
        self.pool_size = pool_size
        self.max_overflow = max_overflow
        self.timeout = timeout
        self.pool: Optional[AsyncConnectionPool[AsyncConnection[DictRow]]] = None
        self.checkpointer: Optional[AsyncPostgresSaver] = None
        self._initialized = False
        self._initializing = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize connection pool and checkpointer."""
        # Two callers at once would each open a pool, and one would be lost.
        async with self._initializing:
            await self._initialize()

    async def _initialize(self) -> None:
        if self._initialized:
            logger.debug("CheckpointManager already initialized")
            return

        try:
            # Create async connection pool. The saver needs each connection in
            # autocommit, with dict rows and no prepared statements (LangGraph's
            # own setup): with psycopg's defaults it read rows as tuples and
            # its schema setup ran inside a transaction nothing committed.
            self.pool = AsyncConnectionPool(
                conninfo=self.db_uri,
                min_size=self.pool_size,
                max_size=self.pool_size + self.max_overflow,
                timeout=self.timeout,
                open=False,  # Don't open immediately
                connection_class=AsyncConnection[DictRow],
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            )

            # Open the pool
            await self.pool.open(wait=True)  # pragma: no cover - requires live Postgres
            logger.info(f"✅ Connection pool opened: {self.pool_size} connections")  # pragma: no cover

            # Bind the checkpointer to the POOL, not a single leased connection.
            # The previous code did ``async with self.pool.connection() as conn:
            # AsyncPostgresSaver(conn)`` and kept the saver past the ``with``
            # block — so the borrowed connection was returned to the pool while
            # the saver still held it, and later operations reused a connection
            # the pool considered free (concurrent cross-use / corruption).
            # AsyncPostgresSaver accepts a pool and acquires/releases a
            # connection per operation, which is the correct ownership lifetime.
            self.checkpointer = AsyncPostgresSaver(self.pool)  # pragma: no cover
            await self.checkpointer.setup()  # pragma: no cover
            logger.info("✅ PostgreSQL checkpointer initialized and schema created")  # pragma: no cover

            self._initialized = True  # pragma: no cover

        except Exception as e:
            logger.error(f"❌ Failed to initialize checkpointer: {e}")
            await self.cleanup()
            raise

    async def cleanup(self) -> None:
        """Cleanup resources."""
        if self.pool:
            try:
                await self.pool.close()
                logger.info("✅ Connection pool closed")
            except Exception as e:
                logger.error(f"Error closing pool: {e}")

        self._initialized = False
        self.pool = None
        self.checkpointer = None

    @asynccontextmanager
    async def get_checkpointer(self):
        """
        Get checkpointer instance for use in graph compilation.

        Usage:
            async with checkpoint_manager.get_checkpointer() as checkpointer:
                graph = workflow.compile(checkpointer=checkpointer)
        """
        if not self._initialized:
            await self.initialize()

        if not self.checkpointer:
            raise RuntimeError("Checkpointer not initialized")

        try:
            yield self.checkpointer
        except Exception as e:
            logger.error(f"Error using checkpointer: {e}")
            raise

    async def health_check(self) -> dict:
        """
        Check connection pool health.

        Returns:
            Dict with health status and metrics
        """
        if not self.pool:
            return {"status": "unhealthy", "reason": "Pool not initialized"}

        try:
            # Get pool statistics
            stats = self.pool.get_stats()

            return {
                "status": "healthy",
                "pool_size": self.pool_size,
                "connections_used": stats.get("pool_size", 0) - stats.get("pool_available", 0),
                "connections_available": stats.get("pool_available", 0),
                "initialized": self._initialized,
            }
        except Exception as e:
            return {"status": "unhealthy", "reason": str(e)}


#: The process-wide manager.
_checkpoint_manager: Optional[CheckpointManager] = None


def get_checkpoint_manager() -> CheckpointManager:
    """The shared checkpoint manager, built on first use.

    Raises:
        ValueError: when neither `db_uri` nor `$POSTGRES_URI` says where to
            connect. There is no default.
    """
    global _checkpoint_manager
    if _checkpoint_manager is None:
        _checkpoint_manager = CheckpointManager()
    return _checkpoint_manager
