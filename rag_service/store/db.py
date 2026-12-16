"""asyncpg connection pool with the pgvector codec registered on every connection."""

from __future__ import annotations

import asyncpg
from pgvector.asyncpg import register_vector

from ..config import Settings
from .schema import bootstrap


async def connect_and_bootstrap(settings: Settings) -> asyncpg.Pool:
    """Create the schema (needs a plain connection: the codec needs the extension), then the pool."""
    dsn = settings.database_url.get_secret_value()
    conn = await asyncpg.connect(dsn)
    try:
        await bootstrap(conn)
    finally:
        await conn.close()
    return await asyncpg.create_pool(dsn, min_size=settings.db_pool_min, max_size=settings.db_pool_max,
                                     init=register_vector, command_timeout=60)
