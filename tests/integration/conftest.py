"""Safety for the PostgreSQL tests: they DROP the rag_* tables, so they only run against a database
whose name contains "test" (created on the same server if missing). Never the real one."""

from __future__ import annotations

import asyncio
import os
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest


def pytest_configure(config):
    url = os.environ.get("RAG_TEST_DATABASE_URL")
    if not url:
        return
    parts = urlsplit(url)
    name = parts.path.lstrip("/")
    if "test" not in name:
        raise pytest.UsageError(f"RAG_TEST_DATABASE_URL must name a throwaway database containing 'test' "
                                f"(got {name!r}): the integration tests drop the rag_* tables")

    async def ensure() -> None:
        admin = await asyncpg.connect(urlunsplit(parts._replace(path="/postgres")))
        try:
            if not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", name):
                await admin.execute(f'CREATE DATABASE "{name}"')
        finally:
            await admin.close()

    asyncio.run(ensure())
