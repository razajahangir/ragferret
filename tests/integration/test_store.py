"""PostgreSQL + pgvector integration tests. Set RAG_TEST_DATABASE_URL to run them (the database
is wiped: use a throwaway one)."""

from __future__ import annotations

import asyncio
import os

import asyncpg
import pytest

from rag_service.chunking.sentence_packer import SentencePackingChunker
from rag_service.chunking.tokens import ApproxTokenCounter
from rag_service.config import Settings
from rag_service.ingest import Ingestor, ModelMismatch
from rag_service.parsing.registry import ParserRegistry
from rag_service.store.db import connect_and_bootstrap
from rag_service.store.repository import CollectionExists, InvalidFtsLanguage, PostgresStore
from tests.conftest import FakeEmbedder

URL = os.environ.get("RAG_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="RAG_TEST_DATABASE_URL not set")

DOC = "# Horario\n\nAbrimos de lunes a viernes. Cerramos los domingos.\n\n# Precios\n\nLa consulta cuesta 50 euros."


async def fresh_store() -> PostgresStore:
    conn = await asyncpg.connect(URL)
    await conn.execute("DROP TABLE IF EXISTS rag_chunks, rag_documents, rag_collections CASCADE")
    await conn.close()
    pool = await connect_and_bootstrap(Settings(database_url=URL))
    return PostgresStore(pool)


def run(coro_fn):
    """Run one async test body on its own event loop (asyncpg pools are loop-bound)."""
    return asyncio.run(coro_fn())


async def count(store: PostgresStore, table: str) -> int:
    async with store.pool.acquire() as conn:
        return await conn.fetchval(f"SELECT count(*) FROM {table}")


def test_bootstrap_is_idempotent_and_creates_hnsw_index():
    async def body():
        store = await fresh_store()
        await connect_and_bootstrap(Settings(database_url=URL))  # second run: no error
        coll = await store.create_collection("kb", "fake/bow", 64, "spanish")
        async with store.pool.acquire() as conn:
            idx = await conn.fetchval("SELECT indexdef FROM pg_indexes WHERE indexname = $1",
                                      f"rag_chunks_hnsw_c{coll.id}")
        assert "hnsw" in idx and "vector(64)" in idx and f"collection_id = {coll.id}" in idx
        with pytest.raises(CollectionExists):
            await store.create_collection("kb", "fake/bow", 64, "simple")
        with pytest.raises(InvalidFtsLanguage):
            await store.create_collection("kb2", "fake/bow", 64, "klingon")
        assert (await store.get_collection("kb")).fts_config == "spanish"
        assert await store.delete_collection("kb")
        async with store.pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM pg_indexes WHERE indexname LIKE 'rag_chunks_hnsw_c%'") == 0
        await store.pool.close()
    run(body)


def test_duplicate_replace_delete_roundtrip():
    async def body():
        store = await fresh_store()
        emb = FakeEmbedder()
        ing = Ingestor(store, ParserRegistry.for_backend("basic"), SentencePackingChunker(ApproxTokenCounter()), emb)
        coll = await store.create_collection("kb", emb.model_id, emb.dim, "simple")

        first = await ing.ingest(coll, "kb.md", DOC.encode(), "text/markdown")
        assert first.status == "created" and await count(store, "rag_chunks") == 2

        dup = await ing.ingest(coll, "other-name.md", DOC.encode())
        assert (dup.status, dup.document_id) == ("duplicate", first.document_id)
        assert await count(store, "rag_documents") == 1 and await count(store, "rag_chunks") == 2

        new = await ing.ingest(coll, "kb.md", (DOC + "\n\nAceptamos tarjeta.").encode())
        assert new.status == "replaced"
        docs = await store.list_documents(coll.id)
        assert [d.id for d in docs] == [new.document_id] and await count(store, "rag_documents") == 1

        listed = await store.list_collections()
        assert (listed[0].document_count, listed[0].chunk_count) == (1, new.chunk_count)

        # vectors and full-text column are stored
        async with store.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT vector_dims(embedding) AS d, fts::text AS f FROM rag_chunks "
                                      "WHERE heading = 'Precios'")
        assert row["d"] == 64 and "'precios'" in row["f"] and "'consulta'" in row["f"]

        assert await store.delete_document(coll.id, new.document_id)
        assert await count(store, "rag_chunks") == 0
        assert not await store.delete_document(coll.id, new.document_id)

        # a collection made with another model refuses this embedder
        other = await store.create_collection("old", "other/model", 32, "simple")
        with pytest.raises(ModelMismatch):
            await ing.ingest(other, "kb.md", DOC.encode())

        assert await store.delete_collection("kb") and not await store.delete_collection("kb")
        await store.pool.close()
    run(body)


def test_concurrent_identical_uploads_store_once():
    async def body():
        store = await fresh_store()
        emb = FakeEmbedder()
        ing = Ingestor(store, ParserRegistry.for_backend("basic"), SentencePackingChunker(ApproxTokenCounter()), emb)
        coll = await store.create_collection("kb", emb.model_id, emb.dim, "simple")
        results = await asyncio.gather(*(ing.ingest(coll, "kb.md", DOC.encode()) for _ in range(5)))
        assert sorted(r.status for r in results).count("created") == 1
        assert len({r.document_id for r in results}) == 1
        assert await count(store, "rag_documents") == 1
        await store.pool.close()
    run(body)


def test_old_schema_gains_a_project_and_names_can_repeat():
    async def body():
        conn = await asyncpg.connect(URL)
        await conn.execute("DROP TABLE IF EXISTS rag_chunks, rag_documents, rag_collections CASCADE")
        await conn.execute("""
            CREATE TABLE rag_collections (
                id bigserial PRIMARY KEY,
                name text NOT NULL UNIQUE,
                embedding_model text NOT NULL,
                embedding_dim integer NOT NULL CHECK (embedding_dim > 0),
                fts_config regconfig NOT NULL DEFAULT 'simple',
                created_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        await conn.execute(
            "INSERT INTO rag_collections (name, embedding_model, embedding_dim) VALUES ('kb', 'fake/bow', 64)")
        await conn.close()
        pool = await connect_and_bootstrap(Settings(database_url=URL))
        store = PostgresStore(pool)
        assert (await store.get_collection("kb")).project == ""
        other = await store.create_collection("kb", "fake/bow", 64, "simple", project="dialocal")
        assert other.id != (await store.get_collection("kb")).id
        assert [c.project for c in await store.list_collections("dialocal")] == ["dialocal"]
        assert await store.delete_collection("kb", "dialocal") and await store.get_collection("kb") is not None
        await store.pool.close()
    run(body)
