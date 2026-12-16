"""HTTP API on real PostgreSQL + pgvector (RAG_TEST_DATABASE_URL), with the fake embedder, and the
full stack with real BGE-M3 when the model is in MODEL_DIR."""

from __future__ import annotations

import asyncio
import os

import asyncpg
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag_service.app import Components, build_components, create_app
from rag_service.chunking.sentence_packer import SentencePackingChunker
from rag_service.chunking.tokens import ApproxTokenCounter
from rag_service.config import Settings
from rag_service.embedding.download import find_local_model
from rag_service.ingest import Ingestor
from rag_service.parsing.registry import ParserRegistry
from rag_service.search.keyword import KeywordRetriever
from rag_service.search.pipeline import SearchPipeline
from rag_service.search.rrf import ReciprocalRankFusion
from rag_service.search.vector import VectorRetriever
from rag_service.store.db import connect_and_bootstrap
from rag_service.store.repository import PostgresStore
from tests.conftest import FakeEmbedder

URL = os.environ.get("RAG_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="RAG_TEST_DATABASE_URL not set")

KB = """# Horario
Abrimos de lunes a viernes de nueve a dos. Los sábados abrimos de diez a dos.

# Precios
La consulta general cuesta cincuenta euros. La limpieza dental cuesta sesenta euros.

# Aparcamiento
Hay aparcamiento gratuito para pacientes en la calle Mayor.
""".encode()


def wipe() -> None:
    async def go():
        conn = await asyncpg.connect(URL)
        await conn.execute("DROP TABLE IF EXISTS rag_chunks, rag_documents, rag_collections CASCADE")
        await conn.close()
    asyncio.run(go())


def fake_components_app(settings: Settings):
    """App whose components are built inside the server's event loop (asyncpg pools are loop-bound)."""
    emb = FakeEmbedder()
    app = create_app(settings, components=None)

    async def build(_settings: Settings) -> Components:
        pool = await connect_and_bootstrap(settings)
        store = PostgresStore(pool)
        return Components(
            store=store, embedder=emb,
            ingestor=Ingestor(store, ParserRegistry.for_backend("basic"), SentencePackingChunker(ApproxTokenCounter()), emb),
            search=SearchPipeline(emb, VectorRetriever(pool), KeywordRetriever(pool), ReciprocalRankFusion(60)))
    return app, build


@pytest.fixture
def client(monkeypatch):
    wipe()
    settings = Settings(database_url=URL, fts_language="spanish")
    app, build = fake_components_app(settings)
    monkeypatch.setattr("rag_service.app.build_components", build)
    with TestClient(app) as c:
        yield c


def test_end_to_end_with_pgvector(client):
    assert client.get("/health/ready").status_code == 200
    assert client.post("/collections", json={"name": "kb"}).status_code == 201
    up = client.post("/collections/kb/documents", files=[("files", ("kb.md", KB, "text/markdown"))]).json()
    assert up["results"][0]["status"] == "created" and up["results"][0]["chunk_count"] == 3
    dup = client.post("/collections/kb/documents", files=[("files", ("kb.md", KB, "text/markdown"))]).json()
    assert dup["results"][0]["status"] == "duplicate"

    # Spanish stemming in the keyword retriever: "sábado" matches "sábados"
    r = client.post("/search", json={"query": "¿Abren el sábado?", "collection": "kb"}).json()
    assert r["hits"][0]["section"] == "Horario" and r["hits"][0]["ranks"]["keyword"] == 1
    assert r["timings_ms"]["vector_search"] is not None and r["timings_ms"]["keyword_search"] is not None

    r = client.post("/search", json={"query": "precio limpieza dental", "collection": "kb", "top_k": 1}).json()
    assert [h["section"] for h in r["hits"]] == ["Precios"]
    assert set(r["hits"][0]["ranks"]) == {"vector", "keyword"}

    r = client.post("/search", json={"query": "aparcamiento", "collection": "kb", "hybrid": False}).json()
    assert r["mode"] == "vector" and r["hits"][0]["section"] == "Aparcamiento"
    assert 0 < r["hits"][0]["score"] <= 1  # cosine similarity in vector mode

    # collections are isolated
    client.post("/collections", json={"name": "empty"})
    assert client.post("/search", json={"query": "aparcamiento", "collection": "empty"}).json()["hits"] == []
    assert client.get("/collections/kb").json()["chunk_count"] == 3


def test_vector_search_uses_the_partial_hnsw_index():
    """With a realistically sized collection (5,000 chunks) the planner picks HNSW by itself."""
    wipe()

    async def go():
        settings = Settings(database_url=URL)
        pool = await connect_and_bootstrap(settings)
        store = PostgresStore(pool)
        coll = await store.create_collection("kb", "fake/bow", 64, "simple")
        async with pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO rag_documents (id, collection_id, filename, content_hash, size_bytes, chunk_count)
                VALUES ('00000000-0000-0000-0000-000000000001', $1, 'bulk.txt', 'h', 1, 5000)""", coll.id)
            await conn.execute("""
                INSERT INTO rag_chunks (document_id, collection_id, ordinal, content, token_count, fts_config, embedding)
                SELECT '00000000-0000-0000-0000-000000000001', $1, r.n, 'chunk ' || r.n, 2, 'simple',
                       ARRAY(SELECT random() FROM generate_series(1, 64) AS d(i) WHERE r.n > 0)::vector
                FROM generate_series(1, 5000) AS r(n)""", coll.id)
            await conn.execute("ANALYZE rag_chunks")
            async with conn.transaction():
                await conn.execute("SET LOCAL hnsw.ef_search = 100")
                plan = "\n".join(r[0] for r in await conn.fetch(
                    "EXPLAIN " + VectorRetriever.sql(coll), np.random.rand(64).astype(np.float32), 50))
        hits = await VectorRetriever(pool).search(coll, "q", np.random.rand(64).tolist(), 50)
        await pool.close()
        return plan, coll.id, hits

    plan, cid, hits = asyncio.run(go())
    assert f"rag_chunks_hnsw_c{cid}" in plan, plan
    assert len(hits) == 50  # ef_search is raised above k, so HNSW returns all 50


@pytest.mark.skipif(find_local_model(Settings(model_dir=os.environ.get("MODEL_DIR", "/models"))) is None,
                    reason="BGE-M3 not in MODEL_DIR")
def test_real_stack_bge_m3_multilingual():
    wipe()
    settings = Settings(database_url=URL, model_dir=os.environ.get("MODEL_DIR", "/models"), allow_download=False,
                        fts_language="spanish")
    with TestClient(create_app(settings)) as client:
        for _ in range(100):  # the model loads in the background
            if client.get("/health/ready").status_code == 200:
                break
            asyncio.run(asyncio.sleep(0.1))
        assert client.get("/health/ready").json()["model"] == "BAAI/bge-m3"
        client.post("/collections", json={"name": "kb"})
        up = client.post("/collections/kb/documents", files=[("files", ("kb.md", KB, "text/markdown"))]).json()
        assert up["results"][0]["status"] == "created"
        # English question, Spanish document, words that don't appear in it: only the vectors can match
        r = client.post("/search", json={"query": "Where can I leave my car?", "collection": "kb", "top_k": 1})
        assert r.json()["hits"][0]["section"] == "Aparcamiento"
        r = client.post("/search", json={"query": "¿Cuánto vale una limpieza de dientes?", "collection": "kb"}).json()
        assert r["hits"][0]["section"] == "Precios"


def test_build_components_wires_everything():
    async def go():
        comps = await build_components(Settings(database_url=URL, embedding_provider="api",
                                                embedding_base_url="http://emb.invalid/v1"))
        kinds = (type(comps.embedder).__name__, type(comps.search.vector).__name__,
                 type(comps.search.keyword).__name__)
        await comps.embedder.aclose()
        await comps.store.pool.close()
        return kinds
    assert asyncio.run(go()) == ("ApiEmbedder", "VectorRetriever", "KeywordRetriever")
