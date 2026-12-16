"""HTTP API with in-memory storage and the fake embedder (no database, no model)."""

import pytest
from fastapi.testclient import TestClient

from rag_service import API_VERSION, __version__
from rag_service.app import Components, create_app
from rag_service.chunking.sentence_packer import SentencePackingChunker
from rag_service.chunking.tokens import ApproxTokenCounter
from rag_service.config import Settings
from rag_service.ingest import Ingestor
from rag_service.parsing.registry import ParserRegistry
from rag_service.search.pipeline import SearchPipeline
from rag_service.search.rrf import ReciprocalRankFusion
from tests.conftest import FakeEmbedder, MemoryCatalog, MemoryKeywordRetriever, MemoryVectorRetriever

KB = b"""# Horario
Abrimos de lunes a viernes de nueve a dos. Los sabados abrimos de diez a dos.

# Precios
La consulta general cuesta cincuenta euros. La limpieza dental cuesta sesenta euros.

# Aparcamiento
Hay aparcamiento gratuito para pacientes en la calle Mayor.
"""


def make_client(api_key=None, max_upload_mb=1, api_keys=None, model_dir=None, **settings_kw):
    from pathlib import Path

    settings = Settings(database_url="postgresql://unused/x", rag_api_key=api_key, rag_api_keys=api_keys,
                        max_upload_mb=max_upload_mb, fts_language="spanish",
                        model_dir=Path(model_dir) if model_dir else Path("/tmp/ragferret-test-models"),
                        **settings_kw)
    catalog, emb = MemoryCatalog(), FakeEmbedder()
    comps = Components(
        store=catalog, embedder=emb,
        ingestor=Ingestor(catalog, ParserRegistry.for_backend("basic"), SentencePackingChunker(ApproxTokenCounter()), emb),
        search=SearchPipeline(emb, MemoryVectorRetriever(catalog), MemoryKeywordRetriever(catalog),
                              ReciprocalRankFusion(60), candidates_k=50),
    )
    return TestClient(create_app(settings, comps)), catalog, emb


@pytest.fixture
def client():
    with make_client()[0] as c:
        yield c


def test_collection_lifecycle(client):
    r = client.post("/collections", json={"name": "clinica"})
    assert r.status_code == 201
    assert r.json() | {"created_at": None} == {"name": "clinica", "embedding_model": "fake/bow", "embedding_dim": 64,
                                               "fts_language": "spanish", "document_count": 0, "chunk_count": 0,
                                               "created_at": None}
    assert client.post("/collections", json={"name": "clinica"}).status_code == 409
    assert client.post("/collections", json={"name": "bad name!"}).status_code == 422
    assert client.post("/collections", json={"name": "x", "fts_language": "klingon"}).status_code == 422
    assert [c["name"] for c in client.get("/collections").json()] == ["clinica"]
    assert client.delete("/collections/clinica").status_code == 204
    assert client.delete("/collections/clinica").status_code == 404
    assert client.get("/collections/clinica").status_code == 404


def test_upload_search_and_documents(client):
    client.post("/collections", json={"name": "kb"})
    r = client.post("/collections/kb/documents", files=[
        ("files", ("kb.md", KB, "text/markdown")),
        ("files", ("photo.png", b"\x89PNG", "image/png")),
        ("files", ("empty.txt", b"   ", "text/plain")),
    ])
    assert r.status_code == 200
    created, png, empty = r.json()["results"]
    assert created["status"] == "created" and created["chunk_count"] == 3
    assert set(created["timings_ms"]) == {"parse", "chunk", "embed", "store", "total"}
    assert (png["status"], png["error_status"]) == ("error", 415)
    assert (empty["status"], empty["error_status"]) == ("error", 422)

    again = client.post("/collections/kb/documents", files=[("files", ("kb.md", KB, "text/markdown"))]).json()
    assert again["results"][0]["status"] == "duplicate"
    assert again["results"][0]["document_id"] == created["document_id"]

    r = client.post("/search", json={"query": "cuanto cuesta la consulta", "collection": "kb", "top_k": 2})
    body = r.json()
    assert r.status_code == 200 and body["mode"] == "hybrid"
    top = body["hits"][0]
    assert (top["section"], top["filename"]) == ("Precios", "kb.md")
    assert top["ranks"]["vector"] >= 1 and top["ranks"]["keyword"] == 1
    assert len(body["hits"]) == 2
    assert set(body["timings_ms"]) == {
        "embed", "vector_search", "keyword_search", "fusion", "dedup", "rerank", "total"}
    assert body["timings_ms"]["rerank"] is None

    vec = client.post("/search", json={"query": "aparcamiento", "collection": "kb", "hybrid": False}).json()
    assert vec["mode"] == "vector" and vec["timings_ms"]["keyword_search"] is None
    assert vec["hits"][0]["section"] == "Aparcamiento"

    docs = client.get("/collections/kb/documents").json()
    assert [(d["filename"], d["chunk_count"]) for d in docs] == [("kb.md", 3)]
    assert client.get("/collections/kb").json()["chunk_count"] == 3
    assert client.delete(f"/collections/kb/documents/{docs[0]['id']}").status_code == 204
    assert client.get("/collections/kb/documents").json() == []
    assert client.delete(f"/collections/kb/documents/{docs[0]['id']}").status_code == 404


def test_search_validation(client):
    client.post("/collections", json={"name": "kb"})
    assert client.post("/search", json={"query": "x", "collection": "nope"}).status_code == 404
    assert client.post("/search", json={"query": "", "collection": "kb"}).status_code == 422
    assert client.post("/search", json={"query": "x", "collection": "kb", "top_k": 51}).status_code == 422
    assert client.post("/search", json={"query": "x", "collection": "kb"}).json()["hits"] == []


def test_model_mismatch_is_409():
    client, _, emb = make_client()
    with client:
        client.post("/collections", json={"name": "kb"})
        emb.model_id = "another/model"
        r = client.post("/search", json={"query": "hola", "collection": "kb"})
        assert r.status_code == 409 and "cannot be mixed" in r.json()["detail"]
        r = client.post("/collections/kb/documents", files=[("files", ("kb.md", KB, "text/markdown"))])
        assert r.status_code == 409


def test_upload_too_large():
    client, _, _ = make_client(max_upload_mb=1)
    with client:
        client.post("/collections", json={"name": "kb"})
        big = b"Hola. " * 200_000  # 1.2 MB
        res = client.post("/collections/kb/documents", files=[("files", ("big.txt", big, "text/plain"))]).json()
        assert (res["results"][0]["status"], res["results"][0]["error_status"]) == ("error", 413)


def test_health_ready_reflects_db_and_embedder():
    client, catalog, emb = make_client()
    with client:
        assert client.get("/health/live").json() == {"status": "ok"}
        r = client.get("/health/ready")
        assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["reranker"] == "off"
        emb.ready = False
        r = client.get("/health/ready")
        assert r.status_code == 503 and r.json()["embedder"].startswith("not ready")
        emb.ready, catalog.up = True, False
        r = client.get("/health/ready")
        assert r.status_code == 503 and r.json()["database"].startswith("error")


def test_api_key():
    client, _, _ = make_client(api_key="s3cret")
    with client:
        assert client.get("/collections").status_code == 401
        assert client.get("/collections", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/collections", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert client.get("/health/ready").status_code == 200  # health stays open for orchestrators
        assert client.get("/version").json() == {"version": __version__, "api": API_VERSION}


def test_version_is_1_0_0():
    assert (__version__, API_VERSION) == ("1.1.0", "1")


def test_project_keys_cannot_see_each_others_collections():
    client, _, _ = make_client(api_keys="dialocal:key-dialocal,acme:key-acme")
    dialocal = {"Authorization": "Bearer key-dialocal"}
    acme = {"Authorization": "Bearer key-acme"}
    with client:
        assert client.get("/collections").status_code == 401
        assert client.post("/collections", json={"name": "kb"}, headers=dialocal).status_code == 201
        assert client.post("/collections", json={"name": "kb"}, headers=acme).status_code == 201
        up = client.post("/collections/kb/documents", files=[("files", ("kb.md", KB, "text/markdown"))],
                         headers=dialocal)
        assert up.json()["results"][0]["status"] == "created"
        assert client.get("/collections/kb", headers=dialocal).json()["chunk_count"] == 3
        assert client.get("/collections/kb", headers=acme).json()["chunk_count"] == 0
        assert client.post("/search", json={"query": "consulta", "collection": "kb"}, headers=acme).json()["hits"] == []
        assert client.get("/collections", headers=acme).json()[0]["name"] == "kb"
        assert client.delete("/collections/kb", headers=acme).status_code == 204
        assert client.get("/collections/kb", headers=dialocal).status_code == 200
        assert client.get("/collections/kb", headers=acme).status_code == 404


def test_single_key_stays_on_the_default_project():
    client, _, _ = make_client(api_key="single-key", api_keys="dialocal:key-dialocal")
    single = {"Authorization": "Bearer single-key"}
    dialocal = {"Authorization": "Bearer key-dialocal"}
    with client:
        assert client.post("/collections", json={"name": "kb"}, headers=single).status_code == 201
        assert client.post("/collections", json={"name": "kb"}, headers=dialocal).status_code == 201
        assert [c["name"] for c in client.get("/collections", headers=single).json()] == ["kb"]
        assert client.delete("/collections/kb", headers=single).status_code == 204
        assert client.get("/collections/kb", headers=dialocal).status_code == 200
        assert client.get("/collections/kb", headers=single).status_code == 404
