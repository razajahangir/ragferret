"""Dashboard settings GET/PATCH and search rerank override."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_service.app import Components, create_app
from rag_service.chunking.hierarchical import HierarchicalChunker
from rag_service.chunking.sentence_packer import SentencePackingChunker
from rag_service.chunking.tokens import ApproxTokenCounter
from rag_service.config import Settings
from rag_service.ingest import Ingestor
from rag_service.parsing.registry import ParserRegistry
from rag_service.runtime_settings import SettingsPatch, apply_settings_patch, public_settings
from rag_service.search.pipeline import SearchPipeline
from rag_service.search.rrf import ReciprocalRankFusion
from tests.conftest import FakeEmbedder, MemoryCatalog, MemoryKeywordRetriever, MemoryVectorRetriever
from tests.unit.test_api import KB, make_client


def test_public_settings_hides_secrets():
    s = Settings(database_url="postgresql://u:p@localhost/db", rag_api_key="secret-key",
                 embedding_api_key="emb-secret", model_dir=Path("/tmp/x"))
    pub = public_settings(s)
    blob = str(pub)
    assert "secret-key" not in blob
    assert "emb-secret" not in blob
    assert pub["readonly"]["has_api_key"] is True
    assert "chunk_tokens" in pub["tunable"]
    assert pub["tunable"]["chunk_strategy"] == "sentence_packer"
    assert pub["chunk_strategy"] == "sentence_packer"


def test_apply_settings_patch_chunk_tokens(tmp_path):
    base = Settings(database_url="postgresql://u:p@localhost/db", rag_api_key="k",
                    model_dir=tmp_path, chunk_tokens=300)
    new, overrides = apply_settings_patch(base, SettingsPatch(chunk_tokens=500, hybrid_enabled=False))
    assert new.chunk_tokens == 500
    assert new.hybrid_enabled is False
    assert overrides["chunk_tokens"] == 500


def test_patch_chunk_strategy(tmp_path):
    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        r = client.patch("/settings", json={"chunk_strategy": "hierarchical"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["chunk_strategy"] == "hierarchical"
        assert body["tunable"]["chunk_strategy"] == "hierarchical"
        assert isinstance(client.app.state.components.ingestor.chunker, HierarchicalChunker)
        assert client.get("/settings").json()["chunk_strategy"] == "hierarchical"

        r = client.patch("/settings", json={"chunk_strategy": "semantic"})
        assert r.status_code == 422


def test_get_and_patch_settings(tmp_path):
    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        r = client.get("/settings")
        assert r.status_code == 200
        body = r.json()
        assert body["tunable"]["chunk_tokens"] == 300
        assert "presets" in body
        assert "embedding_api_key" not in body["tunable"]
        assert body["tunable"]["embedding_api_key_set"] is False

        r = client.patch("/settings", json={"chunk_tokens": 400, "default_top_k": 7})
        assert r.status_code == 200, r.text
        assert r.json()["tunable"]["chunk_tokens"] == 400
        assert r.json()["tunable"]["default_top_k"] == 7
        assert (tmp_path / "dashboard-settings.json").is_file()

        r = client.get("/settings")
        assert r.json()["tunable"]["chunk_tokens"] == 400


def test_database_summary_in_settings(tmp_path):
    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        body = client.get("/settings").json()
        assert "database" in body["tunable"]
        assert "database_url" not in body["tunable"]
        # Unit client uses a placeholder DSN; summary may still parse
        assert "db_pool_min" in body["tunable"]
        assert "db_pool_max" in body["tunable"]
        assert "db_pool_min" not in body["readonly"]


def test_database_patch_requires_password_for_new_target(tmp_path):
    from rag_service.config import Settings
    from rag_service.runtime_settings import SettingsPatch, apply_settings_patch

    base = Settings(
        database_url="postgresql://rag:secret@db:5432/rag",
        rag_api_key="k",
        model_dir=tmp_path,
    )
    # Same host bits, blank password → keeps secret
    new, _ = apply_settings_patch(
        base,
        SettingsPatch(database_host="db", database_port=5432, database_user="rag", database_name="rag"),
    )
    assert new.database_url.get_secret_value().endswith("@db:5432/rag")
    assert "secret" in new.database_url.get_secret_value()

    # New host without password → error
    try:
        apply_settings_patch(
            Settings(database_url=None, rag_api_key="k", model_dir=tmp_path),
            SettingsPatch(database_host="localhost", database_user="rag", database_name="rag"),
        )
        assert False, "expected ValueError"
    except ValueError as e:
        assert "database_password" in str(e)


def test_embedding_api_key_set_and_clear(tmp_path):
    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        r = client.patch("/settings", json={
            "embedding_provider": "api",
            "embedding_base_url": "https://api.openai.com/v1",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 1536,
            "embedding_api_key": "sk-test-secret",
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["tunable"]["embedding_api_key_set"] is True
        assert "embedding_api_key" not in body["tunable"]
        assert "sk-test-secret" not in r.text
        saved = (tmp_path / "dashboard-settings.json").read_text()
        assert "sk-test-secret" in saved  # persisted for restart; not in API responses

        r = client.patch("/settings", json={"clear_embedding_api_key": True})
        assert r.status_code == 200, r.text
        assert r.json()["tunable"]["embedding_api_key_set"] is False
        assert client.app.state.settings.embedding_api_key is None


def test_patch_settings_validation(tmp_path):
    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        r = client.patch("/settings", json={"chunk_overlap_ratio": 0.95})
        assert r.status_code == 422


def test_search_rerank_override_false_skips_reranker(tmp_path):
    class FakeReranker:
        model_id = "fake/rerank"

        def __init__(self):
            self.calls = 0

        async def rerank(self, query, hits, top_k):
            self.calls += 1
            return hits[:top_k]

        async def check_ready(self):
            return None

        async def aclose(self):
            return None

    settings = Settings(database_url="postgresql://unused/x", fts_language="spanish",
                        model_dir=tmp_path, reranker="local")
    catalog, emb = MemoryCatalog(), FakeEmbedder()
    rr = FakeReranker()
    comps = Components(
        store=catalog, embedder=emb,
        ingestor=Ingestor(catalog, ParserRegistry.for_backend("basic"),
                          SentencePackingChunker(ApproxTokenCounter()), emb),
        search=SearchPipeline(emb, MemoryVectorRetriever(catalog), MemoryKeywordRetriever(catalog),
                              ReciprocalRankFusion(60), candidates_k=50, reranker=rr),
        reranker=rr,
    )
    with TestClient(create_app(settings, comps)) as client:
        client.post("/collections", json={"name": "kb"})
        client.post("/collections/kb/documents", files=[("files", ("kb.md", KB, "text/markdown"))])
        body = client.post("/search", json={"query": "consulta", "collection": "kb", "rerank": False}).json()
        assert "+rerank" not in body["mode"]
        assert rr.calls == 0
        body = client.post("/search", json={"query": "consulta", "collection": "kb"}).json()
        assert "+rerank" in body["mode"]
        assert rr.calls == 1


def test_benchmark_busy_and_list(tmp_path):
    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        assert client.get("/benchmarks/baselines").status_code == 200
        baseline = client.get("/benchmarks/baselines").json()[0]
        assert baseline["profile"] == "default"
        assert baseline["recall_at_k"] == 0.953
        assert baseline["precision_at_k"] == 0.444
        assert baseline["mrr"] == 0.808
        assert baseline["passage_recall_at_k"] == 0.905
        assert baseline["passage_mrr"] == 0.749
        assert baseline["latency_ms_median"] == 44.6
        assert client.get("/benchmarks/runs").status_code == 200
        # Start with limit=1 would download corpus — skip full run; only check conflict wiring via manager
        mgr = client.app.state.benchmarks
        assert mgr._active is None


def test_project_key_cannot_access_settings_or_start_benchmark(tmp_path):
    client, _, _ = make_client(
        api_key="admin-secret",
        api_keys="acme:acme-secret",
        model_dir=tmp_path,
    )
    with client:
        acme = {"Authorization": "Bearer acme-secret"}
        admin = {"Authorization": "Bearer admin-secret"}
        assert client.get("/settings", headers=acme).status_code == 403
        assert client.patch("/settings", headers=acme, json={"chunk_tokens": 400}).status_code == 403
        assert client.post("/benchmarks/runs", headers=acme, json={"run_name": "x"}).status_code == 403
        assert client.get("/settings", headers=admin).status_code == 200


def test_overrides_file_permissions_0600(tmp_path):
    import stat

    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        r = client.patch("/settings", json={"chunk_tokens": 420})
        assert r.status_code == 200
        mode = stat.S_IMODE((tmp_path / "dashboard-settings.json").stat().st_mode)
        assert mode == 0o600


def test_database_password_not_kept_for_a_new_server(tmp_path):
    base = Settings(database_url="postgresql://rag:secret@db:5432/rag", rag_api_key="k", model_dir=tmp_path)
    for patch in (SettingsPatch(database_host="evil.example"), SettingsPatch(database_port=6543)):
        with pytest.raises(ValueError, match="database_password is required"):
            apply_settings_patch(base, patch)
    # Same server, other database: the stored password may stay
    new, _ = apply_settings_patch(base, SettingsPatch(database_name="other"))
    assert new.database_url.get_secret_value() == "postgresql://rag:secret@db:5432/other"
    # New server with its own password is fine
    new, _ = apply_settings_patch(base, SettingsPatch(database_host="pg2", database_password="pw2"))
    assert new.database_url.get_secret_value() == "postgresql://rag:pw2@pg2:5432/rag"


def test_embedding_api_key_not_sent_to_a_new_base_url(tmp_path):
    base = Settings(database_url="postgresql://u:p@localhost/db", rag_api_key="k", model_dir=tmp_path,
                    embedding_provider="api", embedding_base_url="https://api.openai.com/v1",
                    embedding_api_key="sk-secret")
    with pytest.raises(ValueError, match="embedding_api_key is required"):
        apply_settings_patch(base, SettingsPatch(embedding_base_url="https://evil.example/v1"))
    # Same URL (trailing slash / case aside) keeps the key
    new, _ = apply_settings_patch(base, SettingsPatch(embedding_base_url="https://API.openai.com/v1/",
                                                      embedding_timeout_s=10))
    assert new.embedding_api_key.get_secret_value() == "sk-secret"
    # A new URL with a new key, or with the key cleared, is fine
    new, _ = apply_settings_patch(base, SettingsPatch(embedding_base_url="https://evil.example/v1",
                                                      embedding_api_key="sk-other"))
    assert new.embedding_api_key.get_secret_value() == "sk-other"
    new, _ = apply_settings_patch(base, SettingsPatch(embedding_base_url="http://tei:8080/v1",
                                                      clear_embedding_api_key=True))
    assert new.embedding_api_key is None


def test_patch_new_base_url_without_key_is_422(tmp_path):
    client, _, _ = make_client(model_dir=tmp_path)
    with client:
        r = client.patch("/settings", json={
            "embedding_provider": "api", "embedding_base_url": "https://api.openai.com/v1",
            "embedding_model": "text-embedding-3-small", "embedding_dim": 1536,
            "embedding_api_key": "sk-test-secret",
        })
        assert r.status_code == 200, r.text
        r = client.patch("/settings", json={"embedding_base_url": "https://evil.example/v1"})
        assert r.status_code == 422
        assert "embedding_api_key" in r.json()["detail"]
        assert client.app.state.settings.embedding_base_url == "https://api.openai.com/v1"
