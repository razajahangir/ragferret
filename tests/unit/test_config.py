import pytest

from rag_service.config import Settings, load_settings, require_api_key

DB = "postgresql://rag:secret@db:5432/rag"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("DATABASE_URL", "RAG_API_KEY", "RAG_API_KEYS", "RAG_ALLOW_NO_AUTH", "EMBEDDING_API_KEY", "EMBEDDING_PROVIDER",
                "EMBEDDING_BASE_URL", "TOKEN_COUNTER", "CHUNK_STRATEGY", "CHUNK_TOKENS", "CHUNK_OVERLAP_RATIO", "FTS_LANGUAGE"):
        monkeypatch.delenv(key, raising=False)
    load_settings.cache_clear()
    yield
    load_settings.cache_clear()


def test_defaults(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    s = Settings()
    assert (s.embedding_provider, s.embedding_model, s.embedding_dim) == ("local", "BAAI/bge-m3", 1024)
    assert (s.chunk_strategy, s.chunk_tokens, s.chunk_overlap_ratio, s.hybrid_enabled) == (
        "sentence_packer", 300, 0.3, True)


def test_missing_database_url_fails_fast_with_readable_message():
    assert load_settings(require_database=False).database_url is None  # prefetch needs no database
    load_settings.cache_clear()
    with pytest.raises(SystemExit) as e:
        load_settings()
    assert "DATABASE_URL" in str(e.value)


@pytest.mark.parametrize("env, needle", [
    ({"EMBEDDING_PROVIDER": "api"}, "EMBEDDING_BASE_URL is required"),
    ({"EMBEDDING_PROVIDER": "cloud"}, "EMBEDDING_PROVIDER"),
    ({"CHUNK_OVERLAP_RATIO": "0.95"}, "CHUNK_OVERLAP_RATIO"),
    ({"CHUNK_TOKENS": "10"}, "CHUNK_TOKENS"),
    ({"CHUNK_STRATEGY": "semantic"}, "CHUNK_STRATEGY"),
    ({"FTS_LANGUAGE": "spanish; drop table"}, "FTS_LANGUAGE"),
    ({"EMBEDDING_PROVIDER": "api", "EMBEDDING_BASE_URL": "http://x/v1", "TOKEN_COUNTER": "model"},
     "TOKEN_COUNTER=model"),
])
def test_bad_settings(monkeypatch, env, needle):
    monkeypatch.setenv("DATABASE_URL", DB)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit) as e:
        load_settings()
    assert needle in str(e.value)


def test_bad_database_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "mysql://x")
    with pytest.raises(SystemExit) as e:
        load_settings()
    assert "DATABASE_URL" in str(e.value)


def test_api_mode(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "api")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://emb.example.com/v1/")
    assert load_settings().embedding_base_url == "https://emb.example.com/v1"


def test_serve_refuses_to_start_without_api_key(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    with pytest.raises(SystemExit) as e:
        require_api_key(load_settings())
    assert "RAG_API_KEY" in str(e.value)


def test_allow_no_auth_starts_without_a_key(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    monkeypatch.setenv("RAG_ALLOW_NO_AUTH", "true")
    settings = load_settings()
    require_api_key(settings)
    assert settings.rag_api_key is None and settings.rag_allow_no_auth is True


def test_api_key_allows_start(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    monkeypatch.setenv("RAG_API_KEY", "local-test-key")
    settings = load_settings()
    require_api_key(settings)
    assert settings.rag_api_key.get_secret_value() == "local-test-key"


def test_empty_optional_values_mean_unset(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    monkeypatch.setenv("RAG_API_KEY", "")
    monkeypatch.setenv("RAG_API_KEYS", " ")
    monkeypatch.setenv("EMBEDDING_API_KEY", " ")
    s = load_settings()
    assert s.rag_api_key is None and s.rag_api_keys is None and s.embedding_api_key is None


def test_project_keys_allow_start_without_a_single_key(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    monkeypatch.setenv("RAG_API_KEYS", "alpha:local-test-key, acme:other-test-key")
    settings = load_settings()
    require_api_key(settings)
    assert [(p.project, p.secret) for p in settings.principals()] == [
        ("alpha", "local-test-key"), ("acme", "other-test-key")]


def test_bad_project_keys(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    monkeypatch.setenv("RAG_API_KEYS", "Alpha:secret")
    with pytest.raises(SystemExit) as e:
        load_settings()
    assert "RAG_API_KEYS" in str(e.value)


def test_duplicate_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    monkeypatch.setenv("RAG_API_KEY", "same-key")
    monkeypatch.setenv("RAG_API_KEYS", "alpha:same-key")
    with pytest.raises(SystemExit) as e:
        load_settings()
    assert "unique" in str(e.value)
