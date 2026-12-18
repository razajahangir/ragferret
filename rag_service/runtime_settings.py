"""Dashboard-tunable settings: redacted view, persistence, and merge into Settings."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from .config import ChunkStrategy, Settings, format_errors

log = logging.getLogger("rag.settings")

OVERRIDES_FILENAME = "dashboard-settings.json"

# Fields the dashboard may change. Bind address / RAGFerret auth keys stay env-only.
# embedding_api_key and database_url are writable here (localhost admin) but never returned by GET.
TUNABLE_FIELDS: frozenset[str] = frozenset({
    "embedding_provider",
    "embedding_model",
    "embedding_dim",
    "embedding_base_url",
    "embedding_api_key",
    "embedding_timeout_s",
    "local_model_repo",
    "local_model_revision",
    "local_model_file",
    "local_tokenizer_file",
    "embed_max_tokens",
    "embed_batch_size",
    "embed_threads",
    "allow_download",
    "token_counter",
    "chunk_strategy",
    "chunk_tokens",
    "chunk_overlap_ratio",
    "fts_language",
    "hybrid_enabled",
    "candidates_k",
    "rrf_k",
    "default_top_k",
    "max_top_k",
    "dedup_near_chunks",
    "dedup_overlap_ratio",
    "reranker",
    "rerank_model_repo",
    "rerank_model_revision",
    "rerank_model_file",
    "rerank_tokenizer_file",
    "rerank_candidates",
    "rerank_min_score",
    "rerank_min_keep",
    "rerank_max_tokens",
    "rerank_threads",
    "max_upload_mb",
    "database_url",
    "db_pool_min",
    "db_pool_max",
})

# Never echo these back in GET /settings.tunable
SECRET_TUNABLE_FIELDS: frozenset[str] = frozenset({"embedding_api_key", "database_url"})

READONLY_FIELDS: frozenset[str] = frozenset({
    "http_host",
    "http_port",
    "log_level",
    "model_dir",
    "parser_backend",
    "rag_allow_no_auth",
})


class SettingsPatch(BaseModel):
    """Partial update accepted by PATCH /settings. Only tunable fields."""

    embedding_provider: Literal["local", "api"] | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = Field(default=None, ge=1)
    embedding_base_url: str | None = None
    # Sent only when the admin sets/clears it. Omit (null) = leave unchanged.
    # Empty string clears the stored key. Non-empty replaces it.
    embedding_api_key: str | None = None
    clear_embedding_api_key: bool | None = None
    embedding_timeout_s: float | None = Field(default=None, gt=0)
    local_model_repo: str | None = None
    local_model_revision: str | None = None
    local_model_file: str | None = None
    local_tokenizer_file: str | None = None
    embed_max_tokens: int | None = Field(default=None, ge=16, le=8192)
    embed_batch_size: int | None = Field(default=None, ge=1)
    embed_threads: int | None = Field(default=None, ge=1)
    allow_download: bool | None = None
    token_counter: Literal["approx", "model"] | None = None
    chunk_strategy: ChunkStrategy | None = None
    chunk_tokens: int | None = Field(default=None, ge=50, le=8192)
    chunk_overlap_ratio: float | None = Field(default=None, ge=0, lt=0.9)
    fts_language: str | None = None
    hybrid_enabled: bool | None = None
    candidates_k: int | None = Field(default=None, ge=1, le=1000)
    rrf_k: int | None = Field(default=None, ge=1)
    default_top_k: int | None = Field(default=None, ge=1)
    max_top_k: int | None = Field(default=None, ge=1)
    dedup_near_chunks: bool | None = None
    dedup_overlap_ratio: float | None = Field(default=None, ge=0, le=1)
    reranker: Literal["none", "local"] | None = None
    rerank_model_repo: str | None = None
    rerank_model_revision: str | None = None
    rerank_model_file: str | None = None
    rerank_tokenizer_file: str | None = None
    rerank_candidates: int | None = Field(default=None, ge=1)
    rerank_min_score: float | None = Field(default=None, ge=0, le=1)
    rerank_min_keep: int | None = Field(default=None, ge=0, le=50)
    rerank_max_tokens: int | None = Field(default=None, ge=16, le=8192)
    rerank_threads: int | None = Field(default=None, ge=1)
    max_upload_mb: int | None = Field(default=None, ge=1)
    # Postgres — prefer discrete fields (composed into database_url). Or pass database_url wholesale.
    database_url: str | None = None
    database_host: str | None = None
    database_port: int | None = Field(default=None, ge=1, le=65535)
    database_user: str | None = None
    database_name: str | None = None
    database_password: str | None = None
    db_pool_min: int | None = Field(default=None, ge=1)
    db_pool_max: int | None = Field(default=None, ge=1)

    def as_overrides(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        data = self.model_dump()
        clear_key = bool(data.pop("clear_embedding_api_key", None))
        # Discrete DB fields are handled in apply_settings_patch (need current password).
        for skip in ("database_host", "database_port", "database_user", "database_name", "database_password"):
            data.pop(skip, None)
        for k, v in data.items():
            if v is None:
                continue
            # Empty optional URLs clear the override rather than failing validation
            if k == "embedding_base_url" and isinstance(v, str) and not v.strip():
                continue
            if k in ("embedding_api_key", "database_url"):
                if isinstance(v, str) and v.strip():
                    out[k] = v.strip()
                continue
            out[k] = v
        if clear_key:
            out["embedding_api_key"] = None
        return out


def database_summary(settings: Settings) -> dict[str, Any] | None:
    """Host/user/db without password — safe for the dashboard."""
    if settings.database_url is None:
        return None
    from urllib.parse import unquote, urlparse

    raw = settings.database_url.get_secret_value()
    u = urlparse(raw)
    if not u.hostname:
        return None
    return {
        "host": u.hostname,
        "port": u.port or 5432,
        "user": unquote(u.username) if u.username else "",
        "database": unquote((u.path or "/").lstrip("/")),
        "password_set": bool(u.password),
    }


def build_database_url(*, host: str, port: int, user: str, password: str, database: str) -> str:
    from urllib.parse import quote_plus

    return (
        f"postgresql://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{quote_plus(database)}"
    )


def _current_db_password(settings: Settings) -> str:
    if settings.database_url is None:
        return ""
    from urllib.parse import unquote, urlparse

    u = urlparse(settings.database_url.get_secret_value())
    return unquote(u.password) if u.password else ""


def overrides_path(settings: Settings) -> Path:
    return Path(settings.model_dir) / OVERRIDES_FILENAME


def load_overrides(settings: Settings) -> dict[str, Any]:
    path = overrides_path(settings)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.warning("ignoring bad %s: %s", path, e)
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if k in TUNABLE_FIELDS}


def save_overrides(settings: Settings, overrides: dict[str, Any]) -> Path:
    import os

    path = overrides_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in overrides.items() if k in TUNABLE_FIELDS}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(clean, indent=2, ensure_ascii=False) + "\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def merge_settings(base: Settings, overrides: dict[str, Any]) -> Settings:
    """Return a new Settings with tunable overrides applied (validated)."""
    data = base.model_dump()
    for key, value in overrides.items():
        if key not in TUNABLE_FIELDS:
            continue
        data[key] = value
    try:
        return Settings(_env_file=None, **_settings_kwargs(data))
    except ValidationError as e:
        raise ValueError(format_errors(e)) from e


def _settings_kwargs(data: dict[str, Any]) -> dict[str, Any]:
    from pydantic import SecretStr

    out: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, SecretStr):
            out[key] = value.get_secret_value()
        elif key in ("database_url", "rag_api_key", "rag_api_keys", "embedding_api_key"):
            if value is None or value == "":
                out[key] = None
            else:
                out[key] = value if isinstance(value, str) else str(value)
        else:
            out[key] = value
    return out


def _norm_url(url: str | None) -> str:
    return (url or "").strip().rstrip("/").lower()


def _check_embedding_key_target(base: Settings, new: Settings, *, key_in_patch: bool) -> None:
    """A stored embedding API key is only sent to the URL it was saved for.

    Changing EMBEDDING_BASE_URL without entering the key again (or clearing it) would send the
    existing key to the new server, which defeats keeping the key write-only.
    """
    if key_in_patch or new.embedding_api_key is None or new.embedding_provider != "api":
        return
    if _norm_url(new.embedding_base_url) == _norm_url(base.embedding_base_url):
        return
    raise ValueError(
        "embedding_api_key is required when embedding_base_url changes "
        "(enter the key for the new server, or clear the stored key)")


def apply_settings_patch(base: Settings, patch: SettingsPatch) -> tuple[Settings, dict[str, Any]]:
    """Merge patch with any previously persisted overrides; return new settings + full override map."""
    persisted = load_overrides(base)
    updates = patch.as_overrides()

    discrete = any(
        getattr(patch, name) is not None
        for name in ("database_host", "database_port", "database_user", "database_name", "database_password")
    )
    if discrete:
        current = database_summary(base) or {
            "host": "db", "port": 5432, "user": "rag", "database": "rag", "password_set": False,
        }
        host = (patch.database_host or current["host"] or "").strip()
        port = int(patch.database_port if patch.database_port is not None else current["port"])
        user = (patch.database_user or current["user"] or "").strip()
        database = (patch.database_name or current["database"] or "").strip()
        if patch.database_password is not None and patch.database_password != "":
            password = patch.database_password
        else:
            password = _current_db_password(base)
        if not host or not user or not database:
            raise ValueError("database_host, database_user, and database_name are required")
        if not password:
            raise ValueError(
                "database_password is required when setting a new Postgres target "
                "(leave blank only to keep the current password)")
        new_server = (host.lower(), port) != (str(current["host"] or "").lower(), int(current["port"]))
        if new_server and not patch.database_password:
            # The stored password is never sent to a server it was not given for.
            raise ValueError(
                "database_password is required when database_host or database_port changes "
                "(the current password is only kept for the same server)")
        updates["database_url"] = build_database_url(
            host=host, port=port, user=user, password=password, database=database)

    clear_emb_key = "embedding_api_key" in updates and updates["embedding_api_key"] is None
    persisted.update(updates)
    if clear_emb_key:
        persisted["embedding_api_key"] = None
    # Clear API base URL when switching to local if not explicitly set in this patch
    if patch.embedding_provider == "local" and "embedding_base_url" not in updates:
        persisted.pop("embedding_base_url", None)
    new_settings = merge_settings(base, persisted)
    _check_embedding_key_target(base, new_settings, key_in_patch="embedding_api_key" in updates)
    to_save = dict(persisted)
    if clear_emb_key:
        to_save["embedding_api_key"] = None
    return new_settings, to_save


def public_settings(settings: Settings) -> dict[str, Any]:
    """JSON-safe settings for the dashboard (no secrets)."""
    tunable = {
        name: getattr(settings, name)
        for name in sorted(TUNABLE_FIELDS)
        if name not in SECRET_TUNABLE_FIELDS
    }
    readonly = {name: getattr(settings, name) for name in sorted(READONLY_FIELDS)}
    readonly["model_dir"] = str(settings.model_dir)
    readonly["has_api_key"] = bool(settings.principals())
    readonly["auth_open"] = bool(settings.rag_allow_no_auth and not settings.principals())
    tunable["embedding_api_key_set"] = settings.embedding_api_key is not None
    summary = database_summary(settings)
    tunable["database_url_set"] = settings.database_url is not None
    tunable["database"] = summary
    return {
        "tunable": _jsonable(tunable),
        "readonly": _jsonable(readonly),
        "presets": embedding_presets(),
        "chunk_strategy": settings.chunk_strategy,
    }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    return obj


def embedding_presets() -> list[dict[str, Any]]:
    return [
        {
            "id": "local-bge-m3",
            "label": "Local BGE-M3 (ONNX int8)",
            "embedding_provider": "local",
            "embedding_model": "BAAI/bge-m3",
            "embedding_dim": 1024,
            "local_model_repo": "Xenova/bge-m3",
            "local_model_file": "onnx/model_quantized.onnx",
            "local_tokenizer_file": "tokenizer.json",
        },
        {
            "id": "api-openai-compatible",
            "label": "OpenAI-compatible /embeddings API",
            "embedding_provider": "api",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 1536,
            "embedding_base_url": "https://api.openai.com/v1",
        },
    ]
