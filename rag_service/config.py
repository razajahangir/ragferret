"""All settings, read from environment variables only (see .env.example).

`load_settings()` validates everything at startup and exits with a readable list of problems,
so a bad or missing setting fails fast instead of surfacing on the first request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
_PROJECT = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")

ChunkStrategy = Literal["sentence_packer", "paragraph_packer", "recursive", "hierarchical"]


@dataclass(frozen=True)
class ApiPrincipal:
    """A bearer key and the project whose collections it may use.

    ``project`` is ``""`` for ``RAG_API_KEY`` (the default project). A key from ``RAG_API_KEYS``
    carries that entry's project name and cannot see any other project.
    """

    secret: str
    project: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=False)

    # ---------- Server ----------
    http_host: str = "0.0.0.0"
    http_port: int = Field(default=8080, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    rag_api_key: SecretStr | None = None  # single key for the default project; required unless another key or no-auth
    rag_api_keys: str | None = None  # project:key,project:key — each key is limited to that project
    rag_allow_no_auth: bool = False  # RAG_ALLOW_NO_AUTH=true: start with no API key (open on purpose)
    max_upload_mb: int = Field(default=50, ge=1)

    # ---------- Database (any PostgreSQL with the pgvector extension) ----------
    database_url: SecretStr | None = None  # required to serve, e.g. postgresql://user:pass@host:5432/db
    db_pool_min: int = Field(default=1, ge=1)
    db_pool_max: int = Field(default=10, ge=1)

    # ---------- Embeddings ----------
    embedding_provider: Literal["local", "api"] = "local"
    embedding_model: str = "BAAI/bge-m3"  # identity stored on each collection (and sent to the API in api mode)
    embedding_dim: int = Field(default=1024, ge=1)

    # api mode: any OpenAI-compatible /embeddings endpoint
    embedding_base_url: str | None = None  # e.g. https://api.example.com/v1
    embedding_api_key: SecretStr | None = None
    embedding_timeout_s: float = Field(default=30.0, gt=0)

    # local mode: BGE-M3 as ONNX on CPU, downloaded on first use into model_dir
    model_dir: Path = Path("/models")
    allow_download: bool = True
    local_model_repo: str = "Xenova/bge-m3"
    local_model_revision: str = ""  # "" = the pinned commit for a known repo (see download.PINNED_REVISIONS), else main
    local_model_file: str = "onnx/model_quantized.onnx"  # int8, ~570 MB. fp32: onnx/model.onnx (~2.3 GB)
    local_tokenizer_file: str = "tokenizer.json"
    embed_max_tokens: int = Field(default=512, ge=16, le=8192)
    embed_batch_size: int = Field(default=16, ge=1)
    embed_threads: int = Field(default=4, ge=1)

    # ---------- Parsing & chunking ----------
    parser_backend: Literal["basic"] = "basic"
    token_counter: Literal["approx", "model"] = "approx"  # "model" = BGE-M3 tokenizer (local mode only)
    chunk_strategy: ChunkStrategy = "sentence_packer"
    chunk_tokens: int = Field(default=300, ge=50, le=8192)
    chunk_overlap_ratio: float = Field(default=0.3, ge=0, lt=0.9)

    # ---------- Search ----------
    fts_language: str = "simple"  # default PostgreSQL text-search config for new collections
    hybrid_enabled: bool = True
    candidates_k: int = Field(default=50, ge=1, le=1000)  # per retriever, before fusion
    rrf_k: int = Field(default=60, ge=1)
    default_top_k: int = Field(default=5, ge=1)
    max_top_k: int = Field(default=50, ge=1)
    # After fusion, drop same-document chunks that nearly duplicate an earlier hit (frees top_k for other sections)
    dedup_near_chunks: bool = True
    dedup_overlap_ratio: float = Field(default=0.85, ge=0, le=1)  # word Jaccard; containment always collapses

    # ---------- Reranker (optional cross-encoder after fusion) ----------
    # none = off (results in fusion order) | local = cross-encoder as ONNX on CPU, files in model_dir
    reranker: Literal["none", "local"] = "none"
    rerank_model_repo: str = "Xenova/bge-reranker-base"  # or onnx-community/bge-reranker-v2-m3-ONNX (slower, ~2x)
    rerank_model_revision: str = ""  # "" = pinned commit for a known repo, else main
    rerank_model_file: str = "onnx/model_quantized.onnx"  # int8
    rerank_tokenizer_file: str = "tokenizer.json"
    rerank_candidates: int = Field(default=10, ge=1)  # fused hits the reranker scores; the rest are dropped
    rerank_min_score: float = Field(default=0.0, ge=0, le=1)  # drop hits scored below this (0..1); 0 keeps all
    rerank_min_keep: int = Field(default=0, ge=0, le=50)  # but always keep this many best hits, whatever their score
    rerank_max_tokens: int = Field(default=512, ge=16, le=8192)  # query + passage, per pair
    rerank_threads: int = Field(default=4, ge=1)

    @field_validator("rag_api_key", "rag_api_keys", "embedding_api_key", "embedding_base_url", "database_url", mode="before")
    @classmethod
    def _empty_is_unset(cls, v):
        """Docker Compose passes unset variables as "" (e.g. RAG_API_KEY: ${RAG_API_KEY:-})."""
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("rag_allow_no_auth", mode="before")
    @classmethod
    def _empty_bool_is_false(cls, v):
        return False if isinstance(v, str) and not v.strip() else v

    @field_validator("database_url")
    @classmethod
    def _check_database_url(cls, v: SecretStr | None) -> SecretStr | None:
        if v is not None and not v.get_secret_value().startswith(("postgresql://", "postgres://")):
            raise ValueError("must start with postgresql:// or postgres://")
        return v

    @field_validator("fts_language")
    @classmethod
    def _check_fts_language(cls, v: str) -> str:
        if not _IDENT.match(v):
            raise ValueError("must be a PostgreSQL text-search config name such as simple, english or spanish")
        return v

    @field_validator("embedding_base_url")
    @classmethod
    def _check_base_url(cls, v: str | None) -> str | None:
        if v is not None and not v.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return v.rstrip("/") if v else v

    @model_validator(mode="after")
    def _check_combinations(self) -> Settings:
        if self.embedding_provider == "api" and not self.embedding_base_url:
            raise ValueError("EMBEDDING_BASE_URL is required when EMBEDDING_PROVIDER=api")
        if self.token_counter == "model" and self.embedding_provider != "local":
            raise ValueError("TOKEN_COUNTER=model needs EMBEDDING_PROVIDER=local (api mode downloads nothing)")
        if self.default_top_k > self.max_top_k:
            raise ValueError("DEFAULT_TOP_K must be <= MAX_TOP_K")
        if self.max_top_k > self.candidates_k:
            raise ValueError("MAX_TOP_K must be <= CANDIDATES_K")
        if self.reranker != "none" and self.rerank_candidates > self.candidates_k:
            raise ValueError("RERANK_CANDIDATES must be <= CANDIDATES_K")
        if self.db_pool_min > self.db_pool_max:
            raise ValueError("DB_POOL_MIN must be <= DB_POOL_MAX")
        self.principals()  # reject a bad RAG_API_KEYS list at startup
        return self

    def principals(self) -> tuple[ApiPrincipal, ...]:
        """Keys the server will accept. Empty when the API is open on purpose."""
        found: list[ApiPrincipal] = []
        if self.rag_api_key is not None:
            found.append(ApiPrincipal(self.rag_api_key.get_secret_value(), ""))
        if self.rag_api_keys:
            for raw in self.rag_api_keys.split(","):
                item = raw.strip()
                if not item:
                    continue
                project, sep, secret = item.partition(":")
                if not sep or not project or not secret:
                    raise ValueError("RAG_API_KEYS entries must be project:key, separated by commas")
                if not _PROJECT.match(project):
                    raise ValueError(
                        "RAG_API_KEYS project names must be lowercase, start with a letter, "
                        "and contain only letters, digits, _ and -")
                found.append(ApiPrincipal(secret, project))
        seen_secrets: dict[str, str] = {}
        seen_projects: set[str] = set()
        for principal in found:
            previous = seen_secrets.get(principal.secret)
            if previous is not None:
                raise ValueError("RAG_API_KEYS: the same API key is listed twice; each key must be unique")
            seen_secrets[principal.secret] = principal.project
            if principal.project in seen_projects:
                raise ValueError(f"RAG_API_KEYS: project {principal.project!r} is listed twice")
            seen_projects.add(principal.project)
        return tuple(found)


def format_errors(err: ValidationError) -> str:
    lines = ["Invalid configuration (environment variables):"]
    for e in err.errors():
        name = "_".join(str(p) for p in e["loc"]).upper() or "(settings)"
        msg = e["msg"].removeprefix("Value error, ")
        lines.append(f"  - {name}: {msg}")
    return "\n".join(lines)


def require_api_key(settings: Settings) -> None:
    """The server refuses to start with an open API unless RAG_ALLOW_NO_AUTH=true."""
    if not settings.principals() and not settings.rag_allow_no_auth:
        raise SystemExit(
            "Invalid configuration (environment variables):\n"
            "  - RAG_API_KEY: required so the API is not open. "
            "Set RAG_API_KEY, or RAG_API_KEYS as project:key pairs, "
            "or RAG_ALLOW_NO_AUTH=true to start without authentication.")


def _load() -> Settings:
    try:
        return Settings()
    except ValidationError as e:
        raise SystemExit(format_errors(e)) from None


@lru_cache
def load_settings(require_database: bool = True) -> Settings:
    """Settings from the environment; exits with a readable message if anything is wrong.

    `prefetch` passes require_database=False: downloading the model needs no database.
    """
    settings = _load()
    if require_database and settings.database_url is None:
        raise SystemExit("Invalid configuration (environment variables):\n"
                         "  - DATABASE_URL: required, e.g. postgresql://user:password@host:5432/dbname")
    return settings
