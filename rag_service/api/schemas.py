"""Request and response models (the OpenAPI docs at /docs are generated from these)."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

COLLECTION_NAME = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"


class CollectionCreate(BaseModel):
    name: str = Field(pattern=COLLECTION_NAME, description="1-64 chars: letters, digits, _ . -")
    fts_language: str | None = Field(default=None, pattern=r"^[a-z_][a-z0-9_]*$",
                                     description="PostgreSQL text-search config, e.g. spanish, english, simple. "
                                                 "Default: FTS_LANGUAGE")


class CollectionOut(BaseModel):
    name: str
    embedding_model: str
    embedding_dim: int
    fts_language: str
    document_count: int
    chunk_count: int
    created_at: datetime | None


class DocumentOut(BaseModel):
    id: UUID
    filename: str
    content_type: str | None
    size_bytes: int
    chunk_count: int
    title: str | None
    created_at: datetime | None


class UploadResult(BaseModel):
    filename: str
    status: str = Field(description="created | replaced | duplicate | error")
    document_id: UUID | None = None
    chunk_count: int | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    error_status: int | None = Field(default=None, description="HTTP status this file would get alone (415, 413, 422)")


class UploadResponse(BaseModel):
    collection: str
    results: list[UploadResult]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    collection: str = Field(pattern=COLLECTION_NAME)
    top_k: int | None = Field(default=None, ge=1, description="Default: DEFAULT_TOP_K, max: MAX_TOP_K")
    hybrid: bool | None = Field(default=None, description="Default: HYBRID_ENABLED")
    rerank: bool | None = Field(
        default=None,
        description="Override reranker for this request. Default: on when RERANKER=local is loaded. "
                    "true with no loaded reranker is ignored (fusion order).",
    )


class SettingsOut(BaseModel):
    tunable: dict
    readonly: dict
    presets: list[dict]
    chunk_strategy: str


class BenchmarkCreate(BaseModel):
    run_name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    top_k: int = Field(default=5, ge=1, le=50)
    hybrid: bool | None = Field(default=None, description="Default: current HYBRID_ENABLED")
    collection: str = Field(default="llm-evals", pattern=COLLECTION_NAME)
    reuse_collection: bool = False
    limit: int | None = Field(default=None, ge=1, le=500, description="Smoke: only first N questions")
    notes: str | None = Field(default=None, max_length=2000)


class BenchmarkRunOut(BaseModel):
    id: str
    run_name: str
    status: str  # queued | running | completed | failed
    progress: int
    total: int
    message: str
    top_k: int
    hybrid: bool | None
    collection: str
    started_at: str | None = None
    finished_at: str | None = None
    summary: dict | None = None
    error: str | None = None
    artifacts: dict[str, str] | None = None


class SearchHit(BaseModel):
    chunk_id: int
    document_id: UUID
    filename: str
    section: str | None = Field(description="Section heading, or 'page N' for PDFs without an outline")
    page: int | None
    text: str
    score: float = Field(description="RRF score in hybrid mode, cosine similarity in vector mode")
    ranks: dict[str, int] = Field(description="1-based rank per retriever, e.g. {'vector': 1, 'keyword': 4}")


class SearchResponse(BaseModel):
    collection: str
    query: str
    mode: str
    hits: list[SearchHit]
    timings_ms: dict[str, float | None]


class Health(BaseModel):
    status: str
    database: str
    embedder: str
    provider: str
    model: str
    reranker: str = Field(default="off", description="off | ok | not ready: <reason>")
    reranker_model: str | None = None
