"""Storage interface (`DocumentStore`) and its PostgreSQL + pgvector implementation.

All SQL lives here and in search/. Collection ids and dimensions are integers read from the
database, so formatting them into SQL (needed for the per-collection partial index) is safe;
every user value is a bind parameter.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import asyncpg
import numpy as np

from ..chunking.base import Chunk
from .schema import create_vector_index_sql, drop_vector_index_sql


class CollectionExists(ValueError):
    pass


class InvalidFtsLanguage(ValueError):
    pass


@dataclass(frozen=True)
class Collection:
    id: int
    name: str
    embedding_model: str
    embedding_dim: int
    fts_config: str
    project: str = ""
    created_at: datetime | None = None
    document_count: int = 0
    chunk_count: int = 0


@dataclass(frozen=True)
class DocumentRecord:
    id: uuid.UUID
    collection_id: int
    filename: str
    content_hash: str
    size_bytes: int
    chunk_count: int
    content_type: str | None = None
    title: str | None = None
    created_at: datetime | None = None


@dataclass(frozen=True)
class SaveOutcome:
    status: str  # created | replaced | duplicate
    document: DocumentRecord  # the stored document (for duplicate: the one already there)


class DocumentStore(Protocol):
    """What ingestion needs from storage (unit tests use an in-memory fake)."""

    async def find_document_by_hash(self, collection_id: int, content_hash: str) -> DocumentRecord | None: ...

    async def save_document(self, collection: Collection, doc: DocumentRecord, chunks: Sequence[Chunk],
                            vectors: Sequence[Sequence[float]]) -> SaveOutcome:
        """Atomically: if the same content is already stored, store nothing ("duplicate"); else
        insert the document and its chunks, replacing a document with the same filename."""
        ...


def _collection(row) -> Collection:
    return Collection(id=row["id"], name=row["name"], embedding_model=row["embedding_model"],
                      embedding_dim=row["embedding_dim"], fts_config=str(row["fts_config"]),
                      project=row["project"], created_at=row["created_at"],
                      document_count=row.get("document_count", 0) or 0,
                      chunk_count=row.get("chunk_count", 0) or 0)


def _document(row) -> DocumentRecord:
    return DocumentRecord(id=row["id"], collection_id=row["collection_id"], filename=row["filename"],
                          content_hash=row["content_hash"], size_bytes=row["size_bytes"],
                          chunk_count=row["chunk_count"], content_type=row["content_type"], title=row["title"],
                          created_at=row["created_at"])


_COLLECTION_COLUMNS = """
    c.id, c.name, c.project, c.embedding_model, c.embedding_dim, c.fts_config, c.created_at,
    (SELECT count(*) FROM rag_documents d WHERE d.collection_id = c.id) AS document_count,
    (SELECT coalesce(sum(d.chunk_count), 0) FROM rag_documents d WHERE d.collection_id = c.id) AS chunk_count
"""


class PostgresStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def ping(self) -> None:
        async with self.pool.acquire() as conn:
            await conn.fetchval("SELECT 1")

    # ---------- collections ----------
    async def create_collection(self, name: str, embedding_model: str, embedding_dim: int,
                                fts_config: str, project: str = "") -> Collection:
        async with self.pool.acquire() as conn, conn.transaction():
            if not await conn.fetchval("SELECT 1 FROM pg_ts_config WHERE cfgname = $1", fts_config):
                raise InvalidFtsLanguage(f"unknown PostgreSQL text-search config {fts_config!r}")
            try:
                row = await conn.fetchrow(
                    "INSERT INTO rag_collections (project, name, embedding_model, embedding_dim, fts_config) "
                    "VALUES ($1, $2, $3, $4, $5::regconfig) RETURNING id, project, name, embedding_model, "
                    "embedding_dim, fts_config, created_at",
                    project, name, embedding_model, embedding_dim, fts_config)
            except asyncpg.UniqueViolationError:
                raise CollectionExists(f"collection {name!r} already exists") from None
            if sql := create_vector_index_sql(row["id"], embedding_dim):
                await conn.execute(sql)
        return _collection(row)

    async def get_collection(self, name: str, project: str = "") -> Collection | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {_COLLECTION_COLUMNS} FROM rag_collections c WHERE c.project = $1 AND c.name = $2",
                project, name)
        return _collection(row) if row else None

    async def list_collections(self, project: str = "") -> list[Collection]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT {_COLLECTION_COLUMNS} FROM rag_collections c WHERE c.project = $1 ORDER BY c.name",
                project)
        return [_collection(r) for r in rows]

    async def delete_collection(self, name: str, project: str = "") -> bool:
        async with self.pool.acquire() as conn, conn.transaction():
            cid = await conn.fetchval(
                "DELETE FROM rag_collections WHERE project = $1 AND name = $2 RETURNING id", project, name)
            if cid is None:
                return False
            await conn.execute(drop_vector_index_sql(cid))
        return True

    # ---------- documents ----------
    async def find_document_by_hash(self, collection_id: int, content_hash: str) -> DocumentRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM rag_documents WHERE collection_id = $1 AND content_hash = $2",
                                      collection_id, content_hash)
        return _document(row) if row else None

    async def find_document_by_filename(self, collection_id: int, filename: str) -> DocumentRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM rag_documents WHERE collection_id = $1 AND filename = $2",
                                      collection_id, filename)
        return _document(row) if row else None

    async def list_documents(self, collection_id: int) -> list[DocumentRecord]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM rag_documents WHERE collection_id = $1 ORDER BY filename",
                                    collection_id)
        return [_document(r) for r in rows]

    async def delete_document(self, collection_id: int, document_id: uuid.UUID) -> bool:
        async with self.pool.acquire() as conn:
            deleted = await conn.fetchval(
                "DELETE FROM rag_documents WHERE collection_id = $1 AND id = $2 RETURNING id",
                collection_id, document_id)
        return deleted is not None

    async def save_document(self, collection: Collection, doc: DocumentRecord, chunks: Sequence[Chunk],
                            vectors: Sequence[Sequence[float]]) -> SaveOutcome:
        rows = [(doc.id, collection.id, c.ordinal, c.heading, c.page, c.text, c.token_count, collection.fts_config,
                 np.asarray(v, dtype=np.float32)) for c, v in zip(chunks, vectors, strict=True)]
        async with self.pool.acquire() as conn, conn.transaction():
            # Serialise writes per collection, so concurrent uploads of the same file can't both
            # pass the duplicate check. Parsing and embedding (the slow part) still run in parallel.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('rag_collection'), $1::int)",
                               collection.id % 2_147_483_647)
            same = await conn.fetchrow("SELECT * FROM rag_documents WHERE collection_id = $1 AND content_hash = $2",
                                       collection.id, doc.content_hash)
            if same:
                return SaveOutcome("duplicate", _document(same))
            replaced = await conn.fetchval(
                "DELETE FROM rag_documents WHERE collection_id = $1 AND filename = $2 RETURNING id",
                collection.id, doc.filename)
            await conn.execute(
                "INSERT INTO rag_documents (id, collection_id, filename, content_hash, content_type, size_bytes, "
                "chunk_count, title) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                doc.id, collection.id, doc.filename, doc.content_hash, doc.content_type, doc.size_bytes,
                doc.chunk_count, doc.title)
            await conn.executemany(
                "INSERT INTO rag_chunks (document_id, collection_id, ordinal, heading, page, content, token_count, "
                "fts_config, embedding) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::regconfig, $9)", rows)
        return SaveOutcome("replaced" if replaced else "created", doc)
