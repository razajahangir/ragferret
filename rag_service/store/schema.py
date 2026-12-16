"""Database schema, created on startup if missing (idempotent, safe with several replicas).

Tables are prefixed `rag_` so the service can share a database with other applications.

The `embedding` column has no fixed dimension, so each collection can hold vectors of its own
size. Each collection gets its own partial HNSW index on `embedding::vector(dim)`, created with
the collection; searches use the same expression, so they are indexed and never mix collections.

`project` isolates collections that belong to different API keys. The default project is `''`,
which is what a single `RAG_API_KEY` uses. Names are unique inside a project, not across them.
"""

from __future__ import annotations

# pgvector's HNSW index supports up to 2000 dimensions for the `vector` type.
HNSW_MAX_DIM = 2000
_LOCK_KEY = 726_189_301  # pg_advisory_xact_lock key: one replica runs the DDL at a time

SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_collections (
    id              bigserial PRIMARY KEY,
    project         text NOT NULL DEFAULT '',
    name            text NOT NULL,
    embedding_model text NOT NULL,
    embedding_dim   integer NOT NULL CHECK (embedding_dim > 0),
    fts_config      regconfig NOT NULL DEFAULT 'simple',
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (project, name)
);

CREATE TABLE IF NOT EXISTS rag_documents (
    id            uuid PRIMARY KEY,
    collection_id bigint NOT NULL REFERENCES rag_collections (id) ON DELETE CASCADE,
    filename      text NOT NULL,
    content_hash  text NOT NULL,
    content_type  text,
    size_bytes    bigint NOT NULL,
    chunk_count   integer NOT NULL,
    title         text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (collection_id, content_hash),
    UNIQUE (collection_id, filename)
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id            bigserial PRIMARY KEY,
    document_id   uuid NOT NULL REFERENCES rag_documents (id) ON DELETE CASCADE,
    collection_id bigint NOT NULL REFERENCES rag_collections (id) ON DELETE CASCADE,
    ordinal       integer NOT NULL,
    heading       text,
    page          integer,
    content       text NOT NULL,
    token_count   integer NOT NULL,
    fts_config    regconfig NOT NULL,
    embedding     vector NOT NULL,
    fts           tsvector GENERATED ALWAYS AS
                  (to_tsvector(fts_config, coalesce(heading, '') || E'\\n' || content)) STORED
);

CREATE INDEX IF NOT EXISTS rag_chunks_fts_idx ON rag_chunks USING gin (fts);
CREATE INDEX IF NOT EXISTS rag_chunks_document_idx ON rag_chunks (document_id);
CREATE INDEX IF NOT EXISTS rag_chunks_collection_idx ON rag_chunks (collection_id);
"""

# Databases created before the project column had UNIQUE(name). Adding the column and swapping
# the unique key keeps those rows in the default project (''), which a single RAG_API_KEY still sees.
MIGRATE_PROJECT = """
ALTER TABLE rag_collections ADD COLUMN IF NOT EXISTS project text NOT NULL DEFAULT '';
ALTER TABLE rag_collections DROP CONSTRAINT IF EXISTS rag_collections_name_key;
CREATE UNIQUE INDEX IF NOT EXISTS rag_collections_project_name_key ON rag_collections (project, name);
"""


def vector_index_name(collection_id: int) -> str:
    return f"rag_chunks_hnsw_c{int(collection_id)}"


def vector_expr(dim: int) -> str:
    """The indexed expression. Integers only: safe to format into SQL."""
    return f"(embedding::vector({int(dim)}))"


def create_vector_index_sql(collection_id: int, dim: int) -> str | None:
    if dim > HNSW_MAX_DIM:
        return None  # exact (unindexed) search still works
    return (f"CREATE INDEX IF NOT EXISTS {vector_index_name(collection_id)} ON rag_chunks "
            f"USING hnsw ({vector_expr(dim)} vector_cosine_ops) WHERE collection_id = {int(collection_id)}")


def drop_vector_index_sql(collection_id: int) -> str:
    return f"DROP INDEX IF EXISTS {vector_index_name(collection_id)}"


async def bootstrap(conn) -> None:
    """Create the extension, tables and indexes if missing. Takes an advisory lock so that
    several replicas starting at once don't race on the DDL."""
    async with conn.transaction():
        await conn.execute(f"SELECT pg_advisory_xact_lock({_LOCK_KEY})")
        has_vector = await conn.fetchval("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        if not has_vector:
            available = await conn.fetchval("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
            if not available:
                raise RuntimeError("the pgvector extension is not installed on this PostgreSQL server "
                                   "(use an image such as pgvector/pgvector, or install pgvector)")
            try:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except Exception as e:
                raise RuntimeError("could not create the pgvector extension; ask a superuser to run "
                                   f"`CREATE EXTENSION vector;` in this database ({e})") from e
        await conn.execute(SCHEMA)
        await conn.execute(MIGRATE_PROJECT)
