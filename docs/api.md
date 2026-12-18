# RagFerret HTTP API

Version 1.1.0 (`api` `1`). Interactive schemas are also at `/docs`.

A breaking change to this API needs a new major version. See [CHANGELOG.md](../CHANGELOG.md).

`GET /version` returns the running release:

```json
{"version": "1.1.0", "api": "1"}
```

## Authentication

`/health/live`, `/health/ready`, and `/version` are open.

Every other route needs `Authorization: Bearer <key>`. A missing or unknown key is `401`.

| Configuration | What the key can see |
|---|---|
| `RAG_API_KEY` | The default project. This is single-key mode. |
| `RAG_API_KEYS=alpha:<key>,acme:<key>` | Each key sees only the collections in its project. |
| Both | `RAG_API_KEY` stays on the default project. It does not see the others. |
| `RAG_ALLOW_NO_AUTH=true` and no keys | Open, and limited to the default project. |

Collection names are unique inside a project. Two projects can both have a collection named `kb`. A key that does not own a collection gets `404`, the same as a missing name.

Keys must be unique. A secret cannot contain a comma. In `RAG_API_KEYS` the project name is lowercase and the first `:` separates it from the secret.

## Endpoints

### `GET /health/live`

Process is up.

```json
{"status": "ok"}
```

### `GET /health/ready`

`200` when the database, the embedder, and (if enabled) the reranker are ready. `503` otherwise. Body:

| Field | Meaning |
|---|---|
| `status` | `ok` or `not_ready` |
| `database` | `ok` or `error: <type>` |
| `embedder` | `ok` or `not ready: <reason>` |
| `provider` | `local` or `api` |
| `model` | Embedding model id |
| `reranker` | `off`, `ok`, or `not ready: <reason>` |
| `reranker_model` | Model id, or `null` when the reranker is off |

### `GET /version`

No key. `{"version": "1.1.0", "api": "1"}`.

### `POST /collections`

Create a collection in the caller's project. `201` with a collection object.

```json
{"name": "clinic", "fts_language": "english"}
```

`name` is 1–64 characters: letters, digits, `_`, `.`, `-`, and must start with a letter or digit. `fts_language` is optional (default `FTS_LANGUAGE`) and must be a PostgreSQL text-search config name such as `simple`, `english`, or `spanish`.

`409` if that name already exists in this project. `422` if the name or the text-search config is invalid.

Collection object:

| Field | Meaning |
|---|---|
| `name` | Collection name |
| `embedding_model` | Model id stored with the collection |
| `embedding_dim` | Vector size |
| `fts_language` | Text-search config |
| `document_count` | Documents in the collection |
| `chunk_count` | Chunks in the collection |
| `created_at` | Timestamp, or `null` in the in-memory test double |

### `GET /collections`

Array of collection objects in the caller's project, ordered by name.

### `GET /collections/{name}`

One collection object. `404` if this project has no collection of that name.

### `DELETE /collections/{name}`

`204` on success. Deletes the documents and chunks with it. `404` if it is not in this project.

### `POST /collections/{name}/documents`

Multipart form, field name `files`, one or more PDF, DOCX, TXT, or Markdown files. `200` with one result per file. A bad file does not fail the whole request.

```json
{
  "collection": "clinic",
  "results": [
    {
      "filename": "hours.md",
      "status": "created",
      "document_id": "…",
      "chunk_count": 3,
      "timings_ms": {"parse": 1.0, "chunk": 1.0, "embed": 20.0, "store": 2.0, "total": 24.0},
      "error": null,
      "error_status": null
    }
  ]
}
```

`status` is `created`, `replaced` (same filename, new content), `duplicate` (same bytes already stored), or `error`.

| `error_status` | When |
|---|---|
| `413` | File is larger than `MAX_UPLOAD_MB` |
| `415` | File type is not supported |
| `422` | The file parsed to no text |

`404` if the collection is not in this project. `409` if the collection was built with a different embedding model than the one this process is running. `503` if the embedder is not ready. `502` if the remote embedding API fails.

### `GET /collections/{name}/documents`

Array of documents, ordered by filename.

| Field | Meaning |
|---|---|
| `id` | Document UUID |
| `filename` | Original filename |
| `content_type` | As uploaded, or `null` |
| `size_bytes` | Byte size |
| `chunk_count` | Chunks stored for this file |
| `title` | Title taken from the file, or `null` |
| `created_at` | Timestamp |

`404` if the collection is not in this project.

### `DELETE /collections/{name}/documents/{document_id}`

`204` on success. `404` if the document is not in that collection, or the collection is not in this project.

### `POST /search`

```json
{"query": "opening hours", "collection": "clinic", "top_k": 3, "hybrid": true}
```

| Field | Meaning |
|---|---|
| `query` | 1–2000 characters |
| `collection` | Name in the caller's project |
| `top_k` | Optional. Default `DEFAULT_TOP_K`. Must be ≤ `MAX_TOP_K` |
| `hybrid` | Optional. Default `HYBRID_ENABLED`. `false` is vector search only |
| `rerank` | Optional. Default: on when a local reranker is loaded. `false` skips rerank for this request; `true` requests it when loaded |

`200`:

```json
{
  "collection": "clinic",
  "query": "opening hours",
  "mode": "hybrid",
  "hits": [
    {
      "chunk_id": 5,
      "document_id": "…",
      "filename": "hours.md",
      "section": "Hours",
      "page": null,
      "text": "…",
      "score": 0.0328,
      "ranks": {"vector": 1, "keyword": 1}
    }
  ],
  "timings_ms": {
    "embed": 28.0,
    "vector_search": 1.4,
    "keyword_search": 1.1,
    "fusion": 0.0,
    "rerank": null,
    "total": 30.5
  }
}
```

`mode` is `hybrid` or `vector`, with `+rerank` when the reranker ran. `section` is a heading, or `page N` for a PDF page without an outline. `score` is the RRF score in hybrid mode and cosine similarity in vector mode. `ranks` is the 1-based rank from each retriever. `rerank` in `timings_ms` is `null` when the reranker is off.

`404` if the collection is not in this project. `422` if `query` or `top_k` is invalid. `409`, `503`, and `502` are the same cases as upload.

## Dashboard settings

Requires the default admin key (`RAG_API_KEY`, or open mode). Project-scoped keys from `RAG_API_KEYS` receive `403`.

### `GET /settings`

Tunable settings (no secrets), read-only server fields, embedding presets, and `chunk_strategy` (`sentence_packer`, `paragraph_packer`, `recursive`, or `hierarchical`). `chunk_strategy` is also in `tunable`, so `PATCH` can change it. The new strategy applies the next time a file is stored. Uploading the same bytes again is a duplicate and keeps the old chunks.

### `PATCH /settings`

Partial update of tunable fields. Persists overrides under `MODEL_DIR/dashboard-settings.json` and reloads embedder / chunker / search / reranker in-process.

`embedding_api_key` may be set for OpenAI-compatible embedding providers (never returned by `GET`; use `clear_embedding_api_key: true` to remove).

Postgres: send `database_host`, `database_port`, `database_user`, `database_name`, and optionally `database_password` (omit password to keep the current one), or a full `database_url`. Also `db_pool_min` / `db_pool_max`. Apply reconnects the pool; a bad DSN returns `422` and is not persisted. `GET` returns a redacted `database` summary (host/user/db, `password_set`) — never the password or DSN.

RagFerret’s own `RAG_API_KEY` and HTTP bind address stay env-only.

`422` if the combined settings are invalid (same rules as env validation).

## Benchmarks

Bearer auth required; starting a run (`POST /benchmarks/runs`) requires the default admin key (`403` for project-scoped keys). One run at a time (`409` if another is active). Artifacts land in `MODEL_DIR/benchmarks/`.

### `GET /benchmarks/baselines`

Shipped llm-evals scorecard numbers from [EVALS.md](../EVALS.md).

### `GET /benchmarks/runs`

In-memory jobs plus completed runs found on disk.

### `GET /benchmarks/runs/{id}`

One run (live or disk).

### `POST /benchmarks/runs`

```json
{"run_name": "dashboard", "top_k": 5, "hybrid": true, "limit": 10, "reuse_collection": false}
```

Uses the **current** server settings (chunking, reranker, embeddings). Downloads the llm-evals corpus into `MODEL_DIR/llm-evals-cache` on first run. `limit` is optional (smoke). Returns `201` with a job object; poll `GET /benchmarks/runs/{id}` for progress.
