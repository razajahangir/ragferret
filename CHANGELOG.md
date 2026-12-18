# Changelog

RAGFerret uses [semantic versioning](https://semver.org). The HTTP API's major version is the first number of the release (`1` in `1.0.0`) and the `api` field of `GET /version`.

A breaking change to a request, a response, or an authentication rule needs a new major version: `2.0.0`, git tag `v2.0.0`, and image tags `ghcr.io/razajahangir/ragferret:2.0.0` and `:2`. Adding a field or an endpoint can stay on the same major version.

## 1.2.0 — 2026-12-18

Switchable chunking (API stays compatible, `api` `1`).

- `CHUNK_STRATEGY` selects `sentence_packer` (default), `paragraph_packer`, `recursive`, or `hierarchical`. The Settings lab has the same control. A new strategy, chunk size, or overlap applies the next time a file is stored. Uploading the same bytes again is a duplicate and keeps the old chunks.
- Retrieval comparison for the four strategies is in [EVALS.md](EVALS.md). The published baseline stays `sentence_packer` at 300 tokens.

## 1.1.0 — 2026-12-16

Localhost admin dashboard and runtime controls (API stays compatible, `api` `1`).

- Built-in liquid-glass dashboard on `http://127.0.0.1:$RAG_PORT/` (same container): collections, documents, search lab, settings lab, benchmarks. UI routes live under `/ui/*` so they do not collide with the HTTP API.
- `GET`/`PATCH /settings` for in-process tunable config (chunking, search, reranker, embedding presets, embedding API key, PostgreSQL DSN). Overrides persist under `MODEL_DIR/dashboard-settings.json` (`0600`). Default admin key only; project-scoped keys get `403`.
- `POST /search` accepts optional `rerank` override.
- `GET`/`POST /benchmarks/runs` and `GET /benchmarks/baselines` for in-dashboard llm-evals retrieval jobs (`POST` requires the admin key).
- `./scripts/install.sh` creates `.env` secrets, starts Compose, and prints the dashboard URL + API key.

## 1.0.0 — 2026-12-16

First stable release.

- Upload, list, and delete collections and documents, and hybrid search, as documented in [docs/api.md](docs/api.md).
- `GET /version` returns `{"version": "1.0.0", "api": "1"}` and does not require a key.
- `RAG_API_KEY` is one key for the default project. Existing collections stay in that project.
- `RAG_API_KEYS` adds more keys. Each key is limited to its own project, so one server can hold several projects. The same collection name can exist in each.
