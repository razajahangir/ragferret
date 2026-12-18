<p align="center">
  <img src="docs/mascot.png" alt="RAGFerret" width="180" />
</p>

<h1 align="center">RAGFerret</h1>

<p align="center">
  <strong>Self-hosted hybrid RAG retrieval that ferrets out the right passages from your documents.</strong>
</p>

<p align="center">
  <a href="https://github.com/razajahangir/ragferret/actions/workflows/test.yml"><img src="https://github.com/razajahangir/ragferret/actions/workflows/test.yml/badge.svg" alt="Tests" /></a>
  <a href="https://github.com/razajahangir/ragferret/releases"><img src="https://img.shields.io/badge/release-v1.1.0-2a9aa8" alt="Release v1.1.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-7b6bb5" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/python-3.12+-3776ab" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/docker-ready-2496ed" alt="Docker ready" />
</p>

---

Upload PDF, Word, Markdown, or text files into collections and retrieve ranked passages over HTTP or from the built-in localhost dashboard. Runs in Docker with PostgreSQL (`pgvector` + full-text search) and local CPU embeddings (`BGE-M3` ONNX, no PyTorch) — or any OpenAI-compatible `/embeddings` API. No LlamaIndex or LangChain.

<p align="center">
  <img src="docs/pipeline.gif" alt="RAGFerret. Ingest goes upload, parse, chunker, embed, PostgreSQL. Search embeds the query, runs vector and keyword search, fuses them with RRF, optionally reranks, and returns top_k." width="1180" />
</p>

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) with Compose, and Git. Docker Desktop on Mac or Windows is enough. On Linux, install Docker Engine and the Compose plugin, and make sure `docker compose version` works.

The API stays on this computer only (`127.0.0.1`). Nothing is published to your network.

### 1. Get the code

```bash
git clone https://github.com/razajahangir/ragferret.git
cd ragferret
```

### 2. Start it

```bash
./scripts/install.sh
```

On Windows, run that in Git Bash or WSL, not in `cmd`.

The script:

1. Creates `.env` and fills in a random `RAG_API_KEY` and `POSTGRES_PASSWORD`. If `.env` already has those, it leaves them alone.
2. Builds the image and starts RagFerret plus PostgreSQL.
3. Waits until the API answers, then prints the dashboard URL and the API key.

The first start downloads the embedding model (about 590 MB). That can take a few minutes. Later starts reuse it.

### 3. Open the dashboard

Use the URL the script prints. The default is [http://127.0.0.1:8080/](http://127.0.0.1:8080/).

Paste the API key from the script output. That key is also in `.env` as `RAG_API_KEY`. To see it again:

```bash
grep '^RAG_API_KEY=' .env
```

Then, in the dashboard:

1. **Collections** — create one (any short name, for example `notes`).
2. **Documents** — upload a PDF, Word, Markdown, or `.txt` file.
3. **Search** — ask a question and read the passages that come back.

Settings and Benchmarks are optional. Chunk size and chunk strategy changes apply the next time a file is stored. Uploading the same bytes again keeps the old chunks. The four chunkers are under [How it works](#how-it-works).

Overview is service health: the database, the embedder, and the reranker.

<p align="center">
  <img src="docs/dashboard/overview.png" alt="Overview. Status, database, and embedder are ok. The local embedding model is BAAI/bge-m3." width="700" />
</p>

<p align="center">
  <img src="docs/dashboard/collections.png" alt="Collections. Create a collection, then see its model, document count, chunk count, and full-text language." width="700" />
</p>

<p align="center">
  <img src="docs/dashboard/documents.png" alt="Documents. Pick a collection and upload PDF, Word, Markdown, or text." width="700" />
</p>

<p align="center">
  <img src="docs/dashboard/search.png" alt="Search lab. A query, a collection, top_k, hybrid or vector mode, and an optional reranker override." width="700" />
</p>

### If something fails

| What you see | What to do |
| --- | --- |
| `docker: command not found` | Install Docker, then open a new terminal. |
| `permission denied` on `./scripts/install.sh` | `chmod +x scripts/install.sh` and run it again. |
| Port `8080` is already taken | Put another port in `.env`, for example `RAG_PORT=8081`, then run `./scripts/install.sh` again. Open `http://127.0.0.1:8081/`. |
| Dashboard loads, search says the model is not ready | The model is still downloading. Wait, or run `docker compose logs -f ragferret`. |
| You lost the API key | `grep '^RAG_API_KEY=' .env` |

Stop the stack with `docker compose down`. Your documents and the downloaded model stay. `docker compose down -v` deletes them.

<details>
<summary>Manual setup (same result, without the script)</summary>

```bash
cp .env.example .env
# Put a password and a key on their own lines (no inline comments):
#   POSTGRES_PASSWORD=...
#   RAG_API_KEY=...
# Generate each with: openssl rand -hex 18
docker compose up -d --build
```

Open `http://127.0.0.1:8080/` (or the port in `RAG_PORT`). Check the API with `curl -s 127.0.0.1:8080/health/ready`.

</details>

## Features

- **Hybrid search** — [BGE-M3](https://huggingface.co/BAAI/bge-m3) vectors + PostgreSQL full-text search, fused with Reciprocal Rank Fusion (RRF).
- **Chunking strategies** — `sentence_packer` (the default), `paragraph_packer`, `recursive`, and `hierarchical`. Switch them in the Settings lab or with `CHUNK_STRATEGY`. The new strategy is used the next time a file is stored. What each one does, and how they scored, is below and in [EVALS.md](EVALS.md).
- **Optional cross-encoder reranker** — local ONNX reranker, toggleable globally or per search request.
- **pgvector storage** — HNSW index per collection on PostgreSQL 14+.
- **Built-in localhost dashboard** — same container, bound to `127.0.0.1` only (not exposed on your LAN).
- **Multi-project API keys** — isolate collections per project on one shared server (`RAG_API_KEYS`).
- **Offline-capable Docker** — models cache once in `/models`; works without internet afterward.
- **Retrieval benchmarks** — evaluated on [llm-evals](https://github.com/razajahangir/llm-evals). The baseline (`default`: `sentence_packer`, 300 tokens, top_k 5, reranker off, retrieval ok 85.3%) and the chunking-strategy comparison are in [EVALS.md](EVALS.md).

API reference: [docs/api.md](docs/api.md) · Hosting & Caddy HTTPS: [docs/hosting.md](docs/hosting.md) · Security notes: [SECURITY.md](SECURITY.md) · Releases: [CHANGELOG.md](CHANGELOG.md).

Image tags for a release such as `v1.1.0` are `ghcr.io/razajahangir/ragferret:1.1.0` and `ghcr.io/razajahangir/ragferret:1`. The process is `python -m rag_service`, and PostgreSQL sits on an internal Docker network with no published port.

### Using the HTTP API directly

```bash
curl -s -X POST 127.0.0.1:8080/collections \
     -H "authorization: Bearer $RAG_API_KEY" -H 'content-type: application/json' \
     -d '{"name": "clinic", "fts_language": "spanish"}'

curl -s -X POST 127.0.0.1:8080/collections/clinic/documents \
     -H "authorization: Bearer $RAG_API_KEY" \
     -F files=@prices.docx -F files=@policies.pdf -F files=@hours.md

curl -s -X POST 127.0.0.1:8080/search \
     -H "authorization: Bearer $RAG_API_KEY" -H 'content-type: application/json' \
     -d '{"query": "Can I pay with Bizum?", "collection": "clinic", "top_k": 3}'
```

```json
{
  "collection": "clinic",
  "query": "Can I pay with Bizum?",
  "mode": "hybrid",
  "hits": [
    {
      "chunk_id": 5,
      "document_id": "3f0c…",
      "filename": "prices.docx",
      "section": "Clínica Dental Sol > Formas de pago",
      "page": null,
      "text": "Aceptamos tarjeta, efectivo y Bizum. …",
      "score": 0.0328,
      "ranks": {"vector": 1, "keyword": 1}
    }
  ],
  "timings_ms": {"embed": 27.9, "vector_search": 1.4, "keyword_search": 1.1, "fusion": 0.0, "dedup": 0.0, "rerank": null, "total": 29.4}
}
```

## Bring your own PostgreSQL

Any PostgreSQL 14+ with the [pgvector](https://github.com/pgvector/pgvector) extension (0.5+, for
HNSW) works. Tested with PostgreSQL 17 and pgvector 1.0.

```bash
docker run -d --name ragferret -p 127.0.0.1:8080:8080 -v ragferret-models:/models \
  -e DATABASE_URL=postgresql://user:password@db-host:5432/mydb \
  ghcr.io/razajahangir/ragferret:1
```

On startup the service runs `CREATE EXTENSION IF NOT EXISTS vector` and creates its tables and
indexes if they are missing. All tables are prefixed `rag_`, so it can share a database with
other applications.

If the database user may not create extensions, a superuser must run `CREATE EXTENSION vector;`
once; the startup error says so. Several replicas can start at the same time, because the schema
setup takes an advisory lock.

## Embedding providers

| | `EMBEDDING_PROVIDER=local` (default) | `EMBEDDING_PROVIDER=api` |
|---|---|---|
| Runs | BGE-M3 ONNX on CPU (onnxruntime + HF `tokenizers`, no torch) | Any OpenAI-compatible `POST {EMBEDDING_BASE_URL}/embeddings` |
| Downloads | Once, into `MODEL_DIR` (a volume), never into the image | Nothing, and model libraries are never imported |
| Settings | `MODEL_DIR`, `ALLOW_DOWNLOAD`, `LOCAL_MODEL_FILE`, `EMBED_THREADS` | `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY` |

### The local model

| `LOCAL_MODEL_FILE` | Download | RAM | Notes |
|---|---|---|---|
| `onnx/model_quantized.onnx` (default) | ~590 MB | ~1 GB | int8; 2-3× faster on CPU; slightly lower quality |
| `onnx/model.onnx` | ~2.3 GB | ~3 GB | fp32; matches the reference model |

Both come from [`Xenova/bge-m3`](https://huggingface.co/Xenova/bge-m3), an ONNX export of
`BAAI/bge-m3`. Dense vectors are the [CLS] token, L2-normalised. Measured on a laptop CPU (Intel
i5-12450H) with the int8 model and `EMBED_THREADS=4`:
- loading takes about 1.2 s
- embedding a query takes about 20-30 ms
- ingesting takes about 0.25 s per 300-token chunk

**When the model is downloaded:**
- `ALLOW_DOWNLOAD=true` (the default): the model is downloaded on first use. `/health/ready`
  returns 503 until it has loaded.
- `ALLOW_DOWNLOAD=false`: nothing is ever downloaded. If the files are missing, the service starts,
  but `/health/ready` and every embedding request explain what is missing and how to fetch it.
- For offline or air-gapped hosts, download it once ahead of time:

  ```bash
  docker compose --profile setup run --rm rag-prefetch      # or: python -m rag_service prefetch
  ```

  The internal database network has no internet, so in a locked-down deployment run the
  prefetch from a container on a network that has internet. The `rag-prefetch` service
  does that.

### One model per collection

Each collection records the embedding model and dimension it was created with. Uploading or
searching with a different model returns **409** instead of silently mixing vectors from
incompatible models. Use a new collection when you change models.

Both providers use `EMBEDDING_MODEL` as the model's identity. You can therefore switch between
local BGE-M3 and an API serving BGE-M3 (for example `EMBEDDING_MODEL=BAAI/bge-m3` on TEI or vLLM)
and keep the same collections. The dimension is checked on every response.

## API

| Method | Path | |
|---|---|---|
| `POST` | `/collections` | `{"name", "fts_language"?}`, which returns 201 (409 if it exists). Records the current model and dimension |
| `GET` | `/collections` | Includes document and chunk counts |
| `GET` | `/collections/{name}` | |
| `DELETE` | `/collections/{name}` | Deletes its documents, chunks and its vector index (204) |
| `POST` | `/collections/{name}/documents` | Multipart `files` (one or more). Returns one result per file (below) |
| `GET` | `/collections/{name}/documents` | |
| `DELETE` | `/collections/{name}/documents/{id}` | 204 |
| `POST` | `/search` | `{"query", "collection", "top_k"?, "hybrid"?}` |
| `GET` | `/health/live` | The process is up |
| `GET` | `/health/ready` | 200 only when the database answers **and** the embedder can embed; otherwise 503 with the reason |

**Upload results.** Each file gets `{filename, status, document_id, chunk_count, timings_ms}`.
`timings_ms` has `parse`, `chunk`, `embed`, `store` and `total`. The status is one of:

- **`created`**: a new document.
- **`duplicate`**: the same bytes (SHA-256) are already in the collection. Nothing is parsed,
  embedded or stored, and the existing document's id is returned.
- **`replaced`**: the same filename with new content. The old document and its chunks are replaced
  in one transaction.
- **`error`**: the file failed, with `error` and `error_status`:
  - 415: unsupported type
  - 422: unreadable or empty
  - 413: larger than `MAX_UPLOAD_MB`

  The other files in the request are still processed.

Concurrent uploads of the same file are safe. The duplicate and replace decision is made inside
the write transaction, under a per-collection lock.

**Search hits.** Each hit has `filename`, `section` (the heading path, or `page N` for PDFs
without an outline), `page`, `text`, `score` and `ranks`. `score` is the RRF score in hybrid mode,
the cosine similarity in vector mode, and the reranker's relevance probability (0..1) when the
reranker ran (`mode` then ends in `+rerank`). `ranks` gives the 1-based rank in each retriever (and
`rerank`). `timings_ms` covers `embed`, `vector_search`, `keyword_search`, `fusion`, `dedup` (null
when near-duplicate collapse is off), `rerank` (null when the reranker is off or did not
run) and `total`.

**Reranker (optional).** `RERANKER=local` scores the first `RERANK_CANDIDATES` fused hits with a
cross-encoder (default `Xenova/bge-reranker-base`, int8 ONNX, CPU), sorts by that score and drops
hits below `RERANK_MIN_SCORE`. Unlike RRF scores, these scores are comparable between queries, so a
threshold can remove unrelated passages, and a question the documents don't answer can return no
hits at all. `RERANKER=none` turns it off. The model downloads like the embedding model (`prefetch`,
or `ALLOW_DOWNLOAD=true`) and loads in the background; until it is loaded, or if it fails, search
answers in fusion order and `/health/ready` shows `reranker: not ready`.

**Authentication.** The server refuses to start unless `RAG_API_KEY` or `RAG_API_KEYS` is set.
Requests then need `Authorization: Bearer <key>` on everything except `/health/*` and `/version`.
`RAG_API_KEY` is single-key mode: that key uses the default project. `RAG_API_KEYS` is
`project:key` pairs separated by commas, and each key can use only its own project's collections.
`RAG_ALLOW_NO_AUTH=true` is the explicit switch for an open API, which still sees only the default
project.

## How it works

**Parsing** (`rag_service/parsing/`, `PARSER_BACKEND=basic`):

| Format | Library | Sections come from |
|---|---|---|
| `.pdf` | pypdf | One per page; headings from the PDF outline (bookmarks) when there is one. A sentence that runs over a page break is moved whole to the next page. No OCR. |
| `.docx` | python-docx | `Heading 1-9` / `Title` styles. Tables become `cell \| cell` lines; list items become `- item` |
| `.md` | built-in | `#` and setext headings, as a path (`Precios > Adultos`). Front matter, link targets and emphasis are removed; code is kept |
| `.txt` | built-in | No headings. UTF-8, UTF-16 (BOM) or Windows-1252 |

**Chunking** (`rag_service/chunking/`). `CHUNK_STRATEGY` picks the chunker. The default, and the published baseline, is `sentence_packer`. The Settings lab has the same four names: choose one and Apply. The choice is saved with the other settings.

| Strategy | What it packs |
|---|---|
| `sentence_packer` | Whole sentences, and never across a section. This is the baseline. |
| `paragraph_packer` | Paragraphs and list items. A block over the budget is sentence-packed. |
| `recursive` | Inside one section: a blank line, then a newline, then a sentence, then whitespace. |
| `hierarchical` | Consecutive sections that share a parent heading and the same page, while the combined text still fits. A section over the budget is sentence-packed. The stored heading is the shared parent, and each piece keeps its own heading in the text. |

All four share the Spanish/English sentence splitter (abbreviations such as `Sr.`, `Dra.`,
`p. ej.`, `e.g.`, initials, decimals, `¿¡`, `«»`, list items, and PDF soft wraps) and pack up to
`CHUNK_TOKENS` (300) with `CHUNK_OVERLAP_RATIO` (30%) of overlap in whole units. A unit longer
than the limit becomes its own chunk. The section heading is stored as metadata and prepended to
the text that is embedded and indexed.

A new strategy, chunk size, or overlap does not rewrite files already stored. Uploading the same
bytes again is a duplicate and keeps the old chunks. Upload new bytes, or delete the file and
upload it again, to rechunk.

On llm-evals at 500 tokens, `paragraph_packer` and `recursive` built the same 97 chunks as
`sentence_packer`, and retrieval ok stayed 85.3% (191/224). The sections in that corpus already
fit in one sentence-packed chunk. `hierarchical` merged sibling sections into 31 chunks. Retrieval
ok was 94.6% (212/224) and passage hit 94.8%. Document precision was 0.257 and MRR 0.760, against
0.444 and 0.808 for `sentence_packer`: a larger chunk is more likely to hold the gold passage, and
the other `top_k` slots more often name a different file. That comparison does not replace the
baseline. The number to quote is still the `default` profile: `sentence_packer`, 300 tokens,
retrieval ok 85.3%. Scorecards and how to reproduce a run are in [EVALS.md](EVALS.md).

<p align="center">
  <img src="docs/dashboard/settings.png" alt="Settings lab. Chunking is 300 tokens, overlap 0.3, approximate token counts. The active strategy is sentence_packer." width="700" />
</p>

Token counts are estimated (`TOKEN_COUNTER=approx`), so api mode needs no tokenizer. Use
`TOKEN_COUNTER=model` for exact BGE-M3 counts in local mode.

**Storage** (`rag_service/store/`): three tables, `rag_collections`, `rag_documents` and
`rag_chunks`.

- The `embedding` column has no fixed dimension. Each collection gets its own **partial HNSW
  index** on `embedding::vector(dim)`, and searches use the same expression. That means each
  collection's search is indexed, collections never mix, and different collections can use
  different dimensions.
- A generated `tsvector` column with a GIN index uses each collection's text-search config
  (`fts_language`: `spanish`, `english`, `simple`, …).

**Search** (`rag_service/search/`):
1. The query is embedded.
2. The vector search (top `CANDIDATES_K`, cosine) and the keyword search (OR of the query's
   words, ranked with `ts_rank_cd`) run concurrently.
3. RRF fuses the two lists: `score = Σ 1/(RRF_K + rank)`.
4. With `DEDUP_NEAR_CHUNKS=true` (default), same-document near-duplicate chunks are dropped so `top_k` covers different sections.
5. The top `top_k` results are returned (optionally after the reranker).

With `HYBRID_ENABLED=false`, or `"hybrid": false` in a request, only vector search runs.

## Configuration

Everything is set by environment variables (see [`.env.example`](.env.example) for all of them,
with comments). The service validates them at startup and exits with a readable list of problems
if anything is wrong.

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | *(required)* | `postgresql://user:pass@host:5432/db` |
| `EMBEDDING_PROVIDER` | `local` | `local` or `api` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-m3` / `1024` | Model identity stored on collections |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY` | | api mode (base URL required) |
| `MODEL_DIR` | `/models` | local mode: where the model lives (mount a volume) |
| `ALLOW_DOWNLOAD` | `true` | local mode: download on first use |
| `LOCAL_MODEL_REPO` / `_REVISION` / `_FILE` | `Xenova/bge-m3` / `main` / `onnx/model_quantized.onnx` | |
| `EMBED_THREADS`, `EMBED_BATCH_SIZE`, `EMBED_MAX_TOKENS` | `4`, `16`, `512` | |
| `CHUNK_STRATEGY` | `sentence_packer` | `sentence_packer`, `paragraph_packer`, `recursive`, or `hierarchical` |
| `CHUNK_TOKENS`, `CHUNK_OVERLAP_RATIO` | `300`, `0.3` | |
| `TOKEN_COUNTER` | `approx` | `model` = exact (local mode) |
| `FTS_LANGUAGE` | `simple` | Default text-search config for new collections |
| `HYBRID_ENABLED`, `CANDIDATES_K`, `RRF_K` | `true`, `50`, `60` | |
| `DEDUP_NEAR_CHUNKS`, `DEDUP_OVERLAP_RATIO` | `true`, `0.85` | Drop same-document near-duplicate chunks after fusion |
| `DEFAULT_TOP_K`, `MAX_TOP_K` | `5`, `50` | |
| `RAG_API_KEY` | | Bearer key for the default project. Required unless `RAG_API_KEYS` is set or no-auth is on |
| `RAG_API_KEYS` | | `project:key,project:key`. Each key is limited to that project |
| `RAG_ALLOW_NO_AUTH` | `false` | `true` starts with no API key |
| `MAX_UPLOAD_MB` | `50` | Per file |
| `HTTP_HOST`, `HTTP_PORT`, `LOG_LEVEL` | `0.0.0.0`, `8080`, `INFO` | |

Keep comments in env files on their own lines. `docker run --env-file` keeps an inline
`# comment` as part of the value, and Compose turns it into the value when the value is empty.

## Extending

- **Parser** (e.g. Docling for scanned PDFs and complex layouts): implement `Parser` (`extensions`
  plus `parse(data, filename) -> ParsedDocument`) and register a backend in
  `parsing/registry.py`.
- **Embedder**: implement `Embedder` (`model_id`, `dim`, `embed_documents`, `embed_query`,
  `check_ready`, `aclose`) and add it to `embedding/factory.py`.
- **Reranker**: implement `Reranker.rerank(query, hits, k)` (`search/base.py`; the local
  cross-encoder is `search/rerank.py`) and pass it to `SearchPipeline`.
- **Retriever or fusion**: `Retriever.search(collection, query, query_vec, k)` and `Fusion.fuse(...)`.

## Development

```bash
uv sync
uv run pytest -q tests/unit                     # no database, no model, no network
MODEL_DIR=./models uv run python -m rag_service prefetch   # optional: enables the real-model tests
RAG_TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/rag_test MODEL_DIR=./models uv run pytest -q
docker compose --profile test run --rm tests    # everything, in Docker, with no internet access
uvx ruff check .
```

### Retrieval evaluation (llm-evals)

RagFerret is scored on retrieval: document hit, passage hit, retrieval ok, plus recall@k, precision@k, and MRR. The baseline to quote is the `default` profile in [EVALS.md](EVALS.md): `sentence_packer`, `CHUNK_TOKENS=300`, hybrid search, `top_k=5`, reranker off, retrieval ok **85.3% (191/224)** on llm-evals. That file also records top_k 10, the reranker, chunk size 500, and the four chunking strategies. How to reproduce a run: [benchmarks/README.md](benchmarks/README.md).

<p align="center">
  <img src="docs/dashboard/benchmarks.png" alt="Benchmarks page. Shipped baselines: default 85.3% retrieval ok, default-rerank 85.7%, default-topk10 and quality 92.4%." width="700" />
</p>

```bash
uv run python scripts/benchmark_llm_evals.py \
  --api-key "$RAG_API_KEY" --from-env .env --run-name default --top-k 5 --hybrid
```

The integration tests drop and recreate the `rag_*` tables. They refuse to run unless the
database name contains `test`, and they create that database if it is missing.

The Docker image is multi-stage and runs as non-root user `rag` (uid 10001). The image is about
515 MB, mostly onnxruntime and numpy, and the model is never baked in.
`docker build --target test .` builds an image that also has the tests.

## Limitations

- No OCR: scanned PDFs without a text layer are rejected with a clear error.
- Uploads are processed one file at a time per request; embedding is CPU-bound in local mode.
- Keyword search ORs the query's words. It does not support phrase or boolean syntax yet.

## License

MIT, copyright Raza Jahangir. See [LICENSE](LICENSE). Third-party components and the model are listed in
[LICENSES.md](LICENSES.md).
