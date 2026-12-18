<p align="center">
  <img src="docs/mascot.png" alt="RAGFerret" width="180" />
</p>

<h1 align="center">RAGFerret</h1>

<p align="center">
  <strong>Self-hosted hybrid RAG retrieval that ferrets out the right passages from your documents.</strong>
</p>

<p align="center">
  Self-hosted retrieval with a built-in eval lab. Tune and measure it on your own documents, without a GPU.
</p>

<p align="center">
  <a href="https://github.com/razajahangir/ragferret/actions/workflows/test.yml"><img src="https://github.com/razajahangir/ragferret/actions/workflows/test.yml/badge.svg" alt="Tests" /></a>
  <a href="https://github.com/razajahangir/ragferret/releases"><img src="https://img.shields.io/badge/release-v1.2.0-2a9aa8" alt="Release v1.2.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-7b6bb5" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/python-3.12+-3776ab" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/docker-ready-2496ed" alt="Docker ready" />
</p>

<p align="center">
  <img src="docs/dashboard/overview.png" alt="RAGFerret dashboard. Status, database, and embedder are ok. The local embedding model is BAAI/bge-m3." width="700" />
</p>

## Why RAGFerret

- **No GPU.** Local BGE-M3 is ONNX on CPU. No PyTorch.
- **No LangChain or LlamaIndex.** One HTTP API and the dashboard in the same container.
- **A real dashboard.** Collections, documents, search, settings, and benchmarks, bound to `127.0.0.1`.
- **Numbers you can re-run.** Retrieval on [llm-evals](https://github.com/razajahangir/llm-evals), written up in [EVALS.md](EVALS.md).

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
2. Builds the image and starts RAGFerret plus PostgreSQL.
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

<p align="center">
  <img src="docs/dashboard/collections.png" alt="Collections. Create a collection, then see its model, document count, chunk count, and full-text language." width="700" />
</p>

<p align="center">
  <img src="docs/dashboard/documents.png" alt="Documents. Pick a collection and upload PDF, Word, Markdown, or text." width="700" />
</p>

<p align="center">
  <img src="docs/dashboard/search.png" alt="Search lab. A query, a collection, top_k, hybrid or vector mode, and an optional reranker override." width="700" />
</p>

Settings and Benchmarks are optional. Chunk size and chunk strategy changes apply the next time a file is stored. Uploading the same bytes again keeps the old chunks.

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

Image tags for this release are `ghcr.io/razajahangir/ragferret:1.2.0` and `ghcr.io/razajahangir/ragferret:1`. The process is `python -m rag_service`. PostgreSQL stays on an internal Docker network.

## Features

- **Hybrid search** — [BGE-M3](https://huggingface.co/BAAI/bge-m3) vectors + PostgreSQL full-text search, fused with Reciprocal Rank Fusion (RRF).
- **Chunking strategies** — `sentence_packer` (the default), `paragraph_packer`, `recursive`, and `hierarchical`. Switch them in the Settings lab or with `CHUNK_STRATEGY`. The new strategy is used the next time a file is stored.
- **Optional cross-encoder reranker** — local ONNX reranker, toggleable globally or per search request.
- **pgvector storage** — HNSW index per collection on PostgreSQL 14+.
- **Built-in localhost dashboard** — same container, bound to `127.0.0.1` only (not exposed on your LAN).
- **Multi-project API keys** — isolate collections per project on one shared server (`RAG_API_KEYS`).
- **Offline-capable Docker** — models cache once in `/models`; works without internet afterward.
- **Retrieval benchmarks** — evaluated on [llm-evals](https://github.com/razajahangir/llm-evals). Profiles and how to reproduce a run are in [EVALS.md](EVALS.md).

### Chunking strategies

Same corpus, chunk size 500, top_k 5, reranker off. `sentence_packer` at 300 tokens is still the baseline. The rest of the metrics are in [EVALS.md](EVALS.md).

| Strategy | retrieval ok | |
|---|---:|---|
| `sentence_packer` | 85.3% | Baseline. Same hit rate at 300 and 500 tokens on this corpus. |
| `paragraph_packer` | 85.3% | Sections already fit, so the index matched `sentence_packer`. |
| `recursive` | 85.3% | Same index on this corpus. |
| `hierarchical` | 94.6% | Fewer, larger chunks. Passage hit goes up and precision goes down. Not the baseline. |

<p align="center">
  <img src="docs/dashboard/settings.png" alt="Settings lab. Chunking is 300 tokens, overlap 0.3, approximate token counts. The active strategy is sentence_packer." width="700" />
</p>

### Results at a glance

llm-evals, `sentence_packer`, 300 tokens, hybrid search. **85.3%** is the baseline at top_k 5. The same setup at top_k 10 reaches **92.4%** with about the same latency. The reranker adds about half a second and does not raise retrieval ok further at top_k 10.

| Profile | top_k | Reranker | retrieval ok | Latency median |
|---|---:|---|---:|---:|
| `default` | 5 | off | 85.3% (191/224) | 44.6 ms |
| `default-topk10` | 10 | off | 92.4% (207/224) | 44.1 ms |
| `default-rerank` | 5 | on | 85.7% (192/224) | 545 ms |
| `quality` | 10 | on | 92.4% (207/224) | 512 ms |

<p align="center">
  <img src="docs/dashboard/benchmarks.png" alt="Benchmarks page. Shipped baselines: default 85.3% retrieval ok, default-rerank 85.7%, default-topk10 and quality 92.4%." width="700" />
</p>

## API

| Method | Path | |
|---|---|---|
| `POST` | `/collections` | Create a collection |
| `POST` | `/collections/{name}/documents` | Upload files |
| `POST` | `/search` | `{"query", "collection", "top_k"?, "hybrid"?, "rerank"?}` |
| `GET` / `PATCH` | `/settings` | Tunable config, including chunk strategy. Admin key for `PATCH` |
| `GET` / `POST` | `/benchmarks/runs` | List or start an llm-evals run |
| `GET` | `/health/ready` | 200 when the database and the embedder are ready |

```bash
curl -s -X POST 127.0.0.1:8080/search \
     -H "authorization: Bearer $RAG_API_KEY" -H 'content-type: application/json' \
     -d '{"query": "Can I pay with Bizum?", "collection": "clinic", "top_k": 3}'
```

Full reference, including auth, upload statuses, and every endpoint: [docs/api.md](docs/api.md).

## More

- How a file becomes a chunk, and how search fuses the two lists: [docs/how-it-works.md](docs/how-it-works.md)
- Environment variables: [docs/configuration.md](docs/configuration.md)
- Local ONNX model and API embeddings: [docs/embedding.md](docs/embedding.md)
- Your own Postgres, and HTTPS in front: [docs/hosting.md](docs/hosting.md)
- Tests and extension points: [docs/development.md](docs/development.md)
- Security notes: [SECURITY.md](SECURITY.md) · Releases: [CHANGELOG.md](CHANGELOG.md)

## Limitations

- No OCR: scanned PDFs without a text layer are rejected with a clear error.
- Uploads are processed one file at a time per request; embedding is CPU-bound in local mode.
- Keyword search ORs the query's words. It does not support phrase or boolean syntax yet.

## License

MIT, copyright Raza Jahangir. See [LICENSE](LICENSE). Third-party components and the model are listed in
[LICENSES.md](LICENSES.md).
