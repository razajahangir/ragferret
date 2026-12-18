# Configuration

Everything is set by environment variables (see [`.env.example`](../.env.example) for all of them, with comments). The service validates them at startup and exits with a readable list of problems if anything is wrong.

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

Keep comments in env files on their own lines. `docker run --env-file` keeps an inline `# comment` as part of the value, and Compose turns it into the value when the value is empty.

The Settings lab can change the tunable fields (chunking, search, reranker, embedding preset) without a restart. A new chunk strategy, chunk size, or overlap applies the next time a file is stored. Uploading the same bytes again is a duplicate and keeps the old chunks.

Embedding providers: [embedding.md](embedding.md).
