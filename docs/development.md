# Development

## Extending

- **Parser** (e.g. Docling for scanned PDFs and complex layouts): implement `Parser` (`extensions` plus `parse(data, filename) -> ParsedDocument`) and register a backend in `parsing/registry.py`.
- **Embedder**: implement `Embedder` (`model_id`, `dim`, `embed_documents`, `embed_query`, `check_ready`, `aclose`) and add it to `embedding/factory.py`.
- **Reranker**: implement `Reranker.rerank(query, hits, k)` (`search/base.py`; the local cross-encoder is `search/rerank.py`) and pass it to `SearchPipeline`.
- **Retriever or fusion**: `Retriever.search(collection, query, query_vec, k)` and `Fusion.fuse(...)`.

## Tests

```bash
uv sync
uv run pytest -q tests/unit                     # no database, no model, no network
MODEL_DIR=./models uv run python -m rag_service prefetch   # optional: enables the real-model tests
RAG_TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/rag_test MODEL_DIR=./models uv run pytest -q
docker compose --profile test run --rm tests    # everything, in Docker, with no internet access
uvx ruff check .
```

The integration tests drop and recreate the `rag_*` tables. They refuse to run unless the database name contains `test`, and they create that database if it is missing.

The Docker image is multi-stage and runs as non-root user `rag` (uid 10001). The image is about 515 MB, mostly onnxruntime and numpy, and the model is never baked in. `docker build --target test .` builds an image that also has the tests.

## Retrieval evaluation

```bash
uv run python scripts/benchmark_llm_evals.py \
  --api-key "$RAG_API_KEY" --from-env .env --run-name default --top-k 5 --hybrid
```

What the numbers mean, and the published profiles: [EVALS.md](../EVALS.md). How to reproduce a run: [benchmarks/README.md](../benchmarks/README.md).
