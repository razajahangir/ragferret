# How to run llm-evals retrieval benchmarks

Published numbers, settings, and terminology: **[RESULTS.md](RESULTS.md)**.

This harness scores **retrieval** against [llm-evals](https://github.com/razajahangir/llm-evals) (`doc_hit`, `passage_hit`, `retrieval_ok`). It does not generate answers.

## Metrics

| Check | Pass when |
|---|---|
| `doc_hit` | Every basename in `source_docs` (split on `\|`) appears in retrieved hit filenames |
| `passage_hit` | Every `gold_passage` segment (split on `@@`) is a whitespace-normalized substring of some hit `text` |
| `retrieval_ok` | Every check that applies (`doc_hit` / `passage_hit`) is yes |

Every question in the kit is searched (266 today). Rows without `source_docs` or `gold_passage` (~42: mostly B01 abstain and C01/C04 injection/scope) are latency-only and excluded from pass-rate denominators. Multi-turn sheet `D01` is queried as standalone questions — RagFerret has no chat history.

## Prerequisites

1. RagFerret running and ready (`docker compose up -d`, then `/health/ready` is 200).
2. `RAG_API_KEY` (or pass `--api-key`).
3. Network once, if you omit `--evals-dir` (script shallow-clones llm-evals into `.cache/llm-evals`).

## Run

```bash
# Headline default profile (top_k=5, reranker off)
uv run python scripts/benchmark_llm_evals.py \
  --base-url http://127.0.0.1:8080 \
  --api-key "$RAG_API_KEY" \
  --from-env .env \
  --run-name default \
  --top-k 5 \
  --hybrid \
  --out benchmarks/results
```

```bash
# top_k=10 without restarting (same server)
uv run python scripts/benchmark_llm_evals.py \
  --from-env .env --reuse-collection --top-k 10 --hybrid --run-name default-topk10
```

For `default-rerank` / `quality`, restart the API with `RERANKER=local` (and prefetch the reranker if needed), then:

```bash
uv run python scripts/benchmark_llm_evals.py \
  --from-env .env --reuse-collection --top-k 5 --hybrid --run-name default-rerank --reranker local

uv run python scripts/benchmark_llm_evals.py \
  --from-env .env --reuse-collection --top-k 10 --hybrid --run-name quality --reranker local
```

`--reuse-collection` skips re-ingest when the collection already has documents. Add `--force-reingest` after changing chunk settings.

Smoke test a slice:

```bash
uv run python scripts/benchmark_llm_evals.py --limit 5 --sheets A01_direct_lookup --run-name smoke
```

## Outputs

| File | Contents |
|---|---|
| `<run>_results.csv` | One row per question: hits, ranks, timings, doc/passage/retrieval flags |
| `<run>_config.json` | Full provenance: versions, health, collection counts, declared server settings, search knobs |
| `<run>_scorecard.md` | Per-sheet rates, latency median/p95, and a config summary |

### Config provenance

Pass `--from-env` with the same `.env` you used to start the server so every scorecard records:

- Embedding model name (e.g. `BAAI/bge-m3`): provider, dim, local ONNX file, token counter
- Chunking: `sentence_packer`, `CHUNK_TOKENS`, `CHUNK_OVERLAP_RATIO`, parser, FTS language
- Search: hybrid, `top_k`, `CANDIDATES_K`, `RRF_K`, `DEDUP_NEAR_CHUNKS`
- Reranker: on/off, model, candidates, min score / min keep
- Corpus: llm-evals commit, collection document/chunk counts
- RagFerret `/version`

## Interpreting results

- High `doc_hit` but low `passage_hit` often means the right file was retrieved but the gold sentence was not in the returned chunks (chunk size / top_k / overlap).
- Failures concentrated in A03/A08 often mean outdated or unofficial docs outrank official ones.
- A04 failures often mean look-alike company chunks mixed into the top hits.
- Latency is wall-clock search time from the API `timings_ms.total` when present — compare median/p95 across profiles when enabling the reranker.
