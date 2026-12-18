# How to run llm-evals retrieval benchmarks

Published numbers, the baseline, and terminology: **[../EVALS.md](../EVALS.md)**.

This harness scores **retrieval** against [llm-evals](https://github.com/razajahangir/llm-evals) (`doc_hit`, `passage_hit`, `retrieval_ok`, plus recall@k, precision@k, and MRR). It does not generate answers.

## Metrics

| Check | Pass when |
|---|---|
| `doc_hit` | Every basename in `source_docs` (split on `\|`) appears in retrieved hit filenames |
| `passage_hit` | Every `gold_passage` segment (split on `@@`) is a whitespace-normalized substring of some hit `text` |
| `retrieval_ok` | Every check that applies (`doc_hit` / `passage_hit`) is yes |
| `recall_at_k` | Unique gold filenames found in the hit list, divided by the number of gold filenames |
| `precision_at_k` | Hits whose filename basename is a gold doc, divided by the number of hits |
| `mrr` | `1 / rank` of the first gold-doc hit (rank 1 is the first hit), else `0` |
| `passage_recall_at_k` | Gold passage segments found inside any one hit, divided by the number of segments |
| `passage_precision_at_k` | Hits that contain at least one gold segment, divided by the number of hits |
| `passage_mrr` | `1 / rank` of the first hit that contains a gold segment, else `0` |

`k` is the hit list actually returned for that question. Several chunks from one gold file each count toward precision and can set MRR. Scores are macro-averaged over graded questions that have that gold label. A question with no `source_docs` leaves the document scores empty; a question with no `gold_passage` leaves the passage scores empty. A miss is `0` and stays in the mean. `doc_hit` stays the strict case where document recall@k is 1.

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
| `<run>_results.csv` | One row per question: hits, ranks, timings, doc/passage/retrieval flags, and per-question recall@k, precision@k, and MRR |
| `<run>_config.json` | Full provenance: versions, health, collection counts, declared server settings, search knobs |
| `<run>_scorecard.md` | Per-sheet rates, ranking means, latency median/p95, and a config summary |

### Config provenance

Pass `--from-env` with the same `.env` you used to start the server so every scorecard records:

- Embedding model name (e.g. `BAAI/bge-m3`): provider, dim, local ONNX file, token counter
- Chunking: `CHUNK_STRATEGY` (`sentence_packer` by default), `CHUNK_TOKENS`, `CHUNK_OVERLAP_RATIO`, parser, FTS language
- Search: hybrid, `top_k`, `CANDIDATES_K`, `RRF_K`, `DEDUP_NEAR_CHUNKS`
- Reranker: on/off, model, candidates, min score / min keep
- Corpus: llm-evals commit, collection document/chunk counts
- RagFerret `/version`

## Interpreting results

- High `doc_hit` but low `passage_hit` often means the right file was retrieved but the gold sentence was not in the returned chunks (chunk size / top_k / overlap).
- Failures concentrated in A03/A08 often mean outdated or unofficial docs outrank official ones.
- A04 failures often mean look-alike company chunks mixed into the top hits.
- Latency is wall-clock search time from the API `timings_ms.total` when present — compare median/p95 across profiles when enabling the reranker.
