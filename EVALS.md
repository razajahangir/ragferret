# Retrieval evaluation

RAGFerret is scored on **retrieval**: did `POST /search` return the gold documents and gold passages from [llm-evals](https://github.com/razajahangir/llm-evals)? The server does not generate an answer, and these numbers do not score `must_include`, `must_not_include`, or `expected_behavior`.

Raw scorecards, configs, and CSVs live in [benchmarks/results/](benchmarks/results/). How to reproduce a run: [benchmarks/README.md](benchmarks/README.md).

## The baseline

Compare every new run to **`default`**. That profile is the product default, and it is the number to quote unless you say which knob you changed.

| Knob | Baseline value |
|---|---|
| Chunking | `sentence_packer` |
| `CHUNK_TOKENS` | `300` |
| `CHUNK_OVERLAP_RATIO` | `0.3` |
| `TOKEN_COUNTER` | `approx` |
| Search | hybrid (vector + keyword), `top_k=5` |
| `CANDIDATES_K`, `RRF_K` | `50`, `60` |
| Near-duplicate collapse | on, `DEDUP_OVERLAP_RATIO=0.85` |
| Reranker | off |
| Embedding | `BAAI/bge-m3`, local ONNX int8, dim 1024 |
| Corpus | llm-evals `corpus/core` + `corpus/extended` (16 files), FTS `english` |
| Questions | 266 searched, **224 graded** |

**Baseline result, re-run 2026-12-18 on RAGFerret 1.1.0, llm-evals `ef8b397`:** retrieval ok **85.3% (191/224)**, document hit 93.8%, passage hit 85.4%.

A run matches the baseline when those settings match and retrieval ok is 85.3% on this commit of llm-evals. Changing chunk strategy, chunk size, `top_k`, or the reranker makes a different profile. Say which one.

D01 multi-turn rows are searched as single questions. RAGFerret has no chat history.

## What each number means

| Term | Meaning |
|---|---|
| Questions run | All 266 llm-evals questions were sent to `POST /search` |
| Graded | 224 questions that have `source_docs` and/or `gold_passage` |
| Not graded | 42 questions with no retrieval gold (mostly B01 abstain, C01/C04 injection/scope). Latency only |
| Document hit (`doc_hit`) | Every required source filename appears in the hit list |
| Passage hit (`passage_hit`) | Every gold passage segment (`@@`-split) appears inside some hit text (whitespace-normalized) |
| Retrieval ok (`retrieval_ok`) | Every check that applies (`doc_hit` / `passage_hit`) passes |
| Document recall@k | Unique gold filenames found, divided by the number of gold filenames. Macro-average. A miss is 0 |
| Document precision@k | Hits whose filename basename is a gold doc, divided by the number of hits. Several chunks from one gold file each count |
| Document MRR | `1 / rank` of the first gold-doc hit (rank 1 is the first hit), else 0 |
| Passage recall@k, precision@k, MRR | The same three scores for gold passage segments contained in a single hit's text. A question with no gold of that kind is left out of the mean |
| Latency | API `timings_ms.total` (median / p95 over all 266 searches) |

`k` is the hit list returned for that question. `doc_hit` stays the strict case where document recall@k is 1.

Sheet rates matter more than one overall %. Small sheets move a lot on 1–2 questions.

## How to run it

RAGFerret must already be ready (`/health/ready` is 200). The script ingests the corpus with the **server's current chunk strategy and chunk size**, then searches.

```bash
uv run python scripts/benchmark_llm_evals.py \
  --base-url http://127.0.0.1:8080 \
  --api-key "$RAG_API_KEY" \
  --from-env .env \
  --run-name default \
  --top-k 5 \
  --hybrid \
  --chunk-strategy sentence_packer \
  --out benchmarks/results
```

`--from-env .env` records the server settings on the scorecard. `--chunk-strategy` records which chunker you intended. The server itself must be on that strategy before ingest: set `CHUNK_STRATEGY` and restart, or choose it in the dashboard Settings lab and apply. Uploading the same bytes again is a duplicate and keeps the old chunks, so use a fresh collection (the default `llm-evals` collection is deleted and recreated unless you pass `--reuse-collection`).

Other published profiles:

```bash
# top_k=10, same ingest
uv run python scripts/benchmark_llm_evals.py \
  --from-env .env --reuse-collection --top-k 10 --hybrid --run-name default-topk10

# reranker on (restart the API with RERANKER=local first)
uv run python scripts/benchmark_llm_evals.py \
  --from-env .env --reuse-collection --top-k 5 --hybrid --run-name default-rerank --reranker local
```

Full flag list: [benchmarks/README.md](benchmarks/README.md).

## Published profiles

All of these use the baseline chunker: `sentence_packer`, `CHUNK_TOKENS=300`, overlap `0.3`. The only knobs that change are `top_k` and the reranker.

| Profile | top_k | Reranker | retrieval_ok | doc_hit | passage_hit | Latency median | Latency p95 | Artifacts |
|---|---|---|---:|---:|---:|---:|---:|---|
| `default` | 5 | off | 85.3% (191/224) | 93.8% | 85.4% | 44.6 ms | 69.5 ms | [scorecard](benchmarks/results/default_scorecard.md) · [config](benchmarks/results/default_config.json) · [csv](benchmarks/results/default_results.csv) |
| `default-rerank` | 5 | `Xenova/bge-reranker-base` int8 | 85.7% (192/224) | 96.4% | 84.9% | 545.2 ms | 793.7 ms | [scorecard](benchmarks/results/default-rerank_scorecard.md) · [config](benchmarks/results/default-rerank_config.json) · [csv](benchmarks/results/default-rerank_results.csv) |
| `default-topk10` | 10 | off | 92.4% (207/224) | 97.8% | 92.0% | 44.1 ms | 72.4 ms | [scorecard](benchmarks/results/default-topk10_scorecard.md) · [config](benchmarks/results/default-topk10_config.json) · [csv](benchmarks/results/default-topk10_results.csv) |
| `quality` | 10 | `Xenova/bge-reranker-base` int8 | 92.4% (207/224) | 97.8% | 92.0% | 511.8 ms | 753.6 ms | [scorecard](benchmarks/results/quality_scorecard.md) · [config](benchmarks/results/quality_config.json) · [csv](benchmarks/results/quality_results.csv) |

| Profile | recall@k | precision@k | MRR | passage recall@k | passage precision@k | passage MRR |
|---|---:|---:|---:|---:|---:|---:|
| `default` | 0.953 | 0.444 | 0.808 | 0.905 | 0.229 | 0.749 |
| `default-rerank` | 0.973 | 0.488 | 0.809 | 0.894 | 0.227 | 0.745 |
| `default-topk10` | 0.982 | 0.341 | 0.811 | 0.950 | 0.122 | 0.752 |
| `quality` | 0.982 | 0.341 | 0.810 | 0.950 | 0.122 | 0.751 |

### Where `default` is weak

| Sheet | retrieval_ok | Note |
|---|---:|---|
| A01 direct lookup | 100% | Baseline facts |
| A06 reasoning / calculation | 73.3% | Often needs several rule chunks |
| A07 multi-section / long doc | 50.0% | Needs 2–3 gold passages; top_k=5 fills with near-duplicates and stale docs |

Raising `top_k` to 10 moves overall retrieval ok from 85.3% to 92.4% and A07 from 50% to 71.4%. Turning the reranker on at `top_k=5` helps A07 a bit (50% to 64.3%) and adds about 500 ms median latency. At `top_k=10`, `quality` matches `default-topk10` on these retrieval metrics. Passage recall@k follows the same pattern (0.905 at top_k=5, 0.950 at top_k=10). Document precision@k falls at top_k=10 because the extra hits are often same-file chunks.

## Chunk size 500, still `sentence_packer`

Same search setup as `default`, with `CHUNK_TOKENS=500` and a fresh ingest.

| Run | Chunks | retrieval_ok | recall@k | MRR | Artifacts |
|---|---:|---:|---:|---:|---|
| `chunk500-default` | (see scorecard) | 85.3% (191/224) | 0.953 | 0.808 | [scorecard](benchmarks/results/chunk500-default_scorecard.md) · [config](benchmarks/results/chunk500-default_config.json) · [csv](benchmarks/results/chunk500-default_results.csv) |
| `strategy-sentence_packer` | 97 | 85.3% (191/224) | 0.953 | 0.808 | [scorecard](benchmarks/results/strategy-sentence_packer_scorecard.md) · [config](benchmarks/results/strategy-sentence_packer_config.json) · [csv](benchmarks/results/strategy-sentence_packer_results.csv) |

`strategy-sentence_packer` is the 2026-12-18 re-run at chunk size 500 (16 documents, 97 chunks, top_k=5, reranker off). Hit rates match `default` and `chunk500-default`. On this corpus, 500 tokens does not beat 300. The product default stays **300**.

Latency on that re-run was lower in absolute milliseconds (median 28.6 ms, p95 35.6 ms) than the earlier `default` row. Treat latency as relative inside one sitting, not as a cross-machine number.

## Chunking strategies

2026-12-18, RAGFerret 1.1.0, llm-evals `ef8b397`. Every row used the same server except `CHUNK_STRATEGY`: chunk size **500**, overlap **0.3**, hybrid, `top_k=5`, reranker off, 16 documents. Each strategy was ingested into its own collection, then the collection was removed. These rows are a comparison against `strategy-sentence_packer`. They do **not** replace the `default` baseline above, which is still chunk size 300.

| Strategy | Chunks | retrieval_ok | doc_hit | passage_hit | recall@k | precision@k | MRR | passage recall@k | Latency median | Latency p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sentence_packer` | 97 | 85.3% (191/224) | 93.8% | 85.4% | 0.953 | 0.444 | 0.808 | 0.905 | 28.6 ms | 35.6 ms |
| `paragraph_packer` | 97 | 85.3% (191/224) | 93.8% | 85.4% | 0.953 | 0.444 | 0.808 | 0.905 | 29.7 ms | 39.9 ms |
| `recursive` | 97 | 85.3% (191/224) | 93.8% | 85.4% | 0.953 | 0.444 | 0.810 | 0.905 | 30.8 ms | 39.1 ms |
| `hierarchical` | 31 | 94.6% (212/224) | 95.5% | 94.8% | 0.960 | 0.257 | 0.760 | 0.953 | 36.7 ms | 61.1 ms |

Passage precision@k / passage MRR: `sentence_packer` 0.229 / 0.749, `paragraph_packer` 0.229 / 0.749, `recursive` 0.229 / 0.751, `hierarchical` 0.223 / 0.751.

Artifacts: [sentence_packer](benchmarks/results/strategy-sentence_packer_scorecard.md) · [paragraph_packer](benchmarks/results/strategy-paragraph_packer_scorecard.md) · [recursive](benchmarks/results/strategy-recursive_scorecard.md) · [hierarchical](benchmarks/results/strategy-hierarchical_scorecard.md). Each scorecard has a matching `_config.json` and `_results.csv`.

At 500 tokens, sections in this corpus already fit inside one sentence-packed chunk, so `paragraph_packer` and `recursive` built the same 97-chunk index as `sentence_packer`. Retrieval ok is identical. `recursive` MRR moves by 0.002.

`hierarchical` merged sibling sections and stored 31 chunks. Passage hit rose from 85.4% to 94.8%. The sheets that were weak under `sentence_packer` moved the most: A07 multi-section 50% to 100%, A06 reasoning 73.3% to 96.7%. A03 version/outdated docs fell from 92.9% to 85.7%. Document precision@k fell from 0.444 to 0.257 and MRR from 0.808 to 0.760: a larger chunk is more likely to contain the gold passage, and the other four `top_k` slots more often name a different file.

`hierarchical` is available in Settings (`CHUNK_STRATEGY=hierarchical`). It is not the baseline until a run at chunk size 300, and a decision to change the default, say so.

## Out of scope

- Answer accuracy
- A leaderboard against other RAG systems
- Transfer to another embedding model, chunk size, or domain without re-running

If you change the embedding model, chunking, or hybrid search, re-run `scripts/benchmark_llm_evals.py` and keep the new `*_config.json` next to the scorecard.
