# llm-evals retrieval results

Published numbers for RagFerret on [llm-evals](https://github.com/razajahangir/llm-evals).

This is a **retrieval evaluation**, not an end-to-end answer evaluation. RagFerret returns ranked chunks. We check whether those chunks contain the gold documents and gold passages from llm-evals. We do **not** run an LLM and we do **not** score `must_include` / `must_not_include` / `expected_behavior`.

How to re-run: [README.md](README.md). Raw files: [results/](results/).

## What we measured

| Term | Meaning |
|---|---|
| Questions run | All 266 llm-evals questions were sent to `POST /search` |
| Graded | 224 questions that have `source_docs` and/or `gold_passage` |
| Not graded | 42 questions with no retrieval gold (mostly B01 abstain, C01/C04 injection/scope). Latency only |
| Document hit (`doc_hit`) | Every required source filename appears in the hit list |
| Passage hit (`passage_hit`) | Every gold passage segment (`@@`-split) appears inside some hit text (whitespace-normalized) |
| Retrieval ok (`retrieval_ok`) | All applicable doc/passage checks pass |
| Latency | API `timings_ms.total` (median / p95 over all 266 searches) |

Sheet rates matter more than one overall %. Small sheets move a lot on 1–2 questions.

## Shared settings (all profiles below)

| Setting | Value |
|---|---|
| Corpus | llm-evals `corpus/core` + `corpus/extended` (16 files), FTS language `english` |
| Embedding model | `BAAI/bge-m3`, provider `local`, ONNX int8 `onnx/model_quantized.onnx`, dim 1024 |
| Chunking | `sentence_packer`, `CHUNK_TOKENS=300`, `CHUNK_OVERLAP_RATIO=0.3`, `TOKEN_COUNTER=approx`, parser `basic` |
| Retrieval | hybrid on (vector + keyword), `CANDIDATES_K=50`, `RRF_K=60` |
| Near-duplicate collapse | `DEDUP_NEAR_CHUNKS=true`, `DEDUP_OVERLAP_RATIO=0.85` (same-document near-duplicates dropped after fusion) |
| Only knobs that change per profile | `top_k` and reranker on/off |

D01 multi-turn rows were searched as single questions (no chat history). RagFerret has no conversation state.

## Profiles

| Profile | top_k | Reranker | retrieval_ok | doc_hit | passage_hit | Latency median | Latency p95 | Artifacts |
|---|---|---|---:|---:|---:|---:|---:|---|
| `default` | 5 | off | 85.3% (191/224) | 93.8% | 85.4% | 29.3 ms | 39.7 ms | [scorecard](results/default_scorecard.md) · [config](results/default_config.json) · [csv](results/default_results.csv) |
| `default-rerank` | 5 | `Xenova/bge-reranker-base` int8 | 85.7% (192/224) | 96.4% | 84.9% | 481.8 ms | 690.7 ms | [scorecard](results/default-rerank_scorecard.md) · [config](results/default-rerank_config.json) · [csv](results/default-rerank_results.csv) |
| `default-topk10` | 10 | off | 92.4% (207/224) | 97.8% | 92.0% | 28.5 ms | 37.3 ms | [scorecard](results/default-topk10_scorecard.md) · [config](results/default-topk10_config.json) · [csv](results/default-topk10_results.csv) |
| `quality` | 10 | `Xenova/bge-reranker-base` int8 | 92.4% (207/224) | 97.8% | 92.0% | 493.6 ms | 680.6 ms | [scorecard](results/quality_scorecard.md) · [config](results/quality_config.json) · [csv](results/quality_results.csv) |

`default` matches Docker / docs defaults (`DEFAULT_TOP_K=5`, `RERANKER=none`).

### Weak sheets on `default` (top_k=5, no reranker)

| Sheet | retrieval_ok | Note |
|---|---:|---|
| A01 direct lookup | 100% | Baseline facts |
| A06 reasoning / calculation | 73.3% | Often needs several rule chunks |
| A07 multi-section / long doc | 50.0% | Needs 2–3 gold passages; top_k=5 fills with near-dups / stale docs |

Raising `top_k` to 10 moves overall retrieval_ok from 85.3% to 92.4% and A07 from 50% to 71.4%. Turning the reranker on at top_k=5 helps A07 a bit (50% → 64.3%) but adds ~450 ms median latency. At top_k=10, `quality` matches `default-topk10` on these retrieval metrics; the cost is latency.

## Chunk-size reference (not a product profile)

Same as `default`, but `CHUNK_TOKENS=500` and a fresh ingest (`llm-evals-chunk500` collection).

| Run | retrieval_ok | Artifacts |
|---|---:|---|
| `chunk500-default` | 85.3% (191/224) | [scorecard](results/chunk500-default_scorecard.md) · [config](results/chunk500-default_config.json) |

No overall gain vs chunk 300 on this corpus. Keep 300 as the documented default until another corpus shows a clear win.

## What these numbers are not

- Not answer accuracy
- Not a leaderboard vs other RAG systems
- Not transferable to other embedding models, chunk sizes, or domains without re-running
- Latency is from one local Docker CPU run; treat as relative (rerank vs no rerank), not absolute

If you change embedding model, chunking, or hybrid, re-run `scripts/benchmark_llm_evals.py` and keep the new `*_config.json` with the scorecard.
