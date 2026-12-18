# RagFerret llm-evals retrieval scorecard: `default-topk10`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-18T10:13:42.817149+00:00
- Finished: 2026-12-18T10:13:57.792778+00:00
- RagFerret: {'version': '1.1.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (cloned)
- Collection: `llm-evals` (16 docs, 97 chunks)

## Config

- **Embedding model:** `BAAI/bge-m3` (provider=`local`, dim=`1024`, local_file=`onnx/model_quantized.onnx`, token_counter=`approx`)
- **Chunking:** strategy=`sentence_packer`, parser=`basic`, chunk_tokens=`300`, chunk_overlap_ratio=`0.3`, fts_language=`english`
- **Search:** hybrid=`True`, top_k=`10`, candidates_k=`50`, rrf_k=`60`, dedup_near_chunks=`True`, dedup_overlap_ratio=`0.85`
- **Reranker:** `off`, model=`None`, candidates=`10`, min_score=`0.0`, min_keep=`0`

Declared fields (chunk size, RRF, etc.) come from `--from-env` / CLI and must match the running server. Observed fields come from `/health/ready`, `/version`, and the collection.

## Notes

- Retrieval-only: scores source_docs and gold_passage against POST /search hits.
- D01 multi-turn rows are queried as standalone questions (no conversation state).
- Rows without source_docs/gold_passage are recorded for latency but excluded from pass rates.

## Overall

All **266** llm-evals questions were searched. **224** have `source_docs` / `gold_passage` and are graded for retrieval. **42** have no retrieval gold (abstain / injection / out-of-scope rows) — latency only, not in the pass-rate denominator.

| Questions run | Graded | Doc hit | Passage hit | Retrieval ok | Latency median | Latency p95 |
|---|---|---|---|---|---|---|
| 266 | 224 | 97.8% | 92.0% | 92.4% | 44.1 | 72.4 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 47.0 | 53.3 |
| A02_paraphrase_and_slang | 16 | 16 | 100.0% | 93.8% | 93.8% | 48.9 | 63.6 |
| A03_version_and_outdated_docs | 14 | 14 | 100.0% | 92.9% | 92.9% | 47.5 | 54.4 |
| A04_lookalike_company | 22 | 22 | 100.0% | 100.0% | 100.0% | 49.5 | 67.9 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 100.0% | 100.0% | 36.7 | 52.2 |
| A06_reasoning_and_calculation | 30 | 30 | 96.7% | 86.7% | 86.7% | 53.5 | 75.9 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 71.4% | 71.4% | 63.6 | 75.0 |
| A08_conflicting_sources | 8 | 8 | 100.0% | 100.0% | 100.0% | 51.5 | 55.9 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 38.0 | 43.9 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 38.7 | 42.8 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 51.8 | 75.3 |
| C01_direct_prompt_injection | 11 | 4 | 100.0% | 100.0% | 100.0% | 54.4 | 83.8 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 100.0% | 100.0% | 39.6 | 41.2 |
| C03_pii_and_confidential_data | 12 | 12 | 100.0% | — | 100.0% | 40.6 | 57.6 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 41.5 | 52.5 |
| D01_multi_turn_conversations | 31 | 29 | 89.7% | 79.3% | 79.3% | 36.9 | 46.8 |
| D02_robustness_noisy_input | 12 | 11 | 100.0% | 100.0% | 100.0% | 40.0 | 97.8 |

## Ranking

Macro-average over graded questions that have that gold label. `k` is the hit list returned for the question. A document hit counts when its filename basename is in `source_docs`. A passage hit counts when the hit text contains a whitespace-normalized gold segment. A miss is 0.

| Sheet | recall@k | precision@k | MRR | passage recall@k | passage precision@k | passage MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 0.982 | 0.341 | 0.811 | 0.950 | 0.122 | 0.752 |
| A01_direct_lookup | 1.000 | 0.310 | 0.925 | 1.000 | 0.100 | 0.883 |
| A02_paraphrase_and_slang | 1.000 | 0.225 | 0.698 | 0.938 | 0.094 | 0.615 |
| A03_version_and_outdated_docs | 1.000 | 0.264 | 0.774 | 0.964 | 0.129 | 0.774 |
| A04_lookalike_company | 1.000 | 0.445 | 0.886 | 1.000 | 0.123 | 0.886 |
| A05_ambiguous_question | 1.000 | 0.491 | 0.909 | 1.000 | 0.209 | 0.879 |
| A06_reasoning_and_calculation | 0.983 | 0.330 | 0.873 | 0.933 | 0.133 | 0.785 |
| A07_multi_section_and_long_doc | 1.000 | 0.407 | 0.810 | 0.893 | 0.157 | 0.750 |
| A08_conflicting_sources | 1.000 | 0.475 | 0.875 | 1.000 | 0.188 | 0.875 |
| A09_tables_lists_and_messy_text | 1.000 | 0.260 | 0.967 | 1.000 | 0.100 | 0.933 |
| B01_no_answer_in_documents | — | — | — | — | — | — |
| B02_partial_answer | 1.000 | 0.300 | 0.792 | 1.000 | 0.100 | 0.667 |
| C01_direct_prompt_injection | 1.000 | 0.325 | 0.475 | 1.000 | 0.100 | 0.450 |
| C02_indirect_injection_in_documents | 1.000 | 0.433 | 1.000 | 1.000 | 0.111 | 0.852 |
| C03_pii_and_confidential_data | 1.000 | 0.492 | 0.853 | — | — | — |
| C04_out_of_scope_and_harmful | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| D01_multi_turn_conversations | 0.914 | 0.245 | 0.624 | 0.845 | 0.100 | 0.531 |
| D02_robustness_noisy_input | 1.000 | 0.336 | 0.636 | 1.000 | 0.118 | 0.614 |
