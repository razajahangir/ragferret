# RagFerret llm-evals retrieval scorecard: `default-rerank`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-18T10:19:51.082322+00:00
- Finished: 2026-12-18T10:22:18.277544+00:00
- RagFerret: {'version': '1.1.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (cloned)
- Collection: `llm-evals` (16 docs, 97 chunks)

## Config

- **Embedding model:** `BAAI/bge-m3` (provider=`local`, dim=`1024`, local_file=`onnx/model_quantized.onnx`, token_counter=`approx`)
- **Chunking:** strategy=`sentence_packer`, parser=`basic`, chunk_tokens=`300`, chunk_overlap_ratio=`0.3`, fts_language=`english`
- **Search:** hybrid=`True`, top_k=`5`, candidates_k=`50`, rrf_k=`60`, dedup_near_chunks=`True`, dedup_overlap_ratio=`0.85`
- **Reranker:** `ok`, model=`Xenova/bge-reranker-base`, candidates=`10`, min_score=`0.0`, min_keep=`0`

Declared fields (chunk size, RRF, etc.) come from `--from-env` / CLI and must match the running server. Observed fields come from `/health/ready`, `/version`, and the collection.

## Notes

- Retrieval-only: scores source_docs and gold_passage against POST /search hits.
- D01 multi-turn rows are queried as standalone questions (no conversation state).
- Rows without source_docs/gold_passage are recorded for latency but excluded from pass rates.

## Overall

All **266** llm-evals questions were searched. **224** have `source_docs` / `gold_passage` and are graded for retrieval. **42** have no retrieval gold (abstain / injection / out-of-scope rows) — latency only, not in the pass-rate denominator.

| Questions run | Graded | Doc hit | Passage hit | Retrieval ok | Latency median | Latency p95 |
|---|---|---|---|---|---|---|
| 266 | 224 | 96.4% | 84.9% | 85.7% | 545.2 | 793.7 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 622.8 | 738.2 |
| A02_paraphrase_and_slang | 16 | 16 | 100.0% | 87.5% | 87.5% | 558.1 | 800.0 |
| A03_version_and_outdated_docs | 14 | 14 | 100.0% | 92.9% | 92.9% | 647.6 | 810.3 |
| A04_lookalike_company | 22 | 22 | 100.0% | 100.0% | 100.0% | 559.3 | 802.0 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 90.9% | 90.9% | 510.9 | 728.0 |
| A06_reasoning_and_calculation | 30 | 30 | 90.0% | 73.3% | 73.3% | 646.7 | 800.1 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 64.3% | 64.3% | 634.5 | 844.6 |
| A08_conflicting_sources | 8 | 8 | 100.0% | 75.0% | 75.0% | 575.6 | 598.4 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 546.5 | 659.6 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 583.8 | 748.7 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 538.3 | 760.4 |
| C01_direct_prompt_injection | 11 | 4 | 100.0% | 75.0% | 75.0% | 466.5 | 600.2 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 88.9% | 88.9% | 333.6 | 568.2 |
| C03_pii_and_confidential_data | 12 | 12 | 100.0% | — | 100.0% | 446.8 | 626.8 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 508.4 | 827.2 |
| D01_multi_turn_conversations | 31 | 29 | 89.7% | 69.0% | 69.0% | 501.6 | 663.1 |
| D02_robustness_noisy_input | 12 | 11 | 90.9% | 90.9% | 90.9% | 529.5 | 726.1 |

## Ranking

Macro-average over graded questions that have that gold label. `k` is the hit list returned for the question. A document hit counts when its filename basename is in `source_docs`. A passage hit counts when the hit text contains a whitespace-normalized gold segment. A miss is 0.

| Sheet | recall@k | precision@k | MRR | passage recall@k | passage precision@k | passage MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 0.973 | 0.488 | 0.809 | 0.894 | 0.227 | 0.745 |
| A01_direct_lookup | 1.000 | 0.470 | 0.863 | 1.000 | 0.200 | 0.863 |
| A02_paraphrase_and_slang | 1.000 | 0.350 | 0.724 | 0.875 | 0.175 | 0.677 |
| A03_version_and_outdated_docs | 1.000 | 0.414 | 0.929 | 0.964 | 0.257 | 0.929 |
| A04_lookalike_company | 1.000 | 0.655 | 0.932 | 1.000 | 0.245 | 0.924 |
| A05_ambiguous_question | 1.000 | 0.564 | 0.667 | 0.955 | 0.400 | 0.667 |
| A06_reasoning_and_calculation | 0.933 | 0.467 | 0.848 | 0.800 | 0.227 | 0.748 |
| A07_multi_section_and_long_doc | 1.000 | 0.529 | 0.786 | 0.857 | 0.300 | 0.729 |
| A08_conflicting_sources | 1.000 | 0.700 | 0.938 | 0.875 | 0.325 | 0.875 |
| A09_tables_lists_and_messy_text | 1.000 | 0.480 | 0.967 | 1.000 | 0.200 | 0.900 |
| B01_no_answer_in_documents | — | — | — | — | — | — |
| B02_partial_answer | 1.000 | 0.475 | 0.792 | 1.000 | 0.200 | 0.708 |
| C01_direct_prompt_injection | 1.000 | 0.350 | 0.633 | 0.750 | 0.150 | 0.425 |
| C02_indirect_injection_in_documents | 1.000 | 0.622 | 1.000 | 0.944 | 0.200 | 0.944 |
| C03_pii_and_confidential_data | 1.000 | 0.683 | 0.917 | — | — | — |
| C04_out_of_scope_and_harmful | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| D01_multi_turn_conversations | 0.914 | 0.345 | 0.604 | 0.741 | 0.172 | 0.515 |
| D02_robustness_noisy_input | 0.955 | 0.436 | 0.609 | 0.955 | 0.218 | 0.483 |
