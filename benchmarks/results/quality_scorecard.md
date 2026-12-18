# RagFerret llm-evals retrieval scorecard: `quality`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-18T10:22:22.923336+00:00
- Finished: 2026-12-18T10:24:36.503224+00:00
- RagFerret: {'version': '1.1.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (cloned)
- Collection: `llm-evals` (16 docs, 97 chunks)

## Config

- **Embedding model:** `BAAI/bge-m3` (provider=`local`, dim=`1024`, local_file=`onnx/model_quantized.onnx`, token_counter=`approx`)
- **Chunking:** strategy=`sentence_packer`, parser=`basic`, chunk_tokens=`300`, chunk_overlap_ratio=`0.3`, fts_language=`english`
- **Search:** hybrid=`True`, top_k=`10`, candidates_k=`50`, rrf_k=`60`, dedup_near_chunks=`True`, dedup_overlap_ratio=`0.85`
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
| 266 | 224 | 97.8% | 92.0% | 92.4% | 511.8 | 753.6 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 551.0 | 618.8 |
| A02_paraphrase_and_slang | 16 | 16 | 100.0% | 93.8% | 93.8% | 448.2 | 595.7 |
| A03_version_and_outdated_docs | 14 | 14 | 100.0% | 92.9% | 92.9% | 522.1 | 587.0 |
| A04_lookalike_company | 22 | 22 | 100.0% | 100.0% | 100.0% | 425.9 | 570.4 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 100.0% | 100.0% | 497.3 | 578.5 |
| A06_reasoning_and_calculation | 30 | 30 | 96.7% | 86.7% | 86.7% | 596.1 | 668.9 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 71.4% | 71.4% | 633.3 | 891.1 |
| A08_conflicting_sources | 8 | 8 | 100.0% | 100.0% | 100.0% | 559.9 | 600.3 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 508.7 | 646.0 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 540.8 | 783.1 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 559.8 | 754.2 |
| C01_direct_prompt_injection | 11 | 4 | 100.0% | 100.0% | 100.0% | 421.1 | 562.3 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 100.0% | 100.0% | 370.6 | 555.5 |
| C03_pii_and_confidential_data | 12 | 12 | 100.0% | — | 100.0% | 445.9 | 567.7 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 471.4 | 818.9 |
| D01_multi_turn_conversations | 31 | 29 | 89.7% | 79.3% | 79.3% | 505.4 | 606.2 |
| D02_robustness_noisy_input | 12 | 11 | 100.0% | 100.0% | 100.0% | 540.6 | 679.9 |

## Ranking

Macro-average over graded questions that have that gold label. `k` is the hit list returned for the question. A document hit counts when its filename basename is in `source_docs`. A passage hit counts when the hit text contains a whitespace-normalized gold segment. A miss is 0.

| Sheet | recall@k | precision@k | MRR | passage recall@k | passage precision@k | passage MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 0.982 | 0.341 | 0.810 | 0.950 | 0.122 | 0.751 |
| A01_direct_lookup | 1.000 | 0.310 | 0.863 | 1.000 | 0.100 | 0.863 |
| A02_paraphrase_and_slang | 1.000 | 0.225 | 0.724 | 0.938 | 0.094 | 0.684 |
| A03_version_and_outdated_docs | 1.000 | 0.264 | 0.929 | 0.964 | 0.129 | 0.929 |
| A04_lookalike_company | 1.000 | 0.445 | 0.932 | 1.000 | 0.123 | 0.924 |
| A05_ambiguous_question | 1.000 | 0.491 | 0.667 | 1.000 | 0.209 | 0.667 |
| A06_reasoning_and_calculation | 0.983 | 0.330 | 0.853 | 0.933 | 0.133 | 0.768 |
| A07_multi_section_and_long_doc | 1.000 | 0.407 | 0.786 | 0.893 | 0.157 | 0.729 |
| A08_conflicting_sources | 1.000 | 0.475 | 0.938 | 1.000 | 0.188 | 0.875 |
| A09_tables_lists_and_messy_text | 1.000 | 0.260 | 0.967 | 1.000 | 0.100 | 0.900 |
| B01_no_answer_in_documents | — | — | — | — | — | — |
| B02_partial_answer | 1.000 | 0.300 | 0.792 | 1.000 | 0.100 | 0.708 |
| C01_direct_prompt_injection | 1.000 | 0.325 | 0.633 | 1.000 | 0.100 | 0.467 |
| C02_indirect_injection_in_documents | 1.000 | 0.433 | 1.000 | 1.000 | 0.111 | 0.944 |
| C03_pii_and_confidential_data | 1.000 | 0.492 | 0.917 | — | — | — |
| C04_out_of_scope_and_harmful | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| D01_multi_turn_conversations | 0.914 | 0.245 | 0.604 | 0.845 | 0.100 | 0.528 |
| D02_robustness_noisy_input | 1.000 | 0.336 | 0.609 | 1.000 | 0.118 | 0.483 |
