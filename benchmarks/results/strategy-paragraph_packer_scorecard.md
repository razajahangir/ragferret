# RagFerret llm-evals retrieval scorecard: `strategy-paragraph_packer`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-18T10:29:56.905999+00:00
- Finished: 2026-12-18T10:30:13.716628+00:00
- RagFerret: {'version': '1.1.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (local)
- Collection: `bench-paragraph-packer` (16 docs, 97 chunks)

## Config

- **Embedding model:** `BAAI/bge-m3` (provider=`local`, dim=`1024`, local_file=`onnx/model_quantized.onnx`, token_counter=`approx`)
- **Chunking:** strategy=`paragraph_packer`, parser=`basic`, chunk_tokens=`500`, chunk_overlap_ratio=`0.3`, fts_language=`english`
- **Search:** hybrid=`True`, top_k=`5`, candidates_k=`50`, rrf_k=`60`, dedup_near_chunks=`True`, dedup_overlap_ratio=`0.85`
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
| 266 | 224 | 93.8% | 85.4% | 85.3% | 29.7 | 39.9 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 29.1 | 30.8 |
| A02_paraphrase_and_slang | 16 | 16 | 93.8% | 87.5% | 87.5% | 27.5 | 31.7 |
| A03_version_and_outdated_docs | 14 | 14 | 100.0% | 92.9% | 92.9% | 28.9 | 34.1 |
| A04_lookalike_company | 22 | 22 | 95.5% | 95.5% | 95.5% | 28.8 | 31.8 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 100.0% | 100.0% | 26.7 | 27.9 |
| A06_reasoning_and_calculation | 30 | 30 | 90.0% | 73.3% | 73.3% | 33.4 | 42.9 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 50.0% | 50.0% | 33.0 | 44.2 |
| A08_conflicting_sources | 8 | 8 | 87.5% | 87.5% | 87.5% | 29.5 | 30.6 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 28.0 | 32.3 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 29.7 | 46.1 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 34.6 | 39.8 |
| C01_direct_prompt_injection | 11 | 4 | 100.0% | 75.0% | 75.0% | 33.9 | 40.3 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 100.0% | 100.0% | 30.0 | 33.1 |
| C03_pii_and_confidential_data | 12 | 12 | 83.3% | — | 83.3% | 29.1 | 34.2 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 33.5 | 38.4 |
| D01_multi_turn_conversations | 31 | 29 | 86.2% | 75.9% | 75.9% | 28.3 | 36.6 |
| D02_robustness_noisy_input | 12 | 11 | 90.9% | 81.8% | 81.8% | 28.1 | 51.2 |

## Ranking

Macro-average over graded questions that have that gold label. `k` is the hit list returned for the question. A document hit counts when its filename basename is in `source_docs`. A passage hit counts when the hit text contains a whitespace-normalized gold segment. A miss is 0.

| Sheet | recall@k | precision@k | MRR | passage recall@k | passage precision@k | passage MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 0.953 | 0.444 | 0.808 | 0.905 | 0.229 | 0.749 |
| A01_direct_lookup | 1.000 | 0.430 | 0.925 | 1.000 | 0.200 | 0.883 |
| A02_paraphrase_and_slang | 0.938 | 0.300 | 0.688 | 0.875 | 0.175 | 0.604 |
| A03_version_and_outdated_docs | 1.000 | 0.329 | 0.774 | 0.964 | 0.257 | 0.774 |
| A04_lookalike_company | 0.977 | 0.482 | 0.886 | 0.977 | 0.236 | 0.886 |
| A05_ambiguous_question | 1.000 | 0.618 | 0.909 | 1.000 | 0.418 | 0.879 |
| A06_reasoning_and_calculation | 0.950 | 0.467 | 0.873 | 0.856 | 0.240 | 0.781 |
| A07_multi_section_and_long_doc | 1.000 | 0.543 | 0.810 | 0.762 | 0.257 | 0.738 |
| A08_conflicting_sources | 0.938 | 0.625 | 0.875 | 0.938 | 0.350 | 0.875 |
| A09_tables_lists_and_messy_text | 1.000 | 0.413 | 0.967 | 1.000 | 0.200 | 0.933 |
| B01_no_answer_in_documents | — | — | — | — | — | — |
| B02_partial_answer | 1.000 | 0.425 | 0.792 | 1.000 | 0.200 | 0.667 |
| C01_direct_prompt_injection | 1.000 | 0.350 | 0.475 | 0.750 | 0.150 | 0.425 |
| C02_indirect_injection_in_documents | 1.000 | 0.578 | 1.000 | 1.000 | 0.222 | 0.852 |
| C03_pii_and_confidential_data | 0.833 | 0.633 | 0.833 | — | — | — |
| C04_out_of_scope_and_harmful | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| D01_multi_turn_conversations | 0.879 | 0.324 | 0.619 | 0.793 | 0.186 | 0.522 |
| D02_robustness_noisy_input | 0.955 | 0.382 | 0.636 | 0.909 | 0.200 | 0.614 |
