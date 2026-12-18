# RAGFerret llm-evals retrieval scorecard: `strategy-hierarchical`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-18T10:30:32.027413+00:00
- Finished: 2026-12-18T10:30:51.878519+00:00
- RAGFerret: {'version': '1.1.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (local)
- Collection: `bench-hierarchical` (16 docs, 31 chunks)

## Config

- **Embedding model:** `BAAI/bge-m3` (provider=`local`, dim=`1024`, local_file=`onnx/model_quantized.onnx`, token_counter=`approx`)
- **Chunking:** strategy=`hierarchical`, parser=`basic`, chunk_tokens=`500`, chunk_overlap_ratio=`0.3`, fts_language=`english`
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
| 266 | 224 | 95.5% | 94.8% | 94.6% | 36.7 | 61.1 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 37.6 | 41.3 |
| A02_paraphrase_and_slang | 16 | 16 | 100.0% | 100.0% | 100.0% | 34.5 | 40.0 |
| A03_version_and_outdated_docs | 14 | 14 | 92.9% | 85.7% | 85.7% | 39.0 | 44.3 |
| A04_lookalike_company | 22 | 22 | 100.0% | 100.0% | 100.0% | 35.5 | 51.4 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 100.0% | 100.0% | 27.5 | 37.0 |
| A06_reasoning_and_calculation | 30 | 30 | 96.7% | 96.7% | 96.7% | 35.7 | 44.4 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 100.0% | 100.0% | 51.1 | 72.4 |
| A08_conflicting_sources | 8 | 8 | 100.0% | 100.0% | 100.0% | 50.7 | 57.6 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 49.2 | 62.8 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 38.7 | 53.4 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 31.9 | 42.8 |
| C01_direct_prompt_injection | 11 | 4 | 75.0% | 75.0% | 75.0% | 44.0 | 69.7 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 100.0% | 100.0% | 46.6 | 68.1 |
| C03_pii_and_confidential_data | 12 | 12 | 91.7% | — | 91.7% | 35.0 | 46.6 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 30.0 | 32.5 |
| D01_multi_turn_conversations | 31 | 29 | 82.8% | 79.3% | 79.3% | 38.9 | 55.1 |
| D02_robustness_noisy_input | 12 | 11 | 100.0% | 100.0% | 100.0% | 42.2 | 66.4 |

## Ranking

Macro-average over graded questions that have that gold label. `k` is the hit list returned for the question. A document hit counts when its filename basename is in `source_docs`. A passage hit counts when the hit text contains a whitespace-normalized gold segment. A miss is 0.

| Sheet | recall@k | precision@k | MRR | passage recall@k | passage precision@k | passage MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 0.960 | 0.257 | 0.760 | 0.953 | 0.223 | 0.751 |
| A01_direct_lookup | 1.000 | 0.230 | 0.787 | 1.000 | 0.200 | 0.787 |
| A02_paraphrase_and_slang | 1.000 | 0.200 | 0.614 | 1.000 | 0.200 | 0.614 |
| A03_version_and_outdated_docs | 0.964 | 0.300 | 0.614 | 0.893 | 0.214 | 0.588 |
| A04_lookalike_company | 1.000 | 0.264 | 0.917 | 1.000 | 0.227 | 0.917 |
| A05_ambiguous_question | 1.000 | 0.400 | 0.848 | 1.000 | 0.418 | 0.848 |
| A06_reasoning_and_calculation | 0.983 | 0.227 | 0.806 | 0.983 | 0.220 | 0.806 |
| A07_multi_section_and_long_doc | 1.000 | 0.286 | 0.929 | 1.000 | 0.229 | 0.929 |
| A08_conflicting_sources | 1.000 | 0.400 | 0.812 | 1.000 | 0.375 | 0.812 |
| A09_tables_lists_and_messy_text | 1.000 | 0.213 | 0.933 | 1.000 | 0.200 | 0.933 |
| B01_no_answer_in_documents | — | — | — | — | — | — |
| B02_partial_answer | 1.000 | 0.250 | 0.729 | 1.000 | 0.200 | 0.729 |
| C01_direct_prompt_injection | 0.750 | 0.150 | 0.583 | 0.750 | 0.150 | 0.583 |
| C02_indirect_injection_in_documents | 1.000 | 0.289 | 0.889 | 1.000 | 0.222 | 0.889 |
| C03_pii_and_confidential_data | 0.917 | 0.400 | 0.861 | — | — | — |
| C04_out_of_scope_and_harmful | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| D01_multi_turn_conversations | 0.828 | 0.193 | 0.556 | 0.793 | 0.172 | 0.539 |
| D02_robustness_noisy_input | 1.000 | 0.236 | 0.583 | 1.000 | 0.218 | 0.583 |
