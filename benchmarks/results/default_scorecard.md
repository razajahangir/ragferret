# RagFerret llm-evals retrieval scorecard: `default`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-16T13:49:38.727458+00:00
- Finished: 2026-12-16T13:49:54.924476+00:00
- RagFerret: {'version': '1.0.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (local)
- Collection: `llm-evals` (16 docs, 97 chunks)

## Config

- **Embedding model:** `BAAI/bge-m3` (provider=`local`, dim=`1024`, local_file=`onnx/model_quantized.onnx`, token_counter=`approx`)
- **Chunking:** strategy=`sentence_packer`, parser=`basic`, chunk_tokens=`300`, chunk_overlap_ratio=`0.3`, fts_language=`english`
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
| 266 | 224 | 93.8% | 85.4% | 85.3% | 29.3 | 39.7 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 29.6 | 37.0 |
| A02_paraphrase_and_slang | 16 | 16 | 93.8% | 87.5% | 87.5% | 28.8 | 36.9 |
| A03_version_and_outdated_docs | 14 | 14 | 100.0% | 92.9% | 92.9% | 29.7 | 34.8 |
| A04_lookalike_company | 22 | 22 | 95.5% | 95.5% | 95.5% | 30.1 | 33.1 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 100.0% | 100.0% | 24.9 | 28.7 |
| A06_reasoning_and_calculation | 30 | 30 | 90.0% | 73.3% | 73.3% | 33.7 | 41.8 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 50.0% | 50.0% | 38.8 | 51.0 |
| A08_conflicting_sources | 8 | 8 | 87.5% | 87.5% | 87.5% | 30.6 | 32.1 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 28.2 | 32.1 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 26.3 | 31.2 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 32.2 | 36.8 |
| C01_direct_prompt_injection | 11 | 4 | 100.0% | 75.0% | 75.0% | 34.6 | 38.5 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 100.0% | 100.0% | 28.3 | 33.5 |
| C03_pii_and_confidential_data | 12 | 12 | 83.3% | — | 83.3% | 28.8 | 34.1 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 26.2 | 32.9 |
| D01_multi_turn_conversations | 31 | 29 | 86.2% | 75.9% | 75.9% | 25.6 | 33.5 |
| D02_robustness_noisy_input | 12 | 11 | 90.9% | 81.8% | 81.8% | 28.9 | 54.6 |
