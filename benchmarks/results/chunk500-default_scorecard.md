# RagFerret llm-evals retrieval scorecard: `chunk500-default`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-16T13:56:48.958904+00:00
- Finished: 2026-12-16T13:57:04.151714+00:00
- RagFerret: {'version': '1.0.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (local)
- Collection: `llm-evals-chunk500` (16 docs, 97 chunks)

## Config

- **Embedding model:** `BAAI/bge-m3` (provider=`local`, dim=`1024`, local_file=`onnx/model_quantized.onnx`, token_counter=`approx`)
- **Chunking:** strategy=`sentence_packer`, parser=`basic`, chunk_tokens=`500`, chunk_overlap_ratio=`0.3`, fts_language=`english`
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
| 266 | 224 | 93.8% | 85.4% | 85.3% | 26.6 | 34.6 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 26.6 | 31.3 |
| A02_paraphrase_and_slang | 16 | 16 | 93.8% | 87.5% | 87.5% | 27.6 | 33.3 |
| A03_version_and_outdated_docs | 14 | 14 | 100.0% | 92.9% | 92.9% | 26.3 | 31.4 |
| A04_lookalike_company | 22 | 22 | 95.5% | 95.5% | 95.5% | 26.8 | 30.9 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 100.0% | 100.0% | 23.7 | 28.1 |
| A06_reasoning_and_calculation | 30 | 30 | 90.0% | 73.3% | 73.3% | 30.8 | 36.6 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 50.0% | 50.0% | 30.9 | 38.4 |
| A08_conflicting_sources | 8 | 8 | 87.5% | 87.5% | 87.5% | 28.1 | 29.2 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 24.8 | 28.6 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 25.1 | 26.6 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 30.0 | 31.3 |
| C01_direct_prompt_injection | 11 | 4 | 100.0% | 75.0% | 75.0% | 31.2 | 36.1 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 100.0% | 100.0% | 25.8 | 27.1 |
| C03_pii_and_confidential_data | 12 | 12 | 83.3% | — | 83.3% | 27.3 | 35.2 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 25.4 | 28.7 |
| D01_multi_turn_conversations | 31 | 29 | 86.2% | 75.9% | 75.9% | 23.7 | 28.0 |
| D02_robustness_noisy_input | 12 | 11 | 90.9% | 81.8% | 81.8% | 25.4 | 51.5 |
