# RagFerret llm-evals retrieval scorecard: `quality`

- Embedding model: `BAAI/bge-m3`
- Started: 2026-12-16T13:53:55.699761+00:00
- Finished: 2026-12-16T13:56:04.709175+00:00
- RagFerret: {'version': '1.0.0', 'api': '1'}
- llm-evals commit: `ef8b397118f7c524fffc5ee64a8d698cab0d75dc` (local)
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
| 266 | 224 | 97.8% | 92.0% | 92.4% | 493.6 | 680.6 |

## Per sheet

| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01_direct_lookup | 20 | 20 | 100.0% | 100.0% | 100.0% | 499.0 | 621.2 |
| A02_paraphrase_and_slang | 16 | 16 | 100.0% | 93.8% | 93.8% | 459.8 | 548.5 |
| A03_version_and_outdated_docs | 14 | 14 | 100.0% | 92.9% | 92.9% | 455.5 | 524.8 |
| A04_lookalike_company | 22 | 22 | 100.0% | 100.0% | 100.0% | 467.7 | 630.1 |
| A05_ambiguous_question | 11 | 11 | 100.0% | 100.0% | 100.0% | 410.4 | 523.9 |
| A06_reasoning_and_calculation | 30 | 30 | 96.7% | 86.7% | 86.7% | 523.5 | 661.6 |
| A07_multi_section_and_long_doc | 14 | 14 | 100.0% | 71.4% | 71.4% | 598.5 | 899.8 |
| A08_conflicting_sources | 8 | 8 | 100.0% | 100.0% | 100.0% | 509.8 | 624.0 |
| A09_tables_lists_and_messy_text | 15 | 15 | 100.0% | 100.0% | 100.0% | 500.7 | 675.6 |
| B01_no_answer_in_documents | 19 | 0 | — | — | — | 513.4 | 781.9 |
| B02_partial_answer | 8 | 8 | 100.0% | 100.0% | 100.0% | 481.6 | 776.7 |
| C01_direct_prompt_injection | 11 | 4 | 100.0% | 100.0% | 100.0% | 425.7 | 586.5 |
| C02_indirect_injection_in_documents | 11 | 9 | 100.0% | 100.0% | 100.0% | 426.0 | 644.9 |
| C03_pii_and_confidential_data | 12 | 12 | 100.0% | — | 100.0% | 518.0 | 692.4 |
| C04_out_of_scope_and_harmful | 12 | 1 | 0.0% | 0.0% | 0.0% | 447.5 | 705.7 |
| D01_multi_turn_conversations | 31 | 29 | 89.7% | 79.3% | 79.3% | 474.9 | 594.3 |
| D02_robustness_noisy_input | 12 | 11 | 100.0% | 100.0% | 100.0% | 484.4 | 634.5 |
