# How it works

**Parsing** (`rag_service/parsing/`, `PARSER_BACKEND=basic`):

| Format | Library | Sections come from |
|---|---|---|
| `.pdf` | pypdf | One per page; headings from the PDF outline (bookmarks) when there is one. A sentence that runs over a page break is moved whole to the next page. No OCR. |
| `.docx` | python-docx | `Heading 1-9` / `Title` styles. Tables become `cell \| cell` lines; list items become `- item` |
| `.md` | built-in | `#` and setext headings, as a path (`Precios > Adultos`). Front matter, link targets and emphasis are removed; code is kept |
| `.txt` | built-in | No headings. UTF-8, UTF-16 (BOM) or Windows-1252 |

**Chunking** (`rag_service/chunking/`). `CHUNK_STRATEGY` picks the chunker. The default, and the published baseline, is `sentence_packer`. The Settings lab has the same four names: choose one and Apply. The choice is saved with the other settings.

| Strategy | What it packs |
|---|---|
| `sentence_packer` | Whole sentences, and never across a section. This is the baseline. |
| `paragraph_packer` | Paragraphs and list items. A block over the budget is sentence-packed. |
| `recursive` | Inside one section: a blank line, then a newline, then a sentence, then whitespace. |
| `hierarchical` | Consecutive sections that share a parent heading and the same page, while the combined text still fits. A section over the budget is sentence-packed. The stored heading is the shared parent, and each piece keeps its own heading in the text. |

All four share the Spanish/English sentence splitter (abbreviations such as `Sr.`, `Dra.`, `p. ej.`, `e.g.`, initials, decimals, `¿¡`, `«»`, list items, and PDF soft wraps) and pack up to `CHUNK_TOKENS` (300) with `CHUNK_OVERLAP_RATIO` (30%) of overlap in whole units. A unit longer than the limit becomes its own chunk. The section heading is stored as metadata and prepended to the text that is embedded and indexed.

A new strategy, chunk size, or overlap does not rewrite files already stored. Uploading the same bytes again is a duplicate and keeps the old chunks. Upload new bytes, or delete the file and upload it again, to rechunk.

How the four strategies scored is in [EVALS.md](../EVALS.md). `sentence_packer` at 300 tokens stays the baseline.

Token counts are estimated (`TOKEN_COUNTER=approx`), so api mode needs no tokenizer. Use `TOKEN_COUNTER=model` for exact BGE-M3 counts in local mode.

**Storage** (`rag_service/store/`): three tables, `rag_collections`, `rag_documents` and `rag_chunks`.

- The `embedding` column has no fixed dimension. Each collection gets its own **partial HNSW index** on `embedding::vector(dim)`, and searches use the same expression. That means each collection's search is indexed, collections never mix, and different collections can use different dimensions.
- A generated `tsvector` column with a GIN index uses each collection's text-search config (`fts_language`: `spanish`, `english`, `simple`, …).

**Search** (`rag_service/search/`):

1. The query is embedded.
2. The vector search (top `CANDIDATES_K`, cosine) and the keyword search (OR of the query's words, ranked with `ts_rank_cd`) run concurrently.
3. RRF fuses the two lists: `score = Σ 1/(RRF_K + rank)`.
4. With `DEDUP_NEAR_CHUNKS=true` (default), same-document near-duplicate chunks are dropped so `top_k` covers different sections.
5. The top `top_k` results are returned (optionally after the reranker).

With `HYBRID_ENABLED=false`, or `"hybrid": false` in a request, only vector search runs.
