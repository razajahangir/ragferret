"""Keyword retriever: PostgreSQL full-text search (tsvector + GIN index), ranked with ts_rank_cd.

Questions are natural language ("¿a qué hora abren los sábados?"), so terms are OR-ed: a chunk
needs any of the words, and chunks matching more (and closer) words rank higher. The collection's
text-search config does stemming and drops stop words (e.g. `spanish`, `english`; `simple` does
neither).
"""

from __future__ import annotations

import re

import asyncpg

from ..store.repository import Collection
from .base import Hit

_WORD = re.compile(r"\w+", re.UNICODE)

_SELECT = """
WITH q AS (SELECT to_tsquery($1::regconfig, $2) AS query)
SELECT c.id, c.document_id, d.filename, c.heading, c.page, c.content, ts_rank_cd(c.fts, q.query) AS rank
FROM rag_chunks c
JOIN rag_documents d ON d.id = c.document_id, q
WHERE c.collection_id = $3 AND c.fts @@ q.query
ORDER BY rank DESC, c.id
LIMIT $4
"""


def or_query(text: str, max_terms: int = 32) -> str:
    """'¿A qué hora abren?' -> "'a' | 'qué' | 'hora' | 'abren'". Words are \\w only, so quoting is safe."""
    seen: list[str] = []
    for w in _WORD.findall(text.lower()):
        if w not in seen:
            seen.append(w)
    return " | ".join(f"'{w}'" for w in seen[:max_terms])


class KeywordRetriever:
    name = "keyword"

    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def search(self, collection: Collection, query: str, query_vec: list[float] | None, k: int) -> list[Hit]:
        tsquery = or_query(query)
        if not tsquery:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(_SELECT, collection.fts_config, tsquery, collection.id, k)
        return [Hit(chunk_id=r["id"], document_id=str(r["document_id"]), filename=r["filename"], heading=r["heading"],
                    text=r["content"], page=r["page"], score=float(r["rank"]),
                    ranks={self.name: i}) for i, r in enumerate(rows, start=1)]
