"""Vector retriever: cosine distance on the collection's partial HNSW index."""

from __future__ import annotations

import asyncpg
import numpy as np

from ..store.repository import Collection
from ..store.schema import vector_expr
from .base import Hit

_SELECT = """
SELECT c.id, c.document_id, d.filename, c.heading, c.page, c.content,
       1 - ({expr} <=> $1::vector({dim})) AS similarity
FROM rag_chunks c
JOIN rag_documents d ON d.id = c.document_id
WHERE c.collection_id = {cid}
ORDER BY {expr} <=> $1::vector({dim})
LIMIT $2
"""


class VectorRetriever:
    name = "vector"

    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    @staticmethod
    def sql(collection: Collection) -> str:
        # Collection id and dim are integers from our own table. They are formatted in (not bound)
        # so the planner can match the per-collection partial index.
        dim = int(collection.embedding_dim)
        return _SELECT.format(expr=vector_expr(dim), dim=dim, cid=int(collection.id))

    async def search(self, collection: Collection, query: str, query_vec: list[float] | None, k: int) -> list[Hit]:
        if query_vec is None:
            return []
        async with self.pool.acquire() as conn, conn.transaction():
            # HNSW returns at most ef_search rows; keep it above k.
            await conn.execute(f"SET LOCAL hnsw.ef_search = {min(1000, max(40, 2 * int(k)))}")
            rows = await conn.fetch(self.sql(collection), np.asarray(query_vec, dtype=np.float32), k)
        return [Hit(chunk_id=r["id"], document_id=str(r["document_id"]), filename=r["filename"], heading=r["heading"],
                    text=r["content"], page=r["page"], score=float(r["similarity"]),
                    ranks={self.name: i}) for i, r in enumerate(rows, start=1)]
