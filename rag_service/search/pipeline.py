"""Search pipeline: embed query -> vector + keyword retrieval (concurrently) -> RRF fusion
-> optional near-duplicate collapse -> optional reranker (RERANKER=local) -> top_k."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from ..embedding.base import Embedder
from ..ingest import check_model
from ..store.repository import Collection
from .base import Fusion, Hit, Reranker, Retriever
from .dedup import collapse_near_duplicates

log = logging.getLogger("rag.search")


@dataclass
class SearchResult:
    hits: list[Hit]
    mode: str  # hybrid | vector, plus "+rerank" when the reranker ran
    timings_ms: dict[str, float | None] = field(default_factory=dict)


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


class SearchPipeline:
    def __init__(self, embedder: Embedder, vector: Retriever, keyword: Retriever, fusion: Fusion,
                 candidates_k: int = 50, hybrid_default: bool = True, reranker: Reranker | None = None,
                 dedup_near_chunks: bool = True, dedup_overlap_ratio: float = 0.85) -> None:
        self.embedder = embedder
        self.vector = vector
        self.keyword = keyword
        self.fusion = fusion
        self.candidates_k = candidates_k
        self.hybrid_default = hybrid_default
        self.reranker = reranker
        self.dedup_near_chunks = dedup_near_chunks
        self.dedup_overlap_ratio = dedup_overlap_ratio

    async def search(self, collection: Collection, query: str, top_k: int, hybrid: bool | None = None,
                     rerank: bool | None = None) -> SearchResult:
        check_model(collection, self.embedder)
        hybrid = self.hybrid_default if hybrid is None else hybrid
        # None = follow server config (reranker loaded means on); True requires a loaded reranker
        use_rerank = (self.reranker is not None) if rerank is None else bool(rerank)
        timings: dict[str, float | None] = {"embed": None, "vector_search": None, "keyword_search": None,
                                            "fusion": None, "dedup": None, "rerank": None}
        started = time.perf_counter()

        t = time.perf_counter()
        query_vec = await self.embedder.embed_query(query)
        timings["embed"] = _ms(t)

        async def timed(retriever: Retriever, key: str) -> list[Hit]:
            t0 = time.perf_counter()
            hits = await retriever.search(collection, query, query_vec, self.candidates_k)
            timings[key] = _ms(t0)
            return hits

        if hybrid:
            vector_hits, keyword_hits = await asyncio.gather(timed(self.vector, "vector_search"),
                                                             timed(self.keyword, "keyword_search"))
            t = time.perf_counter()
            by_id: dict[int, Hit] = {h.chunk_id: h for h in keyword_hits}
            by_id.update({h.chunk_id: h for h in vector_hits})
            fused = self.fusion.fuse({"vector": [h.chunk_id for h in vector_hits],
                                      "keyword": [h.chunk_id for h in keyword_hits]}, limit=self.candidates_k)
            hits = []
            for f in fused:
                hit = by_id[f.key]
                hit.score, hit.ranks = f.score, f.ranks
                hits.append(hit)
            timings["fusion"] = _ms(t)
        else:
            hits = await timed(self.vector, "vector_search")

        if self.dedup_near_chunks:
            t = time.perf_counter()
            hits = collapse_near_duplicates(hits, overlap_ratio=self.dedup_overlap_ratio)
            timings["dedup"] = _ms(t)

        mode = "hybrid" if hybrid else "vector"
        if use_rerank and self.reranker is not None:
            t = time.perf_counter()
            try:
                hits = await self.reranker.rerank(query, hits, top_k)
                timings["rerank"] = _ms(t)
                mode += "+rerank"
            except Exception as e:  # noqa: BLE001 - not loaded or failed: answer in fusion order instead
                log.warning("reranker skipped: %s", e)
        elif use_rerank and self.reranker is None:
            log.warning("rerank requested but no reranker is loaded")

        timings["total"] = _ms(started)
        return SearchResult(hits=hits[:top_k], mode=mode, timings_ms=timings)
