"""Reranker logic with a scripted scorer (no model), the pipeline's fallback, settings and health."""

import asyncio

import numpy as np
import pytest
from pydantic import ValidationError

from rag_service.config import Settings
from rag_service.search.base import Hit
from rag_service.search.pipeline import SearchPipeline
from rag_service.search.rerank import LocalOnnxReranker, RerankerNotReady
from rag_service.search.rrf import ReciprocalRankFusion
from tests.conftest import FakeEmbedder, MemoryCatalog, MemoryKeywordRetriever, MemoryVectorRetriever, make_collection


class ScriptedReranker(LocalOnnxReranker):
    """The real rerank() logic, with scores looked up by passage text instead of a model."""

    def __init__(self, scores: dict[str, float], **settings) -> None:
        super().__init__(Settings(database_url="postgresql://unused/x", reranker="local", **settings))
        self.scores, self._session, self.calls = scores, object(), []

    def _score(self, query, texts):
        self.calls.append(list(texts))
        return np.array([self.scores[t] for t in texts], dtype=np.float32)


def hits(*texts: str) -> list[Hit]:
    return [Hit(chunk_id=i, document_id="d", filename="f.md", heading=None, text=t, score=0.01,
                ranks={"vector": i + 1}) for i, t in enumerate(texts)]


def test_rerank_orders_by_score_and_drops_below_min_score():
    r = ScriptedReranker({"a": 0.02, "b": 0.93, "c": 0.40, "d": 0.005}, rerank_min_score=0.1)
    out = asyncio.run(r.rerank("q", hits("a", "b", "c", "d"), k=3))
    assert [h.text for h in out] == ["b", "c"]
    assert out[0].score == pytest.approx(0.93) and out[0].ranks == {"vector": 2, "rerank": 1}


def test_rerank_scores_only_the_first_candidates():
    r = ScriptedReranker({t: 0.5 for t in "abcde"}, rerank_candidates=3)
    out = asyncio.run(r.rerank("q", hits(*"abcde"), k=5))
    assert r.calls == [["a", "b", "c"]] and len(out) == 3


def test_nothing_relevant_gives_no_hits():
    r = ScriptedReranker({"a": 0.01, "b": 0.003}, rerank_min_score=0.1)
    assert asyncio.run(r.rerank("student discount?", hits("a", "b"), k=3)) == []


def test_rerank_before_load_raises_not_ready():
    r = LocalOnnxReranker(Settings(database_url="postgresql://unused/x", reranker="local"))
    with pytest.raises(RerankerNotReady):
        asyncio.run(r.rerank("q", hits("a"), k=1))


class BrokenReranker:
    async def rerank(self, query, hits, k):
        raise RerankerNotReady("still loading")


def test_pipeline_falls_back_to_fusion_order_when_reranker_fails():
    catalog, emb = MemoryCatalog(), FakeEmbedder()
    coll = make_collection(emb)
    p = SearchPipeline(emb, MemoryVectorRetriever(catalog), MemoryKeywordRetriever(catalog), ReciprocalRankFusion(60),
                       candidates_k=50, reranker=BrokenReranker())
    result = asyncio.run(p.search(coll, "q", top_k=3))
    assert result.mode == "hybrid" and result.timings_ms["rerank"] is None


def test_pipeline_mode_says_rerank_when_it_ran():
    catalog, emb = MemoryCatalog(), FakeEmbedder()
    p = SearchPipeline(emb, MemoryVectorRetriever(catalog), MemoryKeywordRetriever(catalog), ReciprocalRankFusion(60),
                       candidates_k=50, reranker=ScriptedReranker({}))
    result = asyncio.run(p.search(make_collection(emb), "q", top_k=3))
    assert result.mode == "hybrid+rerank" and result.timings_ms["rerank"] is not None


def test_settings_rerank_candidates_within_candidates_k():
    with pytest.raises(ValidationError, match="RERANK_CANDIDATES"):
        Settings(database_url="postgresql://unused/x", reranker="local", candidates_k=50, rerank_candidates=60)
    Settings(database_url="postgresql://unused/x", reranker="none", candidates_k=50, rerank_candidates=60)  # unused


def test_cross_encoder_reads_the_heading_path_with_the_text():
    h = Hit(chunk_id=1, document_id="d", filename="zeta.md", heading="Zeta Telecom - Returns > 1. Devices",
            text="Refunds within 10 days.")
    r = ScriptedReranker({"Zeta Telecom - Returns > 1. Devices\nRefunds within 10 days.": 0.9})
    assert [x.score for x in asyncio.run(r.rerank("Zeta refund window?", [h], k=1))] == [pytest.approx(0.9)]


def test_min_keep_keeps_the_best_hits_below_the_cutoff():
    r = ScriptedReranker({"a": 0.02, "b": 0.5, "c": 0.04, "d": 0.001}, rerank_min_score=0.1, rerank_min_keep=2)
    assert [h.text for h in asyncio.run(r.rerank("q", hits("a", "b", "c", "d"), k=3))] == ["b", "c"]
    r = ScriptedReranker({"a": 0.02, "b": 0.003}, rerank_min_score=0.1, rerank_min_keep=2)
    assert [h.text for h in asyncio.run(r.rerank("q", hits("a", "b"), k=3))] == ["a", "b"]
