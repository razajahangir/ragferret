"""Real cross-encoder on CPU. Runs only when the reranker is already in MODEL_DIR (never downloads)."""

import asyncio
import os

import pytest

from rag_service.config import Settings
from rag_service.embedding.download import find_local_model, reranker_spec
from rag_service.search.base import Hit

settings = Settings(database_url="postgresql://unused/x", allow_download=False, reranker="local",
                    rerank_min_score=0.1, model_dir=os.environ.get("MODEL_DIR", "/models"))
pytestmark = pytest.mark.skipif(find_local_model(settings, reranker_spec(settings)) is None,
                                reason="reranker not in MODEL_DIR (run prefetch with RERANKER=local)")


def test_reranker_puts_the_answer_first_and_drops_unrelated_text():
    from rag_service.search.rerank import LocalOnnxReranker

    r = LocalOnnxReranker(settings)
    r.load()
    texts = ["Parking costs three euros per hour.", "On Saturdays we open from 10 am to 1 pm.",
             "Refunds take 5 to 7 business days."]
    hits = [Hit(chunk_id=i, document_id="d", filename="f", heading=None, text=t) for i, t in enumerate(texts)]
    out = asyncio.run(r.rerank("What time do you open on Saturdays?", hits, k=3))
    assert out and out[0].text == texts[1] and out[0].score > 0.5
    assert all(h.score >= 0.1 for h in out) and len(out) < 3
