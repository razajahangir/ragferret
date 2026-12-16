"""Cross-encoder reranker on CPU (onnxruntime + Hugging Face `tokenizers`, no torch). RERANKER=local.

After fusion, the first RERANK_CANDIDATES hits are scored together with the query by a cross-encoder
(default BAAI bge-reranker-base, int8 ONNX). The score is a relevance probability (0..1, sigmoid of
the model's logit), unlike RRF scores, which can't be compared between queries. Hits below
RERANK_MIN_SCORE are dropped, so a question the documents don't answer can come back with no hits.

The model loads once, in the background at startup (like the embedder). If it can't be loaded,
search still works, in fusion order without reranking, and the error is logged and shown in
/health/ready.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import numpy as np

from ..config import Settings
from ..embedding.download import ensure_local_model, reranker_spec
from .base import Hit

log = logging.getLogger("rag.rerank")


class RerankerNotReady(RuntimeError):
    pass


def passage_text(hit: Hit) -> str:
    """What the cross-encoder reads: the heading path, then the text. A chunk's text often lacks the
    words that say what it is about (the company, the document version, the topic); the heading path,
    which starts with the document's title, has them."""
    return f"{hit.heading}\n{hit.text}" if hit.heading else hit.text


class LocalOnnxReranker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_id = settings.rerank_model_repo
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._error: Exception | None = None

    # ---------- loading ----------
    def load(self) -> None:
        """Blocking: find (or download) the files and open the ONNX session."""
        with self._lock:
            if self._session is not None:
                return
            try:
                self._load_locked()
                self._error = None
            except Exception as e:
                self._error = e
                raise

    def _load_locked(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        started = time.perf_counter()
        files = ensure_local_model(self.settings, reranker_spec(self.settings))
        tokenizer = Tokenizer.from_file(str(files.tokenizer))
        tokenizer.enable_truncation(max_length=self.settings.rerank_max_tokens)
        pad_id = tokenizer.token_to_id("<pad>")
        tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 1, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.settings.rerank_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        session = ort.InferenceSession(str(files.model), sess_options=opts, providers=["CPUExecutionProvider"])
        self._tokenizer, self._session = tokenizer, session
        self._input_names = {i.name for i in session.get_inputs()}
        self._score("warm up", ["warm up"])  # first run allocates; keep that off the first caller
        log.info("local reranker ready model=%s file=%s load_ms=%.0f", self.model_id, files.model.name,
                 (time.perf_counter() - started) * 1000)

    async def check_ready(self) -> None:
        if self._session is None:
            reason = f": {self._error}" if self._error else " (still loading)"
            raise RerankerNotReady(f"reranker not loaded{reason}")

    async def aclose(self) -> None:
        self._session = None

    # ---------- inference ----------
    def _score(self, query: str, texts: list[str]) -> np.ndarray:
        """Blocking. One relevance probability (0..1) per text, in the same order."""
        encodings = self._tokenizer.encode_batch([(query, t) for t in texts])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64)}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}
        logits = np.asarray(self._session.run(None, feeds)[0], dtype=np.float32).reshape(len(texts), -1)[:, 0]
        return 1.0 / (1.0 + np.exp(-logits))

    async def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        """Score the first RERANK_CANDIDATES hits, drop those below RERANK_MIN_SCORE, best first.
        The best RERANK_MIN_KEEP hits are kept whatever their score.

        `hit.score` becomes the reranker's probability; `hit.ranks["rerank"]` its 1-based rank.
        Raises RerankerNotReady if the model is not loaded (the pipeline then skips reranking).
        """
        await self.check_ready()
        candidates = hits[: self.settings.rerank_candidates]
        if not candidates:
            return []
        scores = await asyncio.to_thread(self._score, query, [passage_text(h) for h in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
        kept = []
        for rank, (hit, score) in enumerate(ranked, 1):
            if score < self.settings.rerank_min_score and rank > self.settings.rerank_min_keep:
                break
            hit.score = float(score)
            hit.ranks = {**hit.ranks, "rerank": rank}
            kept.append(hit)
        return kept
