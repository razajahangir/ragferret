"""BGE-M3 dense embeddings on CPU with onnxruntime + Hugging Face `tokenizers` (no torch).

Imported only when EMBEDDING_PROVIDER=local. The model is loaded lazily, once: on the first
embedding request, or earlier if the app calls `load()` at startup (it does, in a background
task, so /health/ready turns green as soon as the model is ready).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import numpy as np

from ..config import Settings
from .base import EmbedderNotReady
from .download import ModelNotAvailable, ensure_local_model
from .vectors import cls_pool, l2_normalize

log = logging.getLogger("rag.embed.local")


class LocalOnnxEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_id = settings.embedding_model
        self.dim = settings.embedding_dim
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._output_name: str | None = None
        self._error: Exception | None = None

    # ---------- loading ----------
    def load(self) -> None:
        """Blocking: find (or download) the files, open the ONNX session, check the dimension."""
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
        files = ensure_local_model(self.settings)

        tokenizer = Tokenizer.from_file(str(files.tokenizer))
        tokenizer.enable_truncation(max_length=self.settings.embed_max_tokens)
        pad_id = tokenizer.token_to_id("<pad>")
        tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 1, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.settings.embed_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        session = ort.InferenceSession(str(files.model), sess_options=opts, providers=["CPUExecutionProvider"])

        self._tokenizer, self._session = tokenizer, session
        self._input_names = {i.name for i in session.get_inputs()}
        outputs = [o.name for o in session.get_outputs()]
        self._output_name = "last_hidden_state" if "last_hidden_state" in outputs else outputs[0]

        got = self._run(["dimension check"]).shape[1]
        if got != self.dim:
            self._session = None
            raise EmbedderNotReady(f"model {files.model} produces {got}-dim vectors but EMBEDDING_DIM={self.dim}")
        log.info("local embedder ready model=%s file=%s dim=%d load_ms=%.0f", self.model_id, files.model.name,
                 self.dim, (time.perf_counter() - started) * 1000)

    def _ensure_loaded(self) -> None:
        if self._session is None:
            try:
                self.load()
            except ModelNotAvailable as e:
                raise EmbedderNotReady(str(e)) from e

    # ---------- inference ----------
    def _run(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}
        (hidden,) = self._session.run([self._output_name], feeds)
        return l2_normalize(cls_pool(np.asarray(hidden, dtype=np.float32)))

    def embed_sync(self, texts: list[str]) -> list[list[float]]:
        """Blocking. Batches similar lengths together so little padding is computed."""
        self._ensure_loaded()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[list[float] | None] = [None] * len(texts)
        size = self.settings.embed_batch_size
        for start in range(0, len(order), size):
            idx = order[start:start + size]
            for i, vec in zip(idx, self._run([texts[i] for i in idx]), strict=True):
                out[i] = vec.tolist()
        return out  # type: ignore[return-value]

    def count_tokens(self, text: str) -> int:
        """Exact BGE-M3 token count (without truncation), for TOKEN_COUNTER=model."""
        self._ensure_loaded()
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    # ---------- Embedder interface ----------
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self.embed_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    async def check_ready(self) -> None:
        if self._session is None:
            reason = f": {self._error}" if self._error else " (still loading)"
            raise EmbedderNotReady(f"local model not loaded{reason}")

    async def aclose(self) -> None:
        self._session = None
