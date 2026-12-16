"""Embeddings from any OpenAI-compatible `/embeddings` endpoint (OpenAI, vLLM, TEI, llama.cpp, Ollama...).

Downloads nothing and imports no model libraries.
"""

from __future__ import annotations

import logging

import httpx
import numpy as np

from ..config import Settings
from .base import EmbedderNotReady
from .vectors import l2_normalize

log = logging.getLogger("rag.embed.api")


class EmbeddingError(RuntimeError):
    """The API answered, but not with usable embeddings."""


class ApiEmbedder:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not settings.embedding_base_url:
            raise ValueError("EMBEDDING_BASE_URL is required in api mode")
        self.settings = settings
        self.model_id = settings.embedding_model
        self.dim = settings.embedding_dim
        headers = {}
        if settings.embedding_api_key:
            headers["Authorization"] = f"Bearer {settings.embedding_api_key.get_secret_value()}"
        self._client = httpx.AsyncClient(base_url=settings.embedding_base_url, headers=headers,
                                         timeout=settings.embedding_timeout_s, transport=transport)

    async def _post(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self.settings.embedding_model, "input": texts, "encoding_format": "float"}
        try:
            r = await self._client.post("/embeddings", json=body)
        except httpx.HTTPError as e:
            raise EmbedderNotReady(f"embeddings API unreachable at {self.settings.embedding_base_url}: {e}") from e
        if r.status_code >= 400:
            raise EmbeddingError(f"embeddings API returned HTTP {r.status_code}: {r.text[:300]}")
        try:
            data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
            vectors = np.array([d["embedding"] for d in data], dtype=np.float32)
        except (ValueError, KeyError, TypeError) as e:
            raise EmbeddingError(f"unexpected embeddings API response: {r.text[:300]}") from e
        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise EmbeddingError(f"expected {len(texts)} vectors, got shape {vectors.shape}")
        if vectors.shape[1] != self.dim:
            raise EmbeddingError(f"API model {self.settings.embedding_model} returns {vectors.shape[1]}-dim "
                                 f"vectors but EMBEDDING_DIM={self.dim}")
        return l2_normalize(vectors).tolist()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        size = self.settings.embed_batch_size
        for start in range(0, len(texts), size):
            out.extend(await self._post(texts[start:start + size]))
        return out

    async def embed_query(self, text: str) -> list[float]:
        return (await self._post([text]))[0]

    async def check_ready(self) -> None:
        try:
            await self._post(["ready"])
        except EmbeddingError as e:
            raise EmbedderNotReady(str(e)) from e

    async def aclose(self) -> None:
        await self._client.aclose()
