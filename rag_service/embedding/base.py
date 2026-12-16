"""Embedder interface. Vectors are L2-normalised lists of floats of length `dim`."""

from __future__ import annotations

from typing import Protocol


class EmbedderNotReady(RuntimeError):
    """The model is missing/not loaded, or the embeddings API is unreachable."""


class Embedder(Protocol):
    model_id: str  # stored on each collection; collections refuse vectors from another model
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def check_ready(self) -> None:
        """Raise EmbedderNotReady if embeddings cannot be produced right now."""
        ...

    async def aclose(self) -> None: ...
