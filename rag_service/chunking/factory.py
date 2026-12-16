"""Build the chunker from settings."""

from __future__ import annotations

from ..config import Settings
from .base import Chunker, TokenCounter
from .sentence_packer import SentencePackingChunker
from .tokens import ApproxTokenCounter


class _ModelTokenCounter:
    """Exact BGE-M3 token counts from the local embedder's tokenizer (TOKEN_COUNTER=model)."""

    def __init__(self, embedder) -> None:
        self._embedder = embedder

    def count(self, text: str) -> int:
        return self._embedder.count_tokens(text)


def create_token_counter(settings: Settings, embedder=None) -> TokenCounter:
    if settings.token_counter == "model":
        if embedder is None or not hasattr(embedder, "count_tokens"):
            raise ValueError("TOKEN_COUNTER=model needs the local embedder")
        return _ModelTokenCounter(embedder)
    return ApproxTokenCounter()


def create_chunker(settings: Settings, embedder=None) -> Chunker:
    return SentencePackingChunker(create_token_counter(settings, embedder), chunk_tokens=settings.chunk_tokens,
                                  overlap_ratio=settings.chunk_overlap_ratio)
