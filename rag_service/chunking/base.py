"""Chunker and token-counter interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..parsing.base import ParsedDocument


@dataclass(frozen=True)
class Chunk:
    ordinal: int  # position in the document, from 0
    text: str  # plain chunk text, as stored and returned by search
    heading: str | None = None
    page: int | None = None
    token_count: int = 0

    @property
    def embed_text(self) -> str:
        """What gets embedded and keyword-indexed: the section heading, then the text."""
        return f"{self.heading}\n\n{self.text}" if self.heading else self.text


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class Chunker(Protocol):
    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...
