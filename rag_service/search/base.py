"""Search interfaces: retrievers produce ranked hits, fusion merges them, a reranker may reorder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ..store.repository import Collection


@dataclass
class Hit:
    chunk_id: int  # also the key used for fusion
    document_id: str
    filename: str
    heading: str | None
    text: str
    page: int | None = None
    score: float = 0.0
    ranks: dict[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank


@dataclass(frozen=True)
class Fused:
    key: int
    score: float
    ranks: dict[str, int]  # retriever name -> 1-based rank in that retriever's list


class Retriever(Protocol):
    name: str  # "vector", "keyword"

    async def search(self, collection: Collection, query: str, query_vec: list[float] | None,
                     k: int) -> list[Hit]: ...


class Fusion(Protocol):
    def fuse(self, ranked: Mapping[str, Sequence[int]], limit: int) -> list[Fused]: ...


class Reranker(Protocol):
    """Reorders (and may drop) fused hits. RERANKER=local: search/rerank.py."""

    async def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...
