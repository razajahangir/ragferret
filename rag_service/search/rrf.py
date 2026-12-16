"""Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over retrievers of 1 / (k + rank(d)), with 1-based ranks. Only ranks matter, so
cosine similarities and ts_rank values never have to be put on the same scale.
Ties are broken by the best single rank, then by first appearance, so the result is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .base import Fused


class ReciprocalRankFusion:
    def __init__(self, k: int = 60) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k

    def fuse(self, ranked: Mapping[str, Sequence[int]], limit: int) -> list[Fused]:
        scores: dict[int, float] = {}
        ranks: dict[int, dict[str, int]] = {}
        first_seen: dict[int, int] = {}
        for name, keys in ranked.items():
            for rank, key in enumerate(keys, start=1):
                if name in ranks.get(key, {}):
                    continue  # repeated in the same list: only its best rank counts
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.k + rank)
                ranks.setdefault(key, {})[name] = rank
                first_seen.setdefault(key, len(first_seen))
        order = sorted(scores, key=lambda key: (-scores[key], min(ranks[key].values()), first_seen[key]))
        return [Fused(key=key, score=scores[key], ranks=ranks[key]) for key in order[:max(limit, 0)]]
