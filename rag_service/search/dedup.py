"""Collapse near-duplicate chunks after fusion so top_k spans different passages.

Only compares hits from the same document. A later hit is dropped when its text is
contained in (or contains) an already-kept hit, or when word-set Jaccard overlap is
at least ``overlap_ratio``. Rank order is preserved (first kept wins).
"""

from __future__ import annotations

import re

from .base import Hit

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WS.sub(" ", (text or "").strip()).lower()


def _word_jaccard(a: str, b: str) -> float:
    wa, wb = set(a.split()), set(b.split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def is_near_duplicate(a: Hit, b: Hit, overlap_ratio: float) -> bool:
    if a.document_id != b.document_id:
        return False
    ta, tb = normalize_text(a.text), normalize_text(b.text)
    if not ta or not tb:
        return False
    if ta == tb or ta in tb or tb in ta:
        return True
    return _word_jaccard(ta, tb) >= overlap_ratio


def collapse_near_duplicates(hits: list[Hit], *, overlap_ratio: float = 0.85) -> list[Hit]:
    """Keep fusion order; drop same-document near-duplicates of an earlier hit."""
    if overlap_ratio <= 0:
        return list(hits)
    kept: list[Hit] = []
    for hit in hits:
        if any(is_near_duplicate(hit, prev, overlap_ratio) for prev in kept):
            continue
        kept.append(hit)
    return kept
