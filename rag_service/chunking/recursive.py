"""Recursive splitter.

Inside each section, an oversized span is split by the coarsest separator that actually
divides it: a blank line, then a newline, then the sentence splitter, then whitespace.
Pieces are packed up to `chunk_tokens` with token overlap. A span that still does not fit
is emitted whole.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from ..parsing.base import ParsedDocument
from .base import Chunk, TokenCounter
from .sentence_packer import check_chunk_args, heading_budget, pack_units
from .sentences import split_sentences

_Splitter = Callable[[str], list[str]]


def _split_blank(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def _split_lines(text: str) -> list[str]:
    return [part.strip() for part in text.split("\n") if part.strip()]


# (split, join_with_newline). Sentence and word pieces join with a space.
_SPLITTERS: tuple[tuple[_Splitter, bool], ...] = (
    (_split_blank, True),
    (_split_lines, True),
    (split_sentences, False),
    (lambda text: text.split(), False),
)


def recursive_units(text: str, counter: TokenCounter, budget: int) -> list[tuple[str, bool]]:
    """(piece, starts_new_block) pairs that fit in `budget`, or one unsplittable leftover."""
    text = text.strip()
    if not text:
        return []
    if counter.count(text) <= budget:
        return [(text, True)]
    for split, new_block in _SPLITTERS:
        parts = [part for part in split(text) if part]
        if len(parts) <= 1 or any(len(part) >= len(text) for part in parts):
            continue
        units: list[tuple[str, bool]] = []
        for part in parts:
            if len(part) < len(text) and counter.count(part) > budget:
                pieces = recursive_units(part, counter, budget)
            else:
                pieces = [(part, True)]
            for index, (piece, inner_new) in enumerate(pieces):
                units.append((piece, new_block if index == 0 else inner_new))
        return units
    return [(text, True)]


class RecursiveChunker:
    def __init__(self, counter: TokenCounter, chunk_tokens: int = 300, overlap_ratio: float = 0.3) -> None:
        check_chunk_args(chunk_tokens, overlap_ratio)
        self.counter = counter
        self.chunk_tokens = chunk_tokens
        self.overlap_ratio = overlap_ratio

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        ordinal = 0
        for section in doc.sections:
            _, _, budget = heading_budget(self.counter, self.chunk_tokens, section.heading)
            made, ordinal = pack_units(
                recursive_units(section.text, self.counter, budget),
                self.counter, self.chunk_tokens, self.overlap_ratio,
                section.heading, section.page, ordinal,
            )
            chunks.extend(made)
        return chunks
