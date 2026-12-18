"""Sentence-packing chunker.

Each section is split into sentences, which are packed whole into chunks of at most
`chunk_tokens` tokens (heading included). The next chunk starts by repeating the last whole
sentences of the previous one, up to `overlap_ratio * chunk_tokens` tokens. Rules:

- a sentence is never cut; one longer than the limit becomes a chunk of its own
- overlap is whole sentences only, and never the whole previous chunk
- chunks never cross a section boundary, so every chunk has exactly one heading
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from ..parsing.base import ParsedDocument
from .base import Chunk, TokenCounter
from .sentences import iter_sentences


def check_chunk_args(chunk_tokens: int, overlap_ratio: float) -> None:
    if chunk_tokens < 1 or not 0 <= overlap_ratio < 1:
        raise ValueError("chunk_tokens must be >= 1 and 0 <= overlap_ratio < 1")


def heading_budget(counter: TokenCounter, chunk_tokens: int, heading: str | None) -> tuple[str | None, int, int]:
    """Heading stored on the chunk, its token cost, and the token budget left for body units.

    The heading is embedded with every chunk, so it uses part of the budget (never more than half).
    """
    heading = (heading or "").strip() or None
    heading_tokens = counter.count(heading) if heading else 0
    budget = max(chunk_tokens - heading_tokens, chunk_tokens // 2)
    return heading, heading_tokens, budget


def pack_units(pairs: list[tuple[str, bool]], counter: TokenCounter, chunk_tokens: int, overlap_ratio: float,
               heading: str | None, page: int | None, ordinal: int) -> tuple[list[Chunk], int]:
    """Pack (text, starts_new_block) units with whole-unit overlap. Returns chunks and the next ordinal."""
    if not pairs:
        return [], ordinal
    heading, heading_tokens, budget = heading_budget(counter, chunk_tokens, heading)
    counts = [counter.count(text) for text, _ in pairs]
    chunks: list[Chunk] = []
    for start, end in pack_windows(counts, budget, int(overlap_ratio * budget)):
        text = ""
        for idx in range(start, end):
            piece, new_block = pairs[idx]
            text = piece if idx == start else f"{text}{chr(10) if new_block else ' '}{piece}"
        chunks.append(Chunk(
            ordinal=ordinal, text=text, heading=heading, page=page,
            token_count=sum(counts[start:end]) + heading_tokens,
        ))
        ordinal += 1
    return chunks, ordinal


def pack_windows(token_counts: list[int], budget: int, overlap_budget: int) -> list[tuple[int, int]]:
    """Group consecutive sentences into [start, end) windows. Pure; see the module docstring."""
    n = len(token_counts)
    windows: list[tuple[int, int]] = []
    i = 0
    while i < n:
        j, total = i, 0
        while j < n and (j == i or total + token_counts[j] <= budget):
            total += token_counts[j]
            j += 1
        windows.append((i, j))
        if j >= n:
            break
        # Walk back from the end for the overlap, never reaching the window's first sentence.
        k, overlap = j, 0
        while k - 1 > i and overlap + token_counts[k - 1] <= overlap_budget:
            k -= 1
            overlap += token_counts[k]
        if overlap + token_counts[j] > budget:
            k = j  # the next sentence would not fit after the overlap: start clean
        i = k
    return windows


class SentencePackingChunker:
    def __init__(self, counter: TokenCounter, chunk_tokens: int = 300, overlap_ratio: float = 0.3,
                 sentences: Callable[[str], Iterable[tuple[str, bool]]] = iter_sentences) -> None:
        check_chunk_args(chunk_tokens, overlap_ratio)
        self.counter = counter
        self.chunk_tokens = chunk_tokens
        self.overlap_ratio = overlap_ratio
        self.sentences = sentences

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        ordinal = 0
        for section in doc.sections:
            made, ordinal = pack_units(
                list(self.sentences(section.text)), self.counter, self.chunk_tokens, self.overlap_ratio,
                section.heading, section.page, ordinal,
            )
            chunks.extend(made)
        return chunks
