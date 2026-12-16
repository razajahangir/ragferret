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
        if chunk_tokens < 1 or not 0 <= overlap_ratio < 1:
            raise ValueError("chunk_tokens must be >= 1 and 0 <= overlap_ratio < 1")
        self.counter = counter
        self.chunk_tokens = chunk_tokens
        self.overlap_ratio = overlap_ratio
        self.sentences = sentences

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in doc.sections:
            pairs = list(self.sentences(section.text))
            if not pairs:
                continue
            heading = (section.heading or "").strip() or None
            # The heading is embedded with every chunk, so it uses part of the budget
            # (but never more than half of it).
            heading_tokens = self.counter.count(heading) if heading else 0
            budget = max(self.chunk_tokens - heading_tokens, self.chunk_tokens // 2)
            counts = [self.counter.count(s) for s, _ in pairs]
            for start, end in pack_windows(counts, budget, int(self.overlap_ratio * budget)):
                text = ""
                for idx in range(start, end):
                    s, new_block = pairs[idx]
                    text = s if idx == start else f"{text}{chr(10) if new_block else ' '}{s}"
                chunks.append(Chunk(
                    ordinal=len(chunks), text=text, heading=heading, page=section.page,
                    token_count=sum(counts[start:end]) + heading_tokens,
                ))
        return chunks
