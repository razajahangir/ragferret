"""Paragraph-packing chunker.

Units are paragraphs and list items, not sentences. A block longer than the budget is
sentence-packed. Chunks still never cross a section. Overlap is whole blocks (or whole
sentences, once a block has been split).
"""

from __future__ import annotations

from ..parsing.base import ParsedDocument
from .base import Chunk, TokenCounter
from .sentence_packer import check_chunk_args, heading_budget, pack_units
from .sentences import _blocks, iter_sentences


def paragraph_units(text: str, counter: TokenCounter, budget: int) -> list[tuple[str, bool]]:
    """(block, starts_new_block) pairs. An oversized block becomes its sentences."""
    pairs: list[tuple[str, bool]] = []
    for block in _blocks(text):
        if counter.count(block) <= budget:
            pairs.append((block, True))
            continue
        sentences = list(iter_sentences(block))
        if not sentences:
            pairs.append((block, True))
            continue
        pairs.extend(sentences)
    return pairs


class ParagraphPackingChunker:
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
                paragraph_units(section.text, self.counter, budget),
                self.counter, self.chunk_tokens, self.overlap_ratio,
                section.heading, section.page, ordinal,
            )
            chunks.extend(made)
        return chunks
