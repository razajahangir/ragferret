"""Hierarchical chunker.

Consecutive sections that share a parent heading and the same page are merged while the
combined chunk fits in `chunk_tokens`. The stored heading is that shared parent, and each
piece is prefixed with its leaf heading. A section over budget is sentence-packed on its
own and keeps its own heading. Pages are never merged.
"""

from __future__ import annotations

from ..parsing.base import ParsedDocument, Section
from .base import Chunk, TokenCounter
from .sentence_packer import SentencePackingChunker, check_chunk_args


def parent_heading(heading: str | None) -> str | None:
    """Parent path of a heading. ``""`` is the document root; ``None`` means no heading."""
    heading = (heading or "").strip()
    if not heading:
        return None
    parts = heading.split(" > ")
    if len(parts) == 1:
        return ""
    return " > ".join(parts[:-1])


def leaf_heading(heading: str | None) -> str | None:
    heading = (heading or "").strip()
    if not heading:
        return None
    return heading.split(" > ")[-1]


class HierarchicalChunker:
    def __init__(self, counter: TokenCounter, chunk_tokens: int = 300, overlap_ratio: float = 0.3) -> None:
        check_chunk_args(chunk_tokens, overlap_ratio)
        self.counter = counter
        self.chunk_tokens = chunk_tokens
        self.overlap_ratio = overlap_ratio
        self._sentences = SentencePackingChunker(counter, chunk_tokens, overlap_ratio)

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        buffer: list[Section] = []

        def flush() -> None:
            if not buffer:
                return
            if len(buffer) == 1:
                chunks.extend(self._sentence_pack(buffer[0], len(chunks)))
            else:
                chunks.append(self._merged(buffer, len(chunks)))
            buffer.clear()

        for section in doc.sections:
            if not section.text or not section.text.strip():
                continue
            if buffer and not self._same_group(buffer[0], section):
                flush()
            if self._section_tokens(section) > self.chunk_tokens:
                flush()
                chunks.extend(self._sentence_pack(section, len(chunks)))
                continue
            if buffer and not self._fits(buffer + [section]):
                flush()
            buffer.append(section)
        flush()
        return chunks

    def _same_group(self, left: Section, right: Section) -> bool:
        return parent_heading(left.heading) == parent_heading(right.heading) and left.page == right.page

    def _section_tokens(self, section: Section) -> int:
        heading = (section.heading or "").strip()
        text = section.text.strip()
        embed = f"{heading}\n\n{text}" if heading else text
        return self.counter.count(embed)

    def _fits(self, sections: list[Section]) -> bool:
        heading, text = self._merged_body(sections)
        embed = f"{heading}\n\n{text}" if heading else text
        return self.counter.count(embed) <= self.chunk_tokens

    def _merged_body(self, sections: list[Section]) -> tuple[str | None, str]:
        parent = parent_heading(sections[0].heading) or None
        parts: list[str] = []
        for section in sections:
            leaf = leaf_heading(section.heading)
            body = section.text.strip()
            if leaf and body:
                parts.append(f"{leaf}\n{body}")
            elif leaf:
                parts.append(leaf)
            elif body:
                parts.append(body)
        return parent, "\n\n".join(parts)

    def _merged(self, sections: list[Section], ordinal: int) -> Chunk:
        heading, text = self._merged_body(sections)
        embed = f"{heading}\n\n{text}" if heading else text
        return Chunk(
            ordinal=ordinal, text=text, heading=heading, page=sections[0].page,
            token_count=self.counter.count(embed),
        )

    def _sentence_pack(self, section: Section, ordinal: int) -> list[Chunk]:
        packed = self._sentences.chunk(ParsedDocument(sections=[section]))
        return [
            Chunk(ordinal=ordinal + index, text=chunk.text, heading=chunk.heading, page=chunk.page,
                  token_count=chunk.token_count)
            for index, chunk in enumerate(packed)
        ]
