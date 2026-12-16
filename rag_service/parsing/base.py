"""Parser interface. A parser turns one file into sections; each section keeps its heading."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Section:
    text: str
    heading: str | None = None  # e.g. "Horarios > Verano"; None when the format has no headings
    page: int | None = None  # 1-based, for paged formats (PDF)


@dataclass(frozen=True)
class ParsedDocument:
    sections: list[Section] = field(default_factory=list)
    title: str | None = None


class ParseError(ValueError):
    """The file could not be read (corrupt, encrypted, wrong type)."""


class Parser(Protocol):
    extensions: tuple[str, ...]  # lower-case, with dot: (".md", ".markdown")

    def parse(self, data: bytes, filename: str) -> ParsedDocument: ...
