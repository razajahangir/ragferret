"""Parser registry: picks a parser by file extension. PARSER_BACKEND selects the set of parsers
("basic" today; a "docling" backend can register its own classes here later)."""

from __future__ import annotations

from pathlib import PurePath

from .base import Parser


class UnsupportedFileType(ValueError):
    pass


def _basic() -> list[Parser]:
    from .docx import DocxParser
    from .markdown import MarkdownParser
    from .pdf import PdfParser
    from .text import TextParser

    return [TextParser(), MarkdownParser(), PdfParser(), DocxParser()]


BACKENDS = {"basic": _basic}


class ParserRegistry:
    def __init__(self, parsers: list[Parser]) -> None:
        self._by_ext = {ext: p for p in parsers for ext in p.extensions}

    @classmethod
    def for_backend(cls, name: str) -> ParserRegistry:
        return cls(BACKENDS[name]())

    @property
    def extensions(self) -> list[str]:
        return sorted(self._by_ext)

    def get(self, filename: str) -> Parser:
        ext = PurePath(filename).suffix.lower()
        try:
            return self._by_ext[ext]
        except KeyError:
            raise UnsupportedFileType(
                f"unsupported file type {ext or '(none)'!r}; supported: {', '.join(self.extensions)}") from None
