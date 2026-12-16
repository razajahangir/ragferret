"""Plain text (.txt). No headings; paragraphs are kept."""

from __future__ import annotations

from .base import ParsedDocument, ParseError, Section


def decode_text(data: bytes) -> str:
    """UTF-8 (with or without BOM), UTF-16 with BOM, else Windows-1252 (common for Spanish files)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


class TextParser:
    extensions = (".txt", ".text")

    def parse(self, data: bytes, filename: str) -> ParsedDocument:
        if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            raise ParseError(f"{filename} looks like a binary file, not text")
        text = decode_text(data).strip()
        return ParsedDocument(sections=[Section(text=text)] if text else [])
