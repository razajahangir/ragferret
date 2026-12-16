"""Markdown (.md). Sections follow ATX (#) and setext (=== / ---) headings; the heading path
("Precios > Adultos") becomes the section heading. Inline markup is reduced to plain text."""

from __future__ import annotations

import re

from .base import ParsedDocument, Section
from .text import decode_text

_ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SETEXT = re.compile(r"^\s*(=+|-+)\s*$")
_FRONT_MATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)


def strip_inline(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images -> alt text
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # links -> link text
    text = re.sub(r"<[^>\n]+>", "", text)  # inline HTML tags
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])", r"\2", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\s{0,3}>\s?", "", text, flags=re.MULTILINE)  # blockquotes
    text = re.sub(r"^\s*([-*_])(\s*\1){2,}\s*$", "", text, flags=re.MULTILINE)  # horizontal rules
    text = re.sub(r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-*:?\s*$", "", text, flags=re.MULTILINE)  # table rules
    return text


class MarkdownParser:
    extensions = (".md", ".markdown")

    def parse(self, data: bytes, filename: str) -> ParsedDocument:
        text = _FRONT_MATTER.sub("", decode_text(data).replace("\r\n", "\n"))
        lines = text.split("\n")
        sections: list[Section] = []
        path: list[tuple[int, str]] = []  # (level, title) stack
        body: list[str] = []
        title: str | None = None
        in_fence = False

        def flush() -> None:
            content = strip_inline("\n".join(body)).strip()
            if content:
                sections.append(Section(text=content, heading=" > ".join(t for _, t in path) or None))
            body.clear()

        def open_heading(level: int, heading: str) -> None:
            nonlocal title
            flush()
            heading = strip_inline(heading).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, heading))
            title = title or (heading if level == 1 else None)

        for i, line in enumerate(lines):
            if _FENCE.match(line):
                in_fence = not in_fence
                continue  # keep code content, drop the fence markers
            if not in_fence:
                if m := _ATX.match(line):
                    open_heading(len(m.group(1)), m.group(2))
                    continue
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                if line.strip() and _SETEXT.match(nxt) and not _SETEXT.match(line) and (i == 0 or not lines[i - 1].strip()):
                    open_heading(1 if nxt.strip().startswith("=") else 2, line)
                    lines[i + 1] = ""
                    continue
            body.append(line)
        flush()
        return ParsedDocument(sections=sections, title=title)
