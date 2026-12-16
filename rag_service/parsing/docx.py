"""Word .docx with python-docx. Sections follow the built-in Heading 1-9 / Title styles; tables
become one line per row ("cell | cell"), list paragraphs become "- item" lines."""

from __future__ import annotations

import io
import re

from .base import ParsedDocument, ParseError, Section

_HEADING = re.compile(r"^(?:Heading|Título|Titulo)\s*(\d)$", re.IGNORECASE)


def _level(style_name: str) -> int | None:
    if style_name in ("Title", "Título", "Titulo"):
        return 1
    m = _HEADING.match(style_name)
    return int(m.group(1)) if m else None


class DocxParser:
    extensions = (".docx",)

    def parse(self, data: bytes, filename: str) -> ParsedDocument:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        try:
            document = docx.Document(io.BytesIO(data))
        except Exception as e:  # python-docx raises several unrelated types for bad files
            raise ParseError(f"{filename} is not a readable .docx file: {e}") from e

        sections: list[Section] = []
        path: list[tuple[int, str]] = []
        body: list[str] = []
        title: str | None = None

        def flush() -> None:
            content = "\n".join(body).strip()
            if content:
                sections.append(Section(text=content, heading=" > ".join(t for _, t in path) or None))
            body.clear()

        for block in document.iter_inner_content():
            if isinstance(block, Table):
                for row in block.rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        value = " ".join(cell.text.split())
                        if value and (not cells or cells[-1] != value):  # merged cells repeat
                            cells.append(value)
                    if cells:
                        body.append(" | ".join(cells))
                body.append("")
                continue
            assert isinstance(block, Paragraph)
            text = block.text.strip()
            if not text:
                body.append("")
                continue
            style = block.style.name if block.style is not None else ""
            level = _level(style)
            if level:
                flush()
                while path and path[-1][0] >= level:
                    path.pop()
                path.append((level, text))
                title = title or (text if level == 1 else None)
            elif "List" in style:
                body.append(f"- {text}")
            else:
                body.append(text)
                body.append("")  # Word paragraphs are real paragraphs
        flush()
        return ParsedDocument(sections=sections, title=title or (document.core_properties.title or None))
