"""PDF with pypdf (text layer only; scanned PDFs without text need OCR, which this parser does not do).

One section per page, so search results can cite the page. Headings come from the PDF outline
(bookmarks) when it has one. A sentence that runs over a page break is moved whole to the next
page, so no chunk ever holds half a sentence.
"""

from __future__ import annotations

import io
import logging
import re

from .base import ParsedDocument, ParseError, Section

log = logging.getLogger("rag.parse.pdf")
_SENTENCE_END = re.compile(r"[.!?…:][\"'»”’)\]]*$")
_LAST_BOUNDARY = re.compile(r"[.!?…][\"'»”’)\]]*\s+(?=[A-ZÁÉÍÓÚÑ¿¡\d])")


def _outline_headings(reader) -> dict[int, str]:
    """0-based page index -> title of the outline entry that starts there (deepest wins)."""
    starts: dict[int, str] = {}

    def walk(items):
        for item in items:
            if isinstance(item, list):
                walk(item)
                continue
            try:
                page = reader.get_destination_page_number(item)
                title = str(item.title).strip()
            except Exception as e:  # noqa: BLE001 - broken outline entries are common; skip them
                log.debug("skipping outline entry: %s", e)
                continue
            if page is not None and page >= 0 and title:
                starts[page] = title

    try:
        walk(reader.outline)
    except Exception as e:  # noqa: BLE001 - the outline is optional; never fail an upload over it
        log.debug("no usable outline: %s", e)
    return starts


class PdfParser:
    extensions = (".pdf",)

    def parse(self, data: bytes, filename: str) -> ParsedDocument:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise ParseError(f"{filename} is password-protected")
            pages = [(p.extract_text() or "") for p in reader.pages]
        except ParseError:
            raise
        except (PdfReadError, ValueError, KeyError, TypeError) as e:
            raise ParseError(f"{filename} is not a readable PDF: {e}") from e

        starts = _outline_headings(reader)
        heading: str | None = None
        sections: list[Section] = []
        carry = ""
        for index, raw in enumerate(pages):
            heading = starts.get(index, heading)
            text = (carry + " " + raw.strip()).strip() if carry else raw.strip()
            carry = ""
            if index + 1 < len(pages) and text and not _SENTENCE_END.search(text):
                cut = None
                for cut_match in _LAST_BOUNDARY.finditer(text):
                    cut = cut_match.end()
                if cut:  # move the unfinished last sentence to the next page
                    text, carry = text[:cut].rstrip(), text[cut:]
            if text:
                sections.append(Section(text=text, heading=heading, page=index + 1))
        if carry:
            sections.append(Section(text=carry, heading=heading, page=len(pages)))
        if not sections and pages:
            raise ParseError(f"{filename} has no text layer (scanned PDF?); OCR is not supported")
        title = (reader.metadata.title if reader.metadata else None) or None
        return ParsedDocument(sections=sections, title=str(title) if title else None)
