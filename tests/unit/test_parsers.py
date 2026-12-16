import io

import docx
import pytest
from pypdf import PdfReader, PdfWriter

from rag_service.parsing.base import ParseError
from rag_service.parsing.docx import DocxParser
from rag_service.parsing.markdown import MarkdownParser
from rag_service.parsing.pdf import PdfParser
from rag_service.parsing.registry import ParserRegistry, UnsupportedFileType
from rag_service.parsing.text import TextParser
from tests.conftest import make_pdf


def test_text_encodings_and_binary():
    assert TextParser().parse("Horario: ¡abrimos!".encode("cp1252"), "a.txt").sections[0].text == "Horario: ¡abrimos!"
    assert TextParser().parse("\ufeffAñadido".encode(), "a.txt").sections[0].text == "Añadido"
    assert TextParser().parse("Hola".encode("utf-16"), "a.txt").sections[0].text == "Hola"
    assert TextParser().parse(b"   \n", "a.txt").sections == []
    with pytest.raises(ParseError):
        TextParser().parse(b"\x00\x01\x02binary", "a.txt")


def test_markdown_heading_paths_and_cleanup():
    md = """---
title: ignored front matter
---
Intro sin título.

# Clínica Sol

Bienvenidos a **nuestra** clínica. Ver [web](https://x.es).

## Horario
Lunes a *viernes*.

```
# not a heading
```

## Precios
### Adultos
Cuesta `10` euros.

Setext Title
============
Texto final.

---
"""
    doc = MarkdownParser().parse(md.encode(), "kb.md")
    got = [(s.heading, s.text) for s in doc.sections]
    assert got == [
        (None, "Intro sin título."),
        ("Clínica Sol", "Bienvenidos a nuestra clínica. Ver web."),
        ("Clínica Sol > Horario", "Lunes a viernes.\n\n# not a heading"),
        ("Clínica Sol > Precios > Adultos", "Cuesta 10 euros."),
        ("Setext Title", "Texto final."),
    ]
    assert doc.title == "Clínica Sol"


def build_docx() -> bytes:
    d = docx.Document()
    d.add_heading("Clínica Sol", level=1)
    d.add_paragraph("Bienvenidos.")
    d.add_heading("Horario", level=2)
    d.add_paragraph("Abrimos de lunes a viernes.")
    d.add_paragraph("Primera cita", style="List Bullet")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Día", "Horas"
    table.cell(1, 0).text, table.cell(1, 1).text = "Sábado", "10-14"
    d.add_heading("Precios", level=2)
    d.add_paragraph("Consulta: 50 euros.")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_docx_headings_lists_tables():
    doc = DocxParser().parse(build_docx(), "kb.docx")
    assert [s.heading for s in doc.sections] == ["Clínica Sol", "Clínica Sol > Horario", "Clínica Sol > Precios"]
    assert doc.sections[1].text == "Abrimos de lunes a viernes.\n\n- Primera cita\nDía | Horas\nSábado | 10-14"
    assert doc.title == "Clínica Sol"
    with pytest.raises(ParseError):
        DocxParser().parse(b"not a zip", "bad.docx")


def test_pdf_pages_outline_and_sentence_carry():
    pdf = make_pdf(["Horario de la clínica. Abrimos los lunes\ny los martes por la", "mañana. Cerramos en agosto.",
                    "Consulta: 50 euros."])
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf)))
    writer.add_outline_item(title="Horario", page_number=0)
    writer.add_outline_item(title="Precios", page_number=2)
    buf = io.BytesIO()
    writer.write(buf)
    doc = PdfParser().parse(buf.getvalue(), "kb.pdf")
    assert [(s.page, s.heading) for s in doc.sections] == [(1, "Horario"), (2, "Horario"), (3, "Precios")]
    assert doc.sections[0].text == "Horario de la clínica."
    assert doc.sections[1].text.startswith("Abrimos los lunes")  # unfinished sentence moved to page 2
    assert "por la mañana. Cerramos en agosto." in " ".join(doc.sections[1].text.split())


def test_pdf_errors():
    with pytest.raises(ParseError):
        PdfParser().parse(b"%PDF-1.4 garbage", "bad.pdf")
    with pytest.raises(ParseError, match="no text layer"):
        PdfParser().parse(make_pdf([""]), "scan.pdf")


def test_registry():
    reg = ParserRegistry.for_backend("basic")
    assert isinstance(reg.get("Docs/KB.MD"), MarkdownParser)
    assert isinstance(reg.get("a.pdf"), PdfParser)
    with pytest.raises(UnsupportedFileType, match="supported: .docx"):
        reg.get("photo.png")
