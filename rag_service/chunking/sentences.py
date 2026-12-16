"""Rule-based sentence splitter for Spanish and English (no nltk/spaCy).

Rules:
- Blank lines end a paragraph, and every list item ("- ", "* ", "• ", "1. ", "2) ") starts a new
  block. Other line breaks inside a paragraph are soft wraps (as in PDFs) and are joined.
- Inside a block, a sentence ends at . ! ? or … (plus closing quotes/brackets) followed by
  whitespace and a capital letter, a digit or an opening mark (¿ ¡ « " ( ...).
- A single "." after a known abbreviation (Sr., Dra., p. ej., e.g., Avda.) or a single-letter
  initial is not a sentence end.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

# Lower-case, without the final dot. Kept short on purpose: a missed split only makes a chunk
# slightly less tidy, a wrong split never cuts a word.
ABBREVIATIONS = frozenset({
    # Spanish
    "sr", "sra", "srta", "sres", "sras", "dr", "dra", "drs", "dras", "dña", "ud", "uds", "vd", "vds",
    "lic", "ing", "arq", "prof", "profa", "pág", "págs", "pag", "núm", "num", "nº", "tel", "tlf", "telf",
    "av", "avda", "ej", "aprox", "dpto", "depto", "dept", "admón", "atte", "gral", "cía", "cia",
    "s.a", "s.l", "s.l.u", "ee.uu", "ref", "vol", "cap", "art", "arts", "fig", "figs", "máx", "mín",
    # English
    "mr", "mrs", "ms", "st", "vs", "jr", "e.g", "i.e", "a.m", "p.m", "approx", "inc", "ltd",
    "corp", "ed", "eds",
})

_LIST_ITEM = re.compile(r"^(?:[-*•·–]|\d{1,3}[.)])\s+")
_LIST_MARKER = re.compile(r"^\d{1,3}\.$")  # "1." at the start of a numbered item
_BOUNDARY = re.compile(r"([.!?…]+)([\"'»”’)\]]*)(\s+)")
_OPENERS = "¿¡\"'«“‘(["
_LEADING_PUNCT = "([{¿¡\"'«“‘"


def _blocks(text: str) -> Iterator[str]:
    """Paragraphs and list items, with soft line wraps joined."""
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        current = ""
        for raw in para.split("\n"):
            line = raw.strip()
            if not line:
                continue
            if _LIST_ITEM.match(line) and current:
                yield current
                current = line
            elif not current:
                current = line
            elif re.search(r"[^\W\d_]-$", current) and line[:1].islower():
                current = current[:-1] + line  # PDF hyphenation: "infor-\nmación"
            else:
                current = f"{current} {line}"
        if current:
            yield current


def _is_abbreviation(before: str) -> bool:
    m = re.search(r"(\S+)$", before)
    if not m:
        return False
    token = m.group(1).lstrip(_LEADING_PUNCT).lower()
    return token in ABBREVIATIONS or (len(token) == 1 and token.isalpha())


def _split_block(block: str) -> Iterator[str]:
    start = 0
    for m in _BOUNDARY.finditer(block):
        nxt = m.end()
        if nxt >= len(block):
            break
        c = block[nxt]
        if not (c.isupper() or c.isdigit() or c in _OPENERS):
            continue
        sentence = block[start:m.end(2)].strip()
        if m.group(1) == "." and (_is_abbreviation(block[start:m.start()]) or _LIST_MARKER.match(sentence)):
            continue
        if sentence:
            yield sentence
        start = nxt
    tail = block[start:].strip()
    if tail:
        yield tail


def iter_sentences(text: str) -> Iterator[tuple[str, bool]]:
    """(sentence, starts_new_block) pairs; the flag lets callers keep paragraph/list line breaks."""
    for block in _blocks(text):
        for i, sentence in enumerate(_split_block(block)):
            yield sentence, i == 0


def split_sentences(text: str) -> list[str]:
    return [s for s, _ in iter_sentences(text)]
