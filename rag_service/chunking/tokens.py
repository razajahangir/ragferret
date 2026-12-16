"""Token counters used to size chunks.

`ApproxTokenCounter` needs no model files, so it works in api mode, where nothing may be
downloaded. It estimates XLM-RoBERTa / BGE-M3 SentencePiece tokens: one per punctuation mark,
one per word, plus one for every further 7 characters of a long word. BGE-M3 reads up to 8192
tokens, so an estimate is enough to keep chunks near CHUNK_TOKENS.
"""

from __future__ import annotations

import re

_PIECES = re.compile(r"\w+|[^\w\s]")


class ApproxTokenCounter:
    def count(self, text: str) -> int:
        n = 0
        for m in _PIECES.finditer(text):
            piece = m.group()
            n += 1 + (len(piece) - 1) // 7 if piece[0].isalnum() or piece[0] == "_" else 1
        return n
