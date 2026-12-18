from itertools import pairwise

import pytest

from pydantic import ValidationError

from rag_service.chunking.factory import create_chunker
from rag_service.chunking.hierarchical import HierarchicalChunker
from rag_service.chunking.paragraph_packer import ParagraphPackingChunker
from rag_service.chunking.recursive import RecursiveChunker
from rag_service.chunking.sentence_packer import SentencePackingChunker, pack_windows
from rag_service.chunking.sentences import split_sentences
from rag_service.chunking.tokens import ApproxTokenCounter
from rag_service.config import Settings
from rag_service.parsing.base import ParsedDocument, Section


class WordCounter:
    """1 token per whitespace word: makes the budgets in these tests easy to reason about."""

    def count(self, text: str) -> int:
        return len(text.split())


def sentence(i: int, words: int = 10) -> str:
    return " ".join([f"S{i}"] + ["palabra"] * (words - 2) + ["fin."])


def make_doc(n: int, words: int = 10, heading: str | None = None) -> ParsedDocument:
    return ParsedDocument(sections=[Section(text=" ".join(sentence(i, words) for i in range(n)), heading=heading)])


def test_pack_windows_overlap_and_progress():
    # budget 30 = 3 sentences; overlap 9 < one 10-token sentence -> no overlap possible
    assert pack_windows([10] * 7, 30, 9) == [(0, 3), (3, 6), (6, 7)]
    # overlap 10 -> one sentence repeated
    assert pack_windows([10] * 7, 30, 10) == [(0, 3), (2, 5), (4, 7)]


def test_pack_windows_long_sentence_is_its_own_chunk():
    assert pack_windows([5, 100, 5, 5], 20, 6) == [(0, 1), (1, 2), (2, 4)]


def test_pack_windows_never_repeats_whole_previous_chunk():
    # second sentence alone fills the window; overlap must not be the entire previous window
    # 2 sentences per window; 1 sentence (3 tokens) of overlap fits the 5-token overlap budget
    windows = pack_windows([3, 3, 3, 3, 3, 3], 6, 5)
    assert windows == [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
    # a window of one sentence can't overlap at all (that would repeat the whole window)
    assert pack_windows([3, 3, 3], 3, 3) == [(0, 1), (1, 2), (2, 3)]
    assert all(b[1] > a[1] for a, b in pairwise(windows))  # every window adds new sentences


def test_chunks_are_whole_sentences_with_about_30_percent_overlap():
    chunker = SentencePackingChunker(WordCounter(), chunk_tokens=100, overlap_ratio=0.3)
    doc = make_doc(40, words=10)
    chunks = chunker.chunk(doc)
    all_sentences = set(split_sentences(doc.sections[0].text))
    assert len(chunks) > 3
    for c in chunks:
        sents = split_sentences(c.text)
        assert all(s in all_sentences for s in sents)  # never a partial sentence
        assert c.token_count <= 100
    for prev, nxt in pairwise(chunks):
        p, n = split_sentences(prev.text), split_sentences(nxt.text)
        shared = [s for s in n if s in p]
        assert shared == p[-len(shared):]  # overlap = tail of previous chunk, whole sentences
        assert len(shared) == 3  # 30 tokens of 100 -> three 10-word sentences
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    # every sentence is covered
    covered = {s for c in chunks for s in split_sentences(c.text)}
    assert covered == all_sentences


def test_zero_overlap():
    chunks = SentencePackingChunker(WordCounter(), chunk_tokens=50, overlap_ratio=0.0).chunk(make_doc(10))
    texts = [s for c in chunks for s in split_sentences(c.text)]
    assert len(texts) == 10 == len(set(texts))


def test_long_sentence_is_not_cut():
    long = "Es " + " ".join(["muy"] * 150) + " largo."
    doc = ParsedDocument(sections=[Section(text=f"Corta uno. {long} Corta dos.")])
    chunks = SentencePackingChunker(WordCounter(), chunk_tokens=60, overlap_ratio=0.3).chunk(doc)
    assert any(c.text == long for c in chunks)
    assert all(long not in c.text or c.text == long for c in chunks)


def test_sections_are_not_crossed_and_heading_is_prepended():
    doc = ParsedDocument(sections=[
        Section(text="Abrimos a las nueve. Cerramos a las dos.", heading="Horario"),
        Section(text="Cuesta diez euros.", heading="Precios > Adultos", page=2),
        Section(text="   "),
    ])
    chunks = SentencePackingChunker(ApproxTokenCounter(), chunk_tokens=300).chunk(doc)
    assert [(c.heading, c.text, c.page) for c in chunks] == [
        ("Horario", "Abrimos a las nueve. Cerramos a las dos.", None),
        ("Precios > Adultos", "Cuesta diez euros.", 2),
    ]
    assert chunks[1].embed_text == "Precios > Adultos\n\nCuesta diez euros."
    assert chunks[0].token_count > ApproxTokenCounter().count(chunks[0].text)  # heading counted


def test_heading_uses_budget():
    chunker = SentencePackingChunker(WordCounter(), chunk_tokens=100, overlap_ratio=0.0)
    with_heading = chunker.chunk(make_doc(20, heading=" ".join(["título"] * 20)))
    assert all(c.token_count <= 100 for c in with_heading)
    assert len(split_sentences(with_heading[0].text)) == 8  # 80 tokens left for sentences


def test_paragraph_breaks_are_kept_inside_chunks():
    doc = ParsedDocument(sections=[Section(text="Horario:\n- Lunes 9 a 14\n- Martes cerrado")])
    [chunk] = SentencePackingChunker(ApproxTokenCounter()).chunk(doc)
    assert chunk.text == "Horario:\n- Lunes 9 a 14\n- Martes cerrado"


def test_invalid_settings():
    with pytest.raises(ValueError):
        SentencePackingChunker(WordCounter(), chunk_tokens=100, overlap_ratio=1.0)


def test_hierarchical_merges_siblings_and_keeps_pages_apart():
    doc = ParsedDocument(sections=[
        Section(text="Uno dos.", heading="Precios > Adultos"),
        Section(text="Tres cuatro.", heading="Precios > Ninos"),
        Section(text="Cinco seis.", heading="Horario > Verano"),
        Section(text="Pagina dos.", heading="Precios > Adultos", page=2),
    ])
    chunks = HierarchicalChunker(WordCounter(), chunk_tokens=50, overlap_ratio=0).chunk(doc)
    assert [(c.heading, c.page) for c in chunks] == [
        ("Precios", None),
        ("Horario > Verano", None),
        ("Precios > Adultos", 2),
    ]
    assert chunks[0].text == "Adultos\nUno dos.\n\nNinos\nTres cuatro."
    assert chunks[1].text == "Cinco seis."
    assert chunks[2].text == "Pagina dos."
    assert chunks[0].token_count <= 50


def test_hierarchical_sentence_splits_an_oversized_section():
    doc = ParsedDocument(sections=[
        Section(text=" ".join(sentence(i, 10) for i in range(6)), heading="Precios > Adultos"),
    ])
    chunks = HierarchicalChunker(WordCounter(), chunk_tokens=30, overlap_ratio=0).chunk(doc)
    assert len(chunks) > 1
    assert all(c.heading == "Precios > Adultos" for c in chunks)
    assert all(c.token_count <= 30 for c in chunks)
    covered = {s for c in chunks for s in split_sentences(c.text)}
    assert covered == set(split_sentences(doc.sections[0].text))


def test_paragraph_packer_keeps_a_paragraph_and_splits_a_long_one():
    short = ParsedDocument(sections=[Section(
        text="Uno dos tres. Cuatro cinco seis.\n\nSiete ocho nueve.",
    )])
    [chunk] = ParagraphPackingChunker(WordCounter(), chunk_tokens=100, overlap_ratio=0).chunk(short)
    assert chunk.text == "Uno dos tres. Cuatro cinco seis.\nSiete ocho nueve."

    long = ParsedDocument(sections=[Section(text=" ".join(sentence(i, 10) for i in range(5)))])
    chunks = ParagraphPackingChunker(WordCounter(), chunk_tokens=25, overlap_ratio=0).chunk(long)
    assert [len(split_sentences(c.text)) for c in chunks] == [2, 2, 1]
    assert all(c.token_count <= 25 for c in chunks)


def test_recursive_splits_on_blank_lines_before_sentences_and_overlaps():
    doc = ParsedDocument(sections=[Section(text="Alpha beta.\n\nGamma delta epsilon.")])
    chunks = RecursiveChunker(WordCounter(), chunk_tokens=4, overlap_ratio=0).chunk(doc)
    assert [c.text for c in chunks] == ["Alpha beta.", "Gamma delta epsilon."]

    paras = "\n\n".join(" ".join(["palabra"] * 10) for _ in range(4))
    overlapped = RecursiveChunker(WordCounter(), chunk_tokens=30, overlap_ratio=0.4).chunk(
        ParsedDocument(sections=[Section(text=paras)]),
    )
    assert len(overlapped) == 2
    assert all(c.token_count <= 30 for c in overlapped)
    first, second = overlapped
    assert first.text.count("palabra") == 30
    assert second.text.startswith(first.text.split("\n")[-1])


def test_factory_dispatches_each_strategy():
    for name, cls in (
        ("sentence_packer", SentencePackingChunker),
        ("paragraph_packer", ParagraphPackingChunker),
        ("recursive", RecursiveChunker),
        ("hierarchical", HierarchicalChunker),
    ):
        chunker = create_chunker(Settings(chunk_strategy=name))
        assert isinstance(chunker, cls)


def test_unknown_strategy_fails_validation():
    with pytest.raises(ValidationError):
        Settings(chunk_strategy="semantic")


def test_approx_counter():
    c = ApproxTokenCounter()
    assert c.count("") == 0
    assert c.count("hola, mundo.") == 4
    assert c.count("internacionalización") == 1 + (20 - 1) // 7
