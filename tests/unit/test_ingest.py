import asyncio

import pytest

from rag_service.chunking.sentence_packer import SentencePackingChunker
from rag_service.chunking.tokens import ApproxTokenCounter
from rag_service.ingest import EmptyDocument, Ingestor, ModelMismatch, clean_filename
from rag_service.parsing.registry import ParserRegistry, UnsupportedFileType
from tests.conftest import FakeEmbedder, make_collection

DOC = "# Horario\n\nAbrimos de lunes a viernes. Cerramos los domingos.\n\n# Precios\n\nLa consulta cuesta 50 euros."


@pytest.fixture
def ingestor(store, embedder):
    return Ingestor(store, ParserRegistry.for_backend("basic"), SentencePackingChunker(ApproxTokenCounter()), embedder)


def run(coro):
    return asyncio.run(coro)


def test_duplicate_upload_creates_nothing(ingestor, store, embedder):
    coll = make_collection(embedder)
    first = run(ingestor.ingest(coll, "kb.md", DOC.encode()))
    assert (first.status, first.chunk_count) == ("created", 2)
    assert set(first.timings_ms) == {"parse", "chunk", "embed", "store", "total"}
    calls = len(embedder.calls)

    again = run(ingestor.ingest(coll, "kb.md", DOC.encode()))
    renamed = run(ingestor.ingest(coll, "copy-of-kb.md", DOC.encode()))  # same bytes, other name
    assert (again.status, again.document_id, again.chunk_count) == ("duplicate", first.document_id, 2)
    assert (renamed.status, renamed.document_id) == ("duplicate", first.document_id)
    assert store.saves == 1 and len(store.docs) == 1
    assert len(embedder.calls) == calls  # duplicates are never parsed or embedded


def test_same_filename_new_content_replaces(ingestor, store, embedder):
    coll = make_collection(embedder)
    first = run(ingestor.ingest(coll, "kb.md", DOC.encode()))
    second = run(ingestor.ingest(coll, "kb.md", (DOC + " Aceptamos tarjeta.").encode()))
    assert second.status == "replaced" and second.document_id != first.document_id
    assert list(store.docs) == [second.document_id]


def test_same_content_other_collection_is_new(ingestor, store, embedder):
    run(ingestor.ingest(make_collection(embedder, 1, "a"), "kb.md", DOC.encode()))
    assert run(ingestor.ingest(make_collection(embedder, 2, "b"), "kb.md", DOC.encode())).status == "created"


def test_embedded_text_has_heading(ingestor, store, embedder):
    run(ingestor.ingest(make_collection(embedder), "kb.md", DOC.encode()))
    assert embedder.calls[-1][1] == "Precios\n\nLa consulta cuesta 50 euros."


def test_model_mismatch(ingestor, embedder):
    other = make_collection(FakeEmbedder(dim=32, model_id="other/model"))
    with pytest.raises(ModelMismatch, match="cannot be mixed"):
        run(ingestor.ingest(other, "kb.md", DOC.encode()))


def test_empty_and_unsupported(ingestor, embedder):
    with pytest.raises(EmptyDocument):
        run(ingestor.ingest(make_collection(embedder), "empty.txt", b"  \n "))
    with pytest.raises(UnsupportedFileType):
        run(ingestor.ingest(make_collection(embedder), "x.exe", b"MZ"))


def test_clean_filename():
    assert clean_filename("C:\\Users\\ana\\kb.pdf") == "kb.pdf"
    assert clean_filename("../../etc/kb.md") == "kb.md"
    assert clean_filename("") == "unnamed"
