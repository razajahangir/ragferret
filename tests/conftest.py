"""Shared test helpers: a deterministic fake embedder, an in-memory store and a tiny PDF builder."""

from __future__ import annotations

import hashlib
import re
import uuid

import numpy as np
import pytest

from rag_service.store.repository import Collection, DocumentRecord, SaveOutcome


class FakeEmbedder:
    """Bag-of-words hashing vectors: texts sharing words get similar vectors. No model needed."""

    def __init__(self, dim: int = 64, model_id: str = "fake/bow") -> None:
        self.dim = dim
        self.model_id = model_id
        self.calls: list[list[str]] = []
        self.ready = True

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v + 1 / np.sqrt(self.dim)).tolist()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    async def check_ready(self) -> None:
        from rag_service.embedding.base import EmbedderNotReady

        if not self.ready:
            raise EmbedderNotReady("fake embedder not ready")

    async def aclose(self) -> None:
        pass


class MemoryStore:
    """In-memory DocumentStore for unit tests."""

    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, DocumentRecord] = {}
        self.chunks: dict[uuid.UUID, list] = {}
        self.saves = 0

    async def find_document_by_hash(self, collection_id, content_hash):
        return next((d for d in self.docs.values()
                     if d.collection_id == collection_id and d.content_hash == content_hash), None)

    async def find_document_by_filename(self, collection_id, filename):
        return next((d for d in self.docs.values()
                     if d.collection_id == collection_id and d.filename == filename), None)

    async def save_document(self, collection, doc, chunks, vectors):
        if same := await self.find_document_by_hash(collection.id, doc.content_hash):
            return SaveOutcome("duplicate", same)
        self.saves += 1
        previous = await self.find_document_by_filename(collection.id, doc.filename)
        if previous:
            self.docs.pop(previous.id)
            self.chunks.pop(previous.id)
        self.docs[doc.id] = doc
        self.chunks[doc.id] = list(zip(chunks, vectors, strict=True))
        return SaveOutcome("replaced" if previous else "created", doc)


def make_collection(embedder: FakeEmbedder, cid: int = 1, name: str = "kb") -> Collection:
    return Collection(id=cid, name=name, embedding_model=embedder.model_id, embedding_dim=embedder.dim,
                      fts_config="simple")


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one Helvetica text line per paragraph (latin-1 text)."""
    objects: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    font_id = 3 + 2 * n
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    for i, text in enumerate(pages):
        lines = []
        for j, line in enumerate(text.split("\n")):
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(f"BT /F1 11 Tf 50 {780 - 16 * j} Td ({esc}) Tj ET")
        stream = "\n".join(lines).encode("latin-1")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
                       f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode())
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


class MemoryCatalog(MemoryStore):
    """MemoryStore plus collections, so the HTTP API can be unit-tested without PostgreSQL."""

    def __init__(self) -> None:
        super().__init__()
        self.collections: dict[tuple[str, str], Collection] = {}
        self.up = True

    async def ping(self):
        if not self.up:
            raise ConnectionError("database down")

    async def create_collection(self, name, embedding_model, embedding_dim, fts_config, project=""):
        from rag_service.store.repository import CollectionExists, InvalidFtsLanguage

        if (project, name) in self.collections:
            raise CollectionExists(f"collection {name!r} already exists")
        if fts_config not in ("simple", "spanish", "english"):
            raise InvalidFtsLanguage(f"unknown PostgreSQL text-search config {fts_config!r}")
        c = Collection(id=len(self.collections) + 1, name=name, embedding_model=embedding_model,
                       embedding_dim=embedding_dim, fts_config=fts_config, project=project)
        self.collections[(project, name)] = c
        return c

    async def get_collection(self, name, project=""):
        from dataclasses import replace

        c = self.collections.get((project, name))
        if c is None:
            return None
        docs = [d for d in self.docs.values() if d.collection_id == c.id]
        return replace(c, document_count=len(docs), chunk_count=sum(d.chunk_count for d in docs))

    async def list_collections(self, project=""):
        names = sorted(n for p, n in self.collections if p == project)
        return [await self.get_collection(n, project) for n in names]

    async def delete_collection(self, name, project=""):
        c = self.collections.pop((project, name), None)
        if c is None:
            return False
        for doc_id in [d.id for d in self.docs.values() if d.collection_id == c.id]:
            self.docs.pop(doc_id)
            self.chunks.pop(doc_id)
        return True

    async def list_documents(self, collection_id):
        return sorted((d for d in self.docs.values() if d.collection_id == collection_id), key=lambda d: d.filename)

    async def delete_document(self, collection_id, document_id):
        d = self.docs.get(document_id)
        if d is None or d.collection_id != collection_id:
            return False
        self.docs.pop(document_id)
        self.chunks.pop(document_id)
        return True

    def rows(self, collection_id):
        for doc_id, items in self.chunks.items():
            doc = self.docs[doc_id]
            if doc.collection_id == collection_id:
                for i, (chunk, vec) in enumerate(items):
                    yield hash((doc_id, i)) & 0x7FFFFFFF, doc, chunk, vec


class MemoryVectorRetriever:
    name = "vector"

    def __init__(self, catalog: MemoryCatalog) -> None:
        self.catalog = catalog

    async def search(self, collection, query, query_vec, k):
        from rag_service.search.base import Hit

        scored = sorted(((float(np.dot(vec, query_vec)), cid, doc, ch) for cid, doc, ch, vec in
                         self.catalog.rows(collection.id)), key=lambda x: (-x[0], x[1]))[:k]
        return [Hit(cid, str(doc.id), doc.filename, ch.heading, ch.text, ch.page, s, {"vector": i})
                for i, (s, cid, doc, ch) in enumerate(scored, 1)]


class MemoryKeywordRetriever:
    name = "keyword"

    def __init__(self, catalog: MemoryCatalog) -> None:
        self.catalog = catalog

    async def search(self, collection, query, query_vec, k):
        from rag_service.search.base import Hit

        words = set(re.findall(r"\w+", query.lower()))
        scored = []
        for cid, doc, ch, _ in self.catalog.rows(collection.id):
            n = len(words & set(re.findall(r"\w+", ch.embed_text.lower())))
            if n:
                scored.append((n, cid, doc, ch))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [Hit(cid, str(doc.id), doc.filename, ch.heading, ch.text, ch.page, float(n), {"keyword": i})
                for i, (n, cid, doc, ch) in enumerate(scored[:k], 1)]
