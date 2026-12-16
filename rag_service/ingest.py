"""Ingestion: file bytes -> parse -> chunk -> embed -> store, with timings.

Deduplication by content hash (SHA-256 of the file bytes):
- the same bytes already in the collection: nothing is stored ("duplicate")
- the same filename with new bytes: the old document is replaced in one transaction ("replaced")
  (both checks are repeated inside the store's transaction, so concurrent uploads stay consistent)
- otherwise: a new document ("created")
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

from .chunking.base import Chunker
from .embedding.base import Embedder
from .parsing.base import ParseError
from .parsing.registry import ParserRegistry
from .store.repository import Collection, DocumentRecord, DocumentStore

log = logging.getLogger("rag.ingest")


class ModelMismatch(ValueError):
    """The collection was built with another embedding model or dimension."""


class EmptyDocument(ValueError):
    """The file parsed fine but contains no text."""


@dataclass
class IngestResult:
    document_id: uuid.UUID
    filename: str
    status: str  # created | replaced | duplicate
    chunk_count: int
    timings_ms: dict[str, float] = field(default_factory=dict)


def check_model(collection: Collection, embedder: Embedder) -> None:
    if collection.embedding_model != embedder.model_id or collection.embedding_dim != embedder.dim:
        raise ModelMismatch(
            f"collection {collection.name!r} uses {collection.embedding_model} ({collection.embedding_dim} dims) "
            f"but this service embeds with {embedder.model_id} ({embedder.dim} dims); vectors from different "
            "models cannot be mixed. Use another collection or switch EMBEDDING_MODEL back.")


def clean_filename(filename: str) -> str:
    """Base name only (browsers and curl may send paths), at most 255 characters."""
    name = PureWindowsPath(PurePosixPath(filename or "").name).name.strip()
    return name[:255] or "unnamed"


class Ingestor:
    def __init__(self, store: DocumentStore, parsers: ParserRegistry, chunker: Chunker, embedder: Embedder) -> None:
        self.store = store
        self.parsers = parsers
        self.chunker = chunker
        self.embedder = embedder

    async def ingest(self, collection: Collection, filename: str, data: bytes,
                     content_type: str | None = None) -> IngestResult:
        started = time.perf_counter()
        timings: dict[str, float] = {}

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            timings[name] = round((now - since) * 1000, 1)
            return now

        filename = clean_filename(filename)
        check_model(collection, self.embedder)
        parser = self.parsers.get(filename)  # UnsupportedFileType before any work
        content_hash = hashlib.sha256(data).hexdigest()

        existing = await self.store.find_document_by_hash(collection.id, content_hash)
        if existing is not None:
            timings["total"] = round((time.perf_counter() - started) * 1000, 1)
            log.info("duplicate collection=%s file=%s same_as=%s", collection.name, filename, existing.filename)
            return IngestResult(existing.id, existing.filename, "duplicate", existing.chunk_count, timings)

        t = time.perf_counter()
        parsed = await asyncio.to_thread(parser.parse, data, filename)
        t = lap("parse", t)
        chunks = await asyncio.to_thread(self.chunker.chunk, parsed)
        t = lap("chunk", t)
        if not chunks:
            raise EmptyDocument(f"{filename} contains no extractable text")
        vectors = await self.embedder.embed_documents([c.embed_text for c in chunks])
        t = lap("embed", t)

        doc = DocumentRecord(id=uuid.uuid4(), collection_id=collection.id, filename=filename,
                             content_hash=content_hash, size_bytes=len(data), chunk_count=len(chunks),
                             content_type=content_type, title=parsed.title)
        # The store re-checks for duplicates inside its transaction: another upload of the same
        # bytes may have finished while this one was embedding.
        outcome = await self.store.save_document(collection, doc, chunks, vectors)
        lap("store", t)
        timings["total"] = round((time.perf_counter() - started) * 1000, 1)
        saved = outcome.document
        log.info("%s collection=%s file=%s chunks=%d timings_ms=%s", outcome.status, collection.name, saved.filename,
                 saved.chunk_count, timings)
        return IngestResult(saved.id, saved.filename, outcome.status, saved.chunk_count, timings)


__all__ = ["EmptyDocument", "IngestResult", "Ingestor", "ModelMismatch", "ParseError", "check_model"]
