"""Near-duplicate collapse after fusion."""

import asyncio
import uuid

from rag_service.chunking.base import Chunk
from rag_service.search.base import Hit
from rag_service.search.dedup import collapse_near_duplicates, is_near_duplicate, normalize_text
from rag_service.search.pipeline import SearchPipeline
from rag_service.search.rrf import ReciprocalRankFusion
from rag_service.store.repository import DocumentRecord
from tests.conftest import (
    FakeEmbedder,
    MemoryCatalog,
    MemoryKeywordRetriever,
    MemoryVectorRetriever,
    make_collection,
)


def _hit(chunk_id: int, doc: str, text: str, filename: str = "guide.md") -> Hit:
    return Hit(chunk_id=chunk_id, document_id=doc, filename=filename, heading=None, text=text,
               score=1.0 / chunk_id, ranks={"vector": chunk_id})


def test_normalize_collapses_whitespace():
    assert normalize_text("  Hello\n  world  ") == "hello world"


def test_containment_and_jaccard_same_document():
    a = _hit(1, "d1", "Zone 2: Turkey, Egypt, Japan. Passes cost $6.")
    b = _hit(2, "d1", "Zone 2: Turkey, Egypt, Japan. Passes cost $6. Extra note.")
    c = _hit(3, "d1", "Completely different section about SIM replacement.")
    other = _hit(4, "d2", "Zone 2: Turkey, Egypt, Japan. Passes cost $6.")
    assert is_near_duplicate(a, b, 0.85)
    assert not is_near_duplicate(a, c, 0.85)
    assert not is_near_duplicate(a, other, 0.85)  # different documents never collapse


def test_collapse_keeps_first_and_diverse_sections():
    hits = [
        _hit(1, "d1", "Zone 1: Canada, Mexico, United Kingdom."),
        _hit(2, "d1", "Zone 1: Canada, Mexico, United Kingdom. More detail."),
        _hit(3, "d1", "A 3-day Zone 1 pass costs $6."),
        _hit(4, "d2", "Zone 1: Canada, Mexico, United Kingdom."),
        _hit(5, "d1", "zone 1: canada, mexico, united kingdom."),
    ]
    out = collapse_near_duplicates(hits, overlap_ratio=0.85)
    assert [h.chunk_id for h in out] == [1, 3, 4]


def test_collapse_disabled_when_overlap_zero():
    hits = [_hit(1, "d1", "same"), _hit(2, "d1", "same")]
    assert len(collapse_near_duplicates(hits, overlap_ratio=0.0)) == 2


async def _seed_family_chunks(catalog: MemoryCatalog, coll, emb: FakeEmbedder) -> None:
    catalog.collections[("", coll.name)] = coll
    doc = DocumentRecord(id=uuid.uuid4(), collection_id=coll.id, filename="billing.md",
                         content_hash="abc", size_bytes=10, chunk_count=3)
    chunks = [
        Chunk(0, "Family discount: 10% off for 3 or more lines."),
        Chunk(1, "Family discount: 10% off for 3 or more lines. See billing."),
        Chunk(2, "Autopay saves $2 per line each month."),
    ]
    vectors = await emb.embed_documents([c.embed_text for c in chunks])
    await catalog.save_document(coll, doc, chunks, vectors)


def test_pipeline_dedup_frees_slots_for_other_chunks():
    catalog, emb = MemoryCatalog(), FakeEmbedder()
    coll = make_collection(emb)
    asyncio.run(_seed_family_chunks(catalog, coll, emb))
    p = SearchPipeline(emb, MemoryVectorRetriever(catalog), MemoryKeywordRetriever(catalog),
                       ReciprocalRankFusion(60), candidates_k=50, dedup_near_chunks=True)
    result = asyncio.run(p.search(coll, "family discount autopay", top_k=2))
    texts = [h.text for h in result.hits]
    assert len(result.hits) == 2
    assert any("Autopay" in t for t in texts)
    assert result.timings_ms.get("dedup") is not None


def test_pipeline_can_disable_dedup():
    catalog, emb = MemoryCatalog(), FakeEmbedder()
    coll = make_collection(emb)
    asyncio.run(_seed_family_chunks(catalog, coll, emb))
    p = SearchPipeline(emb, MemoryVectorRetriever(catalog), MemoryKeywordRetriever(catalog),
                       ReciprocalRankFusion(60), candidates_k=50, dedup_near_chunks=False)
    result = asyncio.run(p.search(coll, "family discount", top_k=2))
    assert result.timings_ms.get("dedup") is None
    assert len(result.hits) == 2
