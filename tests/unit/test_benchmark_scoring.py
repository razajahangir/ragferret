"""Pure scoring helpers for llm-evals retrieval benchmarks."""

from rag_service.benchmarks.scoring import (
    Question,
    grade_question,
    overall_summary,
    score_doc_hit,
    score_passage_hit,
)


def test_score_doc_and_passage():
    assert score_doc_hit(["a.md", "b.md"], ["b.md", "a.md"]) == "yes"
    assert score_doc_hit(["a.md"], ["b.md"]) == "no"
    assert score_doc_hit([], ["a.md"]) == "na"
    assert score_passage_hit(["hello world"], ["… hello   world …"]) == "yes"
    assert score_passage_hit(["missing"], ["hello"]) == "no"


def test_grade_and_summary():
    q = Question(
        id="1", sheet="A01", category="A01", difficulty="easy",
        conversation_id="", turn="", question="hours?", expected_behavior="",
        answerable="yes", source_docs=["hours.md"], gold_passages=["nine to two"],
    )
    search = {
        "mode": "hybrid",
        "hits": [{"filename": "hours.md", "text": "open nine to two", "score": 0.1, "ranks": {"vector": 1}}],
        "timings_ms": {"total": 12.0},
    }
    row = grade_question(q, search, "", 12.0)
    assert row.retrieval_ok == "yes"
    assert row.doc_hit == "yes"
    summary = overall_summary([row])
    assert summary["graded"] == 1
    assert summary["retrieval_ok_rate"] == 1.0
