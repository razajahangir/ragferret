"""Pure scoring helpers for llm-evals retrieval benchmarks."""

from rag_service.benchmarks.scoring import (
    Question,
    grade_question,
    overall_summary,
    rank_metrics,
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
    assert row.recall_at_k == 1.0
    assert row.mrr == 1.0
    assert row.passage_mrr == 1.0
    summary = overall_summary([row])
    assert summary["graded"] == 1
    assert summary["retrieval_ok_rate"] == 1.0
    assert summary["recall_at_k"] == 1.0
    assert summary["precision_at_k"] == 1.0
    assert summary["mrr"] == 1.0
    assert summary["passage_recall_at_k"] == 1.0
    assert summary["sheets"][0]["mrr"] == 1.0


def test_rank_metrics_partial_and_missing_gold():
    first = rank_metrics(["hours.md"], ["nine to two"], ["hours.md"], ["open nine to two"])
    assert first["recall_at_k"] == 1.0
    assert first["precision_at_k"] == 1.0
    assert first["mrr"] == 1.0
    assert first["passage_recall_at_k"] == 1.0
    assert first["passage_precision_at_k"] == 1.0
    assert first["passage_mrr"] == 1.0

    partial = rank_metrics(
        ["dir/a.md", "b.md"],
        ["gold sentence"],
        ["other.md", "a.md"],
        ["nothing here", "the gold   sentence is here"],
    )
    assert partial["recall_at_k"] == 0.5
    assert partial["precision_at_k"] == 0.5
    assert partial["mrr"] == 0.5
    assert partial["passage_recall_at_k"] == 1.0
    assert partial["passage_precision_at_k"] == 0.5
    assert partial["passage_mrr"] == 0.5

    repeated = rank_metrics(["a.md"], [], ["a.md", "a.md", "b.md"], ["", "", ""])
    assert repeated["recall_at_k"] == 1.0
    assert repeated["precision_at_k"] == 2 / 3
    assert repeated["mrr"] == 1.0
    assert repeated["passage_recall_at_k"] is None
    assert repeated["passage_precision_at_k"] is None
    assert repeated["passage_mrr"] is None

    docs_only_missing = rank_metrics([], ["only passage"], ["a.md"], ["only passage"])
    assert docs_only_missing["recall_at_k"] is None
    assert docs_only_missing["precision_at_k"] is None
    assert docs_only_missing["mrr"] is None
    assert docs_only_missing["passage_mrr"] == 1.0

    miss = rank_metrics(["a.md"], ["missing"], ["b.md"], ["other"])
    assert miss["recall_at_k"] == 0.0
    assert miss["precision_at_k"] == 0.0
    assert miss["mrr"] == 0.0
    assert miss["passage_recall_at_k"] == 0.0
    assert miss["passage_mrr"] == 0.0

    empty = rank_metrics(["a.md"], ["p"], [], [])
    assert empty["recall_at_k"] == 0.0
    assert empty["precision_at_k"] is None
    assert empty["mrr"] == 0.0
    assert empty["passage_precision_at_k"] is None
    assert empty["passage_mrr"] == 0.0
