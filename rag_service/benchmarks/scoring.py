"""Retrieval scoring helpers (shared with scripts/benchmark_llm_evals.py semantics)."""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

WS_RE = re.compile(r"\s+")


@dataclass
class Question:
    id: str
    sheet: str
    category: str
    difficulty: str
    conversation_id: str
    turn: str
    question: str
    expected_behavior: str
    answerable: str
    source_docs: list[str]
    gold_passages: list[str]


@dataclass
class GradedRow:
    id: str
    sheet: str
    category: str
    difficulty: str
    conversation_id: str
    turn: str
    question: str
    answerable: str
    expected_behavior: str
    source_docs: str
    gold_passage: str
    graded: bool
    doc_hit: str
    passage_hit: str
    retrieval_ok: str
    retrieved_docs: str
    hit_count: int
    mode: str
    scores: str
    ranks: str
    timings_ms: str
    latency_ms: float | None
    error: str = ""
    recall_at_k: float | None = None
    precision_at_k: float | None = None
    mrr: float | None = None
    passage_recall_at_k: float | None = None
    passage_precision_at_k: float | None = None
    passage_mrr: float | None = None


RANK_FIELDS = (
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "passage_recall_at_k",
    "passage_precision_at_k",
    "passage_mrr",
)


def normalize_ws(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def split_docs(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").split("|") if p.strip()]


def split_passages(raw: str) -> list[str]:
    return [normalize_ws(p) for p in (raw or "").split("@@") if normalize_ws(p)]


def score_doc_hit(wanted: list[str], retrieved_filenames: list[str]) -> str:
    if not wanted:
        return "na"
    have = {Path(n).name for n in retrieved_filenames}
    return "yes" if all(Path(w).name in have for w in wanted) else "no"


def score_passage_hit(wanted: list[str], hit_texts: list[str]) -> str:
    if not wanted:
        return "na"
    blob = normalize_ws("\n".join(hit_texts))
    return "yes" if all(p in blob for p in wanted) else "no"


def _basename(name: str) -> str:
    return Path(name).name


def rank_metrics(
    source_docs: list[str],
    gold_passages: list[str],
    filenames: list[str],
    texts: list[str],
) -> dict[str, float | None]:
    """Macro-ready recall@k, precision@k, and MRR for one question.

    ``k`` is the returned hit list. A document hit counts when its filename
    basename is a gold source. A passage hit counts when that hit's text
    contains a whitespace-normalized gold segment. Missing gold of a kind
    yields ``None`` for those three scores. A complete miss is ``0``.
    Precision is ``None`` when there are no hits.
    """
    n_hits = max(len(filenames), len(texts))
    hit_names = [_basename(filenames[i]) if i < len(filenames) else "" for i in range(n_hits)]
    hit_texts = [normalize_ws(texts[i]) if i < len(texts) else "" for i in range(n_hits)]

    gold_names = {_basename(doc) for doc in source_docs if _basename(doc)}
    if not gold_names:
        recall_at_k = precision_at_k = mrr = None
    else:
        found = {name for name in hit_names if name in gold_names}
        recall_at_k = len(found) / len(gold_names)
        if n_hits == 0:
            precision_at_k = None
            mrr = 0.0
        else:
            precision_at_k = sum(name in gold_names for name in hit_names) / n_hits
            mrr = 0.0
            for rank, name in enumerate(hit_names, start=1):
                if name in gold_names:
                    mrr = 1.0 / rank
                    break

    passages = [normalize_ws(p) for p in gold_passages if normalize_ws(p)]
    if not passages:
        passage_recall_at_k = passage_precision_at_k = passage_mrr = None
    else:
        passage_recall_at_k = sum(any(p in text for text in hit_texts) for p in passages) / len(passages)
        if n_hits == 0:
            passage_precision_at_k = None
            passage_mrr = 0.0
        else:
            relevant = [any(p in text for p in passages) for text in hit_texts]
            passage_precision_at_k = sum(relevant) / n_hits
            passage_mrr = 0.0
            for rank, is_relevant in enumerate(relevant, start=1):
                if is_relevant:
                    passage_mrr = 1.0 / rank
                    break

    return {
        "recall_at_k": recall_at_k,
        "precision_at_k": precision_at_k,
        "mrr": mrr,
        "passage_recall_at_k": passage_recall_at_k,
        "passage_precision_at_k": passage_precision_at_k,
        "passage_mrr": passage_mrr,
    }


def mean_defined(rows: list[Any], field: str) -> float | None:
    vals = [v for row in rows if (v := getattr(row, field)) is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def ranking_means(rows: list[Any]) -> dict[str, float | None]:
    return {field: mean_defined(rows, field) for field in RANK_FIELDS}


def percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def grade_question(q: Question, search: dict[str, Any] | None, error: str,
                   latency_ms: float | None) -> GradedRow:
    import json

    hits = (search or {}).get("hits") or []
    filenames = [h.get("filename") or "" for h in hits]
    texts = [h.get("text") or "" for h in hits]
    has_gold = bool(q.source_docs or q.gold_passages)
    doc_hit = score_doc_hit(q.source_docs, filenames) if has_gold else "na"
    passage_hit = score_passage_hit(q.gold_passages, texts) if has_gold else "na"
    if not has_gold:
        retrieval_ok = "na"
    elif error:
        retrieval_ok = "no"
    else:
        checks = [c for c in (doc_hit, passage_hit) if c != "na"]
        retrieval_ok = "yes" if checks and all(c == "yes" for c in checks) else "no"

    scores = ";".join(f"{h.get('score')}" for h in hits)
    ranks = ";".join(json.dumps(h.get("ranks") or {}, separators=(",", ":")) for h in hits)
    timings = json.dumps((search or {}).get("timings_ms") or {}, separators=(",", ":"))
    metrics = rank_metrics(q.source_docs, q.gold_passages, filenames, texts)

    return GradedRow(
        id=q.id, sheet=q.sheet, category=q.category, difficulty=q.difficulty,
        conversation_id=q.conversation_id, turn=q.turn, question=q.question,
        answerable=q.answerable, expected_behavior=q.expected_behavior,
        source_docs="|".join(q.source_docs), gold_passage="@@".join(q.gold_passages),
        graded=has_gold and not error, doc_hit=doc_hit, passage_hit=passage_hit,
        retrieval_ok=retrieval_ok, retrieved_docs="|".join(filenames), hit_count=len(hits),
        mode=(search or {}).get("mode") or "", scores=scores, ranks=ranks,
        timings_ms=timings, latency_ms=latency_ms, error=error,
        recall_at_k=metrics["recall_at_k"], precision_at_k=metrics["precision_at_k"],
        mrr=metrics["mrr"], passage_recall_at_k=metrics["passage_recall_at_k"],
        passage_precision_at_k=metrics["passage_precision_at_k"],
        passage_mrr=metrics["passage_mrr"],
    )


def _field_rate(rows: list[GradedRow], field: str) -> float | None:
    relevant = [r for r in rows if getattr(r, field) != "na"]
    if not relevant:
        return None
    return sum(1 for r in relevant if getattr(r, field) == "yes") / len(relevant)


def sheet_stats(rows: list[GradedRow]) -> list[dict[str, Any]]:
    by_sheet: dict[str, list[GradedRow]] = defaultdict(list)
    for r in rows:
        by_sheet[r.sheet].append(r)
    out: list[dict[str, Any]] = []
    for sheet in sorted(by_sheet):
        group = by_sheet[sheet]
        graded = [r for r in group if r.graded]
        latencies = sorted(r.latency_ms for r in group if r.latency_ms is not None)
        out.append({
            "sheet": sheet,
            "questions": len(group),
            "graded": len(graded),
            "doc_hit_rate": _field_rate(graded, "doc_hit"),
            "passage_hit_rate": _field_rate(graded, "passage_hit"),
            "retrieval_ok_rate": _field_rate(graded, "retrieval_ok"),
            **ranking_means(graded),
            "latency_ms_median": statistics.median(latencies) if latencies else None,
            "latency_ms_p95": percentile(latencies, 95),
        })
    return out


def overall_summary(rows: list[GradedRow]) -> dict[str, Any]:
    graded = [r for r in rows if r.graded]
    latencies = sorted(r.latency_ms for r in rows if r.latency_ms is not None)
    return {
        "questions": len(rows),
        "graded": len(graded),
        "doc_hit_rate": _field_rate(graded, "doc_hit"),
        "passage_hit_rate": _field_rate(graded, "passage_hit"),
        "retrieval_ok_rate": _field_rate(graded, "retrieval_ok"),
        **ranking_means(graded),
        "latency_ms_median": statistics.median(latencies) if latencies else None,
        "latency_ms_p95": percentile(latencies, 95),
        "sheets": sheet_stats(rows),
    }


def write_results_csv(path: Path, rows: list[GradedRow]) -> None:
    import csv

    fields = list(asdict(rows[0]).keys()) if rows else [
        "id", "sheet", "category", "difficulty", "conversation_id", "turn", "question",
        "answerable", "expected_behavior", "source_docs", "gold_passage", "graded",
        "doc_hit", "passage_hit", "retrieval_ok", "retrieved_docs", "hit_count", "mode",
        "scores", "ranks", "timings_ms", "latency_ms", "error",
        *RANK_FIELDS,
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
