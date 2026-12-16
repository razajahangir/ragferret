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

    return GradedRow(
        id=q.id, sheet=q.sheet, category=q.category, difficulty=q.difficulty,
        conversation_id=q.conversation_id, turn=q.turn, question=q.question,
        answerable=q.answerable, expected_behavior=q.expected_behavior,
        source_docs="|".join(q.source_docs), gold_passage="@@".join(q.gold_passages),
        graded=has_gold and not error, doc_hit=doc_hit, passage_hit=passage_hit,
        retrieval_ok=retrieval_ok, retrieved_docs="|".join(filenames), hit_count=len(hits),
        mode=(search or {}).get("mode") or "", scores=scores, ranks=ranks,
        timings_ms=timings, latency_ms=latency_ms, error=error,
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
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
