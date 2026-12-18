#!/usr/bin/env python3
"""Retrieval-only benchmark of RagFerret against https://github.com/razajahangir/llm-evals.

Ingests the llm-evals corpus, runs every question through POST /search, and scores
source_docs / gold_passage recall. Does not generate answers or grade must_include.

Example:
  uv run python scripts/benchmark_llm_evals.py \\
    --base-url http://127.0.0.1:8080 \\
    --api-key "$RAG_API_KEY" \\
    --run-name baseline \\
    --from-env .env
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag_service.benchmarks.scoring import RANK_FIELDS, rank_metrics, ranking_means

LLM_EVALS_REPO = "https://github.com/razajahangir/llm-evals.git"
DEFAULT_CACHE = Path(".cache/llm-evals")
CORPUS_SUBDIRS = ("corpus/core", "corpus/extended")
WS_RE = re.compile(r"\s+")

# RagFerret defaults for settings the HTTP API does not expose (plus embedding identity).
DEFAULT_DECLARED: dict[str, Any] = {
    "embedding_provider": "local",
    "embedding_model": "BAAI/bge-m3",
    "embedding_dim": 1024,
    "parser_backend": "basic",
    "token_counter": "approx",
    "chunk_strategy": "sentence_packer",
    "chunk_tokens": 300,
    "chunk_overlap_ratio": 0.3,
    "candidates_k": 50,
    "rrf_k": 60,
    "dedup_near_chunks": True,
    "dedup_overlap_ratio": 0.85,
    "local_model_repo": "Xenova/bge-m3",
    "local_model_file": "onnx/model_quantized.onnx",
    "reranker": "none",
    "rerank_model_repo": "Xenova/bge-reranker-base",
    "rerank_model_file": "onnx/model_quantized.onnx",
    "rerank_candidates": 10,
    "rerank_min_score": 0.0,
    "rerank_min_keep": 0,
}

ENV_KEY_MAP = {
    "PARSER_BACKEND": "parser_backend",
    "TOKEN_COUNTER": "token_counter",
    "CHUNK_STRATEGY": "chunk_strategy",
    "CHUNK_TOKENS": ("chunk_tokens", int),
    "CHUNK_OVERLAP_RATIO": ("chunk_overlap_ratio", float),
    "CANDIDATES_K": ("candidates_k", int),
    "RRF_K": ("rrf_k", int),
    "DEDUP_NEAR_CHUNKS": ("dedup_near_chunks", lambda v: v.strip().lower() in ("1", "true", "yes")),
    "DEDUP_OVERLAP_RATIO": ("dedup_overlap_ratio", float),
    "LOCAL_MODEL_REPO": "local_model_repo",
    "LOCAL_MODEL_FILE": "local_model_file",
    "EMBEDDING_PROVIDER": "embedding_provider",
    "EMBEDDING_MODEL": "embedding_model",
    "EMBEDDING_DIM": ("embedding_dim", int),
    "FTS_LANGUAGE": "fts_language",
    "HYBRID_ENABLED": ("hybrid_enabled_default", lambda v: v.strip().lower() in ("1", "true", "yes")),
    "RERANKER": "reranker",
    "RERANK_MODEL_REPO": "rerank_model_repo",
    "RERANK_MODEL_FILE": "rerank_model_file",
    "RERANK_CANDIDATES": ("rerank_candidates", int),
    "RERANK_MIN_SCORE": ("rerank_min_score", float),
    "RERANK_MIN_KEEP": ("rerank_min_keep", int),
}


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
    doc_hit: str  # yes/no/na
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


@dataclass
class RunConfig:
    run_name: str
    started_at: str
    finished_at: str | None = None
    ragferret_version: dict[str, Any] = field(default_factory=dict)
    health: dict[str, Any] = field(default_factory=dict)
    collection: dict[str, Any] = field(default_factory=dict)
    llm_evals: dict[str, Any] = field(default_factory=dict)
    observed: dict[str, Any] = field(default_factory=dict)
    declared: dict[str, Any] = field(default_factory=dict)
    search: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def normalize_ws(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def split_docs(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").split("|") if p.strip()]


def split_passages(raw: str) -> list[str]:
    return [normalize_ws(p) for p in (raw or "").split("@@") if normalize_ws(p)]


def parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, val = s.partition("=")
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key:
            out[key] = val
    return out


def declared_from_env(env: dict[str, str]) -> dict[str, Any]:
    declared = dict(DEFAULT_DECLARED)
    for env_key, mapping in ENV_KEY_MAP.items():
        if env_key not in env or env[env_key] == "":
            continue
        raw = env[env_key]
        if isinstance(mapping, tuple):
            field_name, cast = mapping
            try:
                declared[field_name] = cast(raw)
            except (TypeError, ValueError):
                print(f"warning: ignoring invalid {env_key}={raw!r}", file=sys.stderr)
        else:
            declared[mapping] = raw
    return declared


def git_rev(path: Path) -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return r.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def resolve_evals_dir(evals_dir: Path | None, cache_dir: Path) -> tuple[Path, dict[str, Any]]:
    meta: dict[str, Any] = {"repo": LLM_EVALS_REPO}
    if evals_dir is not None:
        root = evals_dir.resolve()
        if not root.is_dir():
            raise SystemExit(f"--evals-dir not found: {root}")
        meta["source"] = "local"
        meta["path"] = str(root)
        meta["commit"] = git_rev(root)
        return root, meta

    cache_dir = cache_dir.resolve()
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    if (cache_dir / ".git").is_dir():
        subprocess.run(["git", "-C", str(cache_dir), "fetch", "--depth", "1", "origin", "main"], check=False)
        subprocess.run(["git", "-C", str(cache_dir), "checkout", "-q", "FETCH_HEAD"], check=False)
        subprocess.run(["git", "-C", str(cache_dir), "reset", "--hard", "FETCH_HEAD"], check=False)
    else:
        if cache_dir.exists():
            # Incomplete previous clone
            for child in cache_dir.iterdir():
                if child.is_file():
                    child.unlink()
        subprocess.run(
            ["git", "clone", "--depth", "1", LLM_EVALS_REPO, str(cache_dir)],
            check=True,
        )
    meta["source"] = "cloned"
    meta["path"] = str(cache_dir)
    meta["commit"] = git_rev(cache_dir)
    return cache_dir, meta


def corpus_files(evals_root: Path) -> list[Path]:
    files: list[Path] = []
    for sub in CORPUS_SUBDIRS:
        d = evals_root / sub
        if not d.is_dir():
            raise SystemExit(f"missing corpus directory: {d}")
        files.extend(sorted(p for p in d.iterdir() if p.is_file() and not p.name.startswith(".")))
    if not files:
        raise SystemExit(f"no corpus files under {evals_root}")
    return files


def load_questions(evals_root: Path) -> list[Question]:
    qdir = evals_root / "questions"
    if not qdir.is_dir():
        raise SystemExit(f"missing questions directory: {qdir}")
    rows: list[Question] = []
    for path in sorted(qdir.rglob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                qtext = (raw.get("question") or "").strip()
                if not qtext:
                    continue
                rows.append(
                    Question(
                        id=raw["id"].strip(),
                        sheet=path.stem,
                        category=(raw.get("category") or path.stem).strip(),
                        difficulty=(raw.get("difficulty") or "").strip(),
                        conversation_id=(raw.get("conversation_id") or "").strip(),
                        turn=(raw.get("turn") or "").strip(),
                        question=qtext,
                        expected_behavior=(raw.get("expected_behavior") or "").strip(),
                        answerable=(raw.get("answerable") or "").strip(),
                        source_docs=split_docs(raw.get("source_docs") or ""),
                        gold_passages=split_passages(raw.get("gold_passage") or ""),
                    )
                )
    return rows


def auth_headers(api_key: str | None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def wait_ready(client: httpx.Client, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        try:
            r = client.get("/health/ready")
            last = r.json()
            if r.status_code == 200 and last.get("status") == "ok":
                return last
        except (httpx.HTTPError, json.JSONDecodeError) as e:
            last = {"error": str(e)}
        time.sleep(1.0)
    raise SystemExit(f"service not ready within {timeout_s:.0f}s: {last}")


def ensure_collection(
    client: httpx.Client,
    name: str,
    fts_language: str | None,
    reuse: bool,
) -> dict[str, Any]:
    listed = client.get("/collections")
    listed.raise_for_status()
    existing = {c["name"]: c for c in listed.json()}
    if name in existing:
        if reuse:
            return existing[name]
        del_r = client.delete(f"/collections/{name}")
        if del_r.status_code not in (204, 404):
            del_r.raise_for_status()
    body: dict[str, Any] = {"name": name}
    if fts_language:
        body["fts_language"] = fts_language
    created = client.post("/collections", json=body)
    if created.status_code == 409 and reuse:
        got = client.get(f"/collections/{name}")
        got.raise_for_status()
        return got.json()
    created.raise_for_status()
    return created.json()


def ingest_corpus(client: httpx.Client, collection: str, files: list[Path], batch_size: int = 4) -> list[dict]:
    results: list[dict] = []
    for i in range(0, len(files), batch_size):
        batch = files[i : i + batch_size]
        multipart = []
        handles = []
        try:
            for path in batch:
                fh = path.open("rb")
                handles.append(fh)
                multipart.append(("files", (path.name, fh)))
            r = client.post(f"/collections/{collection}/documents", files=multipart, timeout=600.0)
            r.raise_for_status()
            results.extend(r.json().get("results", []))
        finally:
            for fh in handles:
                fh.close()
    return results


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


def run_search(
    client: httpx.Client,
    collection: str,
    query: str,
    top_k: int,
    hybrid: bool | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"query": query, "collection": collection, "top_k": top_k}
    if hybrid is not None:
        body["hybrid"] = hybrid
    r = client.post("/search", json=body, timeout=120.0)
    r.raise_for_status()
    return r.json()


def grade_question(
    q: Question,
    search: dict[str, Any] | None,
    error: str,
    latency_ms: float | None,
) -> GradedRow:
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
        id=q.id,
        sheet=q.sheet,
        category=q.category,
        difficulty=q.difficulty,
        conversation_id=q.conversation_id,
        turn=q.turn,
        question=q.question,
        answerable=q.answerable,
        expected_behavior=q.expected_behavior,
        source_docs="|".join(q.source_docs),
        gold_passage="@@".join(q.gold_passages),
        graded=has_gold and not error,
        doc_hit=doc_hit,
        passage_hit=passage_hit,
        retrieval_ok=retrieval_ok,
        retrieved_docs="|".join(filenames),
        hit_count=len(hits),
        mode=(search or {}).get("mode") or "",
        scores=scores,
        ranks=ranks,
        timings_ms=timings,
        latency_ms=latency_ms,
        error=error,
        recall_at_k=metrics["recall_at_k"],
        precision_at_k=metrics["precision_at_k"],
        mrr=metrics["mrr"],
        passage_recall_at_k=metrics["passage_recall_at_k"],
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
        out.append(
            {
                "sheet": sheet,
                "questions": len(group),
                "graded": len(graded),
                "doc_hit_rate": _field_rate(graded, "doc_hit"),
                "passage_hit_rate": _field_rate(graded, "passage_hit"),
                "retrieval_ok_rate": _field_rate(graded, "retrieval_ok"),
                **ranking_means(graded),
                "latency_ms_median": statistics.median(latencies) if latencies else None,
                "latency_ms_p95": percentile(latencies, 95),
            }
        )
    return out


def fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "—"
    return f"{100.0 * rate:.1f}%"


def fmt_ms(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.1f}"


def fmt_rank(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.3f}"


def _rank_row(label: str, row: dict[str, Any]) -> str:
    cells = " | ".join(fmt_rank(row.get(name)) for name in RANK_FIELDS)
    return f"| {label} | {cells} |"


def write_results_csv(path: Path, rows: list[GradedRow]) -> None:
    fields = [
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


def write_scorecard(path: Path, cfg: RunConfig, rows: list[GradedRow], stats: list[dict[str, Any]]) -> None:
    graded = [r for r in rows if r.graded]
    overall = {
        "questions": len(rows),
        "graded": len(graded),
        "doc_hit_rate": (
            sum(1 for r in graded if r.doc_hit == "yes") / sum(1 for r in graded if r.doc_hit != "na")
            if any(r.doc_hit != "na" for r in graded) else None
        ),
        "passage_hit_rate": (
            sum(1 for r in graded if r.passage_hit == "yes") / sum(1 for r in graded if r.passage_hit != "na")
            if any(r.passage_hit != "na" for r in graded) else None
        ),
        "retrieval_ok_rate": (
            sum(1 for r in graded if r.retrieval_ok == "yes") / sum(1 for r in graded if r.retrieval_ok != "na")
            if any(r.retrieval_ok != "na" for r in graded) else None
        ),
    }
    latencies = sorted(r.latency_ms for r in rows if r.latency_ms is not None)

    emb = cfg.observed.get("embedding") or {}
    chunk = cfg.declared
    search = cfg.search
    rr = cfg.observed.get("reranker") or {}
    embedding_model = (
        emb.get("model")
        or cfg.collection.get("embedding_model")
        or chunk.get("embedding_model")
        or "unknown"
    )
    embedding_dim = emb.get("dim") or cfg.collection.get("embedding_dim") or chunk.get("embedding_dim")
    embedding_provider = emb.get("provider") or chunk.get("embedding_provider")

    coll_line = (
        f"- Collection: `{cfg.collection.get('name')}` "
        f"({cfg.collection.get('document_count')} docs, {cfg.collection.get('chunk_count')} chunks)"
    )
    emb_line = (
        f"- **Embedding model:** `{embedding_model}` "
        f"(provider=`{embedding_provider}`, dim=`{embedding_dim}`, "
        f"local_file=`{chunk.get('local_model_file')}`, "
        f"token_counter=`{chunk.get('token_counter')}`)"
    )
    chunk_line = (
        f"- **Chunking:** strategy=`{chunk.get('chunk_strategy')}`, "
        f"parser=`{chunk.get('parser_backend')}`, "
        f"chunk_tokens=`{chunk.get('chunk_tokens')}`, "
        f"chunk_overlap_ratio=`{chunk.get('chunk_overlap_ratio')}`, "
        f"fts_language=`{cfg.collection.get('fts_language')}`"
    )
    search_line = (
        f"- **Search:** hybrid=`{search.get('hybrid')}`, top_k=`{search.get('top_k')}`, "
        f"candidates_k=`{chunk.get('candidates_k')}`, rrf_k=`{chunk.get('rrf_k')}`, "
        f"dedup_near_chunks=`{chunk.get('dedup_near_chunks')}`, "
        f"dedup_overlap_ratio=`{chunk.get('dedup_overlap_ratio')}`"
    )
    rr_line = (
        f"- **Reranker:** `{rr.get('status')}`, model=`{rr.get('model')}`, "
        f"candidates=`{chunk.get('rerank_candidates')}`, "
        f"min_score=`{chunk.get('rerank_min_score')}`, min_keep=`{chunk.get('rerank_min_keep')}`"
    )
    overall_row = (
        f"| {overall['questions']} | {overall['graded']} | {fmt_pct(overall['doc_hit_rate'])} | "
        f"{fmt_pct(overall['passage_hit_rate'])} | {fmt_pct(overall['retrieval_ok_rate'])} | "
        f"{fmt_ms(statistics.median(latencies) if latencies else None)} | "
        f"{fmt_ms(percentile(latencies, 95))} |"
    )
    lines = [
        f"# RagFerret llm-evals retrieval scorecard: `{cfg.run_name}`",
        "",
        f"- Embedding model: `{embedding_model}`",
        f"- Started: {cfg.started_at}",
        f"- Finished: {cfg.finished_at}",
        f"- RagFerret: {cfg.ragferret_version}",
        f"- llm-evals commit: `{cfg.llm_evals.get('commit')}` ({cfg.llm_evals.get('source')})",
        coll_line,
        "",
        "## Config",
        "",
        emb_line,
        chunk_line,
        search_line,
        rr_line,
        "",
        (
            "Declared fields (chunk size, RRF, etc.) come from `--from-env` / CLI and must match the "
            "running server. Observed fields come from `/health/ready`, `/version`, and the collection."
        ),
        "",
        "## Notes",
        "",
    ]
    for note in cfg.notes:
        lines.append(f"- {note}")
    ungraded = overall["questions"] - overall["graded"]
    lines += [
        "",
        "## Overall",
        "",
        (
            f"All **{overall['questions']}** llm-evals questions were searched. "
            f"**{overall['graded']}** have `source_docs` / `gold_passage` and are graded for retrieval. "
            f"**{ungraded}** have no retrieval gold (abstain / injection / out-of-scope rows) — "
            "latency only, not in the pass-rate denominator."
        ),
        "",
        "| Questions run | Graded | Doc hit | Passage hit | Retrieval ok | Latency median | Latency p95 |",
        "|---|---|---|---|---|---|---|",
        overall_row,
        "",
        "## Per sheet",
        "",
        "| Sheet | Questions | Graded | Doc hit | Passage hit | Retrieval ok | Latency median (ms) | Latency p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        sheet_row = (
            f"| {s['sheet']} | {s['questions']} | {s['graded']} | {fmt_pct(s['doc_hit_rate'])} | "
            f"{fmt_pct(s['passage_hit_rate'])} | {fmt_pct(s['retrieval_ok_rate'])} | "
            f"{fmt_ms(s['latency_ms_median'])} | {fmt_ms(s['latency_ms_p95'])} |"
        )
        lines.append(sheet_row)
    lines += [
        "",
        "## Ranking",
        "",
        (
            "Macro-average over graded questions that have that gold label. "
            "`k` is the hit list returned for the question. "
            "A document hit counts when its filename basename is in `source_docs`. "
            "A passage hit counts when the hit text contains a whitespace-normalized gold segment. "
            "A miss is 0."
        ),
        "",
        "| Sheet | recall@k | precision@k | MRR | passage recall@k | passage precision@k | passage MRR |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _rank_row("overall", ranking_means(graded)),
    ]
    for s in stats:
        lines.append(_rank_row(s["sheet"], s))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8080", help="RagFerret base URL")
    p.add_argument("--api-key", default=None, help="Bearer API key (or set RAG_API_KEY)")
    p.add_argument("--evals-dir", type=Path, default=None, help="Local llm-evals checkout (else clone to --cache-dir)")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Clone destination when --evals-dir is omitted")
    p.add_argument("--collection", default="llm-evals", help="Collection name")
    p.add_argument("--fts-language", default=None, help="FTS language for a new collection (default: server FTS_LANGUAGE)")
    p.add_argument("--reuse-collection", action="store_true", help="Skip delete+recreate; skip ingest if docs already present")
    p.add_argument("--force-reingest", action="store_true", help="With --reuse-collection, still re-upload corpus files")
    p.add_argument("--top-k", type=int, default=5, help="Search top_k")
    p.add_argument("--hybrid", dest="hybrid", action="store_true", default=None, help="Force hybrid=true")
    p.add_argument("--no-hybrid", dest="hybrid", action="store_false", help="Force hybrid=false (vector only)")
    p.add_argument("--run-name", default="baseline", help="Output file prefix")
    p.add_argument("--out", type=Path, default=Path("benchmarks/results"), help="Output directory")
    p.add_argument("--from-env", type=Path, default=None, help="Server .env used to start RagFerret (for declared config)")
    p.add_argument("--ready-timeout", type=float, default=300.0, help="Seconds to wait for /health/ready")
    p.add_argument("--limit", type=int, default=None, help="Only first N questions (smoke tests)")
    p.add_argument("--sheets", default=None, help="Comma-separated sheet stems to include (e.g. A01_direct_lookup)")
    # Declared server knobs (override --from-env / defaults)
    p.add_argument("--chunk-strategy",
                   choices=["sentence_packer", "paragraph_packer", "recursive", "hierarchical"],
                   default=None)
    p.add_argument("--chunk-tokens", type=int, default=None)
    p.add_argument("--chunk-overlap-ratio", type=float, default=None)
    p.add_argument("--token-counter", choices=["approx", "model"], default=None)
    p.add_argument("--candidates-k", type=int, default=None)
    p.add_argument("--rrf-k", type=int, default=None)
    p.add_argument("--embedding-model", default=None, help="Declared embedding model id (e.g. BAAI/bge-m3)")
    p.add_argument("--embedding-provider", choices=["local", "api"], default=None)
    p.add_argument("--embedding-dim", type=int, default=None)
    p.add_argument("--local-model-file", default=None)
    p.add_argument("--reranker", choices=["none", "local"], default=None)
    p.add_argument("--rerank-model-repo", default=None)
    p.add_argument("--rerank-model-file", default=None)
    p.add_argument("--rerank-candidates", type=int, default=None)
    p.add_argument("--rerank-min-score", type=float, default=None)
    p.add_argument("--rerank-min-keep", type=int, default=None)
    return p


def apply_cli_overrides(declared: dict[str, Any], args: argparse.Namespace) -> None:
    mapping = {
        "embedding_model": args.embedding_model,
        "embedding_provider": args.embedding_provider,
        "embedding_dim": args.embedding_dim,
        "chunk_strategy": args.chunk_strategy,
        "chunk_tokens": args.chunk_tokens,
        "chunk_overlap_ratio": args.chunk_overlap_ratio,
        "token_counter": args.token_counter,
        "candidates_k": args.candidates_k,
        "rrf_k": args.rrf_k,
        "local_model_file": args.local_model_file,
        "reranker": args.reranker,
        "rerank_model_repo": args.rerank_model_repo,
        "rerank_model_file": args.rerank_model_file,
        "rerank_candidates": args.rerank_candidates,
        "rerank_min_score": args.rerank_min_score,
        "rerank_min_keep": args.rerank_min_keep,
    }
    for key, val in mapping.items():
        if val is not None:
            declared[key] = val


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    api_key = args.api_key or __import__("os").environ.get("RAG_API_KEY")
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    declared = dict(DEFAULT_DECLARED)
    if args.from_env:
        if not args.from_env.is_file():
            raise SystemExit(f"--from-env not found: {args.from_env}")
        declared.update(declared_from_env(parse_env_file(args.from_env)))
    apply_cli_overrides(declared, args)

    started = datetime.now(UTC).isoformat()
    evals_root, evals_meta = resolve_evals_dir(args.evals_dir, args.cache_dir)
    questions = load_questions(evals_root)
    if args.sheets:
        allow = {s.strip() for s in args.sheets.split(",") if s.strip()}
        questions = [q for q in questions if q.sheet in allow]
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise SystemExit("no questions to run")

    files = corpus_files(evals_root)
    cfg = RunConfig(
        run_name=args.run_name,
        started_at=started,
        llm_evals=evals_meta,
        declared=declared,
        search={"top_k": args.top_k, "hybrid": args.hybrid},
        notes=[
            "Retrieval-only: scores source_docs and gold_passage against POST /search hits.",
            "D01 multi-turn rows are queried as standalone questions (no conversation state).",
            "Rows without source_docs/gold_passage are recorded for latency but excluded from pass rates.",
        ],
    )

    with httpx.Client(
        base_url=args.base_url.rstrip("/"),
        headers=auth_headers(api_key),
        timeout=60.0,
    ) as client:
        version = client.get("/version")
        version.raise_for_status()
        cfg.ragferret_version = version.json()

        health = wait_ready(client, args.ready_timeout)
        cfg.health = health
        cfg.observed = {
            "embedding": {
                "provider": health.get("provider"),
                "model": health.get("model"),
                "ready": health.get("embedder"),
            },
            "reranker": {
                "status": health.get("reranker"),
                "model": health.get("reranker_model"),
            },
            "database": health.get("database"),
        }

        coll = ensure_collection(client, args.collection, args.fts_language, reuse=args.reuse_collection)
        need_ingest = True
        if args.reuse_collection and not args.force_reingest and (coll.get("document_count") or 0) > 0:
            need_ingest = False
            print(f"reusing collection {args.collection!r} with {coll['document_count']} documents")
        if need_ingest:
            print(f"ingesting {len(files)} corpus files into {args.collection!r} …")
            upload_results = ingest_corpus(client, args.collection, files)
            errors = [r for r in upload_results if r.get("status") == "error"]
            if errors:
                for e in errors:
                    print(f"  upload error: {e.get('filename')}: {e.get('error')}", file=sys.stderr)
                raise SystemExit(f"{len(errors)} upload(s) failed")
            created = sum(1 for r in upload_results if r.get("status") in ("created", "replaced"))
            dupes = sum(1 for r in upload_results if r.get("status") == "duplicate")
            print(f"ingest done: {created} created/replaced, {dupes} duplicates")
            coll_r = client.get(f"/collections/{args.collection}")
            coll_r.raise_for_status()
            coll = coll_r.json()

        cfg.collection = coll
        # Collection stores the canonical embedding identity used for this index.
        cfg.observed["embedding"]["model"] = coll.get("embedding_model") or cfg.observed["embedding"].get("model")
        cfg.observed["embedding"]["dim"] = coll.get("embedding_dim") or cfg.observed["embedding"].get("dim")
        if declared.get("embedding_model") and declared["embedding_model"] != cfg.observed["embedding"]["model"]:
            print(
                f"warning: declared embedding_model={declared['embedding_model']!r} "
                f"differs from collection {cfg.observed['embedding']['model']!r}",
                file=sys.stderr,
            )
        # Prefer declared reranker from env when health says off/ok
        if declared.get("reranker") and cfg.observed["reranker"].get("status") == "off":
            cfg.observed["reranker"]["declared"] = declared["reranker"]

        emb_name = cfg.observed["embedding"].get("model") or declared.get("embedding_model")
        print(
            f"searching {len(questions)} questions "
            f"(embedding_model={emb_name}, top_k={args.top_k}, hybrid={args.hybrid}) …"
        )
        graded_rows: list[GradedRow] = []
        for i, q in enumerate(questions, 1):
            error = ""
            search: dict[str, Any] | None = None
            t0 = time.perf_counter()
            try:
                search = run_search(client, args.collection, q.question, args.top_k, args.hybrid)
            except httpx.HTTPError as e:
                error = str(e)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            if search and search.get("timings_ms") and search["timings_ms"].get("total") is not None:
                latency_ms = float(search["timings_ms"]["total"])
            row = grade_question(q, search, error, latency_ms)
            graded_rows.append(row)
            if i % 25 == 0 or i == len(questions):
                ok = sum(1 for r in graded_rows if r.retrieval_ok == "yes")
                graded_n = sum(1 for r in graded_rows if r.graded)
                print(f"  {i}/{len(questions)}  graded={graded_n} retrieval_ok={ok}")

    cfg.finished_at = datetime.now(UTC).isoformat()
    modes = sorted({r.mode for r in graded_rows if r.mode})
    cfg.search["response_modes"] = modes
    if args.hybrid is None:
        cfg.search["hybrid"] = None
        cfg.search["hybrid_inferred_from_mode"] = any("hybrid" in m for m in modes)

    stats = sheet_stats(graded_rows)
    prefix = out_dir / args.run_name
    results_path = Path(f"{prefix}_results.csv")
    config_path = Path(f"{prefix}_config.json")
    scorecard_path = Path(f"{prefix}_scorecard.md")

    write_results_csv(results_path, graded_rows)
    config_path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_scorecard(scorecard_path, cfg, graded_rows, stats)

    graded_n = sum(1 for r in graded_rows if r.graded)
    ok_n = sum(1 for r in graded_rows if r.retrieval_ok == "yes")
    print()
    print(f"wrote {results_path}")
    print(f"wrote {config_path}")
    print(f"wrote {scorecard_path}")
    emb_name = (
        (cfg.observed.get("embedding") or {}).get("model")
        or cfg.declared.get("embedding_model")
    )
    print(f"embedding_model: {emb_name}")
    if graded_n:
        print(f"retrieval_ok: {ok_n}/{graded_n} ({100.0 * ok_n / graded_n:.1f}%)")
    else:
        print("no graded rows (no source_docs/gold_passage)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
