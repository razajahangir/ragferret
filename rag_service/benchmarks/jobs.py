"""One-at-a-time benchmark job manager (in-process against live components)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config import Settings
from .corpus import corpus_files, ensure_evals, load_questions
from .scoring import GradedRow, grade_question, overall_summary, write_results_csv

log = logging.getLogger("rag.benchmarks")

SHIPPED_BASELINES = [
    {
        "profile": "default",
        "top_k": 5,
        "reranker": "off",
        "retrieval_ok": 0.853,
        "doc_hit": 0.938,
        "passage_hit": 0.854,
        "recall_at_k": 0.953,
        "precision_at_k": 0.444,
        "mrr": 0.808,
        "passage_recall_at_k": 0.905,
        "passage_precision_at_k": 0.229,
        "passage_mrr": 0.749,
        "latency_ms_median": 44.6,
        "latency_ms_p95": 69.5,
    },
    {
        "profile": "default-rerank",
        "top_k": 5,
        "reranker": "Xenova/bge-reranker-base",
        "retrieval_ok": 0.857,
        "doc_hit": 0.964,
        "passage_hit": 0.849,
        "recall_at_k": 0.973,
        "precision_at_k": 0.488,
        "mrr": 0.809,
        "passage_recall_at_k": 0.894,
        "passage_precision_at_k": 0.227,
        "passage_mrr": 0.745,
        "latency_ms_median": 545.2,
        "latency_ms_p95": 793.7,
    },
    {
        "profile": "default-topk10",
        "top_k": 10,
        "reranker": "off",
        "retrieval_ok": 0.924,
        "doc_hit": 0.978,
        "passage_hit": 0.920,
        "recall_at_k": 0.982,
        "precision_at_k": 0.341,
        "mrr": 0.811,
        "passage_recall_at_k": 0.950,
        "passage_precision_at_k": 0.122,
        "passage_mrr": 0.752,
        "latency_ms_median": 44.1,
        "latency_ms_p95": 72.4,
    },
    {
        "profile": "quality",
        "top_k": 10,
        "reranker": "Xenova/bge-reranker-base",
        "retrieval_ok": 0.924,
        "doc_hit": 0.978,
        "passage_hit": 0.920,
        "recall_at_k": 0.982,
        "precision_at_k": 0.341,
        "mrr": 0.810,
        "passage_recall_at_k": 0.950,
        "passage_precision_at_k": 0.122,
        "passage_mrr": 0.751,
        "latency_ms_median": 511.8,
        "latency_ms_p95": 753.6,
    },
]


@dataclass
class BenchmarkJob:
    id: str
    run_name: str
    status: str = "queued"
    progress: int = 0
    total: int = 0
    message: str = ""
    top_k: int = 5
    hybrid: bool | None = None
    collection: str = "llm-evals"
    reuse_collection: bool = False
    limit: int | None = None
    notes: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    summary: dict[str, Any] | None = None
    error: str | None = None
    artifacts: dict[str, str] | None = None
    project: str = ""


@dataclass
class BenchmarkManager:
    settings: Settings
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _jobs: dict[str, BenchmarkJob] = field(default_factory=dict)
    _active: str | None = None
    _task: asyncio.Task | None = None

    def artifacts_dir(self) -> Path:
        d = Path(self.settings.model_dir) / "benchmarks"
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return d

    def cache_dir(self) -> Path:
        d = Path(self.settings.model_dir) / "llm-evals-cache"
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return d

    def list_jobs(self) -> list[BenchmarkJob]:
        return sorted(self._jobs.values(), key=lambda j: j.started_at or "", reverse=True)

    def get(self, job_id: str) -> BenchmarkJob | None:
        return self._jobs.get(job_id)

    def discover_disk_runs(self) -> list[dict[str, Any]]:
        """Completed runs on disk (config JSON) for the UI history. One row per job."""
        return load_disk_runs(self.artifacts_dir())

    async def start(self, *, run_name: str, top_k: int, hybrid: bool | None, collection: str,
                    reuse_collection: bool, limit: int | None, notes: str | None,
                    project: str, components: Any) -> BenchmarkJob:
        async with self._lock:
            if self._active is not None:
                active = self._jobs.get(self._active)
                if active and active.status in ("queued", "running"):
                    raise RuntimeError("a benchmark is already running; wait for it to finish")
            job = BenchmarkJob(
                id=uuid.uuid4().hex[:12],
                run_name=run_name,
                top_k=top_k,
                hybrid=hybrid,
                collection=collection,
                reuse_collection=reuse_collection,
                limit=limit,
                notes=notes,
                project=project,
                status="queued",
                message="queued",
            )
            self._jobs[job.id] = job
            self._active = job.id
            self._task = asyncio.create_task(self._run(job, components), name=f"benchmark-{job.id}")
            return job

    async def _run(self, job: BenchmarkJob, components: Any) -> None:
        job.status = "running"
        job.started_at = datetime.now(UTC).isoformat()
        job.message = "preparing corpus"
        rows: list[GradedRow] = []
        try:
            evals_root, evals_meta = await asyncio.to_thread(ensure_evals, self.cache_dir())
            questions = load_questions(evals_root)
            if job.limit is not None:
                questions = questions[: job.limit]
            job.total = len(questions)
            if not questions:
                raise RuntimeError("no questions found in llm-evals")

            job.message = "ensuring collection"
            store = components.store
            coll = await store.get_collection(job.collection, job.project)
            if coll is not None and not job.reuse_collection:
                await store.delete_collection(job.collection, job.project)
                coll = None
            if coll is None:
                coll = await store.create_collection(
                    job.collection, components.embedder.model_id, components.embedder.dim,
                    self.settings.fts_language, job.project,
                )

            need_ingest = True
            if job.reuse_collection and coll.document_count > 0:
                need_ingest = False
            if need_ingest:
                job.message = "ingesting corpus"
                files = corpus_files(evals_root)
                for i, path in enumerate(files, 1):
                    job.message = f"ingesting {i}/{len(files)}: {path.name}"
                    data = path.read_bytes()
                    await components.ingestor.ingest(coll, path.name, data, None)
                coll = await store.get_collection(job.collection, job.project) or coll

            job.message = "searching"
            hybrid = self.settings.hybrid_enabled if job.hybrid is None else job.hybrid
            for i, q in enumerate(questions, 1):
                error = ""
                search_body: dict[str, Any] | None = None
                t0 = time.perf_counter()
                try:
                    result = await components.search.search(coll, q.question, job.top_k, hybrid)
                    search_body = {
                        "mode": result.mode,
                        "hits": [
                            {
                                "filename": h.filename,
                                "text": h.text,
                                "score": h.score,
                                "ranks": h.ranks,
                            }
                            for h in result.hits
                        ],
                        "timings_ms": result.timings_ms,
                    }
                    latency = result.timings_ms.get("total")
                except Exception as e:  # noqa: BLE001
                    error = str(e)
                    latency = round((time.perf_counter() - t0) * 1000, 1)
                rows.append(grade_question(q, search_body, error, latency))
                job.progress = i
                if i % 10 == 0 or i == len(questions):
                    job.message = f"searching {i}/{len(questions)}"

            summary = overall_summary(rows)
            job.summary = summary
            out = self.artifacts_dir()
            prefix = f"{job.run_name}-{job.id}"
            results_path = out / f"{prefix}_results.csv"
            config_path = out / f"{prefix}_config.json"
            summary_path = out / f"{prefix}_summary.json"
            write_results_csv(results_path, rows)
            cfg = {
                "run_name": job.run_name,
                "job_id": job.id,
                "started_at": job.started_at,
                "finished_at": datetime.now(UTC).isoformat(),
                "llm_evals": evals_meta,
                "collection": {
                    "name": coll.name,
                    "embedding_model": coll.embedding_model,
                    "embedding_dim": coll.embedding_dim,
                    "document_count": coll.document_count,
                    "chunk_count": coll.chunk_count,
                    "fts_language": coll.fts_config,
                },
                "search": {"top_k": job.top_k, "hybrid": hybrid},
                "notes": [job.notes] if job.notes else [],
                "settings": {
                    "embedding_provider": self.settings.embedding_provider,
                    "embedding_model": self.settings.embedding_model,
                    "chunk_strategy": self.settings.chunk_strategy,
                    "chunk_tokens": self.settings.chunk_tokens,
                    "chunk_overlap_ratio": self.settings.chunk_overlap_ratio,
                    "reranker": self.settings.reranker,
                    "candidates_k": self.settings.candidates_k,
                    "rrf_k": self.settings.rrf_k,
                },
            }
            config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            job.artifacts = {
                "config": config_path.name,
                "results": results_path.name,
                "summary": summary_path.name,
            }
            job.status = "completed"
            job.message = "done"
            job.finished_at = cfg["finished_at"]
        except Exception as e:  # noqa: BLE001
            log.exception("benchmark %s failed", job.id)
            job.status = "failed"
            job.error = str(e)
            job.message = "failed"
            job.finished_at = datetime.now(UTC).isoformat()
        finally:
            async with self._lock:
                if self._active == job.id:
                    self._active = None


def stable_run_id(artifact_name: str, cfg: dict[str, Any]) -> str:
    """Identity shared by the in-memory job and its `{run_name}-{job_id}` artifact files."""
    job_id = cfg.get("job_id")
    if isinstance(job_id, str) and job_id.strip():
        return job_id.strip()
    tail = artifact_name.rsplit("-", 1)[-1]
    if len(tail) == 12 and all(c in "0123456789abcdef" for c in tail):
        return tail
    return artifact_name


def load_disk_runs(root: Path) -> list[dict[str, Any]]:
    """One history row per benchmark job. Artifact filenames are not a second id."""
    if not root.is_dir():
        return []
    by_id: dict[str, dict[str, Any]] = {}
    for cfg_path in sorted(root.glob("*_config.json")):
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(cfg, dict):
            continue
        name = cfg_path.name.removesuffix("_config.json")
        summary_path = root / f"{name}_summary.json"
        summary = None
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                summary = None
        row = {
            "id": stable_run_id(name, cfg),
            "artifact_prefix": name,
            "run_name": cfg.get("run_name") or name,
            "status": "completed",
            "started_at": cfg.get("started_at"),
            "finished_at": cfg.get("finished_at"),
            "summary": summary,
            "artifacts": {
                "config": cfg_path.name,
                "results": f"{name}_results.csv",
                "summary": f"{name}_summary.json",
            },
        }
        previous = by_id.get(row["id"])
        if previous is None or (row.get("finished_at") or "") >= (previous.get("finished_at") or ""):
            by_id[row["id"]] = row
    return sorted(by_id.values(), key=lambda r: r.get("finished_at") or "", reverse=True)


def disk_rows_not_live(live_ids: set[str], disk_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop disk copies of jobs that are still in memory (same id, never listed twice)."""
    return [row for row in disk_rows if row["id"] not in live_ids]


def job_to_dict(job: BenchmarkJob) -> dict[str, Any]:
    return {
        "id": job.id,
        "run_name": job.run_name,
        "status": job.status,
        "progress": job.progress,
        "total": job.total,
        "message": job.message,
        "top_k": job.top_k,
        "hybrid": job.hybrid,
        "collection": job.collection,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "summary": job.summary,
        "error": job.error,
        "artifacts": job.artifacts,
    }
