"""Benchmark history must list each job once, even when artifact files use another name."""

import json
from pathlib import Path

from rag_service.benchmarks.jobs import disk_rows_not_live, load_disk_runs


def _write(root: Path, name: str, cfg: dict, summary: dict | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if summary is not None:
        (root / f"{name}_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_disk_history_uses_job_id_not_the_filename(tmp_path: Path):
    root = tmp_path / "benchmarks"
    _write(root, "settings-check-54f93ad1e996", {
        "run_name": "settings-check",
        "job_id": "54f93ad1e996",
        "finished_at": "2026-12-18T09:18:11+00:00",
    }, {"retrieval_ok_rate": 0.853})

    rows = load_disk_runs(root)
    assert [r["id"] for r in rows] == ["54f93ad1e996"]
    assert rows[0]["artifact_prefix"] == "settings-check-54f93ad1e996"
    assert rows[0]["run_name"] == "settings-check"


def test_live_job_hides_its_disk_copy(tmp_path: Path):
    root = tmp_path / "benchmarks"
    _write(root, "settings-check-54f93ad1e996", {
        "run_name": "settings-check",
        "job_id": "54f93ad1e996",
        "finished_at": "2026-12-18T09:18:11+00:00",
    })
    _write(root, "older-run-aaaaaaaaaaaa", {
        "run_name": "older-run",
        "job_id": "aaaaaaaaaaaa",
        "finished_at": "2026-12-16T00:00:00+00:00",
    })

    shown = disk_rows_not_live({"54f93ad1e996"}, load_disk_runs(root))
    assert [r["id"] for r in shown] == ["aaaaaaaaaaaa"]


def test_two_files_for_one_job_collapse(tmp_path: Path):
    root = tmp_path / "benchmarks"
    _write(root, "settings-check-54f93ad1e996", {
        "run_name": "settings-check",
        "job_id": "54f93ad1e996",
        "finished_at": "2026-12-18T09:18:11+00:00",
    })
    _write(root, "copy-54f93ad1e996", {
        "run_name": "settings-check",
        "job_id": "54f93ad1e996",
        "finished_at": "2026-12-18T09:18:00+00:00",
    })
    rows = load_disk_runs(root)
    assert len(rows) == 1
    assert rows[0]["artifact_prefix"] == "settings-check-54f93ad1e996"
