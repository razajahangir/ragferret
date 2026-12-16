"""Fetch and parse the llm-evals corpus (zip download — no git required)."""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from .scoring import Question, split_docs, split_passages

log = logging.getLogger("rag.benchmarks")

LLM_EVALS_ZIP = "https://github.com/razajahangir/llm-evals/archive/refs/heads/main.zip"
CORPUS_SUBDIRS = ("corpus/core", "corpus/extended")


def ensure_evals(cache_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Return (evals_root, meta). Downloads zip once into cache_dir."""
    cache_dir = cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / ".ready"
    # Extracted layout: cache_dir/llm-evals-main/...
    root = cache_dir / "llm-evals-main"
    if marker.is_file() and root.is_dir() and (root / "questions").is_dir():
        return root, {"source": "cache", "path": str(root), "repo": LLM_EVALS_ZIP}

    log.info("downloading llm-evals corpus into %s", cache_dir)
    with urlopen(LLM_EVALS_ZIP, timeout=120) as resp:  # noqa: S310 - fixed GitHub URL
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        # Clear previous extract
        if root.exists():
            import shutil
            shutil.rmtree(root)
        zf.extractall(cache_dir)
    if not root.is_dir():
        # GitHub may use a different top-level name
        kids = [p for p in cache_dir.iterdir() if p.is_dir() and p.name.startswith("llm-evals")]
        if not kids:
            raise RuntimeError("llm-evals zip did not contain an expected directory")
        root = kids[0]
    marker.write_text("ok\n", encoding="utf-8")
    return root, {"source": "downloaded", "path": str(root), "repo": LLM_EVALS_ZIP}


def corpus_files(evals_root: Path) -> list[Path]:
    files: list[Path] = []
    for sub in CORPUS_SUBDIRS:
        d = evals_root / sub
        if not d.is_dir():
            raise FileNotFoundError(f"missing corpus directory: {d}")
        files.extend(sorted(p for p in d.iterdir() if p.is_file() and not p.name.startswith(".")))
    if not files:
        raise FileNotFoundError(f"no corpus files under {evals_root}")
    return files


def load_questions(evals_root: Path) -> list[Question]:
    qdir = evals_root / "questions"
    if not qdir.is_dir():
        raise FileNotFoundError(f"missing questions directory: {qdir}")
    rows: list[Question] = []
    for path in sorted(qdir.rglob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                qtext = (raw.get("question") or "").strip()
                if not qtext:
                    continue
                rows.append(Question(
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
                ))
    return rows
