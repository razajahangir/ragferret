"""Local model files: find them in MODEL_DIR, or download them once from the Hugging Face Hub.

Used for the local embedding model and the local reranker (`ModelSpec` says which). huggingface_hub is imported only when a download is actually
needed, so a container that already has the files never touches the network.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings

log = logging.getLogger("rag.download")


# Commits the shipped defaults were tested with. A blank *_MODEL_REVISION uses these, so a
# change pushed to the repo's main branch is never downloaded without someone choosing it.
PINNED_REVISIONS: dict[str, str] = {
    "Xenova/bge-m3": "4de13258303883538bd53b696b452bf8099f0858",
    "Xenova/bge-reranker-base": "280bcc27a84e0b898c251e06fddb25171bd9b101",
}


def resolve_revision(repo: str, revision: str | None) -> str:
    """The explicit revision, else the pinned commit for a known repo, else ``main``."""
    revision = (revision or "").strip()
    if revision:
        return revision
    return PINNED_REVISIONS.get(repo, "main")


class ModelNotAvailable(RuntimeError):
    """The local model files are missing and may not be downloaded."""


@dataclass(frozen=True)
class LocalModelFiles:
    model: Path
    tokenizer: Path


@dataclass(frozen=True)
class ModelSpec:
    """Which files to use: a Hugging Face repo, a revision, the ONNX file and the tokenizer file."""

    kind: str  # "embedding model" | "reranker", for messages
    repo: str
    revision: str
    model_file: str
    tokenizer_file: str
    repo_setting: str  # the environment variable that names the repo, for messages


def embedding_spec(settings: Settings) -> ModelSpec:
    return ModelSpec("embedding model", settings.local_model_repo,
                     resolve_revision(settings.local_model_repo, settings.local_model_revision),
                     settings.local_model_file, settings.local_tokenizer_file, "LOCAL_MODEL_REPO")


def reranker_spec(settings: Settings) -> ModelSpec:
    return ModelSpec("reranker", settings.rerank_model_repo,
                     resolve_revision(settings.rerank_model_repo, settings.rerank_model_revision),
                     settings.rerank_model_file, settings.rerank_tokenizer_file, "RERANK_MODEL_REPO")


def model_folder(settings: Settings, spec: ModelSpec | None = None) -> Path:
    """MODEL_DIR/<repo with / replaced>, e.g. /models/Xenova--bge-m3."""
    spec = spec or embedding_spec(settings)
    return settings.model_dir / spec.repo.replace("/", "--")


def _expected(settings: Settings, spec: ModelSpec) -> LocalModelFiles:
    folder = model_folder(settings, spec)
    return LocalModelFiles(model=folder / spec.model_file, tokenizer=folder / spec.tokenizer_file)


def find_local_model(settings: Settings, spec: ModelSpec | None = None) -> LocalModelFiles | None:
    files = _expected(settings, spec or embedding_spec(settings))
    return files if files.model.is_file() and files.tokenizer.is_file() else None


def missing_model_message(settings: Settings, spec: ModelSpec | None = None) -> str:
    spec = spec or embedding_spec(settings)
    files = _expected(settings, spec)
    return (
        f"Local {spec.kind} not found: expected {files.model} and {files.tokenizer} "
        f"(MODEL_DIR={settings.model_dir}, {spec.repo_setting}={spec.repo}). "
        "Download it once with `python -m rag_service prefetch` "
        "(Docker Compose: `docker compose --profile setup run --rm rag-prefetch`), "
        "or set ALLOW_DOWNLOAD=true to download it on first use."
    )


def download_model(settings: Settings, spec: ModelSpec | None = None) -> LocalModelFiles:
    """Download the model and tokenizer into MODEL_DIR (needs internet). Safe to re-run."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    spec = spec or embedding_spec(settings)
    folder = model_folder(settings, spec)
    folder.mkdir(parents=True, exist_ok=True)

    if spec.revision == "main":
        log.warning("downloading the main branch of %s, which can change. Set %s to a commit hash "
                    "to pin it.", spec.repo, spec.repo_setting.replace("_REPO", "_REVISION"))

    def fetch(filename: str) -> Path:
        log.info("downloading %s/%s (revision %s) into %s", spec.repo, filename, spec.revision, folder)
        return Path(hf_hub_download(spec.repo, filename, revision=spec.revision, local_dir=folder))

    model = fetch(spec.model_file)
    tokenizer = fetch(spec.tokenizer_file)
    # Large fp32 exports keep their weights next to the graph in "<file>_data"; small ones don't.
    try:
        fetch(spec.model_file + "_data")
    except EntryNotFoundError:
        pass
    return LocalModelFiles(model=model, tokenizer=tokenizer)


def ensure_local_model(settings: Settings, spec: ModelSpec | None = None) -> LocalModelFiles:
    """The model files, downloading them first if they are missing and ALLOW_DOWNLOAD=true."""
    files = find_local_model(settings, spec)
    if files:
        return files
    if not settings.allow_download:
        raise ModelNotAvailable(missing_model_message(settings, spec))
    return download_model(settings, spec)
