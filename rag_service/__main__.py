"""Command line: `python -m rag_service [serve|prefetch]` (default: serve)."""

from __future__ import annotations

import argparse
import logging
import sys


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level.upper(), stream=sys.stdout, datefmt="%H:%M:%S",
                        format="%(asctime)s.%(msecs)03d %(levelname)-5s %(name)-14s %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def prefetch() -> int:
    """Download the local models into MODEL_DIR (ignores ALLOW_DOWNLOAD), then load each once to verify:
    the embedding model (EMBEDDING_PROVIDER=local) and the reranker (RERANKER=local)."""
    from .config import load_settings

    settings = load_settings(require_database=False)
    configure_logging(settings.log_level)
    log = logging.getLogger("rag.prefetch")
    from .embedding.download import download_model, embedding_spec, find_local_model, model_folder, reranker_spec

    def fetch(spec) -> None:
        files = find_local_model(settings, spec)
        if files:
            log.info("already downloaded: %s", files.model)
        else:
            download_model(settings, spec)

    def report(spec) -> None:
        folder = model_folder(settings, spec)
        size_mb = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6
        log.info("ok: %s %s (%.0f MB in %s)", spec.kind, spec.repo, size_mb, folder)

    if settings.embedding_provider == "local":
        from .embedding.local_onnx import LocalOnnxEmbedder

        fetch(embedding_spec(settings))
        LocalOnnxEmbedder(settings).load()  # fails loudly on a corrupt file or a wrong dimension
        report(embedding_spec(settings))
    else:
        log.info("EMBEDDING_PROVIDER=%s: no embedding model to download", settings.embedding_provider)
    if settings.reranker == "local":
        from .search.rerank import LocalOnnxReranker

        fetch(reranker_spec(settings))
        LocalOnnxReranker(settings).load()
        report(reranker_spec(settings))
    else:
        log.info("RERANKER=none: no reranker to download")
    return 0


def serve() -> int:
    from .app import run

    run()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_service")
    parser.add_argument("command", nargs="?", default="serve", choices=["serve", "prefetch"])
    args = parser.parse_args(argv)
    return prefetch() if args.command == "prefetch" else serve()


if __name__ == "__main__":
    raise SystemExit(main())
