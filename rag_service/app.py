"""FastAPI application: wiring, startup (schema bootstrap, model load) and error mapping."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .benchmarks.jobs import BenchmarkManager
from .chunking.factory import create_chunker
from .config import Settings, load_settings, require_api_key
from .embedding.base import Embedder, EmbedderNotReady
from .embedding.factory import create_embedder
from .ingest import Ingestor, ModelMismatch
from .parsing.registry import ParserRegistry
from .runtime_settings import load_overrides, merge_settings
from .search.keyword import KeywordRetriever
from .search.pipeline import SearchPipeline
from .search.rerank import LocalOnnxReranker
from .search.rrf import ReciprocalRankFusion
from .search.vector import VectorRetriever

log = logging.getLogger("rag.app")

DASHBOARD_DIST = Path(__file__).resolve().parent.parent / "dashboard_dist"
# Also check /app/dashboard_dist inside the container
_CONTAINER_DIST = Path("/app/dashboard_dist")


@dataclass
class Components:
    store: object  # PostgresStore (or a test double with the same methods)
    embedder: Embedder
    ingestor: Ingestor
    search: SearchPipeline
    reranker: LocalOnnxReranker | None = None  # RERANKER=local


async def build_components(settings: Settings) -> Components:
    from .store.db import connect_and_bootstrap
    from .store.repository import PostgresStore

    pool = await connect_and_bootstrap(settings)
    store = PostgresStore(pool)
    return await rebuild_components(settings, store)


async def rebuild_components(settings: Settings, store: object,
                             previous: Components | None = None) -> Components:
    """Build embedder / chunker / search on top of an existing store (keeps the DB pool)."""
    pool = getattr(store, "pool", None)
    embedder = create_embedder(settings)
    ingestor = Ingestor(store, ParserRegistry.for_backend(settings.parser_backend),
                        create_chunker(settings, embedder), embedder)
    reranker = LocalOnnxReranker(settings) if settings.reranker == "local" else None
    if pool is not None:
        vector, keyword = VectorRetriever(pool), KeywordRetriever(pool)
    elif previous is not None:
        vector, keyword = previous.search.vector, previous.search.keyword
    else:
        raise RuntimeError("rebuild_components needs a Postgres pool or a previous Components")
    search = SearchPipeline(embedder, vector, keyword,
                            ReciprocalRankFusion(settings.rrf_k), candidates_k=settings.candidates_k,
                            hybrid_default=settings.hybrid_enabled, reranker=reranker,
                            dedup_near_chunks=settings.dedup_near_chunks,
                            dedup_overlap_ratio=settings.dedup_overlap_ratio)
    return Components(store=store, embedder=embedder, ingestor=ingestor, search=search, reranker=reranker)


async def _warm_up(model: object, what: str) -> None:
    """Load a local model in the background so the HTTP server (and /health) start at once."""
    load = getattr(model, "load", None)
    if load is None:
        return
    try:
        await asyncio.to_thread(load)
    except Exception as e:  # noqa: BLE001 - reported by /health/ready (and, for the embedder, on every request)
        log.error("%s not loaded: %s", what, e)


_EMBEDDING_KEYS = frozenset({
    "embedding_provider", "embedding_model", "embedding_dim", "embedding_base_url",
    "embedding_api_key", "embedding_timeout_s", "local_model_repo", "local_model_revision",
    "local_model_file", "local_tokenizer_file", "embed_max_tokens", "embed_batch_size",
    "embed_threads", "allow_download", "model_dir",
})
_RERANK_KEYS = frozenset({
    "reranker", "rerank_model_repo", "rerank_model_revision", "rerank_model_file",
    "rerank_tokenizer_file", "rerank_candidates", "rerank_min_score", "rerank_min_keep",
    "rerank_max_tokens", "rerank_threads", "model_dir",
})
_DB_KEYS = frozenset({"database_url", "db_pool_min", "db_pool_max"})


def _secret_str_val(v) -> str | None:
    if v is None:
        return None
    get = getattr(v, "get_secret_value", None)
    return get() if callable(get) else str(v)


def _changed(old: Settings, new: Settings, keys: frozenset[str]) -> bool:
    for k in keys:
        a, b = getattr(old, k), getattr(new, k)
        if k in ("database_url", "embedding_api_key", "rag_api_key"):
            if _secret_str_val(a) != _secret_str_val(b):
                return True
        elif a != b:
            return True
    return False


async def apply_runtime_settings(app: FastAPI, new_settings: Settings) -> None:
    """Swap settings + rebuild pipeline pieces; reconnect Postgres when DSN/pool changes."""
    old_settings: Settings = app.state.settings
    old: Components = app.state.components
    pool = getattr(old.store, "pool", None)
    close_pool = False
    store = old.store

    if _changed(old_settings, new_settings, _DB_KEYS):
        if pool is None:
            raise RuntimeError("cannot change database settings without a live Postgres pool")
        from .store.db import connect_and_bootstrap
        from .store.repository import PostgresStore

        try:
            new_pool = await connect_and_bootstrap(new_settings)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"could not connect to PostgreSQL: {e}") from e
        store = PostgresStore(new_pool)
        pool = new_pool
        close_pool = True

    if _changed(old_settings, new_settings, _EMBEDDING_KEYS):
        embedder = create_embedder(new_settings)
        await _warm_up(embedder, "embedding model")
        close_embedder = True
    else:
        embedder = old.embedder
        close_embedder = False

    if _changed(old_settings, new_settings, _RERANK_KEYS):
        reranker = LocalOnnxReranker(new_settings) if new_settings.reranker == "local" else None
        if reranker is not None:
            await _warm_up(reranker, "reranker")
        close_reranker = True
    else:
        reranker = old.reranker
        close_reranker = False

    ingestor = Ingestor(store, ParserRegistry.for_backend(new_settings.parser_backend),
                        create_chunker(new_settings, embedder), embedder)
    if pool is not None:
        vector, keyword = VectorRetriever(pool), KeywordRetriever(pool)
    else:
        vector, keyword = old.search.vector, old.search.keyword
    search = SearchPipeline(embedder, vector, keyword,
                            ReciprocalRankFusion(new_settings.rrf_k),
                            candidates_k=new_settings.candidates_k,
                            hybrid_default=new_settings.hybrid_enabled, reranker=reranker,
                            dedup_near_chunks=new_settings.dedup_near_chunks,
                            dedup_overlap_ratio=new_settings.dedup_overlap_ratio)
    new = Components(store=store, embedder=embedder, ingestor=ingestor, search=search,
                     reranker=reranker)
    app.state.settings = new_settings
    app.state.components = new
    if hasattr(app.state, "benchmarks"):
        app.state.benchmarks.settings = new_settings

    if close_embedder:
        try:
            await old.embedder.aclose()
        except Exception as e:  # noqa: BLE001
            log.warning("old embedder close: %s", e)
    if close_reranker and old.reranker is not None and old.reranker is not reranker:
        try:
            await old.reranker.aclose()
        except Exception as e:  # noqa: BLE001
            log.warning("old reranker close: %s", e)
    if close_pool:
        old_pool = getattr(old.store, "pool", None)
        if old_pool is not None:
            try:
                await old_pool.close()
            except Exception as e:  # noqa: BLE001
                log.warning("old database pool close: %s", e)
    log.info("settings applied provider=%s model=%s reranker=%s",
             new_settings.embedding_provider, new.embedder.model_id,
             new.reranker.model_id if new.reranker is not None else "none")


def _dashboard_dir() -> Path | None:
    for path in (DASHBOARD_DIST, _CONTAINER_DIST):
        if (path / "index.html").is_file():
            return path
    return None


def create_app(settings: Settings | None = None, components: Components | None = None) -> FastAPI:
    base = settings or load_settings()
    # Apply persisted dashboard overrides (volume-backed) on top of env
    overrides = load_overrides(base)
    if overrides:
        try:
            settings = merge_settings(base, overrides)
            log.info("loaded %d dashboard setting override(s) from %s",
                     len(overrides), base.model_dir)
        except ValueError as e:
            log.warning("ignoring dashboard overrides: %s", e)
            settings = base
    else:
        settings = base

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        c = app.state.components = components or await build_components(settings)
        app.state.benchmarks = BenchmarkManager(settings=settings)
        warm = [asyncio.create_task(_warm_up(c.embedder, "embedding model"))]
        if c.reranker is not None:
            warm.append(asyncio.create_task(_warm_up(c.reranker, "reranker")))
        log.info("RagFerret %s ready to serve provider=%s model=%s reranker=%s", __version__,
                 settings.embedding_provider, c.embedder.model_id,
                 c.reranker.model_id if c.reranker is not None else "none")
        try:
            yield
        finally:
            for task in warm:
                task.cancel()
            await c.embedder.aclose()
            if c.reranker is not None:
                await c.reranker.aclose()
            pool = getattr(c.store, "pool", None)
            if pool is not None:
                await pool.close()

    from .api.routes import api, health, meta

    app = FastAPI(title="RagFerret", version=__version__, lifespan=lifespan,
                  description="Upload documents into collections and search them (vector + keyword, RRF).")
    app.state.settings = settings

    @app.exception_handler(ModelMismatch)
    async def _mismatch(_: Request, e: ModelMismatch):
        return JSONResponse(status_code=409, content={"detail": str(e)})

    @app.exception_handler(EmbedderNotReady)
    async def _not_ready(_: Request, e: EmbedderNotReady):
        return JSONResponse(status_code=503, content={"detail": f"embedder not ready: {e}"})

    from .embedding.openai_api import EmbeddingError

    @app.exception_handler(EmbeddingError)
    async def _embedding_error(_: Request, e: EmbeddingError):
        return JSONResponse(status_code=502, content={"detail": str(e)})

    app.include_router(health)
    app.include_router(meta)
    app.include_router(api)

    dist = _dashboard_dir()
    if dist is not None:
        assets = dist / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="dashboard-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa_fallback(full_path: str):
            # Do not swallow API 404s that somehow miss routers — only SPA paths
            candidate = dist / full_path
            if full_path and candidate.is_file() and dist in candidate.resolve().parents:
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app


def run() -> None:
    import uvicorn

    from .__main__ import configure_logging

    settings = load_settings()
    require_api_key(settings)
    configure_logging(settings.log_level)
    uvicorn.run(create_app(settings), host=settings.http_host, port=settings.http_port,
                log_level=settings.log_level.lower(), access_log=False)
