"""FastAPI application: wiring, startup (schema bootstrap, model load) and error mapping."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from .chunking.factory import create_chunker
from .config import Settings, load_settings, require_api_key
from .embedding.base import Embedder, EmbedderNotReady
from .embedding.factory import create_embedder
from .ingest import Ingestor, ModelMismatch
from .parsing.registry import ParserRegistry
from .search.keyword import KeywordRetriever
from .search.pipeline import SearchPipeline
from .search.rerank import LocalOnnxReranker
from .search.rrf import ReciprocalRankFusion
from .search.vector import VectorRetriever

log = logging.getLogger("rag.app")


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
    embedder = create_embedder(settings)
    ingestor = Ingestor(store, ParserRegistry.for_backend(settings.parser_backend),
                        create_chunker(settings, embedder), embedder)
    reranker = LocalOnnxReranker(settings) if settings.reranker == "local" else None
    search = SearchPipeline(embedder, VectorRetriever(pool), KeywordRetriever(pool),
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


def create_app(settings: Settings | None = None, components: Components | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        c = app.state.components = components or await build_components(settings)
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
    return app


def run() -> None:
    import uvicorn

    from .__main__ import configure_logging

    settings = load_settings()
    require_api_key(settings)
    configure_logging(settings.log_level)
    uvicorn.run(create_app(settings), host=settings.http_host, port=settings.http_port,
                log_level=settings.log_level.lower(), access_log=False)
