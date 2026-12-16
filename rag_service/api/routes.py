"""HTTP routes. /health/* and /version are open. Every other route needs a bearer key.

A single RAG_API_KEY uses the default project. Each key in RAG_API_KEYS uses only its own project,
so the same collection name can exist once per project and is invisible to the others.
"""

from __future__ import annotations

import secrets
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .. import API_VERSION, __version__
from ..embedding.base import EmbedderNotReady
from ..ingest import EmptyDocument
from ..parsing.base import ParseError
from ..parsing.registry import UnsupportedFileType
from ..store.repository import Collection, CollectionExists, InvalidFtsLanguage
from ..benchmarks.jobs import SHIPPED_BASELINES, job_to_dict
from ..runtime_settings import SettingsPatch, apply_settings_patch, public_settings, save_overrides
from .schemas import (
    BenchmarkCreate,
    BenchmarkRunOut,
    CollectionCreate,
    CollectionOut,
    DocumentOut,
    Health,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SettingsOut,
    UploadResponse,
    UploadResult,
)

_bearer = HTTPBearer(auto_error=False)


def require_api_key(request: Request,
                    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> None:
    principals = request.app.state.settings.principals()
    if not principals:
        request.state.project = ""  # open mode sees the default project only
        return
    token = creds.credentials.encode() if creds is not None else b""
    matched = None
    for principal in principals:
        if token and secrets.compare_digest(token, principal.secret.encode()):
            matched = principal
    if matched is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid API key",
                            headers={"WWW-Authenticate": "Bearer"})
    request.state.project = matched.project


def _project(request: Request) -> str:
    return request.state.project


def _require_admin(request: Request) -> None:
    """Server-wide settings and benchmark runs require the default admin key (not a project key)."""
    if _project(request) != "":
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "server settings and benchmarks require the default admin key (RAG_API_KEY)",
        )


health = APIRouter(prefix="/health", tags=["health"])
meta = APIRouter(tags=["meta"])
api = APIRouter(dependencies=[Depends(require_api_key)])


def _c(request: Request):
    return request.app.state.components


async def _collection_or_404(request: Request, name: str) -> Collection:
    coll = await _c(request).store.get_collection(name, _project(request))
    if coll is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"collection {name!r} not found")
    return coll


def _collection_out(c: Collection) -> CollectionOut:
    return CollectionOut(name=c.name, embedding_model=c.embedding_model, embedding_dim=c.embedding_dim,
                         fts_language=c.fts_config, document_count=c.document_count, chunk_count=c.chunk_count,
                         created_at=c.created_at)


# ---------- health ----------
@health.get("/live")
async def live() -> dict:
    return {"status": "ok"}


@health.get("/ready", response_model=Health, responses={503: {"model": Health}})
async def ready(request: Request, response: Response) -> Health:
    c, s = _c(request), request.app.state.settings
    try:
        await c.store.ping()
        db = "ok"
    except Exception as e:  # noqa: BLE001 - any failure means "not ready"
        db = f"error: {type(e).__name__}"
    try:
        await c.embedder.check_ready()
        emb = "ok"
    except EmbedderNotReady as e:
        emb = f"not ready: {e}"
    reranker = getattr(c, "reranker", None)
    rr = "off"
    if reranker is not None:
        try:
            await reranker.check_ready()
            rr = "ok"
        except Exception as e:  # noqa: BLE001 - RerankerNotReady
            rr = f"not ready: {e}"
    ok = db == "ok" and emb == "ok" and rr in ("ok", "off")
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Health(status="ok" if ok else "not_ready", database=db, embedder=emb, provider=s.embedding_provider,
                  model=c.embedder.model_id, reranker=rr,
                  reranker_model=reranker.model_id if reranker is not None else None)


@meta.get("/version")
async def version() -> dict:
    return {"version": __version__, "api": API_VERSION}


# ---------- collections ----------
@api.post("/collections", status_code=201, response_model=CollectionOut, tags=["collections"])
async def create_collection(request: Request, body: CollectionCreate) -> CollectionOut:
    c = _c(request)
    try:
        coll = await c.store.create_collection(body.name, c.embedder.model_id, c.embedder.dim,
                                               body.fts_language or request.app.state.settings.fts_language,
                                               _project(request))
    except CollectionExists as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
    except InvalidFtsLanguage as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    return _collection_out(coll)


@api.get("/collections", response_model=list[CollectionOut], tags=["collections"])
async def list_collections(request: Request) -> list[CollectionOut]:
    return [_collection_out(c) for c in await _c(request).store.list_collections(_project(request))]


@api.get("/collections/{name}", response_model=CollectionOut, tags=["collections"])
async def get_collection(request: Request, name: str) -> CollectionOut:
    return _collection_out(await _collection_or_404(request, name))


@api.delete("/collections/{name}", status_code=204, tags=["collections"])
async def delete_collection(request: Request, name: str) -> Response:
    if not await _c(request).store.delete_collection(name, _project(request)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"collection {name!r} not found")
    return Response(status_code=204)


# ---------- documents ----------
async def _read_limited(upload: UploadFile, limit: int) -> bytes | None:
    data = bytearray()
    while chunk := await upload.read(1 << 20):
        data += chunk
        if len(data) > limit:
            return None
    return bytes(data)


@api.post("/collections/{name}/documents", response_model=UploadResponse, tags=["documents"],
          summary="Upload one or more files (PDF, DOCX, TXT, Markdown)")
async def upload_documents(request: Request, name: str,
                           files: Annotated[list[UploadFile], File(description="One or more files")]) -> UploadResponse:
    c, s = _c(request), request.app.state.settings
    coll = await _collection_or_404(request, name)
    limit = s.max_upload_mb * 1024 * 1024
    results: list[UploadResult] = []
    for upload in files:  # one at a time: embedding is CPU-bound in local mode
        filename = upload.filename or "unnamed"
        data = await _read_limited(upload, limit)
        if data is None:
            results.append(UploadResult(filename=filename, status="error", error_status=413,
                                        error=f"file is larger than MAX_UPLOAD_MB={s.max_upload_mb}"))
            continue
        try:
            r = await c.ingestor.ingest(coll, filename, data, upload.content_type)
        except UnsupportedFileType as e:
            results.append(UploadResult(filename=filename, status="error", error=str(e), error_status=415))
        except (ParseError, EmptyDocument) as e:
            results.append(UploadResult(filename=filename, status="error", error=str(e), error_status=422))
        else:
            results.append(UploadResult(filename=r.filename, status=r.status, document_id=r.document_id,
                                        chunk_count=r.chunk_count, timings_ms=r.timings_ms))
    return UploadResponse(collection=coll.name, results=results)


@api.get("/collections/{name}/documents", response_model=list[DocumentOut], tags=["documents"])
async def list_documents(request: Request, name: str) -> list[DocumentOut]:
    coll = await _collection_or_404(request, name)
    return [DocumentOut(id=d.id, filename=d.filename, content_type=d.content_type, size_bytes=d.size_bytes,
                        chunk_count=d.chunk_count, title=d.title, created_at=d.created_at)
            for d in await _c(request).store.list_documents(coll.id)]


@api.delete("/collections/{name}/documents/{document_id}", status_code=204, tags=["documents"])
async def delete_document(request: Request, name: str, document_id: UUID) -> Response:
    coll = await _collection_or_404(request, name)
    if not await _c(request).store.delete_document(coll.id, document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"document {document_id} not found in {name!r}")
    return Response(status_code=204)


# ---------- search ----------
@api.post("/search", response_model=SearchResponse, tags=["search"])
async def search(request: Request, body: SearchRequest) -> SearchResponse:
    c, s = _c(request), request.app.state.settings
    top_k = body.top_k or s.default_top_k
    if top_k > s.max_top_k:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"top_k must be <= MAX_TOP_K={s.max_top_k}")
    coll = await _collection_or_404(request, body.collection)
    result = await c.search.search(coll, body.query, top_k, body.hybrid, body.rerank)
    hits = [SearchHit(chunk_id=h.chunk_id, document_id=h.document_id, filename=h.filename,
                      section=h.heading or (f"page {h.page}" if h.page else None), page=h.page, text=h.text,
                      score=h.score, ranks=h.ranks) for h in result.hits]
    return SearchResponse(collection=coll.name, query=body.query, mode=result.mode, hits=hits,
                          timings_ms=result.timings_ms)


# ---------- settings (dashboard) ----------
@api.get("/settings", response_model=SettingsOut, tags=["settings"])
async def get_settings(request: Request) -> SettingsOut:
    _require_admin(request)
    data = public_settings(request.app.state.settings)
    return SettingsOut(**data)


@api.patch("/settings", response_model=SettingsOut, tags=["settings"])
async def patch_settings(request: Request, body: SettingsPatch) -> SettingsOut:
    from ..app import apply_runtime_settings

    _require_admin(request)
    current = request.app.state.settings
    try:
        new_settings, overrides = apply_settings_patch(current, body)
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    try:
        await apply_runtime_settings(request.app, new_settings)
    except RuntimeError as e:
        # e.g. Postgres unreachable — keep previous live components; do not persist
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    try:
        save_overrides(new_settings, overrides)
    except OSError as e:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR,
                            f"could not persist settings: {e}") from e
    return SettingsOut(**public_settings(request.app.state.settings))


# ---------- benchmarks ----------
@api.get("/benchmarks/baselines", tags=["benchmarks"])
async def benchmark_baselines() -> list[dict]:
    return SHIPPED_BASELINES


@api.get("/benchmarks/runs", response_model=list[BenchmarkRunOut], tags=["benchmarks"])
async def list_benchmark_runs(request: Request) -> list[BenchmarkRunOut]:
    mgr = request.app.state.benchmarks
    live = [BenchmarkRunOut(**job_to_dict(j)) for j in mgr.list_jobs()]
    live_ids = {j.id for j in mgr.list_jobs()}
    disk = []
    for row in mgr.discover_disk_runs():
        if row["id"] in live_ids:
            continue
        disk.append(BenchmarkRunOut(
            id=row["id"], run_name=row["run_name"], status=row["status"],
            progress=0, total=0, message="completed", top_k=0, hybrid=None,
            collection="", started_at=row.get("started_at"), finished_at=row.get("finished_at"),
            summary=row.get("summary"), artifacts=row.get("artifacts"),
        ))
    return live + disk


@api.get("/benchmarks/runs/{run_id}", response_model=BenchmarkRunOut, tags=["benchmarks"])
async def get_benchmark_run(request: Request, run_id: str) -> BenchmarkRunOut:
    mgr = request.app.state.benchmarks
    job = mgr.get(run_id)
    if job is not None:
        return BenchmarkRunOut(**job_to_dict(job))
    for row in mgr.discover_disk_runs():
        if row["id"] == run_id or row["run_name"] == run_id:
            return BenchmarkRunOut(
                id=row["id"], run_name=row["run_name"], status=row["status"],
                progress=0, total=0, message="completed", top_k=0, hybrid=None,
                collection="", started_at=row.get("started_at"), finished_at=row.get("finished_at"),
                summary=row.get("summary"), artifacts=row.get("artifacts"),
            )
    raise HTTPException(status.HTTP_404_NOT_FOUND, f"benchmark run {run_id!r} not found")


@api.post("/benchmarks/runs", status_code=201, response_model=BenchmarkRunOut, tags=["benchmarks"])
async def start_benchmark_run(request: Request, body: BenchmarkCreate) -> BenchmarkRunOut:
    _require_admin(request)
    mgr = request.app.state.benchmarks
    try:
        job = await mgr.start(
            run_name=body.run_name, top_k=body.top_k, hybrid=body.hybrid,
            collection=body.collection, reuse_collection=body.reuse_collection,
            limit=body.limit, notes=body.notes, project=_project(request),
            components=_c(request),
        )
    except RuntimeError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
    return BenchmarkRunOut(**job_to_dict(job))
