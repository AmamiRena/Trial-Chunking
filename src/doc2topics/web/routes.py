"""`/api/...` endpoints behind the web pages, and the pages themselves."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from ..config import Config
from .library import Document, Library, LibraryError, convert_document, relate_document
from .render import topic_html
from .settings import Settings, SettingsError, missing_requirements

STATIC = Path(__file__).parent / "static"
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-cache",
}


class Workspace:
    def __init__(self, config_path: Path, out_dir: Path, supported: set[str], executor):
        self.settings = Settings(config_path)
        self.library = Library(out_dir, executor)
        self.supported = supported


@lru_cache(maxsize=1)
def get_workspace() -> Workspace:
    from ..api import SUPPORTED, executor  # shared with /jobs, so conversions never run side by side by default

    return Workspace(
        Path(os.environ.get("DOC2TOPICS_CONFIG") or "config.yaml"),
        Path(os.environ.get("DOC2TOPICS_OUT") or "out"),
        SUPPORTED,
        executor,
    )


def local_only(request: Request) -> None:
    """These endpoints store keys and delete files, so other websites open in the browser must not reach them."""
    allowed = {"localhost", "127.0.0.1", "::1"} | set(os.environ.get("DOC2TOPICS_ALLOWED_HOSTS", "").split(","))
    if "*" not in allowed and request.url.hostname not in allowed:
        raise HTTPException(403, "Open the app through localhost, or add this host to DOC2TOPICS_ALLOWED_HOSTS")
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "Request came from another website")


router = APIRouter(prefix="/api", dependencies=[Depends(local_only)])


def _document(name: str, ws: Workspace = Depends(get_workspace)) -> Document:
    return ws.library.get(name)


def _overrides(raw: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw) if raw else {}
    except ValueError as e:
        raise SettingsError("Options are not valid JSON") from e
    if not isinstance(data, dict):
        raise SettingsError("Options must be an object")
    return data


def _ready_config(ws: Workspace, overrides: dict, suffix: str) -> Config:
    cfg = ws.settings.config(overrides)
    problems = missing_requirements(cfg, suffix)
    if problems:
        raise SettingsError(f"Can't start: {'; '.join(problems)}. Add it in Settings, or choose another provider.")
    return cfg


def _start(ws: Workspace, doc: Document, kind: str, cfg: Config) -> dict:
    def explain(e: Exception) -> str:
        message = str(e) or type(e).__name__
        problems = missing_requirements(cfg, "")
        return f"{message} ({'; '.join(problems)})" if problems else message

    work = convert_document if kind == "convert" else relate_document
    ws.library.submit(doc, kind, lambda on_stage: work(doc, cfg, on_stage), explain)
    return ws.library.describe(doc)


# -- documents


@router.get("/documents")
def list_documents(ws: Workspace = Depends(get_workspace)) -> dict:
    docs = [ws.library.describe(d) for d in ws.library.documents()]
    docs.sort(key=lambda d: d["created"] or "9", reverse=True)  # not converted yet -> first
    return {"out_dir": str(ws.library.dir), "supported": sorted(ws.supported), "documents": docs}


@router.post("/documents", status_code=202)
def add_document(
    file: UploadFile = File(...), options: str | None = Form(None), ws: Workspace = Depends(get_workspace)
) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ws.supported:
        raise HTTPException(415, f"“{suffix or file.filename}” files aren't supported. Use {', '.join(sorted(ws.supported))}.")
    overrides = _overrides(options)
    cfg = _ready_config(ws, overrides, suffix)
    doc = ws.library.create(file.filename or "", file.file, overrides)
    return _start(ws, doc, "convert", cfg)


@router.get("/documents/{name}")
def get_document(doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> dict:
    described = ws.library.describe(doc)  # first, see describe()
    manifest = doc.manifest or {}
    topics = [{k: t.get(k) for k in ("id", "title", "path", "pages", "tokens", "file")} for t in manifest.get("topics", [])]
    return {**described, "topic_list": topics, "graph": doc.graph}


@router.get("/documents/{name}/topics/{file}")
def get_topic(file: str, doc: Document = Depends(_document)) -> dict:
    entry, path = doc.topic_file(file)
    markdown = path.read_text(encoding="utf-8")
    return {"file": entry["file"], "markdown": markdown, "html": topic_html(markdown, f"/api/documents/{quote(doc.name)}/assets")}


@router.get("/documents/{name}/assets/{file}")
def get_asset(file: str, doc: Document = Depends(_document)) -> FileResponse:
    return FileResponse(doc.asset(file), headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"})


@router.get("/documents/{name}/download")
def download(doc: Document = Depends(_document)) -> FileResponse:
    if doc.manifest is None:
        raise LibraryError(409, "This document hasn't been converted yet")
    tmp = Path(tempfile.mkdtemp(prefix="doc2topics-zip-"))
    try:
        shutil.copytree(doc.dir, tmp / "files", ignore=shutil.ignore_patterns(".cache", ".DS_Store"))
        archive = shutil.make_archive(str(tmp / "topics"), "zip", tmp / "files")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    cleanup = BackgroundTask(shutil.rmtree, tmp, ignore_errors=True)
    return FileResponse(archive, filename=f"{doc.name}.zip", media_type="application/zip", background=cleanup)


@router.post("/documents/{name}/convert", status_code=202)
def convert_again(
    file: UploadFile | None = File(None),
    options: str | None = Form(None),
    doc: Document = Depends(_document),
    ws: Workspace = Depends(get_workspace),
) -> dict:
    overrides = _overrides(options)
    if file is None and doc.source is None:
        raise LibraryError(409, "The original file isn't stored. Choose it once to convert again.")
    cfg = _ready_config(ws, overrides, Path((file.filename if file else doc.source.name) or "").suffix.lower())
    if file is not None:
        ws.library.attach_source(doc, file.filename or "", file.file)
    doc.save_run(overrides=overrides)
    return _start(ws, doc, "convert", cfg)


@router.post("/documents/{name}/relate", status_code=202)
def rebuild_map(doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> dict:
    if doc.manifest is None:
        raise LibraryError(409, "This document hasn't been converted yet")
    return _start(ws, doc, "relate", ws.settings.config())


@router.delete("/documents/{name}", status_code=204)
def delete_document(doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> None:
    ws.library.delete(doc)


# -- stored results of each stage


@router.get("/documents/{name}/stages")
def get_stages(doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> dict:
    return ws.library.stored(doc)


@router.get("/documents/{name}/stages/{stage}/{key}/log", response_class=PlainTextResponse)
def get_stage_log(stage: str, key: str, doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> PlainTextResponse:
    return PlainTextResponse(ws.library.stage_log(doc, stage, key), headers={"X-Content-Type-Options": "nosniff"})


@router.delete("/documents/{name}/stages", status_code=204)
def delete_all_stages(doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> None:
    ws.library.clear_stages(doc)


@router.delete("/documents/{name}/stages/{stage}/{key}", status_code=204)
def delete_stage(stage: str, key: str, doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> None:
    ws.library.delete_stage(doc, stage, key)


@router.delete("/documents/{name}/caches/{cache}", status_code=204)
def delete_stored_file(cache: str, doc: Document = Depends(_document), ws: Workspace = Depends(get_workspace)) -> None:
    ws.library.delete_cache(doc, cache)


# -- settings


@router.get("/settings")
def get_settings(ws: Workspace = Depends(get_workspace)) -> dict:
    return ws.settings.describe()


@router.patch("/settings")
def patch_settings(changes: dict[str, Any] = Body(...), ws: Workspace = Depends(get_workspace)) -> dict:
    ws.settings.update(changes)
    return ws.settings.describe()


@router.put("/keys/{name}")
def put_key(name: str, value: str = Body(..., embed=True), ws: Workspace = Depends(get_workspace)) -> list[dict]:
    ws.settings.set_api_key(name, value)
    return ws.settings.keys()


@router.delete("/keys/{name}")
def delete_key(name: str, ws: Workspace = Depends(get_workspace)) -> list[dict]:
    ws.settings.remove_api_key(name)
    return ws.settings.keys()


def install_web(app: FastAPI) -> None:
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)

    @app.exception_handler(LibraryError)
    def library_error(_: Request, e: LibraryError) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, e.status)

    @app.exception_handler(SettingsError)
    def settings_error(_: Request, e: SettingsError) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 422)
