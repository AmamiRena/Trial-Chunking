"""HTTP API for web apps. Run: `doc2topics serve` or `uvicorn doc2topics.api:app`.

GET  /                    the web app (see web/)

POST /convert            synchronous; fine for short documents
POST /jobs               queue a long book, then poll GET /jobs/{id}
GET  /jobs/{id}/download zip of the topic folder
GET  /jobs/{id}/topics/{file}  one topic as Markdown
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import ValidationError

from .config import Config, explain_errors
from .pipeline import convert
from .requirements_check import check_requirements, describe
from .web.routes import install_web

SUPPORTED = {".pdf", ".epub", ".docx", ".pptx", ".html", ".htm", ".md", ".markdown"}
JOBS_DIR = Path(os.environ.get("DOC2TOPICS_JOBS_DIR", Path(tempfile.gettempdir()) / "doc2topics-jobs"))
executor = ThreadPoolExecutor(max_workers=int(os.environ.get("DOC2TOPICS_WORKERS", "1")))
jobs: dict[str, dict] = {}  # in-memory registry; swap for Redis/DB when running several workers

app = FastAPI(title="doc2topics", version="0.1.0")
install_web(app)


def _checked(file: UploadFile, overrides: str | None) -> tuple[str, Config]:
    """Type and settings of an upload, refused here if they can't work: before anything is stored."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED)}")
    try:
        cfg = Config.load(None, **(json.loads(overrides) if overrides else {}))
    except ValidationError as e:
        raise HTTPException(422, f"Bad config overrides: {explain_errors(e)}") from e
    except Exception as e:
        raise HTTPException(422, f"Bad config overrides: {e}") from e
    if missing := check_requirements(cfg, suffix):
        raise HTTPException(422, f"Can't start: {describe(missing)}")
    return suffix, cfg


async def _save_upload(file: UploadFile, suffix: str) -> tuple[str, Path]:
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    src = job_dir / f"source{suffix}"
    with src.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return job_id, src


def _with_markdown(job_id: str, manifest: dict) -> dict:
    out = JOBS_DIR / job_id / "out"
    topics = [{**t, "markdown": (out / t["file"]).read_text(encoding="utf-8")} for t in manifest["topics"]]
    return {"job_id": job_id, **manifest, "topics": topics}


def _job_out(job_id: str) -> Path:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    if job["status"] != "done":
        raise HTTPException(409, f"Job is {job['status']}")
    return JOBS_DIR / job_id / "out"


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/convert")
async def convert_now(file: UploadFile = File(...), config: str | None = Form(None)) -> dict:
    """Convert and return the manifest with each topic's Markdown inline."""
    suffix, cfg = _checked(file, config)
    job_id, src = await _save_upload(file, suffix)
    manifest = await run_in_threadpool(convert, src, src.parent / "out", cfg)
    jobs[job_id] = {"status": "done", "manifest": manifest}
    return _with_markdown(job_id, manifest)


@app.post("/jobs", status_code=202)
async def submit(file: UploadFile = File(...), config: str | None = Form(None)) -> dict:
    suffix, cfg = _checked(file, config)
    job_id, src = await _save_upload(file, suffix)
    jobs[job_id] = {"status": "queued"}

    def run() -> None:
        jobs[job_id]["status"] = "running"
        try:
            jobs[job_id] = {"status": "done", "manifest": convert(src, src.parent / "out", cfg)}
        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e)}

    executor.submit(run)
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def status(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "Unknown job")
    return {"job_id": job_id, **jobs[job_id]}


@app.get("/jobs/{job_id}/download")
def download(job_id: str) -> FileResponse:
    out = _job_out(job_id)
    archive = out.parent / "topics.zip"
    if not archive.exists():
        staging = out.parent / "zip-staging"
        shutil.copytree(out, staging, ignore=shutil.ignore_patterns(".cache"), dirs_exist_ok=True)
        shutil.make_archive(str(archive.with_suffix("")), "zip", staging)
        shutil.rmtree(staging)
    return FileResponse(archive, filename=f"{job_id}-topics.zip", media_type="application/zip")


@app.get("/jobs/{job_id}/topics/{name}", response_class=PlainTextResponse)
def topic(job_id: str, name: str) -> str:
    path = _job_out(job_id) / Path(name).name  # basename only: no path traversal
    if path.suffix != ".md" or not path.exists():
        raise HTTPException(404, "Unknown topic file")
    return path.read_text(encoding="utf-8")


@app.get("/jobs/{job_id}/assets/{name}")
def asset(job_id: str, name: str) -> FileResponse:
    path = _job_out(job_id) / "assets" / Path(name).name
    if not path.exists():
        raise HTTPException(404, "Unknown asset")
    return FileResponse(path)
