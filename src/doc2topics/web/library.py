"""Converted documents in the output folder, and the background jobs that write them."""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from ..pipeline import _sha256 as file_sha256
from ..render.markdown import slugify
from ..stages import StageStore
from .stored import delete_cache, describe_caches, describe_stages

log = logging.getLogger(__name__)


class LibraryError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Job:
    kind: str  # "convert" | "relate"
    status: str = "queued"  # queued | running | done | failed
    stage: str = "Waiting for the current job to finish"
    error: str | None = None
    started: float | None = None
    finished: float | None = None
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=6))

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")

    def describe(self) -> dict:
        seconds = round((self.finished or time.time()) - self.started) if self.started else 0
        return {"kind": self.kind, "status": self.status, "stage": self.stage, "error": self.error,
                "seconds": seconds, "log": list(self.lines)}  # fmt: skip


class _JobLog(logging.Handler):
    """Keeps the pipeline's latest messages for the page. Jobs run one at a time, so they never mix."""

    def __init__(self, job: Job):
        super().__init__(logging.INFO)
        self.job = job

    def emit(self, record: logging.LogRecord) -> None:
        self.job.lines.append(record.getMessage()[:300])


class Document:
    """``out/<name>/``. Files this app adds live in ``.cache/``: the original file and its run options."""

    def __init__(self, folder: Path):
        self.dir = folder
        self.name = folder.name
        self.cache = folder / ".cache"
        self._run_file = self.cache / "web.json"

    @property
    def exists(self) -> bool:
        ours = (self.dir / "manifest.json").exists() or self._run_file.exists()
        return ours and self.dir.is_dir() and not self.dir.is_symlink()

    def _json(self, path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @property
    def manifest(self) -> dict | None:
        return self._json(self.dir / "manifest.json")

    @property
    def graph(self) -> dict | None:
        return self._json(self.dir / "graph.json")

    @property
    def run(self) -> dict:
        return self._json(self._run_file) or {}

    def save_run(self, **values: Any) -> None:
        self.cache.mkdir(parents=True, exist_ok=True)
        self._run_file.write_text(json.dumps({**self.run, **values}, ensure_ascii=False), encoding="utf-8")

    @property
    def source(self) -> Path | None:
        name = self.run.get("source")
        path = self.cache / "source" / Path(name).name if name else None
        return path if path and path.exists() else None

    @property
    def last_overrides(self) -> dict:
        """Options of the previous run. Command-line runs only tell us their page range."""
        if "overrides" in self.run:
            return self.run["overrides"]
        pdf = ((self.manifest or {}).get("config") or {}).get("pdf") or {}
        return {"pdf.page_range": pdf["page_range"]} if "page_range" in pdf else {}

    def save_source(self, filename: str, stream: BinaryIO) -> Path:
        folder = self.cache / "source"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / clean_filename(filename)
        with path.open("wb") as f:
            shutil.copyfileobj(stream, f)
        self.save_run(source=path.name)
        return path

    def summary(self) -> dict:
        m = self.manifest
        source_name = (m or {}).get("source") or self.run.get("source") or ""
        return {
            "name": self.name,
            "title": (m or {}).get("title") or Path(source_name).stem or self.name,
            "source": source_name,
            "converted": m is not None,
            "topics": len(m["topics"]) if m else 0,
            "tokens": m["total_tokens"] if m else 0,
            "created": m.get("created") if m else None,
            "has_source": self.source is not None,
            "has_map": (self.dir / "graph.json").exists(),
            "last_overrides": self.last_overrides,
        }

    def topic_file(self, name: str) -> tuple[dict, Path]:
        entry = next((t for t in (self.manifest or {}).get("topics", []) if t["file"] == name), None)
        path = self.dir / Path(name).name
        if entry is None or not path.is_file():
            raise LibraryError(404, "Unknown topic")
        return entry, path

    def asset(self, name: str) -> Path:
        path = self.dir / "assets" / Path(name).name
        if not path.is_file():
            raise LibraryError(404, "Unknown picture")
        return path

    def install(self, staging: Path) -> None:
        """Replace the previous output with a finished run; other files in the folder are left alone."""
        for old in [*self.dir.glob("[0-9]*-*.md"), *(self.dir / "assets").glob("fig-*.png"), self.dir / "graph.json"]:
            old.unlink(missing_ok=True)
        for new in staging.rglob("*"):
            rel = new.relative_to(staging)
            if rel.parts[0] == ".cache" or new.is_dir():
                continue
            target = self.dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            new.replace(target)


def clean_filename(name: str) -> str:
    path = Path(name.replace("\\", "/"))
    stem = re.sub(r"[^\w\-. ()&,+]", "_", path.stem).strip(". ")[:60] or "document"
    return stem + path.suffix.lower()


class Library:
    def __init__(self, out_dir: Path, executor: Executor):
        self.dir = out_dir.expanduser().resolve()
        self.executor = executor
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def documents(self) -> list[Document]:
        if not self.dir.is_dir():
            return []
        docs = [Document(p) for p in self.dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        return [d for d in docs if d.exists]

    def get(self, name: str) -> Document:
        doc = Document(self.dir / name)
        if not name or name.startswith(".") or Path(name).name != name or not doc.exists:
            raise LibraryError(404, "Unknown document")
        return doc

    def describe(self, doc: Document) -> dict:
        job = self.jobs.get(doc.name)
        state = job.describe() if job else None  # before the files: "done" must never come with older results
        return {**doc.summary(), "job": state}

    def create(self, filename: str, stream: BinaryIO, overrides: dict) -> Document:
        """A new folder named after the file; "-2", "-3" when the name is taken."""
        self.dir.mkdir(parents=True, exist_ok=True)
        base, n = slugify(Path(clean_filename(filename)).stem), 1
        while True:
            folder = self.dir / (base if n == 1 else f"{base}-{n}")
            try:
                folder.mkdir()
                break
            except FileExistsError:
                n += 1
        doc = Document(folder)
        try:
            doc.save_source(filename, stream)
            doc.save_run(overrides=overrides)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return doc

    def attach_source(self, doc: Document, filename: str, stream: BinaryIO) -> None:
        """Supply the original of a document converted on the command line; it must be the same file."""
        with self._lock:
            self._check_idle(doc)
            incoming = Document(doc.cache / "incoming")
            try:
                path = incoming.save_source(filename, stream)
                expected = (doc.manifest or {}).get("source_sha256")
                if expected and file_sha256(path) != expected:
                    raise LibraryError(409, f"This isn't the file “{doc.name}” was made from. Convert it as a new document instead.")
                (doc.cache / "source").mkdir(parents=True, exist_ok=True)
                path.replace(doc.cache / "source" / path.name)
                doc.save_run(source=path.name)
            finally:
                shutil.rmtree(incoming.dir, ignore_errors=True)

    def _check_idle(self, doc: Document) -> None:
        job = self.jobs.get(doc.name)
        if job and job.active:
            raise LibraryError(409, "This document is still being processed")

    def submit(self, doc: Document, kind: str, work: Callable[[Callable[[str], None]], None], explain: Callable[[Exception], str]) -> Job:
        with self._lock:
            self._check_idle(doc)
            job = self.jobs[doc.name] = Job(kind)
        self.executor.submit(self._run, doc, job, work, explain)
        return job

    def _run(self, doc: Document, job: Job, work, explain) -> None:
        job.status, job.started = "running", time.time()
        handler, loggers = _JobLog(job), [logging.getLogger(n) for n in ("doc2topics", "docling")]
        levels = [lg.level for lg in loggers]
        for lg in loggers:
            lg.addHandler(handler)
            lg.setLevel(logging.INFO)

        def on_stage(text: str) -> None:
            job.stage = text

        try:
            work(on_stage)
            job.finished, job.status = time.time(), "done"
        except Exception as e:
            log.exception("%s of %s failed", job.kind, doc.name)
            job.error = explain(e)
            job.finished, job.status = time.time(), "failed"
        finally:
            for lg, level in zip(loggers, levels):
                lg.removeHandler(handler)
                lg.setLevel(level)

    # -- stored results (the topics themselves are not touched by these)

    def stored(self, doc: Document) -> dict:
        job = self.jobs.get(doc.name)
        return {"stages": describe_stages(doc.cache, bool(job and job.active)), "caches": describe_caches(doc.cache)}

    def stage_log(self, doc: Document, stage: str, key: str) -> str:
        text = StageStore(doc.cache).log_text(stage, key)
        if text is None:
            raise LibraryError(404, "Unknown stage result")
        return text

    def delete_stage(self, doc: Document, stage: str, key: str) -> None:
        with self._lock:
            self._check_idle(doc)
            if not StageStore(doc.cache).delete(stage, key):
                raise LibraryError(404, "Unknown stage result")

    def clear_stages(self, doc: Document) -> None:
        with self._lock:
            self._check_idle(doc)
            StageStore(doc.cache).clear()

    def delete_cache(self, doc: Document, name: str) -> None:
        with self._lock:
            self._check_idle(doc)
            if not delete_cache(doc.cache, name):
                raise LibraryError(404, "Unknown stored file")

    def delete(self, doc: Document) -> None:
        with self._lock:
            self._check_idle(doc)
            shutil.rmtree(doc.dir)
            self.jobs.pop(doc.name, None)


def convert_document(doc: Document, cfg, on_stage: Callable[[str], None]) -> None:
    """Convert into a staging folder first: a failed run must not damage the topics already there."""
    from ..pipeline import convert

    staging = doc.cache / "staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    (staging / ".cache").symlink_to(doc.cache, target_is_directory=True)  # slow results are kept even on failure
    try:
        convert(doc.source, staging, cfg, on_stage=on_stage)
        doc.install(staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def relate_document(doc: Document, cfg, on_stage: Callable[[str], None]) -> None:
    from ..pipeline import relate_again

    on_stage("Linking topics")
    relate_again(doc.dir, cfg)
