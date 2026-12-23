"""Stored stage results: what makes the steps of a conversion independent of each other.

Every stage writes its output to its own folder and reads only the folder of the stage before it:

    .cache/stages/<stage>/<key>/
        record.json    status, settings used, time taken, error
        log.txt        everything the stage reported, also when it failed
        ...            the output itself

``key`` is a hash of the settings that stage depends on and of the *content* it was given. So a changed
setting re-runs the stages it affects and whatever really changes downstream, and nothing else.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .evidence import Source
from .ir import Answer, Block, Topic, count_tokens
from .run_logging import log_scope

log = logging.getLogger(__name__)

STAGES = {  # in order; the names are shown to the user
    "read": "Reading the document",
    "formulas": "Checking formulas",
    "captions": "Describing pictures",
    "segment": "Splitting into topics",
    "render": "Writing topic files",
    "relate": "Linking topics",
}
VERSIONS = {**dict.fromkeys(STAGES, 1), "read": 3, "formulas": 2, "captions": 2, "segment": 4, "relate": 3}  # raise one when its stage's code changes results, so stored ones are redone

_BOOKKEEPING = {"record.json", "log.txt"}


@dataclass
class Outcome:
    """What a stage reports back. Incomplete (say, one picture got no answer) = used now, redone next time."""

    summary: str = ""
    complete: bool = True
    details: dict = field(default_factory=dict)  # kept in record.json; no reason to run the next stages again


@dataclass
class StageResult:
    folder: Path
    digest: str  # of the output's content; part of the next stage's key

    @property
    def details(self) -> dict:
        return read_json(self.folder / "record.json").get("details", {})


def write_json(path: Path, data) -> None:
    """Written next to the target and renamed, so neither a crash nor a power cut leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=1))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.relative_to(folder).as_posix() not in _BOOKKEEPING)


def sha256_of(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_of(files: list[Path], root: Path) -> str:
    h = hashlib.sha1()
    for p in files:
        h.update(f"{p.relative_to(root).as_posix()}\0".encode())
        h.update(hashlib.sha1(p.read_bytes()).digest())
    return h.hexdigest()


def peak_memory_mb() -> int | None:
    """The most memory this process has used so far; None where the system doesn't tell."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1e6 if sys.platform == "darwin" else 1e3))


# -- logs

@contextmanager
def _logged(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    with log_scope(handler):
        yield


# -- the store


class StageStore:
    def __init__(self, cache: Path):
        self.dir = cache / "stages"
        self.run_file = self.dir / "last_run.json"
        self.steps: list[dict] = read_json(self.run_file).get("stages", [])

    def start_run(self) -> None:
        self.steps = []
        self._save_run()

    def _save_run(self) -> None:
        write_json(self.run_file, {"stages": self.steps})

    def _step(self, stage: str, **values) -> dict:
        step = {"stage": stage, **values}
        self.steps = [s for s in self.steps if s["stage"] != stage] + [step]
        self._save_run()
        return step

    def skip(self, stage: str, reason: str) -> None:
        """Switched off: the next stage works from the result before it."""
        log.info("%s: skipped, %s", STAGES[stage], reason)
        self._step(stage, status="skipped", reason=reason)

    def run(
        self, stage: str, settings: dict, given: str, work: Callable[[Path], Outcome], *, reuse: bool = True
    ) -> StageResult:
        """The stored result for these settings and this input, or else what ``work(folder)`` writes now."""
        key = self._key(stage, settings, given)
        folder = self.dir / stage / key
        if reuse and (digest := self._stored(folder)):
            log.info("%s: nothing it depends on changed, using the stored result", STAGES[stage])
            self._step(stage, key=key, status="reused")
            return StageResult(folder, digest)

        for old in folder.iterdir() if folder.is_dir() else ():  # leftovers of a failed attempt; its log stays
            if old.name != "log.txt":
                shutil.rmtree(old) if old.is_dir() else old.unlink()
        folder.mkdir(parents=True, exist_ok=True)
        started = time.time()
        record = {"stage": stage, "key": key, "status": "running", "started": started, "settings": settings}
        write_json(folder / "record.json", record)
        self._step(stage, key=key, status="running")

        def finish(status: str, **values) -> None:
            seconds = round(time.time() - started, 1)
            write_json(folder / "record.json", {**record, "status": status, "seconds": seconds, "peak_mb": peak_memory_mb(), **values})
            self._step(stage, key=key, status=status)
            memory = f", peak memory of the process so far {peak_memory_mb()} MB" if peak_memory_mb() else ""
            log.info("%s: %s after %s s%s", STAGES[stage], status, seconds, memory)

        with _logged(folder / "log.txt"):
            log.info("%s: started on %s", STAGES[stage], datetime.now().strftime("%Y-%m-%d"))
            try:
                outcome = work(folder)
                digest = digest_of(_files(folder), folder)
            except BaseException as e:  # also Ctrl-C: the record must not say "running" forever
                log.error("%s: %s", type(e).__name__, e, exc_info=True)
                finish("failed", error=(str(e) or type(e).__name__)[:1000])
                raise
            if outcome.summary:
                log.info(outcome.summary)
            finish("done" if outcome.complete else "incomplete", digest=digest, summary=outcome.summary, details=outcome.details)
        return StageResult(folder, digest)

    def _key(self, stage: str, settings: dict, given: str) -> str:
        parts = [stage, VERSIONS[stage], settings, given]
        return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]

    def has(self, stage: str, settings: dict, given: str) -> bool:
        """Whether this was done before. ``run`` still looks at the files before it uses them."""
        record = read_json(self.dir / stage / self._key(stage, settings, given) / "record.json")
        return record.get("status") in ("done", "incomplete")

    def _stored(self, folder: Path) -> str | None:
        """The digest of a finished result whose files are all still there and unchanged."""
        record = read_json(folder / "record.json")
        digest = record.get("digest")
        return digest if record.get("status") == "done" and digest == digest_of(_files(folder), folder) else None

    # -- for the web app and `doc2topics stages`

    def records(self) -> list[dict]:
        """Every stored execution, stage by stage, newest first."""
        steps = {s.get("key"): s for s in read_json(self.run_file).get("stages", [])}
        out = []
        for stage in STAGES:
            found = [read_json(p) for p in (self.dir / stage).glob("*/record.json")]
            for r in sorted(filter(None, found), key=lambda r: r.get("started", 0), reverse=True):
                r["size"] = folder_size(self.dir / stage / r["key"])
                r["in_last_run"] = r["key"] in steps
                r["reused"] = steps.get(r["key"], {}).get("status") == "reused"
                out.append(r)
        return out

    def skipped(self) -> dict[str, str]:
        return {s["stage"]: s.get("reason", "") for s in read_json(self.run_file).get("stages", []) if s["status"] == "skipped"}

    def folder(self, stage: str, key: str) -> Path | None:
        """Only names that really are in the store: both arrive in URLs."""
        base = self.dir / stage
        return next((p for p in base.iterdir() if p.name == key and p.is_dir()), None) if stage in STAGES and base.is_dir() else None

    def log_text(self, stage: str, key: str) -> str | None:
        folder = self.folder(stage, key)
        file = folder / "log.txt" if folder else None
        return file.read_text(encoding="utf-8", errors="replace") if file and file.is_file() else None

    def delete(self, stage: str, key: str) -> bool:
        folder = self.folder(stage, key)
        if folder:
            shutil.rmtree(folder)
        return folder is not None

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def folder_size(path: Path) -> int:
    """Bytes on disk. Pictures shared between stages (hard links) are divided among them."""
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return sum(int(s.st_size / max(1, s.st_nlink)) for s in (p.stat() for p in files))


# -- what the stages hand over: blocks or topics as JSON, pictures as files


def link_assets(source: Path, target: Path) -> None:
    """Give a stage its own set of the pictures without using the disk space twice."""
    for picture in sorted((source / "assets").glob("*")):
        (target / "assets").mkdir(parents=True, exist_ok=True)
        new = target / "assets" / picture.name
        try:
            os.link(picture, new)
        except OSError:  # a file system without hard links
            shutil.copy2(picture, new)


_FIELDS = ("kind", "md", "level", "page", "asset", "caption", "description", "size", "pinned", "bookmark", "guessed", "suspect", "warning")
_DEFAULTS = Block(kind="", md="")


def _pack(b: Block) -> dict:
    data = {f: v for f in _FIELDS if (v := getattr(b, f)) != getattr(_DEFAULTS, f) or f in ("kind", "md")}
    data["source"] = b.source.as_dict()
    if b.answer:
        data["answer"] = vars(b.answer)
    if isinstance(b.image, Path):
        data["image"] = "/".join(b.image.parts[-2:])  # "assets/fig-0001.png", "crops/crop-0001.png"
    return data


def _unpack(data: dict, folder: Path) -> Block:
    data = dict(data)
    image = data.pop("image", None)
    data["source"] = Source.from_dict(data["source"])
    if "answer" in data:
        data["answer"] = Answer(**data["answer"])
    block = Block(**data)
    if block.md != data["md"]:  # exactly as stored, whatever Block tidies on creation
        block.md, block.tokens = data["md"], count_tokens(data["md"])
    if image and (folder / image).exists():
        block.image = folder / image
    return block


def save_blocks(folder: Path, blocks: list[Block], title: str | None) -> None:
    write_json(folder / "blocks.json", {"title": title, "blocks": [_pack(b) for b in blocks]})


def load_blocks(folder: Path) -> tuple[list[Block], str | None]:
    data = json.loads((folder / "blocks.json").read_text(encoding="utf-8"))
    return [_unpack(b, folder) for b in data["blocks"]], data["title"]


_TOPIC_FIELDS = ("title", "path", "chapter", "chapter_id", "split_reason", "oversize_reason")


def save_topics(folder: Path, topics: list[Topic]) -> None:
    packed = [{f: getattr(t, f) for f in _TOPIC_FIELDS} | {"blocks": [_pack(b) for b in t.blocks]} for t in topics]
    write_json(folder / "topics.json", {"topics": packed})


def load_topics(folder: Path) -> list[Topic]:
    data = json.loads((folder / "topics.json").read_text(encoding="utf-8"))
    return [Topic(**{**t, "blocks": [_unpack(b, folder) for b in t["blocks"]]}) for t in data["topics"]]
