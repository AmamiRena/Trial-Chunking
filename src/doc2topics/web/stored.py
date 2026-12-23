"""What a document keeps in ``.cache/``: stage results with their logs, and answers of engines and models."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from ..stages import STAGES, StageStore, folder_size, read_json

ENGINES = {"mistral": "Mistral OCR", "paddleocr": "PaddleOCR"}


def describe_stages(cache: Path, busy: bool) -> list[dict]:
    store = StageStore(cache)
    records, skipped = store.records(), store.skipped()
    for r in records:
        if r["status"] == "running" and not busy:
            r["status"], r["error"] = "failed", "The app was stopped while this stage was running"
    keep = ("key", "status", "error", "summary", "started", "seconds", "peak_mb", "size", "settings", "in_last_run", "reused")
    return [
        {
            "stage": stage,
            "label": label,
            "skipped": skipped.get(stage),
            "results": [{k: r.get(k) for k in keep} for r in records if r["stage"] == stage],
        }
        for stage, label in STAGES.items()
    ]


def _answers(path: Path) -> str:
    return f"{len(read_json(path))} answers"


def _kind(path: Path) -> tuple[str, str, bool] | None:
    """(what it is, how much of it, whether getting it again may cost money); None for anything else."""
    name = path.name
    if m := re.match(r"ocr-([a-z]+)-(.+)-[0-9a-f]{12}$", name):
        count = len(list(path.glob("p*/page.md")))
        return f"Pages read by {ENGINES.get(m[1], m[1])} ({m[2]})", f"{count} pages", m[1] == "mistral"
    if name.startswith("docling-") and name.endswith(".parts"):
        return "Pages read by docling, unfinished", f"{len(list(path.glob('p*.json')))} batches", False
    if name.startswith("docling-") and name.endswith(".json"):
        return "Pages read by docling", "", False
    if name.startswith("pandoc-"):
        return "Text extracted by pandoc", "", False
    if name == "formulas.json":
        return "Repaired formulas", _answers(path), True
    if name == "captions.json":
        return "Picture descriptions", _answers(path), True
    if name.startswith("vectors-") and path.suffix in (".sqlite", ".npz"):
        earlier = ", from an earlier version" if path.suffix == ".npz" else ""
        return "Embeddings", path.stem.removeprefix("vectors-") + earlier, not name.startswith("vectors-local")
    if name.startswith("terms-"):
        return "Terms found by the term model", "", False
    return None


def describe_caches(cache: Path) -> list[dict]:
    found = []
    for path in sorted(cache.iterdir()) if cache.is_dir() else ():
        if path.is_symlink() or not (kind := _kind(path)):
            continue
        label, detail, paid = kind
        found.append({"name": path.name, "label": label, "detail": detail, "may_cost": paid, "size": folder_size(path)})
    return found


def delete_cache(cache: Path, name: str) -> bool:
    """Only what describe_caches lists: the original file and the run's options are not up for deletion."""
    if name not in {c["name"] for c in describe_caches(cache)}:
        return False
    path = cache / name
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    return True
