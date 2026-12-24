"""Your files in `materials/`: each stored once, and never changed."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import tempfile
import zipfile
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path, PurePath

from ..domain.materials import Holds, Material, StoredMaterial
from ..domain.records import Refused, read
from .db import changing

LIMIT = 500 * 1024 * 1024
INCOMING = ".incoming-"


@dataclass(frozen=True)
class Received:
    """An upload that is complete and what it claims to be, but has no place yet."""

    path: Path
    name: str
    sha256: str
    size: int


def file_name(name: str) -> str:
    """The name without folders, and without signs that a file name can't have on every system."""
    name = PurePath(re.sub(r'[\x00-\x1f<>:"|?*]', "_", re.split(r"[/\\]", name)[-1]).strip(" ."))
    return name.stem.encode()[:200].decode(errors="ignore") + name.suffix  # 255 bytes are the limit elsewhere


def content(path: Path) -> str | None:
    """What a file really is, whatever its name says."""
    with path.open("rb") as file:
        head = file.read(4096)
    if b"%PDF-" in head[:1024]:
        return "PDF"
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as book:
            return "EPUB" if "META-INF/container.xml" in book.namelist() else None
    text = head.decode("utf-16", "replace") if head[:2] in (b"\xff\xfe", b"\xfe\xff") else head.decode("latin-1")
    return "HTML" if "\0" not in text and re.search(r"<[a-z!]", text, re.I) else None


async def receive(data: Path, name: str, chunks: AsyncIterable[bytes]) -> Received:
    """Takes an upload piece by piece, so that a large book doesn't fill the memory."""
    material = read(Material, {"id": "new", "file": file_name(name), "holds": "reading"})  # refuses other kinds
    folder = data / "materials"
    folder.mkdir(exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=INCOMING, dir=folder)
    path, digest, size = Path(temporary), hashlib.sha256(), 0
    try:
        with os.fdopen(handle, "wb") as file:
            async for chunk in chunks:
                size += len(chunk)
                if size > LIMIT:
                    raise Refused({"file": f"is larger than {LIMIT // 1024 // 1024} MB"})
                digest.update(chunk)
                file.write(chunk)
        if content(path) != material.format:
            raise Refused({"file": f"is empty or damaged, or no {material.format} in spite of its name"})
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return Received(path, material.file, digest.hexdigest(), size)


def keep(db: sqlite3.Connection, data: Path, new: Received, holds: Holds | None, now: str) -> StoredMaterial:
    """Gives an upload its place. The same file again only changes what it holds, if you said so."""
    with changing(db):
        db.execute(
            "INSERT INTO material (id, file, holds, sha256, size, added_at) VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (sha256) DO UPDATE SET holds = coalesce(?, holds)",
            (f"m-{new.sha256[:16]}", new.name, holds or "reading", new.sha256, new.size, now, holds),
        )
        row = db.execute("SELECT * FROM material WHERE sha256 = ?", (new.sha256,)).fetchone()
        material = read(StoredMaterial, dict(row))
        folder = data / "materials" / material.id
        folder.mkdir(exist_ok=True)
        new.path.replace(folder / material.file)  # the same content, unless the old file was damaged or lost
    return material


def materials(db: sqlite3.Connection) -> dict[str, StoredMaterial]:
    return {row["id"]: read(StoredMaterial, dict(row)) for row in db.execute("SELECT * FROM material")}


def remove(data: Path, material: str) -> None:
    """After the database has forgotten it."""
    shutil.rmtree(data / "materials" / material, ignore_errors=True)


def forget_unfinished(data: Path) -> None:
    """Uploads that were cut off when the app was killed."""
    for path in (data / "materials").glob(f"{INCOMING}*"):
        path.unlink()
