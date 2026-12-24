"""Copies of `study.db`, made at each start before anything is changed."""

from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from pathlib import Path

from .db import NAME, open_db

KEPT = 14


def back_up(data: Path, now: dt.datetime) -> None:
    if not (data / NAME).is_file():
        return
    folder = data / "backups"
    folder.mkdir(exist_ok=True)
    unfinished = folder / "unfinished.tmp"
    unfinished.unlink(missing_ok=True)
    with open_db(data) as db, closing(sqlite3.connect(unfinished)) as copy:
        db.backup(copy)
    unfinished.replace(folder / f"study-{now:%Y-%m-%d-%H%M%S}.db")
    for old in sorted(folder.glob("study-*.db"))[:-KEPT]:
        old.unlink()
