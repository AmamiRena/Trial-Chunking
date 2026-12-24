"""The folder with your data, `study-data` unless you name another one."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from ..goals.profiles import own_exams
from ..goals.stored import forget_unused
from .backup import back_up
from .db import changing, migrate, open_db
from .files import forget_unfinished, materials, remove


def prepare(data: Path) -> None:
    """At each start: a copy of the database first, then whatever a new version of the app needs."""
    data.mkdir(parents=True, exist_ok=True)
    (data / "materials").mkdir(exist_ok=True)
    (data / ".gitignore").write_text("*\n")  # git leaves the whole folder alone, whatever its name is
    back_up(data, dt.datetime.now())
    migrate(data)
    forget_unfinished(data)
    with open_db(data) as db, changing(db):  # if the app was killed between an upload and its goal
        gone = forget_unused(db, materials(db), own_exams(db))
    for file in gone.files:
        remove(data, file)
