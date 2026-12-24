"""`study.db`: opening it, changing it, and bringing it up to date."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

NAME = "study.db"
MIGRATIONS = Path(__file__).parent / "migrations"  # numbered from 0001; each one runs once, in this order


class NewerData(Exception):
    """The database was changed by a later version of the app, which this one doesn't understand."""


@contextmanager
def open_db(data: Path) -> Iterator[sqlite3.Connection]:
    """One connection for one task. Nothing is changed outside of `changing`."""
    # a request may be served by several threads, but only by one at a time
    db = sqlite3.connect(data / NAME, timeout=10, isolation_level=None, check_same_thread=False)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        yield db
    finally:
        db.close()


@contextmanager
def changing(db: sqlite3.Connection) -> Iterator[None]:
    """Everything inside is stored together, or nothing of it."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        db.rollback()
        raise
    db.commit()


@contextmanager
def trying(db: sqlite3.Connection) -> Iterator[None]:
    """Shows what a change would do. Afterwards everything is as it was."""
    db.execute("BEGIN")
    try:
        yield
    finally:
        db.rollback()


def migrate(data: Path) -> None:
    """Creates the database, or brings an older one up to date."""
    files = sorted(MIGRATIONS.glob("*.sql"))
    with open_db(data) as db:
        db.execute("PRAGMA journal_mode = WAL")  # reading goes on while something is written
        (done,) = db.execute("PRAGMA user_version").fetchone()
        if done > len(files):
            raise NewerData(f"{data / NAME} was last used by a newer version of Study Feed. Update the app first.")
        for number, file in enumerate(files[done:], start=done + 1):
            script = file.read_text(encoding="utf-8")
            try:
                db.executescript(f"BEGIN IMMEDIATE;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
            except sqlite3.Error:
                if db.in_transaction:
                    db.rollback()
                raise
