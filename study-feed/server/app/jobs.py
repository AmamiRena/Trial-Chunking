"""Long work, done one after the other by worker.py. What is stored here survives a crash."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from . import clock
from .domain.records import Record, read
from .goals.stored import NotThere
from .store.db import changing, open_db

log = logging.getLogger(__name__)


class Stopped(Exception):
    """You cancelled the job, or the app is being closed."""


@dataclass(frozen=True)
class Kind:
    # Gets its input and a function that takes a message on how far it is. That function raises Stopped when it is time
    # to stop, so it has to be called every few seconds. Returns what came out, in words.
    run: Callable[[dict[str, Any], Callable[[str], None]], str]
    goes_on: bool  # after an interruption it continues where it was; otherwise you have to start it again


KINDS: dict[str, Kind] = {}  # step 2 adds the conversion of your books


class Job(Record):
    id: int
    kind: str
    state: Literal["waiting", "running", "done", "failed", "cancelled"]
    message: str | None
    created_at: str
    started_at: str | None
    ended_at: str | None


def job(db: sqlite3.Connection, job_id: int) -> Job:
    row = db.execute(f"SELECT {', '.join(Job.model_fields)} FROM job WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise NotThere("This job doesn't exist.")
    return read(Job, dict(row))


def add(db: sqlite3.Connection, kind: str, work: dict[str, Any], now: str) -> Job:
    added = db.execute("INSERT INTO job (kind, input, created_at) VALUES (?, ?, ?)", (kind, json.dumps(work), now))
    return job(db, added.lastrowid)


def _end(db: sqlite3.Connection, job_id: int, state: str, message: str | None, now: str) -> None:
    ended = None if state == "waiting" else now
    db.execute("UPDATE job SET state = ?, message = ?, ended_at = ? WHERE id = ?", (state, message, ended, job_id))


def cancel(db: sqlite3.Connection, job_id: int, now: str) -> Job:
    """One that waits is cancelled at once. One that runs stops at the next chance."""
    state = job(db, job_id).state
    if state == "waiting":
        _end(db, job_id, "cancelled", None, now)
    elif state == "running":
        db.execute("UPDATE job SET cancel = 1 WHERE id = ?", (job_id,))
    return job(db, job_id)


def _interrupted(db: sqlite3.Connection, job_id: int, now: str) -> None:
    row = db.execute("SELECT kind, cancel FROM job WHERE id = ?", (job_id,)).fetchone()
    if row["cancel"]:
        _end(db, job_id, "cancelled", None, now)
    elif row["kind"] in KINDS and KINDS[row["kind"]].goes_on:
        _end(db, job_id, "waiting", "Goes on after an interruption", now)
    else:
        _end(db, job_id, "failed", "Interrupted, because the app was closed", now)


def recover(data: Path) -> None:
    """What was running when the last worker ended without finishing it."""
    with open_db(data) as db, changing(db):
        for row in db.execute("SELECT id FROM job WHERE state = 'running'").fetchall():
            _interrupted(db, row["id"], clock.now())


def work(data: Path, closing: threading.Event) -> bool:
    """Does the job that has waited longest. False if there is none."""
    with open_db(data) as db:
        with changing(db):
            row = db.execute("SELECT id, kind, input FROM job WHERE state = 'waiting' ORDER BY id").fetchone()
            if row is None:
                return False
            db.execute("UPDATE job SET state = 'running', started_at = ? WHERE id = ?", (clock.now(), row["id"]))

        def report(message: str) -> None:
            db.execute("UPDATE job SET message = ? WHERE id = ?", (message, row["id"]))
            (cancelled,) = db.execute("SELECT cancel FROM job WHERE id = ?", (row["id"],)).fetchone()
            if cancelled or closing.is_set():
                raise Stopped

        try:
            result = KINDS[row["kind"]].run(json.loads(row["input"]), report)
        except Stopped:
            with changing(db):
                _interrupted(db, row["id"], clock.now())
        except Exception as e:
            log.exception("Job %s (%s) failed", row["id"], row["kind"])
            _end(db, row["id"], "failed", str(e) or type(e).__name__, clock.now())
        else:
            _end(db, row["id"], "done", result, clock.now())
    return True
