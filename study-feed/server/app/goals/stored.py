"""Your goals in `study.db`."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, replace

from ..domain.goals import ExamGoal, Goal, read_goal


class NotThere(LookupError):
    """It was deleted, or never existed."""


@dataclass(frozen=True)
class StoredGoal:
    goal: Goal
    revision: int
    created_at: str
    archived_at: str | None


def _stored(db: sqlite3.Connection, row: sqlite3.Row) -> StoredGoal:
    files = db.execute("SELECT material_id FROM goal_material WHERE goal_id = ? ORDER BY position", (row["id"],))
    goal = read_goal(json.loads(row["record"]) | {"materials": [file["material_id"] for file in files]})
    return StoredGoal(goal, row["revision"], row["created_at"], row["archived_at"])


def goals(db: sqlite3.Connection) -> list[StoredGoal]:
    return [_stored(db, row) for row in db.execute("SELECT * FROM goal ORDER BY created_at, id").fetchall()]


def goal(db: sqlite3.Connection, goal_id: str) -> StoredGoal:
    row = db.execute("SELECT * FROM goal WHERE id = ?", (goal_id,)).fetchone()
    if row is None:
        raise NotThere("This goal doesn't exist any more.")
    return _stored(db, row)


def store(db: sqlite3.Connection, stored: StoredGoal) -> StoredGoal:
    """Writes a new goal, or the next revision of one."""
    new = stored.goal
    stored = replace(stored, revision=stored.revision + 1)
    record = new.model_dump_json(by_alias=True, exclude={"materials"})
    db.execute(
        "INSERT INTO goal (id, record, revision, created_at, archived_at) VALUES (?, ?, ?, ?, ?)"
        " ON CONFLICT (id) DO UPDATE SET"
        " record = excluded.record, revision = excluded.revision, archived_at = excluded.archived_at",
        (new.id, record, stored.revision, stored.created_at, stored.archived_at),
    )
    db.execute("DELETE FROM goal_material WHERE goal_id = ?", (new.id,))
    db.executemany(
        "INSERT INTO goal_material (goal_id, material_id, position) VALUES (?, ?, ?)",
        [(new.id, material, position) for position, material in enumerate(new.materials)],
    )
    return stored


@dataclass(frozen=True)
class Gone:
    """What no goal uses any more. The folders of the files have to be removed after the commit."""

    files: list[str]
    exams: list[str]


def forget_unused(db: sqlite3.Connection, files: Iterable[str], exams: Iterable[str]) -> Gone:
    """Forgets those of these files and exams from the form that belong to no goal."""
    left = [stored.goal for stored in goals(db)]
    used = {file for goal in left for file in goal.materials} | {g.profile for g in left if isinstance(g, ExamGoal)}
    gone = Gone([file for file in files if file not in used], [exam for exam in exams if exam not in used])
    db.executemany("DELETE FROM material WHERE id = ?", [(file,) for file in gone.files])
    db.executemany("DELETE FROM profile WHERE id = ?", [(exam,) for exam in gone.exams])
    return gone


def delete(db: sqlite3.Connection, old: Goal) -> Gone:
    """Deletes a goal, with the files and the exam from the form that only it used."""
    db.execute("DELETE FROM goal WHERE id = ?", (old.id,))
    own = isinstance(old, ExamGoal) and old.choice == "own"
    return forget_unused(db, old.materials, [old.profile] if own else [])
