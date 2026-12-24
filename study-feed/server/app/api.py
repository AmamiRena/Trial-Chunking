"""The paths under `/v1` that the screens ask."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import unquote

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import SerializeAsAny

from . import clock, jobs
from .domain.goals import BookGoal, ExamGoal, Goal, OfficialDay, check_goal, read_goal, target_day
from .domain.materials import Holds, StoredMaterial
from .domain.profiles import Profile
from .domain.records import Record, Refused
from .goals import profiles, stored, views
from .store import files
from .store.db import changing, open_db, trying

router = APIRouter(prefix="/v1")


def data_folder(request: Request) -> Path:
    return request.app.state.data


Data = Annotated[Path, Depends(data_folder)]


def database(data: Data) -> Iterator[sqlite3.Connection]:
    with open_db(data) as db:
        yield db


Database = Annotated[sqlite3.Connection, Depends(database)]


def prepared_exams(request: Request) -> Mapping[str, Profile]:
    return request.app.state.prepared


Prepared = Annotated[Mapping[str, Profile], Depends(prepared_exams)]


class Changed(Exception):
    """Another window was faster. What is stored now goes back, and you choose."""

    def __init__(self, now: Record):
        self.now = now


class OtherEdition(Exception):
    """You see what another edition changes before anything is changed."""

    def __init__(self, changes: list[profiles.TopicChange]):
        self.changes = changes


def page(
    db: sqlite3.Connection, prepared: Mapping[str, Profile], goal: stored.StoredGoal, notice: str | None = None
) -> views.GoalPage:
    exams = {**prepared, **profiles.own_exams(db)}
    return views.goal_page(goal, exams, files.materials(db), clock.today(), notice)


# exams


@router.get("/profiles")
def get_profiles(db: Database, prepared: Prepared) -> list[SerializeAsAny[Profile]]:
    return [*prepared.values(), *profiles.own_exams(db).values()]


@router.post("/profiles", status_code=201)
def add_profile(facts: dict[str, Any], db: Database) -> Profile:
    exam = profiles.read_own(facts)
    with changing(db):
        if profiles.own_exams(db).get(exam.id, exam) != exam:
            raise Refused({"id": "belongs to another exam"})
        profiles.store_own(db, exam)
    return exam


class NewFacts(Record):
    seen: dict[str, Any]  # the facts that your window showed
    facts: dict[str, Any]


@router.put("/profiles/{exam_id}")
def change_profile(exam_id: str, change: NewFacts, db: Database) -> Profile:
    """New facts about an exam from the form."""
    exam = profiles.read_own({**change.facts, "id": exam_id})
    with changing(db):
        old = profiles.own_exams(db).get(exam_id)
        if old is None:
            raise stored.NotThere("This exam doesn't exist any more.")
        if old not in (exam, profiles.read_own(change.seen)):
            raise Changed(old)
        profiles.store_own(db, exam)
        for one in stored.goals(db):
            if isinstance(one.goal, ExamGoal) and one.goal.profile == exam_id:
                goal = profiles.follow(one.goal, exam)
                if goal != one.goal:
                    stored.store(db, replace(one, goal=goal))
    return exam


# goals


@router.get("/goals")
def get_goals(db: Database, prepared: Prepared) -> list[views.GoalView]:
    exams = {**prepared, **profiles.own_exams(db)}
    return views.goal_list(stored.goals(db), exams, files.materials(db), clock.today())


@router.post("/goals", status_code=201)
def add_goal(data: dict[str, Any], db: Database, prepared: Prepared) -> views.GoalPage:
    """Stores a goal under the ID that comes with it. Sending the same again changes nothing."""
    if data.get("kind") == "exam" and not data.get("profile"):
        data = data | {"profile": profiles.only_edition(str(data.get("choice")), prepared)}
    goal = read_goal(data)
    with changing(db):
        try:
            same = stored.goal(db, goal.id)
        except stored.NotThere:
            check_goal(goal, files.materials(db), {**prepared, **profiles.own_exams(db)})
            same = stored.store(db, stored.StoredGoal(goal, 0, clock.now(), None))
        if same.goal != goal:
            raise Refused({"id": "belongs to another goal"})
    return page(db, prepared, same)


@router.get("/goals/{goal_id}")
def get_goal(goal_id: str, db: Database, prepared: Prepared) -> views.GoalPage:
    return page(db, prepared, stored.goal(db, goal_id))


class Change(Record):
    revision: int  # the one that your window showed
    fields: dict[str, Any] = {}
    archived: bool | None = None
    confirmed: bool = False  # you have seen what the other edition changes


@router.patch("/goals/{goal_id}")
def change_goal(goal_id: str, change: Change, data: Data, db: Database, prepared: Prepared) -> views.GoalPage:
    with changing(db):
        old = stored.goal(db, goal_id)
        exams = {**prepared, **profiles.own_exams(db)}
        goal, notice = _changed(old.goal, change.fields, exams)
        archived = (old.archived_at or clock.now()) if change.archived else None
        new = replace(old, goal=goal, archived_at=old.archived_at if change.archived is None else archived)
        if new == old:  # sent twice, or nothing is different
            return page(db, prepared, old)
        if change.revision != old.revision:
            raise Changed(page(db, prepared, old))
        check_goal(goal, files.materials(db), exams)
        if not change.confirmed and (differences := _differences(old.goal, goal, exams)):
            raise OtherEdition(differences)
        new = stored.store(db, new)
        gone = stored.forget_unused(db, set(old.goal.materials) - set(goal.materials), [])
    for file in gone.files:
        files.remove(data, file)
    return page(db, prepared, new, notice)


def _changed(old: Goal, fields: Mapping[str, Any], exams: Mapping[str, Profile]) -> tuple[Goal, str | None]:
    """The goal with new values. Choices that don't fit another edition or section go, and that is said."""
    for fixed in ("id", "kind", "choice"):
        if fixed in fields and fields[fixed] != getattr(old, fixed, None):
            raise Refused({fixed: "can't be changed. Add another goal instead"})
    goal = read_goal(old.model_dump(mode="json", by_alias=True) | dict(fields))
    exam = exams.get(goal.profile or "") if isinstance(goal, ExamGoal) else None
    if exam is None:
        return goal, None
    gone = {}
    if goal.part and "part" not in fields and goal.part not in {part.name for part in exam.parts}:
        gone["part"] = f"the section {goal.part}"
    if goal.pathway and "pathway" not in fields and goal.pathway not in exam.pathways:
        gone["pathway"] = f"the pathway {goal.pathway}"
    goal = goal.model_copy(update=dict.fromkeys(gone))
    if isinstance(goal.day, OfficialDay) and "day" not in fields:
        try:
            target_day(goal, exam)
        except Refused:
            gone["day"] = "your date"
            goal = goal.model_copy(update={"day": None})
    notice = f"{exam.name} doesn't have {' or '.join(gone.values())}. Please choose again." if gone else None
    return goal, notice


def _differences(old: Goal, new: Goal, exams: Mapping[str, Profile]) -> list[profiles.TopicChange]:
    """What another edition of the same exam changes. Another level is another exam, so nothing is compared."""
    if not isinstance(old, ExamGoal) or old.profile == new.profile:
        return []
    before, after = exams.get(old.profile or ""), exams.get(new.profile or "")
    return profiles.changes(before, after) if before and after and before.level == after.level else []


@router.get("/goals/{goal_id}/deletion")
def what_would_go(goal_id: str, db: Database) -> views.Farewell:
    with trying(db):
        old, exams, library = stored.goal(db, goal_id).goal, profiles.own_exams(db), files.materials(db)
        gone = stored.delete(db, old)
    return views.farewell(old, gone, exams, library)


@router.delete("/goals/{goal_id}", status_code=204)
def delete_goal(goal_id: str, data: Data, db: Database) -> None:
    with changing(db):
        gone = stored.delete(db, stored.goal(db, goal_id).goal)
    for file in gone.files:
        files.remove(data, file)


# files


class Added(Record):
    file: StoredMaterial
    book_goals: list[str]  # goals for reading this very book that exist already


@router.post("/materials", status_code=201)
async def add_material(request: Request, data: Data, holds: Holds | None = None) -> Added:
    """The file is the body of the request, and its name stands in the header `X-File-Name`."""
    new = await files.receive(data, unquote(request.headers.get("x-file-name", "")), request.stream())

    def keep() -> Added:
        with open_db(data) as db:
            file = files.keep(db, data, new, holds, clock.now())
            books = [s.goal for s in stored.goals(db) if isinstance(s.goal, BookGoal) and s.archived_at is None]
            return Added(file=file, book_goals=[goal.id for goal in books if file.id in goal.materials])

    return await run_in_threadpool(keep)


# long work


@router.get("/jobs/{job_id}")
def get_job(job_id: int, db: Database) -> jobs.Job:
    return jobs.job(db, job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: int, db: Database) -> jobs.Job:
    with changing(db):
        return jobs.cancel(db, job_id, clock.now())
