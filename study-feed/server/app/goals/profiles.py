"""All exams you can study for: the prepared ones, and those you added with the form."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping

from ..domain.goals import ExamGoal, OfficialDay
from ..domain.profiles import Profile, Topic, middles
from ..domain.records import Record, Refused, read

OWN = "own-"  # how the ID of an exam from the form begins, so that it never meets a prepared one


class TopicChange(Record):
    """A topic that has another name or weight in another edition, or exists in one of them only."""

    before: Topic | None
    after: Topic | None


def own_exams(db: sqlite3.Connection) -> dict[str, Profile]:
    return {row["id"]: Profile.model_validate_json(row["record"]) for row in db.execute("SELECT * FROM profile")}


def read_own(facts: Mapping[str, object]) -> Profile:
    """An exam from the form. Only its name is needed."""
    exam = read(Profile, {**facts, "choice": "own"})
    if not exam.id.startswith(OWN):
        raise Refused({"id": f"should begin with {OWN}"})
    return exam


def store_own(db: sqlite3.Connection, exam: Profile) -> None:
    db.execute(
        "INSERT INTO profile (id, record) VALUES (?, ?) ON CONFLICT (id) DO UPDATE SET record = excluded.record",
        (exam.id, exam.model_dump_json(by_alias=True)),
    )


def only_edition(choice: str, exams: Mapping[str, Profile]) -> str | None:
    """The edition that a click on an exam can mean. Where there are several, you choose."""
    editions = [exam.id for exam in exams.values() if exam.choice == choice]
    return editions[0] if len(editions) == 1 and choice != "own" else None


def changes(old: Profile, new: Profile) -> list[TopicChange]:
    """What another edition changes, topic by topic."""
    before, after = ({topic.key or topic.name: topic for topic in exam.topics} for exam in (old, new))
    pairs = [(before.get(key), after.get(key)) for key in before | after]
    return [TopicChange(before=b, after=a) for b, a in pairs if not (b and a and (b.name, b.weight) == (a.name, a.weight))]


def follow(goal: ExamGoal, exam: Profile) -> ExamGoal:
    """An exam from the form has one date, and its goal takes it from there. A section that is gone is open again."""
    day = OfficialDay.model_validate({"from": "calendar", "first": exam.sittings[0].first}) if exam.sittings else None
    part = goal.part if goal.part in {section.name for section in exam.parts} else None
    return goal.model_copy(update={"day": day, "part": part})


def topic_missing(exam: Profile) -> bool:
    """The middles of all weights add up to about 100. If they don't, the app asks whether a topic is missing."""
    return bool(exam.topics) and abs(middles(exam.topics) - 100) > 3
