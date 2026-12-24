"""What the screens show of a goal."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from pathlib import PurePath

from pydantic import SerializeAsAny

from ..domain.goals import BookGoal, ExamGoal, Goal, TopicGoal, open_choices
from ..domain.materials import StoredMaterial
from ..domain.profiles import Profile
from ..domain.records import Record
from .profiles import topic_missing
from .sittings import DateFacts, Offer, date_facts, offers
from .stored import Gone, StoredGoal

NAMES = {"soa-p": "SOA P", "soa-fm": "SOA FM", "soa-inv-101": "SOA INV 101", "cpa": "CPA", "cfa": "CFA"}


class GoalView(Record):
    """A goal in the list on the first screen."""

    goal: SerializeAsAny[Goal]
    revision: int
    archived: bool
    title: str
    date: DateFacts | None
    open: list[str]  # what you haven't chosen yet


class Edition(Record):
    id: str
    name: str
    edition: str
    level: int | None


class GoalPage(GoalView):
    """Everything on the page of a goal."""

    files: list[StoredMaterial]
    exam: SerializeAsAny[Profile] | None = None
    example: SerializeAsAny[Profile] | None = None  # stands in while the edition is open; nothing in it is official
    editions: list[Edition] = []
    offers: list[Offer] = []
    topic_missing: bool = False
    notice: str | None = None  # something that this change took with it


class Farewell(Record):
    """What a goal takes with it when it's deleted, and what stays because another goal uses it."""

    goes: list[str]
    stays: list[str]


def title(goal: Goal, exam: Profile | None, files: Mapping[str, StoredMaterial]) -> str:
    if goal.name:
        return goal.name
    if isinstance(goal, ExamGoal):
        return " · ".join(filter(None, (exam.name if exam else NAMES.get(goal.choice, "Exam"), goal.part, goal.pathway)))
    if isinstance(goal, BookGoal):
        return PurePath(files[goal.materials[0]].file).stem
    return goal.target


def _exam(goal: Goal, exams: Mapping[str, Profile]) -> Profile | None:
    return exams.get(goal.profile or "") if isinstance(goal, ExamGoal) else None


def _facts(
    stored: StoredGoal, exams: Mapping[str, Profile], files: Mapping[str, StoredMaterial], today: dt.date
) -> dict[str, object]:
    goal, exam = stored.goal, _exam(stored.goal, exams)
    return {
        "goal": goal,
        "revision": stored.revision,
        "archived": stored.archived_at is not None,
        "title": title(goal, exam, files),
        "date": date_facts(goal, exam, today),
        "open": open_choices(goal, exams),
    }


def goal_list(
    stored: list[StoredGoal], exams: Mapping[str, Profile], files: Mapping[str, StoredMaterial], today: dt.date
) -> list[GoalView]:
    """The next date comes first, then goals without one, then those whose day is over."""

    def order(view: GoalView) -> tuple[int, int]:
        if view.date is None:
            return 1, 0
        return (0, view.date.days_left) if view.date.days_left >= 0 else (2, -view.date.days_left)

    return sorted((GoalView(**_facts(s, exams, files, today)) for s in stored), key=order)


def goal_page(
    stored: StoredGoal,
    exams: Mapping[str, Profile],
    files: Mapping[str, StoredMaterial],
    today: dt.date,
    notice: str | None = None,
) -> GoalPage:
    goal, exam = stored.goal, _exam(stored.goal, exams)
    more: dict[str, object] = {}
    if isinstance(goal, ExamGoal):
        # the lowest level first, and in each the newest edition
        alike = [e for e in exams.values() if e.choice == goal.choice and goal.choice != "own"]
        alike.sort(key=lambda e: e.edition, reverse=True)
        alike.sort(key=lambda e: e.level or 0)
        more = {
            "exam": exam,
            "example": alike[0] if alike and not exam else None,
            "editions": [Edition(id=e.id, name=e.name, edition=e.edition, level=e.level) for e in alike],
            "offers": offers(exam, goal.part, today) if exam else [],
            "topic_missing": exam is not None and topic_missing(exam),
        }
    return GoalPage(
        **_facts(stored, exams, files, today), files=[files[m] for m in goal.materials], notice=notice, **more
    )


def size(count: int) -> str:
    return f"{count / 1024 / 1024:.1f} MB" if count >= 1024 * 1024 else f"{max(1, round(count / 1024))} KB"


def farewell(old: Goal, gone: Gone, exams: Mapping[str, Profile], files: Mapping[str, StoredMaterial]) -> Farewell:
    goes = []
    if isinstance(old, TopicGoal):
        counts = [(len(old.signs), "sign", "signs"), (len(old.tries), "try", "tries"), (len(old.steps), "step", "steps")]
        counts.append((len(old.links), "link", "links"))
        goes = [f"{count} {one if count == 1 else many}" for count, one, many in counts if count]
        goes += ["your notes"] if old.notes.strip() else []
    goes += [f"the facts you entered about “{exams[exam].name}”" for exam in gone.exams]
    goes += [f"the app's copy of “{files[file].file}” ({size(files[file].size)})" for file in gone.files]
    stays = [f"“{files[file].file}”, because another goal uses it" for file in old.materials if file not in gone.files]
    return Farewell(goes=goes, stays=stays)
