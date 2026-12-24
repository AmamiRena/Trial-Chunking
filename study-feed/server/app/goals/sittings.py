"""Which dates you can choose, and how long it is until then."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from ..domain.goals import ExamGoal, Goal, OwnDay, target_day
from ..domain.profiles import Profile, Sitting
from ..domain.records import Record, Refused


class Offer(Record):
    """A sitting that isn't over. One whose registration has ended stays: you may be registered already."""

    first: dt.date
    last: dt.date
    register_until: dt.date | None
    registration: Literal["open", "closed", "unknown"]


class DateFacts(Record):
    day: dt.date  # what a schedule works towards
    days_left: int
    own: bool  # you entered it, instead of taking the first day of a sitting
    sitting: Offer | None = None  # the one in which the day lies
    listed: bool = True  # no longer, if the organization moved the sitting that you chose


def _offer(sitting: Sitting, today: dt.date) -> Offer:
    if sitting.closed or (sitting.register_until and sitting.register_until < today):
        registration = "closed"
    else:
        registration = "open" if sitting.register_until else "unknown"
    return Offer(
        first=sitting.first, last=sitting.last, register_until=sitting.register_until, registration=registration
    )


def _of(exam: Profile, part: str | None) -> list[Sitting]:
    """The sittings of an exam. For one with sections, only those of the chosen one."""
    return [s for s in exam.sittings if not s.parts or part in s.parts]


def offers(exam: Profile, part: str | None, today: dt.date) -> list[Offer]:
    return [_offer(sitting, today) for sitting in _of(exam, part) if sitting.last >= today]


def date_facts(goal: Goal, exam: Profile | None, today: dt.date) -> DateFacts | None:
    if goal.day is None:
        return None
    own = isinstance(goal.day, OwnDay)
    try:
        day, listed = target_day(goal, exam), True
    except Refused:
        day, listed = goal.day.first, False
    part = goal.part if isinstance(goal, ExamGoal) else None
    sittings = [s for s in _of(exam, part) if s.first <= day <= s.last] if exam and listed else []
    return DateFacts(
        day=day,
        days_left=(day - today).days,
        own=own,
        sitting=_offer(sittings[0], today) if sittings else None,
        listed=listed,
    )
