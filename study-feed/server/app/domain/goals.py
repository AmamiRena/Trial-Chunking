"""What you study for: an exam, a book or a topic."""

from __future__ import annotations

import datetime as dt
from collections.abc import Container, Mapping
from typing import Annotated, Literal

from pydantic import Field, ValidationInfo, field_validator

from .activities import Activity
from .profiles import ExamChoice, Profile
from .records import Id, Record, Refused, Text, WebAddress, read


class OfficialDay(Record):
    """A sitting, named by its first day."""

    origin: Literal["calendar"] = Field(alias="from")
    first: dt.date


class OwnDay(Record):
    origin: Literal["own"] = Field(alias="from")
    date: dt.date


class Step(Activity):
    """One thing to do for a topic."""

    done_on: dt.date | None = None


class Try(Record):
    """You did the final task: at first to see what is missing, later to see whether it works."""

    id: Id
    day: dt.date
    met: tuple[Text, ...] = ()  # the signs of success that you saw
    remark: str = ""


class WebLink(Record):
    id: Id
    name: Text
    address: WebAddress


class _Goal(Record):
    id: Id
    name: Text | None = None  # your own; without one the exam, the file or the sentence gives it
    materials: tuple[Id, ...] = ()
    basis: Literal["materials", "model", "mixed"] = "materials"  # what explanations may rest on
    day: OwnDay | None = None
    first_task: Text | None = None

    @field_validator("basis")
    @classmethod
    def _a_model_has_no_source(cls, basis: str, info: ValidationInfo) -> str:
        if basis == "model" and info.data.get("materials"):
            raise ValueError("a model alone can't claim your files as its source")
        return basis


class ExamGoal(_Goal):
    kind: Literal["exam"]
    choice: ExamChoice
    profile: Id | None = None  # none while the level or edition is open
    part: Text | None = None
    pathway: Text | None = None
    day: Annotated[OfficialDay | OwnDay, Field(discriminator="origin")] | None = None
    registered: bool = False  # you ticked off the last day to register


class BookGoal(_Goal):
    kind: Literal["book"]
    materials: Annotated[tuple[Id, ...], Field(min_length=1)]
    spoiler_through_chapter: Annotated[int, Field(ge=1)] | None = None  # nothing beyond this chapter is shown


class TopicGoal(_Goal):
    kind: Literal["topic"]
    target: Text  # the final task: what you want to be able to do
    signs: tuple[Text, ...] = ()  # how you will see that you can do it
    tries: tuple[Try, ...] = ()
    steps: tuple[Step, ...] = ()  # in your order
    links: tuple[WebLink, ...] = ()
    notes: str = ""


Goal = ExamGoal | BookGoal | TopicGoal
KINDS = {"exam": ExamGoal, "book": BookGoal, "topic": TopicGoal}


def read_goal(data: Mapping[str, object]) -> Goal:
    kind = KINDS.get(str(data.get("kind")))
    if kind is None:
        raise Refused({"kind": f"should be one of the three ways to study: {', '.join(KINDS)}"})
    return read(kind, data)


def check_goal(goal: Goal, materials: Container[str], profiles: Mapping[str, Profile]) -> None:
    """Refuses a goal that doesn't fit your files or its exam."""
    for material in goal.materials:
        if material not in materials:
            raise Refused({"materials": f"there is no file {material}"})
    if not isinstance(goal, ExamGoal):
        return
    if goal.profile is None:
        if goal.choice == "own":
            raise Refused({"profile": "is missing: another exam needs at least a name"})
        if goal.part or goal.pathway or isinstance(goal.day, OfficialDay):
            raise Refused({"profile": "has to be chosen before a section, a pathway or a sitting"})
        return
    profile = profiles.get(goal.profile)
    if profile is None or profile.choice != goal.choice:
        raise Refused({"profile": f"{goal.profile} is no edition of this exam"})
    if goal.part and goal.part not in {part.name for part in profile.parts}:
        raise Refused({"part": f"{profile.name} has no section {goal.part}"})
    if goal.pathway and goal.pathway not in profile.pathways:
        raise Refused({"pathway": f"{profile.name} has no pathway {goal.pathway}"})
    target_day(goal, profile)


def open_choices(goal: Goal, profiles: Mapping[str, Profile]) -> list[str]:
    """What you haven't chosen yet. Until then the goal is provisional, and nothing is shown as official."""
    if not isinstance(goal, ExamGoal):
        return []
    profile = profiles.get(goal.profile or "")
    if profile is None:
        levels = any(p.level for p in profiles.values() if p.choice == goal.choice)
        return ["level", "curriculum year"] if levels else ["edition"]
    chosen = {"section": goal.part or not profile.parts, "pathway": goal.pathway or not profile.pathways}
    return [choice for choice, done in chosen.items() if not done]


def target_day(goal: Goal, profile: Profile | None = None) -> dt.date | None:
    """The day a schedule works towards: your own date, or the first day of the sitting."""
    if goal.day is None:
        return None
    if isinstance(goal.day, OwnDay):
        return goal.day.date
    for sitting in profile.sittings if profile else ():
        if sitting.first == goal.day.first and (not sitting.parts or goal.part in sitting.parts):
            return sitting.first
    section = f" for {goal.part}" if goal.part else " while the section is open" if profile and profile.parts else ""
    raise Refused({"day": f"no sitting begins on {goal.day.first}{section}"})
