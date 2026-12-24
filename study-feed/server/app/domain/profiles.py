"""Facts about exams. Those that come with the app are in `profiles/`, one file per edition."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, ValidationInfo, field_validator, model_validator

from .records import Id, Record, Text, WebAddress, read

ExamChoice = Literal["soa-p", "soa-fm", "soa-inv-101", "cpa", "cfa", "own"]  # the buttons of the first screen
QuestionKind = Literal["choices", "written", "excel", "case", "simulation"]
Count = Annotated[int, Field(ge=1)]
Percent = Annotated[int, Field(ge=0, le=100)]
Link = Annotated[str, StringConstraints(pattern=r"^https://\S+$")]
Outcome = Annotated[str, StringConstraints(pattern=r"^\d+[a-z]$")]  # such as 2f


class Sitting(Record):
    """One period in which the exam is offered."""

    first: dt.date
    last: dt.date
    register_until: dt.date | None = None
    closed: bool = False  # registration had already ended when the page was checked
    parts: tuple[Text, ...] = ()  # only these sections can be taken; empty means all

    @field_validator("last")
    @classmethod
    def _not_before_the_first(cls, last: dt.date, info: ValidationInfo) -> dt.date:
        if "first" in info.data and last < info.data["first"]:
            raise ValueError("is before the first day")
        return last

    @field_validator("register_until")
    @classmethod
    def _before_the_first(cls, day: dt.date | None, info: ValidationInfo) -> dt.date | None:
        if day and "first" in info.data and day >= info.data["first"]:
            raise ValueError("is not before the first day")
        return day


class Topic(Record):
    key: Id | None = None  # stays the same when a new edition changes the name
    name: Text
    weight: tuple[Percent, Percent]  # lowest and highest share of the exam

    @field_validator("weight")
    @classmethod
    def _lowest_first(cls, weight: tuple[int, int]) -> tuple[int, int]:
        if weight[0] > weight[1]:
            raise ValueError("begins with the higher number")
        return weight


def middles(topics: Iterable[Topic]) -> float:
    """The sum of the middles of all weights: about 100, unless a topic is missing."""
    return sum(sum(topic.weight) / 2 for topic in topics)


class Part(Record):
    """A section with a day of its own, such as AUD."""

    name: Text
    group: Text | None = None
    multiple_choice: Count | None = None
    simulations: Count | None = None


class PastExam(Record):
    day: dt.date
    questions: Count
    parts: Count


class QuestionFiles(Record):
    questions: Link
    solutions: Link


class Reading(Record):
    """A chapter of a book or a study note, with the outcomes it is assigned for."""

    book: Id | None = None
    chapter: int | Text | None = None
    sections: Text | None = None  # "all", or for example "2-3, 5-7"
    without: tuple[Text, ...] = Field((), alias="except")
    until: Text | None = None  # the reading ends before this heading
    note: Text | None = None
    title: Text | None = None
    background: bool = False
    outcomes: Annotated[tuple[Outcome, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _chapter_or_note(self) -> Reading:
        given = {name for name in ("book", "chapter", "sections", "note", "title") if getattr(self, name) is not None}
        if given not in ({"book", "chapter", "sections"}, {"note", "title"}):
            raise ValueError("needs book, chapter and sections, or note and title")
        return self


class Scope(Record):
    note: Text | None = None
    books: dict[Id, Text]
    readings: tuple[Reading, ...]

    @field_validator("readings")
    @classmethod
    def _books_are_listed(cls, readings: tuple[Reading, ...], info: ValidationInfo) -> tuple[Reading, ...]:
        if unknown := {r.book for r in readings if r.book} - set(info.data.get("books", ())):
            raise ValueError(f"name books that are not listed: {', '.join(sorted(unknown))}")
        return readings


class Profile(Record):
    """An exam to study for. Only its name is needed. What isn't known stays empty."""

    id: Id
    choice: ExamChoice
    name: Text
    source: WebAddress | None = None
    level: Literal[1, 2, 3] | None = None
    kinds: tuple[QuestionKind, ...] = ()
    questions: Count | None = None
    choices: Literal[3, 4, 5] | None = None
    cases: Count | None = None
    written_sets: Count | None = None
    minutes: Count | None = None
    points: Count | None = None
    topics: tuple[Topic, ...] = ()
    parts: tuple[Part, ...] = ()
    pathways: tuple[Text, ...] = ()
    sittings: tuple[Sitting, ...] = ()

    @field_validator("sittings")
    @classmethod
    def _in_order(cls, sittings: tuple[Sitting, ...], info: ValidationInfo) -> tuple[Sitting, ...]:
        parts = [part.name for part in info.data.get("parts", ())]
        if unknown := {name for s in sittings for name in s.parts} - set(parts):
            raise ValueError(f"name sections that are not listed: {', '.join(sorted(unknown))}")
        for part in parts or [None]:
            days = [s for s in sittings if not s.parts or part in s.parts]
            for before, after in pairwise(days):
                if before.last >= after.first:
                    raise ValueError(f"are not in order at {after.first}")
        return sittings


class PreparedProfile(Profile):
    """An exam that comes with the app. Its facts were read on official pages. What wasn't found there is named."""

    format: Literal["exam-profile-1"]
    choice: Literal["soa-p", "soa-fm", "soa-inv-101", "cpa", "cfa"]
    edition: Text
    source: Link
    checked_on: dt.date
    calendar: Link | None = None
    sittings_note: Text | None = None
    variant: Text | None = None
    past_exams: tuple[PastExam, ...] = ()
    question_files: QuestionFiles | None = None
    scope: Scope | None = None
    to_confirm: tuple[Text, ...]

    @field_validator("topics")
    @classmethod
    def _none_is_missing(cls, topics: tuple[Topic, ...]) -> tuple[Topic, ...]:
        if topics and abs(middles(topics) - 100) > 3:
            raise ValueError(f"the middles of the weights add up to {middles(topics):g} instead of about 100")
        return topics

    @field_validator("to_confirm")
    @classmethod
    def _names_what_is_unknown(cls, named: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        unknown = {fact for fact in ("minutes", "topics") if fact in info.data and not info.data[fact]}
        if {"choices", "case"} & set(info.data.get("kinds", ())) and info.data.get("choices", 0) is None:
            unknown.add("choices")
        if any(s.register_until is None and not s.closed for s in info.data.get("sittings", ())):
            unknown.add("registration deadline")
        if unnamed := unknown - set(named):
            raise ValueError(f"should name what is unknown: {', '.join(sorted(unnamed))}")
        return named


class BrokenProfile(ValueError):
    """A file in `profiles/` can't be used."""


def load_profiles(folder: Path) -> dict[str, PreparedProfile]:
    """All prepared exams by their ID. One wrong fact stops the app: a plan built on it would be worse."""
    found = {}
    for file in sorted(folder.glob("*.json")):
        try:
            profile = read(PreparedProfile, json.loads(file.read_bytes()))
        except ValueError as e:
            raise BrokenProfile(f"{file.name}: {e}") from e
        if profile.id != file.stem:
            raise BrokenProfile(f"{file.name}: id: is {profile.id}, but should be the name of the file")
        found[profile.id] = profile
    return found
