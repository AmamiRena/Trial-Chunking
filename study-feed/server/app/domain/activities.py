"""What you do in a session."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from .records import Id, Record, Text


class Activity(Record):
    """One thing to do. You can see beforehand how long it takes, and afterwards that it is finished."""

    id: Id
    do: Literal["read", "explain", "calculate", "compare", "write", "make", "review"]
    task: Text
    done_when: Text
    minutes: Annotated[int, Field(ge=1)]
    effort: Literal["light", "hard"]
