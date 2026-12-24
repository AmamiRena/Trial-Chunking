"""What all records have in common: fixed fields, and refusals that name the field."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints, ValidationError


def _web_address(address: str) -> str:
    if not re.fullmatch(r"https?://[^\s/]\S*", address):  # nothing like javascript:, which a click would run
        raise ValueError("should be a web address, such as https://www.example.org")
    return address


Id = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=80)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
WebAddress = Annotated[str, StringConstraints(strip_whitespace=True), AfterValidator(_web_address)]


class Record(BaseModel):
    """Stays as it was made, and has no fields but its own."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Refused(ValueError):
    """Says what is wrong with which field, for the person who filled it in."""

    def __init__(self, problems: Mapping[str, str]):
        super().__init__("; ".join(f"{field}: {problem}" for field, problem in problems.items()))
        self.problems = dict(problems)


WORDING = {
    "missing": "is missing",
    "extra_forbidden": "doesn't belong here",
    "string_too_short": "is empty",
    "too_short": "is empty",
    "greater_than_equal": "should be at least {ge}",
    "less_than_equal": "should be at most {le}",
    "int_type": "should be a whole number",
    "int_parsing": "should be a whole number",
    "int_from_float": "should be a whole number",
    "date_type": "should be a date",
    "date_from_datetime_parsing": "should be a date",
    "union_tag_invalid": "is of no known kind",
    "union_tag_not_found": "is of no known kind",
}


def problems(errors: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """What Pydantic found, as one short sentence for each field."""
    found: dict[str, str] = {}
    for e in errors:
        problem = WORDING.get(e["type"], "").format(**e.get("ctx", {})) or e["msg"].removeprefix("Value error, ")
        found.setdefault(".".join(map(str, e["loc"])), problem)
    return found


def read[R: Record](kind: type[R], data: object) -> R:
    """Makes a record out of data that comes from outside, or refuses it."""
    try:
        return kind.model_validate(data)
    except ValidationError as e:
        raise Refused(problems(e.errors())) from e
