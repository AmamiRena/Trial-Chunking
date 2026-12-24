from datetime import date

import pytest

from app.domain.goals import check_goal, open_choices, read_goal, target_day
from app.domain.materials import Material
from app.domain.profiles import Profile
from app.domain.records import Refused, read


@pytest.fixture
def goals(choices):
    return {goal["id"]: goal for goal in choices["goals"]}


@pytest.fixture
def profiles(choices, prepared):
    return prepared | {own["id"]: read(Profile, own) for own in choices["own_profiles"]}


@pytest.fixture
def accept(choices, profiles):
    """Reads and checks a goal, as the app does before it stores one."""
    materials = {name: read(Material, {"id": name} | file) for name, file in choices["library"].items()}

    def accept(data):
        goal = read_goal(data)
        check_goal(goal, materials, profiles)
        return goal

    return accept


def test_every_goal_is_accepted(goals, accept, profiles):
    assert {goal["kind"] for goal in goals.values()} == {"exam", "book", "topic"}
    for data in goals.values():
        still_open = data.pop("still_open", [])  # what the app has to find out by itself
        assert open_choices(accept(data), profiles) == still_open, data["id"]


@pytest.mark.parametrize(
    ("goal", "changed", "field"),
    [
        ("g1", {"kind": "course"}, "kind"),
        ("g1", {"kind": None}, "kind"),
        ("g1", {"kind": ["exam"]}, "kind"),
        ("g1", {"choice": "soa-srm"}, "choice"),
        ("g1", {"profile": "soa-p-2027-03"}, "profile"),  # another exam
        ("g1", {"profile": "soa-inv-101-1999-03"}, "profile"),
        ("g1", {"materials": ["doc-9"]}, "materials"),
        ("g1", {"day": {"from": "calendar", "first": "2027-03-20"}}, "day"),
        ("g1", {"day": {"from": "somewhere", "first": "2027-03-19"}}, "day"),
        ("g1", {"day": {"from": "own", "date": "soon"}}, "day"),
        ("g1", {"part": "AUD"}, "part"),
        ("g1", {"pathway": "Private Markets"}, "pathway"),
        ("g2", {"basis": "model"}, "basis"),  # with files
        ("g2", {"basis": "model", "materials": [], "citations": ["made-up"]}, "citations"),
        ("g4", {"day": {"from": "calendar", "first": "2027-02-22"}}, "profile"),  # which level?
        ("g5", {"part": "AUD", "day": {"from": "calendar", "first": "2027-04-01"}}, "day"),  # not for AUD
        ("g5", {"day": {"from": "calendar", "first": "2027-07-12"}}, "day"),  # which section?
        ("g6", {"profile": None}, "profile"),  # another exam needs a name
        ("g7", {"profile": "soa-p-2027-03"}, "profile"),  # a book has none
        ("g7", {"materials": []}, "materials"),
        ("g7", {"spoiler_through_chapter": 0}, "spoiler_through_chapter"),
        ("g8", {"day": {"from": "calendar", "first": "2027-03-19"}}, "day"),
        ("g10", {"target": " "}, "target"),
    ],
)
def test_a_wrong_goal_is_refused_with_its_field(goals, accept, goal, changed, field):
    data = {key: value for key, value in goals[goal].items() if key != "still_open"} | changed
    with pytest.raises(Refused) as refused:
        accept(data)
    assert {name.split(".")[0] for name in refused.value.problems} == {field}
    assert str(refused.value).startswith(field)


def test_a_model_alone_is_enough_without_files(goals, accept):
    assert accept(goals["g2"] | {"basis": "model", "materials": []}).basis == "model"


def test_a_section_opens_its_own_periods(goals, accept, profiles):
    data = {key: value for key, value in goals["g5"].items() if key != "still_open"}
    goal = accept(data | {"part": "AUD", "day": {"from": "calendar", "first": "2027-07-12"}})
    assert open_choices(goal, profiles) == []


def test_the_day_to_work_towards(goals, accept, profiles):
    days = {}
    for name, data in goals.items():
        goal = accept({key: value for key, value in data.items() if key != "still_open"})
        days[name] = target_day(goal, profiles.get(data.get("profile")))
    assert {name: day for name, day in days.items() if day} == {
        "g1": date(2027, 3, 19),
        "g2": date(2027, 3, 1),
        "g3": date(2027, 2, 10),
        "g6": date(2027, 6, 5),
        "g9": date(2027, 1, 29),
    }
