import json
from datetime import date

import pytest
from conftest import APP

from app.domain.profiles import BrokenProfile, PreparedProfile, Profile, load_profiles
from app.domain.records import Refused, read

FILES = sorted((APP / "profiles").glob("*.json"))
EDITIONS = pytest.mark.parametrize("file", FILES, ids=lambda file: file.stem)


def facts(name="soa-p-2027-03"):
    return json.loads((APP / f"profiles/{name}.json").read_text(encoding="utf-8"))


def refused(data, kind=PreparedProfile):
    with pytest.raises(Refused) as e:
        read(kind, data)
    return e.value.problems


def test_every_exam_of_the_first_screen_is_prepared(prepared):
    assert {p.choice for p in prepared.values()} == {"soa-p", "soa-fm", "soa-inv-101", "cpa", "cfa"}
    assert {p.level for p in prepared.values() if p.choice == "cfa"} == {1, 2, 3}


@EDITIONS
def test_facts_have_a_source_and_the_day_they_were_checked(file):
    data = json.loads(file.read_text(encoding="utf-8"))
    for field in ("source", "checked_on", "to_confirm"):
        assert refused({key: value for key, value in data.items() if key != field}) == {field: "is missing"}


@EDITIONS
def test_a_missing_topic_is_noticed(file):
    data = json.loads(file.read_text(encoding="utf-8"))
    for topic in data["topics"]:
        problems = refused(data | {"topics": [other for other in data["topics"] if other != topic]})
        assert problems.keys() == {"topics"} and "instead of about 100" in problems["topics"], topic["name"]


def test_the_readings_of_inv_101(prepared):
    readings = prepared["soa-inv-101-2027-03"].scope.readings
    required = [r for r in readings if not r.background]
    assert (len(readings), len(required)) == (41, 35)
    assert len({outcome for r in required for outcome in r.outcomes}) == 17
    (policy,) = [r for r in readings if r.without]
    assert (policy.book, policy.chapter, policy.sections, policy.without) == ("portfolio", 5, "2-8", ("6.3",))


@pytest.mark.parametrize(
    ("name", "changed", "field"),
    [
        ("soa-p-2027-03", {"minutes": None}, "to_confirm"),  # unknown, but not named
        ("soa-p-2027-03", {"choices": None}, "to_confirm"),
        ("soa-p-2027-03", {"topics": []}, "to_confirm"),
        ("soa-p-2027-03", {"choices": 6}, "choices"),
        ("soa-p-2027-03", {"kinds": ["riddle"]}, "kinds"),
        ("soa-p-2027-03", {"source": "a friend"}, "source"),
        ("soa-p-2027-03", {"choice": "own"}, "choice"),
        ("soa-p-2027-03", {"sittings": [{"first": "2027-03-12", "last": "2027-03-01"}]}, "sittings"),
        ("soa-p-2027-03", {"sittings": [{"first": "2027-03-01", "last": "2027-03-12"}]}, "to_confirm"),  # deadline?
        ("soa-p-2027-03", {"sittings": list(reversed(facts()["sittings"]))}, "sittings"),
        ("cpa-us-2027", {"parts": facts("cpa-us-2027")["parts"][1:]}, "sittings"),  # they name AUD
    ],
)
def test_wrong_facts_are_refused(name, changed, field):
    problems = refused(facts(name) | changed)
    assert {path.split(".")[0] for path in problems} == {field}


def test_another_exam_needs_only_a_name():
    data = {"id": "own-1", "choice": "own", "name": "Made-up Warehouse Exam"}
    assert read(Profile, data).topics == ()
    late = {"first": "2027-06-05", "last": "2027-06-05", "register_until": "2027-06-05"}
    assert refused(data | {"name": " ", "sittings": [late]}, Profile) == {
        "name": "is empty",
        "sittings.0.register_until": "is not before the first day",
    }


def test_a_broken_file_is_named(tmp_path):
    assert load_profiles(tmp_path) == {}
    file = tmp_path / "soa-p-2027-04.json"
    for content, problem in (
        ("{", "Expecting property name"),
        (json.dumps(facts() | {"checked_on": "yesterday"}), "checked_on: "),
        (json.dumps(facts()), "id: is soa-p-2027-03, but should be the name of the file"),
    ):
        file.write_text(content, encoding="utf-8")
        with pytest.raises(BrokenProfile, match=f"^soa-p-2027-04.json: {problem}"):
            load_profiles(tmp_path)


def test_dates_are_dates(prepared):
    first = prepared["soa-inv-101-2027-03"].sittings[0]
    assert (first.first, first.register_until) == (date(2027, 3, 19), date(2027, 2, 15))
