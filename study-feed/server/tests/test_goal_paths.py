"""Goals as the screens make, change and delete them."""

from itertools import count

import pytest

PDF = b"%PDF-1.7 made up"
number = count(1)


def add(server, **choice):
    answer = server.post("/v1/goals", json={"id": f"g-{next(number)}"} | choice)
    assert answer.status_code == 201, answer.text
    return answer.json()


def change(server, page, status=200, **fields):
    """Changes fields of a goal, as a window does that shows this page."""
    command = {"revision": page["revision"]}
    command |= {name: fields.pop(name) for name in ("archived", "confirmed") if name in fields}
    answer = server.patch(f"/v1/goals/{page['goal']['id']}", json=command | {"fields": fields})
    assert answer.status_code == status, answer.text
    return answer.json()


def upload(server, name="book.pdf", content=PDF, **more):
    answer = server.post("/v1/materials", content=content, headers={"X-File-Name": name}, params=more)
    assert answer.status_code == 201, answer.text
    return answer.json()["file"]


def own_exam(server, **facts):
    answer = server.post("/v1/profiles", json={"id": f"own-{next(number)}", "name": "Warehouse Exam"} | facts)
    assert answer.status_code == 201, answer.text
    return answer.json()


# making one


@pytest.mark.parametrize(
    ("choice", "title", "still_open"),
    [
        ("soa-p", "SOA Exam P, Probability", []),
        ("soa-fm", "SOA Exam FM, Financial Mathematics", []),
        ("soa-inv-101", "SOA INV 101, Portfolio Management", []),
        ("cpa", "Uniform CPA Examination (United States)", ["section"]),
        ("cfa", "CFA", ["level", "curriculum year"]),
    ],
)
def test_one_click_makes_a_goal_of_a_prepared_exam(server, choice, title, still_open):
    page = add(server, kind="exam", choice=choice)
    assert (page["title"], page["open"], page["date"]) == (title, still_open, None)
    assert [goal["title"] for goal in server.get("/v1/goals").json()] == [title]


def test_another_exam_needs_its_name_only(server):
    exam = own_exam(server, name="Warehouse Exam")
    page = add(server, kind="exam", choice="own", profile=exam["id"])
    assert (page["title"], page["open"], page["topic_missing"]) == ("Warehouse Exam", [], False)


def test_a_topic_needs_one_sentence(server):
    assert add(server, kind="topic", target="Give a clear talk.")["title"] == "Give a clear talk."


def test_a_book_needs_its_file(server):
    file = upload(server, "Credit Risk.pdf")
    page = add(server, kind="book", materials=[file["id"]])
    assert page["title"] == "Credit Risk"
    assert [f["file"] for f in page["files"]] == ["Credit Risk.pdf"]


def test_the_same_command_twice_makes_one_goal(server):
    goal = {"id": "g-same", "kind": "exam", "choice": "soa-p"}
    first, second = (server.post("/v1/goals", json=goal) for _ in range(2))
    assert first.json() == second.json()
    assert len(server.get("/v1/goals").json()) == 1
    assert server.post("/v1/goals", json=goal | {"choice": "soa-fm"}).status_code == 422


@pytest.mark.parametrize(
    ("goal", "field"),
    [
        ({"kind": "exam", "choice": "soa-srm"}, "choice"),
        ({"kind": "exam", "choice": "own"}, "profile"),
        ({"kind": "topic", "target": " "}, "target"),
        ({"kind": "book", "materials": ["m-unknown"]}, "materials"),
        ({"kind": "person"}, "kind"),
    ],
)
def test_a_goal_that_cant_work_is_refused_with_its_field(server, goal, field):
    answer = server.post("/v1/goals", json={"id": "g-wrong"} | goal)
    assert answer.status_code == 422
    assert list(answer.json()["problems"]) == [field]
    assert server.get("/v1/goals").json() == []


# dates


def test_the_first_day_of_a_sitting_counts_until_you_enter_your_own(server):
    page = change(server, add(server, kind="exam", choice="soa-p"), day={"from": "calendar", "first": "2027-03-01"})
    sitting = {"first": "2027-03-01", "last": "2027-03-12", "register_until": "2027-02-02", "registration": "open"}
    assert page["date"] == {"day": "2027-03-01", "days_left": 67, "own": False, "sitting": sitting, "listed": True}
    page = change(server, page, day={"from": "own", "date": "2027-03-08"})
    assert (page["date"]["days_left"], page["date"]["own"], page["date"]["sitting"]) == (74, True, sitting)
    assert change(server, page, day=None)["date"] is None


def test_a_sitting_whose_registration_has_ended_can_still_be_chosen(server):
    page = add(server, kind="exam", choice="soa-p")
    assert [offer["registration"] for offer in page["offers"]] == ["closed", *["open"] * 5]
    page = change(server, page, day={"from": "calendar", "first": "2027-01-14"})
    assert (page["date"]["days_left"], page["date"]["sitting"]["registration"]) == (21, "closed")


def test_the_last_day_to_register_still_counts_and_what_is_over_is_not_offered(server, monkeypatch):
    page = add(server, kind="exam", choice="soa-inv-101")
    for today, offered in {
        "2027-02-15": ["open", "open", "open"],
        "2027-02-16": ["closed", "open", "open"],
        "2027-03-19": ["closed", "open", "open"],
        "2027-03-20": ["open", "open"],
    }.items():
        monkeypatch.setenv("STUDY_FEED_TODAY", today)
        page = server.get(f"/v1/goals/{page['goal']['id']}").json()
        assert [offer["registration"] for offer in page["offers"]] == offered, today


def test_each_section_offers_only_its_own_periods(server):
    page = add(server, kind="exam", choice="cpa")
    assert page["offers"] == []  # they depend on the section
    page = change(server, page, part="AUD")
    assert page["title"].endswith(" · AUD")
    assert [offer["first"] for offer in page["offers"]] == ["2027-01-01", "2027-07-12", "2027-10-01"]
    page = change(server, page, part="TCP")
    assert [offer["first"] for offer in page["offers"]] == ["2027-01-01", "2027-04-01", "2027-07-12", "2027-10-01"]


def test_a_date_that_another_section_doesnt_have_goes_and_that_is_said(server):
    page = change(server, add(server, kind="exam", choice="cpa"), part="TCP")
    page = change(server, page, day={"from": "calendar", "first": "2027-04-01"})
    page = change(server, page, part="AUD")
    assert page["date"] is None and "your date" in page["notice"]
    page = change(server, page, day={"from": "own", "date": "2027-05-05"})
    assert change(server, page, part="FAR")["date"]["day"] == "2027-05-05"  # your own date stays


def test_the_next_date_comes_first_in_the_list(server):
    for name, day in {"none": None, "over": "2026-12-01", "late": "2027-08-01", "soon": "2027-01-01"}.items():
        add(server, kind="topic", target=name, day=day and {"from": "own", "date": day})
    assert [goal["title"] for goal in server.get("/v1/goals").json()] == ["soon", "late", "none", "over"]


# editions


def test_while_the_edition_is_open_the_weights_are_only_an_example(server):
    page = add(server, kind="exam", choice="cfa")
    assert page["exam"] is None and page["offers"] == []
    assert page["example"]["id"] == "cfa-1-2027"
    assert [edition["id"] for edition in page["editions"]] == ["cfa-1-2027", "cfa-1-2026", "cfa-2", "cfa-3"]
    page = change(server, page, profile="cfa-1-2027")
    assert page["exam"]["id"] == "cfa-1-2027" and page["example"] is None


def test_another_edition_shows_what_it_changes_before_anything_changes(server):
    page = change(server, add(server, kind="exam", choice="cfa"), profile="cfa-1-2026")
    question = change(server, page, status=409, profile="cfa-1-2027")
    changes = {c["before"]["key"]: (c["before"], c["after"]) for c in question["changes"]}
    keys = ["ethics", "quant", "corporate", "equity", "derivatives", "alternatives", "portfolio"]
    assert list(changes) == keys
    assert [topic["weight"] for topic in changes["quant"]] == [[6, 9], [11, 14]]
    assert server.get(f"/v1/goals/{page['goal']['id']}").json() == page

    page = change(server, page, profile="cfa-1-2027", confirmed=True)
    assert page["goal"]["profile"] == "cfa-1-2027"


def test_another_level_is_another_exam_and_asks_nothing(server):
    page = change(server, add(server, kind="exam", choice="cfa"), profile="cfa-3")
    assert page["open"] == ["pathway"]
    page = change(server, page, pathway="Private Wealth", day={"from": "calendar", "first": "2027-08-11"})
    assert page["title"] == "CFA Level III · Private Wealth" and page["open"] == []
    page = change(server, page, profile="cfa-2")
    assert (page["goal"]["pathway"], page["date"]) == (None, None)
    assert page["notice"] == "CFA Level II doesn't have the pathway Private Wealth or your date. Please choose again."


# an exam from the form


FACTS = {
    "name": "Warehouse Exam",
    "source": "http://exam.example.org/rules",
    "kinds": ["choices"],
    "minutes": 90,
    "parts": [{"name": "A"}, {"name": "B"}],
    "topics": [{"name": "Storage", "weight": [40, 60]}],
    "sittings": [{"first": "2027-06-05", "last": "2027-06-05", "register_until": "2027-05-01"}],
}


def test_the_facts_of_another_exam_can_be_added_later(server):
    exam = own_exam(server)
    page = add(server, kind="exam", choice="own", profile=exam["id"])
    path = f"/v1/profiles/{exam['id']}"
    known = server.put(path, json={"seen": exam, "facts": FACTS}).json()
    page = server.get(f"/v1/goals/{page['goal']['id']}").json()
    assert (page["date"]["day"], page["date"]["sitting"]["register_until"]) == ("2027-06-05", "2027-05-01")
    assert page["open"] == ["section"] and page["topic_missing"]

    page = change(server, page, part="B")
    later = FACTS | {
        "parts": [{"name": "A"}],
        "topics": [*FACTS["topics"], {"name": "Safety", "weight": [45, 55]}],
        "sittings": [{"first": "2027-07-01", "last": "2027-07-01"}],
    }
    assert server.put(path, json={"seen": known, "facts": later}).status_code == 200
    page = server.get(f"/v1/goals/{page['goal']['id']}").json()
    assert (page["date"]["day"], page["goal"]["part"], page["topic_missing"]) == ("2027-07-01", None, False)


def test_facts_that_cant_be_right_are_refused_with_their_field(server):
    exam = own_exam(server)
    for wrong, field in [
        ({"name": ""}, "name"),
        ({"source": "javascript:alert(1)"}, "source"),
        ({"minutes": 0}, "minutes"),
        ({"topics": [{"name": "Storage", "weight": [60, 40]}]}, "topics.0.weight"),
        ({"sittings": [FACTS["sittings"][0] | {"register_until": "2027-06-05"}]}, "sittings.0.register_until"),
        ({"owner": "somebody"}, "owner"),
    ]:
        answer = server.put(f"/v1/profiles/{exam['id']}", json={"seen": exam, "facts": FACTS | wrong})
        assert (answer.status_code, list(answer.json()["problems"])) == (422, [field])
    assert server.post("/v1/profiles", json={"id": "soa-p-2027-03", "name": "x"}).status_code == 422


# changing one


def test_two_windows_cant_overwrite_each_other_unnoticed(server):
    page = add(server, kind="topic", target="Give a clear talk.")
    now = change(server, page, notes="from the first window")
    assert change(server, page, status=409, notes="from the second") == {"now": now}
    assert change(server, page, notes="from the first window") == now  # repeating a command changes nothing

    exam = own_exam(server)
    path, one, two = f"/v1/profiles/{exam['id']}", {"name": "One"}, {"name": "Two"}
    stored = server.put(path, json={"seen": exam, "facts": one}).json()
    answer = server.put(path, json={"seen": exam, "facts": two})
    assert (answer.status_code, answer.json()) == (409, {"now": stored})
    assert server.put(path, json={"seen": exam, "facts": one}).status_code == 200


def test_what_a_topic_holds_stays_as_you_ordered_it(server):
    page = add(server, kind="topic", target="Explain duration in three minutes.")
    step = {"do": "explain", "task": "Explain it to a friend", "done_when": "They say it back", "effort": "hard"}
    fields = {
        "signs": ["It takes three minutes", "One example is my own"],
        "steps": [step | {"id": "s-2", "minutes": 20}, step | {"id": "s-1", "minutes": 5, "done_on": "2026-12-24"}],
        "tries": [{"id": "t-1", "day": "2026-12-24", "met": ["It takes three minutes"], "remark": "too fast"}],
        "links": [{"id": "l-1", "name": "A talk", "address": "https://example.org/talk"}],
        "notes": "Bonds first.\n",
    }
    change(server, page, **fields)
    goal = server.get(f"/v1/goals/{page['goal']['id']}").json()["goal"]
    assert [s["id"] for s in goal["steps"]] == ["s-2", "s-1"]
    assert {name: goal[name] for name in fields if name != "steps"} == {n: v for n, v in fields.items() if n != "steps"}
    for wrong, field in [
        ({"links": [{"id": "l-1", "name": "x", "address": "javascript:alert(1)"}]}, "links.0.address"),
        ({"steps": [step | {"id": "s-1", "minutes": 0}]}, "steps.0.minutes"),
        ({"kind": "book"}, "kind"),
        ({"id": "g-other"}, "id"),
        ({"owner": "somebody"}, "owner"),
    ]:
        now = server.get(f"/v1/goals/{page['goal']['id']}").json()
        assert list(change(server, now, status=422, **wrong)["problems"]) == [field]


def test_rename_archive_and_bring_back(server):
    page = change(server, add(server, kind="exam", choice="soa-p"), name="My second try")
    assert page["title"] == "My second try"
    page = change(server, page, archived=True)
    assert server.get("/v1/goals").json()[0]["archived"]
    assert not change(server, page, archived=False)["archived"]
    assert change(server, server.get(f"/v1/goals/{page['goal']['id']}").json(), name=None)["title"].startswith("SOA")


# deleting one


def test_deleting_says_before_what_goes_and_what_stays(server, data):
    shared, single = upload(server, "shared.pdf"), upload(server, "single.pdf", PDF + b" 2")
    add(server, kind="book", materials=[shared["id"]])
    page = add(server, kind="topic", target="Talk", materials=[shared["id"], single["id"]])
    page = change(server, page, signs=["Three minutes"], notes="Mine")
    path = f"/v1/goals/{page['goal']['id']}"
    for _ in range(2):  # asking deletes nothing
        assert server.get(f"{path}/deletion").json() == {
            "goes": ["1 sign", "your notes", "the app's copy of “single.pdf” (1 KB)"],
            "stays": ["“shared.pdf”, because another goal uses it"],
        }
    assert server.delete(path).status_code == 204
    assert server.get(path).status_code == 404 and server.delete(path).status_code == 404
    assert [folder.name for folder in (data / "materials").iterdir()] == [shared["id"]]
    assert upload(server, "single.pdf", PDF + b" 2")["id"] == single["id"]  # it can be added again


def test_an_exam_from_the_form_goes_with_its_last_goal(server):
    exam = own_exam(server)
    first, second = (add(server, kind="exam", choice="own", profile=exam["id"]) for _ in range(2))
    path = "/v1/goals/{}".format
    assert server.get(path(first["goal"]["id"]) + "/deletion").json() == {"goes": [], "stays": []}
    server.delete(path(first["goal"]["id"]))
    assert exam in server.get("/v1/profiles").json()
    farewell = server.get(path(second["goal"]["id"]) + "/deletion").json()
    assert farewell["goes"] == ["the facts you entered about “Warehouse Exam”"]
    server.delete(path(second["goal"]["id"]))
    assert len(server.get("/v1/profiles").json()) == 8


def test_a_file_taken_from_its_only_goal_is_deleted(server, data):
    file = upload(server)
    page = add(server, kind="exam", choice="soa-p", materials=[file["id"]])
    assert (data / "materials" / file["id"] / "book.pdf").read_bytes() == PDF
    assert change(server, page, materials=[])["files"] == []
    assert list((data / "materials").iterdir()) == []
