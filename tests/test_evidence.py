"""Where blocks come from, their ids, their places in the topic files, and finding them again in another version."""

import json
import random
import re

import pytest
from typer.testing import CliRunner

from doc2topics.cli import app
from doc2topics.config import Config
from doc2topics.evidence import Location, Source, align, identify, match_blocks
from doc2topics.ir import Block, Topic
from doc2topics.pipeline import convert
from doc2topics.publish import resolve_export
from doc2topics.render.index import write_output
from doc2topics.render.markdown import render_topic

# other scripts, the same paragraph and heading twice, formulas, a table with white space to tidy
TEXT = r"""# 债券 Bonds

价格与收益率成反比。   Prices of Café Zoë's bonds fell by 5 %.

## Example

A bond pays 5%.

$$
P = \sum_{t=1}^{n} \frac{C}{(1+y)^t}
$$

- Größe
- Laufzeit

## Example

A loan pays 5% unless it defaults.

| Rating | Yield |
|:-------|------:|
| AA     | 3 %   |

A bond pays 5%.

# Loans

A bond pays 5%.
"""
WHOLE = {"min_tokens": 0, "split_level": 1}
SMALL = {"min_tokens": 0, "split_level": 2, "max_tokens": 40}


@pytest.fixture
def book(tmp_path):
    """convert(text, out, chunking) -> the export"""

    def run(text, out="out", chunking=WHOLE, name="book.md"):
        src = tmp_path / name
        src.write_bytes(text.encode())
        convert(src, tmp_path / out, Config.load(None, chunking=chunking))
        return resolve_export(tmp_path / out)

    return run


def shown(export, block_id, part="text"):
    """What the topic files say where the record points to."""
    r = export.blocks()[block_id]
    return [(export.root / s["file"]).read_bytes()[s["start"] : s["end"]].decode() for s in r["spans"] if s["part"] == part]


def by_text(export, text):
    return [i for i, r in export.blocks().items() if r["text"] == text]


# -- ids


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_the_same_run_gives_the_same_export_and_another_split_the_same_blocks(book, newline):
    text = TEXT.replace("\n", newline)
    first, again = book(text), book(text, "again")
    assert first.manifest["export_id"] == again.manifest["export_id"]
    assert (first.root / "blocks.jsonl").read_bytes() == (again.root / "blocks.jsonl").read_bytes()

    small = book(text, "small", SMALL)
    assert len(small.manifest["topics"]) > len(first.manifest["topics"])
    a, b = first.blocks(), small.blocks()
    assert list(a) == list(b) and len(a) == 12
    for i in a:
        assert {k: v for k, v in a[i].items() if k != "spans"} == {k: v for k, v in b[i].items() if k != "spans"}
    assert [m.status for m in match_blocks(list(a.values()), list(b.values()))] == ["same"] * 12


def test_ids_depend_on_the_source_not_on_its_name_or_the_cleaning(book):
    ids = set(book(TEXT).blocks())
    assert ids == set(book(TEXT, "renamed", name="other name.md").blocks())
    assert not ids & set(book(TEXT + "\nOne more line.\n", "changed").blocks())


def test_equal_words_on_a_page_have_different_ids():
    def ids(*places):
        blocks = [Block("text", "Note.", source=Source("text", "Note.", locations=p)) for p in places]
        identify(blocks, "0" * 64)
        return [b.source.id for b in blocks]

    page, box = (Location(3),), (Location(3, (72.0, 100.0, 200.0, 112.0)),)
    first = ids(page, page, box, (), ())
    assert len(set(first)) == 5 and first == ids(page, page, box, (), ())
    assert ids(box)[0] == first[2] and ids(page)[0] == first[0]  # what is read around it doesn't matter


# -- places


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("chunking", [WHOLE, SMALL])
def test_spans_are_exactly_what_was_written(book, chunking, newline):
    export = book("Before any heading.\n\n".replace("\n", newline) + TEXT.replace("\n", newline), chunking=chunking)
    records = export.blocks()
    for topic in export.manifest["topics"]:
        data = (export.root / topic["file"]).read_bytes()
        rest, end = b"", 0
        spans = [(s, records[i]) for i in topic["blocks"] for s in records[i]["spans"]]
        for s, r in spans:
            assert s["file"] == topic["file"] and s["start"] >= end  # in order, none inside another
            assert data[s["start"] : s["end"]] == r[s["part"]].encode() and s["source"] == [0, len(r["original"].encode())]
            rest, end = rest + data[end : s["start"]], s["end"]
        head, _, added = (rest + data[end:]).decode().rpartition("---\n")
        assert head.startswith("---\nid: ")
        title = f"# {topic['title']}" if records[topic["blocks"][0]]["kind"] != "heading" else ""
        assert set(added.removeprefix(f"\n{title}")) <= set("# \n")  # nothing else was added
    assert [r["text"] for r in records.values()].count("A bond pays 5%.") == 3


def test_records_say_what_stood_in_the_source_and_where(book):
    lines = TEXT.split("\n")
    records = list(book(TEXT.replace("\n", "\r\n")).blocks().values())
    for r in records:
        (place,) = r["locations"]
        first, last = place["lines"]
        assert (place["artifact"], place["derived"], r["origin"]) == ("book.md", False, "source")
        assert r["original"] == "\n".join(lines[first - 1 : last])
    table = next(r for r in records if r["kind"] == "table")
    assert table["original"].splitlines()[1] == "|:-------|------:|" and table["text"].splitlines()[1] == "| :--- | ---: |"
    assert [r["level"] for r in records if r["kind"] == "heading"] == [1, 2, 2, 1]


def test_what_a_model_wrote_is_told_apart(tmp_path):
    picture = Block("picture", "", asset="assets/fig-0001.png", caption="Yield  curve", description="A rising line.")
    table = Block("table", "| a |\n|---|\n| 1 |", caption="Table 1: Rates")
    label = Block("heading", "Key rates:", level=2)
    label.kind, label.md = "text", "**Key rates:**"  # what the splitter does with labels
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/fig-0001.png").touch()
    write_output([Topic("Rates", [], [picture, table, label])], tmp_path, {"title": "T"})
    p, t, b = map(json.loads, (tmp_path / "blocks.jsonl").read_text().splitlines())
    data = (tmp_path / "01-rates.md").read_bytes()

    def parts(r):
        return {s["part"]: (data[s["start"] : s["end"]].decode(), s["source"]) for s in r["spans"]}

    assert parts(p) == {"text": ("![Yield curve](assets/fig-0001.png)", None), "description": ("A rising line.", None)}
    assert parts(t) == {"text": ("| a |\n| --- |\n| 1 |", [0, 17]), "caption": ("Table 1: Rates", None)}
    assert (b["kind"], b["original_kind"], b["text"], b["original"]) == ("text", "heading", "**Key rates:**", "Key rates:")


@pytest.mark.parametrize("words", ["\n\n  indented", "", "a\n\n"])
def test_white_space_around_a_topic_does_not_shift_anything(words):
    odd, plain = Block("code", words), Block("text", "end")
    for blocks in ([odd], [odd, plain], [Block("heading", "T"), odd], [plain, odd]):
        data, spans = render_topic(Topic("T", [], blocks), "01")
        assert data.endswith(b"\n") and not data.endswith(b"\n\n")
        for s in spans:
            assert data[s.start : s.end].decode() in s.block.md and s.end > s.start


# -- citations


EXAMPLES = "# Rates\n\n## Example\n\nThe first one pays 3%.\n\n## Example\n\nThe second one pays 5% unless it defaults.\n"


def test_a_citation_still_leads_to_the_second_example(book, tmp_path):
    old = book(EXAMPLES)
    (cited,) = by_text(old, "The second one pays 5% unless it defaults.")
    second_heading = by_text(old, "Example")[1]

    new = book(EXAMPLES.replace("# Rates\n", "# Rates\n\n## Example\n\nA new one pays 4%.\n"))
    assert cited not in new.blocks() and new.root != old.root
    pinned = resolve_export(tmp_path / "out", old.manifest["export_id"])
    assert shown(pinned, cited) == ["The second one pays 5% unless it defaults."]
    assert shown(pinned, second_heading) == ["Example"]
    assert resolve_export(tmp_path / "out", "0" * 20) is None and resolve_export(tmp_path / "out", "../..") is None

    found = {old.blocks()[m.old]["text"]: m for m in match_blocks([*old.blocks().values()], [*new.blocks().values()])}
    assert shown(new, *found["The second one pays 5% unless it defaults."].new) == ["The second one pays 5% unless it defaults."]
    statuses = [(m.status, m.reason, len(m.new)) for m in match_blocks([*old.blocks().values()], [*new.blocks().values()])]
    # Rates, Example, first, Example, second: of three equal headings only the one between two known blocks is certain
    assert statuses == [("same", "", 1), ("review", "duplicate", 2), ("same", "", 1), ("same", "", 1), ("same", "", 1)]


def matches(old, new):
    """[(status, reason, positions in new)] for texts, or (kind, text)."""

    def records(items):
        items = [("text", i) if isinstance(i, str) else i for i in items]
        return [{"block_id": f"{kind}{n}{text}", "kind": kind, "text": text, "original": text, "original_kind": kind} for n, (kind, text) in enumerate(items)]

    new = records(new)
    where = {r["block_id"]: n for n, r in enumerate(new)}
    old = [r | {"block_id": "old " + r["block_id"]} for r in records(old)]
    return [(m.status, m.reason, [where[i] for i in m.new]) for m in match_blocks(old, new)]


@pytest.mark.parametrize(
    "before, after",
    [
        ("The coupon is 5%.", "The coupon is 0.5%."),
        ("It pays unless the issuer defaults.", "It pays the issuer defaults."),
        ("Spreads do not widen.", "Spreads do widen."),
        ("The loss is -3 USD.", "The loss is 3 USD."),
        ("The loss is 3 USD.", "The loss is 3 EUR."),
        (("formula", "$$\nP = C + F\n$$"), ("formula", "$$\nP = C - F\n$$")),
        (("formula", "$$\na b\n$$"), ("formula", "$$\nab\n$$")),
        (("code", "if x:\n    y"), ("code", "if x:\ny")),
        ("CPR rises.", "cpr rises."),
        (("text", "Risk"), ("heading", "Risk")),
    ],
)
def test_no_changed_passage_is_ever_matched(before, after):
    found = matches(["Before.", before, "After."], ["Before.", after, "After."])
    assert [found[0][0], found[2][0]] == ["same", "same"]
    assert found[1][0] in ("review", "gone")


def test_only_spacing_and_line_ends_do_not_count():
    old = ["One  two\r\nthree", ("list", "- a\r\n- b"), ("table", "| a  |"), "x"]
    new = ["One two three", ("list", "- a\n- b"), ("table", "| a |"), "x"]
    assert [m[0] for m in matches(old, new)] == ["same", "same", "review", "same"]


def test_what_is_open_is_said_and_why():
    assert matches(["A", "note", "B"], ["A", "note", "note", "B"])[1] == ("review", "duplicate", [1, 2])
    assert matches(["A", "note", "B", "note", "C"], ["A", "note", "B", "C", "note"])[3] == ("review", "duplicate", [4])
    assert matches(["A", "B", "C", "D"], ["B", "C", "D", "A"]) == [("review", "moved", [3])] + [("same", "", [n]) for n in range(3)]
    assert matches(["A", "The price falls by 5% here.", "B"], ["A", "Another matter.", "The price falls by 0.5% here.", "B"])[1] == ("review", "changed", [2])
    assert matches(["A", "It is gone.", "B"], ["A", "B"])[1] == ("gone", "", [])
    assert matches(["note", "note"], ["note", "note"]) == [("same", "", [0]), ("same", "", [1])]  # nothing changed at all
    assert matches([], ["A"]) == [] and matches(["A"], []) == [("gone", "", [])]


def test_a_formula_that_is_displayed_in_another_way_is_reviewed(book):
    records = [*book(TEXT).blocks().values()]
    repaired = [r | {"text": "$$\nP = C\n$$"} if r["kind"] == "formula" else r for r in records]
    found = [m for m in match_blocks(records, repaired) if m.status != "same"]
    assert [(m.status, m.reason, m.new) for m in found] == [("review", "shown_differently", (found[0].old,))]


def test_alignment_keeps_order_and_content():
    rnd = random.Random(5)
    for _ in range(400):
        old = [rnd.randrange(8) for _ in range(rnd.randrange(12))]
        new = [x for x in old if rnd.random() < 0.8]
        for _ in range(rnd.randrange(3)):
            new.insert(rnd.randrange(len(new) + 1), rnd.randrange(8))
        same, moved = align(old, new)
        pairs = sorted(same.items())
        assert all(old[i] == new[j] for i, j in [*pairs, *moved.items()])
        assert [j for _, j in pairs] == sorted({j for _, j in pairs}) and not same.keys() & moved.keys()
        for i, x in enumerate(old):  # what occurs once in both is never lost
            if old.count(x) == new.count(x) == 1:
                assert i in same or i in moved


def test_large_documents_are_matched_quickly():
    old = [f"Paragraph {n} about bonds and loans." for n in range(3000)]
    new = [f"Paragraph {n} about bonds, loans and swaps." if 500 < n < 2500 else t for n, t in enumerate(old)]
    found = matches(old, new)
    assert [m[0] for m in found].count("same") == 1001


def test_command_line_lists_what_has_to_be_looked_at(book, tmp_path):
    old = book(EXAMPLES).manifest["export_id"]
    book(EXAMPLES.replace("5%", "0.5%"))
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["matches", str(out), old, "-o", str(tmp_path / "matches.json")])
    assert result.exit_code == 0, result.output
    assert "4 of 5 blocks are unchanged" in result.output and re.search(r"changed.*second one pays 5%", result.output)
    found = json.loads((tmp_path / "matches.json").read_text())
    assert found["from"] == old and [m["status"] for m in found["matches"]] == ["same"] * 4 + ["review"]
    assert not list(out.rglob("matches.json"))  # suggestions are no part of a version
    unknown = CliRunner().invoke(app, ["matches", str(out), "0" * 20])
    assert unknown.exit_code == 1 and "no version" in unknown.output
