"""concepts.jsonl: every accepted term of a document with each place where it is named, whatever the map shows of it."""

import json
import shutil

import pytest
from test_relate import F, H, T, edges, graph, page, scanned, topic
from test_terms import tagged_graph

from doc2topics.config import Config, RelateConfig
from doc2topics.ir import Block, Topic
from doc2topics.pipeline import convert, relate_again
from doc2topics.publish import PublishError, resolve_export, validate_export
from doc2topics.relate.concepts import SYMBOL, Text, heading_terms, normalize_formula
from doc2topics.relate.inventory import collect_inventory


def inventory(topics, tags=None, **cfg):
    return {c.id: c for c in collect_inventory(topics, RelateConfig(**cfg), tags)}


def places(concept):
    """[(topic position, role, words)]"""
    return [(o.line.topic, o.role, o.surface) for o in concept.occurrences]


def whole(occurrence):
    return occurrence.field[slice(*occurrence.definition)]


# --- what is in it -----------------------------------------------------------------------------

def test_a_term_of_a_single_topic_and_one_of_nearly_every_topic_are_both_in():
    one = [topic("Summary", T("Convexity is defined as a measure of curvature. It is always positive."))]
    found = inventory(one)
    assert set(found) == {"convexity"} and graph(one)["concepts"] == []  # the map has no use for it
    (o,) = found["convexity"].occurrences
    assert (o.surface, o.method, o.weight, whole(o)) == ("Convexity", "prose", 0.75, "Convexity is defined as a measure of curvature.")

    many = [topic("Yield risk", T("Risk of yields.")), *(topic(f"Topic {n}", T("It depends on yield risk.")) for n in range(9))]
    assert len({where for where, *_ in places(inventory(many)["yield-risk"])}) == 10
    assert graph(many)["concepts"] == [] and not edges(graph(many), "prerequisite")


def test_every_kind_of_definition_has_its_place_and_all_of_its_words():
    topics = [
        topic("1.2 The Bond Yield", T("- **Credit Spread** : The extra yield of\ta risky bond, " + "and so on, " * 30 + "in short.")),
        topic("Prepayment", F(r"C P R = 1 - ( 1 - S M M ) ^ { 1 2 }"), T("The Conditional Prepayment Rate (CPR) is used. See above.")),
        topic("Ratios", T("Net Debt = Debt - Cash\nIt matters. The payout ratio is defined as dividends over earnings. Nothing else.")),
    ]
    found = inventory(topics)
    defined = {(c.label, o.method): (o.surface, whole(o)) for c in found.values() for o in c.definitions}
    assert defined.pop(("Credit Spread", "label"))[1] == topics[0].blocks[1].md[2:]  # not cut like the evidence on the map
    assert defined == {
        ("Bond Yield", "heading"): ("Bond Yield", "1.2 The Bond Yield"),
        ("Conditional Prepayment Rate", "formula"): ("C P R", topics[1].blocks[1].md),
        ("Conditional Prepayment Rate", "abbreviation"): ("Conditional Prepayment Rate", "Conditional Prepayment Rate (CPR)"),
        ("Prepayment", "heading"): ("Prepayment", "Prepayment"),
        ("Net Debt", "formula"): ("Net Debt", "Net Debt = Debt - Cash"),
        ("Ratios", "heading"): ("Ratios", "Ratios"),
        ("payout ratio", "prose"): ("payout ratio", "The payout ratio is defined as dividends over earnings."),
    }
    assert found["conditional-prepayment-rate"].aliases == {"Conditional Prepayment Rate", "CPR"}
    assert {o.role for o in found["bond-yield"].definitions} == {"heading"}  # it names a section, which is less than a definition


def test_the_longest_name_counts_and_is_not_also_the_shorter_one():
    use = topic("Use", T(""))
    use.blocks[1].md = "Modified\t Duration falls. Durations rise. A modified, duration-like figure."
    found = inventory([topic("Duration"), topic("Modified duration"), use])
    assert places(found["modified-duration"]) == [(1, "heading", "Modified duration"), (2, "mention", "Modified\t Duration")]
    assert places(found["duration"]) == [(0, "heading", "Duration"), (2, "mention", "Durations"), (2, "mention", "duration")]


def test_names_from_the_settings_count_without_a_definition():
    topics = [topic("Pools", T("A WAC of 5% is high.")), topic("Rates", T("The Weighted Average Coupon fell. A wac is no abbreviation."))]
    found = inventory(topics, aliases={"weighted average coupon": ["WAC"], "never named": []})
    assert places(found.pop("weighted-average-coupon")) == [(0, "mention", "WAC"), (1, "mention", "Weighted Average Coupon")]
    assert found.keys() == {"pools", "rates"}
    assert inventory(topics, ignore=["pool", "Rates"]) == {}


def test_accepted_definitions_only():
    topics = [topic("Bond Yield", T("Convexity is defined as curvature.")), topic("Use", T("Convexity and bond yield matter."))]
    assert set(inventory(topics, confidence={"prose": 0}, ignore=["use"])) == {"bond-yield"}


def test_an_abbreviation_with_two_meanings_belongs_to_its_section():
    market, clinic = ["1 Markets"], ["2 Clinics"]
    topics = [
        topic("Prepayment", T("The Conditional Prepayment Rate (CPR) measures speed."), path=market),
        topic("Pools", T("A high CPR hurts."), path=market),
        topic("Records", T("The Common Patient Record (CPR) is shared."), path=clinic),
        topic("Training", T("Everyone should read the CPR."), path=clinic),
        topic("Index", T("CPR"), path=[]),
    ]
    found = inventory(topics)
    rate, patient = found["conditional-prepayment-rate"], found["common-patient-record"]
    assert rate.aliases & patient.aliases == {"CPR"}
    assert {*rate.used} == {0, 1} and {*patient.used} == {2, 3}
    ((_, _, last),) = [p for p in places(rate) if p[0] == 4]  # here it can be either
    assert last == "CPR" and [o.alternatives for o in rate.occurrences if o.line.topic == 4] == [(patient,)]
    g = graph(topics)
    assert edges(g, "prerequisite") == {
        ("02", "prerequisite", "01"): ["conditional-prepayment-rate"],
        ("04", "prerequisite", "03"): ["common-patient-record"],
    }

    chosen = inventory(topics, aliases={"Common Patient Record": ["CPR"]})  # the settings know better
    assert {*chosen["common-patient-record"].used} == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("first, second, same", [
    ("Single Monthly Mortality", "single month mortality", True),
    ("Principal Components Analysis", "Principle Components Analysis", True),
    ("maximum increasing subsequence sum", "max increasing subsequence sum", True),
    ("limited partnerships", "limited partners", False),
    ("Uniform Mortgage-Backed Security", "Universal Mortgage-Backed Security", False),
])
def test_long_forms_that_only_differ_in_spelling_are_one_term(first, second, same):
    short = "".join(w[0] for w in first.replace("-", " ").split()).upper()
    found = inventory([topic("Opening words", T(f"The {first} ({short}) rose.")), topic("More words", T(f"A {second} ({short}) fell."))])
    senses = [c for c in found.values() if short in c.aliases]
    assert len(senses) == (1 if same else 2)
    assert not same or senses[0].aliases == {first, second, short} and len(senses[0].defined) == 2


def test_a_symbol_means_something_in_its_section_only():
    bond, option = topic("Bond price", F("P = C + F"), path=["1 Bonds"]), topic("Options", F(r"P = K e ^ { - r T }"), path=["2 Options"])
    inside = topic("Convexity", T(r"The price $P$ falls. The P&L does not. It costs $5 or $P^*$ more."), path=["1 Bonds", "Bond price"])
    beside = topic("Futures", T("Here $P$ is not explained."), path=["3 Futures"])
    found = inventory([bond, inside, option, beside])
    symbols = {c.id: c for c in found.values() if c.kind == "symbol"}
    assert {i: (c.label, c.scope) for i, c in symbols.items()} == {
        "p-in-bond-price": ("P", ("1 Bonds", "Bond price")),
        "p-in-options": ("P", ("2 Options", "Options")),
    }
    assert places(symbols["p-in-bond-price"]) == [(0, "definition", "P"), (1, "mention", "P"), (1, "mention", "P")]
    assert places(symbols["p-in-options"]) == [(2, "definition", "P")]
    assert whole(symbols["p-in-options"].definitions[0]) == option.blocks[1].md
    assert not {c["id"] for c in graph([bond, inside, option, beside])["concepts"]} & symbols.keys()


def test_all_parts_of_a_long_section_share_its_symbols():
    parts = [Topic("Merton", [], [H("Merton"), F(r"d _ { 1 } = a / b")]), Topic("Merton (part 2)", [], [F(r"N ( d_1 )"), F(r"E ( d _ 2 )")])]
    (d,) = [c for c in inventory(parts).values() if c.kind == "symbol"]
    assert (d.label, places(d)) == ("d_1", [(0, "definition", "d _ { 1 }"), (1, "mention", "d_1")])


@pytest.mark.parametrize("latex, symbols", [
    (r"\sigma _ { i } ^ 2 + \text{Net} \frac { a } { B }", [r"\sigma _ { i }", "a", "B"]),
    ("P&L + CPR", ["P", "L"]),
    (r"\frac{x}{y_{it}}", ["x", "y_{it}"]),
])
def test_what_is_a_symbol(latex, symbols):
    assert [m[0].strip() for m in SYMBOL.finditer(normalize_formula(latex))] == symbols


def test_commands_of_a_formula_name_nothing():
    matrix = F(r"\left ( \begin{array} { c } 1 \end{array} \right ) \times \text{Tax Rate}")
    found = inventory([topic("Arrays"), topic("Left"), topic("Tax rate"), topic("Example", matrix)])
    assert {i: len(c.occurrences) for i, c in found.items()} == {"arrays": 1, "left": 1, "tax-rate": 2}


def test_a_tagged_term_is_only_named():
    topics = [
        topic("Opening", T("The terminal value matters here.")),
        topic("Estimating terminal value", T("Analysts disagree about it.")),
        *(topic(f"Closing {n}", T("A high terminal value is suspicious.")) for n in "abcdef"),
    ]
    found = inventory(topics, ["terminal value"] * 3)["terminal-value"]
    assert {o.role for o in found.occurrences} == {"mention"} and not found.definitions  # nobody says what it is
    assert (found.home.line.topic, found.home.role, found.home.surface) == (1, "mention", "terminal value")
    assert len(found.used) == 7 and tagged_graph(topics, ["terminal value"] * 3)["concepts"] == []  # the ceiling is one of the map

    spread = [topic(t, T("Excess returns appear.")) for t in ("One", "Two", "Three")]
    found = inventory(spread, ["excess returns"] * 3)["excess-returns"]
    assert len(found.used) == 3 and found.home is None
    assert "terminal-value" not in inventory(topics, ["terminal value"] * 2)

    defined = [*topics[:2], topic("Meaning", T("Terminal value is defined as the value at the end."))]
    found = inventory(defined, ["terminal value"] * 3)["terminal-value"]
    assert found.home is None and set(found.defined) == {2}  # a real definition is better than a guess


def test_words_of_a_model_are_no_words_of_the_author():
    picture = Block("picture", "", caption="Figure 1: Effective duration (ED)", asset="a.png", description="Key rate duration is defined as a slope. Skew Index (SI)")
    found = inventory([topic("Charts", T("Effective duration and key rate duration."), picture), topic("More charts", T("Key rate duration, SI."))])
    assert set(found) == {"charts", "effective-duration"}
    assert [(o.line.part, o.surface) for o in found["effective-duration"].occurrences] == [("text", "Effective duration"), ("caption", "Effective duration"), ("caption", "ED")]


# --- positions ---------------------------------------------------------------------------------

def test_text_keeps_the_place_of_every_character():
    text = Text("  * 2.1 The  Net\tDebt (ND) & more ")
    (term,) = heading_terms(Text("2.1 The Net Debt (ND)"))
    assert (term, term.place) == ("Net Debt", (8, 16))
    part = text.strip(" *")[4:]
    assert (part[:3], part[:3].place) == ("The", (8, 11)) and Text("  ").strip() == ""
    formula = normalize_formula(r"N e t \, P r o c e e d s = \text{Par Value} - C P R")
    assert formula == "Net Proceeds = Par Value - CPR"
    assert [formula[a:b].place for a, b in ((0, 12), (15, 24), (27, 30))] == [(0, 24), (33, 42), (46, 51)]


def test_places_are_bytes_of_the_published_records(tmp_path, monkeypatch):
    words = [
        page("heading", "Überblick – Duration", level=1),
        page("text", "Für Käufer: “Convexity” is new.\n\nConvexity is defined as the 2nd derivative ÷ price — a curvature. Größe zählt.", 1),
        page("heading", "Prepayment", 2, level=1),
        page("formula", "$$\nC P R = 1 - ( 1 - S M M ) ^ { 1 2 }\n$$", 2),
        page("table", "| Größe | Convexity |\n|---|---|\n| hoch | CPR |", 2, caption="Table 1: Übersicht der Convexity"),
    ]
    out = scanned(tmp_path, monkeypatch, words)
    export = resolve_export(out)
    blocks, concepts = export.blocks(), export.concepts()
    found = [(c["id"], o) for c in concepts.values() for o in c["occurrences"]]
    for _, o in found:
        assert blocks[o["block_id"]][o["part"]].encode()[o["start"] : o["end"]].decode() == o["surface"]
    assert [(o["part"], o["role"], o["surface"]) for i, o in found if i == "convexity"] == [
        ("text", "mention", "Convexity"), ("text", "definition", "Convexity"), ("text", "mention", "Convexity"), ("caption", "mention", "Convexity"),
    ]
    (definition,) = [o for i, o in found if i == "convexity" and o["role"] == "definition"]
    a, b = definition["definition"]
    assert blocks[definition["block_id"]]["text"].encode()[a:b].decode() == "Convexity is defined as the 2nd derivative ÷ price — a curvature."
    assert (definition["method"], definition["confidence"]) == ("prose", 0.75)

    file = {s["file"]: s for s in blocks[definition["block_id"]]["spans"]}["01-uberblick-duration.md"]  # and so of the topic file
    assert (out / "01-uberblick-duration.md").read_bytes()[file["start"] + definition["start"] :].startswith(b"Convexity is defined")
    topics = {n["key"] for n in export.graph["nodes"]}
    assert {o["topic"] for _, o in found} <= topics and {c["id"] for c in export.graph["concepts"]} <= concepts.keys()


# --- the published file ------------------------------------------------------------------------

DOC = """# Bonds

## 1.1 Duration

Duration is defined as price sensitivity.

Modified Duration = Duration / yield

## 1.2 Use

Hedgers use duration. The Conditional Prepayment Rate (CPR) is not a duration.
"""


@pytest.fixture
def book(tmp_path):
    (tmp_path / "bonds.md").write_text(DOC)
    convert(tmp_path / "bonds.md", tmp_path / "out", Config.load(None, chunking={"min_tokens": 0}))
    return tmp_path / "out"


def test_the_inventory_is_part_of_the_export_and_can_be_switched_off(book, tmp_path):
    export = resolve_export(book)
    assert "concepts.jsonl" in export.files and (book / "concepts.jsonl").read_bytes() == (export.root / "concepts.jsonl").read_bytes()
    assert set(export.concepts()) == {"duration", "bonds", "modified-duration", "conditional-prepayment-rate"}
    before = (book / "concepts.jsonl").read_bytes()
    relate_again(book, Config())
    assert (book / "concepts.jsonl").read_bytes() == before and resolve_export(book).manifest["export_id"] == export.manifest["export_id"]

    for off in ({"concepts": False}, {"enabled": False}):
        convert(tmp_path / "bonds.md", book, Config.load(None, chunking={"min_tokens": 0}, relate=off))
        assert not (book / "concepts.jsonl").exists() and resolve_export(book).concepts() == {}
    assert not (book / "graph.json").exists()


def test_a_stored_inventory_comes_back_with_the_map(book, tmp_path, monkeypatch):
    before = {name: (book / name).read_bytes() for name in ("concepts.jsonl", "graph.json")}
    shutil.rmtree(book / ".revisions")
    for name in ("current.json", *before):
        (book / name).unlink()
    monkeypatch.setattr("doc2topics.pipeline.write_graph", None)  # not needed again
    convert(tmp_path / "bonds.md", book, Config.load(None, chunking={"min_tokens": 0}))
    assert {name: (book / name).read_bytes() for name in before} == before


def change(record, **new):
    return lambda text: "".join(json.dumps(r | new if r["id"] == record else r, ensure_ascii=False) + "\n" for r in map(json.loads, text.splitlines()))


@pytest.mark.parametrize("damage, problem", [
    (change("duration", occurrences=[{"block_id": "nowhere", "part": "text", "start": 0, "end": 1, "surface": "D"}]), "doesn't fit the blocks"),
    (lambda text: text.replace('"surface": "Duration"', '"surface": "Durations"', 1), "doesn't fit the blocks"),
    (lambda text: text + text.splitlines()[0], "wrong or repeated id"),
    (change("duration", depends_on=["gone"]), "wrong or repeated id"),
    (change("duration", schema_version=99), "another version"),
    (lambda text: text[:-20], "unreadable"),
    (lambda text: "[]", "unreadable"),
])
def test_an_inventory_that_does_not_fit_is_not_published(book, tmp_path, damage, problem, monkeypatch):
    from doc2topics import pipeline

    real = pipeline._add_map

    def broken(stage, draft):
        real(stage, draft)
        file = draft / "concepts.jsonl"
        file.write_text(damage(file.read_text()))

    monkeypatch.setattr(pipeline, "_add_map", broken)
    before = resolve_export(book)
    with pytest.raises(PublishError, match=problem):
        relate_again(book, Config())
    assert resolve_export(book) == before == validate_export(before.root)
