import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from doc2topics import requirements_check
from doc2topics.cli import app
from doc2topics.config import ChunkingConfig, Config, RelateConfig
from doc2topics.evidence import Location, Source, identify
from doc2topics.ir import Block, Topic
from doc2topics.pipeline import convert, relate_again
from doc2topics.publish import PublishError, resolve_export
from doc2topics.relate import build_graph
from doc2topics.relate.concepts import expand_abbreviation, is_term, normalize_formula
from doc2topics.relate.graph import topic_keys
from doc2topics.relate.similar import pieces
from doc2topics.segment.semantic import split_oversized


def H(text, level=1):
    return Block(kind="heading", md=text, level=level)


def T(text):
    return Block(kind="text", md=text)


def F(latex):
    return Block(kind="formula", md=f"$$\n{latex}\n$$")


def topic(title, *blocks, path=()):
    return Topic(title=title, path=list(path), blocks=[H(title), *blocks])


def graph(topics, vectors=None, **cfg):
    entries = [{"id": f"{n:02}", "title": t.title, "path": t.path, "file": f"{n:02}.md"} for n, t in enumerate(topics, 1)]
    return build_graph(topics, {"title": "Doc", "source": "doc.md", "topics": entries}, RelateConfig(**cfg), vectors)


def edges(g, *types):
    """{(src id, type, dst id): via}"""
    ids = {n["key"]: n["id"] for n in g["nodes"]}
    return {(ids[e["src"]], e["type"], ids[e["dst"]]): e.get("via", []) for e in g["edges"] if e["type"] in types}


# --- structure ---------------------------------------------------------------------------------

def test_parent_is_nearest_ancestor_that_is_a_topic():
    g = graph([topic("1 Bonds"), topic("Covenants", path=["1 Bonds", "1.1 Merged away"]), topic("2 Loans")])
    assert edges(g, "parent") == {("02", "parent", "01"): []}
    assert set(edges(g, "next")) == {("01", "next", "02"), ("02", "next", "03")}


def test_split_parts_are_chained():
    long = Topic(title="Long", path=["A"], blocks=[T(" ".join(["x"] * 60)) for _ in range(10)])
    parts = split_oversized(long, None, ChunkingConfig(max_tokens=200, min_tokens=50))
    assert len(parts) >= 3
    g = graph(parts)
    assert set(edges(g, "continues")) == {(f"{k + 1:02}", "continues", f"{k:02}") for k in range(1, len(parts))}


def test_keys_are_unique_and_only_topics_of_the_same_title_change_them():
    a, b, c = topic("Risk", path=["1 Bonds"]), topic("Risk", path=["2 Loans"]), topic("Risk", path=["2 Loans"])
    before = topic_keys([a, b, c])
    assert len(set(before)) == 3
    assert topic_keys([topic("New first topic"), a, b, c])[1:] == before
    assert topic_keys([topic("Risk", path=["2 Loans"]), a, b, c])[1:] != before  # which is why they are no citations


# --- explicit references -----------------------------------------------------------------------

def test_references_resolve_to_the_topic_holding_the_target():
    topics = [
        topic("1.1 Pricing", F(r"P = C \tag{3}"), Block(kind="picture", md="", caption="Figure 1.1: Yield curve", asset="a.png")),
        topic("1.2 Ratings", T("**Table 2: Rating scale**"), H("1.2.1 Outlooks", 2)),
        topic("1.3 Use", T("See Figures 1.1 and 9.9, Table 2, equation (3) and Section 1.2.1. Also Section 1.3.")),
    ]
    g = graph(topics)
    assert edges(g, "references") == {
        ("03", "references", "01"): ["figure 1.1", "equation 3"],
        ("03", "references", "02"): ["table 2", "section 1.2.1"],
    }
    assert [u["ref"] for u in g["unresolved_references"]] == ["figure 9.9"]


def test_numbered_sub_points_and_bankruptcy_chapters_are_not_targets():
    topics = [
        topic("1.1 Types", H("2. Debt Maturity", 3)),
        topic("11 Derivatives"),
        topic("1.2 Loans", T("Section 2 applies. Priority is often violated in Chapter 11 as creditors negotiate.")),
        topic("1.3 Next", T("Options are covered in Chapter 11.")),
    ]
    g = graph(topics)
    assert edges(g, "references") == {("04", "references", "02"): ["chapter 11"]}
    assert [u["ref"] for u in g["unresolved_references"]] == ["section 2"]


def test_figure_with_lost_caption_is_found_from_its_introduction():
    topics = [
        topic("Cycle", T("Firms age, as shown in figure 1.3:"), Block(kind="picture", md="", asset="a.png")),
        topic("Decline", T("Recall figure 1.3.")),
    ]
    g = graph(topics)
    assert edges(g, "references") == {("02", "references", "01"): ["figure 1.3"]}
    assert g["unresolved_references"] == []


def P(caption):
    return Block(kind="picture", md="", caption=caption, asset="a.png")


def unresolved(g):
    """[(src id, reference, ids of the candidates or None)]"""
    ids = {n["key"]: n["id"] for n in g["nodes"]}
    return [(ids[u["topic"]], u["ref"], [ids[c] for c in u["candidates"]] if "candidates" in u else None) for u in g["unresolved_references"]]


def test_a_repeated_label_leads_to_the_one_in_the_same_section():
    topics = [
        topic("1.1 Curves", P("Figure 1: Yield curve"), H("1.1.1 Shape", 2), path=["1 Bonds"]),
        topic("1.2 Use", T("Figure 1 shows it."), path=["1 Bonds"]),
        topic("2.1 Payoffs", P("Figure 1: Payoff"), T("Figure 1 is above."), path=["2 Options"]),
        topic("2.2 Use", T("Figure 1 shows it, not Table 7."), path=["2 Options"]),
        topic("Summary", T("Figure 1 and Section 1.1.1 are important.")),
    ]
    g = graph(topics)
    assert edges(g, "references") == {
        ("02", "references", "01"): ["figure 1"],
        ("04", "references", "03"): ["figure 1"],
        ("05", "references", "01"): ["section 1.1.1"],
    }
    assert unresolved(g) == [("04", "table 7", None), ("05", "figure 1", ["01", "03"])]  # here it can be either: no guess


def test_what_is_only_named_again_is_no_second_target():
    topics = [
        topic("Figures", T("Figure 2.1: Yield curve 14"), T("Table 1: Ratings 15"), T("Table 1 (cont'd)")),
        topic("2.1 Curves", T("Figure 2.1: Yield curve"), P("figure"), path=["2 Bonds"]),
        topic("2.2 Ratings", Block("table", "|a|\n|---|", caption="Table 1: Ratings"), path=["2 Bonds"]),
        topic("2.2 Ratings", Block("table", "|b|\n|---|", caption="Table 1 (continued)"), path=["2 Bonds"]),
        topic("Summary", T("See Figure 2.1, Table 1 and Section 2.2.")),
    ]
    identify([b for t in topics for b in t.blocks], "x")
    g = graph(topics)
    assert edges(g, "references") == {("05", "references", "02"): ["figure 2.1"], ("05", "references", "03"): ["table 1", "section 2.2"]}
    assert g["unresolved_references"] == []
    curve = next(e for e in g["edges"] if e.get("via") == ["figure 2.1"])
    assert (curve["block_id"], curve["target_block_id"]) == (topics[4].blocks[1].source.id, topics[1].blocks[2].source.id)  # the picture itself


def test_a_chapter_begins_where_its_number_stands():
    topics = [
        topic("Cold emails", T("CHAPTER 3"), T("Write to people.")),
        topic("3 examples that work", T("As Chapter 4 says.")),  # the third chapter it is not
        topic("Interviews", H("CHAPTER 4"), T("Chapter 3: Cold emails")),  # a page header
        topic("CHAPTER 3 : COLD EMAILS", T("More on them. Chapter 4 follows.")),  # another one
        topic("Last", T("We covered this in Chapter 3, not in Chapter 9.")),
    ]
    g = graph(topics)
    assert edges(g, "references") == {
        ("02", "references", "03"): ["chapter 4"],
        ("04", "references", "03"): ["chapter 4"],
        ("05", "references", "01"): ["chapter 3"],
    }
    assert unresolved(g) == [("05", "chapter 9", None)]

    volumes = [topic(t, T("Text."), path=[v]) for v in ("Part I", "Part II") for t in ("Chapter 1: Rates", "Chapter 2: Risk")]
    g = graph([*volumes, topic("Note", T("See Chapter 2."), path=["Part II"]), topic("End", T("See Chapter 2."))])
    assert edges(g, "references") == {("05", "references", "04"): ["chapter 2"]} and unresolved(g) == [("06", "chapter 2", ["02", "04"])]


def test_references_go_forward_and_back():
    topics = [topic("One", T("Figure 2 comes later.")), topic("Two", P("Figure 2: Curve"), T("As Table 3 showed.")), topic("Three", T("Table 3: Rates"))]
    assert edges(graph(topics), "references") == {("01", "references", "02"): ["figure 2"], ("02", "references", "03"): ["table 3"]}


# --- concepts ----------------------------------------------------------------------------------

def test_links_say_what_they_rest_on():
    topics = [
        topic("Duration", T("It is long.")),
        topic("Spreads", T("Credit Spread : Extra yield."), T("Duration matters. See Section 4.1.")),
        topic("4.1 Use", T("The credit spread is wide.")),
    ]
    identify([b for t in topics for b in t.blocks], "x")
    g = graph(topics)
    ids = [[b.source.id for b in t.blocks] for t in topics]
    found = {(e["type"], e["dst"] == g["nodes"][0]["key"]): e for e in g["edges"] if e["type"] in ("prerequisite", "references")}
    new = {k: {n: e.get(n) for n in ("inferred", "evidence_role", "block_id", "target_block_id")} for k, e in found.items()}
    assert new == {
        ("prerequisite", True): {"inferred": True, "evidence_role": "heading", "block_id": ids[1][2], "target_block_id": ids[0][0]},
        ("prerequisite", False): {"inferred": True, "evidence_role": "definition", "block_id": ids[2][1], "target_block_id": ids[1][1]},
        ("references", False): {"inferred": False, "evidence_role": None, "block_id": ids[1][2], "target_block_id": ids[2][0]},
    }
    assert {e["type"]: e["inferred"] for e in g["edges"]}["next"] is False
    assert [d["block_id"] for c in g["concepts"] for d in c["defined_in"]] == [ids[1][1], ids[0][0]]


@pytest.mark.parametrize("latex, text", [
    ("C P R = 1 - ( 1 - S M M ) ^ { 1 2 }", "CPR = 1 - ( 1 - SMM ) ^ { 1 2 }"),
    (r"P o i n t s = P a r V a l u e - N e t \, P r o c e e d s", "Points = Par Value - Net Proceeds"),
    (r"S M M = \frac { \text {Prepayments During the Month} } { \text {Beginning Loan Balance} }",
     r"SMM = \frac { Prepayments During the Month } { Beginning Loan Balance }"),
])
def test_normalize_formula(latex, text):
    assert normalize_formula(latex) == text


@pytest.mark.parametrize("abbr, before, long", [
    ("CPR", "- Conditional Prepayment Rate ", "Conditional Prepayment Rate"),
    ("OID", "comes from the original-issue discount ", "original-issue discount"),
    ("ATR", "under the Ability-to-Repay ", "Ability-to-Repay"),
    ("ETCs", "Equipment Trust Certificates ", "Equipment Trust Certificates"),
    ("FHLMC", "Freddie Mac ", None),
])
def test_expand_abbreviation(abbr, before, long):
    assert expand_abbreviation(abbr, before) == long


def test_is_term_rejects_clauses_and_section_names():
    assert is_term("Interest-only loans", allow_single=False)
    assert is_term("LTV", allow_single=False)
    for text in ("Falling rates", "Loan Terms", "Interest only if", "Burnout", "Introduction"):
        assert not is_term(text, allow_single=False), text
    assert is_term("Duration", allow_single=True) and not is_term("Introduction", allow_single=True)


def test_formula_gives_dependency_and_prerequisite():
    topics = [
        topic("Monthly", T("- Single Monthly Mortality (SMM)"), F(r"S M M = \frac { \text {Prepaid} } { \text {Balance} }")),
        topic("Annual", T("- Conditional Prepayment Rate (CPR) : Annualized."), F("C P R = 1 - ( 1 - S M M ) ^ { 1 2 }")),
        topic("Use", T("Higher CPRs shorten the conditional prepayment rates of a pool.")),
    ]
    g = graph(topics)
    concepts = {c["id"]: c for c in g["concepts"]}
    cpr = concepts["conditional-prepayment-rate"]
    assert cpr["aliases"] == ["CPR"] and cpr["depends_on"] == ["single-monthly-mortality"]
    assert cpr["defined_in"][0]["method"] == "formula"
    assert edges(g, "prerequisite") == {
        ("02", "prerequisite", "01"): ["single-monthly-mortality"],
        ("03", "prerequisite", "02"): ["conditional-prepayment-rate"],
    }


def test_forward_use_and_double_definition_have_their_own_types():
    topics = [
        topic("Intro", T("Lenders look at credit spread first.")),
        topic("Spreads", T("Credit Spread (%) = Bond Yield - Benchmark Rate")),
        topic("Again", T("- Credit spread : The extra yield over a benchmark.")),
    ]
    assert edges(graph(topics), "prerequisite", "defined_later", "also_defines") == {
        ("01", "defined_later", "02"): ["credit-spread"],
        ("03", "also_defines", "02"): ["credit-spread"],
    }


def test_lookalikes_do_not_match():
    topics = [
        topic("Tranches", T("Interest-Only (IO) tranches exist.")),
        topic("Duration"),
        topic("Modified Duration"),
        topic("Income", T("They pay interest only if earnings permit. Modified duration is fixed.")),
    ]
    assert edges(graph(topics), "prerequisite") == {("04", "prerequisite", "03"): ["modified-duration"]}


def test_running_header_is_not_a_mention():
    topics = [topic("Default Rates", T("Leveraged Loans")), topic("Leveraged Loans")]
    assert not edges(graph(topics), "defined_later")


def test_ubiquitous_terms_are_dropped_and_edges_capped():
    names = ["Alpha Swap", "Beta Swap", "Gamma Swap"]
    topics = [topic("Bond Market"), *(topic(n, T("The bond market matters.")) for n in names),
              topic("Use", T("Alpha swap, beta swap, gamma swap, bond market.")), *(topic(f"Filler {w}") for w in "ABC")]
    g = graph(topics, max_concept_edges=2)
    assert "bond-market" not in {c["id"] for c in g["concepts"]}  # 5 of 8 topics
    assert len([e for e in edges(g, "prerequisite") if e[0] == "05"]) == 2


def test_aliases_and_ignore():
    topics = [
        topic("Loan-to-value ratio"),
        topic("Secondary Market"),
        topic("Use", T("High LTV hurts in the secondary market.")),
    ]
    assert edges(graph(topics), "prerequisite") == {("03", "prerequisite", "02"): ["secondary-market"]}
    g = graph(topics, aliases={"Loan-to-value ratio": ["LTV"]}, ignore=["secondary markets"])
    assert edges(g, "prerequisite") == {("03", "prerequisite", "01"): ["loan-to-value-ratio"]}


def test_empty_and_single_topic_documents():
    assert graph([])["edges"] == []
    assert graph([topic("Only")])["edges"] == []


# --- similarity --------------------------------------------------------------------------------

def unit(rows):
    m = np.array(rows, dtype=float)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_similar_links_topic_pairs_but_not_the_summary():
    # dims: the book's subject, three themes, then one detail unique to each topic; the last is a summary
    themes = [[5, 2, 0, 0], [5, 0, 2, 0], [5, 0, 0, 2]] * 2
    vectors = unit([*(row + [2 * (k == n) for k in range(6)] for n, row in enumerate(themes)), [5, 1, 1, 1] + [0] * 6])
    assert vectors[0] @ vectors[6] > vectors[0] @ vectors[3]  # raw cosine prefers the summary
    topics = [topic(f"Topic {w}") for w in "ABCDEFG"]
    g = graph(topics, vectors, similar_percentile=80)  # 90 would allow 2 of these 15 pairs
    assert set(edges(g, "similar")) == {("04", "similar", "01"), ("05", "similar", "02"), ("06", "similar", "03")}
    assert all(0 < e["score"] <= 1 for e in g["edges"] if e["type"] == "similar")
    assert not edges(graph(topics, vectors, max_similar_edges=0), "similar")


def test_similar_skips_pairs_the_structure_already_links():
    same = [[5, 2, 0], [5, 0, 2]]
    vectors = unit([same[0], same[0], same[0], same[1], same[1], same[1], same[1]])
    topics = [
        topic("Long"), topic("Long (part 2)"), topic("Long (part 3)"),  # 1-3 are parts of one section
        topic("Risk"), topic("Default", path=["Risk"]), topic("Spread", path=["Risk"]), topic("Other"),
    ]
    found = set(edges(graph(topics, vectors, max_similar_edges=6, similar_percentile=0), "similar"))
    assert found == {("07", "similar", "04"), ("07", "similar", "05")}


def test_similar_needs_enough_topics():
    assert not edges(graph([topic(f"T {w}") for w in "ABC"], unit([[1, 0], [0, 1], [1, 0]])), "similar")


def test_pieces_cover_the_topic_without_generated_descriptions():
    t = topic("Big", *(T(f"para{i} " + "word " * 100) for i in range(8)),
              Block(kind="picture", md="", caption="Yield curve", description="a generated chart", asset="a.png"))
    ps = [w.text for w in pieces(t, 300)]
    assert len(ps) > 2 and all(sum(f"para{i} " in p for p in ps) == 1 for i in range(8))
    assert "Yield curve" in ps[-1] and "generated" not in " ".join(ps)
    assert [w.text for w in pieces(Topic("Untitled part", [], [T("body")]), 300)] == ["Untitled part\nbody"]


# --- configuration -----------------------------------------------------------------------------

def test_example_config_lists_every_setting_with_its_default():
    example = Path(__file__).parents[1] / "config.example.yaml"
    assert yaml.safe_load(example.read_text()) == Config().model_dump()


def test_local_example_config_selects_the_local_models():
    cfg = Config.load(Path(__file__).parents[1] / "config.local.example.yaml")
    assert cfg.embeddings.provider == cfg.vlm.provider == "local"


def test_yaml_settings_reach_the_map(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("relate:\n  aliases:\n  ignore: [duration]\n  confidence: {label: 0.4, prose: }\n")
    cfg = Config.load(f).relate
    assert cfg.aliases == {} and cfg.ignore == ["duration"]  # a setting left empty keeps its default
    assert (cfg.confidence.label, cfg.confidence.prose, cfg.confidence.formula) == (0.4, 0.75, 0.95)

    f.write_text("relate: {similar_percentle: 80}\n")
    with pytest.raises(ValidationError, match="similar_percentle"):
        Config.load(f)


def test_link_kinds_can_be_switched_off():
    topics = [topic("1.1 Duration"), topic("1.2 Use", T("Duration matters, see Section 1.1 and Figure 7."))]
    assert set(edges(graph(topics), "references", "prerequisite")) == {("02", "references", "01"), ("02", "prerequisite", "01")}
    g = graph(topics, references=False)
    assert set(edges(g, "references", "prerequisite")) == {("02", "prerequisite", "01")} and not g["unresolved_references"]
    g = graph(topics, concepts=False)
    assert set(edges(g, "references", "prerequisite")) == {("02", "references", "01")} and not g["concepts"]


def test_confidence_picks_the_definition_and_zero_rejects_it():
    topics = [topic("Spreads", T("Credit Spread = Yield - Benchmark")), topic("Terms", T("- Credit spread : Extra yield.")),
              topic("Use", T("The credit spread widened."))]
    assert set(edges(graph(topics), "prerequisite")) == {("03", "prerequisite", "01")}
    g = graph(topics, confidence={"formula": 0.3})
    assert set(edges(g, "prerequisite")) == {("03", "prerequisite", "02")}
    g = graph(topics, confidence={"label": 0, "formula": 0.7})
    assert set(edges(g, "prerequisite", "also_defines")) == {("02", "prerequisite", "01"), ("03", "prerequisite", "01")}
    assert all(e["confidence"] == 0.7 for e in g["edges"] if e["method"] == "concept")


def test_topics_that_all_say_the_same_are_not_similar():
    same = np.full((8, 5), 0.3) / np.sqrt(5 * 0.09)  # the average differs from them by rounding only
    assert not edges(graph([topic(f"T{n}") for n in range(8)], same, similar_percentile=0), "similar")


def test_similar_settings():
    vectors = unit([[5, 2, 0], [5, 0, 2], [5, 2, 1], [5, 1, 2]])
    topics = [topic(f"Topic {w}") for w in "ABCD"]
    assert not edges(graph(topics, vectors), "similar")
    loose = {"similar_min_topics": 4, "similar_percentile": 0}
    scores = [e["score"] for e in graph(topics, vectors, **loose)["edges"] if e["type"] == "similar"]
    assert scores
    assert not edges(graph(topics, vectors, **loose, similar_min_score=min(1, max(scores) + 0.01)), "similar")
    t = topic("Big", *(T("word " * 100) for _ in range(6)))
    assert len(pieces(t, 100)) > len(pieces(t, 400))


# --- end to end --------------------------------------------------------------------------------

OFFLINE = {"embeddings": {"provider": "none"}, "vlm": {"provider": "none"}, "chunking": {"max_tokens": 200, "min_tokens": 40}}


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_convert_writes_graph_and_relate_rebuilds_the_same_one(fixtures_dir, tmp_path):
    convert(fixtures_dir / "sample.epub", tmp_path, Config.load(None, **OFFLINE))
    graph_file = tmp_path / "graph.json"
    fresh = json.loads(graph_file.read_text())
    for n in fresh["nodes"]:
        assert (tmp_path / n["file"]).exists()
    assert any(e["type"] == "prerequisite" and "duration" in e["via"] for e in fresh["edges"])

    files = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and p != graph_file and "stages" not in p.parts}
    graph_file.unlink()
    result = CliRunner().invoke(app, ["relate", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert json.loads(graph_file.read_text()) == fresh
    assert files == {p: p.read_bytes() for p in files}  # topics and assets untouched

    convert(fixtures_dir / "sample.epub", tmp_path, Config.load(None, **OFFLINE, relate={"enabled": False}))
    assert not graph_file.exists()  # a stale map would point at old files


def scanned(tmp_path, monkeypatch, blocks, out="out"):
    """Converts these blocks, as if they had been read from a PDF, and returns the folder."""
    monkeypatch.setattr("doc2topics.pipeline.load_blocks", lambda *a: ([replace(b) for b in blocks], "Book"))
    (tmp_path / "a.md").write_text("x")
    convert(tmp_path / "a.md", tmp_path / out, Config.load(None, chunking={"split_level": 1, "min_tokens": 0}))
    return tmp_path / out


def page(kind, text, n=1, **more):
    return Block(kind, text, page=n, source=Source(kind, text, more.get("caption", ""), locations=(Location(n, (72.0, 90.0, 300.0, 99.5)),)), **more)


# what a layout model reports, and Markdown would take for something else
LIKE_MARKDOWN = [
    page("text", "Duration is defined as price sensitivity."),
    page("heading", "Convexity", 2, level=1),
    page("text", "1. Convexity is defined as the curvature. See Figure 1.", 2),
    page("text", "Two parts:\n\nDuration and yield.", 2),
    page("table", "| a |\n|---|\n| Duration |", 3, caption="Table 1: Terms"),
    page("picture", "", 3, caption="Figure 1: Curve", asset="assets/fig-0001.png", description="Convexity of a bond."),
]


def test_a_rebuilt_map_is_the_same_where_markdown_says_less(tmp_path, monkeypatch, make_legacy):
    out = scanned(tmp_path, monkeypatch, LIKE_MARKDOWN[:-1])
    names = ("graph.json", "concepts.jsonl", "blocks.jsonl", "manifest.json", "01-book.md", "02-convexity.md")
    before = {n: (out / n).read_bytes() for n in names}
    (out / "graph.json").unlink()
    relate_again(out, Config())
    assert {n: (out / n).read_bytes() for n in names} == before

    make_legacy(out)  # without records there are only the Markdown files
    relate_again(out, Config())
    records = [json.loads(line) for line in (out / "blocks.jsonl").read_text().splitlines()]
    assert {r["origin"] for r in records} == {"legacy_markdown"} and [r["kind"] for r in records].count("list") == 1
    assert {n: (out / n).read_bytes() for n in names[4:]} == {n: before[n] for n in names[4:]}
    pages = [t["pages"] for t in json.loads((out / "manifest.json").read_text())["topics"]]
    assert pages == [[1, 1], [2, 3]]  # nothing in these files was changed, so this still holds


def edit(out, name, old, new):
    text = (out / name).read_bytes()
    assert text.count(old.encode()) == 1
    (out / name).write_bytes(text.replace(old.encode(), new.encode()))
    return (out / name).read_bytes()


def test_an_edited_topic_keeps_the_evidence_of_what_is_still_there(tmp_path, monkeypatch):
    words = ["Yields rise.", "The coupon is 5%.", "Note.", "Prices fall.", "Note.", "- one\n- two", "Spreads widen."]
    out = scanned(tmp_path, monkeypatch, [page("list" if w[0] == "-" else "text", w, n) for n, w in enumerate(words, 1)])
    old = resolve_export(out).blocks()
    ids = [*old]
    data = edit(out, "01-book.md", "The coupon is 5%.\n\nNote.", "The coupon is 0.5%.\n\n![mine](https://example.com/a.png)\n\n#  My heading ##")
    relate_again(out, Config())

    export = resolve_export(out)
    (topic,), records = export.manifest["topics"], export.blocks()
    assert (out / "01-book.md").read_bytes() == data and topic["edited"] and topic["assets"] == []
    assert [i if i in old else None for i in topic["blocks"]] == [ids[0], None, None, None, *ids[3:]]  # the other "Note." is the second one
    for i in ids[3:]:
        assert {k: v for k, v in records[i].items() if k != "spans"} == {k: v for k, v in old[i].items() if k != "spans"}
    lines = data.decode().splitlines()
    new = [records[i] for i in topic["blocks"][1:4]]
    assert [(r["kind"], r["text"], r["origin"]) for r in new] == [
        ("text", "The coupon is 0.5%.", "edited_markdown"),
        ("text", "![mine](https://example.com/a.png)", "edited_markdown"),
        ("heading", "My heading", "edited_markdown"),
    ]
    for r in new:  # their only source is the file itself
        ((place,), (span,)) = r["locations"], r["spans"]
        first, last = place["lines"]
        assert place["artifact"] == "01-book.md" and "page" not in place
        assert r["original"] == "\n".join(lines[first - 1 : last]) == data[span["start"] : span["end"]].decode()
    assert new[1]["quality"] == {"status": "needs_review", "reason": "missing_picture"}  # it is only on the web
    quality = export.manifest["quality"]
    assert (quality["status"], quality["blocks"], quality["origins"]) == ("warnings", 8, {"edited_markdown": 3, "source": 5})
    assert (quality["needs_review"], quality["without_location"]) == ([new[1]["block_id"]], 0)

    again = export.manifest["export_id"]
    relate_again(out, Config())
    assert resolve_export(out).manifest["export_id"] == again


def test_unclear_and_unverifiable_places_are_dropped(tmp_path, monkeypatch):
    out = scanned(tmp_path, monkeypatch, [page("text", "Note.", 1), page("text", "Note.", 2), page("text", "A long story.", 7)])
    edit(out, "01-book.md", "Note.\n\nNote.\n\nA long story.", "Note.\n\nA short story.")
    relate_again(out, Config())
    export = resolve_export(out)
    assert {r["origin"] for r in export.blocks().values()} == {"edited_markdown"}
    assert export.manifest["topics"][0]["pages"] is None and "|  |  |" in (out / "00_index.md").read_text()


@pytest.mark.parametrize("newline", ["\r\n", "\r"])
def test_edited_topics_with_other_line_ends(tmp_path, monkeypatch, newline):
    out = scanned(tmp_path, monkeypatch, [page("heading", "Zinsen ä", level=1), page("text", "Größe 债券."), page("formula", "$$\nx = 1\n$$"), page("text", "Ende.")])
    name = "01-zinsen-a.md"
    data = (out / name).read_bytes().replace(b"\n", newline.encode())
    (out / name).write_bytes(data)
    relate_again(out, Config())  # checks every place before it is published
    records = [*resolve_export(out).blocks().values()]
    assert (out / name).read_bytes() == data
    assert [(r["text"], r["origin"]) for r in records] == [
        ("Zinsen ä", "source"), ("Größe 债券.", "source"), ("$$\nx = 1\n$$", "edited_markdown"), ("Ende.", "source"),
    ]  # fmt: skip


def test_a_topic_that_is_no_text_any_more(tmp_path, monkeypatch):
    out = scanned(tmp_path, monkeypatch, [page("text", "Note.")])
    (out / "01-book.md").write_bytes(b"\xff\xfe")
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(PublishError, match="01-book.md is not UTF-8 text"):
        relate_again(out, Config())
    assert (out / "manifest.json").read_bytes() == before


def test_relate_reuses_the_vectors_of_convert(fake_embedder, tmp_path, monkeypatch, available):
    words = ["alpha", "beta", "gamma", "alpha", "beta", "gamma", "alpha"]
    src = tmp_path / "book.md"
    src.write_text("\n\n".join(f"# Part {i}\n\n{(w + ' ') * 60}" for i, w in enumerate(words)))
    provider = "doc2topics.segment.embeddings.make_embeddings"
    monkeypatch.setattr(provider, lambda cfg: fake_embedder)
    out = tmp_path / "out"
    convert(src, out, Config.load(None, embeddings={"provider": "local"}, chunking={"max_tokens": 100, "min_tokens": 10}))

    def no_model(cfg):
        raise AssertionError("relate embedded text that convert had already cached")

    monkeypatch.setattr(provider, no_model)
    fresh = json.loads((out / "graph.json").read_text())
    assert edges(fresh, "similar")
    monkeypatch.setattr(requirements_check, "installed", lambda module: False)  # offline, and the model is gone
    assert CliRunner().invoke(app, ["relate", str(out), "--embeddings", "local"]).exit_code == 0
    assert json.loads((out / "graph.json").read_text()) == fresh

    assert CliRunner().invoke(app, ["relate", str(out), "--embeddings", "none"]).exit_code == 0
    assert not edges(json.loads((out / "graph.json").read_text()), "similar")


def test_only_new_texts_are_embedded(fake_embedder, tmp_path, monkeypatch, available):
    requests = []

    class Provider:
        def __init__(self, cfg):
            self.name = cfg.model_name

        def embed_documents(self, texts):
            if self.name == "gone":
                raise ConnectionError("no answer")
            requests.append((self.name, texts))
            return fake_embedder.embed_documents(texts)

    monkeypatch.setattr("doc2topics.segment.embeddings.make_embeddings", Provider)
    src, out = tmp_path / "book.md", tmp_path / "out"
    parts = [f"# Part {i}\n\n" + "\n\n".join(f"{w}{k} " * 90 for k in range(3)) for i, w in enumerate(["alpha", "beta", "gamma"] * 3)]
    src.write_text("\n\n".join(parts))

    def config(model="first"):
        return Config.load(None, embeddings={"provider": "openai", "model": model}, chunking={"min_tokens": 10}, relate={"similar_piece_tokens": 200})

    convert(src, out, config())
    assert len(requests) == 1 and len(requests[0][1]) == 9 + 2 * 3  # of 27 pieces, those without a title are there three times
    first = json.loads((out / "graph.json").read_text())
    requests.clear()
    assert relate_again(out, config()) == first and not requests

    edited = out / "04-part-3.md"
    edited.write_text(edited.read_text().replace("alpha1 alpha1", "changed alpha1", 1))
    relate_again(out, config())
    ((_, texts),) = requests
    assert len(texts) == 1 and texts[0].startswith("changed alpha1")  # the pieces around it are the same as before

    requests.clear()
    with pytest.raises(ConnectionError):
        relate_again(out, config("gone"))
    before = (out / "graph.json").read_bytes()
    relate_again(out, config("second"))
    assert [(name, len(texts)) for name, texts in requests] == [("second", 16)]  # all of them, and the edited one
    assert json.loads(before)["edges"] and relate_again(out, config()) and len(requests) == 1  # and back, for nothing


def test_missing_api_key_is_a_short_message_and_keeps_the_map(tmp_path, monkeypatch):
    monkeypatch.setattr(requirements_check, "installed", lambda module: True)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    src = tmp_path / "book.md"
    src.write_text("\n\n".join(f"# Part {i}\n\n{'word ' * 60}" for i in range(7)))
    out = tmp_path / "out"
    convert(src, out, Config.load(None, **{**OFFLINE, "chunking": {"max_tokens": 100, "min_tokens": 10}}))
    before = (out / "graph.json").read_bytes()
    result = CliRunner().invoke(app, ["relate", str(out), "--embeddings", "openrouter"])
    assert result.exit_code == 1 and "OPENROUTER_API_KEY" in result.output and len(result.output) < 300
    assert (out / "graph.json").read_bytes() == before


def test_relate_needs_a_converted_folder(tmp_path):
    result = CliRunner().invoke(app, ["relate", str(tmp_path)])
    assert result.exit_code != 0 and "manifest.json" in result.output
    assert not list(tmp_path.iterdir())  # nothing is created in a folder given by mistake
