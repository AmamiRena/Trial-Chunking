import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from doc2topics import requirements_check
from doc2topics.cli import app
from doc2topics.config import ChunkingConfig, Config, RelateConfig
from doc2topics.ir import Block, Topic
from doc2topics.pipeline import convert
from doc2topics.relate import build_graph
from doc2topics.relate.concepts import expand_abbreviation, is_term, normalize_formula
from doc2topics.relate.graph import topic_keys
from doc2topics.relate.similar import pieces, topic_vectors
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


def test_keys_survive_rechunking_and_stay_unique():
    a, b, c = topic("Risk", path=["1 Bonds"]), topic("Risk", path=["2 Loans"]), topic("Risk", path=["2 Loans"])
    before = topic_keys([a, b, c])
    assert len(set(before)) == 3
    assert topic_keys([topic("New first topic"), a, b, c])[1:] == before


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


# --- concepts ----------------------------------------------------------------------------------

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
    ps = pieces(t, 300)
    assert len(ps) > 2 and all(sum(f"para{i} " in p for p in ps) == 1 for i in range(8))
    assert "Yield curve" in ps[-1] and "generated" not in " ".join(ps)
    assert pieces(Topic("Untitled part", [], [T("body")]), 300) == ["Untitled part\nbody"]


def test_vectors_are_cached(fake_embedder, tmp_path):
    calls = []

    def embed(texts):
        calls.append(len(texts))
        return fake_embedder.embed_documents(texts)

    topics = [topic("Alpha", T("alpha alpha")), topic("Beta", T("beta"))]
    first = topic_vectors(topics, embed, tmp_path / "v.npz", 300)
    assert np.allclose(first, topic_vectors(topics, embed, tmp_path / "v.npz", 300)) and calls == [2]
    topic_vectors([*topics, topic("Gamma", T("gamma"))], embed, tmp_path / "v.npz", 300)
    assert calls == [2, 1]  # only the new text
    (tmp_path / "v.npz").write_bytes(b"broken")
    assert np.allclose(first, topic_vectors(topics, embed, tmp_path / "v.npz", 300))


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
