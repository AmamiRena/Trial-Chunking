"""relate.term_model: terms a local model finds. The model is replaced by a stand-in here."""

import json
import sys
import types

import pytest
from test_relate import OFFLINE, T, edges, graph, topic
from typer.testing import CliRunner

from doc2topics import requirements_check
from doc2topics.cli import app
from doc2topics.config import Config, RelateConfig
from doc2topics.pipeline import convert
from doc2topics.relate import build_graph, terms
from doc2topics.relate.inventory import collect_inventory
from doc2topics.relate.terms import tagged_terms
from doc2topics.requirements_check import RequirementError


def tagged_graph(topics, tags, **cfg):
    entries = [{"id": f"{n:02}", "title": t.title, "path": t.path, "file": f"{n:02}.md"} for n, t in enumerate(topics, 1)]
    cfg = RelateConfig(**cfg)
    return build_graph(topics, {"title": "D", "source": "d.md", "topics": entries}, cfg, inventory=collect_inventory(topics, cfg, tags))


INTRO = topic("Opening", T("The terminal value matters here."))
HOME = topic("Estimating terminal value", T("Analysts disagree about it."))
LATER = topic("Closing", T("A high terminal value is suspicious."))
TAGS = ["terminal value", "The terminal value", "Terminal values"]


def test_tagged_term_links_to_the_topic_whose_heading_names_it():
    g = tagged_graph([INTRO, HOME, LATER], TAGS)
    plain = graph([INTRO, HOME, LATER])
    assert not edges(plain, "prerequisite", "defined_later")  # the rules find no definition
    assert edges(g, "prerequisite", "defined_later") == {
        ("01", "defined_later", "02"): ["terminal-value"],
        ("03", "prerequisite", "02"): ["terminal-value"],
    }
    assert {(e["method"], e["confidence"]) for e in g["edges"] if "via" in e} == {("term_model", 0.4)}
    assert [d["method"] for d in g["concepts"][0]["defined_in"]] == ["mention"]


def test_home_without_a_heading_needs_most_of_the_mentions():
    main = topic("Two", T("Excess returns create value. Excess returns fade. Without excess returns growth is worthless."))
    once = [topic(t, T("Excess returns appear.")) for t in ("One", "Three", "Four")]
    tags = ["excess returns"] * 6
    assert edges(tagged_graph([once[0], main, once[1]], tags), "defined_later") == {("01", "defined_later", "02"): ["excess-returns"]}
    assert not tagged_graph([once[0], once[1]], tags)["concepts"]  # mentioned evenly: no home, no link
    assert not tagged_graph([*once, topic("Five", T("Excess returns. Excess returns.")), main], tags)["concepts"]


@pytest.mark.parametrize("tags", [TAGS[:2], ["value"] * 5, ["the terminal"] * 5])
def test_rare_single_word_and_missing_phrases_are_ignored(tags):
    assert not tagged_graph([INTRO, HOME, LATER], tags)["concepts"]


@pytest.mark.parametrize("tags, found", [
    ([" terminal  value", "(Terminal value),", "terminal\nvalue"], True),  # as they come from the model
    (["", "  ", "...", "\\", "$", "42", "(terminal"] * 3, False),
    (["terminal value"] * 2 + [""] * 5, False),
])
def test_odd_answers_of_the_model(tags, found):
    inventory = {c.id: c for c in collect_inventory([INTRO, HOME, LATER], RelateConfig(), tags)}
    assert inventory.keys() - {"opening", "estimating-terminal-value", "closing"} == ({"terminal-value"} if found else set())
    if found:
        assert [(o.line.topic, o.role, o.surface) for o in inventory["terminal-value"].occurrences] == [
            (0, "mention", "terminal value"), (2, "mention", "terminal value")]


def test_settings_still_apply_to_tagged_terms():
    topics = [INTRO, HOME, LATER]
    assert not tagged_graph(topics, TAGS, ignore=["terminal value"])["concepts"]
    assert not tagged_graph(topics, TAGS, confidence={"mention": 0})["concepts"]
    assert not tagged_graph(topics, TAGS, concepts=False)["concepts"]


def test_a_definition_beats_the_model_and_keeps_its_place():
    spread = topic("Terms", T("- Credit spread : Extra yield over the benchmark."))
    use = topic("Use", T("The credit spread drives terminal value."))
    g = tagged_graph([HOME, spread, use], [*TAGS, *["credit spread"] * 9], max_concept_edges=1)
    (link,) = [e for e in g["edges"] if e["type"] == "prerequisite"]
    assert link["via"] == ["credit-spread"] and link["method"] == "concept" and link["confidence"] == 0.8


def test_a_link_rests_on_one_kind_of_evidence():
    home = topic("Estimating terminal value", T("Analysts disagree."), T("- Credit spread : Extra yield over the benchmark."))
    g = tagged_graph([home, topic("Use", T("The credit spread drives terminal value."))], TAGS)
    links = [e for e in g["edges"] if e["type"] == "prerequisite"]
    assert [(e["method"], e["evidence_role"], e["confidence"], e["via"]) for e in links] == [
        ("concept", "definition", 0.8, ["credit-spread"]), ("term_model", "mention", 0.4, ["terminal-value"]),
    ]  # fmt: skip


# -- cache


def fake_tagger(calls):
    def make():
        calls.append("load")
        return lambda text: calls.append(text) or ["terminal value"]

    return make


def test_only_new_passages_reach_the_model(tmp_path):
    cache, calls = tmp_path / "c" / "terms.json", []
    first = tagged_terms([INTRO, HOME], cache, fake_tagger(calls))
    assert first == ["terminal value"] * 3 and calls[0] == "load"  # the one-word heading is skipped
    calls.clear()
    assert tagged_terms([INTRO, HOME], cache, fake_tagger(calls)) == first and not calls  # the model isn't even loaded
    tagged_terms([INTRO, HOME, LATER], cache, fake_tagger(calls))
    assert calls == ["load", LATER.blocks[1].md]
    cache.write_text("broken")
    assert tagged_terms([INTRO, HOME], cache, fake_tagger([])) == first


def test_finished_passages_survive_an_interruption(tmp_path, monkeypatch):
    monkeypatch.setattr(terms, "SAVE_EVERY", 2)

    def make():
        seen = []

        def tag(text):
            seen.append(text)
            if len(seen) == 4:
                raise KeyboardInterrupt
            return []

        return tag

    topics = [topic("X", *(T(f"passage number {n}") for n in range(5)))]
    with pytest.raises(KeyboardInterrupt):
        tagged_terms(topics, tmp_path / "t.json", make)
    assert len(json.loads((tmp_path / "t.json").read_text())["passages"]) == 2
    calls = []
    tagged_terms(topics, tmp_path / "t.json", fake_tagger(calls))
    assert calls == ["load", *(f"passage number {n}" for n in (2, 3, 4))]  # only what was not stored
    calls.clear()
    tagged_terms(topics, tmp_path / "t.json", fake_tagger(calls))
    assert not calls


def test_long_passages_are_read_in_pieces(tmp_path):
    calls = []
    tagged_terms([topic("X", T(" ".join(f"word{n}" for n in range(800))))], tmp_path / "t.json", fake_tagger(calls))
    assert [len(c.split()) for c in calls[1:]] == [384, 384, 32]


# -- end to end


def test_convert_and_relate_give_the_same_map(tmp_path, monkeypatch, available):
    calls = []
    monkeypatch.setattr("doc2topics.relate.graph.tagged_terms", lambda t, c: tagged_terms(t, c, fake_tagger(calls)))
    src = tmp_path / "book.md"
    src.write_text("\n\n".join(f"# {t}\n\n{'Filler words here. ' * 30}\n\nThe terminal value counts." for t in ("One", "Estimating terminal value", "Three")))
    out = tmp_path / "out"
    convert(src, out, Config.load(None, **OFFLINE, relate={"term_model": "gliner2"}))
    fresh = json.loads((out / "graph.json").read_text())
    assert "term_model" in {e["method"] for e in fresh["edges"]}
    calls.clear()
    assert CliRunner().invoke(app, ["relate", str(out), "--embeddings", "none", "--term-model", "gliner2"]).exit_code == 0
    assert json.loads((out / "graph.json").read_text()) == fresh and not calls
    assert CliRunner().invoke(app, ["relate", str(out), "--embeddings", "none"]).exit_code == 0
    assert "term_model" not in (out / "graph.json").read_text()


def test_missing_package_is_reported_before_the_document_is_read(tmp_path, monkeypatch):
    monkeypatch.setattr(requirements_check, "installed", lambda module: False)
    src = tmp_path / "a.md"
    src.write_text("# A\n\ntext")
    with pytest.raises(RequirementError, match="pip install"):
        convert(src, tmp_path / "out", Config.load(None, **OFFLINE, relate={"term_model": "gliner2"}))
    assert not (tmp_path / "out").exists()
    convert(src, tmp_path / "out", Config.load(None, **OFFLINE, relate={"term_model": "gliner2", "enabled": False}))


def test_tokenizer_setting_is_rewritten_for_transformers_4_only(tmp_path, monkeypatch):
    snapshot, tmp = tmp_path / "model", tmp_path / "tmp"
    snapshot.mkdir(), tmp.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"weights")
    (snapshot / "tokenizer_config.json").write_text('{"extra_special_tokens": ["[P]"]}')
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="5.2.0"))
    assert terms._loadable(snapshot, tmp) == snapshot
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="4.57.6"))
    assert terms._loadable(snapshot, tmp) == tmp
    assert json.loads((tmp / "tokenizer_config.json").read_text()) == {"additional_special_tokens": ["[P]"]}
    assert (tmp / "model.safetensors").read_bytes() == b"weights"
    assert "extra_special_tokens" in (snapshot / "tokenizer_config.json").read_text()  # the download is untouched
