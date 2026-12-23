"""What the web page says about a link. Runs its script with Node, on a small saved map that has every kind of link."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[1] / "src/doc2topics/web/static"
SAVED = json.loads((Path(__file__).parent / "fixtures/graph.json").read_text(encoding="utf-8"))
# just enough of a page to see which words end up on it
SCRIPT = """
import { readFileSync } from "node:fs";
import { mapView, topicLinks } from "./map.js";

const element = (tag) => ({ tag, on: {}, set: {}, children: [], style: { setProperty() {} }, classList: { toggle() {} },
  append(...c) { this.children.push(...c.map((x) => (typeof x === "object" ? x : `${x}`))); },
  replaceChildren(...c) { this.children = []; this.append(...c); },
  addEventListener(name, f) { this.on[name] = f; }, setAttribute(k, v) { this.set[k] = v; } });
globalThis.document = { createElement: element, createElementNS: (_, tag) => element(tag) };
globalThis.ResizeObserver = class { constructor(f) { this.f = f; } observe(plot) { plot.clientWidth = 900; this.f(); } };
const words = (x) => (typeof x === "string" ? x : x.children.map(words).join(""));
const all = (x, tag) => (typeof x === "string" ? [] : [...(x.tag === tag ? [x] : []), ...x.children.flatMap((c) => all(c, tag))]);

const graph = JSON.parse(readFileSync("graph.json", "utf8"));
const links = Object.fromEntries(graph.nodes.map((n) => [n.title, Object.fromEntries(topicLinks(graph, n.key, {}).map((group) =>
  [words(all(group, "h3")[0]), all(group, "li").map((li) => [words(all(li, "button")[0]), words(all(li, "small")[0])])]))]));
const map = mapView(graph, {});
const filters = all(map, "label").map(words);
const arrows = all(map, "g").map((g) => [g.set["data-src"], g.set["data-dst"], g.children.length > 2]);
console.log(JSON.stringify({ links, filters, arrows }));
"""


@pytest.fixture
def page(tmp_path):
    if not (node := shutil.which("node")):
        pytest.skip("needs Node")
    for name in ("map.js", "util.js"):
        shutil.copy2(STATIC / name, tmp_path)
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "show.js").write_text(SCRIPT)

    def show(graph):
        (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
        done = subprocess.run([node, "show.js"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return show


def test_links_are_called_what_they_are(page):
    shown = page(SAVED)
    links = {title: {phrase: rows for phrase, rows in found.items() if phrase not in ("Followed by", "Follows")} for title, found in shown["links"].items()}
    assert links["Hedging"] == {
        "Uses earlier definition in": [["Bond Duration", "a heading names the term, weight 0.85"], ["Credit", "weight 0.8"]],
        "Refers to": [["Credit", "weight 0.95"]],
        "Part of": [["1 Bonds", "weight 1"]],
        "Continued in": [["Hedging (part 2)", "weight 1"]],
    }
    assert links["Discounting"] == {  # nobody defines the term that links these two: no word of a definition, or of an order
        "Related mention in": [["Estimating Terminal Value", "found by the term model, weight 0.4"]],
        "Similar to": [["Bond Duration", "similarity 0.57"]],
    }
    assert links["Estimating Terminal Value"] == {
        "Also defined in": [["Credit", "weight 0.8"]],
        "Related mention in": [[t, "found by the term model, weight 0.4"] for t in ("1 Bonds", "Hedging (part 2)", "Discounting")],
    }
    assert links["Credit"]["Defines a term used later in"] == [["Hedging", "weight 0.8"]]
    assert links["1 Bonds"]["Uses a term defined later in"] == [["Bond Duration", "a heading names the term, weight 0.85"]]
    every = json.dumps(shown).lower()
    assert not [claim for claim in ("builds on", "needed for", "requires", "learn", "trust") if claim in every]


def test_related_mentions_can_be_hidden_and_have_no_direction(page):
    shown = page(SAVED)
    assert shown["filters"] == [
        "Uses earlier definition 3", "Term defined later 1", "Same term defined 1", "Related mention 3",
        "Refers to 1", "Similar 1", "Part of 4", "Continues 1", "Next 6",
    ]  # fmt: skip
    drawn = [e for e in SAVED["edges"] if e["type"] != "next"]  # those are hidden at first
    assert [ends for *ends, _ in shown["arrows"]] == [[e["src"], e["dst"]] for e in drawn]
    assert {(e["type"], e["method"]) for e, (*_, arrow) in zip(drawn, shown["arrows"]) if arrow} == {
        ("prerequisite", "concept"), ("defined_later", "concept"), ("references", "reference"), ("parent", "structural"), ("continues", "structural"),
    }  # fmt: skip


def test_maps_of_earlier_versions_are_still_shown(page):
    new = ("inferred", "evidence_role", "block_id", "target_block_id")
    old = SAVED | {"edges": [{k: v for k, v in e.items() if k not in new} for e in SAVED["edges"]]}
    links = page(old)["links"]
    assert links["Hedging"]["Uses earlier definition in"] == [["Bond Duration", "weight 0.85"], ["Credit", "weight 0.8"]]
    assert links["Discounting"]["Related mention in"] == [["Estimating Terminal Value", "found by the term model, weight 0.4"]]
