"""How well are terms, definitions and links found? Measured on the labelled excerpts of concepts.yaml.

    .venv/bin/python benchmarks/concepts.py                       # the rules
    .venv/bin/python benchmarks/concepts.py --tagger --details    # also with the term model (relate.term_model: gliner2)

- term precision: share of the collected terms that a careful reader would list, too; recall: share of those that are found
- definitions: share of the labelled passages that are found at all, and share of which the recorded passage is all of it
- link precision: share of the links through a term that lead to a topic which explains it; recall: share of the topics
  using an explained term that are linked to the explanation

The excerpts are few and short. They show which kind of text works and what a change breaks, but no general rate.

Results when the inventory was introduced:

                        term precision   recall   definitions   link precision   recall
    rules                        31/52    31/73         16/29            15/20    15/26
    rules and term model         32/53    32/73         16/29            17/22    17/26
"""

from __future__ import annotations

import argparse
import functools
import tempfile
from collections import Counter
from pathlib import Path

import yaml

from doc2topics.config import Config
from doc2topics.pipeline import convert
from doc2topics.publish import resolve_export
from doc2topics.relate import graph as graph_module
from doc2topics.relate import terms
from doc2topics.relate.concepts import stems

EXCERPTS = Path(__file__).with_name("concepts.yaml")
CONCEPT_LINKS = {"prerequisite", "defined_later", "also_defines"}


def measure(excerpt: dict, tagger: bool) -> tuple[Counter, list[str]]:
    """Counts of what was found, and in words what is wrong or missing."""
    with tempfile.TemporaryDirectory(prefix="doc2topics-benchmark-") as tmp:
        source = Path(tmp) / "excerpt.md"
        source.write_text(excerpt["text"], encoding="utf-8")
        relate = {"term_model": "gliner2" if tagger else "none", "similarity": False}
        sections = {"split_level": 3, "min_tokens": 0}  # the excerpts are short: every section becomes a topic
        convert(source, Path(tmp) / "out", Config.load(None, chunking=sections, relate=relate))
        export = resolve_export(Path(tmp) / "out")
        concepts, blocks, graph = export.concepts(), export.blocks(), export.graph
    counts, notes = Counter(), []

    known = {stems(name): label.split("=")[0].strip() for label in reversed(excerpt["terms"]) for name in reversed(label.split("="))}
    found = {}
    for i, c in concepts.items():
        if c["kind"] == "term":  # a short form can have two meanings, so it only counts if no longer name does
            names = sorted((c["label"], *c.get("aliases", ())), key=lambda name: -len(stems(name)))
            found[i] = next((known[stems(name)] for name in names if stems(name) in known), None)
    terms_ = {label.split("=")[0].strip() for label in excerpt["terms"]}
    counts["terms"] += len(found)
    counts["right terms"] += sum(t is not None for t in found.values())
    counts["labelled terms"] += len(terms_)
    counts["found terms"] += len({*found.values()} - {None})
    notes += [f"not a term: {concepts[i]['label']}" for i, t in found.items() if t is None]
    notes += [f"term missed: {t}" for t in terms_ if t not in found.values()]

    def passage(o: dict) -> str:
        start, end = o["definition"]
        return " ".join(blocks[o["block_id"]][o["part"]].encode()[start:end].decode().split())

    for label, text in excerpt["definitions"].items():
        text = " ".join(text.split())
        mine = [passage(o) for i, t in found.items() if t == label for o in concepts[i]["occurrences"] if o["role"] == "definition"]
        near = [p for p in mine if p in text or text in p]
        counts["labelled definitions"] += 1
        counts["found definitions"] += bool(near)
        counts["whole definitions"] += text in near
        if text not in near:
            notes.append(f"definition of {label}: {f'only {near[0]!r}' if near else 'missed'}")

    titles = {n["key"]: n["title"] for n in graph["nodes"]}
    linked = set()
    for e in graph["edges"]:
        if e["type"] in CONCEPT_LINKS:
            for i in e["via"]:
                where, term = excerpt["links"].get(found[i], {"in": [], "from": []}), found[i]
                ends = titles[e["src"]], titles[e["dst"]]
                right = ends[1] in where["in"] and ends[0] in {*where["in"], *where["from"]}
                counts["links"] += 1
                counts["right links"] += right
                linked |= {(term, end) for end in ends} if right else set()
                if not right:
                    notes.append(f"wrong link: {ends[0]} --{e['type']}--> {ends[1]} by {concepts[i]['label']} ({e['method']})")
    wanted = {(term, topic) for term, where in excerpt["links"].items() for topic in where["from"]}
    counts["labelled links"] += len(wanted)
    counts["found links"] += len(wanted & linked)
    notes += [f"link missed: {topic} by {term}" for term, topic in sorted(wanted - linked)]
    return counts, notes


def row(name: str, c: Counter) -> str:
    def share(part: str, whole: str) -> str:
        return f"{c[part]}/{c[whole]}" + (f" {100 * c[part] / c[whole]:3.0f} %" if c[whole] else "    –")

    parts = (("right terms", "terms"), ("found terms", "labelled terms"), ("found definitions", "labelled definitions"),
             ("whole definitions", "labelled definitions"), ("right links", "links"), ("found links", "labelled links"))  # fmt: skip
    return f"{name:24}" + "".join(f"{share(*p):>16}" for p in parts)


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options.add_argument("--tagger", action="store_true", help="also measure with the term model (downloads 1.5 GB when it is used first)")
    options.add_argument("--details", action="store_true", help="list what is wrong or missing")
    args = options.parse_args()

    make = functools.cache(terms.make_tagger)  # loaded once for all excerpts
    graph_module.tagged_terms = lambda topics, cache: terms.tagged_terms(topics, cache, make)
    excerpts = yaml.safe_load(EXCERPTS.read_text(encoding="utf-8"))
    for tagger in (False, True) if args.tagger else (False,):
        print(f"\n{'rules and term model' if tagger else 'rules':24}" + "".join(
            f"{h:>16}" for h in ("term precision", "term recall", "definitions", "of these whole", "link precision", "link recall")))
        total = Counter()
        for excerpt in excerpts:
            counts, notes = measure(excerpt, tagger)
            total += counts
            print(row(excerpt["name"], counts))
            if args.details:
                print(*(f"    {note}" for note in notes), sep="\n")
        print(row("all", total))


if __name__ == "__main__":
    main()
