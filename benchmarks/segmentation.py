"""Which way to divide a long section finds the changes of subject better: the usual one, or the one in segment/optimal.py?

    .venv/bin/python benchmarks/segmentation.py --embeddings local                 # the labelled chapters of segmentation.yaml
    .venv/bin/python benchmarks/segmentation.py out/book --embeddings local        # and converted documents
    .venv/bin/python benchmarks/segmentation.py out/book --embeddings local --held-out

In a converted document those headings are hidden at which the program would divide it. A good splitter finds the places
again. Every second chapter is held out: it is only for the comparison at the end, not for choosing between variants.

- cuts: how many of those that were made are at a change of subject; found: how many of the changes got a cut; F1: both in one
- broken: cuts inside a worked example, or between a table and its text; chapters: how many begin a topic, as they have to
- lost: blocks that are missing, repeated or out of order; too long: topics above max_tokens
- asked: requests and texts for the embedding model if nothing was stored; CPU: of the whole segmentation, vectors at hand

Documents have more changes of subject than topics of this size can hold, so whatever cuts more often finds more and gets a
higher F1. That is no better splitter: a lower breakpoint_percentile does the same for the usual one. So the last line
compares it with as many cuts as the other one makes.

Results of 22 December 2026 with bge-small-en-v1.5: the labelled chapters, a textbook (EPUB) and two books of notes (PDF).

                                 development            held out
    cuts right, usual            454 of 786   58 %      256 of 487   53 %
    cuts right, optimal          477 of 853   56 %      286 of 522   55 %
    F1                           32.8 -> 33.7           39.1 -> 42.6
      difference                 +0.8 (-0.9 to +3.0)    +3.4 (+0.6 to +7.1)
      with as many cuts          -1.1 (-2.5 to +0.9)    +1.8 (-0.5 to +4.9)
    broken                       0 -> 1                 2 -> 1
    lost blocks                  0 -> 0                 0 -> 0
    CPU                          +7 %                   +7 %

What had to be shown on the held-out chapters: nothing broken, nothing lost, 3 points more F1, at most 20 % more CPU. The
first wasn't, and the third only by cutting more often, so the usual way stays. Other weights, tried on the development
chapters, only moved the number of cuts. Keeping worked examples whole in the usual way broke nothing on the held-out
chapters, at the same F1; the three documents have no labelled examples, so it changes nothing there.
"""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import accumulate
from pathlib import Path

import numpy as np
import yaml
from langchain_core.embeddings import Embeddings

from doc2topics import segment as segmentation
from doc2topics.config import ChunkingConfig, EmbeddingsConfig
from doc2topics.ingest.markdown import topic_blocks
from doc2topics.ir import Block, Topic
from doc2topics.publish import resolve_export
from doc2topics.render.blocks import read_topics
from doc2topics.segment import optimal
from doc2topics.segment.embeddings import lazy_embeddings
from doc2topics.segment.semantic import greedy
from doc2topics.segment.structural import chapter_regions, choose_split_level

CHAPTERS = Path(__file__).with_name("segmentation.yaml")
CHAPTER_SIZES = ((150, 20), (225, 30))  # the usual 1500 and 200, scaled down to chapters of 400 tokens
DOCUMENT_SIZES = ((1500, 200), (750, 100))
PERCENTILES = (99, 97, 90, 80, 70, 60, 50)  # of the usual way: the lower, the more cuts


@dataclass
class Case:
    name: str
    cfg: ChunkingConfig
    blocks: list[Block]
    chapter: list[int]  # of every block
    held_out: set[int]  # chapters
    cuts: set[int]  # the subject changes before these blocks
    must: set[int]  # and a chapter begins before these
    kept: set[int]  # while these belong to the one before them

    @property
    def headings(self) -> set[int]:
        """Where the document itself says that a topic begins. That is no merit of a splitter."""
        return {i for i, b in enumerate(self.blocks) if b.kind == "heading" and b.level <= self.cfg.split_level}


def labelled_chapters(max_tokens: int, min_tokens: int) -> Iterator[Case]:
    cfg = ChunkingConfig(split_level=1, max_tokens=max_tokens, min_tokens=min_tokens)
    for number, entry in enumerate(yaml.safe_load(CHAPTERS.read_text(encoding="utf-8"))):
        parts = re.split(r"<!-- (cut|chapter|keep) -->", entry["text"])
        blocks: list[Block] = []
        marks: dict[str, set[int]] = {"cut": set(), "chapter": set(), "keep": set()}
        for text, mark in zip(parts[::2], [*parts[1::2], None]):
            blocks += topic_blocks(text)
            if mark:
                marks[mark].add(len(blocks))
        held_out = {number} if entry["held_out"] else set()
        yield Case(entry["name"], cfg, blocks, [number] * len(blocks), held_out, marks["cut"], marks["chapter"], marks["keep"])


def document(folder: Path, max_tokens: int, min_tokens: int) -> Case:
    export = resolve_export(folder)
    if export is None:
        raise SystemExit(f"{folder} holds no converted document")
    everything = [b for topic, _ in read_topics(export.root, export.manifest) for b in topic.blocks]
    level = choose_split_level(everything, max_tokens) - 1
    regions = chapter_regions(everything)
    if len(set(regions)) < 4:  # no reliable chapters
        regions = list(accumulate(b.kind == "heading" and b.level <= max(level, 1) for b in everything))
    blocks, chapter, cuts = [], [], set()
    hidden = False
    for b, number in zip(everything, regions):
        if b.kind == "heading" and b.level > level:
            hidden = True
            continue
        if hidden and b.kind != "heading" and blocks and blocks[-1].kind != "heading":
            cuts.add(len(blocks))
        hidden = False
        blocks.append(b)
        chapter.append(number)
    order = [c for c in dict.fromkeys(chapter) if any(chapter[i] == c for i in cuts)]
    cfg = ChunkingConfig(split_level=max(level, 1), max_tokens=max_tokens, min_tokens=min_tokens)
    return Case(folder.resolve().name if folder.name != "out" else folder.resolve().parent.name, cfg, blocks, chapter, set(order[1::2]), cuts, set(), set())


# -- what is compared


def greedy_with_examples(units: list[list[Block]], dists: np.ndarray, cfg: ChunkingConfig, semantic: bool) -> list[tuple[int, int, str]]:
    """The usual way, but worked examples stay whole as in the other one: tells the rule and the algorithm apart."""
    kept = optimal.worked_examples(units)
    starts = [i for i in range(len(units)) if i not in kept]
    ends = [*starts[1:], len(units)]
    groups = [[b for u in units[a:b] for b in u] for a, b in zip(starts, ends)]
    found = greedy(groups, dists[np.array(starts[1:], dtype=int) - 1], cfg, semantic)
    return [(starts[lo], ends[hi - 1], reason) for lo, hi, reason in found]


WAYS = {"usual": greedy, "usual, examples whole": greedy_with_examples, "optimal": optimal.divide}


class Known(Embeddings):
    """Vectors from memory; also counts what has to be asked for if there are none yet."""

    def __init__(self, source: Embeddings):
        self.source, self.piece_tokens = source, source.piece_tokens
        self.vectors: dict[str, np.ndarray] = {}
        self.forget()

    def forget(self) -> None:
        self.asked, self.requests = set(), 0

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        new = {t for t in texts if t not in self.asked}
        self.requests += bool(new)
        self.asked |= new
        if missing := [t for t in dict.fromkeys(texts) if t not in self.vectors]:
            self.vectors.update(zip(missing, self.source.embed_documents(missing)))
        return [self.vectors[t] for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def count(case: Case, topics: list[Topic]) -> dict[int, Counter]:
    """What came of each chapter."""
    out = {c: Counter() for c in case.chapter}
    shown = [b for t in topics for b in t.blocks]
    begins = set(accumulate(len(t.blocks) for t in topics[:-1]))
    if len(shown) != len(case.blocks) or any(a is not b for a, b in zip(shown, case.blocks)):
        out[case.chapter[0]]["lost"] += max(1, abs(len(shown) - len(case.blocks)))
        return out
    for name, places in {
        "made": begins - case.headings, "right": begins & case.cuts, "changes": case.cuts, "broken": begins & case.kept,
        "chapters": case.must, "chapters found": begins & case.must,
    }.items():  # fmt: skip
        for i in places:
            out[case.chapter[i]][name] += 1
    for t, i in zip(topics, [0, *sorted(begins)]):
        if t.tokens > case.cfg.max_tokens:
            out[case.chapter[i]]["too long"] += 1
            out[case.chapter[i]][f"too long: {t.oversize_reason}"] += 1
    return out


def f1(c: Counter) -> float:
    return 200 * c["right"] / (c["made"] + c["changes"]) if c["made"] + c["changes"] else 0.0


def difference(usual: dict[float, list[Counter]], other: list[Counter]) -> tuple[np.ndarray, np.ndarray]:
    """Points of F1 by which the second is better than the usual way: as it is, and with as many cuts. Each of them with the
    range that holds 95 % of what other chapters of this kind give."""

    def number(name: str, counters: list[Counter]) -> np.ndarray:
        return picked @ [c[name] for c in counters]

    n = len(other)
    picked = np.vstack([np.ones(n, dtype=int), np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=2000)])  # all, then resampled
    changes, made = number("changes", other), number("made", other)
    both = [200 * number("right", c) / np.maximum(number("made", c) + changes, 1) for c in (other, usual[ChunkingConfig().breakpoint_percentile])]
    curve = [(number("made", c), number("right", c)) for c in usual.values()]
    as_many = [np.interp(m, np.maximum.accumulate(xs), ys) for m, xs, ys in zip(made, *(np.array(v).T for v in zip(*curve)))]
    found = both[0] - both[1], both[0] - 200 * np.array(as_many) / np.maximum(made + changes, 1)
    return tuple(np.array([f[0], *np.percentile(f[1:], [2.5, 97.5])]) for f in found)


def row(way: str, c: Counter, asked: str = "", cpu: float = 0) -> str:
    def share(part: str, whole: str) -> str:
        return f"{c[part]}/{c[whole]}" + (f" {100 * c[part] / c[whole]:3.0f} %" if c[whole] else "    –")

    chapters = f"{c['chapters found']}/{c['chapters']}"
    return f"  {way:22}{share('right', 'made'):>14}{share('right', 'changes'):>14}{f1(c):>7.1f}{c['broken']:>8}{chapters:>10}{c['lost']:>6}{c['too long']:>10}{asked:>13}{cpu:>8.0f} ms"


def compare(cases: list[Case], embedder: Known | None, held_out: bool, rounds: int = 3) -> dict[str, list[Counter]]:
    """Prints a line per way, and returns what came of every chapter that counts."""
    found, asked, cpu = {}, {}, {}
    for way, divide in WAYS.items():
        if embedder:
            embedder.forget()
        found[way] = chapters(cases, embedder, divide, held_out)
        asked[way] = f"{embedder.requests}, {len(embedder.asked)}" if embedder else "–"
    for _ in range(rounds):  # by turns, so that a busy moment of the computer doesn't count for only one of them
        for way, divide in WAYS.items():
            start = time.process_time()
            for case in cases:
                run(case, embedder, divide)
            cpu[way] = min(cpu.get(way, 1e9), 1000 * (time.process_time() - start))
    for way, counters in found.items():
        print(row(way, sum(counters, Counter()), asked[way], cpu[way]))
    return found


def chapters(cases: list[Case], embedder: Known | None, divide, held_out: bool) -> list[Counter]:
    return [c for case in cases for n, c in count(case, run(case, embedder, divide)).items() if (n in case.held_out) == held_out]


def run(case: Case, embedder: Embeddings | None, divide) -> list[Topic]:
    return segmentation.segment(list(case.blocks), case.cfg, embedder, case.name, divide)


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options.add_argument("documents", nargs="*", type=Path, help="folders of converted documents, such as out/book")
    options.add_argument("--embeddings", choices=("none", "local"), default="none")
    options.add_argument("--vectors", type=Path, help="folder that keeps the vectors for the next run")
    options.add_argument("--held-out", action="store_true", help="show the held-out chapters instead of the others")
    args = options.parse_args()

    segmentation.infer_heading_levels = lambda blocks: None  # they are known, and hiding some must not change the others
    source = lazy_embeddings(EmbeddingsConfig(provider=args.embeddings), args.vectors)
    embedder = Known(source) if source else None
    print(f"{'held-out' if args.held_out else 'development'} chapters, embeddings: {args.embeddings}")
    print(f"  {'':22}{'cuts':>14}{'found':>14}{'F1':>7}{'broken':>8}{'chapters':>10}{'lost':>6}{'too long':>10}{'asked':>13}{'CPU':>11}")
    everything: dict[str, list[Counter]] = {way: [] for way in WAYS}
    usual: dict[float, list[Counter]] = {p: [] for p in PERCENTILES}
    groups = [("labelled chapters", s, list(labelled_chapters(*s))) for s in CHAPTER_SIZES]
    groups += [(folder, s, [document(folder, *s)]) for folder in args.documents for s in DOCUMENT_SIZES]
    for name, (max_tokens, min_tokens), cases in groups:
        print(f"{name if isinstance(name, str) else cases[0].name[:40]}, max_tokens {max_tokens}, min_tokens {min_tokens}")
        for way, counters in compare(cases, embedder, args.held_out).items():
            everything[way] += counters
        for p in PERCENTILES:
            finer = [replace(c, cfg=c.cfg.model_copy(update={"breakpoint_percentile": p})) for c in cases]
            usual[p] += chapters(finer, embedder, greedy, args.held_out)
    print("all")
    for way, counters in everything.items():
        print(row(way, sum(counters, Counter())).removesuffix("       0 ms"))
        print(*(f"      {name}: {n}" for name, n in sorted(sum(counters, Counter()).items()) if name.startswith("too long: ")), sep="\n", end="\n" if any(c["too long"] for c in counters) else "")
    print("the usual way with other values of breakpoint_percentile")
    for p, counters in usual.items():
        print(row(str(p), sum(counters, Counter())).removesuffix("       0 ms"))
    print("points of F1 by which the optimal way is better, and what 95 % of resampled chapters give")
    for name, (better, low, high) in zip(("as they are", "with as many cuts"), difference(usual, everything["optimal"])):
        print(f"  {name:22}{better:+.1f}  ({low:+.1f} to {high:+.1f})")


if __name__ == "__main__":
    main()
