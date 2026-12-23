"""Edges that can be read straight off the document: heading hierarchy, order, "see Figure 2.1"."""

from __future__ import annotations

import re
from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TypeVar

from ..ir import Block, Topic

T = TypeVar("T")

INFERRED = {"prerequisite", "defined_later", "also_defines", "similar"}  # the others are what the document says itself


@dataclass
class Edge:
    """src -> dst, as topic positions. Reads "src <type> dst"; `prerequisite`: src uses what dst has defined before."""

    src: int
    dst: int
    type: str
    method: str
    confidence: float  # weight of this kind of evidence, for ranking
    via: list[str] = field(default_factory=list)  # concept ids or reference labels behind the edge
    evidence: str = ""
    score: float | None = None  # `similar` only: cosine after removing the document's mean vector
    role: str = ""  # what dst has of the concept: a "definition", a "heading" that names it, or only a "mention"
    block_id: str = ""  # where the evidence is, in src
    target_block_id: str = ""  # what it leads to, in dst


_PART = re.compile(r"^(?P<base>.+) \(part (?P<k>\d+)\)$")  # titles made by segment.semantic.split_oversized


def section(t: Topic) -> tuple[str, ...]:
    """The headings of a topic, the outermost first and its own last. All parts of a section that was split have the same."""
    m = _PART.match(t.title)
    return (*t.path, m["base"] if m else t.title)


def closest(places: Mapping[T, Iterable[int]], i: int, topics: list[Topic]) -> list[T]:
    """Which of several things with one name topic ``i`` can mean: those in the smallest section around it that has any.
    ``places``: the topics in which each of them is."""

    def shared(j: int) -> tuple[bool, int, bool]:
        a, b = topics[i], topics[j]
        pairs = list(zip(section(a), section(b)))
        depth = next((k for k, (x, y) in enumerate(pairs) if x != y), len(pairs))
        return i == j, depth, a.chapter_id is not None and a.chapter_id == b.chapter_id

    near = {thing: max(map(shared, where)) for thing, where in places.items()}
    best = max(near.values(), default=None)
    return [thing for thing in near if near[thing] == best]


def structural_edges(topics: list[Topic]) -> list[Edge]:
    """`next` (reading order), `parent` (nearest ancestor that is a topic), `continues` (part k -> part k-1)."""
    edges = [Edge(i, i + 1, "next", "structural", 1.0) for i in range(len(topics) - 1)]
    seen: dict[tuple[str, ...], int] = {}  # breadcrumb + title -> latest topic, so repeated titles bind locally
    for i, t in enumerate(topics):
        for depth in range(len(t.path), 0, -1):
            parent = seen.get(tuple(t.path[:depth]))
            if parent is not None:
                edges.append(Edge(i, parent, "parent", "structural", 1.0))
                break
        m = _PART.match(t.title)
        prev = seen.get((*t.path, m["base"])) if m else None
        if prev is not None:
            edges.append(Edge(i, prev, "continues", "structural", 1.0))
            seen[(*t.path, m["base"])] = i
        seen[(*t.path, t.title)] = i
    return edges


_KINDS = {"fig": "figure", "tab": "table", "exh": "exhibit", "equ": "equation", "eq": "equation", "sec": "section", "cha": "chapter"}
_NAME = r"(?P<kind>figures?|figs?\.|tables?|exhibits?|equations?|eqs?\.|sections?|chapters?)"
_NUM = r"\d+(?:\.\d+)*"
_REF = re.compile(rf"\b{_NAME}\s*\(?(?P<num>{_NUM})\)?(?P<more>(?:(?:\s*,\s*(?:and\s+)?|\s+(?:and|or|to)\s+|\s*[-–]\s*)\(?{_NUM}\)?)*)", re.I)
_CAPTION = re.compile(rf"^[*_\s]*(?P<kind>figure|fig\.|table|exhibit)\s*(?P<num>{_NUM})\s*(?:[:.–—-]|[*_]|$)", re.I)
_CONTINUED = re.compile(r"\bcont(?:inued|'d|d?\.)", re.I)
_TAG = re.compile(rf"\\tag\s*\{{\s*\(?({_NUM})\)?\s*\}}|\(\s*({_NUM})\s*\)\s*(?:\$\$)?\s*$")
_HEADING_NUM = re.compile(rf"^\s*(?P<word>section\s*)?(?P<num>{_NUM})[.):]?\s+\S", re.I)
_CHAPTER = re.compile(r"^\W*chapter\s+(?P<num>\d+)(?!\.?\d)(?P<title>.*\w)?", re.I)
_BANKRUPTCY = re.compile(r"bankrupt|reorgani[sz]|creditor|\bfil(?:ed|es?|ing)\b|liquidat|insolven", re.I)


def _kind(word: str) -> str:
    w = word.lower()
    return _KINDS.get(w[:3]) or _KINDS[w[:2]]


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _headings(t: Topic) -> Iterator[tuple[tuple[str, ...], bool, Block | None]]:
    """(a heading with those above it, whether others are below it or it is a top one, its block)"""
    here = section(t)
    blocks = {b.md: b for b in reversed(t.blocks) if b.kind == "heading"}
    for k, text in enumerate(here):
        yield here[: k + 1], k < len(here) - 1 or k == 0, blocks.get(text)
    above = [(0, here[-1])]
    for b in t.blocks:
        if b.kind == "heading" and b.md in here:
            above = [(b.level, here[-1])]
        elif b.kind == "heading":
            above = [x for x in above if x[0] < b.level] + [(b.level, b.md)]
            yield (*t.path, *(text for _, text in above)), False, b
        elif b.kind == "text" and (m := _CHAPTER.match(b.md)) and not m["title"]:
            yield (*t.path, b.md), False, b  # "CHAPTER 3" on a line of its own, near the title


_Label = tuple[str, str]  # ("figure", "1.3")


def _anchors(topics: list[Topic]) -> dict[_Label, dict[int, Block | None]]:
    """What a reference can lead to: (kind, number) -> the topics that have such a chapter, section, figure, table or
    equation, and the block it is. What is named several times, like a chapter on each of its pages, counts where it begins."""
    found: dict[_Label, dict[int, Block | None]] = {}
    seen = set()

    def add(kind: str, num: str, i: int, b: Block | None, same: Hashable) -> None:
        if (kind, num, same) not in seen:
            seen.add((kind, num, same))
            found.setdefault((kind, num), {}).setdefault(i, b)

    lost: dict[_Label, dict[int, Block | None]] = {}
    for i, t in enumerate(topics):
        for place, outer, b in _headings(t):
            words = tuple(map(_words, place))
            if m := _CHAPTER.match(place[-1]):
                add("chapter", m["num"], i, b, words[:-1][: len(t.path)])
            # A bare "2. Debt Maturity" is usually a list-style sub-heading, so single numbers only count for outer headings
            elif (m := _HEADING_NUM.match(place[-1])) and ("." in m["num"] or m["word"] or outer):
                add("section", m["num"], i, b, words)
        for before, b, after in zip([None, *t.blocks], t.blocks, [*t.blocks[1:], None]):
            shown = b.kind in ("picture", "table")
            m = _CAPTION.match(b.caption if shown else b.md if b.kind == "text" else "")
            if m and not (_CONTINUED.search(b.caption or b.md) and (_kind(m["kind"]), m["num"]) in found):
                beside = [x for x in (after, before) if x and x.kind in ("picture", "table") and not _CAPTION.match(x.caption)]
                add(_kind(m["kind"]), m["num"], i, b if shown or not beside else beside[0], i)
            if b.kind == "formula" and (m := _TAG.search(b.md)):
                add("equation", m[1] or m[2], i, b, i)
            if after and after.kind == "picture" and after.caption in ("", "figure") and b.kind in ("text", "list"):
                # caption lost in extraction: "... as shown in figure 1.3:" then a bare picture
                if figures := [m["num"] for m in _REF.finditer(b.md) if _kind(m["kind"]) == "figure"]:
                    lost.setdefault(("figure", figures[-1]), {i: after})
    return lost | found


def snippet(text: str, start: int, end: int, width: int = 70) -> str:
    lo, hi = max(0, start - width), min(len(text), end + width)
    body = " ".join(text[lo:hi].split())
    return ("…" if lo else "") + body + ("…" if hi < len(text) else "")


def reference_edges(topics: list[Topic], confidence: float) -> tuple[list[Edge], list[dict]]:
    """Resolve "see Section 3.2" / "Figure 4". Also returns the references that can't be: with ``candidates`` if several
    topics have something of this name and none of them is closer than the others, else it isn't in this document."""
    anchors = _anchors(topics)
    chapters = any(kind == "chapter" for kind, _ in anchors)
    headings = {_words(h) for t in topics for h in [*section(t), *(b.md for b in t.blocks if b.kind == "heading")]}
    edges: dict[tuple[int, int], Edge] = {}
    unresolved: dict[tuple[int, str], dict] = {}
    for i, t in enumerate(topics):
        for b in t.blocks:
            if b.kind not in ("text", "list") or _words(b.md) in headings:  # a page header refers to nothing
                continue
            for m in _REF.finditer(b.md):
                plural = m["kind"].rstrip(".").lower().endswith("s")  # "Table 2, 30 years" is not two tables
                nums = [m["num"], *(re.findall(_NUM, m["more"]) if plural else [])]
                kind = _kind(m["kind"])
                if kind == "chapter" and m["num"] in ("7", "11", "13") and _BANKRUPTCY.search(b.md):
                    continue  # U.S. Bankruptcy Code, not a chapter of this book
                for num in nums:
                    # without any "Chapter 2: Bonds", it is the heading "2 Bonds"
                    places = anchors.get(("section" if kind == "chapter" and not chapters else kind, num), {})
                    near = closest({j: [j] for j in places}, i, topics)
                    near = [j for j in near if places[j] is None or places[j].kind != "text"] or near  # not the list of figures
                    label, quote = f"{kind} {num}", snippet(b.md, *m.span())
                    if len(near) != 1:
                        missing = {"topic": i, "ref": label, "evidence": quote, "block_id": b.source.id}
                        unresolved.setdefault((i, label), missing | ({"candidates": near} if near else {}))
                    elif (dst := near[0]) != i:
                        target = places[dst].source.id if places[dst] else ""
                        new = Edge(i, dst, "references", "reference", confidence, evidence=quote, block_id=b.source.id, target_block_id=target)
                        e = edges.setdefault((i, dst), new)
                        if label not in e.via:
                            e.via.append(label)
    return list(edges.values()), list(unresolved.values())
