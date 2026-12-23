"""Edges that can be read straight off the document: heading hierarchy, order, "see Figure 2.1"."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..ir import Topic


@dataclass
class Edge:
    """src -> dst, as topic positions. Reads "src <type> dst", e.g. src `prerequisite` dst = read dst first."""

    src: int
    dst: int
    type: str
    method: str
    confidence: float
    via: list[str] = field(default_factory=list)  # concept ids or reference labels behind the edge
    evidence: str = ""
    score: float | None = None  # `similar` only: cosine after removing the document's mean vector


_PART = re.compile(r"^(?P<base>.+) \(part (?P<k>\d+)\)$")  # titles made by segment.semantic.split_oversized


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
_TAG = re.compile(rf"\\tag\s*\{{\s*\(?({_NUM})\)?\s*\}}|\(\s*({_NUM})\s*\)\s*(?:\$\$)?\s*$")
_HEADING_NUM = re.compile(rf"^\s*(?P<word>chapter|section)?\s*(?P<num>{_NUM})[.):]?\s+\S", re.I)
_BANKRUPTCY = re.compile(r"bankrupt|reorgani[sz]|creditor|\bfil(?:ed|es?|ing)\b|liquidat|insolven", re.I)


def _kind(word: str) -> str:
    w = word.lower()
    kind = _KINDS.get(w[:3]) or _KINDS[w[:2]]
    return "section" if kind == "chapter" else kind  # "Chapter 2" and "Section 2" name the same heading


def _anchors(topics: list[Topic]) -> dict[tuple[str, str], int]:
    """(kind, number) -> topic holding that figure / table / equation / numbered heading."""
    found: dict[tuple[str, str], int] = {}
    for i, t in enumerate(topics):
        # A bare "2. Debt Maturity" is usually a list-style sub-heading, so single numbers only
        # count for chapters: breadcrumb entries, top-level titles, or an explicit "Chapter 2".
        tops = {*t.path, *([] if t.path else [t.title])}
        for text in [*t.path, t.title, *(b.md for b in t.blocks if b.kind == "heading")]:
            m = _HEADING_NUM.match(text)
            if m and ("." in m["num"] or m["word"] or text in tops):
                found.setdefault(("section", m["num"]), i)
        for b in t.blocks:
            m = _CAPTION.match(b.caption if b.kind in ("picture", "table") else b.md if b.kind == "text" else "")
            if m:
                found.setdefault((_kind(m["kind"]), m["num"]), i)
            if b.kind == "formula" and (m := _TAG.search(b.md)):
                found.setdefault(("equation", m[1] or m[2]), i)
    for i, t in enumerate(topics):  # caption lost in extraction: "... as shown in figure 1.3:" then a bare picture
        for before, pic in zip(t.blocks, t.blocks[1:]):
            if pic.kind == "picture" and pic.caption in ("", "figure") and before.kind in ("text", "list"):
                figures = [m["num"] for m in _REF.finditer(before.md) if _kind(m["kind"]) == "figure"]
                if figures:
                    found.setdefault(("figure", figures[-1]), i)
    return found


def snippet(text: str, start: int, end: int, width: int = 70) -> str:
    lo, hi = max(0, start - width), min(len(text), end + width)
    body = " ".join(text[lo:hi].split())
    return ("…" if lo else "") + body + ("…" if hi < len(text) else "")


def reference_edges(topics: list[Topic], confidence: float) -> tuple[list[Edge], list[dict]]:
    """Resolve "see Section 3.2" / "Figure 4"; also return references whose target isn't in this document."""
    anchors = _anchors(topics)
    edges: dict[tuple[int, int], Edge] = {}
    unresolved: dict[tuple[int, str], dict] = {}
    for i, t in enumerate(topics):
        for b in t.blocks:
            if b.kind not in ("text", "list"):
                continue
            for m in _REF.finditer(b.md):
                plural = m["kind"].rstrip(".").lower().endswith("s")  # "Table 2, 30 years" is not two tables
                nums = [m["num"], *(re.findall(_NUM, m["more"]) if plural else [])]
                kind = _kind(m["kind"])
                if m["kind"].lower().startswith("chapter") and m["num"] in ("7", "11", "13") and _BANKRUPTCY.search(b.md):
                    continue  # U.S. Bankruptcy Code, not a chapter of this book
                for num in nums:
                    label = f"{'chapter' if m['kind'].lower().startswith('chap') else kind} {num}"
                    dst = anchors.get((kind, num))
                    if dst is None:
                        unresolved.setdefault((i, label), {"topic": i, "ref": label, "evidence": snippet(b.md, *m.span())})
                    elif dst != i:
                        e = edges.setdefault((i, dst), Edge(i, dst, "references", "reference", confidence, evidence=snippet(b.md, *m.span())))
                        if label not in e.via:
                            e.via.append(label)
    return list(edges.values()), list(unresolved.values())
