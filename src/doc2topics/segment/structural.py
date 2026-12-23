"""Heading tree -> sections. Pure functions over IR blocks; no models involved."""

from __future__ import annotations

import re
from statistics import median

import numpy as np

from ..ir import Block, Topic

# "3.2.1 Prepayment", "Chapter 4 ...", "2) Risk" -> depth from the numbering
_NUMBERED = re.compile(r"^\s*(?:(chapter|part|section)\s+)?(\d{1,3}(?:\.\d{1,3})*)[.):]?\s+\S", re.I)
_NUMBER_COLON = re.compile(r"^[A-Z].*\d:$")
# "Chapter 3", "CHAPTER 3: Bonds", "Part II", "Part Two"
_CHAPTER = re.compile(r"^\W*(chapter|part)\s+(?:\d{1,3}|[ivx]+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", re.I)


def clean_heading_text(text: str) -> str:
    """Drop a repeated running title: '1.6 Overview of Mortgages 1.6 Overvi' -> '1.6 Overview of Mortgages'."""
    def norm(s: str) -> str:
        return re.sub(r"[^0-9a-z]", "", s.lower())

    idx = text.find(text[:6], 1) if len(text) > 12 else -1
    if idx > 0 and norm(text[:idx]).startswith(norm(text[idx:])):
        return text[:idx].strip()
    return text


def _is_label(text: str) -> bool:
    """Run-in labels ('Key duties include:', ', including:') that layout models mistake for headings."""
    if _NUMBER_COLON.search(text):  # 'Solution #10.2:' is a title
        return False
    return text.endswith(":") or not text[:1].isalnum() or text[:1].islower()


def size_ranks(sizes: list[float]) -> list[int] | None:
    """Rank headings by font size (1 = largest), or None when the sizes don't show a hierarchy.

    Sizes are estimates, so nearby ones are grouped: ranks are the peaks of their density. Peaks of
    a single heading don't count; headings of unknown size (0) get the deepest rank.
    """
    known = np.log([s for s in sizes if s > 0])
    if len(known) < 2:
        return None
    bandwidth = 0.03  # 3 % of the size
    grid = np.arange(known.min() - 0.1, known.max() + 0.1, 0.005)
    density = np.exp(-0.5 * ((grid[:, None] - known[None, :]) / bandwidth) ** 2).sum(axis=1)

    peaks = [i for i in range(1, len(grid) - 1) if density[i - 1] < density[i] >= density[i + 1] and density[i] >= 1.5]
    kept: list[int] = []  # peaks separated by a real valley
    for i in peaks:
        if kept and density[kept[-1] : i].min() > 0.7 * min(density[kept[-1]], density[i]):
            kept[-1] = max(kept[-1], i, key=lambda k: density[k])
        else:
            kept.append(i)
    if len(kept) < 2:
        return None
    centres = grid[kept][::-1]  # largest first
    return [int(np.abs(centres - np.log(s)).argmin()) + 1 if s > 0 else len(centres) for s in sizes]


def infer_heading_levels(blocks: list[Block]) -> None:
    """Repair heading levels when the source reports a flat hierarchy (docling's PDF backend does).

    Levels come from the numbering or else the font sizes (see _infer_flat); sources with real levels
    (EPUB/HTML) are left alone apart from label cleanup. Headings pinned by the PDF's bookmarks keep
    their level, and the headings between them are nested below.
    """
    for b in blocks:
        if b.kind == "heading" and not b.pinned:
            b.md = clean_heading_text(b.md)
            if _is_label(b.md):
                b.kind, b.md, b.level = "text", f"**{b.md}**", 0
            b.md = b.md.rstrip(":") if b.kind == "heading" else b.md
            b.refresh()

    headings = [b for b in blocks if b.kind == "heading"]
    free = [b for b in headings if not b.pinned]
    if len({b.level for b in free}) == 1:
        _infer_flat(free)
    _nest_under_pinned(headings)


def _nest_under_pinned(headings: list[Block]) -> None:
    """Shift each run of headings so that its shallowest one sits just below the bookmark before it."""
    starts = [i for i, b in enumerate(headings) if b.pinned]
    for start, end in zip(starts, [*starts[1:], len(headings)]):
        run = headings[start + 1 : end]
        shift = headings[start].level + 1 - min((b.level for b in run), default=0)
        for b in run:
            b.level += shift


def _infer_flat(headings: list[Block]) -> None:
    """Levels for headings that all report the same one.

    With dotted numbering present ("1.4 Corporate Bonds"): "N." is a chapter when an "N.x" heading
    follows it, "N.x" sits at depth = dots + 1, unnumbered headings sit under the deepest numbered
    level, and other "N." headings (numbered lists of sub-points) go one deeper still.
    Without it, larger headings contain smaller ones, all below any "Chapter N" headings.
    """
    parsed = []
    for b in headings:
        b.guessed = True
        m = _NUMBERED.match(b.md)
        parsed.append((b, bool(_CHAPTER.match(b.md)), m.group(2) if m else None))

    dotted = [num for _, _, num in parsed if num and "." in num]
    if not dotted:
        chapters = any(is_chapter for _, is_chapter, _ in parsed)
        ranks = size_ranks([b.size for b in headings])
        for i, (b, is_chapter, num) in enumerate(parsed):
            level = ranks[i] if ranks else 1 if num else b.level
            b.level = 1 if is_chapter else level + chapters
        return

    numbered_ctx, plain_ctx = 1, 1  # level of the last numbered section / last non-list heading
    for i, (b, is_chapter, num) in enumerate(parsed):
        if is_chapter:
            b.level = numbered_ctx = plain_ctx = 1
        elif num and "." in num:
            b.level = numbered_ctx = plain_ctx = num.count(".") + 1
        elif num:
            nxt = next((n for _, _, n in parsed[i + 1 :] if n), None)
            if nxt and "." in nxt and nxt.split(".")[0] == num:
                b.level = numbered_ctx = plain_ctx = 1
            else:  # "1. Issuer Type": a numbered sub-point of the current heading
                b.level = plain_ctx + 1
        else:
            b.level = plain_ctx = numbered_ctx + 1


def _chapter_headings(headings: list[Block]) -> dict[int, str]:
    """id(heading) -> "part" or "chapter", where that is certain: the outermost bookmarks, "Chapter 3" or "Part II",
    and "3 Bonds" if a "3.1 ..." follows it, or follows another such heading of the same level."""
    root = min((b.level for b in headings if b.pinned), default=None)
    numbers = [m.group(2) if (m := _NUMBERED.match(b.md)) and not _CHAPTER.match(b.md) else "" for b in headings]
    levels, following = set(), ""
    for b, number in zip(reversed(headings), reversed(numbers)):
        if number.isdigit() and following.startswith(f"{number}."):
            levels.add(b.level)
        following = number or following
    kinds = {}
    for b, number in zip(headings, numbers):
        if m := _CHAPTER.match(b.md):
            kinds[id(b)] = m.group(1).lower()
        elif number.isdigit() and b.level in levels:
            kinds[id(b)] = "chapter"
        elif b.pinned and b.level == root:
            kinds[id(b)] = "part"
    return kinds


def chapter_regions(blocks: list[Block]) -> list[int]:
    """For every block the number of the chapter it is in. Everything before the first one is 0, and so is a whole
    document without reliable chapters.

    A chapter lasts until the next heading of its level or above, also if that isn't a chapter ("Appendix"). Parts may
    contain chapters; "Chapter 3 Summary" and "Part 1" of an exercise inside a chapter don't begin a new one.
    """
    kinds = _chapter_headings([b for b in blocks if b.kind == "heading"])
    regions, number = [], 0
    current: list[tuple[int, str]] = []  # (level, kind) of the part and chapter we are in
    for b in blocks:
        if b.kind == "heading":
            around = [c for c in current if c[0] < b.level]
            kind = kinds.get(id(b))
            begins = not around if kind == "part" else kind == "chapter" and all(k == "part" for _, k in around)
            number += begins or len(around) < len(current)
            current = [*around, (b.level, kind)] if begins else around
        regions.append(number)
    return regions


def build_sections(blocks: list[Block], split_level: int, doc_title: str) -> list[Topic]:
    """Start a new topic at every heading with level <= split_level; deeper headings stay inline."""
    topics: list[Topic] = []
    stack: list[tuple[int, str]] = []  # (level, title) of open ancestor headings
    current: Topic | None = None
    for b in blocks:
        if b.kind == "heading" and b.level <= split_level:
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            current = Topic(title=b.md, path=[t for _, t in stack], blocks=[b])
            topics.append(current)
            stack.append((b.level, b.md))
            continue
        if current is None:  # content before the first heading
            current = Topic(title=doc_title, path=[], blocks=[], split_reason="start")
            topics.append(current)
        current.blocks.append(b)
    return topics


def choose_split_level(blocks: list[Block], max_tokens: int) -> int:
    """Shallowest heading level whose median section fits in max_tokens."""
    levels = sorted({b.level for b in blocks if b.kind == "heading"})
    if not levels:
        return 0
    for level in levels:
        sizes = [t.tokens for t in build_sections(blocks, level, "")]
        if median(sizes) <= max_tokens:
            return level
    return levels[-1]


def split_at_subheadings(topic: Topic, max_tokens: int) -> list[Topic]:
    """Cut an oversized section at its own sub-headings, level by level, until the parts fit."""
    deeper = [b.level for b in topic.blocks[1:] if b.kind == "heading"]
    if topic.tokens <= max_tokens or not deeper:
        return [topic]
    parts = build_sections(topic.blocks, min(deeper), topic.title)
    for part in parts:
        part.path = [*topic.path, *part.path]
        part.split_reason = topic.split_reason if part is parts[0] else "subheading"
    return [p for part in parts for p in split_at_subheadings(part, max_tokens)]
