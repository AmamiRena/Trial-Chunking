"""Embedding-driven refinement: split oversized sections, merge undersized ones.

Splitting works on *units* (a paragraph plus any table/formula/picture glued to it), never on
sentences, so atomic blocks can't be cut. Without an embedder, or where its vectors say nothing, splits
fall back to token balance. Texts are only embedded where the result decides something, and then all of them (see windows.py).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import ChunkingConfig
from ..ir import Block, Topic
from .windows import PIECE_TOKENS, SPLIT, unit_rows, weighted_sums, windows

log = logging.getLogger(__name__)

_FOLLOW_ON = ("where", "with", "here", "and ", "so ", "i.e", "e.g", "thus", "hence")
FLAT = 1e-6  # distances that differ by less don't say where the subject changes
_BOLD_LEAD = re.compile(r"^\*\*(.{3,80}?)\*\*")


def make_units(blocks: list[Block]) -> list[list[Block]]:
    units: list[list[Block]] = []
    for b in blocks:
        prev = units[-1][-1] if units else None
        glue = prev is not None and (
            b.atomic  # table/formula/picture/code stays with the paragraph introducing it
            or prev.kind == "heading"  # a heading stays with its first content
            or prev.md.rstrip().endswith(":")
            or (prev.kind == "formula" and b.md.lstrip().lower().startswith(_FOLLOW_ON))
        )
        if glue:
            units[-1].append(b)
        else:
            units.append([b])
    return units


def _sums(embedder: Embeddings, passages: list[list[list[Block]]]) -> np.ndarray:
    """For each passage (some units) what weighted_sums makes of it."""
    budget = getattr(embedder, "piece_tokens", PIECE_TOKENS)
    return weighted_sums(embedder, [windows(units, budget, SPLIT) for units in passages])


def boundary_distances(units: list[list[Block]], embedder: Embeddings | None, window: int = 2) -> np.ndarray:
    """Cosine distance across each boundary, comparing `window` units on either side. Where one side has nothing to go by
    (only pictures without a caption, say), it is the median of the others: no sign of a change, and none against it."""
    n = len(units)
    if embedder is None or n < 3:  # a single boundary leaves nothing to compare
        return np.zeros(max(n - 1, 0))
    sums = _sums(embedder, [[u] for u in units])
    left = unit_rows(np.stack([sums[max(0, i - window) : i].sum(axis=0) for i in range(1, n)]))
    right = unit_rows(np.stack([sums[i : i + window].sum(axis=0) for i in range(1, n)]))
    dists = 1 - (left * right).sum(axis=1)
    known = left.any(axis=1) & right.any(axis=1)
    dists[~known] = np.median(dists[known]) if known.any() else 0
    return dists


def _shifts(dists: np.ndarray, prefix: np.ndarray, percentile: float) -> list[int]:
    """Boundaries where the subject changes, strongest first: peaks above the median that reach the percentile.
    Neighbouring boundaries with the same distance count once, as the one nearest the middle of the section."""
    threshold, median = np.percentile(dists, percentile) - FLAT, np.median(dists)
    peaks = []
    start = 0
    while start < len(dists):
        end = start
        while end + 1 < len(dists) and abs(dists[end + 1] - dists[start]) < FLAT:
            end += 1
        around = [dists[i] for i in (start - 1, end + 1) if 0 <= i < len(dists)]
        if dists[start] > max([median, *around]) and dists[start] >= threshold:
            peaks.append(min(range(start, end + 1), key=lambda i: abs(prefix[i + 1] - prefix[-1] / 2)))
        start = end + 1
    return sorted(peaks, key=lambda i: -round(dists[i] / FLAT))  # stable: equal ones stay in reading order


def partition(sizes: list[int], dists: np.ndarray, cfg: ChunkingConfig, semantic: bool) -> list[tuple[int, int, str]]:
    """Return [lo, hi) unit ranges with every range <= max_tokens where possible, and why each begins there."""
    n = len(sizes)
    prefix = np.concatenate([[0], np.cumsum(sizes)])
    flat = not semantic or n < 3 or float(np.ptp(dists)) < FLAT

    # 1) cut at strong topic shifts that keep every piece >= min_tokens
    edges = [0, n]
    for i in [] if flat else _shifts(dists, prefix, cfg.breakpoint_percentile):
        with_cut = sorted([*edges, i + 1])
        if min(prefix[b] - prefix[a] for a, b in zip(with_cut, with_cut[1:])) >= cfg.min_tokens:
            edges = with_cut

    shifts = {*edges}

    # 2) bisect anything still too large at its best boundary; the first of equal ones
    def bisect(lo: int, hi: int) -> list[tuple[int, int]]:
        total = prefix[hi] - prefix[lo]
        if total <= cfg.max_tokens or hi - lo == 1:
            return [(lo, hi)]

        def score(i: int) -> tuple[bool, float]:
            left = prefix[i + 1] - prefix[lo]
            smaller = min(left, total - left)
            return bool(smaller >= cfg.min_tokens), round(0.5 * smaller / total + (0 if flat else dists[i]), 6)

        best = max(range(lo, hi - 1), key=score)
        return bisect(lo, best + 1) + bisect(best + 1, hi)

    ranges = [r for a, b in zip(edges, edges[1:]) for r in bisect(a, b)]
    return [(a, b, "topic_shift" if a in shifts else "size") for a, b in ranges]


Divide = Callable[[list[list[Block]], np.ndarray, ChunkingConfig, bool], list[tuple[int, int, str]]]


def greedy(units: list[list[Block]], dists: np.ndarray, cfg: ChunkingConfig, semantic: bool) -> list[tuple[int, int, str]]:
    return partition([sum(b.tokens for b in u) for u in units], dists, cfg, semantic)


def _piece_title(blocks: list[Block], open_headings: list[Block]) -> tuple[str, list[str]] | None:
    """Title of a piece from its first lines, and the headings above it (``open_headings`` = those
    open where the piece starts)."""
    for b in blocks[:3]:
        if b.kind == "heading":
            return b.md, [h.md for h in _open_headings([*open_headings, b])[:-1]]
        m = _BOLD_LEAD.match(b.md)
        if m:
            return m.group(1).rstrip(" .:"), [h.md for h in open_headings]
    return None


def _open_headings(blocks: list[Block]) -> list[Block]:
    """The headings still open after ``blocks``, outermost first."""
    stack: list[Block] = []
    for b in blocks:
        if b.kind == "heading":
            while stack and stack[-1].level >= b.level:
                stack.pop()
            stack.append(b)
    return stack


def split_oversized(topic: Topic, embedder: Embeddings | None, cfg: ChunkingConfig, divide: Divide = greedy) -> list[Topic]:
    """``divide`` decides between which units to cut; another way to do so is on trial in optimal.py."""
    if topic.tokens <= cfg.max_tokens:
        return [topic]
    units = make_units(topic.blocks)
    if len(units) == 1:
        log.warning("Topic %r is %d tokens but cannot be split (single atomic unit)", topic.title, topic.tokens)
        return [replace(topic, oversize_reason=_oversize_reason(topic.blocks, cfg))]
    dists = boundary_distances(units, embedder)
    ranges = divide(units, dists, cfg, embedder is not None)
    pieces = []
    for k, (lo, hi, reason) in enumerate(ranges, start=1):
        reason = reason if k > 1 else topic.split_reason
        blocks = [b for u in units[lo:hi] for b in u]
        sub = _piece_title(blocks, _open_headings([b for u in units[:lo] for b in u])) if k > 1 else None
        if sub:  # a sub-heading of the section: keep the section and all headings between in the breadcrumb
            title, above = sub
            above = above[1:] if above and above[0] == topic.title else above
            pieces.append(replace(topic, title=title, path=[*topic.path, topic.title, *above], blocks=blocks, split_reason=reason))
        else:
            title = topic.title if k == 1 else f"{topic.title} (part {k})"
            pieces.append(replace(topic, title=title, path=list(topic.path), blocks=blocks, split_reason=reason))
    for p in pieces:
        if p.tokens > cfg.max_tokens:
            p.oversize_reason = _oversize_reason(p.blocks, cfg)
            log.warning("Topic %r stays at %d tokens (atomic content exceeds max_tokens)", p.title, p.tokens)
    return pieces


def _oversize_reason(blocks: list[Block], cfg: ChunkingConfig) -> str:
    """What can't be cut: one block that is too long by itself, or several that belong together."""
    largest = max(blocks, key=lambda b: b.tokens)
    return f"long_{largest.kind}" if largest.tokens > cfg.max_tokens else "kept_together"


def _is_bare(topic: Topic) -> bool:
    return all(b.kind == "heading" for b in topic.blocks)


def _may_join(earlier: Topic, later: Topic) -> bool:
    """Whether two neighbours may become one topic at all, whatever their sizes and subjects."""
    same_chapter = None in (earlier.chapter, later.chapter) or earlier.chapter == later.chapter
    if _is_bare(earlier):  # a heading without text belongs to the first section below it, and to nothing else
        # a guessed level can't tell that section from a sibling, but a heading has to introduce something
        introduces = earlier.blocks[-1].guessed and later.path == earlier.path and same_chapter and not later.blocks[0].pinned
        return introduces or later.path[: len(earlier.path) + 1] == [*earlier.path, earlier.title]
    if _is_bare(later) or later.blocks[0].pinned:  # text must not be filed under a bookmark that comes after it
        return False
    return same_chapter


def merge_undersized(topics: list[Topic], embedder: Embeddings | None, cfg: ChunkingConfig) -> list[Topic]:
    """Fold topics below min_tokens into a neighbour that still fits: one with the same parent, else a similar one.

    Chapters and bookmarks are never crossed; a topic without a neighbour it may join stays small.
    """
    given, topics = topics, list(topics)
    made_of = [[k] for k in range(len(topics))]  # the given ones that each topic was joined from
    known: dict[int, np.ndarray] = {}  # what _sums makes of them

    def options(i: int) -> tuple[list[int], bool]:
        """The neighbours topic i may join, and whether they have the same parent. Those count before any other."""
        near = [
            j for j in (i - 1, i + 1)
            if 0 <= j < len(topics) and topics[i].tokens + topics[j].tokens <= cfg.max_tokens and _may_join(*(topics[k] for k in sorted((i, j))))
        ]  # fmt: skip
        related = [j for j in near if topics[j].path == topics[i].path or _is_bare(topics[min(i, j)])]
        return related or near, bool(related)

    def by_subject(found: list[int], related: bool) -> bool:
        """Whether it takes their subjects to decide which neighbour it is, or if it is any."""
        return embedder is not None and len(found) > (1 if related else 0)

    def embed(members: list[int]) -> None:
        if missing := [m for k in members for m in made_of[k] if m not in known]:
            known.update(zip(missing, _sums(embedder, [make_units(given[m].blocks) for m in missing])))

    def similarity(a: int, b: int) -> float:
        """Of everything two topics are made of; so it doesn't matter in which order they were joined."""
        one, other = (unit_rows(sum(known[m] for m in made_of[k])) for k in (a, b))
        return round(float((one * other).sum()), 6)

    def choose(i: int) -> int | None:
        found, related = options(i)
        if by_subject(found, related):
            embed([i, *found])
            score = {j: similarity(i, j) for j in found}
            found = [j for j in found if related or score[j] >= cfg.merge_similarity]
            return max(found, key=lambda j: (score[j], j), default=None)
        return max(found, default=None)

    needed = set()
    for i, t in enumerate(topics):
        if t.tokens < cfg.min_tokens and by_subject(*(found := options(i))):
            needed |= {i, *found[0]}
    embed(sorted(needed))  # all in one request; topics joined below seldom ask for more

    i = 0
    while i < len(topics):
        if topics[i].tokens >= cfg.min_tokens or (j := choose(i)) is None:
            i += 1
            continue
        a, b = sorted((i, j))
        # the absorbing topic keeps its title and path
        topics[a : b + 1] = [replace(topics[j], blocks=topics[a].blocks + topics[b].blocks, split_reason=topics[a].split_reason)]
        made_of[a : b + 1] = [made_of[a] + made_of[b]]
        i = max(a - 1, 0)  # the merged topic may still be small, or now absorb a neighbour
    return topics
