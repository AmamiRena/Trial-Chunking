"""Embedding-driven refinement: split oversized sections, merge undersized ones.

Splitting works on *units* (a paragraph plus any table/formula/picture glued to it), never on
sentences, so atomic blocks can't be cut. Without an embedder, splits fall back to token balance.
"""

from __future__ import annotations

import logging
import re

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import ChunkingConfig
from ..ir import Block, Topic

log = logging.getLogger(__name__)

_FOLLOW_ON = ("where", "with", "here", "and ", "so ", "i.e", "e.g", "thus", "hence")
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


def _embed(embedder: Embeddings, texts: list[str]) -> np.ndarray:
    vecs = np.asarray(embedder.embed_documents([t or " " for t in texts]), dtype=float)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms)


def boundary_distances(units: list[list[Block]], embedder: Embeddings | None, window: int = 2) -> np.ndarray:
    """Cosine distance across each boundary, comparing `window` units on either side."""
    n = len(units)
    if embedder is None or n < 2:
        return np.zeros(max(n - 1, 0))
    vecs = _embed(embedder, [" ".join(b.plain for b in u) for u in units])
    dists = np.empty(n - 1)
    for i in range(n - 1):
        left = vecs[max(0, i - window + 1) : i + 1].mean(axis=0)
        right = vecs[i + 1 : i + 1 + window].mean(axis=0)
        dists[i] = 1 - left @ right / (np.linalg.norm(left) * np.linalg.norm(right) or 1)
    return dists


def partition(sizes: list[int], dists: np.ndarray, cfg: ChunkingConfig, semantic: bool) -> list[tuple[int, int]]:
    """Return [lo, hi) unit ranges with every range <= max_tokens where possible."""
    n = len(sizes)
    prefix = np.concatenate([[0], np.cumsum(sizes)])

    def seg_sizes(cuts: list[int]) -> list[int]:
        edges = [0, *[c + 1 for c in sorted(cuts)], n]
        return [int(prefix[b] - prefix[a]) for a, b in zip(edges, edges[1:])]

    # 1) cut at strong topic shifts (top percentile) that keep every piece >= min_tokens
    cuts: list[int] = []
    if semantic and n > 1:
        threshold = np.percentile(dists, cfg.breakpoint_percentile)
        for i in np.argsort(-dists):
            if dists[i] < threshold:
                break
            if min(seg_sizes([*cuts, int(i)])) >= cfg.min_tokens:
                cuts.append(int(i))
    edges = [0, *[c + 1 for c in sorted(cuts)], n]

    # 2) bisect anything still too large at its best boundary
    def bisect(lo: int, hi: int) -> list[tuple[int, int]]:
        total = prefix[hi] - prefix[lo]
        if total <= cfg.max_tokens or hi - lo == 1:
            return [(lo, hi)]

        def score(i: int) -> tuple[bool, float]:
            left = prefix[i + 1] - prefix[lo]
            right = total - left
            ok = min(left, right) >= cfg.min_tokens
            return ok, float(dists[i]) + 0.5 * min(left, right) / total

        best = max(range(lo, hi - 1), key=score)
        return bisect(lo, best + 1) + bisect(best + 1, hi)

    out: list[tuple[int, int]] = []
    for a, b in zip(edges, edges[1:]):
        out.extend(bisect(a, b))
    return out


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


def split_oversized(topic: Topic, embedder: Embeddings | None, cfg: ChunkingConfig) -> list[Topic]:
    if topic.tokens <= cfg.max_tokens:
        return [topic]
    units = make_units(topic.blocks)
    if len(units) == 1:
        log.warning("Topic %r is %d tokens but cannot be split (single atomic unit)", topic.title, topic.tokens)
        return [topic]
    dists = boundary_distances(units, embedder)
    ranges = partition([sum(b.tokens for b in u) for u in units], dists, cfg, semantic=embedder is not None)
    pieces = []
    for k, (lo, hi) in enumerate(ranges, start=1):
        blocks = [b for u in units[lo:hi] for b in u]
        sub = _piece_title(blocks, _open_headings([b for u in units[:lo] for b in u])) if k > 1 else None
        if sub:  # a sub-heading of the section: keep the section and all headings between in the breadcrumb
            title, above = sub
            above = above[1:] if above and above[0] == topic.title else above
            pieces.append(Topic(title=title, path=[*topic.path, topic.title, *above], blocks=blocks))
        else:
            title = topic.title if k == 1 else f"{topic.title} (part {k})"
            pieces.append(Topic(title=title, path=list(topic.path), blocks=blocks))
    for p in pieces:
        if p.tokens > cfg.max_tokens:
            log.warning("Topic %r stays at %d tokens (atomic content exceeds max_tokens)", p.title, p.tokens)
    return pieces


def merge_undersized(topics: list[Topic], embedder: Embeddings | None, cfg: ChunkingConfig) -> list[Topic]:
    """Fold topics below min_tokens into the most similar neighbour that still fits."""
    topics = list(topics)
    vecs = list(_embed(embedder, [t.plain for t in topics])) if embedder and topics else None

    def sim(i: int, j: int) -> float:
        return float(vecs[i] @ vecs[j]) if vecs is not None else 0.0

    i = 0
    while i < len(topics):
        t = topics[i]
        if t.tokens >= cfg.min_tokens or len(topics) == 1:
            i += 1
            continue
        heading_only = all(b.kind == "heading" for b in t.blocks)
        options = []
        for j in (i - 1, i + 1):
            if not 0 <= j < len(topics) or t.tokens + topics[j].tokens > cfg.max_tokens:
                continue
            same_parent = topics[j].path == t.path
            earlier, later = (topics[j], t) if j < i else (t, topics[j])
            if not same_parent and later.blocks[0].pinned and any(b.kind != "heading" for b in earlier.blocks):
                continue  # the end of one chapter must not be filed under the next
            s = sim(i, j)
            if same_parent or s >= cfg.merge_similarity or heading_only or vecs is None:
                # a bare heading belongs with what follows it
                options.append((heading_only and j == i + 1, same_parent, s, j))
        if not options:
            i += 1
            continue
        j = max(options)[-1]
        a, b = sorted((i, j))
        keep = topics[b] if j > i else topics[a]  # absorbing topic keeps its title and path
        merged = Topic(title=keep.title, path=keep.path, blocks=topics[a].blocks + topics[b].blocks)
        topics[a : b + 1] = [merged]
        if vecs is not None:
            combined = vecs[a] + vecs[b]
            vecs[a : b + 1] = [combined / (np.linalg.norm(combined) or 1)]
        i = max(a - 1, 0)  # the merged topic may still be small, or now absorb a neighbour
    return topics
