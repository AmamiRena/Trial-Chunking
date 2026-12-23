"""`similar` edges: topics about the same thing that share no defined term, found with embeddings.

Raw cosine scores are misleading inside one document: everything is on the same subject, so all pairs
score high and summaries ("Conclusion") resemble everything. Subtracting the document's mean vector
first leaves what is specific to each topic. Links must then be mutual nearest neighbours and above a
percentile of this document's own scores, so no absolute threshold has to fit every embedding model.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..config import RelateConfig
from ..ir import Block, Topic, count_tokens
from ..segment.semantic import make_units
from .links import Edge

log = logging.getLogger(__name__)


def _text(b: Block) -> str:
    """Author's words only: picture descriptions are generated, and gone when topics are re-read from disk."""
    if b.kind == "picture":
        return b.caption
    return b.plain


def pieces(topic: Topic, max_tokens: int) -> list[str]:
    """The topic as consecutive texts of about max_tokens, cut between paragraph units."""
    blocks = list(topic.blocks)
    if not blocks or blocks[0].kind != "heading":  # as rendered, so fresh and re-read topics embed the same text
        blocks.insert(0, Block(kind="heading", md=topic.title, level=1))
    out: list[list[str]] = []
    size = 0
    for unit in make_units(blocks):
        text = "\n".join(filter(None, map(_text, unit)))
        n = count_tokens(text)
        if not out or size + n > max_tokens:
            out.append([])
            size = 0
        out[-1].append(text)
        size += n
    return [t for p in out if (t := "\n".join(p).strip())]


def _unit_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            return dict(zip(data["keys"].tolist(), data["vectors"], strict=True))
    except Exception as e:
        log.warning("Ignoring unreadable embedding cache %s: %s", path, e)
        return {}


def topic_vectors(
    topics: list[Topic], embed: Callable[[list[str]], list[list[float]]], cache: Path, piece_tokens: int
) -> np.ndarray:
    """One unit vector per topic (mean of its pieces). `embed` is only called for texts not in the cache."""
    texts = [pieces(t, piece_tokens) for t in topics]
    keys = [[hashlib.sha1(p.encode()).hexdigest() for p in ps] for ps in texts]
    known = _load_cache(cache)
    missing = {k: p for ks, ps in zip(keys, texts) for k, p in zip(ks, ps) if k not in known}
    if missing:
        known.update(zip(missing, np.asarray(embed(list(missing.values())), dtype=np.float32), strict=True))
        current = {k: known[k] for ks in keys for k in ks}  # drops texts of earlier chunkings
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, keys=np.array(list(current)), vectors=np.stack(list(current.values())))
    return _unit_rows(np.stack([_unit_rows(np.stack([known[k] for k in ks])).mean(axis=0) for ks in keys]))


def similar_edges(vectors: np.ndarray, structure: list[Edge], cfg: RelateConfig) -> list[Edge]:
    """Mutual nearest neighbours that the document structure doesn't already connect (later -> earlier topic)."""
    n = len(vectors)
    if n < cfg.similar_min_topics or cfg.max_similar_edges == 0:
        return []
    centered = _unit_rows(vectors - vectors.mean(axis=0))
    scores = centered @ centered.T

    eligible = ~np.eye(n, dtype=bool)
    split_root = list(range(n))  # all parts of one split section count as the same topic
    for e in structure:
        eligible[e.src, e.dst] = eligible[e.dst, e.src] = False
        if e.type == "continues":
            split_root[e.src] = split_root[e.dst]
    roots = np.array(split_root)
    eligible &= roots[:, None] != roots[None, :]

    pairs = [(i, j) for i in range(n) for j in range(i) if eligible[i, j]]
    if not pairs:
        return []
    threshold = max(cfg.similar_min_score, float(np.percentile([scores[p] for p in pairs], cfg.similar_percentile)))
    ranked = np.where(eligible, scores, -np.inf)
    nearest = [set(np.argsort(-row, kind="stable")[: cfg.max_similar_edges].tolist()) for row in ranked]
    return [
        Edge(i, j, "similar", "embedding", cfg.confidence.embedding, score=round(float(scores[i, j]), 3))
        for i, j in pairs
        if scores[i, j] > 0 and scores[i, j] >= threshold and j in nearest[i] and i in nearest[j]
    ]
