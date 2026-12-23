"""`similar` edges: topics about the same thing that share no defined term, found with embeddings.

Raw cosine scores are misleading inside one document: everything is on the same subject, so all pairs
score high and summaries ("Conclusion") resemble everything. Subtracting the document's mean vector
first leaves what is specific to each topic. Links must then be mutual nearest neighbours and above a
percentile of this document's own scores, so no absolute threshold has to fit every embedding model.
"""

from __future__ import annotations

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import RelateConfig
from ..ir import Topic
from ..segment.semantic import make_units
from ..segment.windows import SIMILAR, Window, unit_rows, weighted_sums, windows
from .links import Edge


def pieces(topic: Topic, max_tokens: int) -> list[Window]:
    """All the author says in this topic. One without a heading gets its title, as in its file."""
    title = "" if topic.blocks and topic.blocks[0].kind == "heading" else topic.title
    return windows(make_units(topic.blocks), max_tokens, SIMILAR, title)


def topic_vectors(topics: list[Topic], embedder: Embeddings, piece_tokens: int) -> np.ndarray:
    """One unit vector per topic; zeros for a topic that says nothing (a picture without a caption, say)."""
    return unit_rows(weighted_sums(embedder, [pieces(t, piece_tokens) for t in topics]))


def similar_edges(vectors: np.ndarray, structure: list[Edge], cfg: RelateConfig) -> list[Edge]:
    """Mutual nearest neighbours that the document structure doesn't already connect (later -> earlier topic)."""
    n = len(vectors)
    if n < cfg.similar_min_topics or cfg.max_similar_edges == 0:
        return []
    known = vectors.any(axis=1)
    if not known.any():
        return []
    centered = unit_rows(np.where(known[:, None], vectors - vectors[known].mean(axis=0), 0))
    scores = centered @ centered.T

    eligible = known[:, None] & known[None, :] & ~np.eye(n, dtype=bool)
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
