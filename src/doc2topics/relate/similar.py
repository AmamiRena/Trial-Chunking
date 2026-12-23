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
from .neighbors import nearest_pairs


def pieces(topic: Topic, max_tokens: int) -> list[Window]:
    """All the author says in this topic. One without a heading gets its title, as in its file."""
    title = "" if topic.blocks and topic.blocks[0].kind == "heading" else topic.title
    return windows(make_units(topic.blocks), max_tokens, SIMILAR, title)


def topic_vectors(topics: list[Topic], embedder: Embeddings, piece_tokens: int) -> np.ndarray:
    """One unit vector per topic; zeros for a topic that says nothing (a picture without a caption, say)."""
    return unit_rows(weighted_sums(embedder, [pieces(t, piece_tokens) for t in topics]))


def _specific(vectors: np.ndarray, known: np.ndarray) -> np.ndarray:
    """What sets each topic apart from the average of the document, as rows of length 1. Zeros if that is nothing. Made
    in place, as the vectors of a long document take hundreds of megabytes."""
    out = vectors - vectors.sum(axis=0) / np.count_nonzero(known)  # those that aren't known are zero
    out[~known] = 0
    lengths = np.sqrt(np.einsum("ij,ij->i", out, out))
    lengths[lengths < 1e-6] = np.inf  # only the rounding of the embeddings
    out /= lengths[:, None]
    return out


def similar_edges(vectors: np.ndarray, structure: list[Edge], cfg: RelateConfig) -> list[Edge]:
    """Mutual nearest neighbours that the document structure doesn't already connect (later -> earlier topic)."""
    n = len(vectors)
    if n < cfg.similar_min_topics or cfg.max_similar_edges == 0:
        return []
    known = vectors.any(axis=1)
    if not known.any():
        return []
    centered = _specific(vectors, known)
    groups = list(range(n))  # all parts of one split section count as the same topic
    for e in structure:
        if e.type == "continues":
            groups[e.src] = groups[e.dst]
    linked = {(e.src, e.dst) for e in structure}
    pairs = nearest_pairs(centered, known, np.array(groups), linked, cfg.max_similar_edges, cfg.similar_percentile, cfg.similar_min_score)
    return [Edge(i, j, "similar", "embedding", cfg.confidence.embedding, score=round(float(centered[i] @ centered[j]), 3)) for i, j in pairs]
