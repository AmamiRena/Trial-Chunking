"""Assemble graph.json for one converted document, from fresh topics or from an existing output folder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import Config, RelateConfig
from ..ir import Topic
from ..render.markdown import slugify
from .concepts import concept_edges, extract_concepts
from .links import reference_edges, structural_edges
from .similar import similar_edges, topic_vectors
from .terms import tagged_terms

GRAPH_FILE = "graph.json"


def topic_keys(topics: list[Topic]) -> list[str]:
    """Names for the nodes of the map, from breadcrumb and title. They usually stay when the document is split in
    another way, but not always: with a new topic of the same title before it, a topic gets the next number. So they are
    good for finding the way in one version, and no citation; that is what block ids are for (see evidence.py)."""
    seen: dict[str, int] = {}
    keys = []
    for t in topics:
        key = hashlib.sha1("\x1f".join([*t.path, t.title]).encode()).hexdigest()[:10]
        seen[key] = seen.get(key, 0) + 1
        keys.append(key if seen[key] == 1 else f"{key}-{seen[key]}")
    return keys


def build_graph(
    topics: list[Topic],
    manifest: dict,
    cfg: RelateConfig | None = None,
    vectors: np.ndarray | None = None,
    tags: list[str] | None = None,
) -> dict:
    """`manifest` is what write_output returned for these same topics (supplies ids and file names).

    `vectors` (one unit row per topic) adds the `similar` edges, `tags` (phrases found by the
    term model) adds concepts that are never defined; everything else needs text only.
    """
    cfg = cfg or RelateConfig()
    keys = topic_keys(topics)
    references, unresolved = reference_edges(topics, cfg.confidence.reference) if cfg.references else ([], [])
    concepts = extract_concepts(topics, cfg, tags) if cfg.concepts else []
    structure = structural_edges(topics)
    edges = [*structure, *references, *concept_edges(topics, concepts, cfg)]
    if vectors is not None:
        edges += similar_edges(vectors, structure, cfg)

    # Only concepts that connect something: named in several topics, or part of a formula dependency.
    needed = {d for c in concepts for d in c.depends_on}
    linked = [c for c in concepts if len(c.used.keys() | c.defined.keys()) > 1 or c.depends_on or c.id in needed]
    return {
        "version": 1,
        "title": manifest["title"],
        "source": manifest["source"],
        "nodes": [
            {"key": k, "id": e["id"], "title": e["title"], "path": e["path"], "file": e["file"]}
            for k, e in zip(keys, manifest["topics"], strict=True)
        ],
        "concepts": [
            {
                "id": c.id,
                "label": c.label,
                "aliases": sorted(c.aliases - {c.label}),
                "defined_in": [
                    {"topic": keys[i], "method": method, "evidence": evidence}
                    for i, (method, evidence) in sorted(c.defined.items())
                ],
                "used_in": [keys[i] for i in sorted(c.used.keys() - c.defined.keys())],
                "depends_on": sorted(c.depends_on),
            }
            for c in sorted(linked, key=lambda c: c.id)
        ],
        "edges": [
            {"src": keys[e.src], "dst": keys[e.dst], "type": e.type, "method": e.method, "confidence": e.confidence}
            | ({"score": e.score} if e.score is not None else {})
            | ({"via": e.via} if e.via else {})
            | ({"evidence": e.evidence} if e.evidence else {})
            for e in edges
        ],
        "unresolved_references": [{**u, "topic": keys[u["topic"]]} for u in unresolved],
    }


def write_graph(
    topics: list[Topic], folder: Path, manifest: dict, cfg: Config, cache: Path, embedder: Embeddings | None
) -> dict:
    """Build the map and save it in `folder`. `cache` keeps the answers of the models (the document's `.cache/`);
    `embedder`, the one of the config, is only asked for what isn't there."""
    vectors = None
    rel = cfg.relate
    if rel.similarity and embedder is not None and len(topics) >= rel.similar_min_topics:
        model = slugify(f"{cfg.embeddings.provider}-{cfg.embeddings.model_name}".replace("/", "-"), max_len=100)
        vectors = topic_vectors(topics, embedder.embed_documents, cache / f"vectors-{model}.npz", rel.similar_piece_tokens)
    tags = tagged_terms(topics, cache / f"terms-{rel.term_model}.json") if rel.uses_term_model else None
    graph = build_graph(topics, manifest, rel, vectors, tags)
    (folder / GRAPH_FILE).write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    return graph
