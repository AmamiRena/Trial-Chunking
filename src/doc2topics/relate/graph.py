"""The map of a document: graph.json, from its topics and the inventory of its terms.

The inventory has every term. The map shows only those that tell something about how topics belong together, and of
these the strongest links.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import Config, RelateConfig
from ..ir import Topic
from ..render.concepts import write_concepts
from .inventory import Concept, Occurrence, collect_inventory
from .links import INFERRED, Edge, reference_edges, structural_edges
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


def select_graph_concepts(inventory: list[Concept], topics: list[Topic], cfg: RelateConfig) -> list[Concept]:
    """Terms that can link topics: one that is defined somewhere, or that some topic clearly deals with. Left out are those
    named nearly everywhere ("bond" in a bond book), which say nothing about relatedness, and symbols, which are local."""
    limit = max(4, cfg.max_concept_share * len(topics))
    return [c for c in inventory if c.kind == "term" and _explained(c) and len(_explained(c).keys() | c.used.keys()) <= limit]


def _explained(c: Concept) -> dict:
    """Topic -> where it defines the term. If none does, the topic that deals with it, by a mention there."""
    return c.defined or ({c.home.line.topic: c.home} if c.home else {})


def concept_edges(topics: list[Topic], concepts: list[Concept], cfg: RelateConfig) -> list[Edge]:
    """Edges to the best definition of every concept a topic names. One per topic pair and type; a second one, if the
    topics also share terms that nobody defines, so that every edge rests on one kind of evidence.

    `prerequisite`: used here, defined earlier. These only point backwards in reading order, so they
    can't form a cycle. `defined_later`: used here, only defined further on. `also_defines`: defined in
    both places (overlap, or one topic introducing what the other details); points at the earlier topic.
    """
    grouped: dict[tuple[int, int, str, bool], list[tuple[float, float, Concept, Occurrence, Occurrence]]] = defaultdict(list)
    for c in concepts:
        defined, used = _explained(c), c.used
        rarity = math.log(1 + len(topics) / len(used.keys() | defined.keys()))
        for i in used.keys() | defined.keys():
            earlier = [d for d in defined if d < i]
            if i in defined and not earlier:
                continue
            best = max(earlier or defined, key=lambda d: (defined[d].weight, -d))
            here = defined.get(i) or used[i]
            weight = min(defined[best].weight, here.weight) if i in defined else defined[best].weight
            kind = "also_defines" if i in defined else "prerequisite" if earlier else "defined_later"
            grouped[i, best, kind, not c.defined].append((weight * rarity, weight, c, here, defined[best]))

    by_src: dict[int, list[tuple[bool, float, Edge]]] = defaultdict(list)
    for (i, dst, kind, only_named), hits in grouped.items():
        hits.sort(key=lambda h: (-h[0], h[2].id))
        _, _, _, here, there = hits[0]
        edge = Edge(
            i, dst, kind, "term_model" if only_named else "concept", max(h[1] for h in hits), [h[2].id for h in hits],
            here.quote, role=there.role, block_id=here.line.block.source.id, target_block_id=there.line.block.source.id,
        )  # fmt: skip
        by_src[i].append((only_named, -sum(h[0] for h in hits), edge))
    # strongest first, but links that only rest on the term model never push out a definition
    ranked = {i: sorted(found, key=lambda x: (x[0], x[1], x[2].dst)) for i, found in by_src.items()}
    return [e for i in sorted(ranked) for _, _, e in ranked[i][: cfg.max_concept_edges]]


def build_graph(
    topics: list[Topic],
    manifest: dict,
    cfg: RelateConfig | None = None,
    vectors: np.ndarray | None = None,
    inventory: list[Concept] | None = None,
) -> dict:
    """`manifest` is what write_output returned for these same topics (supplies ids and file names).

    `vectors` (one unit row per topic) adds the `similar` edges. `inventory`: the terms of these topics, if they were
    collected already.
    """
    cfg = cfg or RelateConfig()
    keys = topic_keys(topics)
    references, unresolved = reference_edges(topics, cfg.confidence.reference) if cfg.references else ([], [])
    if inventory is None and cfg.concepts:
        inventory = collect_inventory(topics, cfg)
    concepts = select_graph_concepts(inventory, topics, cfg) if cfg.concepts else []
    structure = structural_edges(topics)
    edges = [*structure, *references, *concept_edges(topics, concepts, cfg)]
    if vectors is not None:
        edges += similar_edges(vectors, structure, cfg)

    # Only concepts that connect something: named in several topics, or part of a formula dependency.
    parts = {c: c.depends_on & {*concepts} for c in concepts}
    needed = {d for found in parts.values() for d in found}
    linked = [c for c in concepts if len(_explained(c).keys() | c.used.keys()) > 1 or parts[c] or c in needed]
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
                    {"topic": keys[i], "method": o.method if c.defined else "mention", "evidence": o.quote, "block_id": o.line.block.source.id}
                    for i, o in sorted(_explained(c).items())
                ],
                "used_in": [keys[i] for i in sorted(c.used.keys() - _explained(c).keys())],
                "depends_on": sorted(d.id for d in parts[c]),
            }
            for c in sorted(linked, key=lambda c: c.id)
        ],
        "edges": [
            {"src": keys[e.src], "dst": keys[e.dst], "type": e.type, "method": e.method, "confidence": e.confidence, "inferred": e.type in INFERRED}
            | ({"score": e.score} if e.score is not None else {})
            | ({"via": e.via} if e.via else {})
            | ({"evidence": e.evidence} if e.evidence else {})
            | ({"evidence_role": e.role} if e.role else {})
            | ({"block_id": e.block_id} if e.block_id else {})
            | ({"target_block_id": e.target_block_id} if e.target_block_id else {})
            for e in edges
        ],
        "unresolved_references": [
            {**u, "topic": keys[u["topic"]]} | ({"candidates": [keys[i] for i in u["candidates"]]} if "candidates" in u else {})
            for u in unresolved
        ],
    }


def write_graph(
    topics: list[Topic], folder: Path, manifest: dict, cfg: Config, cache: Path, embedder: Embeddings | None
) -> dict:
    """Build the map and save it in `folder`, with the inventory of terms if concepts are wanted.

    `topics` are those of the export, as read_topics returns them: places in the inventory are places in its records.
    `cache` keeps the answers of the term model (the document's `.cache/`).
    """
    vectors = None
    rel = cfg.relate
    if rel.similarity and embedder is not None and len(topics) >= rel.similar_min_topics:
        vectors = topic_vectors(topics, embedder, rel.similar_piece_tokens)
    inventory: list[Concept] = []
    if rel.concepts:
        tags = tagged_terms(topics, cache / f"terms-{rel.term_model}.json") if rel.uses_term_model else None
        inventory = collect_inventory(topics, rel, tags)
        write_concepts(inventory, topic_keys(topics), folder)
    graph = build_graph(topics, manifest, rel, vectors, inventory)
    (folder / GRAPH_FILE).write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    return graph
