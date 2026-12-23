"""Assemble graph.json for one converted document, from fresh topics or from an existing output folder."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import Config, RelateConfig
from ..ingest.assets import SavedPicture
from ..ingest.markdown import blocks_from_markdown
from ..ir import Topic
from ..render.markdown import slugify
from ..segment.embeddings import make_embeddings
from .concepts import concept_edges, extract_concepts
from .links import reference_edges, structural_edges
from .similar import similar_edges, topic_vectors
from .terms import tagged_terms, uses_term_model

GRAPH_FILE = "graph.json"


def topic_keys(topics: list[Topic]) -> list[str]:
    """Ids from breadcrumb + title. Unlike file numbers or content hashes they survive re-chunking."""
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
    topics: list[Topic], out_dir: Path, manifest: dict, cfg: Config | None = None, embedder: Embeddings | None = None
) -> dict:
    """Build and save the map. Without `embedder`, the configured one is loaded if the cache lacks a text."""
    cfg = cfg or Config()
    vectors = None
    rel = cfg.relate
    if rel.similarity and cfg.embeddings.provider != "none" and len(topics) >= rel.similar_min_topics:
        model = slugify(f"{cfg.embeddings.provider}-{cfg.embeddings.model_name}".replace("/", "-"), max_len=100)
        vectors = topic_vectors(
            topics,
            lambda texts: (embedder or make_embeddings(cfg.embeddings)).embed_documents(texts),
            out_dir / ".cache" / f"vectors-{model}.npz",
            rel.similar_piece_tokens,
        )
    tags = tagged_terms(topics, out_dir / ".cache" / f"terms-{rel.term_model}.json") if uses_term_model(rel) else None
    graph = build_graph(topics, manifest, rel, vectors, tags)
    (out_dir / GRAPH_FILE).write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    return graph


class _ExistingAssets:
    """Stands in for AssetWriter when re-reading an output folder: keeps the links, touches no files."""

    def add_file(self, path: Path) -> SavedPicture:
        return SavedPicture(asset=f"assets/{path.name}", image=None)


_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
_DESCRIPTION = re.compile(r"^(!\[[^\]]*\]\([^)]*\))\n> .*$", re.M)  # VLM text, not the author's words
_TABLE_CAPTION = re.compile(r"^(\|.*)\n(\*[^\n]+\*)$", re.M)


def read_topics(out_dir: Path) -> tuple[list[Topic], dict]:
    """Load the topics of an already converted document back from its Markdown files."""
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    topics = []
    for e in manifest["topics"]:
        text = _FRONT_MATTER.sub("", (out_dir / e["file"]).read_text(encoding="utf-8"), count=1)
        text = _TABLE_CAPTION.sub(r"\1\n\n\2", _DESCRIPTION.sub(r"\1", text))
        topics.append(Topic(title=e["title"], path=e["path"], blocks=blocks_from_markdown(text, out_dir, _ExistingAssets())))
    return topics, manifest
