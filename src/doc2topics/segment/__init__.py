"""Blocks -> topics: structural split on headings, then semantic split/merge."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from ..config import ChunkingConfig
from ..ir import Block, Topic
from .semantic import merge_undersized, split_oversized
from .structural import build_sections, chapter_regions, choose_split_level, infer_heading_levels, split_at_subheadings


def segment(blocks: list[Block], cfg: ChunkingConfig, embedder: Embeddings | None, doc_title: str) -> list[Topic]:
    infer_heading_levels(blocks)
    auto = cfg.split_level == "auto"
    level = choose_split_level(blocks, cfg.max_tokens) if auto else cfg.split_level
    topics = build_sections(blocks, level, doc_title)
    if auto:
        topics = [part for t in topics for part in split_at_subheadings(t, cfg.max_tokens)]
    topics = [piece for t in topics for piece in split_oversized(t, embedder, cfg)]
    chapter = dict(zip(map(id, blocks), chapter_regions(blocks)))
    for t in topics:
        t.chapter = chapter[id(t.blocks[0])]
    return merge_undersized(topics, embedder, cfg)


__all__ = ["segment"]
