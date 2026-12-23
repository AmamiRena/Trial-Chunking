"""Blocks -> topics: structural split on headings, then semantic split/merge."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from ..config import ChunkingConfig
from ..ir import Block, Topic
from .semantic import Divide, greedy, merge_undersized, split_oversized
from .structural import build_sections, chapter_regions, choose_split_level, infer_heading_levels, split_at_subheadings


def segment(blocks: list[Block], cfg: ChunkingConfig, embedder: Embeddings | None, doc_title: str, divide: Divide = greedy) -> list[Topic]:
    infer_heading_levels(blocks)
    auto = cfg.split_level == "auto"
    level = choose_split_level(blocks, cfg.max_tokens) if auto else cfg.split_level
    topics = build_sections(blocks, level, doc_title)
    if auto:
        topics = [part for t in topics for part in split_at_subheadings(t, cfg.max_tokens)]
    topics = [piece for t in topics for piece in split_oversized(t, embedder, cfg, divide)]
    regions = chapter_regions(blocks)
    chapter = dict(zip(map(id, blocks), regions))
    heading = {0: None}  # of every chapter
    for b, number in zip(blocks, regions):
        heading.setdefault(number, b.source.id)
    for t in topics:
        t.chapter = chapter[id(t.blocks[0])]
        t.chapter_id = heading[t.chapter]
    return merge_undersized(topics, embedder, cfg)


__all__ = ["segment"]
