"""PDF bookmarks -> pinned headings: the parts and chapters that layout models don't report."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from ..evidence import BOOKMARK, Source
from ..ir import Block

log = logging.getLogger(__name__)

_CHAPTER = re.compile(r"\b(?:chapter|part)\s*[0-9ivxl]{1,4}\b", re.I)
_CHAPTER_PREFIX = re.compile(r"^((?:chapter|part)\s+[0-9ivxl]{1,4})\s+(?=\w)", re.I)
_SAME_TITLE = 0.8  # similarity at which a heading is a bookmark's title (OCR and punctuation differ)


@dataclass
class OutlineEntry:
    level: int  # 1 = outermost
    title: str
    page: int  # 1-based


def pdf_outline(path: Path) -> list[OutlineEntry]:
    """The PDF's bookmarks in reading order; empty when it has none or they can't be read."""
    import pypdfium2 as pdfium  # ships with docling

    entries: list[OutlineEntry] = []
    try:
        pdf = pdfium.PdfDocument(str(path))
        try:
            for mark in pdf.get_toc():
                dest = mark.get_dest()
                index = dest.get_index() if dest else None
                title = " ".join(mark.get_title().split())
                if title and index is not None:
                    entries.append(OutlineEntry(mark.level + 1, _CHAPTER_PREFIX.sub(r"\1: ", title), index + 1))
        finally:
            pdf.close()
    except Exception as e:  # bookmarks are a bonus; a broken outline must not stop the conversion
        log.warning("Could not read the bookmarks of %s: %s", path.name, e)
        return []
    return entries


def _name(title: str) -> str:
    """Comparable title without its 'Chapter N' label: 'CHAPTER 6 : STATISTICS' -> 'statistics'."""
    return " ".join(re.findall(r"\w+", _CHAPTER.sub(" ", title).lower()))


def _similarity(a: str, b: str) -> float:
    a, b = _name(a), _name(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def apply_outline(blocks: list[Block], outline: list[OutlineEntry]) -> list[Block]:
    """Pin every bookmark onto its heading, or insert one where the layout model found none.

    Pinned headings carry the bookmark's title and level. 'CHAPTER 5' labels and running heads
    ('CHAPTER 5: PROBABILITY' on later pages) repeat a bookmark, so they are dropped.
    """
    pages = [b.page for b in blocks if b.page]
    if not outline or not pages:
        return blocks
    first, last = min(pages), max(pages)

    # a page range may start inside a chapter: the bookmarks still open there come first
    open_before: list[OutlineEntry] = []
    for e in outline:
        if e.page < first:
            open_before = [o for o in open_before if o.level < e.level] + [e]
    inside = [e for e in outline if first <= e.page <= last]

    pinned: dict[int, Block] = {}  # index of the block it replaces
    inserted: dict[int, list[Block]] = {}  # index of the block it goes before
    position = 0  # bookmarks are in reading order, so matches only move forward
    for e in [*open_before, *inside]:
        heading = Block(kind="heading", md=e.title, level=e.level, page=max(e.page, first), pinned=True, bookmark=e.page)
        start = next(i for i, b in enumerate(blocks) if (b.page or 0) >= heading.page)
        candidates = [
            (_similarity(b.md, e.title), -i)
            for i, b in enumerate(blocks)
            if e.page >= first and i >= position and b.page == e.page and b.kind in ("heading", "text") and i not in pinned
        ]
        score, neg = max(candidates, default=(0.0, 0))
        if score >= _SAME_TITLE:
            pinned[-neg], heading.source = heading, blocks[-neg].source
            position = -neg + 1
        else:
            heading.source = Source("heading", e.title, origin=BOOKMARK)
            at = max(start, position)
            inserted.setdefault(at, []).append(heading)

    titled_pages = {e.page for e in inside}
    out: list[Block] = []
    for i, b in enumerate(blocks):
        out.extend(inserted.get(i, []))
        if i in pinned:
            out.append(pinned[i])
        elif b.kind == "heading" and _CHAPTER.search(b.md) and (
            any(_similarity(b.md, e.title) >= _SAME_TITLE for e in outline)
            or (not _name(b.md) and b.page in titled_pages)
        ):
            continue
        else:
            out.append(b)
    out.extend(inserted.get(len(blocks), []))
    return _drop_empty(out)


def _drop_empty(blocks: list[Block]) -> list[Block]:
    """Drop pinned headings closed before any content (a chapter that ended on the previous page)."""
    out: list[Block] = []
    for b in blocks:
        while b.pinned and out and out[-1].pinned and out[-1].level >= b.level:
            out.pop()
        if b.pinned and out and out[-1].pinned and _name(out[-1].md) == _name(b.md) and _name(b.md):
            continue  # the same bookmark nested in itself
        out.append(b)
    return out
