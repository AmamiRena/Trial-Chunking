"""EPUB -> Markdown via pandoc (MathML becomes LaTeX, images are extracted).

Docling has no EPUB reader. Without pandoc we fall back to feeding each spine XHTML file to
docling's HTML backend, which keeps headings/tables but loses MathML formulas and images.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ..evidence import Location
from .markdown import picture_names

log = logging.getLogger(__name__)


def epub_to_markdown(src: Path, work_dir: Path) -> tuple[str, Path]:
    """Return (markdown, media_root) where image paths in the markdown are relative to media_root."""
    work_dir.mkdir(parents=True, exist_ok=True)
    md_file = work_dir / _MARKDOWN
    if not md_file.exists():
        unfinished = work_dir / "unfinished.md"
        done = subprocess.run(
            [
                "pandoc", str(src.resolve()),
                "-t", "gfm+tex_math_dollars",
                "--wrap=none",
                "--extract-media=media",
                "-o", unfinished.name,
            ],
            cwd=work_dir,
            check=True,
            capture_output=True,
        )
        for line in done.stderr.decode(errors="replace").splitlines():
            log.warning("pandoc: %s", line)
        answer = subprocess.run(["pandoc", "--version"], check=True, capture_output=True, text=True).stdout
        (work_dir / _VERSION).write_text(answer.split("\n")[0].removeprefix("pandoc").strip(), encoding="utf-8")
        unfinished.replace(md_file)  # last, because its existence means that pandoc is done
    return md_file.read_text(encoding="utf-8"), work_dir


_MARKDOWN, _VERSION = "pandoc.md", "pandoc.version"


def pandoc_version(work_dir: Path) -> str | None:
    """Of the pandoc that wrote what is stored there."""
    file = work_dir / _VERSION
    return file.read_text(encoding="utf-8") if file.exists() else None


def lost_pictures(src: Path, work_dir: Path) -> list[str]:
    """Pictures of the EPUB that pandoc left out. Version 2, for example, only keeps the first one of a <figure>, without
    a word about the others."""
    there = sum((picture_names(html.decode(errors="replace")) for _, html in epub_chapters_html(src)), Counter())
    return sorted((there - picture_names((work_dir / _MARKDOWN).read_text(encoding="utf-8"))).elements())


def has_pandoc() -> bool:
    return shutil.which("pandoc") is not None


_PAGE_MARK = re.compile(r"<\w+\b[^>]*\bpagebreak\b[^>]*>", re.I)
_PAGE = re.compile(r'''\b(?:title|aria-label)="(?:page )?(\d+)\.?"|\bid="[^"]*?(\d+)"''', re.I)


class Chapters:
    """Follows the marks that pandoc leaves in the Markdown it makes of an EPUB: <span id="ch1.xhtml"></span> where a file
    begins, <div id="ch1.xhtml#intro"> around a section or <span id="ch1.xhtml#intro"></span> above it. Links in the
    text lead to these names. Many publishers also mark where each page of the printed book begins."""

    def __init__(self) -> None:
        self.file: str | None = None
        self.around: list[str | None] = []  # a name for every element that is open here
        self.page: int | None = None

    def pass_by(self, html: str) -> None:
        """A line that only consists of such marks."""
        for tag in re.finditer(r"<(/?)([a-z]+)\b[^>]*>", html, re.I):
            name = found[1] if (found := re.search(r'\bid="([^"]+)"', tag[0])) else None
            if _PAGE_MARK.match(tag[0]):
                name, self.page = None, _page(tag[0])
            if tag[2].lower() != "span":
                self.around = self.around[:-1] if tag[1] else [*self.around, name]
            elif name and re.search(r"\.(?:x?html?|xml)$", name, re.I):
                self.file, self.around, self.page = name, [], None
            elif name:
                self.around = [*self.around[:-1], name]

    def places(self, place: Location, found: str) -> tuple[Location, ...]:
        """``place``, the lines of a block in the Markdown, with the section and the page, once for every page it is on."""
        name = next(filter(None, reversed(self.around)), self.file)
        if self.file and name and name.startswith(f"{self.file}_"):  # how other versions of pandoc write it
            name = f"{self.file}#{name[len(self.file) + 1 :]}"
        starts, pages = [0], [self.page]
        for mark in _PAGE_MARK.finditer(found):
            self.page = _page(mark[0])
            if not _has_words(found[starts[-1] : mark.start()]):
                pages[-1] = self.page
            elif self.page != pages[-1] and _has_words(found[mark.end() :]):
                starts.append(mark.start())
                pages.append(self.page)
        if len(pages) == 1:
            return (replace(place, chapter=name, page=pages[0]),)
        at = [len(found[:n].encode()) for n in (*starts, len(found))]
        return tuple(replace(place, chapter=name, page=page, part=(a, b)) for page, a, b in zip(pages, at, at[1:]))


def _page(mark: str) -> int | None:
    """Its number; None for the Roman ones at the beginning of a book."""
    found = _PAGE.search(mark)
    return int(found[1] or found[2]) if found else None


def _has_words(text: str) -> bool:
    return bool(re.search(r"\w", re.sub(r"<[^>]*>", "", text)))


def epub_title(src: Path) -> str | None:
    from ebooklib import epub

    try:
        meta = epub.read_epub(str(src), options={"ignore_ncx": True}).get_metadata("DC", "title")
    except Exception:
        return None
    return meta[0][0].strip() if meta else None


def epub_chapters_html(src: Path) -> list[tuple[str, bytes]]:
    """(name, xhtml bytes) for each spine document, in reading order."""
    from ebooklib import ITEM_DOCUMENT, epub

    book = epub.read_epub(str(src), options={"ignore_ncx": True})
    out = []
    for idref, _linear in book.spine:
        item = book.get_item_with_id(idref)
        if item is not None and item.get_type() == ITEM_DOCUMENT:
            out.append((Path(item.get_name()).name, item.get_content()))
    return out
