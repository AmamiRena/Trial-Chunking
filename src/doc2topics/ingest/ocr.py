"""PDF -> IR blocks through an OCR engine that reads whole pages itself (instead of docling).

An engine turns PDF pages into Markdown plus picture files. Every finished page is kept in
``.cache/ocr-<engine>-.../p0001/`` (``page.md`` and its pictures), so an interrupted run resumes, a
wider page range only reads the new pages, and an online engine never bills the same page twice.
Pages of the same file that another document in the output folder already has are taken from there.

To add an engine: write ``read_pages(src, pages, model, max_requests)`` yielding ``OcrPage`` in any order
(``max_requests``: how many calls an online engine may have open at once) and list it in ``_engine``.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from pathlib import Path

from ..config import PdfConfig
from ..evidence import Location
from ..ir import Block
from ..render.markdown import slugify
from .assets import AssetWriter
from .markdown import blocks_from_markdown
from .pages import page_numbers

log = logging.getLogger(__name__)


class OcrError(RuntimeError):
    """The OCR engine can't run or refused the document; the message is meant for the user."""


@dataclass
class OcrPage:
    number: int  # 1-based page in the source PDF
    markdown: str
    images: dict[str, bytes] = field(default_factory=dict)  # name used in the Markdown -> encoded picture


ReadPages = Callable[[Path, list[int], str, int], Iterable[OcrPage]]


def _engine(name: str) -> ReadPages:
    if name == "mistral":
        from .mistral_ocr import read_pages
    elif name == "paddleocr":
        from .paddle_ocr import read_pages
    else:
        raise ValueError(f"Unknown OCR engine: {name}")
    return read_pages


def ocr_to_blocks(
    src: Path, cfg: PdfConfig, cache: Path, sha: str, assets: AssetWriter, max_requests: int = 1
) -> list[Block]:
    folder = cache / f"ocr-{cfg.ocr_engine}-{slugify(cfg.ocr_model_name)}-{sha[:12]}"
    pages = page_numbers(src, cfg.page_range)
    missing = [n for n in pages if not _page_file(folder, n).exists()]
    if missing and (found := _borrow(folder, missing)):
        log.info("%d pages taken from another copy of this document", found)
        missing = [n for n in missing if not _page_file(folder, n).exists()]
    log.info("%d of %d pages were read earlier and are used again", len(pages) - len(missing), len(pages))
    if missing:
        log.info("Reading %d of %d pages with %s (%s)", len(missing), len(pages), cfg.ocr_engine, cfg.ocr_model_name)
        for done, page in enumerate(_engine(cfg.ocr_engine)(src, missing, cfg.ocr_model_name, max_requests), 1):
            _save(folder, page)
            log.info("Page %d read (%d of %d)", page.number, done, len(missing))
        unread = [n for n in missing if not _page_file(folder, n).exists()]
        if unread:
            raise OcrError(f"{cfg.ocr_engine} returned nothing for page(s) {', '.join(map(str, unread))}")

    blocks: list[Block] = []
    for n in pages:
        file = _page_file(folder, n)
        page_blocks = blocks_from_markdown(file.read_text(encoding="utf-8"), file.parent, assets, f"Page {n}", scanned=True)
        for b in page_blocks:
            b.page, b.source = n, replace(b.source, locations=(Location(page=n),))
        _append_page(blocks, page_blocks)
    return blocks


# -- page cache


def _page_file(folder: Path, number: int) -> Path:
    return folder / f"p{number:04d}" / "page.md"


def _borrow(folder: Path, numbers: list[int]) -> int:
    """Copy pages that another document next to this one (``out/*/``) has for the same file, engine and model."""
    cache = folder.parent.resolve()  # the web app reaches it through a link
    found = 0
    for other in cache.parent.parent.glob(f"*/{cache.name}/{folder.name}"):
        if other == cache / folder.name:
            continue
        for n in numbers:
            source, target = _page_file(other, n).parent, _page_file(folder, n).parent
            if (source / "page.md").exists() and not (target / "page.md").exists():
                tmp = target.with_name(target.name + ".tmp")
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(source, tmp)
                shutil.rmtree(target, ignore_errors=True)  # pictures of an unfinished page
                tmp.replace(target)
                found += 1
    return found


def _save(folder: Path, page: OcrPage) -> None:
    file = _page_file(folder, page.number)
    file.parent.mkdir(parents=True, exist_ok=True)
    names = {}
    for name, data in page.images.items():
        names[name] = Path(name).name  # names come from outside: never let one leave the folder
        (file.parent / names[name]).write_bytes(data)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(tidy_markdown(page.markdown, names), encoding="utf-8")
    tmp.replace(file)  # last, because its existence marks the page as finished


# -- Markdown clean-up

_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
_TABLE = re.compile(r"<table\b.*?</table>", re.I | re.S)
_STANDALONE = re.compile(r"#{1,6}\s+\S|!\[[^\]]*\]\([^)\s]+\)$")


def tidy_markdown(md: str, images: dict[str, str]) -> str:
    """Make a page safe to split into blocks: pictures we really have, pipe tables, and blank lines
    around headings, pictures and tables (engines don't always write them)."""
    # engines use the file name as alt text, which would end up as the caption. A picture they didn't deliver stays as
    # well, so that it is reported as missing
    md = _IMAGE.sub(lambda m: f"![]({images.get(m[1], Path(m[1]).name)})", md)
    md = _TABLE.sub(lambda m: f"\n\n{html_table_to_pipe(m[0])}\n\n", md)
    out: list[str] = []
    previous, inside = "text", None  # inside: the delimiter that ends the open code fence or formula
    for line in md.splitlines():
        s = line.strip()
        if inside:
            out.append(line)
            if inside in s:
                inside, previous = None, "text"
            continue
        opener = s[:3] if s.startswith(("```", "~~~")) else "$$" if s.startswith("$$") else None
        if opener and opener not in s[len(opener) :]:
            inside = opener
        kind = "alone" if _STANDALONE.match(s) else "table" if s.startswith("|") else "text"
        if out and out[-1].strip() and (kind == "alone" or kind != previous):
            out.append("")
        out.append(line)
        previous = kind
    return "\n".join(out).strip() + "\n"


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[tuple[str, int, int]]] = []  # (text, colspan, rowspan)
        self.cell: list[str] | None = None
        self.span = (1, 1)
        self.nested = False

    def handle_starttag(self, tag, attrs):
        if tag == "table" and self.rows:
            self.nested = True
        elif tag == "tr":
            self._close_cell()
            self.rows.append([])
        elif tag in ("td", "th"):
            self._close_cell()
            found = dict(attrs)
            self.span = tuple(max(1, min(int(v), 100)) if (v := found.get(k) or "").isdigit() else 1 for k in ("colspan", "rowspan"))
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th", "tr", "table"):
            self._close_cell()

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def _close_cell(self) -> None:
        if self.cell is not None:
            if not self.rows:
                self.rows.append([])
            text = " ".join("".join(self.cell).split()).replace("|", "\\|")
            self.rows[-1].append((text, *self.span))
            self.cell = None


def html_table_to_pipe(table: str) -> str:
    """HTML table -> pipe table, which costs a fraction of the tokens. Merged cells are repeated, as
    docling does, so every value keeps its row and column label. Nested tables stay HTML."""
    parser = _TableParser()
    parser.feed(table)
    parser.close()
    if parser.nested or not any(parser.rows):
        return table
    grid: dict[tuple[int, int], str] = {}
    for r, row in enumerate(parser.rows):
        c = 0
        for text, colspan, rowspan in row:
            while (r, c) in grid:
                c += 1
            for dr in range(min(rowspan, len(parser.rows) - r)):
                for dc in range(colspan):
                    grid[r + dr, c + dc] = text
            c += colspan
    width = max(c for _, c in grid) + 1
    lines = ["| " + " | ".join(grid.get((r, c), "") for c in range(width)) + " |" for r in range(len(parser.rows))]
    return "\n".join([lines[0], "|" + " --- |" * width, *lines[1:]])


# -- joining pages


def _append_page(blocks: list[Block], page: list[Block]) -> None:
    """Add one page's blocks; a paragraph cut by the page break becomes one paragraph again."""
    if blocks and page and blocks[-1].kind == page[0].kind == "text":
        before, after = blocks[-1], page[0]
        if after.md[:1].islower() and not re.search(r"[.!?:;]\W*$", before.md):
            before.go_on(after.md, after.source)
            before.warning = before.warning or after.warning
            page = page[1:]
    blocks.extend(page)
