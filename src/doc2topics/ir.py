"""Format-agnostic intermediate representation shared by every ingest adapter and stage."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .evidence import Source, joined

ATOMIC_KINDS = {"table", "formula", "picture", "code"}
WARNINGS = {  # what a reader found wrong with a block; its text is there as it was found
    "unclosed_formula": "the $$ of a formula has no counterpart",
    "unclosed_code": "a code block isn't closed, so everything after it was taken for code",
    "unclosed_html": "an HTML element isn't closed",
    "missing_picture": "the output doesn't have a picture that belongs here: its file can't be read, or it is only on the web",
}


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline / tiktoken unavailable -> heuristic below
        return None


def token_counter() -> str:
    """Which way of counting is in use. Counts of different ones don't go together."""
    return "characters/4" if _encoder() is None else "cl100k_base"


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text, disallowed_special=()))


@dataclass(frozen=True)
class Answer:
    """What a model was asked about the picture of a block, and what it said."""

    question: str  # "formula/1" or "caption/1": what it was asked, and which version of the prompt
    provider: str
    model: str
    image_sha256: str  # of the pixels it was shown
    text: str | None = None  # word for word; None = there is no answer yet
    problem: str = ""  # why this text isn't used, see quality.py


@dataclass
class Block:
    """One renderable unit: heading, paragraph, list, table, formula, picture or code."""

    kind: str
    md: str
    level: int = 0  # heading level (1 = chapter); unused for other kinds
    page: int | None = None
    asset: str | None = None  # picture: path relative to the output folder
    caption: str = ""  # picture/table: caption from the source
    description: str = ""  # picture: VLM description
    # picture, or page crop of a formula: the path of its file, opened only while it is needed (see opened());
    # a whole book of decoded pictures would take gigabytes. A PIL image works too.
    image: object = field(default=None, repr=False)
    size: float = 0.0  # heading: estimated font size in points; 0 = unknown
    pinned: bool = False  # heading from the PDF's bookmarks: its level is certain
    bookmark: int | None = None  # and the page to which that bookmark leads
    guessed: bool = False  # heading whose level was worked out from numbers or font sizes, as the source gave none
    suspect: bool = False  # formula that looked garbled when it was read; repair_formulas re-transcribes it from `image`
    warning: str = ""  # see WARNINGS
    answer: Answer | None = None  # to the question for a transcription or a description; quality.review() judges it
    source: Source | None = None  # the block as it was found; made from the values given here if a reader has no other
    tokens: int = 0

    def __post_init__(self) -> None:
        if self.source is None:
            self.source = Source(self.kind, self.md, self.caption)
        self.refresh()

    @property
    def atomic(self) -> bool:
        return self.kind in ATOMIC_KINDS

    @property
    def pages(self) -> list[int]:
        """Every page it stands on. ``page`` alone tells it if nothing is known about the places."""
        return list(dict.fromkeys(loc.page for loc in self.source.locations if loc.page)) or [self.page] * bool(self.page)

    def go_on(self, text: str, source: Source) -> None:
        """The paragraph goes on in another place, say, on the next page. A word that was divided there is one word again."""
        end, begin = self.md[-2:], text[:1]
        divided = end.endswith("\u00ad") or (end[1:] == "-" and end[0].islower() and begin.islower())
        self.source = joined(self.source, source, divided)
        self.md = self.md[:-1] + text if divided else self.md + ("" if re.fullmatch(r"\w-", end) else " ") + text
        self.refresh()

    @property
    def plain(self) -> str:
        """All its words, for models that compare texts: a caption goes with its table or picture, and there is no image
        markup. The description of a picture isn't part of it, as a model wrote that."""
        caption = self.caption if self.kind in ("picture", "table") else ""
        return "\n".join(filter(None, (caption, "" if self.kind == "picture" else self.md)))

    def refresh(self) -> None:
        if self.kind in ("heading", "text", "list"):
            self.md = "\n".join(_collapse_keep_indent(ln) for ln in self.md.splitlines())
        self.caption = _SPACES.sub(" ", self.caption).strip()
        if self.kind == "picture":
            self.md = render_picture(self)
        elif self.kind == "table" and all("|" in line for line in self.md.splitlines()) and not self.md.startswith("<"):
            self.md = compact_pipe_table(self.md)
        self.tokens = count_tokens(self.md)


_SPACES = re.compile(r"[ \t ]+")  # PDF text layers often separate words with tabs
_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_ROW = re.compile(r"\|?(.*?)(?:(?<!\\)\|)?", re.S)  # one | at each end belongs to the frame; || begins with an empty cell
_SEPARATOR_CELL = re.compile(r"^:?-+:?$")


def _collapse_keep_indent(line: str) -> str:
    body = line.lstrip(" ")
    return line[: len(line) - len(body)] + _SPACES.sub(" ", body).strip()


def compact_pipe_table(md: str) -> str:
    """Drop the column-alignment padding (spaces, long dashes) that costs tokens but carries nothing."""
    rows = []
    for line in md.strip().splitlines():
        cells = [c.strip() for c in _CELL_SPLIT.split(_ROW.fullmatch(line.strip())[1])]
        if cells and all(_SEPARATOR_CELL.match(c) for c in cells):
            cells = [(":" if c.startswith(":") else "") + "---" + (":" if c.endswith(":") and len(c) > 1 else "") for c in cells]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def picture_link(b: Block) -> str:
    alt = b.caption.replace("\n", " ").replace("]", ")") or "figure"
    return f"![{alt}]({b.asset})" if b.asset else f"[Figure: {alt}]"


def render_picture(b: Block) -> str:
    return picture_link(b) + (f"\n> {b.description}" if b.description else "")


@contextmanager
def opened(image) -> Iterator:
    """The PIL image behind ``Block.image``; one that came from a file is released again at the end."""
    if not isinstance(image, (str, Path)):
        yield image
        return
    from PIL import Image

    with Image.open(image) as im:
        im.load()
        yield im


SPLIT_REASONS = {
    "start": "text before the first heading",
    "heading": "a heading of the level at which the document is split",
    "subheading": "a sub-heading, because the section was too long",
    "topic_shift": "the subject changes here according to the embeddings, and the section was too long",
    "size": "the section was too long, and this gave the best sizes",
}


@dataclass
class Topic:
    """A run of blocks that becomes one output file."""

    title: str
    path: list[str]  # breadcrumb of ancestor headings (excluding title)
    blocks: list[Block]
    chapter: int | None = None  # which chapter it is in, counted through the document (see chapter_regions); None = unknown
    chapter_id: str | None = None  # the block id of the heading that begins this chapter
    split_reason: str = "heading"  # why it begins where it does, see SPLIT_REASONS
    oversize_reason: str | None = None  # why it is longer than max_tokens: "long_table", "long_text", ..., "kept_together"

    @property
    def tokens(self) -> int:
        return sum(b.tokens for b in self.blocks)

    @property
    def pages(self) -> tuple[int, int] | None:
        ps = [p for b in self.blocks for p in b.pages]
        return (min(ps), max(ps)) if ps else None
