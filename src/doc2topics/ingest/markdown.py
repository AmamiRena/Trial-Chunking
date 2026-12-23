"""Markdown (pandoc output) -> IR blocks. Used for EPUB; works for any pandoc-readable input."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from ..evidence import Location, Source
from ..ir import Block
from .assets import AssetWriter, SavedPicture

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_IMAGE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)(?:\s+\"[^\"]*\")?\)(\{[^}]*\})?\s*$")
_INLINE_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_DESCRIBED = re.compile(r"\A(!\[[^\]]*\]\([^)]*\))\n> (.*)\Z", re.S)
_CAPTIONED = re.compile(r"\A((?:\|.*\n)+)\*([^\n]+)\*\Z")
_WRAPPER = re.compile(r"^\s*(?:</?(?:div|section|span|article|aside|nav)\b[^>]*>\s*)+$", re.I)


def _paragraphs(lines: list[str]):
    """Yield (kind_hint, text, first line, last line) chunks, keeping fenced code, $$ math and HTML tables intact."""
    i, buf = 0, []

    def flush():
        if buf:
            yield None, "\n".join(buf).strip(), i - len(buf) + 1, i
            buf.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        fence = stripped[:3] if stripped.startswith(("```", "~~~")) else None
        if fence or stripped.startswith("$$") or stripped.lower().startswith("<table"):
            yield from flush()
            first = i + 1
            end = {"```": "```", "~~~": "~~~"}.get(fence or "", "$$" if stripped.startswith("$$") else "</table>")
            chunk = [line]
            # text may follow the closing $$ or </table> ("$$x=1$$ (2)"); it must not leave the block open
            closes = (lambda s: s.endswith(end)) if fence else (lambda s: end in s)
            done = closes(stripped.lower()[len(end) :]) if fence or end == "$$" else closes(stripped.lower())
            while not done and i + 1 < len(lines):
                i += 1
                chunk.append(lines[i])
                done = closes(lines[i].strip().lower())
            kind = "code" if fence else ("formula" if end == "$$" else "table")
            yield kind, "\n".join(chunk).strip(), first, i + 1
        elif not stripped:
            yield from flush()
        else:
            buf.append(line.rstrip())
        i += 1
    yield from flush()


def blocks_from_markdown(
    text: str, media_root: Path, assets: AssetWriter, artifact: str = "", derived: bool = False
) -> list[Block]:
    """``artifact``: the name of this text, to say where in it each block stands; ``derived``: a program wrote it."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    for hint, para, first, last in _paragraphs(lines):
        if not para or _WRAPPER.match(para):
            continue
        block = _block(hint, para, lambda link: assets.add_file(media_root / link))
        if block is not None:
            block.source = Source(
                block.kind,
                "\n".join(lines[first - 1 : last]),
                block.source.caption,
                block.source.picture,
                (Location(artifact=artifact, lines=(first, last), derived=derived),),
            )
            blocks.append(block)
    return blocks


def topic_blocks(text: str, first_line: int = 1) -> list[Block]:
    """The blocks of a topic file, or a part of one, with the marks render/markdown.py uses for descriptions of pictures
    and captions of tables. ``first_line``: the number of its first line. Links stay as they are, no file is opened."""
    blocks = []
    for hint, para, first, last in _paragraphs(text.split("\n")):
        if not para or _WRAPPER.match(para):
            continue
        caption = description = ""
        if hint is None and (m := _DESCRIBED.match(para)):
            para, description = m.groups()
        elif hint is None and (m := _CAPTIONED.match(para)):
            para, caption = m.groups()
        b = _block(hint, para, lambda link: SavedPicture(link, None))
        b.caption, b.description = b.caption or caption, description
        b.refresh()
        b.source = Source(b.kind, para, b.caption, locations=(Location(lines=(first + first_line - 1, last + first_line - 1)),))
        blocks.append(b)
    return blocks


def _block(hint: str | None, para: str, picture: Callable[[str], SavedPicture | None]) -> Block | None:
    """``picture`` gives what a link to a picture leads to."""
    if hint:
        return Block(kind=hint, md=para)
    lines = para.splitlines()
    if len(lines) == 1 and (m := _HEADING.match(lines[0])):
        return Block(kind="heading", md=m.group(2), level=len(m.group(1)))
    if m := _IMAGE.match(para):
        return picture_block(picture(m.group("src")), m.group("alt"))
    if all(ln.lstrip().startswith("|") for ln in lines):
        return Block(kind="table", md=para)

    def inline(m: re.Match) -> str:
        pic = picture(m.group(2))
        return f"![{m.group(1)}]({pic.asset})" if pic else ""

    return Block(kind="list" if _LIST.match(lines[0]) else "text", md=_INLINE_IMAGE.sub(inline, para))


def picture_block(pic: SavedPicture | None, caption: str, page: int | None = None) -> Block | None:
    if pic is None:
        return None
    source = Source("picture", "", caption, pic.digest)
    return Block(kind="picture", md="", caption=caption, asset=pic.asset, image=pic.image, page=page, source=source)
