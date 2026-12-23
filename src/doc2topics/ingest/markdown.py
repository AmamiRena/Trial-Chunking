"""Markdown (pandoc output) -> IR blocks. Used for EPUB; works for any pandoc-readable input."""

from __future__ import annotations

import re
from pathlib import Path

from ..ir import Block
from .assets import AssetWriter

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_IMAGE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)(?:\s+\"[^\"]*\")?\)(\{[^}]*\})?\s*$")
_INLINE_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_WRAPPER = re.compile(r"^\s*(?:</?(?:div|section|span|article|aside|nav)\b[^>]*>\s*)+$", re.I)


def _paragraphs(text: str):
    """Yield (kind_hint, text) chunks, keeping fenced code, $$ math and HTML tables intact."""
    lines = text.splitlines()
    i, buf = 0, []

    def flush():
        if buf:
            yield None, "\n".join(buf).strip()
            buf.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        fence = stripped[:3] if stripped.startswith(("```", "~~~")) else None
        if fence or stripped.startswith("$$") or stripped.lower().startswith("<table"):
            yield from flush()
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
            yield kind, "\n".join(chunk).strip()
        elif not stripped:
            yield from flush()
        else:
            buf.append(line.rstrip())
        i += 1
    yield from flush()


def blocks_from_markdown(text: str, media_root: Path, assets: AssetWriter) -> list[Block]:
    blocks: list[Block] = []
    for hint, para in _paragraphs(text):
        if not para or _WRAPPER.match(para):
            continue
        if hint:
            blocks.append(Block(kind=hint, md=para))
            continue
        lines = para.splitlines()
        if len(lines) == 1 and (m := _HEADING.match(lines[0])):
            blocks.append(Block(kind="heading", md=m.group(2), level=len(m.group(1))))
        elif m := _IMAGE.match(para):
            pic = assets.add_file(media_root / m.group("src"))
            if pic is not None:
                blocks.append(Block(kind="picture", md="", caption=m.group("alt"), asset=pic.asset, image=pic.image))
        elif all(ln.lstrip().startswith("|") for ln in lines):
            blocks.append(Block(kind="table", md=para))
        else:
            para = _INLINE_IMAGE.sub(lambda mm: _inline(mm, media_root, assets), para)
            blocks.append(Block(kind="list" if _LIST.match(lines[0]) else "text", md=para))
    return blocks


def _inline(m: re.Match, media_root: Path, assets: AssetWriter) -> str:
    pic = assets.add_file(media_root / m.group(2))
    return f"![{m.group(1)}]({pic.asset})" if pic else ""
