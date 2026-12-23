"""Topic -> compact Markdown file (minimal front matter, relative headings, linked assets)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..ir import Block, Topic, picture_link


def slugify(text: str, max_len: int = 50) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"[\s_-]+", "-", text).strip("-")[:max_len].rstrip("-") or "topic"


def _yaml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def front_matter(topic: Topic, topic_id: str) -> str:
    lines = [f"id: {topic_id}", f"title: {_yaml_str(topic.title)}"]
    if topic.path:
        lines.append(f"path: {_yaml_str(' > '.join(topic.path))}")
    if topic.pages:
        a, b = topic.pages
        lines.append(f"pages: {a}" if a == b else f"pages: {a}-{b}")
    lines.append(f"tokens: {topic.tokens}")
    return "---\n" + "\n".join(lines) + "\n---"


@dataclass(frozen=True)
class Span:
    """The bytes from ``start`` up to ``end`` of a topic file, which show one part of a block."""

    block: Block
    part: str  # which: the field of that name in the block's record, see blocks.py
    start: int
    end: int


def base_level(blocks: list[Block]) -> int:
    """The heading level that is written as "#"."""
    return min((b.level for b in blocks if b.kind == "heading"), default=1)


def pieces(b: Block, base: int) -> list[tuple[str, str]]:
    """The block as it is written, as (text, part); what only marks it up belongs to no part."""
    if b.kind == "heading":
        return [("#" * min(max(b.level - base + 1, 1), 6) + " ", ""), (b.md, "text")]
    if b.kind == "picture":
        return [(picture_link(b), "text"), *([("\n> ", ""), (b.description, "description")] if b.description else [])]
    if b.kind == "table" and b.caption:
        return [(b.md, "text"), ("\n*", ""), (b.caption, "caption"), ("*", "")]
    return [(b.md, "text")]


def render_topic(topic: Topic, topic_id: str) -> tuple[bytes, list[Span]]:
    """The content of the file, and where in it every block is. That is counted while writing: the same words can
    stand in a topic several times, so they can't be looked for afterwards."""
    base = base_level(topic.blocks)
    body: list[tuple[str, str, Block | None]] = []
    if not topic.blocks or topic.blocks[0].kind != "heading":
        body.append((f"# {topic.title}", "", None))
    for b in topic.blocks:
        if body:
            body.append(("\n\n", "", None))
        body += [(text, part, b) for text, part in pieces(b, base)]

    data = bytearray((front_matter(topic, topic_id) + "\n\n").encode())
    spans = []
    for text, part, b in _stripped(body):
        start = len(data)
        data += text.encode()
        if b is not None and part and text:
            spans.append(Span(b, part, start, len(data)))
    return bytes(data + b"\n"), spans


def _stripped(body: list[tuple[str, str, Block | None]]) -> list[tuple[str, str, Block | None]]:
    """Without white space at the beginning and the end of the whole."""
    for at, strip in ((0, str.lstrip), (-1, str.rstrip)):
        while body and not (text := strip(body[at][0])):
            body.pop(at)
        if body:
            body[at] = (text, *body[at][1:])
    return body
