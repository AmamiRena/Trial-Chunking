"""Topic -> compact Markdown file (minimal front matter, relative headings, linked assets)."""

from __future__ import annotations

import re
import unicodedata

from ..ir import Block, Topic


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


def render_block(b: Block, base_level: int) -> str:
    if b.kind == "heading":
        level = min(max(b.level - base_level + 1, 1), 6)
        return f"{'#' * level} {b.md}"
    if b.kind == "table" and b.caption:
        return f"{b.md}\n*{b.caption}*"
    return b.md


def render_topic(topic: Topic, topic_id: str) -> str:
    levels = [b.level for b in topic.blocks if b.kind == "heading"]
    base = min(levels) if levels else 1
    body = [render_block(b, base) for b in topic.blocks]
    if not topic.blocks or topic.blocks[0].kind != "heading":
        body.insert(0, f"# {topic.title}")
    return front_matter(topic, topic_id) + "\n\n" + "\n\n".join(body).strip() + "\n"
