"""Write topic files, blocks.jsonl, 00_index.md and manifest.json for one document."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from ..evidence import identify
from ..ir import Topic, token_counter
from ..quality import summary
from .blocks import write_blocks
from .markdown import Span, render_topic, slugify


def write_output(topics: list[Topic], folder: Path, meta: dict) -> dict:
    """Render every topic into ``folder``, which is a new one (see publish.py), and return the manifest."""
    blocks = [b for t in topics for b in t.blocks]
    if not all(b.source.id for b in blocks):  # not from a reader
        identify(blocks, meta.get("source_sha256", ""))
    width = max(2, len(str(len(topics))))
    entries, places = [], []
    for n, topic in enumerate(topics, start=1):
        topic_id = str(n).zfill(width)
        entry = {"id": topic_id, "title": topic.title, "path": topic.path, "file": f"{topic_id}-{slugify(topic.title)}.md"}
        data, spans = render_topic(topic, topic_id)
        (folder / entry["file"]).write_bytes(data)
        entries.append(describe(entry, topic, folder))
        places.append(spans)
    manifest = {
        **meta,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "token_counter": token_counter(),
        "topics": entries,
    }
    write_manifest(manifest, topics, places, folder)
    return manifest


_LINKED = re.compile(r"""(?:\]\(|\bsrc=")(assets/[^)"\s]+)""")


def describe(entry: dict, topic: Topic, folder: Path) -> dict:
    """The entry of a topic in the manifest, brought in line with its content; its file is in ``folder``."""
    pictures = [name for b in topic.blocks for name in ([b.asset] if b.asset else _LINKED.findall(b.md) if b.kind != "code" else [])]
    shown = {b.asset for b in topic.blocks}
    return entry | {
        "pages": list(topic.pages) if topic.pages else None,
        "tokens": topic.tokens,
        "assets": [name for name in dict.fromkeys(pictures) if name in shown or (folder / name).is_file()],
        "blocks": [b.source.id for b in topic.blocks],
        "chapter_id": topic.chapter_id,
        "split_reason": topic.split_reason,
        "oversize_reason": topic.oversize_reason,
        "sha1": hashlib.sha1((folder / entry["file"]).read_bytes()).hexdigest(),
    }


def write_manifest(manifest: dict, topics: list[Topic], places: list[list[Span]], folder: Path) -> None:
    """Everything that describes the topic files, which are there already. ``places``: the spans in each of them."""
    write_blocks([(e["file"], t, spans) for e, t, spans in zip(manifest["topics"], topics, places, strict=True)], folder)
    manifest["total_tokens"] = sum(e["tokens"] for e in manifest["topics"])
    manifest["quality"] = summary([b for t in topics for b in t.blocks], manifest.get("quality") or {})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "00_index.md").write_bytes(index_md(manifest).encode())


def index_md(manifest: dict) -> str:
    rows = ["| # | Topic | Section | Pages | Tokens |", "|---|---|---|---|---|"]
    for e in manifest["topics"]:
        pages = "" if not e["pages"] else "-".join(str(p) for p in sorted(set(e["pages"])))
        title = e["title"].replace("|", "\\|")
        section = " > ".join(e["path"]).replace("|", "\\|")
        rows.append(f"| {e['id']} | [{title}]({e['file']}) | {section} | {pages} | {e['tokens']} |")
    head = f"# {manifest['title']}\n\n{len(manifest['topics'])} topics, {manifest['total_tokens']} tokens total.\n"
    head += "".join(f"\n> {note}\n" for note in (manifest.get("quality") or {}).get("messages", []))
    return head + "\n" + "\n".join(rows) + "\n"
