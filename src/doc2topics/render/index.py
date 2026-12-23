"""Write topic files, 00_index.md and manifest.json for one document."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ..ir import Topic
from .markdown import render_topic, slugify


def write_output(topics: list[Topic], out_dir: Path, meta: dict) -> dict:
    """Render every topic into out_dir (stale topic files are removed) and return the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("[0-9]*-*.md"):
        old.unlink()
    (out_dir / "graph.json").unlink(missing_ok=True)  # it would point at the removed files

    width = max(2, len(str(len(topics))))
    entries = []
    for n, topic in enumerate(topics, start=1):
        topic_id = str(n).zfill(width)
        fname = f"{topic_id}-{slugify(topic.title)}.md"
        text = render_topic(topic, topic_id)
        (out_dir / fname).write_text(text, encoding="utf-8")
        entries.append(
            {
                "id": topic_id,
                "title": topic.title,
                "path": topic.path,
                "pages": list(topic.pages) if topic.pages else None,
                "tokens": topic.tokens,
                "file": fname,
                "assets": [b.asset for b in topic.blocks if b.asset],
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
            }
        )

    manifest = {
        **meta,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_tokens": sum(e["tokens"] for e in entries),
        "topics": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "00_index.md").write_text(_index_md(manifest), encoding="utf-8")
    return manifest


def _index_md(manifest: dict) -> str:
    rows = ["| # | Topic | Section | Pages | Tokens |", "|---|---|---|---|---|"]
    for e in manifest["topics"]:
        pages = "" if not e["pages"] else "-".join(str(p) for p in sorted(set(e["pages"])))
        title = e["title"].replace("|", "\\|")
        section = " > ".join(e["path"]).replace("|", "\\|")
        rows.append(f"| {e['id']} | [{title}]({e['file']}) | {section} | {pages} | {e['tokens']} |")
    head = f"# {manifest['title']}\n\n{len(manifest['topics'])} topics, {manifest['total_tokens']} tokens total.\n"
    return head + "\n" + "\n".join(rows) + "\n"
