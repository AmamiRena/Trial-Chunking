"""blocks.jsonl: what was found in the source, where that was, and which bytes of which topic file show it.

One record per line for every block, in reading order:

    schema_version    of this record, see BLOCKS_SCHEMA
    block_id          stays the same when the same reading of a document is split into other topics
    kind, level       of the block as it is shown; level only for headings (1 = outermost)
    text              as it is shown; caption, asset, description: only if there is one. A description is a model's.
    original          as it was found, original_kind: what it was taken for; picture_sha256: of the original picture
    origin            whose words these are: see evidence.py
    bookmark_page     heading: the PDF has a bookmark with these words, which leads to that page
    locations         where in the source: page, and box on it; or lines of a text. null = not known. If there are several,
                      ``source`` says which bytes of ``original`` are there, and ``hyphen_removed`` that ``text`` goes on
                      without the hyphen at their end
    quality           {"status": "unflagged"}, or "needs_review", with a ``reason`` from ir.WARNINGS if a reader saw one
    spans             where it is shown: bytes ``start`` up to ``end`` of ``file``. They are exactly the UTF-8 text of the
                      field ``part``. ``source``: which bytes of ``original`` that stands for; null for other fields

Bytes outside of all spans were added by doc2topics: front matter, heading marks, the title of a topic without one.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path

from ..evidence import EDITED, LEGACY, Location, Source, align, digest, identify
from ..ingest.markdown import topic_blocks
from ..ir import Block, Topic
from .markdown import Span, base_level, pieces

BLOCKS_FILE = "blocks.jsonl"
BLOCKS_SCHEMA = 1  # raised when a field changes its meaning


# -- writing


def write_blocks(topics: list[tuple[str, Topic, list[Span]]], folder: Path) -> None:
    """``topics``: name of the file, the topic, and where in the file its blocks are."""
    records: dict[str, dict] = {}
    for file, topic, spans in topics:
        for b in topic.blocks:
            records.setdefault(b.source.id, _record(b))
        data = (folder / file).read_bytes()
        for s in spans:
            record = records[s.block.source.id]
            record[s.part] = data[s.start : s.end].decode()  # white space around the whole topic was left out
            size = len(record["original"].encode()) if s.part in ("text", "original") else 0
            place = {"file": file, "start": s.start, "end": s.end, "part": s.part, "source": [0, size] if size else None}
            record["spans"].append(place)
    lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
    (folder / BLOCKS_FILE).write_bytes("".join(lines).encode())


def _record(b: Block) -> dict:
    s = b.source
    text = next(text for text, part in pieces(b, 1) if part == "text")
    optional = {"caption": b.caption, "asset": b.asset, "description": b.description, "picture_sha256": s.picture}
    return {
        "schema_version": BLOCKS_SCHEMA,
        "block_id": s.id,
        "kind": b.kind,
        **({"level": b.level} if b.kind == "heading" else {}),
        "text": text,
        **{name: value for name, value in optional.items() if value},
        "original": s.text,
        "original_kind": s.kind,
        "origin": s.origin,
        **({"bookmark_page": b.bookmark} if b.bookmark else {}),
        "locations": [loc.as_dict() for loc in s.locations] or None,
        "quality": {"status": "needs_review" if b.suspect or b.warning else "unflagged", **({"reason": b.warning} if b.warning else {})},
        "spans": [],
    }


def summary(blocks: list[Block]) -> dict:
    """For the manifest: how much of the document can be traced back, and what somebody should look at."""
    return {
        "blocks": len(blocks),
        "origins": dict(sorted(Counter(b.source.origin for b in blocks).items())),
        "without_location": sum(not b.source.locations for b in blocks),
        "needs_review": [b.source.id for b in blocks if b.suspect or b.warning],
    }


# -- reading


def read_blocks(file: Path) -> list[dict]:
    """The records in ``file``; ValueError tells what is wrong with it."""
    try:
        records = [json.loads(line) for line in file.read_bytes().decode().split("\n") if line]
        versions = {r["schema_version"] for r in records}
        if any(not {"block_id", "kind", "text", "original", "original_kind", "origin", "spans"} <= r.keys() for r in records):
            raise KeyError
    except OSError:
        raise ValueError(f"{BLOCKS_FILE} is missing") from None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(f"{BLOCKS_FILE} is unreadable") from None
    if versions - {BLOCKS_SCHEMA}:
        raise ValueError(f"{BLOCKS_FILE} was written by another version of doc2topics")
    return records


def check_blocks(folder: Path, topics: list[dict]) -> list[str]:
    """What is wrong with the records of an export; ``topics`` are the entries of its manifest."""
    try:
        records = read_blocks(folder / BLOCKS_FILE)
        ids = {r["block_id"] for r in records}
        if len(ids) != len(records):
            return [f"{BLOCKS_FILE} has two blocks with the same id"]
        if {i for t in topics for i in t["blocks"]} != ids:
            return [f"{BLOCKS_FILE} has other blocks than the topics"]
        files = {t["file"]: (folder / t["file"]).read_bytes() for t in topics}
        for r in records:
            if any(files[s["file"]][s["start"] : s["end"]] != r[s["part"]].encode() for s in r["spans"]):
                return [f"{BLOCKS_FILE} doesn't fit the topic files (block {r['block_id']})"]
    except ValueError as e:
        return [str(e)]
    except (KeyError, TypeError, OSError):
        return [f"{BLOCKS_FILE} doesn't fit the topic files"]
    return []


def _block(r: dict) -> Block:
    locations = tuple(map(Location.from_dict, r["locations"] or ()))
    source = Source(r["original_kind"], r["original"], r.get("caption", ""), r.get("picture_sha256", ""), locations, r["origin"], r["block_id"])
    values = {name: r[name] for name in ("level", "asset", "caption", "description") if name in r}
    page, warning = next((loc.page for loc in locations if loc.page), None), r["quality"].get("reason", "")
    suspect = r["quality"]["status"] == "needs_review" and not warning
    values |= {"page": page, "suspect": suspect, "warning": warning, "bookmark": r.get("bookmark_page")}
    block = Block(r["kind"], r["text"], source=source, **values)
    if block.kind != "picture":
        block.md = r["text"]  # exactly, whatever Block tidies on creation
    return block


def read_topics(folder: Path, manifest: dict, edited: Collection[str] = ()) -> list[tuple[Topic, list[Span]]]:
    """The topics of an export with the places of their blocks in the files, without reading the source again.

    ``edited``: files that somebody changed since. Of these only blocks that are still there word for word keep their
    record; what is new or different has no known place in the source. Exports from before there were records are read
    from their Markdown as a whole.
    """
    file = folder / BLOCKS_FILE
    records = {r["block_id"]: r for r in read_blocks(file)} if file.exists() else None
    out = []
    for e in manifest["topics"]:
        name = e["file"]
        found = [records[i] for i in e["blocks"]] if records else []
        blocks = [_block(r) for r in found]
        if records is not None and name not in edited:
            spans = [Span(b, s["part"], s["start"], s["end"]) for b, r in zip(blocks, found) for s in r["spans"] if s["file"] == name]
        else:
            blocks, spans = _reread(folder / name, EDITED if name in edited else LEGACY, e["title"], blocks)
        reasons = {k: e.get(k) for k in ("chapter_id", "split_reason", "oversize_reason")}
        out.append((Topic(e["title"], e["path"], blocks, **reasons), spans))
    return out


class _TopicFile:
    """A topic file as it is now, whoever wrote it: its lines, counted from 1, and where they are in bytes."""

    def __init__(self, path: Path):
        self.name, data = path.name, path.read_bytes()
        self.digest = hashlib.sha256(data).hexdigest()
        try:
            parts = re.split(r"(\r\n|\r|\n)", data.decode("utf-8"))
        except UnicodeDecodeError:
            raise ValueError(f"{self.name} is not UTF-8 text") from None
        self.lines, self.breaks = parts[::2], [*parts[1::2], ""]
        self.starts = [0]
        for line, end in zip(self.lines, self.breaks):
            self.starts.append(self.starts[-1] + len((line + end).encode()))
        head = [n for n, line in enumerate(self.lines, 1) if line.rstrip() == "---"][:2]
        self.first = head[1] + 1 if len(head) == 2 and head[0] == 1 else 1  # after the front matter

    def words(self, first: int, last: int) -> str:
        return "".join(line + end for line, end in zip(self.lines[first - 1 : last], self.breaks[first - 1 : last]))[: -len(self.breaks[last - 1]) or None]

    def paragraphs(self) -> list[tuple[int, int]]:
        """First and last line of everything between empty lines."""
        filled = [n for n in range(self.first, len(self.lines) + 1) if self.lines[n - 1].strip()]
        starts = [n for k, n in enumerate(filled) if k == 0 or filled[k - 1] != n - 1]
        ends = [n for k, n in enumerate(filled) if k == len(filled) - 1 or filled[k + 1] != n + 1]
        return list(zip(starts, ends))

    def read(self, first: int, last: int, origin: str) -> list[tuple[Block, list[Span]]]:
        """The blocks in these lines. What they were made from isn't known, so the file itself is their source."""
        out = []
        for b in topic_blocks("\n".join(self.lines[first - 1 : last]), first):
            lines = b.source.locations[0].lines
            words, start = self.words(*lines), self.starts[lines[0] - 1]
            b.source = replace(b.source, text=words, origin=origin, locations=(Location(artifact=self.name, lines=lines),))
            out.append((b, [Span(b, "original", start, start + len(words.encode()))]))
        return out


def _reread(path: Path, origin: str, title: str, before: list[Block]) -> tuple[list[Block], list[Span]]:
    """A topic from its file. Wherever a block of ``before`` still has the same text, and it is clear which one it is,
    it is that block; the rest is new."""
    file = _TopicFile(path)
    paragraphs = file.paragraphs()
    base = base_level(before)
    if before and before[0].kind != "heading" and paragraphs and file.words(*paragraphs[0]) == f"# {title}":
        file.first = paragraphs.pop(0)[1] + 1  # render_topic put the title there, it is no block

    written = [pieces(b, base) for b in before]
    texts = ["".join(text for text, _ in parts) for parts in written]
    split = [(i, part) for i, text in enumerate(texts) for part in re.split(r"\n(?:[ \t]*\n)+", text)]
    same, _ = align([part for _, part in split], [file.words(*p) for p in paragraphs])
    out: list[tuple[Block, list[Span]]] = []
    line = file.first
    for i, b in enumerate(before):
        found = [same.get(k) for k, (owner, _) in enumerate(split) if owner == i]
        if None in found:
            continue
        first, last = paragraphs[found[0]][0], paragraphs[found[-1]][1]
        if first < line or file.words(first, last) != texts[i]:
            continue
        new = file.read(line, first - 1, origin)
        start, spans = file.starts[first - 1], []
        for text, part in written[i]:
            end = start + len(text.encode())
            if part and text:
                spans.append(Span(b, part, start, end))
            start = end
        out += [*new, (b, spans)]
        line = last + 1
    out += file.read(line, len(file.lines), origin)

    new = [b for b, _ in out if b.source.origin == origin and not b.source.id]
    for b in new:
        b.level += base - 1 if b.kind == "heading" else 0  # in the file the outermost heading has level 1
    identify(new, digest(file.name, file.digest))
    return [b for b, _ in out], [s for _, spans in out for s in spans]
