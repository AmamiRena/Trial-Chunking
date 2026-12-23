"""concepts.jsonl: every term of a document, and each place where it is named.

One record per line for every concept:

    schema_version    of this record, see CONCEPTS_SCHEMA
    id, label         the id is the one in graph.json, if the map has this concept
    kind              "term", or "symbol": a letter that a formula defines
    aliases           other names the text uses, for example the short form; only if there are any
    scope             symbol: the section in which it means this, with the headings above it
    depends_on        ids of the concepts on the right side of its formula; only if there are any
    proposed_home     nobody defines the term, but one topic clearly deals with it: a place there, like those below
    occurrences       in reading order:
        block_id, part, start, end    bytes ``start`` up to ``end`` of the field ``part`` of this block's record
        surface       the words that are there
        topic         key of the topic in graph.json
        role          "definition"; "heading": it names the section; or "mention"
        method        how that was recognised: "formula", "heading", "label", "prose", "abbreviation", or "match" for a mention
        confidence    not for a mention: weight of the method in the settings. It is good for ranking, and no probability
        definition    not for a mention: all of the definition, as bytes [start, end] of the same field
        alternatives  ids of other concepts that the words could mean here; only if there are any
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .blocks import BLOCKS_FILE, read_blocks

if TYPE_CHECKING:
    from ..relate.inventory import Concept, Occurrence

CONCEPTS_FILE = "concepts.jsonl"
CONCEPTS_SCHEMA = 1  # raised when a field changes its meaning


def write_concepts(inventory: list[Concept], keys: list[str], folder: Path) -> None:
    """``keys``: of the topics."""
    lines = (json.dumps(_record(c, keys), ensure_ascii=False) + "\n" for c in sorted(inventory, key=lambda c: c.id))
    (folder / CONCEPTS_FILE).write_bytes("".join(lines).encode())


def _record(c: Concept, keys: list[str]) -> dict:
    known = {"aliases": sorted(c.aliases - {c.label}), "scope": list(c.scope), "depends_on": sorted(d.id for d in c.depends_on)}
    return {
        "schema_version": CONCEPTS_SCHEMA,
        "id": c.id,
        "label": c.label,
        "kind": c.kind,
        **{name: value for name, value in known.items() if value},
        **({"proposed_home": _occurrence(c.home, keys)} if c.home else {}),
        "occurrences": [_occurrence(o, keys) for o in c.occurrences],
    }


def _occurrence(o: Occurrence, keys: list[str]) -> dict:
    field = o.field

    def as_bytes(place: tuple[int, int]) -> list[int]:
        return list(place) if field.isascii() else [len(field[:i].encode()) for i in place]

    start, end = as_bytes(o.place)
    return {
        "block_id": o.line.block.source.id,
        "part": o.line.part,
        "start": start,
        "end": end,
        "surface": o.surface,
        "topic": keys[o.line.topic],
        "role": o.role,
        "method": o.method,
        **({"confidence": o.weight, "definition": as_bytes(o.definition)} if o.definition else {}),
        **({"alternatives": sorted(c.id for c in o.alternatives if c.id)} if any(c.id for c in o.alternatives) else {}),
    }


def read_concepts(file: Path) -> list[dict]:
    """The records in ``file``; ValueError tells what is wrong with it."""
    try:
        records = [json.loads(line) for line in file.read_bytes().decode().split("\n") if line]
        versions = {r["schema_version"] for r in records}
        if any(not {"id", "label", "kind", "occurrences"} <= r.keys() for r in records):
            raise KeyError
    except OSError:
        raise ValueError(f"{CONCEPTS_FILE} is missing") from None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(f"{CONCEPTS_FILE} is unreadable") from None
    if versions - {CONCEPTS_SCHEMA}:
        raise ValueError(f"{CONCEPTS_FILE} was written by another version of doc2topics")
    return records


def check_concepts(folder: Path) -> list[str]:
    """What is wrong with the inventory of an export."""
    try:
        records = read_concepts(folder / CONCEPTS_FILE)
        fields = {(r["block_id"], part): r[part].encode() for r in read_blocks(folder / BLOCKS_FILE) for part in ("text", "caption") if r.get(part)}
        ids = {r["id"] for r in records}
        others = {i for r in records for i in (*r.get("depends_on", ()), *(a for o in r["occurrences"] for a in o.get("alternatives", ())))}
        if len(ids) != len(records) or others - ids:
            return [f"{CONCEPTS_FILE} has a wrong or repeated id"]
        for r in records:
            for o in [*r["occurrences"], *([r["proposed_home"]] if "proposed_home" in r else [])]:
                if fields[o["block_id"], o["part"]][o["start"] : o["end"]] != o["surface"].encode() or not o["surface"]:
                    return [f"{CONCEPTS_FILE} doesn't fit the blocks ({r['id']!r} in block {o['block_id']})"]
    except ValueError as e:
        return [str(e)]
    except (KeyError, TypeError):
        return [f"{CONCEPTS_FILE} doesn't fit the blocks"]
    return []
