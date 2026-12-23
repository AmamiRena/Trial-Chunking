"""Where a block comes from, how to point at it, and what became of it in another version.

A citation is the id of an export and the id of a block, plus a range of the block's original text if only a part of it
is meant. An export never changes, so the citation can still be looked up after the document was converted again (see
publish.py). Block ids are made from the source file and the place in it, not from the topics: splitting the same
document differently keeps them. A changed source has other ids; ``match_blocks`` then suggests which ones belong together.
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ir import Block

EXTRACTION_SCHEMA = 2  # part of every block id; raised when the readers describe the same source in another way

# whose words a block has
SOURCE = "source"  # the document's
BOOKMARK = "bookmark"  # the title of a PDF bookmark, put in as a heading: it doesn't stand there on the page
EDITED = "edited_markdown"  # of a topic file that somebody changed after the conversion
LEGACY = "legacy_markdown"  # of a topic file from before blocks were recorded, so nothing is known about their source


@dataclass(frozen=True)
class Location:
    """A place in the source: on a page, or in the lines of a text. Both are counted from 1; None = not known."""

    page: int | None = None
    box: tuple[float, float, float, float] | None = None  # left, top, right, bottom in points, from the top left corner
    artifact: str | None = None  # name of the text whose lines are meant
    lines: tuple[int, int] | None = None  # first and last one
    derived: bool = False  # that text isn't the source itself but was made from it, by pandoc for example
    chapter: str | None = None  # of an EPUB: its file and the id of the section in it, written like a link: "ch1.xhtml#intro"
    part: tuple[int, int] | None = None  # which bytes of the original text are there; None = all of it
    hyphen: bool = False  # the one at the end of this part only divided a word; the text that is shown goes on without it

    def as_dict(self) -> dict:
        out: dict = {} if self.page is None else {"page": self.page}
        if self.box:
            out |= {"box": list(self.box), "unit": "pt", "origin": "top_left"}
        if self.lines:
            out |= {"artifact": self.artifact, "lines": list(self.lines), "derived": self.derived}
        if self.chapter:
            out["chapter"] = self.chapter
        if self.part:
            out["source"] = list(self.part)
        if self.hyphen:
            out["hyphen_removed"] = True
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Location:
        box, lines, part = (tuple(data[k]) if data.get(k) else None for k in ("box", "lines", "source"))
        found = data.get("page"), box, data.get("artifact"), lines, data.get("derived", False)
        return cls(*found, data.get("chapter"), part, data.get("hyphen_removed", False))

    def key(self) -> list:
        """For the id. The name of the source file itself isn't part of it: renaming the file changes nothing."""
        if self.lines:
            return ["lines", self.artifact if self.derived else "", self.lines]
        return ["chapter", self.chapter] if self.chapter else ["page", self.page, self.box]


@dataclass(frozen=True)
class Source:
    """A block as the reader found it. Cleaning, describing or repairing the block never changes this record."""

    kind: str
    text: str
    caption: str = ""
    picture: str = ""  # sha256 of the original picture
    locations: tuple[Location, ...] = ()
    origin: str = SOURCE
    id: str = ""  # see identify()

    def as_dict(self) -> dict:
        return {k: v for k, v in vars(self).items() if v} | {"locations": [loc.as_dict() for loc in self.locations]}

    @classmethod
    def from_dict(cls, data: dict) -> Source:
        return cls(**{"text": "", **data, "locations": tuple(map(Location.from_dict, data["locations"]))})


def joined(first: Source, second: Source, hyphen: bool = False) -> Source:
    """One record for what was found in two places: both texts, each on lines of its own, and which of them is where.
    ``hyphen``: the one at the end of the first text isn't shown."""
    end = len(first.text.encode())
    before = [replace(loc, part=loc.part or (0, end)) for loc in first.locations]
    if hyphen and before:
        before[-1] = replace(before[-1], hyphen=True)
    after = []
    for loc in second.locations:
        a, b = loc.part or (0, len(second.text.encode()))
        after.append(replace(loc, part=(end + 1 + a, end + 1 + b)))
    return replace(first, text=f"{first.text}\n{second.text}", locations=(*before, *after))


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def identify(blocks: list[Block], document: str) -> None:
    """Give every block its id. ``document`` is the sha256 of the file they were read from."""
    seen: Counter[str] = Counter()
    for n, b in enumerate(blocks):
        s = b.source
        place = [loc.key() for loc in s.locations] or ["position", n]
        key = digest(EXTRACTION_SCHEMA, document, s.origin, place, digest(s.kind, s.text, s.caption, s.picture))
        b.source = replace(s, id=digest(key, seen[key])[:16])  # the same words can stand on a page twice
        seen[key] += 1


# -- the same block in another version


@dataclass(frozen=True)
class Match:
    """What became of a block, as a suggestion.

    ``same``: it is there, unchanged and in the corresponding place. ``review``: somebody has to look, because of
    ``reason``: "duplicate" (several blocks have these words), "moved", "changed", or "shown_differently" (a formula
    whose source is the same but which is displayed in another way). ``gone``: there is nothing like it.
    """

    old: str
    status: str
    new: tuple[str, ...] = ()  # the block it is, or the ones it could be
    reason: str = ""


_PROSE = {"text", "heading"}


def _content(record: dict) -> tuple:
    """What has to be equal. Only the kind of line ends and the spacing of prose don't count: one sign, unit or word
    can turn a statement into its opposite."""
    text = record["original"].replace("\r\n", "\n").replace("\r", "\n")
    text = " ".join(text.split()) if record["original_kind"] in _PROSE else text
    return record["original_kind"], text, record.get("caption", ""), record.get("picture_sha256", "")


def match_blocks(old: list[dict], new: list[dict]) -> list[Match]:
    """For every block of ``old`` what became of it in ``new``: records of blocks.jsonl, in reading order.

    Only for two versions of the same document; whether they are is not checked. Nothing is ever changed because of a
    match, and a passage with other words, numbers or signs is at most one to review.
    """
    unchanged = {r["block_id"] for r in old} & {r["block_id"] for r in new}  # same file, same place, same content
    before, after = ([("id", r["block_id"]) if r["block_id"] in unchanged else _content(r) for r in rs] for rs in (old, new))
    same, moved = align(before, after)
    taken = {*same.values(), *moved.values()}
    left = defaultdict(list)
    for j, content in enumerate(after):
        if j not in taken:
            left[content].append(j)
    changed = _changed(old, new, same, taken)

    out = []
    for i, r in enumerate(old):
        reason, found = "", []
        if i in same:
            found = [same[i]]
            shown = new[same[i]]
            reason = "shown_differently" if "formula" in (r["kind"], shown["kind"]) and r["text"] != shown["text"] else ""
        elif i in moved:
            reason, found = "moved", [moved[i]]
        elif left[before[i]]:
            reason, found = "duplicate", left[before[i]]
        elif i in changed:
            reason, found = "changed", changed[i]
        status = "review" if reason else "same" if found else "gone"
        out.append(Match(r["block_id"], status, tuple(new[j]["block_id"] for j in found), reason))
    return out


def align(old: Sequence[Hashable], new: Sequence[Hashable]) -> tuple[dict[int, int], dict[int, int]]:
    """Which items are the same ones, as position in ``old`` -> position in ``new``; and those that moved.

    Certain is what occurs once on both sides, in the longest series that is in the same order. Between two such
    neighbours the same is tried again, so an item that occurs often is found if it occurs once there. A stretch
    that is the same as a whole is taken as it is. Everything else stays open.
    """
    same: dict[int, int] = {}
    moved: dict[int, int] = {}
    gaps = [(range(len(old)), range(len(new)))]
    whole = True
    while gaps:
        a, b = gaps.pop()
        if [old[i] for i in a] == [new[j] for j in b]:
            same.update(zip(a, b))
            continue
        often_a, often_b = Counter(old[i] for i in a), Counter(new[j] for j in b)
        once = {new[j]: j for j in b if often_b[new[j]] == 1}
        pairs = [(i, once[old[i]]) for i in a if often_a[old[i]] == 1 and old[i] in once]
        kept = _in_order(pairs)
        if whole:
            moved = dict(sorted({*pairs} - {*kept}))
            whole = False
        same.update(kept)
        edges = [(a.start - 1, b.start - 1), *kept, (a.stop, b.stop)] if kept else []
        gaps += [(range(i + 1, k), range(j + 1, m)) for (i, j), (k, m) in zip(edges, edges[1:]) if k > i + 1 and m > j + 1]
    return same, moved


def _in_order(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Of pairs sorted by their first number the longest series in which the second ones increase, too."""
    lowest: list[int] = []  # the smallest second number that ends a series of length 1, 2, ...
    ends: list[int] = []  # and which pair that is
    previous: list[int | None] = []
    for k, (_, j) in enumerate(pairs):
        length = bisect_left(lowest, j)
        lowest[length : length + 1], ends[length : length + 1] = [j], [k]
        previous.append(ends[length - 1] if length else None)
    series = []
    k = ends[-1] if ends else None
    while k is not None:
        series.append(pairs[k])
        k = previous[k]
    return series[::-1]


def _changed(old: list[dict], new: list[dict], same: dict[int, int], taken: set[int]) -> dict[int, list[int]]:
    """Positions in ``old`` -> up to three blocks between the same neighbours that look like it, the most similar first."""
    out = {}
    edges = [(-1, -1), *sorted(same.items()), (len(old), len(new))]
    for (i0, j0), (i1, j1) in zip(edges, edges[1:]):
        free = [(j, new[j]["kind"], _triples(new[j])) for j in range(j0 + 1, j1) if j not in taken]
        for n, i in enumerate(range(i0 + 1, i1) if free else ()):
            words, middle = _triples(old[i]), n * len(free) // (i1 - i0 - 1)  # in a long part that was rewritten, only look near its place
            near = [(j, len(words & t) / len(words | t)) for j, kind, t in free[max(0, middle - 20) : middle + 21] if kind == old[i]["kind"]]
            if found := sorted((-share, j) for j, share in near if share >= 0.4):
                out[i] = [j for _, j in found[:3]]
    return out


def _triples(record: dict) -> set[str]:
    """What a text consists of; works in any language."""
    text = record["text"] + record.get("caption", "")
    return {text[k : k + 3] for k in range(max(1, len(text) - 2))}
