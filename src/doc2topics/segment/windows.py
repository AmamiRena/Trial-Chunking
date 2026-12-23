"""Texts for an embedding model: everything that some blocks say, in pieces it can read as a whole.

A model reads only so much at once, and many drop the rest without a word. So a long paragraph is divided between its
sentences, a long table between its rows (each piece begins with the header again), and what has neither between words or
characters. The topic files aren't affected. Each ``Window`` knows which characters of which blocks it stands for.

To compare passages of several windows, their vectors are averaged, each by the tokens that no other window covers:
``weighted_sums`` adds them up, and ``unit_rows`` of any sum of those is the vector of all that went into it.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from langchain_core.embeddings import Embeddings

from ..ir import Block, count_tokens

PIECE_TOKENS = 300  # small models read only 512 of their own tokens, which can be shorter than those counted here
SPLIT, SIMILAR = "split", "similar"  # what the vectors are for, see said()

_LINES = re.compile(r"\n+")
_SENTENCES = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][\"'”’)\]])\s+|(?<=[。！？])")
_SPACES = re.compile(r"\s+")
_HTML_ROWS = re.compile(r"(?<=</tr>)\s*", re.I)
_HEADER = re.compile(r"^\|.*\n\|(?:[ :]*-+[ :]*\|)+\n", re.M)  # the first row of a pipe table and the line below it
_HTML_HEADER = re.compile(r"<thead\b.*?</thead>|<tr\b.*?</tr>", re.I | re.S)

Count = Callable[[str], int]


@dataclass(frozen=True)
class Window:
    text: str  # as the model gets it
    tokens: int
    weight: int  # tokens of ``parts``. The others are repeated or added: the header of a table that goes on, a title
    parts: tuple[tuple[str, int, int], ...]  # block id, and from where to where in what the block says (see said())
    purpose: str


def said(b: Block, purpose: str) -> str:
    """What a block says. A description is a model's, so it may help to decide where to split, but never links topics:
    it would be missing when they are read from their files again."""
    if purpose == SPLIT and b.kind == "picture" and b.description:
        return f"{b.plain}\nPicture: {b.description}".strip()
    return b.plain


def windows(groups: Iterable[list[Block]], budget: int, purpose: str, title: str = "") -> list[Window]:
    """Pieces of at most ``budget`` tokens, in order. A group is only divided if it is too long by itself, and so is a
    block. ``title`` goes above the first piece."""
    out: list[Window] = []
    current = [_window(title[slice(*cut(title, budget // 2)[0])], purpose)] if title.strip() else []

    def add(item: Window) -> None:
        tokens = sum(i.tokens for i in current) + item.tokens
        if tokens > budget or tokens + len(current) > budget and _joined([*current, item]).tokens > budget:
            close()
        current.append(item)

    def close() -> None:
        if any(i.parts for i in current):
            out.append(_joined(current))
        current.clear()

    for group in groups:
        found = [(b, _window(text, purpose, b)) for b in group if (text := said(b, purpose)).strip()]
        if found and (whole := _joined([item for _, item in found])).tokens <= budget:
            add(whole)
            continue
        for b, item in found:
            if item.tokens <= budget:
                add(item)
                continue
            room = budget - sum(i.tokens for i in current) - len(current)  # below a heading, say
            for piece in _divided(b, item.text, budget, room if room >= budget // 2 else budget, purpose):
                add(piece)
    close()
    return out


def _window(text: str, purpose: str, b: Block | None = None, start: int = 0, header: str = "") -> Window:
    """``text``: what the block says from ``start`` on; without a block it is something added."""
    weight = count_tokens(text) if b else 0
    parts = ((b.source.id, start, start + len(text)),) if b else ()
    return Window(header + text, count_tokens(header + text) if header or not b else weight, weight, parts, purpose)


def _joined(items: list[Window]) -> Window:
    if len(items) == 1:
        return items[0]
    text = "\n".join(i.text for i in items)
    return Window(text, count_tokens(text), sum(i.weight for i in items), tuple(p for i in items for p in i.parts), items[0].purpose)


def _divided(b: Block, text: str, budget: int, room: int, purpose: str) -> Iterator[Window]:
    """A block that is too long, in pieces. The first of them has to fit into ``room``."""
    breaks = (_SENTENCES, _LINES, _SPACES) if b.kind == "text" else (_LINES, _SENTENCES, _SPACES)
    header = None
    if b.kind == "table":
        if b.md.startswith("<"):
            breaks = (_HTML_ROWS, *breaks)
            header = _HTML_HEADER.search(text)
            header = header if header and "<th" in header[0].lower() else None
        else:
            header = _HEADER.search(text)
        if header and count_tokens(header[0]) > budget // 2:
            header = None
    rest = budget - count_tokens(header[0]) - 1 if header else budget
    for start, end in cut(text, rest, first=room, breaks=breaks):
        yield _window(text[start:end], purpose, b, start, header[0] if header and start >= header.end() else "")


def cut(
    text: str, budget: int, count: Count = count_tokens, first: int | None = None, breaks: tuple[re.Pattern, ...] = (_LINES, _SENTENCES, _SPACES)
) -> list[tuple[int, int]]:
    """Where to divide a text so that no piece has more than ``budget`` tokens, and the first one no more than ``first``.
    Each ends at the last of the ``breaks`` that it has, of the first kind it has any of. Only white space is left out."""
    out = []
    start, end = len(text) - len(text.lstrip()), len(text.rstrip())
    while start < end:
        stop, after = _piece(text, start, end, budget if out or first is None else first, count, breaks)
        out.append((start, stop))
        start = after + len(text[after:end]) - len(text[after:end].lstrip())
    return out


def _piece(text: str, start: int, end: int, budget: int, count: Count, breaks: tuple[re.Pattern, ...]) -> tuple[int, int]:
    """Where the longest piece from ``start`` on ends, and where the text goes on after it."""
    stop = min(end, start + budget * 12)
    while True:
        while stop - start > 1 and (tokens := count(text[start:stop])) > budget:
            stop = start + max(1, min(stop - start - 1, (stop - start) * budget // tokens))
        if stop == end:
            return end, end
        for gaps in breaks:
            if last := [m for m in gaps.finditer(text, start, stop + 1) if start < m.start() <= stop][-1:]:
                found = last[0].span()
                break
        else:
            found = (_between_characters(text, start, stop),) * 2
        if found[0] - start <= 1 or count(text[start : found[0]]) <= budget:
            return found
        stop = found[0]  # a shorter text can have more tokens


def _between_characters(text: str, start: int, stop: int) -> int:
    """An accent stays with its letter, and what makes up an emoji together."""
    at = stop
    while at > start and (_belongs_to_the_one_before(text[at]) or text[at - 1] == "\u200d"):
        at -= 1
    return at if at > start else stop


def _belongs_to_the_one_before(c: str) -> bool:
    return unicodedata.category(c) in ("Mn", "Mc", "Me") or c == "\u200d" or "\U0001f3fb" <= c <= "\U0001f3ff"


# -- vectors


def unit_rows(m: np.ndarray) -> np.ndarray:
    """Each row with length 1. A row of zeros says nothing about its text, and stays."""
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def weighted_sums(embedder: Embeddings, passages: list[list[Window]]) -> np.ndarray:
    """One row per passage: the unit vectors of its windows times their weights. Zeros if there is nothing to go by."""
    texts = list(dict.fromkeys(w.text for found in passages for w in found))
    if not texts:
        return np.zeros((len(passages), 1))
    row = {text: i for i, text in enumerate(texts)}
    vectors = unit_rows(np.asarray(embedder.embed_documents(texts), dtype=np.float32))
    out = np.zeros((len(passages), vectors.shape[1]))
    for i, found in enumerate(passages):
        for w in found:
            out[i] += w.weight * vectors[row[w.text]]
    return out
