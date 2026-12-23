"""An experiment: the best way to divide a section that is too long, instead of one cut after the other.

Nothing uses it. On chapters it hadn't been chosen with it was better than `semantic.partition`, which the program uses, but
not by enough: half of the difference came from cutting more often, and it cut a table off its explanation. The figures, and
what would have to be shown, are in benchmarks/segmentation.py.

`semantic.partition` cuts where the subject changes most, halves what is still too long, and never takes a cut back.
`optimal_partition` compares all ways to divide the section by what they cost:

    each piece    ((tokens - target) / target)², where the target is three quarters of max_tokens, and
                  4 · (missing / min_tokens)² if it is shorter than min_tokens
    each cut      1, less what speaks for that place: up to 2 for a change of the subject, 0.5 for a sub-heading
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

import numpy as np

from ..config import ChunkingConfig
from ..ir import Block, count_tokens
from .semantic import FLAT

ONE = 1_000_000  # costs are whole millionths: equal ones are exactly equal then, in whatever order they are added up


def optimal_partition(
    sizes: Sequence[int], gains: Sequence[float], min_tokens: int, max_tokens: int, kept: Collection[int] = (), must: Collection[int] = ()
) -> list[tuple[int, int]]:
    """The units of a section in the pieces [lo, hi) that cost least together: in order, and without gaps.

    ``sizes``: tokens of each unit. ``gains``: what speaks for a cut before each unit but the first. ``kept``: units that
    stay with the one before them. ``must``: units that begin a piece in any case, such as the first one of a chapter.
    A piece is longer than ``max_tokens`` only if there is no place in it where it may be cut. Of divisions that cost the same
    the one with fewer cuts is taken, then the one whose last piece begins earlier.
    """
    places = [i for i in range(len(sizes)) if i == 0 or i in must or i not in kept] + [len(sizes)]  # of cuts, and both ends
    before = np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)])[places]  # tokens in front of each place
    cut = np.array([0, *(round(ONE * (1 - gains[i - 1])) for i in places[1:-1]), 0], dtype=np.int64)
    piece = piece_costs(np.arange(min(max_tokens, int(before[-1])) + 1), min_tokens, max_tokens)
    best, cuts, previous = (np.zeros(len(places), dtype=np.int64) for _ in range(3))
    first = 0  # the piece that ends at a place can begin here at the earliest
    for k in range(1, len(places)):
        if places[k - 1] in must:
            first = k - 1
        while first < k - 1 and before[k] - before[first] > max_tokens:
            first += 1
        tokens = before[k] - before[first:k]
        costs = best[first:k] + cut[first:k] + (piece[tokens] if tokens[0] <= max_tokens else piece_costs(tokens, min_tokens, max_tokens))
        cheapest = first + np.flatnonzero(costs == costs.min())
        i = cheapest[np.argmin(cuts[cheapest])]  # the first of those with the fewest cuts
        best[k], cuts[k], previous[k] = costs[i - first], cuts[i] + (i > 0), i
    out = []
    k = len(places) - 1
    while k > 0:
        out.append((places[previous[k]], places[k]))
        k = previous[k]
    return out[::-1]


def piece_costs(tokens: np.ndarray, min_tokens: int, max_tokens: int) -> np.ndarray:
    target = max(min_tokens, 0.75 * max_tokens)
    off = np.minimum(np.abs(tokens - target) / target, 1000)  # a piece that much too long can't be cut anyway
    missing = np.maximum(min_tokens - tokens, 0) / max(1, min_tokens)
    return np.rint(ONE * (off**2 + 4 * missing**2)).astype(np.int64)


def shift_gains(dists: np.ndarray, percentile: float) -> np.ndarray:
    """What the subject says for a cut at each boundary: 0 up to the median of the section, 2 from the percentile on."""
    if not len(dists) or np.ptp(dists) < FLAT:
        return np.zeros(len(dists))
    above = dists - np.median(dists)
    strong = np.percentile(above, percentile)
    strong = strong if strong >= FLAT else above.max()
    return np.clip(2 * above / strong, 0, 2) if strong >= FLAT else np.zeros(len(dists))


def divide(units: list[list[Block]], dists: np.ndarray, cfg: ChunkingConfig, semantic: bool) -> list[tuple[int, int, str]]:
    """In place of `semantic.greedy`."""
    shifts = shift_gains(dists, cfg.breakpoint_percentile) if semantic else np.zeros(len(units) - 1)
    headings = np.array([u[0].kind == "heading" for u in units[1:]], dtype=bool)
    sizes = [sum(b.tokens for b in u) for u in units]
    ranges = optimal_partition(sizes, shifts + 0.5 * headings, cfg.min_tokens, cfg.max_tokens, kept=worked_examples(units))

    def reason(lo: int) -> str:
        return "topic_shift" if lo and shifts[lo - 1] >= 1 else "subheading" if lo and headings[lo - 1] else "size"

    return [(lo, hi, reason(lo)) for lo, hi in ranges]


# -- what belongs together

_EXAMPLE = re.compile(r"\W*(?:(?:worked|solved|numerical)\s+)?example(?:\s+\d[\w.–-]*|\s*(?:[:.–—]|\*\*|$))", re.I)
_SOLUTION = re.compile(r"\W*(?:solution|answer)\b\s*(?:[:.–—]|\*\*|$|to\b|\d)", re.I)
_END = re.compile(r"(?:[∎□■◼]|\bend of (?:the )?(?:worked )?example\b\W*)\s*$", re.I)


def worked_examples(units: list[list[Block]]) -> set[int]:
    """Units that stay with the one before them, as both are in the same worked example. Only where the text says how far
    it goes: with a heading, until the next one of that level (one for the solution belongs to it); otherwise until an end
    mark, or up to where the solution begins."""
    kept: set[int] = set()
    lo = 0
    while lo < len(units):
        hi = _end_of_example(units, lo) if _EXAMPLE.match(units[lo][0].md) and units[lo][0].kind in ("heading", "text") else lo + 1
        kept.update(range(lo + 1, hi))
        lo = hi
    return kept


def _end_of_example(units: list[list[Block]], lo: int) -> int:
    level = units[lo][0].level
    solution = lo + 1
    for i in range(lo, len(units)):
        first = units[i][0]
        if i > lo:
            if _SOLUTION.match(first.md):
                solution = i + 1
            elif _EXAMPLE.match(first.md) or first.kind == "heading" and first.level <= (level or first.level):
                return i if level else solution
        if any(_END.search(b.md) for b in units[i]):
            return i + 1
    return len(units) if level else solution


_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*(?=\s+[\"'“‘(\[]?[A-Z0-9À-Þ])")
_NO_END = re.compile(r"(?:\b(?:e\.g|i\.e|cf|vs|etc|approx|ca|al|Fig|Figs|Eq|Eqs|Sec|Ch|No|Nos|Vol|pp?|Dr|Mr|Mrs|Ms|Prof|St|Inc|Ltd|Co|Corp|Jr|Sr|U\.S)|\b[A-Z])\.$")
_FORMULA = re.compile(r"\$[^$]*\$|`[^`]*`")


def sentence_parts(text: str, max_tokens: int) -> list[tuple[int, int]]:
    """Where each part of a paragraph that is too long begins and ends in it. A part is as long as possible, and ends with
    a sentence: not after "Fig." or an initial, nor inside a formula. A sentence that is too long by itself stays whole."""
    inside = [m.span() for m in _FORMULA.finditer(text)]
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    ends = [at for at in ends if not _NO_END.search(text, max(at - 12, 0), at) and not any(a < at < b for a, b in inside)]
    out = []
    start = 0
    for end, following in zip([*ends, len(text)], [*ends[1:], len(text), None]):
        if following is None or count_tokens(text[start:following]) > max_tokens:
            out.append((start, end))
            start = end + len(text[end:]) - len(text[end:].lstrip())
    return out
