"""Which topics are each other's nearest, without a table of all pairs.

Ten thousand topics make fifty million pairs. Their scores are worked out in tiles, and only two things are kept of them:
the best few of every topic, and how often each score occurs. That is enough to find the exact percentile, since scores
are compared in whole millionths. Finer differences are only noise of the arithmetic, which would otherwise decide between
equal scores, and in another way for each size of the tiles.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from math import ceil

import numpy as np

Pair = tuple[int, int]
ONE = 1_000_000
NONE = -2 * ONE  # the score of pairs that don't count
TILE = 256
KEPT = 1_000_000  # scores, before they are only counted


def nearest_pairs(
    vectors: np.ndarray, known: np.ndarray, groups: np.ndarray, linked: Collection[Pair], most: int, percentile: float, floor: float, tile: int = TILE
) -> list[Pair]:
    """The pairs (later, earlier) of topics that are both among the ``most`` nearest of the other, in order.

    ``vectors``: rows of length 1. Pairs don't count if one of the two isn't ``known``, if both are in the same of the
    ``groups``, or if they are ``linked`` already. A score has to be positive, and neither below ``floor`` nor below the
    ``percentile`` of all pairs that count. Of equal scores the one with the earlier topic is better.
    """
    n = len(vectors)
    best = np.zeros((n, min(most, n)), dtype=np.int64)  # for every topic a number for each of its nearest, see _keep_best
    counts = _Counts()
    for row, column, scores in _tiles(vectors, known, groups, linked, tile):
        counts.add(scores[np.triu(scores > NONE, 1)] if row == column else scores[scores > NONE])
        _keep_best(best, row, scores, column)
        if row != column:
            _keep_best(best, column, scores.T, row)
    lowest = max(counts.at(percentile), round(floor * ONE), 1)
    near = [{n - 1 - number % n for number in numbers if number >= lowest * n} for numbers in best.tolist()]
    return [(i, j) for i in range(n) for j in sorted(near[i]) if j < i and i in near[j]]


def by_definition(
    vectors: np.ndarray, known: np.ndarray, groups: np.ndarray, linked: Collection[Pair], most: int, percentile: float, floor: float
) -> list[Pair]:
    """The same with the whole table, step by step. Only for tests and comparisons: it takes gigabytes for long documents."""
    n = len(vectors)
    scores = np.rint(vectors @ vectors.T * ONE)
    count = known[:, None] & known & (groups[:, None] != groups)
    for i, j in linked:
        count[i, j] = count[j, i] = False
    pairs = [(i, j) for i in range(n) for j in range(i) if count[i, j]]
    if not pairs:
        return []
    lowest = max(float(np.percentile([scores[p] for p in pairs], percentile)), round(floor * ONE))
    near = [set(np.argsort(-row, kind="stable")[:most].tolist()) for row in np.where(count, scores, -np.inf)]
    return [(i, j) for i, j in pairs if scores[i, j] > 0 and scores[i, j] >= lowest and j in near[i] and i in near[j]]


def _tiles(vectors: np.ndarray, known: np.ndarray, groups: np.ndarray, linked: Collection[Pair], tile: int) -> Iterator[tuple[int, int, np.ndarray]]:
    """The first row and column of each tile, and its scores. Together they hold every pair once, but those on the diagonal
    hold theirs in both directions."""
    n = len(vectors)
    apart = np.array(sorted({(min(p), max(p)) for p in linked}), dtype=np.int64).reshape(-1, 2)
    for row in range(0, n, tile):
        rows = slice(row, row + tile)
        here = apart[slice(*np.searchsorted(apart[:, 0], [row, row + tile]))]
        for column in range(row, n, tile):
            columns = slice(column, column + tile)
            scores = np.rint(vectors[rows] @ vectors[columns].T * ONE).astype(np.int32)
            ignored = ~known[rows, None] | ~known[columns] | (groups[rows, None] == groups[columns])
            i, j = here[(here[:, 1] >= column) & (here[:, 1] < column + tile)].T
            ignored[i - row, j - column] = True
            if row == column:
                ignored |= ignored.T
                scores = np.where(np.tri(len(scores), dtype=bool), scores.T, scores)
            scores[ignored] = NONE
            yield row, column, scores


def _keep_best(best: np.ndarray, first: int, scores: np.ndarray, other: int) -> None:
    """``scores``: of the topics from ``first`` on with those from ``other`` on. A single number stands for a score and its
    topic, greater if the score is better, or the same and the topic earlier. 0 = nothing, or no positive score."""
    n = len(best)
    numbers = np.where(scores > 0, scores.astype(np.int64) * n + (n - 1 - other - np.arange(scores.shape[1])), 0)
    rows, width = slice(first, first + len(scores)), scores.shape[1]
    best[rows] = np.partition(np.concatenate([best[rows], numbers], axis=1), width, axis=1)[:, width:]


class _Counts:
    """How often each score occurs. The first million of them are just kept: most documents have fewer."""

    def __init__(self) -> None:
        self._kept: list[np.ndarray] = []
        self._table: np.ndarray | None = None

    def add(self, scores: np.ndarray) -> None:
        self._kept.append(scores)
        if sum(map(len, self._kept)) >= KEPT:
            self._count()

    def _count(self) -> None:
        found = np.bincount(np.concatenate([*self._kept, []]).astype(np.int64) + ONE, minlength=2 * ONE + 1)
        self._table = found if self._table is None else self._table + found
        self._kept.clear()

    def at(self, percentile: float) -> int:
        """The lowest score that reaches the percentile. That lies between two neighbouring scores, or is one."""
        if self._table is None:
            scores = np.sort(np.concatenate([*self._kept, []]))
            return int(scores[_position(len(scores), percentile)]) if len(scores) else ONE + 1
        self._count()
        upto = np.cumsum(self._table)
        return int(np.searchsorted(upto, _position(int(upto[-1]), percentile), side="right")) - ONE


def _position(count: int, percentile: float) -> int:
    return ceil((count - 1) * (percentile / 100))
