"""relate/neighbors.py: similar topics, found tile by tile, against the definition with its table of all pairs."""

import tracemalloc

import numpy as np
import pytest

from doc2topics.relate import neighbors
from doc2topics.relate.neighbors import by_definition, nearest_pairs
from doc2topics.segment.windows import unit_rows


def rows(kind, rng):
    if kind == "any":
        return rng.normal(size=(40, 6))
    if kind == "twins":  # each three times, so many scores are the same
        return np.repeat(rng.normal(size=(12, 5)), 3, axis=0)[rng.permutation(36)]
    if kind == "some say nothing":
        return np.where(rng.random((30, 1)) < 0.3, 0, rng.normal(size=(30, 4)))
    if kind == "all alike":  # every score is 0.5
        return np.hstack([np.eye(20), np.ones((20, 1))])
    if kind == "all opposed":  # and here every one is negative
        return np.eye(15) - 1 / 15
    if kind == "nobody says anything":
        return np.zeros((9, 3))
    return rng.normal(size=({"one": 1, "two": 2}[kind], 3))


KINDS = ["any", "twins", "some say nothing", "all alike", "all opposed", "nobody says anything", "one", "two"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(6))
def test_same_as_the_definition(kind, seed, monkeypatch):
    if seed in (2, 3):
        monkeypatch.setattr(neighbors, "KEPT", 200)  # as in a long document, where scores are only counted
    rng = np.random.default_rng(seed)
    vectors = unit_rows(rows(kind, rng))
    n = len(vectors)
    known = vectors.any(axis=1)
    groups = np.arange(n) if seed % 2 else rng.integers(0, n, n)  # every topic by itself, or split sections
    linked = {(int(a), int(b)) for a, b in rng.integers(0, n, (n, 2))} | {(i, i - 1) for i in range(1, n)}
    if seed == 5:
        linked = {(i, j) for i in range(n) for j in range(i)}  # all of them are linked already
    for most, percentile, floor in [(1, 0, 0), (3, 90, 0), (3, 62.5, 0.3), (2, 100, 0), (50, 50, 0.07)]:
        expected = by_definition(vectors, known, groups, linked, most, percentile, floor)
        for tile in (1, 7, 256):
            assert nearest_pairs(vectors, known, groups, linked, most, percentile, floor, tile) == expected
        assert expected == sorted(expected) and all(i > j and (i, j) not in linked for i, j in expected)


def test_what_the_definition_says():
    """Four topics on a line, so that every score is known: 0 and 1 are close, 2 and 3 too."""
    angles = np.radians([0, 10, 50, 65])
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    alone, all_known = np.arange(4), np.ones(4, dtype=bool)
    for ways in (by_definition, nearest_pairs):
        assert ways(vectors, all_known, alone, set(), 1, 0, 0) == [(1, 0), (3, 2)]
        assert ways(vectors, all_known, alone, {(1, 0)}, 1, 0, 0) == [(3, 2)]  # then 2 is next for 1, but 3 is nearer to 2
        assert ways(vectors, all_known, alone, set(), 1, 0, 0.98) == [(1, 0)]  # cos 10° and cos 15° are 0.985 and 0.966
        assert ways(vectors, all_known, alone, set(), 3, 80, 0) == [(1, 0), (3, 2)]  # a fifth of six pairs, rounded up
        assert ways(vectors, all_known, np.array([0, 0, 2, 3]), set(), 1, 0, 0) == [(3, 2)]  # parts of one section


@pytest.mark.parametrize("n, most", [
    (4000, 3),  # a table of eight million pairs has at least 128 MB, and a list of them several times that
    (20, 1_000_000),  # "all of them", which are only 19
])  # fmt: skip
def test_the_number_of_pairs_never_takes_memory(n, most):
    rng = np.random.default_rng(1)
    vectors = unit_rows(rng.normal(size=(n, 8)))
    tracemalloc.start()
    try:
        found = nearest_pairs(vectors, np.ones(n, dtype=bool), np.arange(n), {(i, i - 1) for i in range(1, n)}, most, 90, 0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found and peak < 80e6
