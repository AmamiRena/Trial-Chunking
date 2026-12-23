"""segment/optimal.py, which is on trial: its divisions against all that are possible, and what has to stay together."""

import itertools
import random

import numpy as np
import pytest
from test_semantic import T, para

from doc2topics.config import ChunkingConfig
from doc2topics.ir import Block, Topic
from doc2topics.segment.optimal import divide, optimal_partition, sentence_parts, shift_gains, worked_examples
from doc2topics.segment.semantic import make_units, split_oversized


def cost(ranges, sizes, gains, low, high):
    target = max(low, 0.75 * high)
    tokens = [sum(sizes[a:b]) for a, b in ranges]
    pieces = sum(((n - target) / target) ** 2 + 4 * (max(0, low - n) / max(1, low)) ** 2 for n in tokens)
    return pieces + sum(1 - gains[a - 1] for a, _ in ranges if a)


def every_division(sizes, high, kept, must):
    n = len(sizes)
    for k in range(n):
        for cuts in itertools.combinations(range(1, n), k):
            ranges = list(zip((0, *cuts), (*cuts, n)))
            fits = all(sum(sizes[a:b]) <= high or all(i in kept for i in range(a + 1, b)) for a, b in ranges)
            if fits and must <= {*cuts} and not (kept - must) & {*cuts}:
                yield ranges


@pytest.mark.parametrize("seed", range(200))
def test_no_division_is_cheaper(seed):
    r = random.Random(seed)
    sizes = [r.choice([5, 20, 60, 100, 100, 250, 400]) for _ in range(r.randint(1, 10))]
    inner = range(1, len(sizes))
    gains = [r.choice([0, 0.5, 1, 2, 2 * r.random()]) for _ in inner]
    kept, must = {i for i in inner if r.random() < 0.2}, {i for i in inner if r.random() < 0.1}
    low, high = r.choice([(0, 100), (50, 300), (100, 300), (200, 250)])
    found = optimal_partition(sizes, gains, low, high, kept, must)
    possible = list(every_division(sizes, high, kept, must))
    assert found in possible  # everything once and in order, and too long only where no cut is allowed
    assert cost(found, sizes, gains, low, high) == pytest.approx(min(cost(p, sizes, gains, low, high) for p in possible), abs=1e-4)


def test_equal_costs():
    assert optimal_partition([100] * 3, [0, 0], 50, 200) == [(0, 1), (1, 3)]  # the last piece begins as early as it can
    assert optimal_partition([75, 75], [10 / 9], 0, 150) == [(0, 2)]  # fewer cuts
    assert optimal_partition([], [], 1, 2) == []


def test_what_a_change_of_subject_is_worth():
    assert not shift_gains(np.full(6, 0.4), 90).any() and not len(shift_gains(np.zeros(0), 90))
    assert shift_gains(np.array([0.1, 0.1, 0.2, 0.3, 0.9]), 75).round(3).tolist() == [0, 0, 0, 2, 2]


def test_paragraphs_are_divided_after_sentences():
    text = "It rose by 5.2 percent. See Fig. 3 for more. Dr. J. Smith agrees, as $a. B$ shows. \"Yes.\" Then it ended."
    parts = sentence_parts(text, 9)
    assert [text[a:b] for a, b in parts] == ["It rose by 5.2 percent.", "See Fig. 3 for more.", "Dr. J. Smith agrees, as $a. B$ shows.", '"Yes." Then it ended.']
    assert sentence_parts(text, 1000) == [(0, len(text))]


def H(text, level=3):
    return Block(kind="heading", md=text, level=level)


@pytest.mark.parametrize("blocks, kept", [
    ([para("a"), T("**Example 1.** A pool"), T("**Solution.** Divide"), T("In words. ∎"), para("b")], {2, 3}),
    ([T("Example: a pool"), T("Its size"), T("Solution: divide"), para("b")], {1, 2}),  # no end mark: up to the solution
    ([H("Example 2.1"), T("A pool"), H("Solution"), T("Divide"), H("Risk"), T("More")], {1}),
    ([T("Example: a pool"), T("Its size"), para("b")], set()),  # nothing says how far it goes
    ([T("Examples of pools: many"), T("Solution strength matters")], set()),
])
def test_worked_examples_stay_whole(blocks, kept):
    assert worked_examples(make_units(blocks)) == kept


def test_in_place_of_the_usual_way(fake_embedder):
    blocks = [para("alpha"), para("alpha"), T("**Example 1.** " + "beta " * 60), T("**Solution.** " + "gamma " * 60 + "∎"), para("delta"), para("delta")]
    topic, cfg = Topic("Mixed", [], blocks), ChunkingConfig(max_tokens=200, min_tokens=50)
    pieces = split_oversized(topic, fake_embedder, cfg, divide)
    assert [b for p in pieces for b in p.blocks] == blocks and all(p.tokens <= 200 for p in pieces)
    assert any(blocks[2] in p.blocks and blocks[3] in p.blocks for p in pieces)
