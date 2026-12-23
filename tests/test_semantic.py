import numpy as np
import pytest

from doc2topics.config import ChunkingConfig
from doc2topics.ir import SPLIT_REASONS, Block, Topic
from doc2topics.segment import segment
from doc2topics.segment.semantic import make_units, merge_undersized, partition, split_oversized


def T(text):
    return Block(kind="text", md=text)


def para(word, n=60):
    return T(" ".join([word] * n))


def text_of(topic):
    return "\n".join(b.plain for b in topic.blocks)


def test_atomic_blocks_glue_to_their_paragraph():
    blocks = [
        Block(kind="heading", md="Pricing", level=2),
        T("The price is:"),
        Block(kind="formula", md="$$P = \\sum C/(1+y)^t$$"),
        T("where y is the yield."),
        T("Next idea."),
        Block(kind="table", md="| a | b |\n|---|---|\n| 1 | 2 |"),
    ]
    units = make_units(blocks)
    assert [[b.kind for b in u] for u in units] == [["heading", "text", "formula", "text"], ["text", "table"]]


def test_split_happens_at_topic_shift(fake_embedder):
    blocks = [para("alpha") for _ in range(4)] + [para("beta") for _ in range(4)]
    topic = Topic(title="Mixed", path=[], blocks=blocks)
    cfg = ChunkingConfig(max_tokens=topic.tokens - 1, min_tokens=50)
    pieces = split_oversized(topic, fake_embedder, cfg)
    assert len(pieces) == 2
    assert all("alpha" in b.md for b in pieces[0].blocks)
    assert all("beta" in b.md for b in pieces[1].blocks)
    assert pieces[0].title == "Mixed" and pieces[1].title == "Mixed (part 2)"


def test_split_respects_max_tokens_without_embedder():
    blocks = [para("x") for _ in range(10)]
    topic = Topic(title="Long", path=[], blocks=blocks)
    cfg = ChunkingConfig(max_tokens=200, min_tokens=50)
    pieces = split_oversized(topic, None, cfg)
    assert all(p.tokens <= 200 for p in pieces)
    assert sum(len(p.blocks) for p in pieces) == 10


def test_single_atomic_unit_is_never_split():
    big_table = Block(kind="table", md="| a |\n|---|\n" + "| 1 |\n" * 500)
    topic = Topic(title="T", path=[], blocks=[big_table])
    (whole,) = split_oversized(topic, None, ChunkingConfig(max_tokens=100, min_tokens=10))
    assert whole.blocks == [big_table] and whole.oversize_reason == "long_table"


def test_topics_say_why_they_begin_and_why_they_are_too_long(fake_embedder):
    def body(word, n=1):
        return [para(word, 60) for _ in range(n)]

    blocks = [*body("alpha"), H("Bonds"), *body("alpha"), H("Swaps"), *body("alpha"), H("Loans"), *body("alpha", 6), *body("beta", 6)]
    blocks += [H("Risk"), *body("alpha", 3), H("Default", 2), *body("beta", 3), H("Prices", 2)]
    blocks += [para("alpha", 60), Block("formula", "$$\nx = " + "y + " * 60 + "z\n$$"), Block("table", "| a |\n|---|\n" + "| 1 |\n" * 150)]
    topics = segment(blocks, ChunkingConfig(split_level="auto", max_tokens=400, min_tokens=20), fake_embedder, "Book")
    assert [(t.title, t.split_reason, t.oversize_reason) for t in topics] == [
        ("Book", "start", None),
        ("Bonds", "heading", None),
        ("Swaps", "heading", None),
        ("Loans", "heading", None),
        ("Loans (part 2)", "topic_shift", None),
        ("Risk", "heading", None),
        ("Default", "subheading", None),
        ("Prices", "subheading", "long_table"),
    ]
    assert {t.split_reason for t in topics} <= SPLIT_REASONS.keys()
    long = Topic("Long", [], body("alpha", 12))
    assert [t.split_reason for t in split_oversized(long, None, ChunkingConfig(max_tokens=400, min_tokens=20))] == ["heading", "size"]


def test_bare_heading_merges_into_following_topic(fake_embedder):
    topics = [
        Topic(title="Chapter 3", path=[], blocks=[Block(kind="heading", md="Chapter 3", level=1)]),
        Topic(title="3.1 Intro", path=["Chapter 3"], blocks=[Block(kind="heading", md="3.1 Intro", level=2), para("alpha", 300)]),
    ]
    merged = merge_undersized(topics, fake_embedder, ChunkingConfig(min_tokens=100, max_tokens=1000))
    assert len(merged) == 1
    assert merged[0].title == "3.1 Intro"
    assert merged[0].blocks[0].md == "Chapter 3"


def test_small_topic_merges_into_most_similar_neighbour(fake_embedder):
    topics = [
        Topic(title="A", path=["P"], blocks=[para("alpha", 300)]),
        Topic(title="B-ish", path=["P"], blocks=[para("beta", 10)]),
        Topic(title="B", path=["P"], blocks=[para("beta", 300)]),
    ]
    merged = merge_undersized(topics, fake_embedder, ChunkingConfig(min_tokens=100, max_tokens=1000))
    assert [t.title for t in merged] == ["A", "B"]
    assert len(merged[1].blocks) == 2


def test_piece_starting_with_subheading_keeps_section_in_breadcrumb():
    blocks = [Block(kind="heading", md="Bonds", level=1), para("alpha", 200),
              Block(kind="heading", md="Duration", level=2), para("beta", 200)]
    topic = Topic(title="Bonds", path=["Part I"], blocks=blocks)
    pieces = split_oversized(topic, None, ChunkingConfig(max_tokens=300, min_tokens=50))
    assert [(p.title, p.path) for p in pieces] == [("Bonds", ["Part I"]), ("Duration", ["Part I", "Bonds"])]


# -- where to cut


def cuts(*args):
    return [(lo, hi) for lo, hi, _ in partition(*args)]


def H(text, level=1):
    return Block(kind="heading", md=text, level=level)


@pytest.mark.parametrize("dists", [np.zeros(5), np.full(5, 0.3), 0.3 + np.array([3, -2, 5, 1, 4]) * 1e-9], ids=["zero", "constant", "noise"])
@pytest.mark.parametrize("semantic", [True, False])
def test_equal_distances_give_balanced_pieces(dists, semantic):
    assert cuts([300] * 6, dists, ChunkingConfig(min_tokens=200, max_tokens=1500), semantic) == [(0, 3), (3, 6)]


def test_an_embedder_without_an_opinion_is_like_none():
    class Constant:
        def embed_documents(self, texts):
            return [[1.0, 0.0]] * len(texts)

    topic = Topic("Long", [], [para("x") for _ in range(10)])
    cfg = ChunkingConfig(max_tokens=200, min_tokens=50)
    assert split_oversized(topic, Constant(), cfg) == split_oversized(topic, None, cfg)


@pytest.mark.parametrize(
    "sizes, dists, options, expected",
    [
        # the same distance three times in a row is one shift, cut nearest the middle
        ([100] * 10, [0.1, 0.1, 0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.1], {}, [(0, 5), (5, 10)]),
        # the slope next to a peak is not a second shift
        ([100] * 8, [0.1, 0.2, 0.7, 0.9, 0.1, 0.1, 0.1], {"breakpoint_percentile": 70}, [(0, 4), (4, 8)]),
        # of two equal shifts that can't both be used, the first
        ([100, 200, 100, 100, 200, 100], [0.1, 0.9, 0.1, 0.9, 0.1], {"min_tokens": 250}, [(0, 2), (2, 6)]),
        # a shift too close to the end is no place to cut; too long a piece still has to be
        ([500, 500, 500, 50], [0.1, 0.2, 0.9], {"max_tokens": 1500}, [(0, 2), (2, 4)]),
    ],
)
def test_shifts(sizes, dists, options, expected):
    cfg = ChunkingConfig(**{"min_tokens": 100, "max_tokens": 5000, **options})
    assert cuts(sizes, np.array(dists), cfg, True) == expected


def test_every_block_stays_once_and_in_order(fake_embedder, caplog):
    blocks = [
        para("alpha"), T("The price is:"), Block(kind="formula", md="$$P = \\sum C/(1+y)^t$$"), T("where y is the yield."), para("alpha"),
        Block(kind="table", md="| a | b |\n|---|---|\n| 1 | 2 |"), para("alpha"), para("beta"), Block(kind="code", md="```\nbeta = 1\n```"),
        para("beta"), para("beta"), T("All prices:"), Block(kind="table", md="| beta |\n|---|\n" + "| 1 |\n" * 200),
    ]  # fmt: skip
    pieces = split_oversized(Topic("Mixed", ["Bonds"], blocks, chapter=3), fake_embedder, ChunkingConfig(max_tokens=250, min_tokens=40))
    assert [id(b) for p in pieces for b in p.blocks] == [id(b) for b in blocks]
    assert not any("alpha" in text_of(p) and "beta" in text_of(p) for p in pieces)  # cut where the subject changes
    assert {p.chapter for p in pieces} == {3} and [u for p in pieces for u in make_units(p.blocks)] == make_units(blocks)
    too_long = [p for p in pieces if p.tokens > 250]
    assert len(too_long) == 1 and f"{too_long[0].title!r} stays at {too_long[0].tokens} tokens" in caplog.text


# -- what may be joined


@pytest.mark.parametrize("embedded", [False, True])
def test_a_bare_heading_joins_its_own_section_only(fake_embedder, embedded):
    blocks = [T("alpha, a foreword"), H("Chapter 3"), H("3.1 Intro", 2), para("alpha", 300), H("Chapter 4"), T("alpha, in short")]
    topics = segment(blocks, ChunkingConfig(split_level=2), fake_embedder if embedded else None, "Book")
    assert [(t.title, t.path, len(t.blocks)) for t in topics] == [("Book", [], 1), ("3.1 Intro", ["Chapter 3"], 3), ("Chapter 4", [], 2)]


def test_a_heading_without_anything_below_it_stays_alone():
    blocks = [H("Loans"), para("alpha", 5), H("Tables"), H("Sources"), para("alpha", 5), H("Prices", 2), para("alpha", 5)]
    topics = segment(blocks, ChunkingConfig(split_level=1), None, "Notes")
    assert [(t.title, len(t.blocks)) for t in topics] == [("Loans", 2), ("Tables", 1), ("Sources", 4)]


def test_without_real_levels_a_heading_introduces_what_follows():
    """Layout models report every heading at one level, so a section and its first subsection look like neighbours."""
    blocks = [H("Loans"), para("alpha", 300), H("Risks"), H("Default"), para("alpha", 300), H("Chapter 2"), H("Bonds"), para("alpha", 300), H("Tables")]
    topics = segment(blocks, ChunkingConfig(split_level=3), None, "Notes")
    assert [(t.title, t.path, [b.md for b in t.blocks if b.kind == "heading"]) for t in topics] == [
        ("Loans", [], ["Loans"]),
        ("Default", [], ["Risks", "Default"]),
        ("Bonds", ["Chapter 2"], ["Chapter 2", "Bonds"]),
        ("Tables", ["Chapter 2"], ["Tables"]),  # the text before it isn't about tables
    ]


def test_sections_of_a_text_without_chapters_still_merge(fake_embedder):
    blocks = [T("A foreword."), H("Duration"), para("alpha", 9), H("Convexity"), para("beta", 9), H("Loans"), para("gamma", 9)]
    for embedder in (None, fake_embedder):
        (topic,) = segment(blocks, ChunkingConfig(), embedder, "Notes")
        assert topic.blocks == blocks and topic.chapter == 0


# -- what is embedded


class Recording:
    """Notes every request; the vectors are those of another embedder."""

    def __init__(self, embedder):
        self.embedder, self.requests = embedder, []

    def embed_documents(self, texts):
        self.requests.append(list(texts))
        return self.embedder.embed_documents(texts)


def test_only_open_decisions_are_embedded(fake_embedder):
    def topics(*rows):
        return [Topic(f"{i}", path, [T(" ".join([f"n{i}", *[word] * n]))]) for i, (path, word, n) in enumerate(rows)]

    cfg = ChunkingConfig(min_tokens=20, max_tokens=300)
    asked = Recording(fake_embedder)
    nothing_to_decide = [
        topics((["A"], "alpha", 100), (["A"], "beta", 100)),  # none is small
        topics((["A"], "alpha", 5), (["A"], "beta", 290)),  # none fits
        topics((["A"], "alpha", 5), (["A"], "beta", 100)),  # the only one, with the same parent
        topics((["B"], "alpha", 100), (["A"], "alpha", 5), (["A"], "beta", 100)),  # the same parent counts first
    ]
    for case in nothing_to_decide:
        merge_undersized(case, asked, cfg)
    assert asked.requests == []

    some = topics((["A"], "gamma", 100), (["A"], "alpha", 100), (["A"], "beta", 5), (["A"], "beta", 100), (["A"], "gamma", 100))
    merged = merge_undersized(some, asked, cfg)
    assert [t.title for t in merged] == ["0", "1", "3", "4"] and asked.requests == [[text_of(t) for t in some[1:4]]]


def test_joined_topics_ask_for_nothing_twice(fake_embedder):
    words = ["alpha", "alpha", "beta", "beta", "beta", "gamma", "alpha", "gamma"]
    topics = [Topic(f"{i}", [], [T(" ".join([f"n{i}", *[w] * 8]))]) for i, w in enumerate(words)]
    asked = Recording(fake_embedder)
    merged = merge_undersized(topics, asked, ChunkingConfig(min_tokens=20, max_tokens=40))
    texts = [t for request in asked.requests for t in request]
    assert len(texts) == len(set(texts)) and set(texts) <= {text_of(t) for t in topics}
    assert [b for t in merged for b in t.blocks] == [b for t in topics for b in t.blocks]
