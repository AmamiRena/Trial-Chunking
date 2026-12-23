from doc2topics.config import ChunkingConfig
from doc2topics.ir import Block, Topic
from doc2topics.segment.semantic import make_units, merge_undersized, split_oversized


def T(text):
    return Block(kind="text", md=text)


def para(word, n=60):
    return T(" ".join([word] * n))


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
    assert split_oversized(topic, None, ChunkingConfig(max_tokens=100, min_tokens=10)) == [topic]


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
