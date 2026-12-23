"""Parents for PDFs whose headings all arrive at one level: bookmarks, font sizes, and the splits below them."""

from dataclasses import replace

import pytest

from doc2topics.config import ChunkingConfig
from doc2topics.evidence import Location, identify
from doc2topics.ingest.docling_io import heading_size
from doc2topics.ingest.outline import OutlineEntry, apply_outline, pdf_outline
from doc2topics.ir import Block, Topic
from doc2topics.render.blocks import BLOCKS_FILE, read_blocks
from doc2topics.render.index import write_output
from doc2topics.segment import segment
from doc2topics.segment.semantic import merge_undersized, split_oversized
from doc2topics.segment.structural import infer_heading_levels, size_ranks, split_at_subheadings


def H(text, page=None, size=0.0, level=1, pinned=False):
    return Block(kind="heading", md=text, level=level, page=page, size=size, pinned=pinned)


def T(text="word", page=None, n=60):
    return Block(kind="text", md=" ".join([text] * n), page=page)


def headings(blocks):
    return [(b.level, b.md) for b in blocks if b.kind == "heading"]


OUTLINE = [
    OutlineEntry(1, "Technical Interview", 45),
    OutlineEntry(2, "Chapter 5: Probability", 45),
    OutlineEntry(2, "Chapter 6: Statistics", 63),
]


def book():
    """Mirrors docling's output for 'Ace the Data Science Interview': every heading at level 1."""
    return [
        H("Probability", 45, 20), H("CHAPTER 5", 45, 13.1), T(page=45),
        H("Basics", 45, 13.9), H("Conditional Probability", 45, 11.8), T(page=45),
        H("Probability Interview Solutions", 52, 14.0), H("Solution #5.1", 52, 11.6), T(page=52),
        H("CHAPTER 5: PROBABILITY", 60, 8.8), H("Solution #5.2:", 60, 11.7), T(page=60),
        H("Statistics", 63, 20), T(page=63), H("Topics to Review", 63, 14.0), T(page=63),
    ]


def test_pdf_outline_reads_bookmarks(fixtures_dir):
    entries = pdf_outline(fixtures_dir / "sample.pdf")
    assert [(e.level, e.title, e.page) for e in entries][:2] == [(1, "1 Bond Pricing", 1), (2, "1.1 Present Value Formula", 1)]


def test_pdf_outline_of_unreadable_file_is_empty(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    assert pdf_outline(bad) == []


def test_bookmarks_and_font_sizes_rebuild_the_hierarchy():
    blocks = apply_outline(book(), OUTLINE)
    infer_heading_levels(blocks)
    assert headings(blocks) == [
        (1, "Technical Interview"),  # no heading of its own in the text: inserted
        (2, "Chapter 5: Probability"),  # and the "CHAPTER 5" label is gone
        (3, "Basics"),
        (4, "Conditional Probability"),
        (3, "Probability Interview Solutions"),
        (4, "Solution #5.1"),
        (4, "Solution #5.2"),  # kept although it ends in ":"; the running head before it is gone
        (2, "Chapter 6: Statistics"),
        (3, "Topics to Review"),
    ]


def test_detailed_topics_keep_chapter_and_section():
    topics = segment(apply_outline(book(), OUTLINE), ChunkingConfig(max_tokens=90, min_tokens=20), None, "Book")
    paths = {t.title: t.path for t in topics}
    section = ["Technical Interview", "Chapter 5: Probability", "Probability Interview Solutions"]
    assert paths["Solution #5.1"] == paths["Solution #5.2"] == section
    assert paths["Topics to Review"] == ["Technical Interview", "Chapter 6: Statistics"]


def test_page_range_inside_a_chapter_still_names_it():
    blocks = apply_outline([T(page=52), H("Solution #5.2", 53), T(page=53)], OUTLINE)
    assert headings(blocks)[:2] == [(1, "Technical Interview"), (2, "Chapter 5: Probability")]


def test_a_heading_from_a_bookmark_is_no_quotation(tmp_path):
    """Whoever cites a block can tell what stands on the page and what was put in: here for a chapter that begins before
    the first page read, and for one whose heading the layout model missed. A running head isn't there at all."""
    found = [T(page=52), H("CHAPTER 5: PROBABILITY", 54), T(page=54), H("Statistics", 63), T(page=63), T(page=70)]
    for b in found:
        b.source = replace(b.source, locations=(Location(b.page),))
    outline = [*OUTLINE, OutlineEntry(2, "Chapter 7: Models", 70)]
    topics = segment(apply_outline(found, outline), ChunkingConfig(split_level=2, min_tokens=20), None, "Book")
    identify([b for t in topics for b in t.blocks], "0" * 64)
    write_output(topics, tmp_path, {"title": "Book"})
    records = [r for r in read_blocks(tmp_path / BLOCKS_FILE) if r["kind"] == "heading"]
    assert [(r["text"], r["original"], r["origin"], r["bookmark_page"], r["locations"]) for r in records] == [
        ("Technical Interview", "Technical Interview", "bookmark", 45, None),
        ("Chapter 5: Probability", "Chapter 5: Probability", "bookmark", 45, None),
        ("Chapter 6: Statistics", "Statistics", "source", 63, [{"page": 63}]),
        ("Chapter 7: Models", "Chapter 7: Models", "bookmark", 70, None),
    ]
    assert [(t.title, t.pages) for t in topics] == [("Chapter 5: Probability", (52, 54)), ("Chapter 6: Statistics", (63, 63)), ("Chapter 7: Models", (70, 70))]


def test_chapter_that_ended_before_the_page_range_is_not_named():
    blocks = apply_outline([H("Statistics", 63), T(page=63)], OUTLINE)
    assert headings(blocks) == [(1, "Technical Interview"), (2, "Chapter 6: Statistics")]


def test_without_bookmarks_blocks_are_untouched():
    blocks = book()
    assert apply_outline(blocks, []) is blocks


def test_size_ranks_group_noisy_estimates():
    assert size_ranks([14.0, 11.7, 11.4, 13.7, 9.6, 9.8, 0.0]) == [1, 2, 2, 1, 3, 3, 3]
    assert size_ranks([10.7, 10.8, 10.7]) is None
    assert size_ranks([0.0, 0.0]) is None


def test_numbering_wins_over_font_size():
    blocks = [H("1 Assets", size=9), H("1.1 Bonds", size=14), H("1.2 Loans", size=14), H("Terms", size=9)]
    infer_heading_levels(blocks)
    assert [b.level for b in blocks] == [1, 2, 2, 3]


@pytest.mark.parametrize("text, width, height, size", [
    ("Probability Interview Questions", 209, 11.4, 14),
    ("Solution #5.2", 76, 10.0, 11.7),
    ("Tell Me About Yourself: The #1 Behavioral Interview Question", 342, 28.3, 13),  # two lines
])
def test_heading_size_from_box(text, width, height, size):
    assert heading_size(text, width, height) == pytest.approx(size, rel=0.06)


def test_heading_size_unknown_when_box_and_text_disagree():
    assert heading_size("Reddit users Reddit Posts", 330, 7.9) == 0
    assert heading_size("A whole sentence " * 10, 400, 33) == 0


def test_oversized_section_splits_at_its_subheadings():
    topic = Topic("Solutions", ["Ch 7"], [
        H("Solutions", level=3), H("Solution 1", level=4), T(), H("Step 1", level=5), T(), H("Solution 2", level=4), T(),
    ])
    parts = split_at_subheadings(topic, max_tokens=100)
    assert [(p.title, p.path) for p in parts] == [
        ("Solutions", ["Ch 7"]),
        ("Solution 1", ["Ch 7", "Solutions"]),
        ("Step 1", ["Ch 7", "Solutions", "Solution 1"]),
        ("Solution 2", ["Ch 7", "Solutions"]),
    ]
    assert split_at_subheadings(topic, max_tokens=10_000) == [topic]


def test_semantic_piece_keeps_every_heading_between():
    blocks = [H("Solutions", level=1), H("Solution 7", level=2), T(n=200), H("Step 2", level=3), T(n=200)]
    pieces = split_oversized(Topic("Solutions", ["Ch 7"], blocks), None, ChunkingConfig(max_tokens=300, min_tokens=50))
    assert (pieces[1].title, pieces[1].path) == ("Step 2", ["Ch 7", "Solutions", "Solution 7"])


def test_end_of_a_chapter_is_not_merged_into_the_next(fake_embedder):
    topics = [
        Topic("Wrap-up", ["Ch 4"], [H("Wrap-up", level=2), T("alpha", n=10)]),
        Topic("Ch 5", [], [H("Ch 5", level=1, pinned=True), T("alpha", n=200)]),
    ]
    merged = merge_undersized(topics, fake_embedder, ChunkingConfig(min_tokens=100, max_tokens=1000))
    assert [t.title for t in merged] == ["Wrap-up", "Ch 5"]


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("first, second", [("Probability", "Statistics"), ("Introduction", "Introduction")])
def test_short_chapters_stay_apart(fake_embedder, first, second, embedded):
    blocks = [H(first, 1, pinned=True), T("alpha", 1, n=5), H(second, 2, pinned=True), T("alpha", 2, n=6)]
    topics = segment(blocks, ChunkingConfig(), fake_embedder if embedded else None, "Book")
    assert [(t.title, t.path, t.chapter, [b.md for b in t.blocks]) for t in topics] == [
        (first, [], 1, [first, "alpha alpha alpha alpha alpha"]),
        (second, [], 2, [second, "alpha alpha alpha alpha alpha alpha"]),
    ]
    by_hand = [Topic(t.title, t.path, t.blocks) for t in topics]  # nobody counted the chapters
    assert merge_undersized(by_hand, fake_embedder if embedded else None, ChunkingConfig()) == by_hand


def test_text_is_not_filed_under_a_later_bookmark():
    """Also between sections of one chapter, which have the same breadcrumb."""
    blocks = [
        H("Bonds", 1, pinned=True), H("Pricing", 1, level=2, pinned=True), T(page=1, n=5), H("Yield", 1, level=2, pinned=True), T(page=1, n=5),
        H("Note", 1, level=3), T(page=1, n=5),
    ]  # fmt: skip
    topics = segment(blocks, ChunkingConfig(split_level=3), None, "Book")
    assert [(t.title, [b.md for b in t.blocks if b.kind == "heading"]) for t in topics] == [("Pricing", ["Bonds", "Pricing"]), ("Note", ["Yield", "Note"])]
