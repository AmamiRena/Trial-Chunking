import pytest

from doc2topics.ir import Block
from doc2topics.segment.structural import build_sections, chapter_regions, choose_split_level, infer_heading_levels


def H(text, level=1):
    return Block(kind="heading", md=text, level=level)


def T(text):
    return Block(kind="text", md=text)


def test_infer_levels_from_numbering_when_flat():
    blocks = [H("Chapter 3 Bonds"), H("3.1 Pricing"), H("3.1.2 Yield"), H("Summary")]
    infer_heading_levels(blocks)
    assert [b.level for b in blocks] == [1, 2, 3, 4]  # unnumbered heading nests under the last numbered one


def test_real_levels_are_kept():
    blocks = [H("1 Intro", 1), H("1.1 Detail", 3)]
    infer_heading_levels(blocks)
    assert [b.level for b in blocks] == [1, 3]


def test_build_sections_breadcrumbs_and_preamble():
    blocks = [T("preface"), H("Bonds", 1), T("a"), H("Pricing", 2), T("b"), H("Yield", 3), T("c"), H("MBS", 1)]
    topics = build_sections(blocks, split_level=2, doc_title="Book")
    assert [t.title for t in topics] == ["Book", "Bonds", "Pricing", "MBS"]
    assert topics[2].path == ["Bonds"]
    assert topics[3].path == []
    # level-3 heading stays inside its level-2 section
    assert [b.md for b in topics[2].blocks] == ["Pricing", "b", "Yield", "c"]


def test_choose_split_level_goes_deeper_when_sections_are_big():
    long = T("word " * 400)
    blocks = [H("A", 1), H("A1", 2), long, H("A2", 2), long, H("B", 1), H("B1", 2), long]
    assert choose_split_level(blocks, max_tokens=500) == 2
    assert choose_split_level(blocks, max_tokens=5000) == 1


def test_flat_pdf_headings_get_a_real_hierarchy():
    """Mirrors docling's output for the INV101 summary sheet: everything reported as level 1."""
    blocks = [H(t) for t in [
        "1. Asset Classes", "1.4 Corporate Bonds", "Corporate Trustee", "Key trustee duties include:",
        "Bond Fundamentals", "1. Issuer Type", "2. Debt Maturity", "1.6 Overview of Mortgages 1.6 Overvi", "1.7 Pass-through MBS 1.7 Passthrough MBS",
        ", including:",
    ]]
    infer_heading_levels(blocks)
    got = [(b.kind, b.level, b.md) for b in blocks]
    assert got == [
        ("heading", 1, "1. Asset Classes"),
        ("heading", 2, "1.4 Corporate Bonds"),
        ("heading", 3, "Corporate Trustee"),
        ("text", 0, "**Key trustee duties include:**"),
        ("heading", 3, "Bond Fundamentals"),
        ("heading", 4, "1. Issuer Type"),
        ("heading", 4, "2. Debt Maturity"),
        ("heading", 2, "1.6 Overview of Mortgages"),
        ("heading", 2, "1.7 Pass-through MBS"),
        ("text", 0, "**, including:**"),
    ]


@pytest.mark.parametrize("names", [("Chapter 1", "Pricing", "Chapter 2", "Loans"), ("PART I", "Pricing", "PART II", "Loans"), ("Part One: Bonds", "1 Pricing", "Part Two: Loans", "2 Rates")])
def test_sections_go_below_chapters_when_all_headings_look_alike(names):
    blocks = [H(n) for n in names]
    infer_heading_levels(blocks)
    assert [b.level for b in blocks] == [1, 2, 1, 2]


@pytest.mark.parametrize(
    "headings, regions",
    [
        # a summary is still in its chapter, an appendix isn't, and what follows it is no chapter either
        ([("Preface", 1), ("Part I", 1), ("Chapter 1 Bonds", 2), ("Pricing", 3), ("Chapter 1 Summary", 3), ("Chapter 2", 2), ("Appendix", 1), ("Sources", 1)], [0, 1, 2, 2, 2, 3, 4, 4]),
        ([("Fixed income", 1), ("Chapter One", 2), ("Chapter Two", 2)], [0, 1, 2]),
        ([("1 Bonds", 1), ("1.1 Pricing", 2), ("2 Loans", 1), ("2.1 Rates", 2), ("3 Conclusion", 1)], [1, 1, 2, 2, 3]),
        ([("Introduction", 1), ("Introduction", 1)], [0, 0]),
        ([("Pricing", 1), ("1. Collect prices", 2), ("2. Discount them", 2), ("Yield", 1)], [0, 0, 0, 0]),  # steps
        ([("Chapter 3", 1), ("Exercise", 2), ("Part 1", 3), ("Part 2", 3), ("1 Data", 3), ("1.1 Prices", 4)], [1] * 6),
        ([("Part of the story", 1), ("Part C", 1), ("Chapter overview", 1)], [0, 0, 0]),
    ],
)
def test_chapters_are_counted_where_they_are_certain(headings, regions):
    assert chapter_regions([H(*h) for h in headings]) == regions


def test_bookmarks_are_chapters_whatever_they_are_called():
    names = [("Cover", 1, False), ("Bonds", 1, True), ("Pricing", 2, True), ("Bonds", 1, True)]
    blocks = [b for text, level, pinned in names for b in (Block(kind="heading", md=text, level=level, pinned=pinned), T("text"))]
    assert chapter_regions([T("preface"), *blocks]) == [0, 0, 0, 1, 1, 1, 1, 2, 2]
