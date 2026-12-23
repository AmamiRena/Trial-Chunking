from doc2topics.ir import Block
from doc2topics.segment.structural import build_sections, choose_split_level, infer_heading_levels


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
