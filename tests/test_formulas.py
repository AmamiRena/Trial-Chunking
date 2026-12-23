import json

import pytest
from PIL import Image

from doc2topics.config import Config
from doc2topics.enrich import formulas
from doc2topics.enrich.formulas import (
    Region,
    braces_balanced,
    clean_latex,
    cluster_formulas,
    latex_is_suspicious,
    repair_formulas,
    text_is_formula_like,
)
from doc2topics.ir import Block
from doc2topics.quality import review

# Real CodeFormula output for the INV101 summary sheet (CPU run)
GARBLED = [
    r"D D R = \frac { \ D o t i l e d \ B o n d s } { \left ( \begin{smallmatrix} \ C u m . \S o f \\ \text {All Issuance} \end{smallmatrix} \right ) }",
    r"L T V = \frac { \L L o a n \ A m o u n t } { \Pr o p e r t y V a l u e }",
    r"P o i n t s = P a r V a l u e - N e t \, P r o c e e d s",
    r"B e g n i n i n g \, L o a n \, B a l a n c e",
    r"\text {Weighted Average Life} = \sum _ { t = 1 } ^ { T } \frac { t \times \Pr o n c { i } _ { t } } { 1 2 \times T o t a l \Pr o n c { i } _ { t } }",
]
CLEAN = [
    r"X = \text {Loan} \cdot \left ( \frac { i } { 1 - v ^ { n } } \right )",
    r"S M M = \frac { \text {Prepayments During the Month} } { \text {Beginning Loan Balance} }",
    r"C P R = 1 - ( 1 - S M M ) ^ { 12 }",
    r"\text{Avg. DDR} = \frac{\text{Cum. \$ of Defaulted Bonds}}{\text{Cum. \$ of All Issuance}}",
]


@pytest.mark.parametrize("latex", GARBLED)
def test_spelled_out_latex_is_suspicious(latex):
    assert latex_is_suspicious(latex)


@pytest.mark.parametrize("latex", CLEAN)
def test_clean_latex_passes(latex):
    assert not latex_is_suspicious(latex)


@pytest.mark.parametrize(
    "latex",
    [r"\frac { a } { b", r"\frac { a } } { b {", r"\left ( x", r"\begin{array} { c } x", ""],
)
def test_unbalanced_or_empty_latex_is_suspicious(latex):
    assert latex_is_suspicious(latex)


def test_escaped_braces_dont_count():
    assert braces_balanced(r"\{ x \} + \frac{a}{b}")


@pytest.mark.parametrize(
    "text",
    [
        "Issuer Default Rate = Number of Defaulting Issuers Total Issuers at Start of Year",
        "Dollar Default Rate =",
        "Default Loss Rate = Default Rate ×(1 Recovery Rate )",
    ],
)
def test_formula_like_text(text):
    assert text_is_formula_like(text)


@pytest.mark.parametrize(
    "text",
    [
        "Higher PSA (e.g., 200%) = faster prepayments.",  # a sentence
        "The yield on the bond is quoted on a semiannual basis and the price = 100 at par",  # long name
        "Par Value of Defaulted Bonds",  # no "="
        "= 5",  # nothing on the left
    ],
)
def test_prose_is_not_formula_like(text):
    assert not text_is_formula_like(text)


def page4_regions():
    """Layout of 'Avg. DDR = ...' and its neighbours on page 4 (points, top-left origin)."""
    return [
        Region(4, 32, 489, 278, 511, "other", "The average annual dollar default rate normalizes ..."),
        Region(4, 169, 513, 195, 524, "text", "Cum. $"),
        Region(4, 196, 513, 204, 524, "text", "of"),
        Region(4, 105, 523, 268, 556, "formula", "Defaulted Bonds $ Cum. $ of", GARBLED[0]),
        Region(4, 57, 527, 93, 538, "text", "Avg. DDR"),
        Region(4, 95, 527, 102, 538, "text", "="),
        Region(4, 32, 557, 275, 579, "other", "The cumulative dollar default rate measures ..."),
        Region(4, 319, 520, 580, 560, "text", "A leveraged loan is extended to a speculative-grade borrower."),
    ]


def test_cluster_absorbs_stacked_fragments_only():
    clusters = cluster_formulas(page4_regions())
    assert clusters == [([1, 2, 3, 4, 5], True)]  # list items and the other column stay out


def test_text_formula_with_stacked_numerator_and_denominator():
    regions = [
        Region(4, 48, 470, 131, 480, "text", "Dollar Default Rate ="),
        Region(4, 149, 463, 261, 474, "text", "Par Value of Defaulted Bonds"),
        Region(4, 133, 476, 277, 486, "text", "Total Par Value of Bonds Outstanding"),
    ]
    assert cluster_formulas(regions) == [([0, 1, 2], True)]


def test_clean_lone_formula_is_not_flagged():
    regions = [Region(8, 116, 635, 209, 647, "formula", "CPR = 1 - (1 SMM )", CLEAN[2])]
    assert cluster_formulas(regions) == [([0], False)]


def test_fragments_on_other_pages_are_ignored():
    regions = [Region(3, 100, 100, 200, 120, "formula", "", CLEAN[0]), Region(4, 100, 100, 150, 110, "text", "of")]
    assert cluster_formulas(regions) == [([0], False)]


@pytest.mark.parametrize(
    "reply, latex",
    [
        ("```latex\nx = 1\n```", "x = 1"),
        ("$$x = 1$$", "x = 1"),
        ("\\[ x = 1 \\]", "x = 1"),
        ("NONE", ""),
        (r"\text{Cost} = \$5", r"\text{Cost} = \$5"),
    ],
)
def test_clean_latex(reply, latex):
    assert clean_latex(reply) == latex


class FakeTranscriber:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def describe(self, image):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def suspect(md="Issuer Default Rate = Number of Defaulting Issuers Total Issuers", color=0):
    return Block(kind="text", md=md, page=4, suspect=True, image=Image.new("RGB", (40, 10), (color, 0, 0)))


def test_repair_replaces_suspects_and_caches(tmp_path, monkeypatch):
    fake = FakeTranscriber([r"$$\text{IDR} = \frac{a}{b}$$"])
    monkeypatch.setattr(formulas, "make_transcriber", lambda provider, model: fake)
    cache = tmp_path / "formulas.json"
    ok = Block(kind="formula", md="$$\nx\n$$", image=Image.new("RGB", (5, 5)))  # not suspect: untouched
    blocks = [suspect(), ok]

    assert repair_formulas(blocks, "anthropic", "m", cache) == 1
    assert blocks[0].kind == "formula" and blocks[0].md == "$$\n\\text{IDR} = \\frac{a}{b}\n$$"
    assert blocks[1].md == "$$\nx\n$$" and fake.calls == 1

    again = [suspect()]
    assert repair_formulas(again, "anthropic", "m", cache) == 1  # same crop -> served from cache
    assert fake.calls == 1 and len(json.loads(cache.read_text())) == 1


def test_repair_keeps_original_on_failure_or_bad_answer(tmp_path, monkeypatch):
    """Only a missing answer is asked for again: the others would come out the same, and cost the same."""
    fake = FakeTranscriber([RuntimeError("rate limited"), "P o i n t s = 1", "NONE", r"$$\frac{a}{b$$", " ", "x = 1"])
    monkeypatch.setattr(formulas, "make_transcriber", lambda provider, model: fake)
    statuses = [("pending", "no_answer"), ("rejected", "garbled_answer"), ("rejected", "no_formula"),
                ("rejected", "unbalanced_answer"), ("rejected", "empty_answer")]  # fmt: skip
    for run in (1, 2):
        blocks = [suspect(color=c) for c in range(1, 6)]
        before = [(b.kind, b.md, b.source) for b in blocks]
        assert repair_formulas(blocks, "openai", "m", tmp_path / "f.json") == run - 1
        assert fake.calls == 4 + run
        assert [review(b) for b in blocks] == statuses
        assert [(b.kind, b.md, b.source) for b in blocks][run - 1 :] == before[run - 1 :]
        statuses[0] = ("model_repaired", "")
    assert blocks[0].md == "$$\nx = 1\n$$" and blocks[0].source == before[0][2]
    assert blocks[1].answer.text == "P o i n t s = 1"  # what was refused is kept, too


def test_a_well_formed_answer_with_another_number_is_never_taken_for_the_source(tmp_path, monkeypatch):
    """The LaTeX alone doesn't show the mistake, so the formula is marked, and what was found stays next to it."""
    fake = FakeTranscriber([r"D = \frac{4.52}{1.05}"])
    monkeypatch.setattr(formulas, "make_transcriber", lambda provider, model: fake)
    block = suspect("D = 4.25 1.05")
    assert repair_formulas([block], "openai", "m", tmp_path / "f.json") == 1
    assert block.md == "$$\nD = \\frac{4.52}{1.05}\n$$" and block.source.text == "D = 4.25 1.05"
    assert review(block) == ("model_repaired", "")
    answer = block.answer
    assert (answer.question, answer.provider, answer.model, answer.text) == ("formula/1", "openai", "m", r"D = \frac{4.52}{1.05}")
    assert len(answer.image_sha256) == 64


def test_arrows_are_no_brackets():
    assert braces_balanced(r"a \leftarrow b \Rightarrow \left( c \right)") and not braces_balanced(r"\left( a \rightarrow b")


def test_repair_off_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(formulas, "make_transcriber", lambda *a: pytest.fail("no VLM call expected"))
    cfg = Config.load(None)
    assert cfg.pdf.formula_repair == "none"
    assert repair_formulas([suspect()], cfg.pdf.formula_repair, cfg.pdf.formula_repair_model_name, tmp_path / "f.json") == 0


def test_repair_model_defaults_per_provider():
    assert Config.load(None, pdf={"formula_repair": "anthropic"}).pdf.formula_repair_model_name == "claude-haiku-5-5"
    assert Config.load(None, pdf={"formula_repair": "openai", "formula_repair_model": "gpt-x"}).pdf.formula_repair_model_name == "gpt-x"


def test_repair_gives_up_after_repeated_failures(tmp_path, monkeypatch):
    fake = FakeTranscriber([RuntimeError("no API key")] * 5)
    monkeypatch.setattr(formulas, "make_transcriber", lambda provider, model: fake)
    blocks = [suspect(color=c) for c in range(5)]
    assert repair_formulas(blocks, "anthropic", "m", tmp_path / "f.json", max_failures=3) == 0
    assert fake.calls == 3
