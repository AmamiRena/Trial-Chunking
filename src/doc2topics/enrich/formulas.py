"""Repair formulas that docling's CodeFormula model garbled, by re-transcribing their crops with a VLM.

PDFs built from stacked text boxes trip CodeFormula up in two ways: it spells words letter by letter
("\\ D o t i l e d"), or the formula never reaches it and arrives as plain text with the fraction bar
lost ("Rate = Number of Issuers Total Issuers"), often split over several small text items. The
heuristics below flag both cases; ``repair_formulas`` shows a fresh transcription in place of the flagged blocks. That it is
well-formed doesn't mean that it is right, so what was found stays in ``Block.source`` and the answer in ``Block.answer``.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ..ir import Block
from ..quality import REASONS
from ..requirements_check import ensure
from .ask import Question, ask_about_images

log = logging.getLogger(__name__)

PROMPT = (
    "This image is cropped from a document and shows a formula. Transcribe the whole formula into "
    "LaTeX exactly as shown, including the left-hand side: keep every symbol, fraction, parenthesis, "
    "subscript and exponent; use \\frac for anything stacked above a fraction bar; put words and "
    "multi-letter names in \\text{...} (escape $ and % as \\$ and \\%). Reply with the LaTeX only, "
    "no $ delimiters, code fences or explanation. If the image shows no formula, reply NONE."
)
PROMPT_VERSION = "1"  # bump when PROMPT changes so cached transcriptions are redone
MAX_TOKENS = 800  # of an answer
MAX_LETTERS = 3  # single letters in a row that are still normal: acronyms like "C P R"

_TEXT_ARG = re.compile(r"\\(?:text|mathrm|textrm|operatorname)\s*\{[^{}]*\}")
_SINGLE_LETTER = re.compile(r"[A-Za-z]")
_UNESCAPED_BRACE = re.compile(r"(?<!\\)[{}]")


def spelled_out_run(latex: str) -> int:
    """Longest run of space-separated single letters outside \\text{} ("D o t i l e d" -> 7)."""
    best = run = 0
    for tok in _TEXT_ARG.sub(" ", latex).split():
        run = run + 1 if _SINGLE_LETTER.fullmatch(tok) else 0
        best = max(best, run)
    return best


def braces_balanced(latex: str) -> bool:
    depth = 0
    for m in _UNESCAPED_BRACE.finditer(latex):
        depth += 1 if m.group() == "{" else -1
        if depth < 0:
            return False
    return (
        depth == 0
        and len(re.findall(r"\\left(?![a-zA-Z])", latex)) == len(re.findall(r"\\right(?![a-zA-Z])", latex))  # not \\leftarrow
        and latex.count("\\begin{") == latex.count("\\end{")
    )


def latex_is_suspicious(latex: str) -> bool:
    """True for LaTeX that is probably garbled: words spelled letter by letter, or unbalanced groups."""
    latex = latex.strip()
    return not latex or spelled_out_run(latex) > MAX_LETTERS or not braces_balanced(latex)


_SENTENCE_END = re.compile(r"[.!?:;]\s*$")


def text_is_formula_like(text: str) -> bool:
    """A standalone text line such as "Issuer Default Rate = Number of Defaulting Issuers ...".

    A short name, then "=", and no sentence punctuation at the end: displayed math that reached us
    as plain text, so its fraction bars and symbol-font operators (minus signs) are probably lost.
    """
    text = " ".join(text.split())
    if "=" not in text or len(text.split()) > 25 or _SENTENCE_END.search(text):
        return False
    lhs = text.split("=", 1)[0].split()
    return 1 <= len(lhs) <= 6


@dataclass
class Region:
    """One laid-out item, in top-left page coordinates (y grows downward)."""

    page: int
    l: float
    t: float
    r: float
    b: float
    role: str  # "formula" (docling FormulaItem), "text" (plain paragraph) or "other" (lists, headings, ...)
    text: str = ""  # the PDF text layer (formulas: docling's `orig`)
    latex: str = ""  # formulas: docling's LaTeX

    @property
    def height(self) -> float:
        return self.b - self.t


def _is_fragment(reg: Region, max_words: int, max_height: float) -> bool:
    """A short piece that could be part of a stacked formula ("Cum. $", "=", a numerator line)."""
    if reg.role not in ("formula", "text") or reg.height > max_height:
        return False
    text = " ".join(reg.text.split())
    return len(text.split()) <= max_words and not text.endswith(".")


def _near(cluster: tuple[float, float, float, float], reg: Region, max_gap: float) -> bool:
    l, t, r, b = cluster
    v_overlap = min(b, reg.b) - max(t, reg.t)
    h_gap = max(reg.l - r, l - reg.r, 0.0)
    return v_overlap > 0 and h_gap <= max_gap


def cluster_formulas(
    regions: list[Region], max_gap: float = 15.0, fragment_words: int = 8, fragment_height: float = 20.0
) -> list[tuple[list[int], bool]]:
    """Group each formula (or formula-like text line) with the stacked fragments around it.

    Returns ``(member indices in reading order, suspicious)`` per formula. A cluster is suspicious
    when its LaTeX looks garbled, when it is a formula that arrived as text, or when it had to absorb
    neighbours (the formula was split across several items, so no single item holds all of it).
    Fragments must share the formula's lines (vertical overlap) and sit within ``max_gap`` points.
    """
    used: set[int] = set()
    clusters = []
    for i, seed in enumerate(regions):
        if i in used:
            continue
        if seed.role == "formula":
            garbled = latex_is_suspicious(seed.latex)  # empty LaTeX (enrichment off) counts as garbled
        elif seed.role == "text" and text_is_formula_like(seed.text):
            garbled = True
        else:
            continue
        members = {i}
        box = (seed.l, seed.t, seed.r, seed.b)
        grew = True
        while grew:
            grew = False
            for j, reg in enumerate(regions):
                if j in members or j in used or reg.page != seed.page:
                    continue
                if _is_fragment(reg, fragment_words, fragment_height) and _near(box, reg, max_gap):
                    members.add(j)
                    box = (min(box[0], reg.l), min(box[1], reg.t), max(box[2], reg.r), max(box[3], reg.b))
                    grew = True
        used |= members
        clusters.append((sorted(members), garbled or len(members) > 1))
    return clusters


def clean_latex(reply: str) -> str:
    """Strip the code fences / $$ delimiters a model may add despite the prompt."""
    s = reply.strip()
    s = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", s).strip()
    for left, right in (("$$", "$$"), ("\\[", "\\]"), ("$", "$")):
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left) : -len(right)].strip()
            break
    return "" if s.upper() == "NONE" else s


def read_answer(reply: str) -> tuple[str, str]:
    """The LaTeX in a model's reply, and why it can't be used ("" = it can)."""
    latex = clean_latex(reply)
    if not latex:
        return "", "no_formula" if reply.strip() else "empty_answer"
    if not braces_balanced(latex):
        return latex, "unbalanced_answer"
    return latex, "garbled_answer" if spelled_out_run(latex) > MAX_LETTERS else ""


def make_transcriber(provider: str, model: str):
    from .captions import ChatModelCaptioner

    ensure("pdf.formula_repair", provider)
    return ChatModelCaptioner(provider, model, prompt=PROMPT, max_tokens=MAX_TOKENS)


def repair_formulas(
    blocks: list[Block], provider: str, model: str, cache_file: Path, max_failures: int = 3, max_requests: int = 1
) -> int:
    """Re-transcribe formulas that look garbled from their crops; returns how many are now shown as the model wrote them.

    Every block that was asked about gets its ``answer``. If there is none, or it can't be used, the block stays as it was.
    An answer that can't be used is stored as well: the same question would only be answered, and paid for, once more.
    """
    targets = [b for b in blocks if b.suspect and b.image is not None]
    if provider == "none" or not targets:
        return 0
    question = Question(
        "formula", PROMPT_VERSION, provider, model, {"max_tokens": MAX_TOKENS},
        lambda image: hashlib.sha1(image.tobytes() + repr(image.size).encode() + f"{model}/1".encode()).hexdigest(),
    )  # fmt: skip
    ask_about_images(targets, question, lambda: make_transcriber(provider, model), cache_file, "Formula repair", max_requests, max_failures)
    repaired = 0
    for b in targets:
        if b.answer.text is None:
            continue
        latex, problem = read_answer(b.answer.text)
        if problem:
            b.answer = replace(b.answer, problem=problem)
            log.warning("Keeping the formula on page %s as it was found: %s (%r)", b.page, REASONS[problem], b.answer.text[:80])
            continue
        b.kind, b.md = "formula", f"$$\n{latex}\n$$"
        b.refresh()
        repaired += 1
    log.info("Formula repair: %d of %d suspicious formulas re-transcribed", repaired, len(targets))
    return repaired
