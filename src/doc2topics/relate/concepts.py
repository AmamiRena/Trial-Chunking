"""What counts as a term, and which wordings define one.

Everything here is deterministic text matching, tuned for precision. A wording defines a term if it is the left side of a
formula, "Term : meaning", a heading, "X is defined as ..." or "Long Form (LF)". Matching often needs a tidied text: without
bullets, and with a formula as words. ``Text`` still knows where each of its characters came from.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

# Words that never make a concept on their own (headings such as "Introduction", "Loan Terms and Types").
_GENERIC = set(
    "introduction overview conclusion summary definition definitions measurement measure example exercise problem "
    "solution note reference appendix background product term type other feature structure analysis tool factor "
    "benefit advantage disadvantage method step process key part chapter section figure table exhibit general basic "
    "important property characteristic determinant unique practical fundamental issue issuer issuance posting "
    "redemption purpose role objective question answer input output phase mechanic model result "
    "discussion preface content index concept formula equation principle application case study documentation".split()
)
# A candidate containing any of these is a clause, not a term.
_CLAUSE = set(
    "this that these those it its they their there here we our you your he she his her which who whom what when where "
    "why how if because since while although but not no nor so than then thus hence however can could may might must "
    "will would shall should is are was were be been being has have had do does did into from with without by at as "
    "about over under between during before after each every any all some such most many more less few several both "
    "either neither same only also one two three four five first second third last next".split()
)
# Leading adjectives that mark a one-off description ("Falling rates: ...", "Key comparison: ...").
_BAD_START = set(
    "higher lower faster slower falling rising greater larger smaller longer shorter high low new key common main "
    "other important major minor additional recent typical big large good bad better best worst final".split()
)
# "Loan Terms", "Types of Issuers", "Issuance process" name a section, not a concept.
_SECTION_WORDS = {"term", "type", "feature", "factor", "overview", "tool", "process", "example"}
_LINKERS = {"of", "the", "and", "to", "in", "for", "on", "a", "an"}

WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_COMMAND = re.compile(r"\\(?:begin|end)\s*\{[^{}]*\}|\\[A-Za-z]+")
ABBR = re.compile(r"[A-Z][A-Za-z]{0,6}[A-Z][a-z]?|[A-Z]{2,8}")
BULLET = re.compile(r"^\s*(?:[-*+•]\s+|\d+[.)]\s+|o\s+)+")
PAREN = re.compile(r"\(([^()]{2,60})\)")
_TERM = r"[A-Z][A-Za-z'’-]*(?:[ -][A-Za-z][A-Za-z-]*){0,5}"
LABEL = re.compile(rf"^(?:\*\*)?(?P<term>{_TERM})(?:\s*\((?P<paren>[^)]{{2,60}})\))?\s*(?:\*\*)?\s*:\s*(?:\*\*)?\s*[^\s*]")
RUN_IN = re.compile(rf"^\*\*(?P<term>{_TERM})(?:\s*\([^)]*\))?\s*:\s*\*\*\s*$")  # "**PSA Model:**" above a list
PROSE = re.compile(
    r"(?:^|(?<=[.!?]\s))(?:(?:An?|The|the)\s+)?(?P<term>[A-Za-z][A-Za-z-]*(?:\s[A-Za-z][A-Za-z-]*){0,4}?)\s+"
    r"(?P<verb>(?:is|are)\s+defined\s+as|refers?\s+to|measures?|(?:is|are)\s+(?:an?|the)\b)",
    re.M,
)
SENTENCE_END = re.compile(r"[.!?][\"'”’)]*(?=\s+[\"'“‘(]?[A-Z0-9]|\s*$)")

_GREEK = (
    "alpha beta gamma delta epsilon varepsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau phi varphi chi psi omega "
    "Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega"
).replace(" ", "|")
SYMBOL = re.compile(rf"(?<![A-Za-z\\])(?:\\(?:{_GREEK})|[A-Za-z])(?:\s*_\s*(?:\{{[^{{}}]{{1,20}}\}}|[A-Za-z0-9]))?(?![A-Za-z])")


class Text(str):
    """Words that know where they stand: ``at`` has the position of each character in the text they were taken from."""

    at: Sequence[int]

    def __new__(cls, words: str, at: Sequence[int] | None = None) -> Text:
        text = super().__new__(cls, words)
        text.at = range(len(words)) if at is None else at
        return text

    def __getitem__(self, key):
        found = super().__getitem__(key)
        return Text(found, self.at[key]) if isinstance(key, slice) else found

    def strip(self, chars: str | None = None) -> Text:
        start = len(self) - len(self.lstrip(chars))
        return self[start : len(self.rstrip(chars))] if start < len(self) else self[:0]

    def sub(self, pattern: re.Pattern, parts: Callable[[re.Match], Iterable[str]] = lambda m: ()) -> Text:
        """As re.sub. Pieces of this text that are put in again keep their place."""
        out, end = [], 0
        for m in pattern.finditer(self):
            here = self.at[min(m.start(), len(self) - 1)] if self else 0
            out += [self[end : m.start()], *(p if isinstance(p, Text) else Text(p, [here] * len(p)) for p in parts(m))]
            end = m.end()
        return _joined([*out, self[end:]])

    @property
    def place(self) -> tuple[int, int]:
        """From where to where it goes in the text it was taken from."""
        return self.at[0], self.at[-1] + 1


def _joined(texts: list[Text]) -> Text:
    return Text("".join(texts), [i for t in texts for i in t.at])


def words_in(text: str) -> list[re.Match]:
    """The words of a text, without LaTeX commands: "\\begin{array}" doesn't name an array."""
    commands = [m.span() for m in _COMMAND.finditer(text)] if "\\" in text else []
    return [m for m in WORD.finditer(text) if not any(a < m.start() < b for a, b in commands)]


def stem(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w


def stems(text: str) -> tuple[str, ...]:
    return tuple(stem(w) for w in WORD.findall(text))


_SPELLED = re.compile(r"\\(?:text|mathrm|textrm|textbf|operatorname|mathit)\s*\{([^{}]*)\}")
_WIDE = re.compile(r"\\[,;:! ~]|\\q?quad\b|~")  # outside \text{}, real spaces are written like this
_LETTERS = re.compile(r"(?<![A-Za-z\\])[A-Za-z](?: [A-Za-z](?![A-Za-z]))+")
_NEXT_WORD = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")
_BLANKS = re.compile(r"[ \t]+")


def normalize_formula(latex: str) -> Text:
    """LaTeX -> matchable words: "C P R" -> "CPR", "N e t \\, P r o c e e d s" -> "Net Proceeds"."""

    def words(text: Text) -> Text:
        text = text.sub(_WIDE, lambda m: [" \x01 "])
        text = text.sub(_LETTERS, lambda m: [text[i : i + 1] for i in range(m.start(), m.end(), 2)])
        return text.sub(re.compile("\x01"), lambda m: [" "]).sub(_NEXT_WORD, lambda m: [" "])

    latex = latex if isinstance(latex, Text) else Text(latex)
    parts, end = [], 0
    for m in _SPELLED.finditer(latex):
        parts += [words(latex[end : m.start()]), latex[slice(*m.span(1))]]
        end = m.end()
    parts.append(words(latex[end:]))
    spaced = [piece for p in parts for piece in (p, Text(" ", [p.at[-1] if p else 0]))]
    return _joined(spaced).sub(_BLANKS, lambda m: [" "]).strip()


def expand_abbreviation(abbr: str, before: str) -> str | None:
    """Long form whose initials spell `abbr`, ending where `before` ends ("... Net Present Value" + NPV)."""
    letters = abbr.rstrip("s").lower()
    words = list(WORD.finditer(before[-120:]))
    if words and before[-120:][words[-1].end():].strip(" *-"):
        return None  # punctuation between the long form and the parenthesis
    k = len(letters)
    start = None
    for w in reversed(words):
        if k and w[0][0].lower() == letters[k - 1]:
            k -= 1
            start = w.start()
        elif w[0].lower() not in _LINKERS:
            return None
        if k == 0:
            return before[-120:][start:].strip(" *-")
    return None


def is_term(text: str, *, allow_single: bool) -> bool:
    words = [w.lower() for w in WORD.findall(text)]
    if not words or len(words) > 6 or "'" in text or "’" in text:
        return False
    if set(text.lower().split()) & _CLAUSE:  # whole tokens: "interest-only" is fine, "only" isn't
        return False
    if words[0] in _BAD_START or words[-1] in _LINKERS or stem(words[-1]) in _SECTION_WORDS:
        return False
    if all(stem(w) in _GENERIC or w in _GENERIC or w in _LINKERS for w in words):
        return False
    return len(words) > 1 or (allow_single and len(words[0]) > 3) or bool(ABBR.fullmatch(text.strip()))


_NUMBERING = re.compile(r"^\s*(?:(?:chapter|part|section)\s+)?\d+(?:\.\d+)*[.):]?\s+", re.I)
_ARTICLE = re.compile(r"^(?:the|an?)\s+", re.I)
_AND = re.compile(r"\s+(?:and|&)\s+")


def heading_terms(text: Text) -> list[Text]:
    text = text.sub(_NUMBERING).sub(PAREN).strip(" *").sub(_ARTICLE)
    if re.search(r"[?:;,/]|\bvs\b", text):
        return []
    links = list(_AND.finditer(text))
    if len(links) != 1:
        return [text]
    sides = [text[: links[0].start()], text[links[0].end() :]]
    # "Duration and Convexity" names two terms; "Call and Refunding Provisions" names neither
    return sides if len(sides[0].split()) == len(sides[1].split()) else []


_PERCENT = re.compile(r"\(\s*\\?%\s*\)")


def left_side(line: Text) -> tuple[Text, Text] | None:
    """("Credit Spread", "Bond Yield - Benchmark Rate") for a "Name = expression" line."""
    at = line.find("=")
    name = line[: max(at, 0)].sub(_PERCENT).strip(" $!\"'&*\n")
    if at < 0 or not re.fullmatch(r"[A-Za-z][A-Za-z .-]*", name):
        return None
    words = WORD.findall(name)
    if len(words) == 1:
        return (name, line[at + 1 :]) if ABBR.fullmatch(words[0]) else None  # "P = ..." is a symbol
    titled = all(w[0].isupper() or w in _LINKERS for w in words)
    return (name, line[at + 1 :]) if titled else None  # "Higher speed = faster prepayment" is prose


def left_symbol(line: Text) -> Text | None:
    """"P" for "P = ..." and "r_f" for "r_{f} = ...": a letter that stands for something."""
    at = line.find("=")
    name = line[: max(at, 0)].strip(" $&*\n")
    return name if SYMBOL.fullmatch(name) else None


def symbol_key(symbol: str) -> str:
    return re.sub(r"[\s{}]", "", symbol)
