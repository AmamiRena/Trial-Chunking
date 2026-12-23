"""Find the terms each topic defines and uses, and turn "uses what another topic defines" into edges.

Everything here is deterministic text matching, tuned for precision: a term counts as a concept only
when some topic visibly defines it (formula left-hand side, "Term : meaning", heading, "X is defined
as ...", "Long Form (LF)"). `relate.confidence` ranks these methods; it is not a probability.

With `relate.term_model`, phrases tagged by a model (terms.py) can become concepts too, if one topic
clearly deals with them. Their method is `mention`.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..config import RelateConfig
from ..ir import Topic
from ..render.markdown import slugify
from .links import Edge, snippet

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

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_ABBR = re.compile(r"[A-Z][A-Za-z]{0,6}[A-Z][a-z]?|[A-Z]{2,8}")
_BULLET = re.compile(r"^\s*(?:[-*+•]\s+|\d+[.)]\s+|o\s+)+")
_TERM = r"[A-Z][A-Za-z'’-]*(?:[ -][A-Za-z][A-Za-z-]*){0,5}"
_LABEL = re.compile(rf"^(?:\*\*)?(?P<term>{_TERM})(?:\s*\((?P<paren>[^)]{{2,60}})\))?\s*(?:\*\*)?\s*:\s*(?:\*\*)?\s*[^\s*]")
_RUN_IN = re.compile(rf"^\*\*(?P<term>{_TERM})(?:\s*\([^)]*\))?\s*:\s*\*\*\s*$")  # "**PSA Model:**" above a list
_PROSE = re.compile(
    r"(?:^|(?<=[.!?]\s))(?:(?:An?|The|the)\s+)?(?P<term>[A-Za-z][A-Za-z-]*(?:\s[A-Za-z][A-Za-z-]*){0,4}?)\s+"
    r"(?P<verb>(?:is|are)\s+defined\s+as|refers?\s+to|measures?|(?:is|are)\s+(?:an?|the)\b)",
    re.M,
)
_PAREN = re.compile(r"\(([^()]{2,60})\)")


def stem(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w


def stems(text: str) -> tuple[str, ...]:
    return tuple(stem(w) for w in _WORD.findall(text))


def normalize_formula(latex: str) -> str:
    """LaTeX -> matchable words: "C P R" -> "CPR", "N e t \\, P r o c e e d s" -> "Net Proceeds"."""
    s = re.sub(r"\\(?:text|mathrm|textrm|textbf|operatorname|mathit)\s*\{([^{}]*)\}", lambda m: f" \x00{m[1]}\x00 ", latex)
    parts = s.split("\x00")
    for k in range(0, len(parts), 2):  # outside \text{}: real spaces are written "\," or "\ "
        p = re.sub(r"\\[,;:! ~]|\\q?quad\b|~", " \x01 ", parts[k])
        p = re.sub(r"(?<![A-Za-z\\])([A-Za-z])((?: [A-Za-z](?![A-Za-z]))+)", lambda m: m[1] + m[2].replace(" ", ""), p)
        parts[k] = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", p.replace("\x01", " "))
    return re.sub(r"[ \t]+", " ", " ".join(parts)).strip()


def expand_abbreviation(abbr: str, before: str) -> str | None:
    """Long form whose initials spell `abbr`, ending where `before` ends ("... Net Present Value" + NPV)."""
    letters = abbr.rstrip("s").lower()
    words = list(_WORD.finditer(before[-120:]))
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


@dataclass
class Concept:
    id: str
    label: str
    confidence: dict[str, float]  # per definition method, from the config
    surfaces: set[tuple[str, ...]] = field(default_factory=set)  # stemmed word sequences
    abbreviations: set[str] = field(default_factory=set)  # matched case-sensitively
    aliases: set[str] = field(default_factory=set)
    defined: dict[int, tuple[str, str]] = field(default_factory=dict)  # topic -> (method, evidence)
    used: dict[int, str] = field(default_factory=dict)  # topic -> evidence (first mention)
    depends_on: set[str] = field(default_factory=set)  # concepts on the right-hand side of its formula

    def define(self, topic: int, method: str, evidence: str) -> None:
        old = self.defined.get(topic)
        if self.confidence[method] > (self.confidence[old[0]] if old else 0):
            self.defined[topic] = (method, " ".join(evidence.split())[:200])


def is_term(text: str, *, allow_single: bool) -> bool:
    words = [w.lower() for w in _WORD.findall(text)]
    if not words or len(words) > 6 or "'" in text or "’" in text:
        return False
    if set(text.lower().split()) & _CLAUSE:  # whole tokens: "interest-only" is fine, "only" isn't
        return False
    if words[0] in _BAD_START or words[-1] in _LINKERS or stem(words[-1]) in _SECTION_WORDS:
        return False
    if all(stem(w) in _GENERIC or w in _GENERIC or w in _LINKERS for w in words):
        return False
    return len(words) > 1 or (allow_single and len(words[0]) > 3) or bool(_ABBR.fullmatch(text.strip()))


def _heading_terms(text: str) -> list[str]:
    text = re.sub(r"^\s*(?:(?:chapter|part|section)\s+)?\d+(?:\.\d+)*[.):]?\s+", "", text, flags=re.I)
    text = re.sub(r"^(?:the|an?)\s+", "", _PAREN.sub("", text).strip(" *"), flags=re.I)
    if re.search(r"[?:;,/]|\bvs\b", text):
        return []
    sides = re.split(r"\s+(?:and|&)\s+", text)
    if len(sides) == 2:  # "Duration and Convexity" names two terms; "Call and Refunding Provisions" names neither
        return sides if len(sides[0].split()) == len(sides[1].split()) else []
    return [text]


def _lhs(text: str) -> tuple[str, str] | None:
    """("Credit Spread", "Bond Yield - Benchmark Rate") for a "Name = expression" line."""
    left, eq, right = text.partition("=")
    left = re.sub(r"\(\s*\\?%\s*\)", "", left).strip(" $!\"'&*\n")
    if not eq or not re.fullmatch(r"[A-Za-z][A-Za-z .-]*", left):
        return None
    words = _WORD.findall(left)
    if len(words) == 1:
        return (left, right) if _ABBR.fullmatch(words[0]) else None  # "P = ..." is a local symbol
    titled = all(w[0].isupper() or w in _LINKERS for w in words)
    return (left, right) if titled else None  # "Higher speed = faster prepayment" is prose


class _Registry:
    def __init__(self, cfg: RelateConfig):
        self.confidence = cfg.confidence.model_dump()
        self.concepts: list[Concept] = []
        self.by_surface: dict[tuple[str, ...], Concept] = {}
        self.by_abbr: dict[str, Concept] = {}
        self.ignored = {stems(t) for t in cfg.ignore}
        for label, aliases in cfg.aliases.items():
            concept = self.get(label)
            for alias in aliases if concept else []:
                self.alias(concept, alias)

    def get(self, term: str) -> Concept | None:
        term = " ".join(term.split()).strip(" .*-")
        key = stems(term)
        if not key or key in self.ignored:
            return None
        abbr = term[:-1] if term.endswith("s") and _ABBR.fullmatch(term[:-1]) else term
        is_abbr = bool(_ABBR.fullmatch(abbr))
        concept = self.by_abbr.get(abbr) if is_abbr else self.by_surface.get(key)
        if concept is None:
            concept = Concept(id=slugify(term), label=term, confidence=self.confidence)
            self.concepts.append(concept)
            self.alias(concept, abbr if is_abbr else term)
        return concept

    def alias(self, concept: Concept, term: str) -> None:
        if _ABBR.fullmatch(term):
            if self.by_abbr.setdefault(term, concept) is concept:
                concept.abbreviations.add(term)
                concept.aliases.add(term)
        elif self.by_surface.setdefault(stems(term), concept) is concept:
            concept.surfaces.add(stems(term))
            concept.aliases.add(term)


def _lines(topic: Topic, headings: set[str]):
    """(kind, cleaned line) for prose, with bullets removed and formulas normalized."""
    for b in topic.blocks:
        if b.kind == "text" and b.md.strip() in headings:
            continue  # running page header: repeats a heading, often the *next* section's
        if b.kind == "formula":
            yield "formula", normalize_formula(b.md.strip().strip("$"))
        elif b.kind in ("text", "list", "heading"):
            for line in b.md.splitlines():
                yield b.kind, _BULLET.sub("", line)
        elif b.kind == "table":
            yield "table", b.md.replace("|", " | ")
        elif b.kind == "picture" and b.caption:
            yield "picture", b.caption


def _collect_abbreviations(lines: list[list[tuple[str, str]]], reg: _Registry) -> None:
    """Register every "Long Form (LF)" / "LF (Long Form)" first, so later stages see one concept."""
    for i, topic_lines in enumerate(lines):
        for kind, line in topic_lines:
            if kind == "formula":
                continue
            for m in _PAREN.finditer(line):
                inner, before = m[1].strip(), line[: m.start()]
                abbr = inner[:-1] if inner.endswith("s") else inner
                long = None
                if _ABBR.fullmatch(abbr):
                    long = expand_abbreviation(abbr, before)
                elif (w := re.search(r"([A-Za-z]+)\s*$", before)) and _ABBR.fullmatch(w[1]):
                    abbr = w[1]
                    long = inner if expand_abbreviation(abbr, inner) == inner else None
                if long and (concept := reg.get(long)):
                    reg.alias(concept, abbr)
                    concept.define(i, "abbreviation", snippet(line, *m.span()))


def _collect_definitions(lines: list[list[tuple[str, str]]], reg: _Registry) -> list[tuple[Concept, str]]:
    """Register definitions; returns (concept, right-hand side) for every formula that names its result."""
    formulas = []

    def define(term: str, i: int, method: str, evidence: str) -> Concept | None:
        concept = reg.get(term)
        if concept:
            concept.define(i, method, evidence)
        return concept

    for i, topic_lines in enumerate(lines):
        for kind, line in topic_lines:
            if kind == "heading":
                for term in _heading_terms(line):
                    if is_term(term, allow_single=True):
                        define(term, i, "heading", line)
                continue
            if kind not in ("formula", "text", "list"):
                continue
            if (eq := _lhs(line)) and is_term(eq[0], allow_single=False):
                if concept := define(eq[0], i, "formula", line):
                    formulas.append((concept, eq[1]))
                continue
            if kind == "formula":
                continue
            if (m := _LABEL.match(line) or _RUN_IN.match(line)) and is_term(m["term"], allow_single=False):
                define(m["term"], i, "label", line)
            for m in _PROSE.finditer(line):
                explicit = m["verb"].endswith(("defined as", "to"))
                if is_term(m["term"], allow_single=explicit):
                    define(m["term"], i, "prose", line[m.start():])
    return formulas


MIN_TAGS = 3  # a phrase tagged less often is usually a one-off description
_DETERMINER = re.compile(r"^(?:the|an?|its|their|these|this|our)\s+", re.I)


def _collect_tagged(lines: list[list[tuple[str, str]]], tags: list[str], reg: _Registry, limit: float) -> None:
    """Register phrases the term model tagged, at the topic that clearly deals with them ("home").

    The home has the phrase in a heading, or holds at least half of all its mentions and three or more.
    Without such a topic the phrase is left out: a link to an arbitrary mention would mislead.
    """
    count: Counter[tuple[str, ...]] = Counter()
    label: dict[tuple[str, ...], str] = {}
    for tag in tags:
        term = _DETERMINER.sub("", " ".join(tag.split()))
        key = stems(term)
        if len(key) > 1 and is_term(term, allow_single=False):  # single words are too ambiguous ("risk", "price")
            count[key] += 1
            label.setdefault(key, term)

    words = [[(kind, line, stems(line)) for kind, line in topic_lines] for topic_lines in lines]
    for key, n in count.items():
        known = reg.by_surface.get(key)
        if n < MIN_TAGS or key in reg.ignored or (known and known.defined):
            continue
        mentions: Counter[int] = Counter()
        headed: set[int] = set()
        evidence: dict[int, str] = {}
        for i, topic_lines in enumerate(words):
            for kind, line, w in topic_lines:
                hits = sum(w[j : j + len(key)] == key for j in range(len(w) - len(key) + 1))
                if hits:
                    mentions[i] += hits
                    evidence.setdefault(i, line)
                    if kind == "heading":
                        headed.add(i)
        if not 2 <= len(mentions) <= limit:
            continue
        home = max(headed or mentions, key=lambda i: (mentions[i], -i))
        if home in headed or mentions[home] >= max(3, mentions.total() / 2):
            if concept := reg.get(label[key]):
                concept.define(home, "mention", evidence[home])


def _mentions(text: str, reg: _Registry, longest: int) -> dict[str, tuple[Concept, int, int]]:
    """Concepts named in text -> first span. Longest match wins: "modified duration" isn't also "duration"."""
    words = list(_WORD.finditer(text))
    keys = [stem(w[0]) for w in words]
    found: dict[str, tuple[Concept, int, int]] = {}
    i = 0
    while i < len(words):
        token = words[i][0]
        for n in range(min(longest, len(words) - i), 0, -1):
            gaps = (text[a.end():b.start()] for a, b in zip(words[i:i + n], words[i + 1:i + n]))
            hit = reg.by_surface.get(tuple(keys[i:i + n]))
            if n == 1 and hit is None:
                hit = reg.by_abbr.get(token) or (reg.by_abbr.get(token[:-1]) if token.endswith("s") else None)
            gaps = list(gaps)
            if hit and n == 2 and "-" in hit.label and gaps == [" "] and len(_WORD.findall(hit.label)) == 2:
                continue  # "pay interest only if ..." isn't "interest-only"
            if hit and all(not g.strip(" -\n") for g in gaps):  # no punctuation inside a term
                found.setdefault(hit.id, (hit, words[i].start(), words[i + n - 1].end()))
                i += n
                break
        else:
            i += 1
    return found


def extract_concepts(topics: list[Topic], cfg: RelateConfig, tags: list[str] | None = None) -> list[Concept]:
    """`tags`: phrases found by the term model, if one is used."""
    headings = {h for t in topics for h in [*t.path, *(b.md.strip() for b in t.blocks if b.kind == "heading")]}
    lines = [list(_lines(t, headings)) for t in topics]
    reg = _Registry(cfg)
    _collect_abbreviations(lines, reg)
    formulas = _collect_definitions(lines, reg)
    # Terms that turn up nearly everywhere ("bond" in a bond book) say nothing about relatedness.
    limit = max(4, cfg.max_concept_share * len(topics))
    if tags:
        _collect_tagged(lines, tags, reg, limit)

    ids: dict[str, int] = {}
    for c in reg.concepts:  # different terms can share a slug
        ids[c.id] = ids.get(c.id, 0) + 1
        if ids[c.id] > 1:
            c.id = f"{c.id}-{ids[c.id]}"

    longest = max((len(s) for s in reg.by_surface), default=1)
    for i, topic_lines in enumerate(lines):
        for _, line in topic_lines:
            for c, a, b in _mentions(line, reg, longest).values():
                c.used.setdefault(i, snippet(line, a, b))
    for concept, rhs in formulas:
        concept.depends_on |= _mentions(rhs, reg, longest).keys() - {concept.id}

    kept = [c for c in reg.concepts if c.defined and len(c.used.keys() | c.defined.keys()) <= limit]
    kept_ids = {c.id for c in kept}
    for c in kept:
        c.depends_on &= kept_ids
    return kept


def concept_edges(topics: list[Topic], concepts: list[Concept], cfg: RelateConfig) -> list[Edge]:
    """Edges to the best definition of every concept a topic names, one per topic pair and type.

    `prerequisite`: used here, defined earlier. These only point backwards in reading order, so they
    can't form a cycle. `defined_later`: used here, only defined further on. `also_defines`: defined in
    both places (overlap, or one topic introducing what the other details); points at the earlier topic.
    """
    grouped: dict[tuple[int, int, str], list[tuple[float, float, Concept]]] = defaultdict(list)
    for c in concepts:
        spread = len(c.used.keys() | c.defined.keys())
        rarity = math.log(1 + len(topics) / spread)
        for i in c.used.keys() | c.defined.keys():
            earlier = [d for d in c.defined if d < i]
            if i in c.defined and not earlier:
                continue
            best = max(earlier or c.defined, key=lambda d: (c.confidence[c.defined[d][0]], -d))
            conf = c.confidence[c.defined[best][0]]
            if i in c.defined:
                conf = min(conf, c.confidence[c.defined[i][0]])
            kind = "also_defines" if i in c.defined else "prerequisite" if earlier else "defined_later"
            grouped[i, best, kind].append((conf * rarity, conf, c))

    by_src: dict[int, list[tuple[bool, float, Edge]]] = defaultdict(list)
    for (i, dst, kind), hits in grouped.items():
        hits.sort(key=lambda h: (-h[0], h[2].id))
        top = hits[0][2]
        evidence = top.defined[i][1] if kind == "also_defines" else top.used[i]
        defined = any(h[2].defined[dst][0] != "mention" for h in hits)
        method = "concept" if defined else "term_model"
        edge = Edge(i, dst, kind, method, max(h[1] for h in hits), [h[2].id for h in hits], evidence)
        by_src[i].append((not defined, -sum(h[0] for h in hits), edge))
    # strongest first, but links that only rest on the term model never push out a definition
    ranked = {i: sorted(found, key=lambda x: (x[0], x[1], x[2].dst)) for i, found in by_src.items()}
    return [e for i in sorted(ranked) for _, _, e in ranked[i][: cfg.max_concept_edges]]
