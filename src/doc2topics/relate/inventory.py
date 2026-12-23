"""Every term of a document and each place where it is named. The concepts of the map are chosen from these (graph.py).

A term gets in if

- a wording defines it (see concepts.py) and ``relate.confidence`` accepts that kind of definition,
- or ``relate.aliases`` has it, and so does the text,
- or the term model tagged it at least MIN_TAGS times, and it has two words or more (``relate.term_model``).

A letter on the left side of a formula is a symbol. It gets in too, but means this only in its section. How often a term
is named doesn't matter here. Pictures count with the author's caption, never with the description, which a model wrote.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from ..config import RelateConfig
from ..ir import Block, Topic
from ..render.markdown import slugify
from .concepts import (
    ABBR, BULLET, LABEL, PAREN, PROSE, RUN_IN, SENTENCE_END, SYMBOL, WORD, Text, expand_abbreviation, heading_terms, is_term, left_side,
    left_symbol, normalize_formula, stem, stems, symbol_key, words_in,
)  # fmt: skip
from .links import closest, section, snippet

MIN_TAGS = 3  # a phrase tagged less often is usually a one-off description

_DETERMINER = re.compile(r"^(?:the|an?|its|their|these|this|our)\s+", re.I)
_INLINE_FORMULA = re.compile(r"(?<![\\$\w])\$(?=\S)([^$\n]+?)(?<=\S)\$(?![\d$])")


@dataclass(frozen=True)
class Line:
    """A line of a block, tidied for matching."""

    number: int  # in reading order
    topic: int
    block: Block
    part: str  # the field of the block's record that has it: "text" or "caption"
    kind: str
    text: Text

    @property
    def place(self) -> tuple[int, int]:
        """All of it, for a formula with the marks around it."""
        return (0, len(self.block.md)) if self.kind == "formula" else self.text.place


@dataclass(frozen=True, eq=False)
class Occurrence:
    """A place where a concept is named."""

    line: Line
    place: tuple[int, int]  # in characters of that field
    quote: str  # for people
    method: str = "match"  # the kind of wording that defines the concept here (see ConfidenceConfig), or that it is only named
    weight: float = 0  # of this kind; good for ranking, it is no probability
    definition: tuple[int, int] | None = None  # from where to where all of the definition goes
    alternatives: tuple[Concept, ...] = ()  # what else the words can mean here

    @property
    def role(self) -> str:
        """A heading tells what a section is about, which isn't yet a definition."""
        return "mention" if self.definition is None else "heading" if self.method == "heading" else "definition"

    @property
    def field(self) -> str:
        return self.line.block.md if self.line.part == "text" else self.line.block.caption

    @property
    def surface(self) -> str:
        return self.field[slice(*self.place)]


@dataclass(eq=False)
class Concept:
    label: str
    kind: str = "term"  # or "symbol"
    scope: tuple[str, ...] = ()  # of a symbol: the section where it means this, with the headings above it
    id: str = ""
    surfaces: set[tuple[str, ...]] = field(default_factory=set)  # its names as stemmed words
    aliases: set[str] = field(default_factory=set)  # its names, also the label
    places: dict[tuple[int, int], Occurrence] = field(default_factory=dict)  # (line, start) -> what is there
    home: Occurrence | None = None  # if no wording defines it: in the topic that clearly deals with it
    accepted: bool = False  # whatever the text says about it: tagged often enough, or in the settings
    depends_on: set[Concept] = field(default_factory=set)  # on the right side of its formula

    def add(self, found: Occurrence) -> None:
        key = found.line.number, found.place[0]
        if key not in self.places or found.weight > self.places[key].weight:
            self.places[key] = found

    @property
    def occurrences(self) -> list[Occurrence]:
        return [self.places[key] for key in sorted(self.places)]

    @property
    def definitions(self) -> list[Occurrence]:
        return [o for o in self.occurrences if o.definition]

    @property
    def defined(self) -> dict[int, Occurrence]:
        """Topic -> its best definition there."""
        best: dict[int, Occurrence] = {}
        for o in self.definitions:
            if o.line.topic not in best or o.weight > best[o.line.topic].weight:
                best[o.line.topic] = o
        return best

    @property
    def used(self) -> dict[int, Occurrence]:
        """Topic -> the first place where the term is named and can mean nothing else."""
        first: dict[int, Occurrence] = {}
        for o in self.occurrences:
            if not o.alternatives:
                first.setdefault(o.line.topic, o)
        return first


def _short(text: str) -> str:
    return " ".join(text.split())[:200]


class _Registry:
    def __init__(self, topics: list[Topic], cfg: RelateConfig):
        self.topics = topics
        self.weights = cfg.confidence.model_dump()
        self.concepts: list[Concept] = []
        self.by_surface: dict[tuple[str, ...], Concept] = {}
        self.by_abbr: dict[str, dict[Concept, list[int]]] = {}  # short form -> what it stands for, and the topics that say so
        self.symbols: dict[str, dict[tuple[str, ...], Concept]] = {}  # letter -> what it stands for in which section
        self.longest = 1  # words in a name
        self.ignored = {stems(t) for t in cfg.ignore}
        self.fixed: set[str] = set()  # short forms that the settings explain
        for label, aliases in cfg.aliases.items():
            if concept := self.get(label, 0):
                concept.accepted = True
                for name in aliases:
                    self.name(concept, name, 0)
                self.fixed |= {a for a in (label, *aliases) if ABBR.fullmatch(a)}

    def get(self, term: str, topic: int) -> Concept | None:
        """The concept with this name in this topic; a new one, if there is none. None if it is to be ignored, or can't be told."""
        term = " ".join(term.split()).strip(" .*-")
        key = stems(term)
        if not key or key in self.ignored:
            return None
        term_ = term[:-1] if term.endswith("s") and ABBR.fullmatch(term[:-1]) else term
        if ABBR.fullmatch(term_):
            if meant := self.meaning(term_, topic):
                return meant[0] if len(meant) == 1 else None
        elif key in self.by_surface:
            return self.by_surface[key]
        self.concepts.append(concept := Concept(term))
        self.name(concept, term_ if ABBR.fullmatch(term_) else term, topic)
        return concept

    def name(self, concept: Concept, name: str, topic: int) -> None:
        """The first concept with a name keeps it, but a short form can stand for something else in another section."""
        words = stems(name)
        if ABBR.fullmatch(name):
            senses = self.by_abbr.setdefault(name, {})
            if name in self.fixed and concept not in senses:
                return
            senses.setdefault(concept, []).append(topic)
        elif words in concept.surfaces or self.by_surface.setdefault(words, concept) is not concept:
            return  # the same name with other capitals is no other name
        else:
            concept.surfaces.add(words)
            self.longest = max(self.longest, len(words))
        concept.aliases.add(str(name))

    def meaning(self, short: str, topic: int) -> list[Concept]:
        """What a short form can stand for in a topic."""
        senses = self.by_abbr.get(short, {})
        if len(senses) < 2:
            return list(senses)
        near = closest(senses, topic, self.topics)
        return [c for c in near if min(senses[c]) <= topic] or near  # it is explained before it is used

    def define(self, term: Text, line: Line, method: str, definition: tuple[int, int], quote: str, long_for: str = "") -> Concept | None:
        concept = self._long_form(term, long_for, line.topic) if long_for else self.get(term, line.topic)
        if concept and self.weights[method] > 0:
            concept.add(Occurrence(line, term.strip(" .*-").place, quote, method, self.weights[method], definition))
        return concept

    def _long_form(self, long: str, short: str, topic: int) -> Concept | None:
        """Another wording, "single month mortality" for "Single Monthly Mortality", is another name and not another meaning."""
        words = stems(long)
        concept = next((c for c in self.by_abbr.get(short, {}) if any(_alike(words, s) for s in c.surfaces)), None)
        if concept:
            self.name(concept, long, topic)
        else:
            concept = self.get(long, topic)
        if concept:
            self.name(concept, short, topic)
        return concept

    def symbol(self, letter: Text, line: Line) -> None:
        if self.weights["formula"] <= 0:
            return
        scope, key = section(self.topics[line.topic]), symbol_key(letter)
        scopes = self.symbols.setdefault(key, {})
        if scope not in scopes:
            self.concepts.append(concept := Concept(key, "symbol", scope, aliases={key}))
            scopes[scope] = concept
        scopes[scope].add(Occurrence(line, letter.place, _short(line.text), "formula", self.weights["formula"], line.place))

    def named(self, text: str, topic: int) -> Iterator[tuple[list[Concept], int, int]]:
        """The terms in a text: what each can mean, and where it is. The longest match wins: "modified duration" isn't also "duration"."""
        words = words_in(text)
        keys = [stem(w[0]) for w in words]
        i = 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 0, -1):
                known = self.by_surface.get(tuple(keys[i : i + n]))
                meant = [known] if known else self._short_form(words[i][0], topic) if n == 1 else []
                if not meant:
                    continue
                gaps = [text[a.end() : b.start()] for a, b in zip(words[i : i + n], words[i + 1 : i + n])]
                if n == 2 and "-" in meant[0].label and gaps == [" "] and len(WORD.findall(meant[0].label)) == 2:
                    continue  # "pay interest only if ..." isn't "interest-only"
                if all(not g.replace("-", " ").strip() for g in gaps):  # no punctuation inside a term
                    yield meant, words[i].start(), words[i + n - 1].end()
                    i += n
                    break
            else:
                i += 1

    def _short_form(self, word: str, topic: int) -> list[Concept]:
        return self.meaning(word, topic) or (self.meaning(word[:-1], topic) if word.endswith("s") else [])

    def symbols_in(self, line: Line) -> Iterator[tuple[Concept, int, int]]:
        """Letters that stand for something in this section or in one around it."""
        if not self.symbols:
            return
        around = section(self.topics[line.topic])
        for start, end in [(0, len(line.text))] if line.kind == "formula" else [m.span(1) for m in _INLINE_FORMULA.finditer(line.text)]:
            for m in SYMBOL.finditer(line.text, start, end):
                scopes = self.symbols.get(symbol_key(m[0]), {})
                if found := next((scopes[around[:k]] for k in range(len(around), 0, -1) if around[:k] in scopes), None):
                    yield found, *m.span()


def _alike(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """The same words, or some with a small difference: "month" and "monthly", "max" and "maximum", "principal" misspelt as
    "principle". But "partner" isn't "partnership"."""

    def same(x: str, y: str) -> bool:
        return SequenceMatcher(None, x, y).ratio() > 0.8 or len(min(x, y, key=len)) == 3 and x[:3] == y[:3]

    return len(a) == len(b) and all(map(same, a, b))


def _lines(topics: list[Topic]) -> list[Line]:
    """What is searched for terms: bullets removed, formulas as words."""
    headings = {h for t in topics for h in [*t.path, *(b.md.strip() for b in t.blocks if b.kind == "heading")]}
    found: list[Line] = []

    def add(topic: int, b: Block, part: str, text: Text) -> None:
        if text:
            found.append(Line(len(found), topic, b, part, b.kind, text))

    for i, t in enumerate(topics):
        for b in t.blocks:
            if b.kind == "text" and b.md.strip() in headings:
                continue  # running page header: repeats a heading, often the *next* section's
            if b.kind == "formula":
                add(i, b, "text", normalize_formula(Text(b.md).strip().strip("$")))
            elif b.kind in ("text", "list", "heading"):
                text, start = Text(b.md), 0
                for line in b.md.splitlines(keepends=True):
                    add(i, b, "text", text[start : start + len(line.rstrip("\r\n"))].sub(BULLET))
                    start += len(line)
            elif b.kind == "table":
                add(i, b, "text", Text(b.md))
            if b.kind in ("table", "picture"):
                add(i, b, "caption", Text(b.caption))
    return found


def _collect_abbreviations(lines: list[Line], reg: _Registry) -> None:
    """Register every "Long Form (LF)" / "LF (Long Form)" first, so later stages see one concept."""
    for line in lines:
        if line.kind == "formula":
            continue
        for m in PAREN.finditer(line.text):
            inner, before = line.text[slice(*m.span(1))].strip(), line.text[: m.start()]
            short = inner[:-1] if inner.endswith("s") else inner
            long, start = None, 0
            if ABBR.fullmatch(short):
                if long := expand_abbreviation(short, before):
                    start = long.place[0]
            elif (w := re.search(r"([A-Za-z]+)\s*$", before)) and ABBR.fullmatch(w[1]) and expand_abbreviation(w[1], inner) == inner:
                short, long, start = w[1], inner, before.at[w.start(1)]
            if long:
                reg.define(long, line, "abbreviation", (start, line.text.at[m.end() - 1] + 1), snippet(line.text, *m.span()), long_for=short)


def _collect_definitions(lines: list[Line], reg: _Registry) -> list[tuple[Concept, Line, Text]]:
    """Register definitions; returns (concept, line, right side) for every formula that names its result."""
    formulas = []
    for line in lines:
        text = line.text
        if line.kind == "heading":
            for term in heading_terms(text):
                if is_term(term, allow_single=True):
                    reg.define(term, line, "heading", line.place, _short(text))
        elif line.kind not in ("formula", "text", "list"):
            continue
        elif (sides := left_side(text)) and is_term(sides[0], allow_single=False):
            if concept := reg.define(sides[0], line, "formula", line.place, _short(text)):
                formulas.append((concept, line, sides[1]))
        elif (line.kind == "formula" or text.startswith("$")) and (letter := left_symbol(text)):
            reg.symbol(letter, line)
        elif line.kind != "formula":
            if (m := LABEL.match(text) or RUN_IN.match(text)) and is_term(m["term"], allow_single=False):
                reg.define(text[slice(*m.span("term"))], line, "label", line.place, _short(text))
            for m in PROSE.finditer(text):
                if is_term(m["term"], allow_single=m["verb"].endswith(("defined as", "to"))):
                    end = SENTENCE_END.search(text, m.end())
                    sentence = text[m.start() : end.end() if end else len(text)]
                    reg.define(text[slice(*m.span("term"))], line, "prose", sentence.place, _short(text[m.start() :]))
    return formulas


def _collect_tagged(lines: list[Line], tags: list[str], reg: _Registry) -> None:
    """Accept phrases that the term model tagged, and find the topic that clearly deals with each: its home.

    The home has the phrase in a heading, or holds at least half of all its mentions and three or more. Without such a topic
    the phrase has none: a link to an arbitrary mention would mislead.
    """
    if reg.weights["mention"] <= 0:
        return
    count: Counter[tuple[str, ...]] = Counter()
    label: dict[tuple[str, ...], str] = {}
    for tag in tags:
        term = _DETERMINER.sub("", " ".join(tag.split()))
        key = stems(term)
        if len(key) > 1 and is_term(term, allow_single=False):  # single words are too ambiguous ("risk", "price")
            count[key] += 1
            label.setdefault(key, term)

    words = [words_in(line.text) for line in lines]
    keys = [[stem(w[0]) for w in found] for found in words]
    starts = defaultdict(list)  # word -> where it is, so that not every phrase is looked for in every line
    for n, found in enumerate(keys):
        for j, word in enumerate(found):
            starts[word].append((n, j))
    for key, times in count.items():
        known = reg.by_surface.get(key)
        if times < MIN_TAGS or key in reg.ignored or (known and known.defined):
            continue
        hits = [(n, j) for n, j in starts[key[0]] if tuple(keys[n][j : j + len(key)]) == key]
        if not hits or not (concept := reg.get(label[key], lines[hits[0][0]].topic)):
            continue
        concept.accepted = True
        mentions = Counter(lines[n].topic for n, _ in hits)
        headed = {lines[n].topic for n, _ in hits if lines[n].kind == "heading"}
        home = max(headed or mentions, key=lambda i: (mentions[i], -i))
        if home in headed or mentions[home] >= max(3, mentions.total() / 2):
            n, j = next(hit for hit in hits if lines[hit[0]].topic == home)
            text = lines[n].text
            place = text[words[n][j].start() : words[n][j + len(key) - 1].end()].place
            concept.home = Occurrence(lines[n], place, _short(text), weight=reg.weights["mention"])


def collect_inventory(topics: list[Topic], cfg: RelateConfig, tags: list[str] | None = None) -> list[Concept]:
    """`tags`: phrases found by the term model, if one is used."""
    lines = _lines(topics)
    reg = _Registry(topics, cfg)
    _collect_abbreviations(lines, reg)
    formulas = _collect_definitions(lines, reg)
    if tags:
        _collect_tagged(lines, tags, reg)

    for line in lines:
        for meant, a, b in reg.named(line.text, line.topic):
            place, quote = line.text[a:b].place, snippet(line.text, a, b)
            if len(meant) > 1:  # in "Long Form (LF)" it is clear
                here = [c for c in meant if any(o.line is line and o.definition[0] <= place[0] < o.definition[1] for o in c.definitions)]
                meant = here if len(here) == 1 else meant
            for c in meant:
                c.add(Occurrence(line, place, quote, alternatives=tuple(x for x in meant if x is not c)))
        for symbol, a, b in reg.symbols_in(line):
            symbol.add(Occurrence(line, line.text[a:b].place, snippet(line.text, a, b)))

    found = [c for c in reg.concepts if c.defined or c.accepted and c.places]
    ids: Counter[str] = Counter()
    for c in found:  # different terms can share a slug
        name = slugify(f"{c.label} in {c.scope[-1]}" if c.scope else c.label)
        ids[name] += 1
        c.id = name if ids[name] == 1 else f"{name}-{ids[name]}"
    for concept, line, right in formulas:
        concept.depends_on |= {meant[0] for meant, *_ in reg.named(right, line.topic) if len(meant) == 1 and meant[0].id} - {concept}
    return found
