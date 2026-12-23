"""Markdown -> IR blocks: Markdown files, what pandoc makes of an EPUB, the pages of OCR engines, and topic files.

markdown-it tells where a block begins and ends, and every block keeps the lines it was made from. What it doesn't know,
or would take too much of, has a rule of its own here: formulas between $$, HTML tables, the lines right below a table,
the <div> and <span> lines of pandoc, and the settings at the top of a file.
"""

from __future__ import annotations

import html
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

from markdown_it import MarkdownIt
from markdown_it.rules_block import StateBlock, table

from ..evidence import Location, Source, digest
from ..ir import WARNINGS, Block, count_tokens
from .assets import AssetWriter, SavedPicture

if TYPE_CHECKING:
    from .epub import Chapters

log = logging.getLogger(__name__)

_LONG_LIST = 2000  # characters; a longer list may be cut between two items, so that it can be split into topics


# -- where blocks begin and end

_DISPLAY = re.compile(r"(?<![\\$])(?:\\\\)*\$\$(?!\$)")  # $$, but neither \$$ nor $$$
_CODE = r"(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
_CODE_SPAN = re.compile(_CODE, re.S)
_WRAPPER = re.compile(
    r"(?:(?:</?(?:div|section|span|article|aside|nav|main|header|footer|center|html|body|figure|figcaption)\b[^>]*>|<!--\s*-->)\s*)+", re.I
)
_TABLE_START = re.compile(r"(?:<(?:div|section|figure|center|html|body)\b[^>]*>\s*)*<table\b", re.I)
_TABLE_TAG = re.compile(r"<(/?)table\b", re.I)
_UNCLOSED = re.compile(r"<(pre|script|style|textarea|table)(?![\w-])(?!.*</\1\b)|<!--(?!.*-->)", re.I | re.S)


def _line(state: StateBlock, n: int) -> str:
    return state.src[state.bMarks[n] + state.tShift[n] : state.eMarks[n]]


def _take(state: StateBlock, kind: str, first: int, last: int) -> bool:
    state.line = last + 1
    state.push(kind, "", 0).map = [first, state.line]
    return True


def _front_matter(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """Settings between two lines of ---, which many programs write at the top. Markdown would see a heading in them."""
    if start or silent or end < 3 or _line(state, 0).rstrip() != "---" or not re.match(r"[\w-]+\s*:", _line(state, 1)):
        return False
    last = next((n for n in range(2, end) if _line(state, n).rstrip() in ("---", "...")), None)
    return last is not None and _take(state, "front_matter", 0, last)


def _wrapper(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """A line that only opens or closes HTML elements without a meaning of their own."""
    line = _line(state, start)
    if state.is_code_block(start) or not _WRAPPER.fullmatch(line) or "image placeholder" in line:
        return False
    if silent:
        return not re.match(r"</?span\b", line, re.I)  # may stand in the middle of a paragraph
    if "<figure" in line and any("<img" in text for text in takewhile(str.strip, (_line(state, n) for n in range(start, end)))):
        return False  # a picture and its caption, which stay together
    return _take(state, "wrapper", start, start)


def _formula(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """From a line that begins with $$ to the one with the next $$, and whatever follows there, say, the number (2)."""
    if state.is_code_block(start) or not re.match(r"\$\$(?!\$)", _line(state, start)):
        return False
    if silent and len(_DISPLAY.findall(state.src[state.bMarks[state.line] : state.bMarks[start]])) % 2:
        return False  # this one closes a formula that began in the middle of a line
    last = formula_end(lambda n: _line(state, n), start, end)
    return last is not None and (silent or _take(state, "formula", start, last))


def formula_end(line: Callable[[int], str], start: int, end: int) -> int | None:
    """The line that closes the formula which line ``start`` opens with $$; None if there isn't one before ``end``.

    Empty lines are accepted around a formula and within \\begin ... \\end or { ... }, but nowhere else. So a $$ that
    was forgotten costs one paragraph and not the rest of the book.
    """
    body = line(start)[2:]
    if _DISPLAY.search(body):
        return start
    spaced = False  # an empty line follows the opening $$
    for n in range(start + 1, end):
        text = line(n)
        if marks := _DISPLAY.findall(text):
            return n if len(marks) % 2 else None  # two of them are a formula of their own
        if text.strip():
            body += "\n" + text
        elif not body.strip():
            spaced = True
        else:
            after = next((k for k in range(n + 1, end) if line(k).strip()), None)
            if after is None or _is_prose(body.strip()):
                return None
            if _is_open(body):
                if _is_prose(line(after)):
                    return None
            elif not line(after).startswith("$$") or _opens(line, after, end) and not (spaced and re.search(r"[\\=^_]", body)):
                return None
    return None


def _is_open(latex: str) -> bool:
    braces = [len(re.findall(rf"(?<!\\){b}", latex)) for b in ("{", "}")]
    return latex.count(r"\begin{") > latex.count(r"\end{") or braces[0] > braces[1]


def _opens(line: Callable[[int], str], n: int, end: int) -> bool:
    """Whether the $$ at the beginning of line ``n`` looks like the first one of a formula: the next one is near."""
    if _DISPLAY.search(line(n)[2:]):
        return True
    for k in range(n + 1, end):
        if not line(k).strip():
            break
        if _DISPLAY.search(line(k)):
            return True
    return False


def _is_prose(text: str) -> bool:
    """Whether this can hardly be LaTeX: another block begins, there is a formula in it, or it is only words."""
    if re.match(r"#{1,6}\s|```|~~~|!\[|</?\w", text) or re.search(r"(?<![\\$])\$(?!\$)", text):
        return True
    words = re.findall(r"[^\W\d_]{2,}", text)
    return not re.search(r"[\\&=^_{}]", text) and (len(words) > 2 or bool(re.search(r"[\u3040-\u9fff\uac00-\ud7af]{4}", text)))


def _html_table(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """Up to the </table> that belongs to it, across empty lines and tables inside."""
    if state.is_code_block(start) or not _TABLE_START.match(_line(state, start)):
        return False
    depth = 0
    for n in range(start, end):
        depth += sum(-1 if closing else 1 for closing in _TABLE_TAG.findall(_line(state, n)))
        if depth <= 0:
            return silent or _take(state, "html_table", start, n)
    return False


def _pipe_table(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """Markdown takes every line up to the next empty one for a row, also a caption or a source given right below."""
    if _line(state, start).startswith("|"):
        end = next((n for n in range(start, end) if not _line(state, n).startswith("|")), end)
    return table(state, start, end, silent)


def _make_parser(scanned: bool = False) -> MarkdownIt:
    md = MarkdownIt("commonmark", {"maxNesting": 50}).enable("table")
    md.disable(["inline", "reference"])  # only blocks are of interest; definitions of links would vanish without a trace
    if scanned:
        md.disable(["code", "lheading"])
    md.block.ruler.at("table", _pipe_table, {"alt": ["paragraph"]})
    rules = {"front_matter": _front_matter, "wrapper": _wrapper, "formula": _formula, "html_table": _html_table}
    for name, rule in rules.items():
        md.block.ruler.before("table", name, rule, {"alt": ["paragraph", "blockquote", "list"]})
    return md


_MARKDOWN, _SCANNED = _make_parser(), _make_parser(scanned=True)

_KINDS = {  # anything else is text
    "heading_open": "heading", "bullet_list_open": "list", "ordered_list_open": "list", "table_open": "table", "html_table": "table",
    "formula": "formula", "fence": "code", "code_block": "code", "front_matter": "code", "html_block": "html", "wrapper": "wrapper",
}  # fmt: skip


@dataclass(frozen=True)
class _Element:
    """Lines that belong together. ``kind``: of the block, or "html", or "wrapper" for lines without any content."""

    kind: str
    first: int  # counted from 1
    last: int
    found: str  # these lines
    text: str  # what is shown of them
    level: int = 0  # of a heading
    literal: bool = False  # there is code in it, so white space counts
    warning: str = ""
    caption: str = ""  # of a table


def _elements(text: str, md: MarkdownIt) -> Iterator[_Element]:
    """Pandoc writes the caption of a table above or below it, between <figcaption> and </figcaption>. Here both are one."""
    lines = text.split("\n")
    found = [*_parse(lines, md)]
    n = 0
    while n < len(found):
        first = n + (found[n].kind == "table")  # where the caption begins, if there is one
        last = _caption_end(found, first)
        table = n if first > n else last + 1 if last else None
        if last and table < len(found) and found[table].kind == "table":
            caption, end = _plain(" ".join(e.found for e in found[first : last + 1])), max(last, table)
            whole = "\n".join(lines[found[n].first - 1 : found[end].last])
            yield replace(found[table], first=found[n].first, last=found[end].last, found=whole, caption=caption)
            n = end + 1
        else:
            yield found[n]
            n += 1


def _caption_end(found: list[_Element], n: int) -> int | None:
    """If element ``n`` begins a caption with nothing but text in it: the element with which it ends."""
    if n < len(found) and re.match(r"\s*<figcaption\b", found[n].found, re.I):
        for k in range(n, min(n + 9, len(found))):
            if found[k].kind not in ("wrapper", "html", "text") or _PICTURE.search(found[k].found):
                break
            if "</figcaption" in found[k].found.lower():
                return k
    return None


def _plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", "", text)).split())


def _parse(lines: list[str], md: MarkdownIt) -> Iterator[_Element]:
    tokens = md.parse("\n".join(lines))
    tops = [n for n, t in enumerate(tokens) if t.level == 0 and t.nesting >= 0]
    for n, end in zip(tops, [*tops[1:], len(tokens)]):
        t, inside = tokens[n], tokens[n + 1 : end]
        starts = _cuts(lines, t.map[0] + 1, inside) if t.type.endswith("list_open") else [t.map[0] + 1]
        for first, last in zip(starts, [*(s - 1 for s in starts[1:]), t.map[1]]):
            while last > first and not lines[last - 1].strip():
                last -= 1
            yield _element(t, inside, first, last, lines[first - 1 : last])


def _cuts(lines: list[str], first: int, inside: list) -> list[int]:
    """Where the parts of a list begin. It is one block, but a long one is cut where an empty line comes before an item."""
    starts = [first]
    for item in inside:
        if item.type == "list_item_open" and item.level == 1 and item.map[0] and not lines[item.map[0] - 1].strip():
            if sum(map(len, lines[starts[-1] - 1 : item.map[0]])) > _LONG_LIST:
                starts.append(item.map[0] + 1)
    return starts


def _element(t, inside: list, first: int, last: int, lines: list[str]) -> _Element:
    kind, found = _KINDS.get(t.type, "text"), "\n".join(lines)
    text, level, warning = found.strip(), 0, ""
    if kind == "heading" and "\n" in inside[0].content:
        kind = "text"  # a whole paragraph with a line below it
    elif kind == "heading":
        text, level = inside[0].content, int(t.tag[1:])
        kind = kind if text else "wrapper"
    elif t.type == "fence":
        closing = re.fullmatch(r"\s*(`{3,}|~{3,})\s*", lines[-1]) if len(lines) > 1 else None
        if not closing or not closing[1].startswith(t.markup):
            text, warning = _fenced(t.content, t.info.strip()), "unclosed_code"
    elif t.type == "code_block":  # indented; that means something else below a list
        text = _fenced(t.content)
    elif t.type == "front_matter":
        text = _fenced("\n".join(lines[1:-1]), "yaml")
    elif kind == "text" and all(line.lstrip().startswith("|") for line in lines):
        kind = "table"  # the rest of one, without its first lines
    elif kind == "html" and _UNCLOSED.search(found):
        warning = "unclosed_html"
    if kind in ("text", "list", "html") and len(_DISPLAY.findall(_CODE_SPAN.sub("", found))) % 2:
        warning = "unclosed_formula"
    literal = kind in ("text", "list") and any(i.type in ("fence", "code_block") and first <= i.map[0] + 1 <= last for i in inside)
    return _Element(kind, first, last, found, text, level, literal, warning)


def _fenced(code: str, language: str = "") -> str:
    ticks = "`" * max(3, 1 + max(map(len, re.findall("`+", code)), default=0))
    return "{0}{1}\n{2}\n{0}".format(ticks, language, code.strip("\n"))


# -- pictures

Load = Callable[[str], "SavedPicture | None"]  # link -> the picture; None = too small to matter, it is left out

_PICTURE = re.compile(
    _CODE  # stays as it is
    + r"|!\[(?P<alt>(?:\\.|\[[^\[\]]*\]|[^\\\[\]])*)\]"
    r"""\(\s*(?:<(?P<quoted>[^<>\n]*)>|(?P<link>(?:\\.|\([^\s()]*\)|[^\s()\\])+))(?:\s+(?:"[^"]*"|'[^']*'|\([^()]*\)))?\s*\)(?:\{[^{}\n]*\})?"""
    r"""|<img\b(?P<attributes>(?:[^<>"']|"[^"]*"|'[^']*')*)>"""
    r"""|<span class="image placeholder"[^<>]*>(?P<lost>.*?)</span>""",  # pandoc didn't find the file
    re.S | re.I,
)
_ATTRIBUTE = re.compile(r"""\b(src|alt)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""", re.I)
_FIGCAPTION = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption>", re.S | re.I)
_AROUND = re.compile(r"</?(?:figure|picture|source|p|a|center|div|span|br)\b[^>]*>", re.I)
_ANCHOR = re.compile(rf"{_CODE}|</?span\b[^>]*>|<a\s+(?:id|name)=[^>]*>\s*</a>|<\?[^>]*\?>", re.S | re.I)
_ON_THE_WEB = re.compile(r"(?:https?:)?//", re.I)


def _shown(m: re.Match) -> tuple[str, str]:
    """Link and description of a picture."""
    if m["attributes"] is not None:
        found = {name.lower(): html.unescape(a or b or c) for name, a, b, c in _ATTRIBUTE.findall(m["attributes"])}
        return found.get("src", ""), " ".join(found.get("alt", "").split())
    return m["quoted"] or m["link"] or "", m["alt"] if m["lost"] is None else m["lost"]


def picture_names(text: str) -> Counter[str]:
    """The files of the pictures in Markdown or HTML, without their folders; also of those pandoc didn't find."""
    links = Counter()
    for m in _PICTURE.finditer(text):
        lost = re.search(r'original-image-src="([^"]*)"', m[0]) if m["lost"] is not None else None
        if link := lost[1] if lost else _shown(m)[0]:
            links[unquote(link).rsplit("/", 1)[-1]] += 1
    return links


def _alone(text: str) -> list[tuple[str, str]]:
    """Link and caption of every picture, if the text consists of nothing else, like a <figure> of pandoc."""
    captions = [_plain(c) for c in _FIGCAPTION.findall(text)]
    rest = _FIGCAPTION.sub("", text)
    found = [_shown(m) for m in _PICTURE.finditer(rest) if not m["ticks"]]
    if not found or _AROUND.sub("", _PICTURE.sub(lambda m: m[0] if m["ticks"] else "", rest)).strip():
        return []
    if any(captions):
        found[-1] = (found[-1][0], " ".join(captions))
    return found


def picture_block(pic: SavedPicture | None, caption: str, page: int | None = None) -> Block | None:
    if pic is None:
        return None
    source, warning = Source("picture", "", caption, pic.digest), "" if pic.asset else "missing_picture"
    return Block("picture", "", caption=caption, asset=pic.asset or None, image=pic.image, page=page, source=source, warning=warning)


def _picture_blocks(found: list[tuple[str, str]], load: Load) -> list[Block]:
    out = []
    for link, caption in found:
        if _ON_THE_WEB.match(link):
            out.append(Block("text", f"![{caption}]({link})", warning="missing_picture"))
        elif block := picture_block(load(link), caption):
            out.append(block)
    return out


def _with_links(text: str, load: Load, as_html: bool) -> tuple[str, str, bool]:
    """The text with links to the stored pictures, the checksum of these pictures, and whether one is missing."""
    digests, missing = [], False

    def link(m: re.Match) -> str:
        nonlocal missing
        if m["ticks"]:
            return m[0]
        src, alt = _shown(m)
        if _ON_THE_WEB.match(src):
            missing = True
            return m[0]
        pic = load(src)
        if pic is None:
            return ""
        if not pic.asset:
            missing = True
            return f"[Figure: {alt or 'figure'}]"
        digests.append(pic.digest)
        return f'<img src="{pic.asset}" alt="{html.escape(alt)}">' if as_html else f"![{alt}]({pic.asset})"

    text = _PICTURE.sub(link, text)
    return text, digests[0] if len(digests) == 1 else digest(*digests) if any(digests) else "", missing


# -- blocks


def _without_anchors(text: str) -> str:
    """<span> and the like: only names for links to this place, page marks and styles."""
    return _ANCHOR.sub(lambda m: m[0] if m["ticks"] else "", text)


def _blocks(e: _Element, load: Load, anchors: bool = True) -> list[Block]:
    """Usually one. Pictures that stand alone are blocks of their own, so that they can be described.
    ``anchors``: whether they stay in the text."""
    if e.kind in ("formula", "code"):
        return [Block(e.kind, e.text, warning=e.warning)]
    if e.kind == "heading":
        title = " ".join(_without_anchors(_PICTURE.sub(lambda m: m[0] if m["ticks"] else _shown(m)[1], e.text)).split())
        shown = [_shown(m) for m in _PICTURE.finditer(e.text) if not m["ticks"]]
        return [Block("heading", title, level=e.level)] * bool(title) + _picture_blocks(shown, load)
    if e.kind in ("text", "html") and (shown := _alone(e.text)):
        return _picture_blocks(shown, load)
    text, checksum, missing = _with_links(e.text, load, e.kind == "html" or e.kind == "table" and e.text.startswith("<"))
    text = text if anchors else _without_anchors(text).strip()
    if not text.strip():
        return []
    kind = ("table" if "<table" in text.lower() else "text") if e.kind == "html" else e.kind
    block = Block(kind, text, caption=e.caption, warning=e.warning or ("missing_picture" if missing else ""))
    block.source = replace(block.source, picture=checksum)
    if e.literal:
        block.md, block.tokens = text, count_tokens(text)
    return [block]


def blocks_from_markdown(
    text: str, media_root: Path, assets: AssetWriter, artifact: str = "", chapters: Chapters | None = None, scanned: bool = False
) -> list[Block]:
    """``artifact``: the name of this text, to say where in it each block stands. ``chapters``: if pandoc made the text
    from an EPUB. ``scanned``: if an OCR engine wrote it; then indented or underlined lines only show the page's layout."""
    blocks: list[Block] = []
    for e in _elements(text.replace("\r\n", "\n").replace("\r", "\n"), _SCANNED if scanned else _MARKDOWN):
        if e.kind == "wrapper":
            if chapters is not None:
                chapters.pass_by(e.found)
            continue
        place = Location(artifact=artifact, lines=(e.first, e.last), derived=chapters is not None)
        places = (place,) if chapters is None else chapters.places(place, e.found)
        for b in _blocks(e, lambda link: assets.add_link(media_root, link), anchors=chapters is None):
            b.source, b.page = replace(b.source, text=e.found, locations=places), places[0].page
            if b.warning:
                log.warning("%s, line %d: %s", artifact or "The text", e.first, WARNINGS[b.warning])
            blocks.append(b)
    return blocks


def topic_blocks(text: str, first_line: int = 1) -> list[Block]:
    """The blocks of a topic file, or a part of one, with the marks render/markdown.py uses for descriptions of pictures
    and captions of tables. ``first_line``: the number of its first line. Links stay as they are, no file is opened."""
    blocks: list[Block] = []
    end = 0  # the last line of the block before
    for e in _elements(text, _MARKDOWN):
        if e.kind == "wrapper":
            continue
        before = blocks[-1] if blocks and e.first == end + 1 else None
        if before and before.kind == "picture" and not before.description and e.found.startswith("> "):
            before.description = e.found[2:]
        elif before and before.kind == "table" and not before.caption and re.fullmatch(r"\*[^\n]+\*", e.found):
            before.caption = e.found[1:-1]
        else:
            new = _blocks(e, lambda link: SavedPicture(link, None))
            b = new[0] if len(new) == 1 else Block("text", e.text)
            b.source = Source(b.kind, e.found, b.caption, locations=(Location(lines=(e.first + first_line - 1, e.last + first_line - 1)),))
            blocks.append(b)
            before, end = None, e.last
        if before:
            lines = (before.source.locations[0].lines[0], e.last + first_line - 1)
            before.refresh()
            before.source = replace(before.source, text=f"{before.source.text}\n{e.found}", caption=before.caption, locations=(Location(lines=lines),))
            end = e.last
    return blocks
