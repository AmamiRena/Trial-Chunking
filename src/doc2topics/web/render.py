"""Topic Markdown -> HTML that is safe to insert into the page (formulas become MathML).

Topic text comes from arbitrary books, so nothing from it may reach the page as live HTML:
raw tags go through a short allowlist, and MathML is serialised here with its text escaped.
"""

from __future__ import annotations

import re
from html import escape, unescape
from html.parser import HTMLParser
from urllib.parse import quote
from xml.etree.ElementTree import tostring

from latex2mathml.converter import convert_to_element
from markdown_it import MarkdownIt

from ..ingest.markdown import formula_end

_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
_INLINE_MATH = re.compile(r"\$(?!\s)((?:\\.|[^$\\])+?)(?<!\s)\$(?!\d)", re.S)  # pandoc's rule: "$5 to $10" is money

# what pandoc writes as HTML when Markdown can't express it; div/span only carry ids and are dropped
_ALLOWED_TAGS = {
    "table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "colgroup", "col", "figure", "figcaption",
    "p", "br", "hr", "ul", "ol", "li", "dl", "dt", "dd", "blockquote", "pre", "code",
    "em", "strong", "b", "i", "u", "s", "del", "sub", "sup", "small", "img",
}  # fmt: skip
_ALLOWED_ATTRS = {"colspan", "rowspan", "alt", "src"}


def math_html(latex: str, display: str) -> str:
    try:
        root = convert_to_element(latex, display=display)
        for el in root.iter():  # the library writes "&#x02211;" as literal text
            el.text = unescape(el.text) if el.text else el.text
            el.tail = unescape(el.tail) if el.tail else el.tail
        return tostring(root, encoding="unicode")
    except Exception:  # garbled formula: show its source instead
        return f'<code class="tex-source">{escape(latex)}</code>'


class _Sanitizer(HTMLParser):
    def __init__(self, asset_base: str):
        super().__init__(convert_charrefs=True)
        self.asset_base = asset_base
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag not in _ALLOWED_TAGS:
            return
        kept = []
        for name, value in attrs:
            if name not in _ALLOWED_ATTRS or value is None:
                continue
            if name == "src":
                value = _asset_url(value, self.asset_base)
            kept.append(f' {name}="{escape(value)}"')
        self.out.append(f"<{tag}{''.join(kept)}>")

    def handle_endtag(self, tag):
        if tag in _ALLOWED_TAGS:
            self.out.append(f"</{tag}>")

    def handle_data(self, data):
        self.out.append(escape(data))


def _sanitize(html: str, asset_base: str) -> str:
    parser = _Sanitizer(asset_base)
    parser.feed(html)
    parser.close()
    return "".join(parser.out)


def _asset_url(src: str, asset_base: str) -> str:
    """Only the document's own pictures are loaded; anything else resolves to nothing."""
    return f"{asset_base}/{quote(src.removeprefix('assets/'), safe='%')}" if src.startswith("assets/") else ""


def _math_block(state, start_line: int, end_line: int, silent: bool) -> bool:
    pos = state.bMarks[start_line] + state.tShift[start_line]
    if not state.src.startswith("$$", pos):
        return False
    last = formula_end(lambda n: state.src[state.bMarks[n] + state.tShift[n] : state.eMarks[n]], start_line, end_line)
    if last is None:
        return False
    content, _, after = state.src[pos + 2 : state.eMarks[last]].partition("$$")
    if after.strip():  # text follows on the same line: leave it to the inline rule
        return False
    if not silent:
        token = state.push("math_block", "math", 0)
        token.block = True
        token.content = content.strip()
        token.map = [start_line, last + 1]
        state.line = last + 1
    return True


def _math_inline(state, silent: bool) -> bool:
    if state.src[state.pos] != "$":
        return False
    display = state.src.startswith("$$", state.pos)
    if display:
        close = state.src.find("$$", state.pos + 2)
        if close < 0:
            return False
        content, end = state.src[state.pos + 2 : close], close + 2
    else:
        m = _INLINE_MATH.match(state.src, state.pos)
        if not m:
            return False
        content, end = m.group(1), m.end()
    if not silent:
        token = state.push("math_inline", "math", 0)
        token.content = content.strip()
        token.meta = {"display": "block" if display else "inline"}
    state.pos = end
    return True


def _make_parser() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    md.block.ruler.before("fence", "math_block", _math_block, {"alt": ["paragraph", "blockquote", "list"]})
    md.inline.ruler.before("escape", "math_inline", _math_inline)

    def image(self, tokens, idx, options, env):
        token = tokens[idx]
        token.attrSet("src", _asset_url(str(token.attrGet("src") or ""), env["asset_base"]))
        return self.image(tokens, idx, options, env)

    def raw_html(self, tokens, idx, options, env):
        return _sanitize(tokens[idx].content, env["asset_base"])

    def link_open(self, tokens, idx, options, env):
        tokens[idx].attrSet("target", "_blank")
        tokens[idx].attrSet("rel", "noopener noreferrer")
        return self.renderToken(tokens, idx, options, env)

    md.add_render_rule("image", image)
    md.add_render_rule("html_block", raw_html)
    md.add_render_rule("html_inline", raw_html)
    md.add_render_rule("link_open", link_open)
    md.add_render_rule("table_open", lambda self, *_: '<div class="table-scroll"><table>\n')
    md.add_render_rule("table_close", lambda self, *_: "</table></div>\n")
    md.add_render_rule(
        "math_block", lambda self, tokens, idx, *_: f'<div class="formula">{math_html(tokens[idx].content, "block")}</div>\n'
    )
    md.add_render_rule(
        "math_inline", lambda self, tokens, idx, *_: math_html(tokens[idx].content, tokens[idx].meta["display"])
    )
    return md


_MD = _make_parser()


def topic_html(markdown: str, asset_base: str) -> str:
    return _MD.render(_FRONT_MATTER.sub("", markdown, count=1), {"asset_base": asset_base})
