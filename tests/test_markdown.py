"""Markdown becomes blocks: every line ends up in exactly one of them, and each one knows its lines."""

import base64
import io
import re
from collections import Counter

import pytest
from PIL import Image

from doc2topics.ingest.assets import AssetWriter
from doc2topics.ingest.epub import Chapters
from doc2topics.ingest.markdown import blocks_from_markdown, topic_blocks


def png(color: int = 0) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (80, 60), (color, 0, 0)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def read(tmp_path):
    """Reads Markdown that stands in a folder with the pictures "a.png" and "b c.png"."""
    (tmp_path / "a.png").write_bytes(png(1))
    (tmp_path / "b c.png").write_bytes(png(2))

    def run(text: str, **more):
        blocks = blocks_from_markdown(text, tmp_path, AssetWriter(tmp_path / "out"), "book.md", **more)
        lines = text.replace("\r\n", "\n").split("\n")
        assert all(b.source.text == "\n".join(lines[slice(b.source.locations[0].lines[0] - 1, b.source.locations[0].lines[1])]) for b in blocks)
        seen = Counter(n for first, last in {b.source.locations[0].lines for b in blocks} for n in range(first, last + 1))
        lost = [line for n, line in enumerate(lines, 1) if not seen[n] and re.sub(r"<[^>]*>|^#+$", "", line).strip()]
        assert lost == [] and max(seen.values()) == 1  # no line is missing, and none is in two places
        return blocks

    return run


def shape(blocks) -> list[tuple]:
    return [(b.kind, b.level or None, b.source.locations[0].lines) for b in blocks]


# -- headings, text and lists

BOOK = """\
## Duration
It says how much a price moves
when the yield does.
### Modified duration ###
- in years
  1. weighted
  2. discounted

  still the first item
- in percent
#### Example
> A bond of $98 to $102.
> - quoted
***
Convexity
---------
| a | b |
|---|---|
| 1 | 2 |
Source: own data."""


def test_blocks_need_no_empty_lines_between_them(read):
    blocks = read(BOOK)
    assert shape(blocks) == [
        ("heading", 2, (1, 1)), ("text", None, (2, 3)), ("heading", 3, (4, 4)), ("list", None, (5, 10)), ("heading", 4, (11, 11)),
        ("text", None, (12, 13)), ("text", None, (14, 14)), ("heading", 2, (15, 16)), ("table", None, (17, 19)), ("text", None, (20, 20)),
    ]  # fmt: skip
    assert [b.md for b in blocks if b.kind == "heading"] == ["Duration", "Modified duration", "Example", "Convexity"]
    assert blocks[3].md == "\n".join(BOOK.split("\n")[4:10]) and not any(b.warning for b in blocks)
    assert shape(read(BOOK.replace("\n", "\r\n"))) == shape(blocks)


@pytest.mark.parametrize("text, expected", [
    ("# <a id='x'></a>The **price** of $x$ [see](#y) #", ["The **price** of $x$ [see](#y)"]),  # only what can't be seen goes
    ("#hashtag, no heading", []),
    ("Two lines\nabove a rule\n---\nText", []),  # a paragraph; nobody writes a heading like that
    ("#\n\nText", []),
])  # fmt: skip
def test_what_is_a_heading(read, text, expected):
    assert [b.md for b in read(text) if b.kind == "heading"] == expected


def test_a_long_list_can_be_cut_between_its_items(read):
    items = [f"{n}. " + f"Reason {n} why the price falls. " * 12 for n in range(1, 13)]
    long = read("\n\n".join(items))
    assert len(long) > 1 and {b.kind for b in long} == {"list"} and max(len(b.md) for b in long) < 3000
    assert len(read("\n".join(items))) == 1  # there an author wanted it to be read in one go


def test_settings_at_the_top_are_no_heading(read):
    settings, heading = read("---\ntitle: Bonds\ntags: [a, b]\n---\n# Bonds")
    assert (settings.kind, settings.md) == ("code", "```yaml\ntitle: Bonds\ntags: [a, b]\n```") and heading.md == "Bonds"


# -- code and formulas

CODE = """\
# no heading
price = "$98 to $102"
$$
x = 1

$$x=1$$ (2)
| a | b |
<table>
\\begin{aligned}"""


@pytest.mark.parametrize("fence", ["```", "~~~~", "```python"])
def test_code_stays_as_it_is(read, fence):
    code = f"{fence}\n{CODE}\n{fence.removesuffix('python')}"
    before, block, after = read(f"Before.\n{code}\n## After")
    assert (block.kind, block.md, block.warning) == ("code", code, "") and (before.kind, after.kind) == ("text", "heading")


def test_code_in_a_list_or_without_a_fence_stays_as_it_is(read):
    listed = "1. Run\n\n   ```\n   a  =  1   # two spaces\n   $$\n   ```\n2. Look"
    assert [(b.kind, b.md, b.warning) for b in read(listed)] == [("list", listed, "")]
    assert [(b.kind, b.md) for b in read("Text.\n\n    # indented\n    x  =  1\n\nText.")][1] == ("code", "```\n# indented\nx  =  1\n```")


@pytest.mark.parametrize("formula", [
    "$$x=1$$ (2)",
    "$$\nx = 1\n$$ (2)",
    "$$x = \\{ 1 \\}\n+ 2$$",
    "$$\n\nx = 1\n\n$$",
    "$$\n\\begin{aligned}\na &= b \\\\\n\nc &= d\n\\end{aligned}\n$$",
    "$$\\text{costs \\$5}$$",
])  # fmt: skip
def test_formulas_end_where_they_are_closed(read, formula):
    for between in ("\n", "\n\n"):
        blocks = read(f"The price{between}{formula}{between}It costs $98 to $102, or \\$\\$.{between}{formula}")
        assert [(b.kind, b.md, b.warning) for b in blocks] == [
            ("text", "The price", ""), ("formula", formula, ""), ("text", "It costs $98 to $102, or \\$\\$.", ""), ("formula", formula, ""),
        ]  # fmt: skip


REST = "The price falls when the yield rises.\n\n## Next\n\n$$\ny = 2\n$$\n\nThe end."


@pytest.mark.parametrize("text, warning, kinds", [
    (f"$$\nx = 1\n\n{REST}", "unclosed_formula", ["text", "text", "heading", "formula", "text"]),  # costs one paragraph, not the book
    (f"$$\nx = 1\n{REST}", "unclosed_formula", ["text", "heading", "formula", "text"]),
    (f"The price is $$x = 1\n\n{REST}", "unclosed_formula", ["text", "text", "heading", "formula", "text"]),
    (f"x = 1\n$$\n\n{REST}", "unclosed_formula", ["text", "text", "heading", "formula", "text"]),
    (f"{REST}\n\n```\nx = 1\n\n# no heading", "unclosed_code", ["text", "heading", "formula", "text", "code"]),
    (f"{REST}\n\n<table><tr><td>1</td></tr>", "unclosed_html", ["text", "heading", "formula", "text", "table"]),
])  # fmt: skip
def test_what_isnt_closed_gets_a_warning(read, caplog, text, warning, kinds):
    blocks = read(text)
    assert [b.kind for b in blocks] == kinds
    assert [b.warning for b in blocks if b.warning] == [warning] and "book.md, line" in caplog.text
    assert "x = 1" in "\n".join(b.md for b in blocks) or warning == "unclosed_html"  # its text is still there


# -- tables


def test_pipe_tables_keep_their_cells(read):
    text = "| P \\| L | b  |\n|:---|----:|\n| `x \\| y` |  |\n| 1 |  $a$ |"
    (table,) = read(text)
    assert table.md == "| P \\| L | b |\n| :--- | ---: |\n| `x \\| y` |  |\n| 1 | $a$ |" and table.source.text == text
    assert [b.kind for b in read("| only | rows |\n| of | a table |")] == ["table"]


def test_html_tables_stay_whole(read):
    table = '<div class="t">\n<table>\n<tr><td rowspan="2">A</td><td>\n\n<table><tr><td>inside</td></tr></table>\n\n</td></tr>\n<tr><td><img src="a.png" alt="Curve"/></td></tr>\n</table>\n</div>'
    before, block, after = read(f"Before.\n{table}\nAfter.")
    assert block.kind == "table" and block.source.text in table and [before.md, after.md] == ["Before.", "After."]
    assert 'rowspan="2"' in block.md and "inside" in block.md and '<img src="assets/fig-0001.png" alt="Curve">' in block.md
    assert not block.warning and block.source.picture


# -- pictures


@pytest.mark.parametrize("text, caption", [
    ("![The yield curve](a.png)", "The yield curve"),
    ('![The [yield] curve](<a.png> "A title"){width=50%}', "The [yield] curve"),
    ('<p align="center"><img src=\'a.png\' width="50%" alt="The yield curve"></p>', "The yield curve"),
    ('<figure>\n<img src="a.png" alt="x" />\n<figcaption aria-hidden="true"><strong>Figure 1</strong>: Price &amp; yield</figcaption>\n</figure>', "Figure 1: Price & yield"),
    ("[![linked](a.png)](https://example.com)", None),  # a text with a picture in it
])  # fmt: skip
def test_pictures_are_stored(read, tmp_path, text, caption):
    (b,) = read(text)
    assert (tmp_path / "out/assets/fig-0001.png").exists() and not b.warning
    if caption is None:
        assert (b.kind, b.md) == ("text", "[![linked](assets/fig-0001.png)](https://example.com)")
    else:
        assert (b.kind, b.caption, b.asset) == ("picture", caption, "assets/fig-0001.png")
    assert re.fullmatch("[0-9a-f]{64}", b.source.picture)  # of the original file


def test_pictures_in_a_row_and_in_the_middle_of_a_text(read, tmp_path):
    data = f"data:image/png;base64,{base64.b64encode(png(3)).decode()}"
    text = f"![A](a.png)\n![B](b%20c.png)\n\nThe curve ![C](a.png) rises, `![no](a.png)`.\n\n![D]({data})\n\n- ![E](a.png) one\n\n| ![F](a.png) |\n|---|"
    blocks = read(text)
    assert [(b.kind, b.caption) for b in blocks] == [("picture", "A"), ("picture", "B"), ("text", ""), ("picture", "D"), ("list", ""), ("table", "")]
    assert "![C](assets/fig-" in blocks[2].md and "`![no](a.png)`" in blocks[2].md
    links = re.findall(r"assets/[\w.-]+", "\n".join(b.md for b in blocks))
    assert len(links) == 6 and all((tmp_path / "out" / link).stat().st_size for link in links)


@pytest.mark.parametrize("text, kind, shown", [
    ("![Gone](gone.png)", "picture", "[Figure: Gone]"),
    ("![](notes.txt)", "picture", "[Figure: figure]"),  # there, but no picture
    ("The curve ![Gone](gone.png) rises.", "text", "The curve [Figure: Gone] rises."),
    ('<span class="image placeholder" original-image-src="x.png" original-image-title="">Gone</span>', "picture", "[Figure: Gone]"),
    ("![Logo](https://example.com/a.png)", "text", "![Logo](https://example.com/a.png)"),  # nothing is fetched; the link stays
])  # fmt: skip
def test_missing_pictures_are_reported(read, tmp_path, text, kind, shown):
    (tmp_path / "notes.txt").write_text("no picture")
    before, b, after = read(f"Before.\n\n{text}\n\nAfter.")
    assert (b.kind, b.md, b.warning, b.asset) == (kind, shown, "missing_picture", None)
    assert not (tmp_path / "out/assets").exists() or not any((tmp_path / "out/assets").iterdir())


# -- what pandoc makes of an EPUB

PANDOC = """\
<span id="ch1.xhtml"></span>

<div id="ch1.xhtml#intro" class="section">

# <span id="ch1.xhtml#p7" class="pagebreak" title="7"></span>Chapter 1

<span id="ch1.xhtml#para1"></span>The price <span class="x">falls</span>.<?note?> The next page<span id="ch1.xhtml#p8" class="pagebreak" title="8"></span> begins.

<div class="section">

<span id="ch1.xhtml#yield"></span>

## Yield

<figure>
<figcaption>

<span><a href="#x"><strong>TABLE 1.1</strong></a></span> S&amp;P ratings

</figcaption>

| a | b |
|---|---|
| 1 | 2 |

*Source:* own data.

</figure>

</div>

</div>

<span id="ch2.xhtml"></span>

<span epub:type="pagebreak" title="xii"></span>

Preface. <span class="pagebreak" title="xiii"></span>More.

<span id="ch2.xhtml#p9" class="pagebreak"></span>

The last page.<span id="ch2.xhtml#p10" class="pagebreak"></span>"""


def test_chapters_and_printed_pages_of_an_epub(read):
    blocks = read(PANDOC, chapters=Chapters())
    assert [(b.kind, b.md, b.pages, b.source.locations[0].chapter) for b in blocks] == [
        ("heading", "Chapter 1", [7], "ch1.xhtml#intro"),
        ("text", "The price falls. The next page begins.", [7, 8], "ch1.xhtml#intro"),
        ("heading", "Yield", [8], "ch1.xhtml#yield"),
        ("table", "| a | b |\n| --- | --- |\n| 1 | 2 |", [8], "ch1.xhtml#yield"),
        ("text", "*Source:* own data.", [8], "ch1.xhtml#yield"),
        ("text", "Preface. More.", [], "ch2.xhtml"),  # Roman numbers aren't given: 12 would be another page
        ("text", "The last page.", [9], "ch2.xhtml"),
    ]
    assert blocks[3].caption == "TABLE 1.1 S&P ratings" and blocks[3].source.text.startswith("<figcaption>")
    first, second = blocks[1].source.locations
    data = blocks[1].source.text.encode()
    assert data[slice(*first.part)].endswith(b"The next page") and data[slice(*second.part)].endswith(b"begins.")
    assert all(loc.derived for b in blocks for loc in b.source.locations)  # these lines aren't the EPUB's


def test_a_caption_below_its_table_or_without_one(read):
    caption = "<figcaption>\n\nTable 2: Yields\n\n</figcaption>"
    below = read(f"<figure>\n\n| a |\n|---|\n\n{caption}\n\n</figure>\n\nText.", chapters=Chapters())
    assert [(b.kind, b.caption) for b in below] == [("table", "Table 2: Yields"), ("text", "")]
    alone = read(f"<figure>\n\n{caption}\n\nText.\n\n</figure>", chapters=Chapters())
    assert [(b.kind, b.md) for b in alone] == [("text", "Table 2: Yields"), ("text", "Text.")]


# -- topic files


def test_a_topic_file_is_read_as_it_was_written():
    text = "Text.\n\n![Curve](assets/fig-0001.png)\n> Prices fall.\n\n| a |\n| --- |\n*Table 1*\n\n![Logo](https://example.com/a.png)"
    blocks = topic_blocks(text, first_line=10)
    assert [(b.kind, b.caption, b.description, b.source.locations[0].lines) for b in blocks] == [
        ("text", "", "", (10, 10)), ("picture", "Curve", "Prices fall.", (12, 13)), ("table", "Table 1", "", (15, 17)), ("text", "", "", (19, 19)),
    ]  # fmt: skip
    assert blocks[1].asset == "assets/fig-0001.png"  # no file is opened
