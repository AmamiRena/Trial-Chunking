import io
import json
import re
import shutil
import zipfile

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from PIL import Image

from doc2topics.config import Config
from doc2topics.ingest import docling_io, epub
from doc2topics.pipeline import convert
from doc2topics.publish import resolve_export

needs_pandoc = pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
LINK = re.compile(r"\]\(([^)]+)\)")

OFFLINE = {"embeddings": {"provider": "none"}, "vlm": {"provider": "none"}}


def check_output(out, manifest):
    files = sorted(out.glob("[0-9]*-*.md"))
    assert len(files) == len(manifest["topics"]) > 1
    assert (out / "00_index.md").exists()
    for f in files:
        text = f.read_text()
        assert text.startswith("---\nid: ")
        assert text.count("$$") % 2 == 0, f"formula split in {f.name}"
        for target in LINK.findall(text):
            assert (out / target).exists(), f"broken link {target} in {f.name}"


@needs_pandoc
def test_epub_end_to_end(fixtures_dir, tmp_path):
    cfg = Config.load(None, **OFFLINE, chunking={"max_tokens": 200, "min_tokens": 40})
    manifest = convert(fixtures_dir / "sample.epub", tmp_path, cfg)
    check_output(tmp_path, manifest)
    assert manifest["title"] == "Fixed Income Primer"

    corpus = "\n".join(f.read_text() for f in tmp_path.glob("[0-9]*-*.md"))
    assert "\\sum" in corpus and "$$" in corpus  # MathML came through as LaTeX
    assert corpus.count("| Macaulay duration |") == 1  # table intact, in exactly one file
    assert "![Price-yield relationship](assets/fig-0001.png)" in corpus
    assert json.loads((tmp_path / "manifest.json").read_text())["topics"][0]["file"].startswith("01-")


@needs_pandoc
def test_rerun_replaces_old_topics(fixtures_dir, tmp_path):
    convert(fixtures_dir / "sample.epub", tmp_path, Config.load(None, **OFFLINE, chunking={"max_tokens": 120, "min_tokens": 20}))
    manifest = convert(fixtures_dir / "sample.epub", tmp_path, Config.load(None, **OFFLINE, chunking={"max_tokens": 5000}))
    assert len(list(tmp_path.glob("[0-9]*-*.md"))) == len(manifest["topics"])


CONTAINER = """<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
<rootfiles><rootfile full-path="OPS/book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"""
PACKAGE = """<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:identifier id="i">x</dc:identifier><dc:title>Bonds</dc:title><dc:language>en</dc:language></metadata>
<manifest>{}</manifest><spine>{}</spine></package>"""


def make_epub(path, pages: dict[str, str], pictures: list[str]):
    types = {name: "application/xhtml+xml" for name in pages} | {name: "image/png" for name in pictures}
    items = "".join(f'<item id="i{n}" href="{name}" media-type="{kind}"/>' for n, (name, kind) in enumerate(types.items()))
    picture = io.BytesIO()
    Image.new("RGB", (80, 60), "red").save(picture, "PNG")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("OPS/book.opf", PACKAGE.format(items, "".join(f'<itemref idref="i{n}"/>' for n in range(len(pages)))))
        for name, body in pages.items():
            html = f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><head><title>T</title></head><body>{body}</body></html>'
            z.writestr(f"OPS/{name}", html)
        for name in pictures:
            z.writestr(f"OPS/{name}", picture.getvalue())
    return path


CHAPTERS = {
    "ch1.xhtml": """<section id="price"><h1><span epub:type="pagebreak" id="p7" title="7"/>Price</h1>
<p>See <a href="ch2.xhtml">the next chapter</a>. It costs $98.<span epub:type="pagebreak" id="p8" title="8"/> The next page.</p>
<figure><img src="im/a.png" alt="A"/><img src="im/b.png" alt="B"/><figcaption>Figure 1: Two curves</figcaption></figure>
<p>The curve <img src="im/gone.png" alt="Lost"/> rises.</p></section>""",
    "ch2.xhtml": """<section id="yield"><h1>Yield</h1><figure><figcaption>Table 1: Ratings</figcaption>
<table><tr><th>Rating</th></tr><tr><td>AAA</td></tr></table></figure>
<table><tr><th colspan="2">Merged</th></tr><tr><td>1</td><td><img src="im/a.png" alt="up"/></td></tr></table>
<ul><li><p>One</p></li><li><p>Two</p></li></ul></section>""",
}


@needs_pandoc
def test_an_epub_keeps_its_places_and_reports_what_is_missing(tmp_path):
    out = tmp_path / "out"
    manifest = convert(make_epub(tmp_path / "b.epub", CHAPTERS, ["im/a.png", "im/b.png"]), out, Config.load(None, **OFFLINE, chunking={"split_level": 1, "min_tokens": 1}))
    first, second = manifest["topics"]
    assert (first["pages"], second["pages"]) == ([7, 8], None)  # of the printed book; the second chapter doesn't tell
    assert len(first["assets"]) == len(second["assets"]) == 1 and first["assets"] != second["assets"]  # also the one in a table
    records = list(resolve_export(out).blocks().values())
    assert [(r["kind"], r["text"].split("\n")[0], r["locations"][0]["chapter"]) for r in records] == [
        ("heading", "Price", "ch1.xhtml#price"),
        ("text", "See [the next chapter](#ch2.xhtml). It costs \\$98. The next page.", "ch1.xhtml#price"),
        ("picture", "![Figure 1: Two curves](assets/fig-0001.png)", "ch1.xhtml#price"),
        ("text", "The curve [Figure: Lost] rises.", "ch1.xhtml#price"),
        ("heading", "Yield", "ch2.xhtml#yield"),
        ("table", "| Rating |", "ch2.xhtml#yield"),
        ("table", "| Merged |  |", "ch2.xhtml#yield"),
        ("list", "- One", "ch2.xhtml#yield"),
    ]
    assert records[5]["caption"] == "Table 1: Ratings" and f"![up]({second['assets'][0]})" in records[6]["text"]
    quality = manifest["quality"]
    assert quality["needs_review"] == [records[3]["block_id"]] and records[3]["quality"]["reason"] == "missing_picture"
    assert [w["code"] for w in quality["warnings"]] == ["lost_pictures"] and "b.png" in quality["warnings"][0]["message"]  # pandoc 2 drops it


def test_an_epub_without_pandoc_is_read_but_not_silently(tmp_path, monkeypatch):
    def documents(chapters):
        for name, _ in chapters:
            doc = DoclingDocument(name=name)
            doc.add_heading("Bond prices", level=1)
            doc.add_text(DocItemLabel.TEXT, f"Text of {name}.")
            yield name, doc

    monkeypatch.setattr(epub, "has_pandoc", lambda: False)
    monkeypatch.setattr(docling_io, "convert_html_chapters", documents)  # the real one takes long to load
    out = tmp_path / "out"
    manifest = convert(make_epub(tmp_path / "b.epub", CHAPTERS, []), out, Config.load(None, **OFFLINE))
    assert manifest["title"] == "Bonds" and [w["code"] for w in manifest["quality"]["warnings"]] == ["no_pandoc"]
    places = [(r["text"], r["locations"]) for r in resolve_export(out).blocks().values() if r["kind"] == "text"]
    assert places == [(f"Text of {name}.", [{"chapter": name}]) for name in CHAPTERS]


@pytest.mark.slow
def test_docling_reads_an_epub_where_pandoc_is_missing(fixtures_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(epub, "has_pandoc", lambda: False)
    manifest = convert(fixtures_dir / "sample.epub", tmp_path, Config.load(None, **OFFLINE, chunking={"max_tokens": 200, "min_tokens": 40}))
    check_output(tmp_path, manifest)
    corpus = "\n".join(f.read_text() for f in tmp_path.glob("[0-9]*-*.md"))
    assert "Macaulay duration" in corpus and "$$" not in corpus and [w["code"] for w in manifest["quality"]["warnings"]] == ["no_pandoc"]


@pytest.mark.slow
def test_pdf_end_to_end(fixtures_dir, tmp_path):
    """Runs docling's layout/table/formula models; first run downloads weights."""
    cfg = Config.load(None, **OFFLINE, chunking={"max_tokens": 200, "min_tokens": 40})
    manifest = convert(fixtures_dir / "sample.pdf", tmp_path, cfg)
    check_output(tmp_path, manifest)
    corpus = "\n".join(f.read_text() for f in tmp_path.glob("[0-9]*-*.md"))
    assert "Macaulay duration" in corpus and "|" in corpus
    assert "assets/fig-" in corpus
