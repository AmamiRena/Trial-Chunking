import json
import re
import shutil

import pytest

from doc2topics.config import Config
from doc2topics.pipeline import convert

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


@pytest.mark.slow
def test_pdf_end_to_end(fixtures_dir, tmp_path):
    """Runs docling's layout/table/formula models; first run downloads weights."""
    cfg = Config.load(None, **OFFLINE, chunking={"max_tokens": 200, "min_tokens": 40})
    manifest = convert(fixtures_dir / "sample.pdf", tmp_path, cfg)
    check_output(tmp_path, manifest)
    corpus = "\n".join(f.read_text() for f in tmp_path.glob("[0-9]*-*.md"))
    assert "Macaulay duration" in corpus and "|" in corpus
    assert "assets/fig-" in corpus
