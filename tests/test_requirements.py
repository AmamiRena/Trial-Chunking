"""Settings that can't work are refused before any work starts, by the same check everywhere."""

import json
import sys

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from doc2topics import Config, convert, requirements_check
from doc2topics.cli import app
from doc2topics.requirements_check import RequirementError, check_requirements, describe

BAD_VALUES = [  # sections, the same on the command line, what the message names
    ({"chunking": {"max_tokens": 100}}, ["--max-tokens", "100"], "min_tokens 200"),
    ({"chunking": {"max_tokens": 300, "min_tokens": 300}}, ["--max-tokens", "300", "--min-tokens", "300"], "max_tokens 300"),
    ({"chunking": {"min_tokens": -1}}, ["--min-tokens", "-1"], "chunking.min_tokens"),
    ({"chunking": {"split_level": 0}}, ["--split-level", "0"], "chunking.split_level"),
    ({"pdf": {"page_range": [5, 2]}}, ["--pages", "5-2"], "pdf.page_range: the first page"),
    ({"pdf": {"page_range": [0, 2]}}, ["--pages", "0-2"], "pdf.page_range: the first page"),
    ({"resources": {"max_requests": 99}}, ["--max-requests", "99"], "resources.max_requests"),
    ({"resources": {"batch_pages": 0}}, ["--batch-pages", "0"], "resources.batch_pages"),
]


@pytest.fixture
def bare(monkeypatch):
    """What a base installation has: docling and its models' libraries, no extras, no keys."""
    monkeypatch.setattr(requirements_check, "installed", lambda module: module in {"requests", "torch", "transformers"})
    monkeypatch.setattr(requirements_check, "has_key", lambda name: False)
    monkeypatch.setenv("DOC2TOPICS_PADDLE_PYTHON", "/nowhere/python")


@pytest.fixture
def source(fixtures_dir):
    return fixtures_dir / "regressions" / "basics.md"


@pytest.fixture
def client(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from doc2topics import api

    monkeypatch.setattr(api, "JOBS_DIR", tmp_path / "jobs")
    return TestClient(api.app)


def run(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


# -- values


@pytest.mark.parametrize("sections, _, message", BAD_VALUES)
def test_python_callers_get_the_limits(sections, _, message):
    with pytest.raises(ValidationError, match=message.split(": ")[-1].split(".")[-1]):
        Config.load(None, **sections)


@pytest.mark.parametrize("_, args, message", BAD_VALUES)
def test_command_line_says_what_is_wrong_in_one_line(_, args, message, source, tmp_path):
    result = run("convert", source, "-o", tmp_path / "out", *args)
    assert result.exit_code == 1 and message in result.output
    assert len(result.output.strip().splitlines()) == 1 and not (tmp_path / "out").exists()


@pytest.mark.parametrize("args", [["--pages", "two"], ["--pages", "3-"], ["--split-level", "deep"], ["--until", "lunch"]])
def test_command_line_options_that_are_no_numbers(args, source, tmp_path):
    result = run("convert", source, "-o", tmp_path / "out", *args)
    assert result.exit_code == 2 and args[0] in result.output and not (tmp_path / "out").exists()


@pytest.mark.parametrize("url", ["/convert", "/jobs"])
@pytest.mark.parametrize("sections, _, message", BAD_VALUES[::3])
def test_api_refuses_them_before_saving_the_upload(client, tmp_path, url, sections, _, message):
    r = client.post(url, files={"file": ("a.md", b"# A")}, data={"config": json.dumps(sections)})
    assert r.status_code == 422 and message in r.json()["detail"]
    assert not (tmp_path / "jobs").exists()


@pytest.mark.parametrize("text", ["chunking: {max_tokens: 100}", "chunking: [", "- a list", "relate: {similar_percentle: 1}"])
def test_settings_file_that_cannot_be_used(text, source, tmp_path):
    (tmp_path / "c.yaml").write_text(text)
    result = run("convert", source, "-o", tmp_path / "out", "-c", tmp_path / "c.yaml")
    assert result.exit_code == 1 and result.output.startswith("Error: ") and "Traceback" not in result.output


def test_a_section_with_nothing_in_it_keeps_its_defaults(tmp_path):
    (tmp_path / "c.yaml").write_text("relate:\nchunking:\n  # max_tokens: 900\n")
    assert Config.load(tmp_path / "c.yaml", chunking={"min_tokens": 5}).chunking.min_tokens == 5


# -- packages and keys


def names(sections, suffix=".md", **kw):
    return {m.name for m in check_requirements(Config.load(None, **sections), suffix, **kw)}


LOCAL_EMBEDDINGS = {"langchain_huggingface", "sentence_transformers"}


@pytest.mark.parametrize(
    "sections, suffix, kw, missing",
    [
        ({}, ".pdf", {}, set()),  # the defaults need nothing beyond the base installation
        ({"embeddings": {"provider": "local"}}, ".md", {}, LOCAL_EMBEDDINGS),
        ({"vlm": {"provider": "local"}}, ".md", {}, set()),  # its libraries come with docling
        ({"vlm": {"provider": "anthropic"}}, ".md", {}, {"langchain_anthropic", "ANTHROPIC_API_KEY"}),
        ({"embeddings": {"provider": "voyage"}}, ".md", {}, {"langchain_voyageai", "VOYAGE_API_KEY"}),
        # only what applies to this type of document
        ({"pdf": {"formula_repair": "openai"}}, ".pdf", {}, {"langchain_openai", "OPENAI_API_KEY"}),
        ({"pdf": {"formula_repair": "openai"}}, ".epub", {}, set()),
        ({"pdf": {"ocr": True, "ocr_engine": "mistral", "formula_repair": "openai"}}, ".pdf", {}, {"MISTRAL_API_KEY"}),
        ({"pdf": {"ocr": True, "ocr_engine": "mistral"}}, ".md", {}, set()),
        ({"pdf": {"ocr": False, "ocr_engine": "mistral"}}, ".pdf", {}, set()),
        ({"pdf": {"ocr": True, "ocr_engine": "paddleocr"}}, ".pdf", {}, {"PaddleOCR"}),
        # only what is switched on and not after the last stage
        ({"relate": {"term_model": "gliner2"}}, ".md", {}, {"gliner2"}),
        ({"relate": {"term_model": "gliner2", "enabled": False}}, ".md", {}, set()),
        ({"relate": {"term_model": "gliner2", "concepts": False}}, ".md", {}, set()),
        ({"relate": {"term_model": "gliner2"}}, ".md", {"until": "render"}, set()),
        ({"embeddings": {"provider": "local"}, "vlm": {"provider": "openai"}}, ".md", {"until": "captions"}, {"langchain_openai", "OPENAI_API_KEY"}),
        # rebuilding the map
        ({"embeddings": {"provider": "local"}, "vlm": {"provider": "openai"}}, "", {"action": "relate"}, LOCAL_EMBEDDINGS),
        ({"embeddings": {"provider": "local"}, "relate": {"similarity": False}}, "", {"action": "relate"}, set()),
    ],
)
def test_only_what_this_run_uses_is_required(bare, sections, suffix, kw, missing):
    assert names(sections, suffix, **kw) == missing


def test_local_captions_and_local_embeddings_are_separate_requirements(monkeypatch):
    monkeypatch.setattr(requirements_check, "installed", lambda module: False)
    sections = {"embeddings": {"provider": "local"}, "vlm": {"provider": "local"}}
    found = check_requirements(Config.load(None, **sections), ".md")
    assert {m.name for m in found if m.feature == "vlm.provider"} == {"transformers", "torch"}
    assert {m.name for m in found if m.feature == "embeddings.provider"} == LOCAL_EMBEDDINGS


def test_one_missing_thing_is_named_once(bare):
    sections = {"embeddings": {"provider": "openrouter"}, "vlm": {"provider": "openrouter"}}
    text = describe(check_requirements(Config.load(None, **sections), ".md"))
    assert text == (
        "langchain_openai isn't installed, needed for vlm.provider 'openrouter' and embeddings.provider 'openrouter': "
        "pip install 'doc2topics[openrouter]'; "
        "OPENROUTER_API_KEY is not set, needed for vlm.provider 'openrouter' and embeddings.provider 'openrouter'"
    )


def test_unavailable_choice_gets_its_install_hint(bare, source, tmp_path):
    result = run("convert", source, "-o", tmp_path / "out", "--embeddings", "local")
    assert result.exit_code == 1 and "pip install 'doc2topics[local]'" in result.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("url", ["/convert", "/jobs"])
def test_api_reports_it_before_saving_the_upload(bare, client, tmp_path, url):
    config = json.dumps({"embeddings": {"provider": "local"}})
    r = client.post(url, files={"file": ("a.md", b"# A")}, data={"config": config})
    assert r.status_code == 422 and "pip install 'doc2topics[local]'" in r.json()["detail"]
    assert not (tmp_path / "jobs").exists()


def test_stopping_early_needs_nothing_of_the_later_stages(bare, source, tmp_path):
    later = ["--embeddings", "openrouter", "--vlm", "anthropic", "--term-model", "gliner2"]
    assert run("convert", source, "-o", tmp_path / "out", *later, "--until", "read").exit_code == 0
    assert run("convert", source, "-o", tmp_path / "other", *later).exit_code == 1


def test_base_installation_converts_with_the_defaults(bare, source, tmp_path, monkeypatch):
    for module in ("langchain_huggingface", "sentence_transformers", "langchain_openai", "langchain_anthropic", "gliner2"):
        monkeypatch.setitem(sys.modules, module, None)  # importing it fails, as if it weren't installed
    monkeypatch.setattr("doc2topics.enrich.captions.LocalCaptioner.__init__", lambda *a: pytest.fail("built a local model"))
    manifest = convert(source, tmp_path / "out")
    assert manifest["config"]["embeddings"]["provider"] == manifest["config"]["vlm"]["provider"] == "none"
    text = "".join((tmp_path / "out" / t["file"]).read_text() for t in manifest["topics"])
    assert "\\frac{1}{P}" in text and "| Modified duration | % per 1% |" in text and "(assets/fig-0001.png)" in text
    assert (tmp_path / "out" / "assets" / "fig-0001.png").exists() and (tmp_path / "out" / "graph.json").exists()


def test_stored_answers_do_not_need_their_provider(fake_embedder, source, tmp_path, monkeypatch):
    """With everything stored, an offline run works; it fails, with a hint, only where an answer is missing."""
    cfg = Config.load(None, embeddings={"provider": "local"}, relate={"similar_min_topics": 3})
    with monkeypatch.context() as m:
        m.setattr(requirements_check, "installed", lambda module: True)
        m.setattr("doc2topics.segment.embeddings.make_embeddings", lambda _: fake_embedder)
        first = convert(source, tmp_path / "out", cfg)
    monkeypatch.setattr(requirements_check, "installed", lambda module: False)
    assert convert(source, tmp_path / "out", cfg)["topics"] == first["topics"]
    cfg.chunking.max_tokens = 210  # stored, too: no section is that long, so there is nothing new to compare
    assert convert(source, tmp_path / "out", cfg)["topics"] == first["topics"]
    cfg.chunking.max_tokens, cfg.chunking.min_tokens = 60, 20
    with pytest.raises(RequirementError, match=r"pip install 'doc2topics\[local\]'"):
        convert(source, tmp_path / "out", cfg)
