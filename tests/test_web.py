import hashlib
import io
import json
import logging
import os
import shutil
import stat
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml
from pydantic import ValidationError

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from doc2topics import requirements_check  # noqa: E402
from doc2topics.config import Config  # noqa: E402
from doc2topics.publish import output_lock  # noqa: E402
from doc2topics.stages import Outcome, StageStore  # noqa: E402
from doc2topics.web import library as library_module  # noqa: E402
from doc2topics.web.render import topic_html  # noqa: E402
from doc2topics.web.routes import Workspace, get_workspace  # noqa: E402
from doc2topics.web.settings import API_KEYS, FIELDS, PER_RUN  # noqa: E402
from doc2topics.web.yaml_edit import set_values  # noqa: E402

CONFIG = """\
# my notes
embeddings:
  provider: none          # no model
  model:
vlm:
  provider: none
chunking:
  min_tokens: 20          # small
  max_tokens: 60
pdf:
  page_range: [1, 3]      # a slice

relate:
  confidence:
    formula: 0.95         # trust
"""
BOOK = "\n\n".join(f"# Lesson {n}\n\n" + f"Duration is defined as price sensitivity number {n}. " * 8 for n in range(1, 5))


@pytest.fixture
def ws(tmp_path, monkeypatch):
    for name in API_KEYS.values():
        monkeypatch.setenv(name, "x")  # registers the variable, so whatever a test sets is undone
        monkeypatch.delenv(name)
    (tmp_path / "config.yaml").write_text(CONFIG)
    return Workspace(tmp_path / "config.yaml", tmp_path / "out", {".md", ".pdf"}, ThreadPoolExecutor(1))


@pytest.fixture
def client(ws):
    from doc2topics.api import app

    app.dependency_overrides[get_workspace] = lambda: ws
    yield TestClient(app, base_url="http://localhost")
    app.dependency_overrides.clear()


def wait(client, name):
    for _ in range(200):
        doc = client.get(f"/api/documents/{name}").json()
        if doc["job"]["status"] in ("done", "failed"):
            return doc
        time.sleep(0.05)
    raise AssertionError(doc)


def add(client, options=None, name="My Book.md"):
    r = client.post("/api/documents", files={"file": (name, BOOK.encode())}, data={"options": json.dumps(options or {})})
    assert r.status_code == 202, r.text
    return wait(client, r.json()["name"])


# -- settings


def leaves(model, prefix=""):
    for name, value in model:
        path = f"{prefix}{name}"
        yield from leaves(value, f"{path}.") if hasattr(value, "model_fields_set") else [path]


def test_every_config_value_is_on_the_settings_page():
    assert set(FIELDS) == set(leaves(Config()))
    assert set(PER_RUN) <= set(FIELDS)


def nested(path, value):
    for key in reversed(path.split(".")):
        value = {key: value}
    return value


@pytest.mark.parametrize("path, limit, step", [(p, k, s) for p, f in FIELDS.items() for k, s in (("min", -1), ("max", 1)) if k in f])
def test_the_form_and_the_config_have_the_same_limits(path, limit, step):
    with pytest.raises(ValidationError):
        Config.model_validate(nested(path, FIELDS[path][limit] + step))


def test_saving_changes_only_the_edited_values(client, ws):
    r = client.patch("/api/settings", json={"chunking.max_tokens": 900, "pdf.page_range": None, "relate.ignore": ["a, b"], "pdf.ocr": True})
    assert r.status_code == 200, r.text
    assert r.json()["values"]["chunking.max_tokens"] == 900
    text = ws.settings.path.read_text()
    assert text == (
        CONFIG.replace("max_tokens: 60", "max_tokens: 900")
        .replace("page_range: [1, 3]      #", "page_range:             #")
        .replace("# a slice\n", "# a slice\n  ocr: true\n")
        .replace("# trust\n", "# trust\n  ignore: ['a, b']\n")
    )
    cfg = Config.load(ws.settings.path)  # what the command line reads
    assert cfg.pdf.ocr and cfg.pdf.page_range is None and cfg.relate.ignore == ["a, b"]


@pytest.mark.parametrize(
    "changes",
    [{"chunking.max_tokens": 10}, {"relate.confidence.formula": 2}, {"pdf.page_range": [5, 2]}, {"nope.x": 1}, {"vlm.provider": "x"}],
)
def test_invalid_settings_are_not_written(client, ws, changes):
    assert client.patch("/api/settings", json=changes).status_code == 422
    assert ws.settings.path.read_text() == CONFIG


def test_changing_provider_drops_the_old_model_name(client, ws):
    client.patch("/api/settings", json={"embeddings.provider": "openrouter", "embeddings.model": "openai/x"})
    client.patch("/api/settings", json={"embeddings.provider": "local"})
    assert yaml.safe_load(ws.settings.path.read_text())["embeddings"] == {"provider": "local", "model": None}


def test_settings_file_is_created_when_missing(client, ws):
    ws.settings.path.unlink()
    client.patch("/api/settings", json={"relate.confidence.formula": 0.5})
    assert yaml.safe_load(ws.settings.path.read_text()) == {"relate": {"confidence": {"formula": 0.5}}}


def test_yaml_edit_handles_block_lists_and_inline_sections():
    text = "pdf:\n  drop:\n    - logo\n    - icon\n  # keep me\n  ocr: false\nconf: {a: 1, b: 2}  # c\n"
    out = set_values(text, {"pdf.drop": ["x"], "conf.b": 3})
    assert out == "pdf:\n  drop: [x]\n  # keep me\n  ocr: false\nconf: {a: 1, b: 3}  # c\n"


def test_api_key_is_stored_privately_and_never_returned(client, ws):
    key = "test-key-abcdefghijkl-9876"
    assert client.put("/api/keys/OPENAI_API_KEY", json={"value": key}).status_code == 200
    assert os.environ["OPENAI_API_KEY"] == key
    assert stat.S_IMODE(ws.settings.env_path.stat().st_mode) == 0o600
    body = client.get("/api/settings").text
    assert key not in body and '"ending":"9876"' in body
    client.delete("/api/keys/OPENAI_API_KEY")
    assert "OPENAI_API_KEY" not in os.environ and key not in ws.settings.env_path.read_text()


def test_key_from_the_terminal_is_left_alone(client, ws, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-the-terminal")
    assert client.put("/api/keys/OPENAI_API_KEY", json={"value": "another-key-123"}).status_code == 422
    assert os.environ["OPENAI_API_KEY"] == "from-the-terminal"


# -- documents


def test_convert_read_map_download_delete(client, ws):
    doc = add(client)
    assert doc["name"] == "my-book" and doc["has_source"] and doc["graph"]["nodes"]
    topic = client.get(f"/api/documents/my-book/topics/{doc['topic_list'][0]['file']}").json()
    assert "<h1>Lesson 1</h1>" in topic["html"] and topic["markdown"].startswith("---")
    (ws.library.dir / "my-book" / "01-my-notes.md").write_text("mine")
    with zipfile.ZipFile(io.BytesIO(client.get("/api/documents/my-book/download").content)) as z:
        assert set(z.namelist()) == {"00_index.md", "blocks.jsonl", "concepts.jsonl", "graph.json", "manifest.json", *(t["file"] for t in doc["topic_list"])}
    assert client.post("/api/documents/my-book/relate").status_code == 202
    assert wait(client, "my-book")["job"]["status"] == "done"
    assert client.delete("/api/documents/my-book").status_code == 204
    assert not (ws.library.dir / "my-book").exists()


def test_download_during_a_new_run_is_one_version(client, ws, monkeypatch):
    first = add(client)
    write_zip = library_module.Export.write_zip

    def slow(export, target):
        with monkeypatch.context() as m:
            m.setattr(library_module.Export, "write_zip", write_zip)
            client.post("/api/documents/my-book/convert", data={"options": '{"chunking.max_tokens": 5000, "chunking.min_tokens": 4000}'})
            assert wait(client, "my-book")["topics"] < first["topics"]
        write_zip(export, target)

    monkeypatch.setattr(library_module.Export, "write_zip", slow)
    with zipfile.ZipFile(io.BytesIO(client.get("/api/documents/my-book/download").content)) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert [t["file"] for t in manifest["topics"]] == [t["file"] for t in first["topic_list"]]
        assert {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n != "manifest.json"} == {f["path"]: f["sha256"] for f in manifest["files"]}


def test_edited_topics_are_kept_when_a_run_would_replace_them(client, ws):
    doc = add(client)
    file = ws.library.dir / "my-book" / doc["topic_list"][1]["file"]
    file.write_text(file.read_text() + "\nMy own words.\n")
    edited = file.read_text()
    client.post("/api/documents/my-book/convert")
    job = wait(client, "my-book")["job"]
    assert job["status"] == "failed" and file.name in job["error"] and file.read_text() == edited
    client.post("/api/documents/my-book/relate")
    assert wait(client, "my-book")["job"]["status"] == "done"
    assert "My own words." in client.get(f"/api/documents/my-book/topics/{file.name}").json()["markdown"]


def test_folder_from_before_there_were_revisions(client, ws, make_legacy):
    doc = add(client)
    out = ws.library.dir / "my-book"
    make_legacy(out)
    old = client.get("/api/documents/my-book").json()
    assert (old["topic_list"], old["graph"], old["has_map"]) == (doc["topic_list"], doc["graph"], True)
    assert client.get(f"/api/documents/my-book/topics/{doc['topic_list'][0]['file']}").status_code == 200
    (out / "notes.txt").write_text("mine")
    with zipfile.ZipFile(io.BytesIO(client.get("/api/documents/my-book/download").content)) as z:
        assert set(z.namelist()) == {"00_index.md", "graph.json", "manifest.json", *(t["file"] for t in doc["topic_list"])}
    client.post("/api/documents/my-book/convert")
    assert wait(client, "my-book")["job"]["status"] == "done" and (out / "current.json").exists()


def test_a_run_on_the_command_line_keeps_the_app_from_writing(client, ws):
    doc = add(client)
    out = ws.library.dir / "my-book"
    key = stage(client, "read")["results"][0]["key"]
    with output_lock(out):
        for path in (f"stages/read/{key}", "stages", "caches/captions.json"):
            r = client.delete(f"/api/documents/my-book/{path}")
            assert r.status_code == 409 and "being written by another conversion" in r.json()["detail"]
        assert client.delete("/api/documents/my-book").status_code == 409
        client.post("/api/documents/my-book/convert")
        job = wait(client, "my-book")["job"]
        assert job["status"] == "failed" and "being written by another conversion" in job["error"]
    assert client.get("/api/documents/my-book").json()["topic_list"] == doc["topic_list"] and stage(client, "read")["results"]
    assert client.delete("/api/documents/my-book").status_code == 204 and not out.exists()


def test_same_name_gets_its_own_folder(client):
    assert [add(client)["name"], add(client)["name"]] == ["my-book", "my-book-2"]


def test_options_apply_to_one_run_only(client, ws):
    before = add(client)
    client.post("/api/documents/my-book/convert", data={"options": json.dumps({"chunking.max_tokens": 5000, "chunking.min_tokens": 4000})})
    after = wait(client, "my-book")
    assert after["topics"] < before["topics"]
    assert after["last_overrides"] == {"chunking.max_tokens": 5000, "chunking.min_tokens": 4000}
    assert ws.settings.path.read_text() == CONFIG
    files = {t["file"] for t in after["topic_list"]}
    assert {p.name for p in (ws.library.dir / "my-book").glob("[0-9]*-*.md")} == files  # old topics are gone


def test_failed_run_keeps_the_previous_topics(client, ws, monkeypatch):
    before = add(client)
    notes = ws.library.dir / "my-book" / "my notes.txt"
    notes.write_text("mine")

    def broken(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr("doc2topics.pipeline.segment", broken)
    client.post("/api/documents/my-book/convert", data={"options": '{"chunking.max_tokens": 70}'})  # unchanged, it would be reused
    after = wait(client, "my-book")
    assert after["job"]["status"] == "failed" and "model unavailable" in after["job"]["error"]
    assert after["topic_list"] == before["topic_list"] and notes.read_text() == "mine"
    assert client.get(f"/api/documents/my-book/topics/{before['topic_list'][0]['file']}").status_code == 200


def test_missing_key_is_reported_before_anything_is_saved(client, ws, monkeypatch):
    monkeypatch.setattr(requirements_check, "installed", lambda module: True)
    r = client.post("/api/documents", files={"file": ("a.md", b"# A")}, data={"options": '{"embeddings.provider": "openrouter"}'})
    assert r.status_code == 422 and "OPENROUTER_API_KEY" in r.json()["detail"]
    assert ws.library.documents() == []


@pytest.mark.parametrize("engine, needs", [("mistral", "MISTRAL_API_KEY is not set"), ("paddleocr", "PaddleOCR isn't installed")])
def test_ocr_engine_that_cannot_run_is_reported_first(client, ws, monkeypatch, engine, needs):
    monkeypatch.setenv("DOC2TOPICS_PADDLE_PYTHON", "/nowhere/python")
    options = {"pdf.ocr": True, "pdf.ocr_engine": engine, "pdf.formula_repair": "openai"}  # repair only follows docling
    r = client.post("/api/documents", files={"file": ("a.pdf", b"%PDF")}, data={"options": json.dumps(options)})
    assert r.status_code == 422 and needs in r.json()["detail"] and "OPENAI" not in r.json()["detail"]
    assert ws.library.documents() == []


def test_command_line_output_needs_its_original_file_once(client, ws, tmp_path):
    from doc2topics import convert

    src = tmp_path / "cli.md"
    src.write_text(BOOK)
    convert(src, ws.library.dir / "cli", ws.settings.config())
    doc = client.get("/api/documents/cli").json()
    assert not doc["has_source"] and doc["last_overrides"] == {"pdf.page_range": [1, 3]}
    assert client.post("/api/documents/cli/convert").status_code == 409
    assert client.post("/api/documents/cli/convert", files={"file": ("cli.md", b"# other")}).status_code == 409
    assert client.post("/api/documents/cli/convert", files={"file": ("cli.md", BOOK.encode())}).status_code == 202
    assert wait(client, "cli")["has_source"]


def test_busy_document_cannot_be_deleted(client, ws):
    add(client)
    ws.library.jobs["my-book"] = library_module.Job("convert")
    assert client.delete("/api/documents/my-book").status_code == 409


# -- jobs side by side (DOC2TOPICS_WORKERS)


@pytest.mark.parametrize("first_fails", [False, True])
def test_overlapping_jobs_keep_their_own_messages(tmp_path, monkeypatch, first_fails):
    """A starts, B starts, A ends, and only then B reports."""

    class Pool(ThreadPoolExecutor):
        futures = {}

        def submit(self, run, doc, *args):
            self.futures[doc.name] = super().submit(run, doc, *args)
            return self.futures[doc.name]

    loggers = [logging.getLogger(name) for name in ("doc2topics", "docling")]
    before = [(lg.level, list(lg.handlers)) for lg in loggers]
    job_class = library_module.Job
    monkeypatch.setattr(library_module, "Job", lambda kind: job_class(kind, lines=deque()))  # keeps every line
    pool = Pool(2)
    library = library_module.Library(tmp_path, pool)
    a_started, b_started = threading.Event(), threading.Event()

    def say(name, times):
        for _ in range(times):
            logging.getLogger("doc2topics.x").info("from %s", name)

    def a(on_stage):
        a_started.set()
        assert b_started.wait(10)
        say("a", 20)
        if first_fails:
            raise ValueError("no")

    def b(on_stage):
        b_started.set()
        pool.futures["a"].result(10)
        say("b", 10)
        StageStore(tmp_path / "b" / ".cache").run("read", {}, "", lambda folder: say("b", 10) or Outcome())

    jobs = {"a": library.submit(library_module.Document(tmp_path / "a"), "convert", a)}
    assert a_started.wait(10)
    jobs["b"] = library.submit(library_module.Document(tmp_path / "b"), "convert", b)
    pool.futures["b"].result(10)
    for name, job in jobs.items():
        said = [line for line in job.lines if line.startswith("from ")]
        assert said == [f"from {name}"] * 20
    assert (jobs["a"].status, jobs["b"].status) == ("failed" if first_fails else "done", "done")
    assert [(lg.level, list(lg.handlers)) for lg in loggers] == before


# -- stored stages


def stage(client, name, doc="my-book"):
    return next(s for s in client.get(f"/api/documents/{doc}/stages").json()["stages"] if s["stage"] == name)


def test_failed_first_run_keeps_its_logs_and_goes_on_from_there(client, ws, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("model unavailable")

    with monkeypatch.context() as m:
        m.setattr("doc2topics.pipeline.segment", broken)
        assert not add(client)["converted"]
    failed = stage(client, "segment")["results"][0]
    assert failed["status"] == "failed" and failed["error"] == "model unavailable"
    log = client.get(f"/api/documents/my-book/stages/segment/{failed['key']}/log").text
    assert "Traceback" in log and "model unavailable" in log
    assert stage(client, "read")["results"][0]["status"] == "done"
    assert stage(client, "captions")["skipped"] == "switched off"

    client.post("/api/documents/my-book/convert")
    assert wait(client, "my-book")["converted"]
    again = stage(client, "segment")["results"]
    assert [r["status"] for r in again] == ["done"]
    assert "model unavailable" in client.get(f"/api/documents/my-book/stages/segment/{failed['key']}/log").text  # history stays


def test_stage_results_can_be_deleted(client, ws):
    topics = add(client)["topic_list"]
    key = stage(client, "segment")["results"][0]["key"]
    assert client.delete(f"/api/documents/my-book/stages/segment/{key}").status_code == 204
    assert stage(client, "segment")["results"] == [] and stage(client, "read")["results"]
    assert client.delete(f"/api/documents/my-book/stages/segment/{key}").status_code == 404
    assert client.delete("/api/documents/my-book/stages").status_code == 204
    assert not any(s["results"] for s in client.get("/api/documents/my-book/stages").json()["stages"])
    assert client.get("/api/documents/my-book").json()["topic_list"] == topics
    assert client.get(f"/api/documents/my-book/topics/{topics[0]['file']}").status_code == 200


def test_saved_answers_can_be_deleted_but_not_the_original(client, ws):
    add(client)
    cache = ws.library.dir / "my-book" / ".cache"
    page = cache / "ocr-mistral-mistral-ocr-latest-0123456789ab" / "p0001" / "page.md"
    page.parent.mkdir(parents=True)
    page.write_text("x")
    found = client.get("/api/documents/my-book/stages").json()["caches"]
    assert [(c["label"], c["detail"], c["may_cost"]) for c in found] == [("Pages read by Mistral OCR (mistral-ocr-latest)", "1 pages", True)]
    for name in ("source", "web.json", "stages", "%2e%2e%2f.cache"):
        assert client.delete(f"/api/documents/my-book/caches/{name}").status_code in (404, 405)
    assert client.delete(f"/api/documents/my-book/caches/{found[0]['name']}").status_code == 204
    assert not page.exists() and (cache / "source").is_dir() and (cache / "web.json").exists()


def test_nothing_stored_is_deleted_while_the_document_is_processed(client, ws):
    add(client)
    key = stage(client, "read")["results"][0]["key"]
    ws.library.jobs["my-book"] = library_module.Job("convert", status="running")
    for path in (f"stages/read/{key}", "stages", "caches/captions.json"):
        assert client.delete(f"/api/documents/my-book/{path}").status_code == 409
    assert stage(client, "read")["results"]


@pytest.mark.parametrize("path", ["stages/read/%2e%2e", "stages/nope/x", "stages/read/%2e%2e%2fsource"])
def test_stage_names_cannot_leave_the_store(client, ws, path):
    add(client)
    assert client.delete(f"/api/documents/my-book/{path}").status_code in (404, 405)
    assert (ws.library.dir / "my-book" / ".cache" / "source").is_dir() and stage(client, "read")["results"]


# -- safety


def test_other_websites_are_refused(client):
    assert client.delete("/api/documents/x", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/settings", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/api/settings", headers={"Origin": "http://localhost"}).status_code == 200


@pytest.mark.parametrize("name", ["..", ".cache", "%2e%2e", "..%2f..", "nope"])
def test_paths_outside_the_library_are_refused(client, ws, name):
    ws.library.dir.mkdir()
    assert client.delete(f"/api/documents/{name}").status_code in (404, 405)
    assert ws.settings.path.exists()


def test_document_text_cannot_run_as_html():
    html = topic_html(
        "<script>alert(1)</script>\n\n<img src=x onerror=alert(1)> [a](javascript:alert(1))\n\n"
        "$\\text{<img/src=x/onerror=alert(1)>}$\n\n$$\n\\text{<script>alert(1)</script>}\n$$\n",
        "/a",
    )
    assert "<script" not in html and "onerror=alert(1)>" not in html.replace("&gt;", "") and 'href="javascript' not in html
    assert "<img/" not in html


def test_formulas_money_and_pictures():
    html = topic_html("---\nid: 1\n---\nPay $5 to $10, yield $y^2$.\n\n$$\n\\sum a < b\n$$\n\n![Fig](assets/fig-0001.png)\n\n![x](https://e.com/a.png)\n\n<table><tr onclick=x><td colspan=2>c</td></tr></table>", "/api/d/assets")
    assert "Pay $5 to $10" in html and "<msup>" in html and "∑" in html and 'display="block"' in html
    assert 'src="/api/d/assets/fig-0001.png"' in html and "e.com" not in html
    assert '<td colspan="2">c</td>' in html and "onclick" not in html


def test_a_formula_that_is_not_closed_only_affects_its_paragraph():
    html = topic_html("$$\nx = 1\n\nThe price falls.\n\n## Next\n\n$$\ny = 2\n$$\n", "/a")
    assert "<p>The price falls.</p>" in html and "<h2>Next</h2>" in html and html.count('display="block"') == 1


def test_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "default-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200


@pytest.mark.parametrize("url", ["/api/documents/my-book", "/api/documents"])
def test_a_job_reported_as_done_comes_with_its_results(client, ws, monkeypatch, url):
    """The job may finish while the answer is being put together; it must not say "done" with old data."""
    add(client)
    job = ws.library.jobs["my-book"] = library_module.Job("convert", status="running")
    resolve = library_module.resolve_export

    def finishes_after_first_read(folder):
        seen = None if job.status == "running" else resolve(folder)  # nothing was published yet
        job.status = "done"
        return seen

    monkeypatch.setattr(library_module, "resolve_export", finishes_after_first_read)
    body = client.get(url).json()
    doc = body["documents"][0] if "documents" in body else body
    assert doc["job"]["status"] == "running" or (doc["converted"] and doc.get("topic_list", True))
