"""OCR engines other than docling. Mistral is replaced by a local HTTP server, so nothing leaves the computer."""

import base64
import hashlib
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pypdfium2 as pdfium
import pytest
from PIL import Image
from typer.testing import CliRunner

from doc2topics.cli import app
from doc2topics.config import Config
from doc2topics.evidence import Location, Source
from doc2topics.ingest import mistral_ocr
from doc2topics.ingest.assets import AssetWriter
from doc2topics.ingest.markdown import blocks_from_markdown
from doc2topics.ingest.ocr import OcrError, _append_page, html_table_to_pipe, tidy_markdown
from doc2topics.ir import Block, Topic
from doc2topics.pipeline import convert, load_blocks
from doc2topics.requirements_check import RequirementError

KEY = "test-key-not-real"


def png(color="red") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (80, 60), color).save(buffer, "PNG")
    return buffer.getvalue()


def make_pdf(path, pages):
    pdf = pdfium.PdfDocument.new()
    for i in range(pages):
        pdf.new_page(200 + i, 300)  # the width tells the pages apart
    pdf.save(str(path))
    return path


class FakeMistral:
    """Answers like /v1/ocr. Page text names the page it was given; ``failures`` are sent first."""

    def __init__(self):
        self.requests, self.failures = [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if fake.failures:
                    return self.answer(fake.failures.pop(0), {"message": "try later"})
                data = base64.b64decode(body["document"]["document_url"].split(",", 1)[1])
                pdf = pdfium.PdfDocument(data)
                numbers = [round(pdf[i].get_width()) - 199 for i in range(len(pdf))]
                fake.requests.append({"path": self.path, "auth": self.headers["Authorization"], "body": body, "pages": numbers})
                self.answer(200, {"pages": [fake.page(i, n) for i, n in enumerate(numbers)]})

            def answer(self, status, data):
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def page(index, n):
        prefix = "data:image/jpeg;base64," if n % 2 else ""  # the docs don't say which, so both must work
        return {
            "index": index,
            "markdown": f"# Chapter {n}\nDuration of page {n} is:\n\n$$\nD_{n} = \\frac{{a}}{{b}}\n$$\n\n"
            f"![img-0.jpeg](img-0.jpeg)\n\nFigure {n}: A curve\n\n| A | B |\n| --- | --- |\n| {n} | x |",
            "images": [{"id": "img-0.jpeg", "image_base64": prefix + base64.b64encode(png()).decode()}],
        }


@pytest.fixture
def mistral(monkeypatch):
    fake = FakeMistral()
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)
    monkeypatch.setenv("MISTRAL_BASE_URL", fake.url)
    monkeypatch.setattr(mistral_ocr, "RETRY_WAITS", (0, 0))
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def config(engine="mistral", **pdf):
    return Config.load(None, embeddings={"provider": "none"}, vlm={"provider": "none"}, pdf={"ocr": True, "ocr_engine": engine, **pdf})


# -- Mistral


def test_mistral_pages_become_blocks(mistral, tmp_path):
    src = make_pdf(tmp_path / "a.pdf", 3)
    blocks, _ = load_blocks(src, config(page_range=(2, 3)), tmp_path / "out", "0" * 64)
    assert [(b.kind, b.page) for b in blocks[:6]] == [(k, 2) for k in ("heading", "text", "formula", "picture", "text", "table")]
    assert blocks[0].md == "Chapter 2" and "\\frac{a}{b}" in blocks[2].md
    assert blocks[3].caption == "" and (tmp_path / "out" / blocks[3].asset).exists()
    assert {b.page for b in blocks} == {2, 3}

    request = mistral.requests[0]
    assert request["pages"] == [2, 3]  # page 1 wasn't asked for, so it isn't uploaded
    assert request["path"] == "/v1/ocr" and request["auth"] == f"Bearer {KEY}"
    assert request["body"]["model"] == "mistral-ocr-latest" and request["body"]["include_image_base64"] is True


def test_pages_are_never_billed_twice(mistral, tmp_path, monkeypatch):
    monkeypatch.setattr(mistral_ocr, "BATCH_PAGES", 2)
    src, out = make_pdf(tmp_path / "a.pdf", 5), tmp_path / "out"
    mistral.failures = [400]
    with pytest.raises(OcrError, match="HTTP 400: try later"):
        load_blocks(src, config(), out, "0" * 64)
    load_blocks(src, config(page_range=(1, 3)), out, "0" * 64)
    load_blocks(src, config(), out, "0" * 64)
    load_blocks(src, config(), out, "0" * 64)
    assert sorted(n for r in mistral.requests for n in r["pages"]) == [1, 2, 3, 4, 5]


def test_answers_already_paid_for_survive_another_batch_failing(mistral, tmp_path, monkeypatch):
    monkeypatch.setattr(mistral_ocr, "BATCH_PAGES", 1)
    out = tmp_path / "out"
    real = mistral_ocr._parse

    def page_1_is_unusable(answer, batch):
        if batch == [1]:
            raise OcrError("unusable answer")
        return real(answer, batch)

    monkeypatch.setattr(mistral_ocr, "_parse", page_1_is_unusable)
    with pytest.raises(OcrError, match="unusable"):
        load_blocks(make_pdf(tmp_path / "a.pdf", 3), config(), out, "0" * 64)
    answered = {f"p{n:04d}" for r in mistral.requests for n in r["pages"] if n != 1}
    assert answered and {p.parent.name for p in (out / ".cache").rglob("page.md")} == answered


def test_mistral_never_gets_more_requests_than_allowed(mistral, tmp_path, monkeypatch):
    monkeypatch.setattr(mistral_ocr, "BATCH_PAGES", 1)
    lock, open_now, most = threading.Lock(), [0], [0]
    real = mistral_ocr._request

    def counted(*args):
        with lock:
            open_now[0] += 1
            most[0] = max(most[0], open_now[0])
        try:
            time.sleep(0.02)
            return real(*args)
        finally:
            with lock:
                open_now[0] -= 1

    monkeypatch.setattr(mistral_ocr, "_request", counted)
    cfg = config()
    cfg.resources.max_requests = 3
    blocks, _ = load_blocks(make_pdf(tmp_path / "a.pdf", 9), cfg, tmp_path / "out", "0" * 64)
    assert most[0] == 3
    assert [b.md for b in blocks if b.kind == "heading"] == [f"Chapter {n}" for n in range(1, 10)]  # in page order


def test_pages_are_shared_with_another_copy_of_the_document(mistral, tmp_path):
    src, library = make_pdf(tmp_path / "a.pdf", 3), tmp_path / "library"
    load_blocks(src, config(page_range=(1, 2)), library / "book", "0" * 64)
    blocks, _ = load_blocks(src, config(), library / "book-2", "0" * 64)
    assert [r["pages"] for r in mistral.requests] == [[1, 2], [3]]
    assert {b.page for b in blocks if b.kind == "picture"} == {1, 2, 3}
    load_blocks(src, config(page_range=(1, 1)), library / "other", "1" * 64)  # another file: nothing to share
    assert mistral.requests[-1]["pages"] == [1] and len(mistral.requests) == 3


def test_large_batches_are_halved(mistral, tmp_path, monkeypatch):
    monkeypatch.setattr(mistral_ocr, "MAX_BATCH_BYTES", 10)
    load_blocks(make_pdf(tmp_path / "a.pdf", 3), config(), tmp_path / "out", "0" * 64)
    assert sorted(r["pages"] for r in mistral.requests) == [[1], [2], [3]]  # sent side by side, so in any order


def test_mistral_retries_then_explains(mistral, tmp_path):
    src = make_pdf(tmp_path / "a.pdf", 1)
    mistral.failures = [429, 503]
    load_blocks(src, config(), tmp_path / "out", "0" * 64)
    assert len(mistral.requests) == 1
    mistral.failures = [429, 429, 429]
    with pytest.raises(OcrError, match="HTTP 429") as e:
        load_blocks(src, config(), tmp_path / "elsewhere" / "out", "0" * 64)
    assert KEY not in str(e.value)


def test_mistral_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(RequirementError, match="MISTRAL_API_KEY"):
        load_blocks(make_pdf(tmp_path / "a.pdf", 1), config(), tmp_path / "out", "0" * 64)


def test_command_line_engine_turns_ocr_on(mistral, tmp_path):
    src = make_pdf(tmp_path / "a.pdf", 2)
    args = ["convert", str(src), "-o", str(tmp_path / "out"), "--embeddings", "none", "--vlm", "none", "--ocr-engine", "mistral"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["config"]["pdf"]["ocr"] is True and manifest["topics"] and mistral.requests


# -- settings


def test_engine_only_counts_while_ocr_is_on():
    assert config().pdf.reader == "mistral"
    assert Config.load(None, pdf={"ocr": False, "ocr_engine": "mistral"}).pdf.reader == "docling"
    assert Config().pdf.reader == "docling"


def test_switching_engine_drops_the_other_engines_model(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("pdf: {ocr: true, ocr_engine: mistral, ocr_model: mistral-ocr-2512}\n")
    assert Config.load(f).pdf.ocr_model_name == "mistral-ocr-2512"
    assert Config.load(f, pdf={"ocr_engine": "paddleocr"}).pdf.ocr_model_name == "PP-FormulaNet_plus-M"


def test_docling_caches_from_before_the_engine_setting_still_count(fixtures_dir, tmp_path, monkeypatch):
    asked = []

    def fake(src, cfg, cache_file, *_):
        asked.append(cache_file.name)
        raise RuntimeError("stop here")

    monkeypatch.setattr("doc2topics.ingest.docling_io.convert_cached", fake)
    for pdf in ({}, {"ocr_engine": "mistral", "ocr_model": "x"}):
        with pytest.raises(RuntimeError, match="stop here"):
            load_blocks(fixtures_dir / "sample.pdf", Config.load(None, pdf=pdf), tmp_path, "0" * 64)
    old = (
        '{"ocr":false,"table_mode":"accurate","formula_enrichment":true,"images_scale":2.0,'
        '"page_range":null,"classify_pictures":true}'
    )  # what was hashed before ocr_engine existed
    assert set(asked) == {f"docling-{'0' * 12}-{hashlib.sha1(old.encode()).hexdigest()[:8]}.json"}


# -- Markdown clean-up


def test_tidy_separates_headings_tables_and_pictures():
    md = "# Title\ntext\n| a | b |\n|---|---|\n| 1 | 2 |\nmore ![x](gone.png)\n## Next\n```\n# not a heading\n```\n$$\n|x|\n$$"
    assert tidy_markdown(md, {"gone.png": "1.png"}) == (
        "# Title\n\ntext\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nmore ![](1.png)\n\n## Next\n\n```\n# not a heading\n```\n$$\n|x|\n$$\n"
    )


def test_picture_names_cannot_leave_the_page_folder(tmp_path):
    from doc2topics.ingest.ocr import OcrPage, _save

    _save(tmp_path / "ocr", OcrPage(1, "![a](../../evil.png)\n\n![b](/etc/x.png)", {"../../evil.png": png()}))
    assert (tmp_path / "ocr/p0001/page.md").read_text().split() == ["![](evil.png)", "![](x.png)"]
    assert not list(tmp_path.glob("*.png"))


def test_a_picture_the_engine_did_not_deliver_is_reported(mistral, tmp_path, monkeypatch):
    whole = mistral.page
    monkeypatch.setattr(mistral, "page", lambda index, n: whole(index, n) | {"images": []} if n == 2 else whole(index, n))
    blocks, _ = load_blocks(make_pdf(tmp_path / "a.pdf", 2), config(), tmp_path / "out", "0" * 64)
    assert [(b.page, b.md, b.warning) for b in blocks if b.kind == "picture"] == [
        (1, "![figure](assets/fig-0001.png)", ""), (2, "[Figure: figure]", "missing_picture"),
    ]  # fmt: skip


def test_html_tables_become_pipe_tables():
    html = "<table border=1><tr><td rowspan=2>Term</td><td colspan='2'>Rate |%|</td></tr><tr><td>2023</td><td>2024<br>est.</td></tr></table>"
    assert html_table_to_pipe(html).splitlines() == [
        "| Term | Rate \\|%\\| | Rate \\|%\\| |",
        "| --- | --- | --- |",
        "| Term | 2023 | 2024 est. |",
    ]
    nested = "<table><tr><td><table><tr><td>1</td></tr></table></td></tr></table>"
    assert html_table_to_pipe(nested) == nested


def test_text_after_a_formula_does_not_swallow_the_page(tmp_path):
    blocks = blocks_from_markdown("$$x=1$$ (2)\n\nText.\n\n$$\ny\n$$ (3)\n\nEnd.", tmp_path, AssetWriter(tmp_path))
    assert [b.kind for b in blocks] == ["formula", "text", "formula", "text"]


@pytest.mark.parametrize(
    "before, after, joined",
    [
        ("the bond price", "falls when yields rise.", ["the bond price falls when yields rise."]),
        ("the prepay-", "ment rate", ["the prepayment rate"]),
        ("It ends here.", "new text", ["It ends here.", "new text"]),
        ("the bond price", "Duration", ["the bond price", "Duration"]),
    ],
)
def test_paragraph_cut_by_a_page_break(before, after, joined):
    def on(page, text):
        return Block("text", text, page=page, source=Source("text", text, locations=(Location(page),)))

    blocks = [on(5, before)]
    _append_page(blocks, [on(6, after)])
    assert [b.md for b in blocks] == joined and Topic("T", [], blocks).pages == (5, 6)
    parts = [(loc.page, b.source.text.encode()[slice(*(loc.part or (0, None)))].decode()) for b in blocks for loc in b.source.locations]
    assert parts == [(5, before), (6, after)]  # as they stand on their pages
    assert [loc.hyphen for loc in blocks[0].source.locations][:1] == [joined == ["the prepayment rate"]]


# -- PaddleOCR (a stand-in process that speaks the worker's protocol)

WORKER = """
import sys
from pathlib import Path
print("model chatter on stdout")
print("@@doc2topics ready", flush=True)
for n, line in enumerate(sys.stdin, 1):
    folder = Path(line.strip()).with_suffix("")
    if {crash_on} == n:
        sys.exit("out of memory")
    if n != 2:  # page 2 is blank: PaddleOCR writes no file for it
        (folder / "imgs").mkdir(parents=True)
        (folder / "imgs/a.png").write_bytes(Path(line.strip()).read_bytes())
        (folder / "page.md").write_text("## Yield\\n\\n• First\\n\\no Second\\n\\n![](imgs/a.png)\\n")
    print("noise"); print("@@doc2topics", folder, flush=True)
"""


@pytest.fixture
def paddle(tmp_path, monkeypatch):
    import sys

    from doc2topics.ingest import paddle_ocr

    script = tmp_path / "worker.py"
    monkeypatch.setattr(paddle_ocr, "WORKER", script)
    monkeypatch.setenv("DOC2TOPICS_PADDLE_PYTHON", sys.executable)
    return lambda crash_on=0: script.write_text(WORKER.format(crash_on=crash_on))


def test_paddle_pages_become_blocks(paddle, tmp_path):
    paddle()
    blocks, _ = load_blocks(make_pdf(tmp_path / "a.pdf", 3), config("paddleocr"), tmp_path / "out", "0" * 64)
    assert [(b.kind, b.page) for b in blocks] == [(k, p) for p in (1, 3) for k in ("heading", "list", "picture")]
    assert blocks[1].md == "- First\n  - Second"
    assert (tmp_path / "out" / blocks[2].asset).exists()


def test_paddle_crash_is_explained_and_finished_pages_are_kept(paddle, tmp_path):
    src = make_pdf(tmp_path / "a.pdf", 3)
    paddle(crash_on=3)
    with pytest.raises(OcrError, match="exit code 1.*out of memory"):
        load_blocks(src, config("paddleocr"), tmp_path / "out", "0" * 64)
    assert sorted(p.parent.name for p in (tmp_path / "out/.cache").rglob("page.md")) == ["p0001", "p0002"]


def test_paddle_not_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("DOC2TOPICS_PADDLE_PYTHON", str(tmp_path / "missing"))
    with pytest.raises(RequirementError, match="pip install paddlepaddle"):
        load_blocks(make_pdf(tmp_path / "a.pdf", 1), config("paddleocr"), tmp_path / "out", "0" * 64)


def test_formula_crops_are_replaced_by_latex(tmp_path):
    from doc2topics.ingest.paddle_worker import read_formulas

    class Recognizer:
        def predict(self, path, batch_size):
            yield {"rec_formula": "" if "box_9" in path else r"\frac{1}{P}"}

    (tmp_path / "imgs").mkdir()
    for name in ("img_in_formula_box_1.jpg", "img_in_formula_box_9.jpg", "img_in_image_box_2.jpg"):
        (tmp_path / "imgs" / name).write_bytes(b"x")
    page = tmp_path / "page.md"
    page.write_text("A\n\n![](imgs/img_in_formula_box_1.jpg)\n\n![](imgs/img_in_formula_box_9.jpg)\n\n![](imgs/img_in_image_box_2.jpg)")
    read_formulas(page, Recognizer())
    assert page.read_text() == "A\n\n\n$$\n\\frac{1}{P}\n$$\n\n\n![](imgs/img_in_formula_box_9.jpg)\n\n![](imgs/img_in_image_box_2.jpg)"
    assert len(list((tmp_path / "imgs").iterdir())) == 2
