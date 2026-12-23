"""Stages are independent: stored, reused, resumed after a failure, and bounded in memory and requests."""

import json
import logging
import threading
import time

import pypdfium2 as pdfium
import pytest
from docling_core.types.doc import BoundingBox, DocItemLabel, DoclingDocument, ProvenanceItem, Size
from PIL import Image
from typer.testing import CliRunner

from doc2topics.bounded import run_bounded
from doc2topics.cli import app
from doc2topics.config import Config
from doc2topics.enrich import captions
from doc2topics.ingest import docling_io, ocr
from doc2topics.ingest.assets import AssetWriter
from doc2topics.ir import Block
from doc2topics.pipeline import convert
from doc2topics.stages import Outcome, StageStore, load_blocks, save_blocks


def make_pdf(path, pages):
    pdf = pdfium.PdfDocument.new()
    for _ in range(pages):
        pdf.new_page(200, 300)
    pdf.save(str(path))
    return path


def png(color) -> bytes:
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (80, 60), (color, 0, 0)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def book(tmp_path, monkeypatch):
    """A 4-page scan; `read` lists the pages the OCR engine was asked for, `asked` the pictures described."""

    class Book:
        src = make_pdf(tmp_path / "book.pdf", 4)
        out = tmp_path / "library" / "book"
        read, asked = [], []
        refuse: set = set()

        def engine(self, src, pages, model, max_requests):
            for n in pages:
                self.read.append(n)
                text = f"# Part {n}\n\n" + f"Duration is defined as price sensitivity number {n}. " * 8 + "\n\n![](p.png)\n"
                yield ocr.OcrPage(n, text, {"p.png": png(n)})

        def describe(self, image):
            n = image.getpixel((0, 0))[0]
            self.asked.append(n)
            if n in self.refuse:
                raise RuntimeError("try later")
            return f"Picture {n}."

        def convert(self, out=None, until="relate", **sections):
            sections = {"embeddings": {"provider": "none"}, "vlm": {"provider": "openai"}, **sections}
            sections.setdefault("chunking", {"max_tokens": 90, "min_tokens": 20})
            return convert(self.src, out or self.out, Config.load(None, pdf={"ocr": True, "ocr_engine": "mistral"}, **sections), until=until)

        def status(self, out=None):
            steps = json.loads(((out or self.out) / ".cache/stages/last_run.json").read_text())["stages"]
            return {s["stage"]: s["status"] for s in steps}

        def files(self, out=None):
            out = out or self.out
            return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts and p.name != "manifest.json"}

    b = Book()
    monkeypatch.setattr(ocr, "_engine", lambda name: b.engine)
    monkeypatch.setattr(captions, "make_captioner", lambda cfg: b)
    return b


# -- reuse


def test_unchanged_run_does_nothing_again_and_gives_the_same_files(book):
    book.convert()
    assert book.status() == {"read": "done", "formulas": "skipped", "captions": "done", "segment": "done", "render": "done", "relate": "done"}
    first = book.files()
    book.convert()
    assert book.status() == {"read": "reused", "formulas": "skipped", "captions": "reused", "segment": "reused", "render": "done", "relate": "reused"}
    assert book.files() == first and len(book.read) == 4 and len(book.asked) == 4


def test_a_changed_setting_only_redoes_what_depends_on_it(book, tmp_path):
    book.convert()
    sizes = {"max_tokens": 500, "min_tokens": 300}
    book.convert(chunking=sizes)
    assert book.status() == {"read": "reused", "formulas": "skipped", "captions": "reused", "segment": "done", "render": "done", "relate": "done"}
    book.convert(out=tmp_path / "elsewhere" / "book", chunking=sizes)
    assert book.files() == book.files(tmp_path / "elsewhere" / "book")  # reused input = fresh input

    book.convert(chunking=sizes, relate={"max_concept_edges": 1})
    assert [s for s, status in book.status().items() if status == "done"] == ["render", "relate"]
    book.convert()  # back to the first settings: still stored
    assert book.status()["segment"] == book.status()["relate"] == "reused"


def test_changed_output_of_one_stage_reaches_the_next(book, monkeypatch):
    book.convert()
    store = StageStore(book.out / ".cache")
    for r in store.records():
        if r["stage"] == "read":
            store.delete("read", r["key"])
    book.convert()
    assert book.status()["read"] == "done" and book.status()["captions"] == "reused"  # same content again
    page = next((book.out / ".cache").glob("ocr-*/p0002/page.md"))
    page.write_text(page.read_text().replace("Duration", "Convexity"))
    for r in store.records():
        store.delete("read", r["key"])
    book.convert()
    assert book.status()["captions"] == book.status()["segment"] == "done" and len(book.read) == 4
    assert any(b"Convexity" in data for data in book.files().values())


def test_a_damaged_result_is_not_reused(book):
    book.convert()
    next((book.out / ".cache/stages/captions").glob("*/assets/fig-0002.png")).unlink()
    book.convert()
    assert book.status()["read"] == "reused" and book.status()["captions"] == "done"


def test_editing_published_files_does_not_touch_the_stored_ones(book):
    book.convert()
    first = book.files()
    for p in [*book.out.glob("*.md"), *(book.out / "assets").iterdir()]:
        p.write_bytes(b"edited")
    book.convert()
    assert book.files() == first


# -- failures and logs


def test_failure_is_recorded_and_the_next_run_goes_on_there(book, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr("doc2topics.pipeline.segment", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            book.convert()
    store = StageStore(book.out / ".cache")
    assert book.status() == {"read": "done", "formulas": "skipped", "captions": "done", "segment": "failed"}
    records = {r["stage"]: r for r in store.records()}
    assert records["segment"]["error"] == "division by zero"
    assert "ZeroDivisionError" in store.log_text("segment", records["segment"]["key"])
    assert "4 of 4 pictures described" in store.log_text("captions", records["captions"]["key"])  # logged on success too
    book.convert()
    assert book.status()["captions"] == "reused" and book.status()["segment"] == "done"


def test_only_missing_descriptions_are_asked_again(book):
    book.refuse = {2}
    book.convert()
    assert book.status()["captions"] == "incomplete" and sorted(book.asked) == [1, 2, 3, 4]
    assert b"Picture 1." in b"".join(book.files().values())  # the run still finished
    book.refuse = set()
    book.convert()
    assert book.status()["captions"] == "done" and sorted(book.asked) == [1, 2, 2, 3, 4]
    assert b"Picture 2." in b"".join(book.files().values())


def test_stopping_after_a_stage_and_going_on(book):
    assert book.convert(until="read") == {} and book.status() == {"read": "done"}
    assert not list(book.out.glob("*.md"))
    assert book.convert()["topics"] and book.status()["read"] == "reused"


def test_each_conversion_logs_to_its_own_file(tmp_path):
    def work(name):
        def inner(folder):
            for _ in range(20):
                logging.getLogger("doc2topics.x").info("from %s", name)
                time.sleep(0.001)
            return Outcome()

        return inner

    stores = {n: StageStore(tmp_path / n) for n in ("a", "b")}
    threads = [threading.Thread(target=s.run, args=("read", {}, "", work(n))) for n, s in stores.items()]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for n, s in stores.items():
        text = s.log_text("read", s.records()[0]["key"])
        assert text.count(f"from {n}") == 20 and text.count("from ") == 20


def test_command_line_lists_stages_and_logs(book):
    book.convert()
    listing = CliRunner().invoke(app, ["stages", str(book.out)])
    assert listing.exit_code == 0 and "4 of 4 pictures described" in listing.output
    assert "blocks extracted" in CliRunner().invoke(app, ["stages", str(book.out), "--log", "read"]).output


def test_blocks_survive_storage(tmp_path):
    (tmp_path / "crops").mkdir()
    Image.new("RGB", (4, 4)).save(tmp_path / "crops/crop-0001.png")
    blocks = [
        Block("heading", "A", level=2, page=3, size=11.5, pinned=True),
        Block("picture", "", asset="assets/fig-0001.png", caption="C", description="D"),
        Block("text", "a = b", suspect=True, image=tmp_path / "crops/crop-0001.png"),
    ]
    save_blocks(tmp_path, blocks, "T")
    assert load_blocks(tmp_path) == (blocks, "T")


# -- bounded requests


def test_items_are_loaded_only_when_a_slot_is_free():
    loaded, finished, most = [], [], 0

    def items():
        for i in range(12):
            loaded.append(i)
            yield i

    for i, _ in run_bounded(lambda i: time.sleep(0.002), items(), 3):
        finished.append(i)
        most = max(most, len(loaded) - len(finished))
    assert sorted(finished) == list(range(12)) and most <= 3


def test_after_an_error_running_calls_still_count():
    started, got = [], []
    both = threading.Barrier(2)

    def work(i):
        started.append(i)
        both.wait(5)
        if i == 0:
            raise ValueError("no")
        time.sleep(0.05)  # still running when the other one fails
        return i

    with pytest.raises(ValueError, match="no"):
        for item, _ in run_bounded(work, range(10), 2):
            got.append(item)
    assert got == [1] and sorted(started) == [0, 1]


# -- docling in batches


class FakeDocling:
    """One paragraph per page; the paragraph of page 4 goes on on page 5."""

    def __init__(self):
        self.ranges, self.fail_at, self.unreadable = [], None, set()

    def convert(self, src, page_range):
        first, last = page_range
        self.ranges.append(page_range)
        if self.fail_at is not None and first >= self.fail_at:
            raise MemoryError("out of memory")
        doc = DoclingDocument(name="x")
        for n in range(first, last + 1):
            doc.add_page(page_no=n, size=Size(width=200, height=300))
            text = {4: "The price of the", 5: "bond falls."}.get(n, f"Page {n}.")
            doc.add_text(DocItemLabel.TEXT, text, prov=ProvenanceItem(page_no=n, bbox=BoundingBox(l=0, t=9, r=9, b=0), charspan=(0, 1)))
        errors = [type("E", (), {"error_message": "bad page"})] if self.unreadable & set(range(first, last + 1)) else []
        return type("Result", (), {"document": doc, "errors": errors})()


@pytest.fixture
def docling(monkeypatch):
    fake = FakeDocling()
    monkeypatch.setattr(docling_io, "make_converter", lambda cfg: fake)
    return fake


def texts(doc, tmp_path):
    return [(b.page, b.md) for b in docling_io.docling_to_blocks(doc, AssetWriter(tmp_path))]


def test_docling_reads_batches_and_joins_them(docling, tmp_path):
    src, cache = make_pdf(tmp_path / "a.pdf", 9), tmp_path / "c" / "docling-x.json"
    pdf = Config.load(None, pdf={"page_range": (3, 8)}).pdf
    expected = [(3, "Page 3."), (4, "The price of the bond falls."), (6, "Page 6."), (7, "Page 7."), (8, "Page 8.")]
    doc = docling_io.convert_cached(src, pdf, cache, 2)
    assert docling.ranges == [(3, 4), (5, 6), (7, 8)]
    assert texts(doc, tmp_path) == expected and sorted(doc.pages) == [3, 4, 5, 6, 7, 8]
    assert texts(docling_io.convert_cached(src, pdf, cache, 2), tmp_path) == expected
    assert len(docling.ranges) == 3 and not docling_io.parts_folder(cache).exists()


def test_docling_goes_on_after_the_last_finished_batch(docling, tmp_path):
    src, cache, pdf = make_pdf(tmp_path / "a.pdf", 7), tmp_path / "docling-x.json", Config().pdf
    docling.fail_at = 4
    with pytest.raises(MemoryError):
        docling_io.convert_cached(src, pdf, cache, 3)
    docling.fail_at, docling.ranges = None, []
    doc = docling_io.convert_cached(src, pdf, cache, 2)  # "lower it if memory runs out"
    assert docling.ranges == [(4, 5), (6, 7)] and sorted(doc.pages) == list(range(1, 8))


def test_pages_docling_could_not_read_are_tried_again(docling, tmp_path):
    src, cache, pdf = make_pdf(tmp_path / "a.pdf", 4), tmp_path / "docling-x.json", Config().pdf
    docling.unreadable = {3}
    docling_io.convert_cached(src, pdf, cache, 2)
    assert not cache.exists()
    docling.unreadable, docling.ranges = set(), []
    docling_io.convert_cached(src, pdf, cache, 2)
    assert docling.ranges == [(3, 4)] and cache.exists()


def test_only_one_rendered_page_is_kept(tmp_path):
    doc = DoclingDocument(name="x")
    for n in range(1, 4):
        doc.add_page(page_no=n, size=Size(width=200, height=300))
    images = docling_io.PageImages(doc, make_pdf(tmp_path / "a.pdf", 3))
    crops = [images.crop(n, (10, 10, 50, 20)) for n in (1, 1, 2, 3)]
    assert all(c.width > 100 for c in crops) and images._latest[0] == 3
    images.close()
