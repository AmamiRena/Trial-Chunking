"""Stages are independent: stored, reused, resumed after a failure, and bounded in memory and requests."""

import json
import logging
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from types import SimpleNamespace

import pypdfium2 as pdfium
import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)
from PIL import Image
from typer.testing import CliRunner

from doc2topics import ir
from doc2topics.bounded import run_bounded
from doc2topics.cli import app
from doc2topics.config import Config
from doc2topics.enrich import captions, formulas
from doc2topics.evidence import Location, Source, identify
from doc2topics.ingest import docling_io, ocr
from doc2topics.ingest.assets import AssetWriter
from doc2topics.ingest.pages import ReadingError
from doc2topics.ir import Answer, Block, Topic
from doc2topics.pipeline import convert, relate_again
from doc2topics.publish import OutputConflict, PreviewKept, resolve_export
from doc2topics.stages import Outcome, StageStore, load_blocks, load_topics, save_blocks, save_topics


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
def book(tmp_path, monkeypatch, available):
    """A 4-page scan; `read` lists the pages the OCR engine was asked for, `asked` the pictures described."""

    class Book:
        src = make_pdf(tmp_path / "book.pdf", 4)
        out = tmp_path / "library" / "book"
        read, asked = [], []
        refuse: set = set()

        def engine(self, src, pages, model, max_requests):
            for n in pages:
                self.read.append(n)
                text = f"# Lesson {n}\n\n" + f"Duration is defined as price sensitivity number {n}. " * 8 + "\n\n![](p.png)\n"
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
            """What is published: no stored stages or versions, and no manifest, which has a time in it."""
            found = (p.relative_to(out) for p in out.rglob("*") if p.is_file())
            return {p.as_posix(): (out / p).read_bytes() for p in found if not p.parts[0].startswith(".") and p.name != "manifest.json"}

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
    edited = [*book.out.glob("*.md"), *(book.out / "assets").iterdir()]
    for p in edited:
        p.write_bytes(b"edited")
    with pytest.raises(OutputConflict):
        book.convert()
    assert all(p.read_bytes() == b"edited" for p in edited)
    for p in edited:
        p.unlink()  # or moved somewhere else
    book.convert()
    assert book.files() == first and set(book.status().values()) == {"reused", "skipped", "done"} and book.status()["captions"] == "reused"


@pytest.fixture
def provider(monkeypatch, fake_embedder):
    """Stands in for every embedding provider; `built` lists those that were loaded, `asked` the texts of each request."""

    class Provider:
        built, asked = [], []

        def embed_documents(self, texts):
            self.asked.append(list(texts))
            return fake_embedder.embed_documents(texts)

    monkeypatch.setattr("doc2topics.segment.embeddings.make_embeddings", lambda cfg: Provider.built.append(cfg.provider) or Provider())
    return Provider


def test_no_embedding_model_is_loaded_when_nothing_depends_on_it(book, provider):
    book.convert(embeddings={"provider": "openai"}, relate={"similarity": False}, chunking={"max_tokens": 500, "min_tokens": 20})
    assert book.status()["segment"] == "done" and len(book.files()) > 4 and provider.built == provider.asked == []


def test_one_decision_only_embeds_its_own_texts(tmp_path, provider, available):
    src = tmp_path / "notes.md"
    src.write_text(f"# Bonds\n\n{'alpha ' * 60}\n\n## Detail\n\nbeta beta\n\n# Loans\n\n{'beta ' * 60}\n\n# Rates\n\n{'gamma ' * 60}\n")
    cfg = Config.load(None, embeddings={"provider": "openai"}, relate={"similarity": False}, chunking={"max_tokens": 200, "min_tokens": 20, "split_level": 2})
    topics = convert(src, tmp_path / "out", cfg)["topics"]
    assert [t["title"] for t in topics] == ["Bonds", "Loans", "Rates"]
    assert provider.built == ["openai"] and [[t.split()[0] for t in texts] for texts in provider.asked] == [["Bonds", "Detail", "Loans"]]


def test_embedding_goes_on_after_the_last_answer(tmp_path, provider, available, monkeypatch, fake_embedder):
    """Every answer may have been paid for, so each is stored at once, also in a stage that fails."""
    monkeypatch.setattr("doc2topics.segment.embeddings.MAX_TEXTS", 4)
    src = tmp_path / "notes.md"
    src.write_text("# Bonds\n\n" + "\n\n".join(f"{word}{i} " * 40 for word in ("alpha", "beta") for i in range(5)))
    cfg = Config.load(None, embeddings={"provider": "openai"}, relate={"similarity": False}, chunking={"max_tokens": 600, "min_tokens": 50})
    answer = provider.embed_documents

    def twice(self, texts):
        if len(provider.asked) == 2:
            raise ConnectionError("no answer")
        return answer(self, texts)

    with monkeypatch.context() as m:
        m.setattr(provider, "embed_documents", twice)
        with pytest.raises(ConnectionError):
            convert(src, tmp_path / "out", cfg)
    assert [len(texts) for texts in provider.asked] == [4, 4]
    topics = convert(src, tmp_path / "out", cfg)["topics"]
    assert [len(texts) for texts in provider.asked] == [4, 4, 2] and len({t for texts in provider.asked for t in texts}) == 10
    fresh = convert(src, tmp_path / "fresh", cfg)["topics"]
    assert topics == fresh and len(topics) == 2 and topics[1]["split_reason"] == "topic_shift"


def test_how_much_a_model_reads_is_part_of_the_result(book, provider, available):
    options = dict(embeddings={"provider": "openai"}, relate={"similarity": False}, chunking={"max_tokens": 200, "min_tokens": 20})
    book.convert(**options)
    book.convert(**options)
    assert book.status()["segment"] == "reused"
    book.convert(**options | {"embeddings": {"provider": "openai", "piece_tokens": 50}})
    assert book.status()["segment"] == "done" and book.status()["captions"] == "reused"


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


LOGGERS = [logging.getLogger(name) for name in ("doc2topics", "docling")]


@pytest.fixture
def logger_state():
    """The program's own log levels and handlers, which must be the same afterwards."""
    levels = [lg.level for lg in LOGGERS]
    LOGGERS[0].setLevel(logging.ERROR)
    before = [(lg.level, list(lg.handlers)) for lg in LOGGERS]
    yield
    after = [(lg.level, list(lg.handlers)) for lg in LOGGERS]
    for lg, level in zip(LOGGERS, levels):
        lg.setLevel(level)
    assert after == before


def say(name, times=20):
    for _ in range(times):
        logging.getLogger("doc2topics.x").info("from %s", name)


@pytest.mark.parametrize("a_fails", [False, True])
def test_each_conversion_logs_to_its_own_file(tmp_path, logger_state, a_fails):
    """A starts, B starts, A ends, and only then B reports: A must not take the log level away with it."""
    a_started, b_started = threading.Event(), threading.Event()

    def a(folder):
        a_started.set()
        assert b_started.wait(10)
        say("a")
        if a_fails:
            raise ValueError("no")
        return Outcome()

    def nested(folder):
        for _ in run_bounded(lambda _: say("b", 1), range(10), 3):  # worker threads belong to the run as well
            pass
        return Outcome()

    def b(folder):
        b_started.set()
        threads["a"].join(10)
        assert not threads["a"].is_alive()
        say("b", 10)
        StageStore(tmp_path / "nested").run("read", {}, "", nested)
        return Outcome()

    def run(name, work):
        try:
            StageStore(tmp_path / name).run("read", {}, "", work)
        except ValueError:
            pass

    threads = {name: threading.Thread(target=run, args=(name, work)) for name, work in (("a", a), ("b", b))}
    threads["a"].start()
    assert a_started.wait(10)
    threads["b"].start()
    threads["b"].join(20)
    assert not threads["b"].is_alive()

    def logged(name):
        store = StageStore(tmp_path / name)
        return store.log_text("read", store.records()[0]["key"])

    for name in "ab":
        assert logged(name).count(f"from {name}") == 20 and logged(name).count("from ") == 20
    assert logged("nested").count("from ") == 10
    assert ("ValueError" in logged("a")) == a_fails


def test_messages_without_a_run_are_never_put_in_the_wrong_log(tmp_path, logger_state, caplog):
    """Docling's own threads don't say which conversion they work for."""

    def from_a_foreign_thread(text):
        thread = threading.Thread(target=logging.getLogger("docling.x").warning, args=(text,))
        thread.start()
        thread.join()

    def outer(folder):
        from_a_foreign_thread("only one is running")
        inner = threading.Thread(target=StageStore(tmp_path / "b").run, args=("read", {}, "", second))
        inner.start()
        inner.join(10)
        return Outcome()

    def second(folder):
        from_a_foreign_thread("could be either")
        return Outcome()

    StageStore(tmp_path / "a").run("read", {}, "", outer)
    logs = "".join(p.read_text() for p in tmp_path.rglob("log.txt"))
    assert "only one is running" in logs and "could be either" not in logs
    assert "could be either" in caplog.text  # the log of the process still has it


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


def filled(cls, **given):
    """An object with something other than the default in every field, so that none can be forgotten."""
    values = {}
    for f in fields(cls):
        types = {"str": f"some {f.name}", "int": 3, "float": 1.5, "bool": True, "list[str]": ["a", "b"], "tuple[int, int]": (2, 5)}
        values[f.name] = given[f.name] if f.name in given else types[f.type.removesuffix(" | None")]
    return cls(**values)


def test_every_field_survives_storage(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/fig-0001.png").touch()
    place = filled(Location, box=(1.0, 2.0, 3.5, 4.0), lines=(3, 9))
    source = filled(Source, locations=(place, Location(7), Location(artifact="a.md", lines=(1, 1))))
    block = filled(Block, kind="text", image=tmp_path / "assets/fig-0001.png", source=source, answer=filled(Answer))
    save_blocks(tmp_path, [block], None)
    assert load_blocks(tmp_path) == ([block], None)
    topic = filled(Topic, blocks=[block])
    save_topics(tmp_path, [topic, Topic("Plain", [], [Block("text", "x")])])
    assert load_topics(tmp_path) == [topic, Topic("Plain", [], [Block("text", "x")])]


def test_another_token_counter_splits_again(book, monkeypatch):
    """The real one has to be downloaded once. Without a network there is only an estimate."""
    book.convert()
    encoder = ir._encoder()
    monkeypatch.setattr(ir, "_encoder", lambda: None)
    book.read.clear()
    book.convert()
    offline = resolve_export(book.out)
    assert book.read == [] and (book.status()["read"], book.status()["segment"]) == ("reused", "done")
    assert offline.manifest["token_counter"] == "characters/4"
    records, topic = offline.blocks(), offline.manifest["topics"][0]
    assert topic["tokens"] == sum(len(records[i]["text"] + records[i].get("description", "")) // 4 for i in topic["blocks"])
    monkeypatch.setattr(ir, "_encoder", lambda: encoder)
    book.convert()
    assert book.status()["segment"] == "reused" and resolve_export(book.out).manifest["token_counter"] == "cl100k_base"


def test_other_links_do_not_change_what_was_read(book):
    book.convert()
    before = (book.out / "blocks.jsonl").read_bytes()
    book.read.clear()
    book.asked.clear()
    book.convert(relate={"references": False, "aliases": {"Duration": ["price sensitivity"]}})
    assert book.read == book.asked == [] and book.status()["segment"] == "reused" and book.status()["relate"] == "done"
    assert (book.out / "blocks.jsonl").read_bytes() == before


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
        self.empty, self.blank, self.messages = set(), set(), ["bad page"]

    def convert(self, src, page_range, raises_on_error):
        first, last = page_range
        self.ranges.append(page_range)
        if self.fail_at is not None and first >= self.fail_at:
            raise MemoryError("out of memory")
        doc = DoclingDocument(name="x")
        for n in range(first, last + 1):
            if n in self.empty:
                continue
            doc.add_page(page_no=n, size=Size(width=200, height=300))
            if n in self.blank:
                continue
            text = {4: "The price of the", 5: "bond falls."}.get(n, f"Page {n}.")
            doc.add_text(DocItemLabel.TEXT, text, prov=ProvenanceItem(page_no=n, bbox=BoundingBox(l=0, t=9, r=9, b=0), charspan=(0, len(text))))
        bad = self.unreadable & set(range(first, last + 1))
        return SimpleNamespace(document=doc, errors=[SimpleNamespace(error_message=m) for m in self.messages if bad])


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


class DoclingWithoutModels:
    """Docling's own code puts the document together from what is given for each page as (label, text)."""

    def __init__(self, pages):
        self.pages = pages

    def convert(self, src, page_range, raises_on_error):
        order = pytest.importorskip("docling.models.stages.reading_order.readingorder_model")  # elsewhere in other versions
        from docling.datamodel.base_models import Cluster, FigureElement, TextElement

        elements, pages = [], []
        for n in range(page_range[0], page_range[1] + 1):
            pages.append(SimpleNamespace(page_no=n, size=Size(width=200, height=300)))
            for k, (label, text) in enumerate(self.pages.get(n, [("text", f"Page {n}.")])):
                box = BoundingBox(l=20, t=20 + 30 * k, r=180, b=40 + 30 * k, coord_origin=CoordOrigin.TOPLEFT)
                kind = FigureElement if label == "picture" else TextElement
                elements.append(kind(label=label, id=k, page_no=n, text=text, cluster=Cluster(id=k, label=label, bbox=box)))
        given = SimpleNamespace(file=src, document_hash=1)
        result = SimpleNamespace(pages=pages, assembled=SimpleNamespace(elements=elements), input=given)
        return SimpleNamespace(document=order.ReadingOrderModel(order.ReadingOrderOptions())(result), errors=[])


CUT = {  # what stands on the pages from 5 on -> how it is shown, and on which pages
    "word": ([[("text", "Falling rates raise the prepay-")], [("text", "ment rate.")]], [("Falling rates raise the prepayment rate.", [5, 6])]),
    "name": ([[("text", "This is Black-")], [("text", "Scholes.")]], [("This is Black-Scholes.", [5, 6])]),
    "soft hyphen": ([[("text", "the prepay\u00ad")], [("text", "ment rate.")]], [("the prepayment rate.", [5, 6])]),
    "over a footnote": ([[("text", "It pays the coupon,"), ("footnote", "1 A note.")], [("page_header", "Bonds"), ("text", "Then it ends.")]],
                        [("It pays the coupon, Then it ends.", [5, 6]), ("1 A note.", [5])]),
    "over a picture": ([[("text", "Zürich says the")], [("picture", "")], [("text", "é is a letter.")]], [("Zürich says the é is a letter.", [5, 7])]),
    "three pages": ([[("text", "one and")], [("text", "two and")], [("text", "three.")]], [("one and two and three.", [5, 6, 7])]),
    "a new section": ([[("text", "one and")], [("section_header", "Two"), ("text", "two.")]], [("one and", [5]), ("Two", [6]), ("two.", [6])]),
    "a new sentence": ([[("text", "It ends here.")], [("text", "new text.")]], [("It ends here.", [5]), ("new text.", [6])]),
}  # fmt: skip


@pytest.mark.parametrize("case", CUT)
def test_the_size_of_the_batches_does_not_show(monkeypatch, tmp_path, case):
    pages, expected = CUT[case]
    fake = DoclingWithoutModels(dict(enumerate(pages, 5)))
    monkeypatch.setattr(docling_io, "make_converter", lambda cfg: fake)
    src, results = make_pdf(tmp_path / "a.pdf", 8), []
    pdf = Config.load(None, pdf={"page_range": (5, 4 + max(len(pages), 3))}).pdf
    for size in (16, 1):
        cache = tmp_path / f"docling-{size}.json"
        for _ in ("read", "stored"):
            results.append(docling_io.docling_to_blocks(docling_io.convert_cached(src, pdf, cache, size), AssetWriter(tmp_path)))
            identify(results[-1], "0" * 64)
    assert [(b.md, b.pages) for b in results[0] if b.md != f"Page {b.page}."] == expected
    assert all(r == results[0] for r in results[1:])

    whole = results[0][0].source  # and what was there before is still known
    assert whole.text == "\n".join(text for page in pages for label, text in page if label == "text")[: len(whole.text)]
    if len(expected[0][1]) > 1:
        data, words = whole.text.encode(), [text for page in pages for label, text in page if label == "text"]
        assert [data[slice(*loc.part)].decode() for loc in whole.locations] == words and all(loc.box for loc in whole.locations)
    assert [loc.hyphen for loc in whole.locations][:1] == [case in ("word", "soft hyphen")]


def test_the_caption_of_a_docling_table_is_shown_once(tmp_path):
    doc = DoclingDocument(name="x")
    cells = [TableCell(text=t, start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=0, end_col_offset_idx=1) for r, t in enumerate(["Rate", "a|b"])]
    doc.add_table(TableData(num_rows=2, num_cols=1, table_cells=cells), caption=doc.add_text(DocItemLabel.CAPTION, "Table 1: Yields"))
    (table,) = docling_io.docling_to_blocks(doc, AssetWriter(tmp_path))
    assert (table.md, table.caption) == ("| Rate |\n| --- |\n| a&#124;b |", "Table 1: Yields")  # docling's way to write a |


def test_joined_results_of_earlier_versions_are_put_right(docling, tmp_path):
    """They kept the text of both parts, but the place of the first one only."""
    src, cache = make_pdf(tmp_path / "a.pdf", 5), tmp_path / "docling-x.json"
    new = docling_io.docling_to_blocks(docling_io.convert_cached(src, Config().pdf, cache, 4), AssetWriter(tmp_path))
    doc = DoclingDocument.load_from_json(cache)
    first, second = doc.texts[3], doc.texts[4]
    before, after = "The price of the", "bond falls."
    first.text, first.orig, first.prov, second.orig = f"{before} {after}", before, first.prov[:1], after
    second.prov = [ProvenanceItem(page_no=5, bbox=BoundingBox(l=0, t=9, r=9, b=0), charspan=(0, len(after)))]
    doc.save_as_json(cache)
    cache.with_suffix(".version").write_text("2.73.1")

    docling.ranges.clear()
    old = docling_io.docling_to_blocks(docling_io.convert_cached(src, Config().pdf, cache, 4), AssetWriter(tmp_path))
    assert old == new and docling.ranges == []
    assert [b.pages for b in new] == [[1], [2], [3], [4, 5]] and docling_io.docling_version(cache) == "2.73.1"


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


def test_pages_of_which_nothing_was_read_are_no_result(docling, tmp_path):
    """As with a torch and a numpy that don't fit: docling lists the pages, but its models fail on every one."""
    src, cache, pdf = make_pdf(tmp_path / "a.pdf", 4), tmp_path / "docling-x.json", Config().pdf
    docling.blank = docling.unreadable = {1, 2, 3, 4}
    with pytest.raises(ReadingError, match="could not read any page of a.pdf: bad page"):
        docling_io.convert_cached(src, pdf, cache, 2)
    docling.blank = docling.unreadable = {1, 2}
    assert texts(docling_io.convert_cached(src, pdf, cache, 2), tmp_path) == [(3, "Page 3."), (4, "The price of the")]
    assert docling_io.unread_pages(cache) == [[1, 2]] and not cache.exists()
    docling.blank, docling.unreadable = {1, 2, 3, 4}, set()  # empty pages that were read are fine
    assert texts(docling_io.convert_cached(src, pdf, tmp_path / "docling-y.json", 2), tmp_path) == []


@pytest.mark.parametrize("version, compiles", [("2.2.2", False), ("2.3.1+cpu", False), ("2.4.0", True), ("2.10.1", True)])
def test_models_are_not_compiled_with_an_old_torch(monkeypatch, version, compiles):
    """On an Intel Mac that fails on Python 3.12, and on 3.10 reading a formula never ends."""
    torch = SimpleNamespace(__version__=version, compile=lambda model: f"compiled {model}", compiler=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", torch)
    docling_io._skip_torch_compile_if_unsupported()
    assert torch.compile("model") == ("compiled model" if compiles else "model")
    assert torch.compiler.is_compiling() is False


# -- a conversion where something is missing


class Course:
    """A PDF of six pages read by docling, two at a time. Page 2 has a picture, page 3 a formula that comes out garbled.

    `broken`: pages on which docling fails. `ranges`: what it was asked to read. `answers`: of the models, by feature."""

    titles = ["Bonds", "Rates", "Loans", "Swaps", "Stocks", "Funds"]  # one on each page

    def __init__(self, tmp_path, monkeypatch):
        self.src, self.out = make_pdf(tmp_path / "course.pdf", 6), tmp_path / "library" / "course"
        self.broken, self.ranges, self.asked, self.answers = set(), [], [], {}
        monkeypatch.setattr(docling_io, "make_converter", lambda cfg: SimpleNamespace(convert=self.read))
        monkeypatch.setattr(captions, "make_captioner", lambda cfg: SimpleNamespace(describe=lambda image: self.answer("picture")))
        monkeypatch.setattr(formulas, "make_transcriber", lambda *a: SimpleNamespace(describe=lambda image: self.answer("formula")))

    def answer(self, what):
        self.asked.append(what)
        if isinstance(self.answers[what], Exception):
            raise self.answers[what]
        return self.answers[what]

    def read(self, src, page_range, raises_on_error):
        assert not raises_on_error
        self.ranges.append(page_range)
        doc, errors = DoclingDocument(name="x"), []
        for n in range(page_range[0], page_range[1] + 1):
            if n in self.broken:
                errors.append(SimpleNamespace(error_message=f"Page {n}: cannot read {src.resolve()}"))
                continue
            doc.add_page(page_no=n, size=Size(width=200, height=300))
            box = BoundingBox(l=20, t=20, r=180, b=40, coord_origin=CoordOrigin.TOPLEFT)
            place = ProvenanceItem(page_no=n, bbox=box, charspan=(0, 1))
            doc.add_heading(self.titles[n - 1], prov=place)
            doc.add_text(DocItemLabel.TEXT, f"{self.titles[n - 1]} are explained here, " + "with an example of their price and yield. " * 5, prov=place)
            if n == 2:
                doc.add_picture(image=ImageRef.from_pil(Image.new("RGB", (80, 60), (n, 0, 0)), dpi=72), prov=place)
            if n == 3:
                doc.add_text(DocItemLabel.FORMULA, r"L T V = \frac { \L L o a n \ A m o u n t } { V }", orig="LTV = Loan Amount V", prov=place)
        return SimpleNamespace(document=doc, errors=errors)

    def config(self, **pdf):
        return Config.load(
            None, embeddings={"provider": "none"}, vlm={"provider": "openai"}, resources={"batch_pages": 2},
            chunking={"max_tokens": 120, "min_tokens": 20}, pdf={"formula_repair": "openai", **pdf},
        )  # fmt: skip

    def convert(self, **pdf):
        self.ranges.clear(), self.asked.clear()
        return convert(self.src, self.out, self.config(**pdf))

    def status(self):
        steps = json.loads((self.out / ".cache/stages/last_run.json").read_text())["stages"]
        return {s["stage"]: s["status"] for s in steps}

    def topics(self):
        return [t["title"] for t in resolve_export(self.out).manifest["topics"]]


@pytest.fixture
def course(tmp_path, monkeypatch, available):
    return Course(tmp_path, monkeypatch)


def test_a_retry_only_does_what_is_missing_and_replaces_the_preview(course):
    course.broken, course.answers = {5, 6}, {"picture": RuntimeError("try later"), "formula": "NONE"}
    first = course.convert()
    quality, records = first["quality"], resolve_export(course.out).blocks()
    assert course.ranges == [(1, 2), (3, 4), (5, 6)] and sorted(course.asked) == ["formula", "picture"]
    assert quality["status"] == "preview" and quality["pages"] == {"requested": [[1, 6]], "unread": [[5, 6]]}
    assert [records[i]["kind"] for i in quality["pending"]] == ["picture"]
    ((rejected,),) = [quality["rejected"]]
    assert records[rejected]["text"] == r"$$\nL T V = \frac { \L L o a n \ A m o u n t } { V }\n$$".replace(r"\n", "\n")
    assert records[rejected]["quality"] == {"status": "rejected", "reason": "no_formula"}
    assert course.topics() == course.titles[:4]
    status = course.status()
    assert (status["read"], status["formulas"], status["captions"]) == ("incomplete", "done", "incomplete")
    assert "pages 5-6 could not be read" in (course.out / "00_index.md").read_text()

    relate_again(course.out, Config())  # knows nothing about pages, but doesn't forget them either
    assert resolve_export(course.out).manifest["quality"] == quality

    course.broken, course.answers["picture"] = set(), "A yield curve."
    second = course.convert()
    assert course.ranges == [(5, 6)] and course.asked == ["picture"]
    assert second["quality"]["status"] == "warnings" and second["quality"]["pages"]["unread"] == []
    assert (second["quality"]["pending"], second["quality"]["rejected"]) == ([], [rejected])
    assert course.topics() == course.titles and set(course.status().values()) == {"done"}

    course.convert()
    assert course.ranges == course.asked == []


def test_a_complete_version_stays_when_pages_fail_later(course):
    course.answers = {"picture": "A yield curve.", "formula": "x = 1"}
    complete = course.convert()
    before = {p: p.read_bytes() for p in course.out.glob("*") if p.is_file()}
    course.broken = {4}
    with pytest.raises(PreviewKept, match="Page 4 could not be read completely.*the version you have stays"):
        course.convert(table_mode="fast")  # has to read it again
    assert course.ranges == [(1, 2), (3, 4), (5, 6)] and course.asked == []
    assert {p: p.read_bytes() for p in course.out.glob("*") if p.is_file()} == before
    assert resolve_export(course.out).manifest["export_id"] == complete["export_id"]
    (preview,) = [p for p in (course.out / ".revisions").iterdir() if p.name != complete["export_id"]]
    kept = resolve_export(course.out, preview.name).manifest
    assert kept["quality"]["status"] == "preview" and kept["quality"]["pages"]["unread"] == [[4, 4]] and len(kept["topics"]) == 5

    course.broken = set()
    again = course.convert(table_mode="fast")
    assert course.ranges == [(3, 4)] and again["quality"]["status"] == "warnings" and len(again["topics"]) == 6
    assert resolve_export(course.out).manifest["export_id"] == again["export_id"]


def test_a_document_without_a_readable_page_is_an_error(course):
    course.broken = {1, 2, 3, 4, 5, 6}
    with pytest.raises(ReadingError, match="could not read any page of course.pdf: Page"):
        course.convert()
    assert resolve_export(course.out) is None and course.asked == []


def test_command_line_api_and_web_app_say_the_same(course, tmp_path, monkeypatch):
    testclient = pytest.importorskip("fastapi.testclient")
    from doc2topics import api
    from doc2topics.web.routes import Workspace, get_workspace

    course.broken, course.answers = {5, 6}, {"picture": RuntimeError("try later")}
    settings = tmp_path / "config.yaml"
    settings.write_text(course.config(formula_repair="none").model_dump_json())
    command = ["convert", str(course.src), "-o", str(course.out), "-c", str(settings)]
    run = CliRunner().invoke(app, command)
    messages = resolve_export(course.out).manifest["quality"]["messages"]
    assert [m[:42] for m in messages] == ["This is a preview: pages 5-6 could not be ", "1 passage should be checked: a formula may", "A question to a model got no answer. Conve"]
    assert run.exit_code == 0 and [line for line in run.output.splitlines() if line.startswith("- ")] == [f"- {m}" for m in messages]

    with ThreadPoolExecutor(1) as executor:
        ws = Workspace(settings, course.out.parent, {".pdf"}, executor)
        monkeypatch.setitem(api.app.dependency_overrides, get_workspace, lambda: ws)
        monkeypatch.setattr(api, "JOBS_DIR", tmp_path / "jobs")
        client = testclient.TestClient(api.app, base_url="http://localhost")

        def document():
            (doc,) = client.get("/api/documents").json()["documents"]
            return doc

        upload = {"file": ("course.pdf", course.src.read_bytes())}
        answer = client.post("/convert", files=upload, data={"config": settings.read_text()}).json()["quality"]
        shown = document()
        assert (answer["status"], answer["messages"]) == (shown["quality"], shown["messages"]) == ("preview", messages)

        course.broken, course.answers = set(), {"picture": "A yield curve."}
        assert CliRunner().invoke(app, command).exit_code == 0
        complete = document()
        assert (complete["quality"], len(complete["messages"])) == ("warnings", 1)

        course.broken = {2}
        run = CliRunner().invoke(app, [*command, "--pages", "1-4"])
        assert run.exit_code == 1 and "Error: Page 2 could not be read completely, so the version you have stays" in run.output
        assert client.post("/api/documents/course/convert", files=upload, data={"options": '{"pdf.page_range": [1, 4]}'}).status_code == 202
    after = document()
    assert after["job"]["status"] == "failed" and f"Error: {after['job']['error']}" in run.output
    assert (after["quality"], after["messages"], after["topics"]) == (complete["quality"], complete["messages"], complete["topics"])


def test_an_export_has_no_paths_keys_or_page_crops(course, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    course.broken = {6}
    course.answers = {"picture": RuntimeError(f"401 for sk-secret in {tmp_path}"), "formula": r"\frac{L}{V}"}
    course.convert()
    archive = tmp_path / "course.zip"
    resolve_export(course.out).write_zip(archive)
    with zipfile.ZipFile(archive) as z:
        content = {name: z.read(name) for name in z.namelist()}
    assert list((course.out / ".cache").rglob("crop-*.png")) and any(b"sk-secret" in p.read_bytes() for p in course.out.rglob("log.txt"))
    assert not [name for name in content if "crop" in name or "log" in name or ".cache" in name or name.startswith((".", "/"))]
    everything = b"".join(content.values())
    assert b"sk-secret" not in everything and str(tmp_path).encode() not in everything and b"cannot read" not in everything
    records = [json.loads(line) for name, data in content.items() if name.endswith("blocks.jsonl") for line in data.splitlines()]
    (formula,) = [r for r in records if r["quality"]["status"] == "model_repaired"]
    assert formula["text"] == "$$\n\\frac{L}{V}\n$$" and formula["original"] == "LTV = Loan Amount V"
    assert formula["answer"] == {"question": "formula/1", "provider": "openai", "model": "gpt-4o-mini",
                                 "image_sha256": formula["answer"]["image_sha256"], "text": r"\frac{L}{V}"}  # fmt: skip


def test_paragraphs_are_not_joined_over_a_page_that_is_missing(docling, tmp_path):
    """Page 4 ends in the middle of a sentence, which would fit the beginning of page 5."""
    src, pdf = make_pdf(tmp_path / "a.pdf", 7), Config.load(None).pdf
    docling.empty = {5}
    found = texts(docling_io.convert_cached(src, pdf, tmp_path / "docling-x.json", 1), tmp_path)
    assert (4, "The price of the") in found and (6, "Page 6.") in found and len(found) == 6
    assert docling_io.unread_pages(tmp_path / "docling-x.json") == [[5, 5]]


@pytest.mark.parametrize("messages, unread", [
    (["Page 3 failed to parse."], [[3, 3]]),
    (["Page 3: no memory", "Page 4: no memory"], [[3, 4]]),
    (["Unknown page: pipeline terminated early"], [[3, 4]]),
    (["Page 9 is not one of these"], [[3, 4]]),
])  # fmt: skip
def test_only_the_affected_pages_are_reported(docling, tmp_path, messages, unread):
    docling.unreadable, docling.messages = {3}, messages
    cache = tmp_path / "docling-x.json"
    docling_io.convert_cached(make_pdf(tmp_path / "a.pdf", 6), Config().pdf, cache, 2)
    assert docling_io.unread_pages(cache) == unread


def test_only_one_rendered_page_is_kept(tmp_path):
    doc = DoclingDocument(name="x")
    for n in range(1, 4):
        doc.add_page(page_no=n, size=Size(width=200, height=300))
    images = docling_io.PageImages(doc, make_pdf(tmp_path / "a.pdf", 3))
    crops = [images.crop(n, (10, 10, 50, 20)) for n in (1, 1, 2, 3)]
    assert all(c.width > 100 for c in crops) and images._latest[0] == 3
    images.close()
