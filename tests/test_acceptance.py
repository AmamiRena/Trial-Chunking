"""The whole way of a document, as it is checked before a release: two chapters that have everything which was once lost or
mixed up, compared with an answer sheet that was written by hand. Interrupted OCR: see test_ocr.py and test_stages.py."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from langchain_core.embeddings import Embeddings
from PIL import Image, ImageChops
from typer.testing import CliRunner

from doc2topics import publish
from doc2topics.cli import app
from doc2topics.config import Config
from doc2topics.pipeline import convert, relate_again
from doc2topics.publish import OutputConflict, resolve_export
from doc2topics.segment import embeddings

FOLDER = Path(__file__).parent / "fixtures/acceptance"
ANSWERS = yaml.safe_load((FOLDER / "answers.yaml").read_text(encoding="utf-8"))
SECTIONS = {"split_level": 2, "min_tokens": 0}


@pytest.fixture
def book(tmp_path):
    shutil.copytree(FOLDER, tmp_path / "source")
    return SimpleNamespace(source=tmp_path / "source/handbook.md", out=tmp_path / "out")


class Words(Embeddings):
    """Texts with the same words are similar. Keeps what it was asked."""

    def __init__(self):
        self.asked = []

    def embed_documents(self, texts):
        self.asked += texts
        out = np.zeros((len(texts), 512))
        for row, text in zip(out, texts):
            for word in text.lower().replace(".", " ").split():
                row[int(hashlib.md5(word.encode()).hexdigest()[:8], 16) % 512] += 1
        return out.tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.fixture
def model(monkeypatch, available):
    model = Words()
    monkeypatch.setattr(embeddings, "make_embeddings", lambda cfg: model)
    return model


def settings(**chunking):
    return Config.load(None, chunking=SECTIONS | chunking)


def with_model(**chunking):
    return Config.load(None, chunking=SECTIONS | chunking, embeddings={"provider": "openai"}, relate={"similar_min_topics": 3})


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file() and not {".cache", ".revisions"} & {*p.parts}}


def lines(record):
    return record["locations"][0]["lines"]


def test_everything_is_where_the_answer_sheet_says(book):
    manifest = convert(book.source, book.out, settings())
    export = resolve_export(book.out)
    records, titles = export.blocks(), {t["file"]: t["title"] for t in manifest["topics"]}
    found = [[r["kind"], *lines(r), titles[r["spans"][0]["file"]], r["text"][: len(a[-1])]] for r, a in zip(records.values(), ANSWERS["blocks"])]
    assert found == ANSWERS["blocks"] and len(records) == len(found)

    source = book.source.read_text(encoding="utf-8").splitlines()
    assert {n for r in records.values() for n in range(lines(r)[0], lines(r)[1] + 1)} >= {n for n, line in enumerate(source, 1) if line.strip()}
    for r in records.values():  # and what is shown is what was written
        assert r["original"] in "\n".join(source[lines(r)[0] - 1 : lines(r)[1]]) or r["kind"] == "picture"
    (picture,) = export.root.glob("assets/*.png")
    assert not ImageChops.difference(Image.open(picture).convert("RGB"), Image.open(FOLDER / "losses.png").convert("RGB")).getbbox()

    assert [[*lines(records[i]), records[i]["quality"]["reason"]] for i in manifest["quality"]["needs_review"]] == ANSWERS["gaps"]
    assert manifest["quality"]["status"] == "warnings" and "picture" in manifest["quality"]["messages"][0]

    defined = {c["label"]: lines(records[o["block_id"]]) for c in export.concepts().values() for o in c["occurrences"] if o["role"] == "definition"}
    assert defined == ANSWERS["definitions"]
    topics = {n["key"]: n["title"] for n in export.graph["nodes"]}
    references = [[topics[e["src"]], topics[e["dst"]], *e["via"]] for e in export.graph["edges"] if e["type"] == "references"]
    assert references == ANSWERS["references"] and not export.graph["unresolved_references"]
    parents = {topics[e["src"]]: topics[e["dst"]] for e in export.graph["edges"] if e["type"] == "parent" and topics[e["src"]] != "Summary"}
    assert parents == {"1.1 Loan to value": "Chapter 1 Lending", "2.1 What is covered": "Chapter 2 Insurance"}


def test_running_again_changes_nothing_and_asks_for_nothing(book, model):
    first = convert(book.source, book.out, with_model())
    before = files(book.out)
    assert any(ANSWERS["exception"] in text for text in model.asked)  # the end of the long paragraph is compared, too
    model.asked.clear()
    assert convert(book.source, book.out, with_model())["export_id"] == first["export_id"]
    assert files(book.out) == before and not model.asked


def test_the_exception_at_the_end_can_be_found(book, model):
    convert(book.source, book.out, with_model())
    texts = [*dict.fromkeys(model.asked)]
    question = np.array(model.embed_query("loans above the limits are never covered"))
    vectors = np.array(model.embed_documents(texts))
    best = texts[int(np.argmax(vectors @ question / np.linalg.norm(vectors, axis=1)))]
    assert ANSWERS["exception"] in best


def test_citations_survive_other_sizes(book):
    old = convert(book.source, book.out, settings())["export_id"]
    cited = [(i, s, r[s["part"]]) for i, r in resolve_export(book.out).blocks().items() for s in r["spans"]]
    new = convert(book.source, book.out, Config.load(None, chunking={"max_tokens": 250, "min_tokens": 60}))
    assert new["export_id"] != old and len(new["topics"]) != 6
    before, after = resolve_export(book.out, old), resolve_export(book.out)
    for _, span, words in cited:
        assert (before.root / span["file"]).read_bytes()[span["start"] : span["end"]].decode() == words

    records = after.blocks()
    assert list(records) == list(before.blocks())
    assert [r["text"] for r in records.values()] == [r["text"] for r in before.blocks().values()]
    shown = {r["text"][:20]: r["spans"][0]["file"] for r in records.values()}
    assert len({shown["The loan-to-value ra"], shown["$$\nLTV = \\frac{L}{V}"], shown["where L is the loan "], shown["| Borrower | Highest"]}) == 1
    assert [t["oversize_reason"] for t in new["topics"] if t["oversize_reason"]] == ["long_text"]  # said, not hidden


def test_a_changed_source_only_gets_safe_suggestions(book, tmp_path):
    old = convert(book.source, book.out, settings())["export_id"]
    text = book.source.read_text(encoding="utf-8")
    text = text.replace("## Summary", "## Summary\n\nA new paragraph.\n\n## Summary", 1).replace("95%", "9.5%").replace(r"\frac{L}{V}", r"\frac{V}{L}")
    book.source.write_text(text, encoding="utf-8")
    convert(book.source, book.out, settings())

    result = CliRunner().invoke(app, ["matches", str(book.out), old, "-o", str(tmp_path / "matches.json")])
    assert result.exit_code == 0, result.output
    before, after = resolve_export(book.out, old).blocks(), resolve_export(book.out).blocks()
    matches = {m["old"]: m for m in json.loads((tmp_path / "matches.json").read_text())["matches"]}
    assert matches.keys() == before.keys()
    same = {i: m["new"][0] for i, m in matches.items() if m["status"] == "same"}
    assert all(before[i]["text"] == after[n]["text"] for i, n in same.items()) and len(set(same.values())) == len(same)
    undecided = [before[i]["text"].split("\n")[0] for i in before if i not in same]
    assert {"| Borrower | Highest LTV |", "$$"} <= {*undecided} <= {"| Borrower | Highest LTV |", "$$", "Summary"}


def test_notes_stay_and_edits_are_only_taken_over_on_request(book):
    manifest = convert(book.source, book.out, settings())
    note, edited = book.out / "07-my-notes.md", book.out / manifest["topics"][2]["file"]
    note.write_text("mine")
    edited.write_text(edited.read_text() + "\nPrices fell by a third in 2009.\n")
    with pytest.raises(OutputConflict) as e:
        convert(book.source, book.out, settings(max_tokens=900))
    assert edited.name in str(e.value) and note.name not in str(e.value) and "2009" in edited.read_text()

    relate_again(book.out)
    export = resolve_export(book.out)
    added = [r for r in export.blocks().values() if "2009" in r["text"]]
    assert [r["origin"] for r in added] == ["edited_markdown"] and note.read_text() == "mine"
    export.write_zip(book.out.parent / "book.zip")
    with zipfile.ZipFile(book.out.parent / "book.zip") as z:
        names = {n.split("/", 1)[-1] if n.startswith("out/") else n for n in z.namelist()}
        assert {edited.name, "manifest.json", "blocks.jsonl", "concepts.jsonl", "graph.json", "00_index.md"} <= names
        assert note.name not in names and not any(".cache" in n or ".revisions" in n for n in names)


def test_a_failure_while_publishing_shows_the_version_before(book, monkeypatch):
    old = convert(book.source, book.out, settings())["export_id"]
    before = files(book.out)
    book.source.write_text(book.source.read_text(encoding="utf-8").replace("third year", "fourth year"), encoding="utf-8")
    real = publish._apply
    with monkeypatch.context() as m:

        def fails_halfway(out_dir, folder, steps):
            steps = list(steps)
            real(out_dir, folder, steps[: len(steps) // 2])
            m.setattr(publish, "_apply", real)
            raise OSError("No space left on device")

        m.setattr(publish, "_apply", fails_halfway)
        with pytest.raises(OSError, match="No space left"):
            convert(book.source, book.out, settings())
    assert resolve_export(book.out).manifest["export_id"] == old and files(book.out) == before
    new = convert(book.source, book.out, settings())
    assert new["export_id"] != old and any(b"fourth year" in data for data in files(book.out).values())
