"""Uploads: what is accepted, and that a file is stored once and unchanged."""

import asyncio
import hashlib
import io
import zipfile

import pytest

from app.domain.records import Refused
from app.store import files
from app.store.db import open_db
from app.store.folder import prepare


def epub():
    book = io.BytesIO()
    with zipfile.ZipFile(book, "w") as parts:
        parts.writestr("mimetype", "application/epub+zip")
        parts.writestr("META-INF/container.xml", "<container/>")
    return book.getvalue()


def other_zip():
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as parts:
        parts.writestr("word/document.xml", "<document/>")
    return archive.getvalue()


PDF, HTML = b"%PDF-1.7 made up", b"<!DOCTYPE html><title>Notes</title>"


def send(server, name, content, **more):
    return server.post("/v1/materials", content=content, headers={"X-File-Name": name}, params=more)


def stored(data):
    return sorted(str(file.relative_to(data / "materials")) for file in (data / "materials").rglob("*.*"))


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("Book.PDF", PDF),
        ("scan.pdf", b"\n\n" + PDF),  # some programs write something before the mark
        ("notes.html", HTML),
        ("notes.htm", "﻿<p>Übung</p>".encode()),
        ("old.html", "<html><p>Übung</p>".encode("utf-16")),
        ("novel.epub", epub()),
    ],
)
def test_a_book_is_stored_unchanged(server, data, name, content):
    answer = send(server, name, content)
    assert answer.status_code == 201, answer.text
    file = answer.json()["file"]
    assert (file["file"], file["size"], file["holds"]) == (name, len(content), "reading")
    assert (data / "materials" / file["id"] / name).read_bytes() == content
    assert file["sha256"] == hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize(
    ("name", "content", "problem"),
    [
        ("list.xlsx", other_zip(), "should be a PDF, HTML or EPUB file"),
        ("pdf", PDF, "should be a PDF, HTML or EPUB file"),
        ("", PDF, "is empty"),
        ("book.pdf", b"", "is empty or damaged, or no PDF in spite of its name"),
        ("book.pdf", HTML, "is empty or damaged, or no PDF in spite of its name"),
        ("book.html", PDF, "is empty or damaged, or no HTML in spite of its name"),
        ("book.html", b"<p>\0</p>", "is empty or damaged, or no HTML in spite of its name"),
        ("letter.epub", other_zip(), "is empty or damaged, or no EPUB in spite of its name"),
        ("cut.epub", epub()[:60], "is empty or damaged, or no EPUB in spite of its name"),
    ],
)
def test_anything_else_is_refused_and_leaves_nothing(server, data, name, content, problem):
    answer = send(server, name, content)
    assert (answer.status_code, answer.json()) == (422, {"problems": {"file": problem}})
    assert list((data / "materials").iterdir()) == []


def test_a_file_that_is_too_large_is_refused(server, data, monkeypatch):
    monkeypatch.setattr(files, "LIMIT", 1024 * 1024)
    assert send(server, "a.pdf", PDF.ljust(1024 * 1024)).status_code == 201
    answer = send(server, "b.pdf", PDF.ljust(1024 * 1024 + 1))
    assert answer.json() == {"problems": {"file": "is larger than 1 MB"}}
    assert len(stored(data)) == 1


@pytest.mark.parametrize(
    ("name", "safe"),
    [
        ("Übung – 第1章.pdf", "Übung – 第1章.pdf"),
        ("../../study.db/x.pdf", "x.pdf"),
        ("C:\\books\\x.pdf", "x.pdf"),
        ("a:b?.pdf", "a_b_.pdf"),
        (".hidden.pdf", "hidden.pdf"),
        ("第" * 200 + ".pdf", "第" * 66 + ".pdf"),
    ],
)
def test_names_that_work_everywhere(name, safe):
    assert files.file_name(name) == safe


def test_a_name_with_any_signs_arrives(server, data):
    answer = send(server, "%C3%9Cbung%20100%25.pdf", PDF)  # as the browser sends "Übung 100%.pdf"
    assert answer.json()["file"]["file"] == "Übung 100%.pdf"


def test_the_same_file_again_opens_the_first_one(server, data):
    first = send(server, "book.pdf", PDF).json()["file"]
    server.post("/v1/goals", json={"id": "g-1", "kind": "book", "materials": [first["id"]]})
    again = send(server, "copy.pdf", PDF).json()
    assert again == {"file": first, "book_goals": ["g-1"]}
    assert stored(data) == [f"{first['id']}/book.pdf"]
    assert send(server, "book.pdf", PDF, holds="solutions").json()["file"]["holds"] == "solutions"
    assert send(server, "book.pdf", PDF).json()["file"]["holds"] == "solutions"  # nothing else was said
    assert send(server, "book.pdf", PDF, holds="secrets").status_code == 422


def test_a_lost_file_can_be_added_again(server, data):
    file = send(server, "book.pdf", PDF).json()["file"]
    place = data / "materials" / file["id"] / "book.pdf"
    place.unlink()
    place.parent.rmdir()
    assert send(server, "book.pdf", PDF).json()["file"] == file
    assert place.read_bytes() == PDF


def test_an_upload_that_breaks_off_leaves_nothing(data):
    async def broken():
        yield PDF
        raise ConnectionError

    with pytest.raises(ConnectionError):
        asyncio.run(files.receive(data, "book.pdf", broken()))
    assert list((data / "materials").iterdir()) == []


def test_what_a_killed_app_left_is_tidied_up_at_the_next_start(server, data):
    kept, unused = (send(server, f"{i}.pdf", PDF + bytes([i])).json()["file"]["id"] for i in (65, 66))
    server.post("/v1/goals", json={"id": "g-1", "kind": "book", "materials": [kept]})
    server.post("/v1/profiles", json={"id": "own-1", "name": "Never became a goal"})
    (data / "materials/.incoming-abc").write_bytes(PDF)
    prepare(data)
    assert [folder.name for folder in (data / "materials").iterdir()] == [kept]
    assert len(server.get("/v1/profiles").json()) == 8
    with open_db(data) as db:
        assert list(files.materials(db)) == [kept]


def test_a_refusal_names_the_kinds_that_work():
    with pytest.raises(Refused, match="PDF, HTML or EPUB"):
        asyncio.run(files.receive(None, "slides.pptx", None))
