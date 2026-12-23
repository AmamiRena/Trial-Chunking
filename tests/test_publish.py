"""The output folder: nothing that isn't ours is lost, and readers never get a mixture of two versions."""

import errno
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import zipfile
from datetime import datetime
from itertools import count
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from doc2topics import pipeline, publish
from doc2topics.cli import app
from doc2topics.config import Config
from doc2topics.pipeline import convert, relate_again
from doc2topics.publish import CURRENT, GRAPH, INDEX, MANIFEST, OutputBusy, OutputConflict, PublishError
from doc2topics.render.index import write_output
from doc2topics.stages import sha256_of

BLOCKS = "blocks.jsonl"
SMALL, BIG = {"max_tokens": 90, "min_tokens": 20}, {"max_tokens": 900, "min_tokens": 800}


class Book:
    """A Markdown file with a picture in each of its parts."""

    def __init__(self, folder: Path, parts: int = 4):
        self.src, self.out = folder / "book.md", folder / "out"
        text = []
        for n in range(1, parts + 1):
            Image.new("RGB", (80, 60), (n * 40, 0, 0)).save(folder / f"p{n}.png")
            text.append(f"# Lesson {n}\n\n" + f"Duration is defined as price sensitivity number {n}. " * 8 + f"\n\n![](p{n}.png)")
        self.src.write_text("\n\n".join(text))

    def convert(self, sizes=SMALL, until="relate", **sections) -> dict:
        return convert(self.src, self.out, Config.load(None, chunking=sizes, **sections), until=until)

    def plain(self) -> dict[str, bytes]:
        """Everything people see in the folder."""
        found = (p for p in self.out.rglob("*") if p.is_file() and not {".cache", ".revisions"} & set(p.parts))
        return {p.relative_to(self.out).as_posix(): p.read_bytes() for p in found}


@pytest.fixture
def book(tmp_path):
    return Book(tmp_path)


def assert_complete(export) -> None:
    """Every file is there, with the content its manifest says."""
    assert [f["path"] for f in export.manifest["files"]] == list(export.files)
    for f in export.manifest["files"]:
        assert sha256_of(export.root / f["path"]) == f["sha256"], f["path"]
    assert publish._export_id(export.manifest) == export.manifest["export_id"]


def assert_tidy(out: Path, others=()) -> str:
    """The plain files are those of the current version and nothing is left over; returns its id."""
    export = publish.resolve_export(out)
    assert_complete(export)
    assert json.loads((out / CURRENT).read_text())["path"] == f".revisions/{export.root.name}"
    for name in (*export.files, MANIFEST):
        assert (out / name).read_bytes() == (export.root / name).read_bytes(), name
        assert (out / name).stat().st_ino != (export.root / name).stat().st_ino  # a copy: people edit the plain files
    seen = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and not {".cache", ".revisions"} & set(p.parts)}
    assert seen == {*export.files, MANIFEST, CURRENT, *others}
    assert not [p.name for p in (out / ".revisions").iterdir() if p.name.startswith("tmp-") or p.name == "journal.json"]
    return export.root.name


# -- files that aren't ours


NOTES = {"01-my-notes.md": b"# mine\n", "assets/fig-custom.png": b"not really a picture"}


def add_notes(out: Path) -> None:
    for name, data in NOTES.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)


def test_personal_files_survive_and_only_our_old_ones_disappear(book):
    book.convert()
    add_notes(book.out)
    before = book.plain()
    topics = {t["file"] for t in book.convert(BIG)["topics"]}
    after = book.plain()
    assert before.keys() - after.keys() == {n for n in before if n[0].isdigit() and n not in (*topics, INDEX, *NOTES)} != set()
    assert {n: after[n] for n in NOTES} == NOTES
    assert_tidy(book.out, NOTES)


@pytest.mark.parametrize("name", ["01-lesson-1.md", INDEX, GRAPH, MANIFEST, "assets/fig-0002.png"])
def test_a_personal_file_in_the_place_of_ours_stops_the_first_conversion(book, name):
    (book.out / name).parent.mkdir(parents=True)
    (book.out / name).write_bytes(b"mine")
    with pytest.raises(OutputConflict) as e:
        book.convert()
    assert e.value.paths == {name: "not written by doc2topics"} and name in str(e.value)
    assert book.plain() == {name: b"mine"}
    (book.out / name).rename(book.out / "moved.txt")
    book.convert()
    assert_tidy(book.out, ["moved.txt"])


def test_a_new_name_that_is_taken_leaves_the_version_before_in_place(book):
    book.convert()
    before = assert_tidy(book.out)
    book.src.write_text(book.src.read_text() + "\n\n# Annex\n\n" + "More text about bonds. " * 12)
    (book.out / "05-annex.md").write_text("mine")
    with pytest.raises(OutputConflict, match="05-annex.md"):
        book.convert()
    assert assert_tidy(book.out, ["05-annex.md"]) == before


def test_edited_files_stop_a_conversion_at_once_and_deleted_ones_come_back(book, monkeypatch):
    book.convert()
    (book.out / "02-lesson-2.md").write_text("my own words")
    (book.out / "03-lesson-3.md").unlink()
    with monkeypatch.context() as m:
        m.setattr(pipeline, "load_blocks", lambda *a: 1 / 0)  # nothing is read, let alone paid for
        with pytest.raises(OutputConflict) as e:
            book.convert(BIG)
    assert e.value.paths == {"02-lesson-2.md": "changed since it was written"} and f"doc2topics relate {book.out}" in str(e.value)
    assert (book.out / "02-lesson-2.md").read_text() == "my own words" and not (book.out / "03-lesson-3.md").exists()
    result = CliRunner().invoke(app, ["convert", str(book.src), "-o", str(book.out)])
    assert result.exit_code == 1 and "02-lesson-2.md" in result.output and "Traceback" not in result.output

    (book.out / "02-lesson-2.md").unlink()
    book.convert()
    assert_tidy(book.out)


@pytest.mark.parametrize("place", ["file", "folder"])
def test_nothing_is_written_through_a_link(book, tmp_path, place):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "note.txt").write_text("mine")
    book.out.mkdir()
    if place == "file":
        (book.out / INDEX).symlink_to(elsewhere / "note.txt")
    else:
        (book.out / "assets").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(OutputConflict, match="a link or folder is in its place"):
        book.convert()
    assert [p.name for p in elsewhere.iterdir()] == ["note.txt"] and (elsewhere / "note.txt").read_text() == "mine"


# -- one version, whatever happens


class Killed(BaseException):
    """The program ended here: nothing it still wanted to do happens."""


def die_at(monkeypatch, step: int) -> None:
    """The ``step``-th change to a file, and every one after it, doesn't take place any more."""
    done = count(1)
    for module, name in ((os, "replace"), (os, "unlink"), (os, "rmdir"), (shutil, "copyfile")):
        original = getattr(module, name)

        def change(*args, _original=original, **kwargs):
            if next(done) >= step:
                raise Killed
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, change)


def versions(folder: Path, parts: int = 4) -> list[Path]:
    """The same book in many topics and in one, both complete and ready to be published anywhere."""
    folder.mkdir()
    book = Book(folder, parts)
    return [folder / "out" / ".revisions" / book.convert(sizes)["export_id"] for sizes in (SMALL, BIG)]


def put(out: Path, version: Path) -> dict:
    with publish.output_lock(out):
        publish.recover_export(out)
        with publish.begin_export(out) as draft:
            shutil.copytree(version, draft, dirs_exist_ok=True)
            return publish.commit_export(out, draft)


@pytest.mark.parametrize("start", ["first", "again", "legacy"])
def test_a_kill_at_any_moment_leaves_one_complete_version(tmp_path, monkeypatch, make_legacy, start):
    old, new = versions(tmp_path / "book", parts=2)
    template = tmp_path / "template"
    if start != "first":
        put(template, old)
    if start == "legacy":
        make_legacy(template)
    add_notes(template)
    outcomes = set()
    for step in count(1):
        out = tmp_path / f"out{step}"
        shutil.copytree(template, out)
        with monkeypatch.context() as m:
            die_at(m, step)
            try:
                put(out, new)
                finished = True
            except Killed:
                finished = False
        reader = publish.resolve_export(out)  # what somebody sees who comes along now
        if reader and "files" in reader.manifest:
            assert_complete(reader)
        elif reader:  # the legacy version; its pictures must fit as well
            assert all((reader.root / n).read_bytes() == (template / n).read_bytes() for n in reader.files)
        assert reader or start == "first"
        published = bool(reader) and len(reader.manifest["topics"]) == len(json.loads((new / MANIFEST).read_text())["topics"])
        for _ in range(2):  # recovering can be interrupted and repeated
            publish.recover_export(out)
            assert {n: (out / n).read_bytes() for n in NOTES} == NOTES
        if (out / CURRENT).exists() and "files" in publish.resolve_export(out).manifest:
            assert_tidy(out, NOTES)
        elif start == "first":
            assert {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts and ".revisions" not in p.parts} == {*NOTES}
        else:
            assert all((out / n).read_bytes() == (template / n).read_bytes() for n in publish.resolve_export(template).files)
        put(out, new)
        assert assert_tidy(out, NOTES) == new.name
        shutil.rmtree(out)
        outcomes.add(published)
        if finished:
            break
    assert step > 20 and outcomes == {True, False}


@pytest.mark.parametrize("moment", ["pictures", "topics", "graph", "check", "disk full", "halfway", "before the switch", "after the switch"])
def test_a_failed_conversion_leaves_the_version_before(book, monkeypatch, moment):
    book.convert()
    add_notes(book.out)
    before = assert_tidy(book.out, NOTES)

    def broken(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        if moment == "pictures":
            link = pipeline.link_assets
            m.setattr(pipeline, "link_assets", lambda src, dst: broken() if ".revisions" in dst.parts else link(src, dst))
        elif moment in ("topics", "graph", "check"):
            m.setattr(pipeline, {"topics": "write_output", "graph": "write_graph", "check": "commit_export"}[moment], broken)
        elif moment == "disk full":
            m.setattr(publish.shutil, "copy2", broken)
        elif moment == "halfway":
            replace = os.replace
            m.setattr(publish.os, "replace", lambda a, b: broken() if Path(b) == book.out / "assets/fig-0001.png" or Path(b) == book.out / INDEX else replace(a, b))
        else:
            switch = publish._set_current
            m.setattr(publish, "_set_current", lambda *a: (moment == "after the switch" and switch(*a), broken()))
        with pytest.raises(OSError, match="No space left"):
            book.convert(BIG)
    now = assert_tidy(book.out, NOTES)
    assert (now == before) == (moment != "after the switch")
    book.convert(BIG)
    assert assert_tidy(book.out, NOTES) != before


def test_a_killed_program_is_cleaned_up_after(book, tmp_path):
    """The real thing: another process, ended by the system in the middle of replacing files."""
    book.convert()
    add_notes(book.out)
    before = assert_tidy(book.out, NOTES)
    script = f"""
import os, signal
from pathlib import Path
from doc2topics import publish
from doc2topics.config import Config
from doc2topics.pipeline import convert
replace, out = os.replace, Path({str(book.out)!r})
def last(a, b):
    replace(a, b)
    if Path(b) == out / "00_index.md":
        os.kill(os.getpid(), signal.SIGKILL)
publish.os.replace = last
convert({str(book.src)!r}, out, Config.load(None, chunking={BIG!r}))
"""
    env = {**os.environ, "PYTHONPATH": str(Path(publish.__file__).parents[1])}
    ended = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert ended.returncode == -signal.SIGKILL, ended.stderr
    assert (book.out / ".revisions" / "journal.json").exists()
    reader = publish.resolve_export(book.out)
    assert_complete(reader)
    assert reader.root.name == before and (book.out / INDEX).read_bytes() != (reader.root / INDEX).read_bytes()
    book.convert(until="read")  # the lock is free again, and every writer tidies up first
    assert assert_tidy(book.out, NOTES) == before


def test_an_interrupted_first_conversion_keeps_its_log_and_shows_nothing(book, monkeypatch):
    add_notes(book.out)
    with monkeypatch.context() as m:
        m.setattr(publish, "_set_current", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            book.convert()
    assert book.plain() == NOTES and publish.resolve_export(book.out) is None
    assert list((book.out / ".cache/stages/segment").glob("*/log.txt"))
    book.convert()
    assert_tidy(book.out, NOTES)


def kill_before_the_manifest(out: Path, new: Path, monkeypatch) -> None:
    """Most plain files are those of the new version already, but it isn't published."""
    replace = os.replace

    def killed(a, b):
        if Path(b) == out / MANIFEST:
            raise Killed
        replace(a, b)

    with monkeypatch.context() as m:
        m.setattr(publish.os, "replace", killed)
        m.setattr(publish, "recover_export", lambda out: None)
        with pytest.raises(Killed):
            with publish.begin_export(out) as draft:
                shutil.copytree(new, draft, dirs_exist_ok=True)
                publish.commit_export(out, draft)


def test_files_changed_after_a_crash_are_not_touched_by_the_recovery(book, tmp_path, monkeypatch):
    old, new = versions(tmp_path / "book")
    put(book.out, old)
    kill_before_the_manifest(book.out, new, monkeypatch)
    (book.out / INDEX).write_text("my changes")
    state = book.plain()
    for _ in range(2):
        with pytest.raises(OutputConflict, match=INDEX):
            publish.recover_export(book.out)
        assert book.plain() == state
    (book.out / INDEX).unlink()
    publish.recover_export(book.out)
    assert assert_tidy(book.out) == old.name


@pytest.mark.parametrize("what", ["missing", "damaged"])
def test_without_the_version_before_the_recovery_stops_and_keeps_what_is_there(book, tmp_path, monkeypatch, what):
    old, new = versions(tmp_path / "book")
    put(book.out, old)
    kill_before_the_manifest(book.out, new, monkeypatch)
    stored = book.out / ".revisions" / old.name
    if what == "missing":
        shutil.rmtree(stored)
    else:
        for topic in stored.glob("0*-*.md"):
            topic.write_text("somebody was here")
    everything = {p: p.read_bytes() for p in book.out.rglob("*") if p.is_file() and p.name != "lock"}
    for attempt in (lambda: publish.recover_export(book.out), book.convert, lambda: relate_again(book.out), lambda: publish.restore_export(book.out, new.name)):
        with pytest.raises(PublishError, match=f"{old.name}.* is missing or damaged.*Nothing was changed"):
            attempt()
        assert {p: p.read_bytes() for p in book.out.rglob("*") if p.is_file() and p.name != "lock"} == everything
    shutil.rmtree(stored, ignore_errors=True)
    shutil.copytree(old, stored)  # from a backup
    publish.recover_export(book.out)
    assert assert_tidy(book.out) == old.name


def test_readers_see_the_old_or_the_new_version(book, tmp_path):
    old, new = versions(tmp_path / "book", parts=2)
    put(book.out, old)
    seen, wrong, stop = [], [], threading.Event()

    def read():
        while not stop.is_set():
            try:
                export = publish.resolve_export(book.out)
                assert_complete(export)
                assert export.graph["nodes"][-1]["file"] == export.manifest["topics"][-1]["file"]
                seen.append(export.root.name)
            except BaseException as e:
                wrong.append(e)
                return

    readers = [threading.Thread(target=read) for _ in range(2)]
    for r in readers:
        r.start()
    for i in range(16):
        put(book.out, new if i % 2 == 0 else old)
    stop.set()
    for r in readers:
        r.join()
    assert not wrong and set(seen) == {old.name, new.name}


# -- one writer


def test_a_second_writer_is_turned_away(book, tmp_path):
    entered, go_on, results = threading.Event(), threading.Event(), []

    def wait(text):
        entered.set()
        assert go_on.wait(30)

    first = threading.Thread(target=lambda: results.append(convert(book.src, book.out, Config.load(None, chunking=SMALL), on_stage=wait)))
    first.start()
    assert entered.wait(30)
    try:
        before = {p: p.read_bytes() for p in (book.out / ".cache").rglob("*") if p.is_file()}
        with pytest.raises(OutputBusy, match="is being written by another conversion"):
            book.convert()
        other = subprocess.run([sys.executable, "-m", "doc2topics.cli", "convert", str(book.src), "-o", str(book.out)], capture_output=True, text=True, timeout=120,
                               env={**os.environ, "PYTHONPATH": str(Path(publish.__file__).parents[1])})  # fmt: skip
        assert other.returncode == 1 and "is being written by another conversion" in other.stderr
        assert before == {p: p.read_bytes() for p in (book.out / ".cache").rglob("*") if p.is_file()}  # not even the stages
        convert(book.src, tmp_path / "elsewhere", Config.load(None, chunking=SMALL))  # other folders are free
    finally:
        go_on.set()
        first.join()
    assert results[0]["export_id"] == assert_tidy(book.out)
    with pytest.raises(PublishError, match="run `doc2topics convert` first"):
        relate_again(tmp_path)  # not an output folder
    assert not (tmp_path / ".cache").exists()


# -- what counts as the same version


def test_the_id_follows_the_content_only(book):
    first = book.convert()
    current = (book.out / CURRENT).stat()
    again = book.convert(resources={"max_requests": 2})  # how it was made, not what came out
    assert again == first and (book.out / CURRENT).stat().st_mtime_ns == current.st_mtime_ns
    assert len([p for p in (book.out / ".revisions").iterdir()]) == 1
    changed = book.convert(BIG)
    assert changed["export_id"] != first["export_id"]
    assert book.convert() == first and assert_tidy(book.out) == first["export_id"]  # both are still stored
    assert len([p for p in (book.out / ".revisions").iterdir()]) == 2


def test_the_manifest_lists_every_file(book):
    manifest = book.convert()
    plain = book.plain()
    assert manifest["schema_version"] == publish.SCHEMA_VERSION
    assert {f["path"]: (f["sha256"], f["size"]) for f in manifest["files"]} == {
        name: (hashlib.sha256(data).hexdigest(), len(data)) for name, data in plain.items() if name not in (MANIFEST, CURRENT)
    }


def test_versions_survive_when_the_stages_are_deleted_and_the_other_way_round(book):
    first = book.convert()
    shutil.rmtree(book.out / ".cache")
    assert assert_tidy(book.out) == first["export_id"]
    book.convert(BIG)
    (book.out / ".revisions" / first["export_id"] / ".DS_Store").write_bytes(b"x")  # the Finder was here
    assert book.convert() == first

    shutil.rmtree(book.out / ".revisions")  # to save space
    assert publish.resolve_export(book.out).root == book.out
    book.convert(BIG)
    assert_tidy(book.out)
    assert (book.out / ".revisions" / first["export_id"] / MANIFEST).exists()  # kept again before it was replaced


def test_a_damaged_version_is_put_aside_not_used(book):
    first = book.convert()
    book.convert(BIG)
    stored = book.out / ".revisions" / first["export_id"]
    (stored / "02-lesson-2.md").write_text("somebody was here")
    assert book.convert()["export_id"] == first["export_id"]
    assert_tidy(book.out)
    (aside,) = (book.out / ".revisions").glob("damaged-*")
    assert (aside / "02-lesson-2.md").read_text() == "somebody was here"


# -- going back


def restore(out: Path, *version: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["restore", str(out), *version])
    return result.exit_code, result.output


def test_going_back_to_an_earlier_version_and_forward_again(book):
    first = book.convert()["export_id"]
    add_notes(book.out)
    small = book.plain()
    second = book.convert(BIG)["export_id"]
    big = book.plain()
    for version, files, topics in ((first, small, 4), (second, big, 1), (first, small, 4)):
        assert restore(book.out, version) == (0, f"{version} is the current version again: {topics} topics\n")
        assert assert_tidy(book.out, NOTES) == version and book.plain() == files
    assert relate_again(book.out) and assert_tidy(book.out, NOTES) == first  # it is as good as a new one


def test_stored_versions_are_listed_with_the_latest_first(book):
    ids = [book.convert(sizes)["export_id"] for sizes in (SMALL, BIG)]
    for export_id, year in zip(ids, (2026, 2025)):
        at = datetime(year, 1, 2, 3, 4).timestamp()
        os.utime(book.out / ".revisions" / export_id / MANIFEST, (at, at))
    (book.out / ".revisions/tmp-0123456789ab").mkdir()
    code, listed = restore(book.out)
    assert code == 0 and [line.split() for line in listed.splitlines()] == [
        [ids[0], "2026-01-02", "03:04", "4", "topics"], ["*", ids[1], "2025-01-02", "03:04", "1", "topics"], ["*", "=", "the", "current", "version"],
    ]  # fmt: skip


def test_going_back_does_not_cost_edits(book):
    first = book.convert()["export_id"]
    second = book.convert(BIG)["export_id"]
    (topic,) = book.out.glob("01-*.md")
    topic.write_text(topic.read_text() + "\nMy remark.\n")
    before = book.plain()
    code, said = restore(book.out, first)
    assert code == 1 and f"{topic.name} (changed since it was written)" in said and book.plain() == before
    relate_again(book.out)  # keeps the edit as a version
    kept = book.plain()
    assert restore(book.out, first)[0] == 0 and restore(book.out, assert_tidy(book.out))[0] == 0
    mine = next(e.root.name for e in publish.stored_versions(book.out) if e.root.name not in (first, second))
    assert restore(book.out, mine)[0] == 0 and book.plain() == kept


def test_only_an_intact_version_can_be_restored(book):
    first = book.convert()["export_id"]
    book.convert(BIG)
    before = book.plain()
    (book.out / ".revisions/tmp-0123456789ab").mkdir()
    for name in ("0123456789abcdef0123", "../out", "tmp-0123456789ab", ""):
        with pytest.raises(PublishError, match="has no version"):
            publish.restore_export(book.out, name)
    (book.out / ".revisions" / first / "02-lesson-2.md").write_text("somebody was here")
    code, said = restore(book.out, first)
    assert code == 1 and "are not those it was stored with" in said and book.plain() == before
    with publish.output_lock(book.out), pytest.raises(OutputBusy):
        publish.restore_export(book.out, first)


def test_a_failure_while_going_back_changes_nothing(book, monkeypatch):
    first = book.convert()["export_id"]
    second = book.convert(BIG)["export_id"]
    before = book.plain()
    monkeypatch.setattr(publish, "_set_current", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        publish.restore_export(book.out, first)
    monkeypatch.undo()
    assert assert_tidy(book.out) == second and book.plain() == before


# -- checks before anything is replaced


RECORDS = ["half a record", "a record is gone", "a record twice", "a wrong place", "other words", "another schema"]


def damage(draft: Path, what: str) -> None:
    manifest = json.loads((draft / MANIFEST).read_text())
    graph = json.loads((draft / GRAPH).read_text())
    if what == "a topic is gone":
        (draft / "02-lesson-2.md").unlink()
    elif what == "a picture is gone":
        (draft / "assets/fig-0002.png").unlink()
    elif what == "a topic was changed":
        (draft / "02-lesson-2.md").write_text("x")
    elif what == "a link":
        (draft / "assets/fig-0002.png").unlink()
        (draft / "assets/fig-0002.png").symlink_to("/etc/hosts")
    elif what == "a path that leads outside":
        manifest["topics"][0]["file"] = "../01-lesson-1.md"
    elif what == "an absolute path":
        manifest["topics"][0]["assets"] = ["/etc/hosts"]
    elif what == "one file for two topics":
        manifest["topics"][1] |= {k: manifest["topics"][0][k] for k in ("file", "sha1")}
    elif what == "no manifest":
        (draft / MANIFEST).unlink()
        return
    elif what == "half a manifest":
        (draft / MANIFEST).write_text((draft / MANIFEST).read_text()[:200])
        return
    elif what == "half a map":
        (draft / GRAPH).write_text((draft / GRAPH).read_text()[:200])
        return
    elif what == "a link to nowhere in the map":
        graph["edges"][0]["dst"] = "nope"
    elif what == "a map of other topics":
        graph["nodes"][0]["file"] = "07-other.md"
    elif what == "no records":
        (draft / BLOCKS).unlink()
    elif what in RECORDS:
        lines = (draft / BLOCKS).read_text().splitlines(keepends=True)
        record = json.loads(lines[2])
        change = {"a wrong place": {"spans": [record["spans"][0] | {"start": 90}]}, "other words": {"text": "x"}, "another schema": {"schema_version": 99}}
        lines[2] = {"half a record": lines[2][:50], "a record is gone": "", "a record twice": lines[2] * 2}.get(what) or json.dumps(record | change.get(what, {})) + "\n"
        (draft / BLOCKS).write_text("".join(lines) if what != "a record is gone" else "".join(lines[:2] + lines[3:]))
    (draft / MANIFEST).write_text(json.dumps(manifest))
    (draft / GRAPH).write_text(json.dumps(graph))


@pytest.mark.parametrize(
    "what",
    ["a topic is gone", "a picture is gone", "a topic was changed", "a link", "a path that leads outside", "an absolute path", "one file for two topics",
     "no manifest", "half a manifest", "half a map", "a link to nowhere in the map", "a map of other topics", "no records", *RECORDS],
)  # fmt: skip
def test_an_inconsistent_export_is_not_published(book, monkeypatch, what):
    book.convert(BIG)
    before = assert_tidy(book.out)
    commit = publish.commit_export
    monkeypatch.setattr(pipeline, "commit_export", lambda out, draft: (damage(draft, what), commit(out, draft)))
    with pytest.raises(PublishError, match="is not usable"):
        book.convert()
    assert assert_tidy(book.out) == before


# -- which stage was asked for


def test_what_is_published_after_each_stage(book, monkeypatch):
    for until in ("read", "formulas", "captions", "segment"):
        assert book.convert(until=until) == {} and book.plain() == {} and publish.resolve_export(book.out) is None
    book.convert(until="render")
    assert not (book.out / GRAPH).exists()
    assert_tidy(book.out)
    book.convert()
    with_map = assert_tidy(book.out)
    assert (book.out / GRAPH).exists()

    assert book.convert(BIG, until="segment") == {} and assert_tidy(book.out) == with_map  # only stored
    with monkeypatch.context() as m:
        m.setattr(pipeline, "write_graph", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            book.convert(BIG)
        assert assert_tidy(book.out) == with_map
        book.convert(relate={"enabled": False})  # not asked for, so nothing fails
    assert not (book.out / GRAPH).exists()
    assert_tidy(book.out)


# -- maps from edited topics


def test_relate_takes_over_edited_topics_as_they_are(book):
    first = book.convert()
    edited = {
        name: (book.out / name).read_bytes() + more
        for name, more in {"02-lesson-2.md": b"\nFigure 7: my own sketch.\n", "04-lesson-4.md": b"\n\n\nAs Figure 7 shows,   it works.\n  \n"}.items()
    }
    for name, data in edited.items():
        (book.out / name).write_bytes(data)
    relate_again(book.out)
    second = assert_tidy(book.out)
    assert {name: (book.out / name).read_bytes() for name in edited} == edited  # to the byte, also what we would write differently
    manifest = json.loads((book.out / MANIFEST).read_text())
    for n in range(4):
        now, was = manifest["topics"][n], first["topics"][n]
        if now["file"] in edited:
            assert now["sha1"] == hashlib.sha1(edited[now["file"]]).hexdigest() and now["tokens"] > was["tokens"]
        else:
            assert now == was
    assert manifest["total_tokens"] == sum(t["tokens"] for t in manifest["topics"])
    assert f"{manifest['total_tokens']} tokens total" in (book.out / INDEX).read_text()
    graph = json.loads((book.out / GRAPH).read_text())
    ids = {n["key"]: n["id"] for n in graph["nodes"]}
    assert [(ids[e["src"]], ids[e["dst"]]) for e in graph["edges"] if e["type"] == "references"] == [("04", "02")]
    assert (book.out / ".revisions" / first["export_id"] / "02-lesson-2.md").read_bytes() != edited["02-lesson-2.md"]  # still there

    relate_again(book.out)
    assert assert_tidy(book.out) == second


@pytest.mark.parametrize("name", [INDEX, MANIFEST, GRAPH, BLOCKS, "assets/fig-0001.png"])
def test_other_edits_are_not_taken_over(book, name):
    book.convert()
    (book.out / name).write_bytes((book.out / name).read_bytes() + b"\n")
    before = book.plain()
    with pytest.raises(OutputConflict) as e:
        relate_again(book.out)
    assert list(e.value.paths) == [name] and book.plain() == before


def test_relate_does_not_work_with_unusable_records(book, monkeypatch):
    commit = publish.commit_export
    with monkeypatch.context() as m:  # published by a version with a mistake in it
        m.setattr(publish, "check_blocks", lambda folder, topics: [])
        m.setattr(publish, "check_concepts", lambda folder: [])
        m.setattr(pipeline, "commit_export", lambda out, draft: (damage(draft, "another schema"), commit(out, draft))[1])
        book.convert()
    before = book.plain()
    with pytest.raises(PublishError, match="blocks.jsonl was written by another version"):
        relate_again(book.out)
    assert book.plain() == before
    book.convert()
    relate_again(book.out)
    assert_tidy(book.out)


def test_relate_says_what_is_missing(book):
    book.convert()
    (book.out / "02-lesson-2.md").unlink()
    with pytest.raises(PublishError, match="02-lesson-2.md is missing .* Convert the document again"):
        relate_again(book.out)
    book.convert()
    relate_again(book.out)
    assert_tidy(book.out)


# -- folders written before there were revisions


@pytest.fixture
def legacy(book, make_legacy):
    book.convert()
    make_legacy(book.out)
    add_notes(book.out)
    return book


def test_an_old_folder_is_kept_as_a_version_before_it_is_replaced(legacy):
    before = legacy.plain()
    export = publish.resolve_export(legacy.out)
    assert export.root == legacy.out and set(export.files) == before.keys() - {MANIFEST, *NOTES}  # readable as it is
    legacy.convert(BIG)
    assert_tidy(legacy.out, NOTES)
    (kept,) = (legacy.out / ".revisions").glob("adopted-*")
    assert {p.relative_to(kept).as_posix(): p.read_bytes() for p in kept.rglob("*") if p.is_file()} == {n: d for n, d in before.items() if n not in NOTES}


def test_an_old_folder_can_be_restored(legacy):
    before = legacy.plain()
    new = legacy.convert(BIG)["export_id"]
    after = legacy.plain()
    (old,) = (legacy.out / ".revisions").glob("adopted-*")
    publish.restore_export(legacy.out, old.name)
    assert legacy.plain() == before | {CURRENT: (legacy.out / CURRENT).read_bytes()}
    assert publish.resolve_export(legacy.out).root == old and not publish.changed_files(legacy.out)
    publish.restore_export(legacy.out, new)
    assert legacy.plain() == after and assert_tidy(legacy.out, NOTES) == new


def test_an_old_folder_with_edits_is_not_replaced(legacy):
    (legacy.out / "01-lesson-1.md").write_text("my own words")
    before = legacy.plain()
    with pytest.raises(OutputConflict) as e:
        legacy.convert()
    assert e.value.paths == {"01-lesson-1.md": "changed since it was written"} and legacy.plain() == before
    relate_again(legacy.out)
    assert (legacy.out / "01-lesson-1.md").read_text() == "my own words"
    assert_tidy(legacy.out, NOTES)


def test_an_old_index_that_was_edited_is_not_replaced(legacy):
    (legacy.out / INDEX).write_text("my reading list")
    with pytest.raises(OutputConflict, match=INDEX):
        legacy.convert()
    assert (legacy.out / INDEX).read_text() == "my reading list"


def test_an_old_folder_that_lost_files_is_backed_up_and_repaired(legacy, monkeypatch):
    (legacy.out / "assets/fig-0002.png").unlink()
    with monkeypatch.context() as m:
        m.setattr(publish.os, "replace", lambda a, b: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            legacy.convert(BIG)
    legacy.convert()
    assert_tidy(legacy.out, NOTES)
    assert len(list((legacy.out / ".revisions").glob("adopted-*"))) == 1


def test_leftovers_without_a_manifest_are_not_taken_for_ours(book, make_legacy):
    """What an old version left when it was interrupted: nothing says anymore who wrote these files."""
    book.convert()
    make_legacy(book.out)
    (book.out / MANIFEST).unlink()
    before = book.plain()
    with pytest.raises(OutputConflict, match="not written by doc2topics"):
        book.convert(BIG)
    assert book.plain() == before


# -- downloads


def test_a_zip_holds_one_version_and_nothing_else(book, tmp_path):
    first = book.convert()
    add_notes(book.out)
    export = publish.resolve_export(book.out)
    book.convert(BIG)  # finishes between the request and the download
    export.write_zip(tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        found = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
        assert json.loads(z.read(MANIFEST)) == first
    assert found.pop(MANIFEST) and found == {f["path"]: f["sha256"] for f in first["files"]}


def test_only_files_of_the_version_can_be_opened(book):
    book.convert()
    add_notes(book.out)
    export = publish.resolve_export(book.out)
    assert export.path("01-lesson-1.md") and export.path(MANIFEST)
    for name in (*NOTES, CURRENT, "../current.json", "assets/../01-lesson-1.md", ".cache/lock", ""):
        assert export.path(name) is None


def test_renderer_only_writes_where_it_is_told(tmp_path):
    (tmp_path / "01-my-notes.md").write_text("mine")
    write_output([], tmp_path, {"title": "Empty"})
    assert (tmp_path / "01-my-notes.md").read_text() == "mine"
