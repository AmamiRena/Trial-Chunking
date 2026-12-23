"""Publishes a conversion as one revision: readers see the version before or the new one, never a mixture.

    out/book/
        current.json               names the revision that counts; replacing this file is what publishes it
        .revisions/<export id>/    complete exports, which don't change any more
        00_index.md, 01-....md     a plain copy of the current one, for people and scripts

A writer holds the lock of the output folder and prepares the export in a folder of its own. There it is checked
and gets its final name. Then the plain copy is brought up to date and ``current.json`` is switched. The copy takes
many steps, so a journal tells how to undo them if one fails or the program is killed.

Files that doc2topics didn't write, or that somebody edited, are never replaced or removed: publishing stops and
names them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from .quality import page_list
from .render.blocks import BLOCKS_FILE, check_blocks, read_blocks
from .render.concepts import CONCEPTS_FILE, check_concepts, read_concepts
from .stages import read_json, sha256_of, write_json

SCHEMA_VERSION = 2  # of an export; since 2 it always has blocks.jsonl. Raised when a field changes its meaning
_POINTER_VERSION = 1  # of current.json
CURRENT, MANIFEST, INDEX, GRAPH = "current.json", "manifest.json", "00_index.md", "graph.json"

_REVISIONS, _JOURNAL = ".revisions", "journal.json"
_TEMPORARY = "tmp-"  # folders still being written
_ADOPTED = "adopted-"  # plain files that had no revision yet, stored as they were found
_DAMAGED = "damaged-"  # stored versions that somebody changed
_ID = re.compile(r"[0-9a-z-]{8,80}")

# why a file is not ours to replace
_EDITED, _FOREIGN, _LINK = "changed since it was written", "not written by doc2topics", "a link or folder is in its place"


class PublishError(RuntimeError):
    """The output folder can't be written, or an export is not usable. The message is meant for the user."""


class OutputBusy(PublishError):
    """Another conversion is writing to this folder."""


class PreviewKept(PublishError):
    """Pages could not be read, and there is a version without that gap: it stays the current one. ``export``: the preview."""

    def __init__(self, export: Export):
        unread = page_list(export.manifest["quality"]["pages"]["unread"])
        super().__init__(
            f"{unread[0].upper()}{unread[1:]} could not be read completely, so the version you have stays the current one. The log of the "
            f"reading stage says why. Convert the document again to try once more. What was read is stored as a preview in {export.root}"
        )
        self.export = export


class OutputConflict(PublishError):
    """``paths``: files that would be lost -> why they aren't ours to replace."""

    def __init__(self, out_dir: Path, paths: dict[str, str]):
        self.paths = paths
        shown = ", ".join(f"{p} ({why})" for p, why in list(paths.items())[:5])
        more = f" and {len(paths) - 5} more" if len(paths) > 5 else ""
        keep = f" Or keep edited topics as a new version: doc2topics relate {out_dir}" if _EDITED in paths.values() else ""
        super().__init__(
            f"Nothing in {out_dir} was replaced, because these files would be lost: {shown}{more}. "
            f"Move them somewhere else, or convert into another folder.{keep}"
        )


@dataclass(frozen=True)
class Export:
    """One complete version of a document. Everything in it belongs together."""

    root: Path
    manifest: dict
    files: tuple[str, ...]  # relative to root, without the manifest itself

    def path(self, name: str) -> Path | None:
        """A file of this export; None for anything else, even if something by that name lies there."""
        return self.root / name if name == MANIFEST or name in self.files else None

    @property
    def written(self) -> datetime:
        """When this version was made, in local time. ``created`` in the manifest is when the document was converted, which stays
        the same when only the map is rebuilt."""
        return datetime.fromtimestamp((self.root / MANIFEST).stat().st_mtime)

    @property
    def graph(self) -> dict | None:
        path = self.path(GRAPH)
        return read_json(path) or None if path else None

    def blocks(self) -> dict[str, dict]:
        """Block id -> its record (see render/blocks.py). Empty for an export from before there were any."""
        path = self.path(BLOCKS_FILE)
        try:
            return {r["block_id"]: r for r in read_blocks(path)} if path else {}
        except ValueError as e:
            raise PublishError(f"{e}, in {self.root}. Convert the document again to restore it.") from None

    def concepts(self) -> dict[str, dict]:
        """Concept id -> its record (see render/concepts.py). Empty if they weren't collected."""
        path = self.path(CONCEPTS_FILE)
        try:
            return {r["id"]: r for r in read_concepts(path)} if path else {}
        except ValueError as e:
            raise PublishError(f"{e}, in {self.root}. Rebuild it with: doc2topics relate") from None

    def write_zip(self, target: Path) -> None:
        """What belongs to the export: no notes, stored stages, original file or other versions."""
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in (*self.files, MANIFEST):
                if (self.root / name).is_file():  # a folder from before there were revisions may have lost some
                    archive.write(self.root / name, name)


# -- reading


def resolve_export(out_dir: str | Path, export_id: str | None = None) -> Export | None:
    """The version to read now. Keep the result for as long as things have to fit together: a page, a download.

    With ``export_id`` that version, to look up what somebody cited from it; None if it isn't stored any more.
    """
    out_dir = Path(out_dir)
    if export_id is not None:
        return _open(_revision(out_dir, export_id)) if _ID.fullmatch(export_id) else None
    current = _current_id(out_dir)
    # without a revision: written before there were any, or somebody deleted them to save space
    return (_open(_revision(out_dir, current)) if current else None) or _open(out_dir)


def stored_versions(out_dir: Path) -> list[Export]:
    """What restore_export can go back to, the latest first. Whether they are still intact is only checked there."""
    folders = (f for f in _revision(out_dir, "").glob("*") if not f.name.startswith((_TEMPORARY, _DAMAGED)))
    return sorted(filter(None, map(_open, folders)), key=lambda e: e.written, reverse=True)


def _open(root: Path) -> Export | None:
    manifest = read_json(root / MANIFEST)
    return Export(root, manifest, tuple(_listed(root, manifest))) if _is_manifest(manifest) else None


def _is_manifest(data: dict) -> bool:
    topics = data.get("topics")
    return "title" in data and isinstance(topics, list) and all(isinstance(t, dict) and _is_inside(t.get("file")) for t in topics)


def _is_inside(name: object) -> bool:
    """A plain relative path: names come from files that somebody may have edited."""
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        return False
    path = PurePosixPath(name)
    return not path.is_absolute() and path.as_posix() == name and not any(p.startswith(".") for p in path.parts)


def _listed(root: Path, manifest: dict) -> list[str]:
    if "files" in manifest:
        return [f["path"] for f in manifest["files"] if _is_inside(f.get("path"))]
    names = (name for t in manifest["topics"] for name in (t["file"], *t.get("assets", ())))  # before schema 1
    return [*dict.fromkeys(filter(_is_inside, names)), *(n for n in (INDEX, GRAPH) if (root / n).is_file())]


def _current_id(out_dir: Path) -> str | None:
    found = read_json(out_dir / CURRENT).get("export_id")
    return found if isinstance(found, str) and _ID.fullmatch(found) else None


def _set_current(out_dir: Path, export_id: str) -> None:
    with begin_export(out_dir) as folder:  # written there, so that a crash leaves nothing among the plain files
        write_json(folder / CURRENT, {"schema_version": _POINTER_VERSION, "export_id": export_id, "path": f"{_REVISIONS}/{export_id}"})
        os.replace(folder / CURRENT, out_dir / CURRENT)


def _revision(out_dir: Path, name: str) -> Path:
    return out_dir / _REVISIONS / name


# -- writing: lock, recover, begin, commit


@contextmanager
def output_lock(out_dir: Path) -> Iterator[None]:
    """One writer at a time for each output folder, in whichever program it runs. Other folders are independent."""
    from filelock import FileLock, Timeout

    file = out_dir / ".cache" / "lock"
    file.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(file)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise OutputBusy(f"{out_dir} is being written by another conversion. Try again when it is done.") from None
    try:
        yield
    finally:
        lock.release()


def recover_export(out_dir: Path) -> None:
    """Clean up after a program that was killed: the plain files are those of the current version again."""
    for left in (out_dir / _REVISIONS).glob(f"{_TEMPORARY}*"):
        shutil.rmtree(left)
    journal_file = _revision(out_dir, _JOURNAL)
    journal = read_json(journal_file)
    current = _current_id(out_dir)
    if journal and current != journal["new"]:  # else it was published, and only the journal is left
        if current != journal["current"]:
            raise PublishError(f"{out_dir / CURRENT} doesn't fit the conversion that was interrupted there. Nothing was changed. Convert into another folder.")
        _undo(out_dir, journal)
    journal_file.unlink(missing_ok=True)


@contextmanager
def begin_export(out_dir: Path) -> Iterator[Path]:
    """An empty folder for the next version. It is gone at the end, unless commit_export took it over."""
    folder = _revision(out_dir, f"{_TEMPORARY}{uuid.uuid4().hex[:12]}")
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def keep_export(out_dir: Path, draft: Path) -> Export:
    """Check the export in ``draft`` and store it beside the current version, which stays."""
    _seal(draft)
    name = validate_export(draft).manifest["export_id"]
    return validate_export(_store(out_dir, draft, name))


def commit_export(out_dir: Path, draft: Path) -> dict:
    """Check the export in ``draft`` and make it the current version; returns its manifest.

    Equal content is stored once, so converting again without a change gives the revision that is there already.
    """
    _seal(draft)
    export = validate_export(draft)
    _refuse_conflicts(out_dir, _contents(export))
    old = _stored_current(out_dir)
    new = _store(out_dir, draft, export.manifest["export_id"])
    _switch(out_dir, old, new)
    return read_json(new / MANIFEST)


def restore_export(out_dir: Path, export_id: str) -> dict:
    """Make a stored version the current one again, in the same steps as a new one; returns its manifest."""
    if resolve_export(out_dir, export_id) is None:
        raise PublishError(f"{out_dir} has no version {export_id}. Nothing was changed.")
    with output_lock(out_dir):
        recover_export(out_dir)
        version = _revision(out_dir, export_id)
        if _name_for(version) != export_id:
            raise PublishError(f"The files in {version} are not those it was stored with, so it can't become the current version. Nothing was changed.")
        _refuse_conflicts(out_dir, _contents(_open(version)))
        _switch(out_dir, _stored_current(out_dir), version)
        return read_json(version / MANIFEST)


def refuse_changed(out_dir: Path) -> None:
    """Stop before a conversion that couldn't be published, because files were edited."""
    if edited := changed_files(out_dir):
        raise OutputConflict(out_dir, dict.fromkeys(edited, _EDITED))


def changed_files(out_dir: Path) -> list[str]:
    """Plain files that don't contain what was written there. Deleted ones don't count: nothing can be lost."""
    export = resolve_export(out_dir)
    if export is None:
        return []
    manifest, stored = export.manifest, export.root != out_dir
    names = (*export.files, MANIFEST)
    if "files" in manifest:
        written = {f["path"]: f["sha256"] for f in manifest["files"]}
        written[MANIFEST] = sha256_of(export.root / MANIFEST) if stored or manifest.get("export_id") == _export_id(manifest) else None
    elif stored:
        written = {name: _digest(export.root / name) for name in names}
    else:  # before schema 1 there were only checksums of the topics; the index follows from the manifest
        from .render.index import index_md

        written = {name: _digest(out_dir / name) for name in names}
        sha1 = {t["file"]: t.get("sha1") for t in manifest["topics"]}
        content = {name: (out_dir / name).read_bytes() for name in (*sha1, INDEX) if (out_dir / name).is_file()}
        same = {name: hashlib.sha1(data).hexdigest() == sha1[name] if name in sha1 else data == index_md(manifest).encode() for name, data in content.items()}
        written |= {name: None for name, unchanged in same.items() if not unchanged}
    return [name for name in names if (found := _digest(out_dir / name)) and found != written.get(name)]


def _refuse_conflicts(out_dir: Path, wanted: dict[str, str]) -> None:
    before = resolve_export(out_dir)
    ours = {*before.files, MANIFEST} if before else set()
    # an edited topic is no conflict if the new version contains it as it is now
    problems = {name: _EDITED for name in changed_files(out_dir) if _digest(out_dir / name) != wanted.get(name)}
    problems |= {name: _FOREIGN for name in sorted(wanted.keys() - ours) if _digest(out_dir / name)}
    problems |= {name: _LINK for name in sorted(wanted.keys() | ours) if _in_the_way(out_dir, name)}
    if (out_dir / CURRENT).exists() and not _current_id(out_dir):
        problems[CURRENT] = _FOREIGN
    if problems:
        raise OutputConflict(out_dir, problems)


# -- one export: inventory, id, checks


def _digest(file: Path) -> str | None:
    """None if there is no such file."""
    return sha256_of(file) if file.is_file() else None


def _digests(folder: Path) -> dict[str, str]:
    """Of every file but hidden ones: the Finder leaves a .DS_Store in folders it has shown."""
    return {p.relative_to(folder).as_posix(): sha256_of(p) for p in sorted(folder.rglob("*")) if p.is_file() and not p.name.startswith(".")}


def _contents(export: Export) -> dict[str, str]:
    """File -> digest, as the manifest lists them, and the manifest's own."""
    if "files" in export.manifest:
        found = {f["path"]: f["sha256"] for f in export.manifest["files"]}
    else:  # before schema 1
        found = {name: digest for name in export.files if (digest := _digest(export.root / name))}
    return found | {MANIFEST: sha256_of(export.root / MANIFEST)}


def _export_id(manifest: dict) -> str:
    """Made from the content, so equal exports have equal ids. When and how fast they were made is left out."""
    content = {k: v for k, v in manifest.items() if k not in ("created", "export_id")}
    if isinstance(content.get("config"), dict):
        content["config"] = {k: v for k, v in content["config"].items() if k != "resources"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def _seal(folder: Path) -> None:
    """Complete the manifest with the list of files and the id."""
    digests = _digests(folder)
    digests.pop(MANIFEST, None)
    ours = {"schema_version": SCHEMA_VERSION, "export_id": ""}
    manifest = ours | read_json(folder / MANIFEST) | ours  # ours come first, and replace those of the version it was made from
    manifest["files"] = [{"path": name, "sha256": digest, "size": (folder / name).stat().st_size} for name, digest in digests.items()]
    manifest["export_id"] = _export_id(manifest)
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def validate_export(folder: Path) -> Export:
    """The export in ``folder`` if it is complete and consistent; otherwise PublishError says what is wrong."""
    manifest = read_json(folder / MANIFEST)
    if problems := _problems(folder, manifest):
        raise PublishError(f"The export in {folder} is not usable: {'; '.join(problems[:5])}")
    return Export(folder, manifest, tuple(_listed(folder, manifest)))


def _problems(folder: Path, manifest: dict) -> list[str]:
    if not _is_manifest(manifest) or not isinstance(manifest.get("files"), list):
        return [f"{MANIFEST} is missing or unreadable"]
    listed = {f.get("path"): f.get("sha256") for f in manifest["files"]}
    if outside := [name for name in listed if not _is_inside(name)]:
        return [f"{name!r} is not a path inside the export" for name in outside]
    topics = manifest["topics"]
    found = _digests(folder)
    out = [f"{p.relative_to(folder).as_posix()} is a link" for p in folder.rglob("*") if p.is_symlink()]
    if len({name.casefold() for name in listed}) != len(manifest["files"]) or len({t["file"] for t in topics}) != len(topics):
        out.append("two files have the same name")
    needed = dict.fromkeys([INDEX, *(name for t in topics for name in (t["file"], *t.get("assets", ())))])
    out += [f"{name} is missing" for name in {**needed, **listed} if name not in found]
    out += [f"{name} is not listed" for name in found if name not in listed and name != MANIFEST]
    out += [f"{name} was changed" for name, digest in listed.items() if name in found and found[name] != digest]
    out += [f"{t['file']} doesn't match its sha1" for t in topics if t["file"] in found and hashlib.sha1((folder / t["file"]).read_bytes()).hexdigest() != t.get("sha1")]
    if manifest.get("export_id") != _export_id(manifest):
        out.append(f"{MANIFEST} was changed")
    if not out and manifest["schema_version"] >= 2:
        out += check_blocks(folder, topics)
        if not out and CONCEPTS_FILE in found:
            out += check_concepts(folder)
    return out + (_graph_problems(read_json(folder / GRAPH), topics) if GRAPH in found else [])


def _graph_problems(graph: dict, topics: list[dict]) -> list[str]:
    try:
        nodes = {n["key"]: n["file"] for n in graph["nodes"]}
        used = {key for e in graph["edges"] for key in (e["src"], e["dst"])}
        used |= {key for c in graph["concepts"] for key in (*c["used_in"], *(d["topic"] for d in c["defined_in"]))}
        used |= {key for r in graph["unresolved_references"] for key in (r["topic"], *r.get("candidates", ()))}
        places = [*graph["edges"], *graph["unresolved_references"], *(d for c in graph["concepts"] for d in c["defined_in"])]
        blocks = {p[name] for p in places for name in ("block_id", "target_block_id") if name in p}  # none in older maps
    except (KeyError, TypeError):
        return [f"{GRAPH} is unreadable"]
    if list(nodes.values()) != [t["file"] for t in topics]:
        return [f"{GRAPH} describes other topics"]
    if used - nodes.keys():
        return [f"{GRAPH} links to a topic that doesn't exist"]
    return [f"{GRAPH} names a block that doesn't exist"] if blocks - {i for t in topics for i in t.get("blocks", ())} else []


# -- stored versions


def _name_for(folder: Path) -> str | None:
    """The name of a stored version, made from its content: another name means that something in it was changed."""
    manifest = read_json(folder / MANIFEST)
    if not _is_manifest(manifest):
        return None
    if "export_id" in manifest and not _problems(folder, manifest):
        return manifest["export_id"]
    return _ADOPTED + hashlib.sha256(json.dumps(_digests(folder), sort_keys=True).encode()).hexdigest()[:20]


def _store(out_dir: Path, folder: Path, name: str) -> Path:
    target = _revision(out_dir, name)
    if target.exists() and _name_for(target) != name:
        target.replace(target.with_name(f"{_DAMAGED}{name}-{uuid.uuid4().hex[:6]}"))  # not ours to throw away
    if not target.exists():
        folder.replace(target)
    return target


def _stored_current(out_dir: Path) -> Path | None:
    """The version the plain files belong to, as a stored copy to go back to."""
    current = _current_id(out_dir)
    if current and _name_for(_revision(out_dir, current)) == current:
        return _revision(out_dir, current)
    plain = _open(out_dir)
    if plain is None:
        if current:
            raise PublishError(f"The current version of {out_dir}, {current}, is missing or damaged. Nothing was changed. Convert into another folder.")
        return None
    # Written before there were revisions. Pictures had no checksums then, so everything is kept as it is.
    with begin_export(out_dir) as folder:
        _copy(out_dir, folder, [name for name in (*plain.files, MANIFEST) if (out_dir / name).is_file()])
        stored = _store(out_dir, folder, _name_for(folder))
    if all((stored / name).is_file() for name in plain.files):  # one with files missing is nothing to show to readers
        _set_current(out_dir, stored.name)
    return stored


# -- the plain copy


def _in_the_way(out_dir: Path, name: str) -> bool:
    """Something is there that a file can't just replace, or that would lead out of the folder."""
    file = out_dir / name
    folders = [out_dir / p for p in PurePosixPath(name).parents if p.name]
    return file.is_symlink() or file.is_dir() or any(f.is_symlink() or f.is_file() for f in folders)


def _switch(out_dir: Path, old: Path | None, new: Path) -> None:
    """Bring the plain files from one stored version to the other and publish it, or leave everything as it was."""
    after = _contents(_open(new))
    names = {*after, *((*_open(old).files, MANIFEST) if old else ())}
    steps = {}  # file -> [what is there, what it becomes]; None = no file
    for name in sorted(names, key=lambda n: (n == MANIFEST, n not in after, n)):  # removed ones late, the manifest last
        if (found := _digest(out_dir / name)) != after.get(name):
            steps[name] = [found, after.get(name)]
    current = _current_id(out_dir)
    if not steps and current == new.name:
        return
    with begin_export(out_dir) as folder:
        _copy(new, folder, [name for name, (_, becomes) in steps.items() if becomes])  # a full disk shows here
        write_json(_revision(out_dir, _JOURNAL), {"current": current, "old": old.name if old else None, "new": new.name, "files": steps})
        try:
            _apply(out_dir, folder, ((name, becomes) for name, (_, becomes) in steps.items()))
            _set_current(out_dir, new.name)
        except BaseException:
            recover_export(out_dir)
            raise
    recover_export(out_dir)


def _undo(out_dir: Path, journal: dict) -> None:
    old = _revision(out_dir, journal["old"]) if journal["old"] else None
    steps, edited, lost = [], {}, []
    for name, (was, becomes) in journal["files"].items():
        found = _digest(out_dir / name)
        if found == was:
            continue
        if found not in (None, becomes):
            edited[name] = _EDITED  # after the program was killed
        elif was and (old is None or _digest(old / name) != was):
            lost.append(name)
        steps.append((name, was))
    if edited:
        raise OutputConflict(out_dir, edited)
    if lost:
        raise PublishError(
            f"A conversion into {out_dir} was interrupted, and the version before it ({old}) is missing or damaged: {', '.join(lost[:5])}. "
            "Nothing was changed. Restore that folder, or convert into another one."
        )
    with begin_export(out_dir) as folder:
        if old:
            _copy(old, folder, [name for name, was in steps if was])
        _apply(out_dir, folder, steps)


def _copy(source: Path, folder: Path, names: list[str]) -> None:
    """Real copies, not links: people edit the plain files, and the stored version must stay as it is."""
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, folder / name)


def _apply(out_dir: Path, folder: Path, steps: Iterable[tuple[str, str | None]]) -> None:
    """Move files from ``folder`` (same disk) into their place, each in one step; remove those that aren't wanted."""
    for name, wanted in steps:
        file = out_dir / name
        if wanted:
            file.parent.mkdir(parents=True, exist_ok=True)
            os.replace(folder / name, file)
        else:
            file.unlink()
            if file.parent != out_dir and not any(file.parent.iterdir()):
                file.parent.rmdir()
