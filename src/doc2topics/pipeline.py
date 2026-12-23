"""End-to-end: source file -> IR blocks -> captions -> topics -> Markdown folder -> relationship map.

Each step is a stage of its own (see stages.py): it works from the stored output of the step before it,
keeps its own output and log, and is only executed when its input or its settings changed. What the last
two write is published in one step at the end (see publish.py).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import Config
from .enrich.captions import PROMPT_VERSION as CAPTION_PROMPT
from .enrich.captions import caption_pictures
from .enrich.formulas import PROMPT_VERSION as FORMULA_PROMPT
from .enrich.formulas import braces_balanced, repair_formulas
from .evidence import Location, digest, identify
from .ingest.assets import AssetWriter
from .ingest.pages import page_numbers
from .ir import Block, Topic, token_counter
from .publish import (
    Export,
    OutputConflict,
    PreviewKept,
    PublishError,
    begin_export,
    changed_files,
    commit_export,
    keep_export,
    output_lock,
    recover_export,
    refuse_changed,
    resolve_export,
)
from .quality import EARLIER_VERSION, is_preview, page_list, review
from .relate import GRAPH_FILE, write_graph
from .render.blocks import BLOCKS_FILE, read_topics
from .render.concepts import CONCEPTS_FILE
from .render.index import describe, write_manifest, write_output
from .requirements_check import RequirementError, check_requirements
from .run_logging import log_scope
from .segment import segment
from .segment.embeddings import lazy_embeddings
from .stages import (
    STAGES,
    Outcome,
    StageResult,
    StageStore,
    digest_of,
    link_assets,
    load_topics,
    save_blocks,
    save_topics,
    sha256_of,
)
from .stages import load_blocks as load_stored_blocks

log = logging.getLogger(__name__)

MARKDOWN_SUFFIXES = {".md", ".markdown"}
MAP_FILES = (GRAPH_FILE, CONCEPTS_FILE)  # what the last stage adds to an export
# applied after docling, so changing them doesn't read the PDF again; the engine settings don't affect
# docling, and leaving them out keeps older caches valid
_NOT_DOCLING = {"drop_picture_classes", "formula_repair", "formula_repair_model", "ocr_engine", "ocr_model"}


NO_PANDOC = {
    "code": "no_pandoc",
    "message": "pandoc is not installed, so this EPUB was read without it: formulas and pictures may be missing. "
    "Install pandoc and convert the EPUB again to get them.",
}


def _docling_cache(cfg: Config, cache: Path, sha: str) -> Path:
    opts_key = hashlib.sha1(cfg.pdf.model_dump_json(exclude=_NOT_DOCLING).encode()).hexdigest()[:8]
    return cache / f"docling-{sha[:12]}-{opts_key}.json"


def load_blocks(
    src: Path, cfg: Config, out_dir: Path, sha: str, cache: Path | None = None, warnings: list[dict] | None = None
) -> tuple[list[Block], str | None]:
    """Ingest any supported file into IR blocks (+ the document title when the source has one).

    Pictures are written to ``out_dir``; what the engines read is kept in ``cache`` (``out_dir/.cache``). What this way of
    reading has lost, or may have, is added to ``warnings``.
    """
    warnings = [] if warnings is None else warnings
    cache = cache or out_dir / ".cache"
    assets = AssetWriter(out_dir, min_px=cfg.vlm.min_image_px)
    assets.reset()
    suffix = src.suffix.lower()

    if suffix in MARKDOWN_SUFFIXES:
        from .ingest.markdown import blocks_from_markdown

        return blocks_from_markdown(src.read_text(encoding="utf-8-sig"), src.parent, assets, src.name), None

    if suffix == ".epub":
        from .ingest.epub import Chapters, epub_chapters_html, epub_to_markdown, epub_title, has_pandoc, lost_pictures

        if has_pandoc():
            from .ingest.markdown import blocks_from_markdown

            md, media_root = epub_to_markdown(src, cache / f"pandoc-{sha[:12]}")
            if lost := lost_pictures(src, md):
                message = f"pandoc left out {len(lost)} picture{'s' * (len(lost) > 1)} of this EPUB: {', '.join(lost)}."
                log.warning(message)
                warnings.append({"code": "lost_pictures", "message": message})
            return blocks_from_markdown(md, media_root, assets, "pandoc.md", Chapters()), epub_title(src)
        log.warning(NO_PANDOC["message"])
        warnings.append(NO_PANDOC)
        from .ingest.docling_io import convert_html_chapters, docling_to_blocks

        blocks = []
        for name, doc in convert_html_chapters(epub_chapters_html(src)):
            for b in docling_to_blocks(doc, assets, warnings=warnings):
                b.source = replace(b.source, locations=(Location(chapter=name),))
                blocks.append(b)
        return blocks, epub_title(src)

    if suffix == ".pdf" and cfg.pdf.reader != "docling":
        from .ingest.ocr import ocr_to_blocks
        from .ingest.outline import apply_outline, pdf_outline

        blocks = ocr_to_blocks(src, cfg.pdf, cache, sha, assets, cfg.resources.max_requests)
        return apply_outline(blocks, pdf_outline(src)), None

    from .ingest.docling_io import PageImages, convert_cached, doc_title, docling_to_blocks

    doc = convert_cached(src, cfg.pdf, _docling_cache(cfg, cache, sha), cfg.resources.batch_pages)
    page_images = PageImages(doc, src) if cfg.pdf.formula_repair != "none" else None
    try:
        blocks = docling_to_blocks(doc, assets, frozenset(cfg.pdf.drop_picture_classes), page_images, warnings)
    finally:
        if page_images is not None:
            page_images.close()
    if suffix == ".pdf":
        from .ingest.outline import apply_outline, pdf_outline

        blocks = apply_outline(blocks, pdf_outline(src))
    return blocks, doc_title(doc)


def _read_settings(src: Path, cfg: Config) -> dict:
    """What the blocks of this file depend on, besides its content."""
    suffix = src.suffix.lower()
    settings: dict = {"type": suffix, "min_image_px": cfg.vlm.min_image_px}
    if suffix == ".epub":
        from .ingest.epub import has_pandoc

        settings["pandoc"] = has_pandoc()
    elif suffix == ".pdf" and cfg.pdf.reader != "docling":
        settings |= {"engine": cfg.pdf.reader, "model": cfg.pdf.ocr_model_name, "page_range": cfg.pdf.page_range}
    elif suffix not in MARKDOWN_SUFFIXES:
        settings |= {"engine": "docling", **cfg.pdf.model_dump(exclude=_NOT_DOCLING)}
        settings["drop_picture_classes"] = sorted(cfg.pdf.drop_picture_classes)
        settings["formula_crops"] = cfg.pdf.formula_repair != "none"
    return settings


def _installed(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _parsers(src: Path, cfg: Config, cache: Path, sha: str) -> dict:
    """What read the document -> its version, or the model. None = not known, for results of earlier runs."""
    suffix = src.suffix.lower()
    markdown = {"markdown-it-py": _installed("markdown-it-py")}
    if suffix in MARKDOWN_SUFFIXES:
        return markdown
    if suffix == ".epub":
        from .ingest.epub import has_pandoc, pandoc_version

        if not has_pandoc():
            return {"docling": _installed("docling")}
        return {"pandoc": pandoc_version(cache / f"pandoc-{sha[:12]}"), **markdown}
    if suffix == ".pdf" and cfg.pdf.reader != "docling":
        return {cfg.pdf.reader: cfg.pdf.ocr_model_name, **markdown}
    from .ingest.docling_io import docling_version

    return {"docling": docling_version(_docling_cache(cfg, cache, sha))}


def _pages(src: Path, cfg: Config, cache: Path, sha: str) -> dict | None:
    """Which pages of a PDF were asked for, and which of them could not be read; as [first, last]."""
    if src.suffix.lower() != ".pdf":
        return None
    from .ingest.docling_io import unread_pages

    numbers = page_numbers(src, cfg.pdf.page_range)
    # the other engines stop with an error instead
    unread = unread_pages(_docling_cache(cfg, cache, sha)) if cfg.pdf.reader == "docling" else []
    return {"requested": [[numbers[0], numbers[-1]]], "unread": unread}


def convert(
    src: str | Path,
    out_dir: str | Path,
    cfg: Config | None = None,
    on_stage: Callable[[str], None] = lambda _: None,
    until: str = "relate",
) -> dict:
    """Convert one PDF/EPUB/DOCX/HTML/Markdown file into a folder of topic files; returns the manifest.

    ``on_stage`` is called with a short description as each stage begins. ``until`` names the last stage
    to run (see ``stages.STAGES``); a later call goes on from there. The manifest is empty before "render".
    Its ``quality`` says how far the result can be trusted. If pages could not be read, the result is a preview: it is only
    published as long as there is no complete version, otherwise that one stays and PreviewKept is raised.
    """
    cfg = cfg or Config()
    src, out_dir = Path(src), Path(out_dir)
    if until not in STAGES:
        raise ValueError(f"Unknown stage '{until}'. Stages: {', '.join(STAGES)}")
    sha = sha256_of(src)
    # Said now, not after minutes of reading. Once a document has been read, what the later stages need may be
    # stored as well; then each of them only asks for its model when an answer is missing.
    missing = check_requirements(cfg, src.suffix.lower(), "convert", until)
    if missing and not StageStore(out_dir / ".cache").has("read", _read_settings(src, cfg), sha):
        raise RequirementError(missing)
    with log_scope(), output_lock(out_dir):
        recover_export(out_dir)
        if list(STAGES).index(until) >= list(STAGES).index("render"):
            refuse_changed(out_dir)
        return _convert(src, sha, out_dir, cfg, on_stage, until)


def _convert(src: Path, sha: str, out_dir: Path, cfg: Config, on_stage: Callable[[str], None], until: str) -> dict:
    cache = out_dir / ".cache"
    store = StageStore(cache)
    store.start_run()
    suffix = src.suffix.lower()
    requests = cfg.resources.max_requests
    embedder = lazy_embeddings(cfg.embeddings, cache)

    def read(folder: Path) -> Outcome:
        warnings: list[dict] = []
        blocks, title = load_blocks(src, cfg, folder, sha, cache, warnings)
        for b in blocks:  # whoever read them; more is known about those of docling
            b.suspect = b.suspect or b.kind == "formula" and not braces_balanced(b.md)
        identify(blocks, sha)
        save_blocks(folder, blocks, title)
        counts = [sum(b.kind == k for b in blocks) for k in ("picture", "table", "formula")]
        summary = "{} blocks extracted ({} pictures, {} tables, {} formulas)".format(len(blocks), *counts)
        pages = _pages(src, cfg, cache, sha)
        details = {"parsers": _parsers(src, cfg, cache, sha), "pages": pages, "warnings": warnings}
        if unread := pages and pages["unread"]:
            summary += f", {page_list(unread)} could not be read completely"
        return Outcome(summary, complete=not unread, details=details)

    def formulas(folder: Path) -> Outcome:
        blocks, title = load_stored_blocks(latest.folder)
        repaired = repair_formulas(
            blocks, cfg.pdf.formula_repair, cfg.pdf.formula_repair_model_name, cache / "formulas.json", max_requests=requests
        )
        found = Counter(review(b)[0] for b in blocks)
        for b in blocks:
            b.image = b.image if b.kind == "picture" else None  # the crops have served their purpose
        link_assets(latest.folder, folder)
        save_blocks(folder, blocks, title)
        notes = {"rejected": "with an answer that can't be used", "pending": "without an answer", "needs_review": "without a picture to ask about"}
        note = "".join(f", {found[status]} {text}" for status, text in notes.items() if found[status])
        return Outcome(f"{repaired} of {sum(b.suspect for b in blocks)} suspicious formulas repaired{note}", complete=not found["pending"])

    def captions(folder: Path) -> Outcome:
        blocks, title = load_stored_blocks(latest.folder)
        missing = caption_pictures(blocks, cfg.vlm, cache / "captions.json", requests)
        link_assets(latest.folder, folder)
        save_blocks(folder, blocks, title)
        pictures = sum(b.kind == "picture" for b in blocks)
        note = f", {missing} without an answer" if missing else ""
        return Outcome(f"{pictures - missing} of {pictures} pictures described{note}", complete=not missing)

    def split(folder: Path) -> Outcome:
        blocks, _ = load_stored_blocks(latest.folder)
        topics = segment(blocks, cfg.chunking, embedder, title)
        link_assets(latest.folder, folder)
        save_topics(folder, topics)
        return Outcome(f"{len(topics)} topics")

    def render(folder: Path) -> Outcome:
        link_assets(latest.folder, draft)
        config = json.loads(cfg.model_dump_json())
        meta = {
            "title": title,
            "source": src.name,
            "source_sha256": sha,
            "converter": {"name": "doc2topics", "version": _installed("doc2topics")},
            "parsers": was_read.details.get("parsers", {}),
            "quality": {k: was_read.details.get(k) for k in ("pages", "warnings")},
            "settings_sha256": digest({k: v for k, v in config.items() if k != "resources"}),  # those only change the speed
            "config": config,
        }
        manifest.update(write_output(load_topics(latest.folder), draft, meta))
        shutil.copy2(draft / "manifest.json", folder)
        return Outcome(f"{len(manifest['topics'])} topic files, {manifest['total_tokens']} tokens")

    def relate(folder: Path) -> Outcome:
        return _relate_outcome(write_graph(_topics_of(draft, manifest), folder, manifest, cfg, cache, embedder))

    def done(stage: str) -> bool:
        return list(STAGES).index(stage) >= list(STAGES).index(until)

    manifest: dict = {}
    on_stage(STAGES["read"])
    # a Markdown file may show pictures stored next to it, which its hash doesn't cover
    latest: StageResult = store.run("read", _read_settings(src, cfg), sha, read, reuse=suffix not in MARKDOWN_SUFFIXES)
    was_read = latest
    if done("read"):
        return manifest

    on_stage(STAGES["formulas"])
    if cfg.pdf.formula_repair == "none" or suffix != ".pdf" or cfg.pdf.reader != "docling":
        store.skip("formulas", "switched off" if cfg.pdf.formula_repair == "none" else "only applies to PDFs read by docling")
    else:
        repair = {"provider": cfg.pdf.formula_repair, "model": cfg.pdf.formula_repair_model_name, "prompt": FORMULA_PROMPT}
        latest = store.run("formulas", repair, latest.digest, formulas)
    if done("formulas"):
        return manifest

    on_stage(STAGES["captions"])
    if cfg.vlm.provider == "none":
        store.skip("captions", "switched off")
    else:
        vlm = {"provider": cfg.vlm.provider, "model": cfg.vlm.model_name, "max_words": cfg.vlm.max_words, "prompt": CAPTION_PROMPT}
        latest = store.run("captions", vlm, latest.digest, captions)
    if done("captions"):
        return manifest

    on_stage(STAGES["segment"])
    title = load_stored_blocks(latest.folder)[1] or src.stem.replace("_", " ").replace("-", " ").strip()
    embeddings = {"provider": cfg.embeddings.provider, "model": cfg.embeddings.model_name, "piece_tokens": cfg.embeddings.piece_tokens}
    chunking = {**cfg.chunking.model_dump(), "embeddings": embeddings, "title": title, "token_counter": token_counter()}
    latest = store.run("segment", chunking, latest.digest, split)
    if done("segment"):
        return manifest

    on_stage(STAGES["render"])
    with begin_export(out_dir) as draft:
        # always: takes a moment, and the published files may have been deleted
        store.run("render", {}, latest.digest, render, reuse=False)
        if not done("render"):
            if cfg.relate.enabled:
                on_stage(STAGES["relate"])
                _add_map(store.run("relate", _relate_settings(cfg), _map_input(draft, manifest), relate), draft)
            else:
                store.skip("relate", "switched off")
        if is_preview(manifest) and (current := resolve_export(out_dir)) and not is_preview(current.manifest):
            raise PreviewKept(keep_export(out_dir, draft))
        return commit_export(out_dir, draft)


def relate_again(out_dir: str | Path, cfg: Config | None = None) -> dict:
    """Rebuild graph.json from the topic files of an earlier conversion; returns the graph.

    Topics that were edited by hand are taken as they are now and become part of the new version.
    """
    out_dir, cfg = Path(out_dir), cfg or Config()
    cache = out_dir / ".cache"
    graph: dict = {}
    _published(out_dir)  # before anything is created there

    def relate(folder: Path) -> Outcome:
        graph.update(write_graph(_topics_of(draft, manifest), folder, manifest, cfg, cache, lazy_embeddings(cfg.embeddings, cache)))
        return _relate_outcome(graph)

    with log_scope(), output_lock(out_dir):
        recover_export(out_dir)
        with begin_export(out_dir) as draft:
            manifest = _copy_with_edits(out_dir, draft)
            _add_map(StageStore(cache).run("relate", _relate_settings(cfg), _map_input(draft, manifest), relate, reuse=False), draft)
            commit_export(out_dir, draft)
    return graph


def _published(out_dir: Path) -> Export:
    if export := resolve_export(out_dir):
        return export
    raise PublishError(f"{out_dir} has no manifest.json; run `doc2topics convert` first")


def _topics_of(draft: Path, manifest: dict) -> list[Topic]:
    """The topics as they are published, so that a map made now and one made again later are the same, and every place in it
    is a place in the published files."""
    return [topic for topic, _ in read_topics(draft, manifest)]


def _map_input(draft: Path, manifest: dict) -> str:
    return digest(manifest["title"], manifest["source"], manifest["topics"], digest_of([draft / BLOCKS_FILE], draft))


def _add_map(stage: StageResult, draft: Path) -> None:
    for name in MAP_FILES:
        if (stage.folder / name).exists():
            shutil.copy2(stage.folder / name, draft)


def _copy_with_edits(out_dir: Path, draft: Path) -> dict:
    """The current version without its map, with the topics as they are in the output folder now; returns its manifest."""
    export = _published(out_dir)
    manifest = export.manifest
    manifest.setdefault("quality", {"warnings": [EARLIER_VERSION]})
    entries = manifest["topics"]
    edited = {*changed_files(out_dir)}
    if others := edited - {e["file"] for e in entries}:
        raise OutputConflict(out_dir, dict.fromkeys(sorted(others), "changed since it was written"))
    names = [name for name in export.files if name not in MAP_FILES]
    if gone := [name for name in names if not (out_dir / name).is_file()]:
        raise PublishError(f"{', '.join(gone[:5])} is missing from {out_dir}. Convert the document again to restore it.")
    for name in names:
        (draft / name).parent.mkdir(exist_ok=True)
        shutil.copy2(out_dir / name, draft / name)
    try:
        topics, places = map(list, zip(*read_topics(draft, manifest, edited))) if entries else ([], [])
    except ValueError as e:
        raise PublishError(f"{e}, in {out_dir}. Nothing was changed.") from None
    if edited:
        log.info("%d topics were edited by hand; they are kept as they are", len(edited))
    for k, (e, t) in enumerate(zip(entries, topics)):
        if e["file"] in edited:
            entries[k] = describe(e, t, draft) | {"edited": True}
            for name in entries[k]["assets"]:
                if name not in export.files:
                    log.warning("%s shows %s, which is not a picture of this document. Downloads won't contain it", e["file"], name)
            entries[k]["assets"] = [name for name in entries[k]["assets"] if name in export.files]
        else:
            e["blocks"] = [b.source.id for b in t.blocks]  # from before blocks were recorded, there are none yet
    write_manifest(manifest, topics, places, draft)
    return manifest


def _relate_settings(cfg: Config) -> dict:
    settings = cfg.relate.model_dump(mode="json")
    if cfg.relate.similarity:
        settings["embeddings"] = {"provider": cfg.embeddings.provider, "model": cfg.embeddings.model_name}
    return settings


def _relate_outcome(graph: dict) -> Outcome:
    return Outcome(f"{len(graph['edges'])} links, {len(graph['concepts'])} concepts")
