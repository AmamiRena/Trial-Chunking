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
from collections.abc import Callable
from functools import cache as once
from pathlib import Path

from .config import Config
from .enrich.captions import caption_pictures
from .enrich.formulas import PROMPT_VERSION, repair_formulas
from .ingest.assets import AssetWriter
from .ir import Block
from .publish import (
    Export,
    OutputConflict,
    PublishError,
    begin_export,
    changed_files,
    commit_export,
    output_lock,
    recover_export,
    refuse_changed,
    resolve_export,
)
from .relate import GRAPH_FILE, write_graph
from .relate.graph import read_topics
from .render.index import write_manifest, write_output
from .requirements_check import RequirementError, check_requirements
from .run_logging import log_scope
from .segment import segment
from .segment.embeddings import make_embeddings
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
# applied after docling, so changing them doesn't read the PDF again; the engine settings don't affect
# docling, and leaving them out keeps older caches valid
_NOT_DOCLING = {"drop_picture_classes", "formula_repair", "formula_repair_model", "ocr_engine", "ocr_model"}


def _docling_cache(cfg: Config, cache: Path, sha: str) -> Path:
    opts_key = hashlib.sha1(cfg.pdf.model_dump_json(exclude=_NOT_DOCLING).encode()).hexdigest()[:8]
    return cache / f"docling-{sha[:12]}-{opts_key}.json"


def load_blocks(
    src: Path, cfg: Config, out_dir: Path, sha: str, cache: Path | None = None
) -> tuple[list[Block], str | None]:
    """Ingest any supported file into IR blocks (+ the document title when the source has one).

    Pictures are written to ``out_dir``; what the engines read is kept in ``cache`` (``out_dir/.cache``).
    """
    cache = cache or out_dir / ".cache"
    assets = AssetWriter(out_dir, min_px=cfg.vlm.min_image_px)
    assets.reset()
    suffix = src.suffix.lower()

    if suffix in MARKDOWN_SUFFIXES:
        from .ingest.markdown import blocks_from_markdown

        return blocks_from_markdown(src.read_text(encoding="utf-8"), src.parent, assets), None

    if suffix == ".epub":
        from .ingest.epub import epub_chapters_html, epub_to_markdown, epub_title, has_pandoc

        if has_pandoc():
            from .ingest.markdown import blocks_from_markdown

            md, media_root = epub_to_markdown(src, cache / f"pandoc-{sha[:12]}")
            return blocks_from_markdown(md, media_root, assets), epub_title(src)
        log.warning("pandoc not found: EPUB formulas and images will be lost (brew install pandoc)")
        from .ingest.docling_io import convert_html_chapters, docling_to_blocks

        blocks = [b for doc in convert_html_chapters(epub_chapters_html(src)) for b in docling_to_blocks(doc, assets)]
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
        blocks = docling_to_blocks(doc, assets, frozenset(cfg.pdf.drop_picture_classes), page_images)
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
    embedder = once(lambda: make_embeddings(cfg.embeddings))  # loaded by the first stage that needs it

    def read(folder: Path) -> Outcome:
        from .ingest.docling_io import parts_folder

        blocks, title = load_blocks(src, cfg, folder, sha, cache)
        save_blocks(folder, blocks, title)
        counts = [sum(b.kind == k for b in blocks) for k in ("picture", "table", "formula")]
        summary = "{} blocks extracted ({} pictures, {} tables, {} formulas)".format(len(blocks), *counts)
        by_docling = suffix == ".pdf" and cfg.pdf.reader == "docling"
        unread = by_docling and parts_folder(_docling_cache(cfg, cache, sha)).exists()
        return Outcome(summary + (", some pages could not be read" if unread else ""), complete=not unread)

    def formulas(folder: Path) -> Outcome:
        blocks, title = load_stored_blocks(latest.folder)
        suspects = sum(b.suspect and b.image is not None for b in blocks)
        repaired = repair_formulas(
            blocks, cfg.pdf.formula_repair, cfg.pdf.formula_repair_model_name, cache / "formulas.json", max_requests=requests
        )
        unanswered = sum(b.suspect and b.image is not None for b in blocks)
        for b in blocks:
            b.image = b.image if b.kind == "picture" else None  # the crops have served their purpose
        link_assets(latest.folder, folder)
        save_blocks(folder, blocks, title)
        note = f", {unanswered} without an answer" if unanswered else ""
        return Outcome(f"{repaired} of {suspects} suspicious formulas repaired{note}", complete=not unanswered)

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
        topics = segment(blocks, cfg.chunking, embedder(), title)
        link_assets(latest.folder, folder)
        save_topics(folder, topics)
        return Outcome(f"{len(topics)} topics")

    def render(folder: Path) -> Outcome:
        link_assets(latest.folder, draft)
        meta = {"title": title, "source": src.name, "source_sha256": sha, "config": json.loads(cfg.model_dump_json())}
        manifest.update(write_output(load_topics(latest.folder), draft, meta))
        shutil.copy2(draft / "manifest.json", folder)
        return Outcome(f"{len(manifest['topics'])} topic files, {manifest['total_tokens']} tokens")

    def relate(folder: Path) -> Outcome:
        loaded = embedder() if embedder.cache_info().currsize else None  # else only if a text isn't cached
        return _relate_outcome(write_graph(load_topics(latest.folder), folder, manifest, cfg, cache, loaded))

    def done(stage: str) -> bool:
        return list(STAGES).index(stage) >= list(STAGES).index(until)

    manifest: dict = {}
    on_stage(STAGES["read"])
    # a Markdown file may show pictures stored next to it, which its hash doesn't cover
    latest: StageResult = store.run("read", _read_settings(src, cfg), sha, read, reuse=suffix not in MARKDOWN_SUFFIXES)
    if done("read"):
        return manifest

    on_stage(STAGES["formulas"])
    if cfg.pdf.formula_repair == "none" or suffix != ".pdf" or cfg.pdf.reader != "docling":
        store.skip("formulas", "switched off" if cfg.pdf.formula_repair == "none" else "only applies to PDFs read by docling")
    else:
        repair = {"provider": cfg.pdf.formula_repair, "model": cfg.pdf.formula_repair_model_name, "prompt": PROMPT_VERSION}
        latest = store.run("formulas", repair, latest.digest, formulas)
    if done("formulas"):
        return manifest

    on_stage(STAGES["captions"])
    if cfg.vlm.provider == "none":
        store.skip("captions", "switched off")
    else:
        vlm = {"provider": cfg.vlm.provider, "model": cfg.vlm.model_name, "max_words": cfg.vlm.max_words}
        latest = store.run("captions", vlm, latest.digest, captions)
    if done("captions"):
        return manifest

    on_stage(STAGES["segment"])
    title = load_stored_blocks(latest.folder)[1] or src.stem.replace("_", " ").replace("-", " ").strip()
    embeddings = {"provider": cfg.embeddings.provider, "model": cfg.embeddings.model_name}
    latest = store.run("segment", {**cfg.chunking.model_dump(), "embeddings": embeddings, "title": title}, latest.digest, split)
    if done("segment"):
        return manifest

    on_stage(STAGES["render"])
    with begin_export(out_dir) as draft:
        # always: takes a moment, and the published files may have been deleted
        store.run("render", {}, latest.digest, render, reuse=False)
        if not done("render"):
            if cfg.relate.enabled:
                on_stage(STAGES["relate"])
                graph = store.run("relate", _relate_settings(cfg), f"{latest.digest} {src.name}", relate)
                shutil.copy2(graph.folder / GRAPH_FILE, draft)
            else:
                store.skip("relate", "switched off")
        return commit_export(out_dir, draft)


def relate_again(out_dir: str | Path, cfg: Config | None = None) -> dict:
    """Rebuild graph.json from the topic files of an earlier conversion; returns the graph.

    Topics that were edited by hand are taken as they are now and become part of the new version.
    """
    out_dir, cfg = Path(out_dir), cfg or Config()
    graph: dict = {}
    _published(out_dir)

    def relate(folder: Path) -> Outcome:
        graph.update(write_graph(topics, folder, manifest, cfg, out_dir / ".cache"))
        return _relate_outcome(graph)

    with log_scope(), output_lock(out_dir):
        recover_export(out_dir)
        with begin_export(out_dir) as draft:
            manifest = _copy_with_edits(out_dir, draft)
            topics = read_topics(draft, manifest)
            files = digest_of([draft / t["file"] for t in manifest["topics"]], draft)
            result = StageStore(out_dir / ".cache").run("relate", _relate_settings(cfg), f"files {files}", relate, reuse=False)
            shutil.copy2(result.folder / GRAPH_FILE, draft)
            commit_export(out_dir, draft)
    return graph


def _published(out_dir: Path) -> Export:
    if export := resolve_export(out_dir):
        return export
    raise PublishError(f"{out_dir} has no manifest.json; run `doc2topics convert` first")


def _copy_with_edits(out_dir: Path, draft: Path) -> dict:
    """The current version without its map, with the topics as they are in the output folder now."""
    export = _published(out_dir)
    manifest = export.manifest
    entries = {t["file"]: t for t in manifest["topics"]}
    edited = changed_files(out_dir)
    if others := [name for name in edited if name not in entries]:
        raise OutputConflict(out_dir, dict.fromkeys(others, "changed since it was written"))
    names = [name for name in export.files if name != GRAPH_FILE]
    if gone := [name for name in names if not (out_dir / name).is_file()]:
        raise PublishError(f"{', '.join(gone[:5])} is missing from {out_dir}. Convert the document again to restore it.")
    for name in names:
        (draft / name).parent.mkdir(exist_ok=True)
        shutil.copy2(out_dir / name, draft / name)
    if edited:
        log.info("%d topics were edited by hand; they are kept as they are", len(edited))
        for name, topic in zip(entries, read_topics(draft, manifest), strict=True):
            if name in edited:
                entries[name] |= {"tokens": topic.tokens, "sha1": hashlib.sha1((draft / name).read_bytes()).hexdigest()}
        manifest["total_tokens"] = sum(t["tokens"] for t in manifest["topics"])
    write_manifest(manifest, draft)
    return manifest


def _relate_settings(cfg: Config) -> dict:
    settings = cfg.relate.model_dump(mode="json")
    if cfg.relate.similarity:
        settings["embeddings"] = {"provider": cfg.embeddings.provider, "model": cfg.embeddings.model_name}
    return settings


def _relate_outcome(graph: dict) -> Outcome:
    return Outcome(f"{len(graph['edges'])} links, {len(graph['concepts'])} concepts")
