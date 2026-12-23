"""Docling conversion (PDF, DOCX, HTML, ...) with a JSON cache, and DoclingDocument -> IR blocks."""

from __future__ import annotations

import gc
import logging
import re
import shutil
from bisect import bisect_left
from dataclasses import replace
from functools import reduce
from io import BytesIO
from pathlib import Path

from ..config import PdfConfig
from ..evidence import Location, Source, joined
from ..ir import Block
from ..stages import read_json, write_json
from .assets import AssetWriter, SavedPicture
from .markdown import picture_block
from .pages import ReadingError, page_numbers

log = logging.getLogger(__name__)

_JOINED = 2  # how join_documents puts a paragraph together that runs over two batches; raised when that changes


def _skip_torch_compile_if_unsupported() -> None:
    """Docling calls torch.compile on Python < 3.14, which doesn't work with torch < 2.4.

    Intel Macs can't have a newer one (torch 2.2.2 is the last x86_64 macOS wheel). It has no Dynamo for Python 3.12+.
    Before that it compiles, but with another OpenMP library than its own, and the formula model then waits forever.
    So there we make torch.compile a no-op: the models run eagerly, with the same results.
    """
    import torch

    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) < (2, 4):
        torch.compile = lambda model=None, *args, **kwargs: model if model is not None else (lambda m: m)
    if not hasattr(torch.compiler, "is_compiling"):  # added in torch 2.3; newer transformers call it
        torch.compiler.is_compiling = lambda: False


def make_converter(cfg: PdfConfig):
    _skip_torch_compile_if_unsupported()
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = cfg.ocr
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE if cfg.table_mode == "accurate" else TableFormerMode.FAST
    opts.table_structure_options.do_cell_matching = True
    opts.do_formula_enrichment = cfg.formula_enrichment
    opts.generate_picture_images = True
    opts.images_scale = cfg.images_scale
    opts.do_picture_classification = cfg.classify_pictures
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def convert_cached(src: Path, cfg: PdfConfig, cache_file: Path, batch_pages: int = 16):
    """Run docling once per (file, options); later runs reload the saved DoclingDocument.

    A PDF is read ``batch_pages`` pages at a time. Docling holds the bitmaps of every page it was given
    until the last one is done, which takes gigabytes for a book. Each finished batch is stored in
    ``parts_folder(cache_file)``, so an interrupted run continues there. The folder is still there
    afterwards if docling could not read some pages (see ``unread_pages``): their batch is tried again by the next run.
    ReadingError: it could not read any.
    """
    from docling_core.types.doc import DoclingDocument, ImageRefMode

    if cache_file.exists():
        log.info("Using the pages docling read earlier (%s)", cache_file.name)
        doc = DoclingDocument.load_from_json(cache_file)
        if _versions(cache_file)[1] < _JOINED:
            _join_again(doc)
        return doc
    log.info("Converting %s with docling (first run downloads models; CPU runs take minutes)", src.name)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() != ".pdf":
        doc = make_converter(cfg).convert(src).document
        doc.save_as_json(cache_file, image_mode=ImageRefMode.EMBEDDED)
        _note_version(cache_file)
        return doc

    pages = page_numbers(src, cfg.page_range)
    folder = parts_folder(cache_file)
    folder.mkdir(exist_ok=True)
    stored = {}  # first page -> (last page, file); sizes may differ if batch_pages was changed in between
    for file in folder.glob("p*.json"):
        first, last = map(int, re.findall(r"\d+", file.stem))
        stored[first] = (last, file)
    converter, parts, unread, n = None, [], [], pages[0]
    while n <= pages[-1]:
        if n in stored:
            last, file = stored[n]
            log.info("Pages %d-%d were read earlier", n, last)
            parts.append(DoclingDocument.load_from_json(file))
        else:
            next_stored = min((first for first in stored if first > n), default=pages[-1] + 1)
            last = min(n + batch_pages - 1, next_stored - 1, pages[-1])
            converter = converter or make_converter(cfg)  # keeps its models loaded between batches
            result = converter.convert(src, page_range=(n, last), raises_on_error=False)  # the other batches may be fine
            doc = result.document
            if failed := _failed_pages(doc, result.errors, n, last):
                unread += failed
                problem = "; ".join(e.error_message for e in result.errors) or "docling gives no reason"
                log.warning("docling could not read everything on pages %d-%d: %s", n, last, problem)
            else:
                tmp = folder / "unfinished.tmp"
                doc.save_as_json(tmp, image_mode=ImageRefMode.EMBEDDED)
                tmp.replace(folder / f"p{n:04d}-{last:04d}.json")
            if doc.pages:
                parts.append(doc)
            del result
            gc.collect()  # page bitmaps sit in reference cycles; don't let two batches pile up
            log.info("Pages %d-%d read (up to %d)", n, last, pages[-1])
        n = last + 1
    del converter
    if unread and not any(part.texts or part.tables or part.pictures for part in parts):  # it may still list the pages
        raise ReadingError(f"docling could not read any page of {src.name}: {problem}")
    doc = join_documents(parts)
    if unread:
        write_json(folder / _UNREAD, {"pages": _merged(unread)})
    else:
        tmp = cache_file.with_suffix(".tmp")
        doc.save_as_json(tmp, image_mode=ImageRefMode.EMBEDDED)
        tmp.replace(cache_file)
        _note_version(cache_file)
        shutil.rmtree(folder)
    return doc


def parts_folder(cache_file: Path) -> Path:
    return cache_file.with_suffix(".parts")


_UNREAD = "unread.json"


def unread_pages(cache_file: Path) -> list[list[int]]:
    """First and last page of every part that docling could not read in the last run; the whole batch if it didn't say
    which of its pages it was."""
    return read_json(parts_folder(cache_file) / _UNREAD).get("pages", [])


def _failed_pages(doc, errors: list, first: int, last: int) -> list[list[int]]:
    failed = [[n, n] for n in range(first, last + 1) if n not in doc.pages]
    for e in errors:
        named = re.match(r"Page (\d+)\b", e.error_message)  # most of docling's messages say which one
        n = int(named[1]) if named else 0
        failed.append([n, n] if first <= n <= last else [first, last])
    return failed


def _merged(ranges: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for first, last in sorted(ranges):
        if out and first <= out[-1][1] + 1:
            out[-1][1] = max(last, out[-1][1])
        else:
            out.append([first, last])
    return out


def _note_version(cache_file: Path) -> None:
    from importlib.metadata import version

    cache_file.with_suffix(".version").write_text(f"{version('docling')}\njoined {_JOINED}", encoding="utf-8")


def _versions(cache_file: Path) -> tuple[str | None, int]:
    """Of the docling that wrote this stored result, and of the way its batches were joined."""
    file = cache_file.with_suffix(".version")
    noted = file.read_text(encoding="utf-8").split("\njoined ") if file.exists() else []
    return noted[0] if noted else None, int(noted[1]) if len(noted) > 1 else 1


def docling_version(cache_file: Path) -> str | None:
    return _versions(cache_file)[0]


def join_documents(parts: list):
    """Batches of consecutive pages -> one document with the original page numbers."""
    from docling_core.types.doc import DoclingDocument

    if len(parts) == 1:
        return parts[0]
    ends = [max(part.pages) for part in parts if part.pages]
    original: dict[int, int] = {}  # concatenate() numbers the pages from 1
    end = 0
    for part in parts:
        if part.pages:
            shift = end + 1 - min(part.pages)
            original.update({n + shift: n for n in part.pages})
            end = max(original)
    doc = DoclingDocument.concatenate(parts)
    for kind in ("texts", "tables", "pictures", "key_value_items", "form_items", "field_regions", "field_items"):
        for item in getattr(doc, kind, None) or []:
            for prov in item.prov:
                prov.page_no = original[prov.page_no]
    pages = {original[n]: page for n, page in doc.pages.items()}
    for n, page in pages.items():
        page.page_no = n
    doc.pages = pages
    _join_cut_paragraphs(doc, ends)
    return doc


def _join_cut_paragraphs(doc, ends: list[int]) -> None:
    """Docling puts a paragraph together that runs over a page break, but can't see from one batch into the next. There
    the same is done here, by docling's rule (ReadingOrderPredictor.predict_merges) and with the same result, so that
    the size of the batches doesn't show. ``ends``: the last page of every batch. Nothing is joined over a page that
    could not be read."""
    from docling_core.types.doc import DocItemLabel

    between = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER, DocItemLabel.TABLE, DocItemLabel.PICTURE,
               DocItemLabel.CAPTION, DocItemLabel.FOOTNOTE}  # fmt: skip
    first = None  # the last paragraph, as long as only these came after it
    for item, _ in doc.iterate_items():
        if item.label in between or not item.prov:
            continue
        if item.label != DocItemLabel.TEXT:
            first = None
            continue
        a, b = first.prov[-1].page_no if first else 0, item.prov[0].page_no
        apart = first and bisect_left(ends, a) != bisect_left(ends, b) and all(n in doc.pages for n in range(a, b))
        if apart and re.search(r".[a-z,\-\u00AD]\s*$", first.text) and re.match(r"\s*[a-zA-Z\u00C0-\u024F].", item.text):
            _append(first, item)
        else:
            first = item


def _append(first, second) -> None:
    """As docling does it: with a space between the parts, and a note which characters are where."""
    start = len(first.text) + 1
    for prov in second.prov:
        first.prov.append(prov.model_copy(update={"charspan": tuple(n + start for n in prov.charspan)}))
    first.text, first.orig = f"{first.text} {second.text}", f"{first.orig} {second.orig}"
    second.text = second.orig = ""  # docling_to_blocks leaves it out


def _join_again(doc) -> None:
    """In results of earlier versions a paragraph over two batches doesn't say that it goes on elsewhere, or that a hyphen
    was removed. Both can be told, because its second part still has its place and its original text."""
    from docling_core.types.doc import DocItemLabel

    first = None
    for item, _ in doc.iterate_items():
        if item.label not in (DocItemLabel.TEXT, DocItemLabel.PARAGRAPH):
            first = None
        elif item.text or not item.orig:
            first = item if item.text else first
        elif first is not None:
            first.text, item.text = first.orig, item.orig
            _append(first, item)


def convert_html_chapters(chapters: list[tuple[str, bytes]]):
    """Yield (name, DoclingDocument) per XHTML chapter (EPUB fallback when pandoc is missing)."""
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter(allowed_formats=[InputFormat.HTML])
    for name, data in chapters:
        yield name, converter.convert(DocumentStream(name=Path(name).with_suffix(".html").name, stream=BytesIO(data))).document


def doc_title(doc) -> str | None:
    from docling_core.types.doc import DocItemLabel

    for item, _ in doc.iterate_items():
        if getattr(item, "label", None) == DocItemLabel.TITLE:
            return item.text.strip()
    return None


def picture_class(item) -> str | None:
    cls = getattr(getattr(item, "meta", None), "classification", None)
    return cls.predictions[0].class_name if cls and cls.predictions else None


class PageImages:
    """Page bitmaps for cropping formulas: docling's page images when the document kept them,
    else the page rendered from the source PDF (cached docling JSON stores picture crops only).

    Only the latest page is kept: one takes over 10 MB and formulas come in page order."""

    def __init__(self, doc, pdf_path: Path | None, scale: float = 3.0):
        self.doc, self.pdf_path, self.scale = doc, pdf_path, scale
        self._pdf = None
        self._latest: tuple[int, object] | None = None

    def page(self, page_no: int):
        if self._latest is None or self._latest[0] != page_no:
            self._latest = None  # free the old page before rendering the new one
            self._latest = (page_no, self._load(page_no))
        return self._latest[1]

    def close(self) -> None:
        self._latest = None
        if self._pdf is not None:
            self._pdf.close()
            self._pdf = None

    def _load(self, page_no: int):
        page = self.doc.pages.get(page_no)
        if page is not None and page.image is not None and page.image.pil_image is not None:
            return page.image.pil_image
        if self.pdf_path is None or self.pdf_path.suffix.lower() != ".pdf":
            return None
        import pypdfium2 as pdfium  # ships with docling

        if self._pdf is None:
            self._pdf = pdfium.PdfDocument(str(self.pdf_path))
        page = self._pdf[page_no - 1]
        bitmap = page.render(scale=self.scale)
        try:
            return bitmap.to_pil().copy()  # to_pil() may share the bitmap's memory, which is freed here
        finally:
            bitmap.close()
            page.close()

    def crop(self, page_no: int, box: tuple[float, float, float, float], pad_x: float = 4.0, pad_y: float = 2.0):
        """Crop a top-left-origin box given in PDF points (l, t, r, b), with a small margin
        (kept tight vertically so neighbouring lines don't bleed in)."""
        image, page = self.page(page_no), self.doc.pages.get(page_no)
        if image is None or page is None:
            return None
        k = image.width / page.size.width
        l, t, r, b = box
        return image.crop(
            (max(0, int((l - pad_x) * k)), max(0, int((t - pad_y) * k)),
             min(image.width, int((r + pad_x) * k)), min(image.height, int((b + pad_y) * k)))
        ).convert("RGB")


def _formula_clusters(doc, items: list) -> tuple[list[tuple[list[int], bool]], list]:
    """Regions for every item, clustered around formulas (see enrich.formulas.cluster_formulas)."""
    from docling_core.types.doc import DocItemLabel

    from ..enrich.formulas import Region, cluster_formulas

    regions = []
    for item in items:
        prov = item.prov[0] if getattr(item, "prov", None) else None
        if prov is None or prov.page_no not in doc.pages:
            regions.append(Region(page=-1, l=0, t=0, r=0, b=0, role="other"))
            continue
        box = prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height)
        label = getattr(item, "label", None)
        if label == DocItemLabel.FORMULA:
            role, text, latex = "formula", getattr(item, "orig", "") or item.text, item.text
        elif label in (DocItemLabel.TEXT, DocItemLabel.PARAGRAPH):
            role, text, latex = "text", item.text, ""
        else:
            role, text, latex = "other", getattr(item, "text", ""), ""
        regions.append(Region(prov.page_no, box.l, box.t, box.r, box.b, role, text, latex))
    return cluster_formulas(regions), regions


def _locations(doc, item) -> tuple[Location, ...]:
    """Every place the item was found in. A paragraph that runs over a page break has two."""
    found = []
    for prov in getattr(item, "prov", None) or ():
        page = doc.pages.get(prov.page_no)
        box = prov.bbox.to_top_left_origin(page.size.height) if page is not None else None
        found.append(Location(prov.page_no, box and tuple(round(v, 1) for v in (box.l, box.t, box.r, box.b))))
    return tuple(found)


def _source(doc, item, kind: str, text: str | None = None, caption: str = "") -> Source:
    """``text``: what was extracted, if it isn't the text layer of the PDF."""
    if text is None:
        text = getattr(item, "orig", "") or item.text
    return Source(kind, text, caption, locations=_locations(doc, item))


def _cluster_block(
    doc, items: list, members: list[int], regions: list, suspect: bool, page_images: PageImages, assets: AssetWriter
) -> Block:
    """One block for a formula and its fragments; keeps the original text until the repair stage runs."""
    from docling_core.types.doc import DocItemLabel

    parts = []
    for i in members:
        item = items[i]
        if item.label == DocItemLabel.FORMULA:
            latex = item.text.strip()
            parts.append(f"$$\n{latex}\n$$" if latex else " ".join((item.orig or "").split()))
        else:
            parts.append(" ".join(item.text.split()))  # PDF text layers separate words with tabs
    regs = [regions[i] for i in members]
    box = (min(r.l for r in regs), min(r.t for r in regs), max(r.r for r in regs), max(r.b for r in regs))
    kind = "formula" if any(items[i].label == DocItemLabel.FORMULA for i in members) else "text"
    source = reduce(joined, [_source(doc, items[i], kind) for i in members])
    block = Block(kind=kind, md="\n\n".join(p for p in parts if p), page=regs[0].page, suspect=suspect, source=source)
    if suspect:  # the others are never sent to the VLM
        crop = page_images.crop(regs[0].page, box)
        block.image = assets.add_crop(crop) if crop is not None else None
    return block


def _paragraph(doc, item, page: int | None) -> Block:
    """A paragraph that runs over a page break or a column has several places. Docling notes which characters are where."""
    whole, places, spans = _source(doc, item, "text"), _locations(doc, item), [prov.charspan for prov in item.prov]
    follow = all(b[0] == a[1] + 1 for a, b in zip([(0, -1), *spans], [*spans, (len(item.text) + 1, 0)]))
    if len(spans) < 2 or not follow or whole.text != item.text:
        return Block(kind="text", md=item.text.strip(), page=page, source=whole)
    first, *rest = [replace(whole, text=item.text[a:b], locations=(place,)) for (a, b), place in zip(spans, places)]
    block = Block(kind="text", md=first.text.strip(), page=page, source=first)
    for part in rest:
        block.go_on(part.text.strip(), part)
    return block


# Helvetica-Bold advance widths (1/1000 em) for ASCII 32-126
_WIDTHS = (
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556,
    556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611,
    611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
)


def heading_size(text: str, width: float, height: float) -> float:
    """Font size (points) estimated from a heading's box; 0 when it can't be told: text and box don't
    fit each other, or the text is a paragraph-long sentence rather than a title.

    The width is the better measure: box heights vary with ascenders, descenders and page skew.
    """
    def advance(ch: str) -> int:
        code = ord(ch)
        return _WIDTHS[code - 32] if 32 <= code <= 126 else 1000 if code >= 0x2E80 else 556

    ems = sum(advance(ch) for ch in " ".join(text.split())) / 1000
    if ems <= 0 or width <= 0 or height <= 0 or len(text) > 100:
        return 0.0
    size = width / ems
    if height < 0.5 * size:  # e.g. two labels far apart on one line
        return 0.0
    if height < 1.9 * size:
        return size
    lines = 2
    while height > 1.35 * lines * (width * lines / ems):
        lines += 1
    return min(width * lines / ems, height / (1.25 * lines - 0.32))


def _running_heads(doc) -> set[str]:
    """self_refs of "headings" that are page furniture: the same text in the page margin of 3+ pages."""
    from docling_core.types.doc import SectionHeaderItem

    seen: dict[str, list[tuple[int, str]]] = {}
    for item in doc.texts:
        prov = item.prov[0] if item.prov else None
        if not isinstance(item, SectionHeaderItem) or prov is None or prov.page_no not in doc.pages:
            continue
        height = doc.pages[prov.page_no].size.height
        box = prov.bbox.to_top_left_origin(height)
        if box.t < 0.07 * height or box.b > 0.93 * height:
            key = "".join(ch for ch in item.text.lower() if ch.isalpha())
            seen.setdefault(key, []).append((prov.page_no, item.self_ref))
    return {ref for hits in seen.values() if len({page for page, _ in hits}) >= 3 for _, ref in hits}


def docling_to_blocks(
    doc,
    assets: AssetWriter,
    drop_picture_classes: frozenset[str] = frozenset(),
    page_images: PageImages | None = None,
    warnings: list[dict] | None = None,
) -> list[Block]:
    """DoclingDocument -> IR blocks. With ``page_images`` (formula repair on), each formula is merged
    with the stacked text fragments around it into one block that carries its page crop. Without them nothing is merged,
    and what looks garbled is only marked. What is left out for good is added to ``warnings``."""
    from docling_core.types.doc import (
        DocItemLabel,
        ListItem,
        PictureItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
    )

    skip_labels = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
    # captions are rendered with their table/picture; orphan captions stay as text
    attached = {ref.cref for item in [*doc.tables, *doc.pictures] for ref in item.captions} | _running_heads(doc)
    items = [item for item, _ in doc.iterate_items() if item.self_ref not in attached and (getattr(item, "text", "x") or item.orig)]
    clusters, regions = _formula_clusters(doc, items)
    cluster_of = {i: c for c in clusters for i in c[0]} if page_images is not None else {}
    garbled = {i for members, suspect in clusters if suspect for i in members}
    blocks: list[Block] = []
    unread = 0
    for idx, item in enumerate(items):
        page = item.prov[0].page_no if getattr(item, "prov", None) else None
        label, before = getattr(item, "label", None), len(blocks)

        if idx in cluster_of:
            members, suspect = cluster_of[idx]
            if idx == members[0]:  # emitted where its first member was; the others are skipped
                blocks.append(_cluster_block(doc, items, members, regions, suspect, page_images, assets))
        elif isinstance(item, TableItem):
            md, caption = item.export_to_markdown(doc=doc).strip(), item.caption_text(doc)
            if caption and not md.startswith("|"):  # docling writes it above the table as well
                md = md[md.find("\n|") + 1 :]
            if md:
                blocks.append(Block(kind="table", md=md, caption=caption, page=page, source=_source(doc, item, "table", md, caption)))
        elif isinstance(item, PictureItem):
            if picture_class(item) in drop_picture_classes:
                continue
            image, caption = item.get_image(doc), item.caption_text(doc)
            if image is None and not caption:
                unread += 1
                continue
            pic = assets.add_image(image) if image is not None else SavedPicture("", None)
            if item.image is not None:
                item.image._pil = None  # docling keeps every decoded picture; ours is on disk now
            block = picture_block(pic, caption, page)
            if block is None and caption:  # too small to matter, but what was written below it may
                block = Block(kind="text", md=caption, page=page)
            if block is not None:
                block.source = replace(block.source, locations=_locations(doc, item))
                blocks.append(block)
        elif isinstance(item, SectionHeaderItem) or label == DocItemLabel.TITLE:
            level = getattr(item, "level", 1) if isinstance(item, SectionHeaderItem) else 0
            bbox = item.prov[0].bbox if getattr(item, "prov", None) else None
            size = heading_size(item.text, bbox.width, bbox.height) if bbox else 0.0
            source = _source(doc, item, "heading")
            blocks.append(Block(kind="heading", md=item.text.strip(), level=max(level, 1), page=page, size=size, source=source))
        elif isinstance(item, ListItem):
            marker = (item.marker or "-") if item.enumerated else "-"
            line, source = f"{marker} {item.text.strip()}", _source(doc, item, "list")
            if blocks and blocks[-1].kind == "list" and blocks[-1].page in (page, None):
                blocks[-1].md += "\n" + line
                blocks[-1].source = joined(blocks[-1].source, source)
                blocks[-1].refresh()
            else:
                blocks.append(Block(kind="list", md=line, page=page, source=source))
        elif label == DocItemLabel.FORMULA:
            latex = item.text.strip()
            if latex:
                blocks.append(Block(kind="formula", md=f"$$\n{latex}\n$$", page=page, source=_source(doc, item, "formula")))
            elif getattr(item, "orig", ""):
                blocks.append(Block(kind="text", md=item.orig.strip(), page=page, source=_source(doc, item, "formula")))
        elif label == DocItemLabel.CODE:
            blocks.append(Block(kind="code", md=f"```\n{item.text.rstrip()}\n```", page=page, source=_source(doc, item, "code")))
        elif isinstance(item, TextItem) and label not in skip_labels:
            if item.text.strip():
                blocks.append(_paragraph(doc, item, page))
        if idx in garbled and len(blocks) > before:
            blocks[-1].suspect = True
    if unread:
        message = f"{unread} pictures without a caption could not be read, so they are left out."
        log.warning(message)
        if warnings is not None:
            warnings.append({"code": "unread_pictures", "message": message})
    return blocks
