"""EPUB -> Markdown via pandoc (MathML becomes LaTeX, images are extracted).

Docling has no EPUB reader. Without pandoc we fall back to feeding each spine XHTML file to
docling's HTML backend, which keeps headings/tables but loses MathML formulas and images.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def epub_to_markdown(src: Path, work_dir: Path) -> tuple[str, Path]:
    """Return (markdown, media_root) where image paths in the markdown are relative to media_root."""
    work_dir.mkdir(parents=True, exist_ok=True)
    md_file = work_dir / "pandoc.md"
    if not md_file.exists():
        subprocess.run(
            [
                "pandoc", str(src.resolve()),
                "-t", "gfm+tex_math_dollars",
                "--wrap=none",
                "--extract-media=media",
                "-o", md_file.name,
            ],
            cwd=work_dir,
            check=True,
            capture_output=True,
        )
        answer = subprocess.run(["pandoc", "--version"], check=True, capture_output=True, text=True).stdout
        (work_dir / _VERSION).write_text(answer.split("\n")[0].removeprefix("pandoc").strip(), encoding="utf-8")
    return md_file.read_text(encoding="utf-8"), work_dir


_VERSION = "pandoc.version"


def pandoc_version(work_dir: Path) -> str | None:
    """Of the pandoc that wrote what is stored there."""
    file = work_dir / _VERSION
    return file.read_text(encoding="utf-8") if file.exists() else None


def has_pandoc() -> bool:
    return shutil.which("pandoc") is not None


def epub_title(src: Path) -> str | None:
    from ebooklib import epub

    try:
        meta = epub.read_epub(str(src), options={"ignore_ncx": True}).get_metadata("DC", "title")
    except Exception:
        return None
    return meta[0][0].strip() if meta else None


def epub_chapters_html(src: Path) -> list[tuple[str, bytes]]:
    """(name, xhtml bytes) for each spine document, in reading order."""
    from ebooklib import ITEM_DOCUMENT, epub

    book = epub.read_epub(str(src), options={"ignore_ncx": True})
    out = []
    for idref, _linear in book.spine:
        item = book.get_item_with_id(idref)
        if item is not None and item.get_type() == ITEM_DOCUMENT:
            out.append((Path(item.get_name()).with_suffix(".html").name, item.get_content()))
    return out
