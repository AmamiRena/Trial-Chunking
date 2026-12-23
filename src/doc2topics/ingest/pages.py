"""Which pages of a PDF to read."""

from __future__ import annotations

from pathlib import Path


class PageRangeError(ValueError):
    """The requested pages don't exist; the message is meant for the user."""


class ReadingError(RuntimeError):
    """Not a single page could be read; the message is meant for the user."""


def page_numbers(src: Path, page_range: tuple[int, int] | None) -> list[int]:
    """The requested pages (1-based) that the document has."""
    import pypdfium2 as pdfium  # ships with docling

    pdf = pdfium.PdfDocument(str(src))
    try:
        count = len(pdf)
    finally:
        pdf.close()
    first, last = page_range or (1, count)
    pages = list(range(max(first, 1), min(last, count) + 1))
    if not pages:
        raise PageRangeError(f"Pages {first}-{last} are outside this {count}-page document")
    return pages
