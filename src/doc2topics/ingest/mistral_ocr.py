"""Mistral's OCR API (POST /v1/ocr): pages -> Markdown with LaTeX formulas, tables and picture crops.

The pages are uploaded to Mistral and billed per page. Only the requested pages are sent, in small
batches and a few at a time. When one batch fails, the answers of those already sent are still kept.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path

from ..bounded import run_bounded
from ..config import MissingKeyError
from .ocr import OcrError, OcrPage

log = logging.getLogger(__name__)

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
BATCH_PAGES = 20
MAX_BATCH_BYTES = 30_000_000  # before base64; larger batches are halved
RETRY_WAITS = (2, 10, 30)  # seconds
_TRY_AGAIN = {429, 500, 502, 503, 504}


def read_pages(src: Path, pages: list[int], model: str, max_requests: int = 1) -> Iterator[OcrPage]:
    key = os.environ.get("MISTRAL_API_KEY")
    if not key:
        raise MissingKeyError("OCR engine 'mistral' needs the MISTRAL_API_KEY environment variable")
    import pypdfium2 as pdfium  # ships with docling

    pdf = pdfium.PdfDocument(str(src))
    # cut out of the PDF one by one, here in this thread (pdfium allows no other), as requests become free
    batches = (b for i in range(0, len(pages), BATCH_PAGES) for b in _batches(pdf, pages[i : i + BATCH_PAGES]))
    try:
        # parsed inside the call: an unusable answer must not cost the pages of the other calls
        for _, read in run_bounded(lambda b: list(_parse(_request(b[1], model, key), b[0])), batches, max_requests):
            yield from read
    finally:
        pdf.close()


def _batches(pdf, pages: list[int]) -> Iterator[tuple[list[int], bytes]]:
    data = _extract(pdf, pages)
    if len(data) > MAX_BATCH_BYTES and len(pages) > 1:
        half = len(pages) // 2
        yield from _batches(pdf, pages[:half])
        yield from _batches(pdf, pages[half:])
    else:
        yield pages, data


def _extract(pdf, pages: list[int]) -> bytes:
    """A PDF with just these pages."""
    import pypdfium2 as pdfium

    part, buffer = pdfium.PdfDocument.new(), io.BytesIO()
    try:
        part.import_pages(pdf, [n - 1 for n in pages])
        part.save(buffer)
    finally:
        part.close()
    return buffer.getvalue()


def _request(pdf_bytes: bytes, model: str, key: str) -> dict:
    import requests

    url = os.environ.get("MISTRAL_BASE_URL", MISTRAL_BASE_URL).rstrip("/") + "/ocr"
    body = {
        "model": model,
        "document": {"type": "document_url", "document_url": "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode()},
        "include_image_base64": True,
        "extract_header": True,  # taken out of the text: running heads and page numbers are noise here
        "extract_footer": True,
    }
    for wait in (*RETRY_WAITS, None):
        retry_after = None
        try:
            r = requests.post(url, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=(15, 600))
        except requests.ConnectionError as e:
            problem = f"could not connect ({type(e).__name__})"
        except requests.RequestException as e:  # e.g. a timeout while reading: the pages may already be billed
            raise OcrError(f"Mistral OCR: no usable answer ({type(e).__name__})") from e
        else:
            if r.ok:
                return r.json()
            problem = f"HTTP {r.status_code}: {_message(r)}"
            if r.status_code == 401:
                problem += " (check MISTRAL_API_KEY)"
            if r.status_code not in _TRY_AGAIN:
                raise OcrError(f"Mistral OCR: {problem}")
            retry_after = r.headers.get("Retry-After", "")
        if wait is None:
            raise OcrError(f"Mistral OCR: {problem}")
        wait = min(int(retry_after), 120) if retry_after and retry_after.isdigit() else wait
        log.warning("Mistral OCR: %s; trying again in %d s", problem, wait)
        time.sleep(wait)
    raise AssertionError("unreachable")


def _message(r) -> str:
    try:
        data = r.json()
        text = data.get("message") or data.get("detail") or data
    except (ValueError, AttributeError):
        text = r.text
    return " ".join(str(text).split())[:300]


def _parse(answer: dict, batch: list[int]) -> Iterator[OcrPage]:
    """``index`` counts within the uploaded batch, so pages are matched by position."""
    pages = sorted(answer.get("pages") or [], key=lambda p: p["index"])
    if len(pages) != len(batch):
        raise OcrError(f"Mistral OCR returned {len(pages)} pages for the {len(batch)} it was sent")
    for number, page in zip(batch, pages):
        images = {i["id"]: _decode(i["image_base64"]) for i in page.get("images") or [] if i.get("image_base64")}
        yield OcrPage(number, page.get("markdown") or "", images)


def _decode(data: str) -> bytes:
    return base64.b64decode(data.split(",", 1)[1] if data.startswith("data:") else data)
