"""PaddleOCR, local: layout, text, tables (PP-StructureV3) and formulas (PP-FormulaNet) -> Markdown.

It runs as a separate process in its own virtual environment, because its packages (opencv-contrib,
numpy) replace the ones docling needs.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

from .ocr import OcrError, OcrPage
from .paddle_worker import MARK

log = logging.getLogger(__name__)

DPI = 200
WORKER = Path(__file__).with_name("paddle_worker.py")
INSTALL_HINT = (
    "PaddleOCR isn't installed. Create its own environment in this folder: python3.12 -m venv .venv-paddle && "
    ".venv-paddle/bin/pip install paddlepaddle 'paddleocr[doc-parser]' 'tokenizers<1' onnxruntime "
    "(Intel Macs: paddlepaddle==3.0.0 onnxruntime==1.23.2)"
)


_BULLET = re.compile(r"^(?:[•●▪◦]\s*|o (?=[A-Z]))", re.M)  # list marks come back as the characters they look like
_LIST_GAP = re.compile(r"^( *- .*)\n\s*\n(?= *- )", re.M)


def _lists(md: str) -> str:
    """Real Markdown lists, without the blank lines that would break them into single items."""
    return _LIST_GAP.sub(r"\1\n", _BULLET.sub(lambda m: "  - " if m[0].startswith("o") else "- ", md))


def paddle_python() -> str | None:
    """The Python that has PaddleOCR: $DOC2TOPICS_PADDLE_PYTHON, ./.venv-paddle, or this one."""
    configured = os.environ.get("DOC2TOPICS_PADDLE_PYTHON")
    if configured:
        return configured if Path(configured).exists() else None
    for local in (Path(".venv-paddle/bin/python"), Path(".venv-paddle/Scripts/python.exe")):
        if local.exists():
            return str(local.absolute())  # not resolve(): the link itself is what selects the environment
    return sys.executable if importlib.util.find_spec("paddleocr") else None


def read_pages(src: Path, pages: list[int], model: str, max_requests: int = 1) -> Iterator[OcrPage]:
    python = paddle_python()
    if python is None:
        raise OcrError(INSTALL_HINT)
    import pypdfium2 as pdfium  # ships with docling

    with tempfile.TemporaryDirectory(prefix="doc2topics-paddle-") as tmp, open(Path(tmp, "log.txt"), "w+") as errors:
        worker = subprocess.Popen(
            [python, "-I", str(WORKER), model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, encoding="utf-8",
        )  # fmt: skip
        pdf = pdfium.PdfDocument(str(src))
        try:
            log.info("Starting PaddleOCR (the first run downloads its models)")
            _wait(worker, errors)
            for n in pages:
                image = Path(tmp, f"{n:04d}.png")
                pdf[n - 1].render(scale=DPI / 72).to_pil().convert("RGB").save(image)
                try:
                    worker.stdin.write(f"{image}\n")
                    worker.stdin.flush()
                except BrokenPipeError:
                    pass  # it died; _wait explains why
                _wait(worker, errors)
                yield _page(n, image.with_suffix(""))
                image.unlink()
        finally:
            pdf.close()
            worker.kill()
            worker.communicate()


def _wait(worker: subprocess.Popen, errors) -> None:
    for line in worker.stdout:
        if line.startswith(MARK):
            return
    errors.seek(0)
    lines = [ln.strip() for ln in errors.read().splitlines() if ln.strip()]
    raise OcrError(f"PaddleOCR stopped (exit code {worker.wait()}): {' / '.join(lines[-3:])[:500]}")


def _page(number: int, folder: Path) -> OcrPage:
    file = folder / "page.md"
    markdown = file.read_text(encoding="utf-8") if file.exists() else ""  # a blank page writes nothing
    images = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file() and p != file}
    return OcrPage(number, _lists(markdown), images)
