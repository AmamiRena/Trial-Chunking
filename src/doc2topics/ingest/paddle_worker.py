"""Runs PaddleOCR inside PaddleOCR's own environment; started by paddle_ocr.py.

Standalone on purpose: it may only import the standard library and paddleocr, never doc2topics.
Protocol: one page image path per line on stdin -> ``page.md`` + pictures in a folder next to the
image, then "<MARK> <folder>" on stdout (PaddleOCR prints there too, hence the mark).

Layout, text and tables (PP-StructureV3) run on ONNX Runtime: on an Intel Mac that took 3 GB and half
a minute per page, where Paddle's own runtime took 9 GB and minutes. The formula models have no ONNX
version, so formulas are left as crops by the first step and read by Paddle in a second one.
"""

import os
import re
import sys
from pathlib import Path

MARK = "@@doc2topics"
_FORMULA = re.compile(r"!\[[^\]]*\]\((imgs/img_in_formula_[^)\s]+)\)")


def read_formulas(page: Path, recognizer) -> None:
    """Replace each formula crop in the page with its LaTeX; a crop that can't be read stays a picture."""

    def latex(m):
        crop = page.parent / m[1]
        text = next(iter(recognizer.predict(str(crop), batch_size=1)))["rec_formula"].strip()
        if not text:
            return m[0]
        crop.unlink()
        return f"\n$$\n{text}\n$$\n"

    page.write_text(_FORMULA.sub(latex, page.read_text(encoding="utf-8")), encoding="utf-8")


def main() -> None:
    formula_model = sys.argv[1]
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import FormulaRecognition, PPStructureV3

    reader = PPStructureV3(
        engine="onnxruntime",
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_formula_recognition=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        use_seal_recognition=False,
        use_chart_recognition=False,  # charts stay pictures, described by the vlm stage
    )
    recognizer = FormulaRecognition(model_name=formula_model)
    print(MARK, "ready", flush=True)
    for line in sys.stdin:
        image = Path(line.rstrip("\n"))
        page = image.with_suffix("") / "page.md"
        for result in reader.predict(str(image)):
            result.save_to_markdown(str(page), pretty=False)
        if page.exists():  # a blank page writes nothing
            read_formulas(page, recognizer)
        print(MARK, page.parent, flush=True)


if __name__ == "__main__":
    main()
