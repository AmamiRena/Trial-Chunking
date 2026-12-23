"""How far an export can be trusted. That has three sides, and none says anything about the others:

- Were all pages read? If not, the export is only a preview.
- Did the models answer? Where one didn't, the block is "pending" and the next run asks again.
- Should somebody look at it? That depends on the block:

    unflagged        nothing stood out; that is no proof that it is right
    needs_review     a reader saw something wrong with it, and no model was asked
    pending          a model was asked, but there is no answer yet
    rejected         the answer can't be used, so the block is shown as it was found
    model_repaired   what is shown was written by a model. It is well-formed, but nobody has compared it with the source

The command line, the API and the web app all show the ``status`` and the ``messages`` of ``summary``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from .ir import WARNINGS, Block

REASONS = {
    **WARNINGS,
    "garbled_formula": "a formula may be garbled",
    "no_answer": "the model didn't answer",
    "empty_answer": "the model's answer was empty",
    "no_formula": "the model saw no formula there",
    "unbalanced_answer": "the model's answer has a bracket without its counterpart",
    "garbled_answer": "the model's answer may be garbled as well",
}
COMPLETE, NOTES, PREVIEW = "complete", "warnings", "preview"  # status of a whole export

EARLIER_VERSION = {
    "code": "earlier_version",
    "message": "This was converted by an earlier version, which didn't record pages it couldn't read or formulas that look garbled.",
}


def review(b: Block) -> tuple[str, str]:
    """The status of a block, and the reason for it if there is one."""
    if b.warning:
        return "needs_review", b.warning
    if b.answer and b.answer.text is None:
        return "pending", "no_answer"
    if b.answer and b.answer.problem:
        return "rejected", b.answer.problem
    if b.suspect:
        return ("model_repaired", "") if b.answer else ("needs_review", "garbled_formula")
    return "unflagged", ""


def summary(blocks: list[Block], reading: dict) -> dict:
    """For the manifest. ``reading``: the "pages" and "warnings" of the reader, or an earlier summary with them."""
    found: dict[str, list[str]] = {status: [] for status in ("needs_review", "pending", "rejected", "model_repaired")}
    reasons: Counter[str] = Counter()
    for b in blocks:
        status, reason = review(b)
        if status in found:
            found[status].append(b.source.id)
            reasons.update([reason] if reason else [])
    quality = {
        "blocks": len(blocks),
        "origins": dict(sorted(Counter(b.source.origin for b in blocks).items())),
        "without_location": sum(not b.source.locations for b in blocks),
        "pages": reading.get("pages"),  # null: the document has none, or it isn't known
        **found,
        "reasons": dict(sorted(reasons.items())),
        "warnings": reading.get("warnings", []),
    }
    messages = _messages(quality)
    status = PREVIEW if _unread(quality) else NOTES if messages else COMPLETE
    return {"status": status, "messages": messages, **quality}


def _unread(quality: dict) -> list[list[int]]:
    return (quality.get("pages") or {}).get("unread", [])


def is_preview(manifest: dict) -> bool:
    return (manifest.get("quality") or {}).get("status") == PREVIEW


def page_list(ranges: Iterable[Iterable[int]]) -> str:
    """[[3, 3], [17, 32]] -> "pages 3, 17-32"."""
    names = [str(a) if a == b else f"{a}-{b}" for a, b in ranges]
    return f"page{'s' * (len(names) > 1 or '-' in names[0])} {', '.join(names)}"


def _messages(quality: dict) -> list[str]:
    def count(status: str, one: str, many: str) -> list[str]:
        n = len(quality[status])
        return [one if n == 1 else many.format(n)] if n else []

    out = []
    if unread := _unread(quality):
        out.append(f"This is a preview: {page_list(unread)} could not be read completely. The log of the reading stage says why. Convert the document again to try once more.")
    out += [w["message"] for w in quality["warnings"]]
    if n := len(quality["needs_review"]):
        why = [f"{REASONS.get(r, r)} ({k}x)" for r, k in quality["reasons"].items() if r in WARNINGS or r == "garbled_formula"]
        out.append(f"{n} passage{'s' * (n > 1)} should be checked: {'; '.join(why)}.")
    out += count("pending", "A question to a model got no answer. Convert the document again to ask once more.",
                 "{} questions to a model got no answer. Convert the document again to ask once more.")  # fmt: skip
    out += count("rejected", "A model's answer could not be used, so that passage is shown as it was found.",
                 "{} answers of a model could not be used, so these passages are shown as they were found.")  # fmt: skip
    out += count("model_repaired", "A formula was transcribed by a model. Compare it with the source before you rely on it.",
                 "{} formulas were transcribed by a model. Compare them with the source before you rely on them.")  # fmt: skip
    return out
