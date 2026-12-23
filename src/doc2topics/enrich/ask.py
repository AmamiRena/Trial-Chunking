"""Questions to a vision model about picture files: answers are stored, requests and memory bounded."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ..bounded import run_bounded
from ..config import VLM_DEFAULTS
from ..evidence import digest
from ..ir import Answer, Block, opened
from ..stages import read_json, write_json

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Question:
    """What an answer depends on besides the picture. A stored one only counts if all of this is the same."""

    feature: str  # "formula" or "caption"
    prompt: str  # its version; raised when the wording changes
    provider: str
    model: str
    settings: dict = field(default_factory=dict)  # whatever else shapes the answer, like its length
    earlier_key: Callable[[object], str] | None = None  # picture -> its key in files from before there was this class;
    # they only have answers to version 1 of a prompt

    def about(self, image) -> Answer:
        pixels = hashlib.sha256(repr((image.mode, image.size)).encode() + image.tobytes()).hexdigest()
        return Answer(f"{self.feature}/{self.prompt}", self.provider, self.model, pixels)

    def key(self, asked: Answer) -> str:
        return digest(asked.question, self.provider, self.model, self.settings, asked.image_sha256)


def ask_about_images(
    blocks: list[Block],
    question: Question,
    make_model: Callable[[], object],
    cache_file: Path,
    what: str,
    max_requests: int = 1,
    max_failures: int = 3,
) -> None:
    """Give every block its ``answer``: a stored one, or else the model's; without a text if there is none yet.

    Answers are stored one by one, so nothing is asked (or billed) twice, also not after a crash. A picture is only in
    memory while its key is computed or its request is being sent. After ``max_failures`` failures in a row (no credit,
    provider down) nothing more is asked.
    """
    cache = _load(cache_file)
    keys = []
    earlier: dict[str, set[str]] = defaultdict(set)  # key in an old file -> the pictures of this document that have it
    for b in blocks:
        with opened(b.image) as image:
            b.answer = question.about(image)
            keys.append((question.key(b.answer), question.earlier_key(image) if question.earlier_key and question.prompt == "1" else ""))
        earlier[keys[-1][1]].add(b.answer.image_sha256)
    texts = {new: cache[new]["text"] for new, _ in keys if new in cache}
    old = {new: cache[key] for new, key in keys if new not in texts and key in cache}
    if old:
        # Old keys have neither the shape of the picture nor the provider. An answer still counts if there is only one
        # picture it can belong to, and no sign that another provider was asked for a model of this name.
        mixed = _others(cache_file.parent, question)
        sure = {new for new, key in keys if new in old and not mixed and len(earlier[key]) == 1}
        texts |= {new: text for new, text in old.items() if new in sure}
        if again := len(old) - len(sure):
            log.warning("%s: it isn't certain which picture or provider %d stored answers belong to, so they are asked for again", what, again)

    missing: dict[str, Block] = {}
    for b, (key, _) in zip(blocks, keys):
        if key not in texts:
            missing.setdefault(key, b)
    if missing:
        log.info("%s: asking about %d of %d images, %d at a time", what, len(missing), len(blocks), max_requests)
        model = make_model()
        failures = 0

        def to_ask() -> Iterator[tuple[str, Block]]:
            for entry in missing.items():
                if failures >= max_failures:
                    log.warning("%s: giving up after %d failures in a row", what, failures)
                    return
                yield entry

        def ask(entry: tuple[str, Block]) -> str | Exception:
            try:
                with opened(entry[1].image) as image:
                    return model.describe(image)
            except Exception as e:  # one bad call must not sink the whole book
                return e

        for (key, b), answer in run_bounded(ask, to_ask(), max_requests):
            if isinstance(answer, Exception):
                failures += 1
                log.warning("%s failed for %s on page %s: %s", what, b.asset or "a formula", b.page, answer)
                continue
            failures = 0
            texts[key] = answer
            cache[key] = {**vars(b.answer), "settings": question.settings, "text": answer}
            write_json(cache_file, cache)
    for b, (key, _) in zip(blocks, keys):
        b.answer = Answer(**{**vars(b.answer), "text": texts.get(key)})


def _load(cache_file: Path) -> dict:
    cache = read_json(cache_file)
    if not cache and cache_file.exists() and cache_file.read_bytes().strip() != b"{}":
        aside = cache_file.with_name(f"{cache_file.name}.damaged")
        cache_file.replace(aside)
        log.warning("%s can't be read, so its answers have to be asked for again. It is kept as %s", cache_file.name, aside.name)
    return cache


def _others(cache: Path, question: Question) -> set[str]:
    """Other providers that earlier runs in this folder asked for descriptions by a model of the same name. That can only
    happen with open models, which OpenRouter offers and which can be downloaded as well."""
    if question.feature != "caption":
        return set()
    runs = [read_json(record).get("settings", {}) for record in (cache / "stages" / "captions").glob("*/record.json")]
    runs.append((read_json(cache.parent / "manifest.json").get("config") or {}).get("vlm") or {})
    named = {run["provider"] for run in runs if run.get("provider") and (run.get("model") or VLM_DEFAULTS.get(run["provider"])) == question.model}
    return named - {question.provider}
