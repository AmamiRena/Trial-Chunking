"""Questions to a vision model about picture files: answers are stored, requests and memory bounded."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from ..bounded import run_bounded
from ..ir import Block, opened
from ..stages import read_json, write_json

log = logging.getLogger(__name__)


def ask_about_images(
    blocks: list[Block],
    key_of: Callable[[object], str],
    make_model: Callable[[], object],
    cache_file: Path,
    what: str,
    max_requests: int = 1,
    max_failures: int = 3,
) -> dict[int, str]:
    """The model's answer for each block's image, by position; a block without one got no answer.

    Answers are saved one by one under ``key_of(image)``, so nothing is asked (or billed) twice. A picture
    is only in memory while its key is computed or its request is being sent. After ``max_failures``
    failures in a row (no credit, provider down) nothing more is asked.
    """
    cache = read_json(cache_file)
    keys: list[str] = []
    missing: dict[str, Block] = {}
    for b in blocks:
        with opened(b.image) as image:
            keys.append(key_of(image))
        if keys[-1] not in cache:
            missing.setdefault(keys[-1], b)
    if missing:
        log.info("%s: asking about %d of %d images, %d at a time", what, len(missing), len(blocks), max_requests)
        model = make_model()
        failures = 0

        def to_ask():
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
            cache[key] = answer
            write_json(cache_file, cache)
    return {i: cache[key] for i, key in enumerate(keys) if key in cache}
