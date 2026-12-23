"""Optional: technical terms tagged by a local model (GLiNER2), for prose that rarely defines its terms.

The model only says "this phrase is a term". Which topic a term belongs to is decided in concepts.py,
and links that rest on it alone carry the method `term_model`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from ..config import RelateConfig
from ..ir import Topic

log = logging.getLogger(__name__)

MODEL = "fastino/gliner2.5-base-v1"
INSTALL_HINT = "relate.term_model 'gliner2' needs an extra package: pip install -e '.[gliner2]'"
# general on purpose, so that they suit a book on any subject
LABELS = {
    "concept": "A technical term or concept that this book explains or relies on",
    "measure": "A named quantity, rate, ratio or measure",
    "method": "A named method, model or technique",
    "category": "A named type of company, asset, security or market",
}
THRESHOLD = 0.5
VERSION = "1"  # bump when anything above changes, so cached tags are redone
MAX_WORDS = 384  # longer passages are read in pieces
SAVE_EVERY = 50  # passages

Tagger = Callable[[str], list[str]]


class TermModelError(RuntimeError):
    """The term model can't run; the message is meant for the user."""


def uses_term_model(cfg: RelateConfig) -> bool:
    return cfg.enabled and cfg.concepts and cfg.term_model != "none"


def missing_package(cfg: RelateConfig) -> str | None:
    missing = cfg.term_model == "gliner2" and importlib.util.find_spec("gliner2") is None
    return INSTALL_HINT if missing else None


def make_tagger() -> Tagger:
    try:
        from gliner2 import AutoExtractor
    except ImportError as e:
        raise TermModelError(INSTALL_HINT) from e
    from huggingface_hub import snapshot_download

    log.info("Loading the term model %s (the first run downloads 1.5 GB)", MODEL)
    with tempfile.TemporaryDirectory(prefix="doc2topics-terms-") as tmp:
        model = AutoExtractor.from_pretrained(str(_loadable(Path(snapshot_download(MODEL)), Path(tmp))), map_location="cpu")

    def tag(text: str) -> list[str]:
        found = model.extract_entities(text, LABELS, threshold=THRESHOLD, include_confidence=True)
        return [hit["text"] for hits in found["entities"].values() for hit in hits]

    return tag


def _loadable(snapshot: Path, tmp: Path) -> Path:
    """The model folder, with one setting rewritten for transformers 4, the last that runs on torch 2.2
    (Intel Macs): it expects the list of special tokens under another name."""
    import transformers

    config = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
    if int(transformers.__version__.split(".")[0]) >= 5 or not isinstance(config.get("extra_special_tokens"), list):
        return snapshot
    for file in snapshot.iterdir():
        os.symlink(file.resolve(), tmp / file.name, target_is_directory=file.is_dir())
    config["additional_special_tokens"] = config.pop("extra_special_tokens")
    (tmp / "tokenizer_config.json").unlink()
    (tmp / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp


def _passages(topic: Topic) -> list[str]:
    out = []
    for b in topic.blocks:
        words = b.md.split()
        if b.kind not in ("text", "list", "heading") or len(words) < 3:
            continue
        pieces = [b.md] if len(words) <= MAX_WORDS else [" ".join(words[i : i + MAX_WORDS]) for i in range(0, len(words), MAX_WORDS)]
        out.extend(pieces)
    return out


def tagged_terms(topics: list[Topic], cache: Path, make: Callable[[], Tagger] = make_tagger) -> list[str]:
    """Every phrase the model tagged, once per tag. The model is only loaded for passages not in the cache."""
    passages = [p for t in topics for p in _passages(t)]
    keys = [hashlib.sha1(p.encode()).hexdigest() for p in passages]
    known = _load(cache)
    missing = {k: p for k, p in zip(keys, passages) if k not in known}
    if missing:
        tag = make()
        log.info("Finding terms in %d passages", len(missing))
        for done, (key, passage) in enumerate(missing.items(), 1):
            known[key] = tag(passage)
            if done % SAVE_EVERY == 0 and done < len(missing):
                _save(cache, known)  # a long book takes a while: keep what is done if the run stops
                log.info("%d of %d passages", done, len(missing))
        _save(cache, {k: known[k] for k in keys})  # drops passages of earlier chunkings
    return [term for k in keys for term in known[k]]


def _load(cache: Path) -> dict[str, list[str]]:
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        return data["passages"] if (data["model"], data["version"]) == (MODEL, VERSION) else {}
    except FileNotFoundError:
        return {}
    except (ValueError, KeyError, TypeError) as e:
        log.warning("Ignoring unreadable term cache %s: %s", cache, e)
        return {}


def _save(cache: Path, passages: dict[str, list[str]]) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": MODEL, "version": VERSION, "passages": passages}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)
