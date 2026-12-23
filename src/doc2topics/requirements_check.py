"""What the selected features need before any work starts: optional packages and API keys.

This only looks whether they are there: no model is loaded and no service is contacted.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .config import Config
from .stages import STAGES

API_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "voyage": "VOYAGE_API_KEY",
    "mistral": "MISTRAL_API_KEY",
}
MODULES = {  # provider -> the package it is used through; the extra that installs it has the provider's name
    "openrouter": "langchain_openai",
    "openai": "langchain_openai",
    "anthropic": "langchain_anthropic",
    "voyage": "langchain_voyageai",
    "mistral": "requests",
    "gliner2": "gliner2",
}
LOCAL_MODULES = {  # setting -> what "local" means there
    "embeddings.provider": ("langchain_huggingface", "sentence_transformers"),
    "vlm.provider": ("transformers", "torch"),
}
_BUILT_IN = {"none", "docling"}


@dataclass(frozen=True)
class Missing:
    """One thing a feature can't run without."""

    feature: str  # the setting that asks for it, e.g. "embeddings.provider"
    provider: str  # its value, e.g. "openrouter"
    kind: Literal["package", "key"]
    name: str  # of the package or of the environment variable
    hint: str  # how to get it


class RequirementError(RuntimeError):
    """A selected feature can't run here. The message is meant for the user."""

    def __init__(self, missing: Iterable[Missing]):
        self.missing = list(missing)
        super().__init__(describe(self.missing))


def installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def has_key(name: str) -> bool:
    return bool(os.environ.get(name))


def missing_for(feature: str, provider: str) -> list[Missing]:
    """What one feature lacks with this provider."""
    if provider in _BUILT_IN:
        return []
    if provider == "paddleocr":
        from .ingest.paddle_ocr import INSTALL_HINT, paddle_python

        return [] if paddle_python() else [Missing(feature, provider, "package", "PaddleOCR", INSTALL_HINT)]
    modules = LOCAL_MODULES[feature] if provider == "local" else (MODULES[provider],)
    hint = f"pip install 'doc2topics[{provider}]'"
    missing = [Missing(feature, provider, "package", m, hint) for m in modules if not installed(m)]
    key = API_KEYS.get(provider)
    if key and not has_key(key):
        missing.append(Missing(feature, provider, "key", key, "set it in the terminal that starts doc2topics"))
    return missing


def ensure(feature: str, provider: str) -> None:
    """For the code that is about to build the provider, which is only the case when a stored answer is missing."""
    if missing := missing_for(feature, provider):
        raise RequirementError(missing)


def check_requirements(cfg: Config, suffix: str = "", action: str = "convert", until: str = "relate") -> list[Missing]:
    """What this run may need and doesn't have; empty when it can start.

    ``suffix`` is the type of the document (".pdf"), ``action`` either "convert" or "relate" (rebuild the map of
    topics that exist already), ``until`` the last stage to run. Features that are switched off, that come after
    ``until`` or that don't apply to this type of document are left out.
    """
    uses: list[tuple[str, str, str]] = []  # (stage, setting, provider)
    if action == "convert":
        if suffix == ".pdf":
            repairs = cfg.pdf.reader == "docling"  # the crops to repair come from docling
            uses.append(("read", "pdf.ocr_engine", cfg.pdf.reader))
            uses.append(("formulas", "pdf.formula_repair", cfg.pdf.formula_repair if repairs else "none"))
        uses.append(("captions", "vlm.provider", cfg.vlm.provider))
        uses.append(("segment", "embeddings.provider", cfg.embeddings.provider))
    if cfg.relate.enabled or action == "relate":
        uses.append(("relate", "embeddings.provider", cfg.embeddings.provider if cfg.relate.similarity else "none"))
        uses.append(("relate", "relate.term_model", cfg.relate.term_model if cfg.relate.uses_term_model else "none"))
    stages = list(STAGES)[: list(STAGES).index(until) + 1]
    found = [m for stage, feature, provider in uses if stage in stages for m in missing_for(feature, provider)]
    return list(dict.fromkeys(found))


def describe(missing: Iterable[Missing]) -> str:
    """One sentence for each thing to get, naming the settings that ask for it."""
    needs: dict[tuple[str, str], tuple[dict, dict]] = {}
    for m in missing:
        names, users = needs.setdefault((m.kind, m.name if m.kind == "key" else m.hint), ({}, {}))
        names[m.name] = users[f"{m.feature} '{m.provider}'"] = None
    out = []
    for (kind, hint), (names, users) in needs.items():
        what, who = " and ".join(names), " and ".join(users)
        if kind == "key":
            out.append(f"{what} is not set, needed for {who}")
        else:
            out.append(f"{what} {'is' if len(names) == 1 else 'are'}n't installed, needed for {who}: {hint}")
    return "; ".join(out)
