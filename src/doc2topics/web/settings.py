"""Settings page backend: config.yaml values, how to show them, and API keys in .env."""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values, set_key, unset_key
from pydantic import ValidationError

from ..config import EMBEDDING_DEFAULTS, OCR_DEFAULTS, VLM_DEFAULTS, Config
from ..ingest.paddle_ocr import INSTALL_HINT, paddle_python
from ..relate.terms import missing_package, uses_term_model
from .yaml_edit import set_values

EMBEDDING_PROVIDERS = ["local", "openai", "voyage", "openrouter", "none"]
VLM_PROVIDERS = ["local", "anthropic", "openai", "openrouter", "none"]
OCR_ENGINES = ["docling", "paddleocr", "mistral"]
TERM_MODELS = ["none", "gliner2"]
REPAIR_PROVIDERS = ["none", "anthropic", "openai", "openrouter"]

API_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "voyage": "VOYAGE_API_KEY",
    "mistral": "MISTRAL_API_KEY",
}
PACKAGES = {  # optional extra -> module it installs
    "openrouter": "langchain_openai",
    "openai": "langchain_openai",
    "anthropic": "langchain_anthropic",
    "voyage": "langchain_voyageai",
    "mistral": "requests",
}
MODEL_OF = {  # provider setting -> the model setting that only makes sense with it
    "embeddings.provider": "embeddings.model",
    "vlm.provider": "vlm.model",
    "pdf.formula_repair": "pdf.formula_repair_model",
    "pdf.ocr_engine": "pdf.ocr_model",
}


class SettingsError(ValueError):
    """A change the user has to correct; the message is shown on the page."""


def _f(path: str, label: str, type_: str, help_: str = "", **extra) -> dict:
    return {"path": path, "label": label, "type": type_, "help": help_, **extra}


SHARE = {"min": 0, "max": 1, "step": 0.05}

# Every setting in Config has an entry here (checked by tests/test_web.py).
SECTIONS: list[dict] = [
    {
        "id": "chunking",
        "title": "Topic size",
        "intro": "How a document is cut into topics.",
        "fields": [
            _f("chunking.split_level", "Split at heading level", "level", "Automatic, or a fixed depth: 1 = chapters, 2 = sections."),
            _f("chunking.min_tokens", "Smallest topic (tokens)", "int", "Smaller topics are merged into a similar neighbour.", min=0),
            _f("chunking.max_tokens", "Largest topic (tokens)", "int", "Larger topics are split where the subject changes.", min=1),
            _f("chunking.breakpoint_percentile", "Split sensitivity (percentile)", "number", "Higher means fewer splits inside long sections.", min=0, max=100, step=1),
            _f("chunking.merge_similarity", "Similarity needed to merge", "number", "Applies when two small topics sit under different sections.", **SHARE),
        ],
    },
    {
        "id": "embeddings",
        "title": "Embeddings",
        "intro": "The model that measures how similar two passages are.",
        "fields": [
            _f("embeddings.provider", "Provider", "choice", "“none” uses headings and size limits only.", options=EMBEDDING_PROVIDERS),
            _f("embeddings.model", "Model", "text", "Leave empty for the provider's default.", provider="embeddings.provider", defaults=EMBEDDING_DEFAULTS),
        ],
    },
    {
        "id": "vlm",
        "title": "Picture descriptions",
        "intro": "A vision model describes each picture so text-only readers get its content.",
        "fields": [
            _f("vlm.provider", "Provider", "choice", "“none” skips descriptions.", options=VLM_PROVIDERS),
            _f("vlm.model", "Model", "text", "Leave empty for the provider's default.", provider="vlm.provider", defaults=VLM_DEFAULTS),
            _f("vlm.max_words", "Longest description (words)", "int", min=1),
            _f("vlm.min_image_px", "Ignore pictures smaller than (pixels)", "int", "Drops icons and decorations.", min=0),
        ],
    },
    {
        "id": "pdf",
        "title": "PDF reading",
        "intro": "Changing pages, OCR, tables, formulas, image scale or classification reads the PDF again, which is slow.",
        "fields": [
            _f("pdf.page_range", "Pages", "pages", "Empty reads the whole document."),
            _f("pdf.ocr", "Scanned pages (OCR)", "bool", "Reads text from page images. Slower."),
            _f("pdf.ocr_engine", "OCR engine", "choice", "Used when OCR is on. “docling” and “paddleocr” run on this computer; “mistral” uploads the pages and bills per page.", options=OCR_ENGINES),
            _f("pdf.ocr_model", "OCR model", "text", "Mistral: the OCR model. PaddleOCR: the formula model. Leave empty for the default.", provider="pdf.ocr_engine", defaults=OCR_DEFAULTS),
            _f("pdf.table_mode", "Table reading", "choice", options=["accurate", "fast"]),
            _f("pdf.formula_enrichment", "Convert formulas to LaTeX", "bool", "Slow without a GPU. Off keeps the raw text."),
            _f("pdf.formula_repair", "Repair garbled formulas with", "choice", "Reads broken formulas again from a crop of the page.", options=REPAIR_PROVIDERS),
            _f("pdf.formula_repair_model", "Repair model", "text", "Leave empty for the provider's default.", provider="pdf.formula_repair", defaults=VLM_DEFAULTS),
            _f("pdf.images_scale", "Picture resolution (scale)", "number", min=0.5, max=8, step=0.5),
            _f("pdf.classify_pictures", "Recognise decorative pictures", "bool"),
            _f("pdf.drop_picture_classes", "Picture types to drop", "list", "Separate with commas."),
        ],
    },
    {
        "id": "relate",
        "title": "Relationship map",
        "intro": "Which links between topics are found. Rebuilding the map applies these without converting again.",
        "fields": [
            _f("relate.enabled", "Build the map when converting", "bool"),
            _f("relate.references", "Link explicit references", "bool", "“see Section 3.2”, “Figure 4”, “Eq. (5)”."),
            _f("relate.concepts", "Link shared concepts", "bool", "Terms one topic defines and another uses."),
            _f("relate.max_concept_edges", "Concept links per topic", "int", "Strongest first.", min=0),
            _f("relate.max_concept_share", "Ignore terms found in more than this share of topics", "number", min=0.01, max=1, step=0.05),
            _f("relate.aliases", "Other names for a concept", "map", "One per line, for example: Loan-to-value ratio: LTV, loan to value"),
            _f("relate.ignore", "Terms that are never concepts", "list", "Separate with commas."),
            _f("relate.term_model", "Find undefined terms with", "choice", "“gliner2” also links terms a text uses without defining, which helps with prose. Runs on this computer; the first run downloads 1.5 GB.", options=TERM_MODELS),
            _f("relate.similarity", "Link similar topics", "bool", "Uses the embeddings provider above."),
            _f("relate.max_similar_edges", "Similar links per topic", "int", min=0),
            _f("relate.similar_percentile", "Similarity cut-off (percentile)", "number", "Higher means fewer, closer links.", min=0, max=100, step=1),
            _f("relate.similar_min_score", "Lowest similarity score", "number", **SHARE),
            _f("relate.similar_min_topics", "Fewest topics for similar links", "int", "Shorter documents get none.", min=3),
            _f("relate.similar_piece_tokens", "Comparison piece size (tokens)", "int", "Changing it embeds the document again.", min=50),
        ],
    },
    {
        "id": "confidence",
        "title": "Trust in evidence",
        "intro": "From 0 to 1. When a term is defined in several places, the most trusted kind wins. 0 rejects that kind of definition.",
        "fields": [
            _f("relate.confidence.formula", "Formula", "number", "CPR = 1-(1-SMM)^12", **SHARE),
            _f("relate.confidence.heading", "Heading", "number", "“Duration” as a heading", **SHARE),
            _f("relate.confidence.label", "Label", "number", "“Conforming loans : Meet GSE size …”", **SHARE),
            _f("relate.confidence.prose", "Prose", "number", "“X is defined as …”", **SHARE),
            _f("relate.confidence.abbreviation", "Abbreviation", "number", "“Weighted Average Life (WAL)”", **SHARE),
            _f("relate.confidence.mention", "Main topic of a term", "number", "Terms found by the model above", **SHARE),
            _f("relate.confidence.reference", "Explicit reference", "number", "Written on reference links", **SHARE),
            _f("relate.confidence.embedding", "Similarity", "number", "Written on similar links", **SHARE),
        ],
    },
    {
        "id": "resources",
        "title": "Memory and requests",
        "intro": "Upper limits. They change how long a document takes, not the result.",
        "fields": [
            _f("resources.max_requests", "Online requests at once", "int", "To an OCR or vision service. Lower it if the service reports too many requests.", min=1, max=32),
            _f("resources.batch_pages", "PDF pages in memory at once", "int", "For docling. Lower it if the computer runs out of memory.", min=1),
        ],
    },
]  # fmt: skip
FIELDS = {f["path"]: f for s in SECTIONS for f in s["fields"]}

# offered when converting one document, without touching config.yaml
PER_RUN = [
    "pdf.page_range", "pdf.ocr", "pdf.ocr_engine", "chunking.split_level", "chunking.min_tokens", "chunking.max_tokens",
    "embeddings.provider", "vlm.provider", "pdf.formula_repair",
]  # fmt: skip


def flatten(cfg: Config) -> dict[str, Any]:
    data = cfg.model_dump(mode="json")

    def get(path: str) -> Any:
        node = data
        for key in path.split("."):
            node = node[key]
        return node

    return {path: get(path) for path in FIELDS}


def _nest(data: dict, path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for key in parents:
        if not isinstance(data.get(key), dict):
            data[key] = {}
        data = data[key]
    data[last] = value


def _complete(changes: dict[str, Any], current: dict[str, Any], allowed) -> dict[str, Any]:
    """Reject unknown settings; a new provider drops the old provider's model name."""
    unknown = set(changes) - set(allowed)
    if unknown:
        raise SettingsError(f"Unknown setting: {', '.join(sorted(unknown))}")
    changes = dict(changes)
    for provider, model in MODEL_OF.items():
        if provider in changes and model not in changes and changes[provider] != current[provider]:
            changes[model] = None
    return changes


def _validate(data: dict) -> Config:
    try:
        cfg = Config.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        loc = [str(p) for p in first["loc"]]
        field = next((FIELDS[".".join(loc[:n])] for n in range(len(loc), 0, -1) if ".".join(loc[:n]) in FIELDS), None)
        raise SettingsError(f"{field['label'] if field else '.'.join(loc)}: {first['msg']}") from e
    values = flatten(cfg)
    for path, field in FIELDS.items():  # limits the pipeline relies on but Config doesn't state
        value = values[path]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value < field.get("min", value) or value > field.get("max", value):
                raise SettingsError(f"{field['label']}: must be between {field.get('min', '…')} and {field.get('max', '…')}")
    if isinstance(cfg.chunking.split_level, int) and cfg.chunking.split_level < 1:
        raise SettingsError("Split at heading level: must be automatic or at least 1")
    if cfg.chunking.min_tokens >= cfg.chunking.max_tokens:
        raise SettingsError("Smallest topic must be below largest topic")
    if cfg.pdf.page_range and not 1 <= cfg.pdf.page_range[0] <= cfg.pdf.page_range[1]:
        raise SettingsError("Pages: the first page must be at least 1 and not after the last page")
    return cfg


class Settings:
    """One config.yaml and the .env next to it."""

    def __init__(self, config_path: Path):
        self.path = config_path.expanduser().resolve()
        self.env_path = self.path.parent / ".env"
        self._from_file: set[str] = set()
        stored = dotenv_values(self.env_path) if self.env_path.exists() else {}
        for name in API_KEYS.values():
            if not os.environ.get(name) and stored.get(name):  # a key set in the terminal wins
                os.environ[name] = stored[name]
                self._from_file.add(name)

    # -- config.yaml

    def _text(self) -> str:
        return self.path.read_text(encoding="utf-8") if self.path.exists() else ""

    def _data(self) -> dict:
        try:
            data = yaml.safe_load(self._text()) or {}
        except yaml.YAMLError as e:
            raise SettingsError(f"{self.path.name} is not valid YAML: {e}") from e
        if not isinstance(data, dict):
            raise SettingsError(f"{self.path.name} must contain settings sections")
        return data

    def config(self, overrides: dict[str, Any] | None = None) -> Config:
        """config.yaml, with one document's overrides (``{"pdf.page_range": None}``) on top."""
        data = self._data()
        base = _validate(data)
        if not overrides:
            return base
        for path, value in _complete(overrides, flatten(base), PER_RUN + list(MODEL_OF.values())).items():
            _nest(data, path, value)
        return _validate(data)

    def describe(self) -> dict:
        error = None
        try:
            values = flatten(self.config())
        except SettingsError as e:
            values, error = flatten(Config()), str(e)
        return {
            "config_path": str(self.path),
            "env_path": str(self.env_path),
            "exists": self.path.exists(),
            "error": error,
            "sections": SECTIONS,
            "per_run": PER_RUN,
            "values": values,
            "defaults": flatten(Config()),
            "keys": self.keys(),
        }

    def update(self, changes: dict[str, Any]) -> None:
        """Write only the changed values, so comments and hand edits in the file survive."""
        data = self._data()
        try:
            current = flatten(Config.model_validate(data))
        except ValidationError:  # this very change may be the one that repairs the file
            current = flatten(Config())
        changes = _complete(changes, current, FIELDS)
        for path, value in changes.items():
            _nest(data, path, value)
        _validate(data)
        try:
            text = set_values(self._text(), changes)
        except (ValueError, yaml.YAMLError) as e:
            raise SettingsError(f"Couldn't update {self.path.name}: {e}") from e
        self._write(text)

    def _write(self, text: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            if self.path.exists():
                shutil.copymode(self.path, tmp)
            else:
                os.chmod(tmp, 0o644)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # -- API keys

    def keys(self) -> list[dict]:
        out = []
        for provider, name in API_KEYS.items():
            value = os.environ.get(name, "")
            out.append(
                {
                    "name": name,
                    "provider": provider,
                    "source": None if not value else ("file" if name in self._from_file else "terminal"),
                    "ending": value[-4:] if len(value) >= 16 else "",
                    "installed": importlib.util.find_spec(PACKAGES[provider]) is not None,
                }
            )
        return out

    def set_api_key(self, name: str, value: str) -> None:
        self._check_editable(name)
        value = value.strip()
        if len(value) < 8 or not value.isascii() or not value.isprintable() or " " in value or "'" in value:
            raise SettingsError("That doesn't look like an API key")
        if not self.env_path.exists():
            self.env_path.touch(mode=0o600)
        set_key(self.env_path, name, value)
        self.env_path.chmod(0o600)  # readable by this user only
        os.environ[name] = value
        self._from_file.add(name)

    def remove_api_key(self, name: str) -> None:
        self._check_editable(name)
        if name in self._from_file:
            unset_key(self.env_path, name)
            os.environ.pop(name, None)
            self._from_file.discard(name)

    def _check_editable(self, name: str) -> None:
        if name not in API_KEYS.values():
            raise SettingsError(f"Unknown key: {name}")
        if os.environ.get(name) and name not in self._from_file:
            raise SettingsError(f"{name} was set in the terminal that started this app; change it there")


def missing_requirements(cfg: Config, suffix: str) -> list[str]:
    """What a conversion would fail on, known before spending minutes on reading the document."""
    used = {cfg.embeddings.provider, cfg.vlm.provider}
    if suffix == ".pdf":
        used.add(cfg.pdf.formula_repair if cfg.pdf.reader == "docling" else cfg.pdf.reader)
    problems = []
    if "paddleocr" in used and paddle_python() is None:
        problems.append(INSTALL_HINT)
    if uses_term_model(cfg.relate) and (problem := missing_package(cfg.relate)):
        problems.append(problem)
    for provider in API_KEYS:
        if provider not in used:
            continue
        if importlib.util.find_spec(PACKAGES[provider]) is None:
            problems.append(f"provider “{provider}” isn't installed (pip install -e '.[{provider}]')")
        elif not os.environ.get(API_KEYS[provider]):
            problems.append(f"{API_KEYS[provider]} is not set")
    return problems
