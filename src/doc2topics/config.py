"""Pipeline configuration: YAML file + keyword overrides, validated by pydantic."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

EMBEDDING_DEFAULTS = {
    "local": "BAAI/bge-small-en-v1.5",
    "openai": "text-embedding-3-small",
    "voyage": "voyage-3",
    "openrouter": "openai/text-embedding-3-small",  # OpenRouter ids are "<vendor>/<model>"
}
VLM_DEFAULTS = {
    "local": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
    "openrouter": "anthropic/claude-haiku-5.5",
}

OCR_DEFAULTS = {
    "mistral": "mistral-ocr-latest",
    "paddleocr": "PP-FormulaNet_plus-M",  # the formula model: the part that decides speed and formula quality
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def openrouter_client_kwargs() -> dict:
    """Connection settings for LangChain's OpenAI classes pointed at OpenRouter's OpenAI-compatible API."""
    return {
        "base_url": os.environ.get("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL),
        "api_key": os.environ["OPENROUTER_API_KEY"],  # requirements_check.ensure looked for it before
        "default_headers": {"X-Title": "doc2topics"},  # app name on OpenRouter's usage page
    }


def explain_errors(error: ValidationError) -> str:
    """What is wrong with which setting, in one line: for the person who wrote it, not for a developer."""
    problems: dict[str, str] = {}
    for e in error.errors():
        path, section = [], Config
        for part in e["loc"]:  # goes on below the setting itself, into the types that were tried
            path.append(str(part))
            field = section.model_fields.get(part)
            if field is None or not (isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel)):
                break
            section = field.annotation
        problems.setdefault(".".join(path), e["msg"].removeprefix("Value error, "))
    return "; ".join(f"{path}: {problem}" for path, problem in problems.items())


class _Section(BaseModel):
    """Limits are stated here, so Python callers, the command line and the web form all get the same ones."""

    model_config = ConfigDict(allow_inf_nan=False)


class EmbeddingsConfig(_Section):
    provider: Literal["local", "openai", "voyage", "openrouter", "none"] = "none"  # none = headings and sizes only
    model: str | None = None  # None -> provider default
    piece_tokens: int = Field(300, ge=50)  # longest text the model gets at once; longer passages are read in pieces

    @property
    def model_name(self) -> str:
        return self.model or EMBEDDING_DEFAULTS.get(self.provider, "")


class VlmConfig(_Section):
    provider: Literal["local", "anthropic", "openai", "openrouter", "none"] = "none"  # none = no descriptions
    model: str | None = None
    max_words: int = Field(60, ge=1)
    min_image_px: int = Field(48, ge=0)  # smaller images (icons, bullets) are dropped entirely

    @property
    def model_name(self) -> str:
        return self.model or VLM_DEFAULTS.get(self.provider, "")


class ChunkingConfig(_Section):
    split_level: Annotated[int, Field(ge=1)] | Literal["auto"] = "auto"
    min_tokens: int = Field(200, ge=0)
    max_tokens: int = Field(1500, ge=1)
    breakpoint_percentile: float = Field(90, ge=0, le=100)
    merge_similarity: float = Field(0.5, ge=0, le=1)

    @model_validator(mode="after")
    def _sizes_in_order(self) -> ChunkingConfig:
        if self.min_tokens >= self.max_tokens:
            raise ValueError(f"the smallest topic (min_tokens {self.min_tokens}) must be below the largest (max_tokens {self.max_tokens})")
        return self


class PdfConfig(_Section):
    ocr: bool = False
    ocr_engine: Literal["docling", "paddleocr", "mistral"] = "docling"  # reads the pages when `ocr` is on
    ocr_model: str | None = None  # None -> OCR_DEFAULTS[ocr_engine]
    table_mode: Literal["accurate", "fast"] = "accurate"
    formula_enrichment: bool = True
    images_scale: float = Field(2.0, ge=0.5, le=8)
    page_range: tuple[int, int] | None = None  # 1-based, inclusive; None = all pages
    classify_pictures: bool = True  # docling figure classifier, used to drop decorative images
    drop_picture_classes: list[str] = ["logo", "icon", "signature", "stamp", "bar_code", "qr_code"]
    formula_repair: Literal["none", "anthropic", "openai", "openrouter"] = "none"  # re-transcribe garbled formulas with a VLM
    formula_repair_model: str | None = None  # None -> VLM_DEFAULTS[formula_repair]

    @field_validator("page_range")
    @classmethod
    def _pages_in_order(cls, pages: tuple[int, int] | None) -> tuple[int, int] | None:
        if pages and not 1 <= pages[0] <= pages[1]:
            raise ValueError("the first page must be at least 1 and not after the last page")
        return pages

    @property
    def formula_repair_model_name(self) -> str:
        return self.formula_repair_model or VLM_DEFAULTS.get(self.formula_repair, "")

    @property
    def ocr_model_name(self) -> str:
        return self.ocr_model or OCR_DEFAULTS.get(self.ocr_engine, "")

    @property
    def reader(self) -> str:
        """What turns PDF pages into text: docling, unless OCR is on with another engine."""
        return self.ocr_engine if self.ocr else "docling"


class _StrictSection(_Section):
    """A misspelt setting is an error, and one left empty in the YAML keeps its default."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _empty_means_default(cls, data):
        return {k: v for k, v in data.items() if v is not None} if isinstance(data, dict) else data


_Score = Annotated[float, Field(ge=0, le=1)]


class ConfidenceConfig(_StrictSection):
    """Weight of each kind of evidence. It ranks links and picks the best of several definitions, and is no probability."""

    # ways a text can define a term (0 = don't accept this kind of definition)
    formula: _Score = 0.95
    heading: _Score = 0.85
    label: _Score = 0.8
    prose: _Score = 0.75
    abbreviation: _Score = 0.6
    mention: _Score = 0.4  # `term_model` only: not a definition, just the topic that clearly deals with the term
    # written on `references` and `similar` links
    reference: _Score = 0.95
    embedding: _Score = 0.5


class RelateConfig(_StrictSection):
    enabled: bool = True  # write graph.json and concepts.jsonl next to manifest.json

    references: bool = True  # "see Section 3.2", "Figure 4"

    concepts: bool = True  # collect the terms (concepts.jsonl) and link the topics that define and use them
    max_concept_edges: int = Field(6, ge=0)  # per topic, strongest first; keeps the map readable
    max_concept_share: float = Field(0.5, gt=0, le=1)  # the map leaves out terms named in more than this share of topics
    aliases: dict[str, list[str]] = {}  # concept -> other names the text uses for it
    ignore: list[str] = []  # terms that should never become concepts
    term_model: Literal["none", "gliner2"] = "none"  # also find terms that are used but never defined (local model)

    similarity: bool = True  # `similar` edges from the configured embeddings (none if provider is "none")
    max_similar_edges: int = Field(3, ge=0)  # per topic; a link needs both topics to rank each other this high
    similar_percentile: float = Field(90, ge=0, le=100)  # keep pairs scoring above this share of all pairs
    similar_min_score: _Score = 0.0  # drop links scoring below this, whatever their percentile
    similar_min_topics: int = Field(6, ge=3)  # with fewer, the mean vector and the percentile mean nothing
    similar_piece_tokens: int = Field(300, ge=50)  # as embeddings.piece_tokens, when whole topics are compared

    confidence: ConfidenceConfig = ConfidenceConfig()

    @property
    def uses_term_model(self) -> bool:
        return self.enabled and self.concepts and self.term_model != "none"


class ResourcesConfig(_StrictSection):
    """Ceilings on memory and on requests; they change how fast a document is done, not the result."""

    max_requests: int = Field(4, ge=1, le=32)  # open at once to an online OCR or vision model
    batch_pages: int = Field(16, ge=1)  # PDF pages docling holds in memory at once


class Config(BaseModel):
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    vlm: VlmConfig = VlmConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    pdf: PdfConfig = PdfConfig()
    relate: RelateConfig = RelateConfig()
    resources: ResourcesConfig = ResourcesConfig()

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: dict) -> Config:
        """Load YAML (explicit path, else $DOC2TOPICS_CONFIG, else defaults) and deep-merge overrides.

        Overrides are section dicts, e.g. ``Config.load(chunking={"max_tokens": 800})``.
        """
        path = path or os.environ.get("DOC2TOPICS_CONFIG")
        data: dict = {}
        if path:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            if not isinstance(data, dict):
                raise ValueError("must contain settings sections, such as 'chunking:'")
            data = {section: values for section, values in data.items() if values is not None}  # "relate:" and nothing below
        for section, values in overrides.items():
            values = {k: v for k, v in (values or {}).items() if v is not None}
            target = data.setdefault(section, {})
            for provider, model in (("provider", "model"), ("ocr_engine", "ocr_model")):
                if provider in values and values[provider] != target.get(provider) and model not in values:
                    target.pop(model, None)  # a model name from another provider would be wrong
            target.update(values)
        return cls.model_validate(data)
