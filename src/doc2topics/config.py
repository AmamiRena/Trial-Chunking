"""Pipeline configuration: YAML file + keyword overrides, validated by pydantic."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class MissingKeyError(RuntimeError):
    """An API provider is configured but its key isn't in the environment."""


def openrouter_client_kwargs() -> dict:
    """Connection settings for LangChain's OpenAI classes pointed at OpenRouter's OpenAI-compatible API."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise MissingKeyError("Provider 'openrouter' needs the OPENROUTER_API_KEY environment variable")
    return {
        "base_url": os.environ.get("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL),
        "api_key": key,
        "default_headers": {"X-Title": "doc2topics"},  # app name on OpenRouter's usage page
    }


class EmbeddingsConfig(BaseModel):
    provider: Literal["local", "openai", "voyage", "openrouter", "none"] = "local"
    model: str | None = None  # None -> provider default

    @property
    def model_name(self) -> str:
        return self.model or EMBEDDING_DEFAULTS.get(self.provider, "")


class VlmConfig(BaseModel):
    provider: Literal["local", "anthropic", "openai", "openrouter", "none"] = "local"
    model: str | None = None
    max_words: int = 60
    min_image_px: int = 48  # smaller images (icons, bullets) are dropped entirely

    @property
    def model_name(self) -> str:
        return self.model or VLM_DEFAULTS.get(self.provider, "")


class ChunkingConfig(BaseModel):
    split_level: int | Literal["auto"] = "auto"
    min_tokens: int = 200
    max_tokens: int = 1500
    breakpoint_percentile: float = Field(90, ge=0, le=100)
    merge_similarity: float = 0.5


class PdfConfig(BaseModel):
    ocr: bool = False
    ocr_engine: Literal["docling", "paddleocr", "mistral"] = "docling"  # reads the pages when `ocr` is on
    ocr_model: str | None = None  # None -> OCR_DEFAULTS[ocr_engine]
    table_mode: Literal["accurate", "fast"] = "accurate"
    formula_enrichment: bool = True
    images_scale: float = 2.0
    page_range: tuple[int, int] | None = None  # 1-based, inclusive; None = all pages
    classify_pictures: bool = True  # docling figure classifier, used to drop decorative images
    drop_picture_classes: list[str] = ["logo", "icon", "signature", "stamp", "bar_code", "qr_code"]
    formula_repair: Literal["none", "anthropic", "openai", "openrouter"] = "none"  # re-transcribe garbled formulas with a VLM
    formula_repair_model: str | None = None  # None -> VLM_DEFAULTS[formula_repair]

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


class _StrictSection(BaseModel):
    """A misspelt setting is an error, and one left empty in the YAML keeps its default."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _empty_means_default(cls, data):
        return {k: v for k, v in data.items() if v is not None} if isinstance(data, dict) else data


_Score = Annotated[float, Field(ge=0, le=1)]


class ConfidenceConfig(_StrictSection):
    """How far each kind of evidence is trusted; also picks the best of several definitions."""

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
    enabled: bool = True  # write graph.json next to manifest.json

    references: bool = True  # "see Section 3.2", "Figure 4"

    concepts: bool = True  # links through defined terms
    max_concept_edges: int = Field(6, ge=0)  # per topic, strongest first; keeps the map readable
    max_concept_share: float = Field(0.5, gt=0, le=1)  # ignore terms found in more than this share of topics
    aliases: dict[str, list[str]] = {}  # concept -> other names the text uses for it
    ignore: list[str] = []  # terms that should never become concepts
    term_model: Literal["none", "gliner2"] = "none"  # also find terms that are used but never defined (local model)

    similarity: bool = True  # `similar` edges from the configured embeddings (none if provider is "none")
    max_similar_edges: int = Field(3, ge=0)  # per topic; a link needs both topics to rank each other this high
    similar_percentile: float = Field(90, ge=0, le=100)  # keep pairs scoring above this share of all pairs
    similar_min_score: _Score = 0.0  # drop links scoring below this, whatever their percentile
    similar_min_topics: int = Field(6, ge=3)  # with fewer, the mean vector and the percentile mean nothing
    similar_piece_tokens: int = Field(300, ge=50)  # topics are embedded in pieces: small models read only 512 tokens

    confidence: ConfidenceConfig = ConfidenceConfig()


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
            data = yaml.safe_load(Path(path).read_text()) or {}
        for section, values in overrides.items():
            values = {k: v for k, v in (values or {}).items() if v is not None}
            target = data.setdefault(section, {})
            for provider, model in (("provider", "model"), ("ocr_engine", "ocr_model")):
                if provider in values and values[provider] != target.get(provider) and model not in values:
                    target.pop(model, None)  # a model name from another provider would be wrong
            target.update(values)
        return cls.model_validate(data)
