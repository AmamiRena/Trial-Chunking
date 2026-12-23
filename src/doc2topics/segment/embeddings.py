"""Embedding models. Every provider is a LangChain ``Embeddings``; ``LazyEmbeddings`` puts a memory and limits around it."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import EmbeddingsConfig, openrouter_client_kwargs
from ..ir import count_tokens
from ..render.markdown import slugify
from ..requirements_check import ensure
from .vector_cache import VectorCache
from .windows import Count, cut, unit_rows

log = logging.getLogger(__name__)

# of one request; providers allow more, but what was paid for is only stored once the answer is there
MAX_TEXTS, MAX_TOKENS = 256, 50_000
_TOO_LONG = re.compile(r"context.{0,20}length|max\w*.{0,30}(length|tokens|context)|too (long|large|many tokens)|(less|fewer) than \d+ tokens|token limit", re.I)


class EmbeddingError(RuntimeError):
    """The answer of the provider can't be used; the message is meant for the user."""


def make_embeddings(cfg: EmbeddingsConfig) -> Embeddings | None:
    """Build the configured embedder; ``None`` means headings-only (no semantic refinement)."""
    if cfg.provider == "none":
        return None
    ensure("embeddings.provider", cfg.provider)
    if cfg.provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=cfg.model_name, encode_kwargs={"normalize_embeddings": True})
    if cfg.provider == "openai":
        from langchain_openai import OpenAIEmbeddings  # reads OPENAI_API_KEY

        return OpenAIEmbeddings(model=cfg.model_name)
    if cfg.provider == "openrouter":
        from langchain_openai import OpenAIEmbeddings

        # check_embedding_ctx_length=False sends raw strings; the default sends tiktoken ids,
        # which only OpenAI's own endpoint accepts
        return OpenAIEmbeddings(model=cfg.model_name, check_embedding_ctx_length=False, **openrouter_client_kwargs())
    if cfg.provider == "voyage":
        from langchain_voyageai import VoyageAIEmbeddings  # reads VOYAGE_API_KEY

        return VoyageAIEmbeddings(model=cfg.model_name, truncation=False)  # an error, not a text without its end
    raise ValueError(f"Unknown embeddings provider: {cfg.provider}")


@dataclass(frozen=True)
class _Model:
    """A provider that is ready to be asked, and how much of a text its model reads."""

    provider: Embeddings
    limit: int | None = None  # in tokens, without those it adds to every text; None = not known
    count: Count = count_tokens  # by its own tokenizer, if that is known
    revision: str | None = None


def _load(cfg: EmbeddingsConfig) -> _Model:
    provider = make_embeddings(cfg)
    if cfg.provider == "local":
        try:
            return _Model(provider, *_local_limit(provider._client))
        except (AttributeError, TypeError) as e:
            log.info("%s doesn't say how much it reads at once: %s", cfg.model_name, e)
    elif "text-embedding-3" in cfg.model_name or cfg.model_name.endswith("text-embedding-ada-002"):
        return _Model(provider, 8191)  # their tokens are the ones that are counted everywhere here
    return _Model(provider)


def _local_limit(network) -> tuple[int, Count, str | None]:
    """How much a model of sentence-transformers reads, its own way of counting, and its revision."""

    def count(text: str) -> int:
        return len(network.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])

    prompt = network.prompts.get(network.default_prompt_name) or ""
    limit = network.max_seq_length - network.tokenizer.num_special_tokens_to_add() - count(prompt)
    return limit, count, getattr(network[0].auto_model.config, "_commit_hash", None)


class LazyEmbeddings(Embeddings):
    """The configured provider, built when a text has to be embedded that never was: many documents need none.

    The vectors have length 1. A text the model can't read as a whole is divided, and gets the average of its pieces.
    """

    def __init__(self, cfg: EmbeddingsConfig, cache: VectorCache | None = None):
        self.piece_tokens = cfg.piece_tokens  # what is asked for should not be longer
        self._cfg = cfg
        self._cache = cache or VectorCache(None)
        self._model: _Model | None = None

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        wanted = list(dict.fromkeys(texts))
        known = self._cache.get(wanted)
        if len(known) < len(wanted):
            if self._model is None:
                self._model = _load(self._cfg)
                if self._cache.keep_only(self._model.revision):
                    known = {}
            missing = [t for t in wanted if t not in known]
            sizes = [self._model.count(t) for t in missing]
            log.info("Embedding %d texts (%d tokens) with %s; %d are known", len(missing), sum(sizes), self._cfg.model_name, len(known))
            for batch in _batches(missing, sizes):
                self._ask(batch)
            known = self._cache.get(wanted)
        return [known[t] for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def _ask(self, texts: list[str]) -> None:
        """Get the vectors of these texts in one request, if possible, and store them."""
        divided = [self._readable(t) for t in texts]
        pieces = [p for found in divided for p in found]
        try:
            answer = self._model.provider.embed_documents([text for text, _ in pieces])
        except Exception as e:
            longest = max(tokens for _, tokens in pieces)
            if not _says_too_long(e) or len(texts) == 1 and longest < 50:
                raise
            if len(texts) > 1:  # it doesn't say which one
                half = len(texts) // 2
                self._ask(texts[:half])
                return self._ask(texts[half:])
            log.warning("%s doesn't read %d tokens at once. Such texts are divided from now on. Lower embeddings.piece_tokens and "
                        "relate.similar_piece_tokens to avoid the requests that fail", self._cfg.model_name, longest)  # fmt: skip
            self._model = replace(self._model, limit=longest // 2)
            return self._ask(texts)
        rows = iter(self._checked(answer, len(pieces)))
        self._cache.put({t: unit_rows(sum(tokens * next(rows) for _, tokens in found)) for t, found in zip(texts, divided)})

    def _readable(self, text: str) -> list[tuple[str, int]]:
        """The text in pieces that the model reads as a whole, with their sizes. Mostly that is just one."""
        size, limit = self._model.count(text), self._model.limit
        if limit is None or size <= limit:
            return [(text, max(size, 1))]
        return [(text[a:b], self._model.count(text[a:b])) for a, b in cut(text, limit, self._model.count)]

    def _checked(self, answer: list[list[float]], expected: int) -> np.ndarray:
        lengths = {len(row) for row in answer}
        problem = ""
        if len(answer) != expected:
            problem = f"{len(answer)} vectors for {expected} texts"
        elif len(lengths) != 1 or 0 in lengths:
            problem = "vectors of different lengths"
        elif not np.isfinite(rows := np.asarray(answer, dtype=np.float32)).all():
            problem = "a vector with something in it that is no number"
        elif self._cache.dimension not in (None, *lengths):
            problem = f"vectors of {lengths.pop()} numbers, but the stored ones have {self._cache.dimension}"
        if problem:
            raise EmbeddingError(f"{self._cfg.provider} ({self._cfg.model_name}) returned {problem}. This answer was not used")
        return unit_rows(rows)


def _batches(texts: list[str], sizes: list[int]) -> Iterator[list[str]]:
    batch, total = [], 0
    for text, size in zip(texts, sizes):
        if batch and (len(batch) == MAX_TEXTS or total + size > MAX_TOKENS):
            yield batch
            batch, total = [], 0
        batch.append(text)
        total += size
    if batch:
        yield batch


def _says_too_long(e: Exception) -> bool:
    status = getattr(e, "status_code", None) or getattr(e, "http_status", None)
    return status in (None, 400, 413, 422) and bool(_TOO_LONG.search(str(e))) and not re.search(r"per (min|day)|quota", str(e), re.I)


def lazy_embeddings(cfg: EmbeddingsConfig, cache: Path | None = None) -> LazyEmbeddings | None:
    """``cache``: the folder in which the vectors of a document are stored."""
    if cfg.provider == "none":
        return None
    name = slugify(f"{cfg.provider}-{cfg.model_name}".replace("/", "-"), max_len=100)
    return LazyEmbeddings(cfg, VectorCache(cache / f"vectors-{name}.sqlite" if cache else None, cfg.provider, cfg.model_name))
