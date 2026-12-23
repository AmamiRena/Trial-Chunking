"""Embeddings factory. Every provider is returned as a LangChain ``Embeddings``."""

from __future__ import annotations

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import EmbeddingsConfig, openrouter_client_kwargs
from ..requirements_check import ensure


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

        return VoyageAIEmbeddings(model=cfg.model_name)
    raise ValueError(f"Unknown embeddings provider: {cfg.provider}")


class LazyEmbeddings(Embeddings):
    """The configured provider, built when a text has to be embedded that wasn't yet: many documents need none."""

    def __init__(self, cfg: EmbeddingsConfig):
        self._cfg = cfg
        self._provider: Embeddings | None = None
        self._known: dict[str, np.ndarray] = {}

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        if missing := [t for t in dict.fromkeys(texts) if t not in self._known]:
            self._provider = self._provider or make_embeddings(self._cfg)
            vectors = np.asarray(self._provider.embed_documents(missing), dtype=np.float32)
            self._known.update(zip(missing, vectors, strict=True))
        return [self._known[t] for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def lazy_embeddings(cfg: EmbeddingsConfig) -> LazyEmbeddings | None:
    return None if cfg.provider == "none" else LazyEmbeddings(cfg)
