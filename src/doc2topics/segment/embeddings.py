"""Embeddings factory. Every provider is returned as a LangChain ``Embeddings``."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from ..config import EmbeddingsConfig


def make_embeddings(cfg: EmbeddingsConfig) -> Embeddings | None:
    """Build the configured embedder; ``None`` means headings-only (no semantic refinement)."""
    if cfg.provider == "none":
        return None
    try:
        if cfg.provider == "local":
            from langchain_huggingface import HuggingFaceEmbeddings

            return HuggingFaceEmbeddings(
                model_name=cfg.model_name, encode_kwargs={"normalize_embeddings": True}
            )
        if cfg.provider == "openai":
            from langchain_openai import OpenAIEmbeddings  # reads OPENAI_API_KEY

            return OpenAIEmbeddings(model=cfg.model_name)
        if cfg.provider == "openrouter":
            from langchain_openai import OpenAIEmbeddings

            from ..config import openrouter_client_kwargs

            # check_embedding_ctx_length=False sends raw strings; the default sends tiktoken ids,
            # which only OpenAI's own endpoint accepts
            return OpenAIEmbeddings(
                model=cfg.model_name, check_embedding_ctx_length=False, **openrouter_client_kwargs()
            )
        if cfg.provider == "voyage":
            from langchain_voyageai import VoyageAIEmbeddings  # reads VOYAGE_API_KEY

            return VoyageAIEmbeddings(model=cfg.model_name)
    except ImportError as e:
        raise ImportError(
            f"Embeddings provider '{cfg.provider}' needs an extra: pip install 'doc2topics[{cfg.provider}]'"
        ) from e
    raise ValueError(f"Unknown embeddings provider: {cfg.provider}")
