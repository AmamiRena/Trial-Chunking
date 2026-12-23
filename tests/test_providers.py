"""OpenRouter provider wiring: config defaults and client construction (no network calls)."""

import pytest

from doc2topics.config import OPENROUTER_BASE_URL, Config
from doc2topics.enrich.captions import make_captioner
from doc2topics.enrich.formulas import make_transcriber
from doc2topics.segment.embeddings import make_embeddings

pytest.importorskip("langchain_openai")


@pytest.fixture
def openrouter_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)


def test_openrouter_defaults():
    cfg = Config.load(None, embeddings={"provider": "openrouter"}, vlm={"provider": "openrouter"},
                      pdf={"formula_repair": "openrouter"})
    assert cfg.embeddings.model_name == "openai/text-embedding-3-small"
    assert cfg.vlm.model_name == "anthropic/claude-haiku-5.5"
    assert cfg.pdf.formula_repair_model_name == "anthropic/claude-haiku-5.5"


def test_switch_to_openrouter_drops_foreign_model(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("vlm: {provider: openai, model: gpt-4o}\n")
    assert Config.load(f, vlm={"provider": "openrouter"}).vlm.model_name == "anthropic/claude-haiku-5.5"


def test_openrouter_embeddings_point_at_openrouter(openrouter_key):
    emb = make_embeddings(Config.load(None, embeddings={"provider": "openrouter"}).embeddings)
    assert emb.openai_api_base == OPENROUTER_BASE_URL
    assert emb.model == "openai/text-embedding-3-small"
    assert emb.check_embedding_ctx_length is False  # send strings, not tiktoken ids


def test_openrouter_captioner_and_transcriber(openrouter_key, monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://gateway.example/v1")
    cap = make_captioner(Config.load(None, vlm={"provider": "openrouter", "model": "openai/gpt-4o-mini"}).vlm)
    assert cap.llm.openai_api_base == "https://gateway.example/v1"
    assert cap.llm.model_name == "openai/gpt-4o-mini"
    tr = make_transcriber("openrouter", "anthropic/claude-haiku-5.5")
    assert tr.llm.max_tokens == 800 and "LaTeX" in tr.prompt


def test_openrouter_without_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        make_embeddings(Config.load(None, embeddings={"provider": "openrouter"}).embeddings)
