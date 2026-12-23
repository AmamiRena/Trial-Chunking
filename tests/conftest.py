from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from doc2topics import requirements_check

FIXTURES = Path(__file__).parent / "fixtures"


class KeywordEmbeddings(Embeddings):
    """Deterministic fake: one dimension per keyword, so topic shifts are known in advance."""

    def __init__(self, keywords=("alpha", "beta", "gamma")):
        self.keywords = keywords

    def embed_documents(self, texts):
        return [[float(t.lower().count(k)) + 1e-3 for k in self.keywords] for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.fixture
def fake_embedder():
    return KeywordEmbeddings()


@pytest.fixture
def fixtures_dir():
    return FIXTURES


@pytest.fixture
def available(monkeypatch):
    """Every optional package and API key seems to be there, for tests that put a stand-in in their place."""
    monkeypatch.setattr(requirements_check, "installed", lambda module: True)
    monkeypatch.setattr(requirements_check, "has_key", lambda name: True)
