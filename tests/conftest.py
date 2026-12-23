import json
import shutil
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


OLD_KEYS = ("title", "source", "source_sha256", "config", "created", "total_tokens")
OLD_TOPIC_KEYS = ("id", "title", "path", "pages", "tokens", "file", "assets", "sha1")


@pytest.fixture
def make_legacy():
    """Turns an output folder into one as doc2topics wrote it before there were revisions and block records."""

    def change(out):
        shutil.rmtree(out / ".revisions", ignore_errors=True)
        for new in ("current.json", "blocks.jsonl", "concepts.jsonl"):
            (out / new).unlink(missing_ok=True)
        m = json.loads((out / "manifest.json").read_text())
        old = {k: m[k] for k in OLD_KEYS} | {"topics": [{k: t[k] for k in OLD_TOPIC_KEYS} for t in m["topics"]]}
        (out / "manifest.json").write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")

    return change
