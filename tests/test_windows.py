"""What embedding models get: all of the text, in pieces they can read, and nothing twice."""

import hashlib
import random
import sys
import unicodedata
from types import SimpleNamespace

import numpy as np
import pytest

from doc2topics.config import ChunkingConfig, Config, RelateConfig
from doc2topics.evidence import identify
from doc2topics.ir import Block, Topic, count_tokens
from doc2topics.relate.similar import pieces, similar_edges, topic_vectors
from doc2topics.segment import embeddings
from doc2topics.segment.embeddings import EmbeddingError, lazy_embeddings
from doc2topics.segment.semantic import boundary_distances, merge_undersized, split_oversized
from doc2topics.segment.windows import SIMILAR, SPLIT, Window, cut, said, unit_rows, weighted_sums, windows

MARKER = "EXCEPTION_ONLY_AT_END"
PROSE = " ".join(f"Rule {i} says that the price of a bond falls when its yield rises." for i in range(60)) + " " + MARKER
ROWS = "\n".join(f"| {i} | the value in row {i} |" for i in range(120)) + "\n| 120 | UNIQUE_FINAL_ROW |"
HTML_ROWS = "\n".join(f"<tr><td>{i}</td>\n<td>the value in row {i}</td></tr>" for i in range(120))
FAMILY = "\U0001f469\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466"


def T(text):
    return Block("text", text)


def H(text):
    return Block("heading", text, level=1)


def check(found: list[Window], blocks: list[Block], budget: int, purpose: str = SIMILAR) -> None:
    """Whatever isn't white space is in exactly one window, in order; and every window fits."""
    texts = {b.source.id: said(b, purpose) for b in blocks}
    assert len(texts) == len(blocks)
    done = dict.fromkeys(texts, 0)
    for w in found:
        assert w.tokens == count_tokens(w.text) <= budget and w.purpose == purpose
        assert w.weight == sum(count_tokens(texts[b][start:end]) for b, start, end in w.parts)
        for b, start, end in w.parts:
            assert not texts[b][done[b] : start].strip() and texts[b][start:end] in w.text
            done[b] = end
    assert not any(texts[b][end:].strip() for b, end in done.items())


# -- nothing is left out, and everything fits


@pytest.mark.parametrize("budget", [50, 300])
@pytest.mark.parametrize(
    "block",
    [
        T(PROSE),
        T(PROSE.replace(". ", ".\n")),
        T("word " * 1500),
        T("x" * 6000),
        T("债券的久期衡量价格对利率的敏感度。" * 60),
        T("e\u0301" * 1500),
        T(FAMILY * 200),
        Block("table", "| No | Meaning |\n|---|---|\n" + ROWS, caption="Table 1: Values"),
        Block("table", "| No | Meaning |\n|---|---|\n| 1 | " + "one huge cell " * 400 + "|\n| 2 | b |"),
        Block("table", "| " + "a very long header " * 100 + " |\n|---|\n| 1 |\n| 2 |"),
        Block("table", f"<table>\n<tr><th>No</th><th>Meaning</th></tr>\n{HTML_ROWS}\n</table>"),
        Block("formula", "$$\n" + "\\frac{a_i}{b_i} + " * 300 + "c\n$$"),
        Block("code", "```\n" + "\n".join(f"x{i} = {i}" for i in range(400)) + "\n```"),
        Block("picture", "", caption="Figure 1: " + "a long caption " * 200, asset="a.png"),
    ],
    ids="prose lines no_sentences no_spaces chinese accents emoji table huge_cell long_header html_table formula code caption".split(),
)
def test_every_part_of_a_long_block_is_read(block, budget):
    blocks = [H("Bonds"), T("A short text before it."), block, T("And one after it.")]
    identify(blocks, "sha")
    found = windows([blocks[:1], blocks[1:3], blocks[3:]], budget, SIMILAR)
    check(found, blocks, budget)
    assert len(found) > 1 and not any(w.text != w.text.strip() for w in found)


def test_any_text_can_be_cut():
    pick = random.Random(7)
    signs = ["a", "bond", "e\u0301", "é", FAMILY, "\U0001f44d\U0001f3fd", "债", "。", ". ", " ", "\n", "\n\n", "-" * 30, "|", "\\frac{1}{2}", "\u0915\u093f", "\u200d", "\u0301", "0.5%"]
    for budget in (5, 20, 80):
        for _ in range(150):
            text = "".join(pick.choices(signs, weights=[pick.random() ** 3 for _ in signs], k=pick.randrange(200)))
            at = 0
            for start, end in cut(text, budget):
                assert at <= start < end and not text[at:start].strip() and count_tokens(text[start:end]) <= budget
                at = end
            assert not text[at:].strip()


def test_letters_stay_whole():
    for text in ("e\u0301" * 800, FAMILY * 90, "\U0001f44d\U0001f3fd" * 300, "\u0915\u093f" * 500):
        found = [text[a:b] for a, b in cut(text, 50)]
        assert "".join(found) == text and len(found) > 3
        assert not any(unicodedata.category(t[0])[0] == "M" or t[0] in "\u200d\U0001f3fd" or t[-1] == "\u200d" for t in found)


# -- where a text is divided


def test_whole_paragraphs_go_together_and_long_ones_end_with_a_sentence():
    short = [T(f"alpha{i} " * 25) for i in range(6)]
    identify(short, "sha")
    sizes = [len(w.parts) for w in windows([[b] for b in short], 200, SIMILAR)]
    assert sum(sizes) == 6 and max(sizes) > 1
    found = windows([[H("Rules"), T(PROSE)]], 300, SIMILAR)
    assert found[0].text.startswith("Rules\nRule 0 says") and found[0].tokens > 200  # a heading isn't sent alone
    assert all(w.text.endswith("rises.") for w in found[:-1]) and found[-1].text.endswith(MARKER)
    wrapped = T(PROSE.replace(" of ", " of\n").replace(" its ", " its\n"))  # lines of a source file end anywhere
    assert all(w.text.endswith("rises.") for w in windows([[wrapped]], 300, SIMILAR)[:-1])


@pytest.mark.parametrize(
    "block, header, last",
    [
        (Block("table", "| No | Meaning |\n|---|---|\n" + ROWS, caption="Table 1: Values"), "| No | Meaning |\n| --- | --- |\n", "| 120 | UNIQUE_FINAL_ROW |"),
        (Block("table", f"<table>\n<tr><th>No</th><th>Meaning</th></tr>\n{HTML_ROWS}\n</table>"), "<tr><th>No</th><th>Meaning</th></tr>", "</table>"),
        (Block("table", f"<table><thead>\n<tr><th>No</th></tr></thead>\n{HTML_ROWS}</table>"), "<thead>\n<tr><th>No</th></tr></thead>", "</tr></table>"),
    ],
    ids=["pipes", "html", "thead"],
)
def test_a_long_table_goes_on_with_its_header(block, header, last):
    found = windows([[block]], 300, SIMILAR)
    assert len(found) > 4 and found[0].text.count(header) == 1 and found[0].text.startswith(said(block, SIMILAR)[:30])
    for w in found[1:]:
        assert w.text.startswith(header) and w.text.count(header) == 1  # and it goes on with a whole row
        assert w.text.removeprefix(header).lstrip().startswith(("| ", "<tr>"))
        assert w.weight <= w.tokens - count_tokens(header) + 1  # what is there twice doesn't count twice
    assert found[-1].text.endswith(last)
    assert abs(sum(w.weight for w in found) - count_tokens(said(block, SIMILAR))) <= len(found)


def test_descriptions_help_to_split_and_never_link():
    picture = Block("picture", "", caption="Yield curve", description="A line that rises.", asset="a.png")
    table = Block("table", "| a |\n|---|\n| 1 |", caption="Table 1: Prices")
    for purpose, seen in ((SIMILAR, "Yield curve"), (SPLIT, "Yield curve\nPicture: A line that rises.")):
        (window,) = windows([[picture, table]], 300, purpose)
        assert window.text == f"{seen}\nTable 1: Prices\n| a |\n| --- |\n| 1 |"


def test_what_says_nothing_is_not_asked_about(fake_embedder):
    silent = Block("picture", "", asset="a.png")
    assert windows([[silent], [silent]], 300, SPLIT) == [] and windows([[silent]], 300, SIMILAR, title="Part 2") == []
    assert not weighted_sums(None, [[], []]).any()
    assert not topic_vectors([Topic("Part 2", [], [silent])] * 2, None, 300).any()


# -- vectors


def test_vectors_are_averaged_by_the_tokens_they_stand_for():
    class Two:
        def embed_documents(self, texts):
            return [{"a": [3.0, 4.0], "b": [0.0, 2.0]}[t] for t in texts]

    def window(text, weight):
        return Window(text, 99, weight, (("id", 0, 1),), SIMILAR)

    sums = weighted_sums(Two(), [[window("a", 10), window("b", 30)], [window("b", 5)], []])
    assert np.allclose(sums, [[6, 38], [0, 5], [0, 0]])  # 10 * (0.6, 0.8) + 30 * (0, 1)
    assert np.allclose(unit_rows(sums), [[6 / 1480**0.5, 38 / 1480**0.5], [0, 1], [0, 0]])


class Recording:
    def __init__(self, embedder):
        self.embedder, self.texts = embedder, []

    def embed_documents(self, texts):
        self.texts += texts
        return self.embedder.embed_documents(texts)


LONG = [H("Rules"), T(PROSE), Block("table", "| No | Meaning |\n|---|---|\n" + ROWS), T("alpha " * 50), T("beta " * 50)]


@pytest.mark.parametrize(
    "ask",
    [
        lambda e: split_oversized(Topic("Rules", [], LONG), e, ChunkingConfig(max_tokens=500, min_tokens=50)),
        lambda e: merge_undersized([Topic("A", ["a"], [T("beta")]), Topic("Rules", ["b"], LONG)], e, ChunkingConfig(max_tokens=9000)),
        lambda e: topic_vectors([Topic("Rules", [], LONG)], e, 300),
    ],
    ids=["split", "merge", "similar"],
)
def test_every_comparison_reads_to_the_end(ask, fake_embedder):
    asked = Recording(fake_embedder)
    ask(asked)
    for last in (MARKER, "UNIQUE_FINAL_ROW", "beta"):
        assert any(last in t for t in asked.texts)
    assert max(map(count_tokens, asked.texts)) <= 300 and len(asked.texts) == len(set(asked.texts))
    asked.texts.clear()
    asked.piece_tokens = 100
    ask(asked)
    assert ask.__code__.co_consts[-1] == 300 or max(map(count_tokens, asked.texts)) <= 100


def test_no_evidence_is_neither_for_nor_against_a_change(fake_embedder):
    silent = [Block("picture", "", asset="a.png")]
    units = [[T("alpha alpha")], [T("alpha beta")], silent, silent, silent, [T("beta")], [T("gamma")]]
    dists = boundary_distances(units, fake_embedder)
    known = [dists[0], dists[1], dists[4], dists[5]]
    assert dists[2] == dists[3] == np.median(known) and 0 < min(known) < max(known)
    assert not boundary_distances([silent] * 5, fake_embedder).any()


def test_topics_without_any_text_are_like_no_other():
    rows = unit_rows(np.random.default_rng(3).normal(size=(12, 8)))
    cfg = RelateConfig(similar_percentile=50, similar_min_topics=3)

    def links(vectors):
        return [(e.src, e.dst, e.score) for e in similar_edges(vectors, [], cfg)]

    assert links(rows) and links(np.vstack([rows, np.zeros((2, 8))])) == links(rows)
    assert links(np.zeros((12, 8))) == links(np.zeros((12, 1))) == []


# -- asking the provider


@pytest.fixture
def model(monkeypatch):
    """Stands in for every provider: one that answers with the numbers of some letters, and may have its limits."""

    class Model:
        requests: list[list[str]] = []
        reads = None  # longest text, in tokens
        answers = None  # this many requests, then it is gone

        def embed_documents(self, texts):
            if self.answers == len(self.requests):
                raise ConnectionError("no answer")
            if self.reads and (longest := max(map(count_tokens, texts))) > self.reads:
                raise ValueError(f"This model's maximum context length is {self.reads} tokens, but you sent {longest}")
            self.requests.append(list(texts))
            return [self.vector(t) for t in texts]

        def vector(self, text):
            return [float(text.count(c)) for c in "abcdefg"]

    found = Model()
    monkeypatch.setattr(embeddings, "make_embeddings", lambda cfg: found)
    return found


def embedder(tmp_path=None, provider="openai", name=None):
    return lazy_embeddings(Config.load(None, embeddings={"provider": provider, "model": name}).embeddings, tmp_path)


def test_nothing_is_asked_for_twice(model, tmp_path):
    texts = ["abc", "bad", "abc", "zzz"]
    first = embedder(tmp_path).embed_documents(texts)
    assert model.requests == [["abc", "bad", "zzz"]]
    assert np.allclose(np.linalg.norm(first, axis=1), [1, 1, 1, 0])  # zeros are an answer, too
    again = embedder(tmp_path)
    assert np.array_equal(again.embed_documents(texts), first) and np.array_equal(again.embed_query("bad"), first[1])
    assert len(model.requests) == 1
    for other in (embedder(tmp_path, name="another"), embedder(tmp_path, "voyage"), embedder(tmp_path, "openrouter", "text-embedding-3-small")):
        other.embed_documents(["abc"])
    assert model.requests[1:] == [["abc"]] * 3 and len(list(tmp_path.glob("vectors-*.sqlite"))) == 4


def test_requests_have_a_limited_size(model, monkeypatch):
    monkeypatch.setattr(embeddings, "MAX_TEXTS", 4)
    monkeypatch.setattr(embeddings, "MAX_TOKENS", 50)
    texts = [f"{i} short" for i in range(6)] + [f"{i} " + "word " * 30 for i in range(3)]
    embedder().embed_documents(texts)
    assert [len(r) for r in model.requests] == [4, 3, 1, 1] and [t for r in model.requests for t in r] == texts


def test_answers_are_kept_when_a_later_request_fails(model, monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "MAX_TEXTS", 2)
    texts = ["a", "ab", "abc", "abcd", "abcde"]
    model.answers = 1
    with pytest.raises(ConnectionError):
        embedder(tmp_path).embed_documents(texts)
    model.answers = None
    found = embedder(tmp_path).embed_documents(texts)
    assert model.requests == [["a", "ab"], ["abc", "abcd"], ["abcde"]]
    assert np.allclose(found, unit_rows(np.array([model.vector(t) for t in texts])))


def test_a_model_that_reads_less_than_expected(model, caplog, tmp_path):
    long = "a cab. " * 30 + "bead. " * 30
    model.reads = 40
    found = embedder(tmp_path).embed_documents(["bed", long, "egg"])
    sent = [t for r in model.requests for t in r]
    assert sent[0] == "bed" and sent[-1] == "egg" and " ".join(sent[1:-1]) == long.strip()  # all of it
    assert caplog.text.count("doesn't read") == 2  # half of it was still too long
    assert np.allclose(np.linalg.norm(found, axis=1), 1) and found[1][0] > found[0][0]
    model.requests.clear()
    assert np.array_equal(embedder(tmp_path).embed_documents([long])[0], found[1]) and not model.requests


def test_only_a_length_error_divides_a_request(model, tmp_path, caplog):
    class Refused(Exception):
        status_code = 429

    tried = []

    def refuse(texts, message="Rate limit reached: maximum tokens per min"):
        tried.append(len(texts))
        raise Refused(message)

    answer, model.embed_documents = model.embed_documents, refuse
    with pytest.raises(Refused):
        embedder(tmp_path).embed_documents(["one", "two", "three", "four"])
    assert tried == [4]

    def only_short(texts):  # and then it is gone; what it has answered by then is stored
        if len(texts) > 2:
            raise ValueError("Request too large: the input must have less than 9 tokens")
        if "four" in texts:
            raise ConnectionError("no answer")
        return answer(texts)

    model.embed_documents = only_short
    with pytest.raises(ConnectionError):
        embedder(tmp_path).embed_documents(["one", "two", "three", "four"])
    model.embed_documents = answer
    embedder(tmp_path).embed_documents(["one", "two", "three", "four"])
    assert model.requests == [["one", "two"], ["three", "four"]] and not caplog.records


def test_a_local_model_says_how_much_it_reads(model, caplog):
    class Tokenizer:
        def __call__(self, text, **_):
            return {"input_ids": [*text.replace(" ", "")]}  # every letter is a token

        def num_special_tokens_to_add(self):
            return 2

    class Client(list):
        tokenizer, max_seq_length, prompts, default_prompt_name = Tokenizer(), 32, {"document": "passage:"}, "document"

    config = type("Config", (), {"_commit_hash": "1"})
    model._client = Client([type("Network", (), {"auto_model": type("M", (), {"config": config})})])
    embedder(provider="local").embed_documents(["abcdefgh " * 6, "abc"])
    assert model.requests == [["abcdefgh abcdefgh", "abcdefgh abcdefgh", "abcdefgh abcdefgh", "abc"]]  # 32 - 2 - 8 = 22 letters
    assert not caplog.records
    for lacks in ({"tokenizer": object()}, {"max_seq_length": None}):  # some kinds of model have no such limit
        model._client = type("Other", (Client,), lacks)(model._client)
        embedder(provider="local").embed_documents(["abcdefgh " * 6])
        assert model.requests[-1] == ["abcdefgh " * 6]


def test_voyage_must_not_drop_the_end_of_a_text(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    monkeypatch.setattr("doc2topics.requirements_check.installed", lambda module: True)
    monkeypatch.setitem(sys.modules, "langchain_voyageai", SimpleNamespace(VoyageAIEmbeddings=dict))
    found = embeddings.make_embeddings(Config.load(None, embeddings={"provider": "voyage"}).embeddings)
    assert found == {"model": "voyage-3", "truncation": False}


@pytest.mark.parametrize(
    "answer, problem",
    [
        ([[1.0, 2.0]], "1 vectors for 2 texts"),
        ([[1.0, 2.0], [1.0]], "different lengths"),
        ([[], []], "different lengths"),
        ([[1.0, float("nan")], [1.0, 2.0]], "no number"),
        ([[1.0, float("inf")], [1.0, 2.0]], "no number"),
        ([[1.0, 2.0], [2.0, 1.0]], "vectors of 2 numbers, but the stored ones have 7"),
    ],
)
def test_an_answer_that_cannot_be_right_is_not_used(model, tmp_path, answer, problem):
    embedder(tmp_path).embed_documents(["stored"])
    good, model.embed_documents = model.embed_documents, lambda texts: answer
    with pytest.raises(EmbeddingError, match=problem):
        embedder(tmp_path).embed_documents(["one", "two"])
    model.embed_documents = good
    embedder(tmp_path).embed_documents(["stored", "one", "two"])
    assert model.requests == [["stored"], ["one", "two"]]


def test_vectors_of_earlier_versions_are_still_used(model, tmp_path, caplog):
    old = tmp_path / "vectors-openai-text-embedding-3-small.npz"

    def store(vectors):
        np.savez(old, keys=np.array([hashlib.sha1(t.encode()).hexdigest() for t in ("abc", "bad")]), vectors=vectors)

    store(np.eye(2, 7, dtype=np.float32) * 1.001)
    found = embedder(tmp_path).embed_documents(["bad", "new", "abc"])
    assert model.requests == [["new"]] and np.allclose(found[0], np.eye(7)[1]) and np.allclose(found[2], np.eye(7)[0])
    old.unlink()  # what was needed is in the new file
    assert np.array_equal(embedder(tmp_path).embed_documents(["bad", "abc"]), [found[0], found[2]]) and len(model.requests) == 1
    for broken in (lambda: old.write_bytes(b"broken"), lambda: store(np.eye(2, 3)), lambda: store(np.full((2, 7), np.nan))):
        broken()
        embedder(tmp_path).embed_documents(["bad"])
    assert "can't be read" not in caplog.text  # not even opened: the text is known
    embedder(tmp_path).embed_documents(["badge"])
    assert model.requests[1:] == [["badge"]]


def test_a_damaged_store_is_put_aside(model, tmp_path, caplog):
    embedder(tmp_path).embed_documents(["abc"])
    (store,) = tmp_path.iterdir()
    store.write_bytes(b"no database " * 200)
    embedder(tmp_path).embed_documents(["abc"])
    assert len(model.requests) == 2 and "embedded again" in caplog.text
    assert (tmp_path / f"{store.name}.damaged").read_bytes() == b"no database " * 200


def test_vectors_of_another_revision_are_not_compared(model, tmp_path, monkeypatch, caplog):
    revision = ["1"]
    monkeypatch.setattr(embeddings, "_load", lambda cfg: embeddings._Model(model, revision=revision[0]))
    embedder(tmp_path, "local").embed_documents(["a", "b"])
    embedder(tmp_path, "local").embed_documents(["b", "c"])
    assert model.requests == [["a", "b"], ["c"]]
    revision[0] = "2"
    embedder(tmp_path, "local").embed_documents(["a", "b", "c"])  # nothing is missing, so the model isn't even loaded
    embedder(tmp_path, "local").embed_documents(["a", "d"])
    assert model.requests[2:] == [["a", "d"]]
