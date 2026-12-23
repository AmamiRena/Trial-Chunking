"""What is said about an export, and what a stored answer of a model may be used for."""

import hashlib
import json
import logging
from pathlib import Path

import pytest
from PIL import Image

from doc2topics.config import Config
from doc2topics.enrich import captions, formulas
from doc2topics.enrich.captions import caption_pictures
from doc2topics.enrich.formulas import repair_formulas
from doc2topics.ir import Answer, Block
from doc2topics.quality import page_list, review, summary


class Model:
    """Describes every picture as "Answer 1", "Answer 2" …; `asked` counts them."""

    def __init__(self, monkeypatch):
        self.asked = 0
        monkeypatch.setattr(captions, "make_captioner", lambda cfg: self)
        monkeypatch.setattr(formulas, "make_transcriber", lambda provider, model: self)

    def describe(self, image):
        self.asked += 1
        return f"Answer {self.asked}"


@pytest.fixture
def model(monkeypatch):
    return Model(monkeypatch)


def picture(mode="L", size=(40, 10), color=7):
    return Block(kind="picture", md="", asset="assets/a.png", image=Image.new(mode, size, color))


def describe(blocks, cache, **vlm):
    cfg = Config.load(None, vlm={"provider": "openai", "model": "m", **vlm}).vlm
    caption_pictures(blocks, cfg, cache)
    return [b.description for b in blocks]


def old_key(b, model="m", length=""):
    """The name under which earlier versions stored a description."""
    return hashlib.sha1(b.image.tobytes() + f"{model}{length}".encode()).hexdigest()


# -- stored answers


def test_an_answer_only_counts_for_the_same_question(tmp_path, model, monkeypatch):
    cache = tmp_path / "captions.json"
    shapes = [picture(), picture(size=(10, 40)), picture(mode="P")]
    assert len({b.image.tobytes() for b in shapes}) == 1  # the same bytes, but not the same picture
    first = describe(shapes, cache)
    assert first == ["Answer 1", "Answer 2", "Answer 3"] == describe(shapes, cache)

    others = [{"provider": "anthropic"}, {"model": "n"}, {"max_words": 30}]
    assert [describe([picture()], cache, **other) for other in others] == [["Answer 4"], ["Answer 5"], ["Answer 6"]]
    with monkeypatch.context() as m:
        m.setattr(captions, "PROMPT_VERSION", "2")
        assert describe([picture()], cache) == ["Answer 7"]
    crop = Block("text", "x", suspect=True, image=picture().image)
    repair_formulas([crop], "openai", "m", cache)  # even in the same file
    assert crop.answer.text == "Answer 8" and model.asked == 8

    assert describe(shapes, cache) == first and model.asked == 8
    stored = json.loads(cache.read_text())
    assert len(stored) == 8 and all({"question", "provider", "model", "image_sha256", "settings", "text"} <= a.keys() for a in stored.values())


def test_answers_of_earlier_versions_are_used_if_it_is_clear_what_they_belong_to(tmp_path, model, caplog):
    cache, mine, twin = tmp_path / "captions.json", picture(), picture(size=(10, 40))
    crop = Block("text", "x", suspect=True, image=picture().image)
    formula = hashlib.sha1(crop.image.tobytes() + repr(crop.image.size).encode() + b"m/1").hexdigest()
    before = json.dumps({old_key(mine): "Paid for.", old_key(picture(color=9)): " ", formula: "x = 1"})
    cache.write_text(before)

    assert describe([mine, picture(), picture(color=9)], cache) == ["Paid for.", "Paid for.", ""]
    assert repair_formulas([crop], "openai", "m", cache) == 1 and crop.answer.text == "x = 1"
    assert model.asked == 0 and cache.read_text() == before and not caplog.records

    assert describe([mine], cache, max_words=30) == ["Answer 1"]  # they had another length
    caplog.clear()
    assert describe([mine, twin], cache) == ["Answer 2", "Answer 3"]  # it could be the one of either
    assert "2 stored answers" in caplog.text and "asked for again" in caplog.text


def test_an_answer_of_another_provider_is_not_passed_off_as_this_one(tmp_path, model, caplog):
    """Before, the model was the only thing that was noted, and an open one is offered by several."""
    caplog.set_level(logging.WARNING)
    cache = tmp_path / ".cache/captions.json"
    record = tmp_path / ".cache/stages/captions/0123456789ab/record.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"settings": {"provider": "local", "model": "m"}}))
    cache.write_text(json.dumps({old_key(picture()): "From this computer."}))
    assert describe([picture()], cache, provider="openrouter") == ["Answer 1"] and "1 stored answers" in caplog.text
    record.write_text(json.dumps({"settings": {"provider": "openrouter", "model": "m"}}))
    cache.write_text(json.dumps({old_key(picture()): "From OpenRouter."}))
    assert describe([picture()], cache, provider="openrouter") == ["From OpenRouter."]


def test_an_interrupted_write_costs_no_earlier_answer(tmp_path, model, monkeypatch):
    cache, replace = tmp_path / "captions.json", Path.replace
    blocks = [picture(color=c) for c in range(4)]

    def interrupted(self, target):
        if model.asked == 3:
            raise KeyboardInterrupt
        return replace(self, target)

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(Path, "replace", interrupted)
        describe(blocks, cache)
    assert [a["text"] for a in json.loads(cache.read_text()).values()] == ["Answer 1", "Answer 2"]
    assert describe(blocks, cache) == ["Answer 1", "Answer 2", "Answer 4", "Answer 5"]


def test_a_damaged_file_of_answers_is_kept(tmp_path, model, caplog):
    cache = tmp_path / "captions.json"
    cache.write_text('{"abc": "Paid f')
    assert describe([picture()], cache) == ["Answer 1"]
    assert (tmp_path / "captions.json.damaged").read_text() == '{"abc": "Paid f' and "asked for again" in caplog.text
    assert [a["text"] for a in json.loads(cache.read_text()).values()] == ["Answer 1"]


# -- what is said about blocks and exports


def block(id, **values):
    b = Block(**{"kind": "text", "md": "x"} | values)
    object.__setattr__(b.source, "id", id)
    return b


def answer(text, problem=""):
    return Answer("formula/1", "openai", "m", "0" * 64, text, problem)


PAGES = {"requested": [[1, 40]], "unread": []}


def test_every_status_is_listed_with_its_reasons():
    blocks = [
        block("a"),
        block("b", suspect=True),
        block("c", warning="unclosed_code"),
        block("d", suspect=True, answer=answer(None)),
        block("e", suspect=True, answer=answer("NONE", "no_formula")),
        block("f", suspect=True, answer=answer("x = 1")),
        block("g", kind="picture", answer=answer("A chart.")),
        block("h", kind="picture", answer=answer(None)),
    ]
    assert [review(b)[0] for b in blocks] == ["unflagged", "needs_review", "needs_review", "pending", "rejected", "model_repaired", "unflagged", "pending"]
    found = summary(blocks, {"pages": PAGES, "warnings": [{"code": "no_pandoc", "message": "Install pandoc."}]})
    assert (found["needs_review"], found["pending"], found["rejected"], found["model_repaired"]) == (["b", "c"], ["d", "h"], ["e"], ["f"])
    assert found["reasons"] == {"garbled_formula": 1, "no_answer": 2, "no_formula": 1, "unclosed_code": 1}
    assert found["status"] == "warnings" and found["blocks"] == 8
    assert [m.split(".")[0] for m in found["messages"]] == [
        "Install pandoc",
        "2 passages should be checked: a formula may be garbled (1x); a code block isn't closed, so everything after it was taken for code (1x)",
        "2 questions to a model got no answer",
        "A model's answer could not be used, so that passage is shown as it was found",
        "A formula was transcribed by a model",
    ]


def test_unread_pages_make_a_preview():
    ok = [block("a")]
    assert summary(ok, {"pages": PAGES, "warnings": []}) | {"origins": {}} == {
        "status": "complete", "messages": [], "blocks": 1, "origins": {}, "without_location": 1, "pages": PAGES,
        "needs_review": [], "pending": [], "rejected": [], "model_repaired": [], "reasons": {}, "warnings": [],
    }  # fmt: skip
    found = summary(ok, {"pages": PAGES | {"unread": [[3, 3], [17, 32]]}, "warnings": []})
    assert found["status"] == "preview" and found["messages"][0].startswith("This is a preview: pages 3, 17-32 could not be read")
    assert summary(ok, found) == found  # linking the topics again doesn't lose it
    assert [page_list(r) for r in ([[4, 4]], [[4, 5]], [[4, 4], [6, 6]])] == ["page 4", "pages 4-5", "pages 4, 6"]
