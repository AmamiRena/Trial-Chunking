import json

from doc2topics.config import Config
from doc2topics.ir import Block, Topic
from doc2topics.render.index import write_output
from doc2topics.render.markdown import render_topic, slugify


def test_render_topic_front_matter_and_relative_headings():
    topic = Topic(
        title="3.2 Prepayment",
        path=["Chapter 3"],
        blocks=[
            Block(kind="heading", md="3.2 Prepayment", level=2, page=12),
            Block(kind="text", md="Refinancing drives prepayments.", page=12),
            Block(kind="heading", md="Burnout", level=3, page=13),
            Block(kind="picture", md="", caption="CPR vs rates", asset="assets/fig-0001.png", description="Line chart.", page=13),
        ],
    )
    data, spans = render_topic(topic, "07")
    md = data.decode()
    assert md.startswith('---\nid: 07\ntitle: "3.2 Prepayment"\npath: "Chapter 3"\npages: 12-13\ntokens: ')
    assert "\n# 3.2 Prepayment\n" in md and "\n## Burnout\n" in md
    assert "![CPR vs rates](assets/fig-0001.png)\n> Line chart." in md
    shown = [(s.part, data[s.start : s.end].decode()) for s in spans]
    assert shown == [("text", "3.2 Prepayment"), ("text", "Refinancing drives prepayments."), ("text", "Burnout"), ("text", "![CPR vs rates](assets/fig-0001.png)"), ("description", "Line chart.")]


def test_write_output_index_and_manifest(tmp_path):
    topics = [Topic(title=f"Topic {i}", path=[], blocks=[Block(kind="text", md=f"body {i}")]) for i in range(3)]
    manifest = write_output(topics, tmp_path, {"title": "Book"})
    assert [e["file"] for e in manifest["topics"]] == ["01-topic-0.md", "02-topic-1.md", "03-topic-2.md"]
    assert json.loads((tmp_path / "manifest.json").read_text())["total_tokens"] == manifest["total_tokens"]
    assert "[Topic 1](02-topic-1.md)" in (tmp_path / "00_index.md").read_text()


def test_slugify():
    assert slugify("3.2 Prépayment: CPR & SMM!") == "32-prepayment-cpr-smm"


def test_config_provider_switch_drops_foreign_model(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("embeddings: {provider: local, model: BAAI/bge-base-en-v1.5}\n")
    assert Config.load(f).embeddings.model_name == "BAAI/bge-base-en-v1.5"
    assert Config.load(f, embeddings={"provider": "openai"}).embeddings.model_name == "text-embedding-3-small"


def test_pipe_tables_are_compacted():
    from doc2topics.ir import Block

    b = Block(kind="table", md="| Measure     | Value |\n|:------------|------:|\n| a \\| b      | 1     |")
    assert b.md == "| Measure | Value |\n| :--- | ---: |\n| a \\| b | 1 |"
