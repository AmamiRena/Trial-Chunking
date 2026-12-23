"""What embeddings add, and cost: the handbook of tests/fixtures/acceptance without a model, with a made-up one and a local one.

    .venv/bin/python benchmarks/acceptance.py

Each run is a process of its own. The first ones begin with an empty output folder, the second ones find its results; five of
each, so that the median and the range can be given. The local model has to be on the computer already.

- seconds: from the start of the program to its end; MB: the most memory it had
- asked: requests to the embedding model, and texts in them
- defined: definitions that were found, of all in the answer sheet
- exception: the place of the last sentence of the long paragraph among all texts of the document, for a question about it

How well a model finds changes of the subject is measured in segmentation.py.

Results of 23 December 2026 on an Intel Mac (i5-7360U, Python 3.12.3, torch 2.2.2, bge-small-en-v1.5), median and range:

                     first run                          second run                 defined   exception
    no model         1.4 s (1.4-1.5), 101 MB            1.4 s (1.4-1.5), 101 MB   1 of 2    -
    made-up model    1.4 s (1.4-1.5), 102 MB, 8 texts   1.4 s (1.4-1.5), 101 MB   1 of 2    1st of 6
    local model      12.7 s (12.5-13.6), 618 MB, 7      1.4 s (1.4-1.5), 101 MB   1 of 2    1st of 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import yaml

FOLDER = Path(__file__).parents[1] / "tests/fixtures/acceptance"
QUESTION = "Which loans does the insurance not pay for at all?"
WAYS = {"no model": "none", "made-up model": "openai", "local model": "local"}  # and the provider that is set
SIZES = {"split_level": "auto", "max_tokens": 250, "min_tokens": 60}


def made_up(cfg):
    """Texts with the same words are similar. In the place of a real provider, so nothing is sent anywhere."""
    import numpy as np
    from langchain_core.embeddings import Embeddings

    class Words(Embeddings):
        def embed_documents(self, texts):
            out = np.zeros((len(texts), 512))
            for row, text in zip(out, texts):
                for word in text.lower().replace(".", " ").replace("?", " ").split():
                    row[int(hashlib.md5(word.encode()).hexdigest()[:8], 16) % 512] += 1
            return out.tolist()

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    return Words()


def one_run(way: str, out: Path) -> dict:
    from doc2topics import Config, convert
    from doc2topics.segment import embeddings

    asked, make = [], embeddings.make_embeddings if way == "local model" else made_up

    def counting(cfg):
        model = make(cfg)
        ask = model.embed_documents

        def embed_documents(texts):
            asked.append([*texts])
            return ask(texts)

        object.__setattr__(model, "embed_documents", embed_documents)
        return model

    embeddings.make_embeddings = counting
    if way == "made-up model":
        from doc2topics import requirements_check

        requirements_check.installed = requirements_check.has_key = lambda name: True
    cfg = Config.load(None, chunking=SIZES, embeddings={"provider": WAYS[way]}, relate={"similar_min_topics": 3})
    convert(FOLDER / "handbook.md", out, cfg)
    return {"requests": len(asked), "texts": sum(map(len, asked)), "memory": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)}


def what_came_of_it(way: str, out: Path) -> dict:
    """Compared with the answer sheet. In a process of its own, too: the model would count as memory of this one."""
    import numpy as np

    from doc2topics import Config
    from doc2topics.publish import resolve_export
    from doc2topics.relate.similar import pieces
    from doc2topics.render.blocks import read_topics
    from doc2topics.segment import embeddings

    answers = yaml.safe_load((FOLDER / "answers.yaml").read_text(encoding="utf-8"))
    export = resolve_export(out)
    records = export.blocks()
    expected = [*answers["definitions"].values(), *answers["not_found"].values()]
    defined = [records[o["block_id"]]["locations"][0]["lines"] for c in export.concepts().values() for o in c["occurrences"] if o["role"] == "definition"]
    place = None
    if way != "no model":
        model = made_up(None) if way == "made-up model" else embeddings.make_embeddings(Config.load(None, embeddings={"provider": "local"}).embeddings)
        texts = [w.text for topic, _ in read_topics(export.root, export.manifest) for w in pieces(topic, 300)]
        vectors, question = np.array(model.embed_documents(texts)), np.array(model.embed_query(QUESTION))
        order = np.argsort(-(vectors @ question) / np.linalg.norm(vectors, axis=1), kind="stable")
        place = [1 + next(n for n, i in enumerate(order) if answers["exception"] in texts[i]), len(texts)]
    return {"defined": [sum(d in defined for d in expected), len(expected)], "place": place}


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options.add_argument("--runs", type=int, default=5)
    options.add_argument("--one", nargs=3, help=argparse.SUPPRESS)  # what the processes are started with
    args = options.parse_args()
    if args.one:
        what, way, out = args.one
        print(json.dumps((one_run if what == "run" else what_came_of_it)(way, Path(out))))
        return

    def start(what: str, way: str, out: str) -> dict:
        begin = time.perf_counter()
        done = subprocess.run([sys.executable, "-W", "ignore", __file__, "--one", what, way, out], capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        if done.returncode:
            raise SystemExit(done.stderr)
        return json.loads(done.stdout.splitlines()[-1]) | {"seconds": time.perf_counter() - begin}

    def summary(runs: list[dict]) -> str:
        seconds = [r["seconds"] for r in runs]
        asked = {(r["requests"], r["texts"]) for r in runs}
        assert len(asked) == 1, "the runs didn't ask for the same"
        return f"{statistics.median(seconds):>6.1f} ({min(seconds):.1f}–{max(seconds):.1f}){max(r['memory'] for r in runs):>7.0f}{'{}, {}'.format(*asked.pop()):>8}"

    source = hashlib.sha256((FOLDER / "handbook.md").read_bytes()).hexdigest()[:12]
    print(f"Python {platform.python_version()}, {platform.system()} {platform.release()} {platform.machine()}, doc2topics {version('doc2topics')}, handbook.md {source}")
    head = f"{'seconds':>16}{'MB':>9}{'asked':>8}"
    print(f"{'':15}{'first' + head[5:]:<34}{'again' + head[5:]:<34}{'defined':>9}{'exception':>11}")
    for way in WAYS:
        first, again = [], []
        for _ in range(args.runs):
            with tempfile.TemporaryDirectory() as out:
                first.append(start("run", way, out))
                again.append(start("run", way, out))
                if len(first) == args.runs:
                    found = start("compare", way, out)
        place = "{}. of {}".format(*found["place"]) if found["place"] else "–"
        print(f"{way:15}{summary(first):<34}{summary(again):<34}{'{}/{}'.format(*found['defined']):>9}{place:>11}", flush=True)


if __name__ == "__main__":
    main()
