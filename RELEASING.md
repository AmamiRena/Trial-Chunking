# Releasing

## What to check

Use a new environment for each row of the table below, and a copy of the project without `out/`, `config.yaml` and `.env`:
nothing there may depend on, or change, what is yours. The tests need no key and no network; the web app and the OCR
stand-in only listen on this computer. Without pandoc the EPUB tests are skipped, without `langchain-openai` those for
OpenRouter. The first run in a new environment takes several minutes longer, as macOS checks every new library once.

```bash
python3.12 -m venv .venv-check
```

```bash
.venv-check/bin/pip install -e ".[api,dev]" build
```

```bash
.venv-check/bin/pip check
```

```bash
.venv-check/bin/pytest -q -rs -m "not slow"
```

```bash
.venv-check/bin/python -m build
```

On an Intel Mac add `-c constraints-macos-intel.txt --only-binary=docling-parse,torch,torchvision,opencv-python-headless`
to the installation. Then:

1. **With local models** (`.[local,api,dev]`): also `pytest -m slow`, and convert a real book with `config.local.example.yaml`
   twice. The second time must load no model.
2. **The package itself**: install `dist/*.whl` alone in one more environment, and use `convert`, `relate` and `stages` in an
   empty folder. `tests/test_distribution.py` does nearly the same.
3. **Folders of earlier releases**, on copies: convert into them, and look at what `doc2topics restore` lists. Notes and
   edits have to survive, and what was there before has to be among the versions.
4. **Measurements**: run those in `benchmarks/` whose code was touched, and write the new results beside the old ones.
5. **The version**: its number is in `pyproject.toml` and in `src/doc2topics/api.py`.
6. **Stored stages**: if a stage gives another result for the same input, raise its number in `stages.VERSIONS`. If the
   meaning of a published field changes, raise `SCHEMA_VERSION` in `publish.py`.

## Results of 23 December 2026

Version 0.2.0, tested just before its number was raised, on macOS 13.7 (Intel i5-7360U, 16 GB). The fast tests ran in a
sandbox that only reaches this computer. No provider was asked for anything: requests were simulated.

| Python | Installed | Fast tests | Besides |
|---|---|---|---|
| 3.12.3 | the wheel alone | – | `convert`, `relate` and `stages` work, and load no model library |
| 3.12.3 | `[api,dev]` | 911 passed, 1 skipped | `python -m build`; the web app from the unpacked wheel, in a browser |
| 3.12.3 | `[local,api,dev]` | 911 passed, 1 skipped | slow tests: 2 passed; both samples with `config.local.example.yaml`: one to three minutes each, the second time a few seconds, without a model |
| 3.12.3 | `[api,dev,openrouter,gliner2]` | 916 passed | |
| 3.10.22 | `[local,api,dev]` | 911 passed, 1 skipped | slow tests: 2 passed; both samples give the same files as with 3.12 |

`pip check` found nothing in any of them. The skipped file has the tests for OpenRouter, which need `langchain-openai`.
**Not tried**: Python 3.11 and 3.13, Linux, Windows and Macs with Apple silicon. Python 3.13 can't work on an Intel Mac, as
there is no torch for it. pip refuses the package on Python 3.9 and 3.14.

Used with it: docling 2.73.1, torch 2.2.2, transformers 4.57.6 and the others in `constraints-macos-intel.txt`;
`BAAI/bge-small-en-v1.5` for embeddings, `HuggingFaceTB/SmolVLM-256M-Instruct` for pictures, `fastino/gliner2.5-base-v1` for
terms. Copies of five folders from before there were versions were upgraded: no topic changed, notes stayed, and the old
state can be restored. The measurements are in the files in `benchmarks/`.

## If a release turns out bad

1. `doc2topics restore <folder>` lists the versions of a converted document, and with the name of one it becomes the
   current version again. Don't change `current.json` by hand: the plain files would belong to another version.
2. If it says that files were changed, somebody edited topics. `doc2topics relate <folder>` keeps those edits as a version
   first.
3. Install the release before. It reads the restored folder if that was made by it. Stored stages needn't be deleted:
   each release only uses those with its own numbers.
4. A stage that gave wrong results gets a new number in `stages.VERSIONS`, so that it is done again. Nothing else has to be.

## What is known to be missing

- **Reading**: whether a formula or a scanned page was read correctly can't be told from the result. What looks wrong is
  marked, the rest is `unflagged`, which doesn't mean checked.
- **Links through terms are conclusions**: about one in four is wrong. `confidence` ranks them and is no probability.
- **Citations after an update** are only carried over where a passage is unchanged and in the corresponding place. The
  others are listed for a person to decide.
- **Every version is kept complete** in `.revisions/`, so folders grow with each conversion that changes something, until
  somebody deletes old ones.
- **The plain files are a copy** and are replaced one after the other. Programs should read the version named in
  `current.json`.
- **Splitting** of long sections follows the subject only as far as the embedding model sees it: about half of the cuts in
  the measured documents were at a change of subject. A list, table or formula longer than `max_tokens` stays whole.
