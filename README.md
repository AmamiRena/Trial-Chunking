# doc2topics

Split a long PDF / EPUB (also DOCX, HTML, Markdown) into small, topic-sized Markdown files that an
LLM can read cheaply, keeping **formulas (LaTeX)**, **tables** and **pictures** intact.

```
out/fixed-income/
  00_index.md        # table of contents with token counts
  01-bond-pricing.md
  02-present-value-formula.md
  ...
  assets/fig-0001.png
  manifest.json      # id, title, breadcrumb, pages, tokens, file, assets, sha1 per topic; checksums of all files
  blocks.jsonl       # for every paragraph, formula, ...: its place in the source and in these files
  graph.json         # relationship map: how the topics refer to each other and which terms they share
  concepts.jsonl     # every term of the document, with each place where it is defined or named
  current.json       # which stored version these files are (see "Output folder")
```

Each topic file:

```markdown
---
id: 02
title: "1.1 Present Value Formula"
path: "1 Bond Pricing"
pages: 1
tokens: 142
---

# 1.1 Present Value Formula

For a bond paying coupon $C$ ...

$$P = \sum_{t=1}^{n}\frac{C}{(1+y)^t} + \frac{F}{(1+y)^n}$$

![Price-yield relationship](assets/fig-0001.png)
> Line chart of bond price falling as interest rate rises, convex curve...
```

## What's new

- **Runs on the base installation**: without settings, passages aren't embedded and pictures aren't described, so no
  model is loaded and no key is needed. Turn on local or online models when you want them ([details](#models)).
- **Checked first**: settings out of range, missing packages and missing keys are reported before anything is read or
  uploaded, on the command line, in the web app and in the API.
- **Your files are safe**: a conversion replaces only files it wrote and nobody edited, and readers get the version
  before or the new one, never a mixture, even if the program is killed. `doc2topics restore` goes back to an earlier
  version ([details](#output-folder)).
- **Every passage can be traced back**: `blocks.jsonl` says for each paragraph, formula, table and picture where it was
  in the source and which bytes of which topic file show it. What you cite can still be looked up after the document was
  converted again ([details](#sources-and-citations)).
- **Fewer silent losses while reading**: headings, formulas and code are recognised without empty lines around them, a
  paragraph over two pages names both, and a formula that isn't closed or a picture that is missing is reported
  ([details](#reading-markdown-and-epub)).
- **Gaps are named**: pages that could not be read, pictures without a description and formulas that may be garbled are
  listed with the result. A conversion with missing pages never replaces a complete one
  ([details](#how-far-the-result-can-be-trusted)).
- **Comparisons read to the end**: a long paragraph or table used to be compared by its first 2,000 characters. Now
  embedding models get all of it, in pieces they can read, and no text twice ([details](#what-embedding-models-read)).
- **Chapters stay apart**: short chapters are no longer merged, even if they have the same title, and evenly mixed text
  is cut into even pieces. An embedding model is only loaded if a decision depends on it.
- **Independent stages**: every step stores its output and its log, and is only done again when its input or its
  settings changed ([details](#stages)).
- **Bounded memory**: books are read a few pages at a time and pictures stay on disk
  ([details](#memory-and-requests)).
- **Every term with its places**: `concepts.jsonl` lists all terms the text defines, and each passage that defines or
  names one. The map shows those that link topics, and says of every link what it rests on
  ([details](#terms-and-where-they-are-named)).
- **References find their target**: with a "Figure 1" in every chapter, the one of the same chapter is meant. Where that
  can't be told, the map lists the candidates instead of guessing.
- **Terms without definitions**: `relate.term_model: gliner2` also links terms a text uses but never defines
  ([details](#terms-that-are-never-defined)).
- **OCR engines**: scanned PDFs can be read by **PaddleOCR** (local) or **Mistral OCR** (online) instead of docling
  ([details](#ocr-engines)).
- **Web app**: `doc2topics serve` opens a library, reader, relationship map and settings page ([details](#web-app)).
- **Relationship map**: every `convert` also writes `graph.json`, linking topics by structure, explicit
  references, shared concepts and embedding similarity ([details](#relationship-map)).
- **`doc2topics relate <folder>`** rebuilds the map from existing output, without converting again.
- **`relate:` section in `config.yaml`**: each kind of link can be switched off or tuned ([settings](#settings)).
- Code in `src/doc2topics/relate/`: `links.py` (structure, references), `concepts.py` (which wordings define a term),
  `inventory.py` (all terms and their places), `similar.py` (embeddings), `terms.py` (term model), `graph.py` (chooses what
  the map shows and saves it). Tests in `tests/test_relate.py`, `tests/test_inventory.py` and `tests/test_terms.py`.

## How it works

1. **Ingest** – PDF/DOCX/HTML through **docling** (layout model, TableFormer tables, formula→LaTeX,
   picture crops). EPUB through **pandoc** (MathML→LaTeX, images extracted); docling has no EPUB
   reader. The docling result is cached in `out/<doc>/.cache/`, so re-chunking is fast. Markdown, also pandoc's and that
   of OCR engines, through **markdown-it** ([details](#reading-markdown-and-epub)).
2. **Flatten** to format-agnostic blocks (`ir.py`): heading, text, list, table, formula, picture,
   code. Page headers/footers are dropped.
3. **Caption pictures** with a vision model, if one is chosen (local SmolVLM, or Claude/OpenAI via LangChain).
4. **Segment**: split on the heading tree first (recovered from bookmarks, "3.2.1"-style numbering
   or font sizes when the PDF reports flat headings), then
   - sections over `max_tokens` are split at their own sub-headings (with `split_level: auto`), and
     what is still too long at **embedding breakpoints** between paragraph units (at the most balanced ones without
     embeddings, or where they all look alike) – a table/formula/picture is glued to the paragraph that introduces it
     and never cut;
   - sections under `min_tokens` merge into a neighbour with the same parent, else into the most similar one, but never
     across a chapter or a bookmark. Chapters are the outermost bookmarks, headings such as "Chapter 3" or "Part II", and
     "3 Bonds" if a "3.1 ..." follows. A section without a neighbour it may join stays small.

   However deep the split, every topic keeps all the headings above it (part > chapter > section) in `path`.
5. **Render** compact Markdown + `00_index.md` + `manifest.json`, and `blocks.jsonl` with the place of every passage in the
   source and in the topic files.
6. **Relate**: collect the terms in `concepts.jsonl` and link the topics to each other in `graph.json` (see below).
7. **Publish** all of it in one step ([details](#output-folder)).

In `src/doc2topics/segment/`: `structural.py` (headings), `semantic.py` (splits and merges), `windows.py` (what a model
gets to read), `embeddings.py` and `vector_cache.py` (asking for vectors and keeping them). `optimal.py` is an experiment
that nothing uses: another way to split, which wasn't [better by enough](#tests).

Providers are pluggable through config (LangChain `Embeddings` / chat models): embeddings
`none | local | openai | voyage | openrouter`, picture captions `none | local | anthropic | openai | openrouter`.

### Stages

| Stage | Works from | Done again when these change |
|---|---|---|
| `read` | the source file | the file, page range, OCR engine or model, docling options, `vlm.min_image_px` |
| `formulas` | blocks of `read` | `pdf.formula_repair` and its model |
| `captions` | blocks of `formulas` | `vlm` provider, model, `max_words` |
| `segment` | blocks of `captions` | `chunking`, `embeddings`, the way tokens are counted (offline: estimated) |
| `render` | topics of `segment` | always done: it only writes the files |
| `relate` | topics of `segment` | `relate`, `embeddings` |

Each result is a folder `out/<doc>/.cache/stages/<stage>/<key>/` with the output, `record.json` (status, settings,
time, error) and `log.txt`, which is written whether the stage succeeds or fails. The key covers the stage's settings
and the content it was given, so:

- after a failure, running the same command again goes on at the failed stage;
- going back to earlier settings finds the earlier result;
- a stage that could only finish partly (one picture got no answer) is marked `incomplete`: its output is used, and the
  next run asks only for what is missing.

A stage that is switched off is skipped, and the next one works from the result before it. Results are kept until you
delete them, in the web app's **Stages** tab or by removing their folder; the topic files are not affected.

```bash
.venv/bin/doc2topics convert book.pdf -o out/book --until read
```

```bash
.venv/bin/doc2topics stages out/book --log read
```

`--until` stops after a stage; the next run goes on from there. `stages` without `--log` lists what is stored.
Answers of OCR engines and models are kept separately in `.cache/` (`ocr-*`, `docling-*`, `captions.json`,
`formulas.json`, `vectors-*`), so doing a stage again doesn't ask, or pay, for them twice. An answer about a picture only
counts for the same picture, provider, model, prompt and length. Those of earlier versions are still used; if it isn't
certain what some of them belong to, the log says how many are asked for again.

### What embedding models read

Embeddings help to decide where a long section is split, which neighbour a short one joins, and which topics are `similar`.

- The model gets everything the passages say, in pieces of at most `embeddings.piece_tokens` (for `similar` links:
  `relate.similar_piece_tokens`): whole paragraphs if they fit, else sentences, rows of a table below its repeated header,
  or words. The topic files aren't affected. Captions are part of it; descriptions of pictures, which a model wrote,
  only help to split.
- If the model reads less than that, the pieces are divided again. Local models say how much they read. Online, the
  provider's error does, and the log tells you to choose smaller pieces.
- The vectors of several pieces are averaged by their tokens, without what is repeated. A passage without any text is no
  sign for or against a split or a link.
- Vectors are stored in `.cache/vectors-<provider>-<model>.sqlite` as soon as they arrive, also when the run fails
  later, and found again by the exact text. So after an edit, or with other settings, only new texts are sent. Every
  model has its own file, and after an update of a local model it is filled anew.
- An answer that can't be right (a vector is missing, or contains something that is no number) isn't stored, and the stage
  stops with an error.

Vectors of earlier versions (`vectors-*.npz`) still serve where the text is the same. As longer texts are divided in another
way now, about half of a document is embedded once more when it is converted again; after that nothing is.

### Reading Markdown and EPUB

- Blocks don't need empty lines between them, and each one knows its lines. A long list is cut where an empty line stands
  between two items. Indented code and the settings at the top of a file are shown as fenced code.
- **Formulas** between `$$` may contain empty lines only inside `\begin … \end` or braces. If a `$$` has no counterpart, its
  paragraph stays as it is and is marked for review; the rest of the book isn't affected.
- **Pictures** are copied into `assets/`. One that can't be read becomes `[Figure: caption]`. Pictures on the web aren't
  fetched, their link stays. Both are marked for review.
- **EPUB**: the marks for links and pages are taken out of the text. They become the `chapter` of each passage and the page
  of the printed book, if the publisher marked where it begins. pandoc 2 only keeps the first picture of a figure; the names
  of pictures it leaves out are reported.
- **EPUB without pandoc** is read by docling, which loses formulas and pictures. The log and the manifest say so.

### How far the result can be trusted

Every conversion ends with a status and the reasons for it. The command line prints them, `00_index.md` begins with them,
the web app shows them, and the manifest has them as `quality`:

| `status` | Meaning |
|---|---|
| `complete` | all pages were read and nothing stood out |
| `warnings` | all pages were read, but a passage should be checked or a model didn't answer |
| `preview` | some pages are missing or incomplete; `pages` says which were asked for and which are `unread` |

**Missing pages.** If docling can't read some pages, the others are still converted, and the result is a preview. If you have
a complete version already, that one stays: the command ends with an error that names the pages, and the preview is stored in
`.revisions/`. The next run only reads the missing batches again, and its result replaces the preview once all pages are there.
If nothing at all could be read, the command ends with docling's reason and publishes nothing. The other OCR engines make no
previews: they stop with an error, and go on from there in the next run.

**Single passages.** The manifest lists the ids of the blocks that need a look, and `blocks.jsonl` has the reason:

| `status` of a block | What you see in the topic file | Asked again |
|---|---|---|
| `unflagged` | what was found. Nothing stood out, which is no proof that it is right | |
| `needs_review` | what was found, but a formula may be garbled, or something is missing or isn't closed | no |
| `pending` | what was found; a model was asked, but didn't answer | by the next run |
| `rejected` | what was found; the model's answer was empty, "NONE" or malformed | no |
| `model_repaired` | what a model wrote in place of a formula that looked garbled. It is well-formed, but nobody compared the numbers | no |

For all of these `original` is still what was found, and `answer` has the model's words with the provider, the model, the
version of the prompt (`question`) and a checksum of the picture it was shown. To have formulas or pictures asked about once
more, choose another model or delete the stored answers (**Stages** in the web app, or `formulas.json` and `captions.json` in
`.cache/`). That can cost money again.

### Output folder

The files you see are a plain copy of the current version. Every version is also stored complete in
`.revisions/<export id>/`; `current.json` says which one counts. The id is made from the content, so converting again
without a change creates nothing new.

- **Notes and other files of yours** are left alone, whatever they are called. If one is where a new file has to go,
  nothing is replaced and the message names it.
- **Edited topics** aren't overwritten: `convert` stops before it starts and lists them. Move them away, convert into
  another folder with `-o`, or run `doc2topics relate <folder>`, which makes your edits part of a new version and rebuilds
  the map from them. Passages you didn't touch keep their page; the others have none, as nobody can tell whether they
  still say what the page says. A later `convert` replaces your edits in the plain copy; that version stays in `.revisions/`.
  Files you deleted are written again.
- **One conversion at a time** writes to a folder; a second one, also from the web app, ends with a message.
- **After a crash** the next command restores the version before. `convert` with `--until` up to `segment` only fills the
  stored stages and leaves the published files as they are.
- **Going back**: `doc2topics restore <folder>` lists the stored versions, and with the name of one after it, that one
  becomes the current version again. Edited topics stop it, as they stop a conversion. The next `convert` publishes what
  your settings give, so change those as well if they were the reason.
- **Folders from earlier releases** are stored as they are (`.revisions/adopted-…`) before anything is replaced, and can be
  restored, too.
- **Disk space**: old versions are never deleted by themselves. Any folder in `.revisions/` that `current.json` doesn't name can go.

A program that reads several files should take them from the version named in `current.json`. The plain files are replaced
one after the other, so for a moment they can belong to two versions:

```python
import json
from pathlib import Path

out = Path("out/book")
version = out / json.loads((out / "current.json").read_text())["path"]
manifest = json.loads((version / "manifest.json").read_text())
```

`doc2topics.publish.resolve_export(out)` does the same and also reads folders without a `current.json`.

### Sources and citations

`blocks.jsonl` has one record per line for every block (paragraph, heading, list, formula, table, picture, code):

```json
{"schema_version": 1, "block_id": "7e0b6c1f2a9d4e55", "kind": "text", "text": "Refinancing drives prepayments.",
 "original": "Refinancing\tdrives prepayments.", "original_kind": "text", "origin": "source",
 "locations": [{"page": 12, "box": [72.0, 310.5, 523.0, 334.2], "unit": "pt", "origin": "top_left"}],
 "quality": {"status": "unflagged"},
 "spans": [{"file": "07-32-prepayment.md", "start": 131, "end": 162, "part": "text", "source": [0, 31]}]}
```

- `original` is what was found in the source, `text` what the topic file shows. `caption` is the document's own,
  `description` a model's.
- `locations`: `page` (from 1) and `box` on it, or `artifact` and `lines` of a text; `derived` means that this text was itself
  made from the source, by pandoc for example. For an EPUB also `chapter`, its file and section, and `page` is the one of the
  printed book. `null` = not known. A paragraph over two pages has two places: `source` says which bytes of `original` are
  there, and `hyphen_removed` that `text` goes on without the hyphen at their end.
- `origin`: `source`, or `bookmark` (a heading that only exists as a PDF bookmark, not on the page), `edited_markdown` (you
  changed the topic file), `legacy_markdown` (from a folder written before there were records). `bookmark_page` is the page to
  which the bookmark of a heading leads.
- `spans`: bytes `start` up to `end` of the file are exactly the field named by `part`. Bytes outside of all spans were added
  by doc2topics, such as the front matter.

To cite something, keep the `export_id` of the manifest and the `block_id`. The id pins a version that never changes:

```python
from doc2topics.publish import resolve_export

export = resolve_export("out/book", export_id)  # None if that version was deleted
block = export.blocks()[block_id]
place = block["spans"][0]
words = (export.root / place["file"]).read_bytes()[place["start"]:place["end"]].decode()
```

Block ids stay the same when the same document is only split in another way. A changed source has new ones. To find out what
became of the old ones in the current version:

```bash
.venv/bin/doc2topics matches out/book <export_id> -o matches.json
```

These are suggestions, nothing is rewritten. A block counts as the same only if its content is unchanged except for spacing
and it is clear which one it is. Repeated, moved or changed passages are listed for you to decide: "5%" and "0.5%" are never
taken for the same.

The manifest lists for every topic its `blocks` in order, the `chapter_id` (block id of the chapter's heading), why it begins
where it does (`split_reason`) and why it may be longer than `max_tokens` (`oversize_reason`), and for the whole document the
versions of doc2topics and the `parsers`, a fingerprint of the settings (`settings_sha256`) and its
[`quality`](#how-far-the-result-can-be-trusted).
Topic numbers, file names and the keys of the map can change with every conversion; don't cite them.

### Memory and requests

| Setting (`resources:`) | Default | Effect |
|---|---|---|
| `max_requests` | `4` | requests open at once to an online OCR or vision model; pages and pictures are loaded only when one is free |
| `batch_pages` | `16` | PDF pages docling holds in memory at once; each batch is stored, so a crash loses at most one |

They change how long a document takes, not its topics; lower `batch_pages` if memory runs out. The command line has
`--max-requests` and `--batch-pages`. Local models always handle one picture at a time. `similar` links need neither a
table of all pairs nor the disk: 10,000 topics took 5–9 seconds and about 60 MB besides their vectors.

## Install

Python 3.10–3.13 (docling/torch don't support 3.14 yet). [Tested](RELEASING.md) with 3.10 and 3.12 on an Intel Mac.

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -e ".[local,api,dev]"
```

`pip install -e .` alone is enough to convert with the default settings; reading PDFs still downloads docling's layout
weights once. The extras add local models (`local`), the web app (`api`) and the tests (`dev`). Add `openai`, `anthropic`,
`voyage` or `openrouter` for API providers. **Intel Macs (macOS 13)** need Python 3.12 or older and the pinned versions
that still work with the last torch built for them. Without those, PDFs can't be read there:

```bash
.venv/bin/pip install -e ".[local,api,dev]" -c constraints-macos-intel.txt --only-binary=docling-parse,torch,torchvision,opencv-python-headless
```

EPUB input needs [pandoc](https://pandoc.org) on PATH (`brew install pandoc`).

## Use

CLI:

```bash
.venv/bin/doc2topics -v convert book.pdf -o out/book --pages 1-12
```

### Models

By default no model compares passages or describes pictures: topics follow headings and token limits, and the map has no
`similar` links. To turn on models that run on this computer (needs the `local` extra):

```bash
.venv/bin/doc2topics convert book.epub --embeddings local --vlm local
```

`config.local.example.yaml` holds the same choice as a settings file. Online providers work the same way:

```bash
.venv/bin/doc2topics convert book.epub --embeddings openai --vlm anthropic --max-tokens 1000
```

**Upgrading:** both providers used to be `local` when a settings file didn't name one. Such a file now means `none`; add
`provider: local` under `embeddings:` and `vlm:` to keep the old behaviour. Files that name a provider, a file chosen with
`DOC2TOPICS_CONFIG` and command-line options work as before.

Copy `config.example.yaml` to `config.yaml` for persistent settings (`-c config.yaml`).
API keys are read from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`, `OPENROUTER_API_KEY`, `MISTRAL_API_KEY`.

**OpenRouter** gives one key for many vendors (embeddings, picture captions and formula repair).
Model names are OpenRouter ids such as `openai/text-embedding-3-small` or `anthropic/claude-haiku-5.5`
(the defaults); set `OPENROUTER_BASE_URL` to use another OpenAI-compatible gateway.

```bash
.venv/bin/doc2topics convert book.pdf --embeddings openrouter --vlm openrouter --formula-repair openrouter
```

Python:

```python
from doc2topics import Config, convert

manifest = convert("book.pdf", "out/book", Config.load(chunking={"max_tokens": 1000}))
```

### OCR engines

`--ocr-engine` (or `pdf.ocr: true` with `pdf.ocr_engine`) chooses what reads a PDF's page images. Without OCR the
setting has no effect: docling reads the PDF's own text.

| Engine | Runs | Formulas | Needs |
|---|---|---|---|
| `docling` (default) | locally | CodeFormula; slowest stage on CPU | nothing extra |
| `paddleocr` | locally | PP-FormulaNet (`pdf.ocr_model`, default `PP-FormulaNet_plus-M`; `-S` is faster but often garbles) | its own environment, see below |
| `mistral` | online: **uploads the pages to Mistral, billed per page** | by the OCR model (`pdf.ocr_model`, default `mistral-ocr-latest`) | `MISTRAL_API_KEY` |

```bash
.venv/bin/doc2topics -v convert scan.pdf --ocr-engine mistral --pages 1-5
```

Finished pages are kept in `out/<doc>/.cache/ocr-*/`, so an interrupted run continues where it stopped and no page
is billed twice for the same engine and model. Another copy of the same file in the same output folder uses them too.
If one request fails, the answers to those already sent are still kept. `MISTRAL_BASE_URL` selects another endpoint (default `https://api.mistral.ai/v1`).

PaddleOCR's packages would replace docling's, so it lives in a separate environment in this folder:

```bash
python3.12 -m venv .venv-paddle
```

```bash
.venv-paddle/bin/pip install paddlepaddle 'paddleocr[doc-parser]' 'tokenizers<1' onnxruntime
```

On Intel Macs use `paddlepaddle==3.0.0 onnxruntime==1.23.2`, the last versions built for them. An environment elsewhere
can be named in `DOC2TOPICS_PADDLE_PYTHON`. The first run downloads about 1.5 GB of models to `~/.paddlex`; on macOS
the first start can also take several minutes while the system scans the new files.

`formula_repair`, `drop_picture_classes`, `table_mode`, `formula_enrichment`, `images_scale` and `classify_pictures` only
apply to docling. To add an engine, see `src/doc2topics/ingest/ocr.py`.

### Web app

```bash
.venv/bin/doc2topics serve
```

Open http://localhost:8000. It needs the `api` extra and, like the command line, works in the current folder:

- **Documents**: everything in `out/`, including command-line output. Convert a new file, with options for that
  run only; convert again with new settings; rebuild the map; download or delete. Documents converted on the
  command line ask for their original file once before converting again.
- **Topics / Map**: read topics with formulas, tables and pictures, next to the topics they are linked to. The map
  draws `graph.json` as arcs beside the topics in reading order; select a topic to see the text behind each link. "Uses
  earlier definition" means that a term is defined there. "Related mention" means that both only name it.
- **Stages**: what each stage stored, its status, time, settings and log, also after a failed conversion. Delete single
  results, all of them, or the saved pages and answers of an engine (it says when getting those again may cost money).
- **Settings**: every value in `config.yaml`. Saving changes only the edited values and keeps your comments.
  API keys go to `.env` next to it, as plain text readable by your user only; keys set in the terminal win.
  The command line doesn't read `.env`.

`-c other.yaml` and `-o other-folder` choose a different settings file and output folder. The app has no login:
keep it on localhost. With `--host 0.0.0.0` anyone on your network can read and change everything;
`DOC2TOPICS_ALLOWED_HOSTS` limits which host names it answers to.

Code in `src/doc2topics/web/`: `routes.py` (endpoints), `library.py` (documents, jobs), `stored.py` (stage results), `settings.py`,
`yaml_edit.py` (comment-preserving edits), `render.py` (Markdown to safe HTML), `static/` (pages, no build step).
Tests in `tests/test_web.py`.

### HTTP API

For other web apps; runs on the same server. These endpoints read `DOC2TOPICS_CONFIG` or `serve -c`, not `./config.yaml`:

| Endpoint | Purpose |
|---|---|
| `POST /convert` (multipart `file`, optional `config` JSON) | synchronous; returns manifest + each topic's Markdown. 422 if the settings can't work here |
| `POST /jobs` → `GET /jobs/{id}` | background job for long books; when it is done with its manifest, whose `quality.status` can be `preview` |
| `GET /jobs/{id}/download` | zip of the files listed in the manifest |
| `GET /jobs/{id}/topics/{file}`, `GET /jobs/{id}/assets/{name}` | single topic / image |

## Relationship map

`graph.json` holds `nodes` (topics), `concepts` (terms, where they are defined and used) and `edges`.
All links come from text rules, except `similar`, which uses the configured embeddings, and those marked `term_model`. An edge reads
"`src` *type* `dst`":

| Type | Meaning |
|---|---|
| `next` | `dst` follows in reading order |
| `parent` | `dst` is the nearest enclosing section that is a topic itself |
| `continues` | `src` is "(part k)" of a split section, `dst` the part before it |
| `references` | `src` says "see Section 3.2", "Figure 4", "Eq. (5)", which is in `dst` |
| `prerequisite` | `src` uses a term that `dst` defined earlier; never forms a cycle. It doesn't mean that `dst` has to be read first |
| `defined_later` | `src` uses a term that is only defined further on, in `dst` |
| `also_defines` | both define the same term; `dst` is the earlier one |
| `similar` | both are about the same thing, by embeddings; works both ways, `dst` is the earlier one |

```json
{"src": "a7e7a369d1", "dst": "ec41af53e1", "type": "prerequisite", "method": "concept", "confidence": 0.6, "inferred": true,
 "via": ["conditional-prepayment-rate"], "evidence_role": "definition",
 "evidence": "A high CPR shortens the average life of a pool, and so does refinancing.",
 "block_id": "5a32e8842d790744", "target_block_id": "668b184696c44464"}
```

- `inferred` is `false` for what the document says itself (its structure and references) and `true` for what was concluded
  from shared terms or similarity.
- `evidence_role` says what `dst` has of the term: a `definition`, only a `heading` that names it, or a `mention`
  ([term model](#terms-that-are-never-defined)). `block_id` and `target_block_id` lead to both passages in
  [`blocks.jsonl`](#sources-and-citations).
- `confidence` is the weight that the settings give to this kind of evidence. It ranks links and is no probability.
- `concepts` lists the terms that connect something: found in several topics, or part of a formula dependency, but not in more
  than `max_concept_share` of all topics. The others are in [`concepts.jsonl`](#terms-and-where-they-are-named).
- `similar` links carry a `score`: cosine similarity after subtracting the document's average vector,
  which stops summaries from resembling everything. Scores near 0 are weak, and only comparable within
  one document and model. A link needs both topics to be in each other's `max_similar_edges` nearest and
  in the top `100 - similar_percentile` % of pairs; neighbours, parents and split parts are left out.
  Documents with fewer than `similar_min_topics` topics get none.
- Node `key`s come from breadcrumb and title. They usually stay when the document is split in another way, file numbers
  don't; but another topic of the same title before it changes them, so don't use them as [citations](#sources-and-citations).
- A reference leads to the figure, table, equation or heading of that number; if there are several, to the one in the
  smallest section around both. `unresolved_references` lists the others: with `candidates` if several fit equally well,
  without if there is none in this document. "Chapter 3" is a heading or line that says so, or "3 Bonds" if no heading of the
  document says "Chapter".
- Expect one link in four through a shared term to be wrong: 51 of 70 were right in random samples from two long documents.
  Most of the others came from general words that are headings somewhere, such as "Exposure", "Hard" or "Interview Questions".
- Fix wrong or missing links with `relate.ignore` and `relate.aliases` in the config, then rebuild the
  map from the existing output (converts nothing). Pass the same config as for `convert`: its embeddings
  are cached in `.cache/`, so nothing is embedded again. `--embeddings none` skips the `similar` links:

```bash
.venv/bin/doc2topics relate out/book -c config.yaml
```

Long prose without explicit definitions yields few concepts; there the `similar` links carry the map, or the
[term model](#terms-that-are-never-defined).

### Terms and where they are named

`concepts.jsonl` has one record per line for every term, however often it is named and even if only one topic has it:

```json
{"schema_version": 1, "id": "conditional-prepayment-rate", "label": "Conditional Prepayment Rate", "kind": "term",
 "aliases": ["CPR"],
 "occurrences": [
  {"block_id": "668b184696c44464", "part": "text", "start": 0, "end": 27, "surface": "Conditional Prepayment Rate",
   "topic": "ec41af53e1", "role": "definition", "method": "abbreviation", "confidence": 0.6, "definition": [0, 33]},
  {"block_id": "668b184696c44464", "part": "text", "start": 29, "end": 32, "surface": "CPR",
   "topic": "ec41af53e1", "role": "mention", "method": "match"},
  {"block_id": "5a32e8842d790744", "part": "text", "start": 7, "end": 10, "surface": "CPR",
   "topic": "a7e7a369d1", "role": "mention", "method": "match"}]}
```

- A term gets in if the text visibly defines it: as the left side of a formula, "Term : meaning", a heading, "X is defined
  as ..." or "Long Form (LF)". Clauses, section names such as "Overview" and `relate.ignore` are left out. Names in
  `relate.aliases` need no definition, and phrases found by the [term model](#terms-that-are-never-defined) at least three
  mentions.
- `depends_on` lists the terms on the right side of its formula: after `CPR = 1-(1-SMM)^12` it names SMM, if SMM is a term too.
- `start` and `end` are bytes of the field `part` of the [block](#sources-and-citations), and `surface` is exactly what is there.
  `definition` covers all of the definition, not only the part the map shows.
- `role`: a `heading` tells what a section is about, which is less than a `definition`.
- The longest name counts: "modified duration" isn't also "duration". Capitals and spacing don't matter, except in short forms.
- If a short form has two meanings, the one from the same section counts. Where both fit, `alternatives` lists the other, and
  the map doesn't use this place.
- `kind: symbol` is a letter on the left side of a formula. It means that only in its section (`scope`), so symbols aren't on
  the map.
- Descriptions of pictures are a model's words, so terms are never taken from them.
- The rules are strict. On the labelled excerpts of `benchmarks/concepts.py` they find 4 of 10 terms and half of the definitions,
  so a term that isn't listed may still be explained somewhere.

```python
from doc2topics.publish import resolve_export

concepts = resolve_export("out/book").concepts()
places = [o for o in concepts["conditional-prepayment-rate"]["occurrences"] if o["role"] == "definition"]
```

### Terms that are never defined

`relate.term_model: gliner2` (or `--term-model gliner2`) adds terms found by [GLiNER2](https://github.com/fastino-ai/GLiNER2),
a model that runs on this computer. It is off by default.

```bash
.venv/bin/pip install -e ".[gliner2]"
```

On an Intel Mac add `-c constraints-macos-intel.txt`; without it, one of the packages is compiled for half an hour. Then:

```bash
.venv/bin/doc2topics -v relate out/book -c config.yaml --term-model gliner2
```

- The model only marks phrases. A phrase of two or more words becomes a concept when it was marked at least three
  times and one topic clearly deals with it: its heading names the term, or it holds at least half of the mentions.
- Such links have `"method": "term_model"` and the confidence `confidence.mention`; the concept's `defined_in` says
  `mention`, and `concepts.jsonl` has the passage as `proposed_home`. They are a hint where a term is treated, not a definition,
  and never push out links that rest on one. The web app calls them "Related mention".
- It helps with prose: a 22-topic chapter that defines little got 30 more links, all plausible, next to 10 by the rules. Notes
  and summary sheets that define their terms ("Term : meaning") gain little. On the labelled excerpts in `benchmarks/` 17
  instead of 15 of 26 links are found, with as many wrong ones as before. That small gain is why it is off by default.
- It takes time: about a minute and a half for that chapter (11,000 tokens) on a 2-core laptop.
- The first run downloads 1.5 GB. Results are kept in `.cache/terms-gliner2.json`, so only new text is read again.

### Settings

All under `relate:` in `config.yaml`. A setting left out or empty keeps its default; a misspelt one is an error.

| Setting | Default | Effect |
|---|---|---|
| `enabled` | `true` | write `graph.json` and `concepts.jsonl` during `convert` |
| `references` | `true` | `references` links |
| `concepts` | `true` | `concepts.jsonl`, and `prerequisite`, `defined_later` and `also_defines` links |
| `max_concept_edges` | `6` | concept links kept per topic, strongest first |
| `max_concept_share` | `0.5` | the map leaves out terms named in more than this share of topics (terms in up to 4 topics always count) |
| `aliases` | `{}` | other names for a concept: `{Loan-to-value ratio: [LTV]}` |
| `ignore` | `[]` | terms that should never be concepts: `[secondary market]` |
| `term_model` | `none` | `gliner2`: also link terms that are never defined ([details](#terms-that-are-never-defined)) |
| `similarity` | `true` | `similar` links, using the `embeddings:` provider |
| `max_similar_edges` | `3` | how many nearest topics count; both must rank each other this high |
| `similar_percentile` | `90` | keep pairs scoring above this share of all pairs; higher = fewer, closer links |
| `similar_min_score` | `0` | also drop `similar` links scoring below this |
| `similar_min_topics` | `6` | no `similar` links in documents with fewer topics (at least 3) |
| `similar_piece_tokens` | `300` | longest text the embedding model gets at once when topics are compared; changing it embeds the document again |
| `confidence.formula`, `.heading`, `.label`, `.prose`, `.abbreviation` | `0.95`, `0.85`, `0.8`, `0.75`, `0.6` | weight of each way of defining a term; the highest wins, `0` rejects it |
| `confidence.mention` | `0.4` | weight of a term found by `term_model`; `0` rejects it |
| `confidence.reference`, `.embedding` | `0.95`, `0.5` | value written on `references` and `similar` links |

For example, to drop a misleading term and weak similarity links:

```yaml
relate:
  ignore: [secondary market]
  similar_min_score: 0.1
```

## Tests

```bash
.venv/bin/pytest -m "not slow"
```

```bash
.venv/bin/pytest -m slow
```

The slow tests run docling's models on `tests/fixtures/sample.pdf` (downloads weights on first run).
`tests/test_acceptance.py` takes a small book with everything that is easily lost or mixed up through the whole program, and
compares the result with an answer sheet that was written by hand.

Measurements are kept apart in `benchmarks/`. Each file says how to run it and what came of it:

| File | Question | Result |
|---|---|---|
| `segmentation.py` | does the way of splitting in `optimal.py` find changes of subject better? | 3 points of F1 on held-out chapters, half of them by cutting more often, and it cut a table off its explanation: not used |
| `concepts.py` | how many terms, definitions and links are right, without and with the term model? | see [there](#terms-that-are-never-defined) |
| `similarity.py` | how long do `similar` links take, and how much memory? | 10,000 topics: 5–9 seconds, about 60 MB |
| `acceptance.py` | what do embeddings add to a short text, and what do they cost? | a sentence at the end of a long paragraph is found first; loading the local model takes 11 seconds and 500 MB, and only the first time |

[RELEASING.md](RELEASING.md) lists what is checked before a release, on which systems it was, and what to do if one turns
out bad.

## Notes

- **Speed**: on CPU, docling's formula model is the slowest stage. Use `--pages 1-12` to try a
  slice first, and `pdf.formula_enrichment: false` for books without maths.
- **Picture descriptions** are off by default. `--vlm local` (SmolVLM-256M) runs offline, but needs about 3.5 GB of memory
  and only gives one-line generic captions ("a graph"). For charts/diagrams worth reading, use `--vlm anthropic`, `openai` or `openrouter`.
  Logos, icons, signatures and stamps are dropped via docling's figure classifier.
- **Formulas**: formulas typeset as real math convert to clean LaTeX; formulas built from stacked
  text boxes (common in slide-style summary sheets) can come out as plain text or garbled LaTeX. Those are marked
  (letter-by-letter LaTeX, unbalanced braces, "Name = ..." text lines and their stacked fragments); now and then a good
  one is among them. `--formula-repair anthropic|openai|openrouter` (`pdf.formula_repair`) crops them from the page and
  has a vision model transcribe them. Compare its numbers with the page
  ([details](#how-far-the-result-can-be-trusted)).
- **Flat PDF headings**: docling reports most PDF headings as level 1, so the hierarchy is rebuilt:
  parts and chapters from the PDF's bookmarks, the levels below from numbering ("1.", "1.4",
  unnumbered, "1." sub-points) or, without numbering, from font size (estimated from each heading's
  box, so an odd heading can land one level off). Run-in labels ending in ":" become bold text, and
  running heads are dropped. A fixed `split_level` counts from the outermost bookmark: in a book with
  parts, 1 = parts and 2 = chapters.
- **Intel Macs**: the last torch built for them (2.2.2) can't `torch.compile` on Python 3.12, and on 3.10 the compiled
  formula model hangs. So `ingest/docling_io.py` turns it into a no-op for torch before 2.4.
