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
  graph.json         # relationship map: how the topics depend on and refer to each other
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
  before or the new one, never a mixture, even if the program is killed ([details](#output-folder)).
- **Every passage can be traced back**: `blocks.jsonl` says for each paragraph, formula, table and picture where it was
  in the source and which bytes of which topic file show it. What you cite can still be looked up after the document was
  converted again ([details](#sources-and-citations)).
- **Chapters stay apart**: short chapters are no longer merged, even if they have the same title, and evenly mixed text
  is cut into even pieces. An embedding model is only loaded if a decision depends on it.
- **Independent stages**: every step stores its output and its log, and is only done again when its input or its
  settings changed ([details](#stages)).
- **Bounded memory**: books are read a few pages at a time and pictures stay on disk
  ([details](#memory-and-requests)).
- **Terms without definitions**: `relate.term_model: gliner2` also links terms a text uses but never defines
  ([details](#terms-that-are-never-defined)).
- **OCR engines**: scanned PDFs can be read by **PaddleOCR** (local) or **Mistral OCR** (online) instead of docling
  ([details](#ocr-engines)).
- **Web app**: `doc2topics serve` opens a library, reader, relationship map and settings page ([details](#web-app)).
- **Relationship map**: every `convert` also writes `graph.json`, linking topics by structure, explicit
  references, shared concepts and embedding similarity ([details](#relationship-map)).
- **`doc2topics relate <folder>`** rebuilds the map from existing output, without converting again.
- **`relate:` section in `config.yaml`**: each kind of link can be switched off or tuned ([settings](#settings)).
- Code in `src/doc2topics/relate/`: `links.py` (structure, references), `concepts.py` (defined and used
  terms), `similar.py` (embeddings), `terms.py` (term model), `graph.py` (assembles and saves the map). Tests in `tests/test_relate.py`.

## How it works

1. **Ingest** – PDF/DOCX/HTML through **docling** (layout model, TableFormer tables, formula→LaTeX,
   picture crops). EPUB through **pandoc** (MathML→LaTeX, images extracted); docling has no EPUB
   reader. The docling result is cached in `out/<doc>/.cache/`, so re-chunking is fast.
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
6. **Relate**: link the topics to each other in `graph.json` (see below).
7. **Publish** all of it in one step ([details](#output-folder)).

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
`formulas.json`, `vectors-*`), so doing a stage again doesn't ask, or pay, for them twice.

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
- **Folders from earlier versions** are stored as they are (`.revisions/adopted-…`) before anything is replaced.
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
- `locations`: page (from 1) and box on it, or `artifact` and `lines` of a text; `derived` means that this text was itself
  made from the source, by pandoc for example. A paragraph can have several places. `null` = not known.
- `origin`: `source`, or `bookmark` (a heading that only exists as a PDF bookmark, not on the page), `edited_markdown` (you
  changed the topic file), `legacy_markdown` (from a folder written before there were records).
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
versions of doc2topics and the `parsers`, a fingerprint of the settings (`settings_sha256`) and a `quality` summary.
Topic numbers, file names and the keys of the map can change with every conversion; don't cite them.

### Memory and requests

| Setting (`resources:`) | Default | Effect |
|---|---|---|
| `max_requests` | `4` | requests open at once to an online OCR or vision model; pages and pictures are loaded only when one is free |
| `batch_pages` | `16` | PDF pages docling holds in memory at once; each batch is stored, so a crash loses at most one |

They change how long a document takes, not its topics; lower `batch_pages` if memory runs out. The command line has
`--max-requests` and `--batch-pages`. Local models always handle one picture at a time.

## Install

Python 3.10–3.13 (docling/torch don't support 3.14 yet).

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -e ".[local,api,dev]"
```

`pip install -e .` alone is enough to convert with the default settings; reading PDFs still downloads docling's layout
weights once. The extras add local models (`local`), the web app (`api`) and the tests (`dev`). Add `openai`, `anthropic`,
`voyage` or `openrouter` for API providers. **Intel Macs (macOS 13)** need Python 3.12 or older and the pinned versions
that still work with the last torch built for them:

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
  draws `graph.json` as arcs beside the topics in reading order; select a topic to see the text behind each link.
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
| `POST /jobs` → `GET /jobs/{id}` | background job for long books |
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
| `prerequisite` | `src` uses a term that `dst` defined earlier; never forms a cycle |
| `defined_later` | `src` uses a term that is only defined further on, in `dst` |
| `also_defines` | both define the same term; `dst` is the earlier one |
| `similar` | both are about the same thing, by embeddings; works both ways, `dst` is the earlier one |

```json
{"src": "355e512489", "dst": "ed4e90c5fd", "type": "prerequisite", "method": "concept", "confidence": 0.95,
 "via": ["ltv"], "evidence": "Driven mainly by LTV: higher LTV → higher expected loss."}
```

- A term becomes a concept only where the text visibly defines it: the left side of a formula
  (`CPR = 1-(1-SMM)^12`, which also records that CPR `depends_on` SMM), "Term : meaning", a heading,
  "X is defined as ...", or "Long Form (LF)". `confidence` is set per method in the config; it is not a probability.
- `concepts` lists only terms that connect something: found in several topics, or part of a formula dependency.
- `similar` links carry a `score`: cosine similarity after subtracting the document's average vector,
  which stops summaries from resembling everything. Scores near 0 are weak, and only comparable within
  one document and model. A link needs both topics to be in each other's `max_similar_edges` nearest and
  in the top `100 - similar_percentile` % of pairs; neighbours, parents and split parts are left out.
  Documents with fewer than `similar_min_topics` topics get none.
- Node `key`s come from breadcrumb and title. They usually stay when the document is split in another way, file numbers
  don't; but another topic of the same title before it changes them, so don't use them as [citations](#sources-and-citations).
- `unresolved_references` lists references whose target isn't in this document.
- Fix wrong or missing links with `relate.ignore` and `relate.aliases` in the config, then rebuild the
  map from the existing output (converts nothing). Pass the same config as for `convert`: its embeddings
  are cached in `.cache/`, so nothing is embedded again. `--embeddings none` skips the `similar` links:

```bash
.venv/bin/doc2topics relate out/book -c config.yaml
```

Long prose without explicit definitions yields few concepts; there the `similar` links carry the map, or:

### Terms that are never defined

`relate.term_model: gliner2` (or `--term-model gliner2`) adds terms found by [GLiNER2](https://github.com/fastino-ai/GLiNER2),
a model that runs on this computer. It is off by default.

```bash
.venv/bin/pip install -e ".[gliner2]"
```

```bash
.venv/bin/doc2topics -v relate out/book -c config.yaml --term-model gliner2
```

- The model only marks phrases. A phrase of two or more words becomes a concept when it was marked at least three
  times and one topic clearly deals with it: its heading names the term, or it holds at least half of the mentions.
- Such links have `"method": "term_model"` and the confidence `confidence.mention`; the concept's `defined_in` says
  `mention`. They are a hint where a term is treated, not a definition, and never push out links that rest on one.
- It helps with prose. Notes and summary sheets that define their terms ("Term : meaning") gain little.
- The first run downloads 1.5 GB. Results are kept in `.cache/terms-gliner2.json`, so only new text is read again.

### Settings

All under `relate:` in `config.yaml`. A setting left out or empty keeps its default; a misspelt one is an error.

| Setting | Default | Effect |
|---|---|---|
| `enabled` | `true` | write `graph.json` during `convert` |
| `references` | `true` | `references` links |
| `concepts` | `true` | `prerequisite`, `defined_later` and `also_defines` links |
| `max_concept_edges` | `6` | concept links kept per topic, strongest first |
| `max_concept_share` | `0.5` | ignore terms found in more than this share of topics (terms in up to 4 topics always count) |
| `aliases` | `{}` | other names for a concept: `{Loan-to-value ratio: [LTV]}` |
| `ignore` | `[]` | terms that should never be concepts: `[secondary market]` |
| `term_model` | `none` | `gliner2`: also link terms that are never defined ([details](#terms-that-are-never-defined)) |
| `similarity` | `true` | `similar` links, using the `embeddings:` provider |
| `max_similar_edges` | `3` | how many nearest topics count; both must rank each other this high |
| `similar_percentile` | `90` | keep pairs scoring above this share of all pairs; higher = fewer, closer links |
| `similar_min_score` | `0` | also drop `similar` links scoring below this |
| `similar_min_topics` | `6` | no `similar` links in documents with fewer topics (at least 3) |
| `similar_piece_tokens` | `300` | size of the pieces that are embedded; changing it embeds the document again |
| `confidence.formula`, `.heading`, `.label`, `.prose`, `.abbreviation` | `0.95`, `0.85`, `0.8`, `0.75`, `0.6` | trust in each way of defining a term; the highest wins, `0` rejects it |
| `confidence.mention` | `0.4` | trust in a term found by `term_model`; `0` rejects it |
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

The slow test runs docling's models on `tests/fixtures/sample.pdf` (downloads weights on first run).

## Notes

- **Speed**: on CPU, docling's formula model is the slowest stage. Use `--pages 1-12` to try a
  slice first, and `pdf.formula_enrichment: false` for books without maths.
- **Picture descriptions** are off by default. `--vlm local` (SmolVLM-256M) runs offline but only gives one-line
  generic captions ("a graph"). For charts/diagrams worth reading, use `--vlm anthropic`, `openai` or `openrouter`.
  Logos, icons, signatures and stamps are dropped via docling's figure classifier.
- **Formulas**: formulas typeset as real math convert to clean LaTeX; formulas built from stacked
  text boxes (common in slide-style summary sheets) can come out as plain text or garbled LaTeX.
  `--formula-repair anthropic|openai|openrouter` (`pdf.formula_repair`) flags those (letter-by-letter LaTeX,
  unbalanced braces, "Name = ..." text lines and their stacked fragments), crops them from the page
  and has the VLM re-transcribe them; answers are cached in `.cache/formulas.json` by crop hash.
- **Flat PDF headings**: docling reports most PDF headings as level 1, so the hierarchy is rebuilt:
  parts and chapters from the PDF's bookmarks, the levels below from numbering ("1.", "1.4",
  unnumbered, "1." sub-points) or, without numbering, from font size (estimated from each heading's
  box, so an odd heading can land one level off). Run-in labels ending in ":" become bold text, and
  running heads are dropped. A fixed `split_level` counts from the outermost bookmark: in a book with
  parts, 1 = parts and 2 = chapters.
- **Intel Macs**: torch 2.2.2 can't `torch.compile` on Python 3.12, so `ingest/docling_io.py`
  turns it into a no-op for that combination only.
