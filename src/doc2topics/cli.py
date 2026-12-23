"""Command line: `doc2topics convert book.pdf -o out/book`."""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import typer
import yaml
from pydantic import ValidationError

from .config import Config, explain_errors
from .evidence import match_blocks
from .ingest.ocr import OcrError
from .ingest.pages import PageRangeError, ReadingError
from .publish import PublishError, resolve_export, restore_export, stored_versions
from .render.markdown import slugify
from .requirements_check import RequirementError
from .segment.embeddings import EmbeddingError
from .stages import STAGES, StageStore

app = typer.Typer(
    help="Split PDF/EPUB books into topic-sized Markdown files for LLMs.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # locals include whole documents and API keys
)


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(1)


@contextmanager
def _errors_as_message():
    try:
        yield
    except RequirementError as e:
        keys = "Set the key in this terminal, or choose" if any(m.kind == "key" for m in e.missing) else "Or choose"
        raise _fail(f"{e}. {keys} another provider, e.g. --embeddings none.") from None
    except (OcrError, PageRangeError, ReadingError, EmbeddingError, PublishError) as e:
        raise _fail(str(e)) from None


def _load_config(path: Path | None, **sections: dict) -> Config:
    try:
        return Config.load(path, **sections)
    except ValidationError as e:
        raise _fail(explain_errors(e)) from None
    except (OSError, ValueError, yaml.YAMLError) as e:  # the file itself can't be used
        raise _fail(f"{path or os.environ.get('DOC2TOPICS_CONFIG')}: {e}") from None


def _page_range(text: str) -> tuple[int, int]:
    first, dash, last = text.partition("-")
    try:
        return int(first), int(last if dash else first)
    except ValueError:
        raise typer.BadParameter(f"--pages takes a page or a range such as 1-12, not '{text}'") from None


def _split_level(text: str) -> int | str:
    if text != "auto" and not text.isdigit():
        raise typer.BadParameter(f"--split-level takes 'auto' or a heading depth such as 1, not '{text}'")
    return text if text == "auto" else int(text)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Show progress logs.")) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for handler in logging.getLogger().handlers:  # stage logs record more than is shown here
        handler.setLevel(logging.INFO if verbose else logging.WARNING)


@app.command()
def convert(
    src: Path = typer.Argument(..., exists=True, dir_okay=False, help="PDF, EPUB, DOCX, HTML or Markdown file."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output folder (default: out/<file-name>)."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", exists=True, help="YAML config file."),
    embeddings: Optional[str] = typer.Option(None, help="Compares passages, to split and link by meaning: none (default) | local | openai | voyage | openrouter"),
    vlm: Optional[str] = typer.Option(None, help="Describes pictures: none (default) | local | anthropic | openai | openrouter"),
    max_tokens: Optional[int] = typer.Option(None, help="Upper size of a topic."),
    min_tokens: Optional[int] = typer.Option(None, help="Topics smaller than this get merged."),
    split_level: Optional[str] = typer.Option(None, help="'auto' or heading depth (1 = chapters)."),
    ocr: Optional[bool] = typer.Option(None, "--ocr/--no-ocr", help="OCR for scanned PDFs."),
    ocr_engine: Optional[str] = typer.Option(None, help="Turns OCR on, read by: docling | paddleocr (local) | mistral (online, paid)"),
    pages: Optional[str] = typer.Option(None, help="PDF page range, e.g. 1-12."),
    formula_repair: Optional[str] = typer.Option(None, help="Re-transcribe garbled PDF formulas: none | anthropic | openai | openrouter"),
    term_model: Optional[str] = typer.Option(None, help="Also link terms that are never defined, found by a local model: none | gliner2"),
    max_requests: Optional[int] = typer.Option(None, help="Requests open at once to an online OCR or vision model."),
    batch_pages: Optional[int] = typer.Option(None, help="PDF pages docling holds in memory at once."),
    until: str = typer.Option("relate", help=f"Stop after this stage; the next run goes on from there: {' | '.join(STAGES)}"),
) -> None:
    """Convert one document into a folder of topic files + 00_index.md + manifest.json + graph.json.

    Run it again after changing settings: only the stages they affect are executed.
    """
    from .pipeline import convert as run

    if ocr_engine and ocr is None:
        ocr = True
    if until not in STAGES:
        raise typer.BadParameter(f"--until must be one of: {', '.join(STAGES)}")
    cfg = _load_config(
        config,
        embeddings={"provider": embeddings},
        vlm={"provider": vlm},
        chunking={"max_tokens": max_tokens, "min_tokens": min_tokens, "split_level": _split_level(split_level) if split_level else None},
        pdf={"ocr": ocr, "ocr_engine": ocr_engine, "page_range": _page_range(pages) if pages else None, "formula_repair": formula_repair},
        relate={"term_model": term_model},
        resources={"max_requests": max_requests, "batch_pages": batch_pages},
    )
    out = out or Path("out") / slugify(src.stem)
    with _errors_as_message():
        manifest = run(src, out, cfg, until=until)
    if not manifest:
        typer.echo(f"Stopped after '{until}'. Run the same command without --until to go on from there.")
        return
    sizes = [t["tokens"] for t in manifest["topics"]]
    typer.echo(
        f"{len(sizes)} topics, {manifest['total_tokens']} tokens "
        f"(min {min(sizes, default=0)}, max {max(sizes, default=0)}) -> {out / '00_index.md'}"
    )
    for message in manifest["quality"]["messages"]:
        typer.echo(f"- {message}")


@app.command()
def relate(
    out_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Output folder of an earlier `convert`."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", exists=True, help="YAML config file."),
    embeddings: Optional[str] = typer.Option(None, help="For `similar` links: none (default) | local | openai | voyage | openrouter"),
    term_model: Optional[str] = typer.Option(None, help="Also link terms that are never defined, found by a local model: none | gliner2"),
) -> None:
    """Rebuild graph.json from existing topic files, without converting the source again."""
    from .pipeline import relate_again
    from .relate import GRAPH_FILE

    cfg = _load_config(config, embeddings={"provider": embeddings}, relate={"term_model": term_model})
    with _errors_as_message():
        graph = relate_again(out_dir, cfg)
    counts = Counter(e["type"] for e in graph["edges"])
    summary = ", ".join(f"{n} {kind}" for kind, n in counts.most_common())
    typer.echo(f"{len(graph['nodes'])} topics, {len(graph['concepts'])} concepts; edges: {summary or 'none'} -> {out_dir / GRAPH_FILE}")


@app.command()
def matches(
    out_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Output folder of a `convert`."),
    version: str = typer.Argument(..., help="The export_id that was cited."),
    to: Optional[str] = typer.Option(None, help="Another export_id to look in (default: the current version)."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write what became of every block to this JSON file."),
) -> None:
    """Find the blocks of an earlier version in the current one. These are suggestions, nothing is changed."""
    exports = []
    for name in (version, to):
        if (export := resolve_export(out_dir, name)) is None:
            raise _fail(f"{out_dir} has no version {name or 'at all'}. The stored ones are in {out_dir / '.revisions'}.")
        if not (blocks := _blocks(export)):
            raise _fail(f"{export.root} is from before blocks were recorded. There is nothing to compare.")
        exports.append((export.manifest.get("export_id"), blocks))
    (before, old), (after, new) = exports
    found = match_blocks([*old.values()], [*new.values()])
    if out:
        data = {"from": before, "to": after, "matches": [vars(m) for m in found]}
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in found:
        if m.status != "same":
            words = " ".join(old[m.old]["text"].split())
            typer.echo(f"{m.reason or m.status:<16} {words[:100]}{'…' if len(words) > 100 else ''}")
    typer.echo(f"{sum(m.status == 'same' for m in found)} of {len(found)} blocks are unchanged")


def _blocks(export) -> dict[str, dict]:
    with _errors_as_message():
        return export.blocks()


@app.command()
def restore(
    out_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Output folder of a `convert`."),
    version: Optional[str] = typer.Argument(None, help="The version to go back to. Without it, the stored ones are listed."),
) -> None:
    """Make an earlier version the current one again. The others stay stored."""
    if version:
        with _errors_as_message():
            manifest = restore_export(out_dir, version)
        typer.echo(f"{version} is the current version again: {len(manifest['topics'])} topics")
        return
    current = resolve_export(out_dir)
    for export in (found := stored_versions(out_dir)):
        mark = "*" if current and export.root == current.root else " "
        typer.echo(f"{mark} {export.root.name:<28}  {export.written:%Y-%m-%d %H:%M}  {len(export.manifest['topics']):>5} topics")
    typer.echo("* = the current version" if found else f"{out_dir} has no stored versions.")


@app.command()
def stages(
    out_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Output folder of a `convert`."),
    log: Optional[str] = typer.Option(None, help=f"Print the latest log of one stage: {' | '.join(STAGES)}"),
) -> None:
    """List the stored result of every stage, or print a stage's log."""
    store = StageStore(out_dir / ".cache")
    records = store.records()
    if log:
        record = next((r for r in records if r["stage"] == log), None)
        if record is None:
            raise typer.BadParameter(f"No log of '{log}' in {out_dir}")
        typer.echo(store.log_text(log, record["key"]) or "")
        return
    for r in records:
        mark = "*" if r["in_last_run"] else " "
        typer.echo(f"{mark} {r['stage']:<9} {r['key']}  {r['status']:<10} {r.get('seconds', 0):>7} s  {r['size'] / 1e6:>7.1f} MB  {r.get('error') or r.get('summary', '')}")
    typer.echo("* = part of the latest run" if records else "No stored stages.")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Settings file the web app edits (default: ./config.yaml)."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Folder with the converted documents (default: ./out)."),
) -> None:
    """Run the web app and HTTP API (needs the extra "api")."""
    import uvicorn

    if config:
        os.environ["DOC2TOPICS_CONFIG"] = str(config)
    if out:
        os.environ["DOC2TOPICS_OUT"] = str(out)
    if host not in ("127.0.0.1", "localhost", "::1"):
        os.environ.setdefault("DOC2TOPICS_ALLOWED_HOSTS", "*")
        typer.echo(f"Warning: anyone who can reach {host}:{port} can read, change and delete your documents and settings.", err=True)
    typer.echo(f"Web app: http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}")
    uvicorn.run("doc2topics.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
