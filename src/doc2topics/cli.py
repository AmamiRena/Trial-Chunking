"""Command line: `doc2topics convert book.pdf -o out/book`."""

from __future__ import annotations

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
from .ingest.ocr import OcrError
from .ingest.pages import PageRangeError
from .render.markdown import slugify
from .requirements_check import RequirementError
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
    except (OcrError, PageRangeError) as e:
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

    if not (out_dir / "manifest.json").exists():
        raise typer.BadParameter(f"{out_dir} has no manifest.json; run `doc2topics convert` first")
    cfg = _load_config(config, embeddings={"provider": embeddings}, relate={"term_model": term_model})
    with _errors_as_message():
        graph = relate_again(out_dir, cfg)
    counts = Counter(e["type"] for e in graph["edges"])
    summary = ", ".join(f"{n} {kind}" for kind, n in counts.most_common())
    typer.echo(f"{len(graph['nodes'])} topics, {len(graph['concepts'])} concepts; edges: {summary or 'none'} -> {out_dir / GRAPH_FILE}")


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
    """Run the web app and HTTP API (needs the [api] extra)."""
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
