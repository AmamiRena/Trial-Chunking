"""doc2topics: PDF/EPUB -> topic-sized Markdown files for LLMs."""

from .config import Config
from .pipeline import convert

__all__ = ["Config", "convert"]
