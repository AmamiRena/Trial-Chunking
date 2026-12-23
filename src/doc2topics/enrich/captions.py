"""Describe pictures with a vision model so text-only LLMs still get their content."""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from ..config import VlmConfig, openrouter_client_kwargs
from ..ir import Block
from ..requirements_check import ensure
from .ask import Question, ask_about_images

PROMPT = (
    "Describe this figure from a document for a reader who cannot see it. State what it shows "
    "(chart type, axes, trends, key values and labels, or the relationships in a diagram) in at "
    "most {n} words. Plain text, no preamble."
)


# Tiny local VLMs echo structured instructions back, so they get a plain request.
LOCAL_PROMPT = "Describe this image in one or two sentences."
PROMPT_VERSION = "1"  # of both; bump when one changes so cached descriptions are redone
MAX_TOKENS = 300  # of an online model's answer


class Captioner(Protocol):
    def describe(self, image) -> str: ...


class LocalCaptioner:
    """Small local VLM via transformers (default: SmolVLM-256M, CPU-friendly)."""

    def __init__(self, model: str, max_words: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.float32).eval()
        self.prompt = LOCAL_PROMPT
        self.max_new_tokens = int(max_words * 1.8)

    def describe(self, image) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=text, images=[image.convert("RGB")], return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


class ChatModelCaptioner:
    """Any LangChain chat model with vision (Claude, GPT-4o, ...); ``prompt`` overrides the caption request."""

    def __init__(self, provider: str, model: str, max_words: int = 60, prompt: str | None = None, max_tokens: int = MAX_TOKENS):
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic  # reads ANTHROPIC_API_KEY

            self.llm = ChatAnthropic(model=model, max_tokens=max_tokens, temperature=0)
        elif provider == "openrouter":
            from langchain_openai import ChatOpenAI  # OpenRouter speaks the OpenAI chat API

            self.llm = ChatOpenAI(model=model, max_tokens=max_tokens, temperature=0, **openrouter_client_kwargs())
        else:
            from langchain_openai import ChatOpenAI  # reads OPENAI_API_KEY

            self.llm = ChatOpenAI(model=model, max_tokens=max_tokens, temperature=0)
        self.prompt = prompt or PROMPT.format(n=max_words)

    def describe(self, image) -> str:
        from langchain_core.messages import HumanMessage

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        msg = HumanMessage(
            content=[{"type": "text", "text": self.prompt}, {"type": "image_url", "image_url": {"url": url}}]
        )
        return str(self.llm.invoke([msg]).content).strip()


def make_captioner(cfg: VlmConfig) -> Captioner | None:
    if cfg.provider == "none":
        return None
    ensure("vlm.provider", cfg.provider)
    if cfg.provider == "local":
        return LocalCaptioner(cfg.model_name, cfg.max_words)
    return ChatModelCaptioner(cfg.provider, cfg.model_name, cfg.max_words)


def caption_pictures(blocks: list[Block], cfg: VlmConfig, cache_file: Path, max_requests: int = 1) -> int:
    """Fill Block.description and Block.answer for every picture; returns how many got no answer.

    ``max_requests`` applies to online models only: the local one already uses the whole processor for a single picture.
    """
    pictures = [b for b in blocks if b.kind == "picture" and b.image is not None]
    if not pictures or cfg.provider == "none":
        return 0
    local = cfg.provider == "local"
    length = "" if cfg.max_words == VlmConfig().max_words else f"/{cfg.max_words}"  # as earlier versions wrote it
    question = Question(
        "caption", PROMPT_VERSION, cfg.provider, cfg.model_name, {"max_words": cfg.max_words, **({} if local else {"max_tokens": MAX_TOKENS})},
        lambda image: hashlib.sha1(image.tobytes() + f"{cfg.model_name}{length}".encode()).hexdigest(),
    )  # fmt: skip
    ask_about_images(
        pictures, question, lambda: make_captioner(cfg), cache_file, "Picture description", 1 if local else max_requests, max_failures=10
    )
    for b in pictures:
        b.description = " ".join((b.answer.text or "").split())
        if b.answer.text is not None and not b.description:
            b.answer = replace(b.answer, problem="empty_answer")
        b.refresh()
    return sum(b.answer.text is None for b in pictures)
