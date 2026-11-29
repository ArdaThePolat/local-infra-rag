"""Minimal clients for OpenAI-compatible chat and embedding endpoints (llama-server, Ollama /v1)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
import numpy as np

from .config import EmbedConfig, LLMConfig


class Embedder:
    def __init__(self, cfg: EmbedConfig):
        self.cfg = cfg
        self.model = cfg.model
        self._client = httpx.Client(base_url=cfg.base_url, timeout=cfg.timeout_s)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-normalised float32 vectors, one row per text."""
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.cfg.batch_size):
            batch = texts[i : i + self.cfg.batch_size]
            r = self._client.post("/embeddings", json={"model": self.cfg.model, "input": batch})
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            rows += [d["embedding"] for d in data]
        return _normalise(np.asarray(rows, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([self.cfg.query_template.format(query=query)])[0]


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


@dataclass
class ChatResult:
    content: str
    reasoning: str
    seconds: float
    completion_tokens: int | None
    finish_reason: str | None


class ChatModel:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self._client = httpx.Client(base_url=cfg.base_url, timeout=cfg.timeout_s)

    def chat(self, messages: list[dict]) -> ChatResult:
        t0 = time.monotonic()
        body = {"model": self.cfg.model, "messages": messages, "max_tokens": self.cfg.max_tokens}
        if self.cfg.chat_template_kwargs:
            body["chat_template_kwargs"] = self.cfg.chat_template_kwargs
        r = self._client.post("/chat/completions", json=body)
        r.raise_for_status()
        body = r.json()
        choice = body["choices"][0]
        msg = choice.get("message") or {}
        return ChatResult(
            content=(msg.get("content") or "").strip(),
            # llama-server (--jinja) returns the model's thinking separately; Ollama uses "reasoning".
            reasoning=(msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
            seconds=time.monotonic() - t0,
            completion_tokens=(body.get("usage") or {}).get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
        )
