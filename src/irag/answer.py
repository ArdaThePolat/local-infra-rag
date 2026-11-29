"""Answer a question from retrieved chunks, with numbered citations checked after the fact."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import ChatModel, ChatResult
from .store import Hit

NOT_FOUND = "I could not find this in the indexed sources."

SYSTEM = f"""You answer questions about a set of software repositories (application code, Terraform, Kubernetes manifests, docs).
You are given numbered source excerpts. Rules:
- Use only the excerpts. Do not use outside knowledge about these projects.
- After every claim, cite the excerpt it comes from as [n]. Several are fine: [1][3].
- If the excerpts do not contain the answer, reply exactly: {NOT_FOUND}
- When dev and prod differ, say which is which.
- Be short: a few sentences or a short list. Quote values (names, numbers, settings) exactly."""

# The no-RAG baseline: the same model and the same refusal rule, but no excerpts. Used by
# `irag eval --no-rag` to measure what retrieval adds.
BASELINE_SYSTEM = f"""You answer questions about the user's software project (application code, Terraform, Kubernetes manifests, docs).
- If you do not know the answer for this specific project, reply exactly: {NOT_FOUND}
- Be short: a few sentences or a short list."""


# Small models refuse in their own words even when told the exact phrase; accept the common ones.
_REFUSAL = re.compile(
    r"could not find this|(excerpts|sources|context)\s+(provided\s+)?(do not|don't|does not)\s+"
    r"(contain|mention|include|provide|specify)|no (information|mention) (about|of|on)",
    re.I,
)


def is_refusal(text: str) -> bool:
    """True when the answer's first sentence says the sources do not cover the question."""
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0] if text.strip() else ""
    return bool(_REFUSAL.search(first))


@dataclass
class Answer:
    text: str
    sources: list[Hit]
    cited: list[int]  # 1-based excerpt numbers the answer cites
    invalid_citations: list[int]  # cited numbers that were not in the prompt
    not_found: bool
    chat: ChatResult | None = None
    prompt_chars: int = 0
    excerpts_used: int = 0
    notes: list[str] = field(default_factory=list)


def build_context(hits: list[Hit], budget_chars: int) -> tuple[str, int]:
    parts, used = [], 0
    for n, h in enumerate(hits, 1):
        header = f"[{n}] {h.cite}" + (f" ({h.symbol})" if h.symbol else "")
        body = h.text if len(h.text) < 4000 else h.text[:4000] + "\n…(truncated)"
        block = f"{header}\n```\n{body}\n```"
        if parts and used + len(block) > budget_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts), len(parts)


def answer_without_context(question: str, model: ChatModel, plain: bool = False) -> Answer:
    """Ask the model directly, with no retrieval: the baseline RAG is compared against.

    By default it gets the same "say you could not find it" rule as RAG; plain=True sends the bare question with
    no system prompt, as in an ordinary chat."""
    messages = [{"role": "user", "content": question}]
    if not plain:
        messages.insert(0, {"role": "system", "content": BASELINE_SYSTEM})
    res = model.chat(messages)
    notes = ["hit max_tokens"] if res.finish_reason == "length" else []
    return Answer(
        text=res.content or "(empty answer)",
        sources=[],
        cited=[],
        invalid_citations=[],
        not_found=is_refusal(res.content),
        chat=res,
        prompt_chars=(0 if plain else len(BASELINE_SYSTEM)) + len(question),
        notes=notes,
    )


def answer(question: str, hits: list[Hit], model: ChatModel) -> Answer:
    if not hits:
        return Answer(NOT_FOUND, [], [], [], True, notes=["no excerpts retrieved"])
    context, used = build_context(hits, model.cfg.context_chars)
    user = f"Excerpts:\n\n{context}\n\nQuestion: {question}"
    res = model.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    text = res.content
    notes = []
    if res.finish_reason == "length":
        notes.append("hit max_tokens: the model may have been cut off while reasoning")
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    invalid = [n for n in cited if n < 1 or n > used]
    return Answer(
        text=text or "(empty answer)",
        sources=hits[:used],
        cited=[n for n in cited if n not in invalid],
        invalid_citations=invalid,
        not_found=is_refusal(text),
        chat=res,
        prompt_chars=len(SYSTEM) + len(user),
        excerpts_used=used,
        notes=notes,
    )
