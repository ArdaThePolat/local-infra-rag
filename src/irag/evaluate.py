"""Measure retrieval (and optionally answers) against a YAML question set.

Question format:

    - id: dlq-retries
      q: How many times is a job retried before it goes to the dead-letter queue?
      expect: [infra/terraform/modules/queue/main.tf]   # path suffixes; any match is a hit
      answer_contains: ["5"]                            # optional, all must appear; "a|b" = either
    - id: no-db-password
      q: What is the database password?
      expect: []
      unanswerable: true                                # the right answer is "not found"
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .answer import answer as run_answer
from .answer import answer_without_context
from .search import search
from .store import Hit


@dataclass
class Question:
    id: str
    q: str
    expect: list[str] = field(default_factory=list)
    answer_contains: list[str] = field(default_factory=list)
    unanswerable: bool = False
    source: str | None = None
    env: str | None = None


def load_questions(path: Path) -> list[Question]:
    raw = yaml.safe_load(path.read_text()) or []
    return [Question(**item) for item in raw]


def _is_expected(h: Hit, expect: list[str]) -> str | None:
    full = f"{h.source}/{h.path}"
    for e in expect:
        if full == e or h.path == e or full.endswith("/" + e):
            return e
    return None


def retrieval_row(q: Question, hits: list[Hit], k: int) -> dict:
    first = None
    found: set[str] = set()
    for rank, h in enumerate(hits[:k], 1):
        e = _is_expected(h, q.expect)
        if e:
            found.add(e)
            first = first or rank
    return {
        "id": q.id,
        "rank": first,
        "recall": (len(found) / len(q.expect)) if q.expect else None,
        "top": [h.cite for h in hits[:k]],
    }


def summarise(rows: list[dict], k: int) -> dict:
    scored = [r for r in rows if r["recall"] is not None]
    n = len(scored) or 1
    return {
        "questions": len(scored),
        "hit@1": sum(1 for r in scored if r["rank"] == 1) / n,
        f"hit@{min(5, k)}": sum(1 for r in scored if r["rank"] and r["rank"] <= 5) / n,
        f"recall@{k}": sum(r["recall"] for r in scored) / n,
        "mrr": sum(1 / r["rank"] for r in scored if r["rank"]) / n,
    }


def run(
    store,
    questions: list[Question],
    embedder,
    modes: list[str],
    k: int,
    chat=None,
    out_dir: Path | None = None,
    label: str = "run",
    log=print,
    use_context: bool = True,
    plain: bool = False,
) -> dict:
    """use_context=False answers without retrieval (the no-RAG baseline; plain=True also drops the system
    prompt). Retrieval is still scored."""
    report: dict = {"label": label, "k": k, "rag": use_context, "plain": plain, "retrieval": {}, "answers": []}
    for mode in modes:
        rows = [
            retrieval_row(q, search(store, q.q, k, mode, embedder, q.source, q.env), k) for q in questions
        ]
        report["retrieval"][mode] = {"summary": summarise(rows, k), "rows": rows}

    if chat is not None:
        best = "hybrid" if "hybrid" in modes else modes[0]
        for i, q in enumerate(questions, 1):
            t0 = time.monotonic()
            if use_context:
                hits = search(store, q.q, k, best, embedder, q.source, q.env)
                a = run_answer(q.q, hits, chat)
            else:
                a = answer_without_context(q.q, chat, plain=plain)
            secs = time.monotonic() - t0
            grounded = (
                any(_is_expected(a.sources[n - 1], q.expect) for n in a.cited) if q.expect and use_context else None
            )
            low = a.text.lower()
            contains = (
                all(any(alt.lower() in low for alt in item.split("|")) for item in q.answer_contains)
                if q.answer_contains else None
            )
            empty = not (a.chat and a.chat.content)
            correct_refusal = False if empty else (a.not_found if q.unanswerable else not a.not_found)
            toks = a.chat.completion_tokens if a.chat else None
            row = {
                "id": q.id,
                "answer": a.text,
                "not_found": a.not_found,
                "refusal_ok": correct_refusal,
                "contains_ok": contains,
                "grounded": grounded,
                "cited": a.cited,
                "invalid_citations": a.invalid_citations,
                "seconds": round(secs, 1),
                "completion_tokens": toks,
                "tok_per_s": round(toks / secs, 1) if toks and secs else None,
                "reasoning_chars": len(a.chat.reasoning) if a.chat else 0,
                "notes": a.notes,
            }
            # answered an answerable question, but without the expected values: a wrong or invented answer
            row["wrong"] = bool(not q.unanswerable and not a.not_found and not empty and contains is False)
            report["answers"].append(row)
            log(f"  [{i}/{len(questions)}] {q.id}: {secs:.0f}s, refusal_ok={correct_refusal}, contains_ok={contains}, grounded={grounded}")
        rows = report["answers"]

        def rate(key):
            vals = [r[key] for r in rows if r[key] is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        report["answer_summary"] = {
            "refusal_ok": rate("refusal_ok"),
            "contains_ok": rate("contains_ok"),
            "grounded": rate("grounded"),
            "wrong_answers": sum(1 for r in rows if r["wrong"]),
            "invalid_citation_answers": sum(1 for r in rows if r["invalid_citations"]),
            "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else None,
            "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1) if rows else None,
            "hit_max_tokens": sum(1 for r in rows if r["notes"]),
        }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}.json"
        path.write_text(json.dumps(report, indent=2, default=str))
        report["written_to"] = str(path)
    return report


__all__ = ["Question", "load_questions", "run", "summarise", "retrieval_row", "asdict"]
