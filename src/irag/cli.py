"""irag: index, search, ask, eval."""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path

from .config import find_config, load_config


def _setup(args):
    cfg = load_config(find_config(args.config))
    if args.llm_url:
        cfg.llm.base_url = args.llm_url
    if args.llm_model:
        cfg.llm.model = args.llm_model
    if args.no_embed:
        cfg.embed.enabled = False
    from .store import Store

    return cfg, Store(cfg.index_path)


def _embedder(cfg):
    if not cfg.embed.enabled:
        return None
    from .llm import Embedder

    return Embedder(cfg.embed)


def cmd_index(args):
    cfg, store = _setup(args)
    print(f"config: {cfg.path}\nindex:  {cfg.index_path}")
    for s in cfg.sources:
        print(f"source: {s.name} -> {s.path}")
    stats = store.rebuild(cfg, _embedder(cfg))
    print(f"indexed {stats['files']} files into {stats['chunks']} chunks; embedded {stats['newly_embedded']} new chunks")


def _print_hits(hits, show_text: bool):
    for n, h in enumerate(hits, 1):
        sym = f"  ({h.symbol})" if h.symbol else ""
        print(f"[{n}] {h.cite}{sym}  score={h.score:.4f}")
        if show_text:
            print(textwrap.indent(h.text[:600].rstrip(), "    "))


def cmd_search(args):
    cfg, store = _setup(args)
    from .search import search

    hits = search(store, args.query, args.k, args.mode, _embedder(cfg), args.source, args.env)
    _print_hits(hits, args.show)


def cmd_ask(args):
    cfg, store = _setup(args)
    from .answer import answer
    from .llm import ChatModel
    from .search import search

    if args.no_rag:
        from .answer import answer_without_context

        a = answer_without_context(args.question, ChatModel(cfg.llm), plain=args.no_rag == "plain")
    else:
        hits = search(store, args.question, args.k, args.mode, _embedder(cfg), args.source, args.env)
        a = answer(args.question, hits, ChatModel(cfg.llm))
    if args.reasoning and a.chat and a.chat.reasoning:
        print("--- reasoning ---\n" + a.chat.reasoning + "\n--- answer ---")
    print(a.text)
    if a.sources:
        print("\nSources:")
    for n, h in enumerate(a.sources, 1):
        mark = "*" if n in a.cited else " "
        print(f" {mark}[{n}] {h.cite}" + (f"  ({h.symbol})" if h.symbol else ""))
    if a.invalid_citations:
        print(f"warning: the answer cites excerpts that do not exist: {a.invalid_citations}")
    for note in a.notes:
        print(f"note: {note}")
    if a.chat:
        toks = a.chat.completion_tokens
        rate = f", {toks / a.chat.seconds:.1f} tok/s" if toks else ""
        print(f"({a.chat.seconds:.1f}s, {toks} tokens{rate}, {a.excerpts_used} excerpts, {a.prompt_chars} prompt chars)")


def cmd_eval(args):
    cfg, store = _setup(args)
    from .evaluate import load_questions, run

    chat = None
    if args.answer:
        from .llm import ChatModel

        chat = ChatModel(cfg.llm)
    modes = ["keyword"] + (["vector", "hybrid"] if cfg.embed.enabled else [])
    report = run(
        store,
        load_questions(Path(args.questions)),
        _embedder(cfg),
        modes,
        args.k,
        chat=chat,
        out_dir=Path(args.out).expanduser() if args.out else cfg.index_path.parent / "results",
        label=re.sub(r"[^A-Za-z0-9._-]", "_", args.label or cfg.llm.model + (f"-norag-{args.no_rag}" if args.no_rag else "")).strip("."),
        use_context=not args.no_rag,
        plain=args.no_rag == "plain",
    )
    print(f"\nRetrieval over {Path(args.questions).name} (k={args.k}):")
    keys = list(next(iter(report["retrieval"].values()))["summary"].keys())
    print("  " + "mode".ljust(9) + "".join(k.rjust(11) for k in keys))
    for mode, r in report["retrieval"].items():
        s = r["summary"]
        print("  " + mode.ljust(9) + "".join(
            (f"{s[k]:.2f}" if isinstance(s[k], float) else str(s[k])).rjust(11) for k in keys
        ))
    misses = [row["id"] for row in report["retrieval"][modes[-1]]["rows"] if row["recall"] is not None and not row["rank"]]
    if misses:
        print(f"  {modes[-1]} misses: {', '.join(misses)}")
    if "answer_summary" in report:
        print("\nAnswers:")
        for k, v in report["answer_summary"].items():
            print(f"  {k}: {v}")
    print(f"\nfull report: {report.get('written_to')}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="irag", description="Local RAG over code and infra repos.")
    p.add_argument("--config", help="config file (default: ./sources.local.yaml, else ./sources.example.yaml)")
    p.add_argument("--llm-url", help="override llm.base_url, e.g. http://127.0.0.1:11434/v1 for Ollama")
    p.add_argument("--llm-model", help="override llm.model")
    p.add_argument("--no-embed", action="store_true", help="keyword search only; no embedding server needed")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="(re)build the index from the configured sources")
    s.set_defaults(fn=cmd_index)

    def add_search_args(sp):
        sp.add_argument("-k", type=int, default=8)
        sp.add_argument("--mode", choices=["hybrid", "keyword", "vector"], default="hybrid")
        sp.add_argument("--source", help="only this source")
        sp.add_argument("--env", choices=["dev", "staging", "prod"], help="only this env (plus env-less files)")

    s = sub.add_parser("search", help="show what retrieval returns, without the LLM")
    s.add_argument("query")
    s.add_argument("--show", action="store_true", help="print chunk text")
    add_search_args(s)
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("ask", help="answer a question with citations")
    s.add_argument("question")
    s.add_argument("--reasoning", action="store_true", help="also print the model's reasoning")
    s.add_argument("--no-rag", nargs="?", const="strict", choices=["strict", "plain"],
                   help="ask the model directly, without retrieval; 'plain' also drops the system prompt")
    add_search_args(s)
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("eval", help="score retrieval (and answers with --answer) on a question set")
    s.add_argument("questions", help="YAML question file, e.g. eval/demo.yaml")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--answer", action="store_true", help="also run the LLM on every question")
    s.add_argument("--no-rag", nargs="?", const="strict", choices=["strict", "plain"],
                   help="with --answer: answer without retrieval, to compare; 'plain' also drops the system prompt")
    s.add_argument("--label", help="name for the report file (default: the model name)")
    s.add_argument("--out", help="report folder (default: results/ next to the index, outside any repo)")
    s.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    import httpx

    try:
        args.fn(args)
    except httpx.ConnectError as e:
        url = e.request.url
        print(f"error: cannot reach {url.scheme}://{url.host}:{url.port}. Is that model server running? See README, 'Start the models'.", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError, KeyError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
