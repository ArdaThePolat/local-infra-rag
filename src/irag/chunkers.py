"""Split files into chunks along their own structure.

Markdown by heading, Terraform by top-level block, Python by top-level def/class,
YAML by document. Anything else, or anything that fails to parse, falls back to
overlapping line windows. Every chunk keeps its 1-based start and end line so
answers can cite `path:line`.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

MAX_LINES = 120  # a structural chunk longer than this is split into windows
WINDOW = 60
OVERLAP = 10


@dataclass
class Chunk:
    path: str  # relative to the source root
    start: int  # 1-based, inclusive
    end: int  # 1-based, inclusive
    kind: str  # markdown | terraform | python | yaml | text
    symbol: str  # heading path, resource address, function name, k8s kind/name
    text: str


def split_lines(text: str) -> list[str]:
    """Lines as editors, git and ast count them. str.splitlines() also breaks on \f, \v,
    \x85 and \u2028, which would shift every later line number."""
    text = text.lstrip("\ufeff")
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def _windows(path: str, lines: list[str], start: int, kind: str, symbol: str) -> list[Chunk]:
    """Split lines (whose first line is `start`) into overlapping windows."""
    out = []
    i = 0
    while i < len(lines):
        part = lines[i : i + WINDOW]
        if "".join(part).strip():
            out.append(
                Chunk(path, start + i, start + i + len(part) - 1, kind, symbol, "\n".join(part))
            )
        if i + WINDOW >= len(lines):
            break
        i += WINDOW - OVERLAP
    return out


def _emit(path: str, lines: list[str], start: int, end: int, kind: str, symbol: str) -> list[Chunk]:
    """Chunk for lines[start-1:end], windowed if it is too long."""
    body = lines[start - 1 : end]
    if not "".join(body).strip():
        return []
    if len(body) > MAX_LINES:
        return _windows(path, body, start, kind, symbol)
    return [Chunk(path, start, end, kind, symbol, "\n".join(body))]


# --- Markdown ---------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def chunk_markdown(path: str, text: str) -> list[Chunk]:
    lines = split_lines(text)
    sections: list[tuple[int, str]] = []  # (start line, heading breadcrumb)
    stack: list[tuple[int, str]] = []
    fence: str | None = None
    for n, line in enumerate(lines, 1):
        f = _FENCE.match(line)
        if f and (fence is None or f.group(1) == fence):
            fence = None if fence else f.group(1)
            continue
        if fence:
            continue
        m = _HEADING.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            sections.append((n, " > ".join(t for _, t in stack)))
    if not sections or sections[0][0] != 1:
        sections.insert(0, (1, ""))
    out = []
    for i, (start, crumb) in enumerate(sections):
        end = sections[i + 1][0] - 1 if i + 1 < len(sections) else len(lines)
        out += _emit(path, lines, start, end, "markdown", crumb)
    return out


# --- Terraform --------------------------------------------------------------

_TF_BLOCK = re.compile(r'^([a-z_][a-z0-9_]*)((?:\s+"[^"]*"|\s+[A-Za-z0-9_\-]+)*)\s*\{')
_TF_LABELS = re.compile(r'"([^"]*)"')
_HEREDOC = re.compile(r"<<-?\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def _tf_symbol(block: str, rest: str) -> str:
    labels = _TF_LABELS.findall(rest)
    if block == "resource" and len(labels) >= 2:
        return f"{labels[0]}.{labels[1]}"
    if block == "data" and len(labels) >= 2:
        return f"data.{labels[0]}.{labels[1]}"
    if block in ("module", "provider") and labels:
        return f"{block}.{labels[0]}"
    if block == "variable" and labels:
        return f"var.{labels[0]}"
    if block == "output" and labels:
        return f"output.{labels[0]}"
    return block


def _strip_hcl(line: str, in_comment: bool) -> tuple[str, bool]:
    """Drop strings and comments (#, //, /* ... */ across lines). Returns code, still-in-comment."""
    out = []
    i = 0
    while i < len(line):
        if in_comment:
            end = line.find("*/", i)
            if end < 0:
                return "".join(out), True
            i, in_comment = end + 2, False
            continue
        ch = line[i]
        if ch == '"':
            m = re.match(r'"(?:\\.|[^"\\])*"', line[i:])
            i += m.end() if m else len(line)
            continue
        if ch == "#" or line.startswith("//", i):
            break
        if line.startswith("/*", i):
            in_comment, i = True, i + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out), in_comment


def chunk_terraform(path: str, text: str) -> list[Chunk]:
    lines = split_lines(text)
    blocks: list[tuple[int, int, str]] = []  # (start, end, symbol), 1-based
    pending_start = 1  # comments right above a block belong to it
    in_comment = False
    n = 0
    while n < len(lines):
        m = None if in_comment else _TF_BLOCK.match(lines[n])
        if not m:
            _, in_comment = _strip_hcl(lines[n], in_comment)
            if not lines[n].strip():
                pending_start = n + 2  # a blank line detaches earlier comments
            n += 1
            continue
        code, in_comment = _strip_hcl(lines[n], False)
        depth = code.count("{") - code.count("}")
        j = n
        heredoc = None
        while depth > 0 and j + 1 < len(lines):
            j += 1
            line = lines[j]
            if heredoc:
                if line.strip() == heredoc:
                    heredoc = None
                continue
            hd = _HEREDOC.search(line)
            if hd:
                heredoc = hd.group(1)
            code, in_comment = _strip_hcl(line, in_comment)
            depth += code.count("{") - code.count("}")
        blocks.append((min(pending_start, n + 1), j + 1, _tf_symbol(m.group(1), m.group(2))))
        n = j + 1
        pending_start = n + 1
    # Lines outside every block (stray comments, unparsed syntax) still get indexed.
    out: list[Chunk] = []
    cursor = 1
    for start, end, symbol in blocks:
        if start > cursor:
            out += _emit(path, lines, cursor, start - 1, "terraform", "")
        out += _emit(path, lines, start, end, "terraform", symbol)
        cursor = end + 1
    if cursor <= len(lines):
        out += _emit(path, lines, cursor, len(lines), "terraform", "")
    return out


# --- Python -----------------------------------------------------------------


def chunk_python(path: str, text: str) -> list[Chunk]:
    lines = split_lines(text)
    try:
        tree = ast.parse(text.lstrip("\ufeff"))
    except SyntaxError:
        return _windows(path, lines, 1, "python", "")
    defs = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    out: list[Chunk] = []
    cursor = 1
    for node in defs:
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        if start > cursor:  # module-level code between defs: imports, constants, settings
            out += _emit(path, lines, cursor, start - 1, "python", "module")
        out += _emit(path, lines, start, node.end_lineno or start, "python", node.name)
        cursor = (node.end_lineno or start) + 1
    if cursor <= len(lines):
        out += _emit(path, lines, cursor, len(lines), "python", "module")
    return out


# --- YAML -------------------------------------------------------------------

_YAML_SEP = re.compile(r"^---\s*(#.*)?$")
_KIND = re.compile(r"^kind:\s*(\S+)", re.M)
_NAME = re.compile(r"^metadata:\s*\n(?:\s+.*\n)*?  name:\s*(\S+)", re.M)  # direct child only


def chunk_yaml(path: str, text: str) -> list[Chunk]:
    lines = split_lines(text)
    seps = [i for i, line in enumerate(lines) if _YAML_SEP.match(line)]  # 0-based
    # Each document runs from the line after a separator (or line 1) up to the next one.
    starts = ([1] if not seps or seps[0] != 0 else []) + [i + 2 for i in seps]
    ends = [i for i in seps if i > 0] + [len(lines)]  # 1-based end = index of next separator
    out: list[Chunk] = []
    for start, b in zip(starts, ends):
        doc = "\n".join(lines[start - 1 : b])
        kind = _KIND.search(doc)
        name = _NAME.search(doc + "\n")
        symbol = "/".join(x.group(1) for x in (kind, name) if x)
        out += _emit(path, lines, start, b, "yaml", symbol)
    return out


# --- Dispatch ---------------------------------------------------------------


def chunk_file(path: str, text: str) -> list[Chunk]:
    lower = path.lower()
    if lower.endswith(".md"):
        return chunk_markdown(path, text)
    if lower.endswith(".tf"):
        return chunk_terraform(path, text)
    if lower.endswith(".py"):
        return chunk_python(path, text)
    if lower.endswith((".yaml", ".yml")):
        return chunk_yaml(path, text)
    return _windows(path, split_lines(text), 1, "text", "")
