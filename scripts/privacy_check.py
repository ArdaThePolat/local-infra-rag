#!/usr/bin/env python3
"""Refuse to commit anything that would leak private information.

Checks the staged files (default) or every tracked file (--all) for:
  1. files that must never be committed (private config, indexes, models);
  2. terms from .denylist (gitignored, one case-insensitive regex per line; # comments);
  3. secret-shaped strings (cloud keys, tokens, private keys);
  4. absolute home-directory paths (/Users/<name>/..., /home/<name>/...), which leak a username.
Runs gitleaks too when it is installed.

Install as a hook: git config core.hooksPath hooks
Stdlib only, so it runs before any dependency is installed.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Matched case-insensitively against the file name and the full path.
FORBIDDEN_FILES = [
    "sources.local.yaml",
    "*.local.yaml",
    ".denylist",
    "*.db",
    "*.db-*",
    "*.sqlite",
    "*.sqlite3",
    "*.sqlite-*",
    "*.gguf",
    ".env",
    ".env.*",
    "*.tfvars",
    "*.tfvars.json",
    "*.tfstate",
    "*.tfstate.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "*kubeconfig*",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "results/*",
]
# Templates with placeholder values are fine to publish.
ALLOWED_FILES = [".env.example", ".env.sample", ".env.template"]

SECRET_PATTERNS = {
    "AWS access key id": r"\b(AKIA|ASIA)[0-9A-Z]{16}\b",
    "AWS secret key assignment": r"(?i)aws_secret_access_key\s*[=:]\s*\S{20,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "GitHub token": r"\b(ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}\b",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b",
    "Google API key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "OpenAI-style key": r"\bsk-[A-Za-z0-9_\-]{32,}\b",
    "JWT": r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b",
    "generic secret assignment": r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[=:]\s*['\"][^'\"\s]{12,}['\"]",
}

HOME_PATH = (
    r"(?i)(/Users/|/home/|[A-Z]:\\Users\\)(?!<|\$|\{|%|USER\b|you\b|me\b|runner\b|name\b)[A-Za-z0-9._-]+"
    r"|(?<![\w.~])/root/"  # privacy-check: allow
)

# A line that intentionally contains a secret-shaped example (this file's tests) can opt out of
# the secret and home-path checks with this marker. It never skips the denylist.
ALLOW_MARKER = "privacy-check: allow"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def files_to_check(all_files: bool) -> list[str]:
    if all_files:
        out = git("ls-files", "-z")
    else:
        out = git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z")
    return [f for f in out.split("\0") if f]


def staged_text(path: str, all_files: bool) -> str | None:
    try:
        if all_files:
            data = (ROOT / path).read_bytes()
        else:
            data = subprocess.run(["git", "show", f":{path}"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    # Binary files are scanned too: an embedded name in a database or archive still leaks.
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8", errors="replace").replace("\0", "\n")


def load_denylist(path: Path) -> list[re.Pattern]:
    pats = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#"):
            try:
                pats.append(re.compile(line, re.I))
            except re.error as e:
                raise SystemExit(f"privacy-check: {path.name}:{n}: bad regex {line!r}: {e}")
    return pats


def check(files: list[str], read, denylist: list[re.Pattern]) -> list[str]:
    problems = []
    secrets = {name: re.compile(p) for name, p in SECRET_PATTERNS.items()}
    home = re.compile(HOME_PATH)
    for f in files:
        name, low = Path(f).name.lower(), f.lower()
        if name not in ALLOWED_FILES and any(
            fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(low, p) for p in FORBIDDEN_FILES
        ):
            problems.append(f"{f}: this file must never be committed")
            continue
        for pat in denylist:  # the path itself can leak a name
            if pat.search(f):
                problems.append(f"{f}: path matches denylist term /{pat.pattern}/")
        text = read(f)
        if text is None:
            continue
        # Also check with line breaks and separators removed, so a term split across lines or
        # written as acme-corp / acme_corp / acme.corp is still caught.
        squashed = re.sub(r"[\s\-_.]+", "", text)
        for pat in denylist:
            if pat.search(squashed) and not pat.search(text):
                problems.append(f"{f}: denylist term /{pat.pattern}/ appears with separators or across lines")
        for n, line in enumerate(text.splitlines(), 1):
            for pat in denylist:
                if pat.search(line):
                    problems.append(f"{f}:{n}: denylist term /{pat.pattern}/")
            if ALLOW_MARKER in line:
                continue
            for label, pat in secrets.items():
                if pat.search(line):
                    problems.append(f"{f}:{n}: looks like a {label}")
            if home.search(line):
                problems.append(f"{f}:{n}: absolute home path (leaks a username); use ~ or a relative path")
    return problems


def run_gitleaks(all_files: bool) -> list[str]:
    if not shutil.which("gitleaks"):
        return []
    cmd = ["gitleaks", "git", "--no-banner", "--redact"] if all_files else ["gitleaks", "git", "--staged", "--no-banner", "--redact"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return [] if r.returncode == 0 else [f"gitleaks found leaks:\n{r.stdout}{r.stderr}"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="check every tracked file, not just staged ones")
    ap.add_argument("--denylist", default=str(ROOT / ".denylist"))
    ap.add_argument("--no-denylist", action="store_true",
                    help="run without a denylist (CI, where the private list does not exist)")
    args = ap.parse_args()

    denylist_path = Path(args.denylist)
    if not denylist_path.exists() and not args.no_denylist:
        print(f"privacy-check: no {denylist_path.name}. Copy .denylist.example to .denylist and list your "
              "private terms (or pass --no-denylist on purpose).", file=sys.stderr)
        return 1
    denylist = load_denylist(denylist_path) if denylist_path.exists() else []
    files = files_to_check(args.all)
    problems = check(files, lambda f: staged_text(f, args.all), denylist)
    problems += run_gitleaks(args.all)
    if problems:
        print("privacy-check: refusing to commit:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    print(f"privacy-check: {len(files)} files clean ({len(denylist)} denylist terms"
          + (", gitleaks" if shutil.which("gitleaks") else ", gitleaks not installed") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
