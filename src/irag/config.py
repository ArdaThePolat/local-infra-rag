"""Load sources.local.yaml (private, gitignored) or fall back to sources.example.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_INCLUDE = [
    "**/*.md",
    "**/*.py",
    "**/*.tf",
    "**/*.yaml",
    "**/*.yml",
    "**/*.json",
    "**/*.sh",
    "**/Makefile",
    "**/Dockerfile",
]
DEFAULT_EXCLUDE = [
    "**/node_modules/**", "**/.terraform/**", "**/.git/**",
    "**/.venv/**", "**/venv/**", "**/__pycache__/**", "**/.claude/**", "**/dist/**", "**/build/**",
]

# Never indexed, whatever the config says: files that commonly hold secrets.
# Matched case-insensitively against the path relative to the source root.
ALWAYS_EXCLUDE = [
    "**/.env",
    "**/.env.*",
    "**/*.tfvars",
    "**/*.tfvars.json",
    "**/*.tfstate",
    "**/*.tfstate.*",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.pfx",
    "**/id_rsa*",
    "**/id_ed25519*",
    "**/.npmrc",
    "**/.pypirc",
    "**/.netrc",
    "**/*secret*",
    "**/*secret*/**",
    "**/*credential*",
    "**/*kubeconfig*",
    "**/.git/**",
]


@dataclass
class Source:
    name: str
    path: Path
    include: list[str] = field(default_factory=lambda: list(DEFAULT_INCLUDE))
    exclude: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE))
    git: bool = True  # in a git repo, index only tracked files (respects .gitignore)


@dataclass
class LLMConfig:
    base_url: str = "http://127.0.0.1:8001/v1"
    model: str = "inkling-2-mini"
    max_tokens: int = 4096
    context_chars: int = 24000
    timeout_s: float = 600.0
    # Passed to the chat template, e.g. {"enable_thinking": false} for Qwen3.5 (llama-server --jinja).
    chat_template_kwargs: dict | None = None


@dataclass
class EmbedConfig:
    enabled: bool = True
    base_url: str = "http://127.0.0.1:8002/v1"
    model: str = "qwen3-embedding-0.6b"
    query_template: str = "{query}"
    batch_size: int = 16
    timeout_s: float = 120.0


@dataclass
class Config:
    path: Path
    index_path: Path
    sources: list[Source]
    llm: LLMConfig
    embed: EmbedConfig


def _expand(base: Path, value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def find_config(explicit: str | None, cwd: Path | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    cwd = cwd or Path.cwd()
    for name in ("sources.local.yaml", "sources.example.yaml"):
        candidate = cwd / name
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "No config found: pass --config, or create sources.local.yaml (copy sources.example.yaml)."
    )


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text()) or {}
    base = path.parent
    sources = []
    for s in raw.get("sources") or []:
        sources.append(
            Source(
                name=s["name"],
                path=_expand(base, s["path"]),
                include=s.get("include") or list(DEFAULT_INCLUDE),
                exclude=s.get("exclude") or list(DEFAULT_EXCLUDE),
                git=s.get("git", True),
            )
        )
    if not sources:
        raise ValueError(f"{path}: 'sources' is empty")
    index_path = _expand(base, raw.get("index_path") or f"~/.local/share/irag/{path.stem}.db")
    return Config(
        path=path,
        index_path=index_path,
        sources=sources,
        llm=LLMConfig(**(raw.get("llm") or {})),
        embed=EmbedConfig(**(raw.get("embed") or {})),
    )
