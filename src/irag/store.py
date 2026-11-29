"""The index: one SQLite file holding chunks, an FTS5 keyword index and the embeddings.

Embeddings are cached by (model, sha256 of the chunk text), so re-indexing after a
small change only embeds the chunks that changed.
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunkers import Chunk, chunk_file
from .config import ALWAYS_EXCLUDE, Config, Source

MAX_FILE_BYTES = 400_000
EMBED_CHARS = 6000  # truncate very long chunks before embedding

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  source TEXT NOT NULL,
  path TEXT NOT NULL,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  kind TEXT NOT NULL,
  symbol TEXT NOT NULL,
  env TEXT NOT NULL,
  text TEXT NOT NULL,
  terms TEXT NOT NULL,
  sha TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  path, symbol, text, terms, content='chunks', content_rowid='id', tokenize='unicode61'
);
CREATE TABLE IF NOT EXISTS embed_cache (
  model TEXT NOT NULL,
  sha TEXT NOT NULL,
  vec BLOB NOT NULL,
  PRIMARY KEY (model, sha)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
SCHEMA_VERSION = "2"

_CAMEL = re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]*)+\b|\b(?:[A-Z][a-z0-9]+){2,}\b")


def split_identifiers(text: str) -> str:
    """'maxReplicaCount ScaledObject' -> 'max replica count scaled object', so keyword search
    matches the words inside camelCase names (Kubernetes YAML, JSON, JS). snake_case needs
    nothing: the FTS tokenizer already splits on underscores."""
    words = []
    for ident in set(_CAMEL.findall(text)):
        words.append(" ".join(w.lower() for w in re.findall(r"[A-Z]?[a-z0-9]+", ident)))
    return " ".join(sorted(words))

_ENV_WORDS = {"dev": "dev", "development": "dev", "staging": "staging", "stage": "staging",
              "prod": "prod", "production": "prod"}


class EmbedderLike(Protocol):
    model: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


@dataclass
class Hit:
    id: int
    source: str
    path: str
    start: int
    end: int
    kind: str
    symbol: str
    env: str
    text: str
    score: float = 0.0

    @property
    def cite(self) -> str:
        return f"{self.source}:{self.path}:{self.start}-{self.end}"


def env_of(path: str) -> str:
    for part in re.split(r"[/_.\-]", path.lower()):
        if part in _ENV_WORDS:
            return _ENV_WORDS[part]
    return ""


def _matches(rel: str, patterns: list[str], ignore_case: bool = False) -> bool:
    # fnmatch's ** is just *, so also try each pattern without its leading **/
    if ignore_case:
        rel, patterns = rel.lower(), [p.lower() for p in patterns]
    for p in patterns:
        if fnmatch.fnmatchcase(rel, p) or (p.startswith("**/") and fnmatch.fnmatchcase(rel, p[3:])):
            return True
    return False


def _git_tracked(root: Path) -> list[Path] | None:
    """Files git tracks under root, or None when root is not inside a git work tree.

    Following git rather than the filesystem respects .gitignore, so virtualenvs, build output,
    node_modules and nested worktrees (other checkouts of the same repo) are never indexed."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--", "."],
            capture_output=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return sorted(root / p for p in out.decode("utf-8", "surrogateescape").split("\0") if p)


def iter_files(src: Source):
    root = src.path
    if not root.is_dir():
        raise FileNotFoundError(f"source {src.name!r}: {root} is not a directory")
    real_root = root.resolve()
    tracked = _git_tracked(root) if src.git else None
    for f in tracked if tracked is not None else sorted(root.rglob("*")):
        if not f.is_file():
            continue  # deleted in the work tree, a directory, or a submodule
        if f.is_symlink() and not f.resolve().is_relative_to(real_root):
            continue  # a link out of the repo could pull in anything
        rel = f.relative_to(root).as_posix()
        if _matches(rel, ALWAYS_EXCLUDE, ignore_case=True) or _matches(rel, src.exclude):
            continue
        if not _matches(rel, src.include):
            continue
        if f.stat().st_size > MAX_FILE_BYTES:
            continue
        yield rel, f


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def embed_input(source: str, path: str, symbol: str, text: str) -> str:
    """What gets embedded (and hashed for the cache): a location header, then the text."""
    header = f"{source}/{path}" + (f" :: {symbol}" if symbol else "")
    return f"{header}\n{text[:EMBED_CHARS]}"


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self._migrate()
        self.db.executescript(SCHEMA)
        self._vec_cache: tuple[np.ndarray, np.ndarray] | None = None

    def _migrate(self) -> None:
        """Chunks are cheap to rebuild, so an old layout is dropped; the embedding cache is kept."""
        try:
            row = self.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        except sqlite3.OperationalError:
            row = None
        if row and row[0] == SCHEMA_VERSION:
            return
        self.db.executescript("DROP TABLE IF EXISTS chunks_fts; DROP TABLE IF EXISTS chunks;")
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
        self.db.commit()

    # ---- build -------------------------------------------------------------

    def rebuild(self, cfg: Config, embedder: EmbedderLike | None, log=print) -> dict:
        db = self.db
        db.execute("DELETE FROM chunks")
        db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('delete-all')")
        n_files = 0
        rows = []
        for src in cfg.sources:
            for rel, f in iter_files(src):
                try:
                    text = f.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                n_files += 1
                for c in chunk_file(rel, text):
                    rows.append((src.name, c, _sha(embed_input(src.name, c.path, c.symbol, c.text))))
        db.executemany(
            "INSERT INTO chunks(source, path, start_line, end_line, kind, symbol, env, text, terms, sha)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                (s, c.path, c.start, c.end, c.kind, c.symbol, env_of(c.path), c.text,
                 split_identifiers(c.symbol + "\n" + c.text), h)
                for s, c, h in rows
            ],
        )
        db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        embedded = 0
        if embedder is not None:
            embedded = self._embed_missing(embedder, log)
            db.execute("INSERT OR REPLACE INTO meta VALUES ('embed_model', ?)", (embedder.model,))
        else:
            db.execute("DELETE FROM meta WHERE key = 'embed_model'")
        db.commit()
        self._vec_cache = None
        return {"files": n_files, "chunks": len(rows), "newly_embedded": embedded}

    def _embed_missing(self, embedder: EmbedderLike, log) -> int:
        todo = self.db.execute(
            "SELECT DISTINCT c.sha, c.source, c.path, c.symbol, c.text FROM chunks c"
            " LEFT JOIN embed_cache e ON e.sha = c.sha AND e.model = ? WHERE e.sha IS NULL",
            (embedder.model,),
        ).fetchall()
        step = 64
        for i in range(0, len(todo), step):
            part = todo[i : i + step]
            texts = [embed_input(src, path, sym, text) for _, src, path, sym, text in part]
            vecs = embedder.embed(texts)
            self.db.executemany(
                "INSERT OR REPLACE INTO embed_cache VALUES (?,?,?)",
                [(embedder.model, sha, v.astype(np.float32).tobytes()) for (sha, *_), v in zip(part, vecs)],
            )
            self.db.commit()
            log(f"  embedded {min(i + step, len(todo))}/{len(todo)}")
        return len(todo)

    # ---- query -------------------------------------------------------------

    def embed_model(self) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
        return row[0] if row else None

    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def get(self, ids: list[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        rows = self.db.execute(
            f"SELECT id, source, path, start_line, end_line, kind, symbol, env, text FROM chunks WHERE id IN ({q})",
            ids,
        ).fetchall()
        return {r[0]: Hit(*r) for r in rows}

    def keyword(self, query: str, limit: int = 50, where: str = "", params: tuple = ()) -> list[tuple[int, float]]:
        fts = fts_query(query)
        if not fts:
            return []
        sql = (
            "SELECT c.id, bm25(chunks_fts, 4.0, 3.0, 1.0, 1.0) AS s FROM chunks_fts"
            " JOIN chunks c ON c.id = chunks_fts.rowid"
            f" WHERE chunks_fts MATCH ? {where} ORDER BY s LIMIT ?"
        )
        rows = self.db.execute(sql, (fts, *params, limit)).fetchall()
        return [(i, -s) for i, s in rows]  # bm25: lower is better

    def vectors(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        if self._vec_cache is None:
            rows = self.db.execute(
                "SELECT c.id, e.vec FROM chunks c JOIN embed_cache e ON e.sha = c.sha AND e.model = ?",
                (model,),
            ).fetchall()
            if not rows:
                self._vec_cache = (np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.float32))
            else:
                ids = np.array([r[0] for r in rows], dtype=np.int64)
                mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
                self._vec_cache = (ids, mat)
        return self._vec_cache

    def vector(self, qvec: np.ndarray, model: str, limit: int = 50, allowed: set[int] | None = None):
        ids, mat = self.vectors(model)
        if len(ids) == 0:
            return []
        sims = mat @ qvec
        order = np.argsort(-sims)
        out = []
        for k in order:
            cid = int(ids[k])
            if allowed is not None and cid not in allowed:
                continue
            out.append((cid, float(sims[k])))
            if len(out) >= limit:
                break
        return out

    def filtered_ids(self, where: str, params: tuple) -> set[int] | None:
        if not where:
            return None
        rows = self.db.execute(f"SELECT c.id FROM chunks c WHERE 1=1 {where}", params).fetchall()
        return {r[0] for r in rows}


_STOP = set(
    "a an and are as at be by can do does for from how i if in is it me my of on or should "
    "that the this to was we what when where which who why will with you your".split()
)


def fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 OR-query. Identifiers like foo_bar also add a phrase."""
    terms: list[str] = []
    for tok in re.findall(r"\w+", query):
        parts = [p.lower() for piece in tok.split("_") for p in re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", piece)]
        whole = tok.lower()
        if "_" not in whole and whole not in _STOP and len(whole) > 1:
            terms.append(f'"{whole}"')  # the tokenizer indexes EC2, IPv6, maxReplicaCount whole
        if len(parts) > 1:
            terms.append('"' + " ".join(parts) + '"')
        for p in parts:
            if p not in _STOP and len(p) > 1:
                terms.append(f'"{p}"')
    seen: list[str] = []
    for t in terms:
        if t not in seen:
            seen.append(t)
    return " OR ".join(seen)
