"""Hybrid retrieval: BM25 keyword search + embedding search, merged with reciprocal rank fusion.

Keyword search finds exact identifiers (`aws_sqs_queue`, `max_receive_count`) that
embeddings blur; embeddings find paraphrases ("how long do we keep uploads") that
keywords miss. RRF needs no score calibration between the two.
"""

from __future__ import annotations

from typing import Literal

from .store import Hit, Store

Mode = Literal["hybrid", "keyword", "vector"]
RRF_K = 60
KEEP_TOP = 2  # each retriever's best hits always survive fusion


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def fuse(rankings: list[list[int]], k: int, keep_top: int = KEEP_TOP) -> list[tuple[int, float]]:
    """RRF, but each ranking's first `keep_top` hits are guaranteed a place in the top k.

    Plain RRF lets chunks that rank 3rd-6th in both lists push out a chunk that is 1st in only one
    (1/61 < 1/63 + 1/64). An exact keyword hit on a rare name is often exactly that chunk."""
    fused = rrf(rankings)
    if len(rankings) < 2:
        return fused[:k]
    score = dict(fused)
    must = []
    for r in rankings:
        for cid in r[:keep_top]:
            if cid not in must:
                must.append(cid)
    top = [cid for cid, _ in fused[:k]]
    for cid in must:
        if cid not in top:
            # replace the weakest chunk that is not itself guaranteed
            for i in range(len(top) - 1, -1, -1):
                if top[i] not in must:
                    top[i] = cid
                    break
    top.sort(key=lambda c: -score[c])
    return [(c, score[c]) for c in top]


def _where(source: str | None, env: str | None) -> tuple[str, tuple]:
    clauses, params = [], []
    if source:
        clauses.append("c.source = ?")
        params.append(source)
    if env:
        # Chunks with no env in their path apply everywhere, so keep them.
        clauses.append("(c.env = ? OR c.env = '')")
        params.append(env)
    return "".join(f" AND {c}" for c in clauses), tuple(params)


def search(
    store: Store,
    query: str,
    k: int = 8,
    mode: Mode = "hybrid",
    embedder=None,
    source: str | None = None,
    env: str | None = None,
    pool: int = 50,
) -> list[Hit]:
    where, params = _where(source, env)
    rankings: list[list[int]] = []
    if mode in ("hybrid", "keyword"):
        rankings.append([cid for cid, _ in store.keyword(query, pool, where, params)])
    if mode in ("hybrid", "vector"):
        model = store.embed_model()
        if embedder is None or model is None:
            if mode == "vector":
                raise RuntimeError("vector search needs an index built with embeddings and a running embed server")
        else:
            if model != embedder.model:
                raise RuntimeError(f"index was embedded with {model!r} but config says {embedder.model!r}; re-run `irag index`")
            qvec = embedder.embed_query(query)
            allowed = store.filtered_ids(where, params)
            rankings.append([cid for cid, _ in store.vector(qvec, model, pool, allowed)])
    fused = fuse(rankings, k)
    hits = store.get([cid for cid, _ in fused])
    out = []
    for cid, score in fused:
        h = hits[cid]
        h.score = score
        out.append(h)
    return out
