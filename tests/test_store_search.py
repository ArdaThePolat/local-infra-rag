import hashlib
from pathlib import Path

import numpy as np
import pytest

from irag.config import EmbedConfig, LLMConfig, Config, Source
from irag.evaluate import Question, load_questions, run
from irag.search import fuse, rrf, search
from irag.store import Store, env_of, fts_query, iter_files, split_identifiers

DEMO = Path(__file__).resolve().parent.parent / "demo" / "corpus"
DEMO_EVAL = Path(__file__).resolve().parent.parent / "eval" / "demo.yaml"


class HashEmbedder:
    """Deterministic bag-of-words embedder so vector search runs without a model server."""

    model = "hash-test"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(256, dtype=np.float32)
        for tok in text.lower().replace("_", " ").split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, q):
        return self._vec(q)


def _cfg(tmp_path: Path, root: Path = DEMO) -> Config:
    return Config(
        path=tmp_path / "c.yaml",
        index_path=tmp_path / "i.db",
        # walk the folder, not git: the result must not depend on what is committed or staged
        sources=[Source("demo", root, git=False)],
        llm=LLMConfig(),
        embed=EmbedConfig(),
    )


@pytest.fixture
def store(tmp_path):
    cfg = _cfg(tmp_path)
    s = Store(cfg.index_path)
    s.rebuild(cfg, HashEmbedder(), log=lambda *_: None)
    return s


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert [cid for cid, _ in fused][:2] == [1, 3]


def test_fts_query_is_safe_and_keeps_identifiers():
    q = fts_query('max_receive_count? "drop table" OR (*)')
    assert '"max receive count"' in q and '"receive"' in q
    assert "(" not in q and "*" not in q
    assert fts_query("the of and") == ""


def test_env_of():
    assert env_of("infra/terraform/envs/prod/main.tf") == "prod"
    assert env_of("deploy/overlays/dev/kustomization.yaml") == "dev"
    assert env_of("api/app/main.py") == ""
    assert env_of("docs/product.md") == ""  # 'product' is not 'prod'


def test_secret_files_are_never_indexed(tmp_path):
    (tmp_path / "a.md").write_text("# ok\n")
    (tmp_path / ".env").write_text("SECRET=1\n")
    (tmp_path / "prod.tfvars").write_text("x = 1\n")
    (tmp_path / "db-credentials.yaml").write_text("pw: 1\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.md").write_text("# no\n")
    names = [rel for rel, _ in iter_files(Source("t", tmp_path))]
    assert names == ["a.md"]


def test_keyword_search_finds_exact_identifier(store):
    hits = search(store, "max_receive_count", k=3, mode="keyword")
    assert hits[0].path.startswith("infra/terraform/modules/queue/")


def test_env_filter_drops_other_env(store):
    hits = search(store, "originals expiration days lifecycle", k=10, mode="keyword", env="prod")
    assert hits and all(h.env in ("prod", "") for h in hits)
    assert any(h.path == "infra/terraform/envs/prod/main.tf" for h in hits)


def test_vector_and_hybrid_modes_run(store):
    emb = HashEmbedder()
    for mode in ("vector", "hybrid"):
        hits = search(store, "how many worker replicas in production", k=5, mode=mode, embedder=emb)
        assert len(hits) == 5


def test_embedder_mismatch_is_an_error(store):
    other = HashEmbedder()
    other.model = "other"
    with pytest.raises(RuntimeError, match="re-run"):
        search(store, "x y", mode="hybrid", embedder=other)


def test_reindex_reuses_embedding_cache(tmp_path):
    cfg = _cfg(tmp_path)
    s = Store(cfg.index_path)
    first = s.rebuild(cfg, HashEmbedder(), log=lambda *_: None)
    second = s.rebuild(cfg, HashEmbedder(), log=lambda *_: None)
    assert first["newly_embedded"] > 0 and second["newly_embedded"] == 0
    assert first["chunks"] == second["chunks"]


def test_demo_eval_file_points_at_real_files():
    for q in load_questions(DEMO_EVAL):
        for e in q.expect:
            assert (DEMO / e).is_file(), f"{q.id}: {e} does not exist"
        assert q.unanswerable == (not q.expect)


def test_eval_report_shape(store, tmp_path):
    qs = [Question(id="dlq", q="max_receive_count dead letter", expect=["infra/terraform/modules/queue/variables.tf"])]
    report = run(store, qs, HashEmbedder(), ["keyword", "hybrid"], k=5, out_dir=tmp_path, log=lambda *_: None)
    s = report["retrieval"]["keyword"]["summary"]
    assert s["questions"] == 1 and s["hit@5"] == 1.0
    assert Path(report["written_to"]).exists()


def test_camel_case_is_searchable_by_its_words(store):
    assert split_identifiers("maxReplicaCount: 3\nkind: ScaledObject") == "max replica count scaled object"
    assert '"max replica count"' in fts_query("maxReplicaCount")
    hits = search(store, "maximum replica count production", k=3, mode="keyword", env="prod")
    assert any(h.path == "deploy/k8s/overlays/prod/scaledobject-patch.yaml" for h in hits)


def test_never_index_is_case_insensitive_and_skips_outside_symlinks(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "ok.md").write_text("# ok\n")
    for name in [".ENV.yaml", "Credentials.md", "prod.tfvars.json", "my-kubeconfig.yaml"]:
        (root / name).write_text("x: 1\n")
    (root / "Secrets").mkdir()
    (root / "Secrets" / "x.yaml").write_text("x: 1\n")
    outside = tmp_path / "outside.md"
    outside.write_text("# private\n")
    (root / "link.md").symlink_to(outside)
    assert [rel for rel, _ in iter_files(Source("t", root))] == ["ok.md"]


def test_fts_query_keeps_whole_tokens_and_unicode():
    q = fts_query("EC2 IPv6 café")
    assert '"ec2"' in q and '"ipv6"' in q and '"café"' in q


def test_git_sources_index_only_tracked_files(tmp_path):
    import subprocess

    root = tmp_path / "repo"
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "docs" / "a.md").write_text("# tracked\n")
    (root / "notes.md").write_text("# untracked scratch\n")
    (root / ".venv" / "lib" / "x.py").write_text("def f(): pass\n")
    (root / ".gitignore").write_text(".venv/\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "docs/a.md", ".gitignore"], check=True)
    assert [rel for rel, _ in iter_files(Source("t", root))] == ["docs/a.md"]
    # git: false walks the folder instead, but default excludes still drop the virtualenv
    assert [rel for rel, _ in iter_files(Source("t", root, git=False))] == ["docs/a.md", "notes.md"]


def test_refusal_detection_accepts_common_wordings_only_in_the_first_sentence():
    from irag.answer import is_refusal

    assert is_refusal("I could not find this in the indexed sources.")
    assert is_refusal("The provided excerpts do not contain information about a database password.")
    assert is_refusal("The sources don't mention a CDN.")
    assert not is_refusal("Uploads are kept 7 days [1]. The excerpts do not mention a CDN.")
    assert not is_refusal("")


def test_fuse_keeps_each_rankings_top_hit():
    keyword = [100, 1, 2, 3, 4, 5]
    vector = [1, 2, 3, 4, 5, 6]
    plain = [cid for cid, _ in rrf([keyword, vector])[:4]]
    assert 100 not in plain  # the failure mode
    kept = [cid for cid, _ in fuse([keyword, vector], 4)]
    assert 100 in kept and 1 in kept and 2 in kept and len(kept) == 4
