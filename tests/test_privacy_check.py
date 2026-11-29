import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("privacy_check", ROOT / "scripts" / "privacy_check.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def _check(files: dict[str, str], deny=("\\bacme-internal\\b",)):
    return pc.check(list(files), files.get, [re.compile(d, re.I) for d in deny])


def test_clean_file_passes():
    assert _check({"src/a.py": "x = 1\n"}) == []


def test_forbidden_files_are_blocked():
    for name in ["sources.local.yaml", "eval/work.local.yaml", ".denylist", "idx.db", "m.gguf", ".env", "x.tfvars"]:
        assert _check({name: ""}), name


def test_denylist_term_in_content_and_in_path():
    assert _check({"a.md": "we run ACME-Internal clusters\n"})
    assert _check({"docs/acme-internal.md": "fine\n"})


def test_secret_shapes_are_blocked():
    samples = [
        "key = AKIA" + "ABCDEFGHIJKLMNOP",
        "-----BEGIN RSA " + "PRIVATE KEY-----",
        "token: ghp_" + "a" * 36,
        "hf_" + "b" * 34,
        'password = "' + "c" * 16 + '"',
    ]
    for s in samples:
        assert _check({"a.txt": s + "\n"}), s


def test_home_paths_are_blocked_but_placeholders_pass():
    assert _check({"a.md": "run /Users/" + "jdoe/models/x.gguf\n"})
    assert _check({"a.md": "see /home/" + "jdoe/repo\n"})
    assert _check({"a.md": "use ~/models or /Users/<you>/models or /home/runner/x\n"}) == []


def test_allow_marker_skips_secret_checks_but_never_the_denylist():
    assert _check({"a.md": "hf_" + "b" * 34 + "  # privacy-check: allow\n"}) == []
    assert _check({"a.md": "acme-internal  # privacy-check: allow\n"})


def test_forbidden_names_are_case_insensitive_and_templates_pass():
    for name in [".ENV", "Secrets.PEM", "id_rsa", "terraform.tfstate.backup", "x.tfvars.json", "my.sqlite",
                 "idx.db-wal", "kubeconfig", "results/run.json"]:
        assert _check({name: ""}), name
    assert _check({".env.example": "KEY=placeholder\n"}) == []


def test_binary_and_utf16_files_are_scanned():
    assert _check({"x.bin": "SQLite format 3\0\0acme-internal\0"})
    utf16 = "hello acme-internal".encode("utf-16").decode("utf-16")
    assert _check({"x.txt": utf16})


def test_denylist_split_across_lines_or_separators():
    deny = ("acmecorp",)
    assert _check({"a.md": "we use acme\ncorp\n"}, deny)
    assert _check({"a.md": "we use acme-corp\n"}, deny)
    assert _check({"a.md": "we use acme and corp is fine\n"}, deny) == []


def test_more_home_path_shapes():
    for s in ["C:\\Users\\" + "jdoe\\x", 'path="/home/' + 'jdoe"', "/home/" + "jdoe", "cd /ro" + "ot/x"]:
        assert _check({"a.md": s + "\n"}), s
