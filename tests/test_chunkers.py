from irag.chunkers import MAX_LINES, chunk_file, chunk_markdown, chunk_python, chunk_terraform, chunk_yaml


def test_markdown_splits_by_heading_and_ignores_headings_in_fences():
    text = "intro\n# Top\nbody\n```\n# not a heading\n```\n## Sub\nmore\n"
    chunks = chunk_markdown("a.md", text)
    assert [(c.start, c.end, c.symbol) for c in chunks] == [
        (1, 1, ""),
        (2, 6, "Top"),
        (7, 8, "Top > Sub"),
    ]


def test_markdown_breadcrumb_pops_to_sibling():
    chunks = chunk_markdown("a.md", "# A\n## B\nx\n## C\ny\n")
    assert [c.symbol for c in chunks] == ["A", "A > B", "A > C"]


def test_terraform_blocks_get_addresses_and_keep_their_comment():
    text = (
        "# the dead-letter queue\n"
        'resource "aws_sqs_queue" "dlq" {\n'
        '  name = "${var.name}-dlq"\n'
        "}\n"
        "\n"
        'module "jobs" {\n'
        '  source = "./q"\n'
        "  tags = { a = \"}\" }\n"
        "}\n"
        'variable "name" {\n'
        "  type = string\n"
        "}\n"
    )
    chunks = chunk_terraform("main.tf", text)
    assert [(c.symbol, c.start, c.end) for c in chunks] == [
        ("aws_sqs_queue.dlq", 1, 4),
        ("module.jobs", 6, 9),
        ("var.name", 10, 12),
    ]


def test_terraform_heredoc_braces_do_not_end_the_block():
    text = 'resource "x" "y" {\n  policy = <<EOF\n}\n}}\nEOF\n}\noutput "o" {\n  value = 1\n}\n'
    chunks = chunk_terraform("p.tf", text)
    assert [(c.symbol, c.start, c.end) for c in chunks] == [("x.y", 1, 6), ("output.o", 7, 9)]


def test_python_top_level_defs_and_module_code():
    text = "import os\nX = 1\n\n\n@dec\ndef f():\n    return 1\n\n\nclass C:\n    pass\nprint(1)\n"
    chunks = chunk_python("m.py", text)
    assert [(c.symbol, c.start, c.end) for c in chunks] == [
        ("module", 1, 4),
        ("f", 5, 7),
        # lines 8-9 are blank, so no chunk
        ("C", 10, 11),
        ("module", 12, 12),
    ]


def test_python_syntax_error_falls_back_to_windows():
    chunks = chunk_python("bad.py", "def (:\n  x\n")
    assert len(chunks) == 1 and chunks[0].start == 1


def test_yaml_documents_with_kind_and_name():
    text = "apiVersion: v1\nkind: Service\nmetadata:\n  name: api\n---\nkind: Deployment\nmetadata:\n  labels: {}\n  name: worker\n"
    chunks = chunk_yaml("k.yaml", text)
    assert [(c.symbol, c.start, c.end) for c in chunks] == [("Service/api", 1, 4), ("Deployment/worker", 6, 9)]


def test_yaml_leading_and_trailing_separators():
    chunks = chunk_yaml("k.yaml", "---\nkind: A\n---\n")
    assert [(c.symbol, c.start, c.end) for c in chunks] == [("A", 2, 2)]


def test_long_structural_chunk_is_windowed_with_correct_lines():
    body = "\n".join(f"line {i}" for i in range(1, 300))
    chunks = chunk_file("long.md", "# H\n" + body)
    assert len(chunks) > 1
    assert chunks[0].start == 1
    assert all(c.end - c.start + 1 <= MAX_LINES for c in chunks)
    assert chunks[-1].end == 300


def test_line_numbers_match_text():
    text = open(__file__).read()
    lines = text.splitlines()
    for c in chunk_file("t.py", text):
        assert c.text == "\n".join(lines[c.start - 1 : c.end])


def test_terraform_never_drops_lines():
    text = 'resource "a" "b" { # note\n  x = 1\n}\nvariable "v" {}\nremoved {\n  from = a.b\n}\nlocals { y = 2 }\n'
    chunks = chunk_terraform("m.tf", text)
    assert [(c.symbol, c.start, c.end) for c in chunks] == [
        ("a.b", 1, 3),
        ("var.v", 4, 4),
        ("removed", 5, 7),
        ("locals", 8, 8),
    ]


def test_terraform_braces_in_comments_do_not_count():
    text = (
        'resource "a" "one" {\n  /* old { */\n  x = 1\n}\n'
        'resource "a" "two" {\n#  tags = {\n  y = 2\n}\n'
        'resource "a" "three" {\n  p = <<eof1\n{\neof1\n}\n'
        'resource "a" "four" {\n}\n'
    )
    assert [c.symbol for c in chunk_terraform("m.tf", text)] == ["a.one", "a.two", "a.three", "a.four"]


def test_form_feed_does_not_shift_lines():
    text = "import os\n\x0c\ndef f():\n    return 1\n"
    f = [c for c in chunk_python("m.py", text) if c.symbol == "f"][0]
    assert (f.start, f.end) == (3, 4) and f.text.startswith("def f")


def test_bom_python_still_parses():
    chunks = chunk_python("m.py", "\ufeffdef f():\n    return 1\n")
    assert [c.symbol for c in chunks] == ["f"]


def test_yaml_indented_separator_inside_block_scalar_is_not_a_document_break():
    text = "kind: ConfigMap\nmetadata:\n  name: c\ndata:\n  x: |\n    a\n    ---\n    b\n--- # next\nkind: Secret\n"
    chunks = chunk_yaml("k.yaml", text)
    assert [(c.symbol, c.start, c.end) for c in chunks] == [("ConfigMap/c", 1, 8), ("Secret", 10, 10)]


def test_yaml_name_is_metadata_name_not_a_label():
    text = "kind: Deployment\nmetadata:\n  labels:\n    name: wronglabel\n  name: right\n"
    assert chunk_yaml("k.yaml", text)[0].symbol == "Deployment/right"


def test_markdown_tilde_inside_backtick_fence():
    text = "```\n~~~\n# not a heading\n```\n# Real\n"
    assert [c.symbol for c in chunk_markdown("a.md", text)] == ["", "Real"]
