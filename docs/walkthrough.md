# Code walkthrough

This file follows one question through the code, file by file and function by function. Read it next to the
source. For the ideas behind it (what RAG is, why hybrid search, how llama.cpp works), start with
[index.html](index.html).

The package is about 1,300 lines of Python in `src/irag/`:

| file | job |
|---|---|
| `config.py` | read `sources.*.yaml` into dataclasses |
| `chunkers.py` | cut a file into chunks along its structure |
| `store.py` | the SQLite index: chunks, keyword index, embeddings |
| `llm.py` | HTTP clients for the two `llama-server` processes |
| `search.py` | keyword + vector search, fused |
| `answer.py` | build the prompt, call the model, check citations |
| `evaluate.py` | score retrieval and answers on a question set |
| `cli.py` | the `irag` command |

## 0. The two servers

Nothing in Python loads a model. Two `llama-server` processes do, and Python talks to them over HTTP.

```bash
llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf --embedding --pooling last -ub 8192 -b 8192 -c 8192 --port 8002
```

- `--embedding` turns off text generation and exposes `/v1/embeddings`.
- `--pooling last` takes the hidden state of the final token as the text's vector. Qwen3-Embedding was trained this
  way; mean pooling would give worse vectors.
- `-b`/`-ub` (batch and micro-batch) and `-c` (context) are 8192 so that a long chunk fits in one pass. A chunk
  longer than the micro-batch would be rejected.

```bash
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --jinja -ngl 99 -c 16384 --port 8001 --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0
```

- `--jinja` formats chat messages with the Jinja template stored inside the GGUF, and accepts
  `chat_template_kwargs` (used to turn thinking off).
- `-ngl 99` offloads all layers (any number above the layer count means "all") to the GPU, Metal on a Mac.
- `-c 16384` sizes the KV cache: the longest prompt plus answer the server accepts, in tokens.
- The sampling flags are server defaults. A request may override them; this project does not.

What one chat request looks like on the wire (`ChatModel.chat` in `llm.py` builds it):

```json
POST http://127.0.0.1:8001/v1/chat/completions
{
  "model": "qwen3.5-4b",
  "messages": [
    {"role": "system", "content": "You answer questions about a set of software repositories ..."},
    {"role": "user", "content": "Excerpts:\n\n[1] demo:infra/...\n```\n...\n```\n\nQuestion: ..."}
  ],
  "max_tokens": 2048,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

and the parts of the reply that are read:

```json
{
  "choices": [{"message": {"content": "A job is received 5 times ... [1]."}, "finish_reason": "stop"}],
  "usage": {"completion_tokens": 31}
}
```

Inside the server, per request: the template turns the messages into one token sequence; prefill runs all prompt
tokens through the model in parallel and fills the KV cache; decode then produces one token per step (a pass over
all weights, sample one token from the probabilities, append it), until an end-of-turn token or `max_tokens`.

## 1. `config.py`: what to index

- `DEFAULT_INCLUDE` / `DEFAULT_EXCLUDE`: glob lists used when a source sets none. Excludes cover `node_modules`,
  `.terraform`, virtualenvs and build folders.
- `ALWAYS_EXCLUDE`: files that commonly hold secrets (`.env*`, `*.tfvars*`, `*.tfstate*`, keys, `*secret*`,
  `*credential*`, `*kubeconfig*`). `store.iter_files` applies it case-insensitively, after the source's own rules,
  so no config can switch it off.
- `Source`, `LLMConfig`, `EmbedConfig`, `Config`: plain dataclasses mirroring the YAML.
  `LLMConfig.context_chars` is the prompt budget for excerpts; `EmbedConfig.query_template` is the instruction put
  in front of questions (not chunks) before embedding.
- `find_config`: an explicit `--config` wins, else `sources.local.yaml` (your private one), else
  `sources.example.yaml` (the demo).
- `load_config`: parses YAML and expands `~` and relative paths against the config file's folder.

## 2. `chunkers.py`: one file in, chunks out

Every chunker returns `Chunk(path, start, end, kind, symbol, text)`, with 1-based inclusive line numbers.

- `split_lines`: splits on `\n` only and strips a trailing `\r` and a leading BOM. `str.splitlines()` would also
  split on form feeds and Unicode line separators, which editors and git do not count, and every later citation
  would be off by one.
- `_windows`: the fallback. 60-line windows that overlap by 10, so a fact near a window edge is whole in at least
  one window. Windows that are only whitespace are dropped.
- `_emit`: emits `lines[start-1:end]` as one chunk, or as windows when it is over `MAX_LINES` (120). A structural
  chunk that is too long would bury its one relevant line.

**Markdown** (`chunk_markdown`): walks the lines, tracking whether it is inside a code fence (a fence closes only on
the same marker, so a ```` ``` ```` inside `~~~` is ignored). Outside fences, each heading starts a section. `stack`
holds the open headings, so a `###` under a `##` gets the symbol `Runbook > Jobs stuck > Redrive`. That breadcrumb
goes into the keyword index and the embedding, so a section is findable by its parents' titles too. Text before the
first heading becomes a section with an empty symbol.

**Terraform** (`chunk_terraform`): finds top-level blocks with `_TF_BLOCK` (a word at column 0, labels, then `{`) and
follows `{`/`}` depth to the block's end. Braces inside strings and comments must not count, which is what
`_strip_hcl` removes (`"..."`, `#`, `//`, and `/* */` across lines). Heredocs (`<<EOF ... EOF`) are skipped whole,
since they often hold JSON full of braces. Comment lines directly above a block are attached to it
(`pending_start`); a blank line detaches them. `_tf_symbol` names the block the way Terraform addresses it
(`aws_sqs_queue.dlq`, `module.jobs`, `var.name`). Lines between blocks are emitted as their own chunks, never dropped.

**Python** (`chunk_python`): parses with `ast` and takes each top-level `def`/`class` from its first decorator to
`end_lineno`. Code between them (imports, constants, settings objects) becomes `module` chunks; that is where values
like `MAX_UPLOAD_MB = 20` live. A syntax error falls back to windows.

**YAML** (`chunk_yaml`): splits on `---` at column 0 (an indented `---` inside a block scalar is text). The symbol is
`kind/metadata.name` for Kubernetes objects. `_NAME` matches only the direct child `  name:` of `metadata:`, so a
label called `name` does not win.

`chunk_file` picks a chunker by extension.

## 3. `store.py`: the index

**Schema** (`SCHEMA`): four tables in one SQLite file.

- `chunks`: one row per chunk, plus `env` (from the path), `terms` (split camelCase) and `sha` (hash of the
  embedding input).
- `chunks_fts`: an FTS5 virtual table over `path, symbol, text, terms`. `content='chunks'` makes it an external-content
  index: it stores only the inverted index and reads text from `chunks`.
- `embed_cache`: `(model, sha) -> vector bytes`. Keyed by content, not by chunk id, so it survives rebuilds.
- `meta`: schema version and the embedding model the index was built with.

`_migrate` drops the chunk tables when the schema version changes (they rebuild in seconds) and keeps the embedding
cache (which is slow to rebuild).

**Helpers**

- `split_identifiers`: `maxReplicaCount` becomes `max replica count`. FTS5's `unicode61` tokenizer already splits
  `snake_case` on `_` but keeps camelCase as one token.
- `env_of`: the first path part that is an env word (`dev`, `development`, `staging`, `prod`, …), else `""`.
- `_git_tracked`: `git ls-files -z --cached` under the source root. `-z` separates names with NUL, so any file name
  works. Returns `None` outside a git repo, and the caller walks the folder instead.
- `iter_files`: yields `(relative path, Path)` after the filters, in order: not a file (deleted or a submodule), a
  symlink that leaves the root, `ALWAYS_EXCLUDE`, the source's excludes, the source's includes, and the 400 KB limit.
- `embed_input`: what gets embedded is `source/path :: symbol` on the first line, then the text (cut at 6,000
  characters). The header lets a question like "the prod queue module" match on location as well as content.

**`Store.rebuild`**

1. Empties `chunks` and the FTS index.
2. Reads every file (skipping non-UTF-8), chunks it, and inserts all rows in one `executemany`.
3. `INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')` rebuilds the keyword index from `chunks` in one pass,
   faster than row-by-row triggers.
4. `_embed_missing`: a `LEFT JOIN` finds chunk hashes with no cached vector for this model, and embeds them in
   batches of 64. Commits after each batch, so an interrupted run keeps its progress.
5. Records the embedding model in `meta`. Searching later with a different model is an error, not silent nonsense.

**Keyword search** (`Store.keyword` and `fts_query`)

`fts_query` turns free text into a safe FTS5 query. Raw user text could contain FTS syntax (`-`, `:`, `NEAR`), so
every term is quoted. For `max_receive_count` it emits the phrase `"max receive count"` and each part; for `EC2` it
keeps the whole token; stopwords go. Terms are joined with `OR`, and BM25 ranks chunks that match more and rarer
terms first.

`bm25(chunks_fts, 4.0, 3.0, 1.0, 1.0)` weights the columns: a match in the path counts 4×, in the symbol 3×, in text
or terms 1×. SQLite's bm25 is "lower is better", so the score is negated.

**Vector search** (`Store.vectors`, `Store.vector`)

`vectors` loads every vector for the model into one `numpy` matrix (N × 1024) once and caches it. `vector` computes
`mat @ qvec`: because all vectors are unit length, the dot product is the cosine similarity. `argsort` sorts, and an
optional `allowed` set applies the `--source`/`--env` filter. At 21,000 chunks this is a few milliseconds, which is
why there is no vector database.

## 4. `llm.py`: the HTTP clients

- `Embedder.embed`: posts texts in batches to `/embeddings`, sorts the reply by `index` (the API does not promise
  order), and unit-normalises every row with `_normalise`.
- `Embedder.embed_query`: wraps the question in `query_template` first. Qwen3-Embedding is asymmetric: queries get
  an instruction, documents do not.
- `ChatModel.chat`: one POST to `/chat/completions` (shape in section 0). Returns `ChatResult` with the answer, any
  reasoning text the server split out (`reasoning_content`), the time, the token count and `finish_reason`
  (`"length"` means it hit `max_tokens`).

## 5. `search.py`: from a question to 8 chunks

`search()`:

1. `_where` builds the SQL filter for `--source` and `--env`. A chunk with no env in its path is kept under every env
   filter, because a shared module applies to all of them.
2. Keyword ranking: the ids from `store.keyword`, top 50 (`pool`).
3. Vector ranking: checks the index was built with the same embedding model, embeds the question, and takes the top
   50 among the allowed ids.
4. `fuse` merges the two rankings and keeps `k` (8).
5. Loads the chunks' text and returns them as `Hit`s, best first.

`rrf` is reciprocal rank fusion: each list adds `1 / (60 + rank)` to a chunk, `rank` starting at 1. The constant 60
is the usual value from the paper that introduced RRF; it keeps the first few ranks from dominating.

`fuse` adds one rule on top: the first `KEEP_TOP` (2) of each list must be in the final `k`. If one is missing, it
replaces the weakest chunk that is not itself guaranteed, and the list is re-sorted by RRF score. Without this, a
chunk ranked 1st by keywords alone (an exact rare name) can lose to chunks that are mediocre in both lists.

With `--no-embed` or `--mode keyword` there is only one ranking, and `fuse` simply cuts it to `k`.

## 6. `answer.py`: from 8 chunks to a checked answer

- `SYSTEM`: the rules for the model (only the excerpts, cite `[n]`, the exact refusal sentence, say which env
  differs, be short, quote values exactly).
- `build_context`: numbers the hits `[1]..[n]` with their `source:path:start-end (symbol)` header and the text in a
  code fence. Each chunk is cut at 4,000 characters and the total stops at `context_chars`, so a few huge chunks
  cannot push the prompt past the server's context.
- `answer`: sends system + `Excerpts ... Question: ...`, then:
  - finds every `[n]` in the reply;
  - `invalid_citations`: numbers outside `1..used`, sources the model made up;
  - `not_found`: `is_refusal`, which reads only the first sentence. Small models refuse in their own words ("The
    provided excerpts do not specify…"), so the regex accepts the common phrasings; reading only the first sentence
    stops "…the excerpts do not mention X" at the end of a real answer from counting as a refusal.
- `answer_without_context` and `BASELINE_SYSTEM`: the no-RAG baselines, used by `irag ask --no-rag` and
  `irag eval --answer --no-rag`. `--no-rag` (strict) keeps the same refusal sentence and gives only the question.
  `--no-rag plain` sends the bare question with no system prompt, the way most people use a chat model.

## 7. `evaluate.py`: is it any good?

A question file lists `q`, the files that should be retrieved (`expect`, matched as path suffixes), strings the
answer must contain (`answer_contains`, `a|b` for alternatives), and `unanswerable: true` for questions whose right
answer is a refusal.

- `retrieval_row`: for one question and one mode, the rank of the first expected file and the share of expected files
  in the top `k`.
- `summarise`: over all answerable questions, `hit@1` (first result is expected), `hit@5`, `recall@k` (share of
  expected files the model gets to read) and MRR (mean of 1/rank of the first hit; 0 when missed).
- `run`: retrieval for every mode, then, with a chat model, an answer per question, scored as:
  - `refusal_ok`: refused when it should, answered when it should (an empty reply always fails);
  - `contains_ok`: every `answer_contains` item appears, case-insensitively;
  - `grounded`: at least one cited excerpt is an expected file (RAG runs only);
  - `wrong`: answered an answerable question but without the expected values, an invented or off-target answer;
  - timing and tokens per second.

The report goes to a JSON file next to the index, outside the repo, since it contains your answers.

## 8. `cli.py`: the commands

`main` builds an `argparse` parser with four subcommands, each a `cmd_*` function. Global flags override the config
(`--llm-url`, `--llm-model`, `--no-embed`). Imports of the heavy modules happen inside the commands, so
`irag --help` is instant. Connection errors to a model server become one line that names the URL, instead of a
traceback.

- `index` → `Store.rebuild`.
- `search` → `search()`, prints the hits, `--show` adds text. Use it to see what the model will read.
- `ask` → `search()` then `answer()`; prints the answer, the sources (`*` marks the cited ones), warnings for
  invalid citations, and timing. `--no-rag` skips retrieval.
- `eval` → `evaluate.run`, prints a table per mode and the answer summary.

## 9. `scripts/privacy_check.py`: keeping private things out of git

Not part of RAG, but it is what makes it safe to point a public repo at private code. The pre-commit hook runs it on
staged files, and the pre-push hook on every tracked file. It fails on:

- forbidden file names (private config, indexes, model files, env and state files, keys);
- any regex from your gitignored `.denylist` (company, product, repo, account names), also in binary files and with
  `-`, `_`, `.` or line breaks removed between the parts;
- secret-shaped strings (cloud keys, tokens, private keys, JWTs);
- absolute home paths, which leak your username.

## 10. Tests

`tests/` runs with no model server: `HashEmbedder` in `test_store_search.py` turns text into vectors by hashing its
words, which is enough to test the plumbing of indexing, filters and fusion. `test_answer.py` uses a fake chat model
to test the citation check, refusal detection and the no-RAG baseline.
