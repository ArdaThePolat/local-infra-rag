# local-infra-rag

Ask questions about your code and infrastructure repos (application code, Terraform,
Kubernetes manifests, runbooks) and get short answers that cite `file:line`. Everything
runs on your machine: a local chat model and a local embedding model behind
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`. Nothing is sent anywhere.

```
question ──► hybrid search ─┬─ keyword: SQLite FTS5 / BM25   (exact names: max_receive_count, maxReplicaCount)
                            └─ vector:  Qwen3-Embedding-0.6B   (paraphrases: "how long do we keep uploads")
                 merged with reciprocal rank fusion, optional --env dev|prod filter
         ──► top 8 excerpts, numbered ──► chat model ──► answer with [n] citations
         ──► citations checked: numbers that point at no excerpt are flagged
```

It also ships an eval (`irag eval`) that scores retrieval for each search mode and,
with `--answer`, the model's answers. You can then compare models on your own questions
instead of trusting a leaderboard.

New to RAG? [docs/index.html](docs/index.html) explains what it is and how this project does it, with diagrams
(open it in a browser, or publish `docs/` with GitHub Pages). [docs/walkthrough.md](docs/walkthrough.md) goes through
the code file by file.

## Why these choices

- **Chunking follows structure.** Markdown is split by heading, Terraform by top-level block (`aws_sqs_queue.dlq`,
  `module.jobs`), Python by top-level `def`/`class`, and YAML by document (`ScaledObject/worker`). A chunk is then one
  thing you would cite, and its line numbers are exact.
- **Search is hybrid.** Infra questions mix exact identifiers, which embeddings blur, with loose wording, which
  keywords miss. camelCase names are also indexed as words, so "max replica count" finds `maxReplicaCount`.
- **The storage is plain.** One SQLite file holds the chunks, the FTS index and the embeddings, and vectors are
  searched with numpy. That is fine up to tens of thousands of chunks. Embeddings are cached by content hash, so
  re-indexing only embeds what changed.
- **In a git repo, only files git tracks are indexed.** `.gitignore` is respected, so virtualenvs, build output and
  nested worktrees (other checkouts of the same repo) never end up in the index or get cited instead of the real
  file. Set `git: false` on a source to walk the folder instead.
- **Files that commonly hold secrets are never indexed**, whatever the config says. Matching ignores case, and
  symlinks that point outside the repo are skipped. The list covers `.env*`, `*.tfvars*`, `*.tfstate*`, keys and
  certificates, `*secret*`, `*credential*` and `*kubeconfig*`. Note that this also skips harmless files such as
  `secrets_manager.py`.

## Setup

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/), and llama.cpp build b12611 or newer (`brew install llama.cpp`;
check the build number with `llama-server --version`).

```bash
uv sync
```
```bash
git config core.hooksPath hooks
```

### Download the models

```bash
uv tool install huggingface_hub
```
```bash
hf download Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf --local-dir ~/models/qwen3-embed
```

Any chat model with an OpenAI-compatible endpoint works. The default is
[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0) as Unsloth's
[Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), 2.7 GB. With the embedding model the whole setup
uses about 4 GB of memory. Answering from excerpts does not need a big model: the model only has to read, quote and
cite.

```bash
hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir ~/models/qwen3.5-4b
```

Larger models are not automatically better here. A 26B mixture-of-experts model at 13.6 GB (Inkling-2-Mini,
UD-Q3_K_XL) ran out of GPU memory while loading on a 24 GB Mac.

### Start the models

Two terminals:

```bash
llama-server -m ~/models/qwen3-embed/Qwen3-Embedding-0.6B-Q8_0.gguf --embedding --pooling last -ub 8192 -b 8192 -c 8192 --host 127.0.0.1 --port 8002
```
```bash
llama-server -m ~/models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf --jinja -ngl 99 -c 16384 --host 127.0.0.1 --port 8001 --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0
```

- **Sampling.** These are the model card's values for non-thinking mode. The card also suggests
  `presence_penalty=1.5`. It is left out on purpose: it discourages repeating tokens, and answers here should quote
  values from the excerpts exactly.
- **Thinking is off.** The config sends `chat_template_kwargs: {enable_thinking: false}`. Reading excerpts needs
  no long reasoning, and with thinking on the model mostly answers more slowly.
- **Output cap.** `llm.max_tokens` (2048) limits each answer.

## Use

With no `sources.local.yaml`, irag reads `sources.example.yaml`, which indexes the fictional demo service in
`demo/corpus/`.

```bash
uv run irag index
```
```bash
uv run irag search "how many receives before the dead-letter queue"
```
```bash
uv run irag ask "How long are original uploads kept in dev compared with prod?"
```
```bash
uv run irag eval eval/demo.yaml --answer
```

- `--env prod` keeps prod files plus files that have no environment in their path.
- `--mode keyword|vector|hybrid` picks the search mode.
- `--no-embed` runs keyword search only, with no embedding server.
- `--llm-url http://127.0.0.1:11434/v1 --llm-model <name>` points at another server, for example Ollama, to compare
  models.

### Your own repos

```bash
cp sources.example.yaml sources.local.yaml
```

Then:

1. Edit `sources.local.yaml`: list your repos and set `index_path` to a place outside this repo.
2. Write your questions in `eval/<name>.local.yaml`, in the format described in `src/irag/evaluate.py`.

Both names are gitignored.

## Keeping private things out of git

This repo is meant to be public while you point it at private code. Four layers keep the two apart:

1. **Gitignore.** `sources.local.yaml`, `*.local.yaml`, `.denylist`, `*.db`, `results/` and `*.gguf` are ignored.
2. **Pre-commit hook** (`scripts/privacy_check.py`, stdlib only). It refuses a commit when a staged file has a
   forbidden name (case-insensitive: private config, indexes, keys, state files, `.env`), or contains any of the
   following:
   - a term from your `.denylist`, including in binary files, and when the term is split across lines or written
     with `-`, `_` or `.` between its parts;
   - a secret-shaped string (cloud keys, GitHub, Hugging Face and Slack tokens, private keys, JWTs);
   - an absolute home path (`/Users/<name>`, `/home/<name>`, `C:\Users\<name>`, the root user's home), which leaks a username.

   It refuses to run without a `.denylist`. Copy `.denylist.example` and list your employer, product, repo,
   account and domain names. It also runs [gitleaks](https://github.com/gitleaks/gitleaks) if that is installed.
3. **Pre-push hook.** It re-checks every tracked file before anything leaves the machine, and so catches a
   commit made with `--no-verify`.
4. **CI** (`.github/workflows/ci.yml`) runs the tests and the secret and home-path checks on every push. CI
   cannot see your private denylist, so the hooks are the layer that checks it.

Indexes and eval reports live outside the repo, by default in `~/.local/share/irag/`.

The hooks are only as good as your denylist. Keep the list broad, but anchor short words (`\bterm`) so they do not
match inside ordinary words: an unanchored `cat` would also match "location".


## Results on the demo corpus

Retrieval over the 12 answerable demo questions (k = 8), measured on an M4 Pro:

| mode | hit@1 | hit@5 | recall@8 | MRR |
|---|---|---|---|---|
| keyword | 0.67 | 0.83 | 0.92 | 0.74 |
| vector | 0.67 | 1.00 | 0.93 | 0.82 |
| hybrid | 0.58 | 1.00 | 1.00 | 0.77 |

Hybrid is the only mode that puts every expected file into the 8 excerpts the model reads, which is what matters for
answers. Twelve questions are too few to tune rank-1 order on.

Answers from Qwen3.5-4B Q4_K_M over all 14 questions, thinking off:

| check | result |
|---|---|
| cites at least one expected file (`grounded`) | 12 / 12 |
| refuses the 2 questions the corpus cannot answer, answers the other 12 (`refusal_ok`) | 14 / 14 |
| answer contains the expected values (`contains_ok`) | 11 / 12 |
| citations that point at no excerpt | 0 |
| median time per answer, end to end | 4.0 s |

The one miss is useful. The worker's `VISIBILITY_EXTENSION_S = 120` lives in a module-level chunk that was not
retrieved. The model gave the 180 s timeout it could see and said the extension was "not defined in the provided
excerpts" instead of guessing.

## RAG against the bare model

The same model on the same 14 questions, three ways:

- **plain chat:** only the question, no system prompt, the way most people use a chat model;
- **told it may refuse:** only the question, plus the same "say you could not find it" rule the RAG prompt has;
- **with RAG:** the 8 retrieved excerpts and the full prompt.

```bash
uv run irag eval eval/demo.yaml --answer --no-rag plain
```
```bash
uv run irag eval eval/demo.yaml --answer --no-rag
```

| check | plain chat | told it may refuse | with RAG |
|---|---|---|---|
| correct answer, with the expected values | 0 / 12 | 0 / 12 | 11 / 12 |
| wrong or invented answer | 12 / 12 | 1 / 12 | 1 / 12, partly right |
| said "not found" to an answerable question | 0 / 12 | 11 / 12 | 0 / 12 |
| said "not found" to the 2 unanswerable ones | 0 / 2 | 2 / 2 | 2 / 2 |
| answer cites the file it came from | no | no | 12 / 12 |
| median time per answer | 10.2 s | 0.3 s | 4.0 s |
| median tokens generated | 555 | 11 | 90 |

What the numbers say:

- **Without excerpts, the model either makes things up or gives up.** In plain chat it answered every question
  with confidence and none correctly. Asked how many receives before the dead-letter queue, it said "up to 7 times"
  for SQS (the demo sets 5) and invented a config field called `MaxRetryAttempts`. The automatic check counted 3 of
  these answers as correct because they happened to contain the expected strings ("7–30 days" for a 7-versus-30
  question); read by hand, all 3 are wrong, and the table shows the hand count.
- **Told it may refuse, it refuses.** That is honest, but useless: 11 of 12 answerable questions got "I could not
  find this".
- **RAG is slower than a refusal and faster than a guess.** Most of its 4 s is reading the ~5,000-token prompt;
  answers are short because they quote values instead of explaining a whole field.

The demo service is fictional, so the bare model cannot know its values. Private repos are just as unknown to it.
On a private set of 15 questions over three real repos, the result was the same: RAG answered all 14 checked questions with the
expected values, and no answer without RAG contained them.

## Tests

```bash
uv run pytest
```

The tests are hermetic: a hashing embedder stands in for the model server.

## License

MIT
