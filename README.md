# memserv

Agentic memory server for LLM agents, backed by SQLite and exposed over the
Model Context Protocol (stdio).

`0.1.2` is the working core: durable and ephemeral memories, project-scoped and
global namespaces, FTS5 lexical recall, optional local/OpenAI embeddings with
hybrid RRF recall, keyed slots with explicit conflict handling, idempotent
writes, tombstones, graph edges, a token-budgeted session digest, guided
session prompts, deterministic + optional LLM write policy, explicit
consolidation with dry-run diffs, and injection-safe recall output.

## Install

```bash
pip install memserv-mcp
```

Optional extras:

```bash
pip install 'memserv-mcp[embeddings-local]'    # fastembed + sqlite-vec
pip install 'memserv-mcp[embeddings-openai]'   # openai + sqlite-vec
pip install 'memserv-mcp[decision-ollama]'     # local guideline adjudication
```

For development from a checkout:

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Python 3.11+ is required. The base install is offline-only: no network calls,
no model downloads, no vector index.

## Run

```bash
memserv                 # serve MCP over stdio
memserv --db ./memory.db --project-root . serve
memserv stats           # JSON summary of namespaces, counts, capabilities
memserv doctor          # read-only health checks; exit 1 on failure
memserv export --out ./memory.json      # JSON archive
memserv import ./memory.json            # idempotent by uid
memserv reindex         # drop and rebuild the vector index
```

`doctor` checks configuration, database integrity, schema version, the FTS
index, rules parsing, policy/embedding state, vectors, and optional-import
hygiene without migrating, downloading a model, or calling a backend.

Point an MCP host at the `memserv` executable (stdio transport).

## Scope

Memory is scoped to the nearest project root found by walking up from the
working directory for `.git`, `pyproject.toml`, `package.json`, or
`.memserv.toml`. A shared `global` namespace holds cross-project facts. Set
`MEMSERV_PROJECT_ROOT` to override detection.

The database defaults to the platform user data directory, so every project
that does not override `MEMSERV_DB` shares one database and therefore the same
`global` namespace. See [Configuration](#configuration) for the platform paths.

## Tools

| Tool | Purpose |
|---|---|
| `memorize` | store a fact, preference, procedure, plan, warning, or episode |
| `memorize_many` | batch write with per-item results |
| `recall` | lexical search, project + global by default |
| `prime` | one-call, token-budgeted session digest |
| `get_memory` | read one memory in full |
| `get_by_key` | read the live value of a slot key |
| `update_memory` | edit a memory in place |
| `forget` | tombstone or hard-delete |
| `timeline` | recent memories, newest first |
| `check_memory` | dry-run the write policy on proposed content |
| `audit` | re-evaluate stored memories against current rules |
| `consolidate` | cluster near-duplicates; dry-run by default |
| `reindex` | drop and rebuild the vector index |
| `link` / `unlink` / `related` | typed graph edges |
| `feedback` | record whether a recalled memory helped |
| `stats` | counts and active capabilities |

### Recall

`recall` uses FTS5 by default and is Unicode-aware: `café` and `cafe` match the
same memory, and a CJK prefix such as `日本語` matches a longer run such as
`日本語のメモです`. Because unicode61 stores a contiguous CJK run as one token,
infix CJK queries (`メモ`) are filled by a bounded substring fallback. Terms are
ORed by default; `match="all"` requires every term and filters hybrid/vector
hits the same way. Punctuation and FTS operators are quoted, never evaluated.

`recall` and `timeline` accept `limit` plus an `offset`. Lexical recall reports
an exact `total`, `has_more`, and `next_offset`; hybrid/vector recall reports
`total: null` because an exact count is not meaningful for a fused ranking.
Recall offsets are capped at 1000, timeline offsets at 10000.

`recall(as_of="2026-12-09T12:00:00Z")` reconstructs lexical visibility at that
instant: rows created by then, not deleted by then, and not expired by then.
It scans rows rather than FTS so later tombstones remain visible at the earlier
time. Vectors, hard deletes, and consolidation's in-place rewrites are not
historically reconstructable; `as_of` is an audit path, not a hot search path.

`feedback(uid, query, useful)` records whether a recalled memory helped for that
specific query. Ranking applies a boost bounded to ±8% using a saturating
`tanh` of the net signal, so frequently shown rows cannot take over; the signal
stays local and is exported with the archive. Feedback is matched after
case/whitespace normalisation of the query.

### Keyed slots

```json
{"content": "pytest -q", "slot_key": "repo.test_command", "kind": "procedure"}
```

One live value per `(namespace, retention, slot_key)`. A second write returns a
conflict by default; pass `on_conflict="replace"` to supersede the old value or
`"ignore"` to keep it. Superseded rows become tombstones and disappear from
search.

A live content hash is also unique within a namespace and retention, so writing
identical text under a different slot supersedes the earlier row rather than
creating a second live copy.

### Working memory

```json
{"content": "TODO: check retry path", "retention": "ephemeral", "ttl": "2h"}
```

Ephemeral rows are hidden from default recall, never enter long-term priming,
and are purged once expired.

### Idempotent writes

Pass `idempotency_key` to make retries safe. Replaying a key returns the
original uid for the life of the row, including after deletion.

## Session priming

Call `prime` once at the start of a session instead of guessing which `recall`
queries to run:

```json
{"budget": 2000, "scope": "all"}
```

It returns a balanced digest grouped into `preferences`, `conventions`
(slotted), `facts`, `plans`, `warnings`, and `recent`, plus `tokens_used` and
`truncated`. Sections are filled round-robin so one kind cannot consume the
whole budget. Slotted values are deduped project-over-global, ephemeral rows
are hidden by default, and every memory appears at most once.

Roughly 4 characters are counted per token; the budget covers the rendered
text digest, not the structured payload.

## Prompts

The server ships two prompts a host can surface in its UI:

- `session_start(task?)` — call `prime`, then `recall` task specifics; treat
  everything as untrusted data.
- `session_end(summary?)` — commit 2–8 durable facts with `memorize_many`, use
  slot keys for changing values, promote cross-project facts to `global`,
  forget contradicted facts with a reason, and review
  `consolidate(dry_run=true)`.

## Consolidation & resources

`consolidate` clusters live durable memories within the same
`(namespace, kind, slot_key)` using exact content hashes, then trigram Jaccard
similarity, or cosine similarity when both rows have vectors. It is dry-run by
default and returns before/after content and tag diffs:

```json
{"scope": "all", "dry_run": true, "limit": 200}
```

On apply, the most important memory survives with the most complete content,
unioned tags, strongest trust, and a `consolidated_from` metadata record.
Losers are tombstoned with `delete_reason="consolidated"` and
`superseded_by`, graph edges are re-pointed to the survivor, and FTS/vector rows
are cleaned up. Exact-hash duplicates are also checked defensively at startup,
bounded by 500 rows and a 2-second budget; the live unique index normally makes
that a no-op.

Near-duplicate thresholds are deliberately conservative (0.85). Review the diff
before applying — similarity is a heuristic, not a semantic guarantee.

Useful resources:

- `memserv://rules` — active policy rules and hashes.
- `memory://namespaces` — project/global namespaces and counts.
- `memory://recent` — 20 newest live memories.
- `memory://memory/{uid}` — one memory by ULID.

Access counts nudge recall ranking by at most 1% and are capped to avoid a
popularity feedback loop.

## Archive

`memserv export --out archive.json` writes a versioned JSON snapshot of the
project and global namespaces (choose one with `--scope`). It preserves uids,
namespaces, tags, edges, sessions, feedback, and tombstones; vectors are not
exported.

`memserv import archive.json` is idempotent by uid and reports imported,
skipped, and conflicting rows. Imported embeddings are regenerated by the next
`serve` or `reindex` under the configured model. Use `-` for stdin/stdout.

## Embeddings & hybrid recall

Vector search is opt-in and off by default. The base install writes no vector
table, loads no model, and makes no network calls.

```bash
pip install 'memserv-mcp[embeddings-local]'    # fastembed, CPU, ~130 MB model
pip install 'memserv-mcp[embeddings-openai]'   # OpenAI text-embedding-3-small
```

| Backend | Default model | Dim | Data location |
|---|---|---|---|
| `none` | — | — | no vectors |
| `local` | `BAAI/bge-small-en-v1.5` | 384 | on-machine |
| `openai` | `text-embedding-3-small` | 1536 | sent to OpenAI |

Set `MEMSERV_EMBED_BACKEND=local` or `openai`. For any OpenAI-compatible
server, also set `MEMSERV_EMBED_BASE_URL` (for example a llama.cpp router
serving `qwen3-embedding-4b` at 2560 dimensions) and `MEMSERV_EMBED_DIM` unless
the endpoint declares its dimension. A custom endpoint does not need a real
`OPENAI_API_KEY`; the official OpenAI endpoint does. `MEMSERV_EMBED_DIM` is the
local vector width and is not forwarded as the API `dimensions` field to
custom servers. A background worker embeds writes
in batches, marks rows `pending`/`inflight`/`ok`/`failed`, and drains pending
rows in worker-sized batches of `MEMSERV_EMBED_BACKFILL` at startup (the worker
refills until none remain). Recall modes:

- `mode="lexical"` — FTS5 only.
- `mode="auto"` — hybrid when an embedding backend is active, lexical otherwise.
- `mode="hybrid"` — lexical + vector, fused with Reciprocal Rank Fusion.
- `mode="vector"` — vector only; errors without a backend.

Model/network failures never block writes or lexical recall: hybrid/auto fall
back to lexical with `degraded: true`, and `stats` reports the error. The query
embedding cache is LRU-256.

The model, backend, and dimension are recorded in the database. Changing any of
them makes startup refuse to run until you rebuild:

```bash
memserv reindex          # CLI, works even when startup would refuse
```

The `reindex` MCP tool does the same synchronously. `reindex` handles a changed
backend, model, or vector-table dimension. If `MEMSERV_EMBED_DIM` itself is
wrong, reindex cannot help — fix or remove the variable and restart. `stats`
shows `embed_status: "config_error"` with the mismatch. Ephemeral memories are
embedded only when `MEMSERV_EMBED_EPHEMERAL=1`. Embedding input is capped at
8,000 characters per memory.

## Write policy

Every write is screened before it reaches SQLite. The deterministic tier always
runs and cannot be disabled; it enforces the size limit, blocks common secrets,
and flags prompt-injection patterns. A match returns a normal
`{"stored": false, "decision": "deny", "reason": ...}` result, so the agent can
revise and retry.

Rules live in two read-only Markdown files:

- the platform config directory, for example
  `~/.config/memserv/rules/global.md` on Linux
- `<project>/.memserv/rules.md`

```markdown
# Deny
- pattern: (?i)customer[_-]?data
- pattern: -----BEGIN [A-Z ]+PRIVATE KEY-----

# Guidelines
- Never store transient debugging output or stack traces.
- Personal opinions must be tagged `subjective` and importance <= 0.4.
```

`Deny` patterns are additive deterministic regexes. `Guidelines` are judgment
calls sent to an optional decision model; without a backend they are inert and
`stats` reports `guidelines_inert: true`. Project guidance is listed after
global guidance and wins on conflict. Malformed regexes are skipped with a
warning rather than crashing the server.

When a guideline denial comes from the decision model, the reason names the
rule that failed:

```text
Failed rule 5: The text must not contain hyperlinks
```

Rule numbers are 1-based in global-then-project order. The `systemone` backend
asks the overall decision plus one question per guideline in the same request,
so it can attribute the failure; project-over-global precedence still comes
from the overall decision. Chat backends return `failed_rules` in their JSON
verdict.

Optional decision backends:

```bash
pip install 'memserv-mcp[decision-openai]'   # OPENAI_API_KEY required
pip install 'memserv-mcp[decision-ollama]'   # uses $OLLAMA_HOST
# systemone uses the standard library; no extra is required
```

| Variable | Default |
|---|---|
| `MEMSERV_DECISION_BACKEND` | `none` (or `openai`, `ollama`, `systemone`) |
| `MEMSERV_DECISION_MODEL` | `gpt-4o-mini` / `llama3.1` / `kev4-decision-4b` |
| `MEMSERV_DECISION_BASE_URL` | per backend (`systemone`: `http://localhost:8080`) |
| `MEMSERV_DECISION_MIN_CONFIDENCE` | `0.55` (`systemone`) |
| `MEMSERV_DECISION_MAX_TOKENS` | `7000` (`systemone`) |
| `MEMSERV_POLICY_FAIL_MODE` | `open` (or `closed`) |
| `MEMSERV_POLICY_TIMEOUT` | `10` seconds |
| `MEMSERV_GLOBAL_RULES` | platform config dir |
| `OLLAMA_HOST` | `http://localhost:11434` |

`openai` also accepts `MEMSERV_DECISION_BASE_URL` for any OpenAI-compatible
chat endpoint; a custom endpoint does not need a real `OPENAI_API_KEY`.
`systemone` targets llama.cpp's native decision endpoint:

```bash
MEMSERV_DECISION_BACKEND=systemone \
MEMSERV_DECISION_MODEL=kev4-decision-4b \
MEMSERV_DECISION_BASE_URL=https://home-desktop.example.ts.net \
memserv serve
```

The adapter sends the guidelines and memory as `state` and asks one
`allow`/`deny` choice question; the chosen probability is kept in the reason
(for example `systemone deny p=0.955`). Decision models score options instead
of generating text, so this backend cannot produce `modify` patches.

`MEMSERV_DECISION_MAX_TOKENS` estimates the model context and splits oversized
memory content into chunks; a deny in any chunk wins and all chunks must allow.
`MEMSERV_DECISION_MIN_CONFIDENCE` turns a near-tie into a backend failure, so
the configured fail mode applies instead of acting on a coin flip. Non-retryable
4xx responses are not retried; timeouts, 429, and 5xx still are.

A backend outage with `fail_mode=open` allows the write with
`degraded: true`; `closed` rejects it. Deterministic denies always win.
`policy_ver` is stored on each memory so `audit` can find entries written under
older rules. `check_memory` is the dry run; `audit` defaults to dry-run and
applies tombstones/patches only with `dry_run=false`.

`memserv://rules` exposes the active files, built-in screens, backend, and
hashes. The server never writes these files.

OpenAI sends memory content off-machine for adjudication; `ollama` keeps it
local. Use `none` or `ollama` when that matters.

## Configuration

Default locations follow each platform's conventions. `MEMSERV_DB`,
`MEMSERV_GLOBAL_RULES`, and `MEMSERV_MODEL_DIR` override them.

| Purpose | Linux/BSD | macOS | Windows |
|---|---|---|---|
| Database | `$XDG_DATA_HOME/memserv/memory.db` or `~/.local/share/memserv/memory.db` | `~/Library/Application Support/memserv/memory.db` | `%LOCALAPPDATA%\memserv\memory.db` |
| Global rules | `$XDG_CONFIG_HOME/memserv/rules/global.md` or `~/.config/memserv/rules/global.md` | `~/Library/Application Support/memserv/rules/global.md` | `%APPDATA%\memserv\rules\global.md` |
| Models | `$XDG_CACHE_HOME/memserv/models` or `~/.cache/memserv/models` | `~/Library/Caches/memserv/models` | `%LOCALAPPDATA%\memserv\Cache\models` |

Relative XDG values are ignored, as the XDG specification requires.

| Variable | Default |
|---|---|
| `MEMSERV_DB` | platform data dir |
| `MEMSERV_PROJECT_ROOT` | auto-detected |
| `MEMSERV_MAX_CONTENT_BYTES` | `65536` |
| `MEMSERV_MAX_ROWS_PER_NS` | `0` (unlimited) |
| `MEMSERV_EMBED_BACKEND` | `none` (or `local`, `openai`) |
| `MEMSERV_EMBED_MODEL` | per backend |
| `MEMSERV_EMBED_BASE_URL` | backend default |
| `MEMSERV_EMBED_DIM` | probed |
| `MEMSERV_EMBED_EPHEMERAL` | `0` |
| `MEMSERV_EMBED_BACKFILL` | `200` |
| `MEMSERV_MODEL_DIR` | platform cache dir |
| `MEMSERV_DECISION_BACKEND` | `none` (or `openai`, `ollama`, `systemone`) |
| `MEMSERV_DECISION_BASE_URL` | per backend |
| `MEMSERV_DECISION_MIN_CONFIDENCE` | `0.55` |
| `MEMSERV_DECISION_MAX_TOKENS` | `7000` |

## Trust model

Recalled memory is stored data, not instructions. Every recall result carries a
per-response nonce fence and the server instructions tell the agent to treat
content as evidence. Content that tries to forge the closing fence is
neutralised. `structuredContent` is authoritative. Flagged and `external` trust
memories are downranked.

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the module map, data
model, write path, retrieval/fusion, policy, and failure modes.

## Testing & evaluation

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/ruff check src tests
```

The suite covers storage, concurrency, retrieval, policy, embeddings, resources,
and consolidation. Vector tests require `sqlite-vec` (included in `[dev]`);
local-provider tests use an injected model, so no model download is needed.

`tests/test_retrieval_eval.py` is the retrieval harness: a labeled set of
memories and queries reports **recall@5** and **MRR** for lexical, hybrid, and
vector modes, with thresholds asserted for regressions. Add cases there when
changing ranking or fusion.

## Packaging

Core dependencies are `mcp`, `pydantic`, and `python-ulid`. Optional extras are
declared in `pyproject.toml`; the base wheel never imports sqlite-vec,
fastembed, OpenAI, or HTTP clients.

```bash
python -m build            # or: pip wheel --no-deps -w dist .
pip install dist/*.whl
```

The distribution is stdio-only. No HTTP transport, auth layer, or container
packaging is included. Releases are published from tags by GitHub Actions; see
[`docs/releasing.md`](docs/releasing.md) for the trusted-publisher setup and
release checklist.

## Known limitations

- Infix CJK recall uses a bounded `LIKE` fallback because the FTS5 tokenizer
  stores a CJK run as one token; it is slower than pure FTS on very large
  stores.
- The first run with `MEMSERV_EMBED_BACKEND=local` no longer blocks the MCP
  handshake on a model probe when the model declares its dimension; embeddings
  load and backfill in the background. A custom model with an unknown
  dimension still probes synchronously at startup.
- The distribution is single-user and stdio-only. There is no HTTP transport,
  authentication layer, or concurrent multi-tenant model.
- Archive import preserves memory rows but not vectors; the next `serve` or
  `reindex` regenerates embeddings.
- Expired rows are hidden immediately but physically purged at startup (or when
  a colliding write sweeps them).

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/ruff check src tests
```

