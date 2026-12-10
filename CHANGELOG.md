# Changelog

## 0.1.3

### Changed
- Default database, global rules, and model paths now follow platform
  conventions: XDG directories on Linux/BSD, `Application Support` and
  `Caches` on macOS, and `LocalAppData`/`AppData` on Windows. `MEMSERV_DB`,
  `MEMSERV_GLOBAL_RULES`, and `MEMSERV_MODEL_DIR` still override them. On
  macOS and Windows this changes the default location; set those variables to
  keep the previous `~/.local/share`, `~/.config`, and `~/.cache` paths.
- Guideline denials now report `Failed rule <n>: <text>`, numbered 1-based in
  global-then-project order. `systemone` scores the overall decision plus one
  question per guideline in the same request; chat backends return
  `failed_rules` in their JSON verdict.

## 0.1.2

### Added
- `MEMSERV_EMBED_BASE_URL` and `MEMSERV_DECISION_BASE_URL` point the OpenAI
  providers at any OpenAI-compatible server; stats and doctor show the
  credential-redacted URL.
- `MEMSERV_DECISION_BACKEND=systemone` uses llama.cpp's native
  `/v1/systemone` decision models (allow/deny with a probability), with no new
  optional dependency.
- `systemone` chunks memory beyond `MEMSERV_DECISION_MAX_TOKENS`, treats a
  near-tie below `MEMSERV_DECISION_MIN_CONFIDENCE` as a backend failure, and
  does not retry non-retryable 4xx responses.
- Startup embedding backfill now drains every pending row in
  `MEMSERV_EMBED_BACKFILL`-sized batches instead of stranding rows after the
  first batch.
- Custom OpenAI-compatible endpoints can run without `OPENAI_API_KEY`, and
  `MEMSERV_EMBED_DIM` is no longer forwarded as the API `dimensions` field to
  non-OpenAI hosts.

### Fixed
- The decision verdict cache now includes `kind` and sorted `tags`; the same
  text evaluated with different metadata no longer reuses the wrong verdict.
- `policy_ver` and the verdict cache now include the decision endpoint and
  systemone thresholds, so changing them invalidates audit/cache state.
- Chunked systemone evaluation now lets a confident deny outrank an earlier
  low-confidence chunk instead of failing open before the deny is scored.

## 0.1.1

### Added
- `recall(match="all")` requires every query term instead of the default OR of
  terms, including the CJK fallback and hybrid/vector candidates.
- `recall` and `timeline` accept `offset` and report `total`, `has_more`, and
  `next_offset`; lexical totals are exact and fused rankings are tie-broken.
- `recall(as_of=<iso8601>)` reconstructs lexical visibility at a past instant,
  including rows tombstoned later.
- `feedback(uid, query, useful)` records recall feedback (schema v2) and applies
  a saturating ±8% ranking boost; archives carry the feedback log.
- `prime` conventions now mean durable project agreements rather than any
  slotted row.

### Fixed
- `timeline(since=...)` validates ISO 8601 input instead of silently returning
  an empty timeline for a malformed date.
- A `prime` budget that cannot fit even the cheapest card now names the minimum
  cost instead of returning an empty digest.
- Tool argument errors are one line with the offending field; `related` and the
  memory resource no longer leak `KeyError` quoting or omit the URI.
- Local/OpenAI embeddings start without a blocking model probe when the model
  declares its dimension; custom unknown-dimension models still probe.
- Fused pagination no longer advertises an empty next page when a result set
  ends exactly on a page boundary.

## 0.1.0

The first working core, built milestone by milestone.

### Storage and retrieval
- SQLite + WAL storage with typed memories, tags, sessions, and graph edges
- Project-root scoping with a shared `global` namespace
- FTS5 lexical recall with bm25 ranking
- Keyed slots with `error` / `ignore` / `replace` conflict handling
- Idempotency keys, content-hash dedupe, TTL retention, and tombstones
- Optional local (fastembed) or OpenAI embeddings with sqlite-vec
- Hybrid/vector recall using Reciprocal Rank Fusion
- Background embedding worker, startup backfill, and `reindex`
- Versioned JSON archive export/import (uids, tags, edges, sessions, tombstones)

### Agent ergonomics
- Token-budgeted `prime` session digest
- `session_start` / `session_end` MCP prompts
- Fenced, nonce-delimited recall text with trust/provenance metadata
- Injection-pattern screening and downranking of flagged content
- Graph `link` / `unlink` / `related`

### Policy
- Global and per-project Markdown rules with mtime reload
- Always-on secret and size controls
- Optional OpenAI/Ollama guideline adjudication with fail-open/closed modes
- `check_memory`, `audit`, `policy_ver`, and `memserv://rules`

### Lifecycle
- Explicit `consolidate(dry_run=true)` clustering with before/after diffs
- Bounded startup exact-hash dedupe
- Capped access-count ranking boost

### Packaging and docs
- Optional extras for local/OpenAI embeddings and decision backends
- CLI: `serve`, `stats`, `doctor`, `reindex`
- Evaluation harness under `tests/test_retrieval_eval.py`
- CI matrix (Python 3.11–3.14), a base-install offline guard, and a
  trusted-publishing PyPI release workflow
- MIT license metadata (PEP 639) and a release checklist
- This repository is stdio-only; no HTTP transport or container packaging.

### Fixed
- CJK infix queries (for example `メモ` inside `日本語のメモです`) now match via
  a bounded substring fallback instead of returning nothing.
- A wrong `MEMSERV_EMBED_DIM` is now reported as a configuration error in
  `stats`, `serve`, and `reindex` with the fix (change or remove the variable)
  instead of suggesting a reindex that would fail the same way.
- Expired-but-unpurged rows no longer count as live in `stats`, `get_memory`,
  or `MEMSERV_MAX_ROWS_PER_NS`; they are reported as `expired_live` and cards
  carry `expired: true`.
- `recall` is Unicode-aware: accented Latin queries match with or without
  diacritics, CJK prefix queries match a longer run, and a pure-CJK query no
  longer errors as “no searchable terms.”
- A `slot_key` write now honors the requested slot when identical content
  already exists slotless; the duplicate is superseded instead of silently
  returning its uid and skipping the slot.
- Atomic batch aborts no longer report rolled-back items as `stored` with uids
  that do not exist; pre-existing dedupe/replay results stay truthful.
- Expired-but-unpurged rows no longer block slot writes, satisfy content-hash
  dedupe, or crash `memorize`/`update_memory` with unique-index violations;
  they are tombstoned (`delete_reason='expired'`) when a new write collides.
- `memorize(force=true)` supersedes a live duplicate instead of failing with
  a raw `IntegrityError`.
- `ttl` values that overflow `timedelta` or the datetime range (including
  `inf` and `NaN`) return a `ValueError` instead of an `OverflowError`; the
  tool surface accepts numeric (float) TTL seconds.
- `timeline` and `related` validate `limit` (1–200 / 1–100) instead of letting
  SQLite treat negative limits as unlimited.
- `link` rejects non-finite weights and stores the trimmed relation.
- `prime` no longer abandons a section at the first over-budget card; later,
  cheaper cards still fill the remaining budget.
- Invalid environment configuration (bad ints, timeouts) exits with a readable
  message instead of a traceback.
