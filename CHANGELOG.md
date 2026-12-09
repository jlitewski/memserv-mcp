# Changelog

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
- CLI: `serve`, `stats`, `reindex`
- Evaluation harness under `tests/test_retrieval_eval.py`
- This repository is stdio-only; no HTTP transport or container packaging.
