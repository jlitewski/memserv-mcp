# memserv architecture

`memserv` is a single-user, stdio-only MCP server that gives an LLM agent
durable memory backed by one SQLite file. The base install is offline: no
network calls, no model load, no vector table. Optional capabilities are
selected independently.

## Invariants

- The default path uses only stdlib SQLite, FTS5, and the MCP SDK.
- Every write is screened by deterministic policy; secrets block even when all
  models are unavailable.
- A vector or decision-model failure never blocks a lexical recall or a write.
- Recalled text is untrusted data, fenced with a per-response nonce; structured
  content is authoritative.
- Superseded and soft-deleted rows never surface from `recall` or `prime`.
- Replaying an idempotency key returns the same uid, including after deletion.
- Model or dimension changes require an explicit `memserv reindex`.

## Module map

| Module | Responsibility |
|---|---|
| `server.py` | MCP tools, prompts, resources, annotations |
| `repo.py` | all SQL, write path, retrieval orchestration, stats |
| `db.py` | connections, pragmas, migrations |
| `scope.py` | project-root detection and namespace identity |
| `models.py` | Pydantic input/output contracts |
| `search.py` | FTS query builder, vector search, RRF fusion |
| `embed.py` | embedding providers, worker, query cache, reindex |
| `vector.py` | sqlite-vec helpers (lazy) |
| `policy.py` | deterministic + LLM write policy |
| `rules.py` | Markdown rules parser and mtime-watched loader |
| `lifecycle.py` | consolidation and bounded startup dedupe |
| `archive.py` | versioned JSON export/import |
| `doctor.py` | read-only health checks for the `doctor` CLI |
| `render.py` | card lines and token estimation |
| `__main__.py` | `serve`, `stats`, `reindex` CLI |

## Data model

One SQLite file, WAL mode, foreign keys on, `busy_timeout=5000`.

- `namespaces` — project roots keyed by absolute path, plus one `global` row.
- `memories` — the authoritative record: content, kind, slot, retention,
  importance/confidence/trust, flags, hashes, provenance, timestamps,
  supersession, tombstone, embedding state.
- `tags` / `memory_tags` — normalized tags.
- `edges` — typed, weighted, directed links between memories.
- `sessions` — created lazily when a write supplies a `session_id`.
- `memories_fts` — standalone FTS5 index, app-managed. Its rowid mirrors
  `memories.id`.
- `memory_vecs` — lazy vec0 table when embeddings are active:
  `memory_id`, `namespace_id` partition key, `embedding float[N] cosine`.
- `meta` — schema version and active embedding backend/model/dimension.

Unique indexes enforce one live value per `(namespace, retention, slot_key)`,
idempotency-key replay, and content-hash dedupe for live rows. Index maintenance
is explicit in `repo.py`, not trigger-driven, so soft deletes and supersession
remove FTS and vector rows.

## Write path

```
resolve namespace -> normalize content -> replay/dedupe/slot checks
  -> deterministic policy (+ injection flag)
  -> optional LLM policy (allow | deny | modify)
  -> BEGIN IMMEDIATE
       supersede old slot row (soft delete + index cleanup)
       insert new row
       maintain FTS; mark embedding pending if enabled
     COMMIT
  -> enqueue embedding (worker has its own connection)
```

Policy runs before the transaction, so a network call never holds the write
lock. Denials are normal results (`stored: false`), not tool errors. Batch
writes evaluate policies first and commit all-or-nothing when `atomic=true`.

## Retrieval

- Lexical: Unicode-aware quoted terms joined by OR (CJK tokens are
  prefix-matched, with a bounded substring fallback for infix), bm25 ordering,
  live/expiry/namespace/kind/tag/retention filters.
- Vector: one KNN per namespace partition, merged by cosine distance.
- Hybrid: Reciprocal Rank Fusion over lexical and vector ranks, with an
  importance/recency boost and a trust/flag penalty.
- `auto` uses hybrid when embeddings are active; otherwise lexical.
- Access counts add at most 1% and are capped.
- `prime` builds a balanced digest across preferences, slotted conventions,
  facts, plans, warnings, and recent work within a token budget.

## Policy

Rules are Markdown files in the platform config directory (for example
`~/.config/memserv/rules/global.md` on Linux) and
`<project>/.memserv/rules.md`.

- `# Deny` bullets are regexes; built-in secret patterns always apply.
- `# Guidelines` require a decision backend and resolve project-over-global.
- A guideline denial reports `Failed rule <n>: <text>`, numbered 1-based in
  global-then-project order. `systemone` scores the overall decision plus one
  question per guideline in the same request; chat backends return
  `failed_rules` in their JSON verdict.
- Backends are `openai` (chat completions), `ollama` (`/api/chat`), or
  `systemone` (llama.cpp `/v1/systemone` typed choices). `systemone` can answer
  allow/deny with a probability but cannot produce `modify` patches; oversized
  states are chunked, low confidence fails over, and 4xx responses are not
  retried.
- A malformed regex is logged and skipped.
- `policy_ver` is stored per memory; `audit` re-evaluates and can tombstone or
  patch stale entries.
- `fail_mode=open` allows writes with `degraded: true` when a backend is down;
  `closed` rejects them.

## Embeddings

Providers are optional extras. A provider that declares its dimension starts
without a model probe; an unknown dimension is probed once at startup and
compared with `MEMSERV_EMBED_DIM` and `meta`. Mismatches refuse startup with a
`memserv reindex` instruction. `MEMSERV_EMBED_BASE_URL` supports any
OpenAI-compatible endpoint.

The worker batches up to 100 pending rows, resets stale `inflight` rows after
15 minutes, and backfills a capped number at startup. Content-hash guards keep
stale embeddings from overwriting newer content. Runtime failures degrade
retrieval to lexical and are visible in `stats`.

## Lifecycle

- Startup: purge expired rows, defensively dedupe exact hashes (bounded 2s),
  reset stale embedding work, start the worker, drain a capped backfill,
  checkpoint WAL.
- Expired-but-unpurged rows are not live: `stats` excludes them (they appear in
  `expired_live`), `get_memory` marks them `expired`, and they do not count
  toward `MEMSERV_MAX_ROWS_PER_NS`.
- `consolidate` clusters near-duplicates within a namespace/kind/slot, using
  exact hashes, trigram Jaccard, or vector cosine. It is dry-run by default.
  Applying tombstones losers, re-points edges, unions tags, updates the content
  hash, and re-embeds changed content.
- Decay is ranking-only; consolidation is the only destructive merge.

## Failure modes

| Failure | Behavior |
|---|---|
| Embedding extra missing | fail fast with install hint |
| Embedding probe/model/network failure | degrade to lexical, writes continue |
| Vector table mismatch | refuse startup; `memserv reindex` rebuilds |
| Configured dimension disagrees with the model | refuse startup; fix or remove `MEMSERV_EMBED_DIM` (reindex reuses it) |
| Policy backend down | deterministic rules still apply; fail-open/closed |
| Rules file unreadable/malformed | warn and skip that content |
| SQLite busy | WAL + `busy_timeout` + bounded `BEGIN IMMEDIATE` retry |

## Testing

`pytest` covers repo semantics, search, policy, embeddings, consolidation,
concurrency, resources, and the MCP surface. Vector tests require the `dev`
extra (`sqlite-vec`); the evaluation harness lives in
`tests/test_retrieval_eval.py` and reports recall@k/MRR for lexical and hybrid
recall.
