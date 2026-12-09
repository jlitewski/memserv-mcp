-- memserv schema, version 1.

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE namespaces (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL,
  path       TEXT,
  kind       TEXT NOT NULL CHECK (kind IN ('project','global')),
  created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX ux_ns_path ON namespaces(path) WHERE path IS NOT NULL;
CREATE UNIQUE INDEX ux_ns_global ON namespaces(kind) WHERE kind = 'global';

CREATE TABLE memories (
  id               INTEGER PRIMARY KEY,
  uid              TEXT NOT NULL UNIQUE,
  namespace_id     INTEGER NOT NULL REFERENCES namespaces(id) ON DELETE CASCADE,
  kind             TEXT NOT NULL CHECK (kind IN
                     ('fact','preference','episode','procedure','plan','warning')),
  content          TEXT NOT NULL,
  summary          TEXT,
  slot_key         TEXT,
  retention        TEXT NOT NULL DEFAULT 'durable'
                     CHECK (retention IN ('durable','ephemeral')),
  importance       REAL NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
  confidence       REAL NOT NULL DEFAULT 0.8 CHECK (confidence BETWEEN 0 AND 1),
  trust            TEXT NOT NULL DEFAULT 'agent'
                     CHECK (trust IN ('user','agent','external')),
  flagged          INTEGER NOT NULL DEFAULT 0,
  content_hash     TEXT NOT NULL,
  idempotency_key  TEXT,
  source           TEXT,
  source_ref       TEXT,
  session_id       TEXT,
  metadata         TEXT NOT NULL DEFAULT '{}',
  policy_ver       TEXT,
  created_at       TEXT NOT NULL,
  updated_at       TEXT NOT NULL,
  expires_at       TEXT,
  superseded_by    INTEGER REFERENCES memories(id) ON DELETE SET NULL,
  deleted_at       TEXT,
  delete_reason    TEXT,
  last_accessed_at TEXT,
  access_count     INTEGER NOT NULL DEFAULT 0,
  embedding_state  TEXT NOT NULL DEFAULT 'disabled'
                     CHECK (embedding_state IN
                       ('disabled','pending','inflight','ok','failed')),
  embedding_model  TEXT
);
CREATE INDEX ix_mem_ns_kind ON memories(namespace_id, kind)
  WHERE deleted_at IS NULL;
CREATE INDEX ix_mem_exp ON memories(namespace_id, retention, expires_at)
  WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX ux_mem_hash
  ON memories(namespace_id, retention, content_hash)
  WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX ux_mem_slot
  ON memories(namespace_id, retention, slot_key)
  WHERE slot_key IS NOT NULL AND deleted_at IS NULL;
CREATE UNIQUE INDEX ux_mem_idem
  ON memories(namespace_id, idempotency_key)
  WHERE idempotency_key IS NOT NULL;

CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE memory_tags (
  memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  tag_id    INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
  PRIMARY KEY (memory_id, tag_id)
);

CREATE TABLE edges (
  from_id  INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  to_id    INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  relation TEXT NOT NULL,
  weight   REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY (from_id, to_id, relation)
);

CREATE TABLE sessions (
  id           TEXT PRIMARY KEY,
  namespace_id INTEGER REFERENCES namespaces(id) ON DELETE CASCADE,
  started_at   TEXT NOT NULL,
  ended_at     TEXT,
  summary      TEXT
);

-- Standalone FTS index, app-managed. Rowid mirrors memories.id.
CREATE VIRTUAL TABLE memories_fts USING fts5(
  uid UNINDEXED, content, summary, tokenize = 'porter unicode61');

INSERT INTO namespaces (name, path, kind, created_at)
VALUES ('global', NULL, 'global', strftime('%Y-%m-%dT%H:%M:%fZ','now'));
