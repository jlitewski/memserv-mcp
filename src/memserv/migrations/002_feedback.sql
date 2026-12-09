-- Recall feedback, schema version 2.

CREATE TABLE memory_feedback (
  id         INTEGER PRIMARY KEY,
  memory_id  INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  query      TEXT NOT NULL,
  useful     INTEGER NOT NULL CHECK (useful IN (0, 1)),
  created_at TEXT NOT NULL
);

CREATE INDEX ix_feedback_memory_query ON memory_feedback(memory_id, query);
CREATE INDEX ix_feedback_query ON memory_feedback(query);
