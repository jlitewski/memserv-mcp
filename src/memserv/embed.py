"""Embedding providers and the background embedding worker.

The default backend is ``none``: no imports, no network, no vector table.
Selecting a backend requires its extra and fails fast when the extra is
missing. Runtime model/network failures degrade retrieval to lexical; writes
are never blocked.
"""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Protocol, Sequence

from . import db, vector
from .config import Settings, is_official_openai
from .models import ReindexResult

logger = logging.getLogger("memserv.embed")

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"
LOCAL_DIM = 384
OPENAI_DIM = 1536
WORKER_BATCH = 100
STALE_INFLIGHT = timedelta(minutes=15)
QUERY_CACHE_SIZE = 256
MAX_EMBED_CHARS = 8000


def _embed_text(text: str) -> str:
    """Cap embedding input so one huge memory cannot exceed model limits."""
    return text[:MAX_EMBED_CHARS]


def _openai_api_dimensions(settings: Settings) -> int | None:
    """Only send the OpenAI ``dimensions`` field where it is documented.

    MEMSERV_EMBED_DIM is primarily the local vector width. The field is sent
    only to the official endpoint for the ``text-embedding-3`` family; custom
    servers and other official models are left to their native dimension.
    """
    if not is_official_openai(settings.embed_base_url):
        return None
    model = (settings.embed_model or DEFAULT_OPENAI_MODEL).lower()
    if not model.startswith("text-embedding-3"):
        return None
    return settings.embed_dim


class EmbeddingConfigError(RuntimeError):
    pass


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _cutoff_iso(delta: timedelta) -> str:
    return (
        (datetime.now(timezone.utc) - delta)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class EmbeddingProvider(Protocol):
    name: str
    model: str
    declared_dim: int | None

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalEmbeddingProvider:
    name = "local"

    def __init__(
        self,
        *,
        model: str = DEFAULT_LOCAL_MODEL,
        cache_dir: str | Path | None = None,
        model_obj: object | None = None,
    ) -> None:
        if model_obj is None:
            try:
                import fastembed  # noqa: F401
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise EmbeddingConfigError(
                    "the fastembed package is required for "
                    "MEMSERV_EMBED_BACKEND=local; install "
                    "memserv-mcp[embeddings-local]"
                ) from exc
        self.model = model
        self.declared_dim = LOCAL_DIM if model == DEFAULT_LOCAL_MODEL else None
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        self._model = model_obj

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            kwargs: dict[str, object] = {"model_name": self.model}
            if self._cache_dir:
                kwargs["cache_dir"] = self._cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        return [[float(value) for value in vector] for vector in model.embed(texts)]


class OpenAIEmbeddingProvider:
    name = "openai"

    def __init__(
        self,
        *,
        model: str = DEFAULT_OPENAI_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        dimensions: int | None = None,
        client: object | None = None,
    ) -> None:
        if client is None:
            if not api_key and is_official_openai(base_url):
                raise EmbeddingConfigError(
                    "OPENAI_API_KEY is required for the official OpenAI "
                    "endpoint; set MEMSERV_EMBED_BASE_URL for a keyless "
                    "compatible server or provide a key"
                )
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise EmbeddingConfigError(
                    "the openai package is required for "
                    "MEMSERV_EMBED_BACKEND=openai; install "
                    "memserv-mcp[embeddings-openai]"
                ) from exc
            kwargs: dict[str, object] = {
                "api_key": api_key or "not-needed",
                "timeout": timeout,
            }
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)  # type: ignore[arg-type]
        self.model = model
        self.base_url = base_url
        self.declared_dim = (
            dimensions
            if dimensions is not None
            else (OPENAI_DIM if model == DEFAULT_OPENAI_MODEL else None)
        )
        self.dimensions = dimensions
        self.timeout = timeout
        self._client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        output: list[list[float]] = []
        for start in range(0, len(texts), 100):
            batch = texts[start : start + 100]
            kwargs: dict[str, object] = {
                "model": self.model,
                "input": batch,
                "timeout": self.timeout,
            }
            if self.dimensions is not None:
                kwargs["dimensions"] = self.dimensions
            response = self._client.embeddings.create(**kwargs)  # type: ignore[attr-defined]
            data = sorted(response.data, key=lambda item: item.index)
            output.extend(
                [[float(value) for value in item.embedding] for item in data]
            )
        return output


class EmbeddingService:
    def __init__(
        self,
        *,
        db_path: str | Path,
        backend: str = "none",
        provider: EmbeddingProvider | None = None,
        model: str | None = None,
        base_url: str | None = None,
        dim: int | None = None,
        configured_dim: int | None = None,
        embed_ephemeral: bool = False,
        backfill: int = 200,
    ) -> None:
        if backend not in ("none", "local", "openai"):
            raise EmbeddingConfigError(
                f"MEMSERV_EMBED_BACKEND must be none, local, or openai; got {backend!r}"
            )
        if (backend == "none") != (provider is None):
            raise EmbeddingConfigError("embedding backend and provider disagree")

        self.db_path = str(db_path)
        self.backend = backend
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.dim = dim or (provider.declared_dim if provider is not None else None)
        self.configured_dim = configured_dim
        self.config_error: str | None = None
        if (
            provider is not None
            and configured_dim is not None
            and provider.declared_dim is not None
            and provider.declared_dim != configured_dim
        ):
            self.config_error = (
                f"MEMSERV_EMBED_DIM={configured_dim} does not match "
                f"{model or provider.model}'s {provider.declared_dim} dimensions; "
                "fix or remove MEMSERV_EMBED_DIM"
            )
            self.status = "config_error"
            self.last_error = self.config_error
        self.embed_ephemeral = embed_ephemeral
        self.backfill = max(0, int(backfill))
        if self.config_error is None:
            self.status = "disabled" if backend == "none" else "unchecked"
        self.last_error = self.config_error

        self._queue: queue.Queue[str | None] = queue.Queue()
        self._idle = threading.Event()
        self._idle.set()
        self._thread: threading.Thread | None = None
        self._started = False
        self._stopping = False
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()

    @classmethod
    def disabled(cls, db_path: str | Path) -> "EmbeddingService":
        return cls(db_path=db_path, backend="none", provider=None)

    @classmethod
    def from_settings(cls, settings: Settings) -> "EmbeddingService":
        backend = (settings.embed_backend or "none").lower()
        if backend == "none":
            return cls.disabled(settings.db_path)
        if backend == "local":
            model = settings.embed_model or DEFAULT_LOCAL_MODEL
            provider: EmbeddingProvider = LocalEmbeddingProvider(
                model=model, cache_dir=settings.model_dir
            )
        elif backend == "openai":
            model = settings.embed_model or DEFAULT_OPENAI_MODEL
            provider = OpenAIEmbeddingProvider(
                model=model,
                api_key=settings.openai_api_key,
                base_url=settings.embed_base_url,
                dimensions=_openai_api_dimensions(settings),
            )
        else:
            raise EmbeddingConfigError(
                f"unknown embedding backend {backend!r}; use none, local, or openai"
            )
        return cls(
            db_path=settings.db_path,
            backend=backend,
            provider=provider,
            model=model,
            base_url=settings.embed_base_url,
            dim=settings.embed_dim or provider.declared_dim,
            configured_dim=settings.embed_dim,
            embed_ephemeral=settings.embed_ephemeral,
            backfill=settings.embed_backfill,
        )

    @property
    def active(self) -> bool:
        return self.backend != "none" and self.provider is not None

    # -- lifecycle ---------------------------------------------------------

    def start(self, conn: sqlite3.Connection) -> None:
        if not self.active or self._started:
            return
        if self.config_error is not None:
            raise EmbeddingConfigError(self.config_error)
        try:
            vector.load_extension(conn)
        except vector.VectorError as exc:
            raise EmbeddingConfigError(str(exc)) from exc

        meta = self._read_meta(conn)
        if meta is None and vector.table_exists(conn):
            raise self._mismatch(
                "an existing vector table has no embedding metadata"
            )

        # A dimension already known from configuration, the provider, or the
        # stored metadata is enough to start. Probe synchronously only when the
        # dimension is genuinely unknown, so the default local/OpenAI setups
        # can finish the MCP handshake before a cold model download.
        known_dim = self.configured_dim or self.dim
        if known_dim is None and meta is not None and meta["dim"] is not None:
            known_dim = int(meta["dim"])
        probe_dim = None
        if known_dim is None:
            probe_dim = self._probe()
            known_dim = probe_dim
        dim = known_dim
        if dim is None:
            raise EmbeddingConfigError(
                "could not determine embedding dimension; set MEMSERV_EMBED_DIM"
            )
        if self.configured_dim is not None and dim != self.configured_dim:
            raise self._config_mismatch(
                f"MEMSERV_EMBED_DIM={self.configured_dim} but the model "
                f"produced {dim} dimensions"
            )
        if meta is not None:
            if meta["backend"] != self.backend:
                raise self._mismatch(
                    f"embedding backend changed from {meta['backend']!r} "
                    f"to {self.backend!r}"
                )
            if meta["model"] != self.model:
                raise self._mismatch(
                    f"embedding model changed from {meta['model']!r} "
                    f"to {self.model!r}"
                )
            if meta["dim"] != dim:
                raise self._mismatch(
                    f"embedding dimension changed from {meta['dim']} to {dim}"
                )

        self.dim = dim
        with self._cache_lock:
            self._query_cache.clear()
        table_existed = vector.table_exists(conn)
        vector.ensure_schema(conn, dim)
        self._write_meta(conn)
        vector.purge_missing(conn)
        if not table_existed:
            conn.execute(
                "UPDATE memories SET embedding_state = 'pending', "
                "embedding_model = ? WHERE deleted_at IS NULL "
                "AND (retention = 'durable' OR ? = 1)",
                (self.model, int(self.embed_ephemeral)),
            )
        self._reset_stale(conn)
        self._mark_unembedded(conn)
        self._stopping = False
        self._start_worker()
        self._enqueue_backfill(conn)
        if self._queue.unfinished_tasks == 0:
            self._idle.set()
        self._started = True

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stopping = True
        self._queue.put(None)
        thread.join(timeout=15)
        if thread.is_alive():  # pragma: no cover - defensive
            logger.warning("embedding worker did not stop within 15s")
        self._thread = None
        self._started = False

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until queued embeddings are processed (used by tests)."""
        return self._idle.wait(timeout)

    # -- enqueue / worker --------------------------------------------------

    def enqueue_uid(self, uid: str) -> None:
        if not self.active or self._thread is None:
            return
        self._idle.clear()
        self._queue.put(uid)

    def _start_worker(self) -> None:
        if self._thread is not None:
            return
        self._idle.clear()
        self._thread = threading.Thread(
            target=self._worker_loop, name="memserv-embed", daemon=True
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        conn = db.connect(self.db_path)
        try:
            vector.load_extension(conn)
            stop_after = False
            while not stop_after:
                uid = self._queue.get()
                if uid is None:
                    self._queue.task_done()
                    break
                batch = [uid]
                while len(batch) < WORKER_BATCH:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._queue.task_done()
                        stop_after = True
                        break
                    batch.append(nxt)
                try:
                    self._process_batch(conn, batch)
                except Exception as exc:  # noqa: BLE001 - worker must survive
                    self._mark_failed(conn, batch, exc)
                finally:
                    for _ in batch:
                        self._queue.task_done()
                    if self._queue.unfinished_tasks == 0:
                        if not self._stopping:
                            self._refill_backfill(conn)
                        if self._queue.unfinished_tasks == 0:
                            self._idle.set()
        finally:
            conn.close()

    def _process_batch(
        self, conn: sqlite3.Connection, batch: Sequence[str]
    ) -> None:
        uids = list(dict.fromkeys(batch))
        placeholders = ",".join("?" for _ in uids)
        rows = list(
            conn.execute(
                "SELECT id, uid, content, content_hash, namespace_id FROM memories "
                f"WHERE uid IN ({placeholders}) AND deleted_at IS NULL "
                "AND embedding_state = 'pending'",
                uids,
            )
        )
        if not rows:
            return

        # Claim only rows whose content is still the version we selected.
        claimed: list[sqlite3.Row] = []
        with self._write(conn):
            for row in rows:
                cursor = conn.execute(
                    "UPDATE memories SET embedding_state = 'inflight' "
                    "WHERE id = ? AND embedding_state = 'pending' "
                    "AND content_hash = ?",
                    (int(row["id"]), row["content_hash"]),
                )
                if cursor.rowcount:
                    claimed.append(row)
        if not claimed:
            return

        try:
            vectors = self.provider.embed(  # type: ignore[union-attr]
                [_embed_text(row["content"]) for row in claimed]
            )
            if len(vectors) != len(claimed):
                raise EmbeddingConfigError(
                    f"provider returned {len(vectors)} vectors for "
                    f"{len(claimed)} texts"
                )
            with self._write(conn):
                for row, embedding in zip(claimed, vectors):
                    if len(embedding) != self.dim:
                        raise EmbeddingConfigError(
                            f"vector has {len(embedding)} dimensions, "
                            f"expected {self.dim}"
                        )
                    cursor = conn.execute(
                        "UPDATE memories SET embedding_state = 'ok', "
                        "embedding_model = ? WHERE id = ? "
                        "AND embedding_state = 'inflight' "
                        "AND content_hash = ? AND deleted_at IS NULL",
                        (self.model, int(row["id"]), row["content_hash"]),
                    )
                    if cursor.rowcount:
                        vector.upsert(
                            conn,
                            int(row["id"]),
                            int(row["namespace_id"]),
                            embedding,
                        )
        except Exception as exc:  # noqa: BLE001 - degrade this batch only
            self._mark_failed_rows(conn, claimed, exc)
            return
        self._mark_ok()

    def _mark_failed_rows(
        self, conn: sqlite3.Connection, rows: Sequence[sqlite3.Row], exc: Exception
    ) -> None:
        message = f"{type(exc).__name__}: {exc}"[:400]
        try:
            with self._write(conn):
                for row in rows:
                    conn.execute(
                        "UPDATE memories SET embedding_state = 'failed', "
                        "embedding_model = ? WHERE id = ? "
                        "AND embedding_state IN ('pending','inflight') "
                        "AND content_hash = ? AND deleted_at IS NULL",
                        (self.model, int(row["id"]), row["content_hash"]),
                    )
        except Exception as inner:  # noqa: BLE001 - never kill the worker
            logger.warning("could not record embedding failure: %s", inner)
        self._degrade(f"embedding failed: {message}")

    def _mark_failed(
        self, conn: sqlite3.Connection, batch: Sequence[str], exc: Exception
    ) -> None:
        message = f"{type(exc).__name__}: {exc}"[:400]
        try:
            placeholders = ",".join("?" for _ in batch)
            with self._write(conn):
                conn.execute(
                    "UPDATE memories SET embedding_state = 'failed', "
                    "embedding_model = ? "
                    f"WHERE uid IN ({placeholders}) "
                    "AND embedding_state IN ('pending','inflight') "
                    "AND deleted_at IS NULL",
                    [self.model, *batch],
                )
        except Exception as inner:  # noqa: BLE001 - never kill the worker
            logger.warning("could not record embedding failure: %s", inner)
        self._degrade(f"embedding failed: {message}")

    def _mark_ok(self) -> None:
        self.status = "ok"
        self.last_error = None

    def _degrade(self, message: str) -> None:
        self.status = "degraded"
        self.last_error = message[:400]
        logger.warning(message)

    @contextmanager
    def _write(self, conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
        attempts = 6
        for attempt in range(attempts):
            try:
                conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or attempt == attempts - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        else:
            try:
                conn.execute("COMMIT")
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    # -- startup maintenance ----------------------------------------------

    def _read_meta(self, conn: sqlite3.Connection) -> dict[str, object] | None:
        rows = conn.execute(
            "SELECT key, value FROM meta WHERE key IN "
            "('embed_backend','embed_model','embed_dim')"
        )
        data = {row["key"]: row["value"] for row in rows}
        if "embed_backend" not in data:
            return None
        return {
            "backend": data.get("embed_backend"),
            "model": data.get("embed_model"),
            "dim": int(data["embed_dim"]) if data.get("embed_dim") else None,
        }

    def _write_meta(self, conn: sqlite3.Connection) -> None:
        values = {
            "embed_backend": self.backend,
            "embed_model": self.model or "",
            "embed_dim": str(self.dim or 0),
            "embed_updated_at": _now_iso(),
        }
        conn.executemany(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            list(values.items()),
        )

    def _reset_stale(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "UPDATE memories SET embedding_state = 'pending' "
            "WHERE embedding_state = 'inflight' AND updated_at <= ?",
            (_cutoff_iso(STALE_INFLIGHT),),
        )

    def _mark_unembedded(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "UPDATE memories SET embedding_state = 'pending', embedding_model = ? "
            "WHERE deleted_at IS NULL AND embedding_state = 'disabled' "
            "AND (retention = 'durable' OR ? = 1)",
            (self.model, int(self.embed_ephemeral)),
        )

    def _enqueue_backfill(self, conn: sqlite3.Connection) -> None:
        self._refill_backfill(conn)

    def _refill_backfill(self, conn: sqlite3.Connection) -> int:
        """Queue the next batch of pending rows; the worker repeats until none."""
        if self.backfill <= 0 or self._stopping:
            return 0
        rows = conn.execute(
            "SELECT uid FROM memories WHERE deleted_at IS NULL "
            "AND embedding_state = 'pending' "
            "ORDER BY created_at, id LIMIT ?",
            (self.backfill,),
        ).fetchall()
        for row in rows:
            self.enqueue_uid(row["uid"])
        return len(rows)

    def _probe(self) -> int | None:
        try:
            vectors = self.provider.embed(["memserv embedding probe"])  # type: ignore[union-attr]
            if not vectors or not vectors[0]:
                raise EmbeddingConfigError("provider returned an empty embedding")
            return len(vectors[0])
        except Exception as exc:  # noqa: BLE001 - runtime degradation
            self._degrade(
                f"embedding probe failed: {type(exc).__name__}: {exc}"
            )
            return None

    def _mismatch(self, detail: str) -> EmbeddingConfigError:
        return EmbeddingConfigError(
            f"{detail}; run `memserv reindex` to rebuild the vector index"
        )

    def _config_mismatch(self, detail: str) -> EmbeddingConfigError:
        return EmbeddingConfigError(
            f"{detail}; fix or remove MEMSERV_EMBED_DIM and restart"
        )

    # -- query / delete ----------------------------------------------------

    def embed_query(self, text: str) -> list[float] | None:
        if not self.active:
            return None
        with self._cache_lock:
            cached = self._query_cache.get(text)
            if cached is not None:
                self._query_cache.move_to_end(text)
                return list(cached)
        try:
            vectors = self.provider.embed([_embed_text(text)])  # type: ignore[union-attr]
            if not vectors or not vectors[0]:
                raise EmbeddingConfigError("provider returned an empty embedding")
            embedding = [float(value) for value in vectors[0]]
            if self.dim is not None and len(embedding) != self.dim:
                raise EmbeddingConfigError(
                    f"query vector has {len(embedding)} dimensions, "
                    f"expected {self.dim}"
                )
        except Exception as exc:  # noqa: BLE001 - degrade to lexical
            self._degrade(
                f"query embedding failed: {type(exc).__name__}: {exc}"
            )
            return None
        with self._cache_lock:
            self._query_cache[text] = embedding
            self._query_cache.move_to_end(text)
            while len(self._query_cache) > QUERY_CACHE_SIZE:
                self._query_cache.popitem(last=False)
        self._mark_ok()
        return embedding

    def delete(self, conn: sqlite3.Connection, memory_id: int) -> None:
        try:
            if not vector.table_exists(conn):
                return
            if not self.active:
                vector.load_extension(conn)
            vector.delete(conn, memory_id)
            if not self.active:
                conn.execute(
                    "UPDATE memories SET embedding_state = 'disabled', "
                    "embedding_model = NULL WHERE id = ?",
                    (memory_id,),
                )
        except Exception as exc:  # noqa: BLE001 - never block a write
            if self.active:
                self._degrade(
                    f"could not delete vector row: {type(exc).__name__}: {exc}"
                )
            else:
                logger.debug("could not delete stale vector row: %s", exc)

    def vector_rows(self, conn: sqlite3.Connection) -> int:
        if not self.active:
            return 0
        try:
            return vector.count(conn)
        except Exception:  # noqa: BLE001 - stats must not fail
            return 0

    # -- reindex -----------------------------------------------------------

    def reindex(self, conn: sqlite3.Connection) -> ReindexResult:
        if not self.active:
            raise EmbeddingConfigError(
                "no embedding backend is configured; set "
                "MEMSERV_EMBED_BACKEND=local or openai"
            )
        if self.config_error is not None:
            raise EmbeddingConfigError(self.config_error)
        was_started = self._started
        if was_started:
            self.stop()
        try:
            return self._reindex_body(conn)
        finally:
            if was_started:
                self._started = False
                try:
                    self.start(conn)
                except Exception as exc:  # noqa: BLE001 - keep server usable
                    logger.warning(
                        "could not restart embedding worker after reindex: %s", exc
                    )

    def _reindex_body(self, conn: sqlite3.Connection) -> ReindexResult:
        try:
            vector.load_extension(conn)
        except vector.VectorError as exc:
            raise EmbeddingConfigError(str(exc)) from exc

        try:
            vectors = self.provider.embed([_embed_text("memserv embedding probe")])  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001 - distinct config/runtime error
            raise EmbeddingConfigError(
                f"embedding probe failed: {type(exc).__name__}: {exc}"
            ) from exc
        if not vectors or not vectors[0]:
            raise EmbeddingConfigError("provider returned an empty embedding")
        dim = len(vectors[0])
        if self.configured_dim is not None and dim != self.configured_dim:
            raise self._config_mismatch(
                f"MEMSERV_EMBED_DIM={self.configured_dim} but the model "
                f"produced {dim} dimensions"
            )
        self.dim = dim

        with self._cache_lock:
            self._query_cache.clear()

        vector.drop_schema(conn)
        vector.ensure_schema(conn, dim)
        self._write_meta(conn)

        with self._write(conn):
            conn.execute(
                "UPDATE memories SET "
                "embedding_state = CASE "
                "  WHEN deleted_at IS NOT NULL THEN 'disabled' "
                "  WHEN retention = 'durable' OR ? = 1 THEN 'pending' "
                "  ELSE 'disabled' END, "
                "embedding_model = CASE "
                "  WHEN deleted_at IS NULL AND (retention = 'durable' OR ? = 1) "
                "  THEN ? ELSE NULL END",
                (int(self.embed_ephemeral), int(self.embed_ephemeral), self.model),
            )

        embedded = 0
        failed = 0
        while True:
            rows = list(
                conn.execute(
                    "SELECT id, uid, content, namespace_id, updated_at "
                    "FROM memories WHERE deleted_at IS NULL "
                    "AND embedding_state = 'pending' "
                    "ORDER BY created_at, id LIMIT ?",
                    (WORKER_BATCH,),
                )
            )
            if not rows:
                break
            ids = [int(row["id"]) for row in rows]
            placeholders = ",".join("?" for _ in ids)
            try:
                batch_vectors = self.provider.embed(  # type: ignore[union-attr]
                    [_embed_text(row["content"]) for row in rows]
                )
                if len(batch_vectors) != len(rows):
                    raise EmbeddingConfigError(
                        f"provider returned {len(batch_vectors)} vectors "
                        f"for {len(rows)} texts"
                    )
                with self._write(conn):
                    for row, embedding in zip(rows, batch_vectors):
                        if len(embedding) != self.dim:
                            raise EmbeddingConfigError(
                                f"vector has {len(embedding)} dimensions, "
                                f"expected {self.dim}"
                            )
                        vector.upsert(
                            conn,
                            int(row["id"]),
                            int(row["namespace_id"]),
                            embedding,
                        )
                        conn.execute(
                            "UPDATE memories SET embedding_state = 'ok', "
                            "embedding_model = ? WHERE id = ? AND deleted_at IS NULL",
                            (self.model, int(row["id"])),
                        )
                embedded += len(rows)
            except Exception as exc:  # noqa: BLE001 - report partial progress
                failed += len(rows)
                try:
                    with self._write(conn):
                        conn.execute(
                            f"UPDATE memories SET embedding_state = 'failed' "
                            f"WHERE id IN ({placeholders})",
                            ids,
                        )
                except Exception:  # noqa: BLE001
                    pass
                self._degrade(
                    f"reindex failed: {type(exc).__name__}: {exc}"
                )
                break

        vector.purge_missing(conn)
        pending = int(
            conn.execute(
                "SELECT COUNT(*) FROM memories WHERE deleted_at IS NULL "
                "AND embedding_state = 'pending'"
            ).fetchone()[0]
        )
        if failed == 0:
            self.status = "ok"
            self.last_error = None
        return ReindexResult(
            backend=self.backend,
            model=self.model or "",
            dim=self.dim or 0,
            embedded=embedded,
            failed=failed,
            pending=pending,
            vector_rows=vector.count(conn),
            status=self.status,
        )

    # -- stats -------------------------------------------------------------

    def stats(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "model": self.model,
            "dim": self.dim,
            "status": self.status,
            "error": self.last_error,
        }
