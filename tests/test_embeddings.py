from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from memserv import db, vector
from memserv.embed import (
    EmbeddingConfigError,
    EmbeddingService,
    LocalEmbeddingProvider,
    OpenAIEmbeddingProvider,
)
from memserv.models import MemorizeItem
from memserv.repo import Repository

GROUPS = (
    ("pytest", "test", "tests", "suite", "spec"),
    ("deploy", "deployment", "ship", "fly", "release"),
    ("user", "prefers", "tabs", "spaces", "style"),
    ("memory", "remember", "recall", "forget"),
)


class FakeEmbeddingProvider:
    name = "fake"

    def __init__(self, dim: int = 4, model: str = "fake-1", fail: bool = False):
        self.dim = dim
        self.model = model
        self.declared_dim = dim
        self.fail = fail
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedding backend down")
        vectors = []
        for text in texts:
            lower = text.lower()
            values = [0.0] * self.dim
            for index, group in enumerate(GROUPS):
                if index >= self.dim:
                    break
                if any(word in lower for word in group):
                    values[index] = 1.0
            norm = math.sqrt(sum(value * value for value in values))
            if norm:
                values = [value / norm for value in values]
            vectors.append(values)
        return vectors


def write(repo: Repository, content: str, **kwargs):
    return repo.memorize(MemorizeItem(content=content, **kwargs))


def make_repo(
    tmp_path: Path,
    project: Path,
    provider: FakeEmbeddingProvider,
    *,
    embed_ephemeral: bool = False,
    db_path: Path | None = None,
    init: bool = True,
    backfill: int = 200,
) -> Repository:
    path = db_path or (tmp_path / "embed.db")
    service = EmbeddingService(
        db_path=path,
        backend="local",
        provider=provider,
        model=provider.model,
        dim=provider.dim,
        configured_dim=provider.dim,
        embed_ephemeral=embed_ephemeral,
        backfill=backfill,
    )
    repo = Repository(path, project_root=project, embedding=service)
    if init:
        repo.init()
    return repo


def test_openai_provider_batches_and_orders_embeddings() -> None:
    class Embeddings:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            size = len(kwargs["input"])
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=index, embedding=[float(index), 1.0])
                    for index in reversed(range(size))
                ]
            )

    client = SimpleNamespace(embeddings=Embeddings())
    provider = OpenAIEmbeddingProvider(
        model="embed-test", client=client, dimensions=2
    )
    vectors = provider.embed(["a", "b"])
    assert vectors == [[0.0, 1.0], [1.0, 1.0]]
    assert client.embeddings.calls[0]["model"] == "embed-test"
    assert client.embeddings.calls[0]["input"] == ["a", "b"]
    assert client.embeddings.calls[0]["dimensions"] == 2
    assert provider.declared_dim == 2

    provider.embed([f"text-{index}" for index in range(101)])
    assert len(client.embeddings.calls) == 3  # one prior + two batches


def test_local_provider_accepts_injected_model() -> None:
    class Model:
        def embed(self, texts):
            return [[0.1, 0.2] for _ in texts]

    provider = LocalEmbeddingProvider(model="custom", model_obj=Model())
    assert provider.declared_dim is None
    assert provider.embed(["x"]) == [[0.1, 0.2]]


def test_start_uses_a_known_dimension_without_probing(
    tmp_path: Path, project: Path
) -> None:
    provider = FakeEmbeddingProvider(dim=4)
    service = EmbeddingService(
        db_path=tmp_path / "cold.db",
        backend="local",
        provider=provider,
        model=provider.model,
        dim=provider.dim,
        configured_dim=provider.dim,
    )
    repo = Repository(tmp_path / "cold.db", project_root=project, embedding=service)
    try:
        repo.init()
        assert provider.calls == 0
        assert service.dim == 4
        assert service.status == "unchecked"
    finally:
        repo.close()


def test_worker_embeds_writes_and_stats(tmp_path: Path, project: Path) -> None:
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider())
    try:
        result = write(repo, "we ship via fly")
        assert result.stored
        assert repo.embedding.flush(5)

        row = repo.connection().execute(
            "SELECT embedding_state, embedding_model FROM memories WHERE uid = ?",
            (result.uid,),
        ).fetchone()
        assert row["embedding_state"] == "ok"
        assert row["embedding_model"] == "fake-1"

        stats = repo.stats()
        assert stats.embed_backend == "local"
        assert stats.embed_model == "fake-1"
        assert stats.embed_dim == 4
        assert stats.embedding_counts.get("ok") == 1
        assert stats.vector_rows == 1
        assert stats.embed_status == "ok"
    finally:
        repo.close()


def test_hybrid_and_vector_modes_find_semantic_match(
    tmp_path: Path, project: Path
) -> None:
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider())
    try:
        shipped = write(repo, "we ship via fly")
        global_mem = write(repo, "user prefers tabs", namespace="global")
        assert repo.embedding.flush(5)

        assert repo.recall("deployment", mode="lexical").count == 0

        vector_only = repo.recall("deployment", mode="vector")
        assert vector_only.mode == "vector"
        assert vector_only.count >= 1
        assert vector_only.memories[0].uid == shipped.uid

        hybrid = repo.recall("deployment", mode="hybrid")
        assert hybrid.mode == "hybrid"
        assert hybrid.count >= 1
        assert hybrid.memories[0].uid == shipped.uid

        automatic = repo.recall("deployment", mode="auto")
        assert automatic.mode == "hybrid"
        assert automatic.memories[0].uid == shipped.uid

        project_only = repo.recall("deployment", scope="project", mode="vector")
        assert {card.uid for card in project_only.memories} == {shipped.uid}

        global_only = repo.recall("deployment", scope="global", mode="vector")
        assert {card.uid for card in global_only.memories} == {global_mem.uid}
    finally:
        repo.close()


def test_hybrid_match_all_filters_partial_vector_hits(
    tmp_path: Path, project: Path
) -> None:
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider())
    try:
        complete = write(repo, "deployment fly ship")
        write(repo, "deployment notes only")
        assert repo.embedding.flush(5)

        strict = repo.recall("deployment fly", mode="hybrid", match="all")
        assert [card.uid for card in strict.memories] == [complete.uid]
    finally:
        repo.close()


def test_hybrid_pagination_reports_more_exactly(
    tmp_path: Path, project: Path
) -> None:
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider())
    try:
        for number in range(3):
            write(repo, f"deployment ship note {number}")
        assert repo.embedding.flush(5)

        first = repo.recall("deployment", mode="hybrid", limit=2)
        assert first.total is None
        assert first.has_more is True
        assert first.next_offset == 2

        second = repo.recall("deployment", mode="hybrid", limit=2, offset=2)
        assert second.count == 1
        assert second.has_more is False
        assert second.next_offset is None
    finally:
        repo.close()


def test_failure_degrades_to_lexical(tmp_path: Path, project: Path) -> None:
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider(fail=True))
    try:
        result = write(repo, "pytest runs the tests")
        assert result.stored
        assert repo.embedding.flush(5)

        stats = repo.stats()
        assert stats.embed_status == "degraded"
        assert stats.embed_error
        assert stats.embedding_counts.get("failed") == 1
        assert stats.vector_rows == 0

        hybrid = repo.recall("pytest", mode="hybrid")
        assert hybrid.count == 1
        assert hybrid.mode == "lexical"
        assert hybrid.degraded is True

        with pytest.raises(ValueError, match="embedding backend failed"):
            repo.recall("pytest", mode="vector")
    finally:
        repo.close()


def test_dimension_and_model_guard(tmp_path: Path, project: Path) -> None:
    db_path = tmp_path / "guard.db"
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider(dim=4), db_path=db_path)
    try:
        write(repo, "we ship via fly")
        assert repo.embedding.flush(5)
    finally:
        repo.close()

    conn = db.connect(db_path)
    try:
        wrong_dim = EmbeddingService(
            db_path=db_path,
            backend="local",
            provider=FakeEmbeddingProvider(dim=8),
            model="fake-1",
            dim=8,
        )
        with pytest.raises(EmbeddingConfigError, match="reindex"):
            wrong_dim.start(conn)
        wrong_dim.stop()

        wrong_model = EmbeddingService(
            db_path=db_path,
            backend="local",
            provider=FakeEmbeddingProvider(dim=4, model="fake-2"),
            model="fake-2",
            dim=4,
        )
        with pytest.raises(EmbeddingConfigError, match="reindex"):
            wrong_model.start(conn)
        wrong_model.stop()

        rebuilt = wrong_dim.reindex(conn)
        assert rebuilt.dim == 8
        assert rebuilt.embedded == 1
        assert rebuilt.failed == 0
        assert rebuilt.vector_rows == 1

        wrong_dim.start(conn)
        assert wrong_dim.status == "ok"
        wrong_dim.stop()
    finally:
        conn.close()


def test_configured_dim_mismatch_is_a_config_error_not_a_reindex_loop(
    tmp_path: Path, project: Path
) -> None:
    provider = FakeEmbeddingProvider(dim=4)
    service = EmbeddingService(
        db_path=tmp_path / "config.db",
        backend="local",
        provider=provider,
        model=provider.model,
        dim=4,
        configured_dim=8,
    )
    assert service.status == "config_error"
    assert "MEMSERV_EMBED_DIM" in (service.last_error or "")

    conn = db.connect(tmp_path / "config.db")
    try:
        with pytest.raises(EmbeddingConfigError) as start_error:
            service.start(conn)
        assert "MEMSERV_EMBED_DIM" in str(start_error.value)
        assert "reindex" not in str(start_error.value)

        with pytest.raises(EmbeddingConfigError) as reindex_error:
            service.reindex(conn)
        assert "MEMSERV_EMBED_DIM" in str(reindex_error.value)
        assert "reindex" not in str(reindex_error.value)
    finally:
        service.stop()
        conn.close()

    repo = Repository(tmp_path / "config.db", project_root=project, embedding=service)
    repo.init(start_embeddings=False)
    stats = repo.stats()
    assert stats.embed_status == "config_error"
    assert "MEMSERV_EMBED_DIM" in (stats.embed_error or "")
    repo.close()


def test_backfill_drains_beyond_the_batch_limit(
    tmp_path: Path, project: Path
) -> None:
    db_path = tmp_path / "backfill-large.db"
    plain = Repository(db_path, project_root=project)
    plain.init()
    try:
        for number in range(120):
            write(plain, f"backfill row {number} with some words")
    finally:
        plain.close()

    repo = make_repo(
        tmp_path,
        project,
        FakeEmbeddingProvider(),
        db_path=db_path,
        backfill=25,
    )
    try:
        assert repo.embedding.flush(20)
        stats = repo.stats()
        assert stats.embedding_counts.get("ok") == 120
        assert stats.pending_embeddings == 0
        assert stats.vector_rows == 120
    finally:
        repo.close()


def test_update_reembeds_and_forget_removes_vector(
    tmp_path: Path, project: Path
) -> None:
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider())
    try:
        result = write(repo, "we ship via fly")
        assert repo.embedding.flush(5)
        assert repo.embedding.vector_rows(repo.connection()) == 1

        updated = repo.update_memory(result.uid, content="user prefers tabs")
        assert updated.updated is True
        assert repo.embedding.flush(5)
        assert repo.embedding.vector_rows(repo.connection()) == 1

        row = repo.connection().execute(
            "SELECT id, namespace_id, embedding_state FROM memories WHERE uid = ?",
            (result.uid,),
        ).fetchone()
        assert row["embedding_state"] == "ok"
        hits = vector.knn(
            repo.connection(), [0.0, 0.0, 1.0, 0.0], int(row["namespace_id"]), 5
        )
        assert hits[0][0] == int(row["id"])
        assert hits[0][1] == pytest.approx(0.0, abs=1e-5)

        assert repo.forget_uid(result.uid).count == 1
        assert repo.embedding.vector_rows(repo.connection()) == 0
    finally:
        repo.close()


def test_ephemeral_is_not_embedded_by_default(
    tmp_path: Path, project: Path
) -> None:
    provider = FakeEmbeddingProvider()
    repo = make_repo(tmp_path, project, provider)
    try:
        durable = write(repo, "pytest runs the suite")
        ephemeral = write(
            repo, "user scratch note", retention="ephemeral", ttl="1h"
        )
        assert repo.embedding.flush(5)

        rows = {
            row["uid"]: row["embedding_state"]
            for row in repo.connection().execute(
                "SELECT uid, embedding_state FROM memories"
            )
        }
        assert rows[durable.uid] == "ok"
        assert rows[ephemeral.uid] == "disabled"
        assert repo.embedding.vector_rows(repo.connection()) == 1
    finally:
        repo.close()


def test_repository_reindex_restarts_worker(tmp_path: Path, project: Path) -> None:
    repo = make_repo(tmp_path, project, FakeEmbeddingProvider())
    try:
        write(repo, "we ship via fly")
        assert repo.embedding.flush(5)
        assert repo.stats().vector_rows == 1

        rebuilt = repo.reindex_embeddings()
        assert rebuilt.embedded == 1
        assert rebuilt.failed == 0
        assert rebuilt.vector_rows == 1
        assert repo.embedding.flush(5)
        assert repo.stats().embed_status == "ok"

        found = repo.recall("deployment", mode="vector")
        assert found.count == 1
    finally:
        repo.close()


def test_backfills_rows_written_before_embeddings(
    tmp_path: Path, project: Path
) -> None:
    db_path = tmp_path / "backfill.db"
    plain = Repository(db_path, project_root=project)
    plain.init()
    try:
        result = write(plain, "we ship via fly")
        assert result.stored
    finally:
        plain.close()

    repo = make_repo(
        tmp_path, project, FakeEmbeddingProvider(), db_path=db_path
    )
    try:
        assert repo.embedding.flush(5)
        row = repo.connection().execute(
            "SELECT embedding_state FROM memories WHERE uid = ?",
            (result.uid,),
        ).fetchone()
        assert row["embedding_state"] == "ok"
        assert repo.embedding.vector_rows(repo.connection()) == 1
    finally:
        repo.close()


def test_openai_embedding_provider_allows_keyless_custom_endpoint(
    monkeypatch,
) -> None:
    import sys
    import types

    fake_openai = types.ModuleType("openai")

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    fake_openai.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    provider = OpenAIEmbeddingProvider(
        model="m", api_key=None, base_url="https://home.example/v1"
    )
    assert provider._client.kwargs["api_key"] == "not-needed"

    with pytest.raises(EmbeddingConfigError, match="official OpenAI"):
        OpenAIEmbeddingProvider(model="m", api_key=None)


def test_openai_dimensions_only_for_supported_models() -> None:
    from memserv.config import Settings
    from memserv.embed import _openai_api_dimensions

    assert (
        _openai_api_dimensions(
            Settings(
                embed_model="text-embedding-ada-002",
                embed_dim=1536,
            )
        )
        is None
    )
    assert (
        _openai_api_dimensions(
            Settings(
                embed_model="TEXT-EMBEDDING-3-SMALL",
                embed_dim=1024,
                embed_base_url="https://API.OPENAI.COM/v1",
            )
        )
        == 1024
    )


def test_openai_embedding_requires_a_key_for_the_official_host(
    monkeypatch,
) -> None:
    import sys
    import types

    fake_openai = types.ModuleType("openai")

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    fake_openai.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    with pytest.raises(EmbeddingConfigError, match="official OpenAI"):
        OpenAIEmbeddingProvider(
            model="m", api_key=None, base_url="https://api.openai.com/v1"
        )
