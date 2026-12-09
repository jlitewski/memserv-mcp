from __future__ import annotations

import math
from pathlib import Path

import pytest

from memserv.embed import EmbeddingService
from memserv.models import MemorizeItem
from memserv.repo import Repository

ENTRIES: dict[str, tuple[str, str]] = {
    "pytest": ("The test suite runs with pytest -q", "procedure"),
    "uv": ("Dependencies are managed with uv", "procedure"),
    "deploy": ("Deployments target fly.io in the sjc region", "procedure"),
    "tabs": ("The user prefers tabs over spaces", "preference"),
    "wal": ("SQLite memory is stored in WAL mode", "fact"),
    "rules": ("Policy rules live in the global.md rules file", "fact"),
    "embed": ("Embeddings use BAAI bge-small-en-v1.5 on CPU", "fact"),
    "ttl": ("Ephemeral scratch notes expire via TTL", "fact"),
    "prime": ("Session start calls prime before recall", "procedure"),
    "scope": ("Project roots are detected by .git or pyproject.toml", "fact"),
}

CASES: list[tuple[str, list[str]]] = [
    ("test command", ["pytest"]),
    ("dependency management", ["uv"]),
    ("where do we deploy", ["deploy"]),
    ("tabs or spaces", ["tabs"]),
    ("sqlite mode", ["wal"]),
    ("policy file", ["rules"]),
    ("embedding model", ["embed"]),
    ("scratch expiry", ["ttl"]),
    ("session bootstrap", ["prime"]),
    ("project root", ["scope"]),
]

GROUPS = (
    ("pytest", "test", "tests", "suite", "spec"),
    ("uv", "dependency", "dependencies", "managed"),
    ("deploy", "deployments", "fly", "region"),
    ("tabs", "spaces", "preference"),
    ("sqlite", "wal", "database"),
    ("rules", "policy", "global"),
    ("embedding", "embeddings", "bge", "model", "cpu"),
    ("ttl", "scratch", "ephemeral", "expire"),
    ("prime", "session", "bootstrap"),
    ("project", "root", "pyproject", "git"),
)


class KeywordProvider:
    name = "fake"
    model = "eval-fake"
    declared_dim = len(GROUPS)
    dim = len(GROUPS)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            lower = text.lower()
            values = [
                1.0 if any(word in lower for word in group) else 0.0
                for group in GROUPS
            ]
            norm = math.sqrt(sum(value * value for value in values))
            if norm:
                values = [value / norm for value in values]
            vectors.append(values)
        return vectors


def seed(repo: Repository) -> dict[str, str]:
    uids: dict[str, str] = {}
    for label, (content, kind) in ENTRIES.items():
        result = repo.memorize(MemorizeItem(content=content, kind=kind))
        assert result.stored is True
        uids[label] = result.uid
    return uids


def evaluate(
    repo: Repository,
    uids: dict[str, str],
    *,
    mode: str,
    k: int = 5,
) -> tuple[float, float, list[int | None]]:
    ranks: list[int | None] = []
    for query, labels in CASES:
        relevant = {uids[label] for label in labels}
        result = repo.recall(query, mode=mode, limit=k)
        rank = next(
            (
                position
                for position, card in enumerate(result.memories, start=1)
                if card.uid in relevant
            ),
            None,
        )
        ranks.append(rank)
    recall_at_k = sum(1 for rank in ranks if rank is not None) / len(ranks)
    mrr = sum(1.0 / rank for rank in ranks if rank is not None) / len(ranks)
    return recall_at_k, mrr, ranks


def test_lexical_retrieval_quality(repo: Repository) -> None:
    uids = seed(repo)
    recall_at_5, mrr, ranks = evaluate(repo, uids, mode="lexical")

    assert recall_at_5 >= 0.9, ranks
    assert mrr >= 0.8, ranks


def test_hybrid_retrieval_quality(tmp_path: Path, project: Path) -> None:
    pytest.importorskip("sqlite_vec")

    service = EmbeddingService(
        db_path=tmp_path / "eval.db",
        backend="local",
        provider=KeywordProvider(),
        model="eval-fake",
        dim=len(GROUPS),
        configured_dim=len(GROUPS),
    )
    repo = Repository(
        tmp_path / "eval.db",
        project_root=project,
        embedding=service,
    )
    repo.init()
    try:
        uids = seed(repo)
        assert repo.embedding.flush(5)

        lexical_recall, lexical_mrr, lexical_ranks = evaluate(
            repo, uids, mode="lexical"
        )
        hybrid_recall, hybrid_mrr, hybrid_ranks = evaluate(
            repo, uids, mode="hybrid"
        )
        vector_recall, vector_mrr, vector_ranks = evaluate(
            repo, uids, mode="vector"
        )

        assert hybrid_recall >= 0.9, hybrid_ranks
        assert hybrid_mrr >= 0.8, hybrid_ranks
        assert vector_recall >= 0.8, vector_ranks
        assert vector_mrr >= 0.7, vector_ranks
        assert hybrid_recall >= lexical_recall - 1e-9, (
            lexical_ranks,
            hybrid_ranks,
        )
        assert hybrid_mrr >= lexical_mrr - 1e-9, (lexical_ranks, hybrid_ranks)
    finally:
        repo.close()
