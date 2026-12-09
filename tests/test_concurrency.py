from __future__ import annotations

import threading

from memserv.models import MemorizeItem
from memserv.repo import Repository

THREADS = 6
PER_THREAD = 10


def test_concurrent_writes_and_reads(repo: Repository) -> None:
    errors: list[BaseException] = []
    barrier = threading.Barrier(THREADS)

    def worker(index: int) -> None:
        try:
            barrier.wait()
            for item in range(PER_THREAD):
                result = repo.memorize(
                    MemorizeItem(content=f"thread {index} fact {item}")
                )
                assert result.stored is True
            assert repo.recall("thread").count > 0
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(index,)) for index in range(THREADS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors
    stats = repo.stats()
    assert stats.live == THREADS * PER_THREAD


def test_concurrent_slot_replace_keeps_one_live_row(repo: Repository) -> None:
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def worker(index: int) -> None:
        try:
            barrier.wait()
            for item in range(5):
                result = repo.memorize(
                    MemorizeItem(
                        content=f"value {index}-{item}",
                        slot_key="shared.slot",
                        on_conflict="replace",
                    )
                )
                assert result.stored is True
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors
    live = repo.connection().execute(
        "SELECT COUNT(*) AS n FROM memories "
        "WHERE slot_key = 'shared.slot' AND deleted_at IS NULL"
    ).fetchone()["n"]
    assert live == 1
    assert repo.get_by_key("shared.slot").count == 1
