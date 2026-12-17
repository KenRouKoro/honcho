"""Every multi-row write to ``queue`` locks in id order or skips locked rows.

Session and workspace deletion, and a worker's batch completion, lock queue rows
in id order (``crud.deriver.queue_ids_locked_in_order``). A predicate UPDATE or
DELETE locks rows in whatever order its plan scans them, so against an
id-ordered writer over overlapping rows it can deadlock. Each multi-row writer
here therefore locks in id order, or, for the reconciler's cleanup, skips rows
another transaction holds.

"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from typing import Any

import pytest
from sqlalchemy import event, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src import models
from src.deriver.queue_manager import QueueManager
from src.reconciler.queue_cleanup import cleanup_queue_items
from src.utils.queue_payload import RETRY_ATTEMPTS_PAYLOAD_KEY

SeedWorkUnit = Callable[..., Awaitable[list[models.QueueItem]]]


@pytest.fixture
def seed_work_unit(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
) -> SeedWorkUnit:
    async def seed(
        key: str, *, token_counts: tuple[int, ...], processed: bool = False
    ) -> list[models.QueueItem]:
        items = [
            models.QueueItem(
                task_type="representation",
                workspace_name=sample_data[0].name,
                work_unit_key=key,
                payload={"token_count": count},
                processed=processed,
            )
            for count in token_counts
        ]
        db_session.add_all(items)
        await db_session.commit()
        return items

    return seed


# The table may be schema-qualified (public.queue) depending on DB_SCHEMA.
QUEUE_WRITE = re.compile(r"^(UPDATE|DELETE FROM) (\w+\.)?queue ")
ID_ORDER_LOCK = re.compile(r"ORDER BY (\w+\.)?queue\.id FOR UPDATE\)")
SKIP_LOCKED = re.compile(r"FOR UPDATE SKIP LOCKED\)")


@contextmanager
def captured_queue_writes(engine: AsyncEngine) -> Generator[list[str]]:
    """The UPDATE and DELETE statements on ``queue`` sent while the block runs."""
    statements: list[str] = []

    def record(
        _conn: Any, _cursor: Any, statement: str, *_args: Any, **_kwargs: Any
    ) -> None:
        head = " ".join(statement.split())
        if QUEUE_WRITE.match(head):
            statements.append(head)

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", record)


async def _rows(
    db: AsyncSession, work_unit_key: str
) -> list[tuple[int, bool, str | None, dict[str, Any]]]:
    result = await db.execute(
        select(
            models.QueueItem.id,
            models.QueueItem.processed,
            models.QueueItem.error,
            models.QueueItem.payload,
        )
        .where(models.QueueItem.work_unit_key == work_unit_key)
        .order_by(models.QueueItem.id)
        .execution_options(populate_existing=True)
    )
    return [tuple(row) for row in result.all()]


@pytest.mark.asyncio
async def test_clearing_retry_attempts_locks_in_id_order(
    db_engine: AsyncEngine, db_session: AsyncSession, seed_work_unit: SeedWorkUnit
) -> None:
    key = "representation:retry-clear:unit"
    other = "representation:retry-clear:other"
    items = await seed_work_unit(key, token_counts=(1, 1, 1))
    other_items = await seed_work_unit(other, token_counts=(1,))
    await db_session.execute(
        update(models.QueueItem)
        .where(models.QueueItem.id.in_([i.id for i in items + other_items]))
        .values(payload={RETRY_ATTEMPTS_PAYLOAD_KEY: 2, "keep": True})
    )
    await db_session.commit()

    with captured_queue_writes(db_engine) as statements:
        await QueueManager()._clear_work_unit_retry_attempts(key)  # pyright: ignore[reportPrivateUsage]

    assert len(statements) == 1 and ID_ORDER_LOCK.search(statements[0])
    assert [row[3] for row in await _rows(db_session, key)] == [{"keep": True}] * 3
    # Another unit's counter is untouched.
    assert (await _rows(db_session, other))[0][3] == {
        RETRY_ATTEMPTS_PAYLOAD_KEY: 2,
        "keep": True,
    }


@pytest.mark.asyncio
async def test_quarantining_an_invalid_key_locks_in_id_order(
    db_engine: AsyncEngine, db_session: AsyncSession, seed_work_unit: SeedWorkUnit
) -> None:
    key = "not-a-valid-key"
    await seed_work_unit(key, token_counts=(1, 1))
    await seed_work_unit("representation:invalid:other", token_counts=(1,))

    with captured_queue_writes(db_engine) as statements:
        await QueueManager()._mark_invalid_work_unit_as_errored(  # pyright: ignore[reportPrivateUsage]
            key, ValueError("unparsable")
        )

    assert len(statements) == 1 and ID_ORDER_LOCK.search(statements[0])
    rows = await _rows(db_session, key)
    assert [(processed, error) for _, processed, error, _ in rows] == [
        (True, "ValueError: unparsable")
    ] * 2
    other = await _rows(db_session, "representation:invalid:other")
    assert [(processed, error) for _, processed, error, _ in other] == [(False, None)]


@pytest.mark.asyncio
async def test_cleanup_skips_a_row_another_transaction_holds(
    db_engine: AsyncEngine, db_session: AsyncSession, seed_work_unit: SeedWorkUnit
) -> None:
    key = "representation:cleanup:unit"
    held, *free = await seed_work_unit(key, token_counts=(1, 1, 1), processed=True)
    sessions = async_sessionmaker(db_engine, expire_on_commit=False)

    async with sessions() as holder:
        # Stands in for a session deletion that has locked this row.
        await holder.execute(
            text("SELECT id FROM queue WHERE id = :id FOR UPDATE"), {"id": held.id}
        )
        with captured_queue_writes(db_engine) as statements:
            # Without SKIP LOCKED this waits for the holder and times out.
            deleted = await asyncio.wait_for(cleanup_queue_items(), timeout=10)
        assert len(statements) == 1 and SKIP_LOCKED.search(statements[0])
        assert deleted == len(free)
        assert [row[0] for row in await _rows(db_session, key)] == [held.id]
        await holder.rollback()

    # The skipped row goes on the next pass.
    assert await cleanup_queue_items() == 1
    assert await _rows(db_session, key) == []
