"""Tests for the read-only count of collections whose next dream is due."""

import datetime
from unittest.mock import patch

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.dreamer.dream_due import count_due_dreams
from src.schemas import DreamType
from src.utils.work_unit import construct_work_unit_key


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


async def _make_collection(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    internal_metadata: dict[str, object] | None = None,
) -> models.Collection:
    workspace, peer = sample_data
    collection = models.Collection(
        observer=peer.name,
        observed=peer.name,
        workspace_name=workspace.name,
        internal_metadata=internal_metadata or {},
    )
    db_session.add(collection)
    await db_session.commit()
    return collection


async def _make_session(
    db_session: AsyncSession,
    workspace_name: str,
    configuration: dict[str, object] | None = None,
) -> str:
    session = models.Session(
        name=f"s-{generate_nanoid()}",
        workspace_name=workspace_name,
        configuration=configuration or {},
    )
    db_session.add(session)
    await db_session.commit()
    return session.name


async def _insert_docs(
    db_session: AsyncSession,
    collection: models.Collection,
    level: str,
    count: int,
    *,
    age_minutes: int = 0,
    session_name: str | None = None,
    sessionless: bool = False,
) -> None:
    if session_name is None and not sessionless:
        session_name = await _make_session(db_session, collection.workspace_name)
    created_at = _now() - datetime.timedelta(minutes=age_minutes)
    for _ in range(count):
        db_session.add(
            models.Document(
                content="test",
                level=level,
                workspace_name=collection.workspace_name,
                observer=collection.observer,
                observed=collection.observed,
                session_name=session_name,
                created_at=created_at,
            )
        )
    await db_session.commit()


async def _insert_dream_item(
    db_session: AsyncSession,
    collection: models.Collection,
    *,
    age_minutes: int,
    processed: bool,
    error: str | None = None,
) -> None:
    work_unit_key = construct_work_unit_key(
        collection.workspace_name,
        {
            "task_type": "dream",
            "observer": collection.observer,
            "observed": collection.observed,
            "dream_type": DreamType.OMNI.value,
        },
    )
    db_session.add(
        models.QueueItem(
            work_unit_key=work_unit_key,
            payload={"task_type": "dream"},
            task_type="dream",
            workspace_name=collection.workspace_name,
            processed=processed,
            error=error,
            created_at=_now() - datetime.timedelta(minutes=age_minutes),
        )
    )
    await db_session.commit()


@pytest.fixture(autouse=True)
def _pin_dream_config():  # pyright: ignore[reportUnusedFunction]
    with (
        patch("src.dreamer.dream_due.settings.DREAM.ENABLED", True),
        patch("src.dreamer.dream_due.settings.DREAM.DOCUMENT_THRESHOLD", 50),
        patch("src.dreamer.dream_due.settings.DREAM.ENABLED_TYPES", ["omni"]),
        patch("src.dreamer.dream_due.settings.DREAM.IDLE_TIMEOUT_MINUTES", 60),
        patch("src.dreamer.dream_due.settings.DREAM.MIN_HOURS_BETWEEN_DREAMS", 8),
    ):
        yield


@pytest.mark.asyncio
class TestCountDueDreams:
    async def test_below_threshold_is_not_due(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 30, age_minutes=90)

        assert await count_due_dreams(db_session) == 0

    async def test_derived_levels_do_not_count(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 30, age_minutes=90)
        await _insert_docs(db_session, collection, "deductive", 40, age_minutes=90)

        assert await count_due_dreams(db_session) == 0

    async def test_threshold_met_but_not_idle_is_not_due(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """A collection still receiving documents is not idle yet."""
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=1)

        assert await count_due_dreams(db_session) == 0

    async def test_threshold_met_and_idle_is_due(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)

        assert await count_due_dreams(db_session) == 1

    async def test_documents_since_last_dream_uses_stored_count(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(
            db_session, sample_data, {"dream": {"last_dream_document_count": 40}}
        )
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)

        assert await count_due_dreams(db_session) == 0

    async def test_min_hours_gate_blocks_a_recent_dream(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        last_dream_at = (_now() - datetime.timedelta(hours=2)).isoformat()
        collection = await _make_collection(
            db_session, sample_data, {"dream": {"last_dream_at": last_dream_at}}
        )
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)

        assert await count_due_dreams(db_session) == 0

    async def test_naive_last_dream_at_is_read_as_utc(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """A stored timestamp with no offset must gate, not raise."""
        naive = (_now() - datetime.timedelta(hours=2)).replace(tzinfo=None).isoformat()
        collection = await _make_collection(
            db_session, sample_data, {"dream": {"last_dream_at": naive}}
        )
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)

        assert await count_due_dreams(db_session) == 0

    async def test_pending_dream_item_blocks(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)
        await _insert_dream_item(
            db_session, collection, age_minutes=10, processed=False
        )

        assert await count_due_dreams(db_session) == 0

    async def test_failed_dream_waits_for_new_documents(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Without this the count never returns to zero."""
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)
        await _insert_dream_item(
            db_session, collection, age_minutes=80, processed=True, error="boom"
        )

        assert await count_due_dreams(db_session) == 0

    async def test_failed_dream_retries_after_new_documents(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)
        await _insert_dream_item(
            db_session, collection, age_minutes=80, processed=True, error="boom"
        )
        await _insert_docs(db_session, collection, "explicit", 1, age_minutes=70)

        assert await count_due_dreams(db_session) == 1

    async def test_sessionless_documents_are_not_due(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """The deriver's own enqueue path refuses these, so they must not count."""
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(
            db_session, collection, "explicit", 60, age_minutes=90, sessionless=True
        )

        assert await count_due_dreams(db_session) == 0

    async def test_newest_document_decides_the_session(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=120)

        assert await count_due_dreams(db_session) == 1

        await _insert_docs(
            db_session, collection, "explicit", 1, age_minutes=90, sessionless=True
        )

        assert await count_due_dreams(db_session) == 0

    async def test_session_with_dreams_disabled_is_not_due(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """A dream the enqueue path would refuse must not be counted."""
        collection = await _make_collection(db_session, sample_data)
        session_name = await _make_session(
            db_session,
            collection.workspace_name,
            {"dream": {"enabled": False}},
        )
        await _insert_docs(
            db_session,
            collection,
            "explicit",
            60,
            age_minutes=90,
            session_name=session_name,
        )

        assert await count_due_dreams(db_session) == 0

    async def test_dreams_disabled_globally_returns_zero(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)

        with patch("src.dreamer.dream_due.settings.DREAM.ENABLED", False):
            assert await count_due_dreams(db_session) == 0

    async def test_card_refresh_is_never_counted(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await _make_collection(db_session, sample_data)
        await _insert_docs(db_session, collection, "explicit", 60, age_minutes=90)

        with patch(
            "src.dreamer.dream_due.settings.DREAM.ENABLED_TYPES", ["card_refresh"]
        ):
            assert await count_due_dreams(db_session) == 0


@pytest.mark.asyncio
class TestWorkListBacklog:
    """A pair whose work list is still behind is due without new conclusions."""

    @staticmethod
    async def _dreamed(
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
        *,
        backlog: int,
        dreamed_hours_ago: float = 9,
    ) -> models.Collection:
        last_dream_at = _now() - datetime.timedelta(hours=dreamed_hours_ago)
        collection = await _make_collection(
            db_session,
            sample_data,
            {
                "dream": {
                    "last_dream_at": last_dream_at.isoformat(),
                    # Below the threshold: only the backlog can make it due.
                    "last_dream_document_count": 55,
                    "work_list_backlog": backlog,
                }
            },
        )
        minutes_ago = int(dreamed_hours_ago * 60)
        await _insert_docs(
            db_session, collection, "explicit", 60, age_minutes=minutes_ago + 30
        )
        await _insert_dream_item(
            db_session, collection, age_minutes=minutes_ago + 5, processed=True
        )
        return collection

    async def test_backlog_is_due_once_the_gate_passes(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        await self._dreamed(db_session, sample_data, backlog=5)
        assert await count_due_dreams(db_session) == 1

    async def test_no_backlog_waits_for_new_conclusions(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        await self._dreamed(db_session, sample_data, backlog=0)
        assert await count_due_dreams(db_session) == 0

    async def test_backlog_respects_the_min_hours_gate(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        await self._dreamed(db_session, sample_data, backlog=5, dreamed_hours_ago=2)
        assert await count_due_dreams(db_session) == 0

    async def test_backlog_dream_already_queued_is_not_due_again(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        collection = await self._dreamed(db_session, sample_data, backlog=5)
        await _insert_dream_item(db_session, collection, age_minutes=1, processed=False)
        assert await count_due_dreams(db_session) == 0


@pytest.mark.asyncio
async def test_due_scan_respects_stable_session_window_and_existing_timer(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    from unittest.mock import AsyncMock, Mock

    from src.config import settings
    from src.dreamer.dream_due import enqueue_due_dreams, find_due_dreams
    from src.dreamer.dream_scheduler import DreamWindow, window_release_time

    monkeypatch.setattr(settings.DREAM, "WINDOW_JITTER_MINUTES", 180)
    collection = await _make_collection(db_session, sample_data)
    session = models.Session(
        workspace_name=collection.workspace_name,
        name=f"late-{generate_nanoid()}",
        h_metadata={
            "dream_window": {"start_hour": 22, "end_hour": 6, "timezone": "UTC"}
        },
    )
    db_session.add(session)
    await db_session.commit()
    await _insert_docs(
        db_session,
        collection,
        "explicit",
        60,
        age_minutes=120,
        session_name=session.name,
    )
    opening = (_now() + datetime.timedelta(days=1)).replace(
        hour=22, minute=0, second=0, microsecond=0
    )
    window = DreamWindow(22, 6, "UTC")
    [candidate] = await find_due_dreams(db_session, now=opening)
    due = window_release_time(window, opening, candidate.work_unit_key)
    assert opening < due < opening + datetime.timedelta(hours=3)
    assert due == window_release_time(
        window, opening + datetime.timedelta(hours=4), candidate.work_unit_key
    )
    # Several collections in one session must not all release together.
    assert len({window_release_time(window, opening, str(i)) for i in range(12)}) == 12
    assert not await find_due_dreams(
        db_session, check_allowed_window=True, now=due - datetime.timedelta(seconds=1)
    )
    assert await find_due_dreams(db_session, check_allowed_window=True, now=due) == [
        candidate
    ]
    assert not await find_due_dreams(
        db_session, check_allowed_window=True, now=opening + datetime.timedelta(hours=8)
    )
    scheduler = Mock()
    timer = Mock()
    timer.done.return_value = False
    scheduler.pending_dreams = {candidate.work_unit_key: timer}
    with (
        patch("src.dreamer.dream_due.get_dream_scheduler", return_value=scheduler),
        patch("src.deriver.enqueue.enqueue_dream", new_callable=AsyncMock) as enqueue,
    ):
        assert await enqueue_due_dreams(now=due) == 0
        scheduler.pending_dreams.clear()
        enqueue.return_value = True
        assert await enqueue_due_dreams(now=due) == 1
        assert enqueue.await_args.kwargs["session_scoped"] is False
    monkeypatch.setattr(settings.DREAM, "WINDOW_JITTER_MINUTES", 0)
    assert await find_due_dreams(
        db_session, check_allowed_window=True, now=opening
    ) == [candidate]
