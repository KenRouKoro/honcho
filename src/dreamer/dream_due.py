"""Due-dream detection and reconciler compensation enqueueing."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from logging import getLogger
from typing import Any, cast

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.dependencies import tracked_db
from src.dreamer.dream_scheduler import (
    WORK_LIST_BACKLOG_KEY,
    DreamWindow,
    clamp_wake_to_window,
    effective_dream_window,
    get_dream_scheduler,
    window_release_time,
)
from src.schemas import DreamType
from src.utils.config_helpers import get_configuration
from src.utils.work_unit import construct_work_unit_key

logger = getLogger(__name__)


@dataclass(frozen=True)
class DueDreamCandidate:
    """A collection whose next dream is due."""

    workspace_name: str
    observer: str
    observed: str
    dream_type: DreamType
    session_name: str
    documents_since_last_dream: int
    document_threshold: int

    @property
    def work_unit_key(self) -> str:
        return construct_work_unit_key(
            self.workspace_name,
            {
                "task_type": "dream",
                "observer": self.observer,
                "observed": self.observed,
                "dream_type": self.dream_type.value,
            },
        )


def _is_ignored_observed(peer_name: str) -> bool:
    return any(
        peer_name.startswith(prefix)
        for prefix in settings.DERIVER.IGNORED_OBSERVED_PREFIXES
        if prefix
    )


def _is_in_dream_window(window: DreamWindow | None, now: datetime) -> bool:
    """Return True when ``now`` falls inside ``window`` (or when no window is set)."""
    if window is None:
        return True
    clamped = clamp_wake_to_window(now, window.start_hour, window.end_hour, window.tz)
    return clamped <= now


async def find_due_dreams(
    db: AsyncSession,
    *,
    check_allowed_window: bool = False,
    now: datetime | None = None,
) -> list[DueDreamCandidate]:
    """Find collections past the threshold, idle timeout, min-hours gate, earlier attempts, and dream config."""
    dream_types = [
        DreamType(dream_type)
        for dream_type in settings.DREAM.ENABLED_TYPES
        if dream_type == DreamType.OMNI.value
    ]
    if not settings.DREAM.ENABLED or not dream_types:
        return []

    explicit_counts = (
        select(
            models.Document.workspace_name,
            models.Document.observer,
            models.Document.observed,
            func.count(models.Document.id).label("explicit_count"),
            func.max(models.Document.created_at).label("newest_created_at"),
            func.array_agg(
                aggregate_order_by(
                    models.Document.session_name,
                    models.Document.created_at.desc(),
                    models.Document.id.desc(),
                )
            )[1].label("newest_session_name"),
        )
        .where(
            models.Document.level == "explicit",
            models.Document.deleted_at.is_(None),
        )
        .group_by(
            models.Document.workspace_name,
            models.Document.observer,
            models.Document.observed,
        )
        .subquery()
    )

    rows = (
        await db.execute(
            select(
                models.Collection.workspace_name,
                models.Collection.observer,
                models.Collection.observed,
                models.Collection.internal_metadata,
                func.coalesce(explicit_counts.c.explicit_count, 0),
                explicit_counts.c.newest_created_at,
                explicit_counts.c.newest_session_name,
            ).outerjoin(
                explicit_counts,
                (models.Collection.workspace_name == explicit_counts.c.workspace_name)
                & (models.Collection.observer == explicit_counts.c.observer)
                & (models.Collection.observed == explicit_counts.c.observed),
            )
        )
    ).all()

    current_time = now or datetime.now(UTC)
    idle_cutoff = current_time - timedelta(minutes=settings.DREAM.IDLE_TIMEOUT_MINUTES)
    threshold = settings.DREAM.DOCUMENT_THRESHOLD
    candidates: dict[str, tuple[DueDreamCandidate, datetime]] = {}

    for row in rows:
        workspace_name = cast(str, row[0])
        observer = cast(str, row[1])
        observed = cast(str, row[2])
        internal_metadata = cast("dict[str, Any] | None", row[3])
        explicit_count = cast(int, row[4])
        newest_created_at = cast("datetime | None", row[5])
        newest_session_name = cast("str | None", row[6])

        if _is_ignored_observed(observed):
            continue

        dream_metadata: dict[str, Any] = (internal_metadata or {}).get("dream", {})
        since_last_dream = explicit_count - int(
            dream_metadata.get("last_dream_document_count", 0)
        )
        # The work list's backlog is due even without new conclusions: without
        # them, the attempt check below would never let the pair through again.
        backlog_since = (
            _parse_last_dream_at(dream_metadata.get("last_dream_at"))
            if int(dream_metadata.get(WORK_LIST_BACKLOG_KEY, 0) or 0) > 0
            else None
        )
        if (
            since_last_dream < settings.DREAM.DOCUMENT_THRESHOLD
            and backlog_since is None
        ):
            continue

        if newest_created_at is None or newest_created_at > idle_cutoff:
            continue

        if newest_session_name is None:
            continue

        last_dream_at = cast("str | None", dream_metadata.get("last_dream_at"))
        if last_dream_at and _within_min_hours_gate(last_dream_at, current_time):
            continue

        for dream_type in dream_types:
            candidate = DueDreamCandidate(
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                dream_type=dream_type,
                session_name=newest_session_name,
                documents_since_last_dream=since_last_dream,
                document_threshold=threshold,
            )
            candidates[candidate.work_unit_key] = (
                candidate,
                max(newest_created_at, backlog_since)
                if backlog_since is not None
                else newest_created_at,
            )

    if not candidates:
        return []

    attempt_rows = (
        await db.execute(
            select(
                models.QueueItem.work_unit_key,
                func.max(models.QueueItem.created_at),
            )
            .where(
                models.QueueItem.task_type == "dream",
                models.QueueItem.work_unit_key.in_(candidates.keys()),
            )
            .group_by(models.QueueItem.work_unit_key)
        )
    ).all()
    newest_attempts: dict[str, datetime] = {
        cast(str, row[0]): cast(datetime, row[1]) for row in attempt_rows
    }

    unattempted = [
        candidate
        for work_unit_key, (candidate, newest_created_at) in candidates.items()
        if work_unit_key not in newest_attempts
        or newest_attempts[work_unit_key] < newest_created_at
    ]
    if not unattempted:
        return []

    return await _filter_with_dreams_enabled(
        db,
        unattempted,
        check_allowed_window=check_allowed_window,
        now=current_time,
    )


async def count_due_dreams(db: AsyncSession) -> int:
    """Count collections past the threshold, the idle timeout, the min-hours gate, any earlier attempt, and the session's dream setting."""
    return len(await find_due_dreams(db, check_allowed_window=False))


async def enqueue_due_dreams(*, now: datetime | None = None) -> int:
    """Scan for due collections inside their allowed dream window and enqueue them.

    Recovers dreams whose in-memory ``DreamScheduler`` timers were lost across
    process restarts. Deduplication against in-progress/pending queue items is
    enforced inside ``enqueue_dream``.
    """
    if not settings.DREAM.ENABLED:
        return 0

    from src.deriver.enqueue import enqueue_dream

    async with tracked_db("reconciler.due_dreams", read_only=True) as db:
        due = await find_due_dreams(db, check_allowed_window=True, now=now)

    if not due:
        return 0

    enqueued = 0
    scheduler = get_dream_scheduler()
    for candidate in due:
        # Recovery only. An existing timer may still be waiting on activity
        # or may already be committing the same dream.
        if scheduler is not None:
            pending = scheduler.pending_dreams.get(candidate.work_unit_key)
            if pending is not None and not pending.done():
                continue
        try:
            inserted = await enqueue_dream(
                candidate.workspace_name,
                candidate.observer,
                candidate.observed,
                candidate.dream_type,
                session_name=candidate.session_name,
                session_scoped=False,
                trigger_reason="reconciler_due_scan",
                delay_reason="reconciler_compensation",
                documents_since_last_dream_at_schedule=candidate.documents_since_last_dream,
                document_threshold=candidate.document_threshold,
            )
            if inserted:
                enqueued += 1
        except Exception:
            logger.warning(
                "Failed to compensate-enqueue dream for %s/%s/%s",
                candidate.workspace_name,
                candidate.observer,
                candidate.observed,
                exc_info=True,
            )
    if enqueued:
        logger.info("Reconciler compensation scan enqueued %d due dream(s)", enqueued)
    return enqueued


async def _filter_with_dreams_enabled(
    db: AsyncSession,
    candidates: list[DueDreamCandidate],
    *,
    check_allowed_window: bool = False,
    now: datetime | None = None,
) -> list[DueDreamCandidate]:
    """Drop candidates whose resolved configuration has dreams turned off or are outside their allowed window."""
    workspace_names = {c.workspace_name for c in candidates}
    session_names = {c.session_name for c in candidates}

    workspaces = {
        workspace.name: workspace
        for workspace in (
            await db.execute(
                select(models.Workspace).where(
                    models.Workspace.name.in_(workspace_names)
                )
            )
        )
        .scalars()
        .all()
    }

    sessions: dict[tuple[str, str], models.Session] = {}
    if session_names:
        session_rows = (
            (
                await db.execute(
                    select(models.Session).where(
                        models.Session.workspace_name.in_(workspace_names),
                        models.Session.name.in_(session_names),
                    )
                )
            )
            .scalars()
            .all()
        )
        sessions = {
            (session.workspace_name, session.name): session for session in session_rows
        }

    current_time = now or datetime.now(UTC)
    enabled: list[DueDreamCandidate] = []
    for candidate in candidates:
        session = sessions.get((candidate.workspace_name, candidate.session_name))
        configuration = get_configuration(
            None,
            session,
            workspaces.get(candidate.workspace_name),
        )
        if not configuration.dream.enabled:
            continue
        if check_allowed_window:
            window = effective_dream_window(
                cast(dict[str, Any] | None, session.h_metadata) if session else None
            )
            if not _is_in_dream_window(window, current_time):
                continue
            if window is not None and current_time < window_release_time(
                window, current_time, candidate.work_unit_key
            ):
                continue
        enabled.append(candidate)
    return enabled


def _parse_last_dream_at(last_dream_at: Any) -> datetime | None:
    """The stored `last_dream_at` as an aware datetime, or None if unusable."""
    try:
        last_dream_time = datetime.fromisoformat(last_dream_at)
    except (ValueError, TypeError):
        return None
    if last_dream_time.tzinfo is None:
        last_dream_time = last_dream_time.replace(tzinfo=UTC)
    return last_dream_time


def _within_min_hours_gate(last_dream_at: str, now: datetime) -> bool:
    """True when the last dream is too recent for another one."""
    last_dream_time = _parse_last_dream_at(last_dream_at)
    if last_dream_time is None:
        return False

    hours_since = (now - last_dream_time).total_seconds() / 3600
    return hours_since < settings.DREAM.MIN_HOURS_BETWEEN_DREAMS
