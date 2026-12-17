import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import Enum
from functools import cache
from inspect import cleandoc as c
from typing import Any, TypedDict
from zoneinfo import ZoneInfo

from nanoid import generate as generate_nanoid
from sqlalchemy import DateTime, case, cast, func, select, update
from sqlalchemy.dialects.postgresql import JSONB, array
from sqlalchemy.ext.asyncio import AsyncSession

from src import schemas
from src.cache.client import cache as cache_client
from src.config import ConfiguredModelSettings, settings
from src.crud.message import observer_scope_clause
from src.crud.session import session_cache_key
from src.crud.write_receipt import SUMMARY_LONG, SUMMARY_SHORT, apply_summary_entry
from src.dependencies import tracked_db
from src.exceptions import EmptySummaryError, ResourceNotFoundException
from src.llm import HonchoLLMCallResponse, honcho_llm_call
from src.llm.types import (
    LLMTelemetryContext,
    degraded_response_parse_class,
    hit_output_cap,
)
from src.models import Message
from src.telemetry import prometheus_metrics
from src.telemetry.events import AgentToolSummaryCreatedEvent, emit
from src.telemetry.events.llm import CallPurpose
from src.telemetry.logging import (
    accumulate_metric,
    conditional_observe,
    log_token_usage_metrics,
)
from src.telemetry.prometheus.metrics import (
    SUMMARY_REJECTION_DEGENERATE,
    DeriverComponents,
    DeriverTaskTypes,
    TokenTypes,
)
from src.utils.formatting import utc_now_iso
from src.utils.retryable_errors import is_retryable_error
from src.utils.sanitization import strip_nul
from src.utils.tokens import estimate_tokens, tokenizer, track_deriver_input_tokens

from .. import crud, models

logger = logging.getLogger(__name__)


# TypedDict definitions for summary data
class Summary(TypedDict):
    """
    A summary object. Stored in session metadata and used in a session's get_context.

    Attributes:
        content: The summary text.
        message_id: The primary key ID of the message that this summary covers up to.
        summary_type: The type of summary (short or long).
        created_at: The timestamp of when the summary was created (ISO format string).
        token_count: The number of tokens in the summary text.
    """

    content: str
    message_id: int
    summary_type: str
    created_at: str
    token_count: int
    message_public_id: str


def to_schema_summary(s: Summary) -> schemas.Summary:
    return schemas.Summary(
        content=s["content"],
        message_id=s["message_id"],
        summary_type=s["summary_type"],
        created_at=s["created_at"],
        token_count=s["token_count"],
        message_public_id=s.get("message_public_id", ""),
    )


# Export the public functions
__all__ = [
    "get_summary",
    "get_both_summaries",
    "get_summarized_history",
    "get_session_context",
    "get_session_context_formatted",
    "SummaryType",
    "Summary",
    "to_schema_summary",
]


def _get_summary_model_config() -> ConfiguredModelSettings:
    return settings.SUMMARY.MODEL_CONFIG


# Configuration constants for summaries
MESSAGES_PER_SHORT_SUMMARY = settings.SUMMARY.MESSAGES_PER_SHORT_SUMMARY
MESSAGES_PER_LONG_SUMMARY = settings.SUMMARY.MESSAGES_PER_LONG_SUMMARY

SUMMARIES_KEY = "summaries"


# The prompt asks for this fraction of the per-call cap as a soft target. The rest
# is headroom: a cap equal to the target truncates summaries mid-sentence (#1204).
SUMMARY_TARGET_RATIO = 0.6


# The types of summary to store in the session metadata
class SummaryType(Enum):
    SHORT = "honcho_chat_summary_short"
    LONG = "honcho_chat_summary_long"


# The write-receipt entry kind each summary tier applies.
_RECEIPT_KIND = {SummaryType.SHORT: SUMMARY_SHORT, SummaryType.LONG: SUMMARY_LONG}


# Degeneration guard (#899). A model that loops until the output cap emits non-empty
# text, so the empty-check in _create_summary can't catch it. distinct-4 is chosen over
# zlib compression ratio because it is length-stable: measured 1.00 on clean prose from
# 3.7k-30k chars, while zlib drifts 2.17 -> 2.50 and would cross Whisper's 2.4 threshold
# on perfectly good long text. Against this PR's fixtures the #899 degenerate loop scores
# 0.003 while heavily templated but legitimate prose that also hits the cap scores 0.467,
# so 0.35 leaves the clean case a 1.33x margin and the degenerate case two orders below.
_DEGENERATE_NGRAM_N = 4
_DEGENERATE_DISTINCT_RATIO = 0.35


def _distinct_ngram_ratio(text: str, n: int = _DEGENERATE_NGRAM_N) -> float:
    """Fraction of n-grams in `text` that are unique. 1.0 = no repetition."""
    words = text.split()
    if len(words) < n:
        return 1.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams)


def _basic_fallback_summary(
    message_count: int, last_message_content_preview: str
) -> str:
    """Deterministic one-liner used when the LLM summary is unusable."""
    if message_count <= 0:
        return ""
    return (
        f"Conversation with {message_count} messages about "
        f"{last_message_content_preview}..."
    )


def short_summary_prompt(
    formatted_messages: str,
    target_tokens: int,
    previous_summary_text: str,
) -> str:
    """Generate the short summary prompt."""
    return c(f"""
You are a system that summarizes parts of a conversation to create a concise and accurate summary. Focus on capturing:

1. Key facts and information shared (focus on the most important explicit facts)
2. User preferences, opinions, and questions
3. Important context and requests
4. Core topics discussed

Rules:
- Write the summary in the primary language of the conversation (e.g. Simplified Chinese for Chinese chats), keeping proper nouns and code identifiers as-is.
- Distinguish real facts from group roleplay, persona quirks, jokes, and banter — do not record jokes or roleplay personas as real-world facts.
- If there is a previous summary, merge it with the new messages concisely, compressing older lower-priority details and dropping transient chatter rather than accumulating endlessly. Prioritize key facts and recent developments.

Provide a concise, factual summary that captures the essence of the conversation. Your summary should be detailed enough to serve as context for future messages, but brief enough to be helpful. Prefer a thorough chronological narrative over a list of bullet points.

Return only the summary without any explanation or meta-commentary.

<previous_summary>
{previous_summary_text}
</previous_summary>

<conversation>
{formatted_messages}
</conversation>

Aim for about {target_tokens} tokens. If needed, drop lower-priority detail to stay near that length.
""")


def long_summary_prompt(
    formatted_messages: str,
    target_tokens: int,
    previous_summary_text: str,
) -> str:
    """Generate the long summary prompt."""
    return c(f"""
You are a system that creates thorough, comprehensive summaries of conversations. Focus on capturing:

1. Key facts and information shared (focus on the most important explicit facts)
2. User preferences, opinions, and questions
3. Important context and requests
4. Core topics discussed in detail
5. Important themes and patterns across the conversation

Rules:
- Write the summary in the primary language of the conversation (e.g. Simplified Chinese for Chinese chats), keeping proper nouns and code identifiers as-is.
- Distinguish real facts from group roleplay, persona quirks, jokes, and banter — do not record jokes or roleplay personas as real-world facts.
- If there is a previous summary, merge it with the new messages concisely, compressing older lower-priority details and dropping transient chatter rather than accumulating endlessly. Prioritize key facts and recent developments.

Provide a thorough and detailed summary that captures the essence of the conversation. Your summary should serve as a comprehensive record of the important information in this conversation. Prefer an exhaustive chronological narrative over a list of bullet points.

Return only the summary without any explanation or meta-commentary.

<previous_summary>
{previous_summary_text}
</previous_summary>

<conversation>
{formatted_messages}
</conversation>

Aim for about {target_tokens} tokens. If needed, drop lower-priority detail to stay near that length.
""")


@cache
def estimate_short_summary_prompt_tokens() -> int:
    """Estimate tokens for the short summary prompt (without messages/previous_summary)."""
    try:
        return estimate_tokens(
            short_summary_prompt(
                formatted_messages="",
                target_tokens=0,
                previous_summary_text="",
            )
        )
    except Exception:
        # Return a rough estimate if estimation fails
        return 200


@cache
def estimate_long_summary_prompt_tokens() -> int:
    """Estimate tokens for the long summary prompt (without messages/previous_summary)."""
    try:
        return estimate_tokens(
            long_summary_prompt(
                formatted_messages="",
                target_tokens=0,
                previous_summary_text="",
            )
        )
    except Exception:
        # Return a rough estimate if estimation fails
        return 200


def _refuse_degraded_empty_summary(
    prompt: str,
) -> Callable[[HonchoLLMCallResponse[Any]], None]:
    """Build a ``validate_response`` hook that refuses a truncated or filtered
    empty summary inside the retried call. The fallback text for an empty
    summary is never saved, so accepting it would consume the boundary."""

    def validate(response: HonchoLLMCallResponse[Any]) -> None:
        # NUL-only output is empty once `_create_summary` strips it.
        if strip_nul(str(response.content)).strip():
            return
        parse_class = degraded_response_parse_class(response)
        if parse_class is not None:
            raise EmptySummaryError.for_prompt(
                prompt,
                parse_class=parse_class,
                finish_reasons=response.finish_reasons,
                output_tokens=response.output_tokens,
            )

    return validate


@conditional_observe(name="Create Short Summary")
async def create_short_summary(
    formatted_messages: str,
    input_tokens: int,
    previous_summary: str | None = None,
    *,
    workspace_name: str | None = None,
) -> HonchoLLMCallResponse[str]:
    # input_tokens indicates how many tokens the message list + previous summary take up.
    # Short summaries should be smaller than the content being summarized, so the target
    # scales with the input up to the cap.
    target_tokens = int(
        min(input_tokens, settings.SUMMARY.MAX_TOKENS_SHORT) * SUMMARY_TARGET_RATIO
    )

    if previous_summary:
        previous_summary_text = previous_summary
    else:
        previous_summary_text = "There is no previous summary -- the messages are the beginning of the conversation."

    prompt = short_summary_prompt(
        formatted_messages, target_tokens, previous_summary_text
    )

    # Mint a root span id.
    # No session_id or run_id for tracing
    trace_id = generate_nanoid()
    return await honcho_llm_call(
        model_config=_get_summary_model_config(),
        prompt=prompt,
        max_tokens=settings.SUMMARY.MAX_TOKENS_SHORT,
        validate_response=_refuse_degraded_empty_summary(prompt),
        telemetry=LLMTelemetryContext(
            workspace_name=workspace_name,
            call_purpose=CallPurpose.SUMMARY_SHORT.value,
            parent_category="summary",
            trace_id=trace_id,
            span_id=trace_id,
            track_name="Short Summary",
        ),
    )


@conditional_observe(name="Create Long Summary")
async def create_long_summary(
    formatted_messages: str,
    previous_summary: str | None = None,
    *,
    workspace_name: str | None = None,
) -> HonchoLLMCallResponse[str]:
    target_tokens = int(settings.SUMMARY.MAX_TOKENS_LONG * SUMMARY_TARGET_RATIO)

    if previous_summary:
        previous_summary_text = previous_summary
    else:
        previous_summary_text = "There is no previous summary -- the messages are the beginning of the conversation."

    prompt = long_summary_prompt(
        formatted_messages, target_tokens, previous_summary_text
    )

    # Mint a root span id.
    # No session_id or run_id for tracing
    trace_id = generate_nanoid()
    return await honcho_llm_call(
        model_config=_get_summary_model_config(),
        prompt=prompt,
        max_tokens=settings.SUMMARY.MAX_TOKENS_LONG,
        validate_response=_refuse_degraded_empty_summary(prompt),
        telemetry=LLMTelemetryContext(
            workspace_name=workspace_name,
            call_purpose=CallPurpose.SUMMARY_LONG.value,
            parent_category="summary",
            trace_id=trace_id,
            span_id=trace_id,
            track_name="Long Summary",
        ),
    )


async def summarize_if_needed(
    workspace_name: str,
    session_name: str,
    message_id: int,
    message_seq_in_session: int,
    message_public_id: str,
    configuration: schemas.ResolvedConfiguration,
    *,
    receipt_id: str | None = None,
) -> None:
    """
    Create short/long summaries if thresholds met.

    This function checks for both short and long summary needs independently,
    without assuming any relationship between their thresholds.

    Args:
        workspace_name: The workspace name
        session_name: The session name
        message_id: The message ID
        message_seq_in_session: The sequence number of the message in the session
        message_public_id: The public ID of the message
        configuration: The resolved configuration for the message
        receipt_id: Optional receipt completed when this tier is saved.
    """
    if configuration.summary.enabled is False:
        return

    should_create_long: bool = (
        message_seq_in_session % configuration.summary.messages_per_long_summary == 0
    )
    should_create_short: bool = (
        message_seq_in_session % configuration.summary.messages_per_short_summary == 0
    )

    if should_create_long is False and should_create_short is False:
        return

    # If both summaries need to be created, run them in parallel
    if should_create_long and should_create_short:

        async def create_long_summary_task():
            await _create_and_save_summary(
                workspace_name,
                session_name,
                message_id=message_id,
                message_seq_in_session=message_seq_in_session,
                message_public_id=message_public_id,
                summary_type=SummaryType.LONG,
                configuration=configuration,
                receipt_id=receipt_id,
            )
            accumulate_metric(
                f"summary_{workspace_name}_{message_id}",
                "long_summary_up_to_message",
                message_seq_in_session,
                "count",
            )

        async def create_short_summary_task():
            await _create_and_save_summary(
                workspace_name,
                session_name,
                message_id=message_id,
                message_seq_in_session=message_seq_in_session,
                message_public_id=message_public_id,
                summary_type=SummaryType.SHORT,
                configuration=configuration,
                receipt_id=receipt_id,
            )
            accumulate_metric(
                f"summary_{workspace_name}_{message_id}",
                "short_summary_up_to_message",
                message_seq_in_session,
                "count",
            )

        # Every long boundary is also a short one under the default cadence, so
        # this is how every long summary runs. Both finish before any failure is
        # raised, so one failing never cancels the other.
        long_result, short_result = await asyncio.gather(
            create_long_summary_task(),
            create_short_summary_task(),
            return_exceptions=True,
        )
        _raise_summary_failures(
            {SummaryType.LONG: long_result, SummaryType.SHORT: short_result},
            workspace_name=workspace_name,
            session_name=session_name,
            message_id=message_id,
        )
    else:
        # If only one summary needs to be created, run individually
        if should_create_long:
            await _create_and_save_summary(
                workspace_name,
                session_name,
                message_id=message_id,
                message_seq_in_session=message_seq_in_session,
                message_public_id=message_public_id,
                summary_type=SummaryType.LONG,
                configuration=configuration,
                receipt_id=receipt_id,
            )
            accumulate_metric(
                f"summary_{workspace_name}_{message_id}",
                "long_summary_up_to_message",
                message_seq_in_session,
                "count",
            )
        elif should_create_short:
            await _create_and_save_summary(
                workspace_name,
                session_name,
                message_id=message_id,
                message_seq_in_session=message_seq_in_session,
                message_public_id=message_public_id,
                summary_type=SummaryType.SHORT,
                configuration=configuration,
                receipt_id=receipt_id,
            )
            accumulate_metric(
                f"summary_{workspace_name}_{message_id}",
                "short_summary_up_to_message",
                message_seq_in_session,
                "count",
            )


def _raise_summary_failures(
    results: dict[SummaryType, BaseException | None],
    *,
    workspace_name: str,
    session_name: str,
    message_id: int,
) -> None:
    """Log every failed summary from a combined boundary, then raise one.

    A failure here used to be dropped unless it was an ``EmptySummaryError``, so
    the queue item completed and the summary for that window was lost for good
    (DEV-3159). Now any failure reaches the queue. A cancellation is re-raised
    first. Otherwise a transient error wins over a terminal one, because only
    transient errors are retried; the retry reruns both summaries, and one that
    was already saved skips itself. Between terminal errors, an
    ``EmptySummaryError`` wins, as before.

    The raised failure is logged at warning, since the queue reports it. Any
    other is logged at error, because it is reported nowhere else.

    Args:
        results: Each summary type's ``gather`` result, None when it succeeded
        workspace_name: Workspace name, for the log line
        session_name: Session name, for the log line
        message_id: The boundary message's ID, for the log line
    """
    failures = {
        summary_type: result
        for summary_type, result in results.items()
        if isinstance(result, BaseException)
    }
    if not failures:
        return
    for failure in failures.values():
        if not isinstance(failure, Exception):
            raise failure
    # Transient first, then a refusal (raised here before DEV-3159), then the rest.
    raised = min(
        failures.values(),
        key=lambda failure: (
            0
            if is_retryable_error(failure)
            else 1
            if isinstance(failure, EmptySummaryError)
            else 2
        ),
    )
    for summary_type, failure in failures.items():
        logger.log(
            logging.WARNING if failure is raised else logging.ERROR,
            "%s summary failed for message %s in session %s (workspace %s)",
            summary_type.name,
            message_id,
            session_name,
            workspace_name,
            exc_info=failure,
        )
    raise raised


async def _create_and_save_summary(
    workspace_name: str,
    session_name: str,
    *,
    message_id: int,
    message_seq_in_session: int,
    message_public_id: str,
    summary_type: SummaryType,
    configuration: schemas.ResolvedConfiguration,
    receipt_id: str | None = None,
) -> None:
    """
    Create a new summary and save it to the database.
    1. Get the latest summary
    2. Get the messages since the latest summary
    3. Generate a new summary using the messages and the previous summary
    4. Save the new summary to the database
    """

    logger.debug("Creating new %s summary", summary_type.name)
    summary_start = time.perf_counter()

    # Prompt scaffold tokens, without messages or previous summary. Cheap and
    # cached; used for the input budget below and for the telemetry after the
    # call.
    if summary_type == SummaryType.SHORT:
        prompt_tokens = estimate_short_summary_prompt_tokens()
    else:
        prompt_tokens = estimate_long_summary_prompt_tokens()

    async with tracked_db("summary.fetch_data") as db:
        latest_summary = await get_summary(
            db, workspace_name, session_name, summary_type
        )
        if latest_summary:
            latest_summary_message_id = latest_summary["message_id"]
            # Skip if latest summary already covers message.
            if latest_summary_message_id >= message_id:
                if receipt_id is not None:
                    await apply_summary_entry(
                        db,
                        receipt_id=receipt_id,
                        kind=_RECEIPT_KIND[summary_type],
                        summaries_key=SUMMARIES_KEY,
                        summary_label=summary_type.value,
                    )
                    await db.commit()
                return

        previous_summary_text = latest_summary["content"] if latest_summary else None

        # Calculate the sequence range for messages to summarize
        # We want to get the last N messages where N is the configured summary interval
        messages_per_summary = (
            configuration.summary.messages_per_long_summary
            if summary_type == SummaryType.LONG
            else configuration.summary.messages_per_short_summary
        )
        start_seq = max(message_seq_in_session - messages_per_summary + 1, 1)

        messages: list[Message] = await crud.get_messages_by_seq_range(
            db,
            workspace_name,
            session_name,
            start_seq=start_seq,
            end_seq=message_seq_in_session,
        )
        if not messages:
            logger.warning("No messages to summarize for message %s", message_id)
            return

        # The window is chosen by message count, so it can outgrow the model's
        # context window. Fit it to the input budget, dropping the oldest
        # messages first (DEV-3043).
        window_size = len(messages)
        message_budget = (
            settings.SUMMARY.MAX_INPUT_TOKENS
            - prompt_tokens
            - _count_prompt_tokens(previous_summary_text or "")
            - _PROMPT_SLACK_TOKENS
        )
        messages, formatted_messages, clipped = _fit_messages_to_budget(
            messages, message_budget
        )
        if not messages:
            logger.warning(
                "No room for messages in the %s summary for message %s: the "
                + "prompt and previous summary use the whole input budget of %s "
                + "tokens",
                summary_type.name,
                message_id,
                settings.SUMMARY.MAX_INPUT_TOKENS,
            )
            return
        if len(messages) < window_size:
            logger.warning(
                "Dropped the oldest %s of %s messages from the %s summary for "
                + "message %s to stay under the input budget of %s tokens",
                window_size - len(messages),
                window_size,
                summary_type.name,
                message_id,
                settings.SUMMARY.MAX_INPUT_TOKENS,
            )

        # Extract values before closing session
        last_message_id = messages[-1].id
        last_message_content_preview = messages[-1].content[:30]
        message_count = len(messages)

        # A clipped message is sent shorter than its stored count says.
        messages_tokens = (
            _count_prompt_tokens(formatted_messages)
            if clipped
            else sum([message.token_count for message in messages])
        )
        previous_summary_tokens = latest_summary["token_count"] if latest_summary else 0
        input_tokens = messages_tokens + previous_summary_tokens

    (
        new_summary,
        is_fallback,
        llm_input_tokens,
        llm_output_tokens,
    ) = await _create_summary(
        formatted_messages=formatted_messages,
        previous_summary_text=previous_summary_text,
        summary_type=summary_type,
        input_tokens=input_tokens,
        message_public_id=message_public_id,
        last_message_id=last_message_id,
        last_message_content_preview=last_message_content_preview,
        message_count=message_count,
        workspace_name=workspace_name,
    )

    # Step 3: Save to database with new transaction
    if not is_fallback:
        track_deriver_input_tokens(
            task_type=DeriverTaskTypes.SUMMARY,
            components={
                DeriverComponents.PROMPT: prompt_tokens,
                DeriverComponents.MESSAGES: messages_tokens,
                DeriverComponents.PREVIOUS_SUMMARY: previous_summary_tokens,
            },
        )

        # Track output tokens
        if settings.METRICS.ENABLED:
            prometheus_metrics.record_deriver_tokens(
                count=new_summary["token_count"],
                task_type=DeriverTaskTypes.SUMMARY.value,
                token_type=TokenTypes.OUTPUT.value,
                component=DeriverComponents.OUTPUT_TOTAL.value,
            )

        # Save summary to database with new transaction
        async with tracked_db("summary.save") as db:
            await _save_summary(
                db,
                new_summary,
                workspace_name,
                session_name,
                receipt_id=receipt_id,
            )

    accumulate_metric(
        f"summary_{workspace_name}_{message_id}",
        f"{summary_type.name}_summary_text",
        new_summary["content"],
        "blob",
    )
    accumulate_metric(
        f"summary_{workspace_name}_{message_id}",
        f"{summary_type.name}_summary_size",
        new_summary["token_count"],
        "tokens",
    )

    summary_duration = (time.perf_counter() - summary_start) * 1000
    accumulate_metric(
        f"summary_{workspace_name}_{message_id}",
        f"{summary_type.name}_summary_creation",
        summary_duration,
        "ms",
    )
    if not is_fallback:
        log_token_usage_metrics(
            f"summary_{workspace_name}_{message_id}",
            llm_input_tokens,
            llm_output_tokens,
            0,
            0,
        )

    # Emit telemetry event (only for non-fallback summaries).
    if not is_fallback:
        # `prompt_tokens` is set in the `if not is_fallback` block above for
        # both SHORT and LONG summary types — we're inside the same branch, so
        # it's guaranteed bound here.
        emit(
            AgentToolSummaryCreatedEvent(
                parent_category="deriver",
                agent_type="summarizer",
                workspace_name=workspace_name,
                session_name=session_name,
                message_id=message_public_id,
                message_count=len(messages),
                message_seq_in_session=message_seq_in_session,
                summary_type="short" if summary_type == SummaryType.SHORT else "long",
                input_tokens=llm_input_tokens,
                output_tokens=llm_output_tokens,
                # additive token-breakdown fields
                previous_summary_tokens=previous_summary_tokens,
                message_tokens=messages_tokens,
                prompt_scaffold_tokens=prompt_tokens,
            )
        )


async def _create_summary(
    formatted_messages: str,
    previous_summary_text: str | None,
    summary_type: SummaryType,
    input_tokens: int,
    message_public_id: str,
    last_message_id: int,
    last_message_content_preview: str,
    message_count: int,
    *,
    workspace_name: str | None = None,
) -> tuple[Summary, bool, int, int]:
    """
    Generate a summary of the provided messages using an LLM.

    Args:
        formatted_messages: Pre-formatted message string
        previous_summary_text: Optional previous summary to provide context
        summary_type: Type of summary to create ("short" or "long")
        input_tokens: Token count for input
        message_public_id: Public ID of the last message
        last_message_id: ID of the last message
        last_message_content_preview: Preview of last message content for fallback
        message_count: Number of messages for fallback

    Returns:
        A tuple of (Summary, is_fallback, llm_input_tokens, llm_output_tokens)
        where is_fallback indicates if the summary was generated using a
        fallback instead of an LLM call, and the token counts are from the LLM call
        (0 if fallback was used)
    """

    response: HonchoLLMCallResponse[str] | None = None
    is_fallback = False
    llm_input_tokens = 0
    llm_output_tokens = 0
    try:
        if summary_type == SummaryType.SHORT:
            response = await create_short_summary(
                formatted_messages,
                input_tokens,
                previous_summary_text,
                workspace_name=workspace_name,
            )
        else:
            response = await create_long_summary(
                formatted_messages,
                previous_summary_text,
                workspace_name=workspace_name,
            )

        # Strip NUL before the checks below so they judge the text that gets
        # stored: jsonb rejects NUL, and NUL-only output must count as empty.
        summary_text = strip_nul(response.content)
        summary_tokens = response.output_tokens
        llm_input_tokens = response.input_tokens
        llm_output_tokens = response.output_tokens

        # Detect potential issues with the summary
        if not summary_text.strip():
            logger.error(
                "Generated summary is empty (finish_reasons=%s). Falling back to basic summary.",
                response.finish_reasons,
            )
            is_fallback = True
            summary_text = _basic_fallback_summary(
                message_count, last_message_content_preview
            )
            summary_tokens = estimate_tokens(summary_text) if summary_text else 0
            llm_input_tokens = 0
            llm_output_tokens = 0
        elif hit_output_cap(response.finish_reasons):
            repetition_ratio = _distinct_ngram_ratio(summary_text)
            if repetition_ratio < _DEGENERATE_DISTINCT_RATIO:
                logger.error(
                    (
                        "Generated %s summary is degenerate: hit the output cap "
                        "(finish_reasons=%s) with a distinct-%d ratio of %.3f < %.2f. "
                        "Discarding; the previous summary is retained."
                    ),
                    summary_type.name,
                    response.finish_reasons,
                    _DEGENERATE_NGRAM_N,
                    repetition_ratio,
                    _DEGENERATE_DISTINCT_RATIO,
                )
                is_fallback = True
                summary_text = _basic_fallback_summary(
                    message_count, last_message_content_preview
                )
                summary_tokens = estimate_tokens(summary_text) if summary_text else 0
                llm_input_tokens = 0  # match the documented fallback contract
                llm_output_tokens = 0
                if settings.METRICS.ENABLED:
                    prometheus_metrics.record_summary_rejection(
                        summary_type=summary_type.name.lower(),
                        reason=SUMMARY_REJECTION_DEGENERATE,
                    )
    except EmptySummaryError:
        # Not a generation failure to paper over: the fallback below is never
        # saved, so it must reach the queue as an error.
        raise
    except Exception as exc:
        if is_retryable_error(exc):
            raise
        logger.exception("Error generating summary!")
        # Fallback to a basic summary in case of error
        summary_text = _basic_fallback_summary(
            message_count, last_message_content_preview
        )
        summary_tokens = 0
        is_fallback = True

    return (
        Summary(
            content=summary_text,
            message_id=last_message_id,
            summary_type=summary_type.value,
            created_at=utc_now_iso(),
            token_count=summary_tokens,
            message_public_id=message_public_id,
        ),
        is_fallback,
        llm_input_tokens,
        llm_output_tokens,
    )


async def _save_summary(
    db: AsyncSession,
    summary: Summary,
    workspace_name: str,
    session_name: str,
    *,
    receipt_id: str | None = None,
) -> None:
    """
    Save a summary as metadata on a session.

    NUL is stripped from the content because jsonb rejects it. Deciding whether
    the content is worth saving (empty, fallback, degenerate) is the caller's job.

    Args:
        db: Database session
        summary: The summary to save
        workspace_name: Workspace name
        session_name: Session name
    """
    from src.exceptions import ResourceNotFoundException

    # Get the label value from the enum
    label_value = summary["summary_type"]

    try:
        await crud.get_session(db, session_name, workspace_name)
    except ResourceNotFoundException:
        # If session doesn't exist, we can't save the summary
        logger.warning(
            f"Cannot save summary: session {session_name} not found in workspace {workspace_name}"
        )
        return

    sanitized: Summary = {**summary, "content": strip_nul(summary["content"])}
    # Atomically set only internal_metadata['summaries'][label_value] via jsonb_set
    # so concurrent SHORT and LONG summary saves cannot clobber each other.
    stored = models.Session.internal_metadata[SUMMARIES_KEY]
    summaries_obj = case(
        (func.jsonb_typeof(stored) == "object", stored),
        else_=cast({}, JSONB),
    )
    updated_summaries = func.jsonb_set(
        summaries_obj,
        array([label_value]),
        cast(sanitized, JSONB),
        True,
    )
    updated_metadata = func.jsonb_set(
        func.coalesce(models.Session.internal_metadata, cast({}, JSONB)),
        array([SUMMARIES_KEY]),
        updated_summaries,
        True,
    )

    stmt = (
        update(models.Session)
        .where(models.Session.workspace_name == workspace_name)
        .where(models.Session.name == session_name)
        .values(internal_metadata=updated_metadata)
    )

    await db.execute(stmt)
    if receipt_id is not None:
        await apply_summary_entry(
            db,
            receipt_id=receipt_id,
            kind=_RECEIPT_KIND[SummaryType(label_value)],
            summaries_key=SUMMARIES_KEY,
            summary_label=label_value,
        )
    await db.commit()

    cache_key = session_cache_key(workspace_name, session_name)
    await cache_client.delete(cache_key)


async def get_summarized_history(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    cutoff: int | None = None,
    summary_type: SummaryType = SummaryType.SHORT,
) -> str:
    """
    Get a summarized version of the chat history by combining the latest summary
    with all messages since that summary.

    Note: history is exclusive of the cutoff message.

    Args:
        db: Database session
        workspace_name: The workspace name
        session_name: The session name
        cutoff: (Optional) message ID to cutoff at
        summary_type: Type of summary to get ("short" or "long")

    Returns:
        A string formatted history text with summary and recent messages
    """
    # Get messages since the latest summary and the summary itself
    summary = await get_summary(db, workspace_name, session_name, summary_type)

    # Check if we have a valid summary with a message_id
    if summary:
        messages = await crud.get_messages_id_range(
            db,
            workspace_name,
            session_name,
            start_id=summary["message_id"],
            end_id=cutoff,
        )
    else:
        messages = await crud.get_messages_id_range(
            db, workspace_name, session_name, end_id=cutoff
        )

    # Format messages
    messages_text = _format_messages(messages)

    if summary:
        # Combine summary with recent messages
        return f"""
<summary>
{summary["content"]}
</summary>
<recent_messages>
{messages_text}
</recent_messages>
"""

    # No summary available, return just the messages
    return messages_text


async def get_summary(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    summary_type: SummaryType = SummaryType.SHORT,
) -> Summary | None:
    """
    Get summary for a given session.

    Args:
        db: Database session
        workspace_name: The workspace name
        session_name: The session name
        summary_type: Type of summary to retrieve ("short" or "long")

    Returns:
        The summary data dictionary, or None if no summary exists
    """
    try:
        session = await crud.get_session(db, session_name, workspace_name)
    except ResourceNotFoundException:
        # If session doesn't exist, there's no summary to retrieve
        return None

    summaries: dict[str, Summary] = session.internal_metadata.get(SUMMARIES_KEY, {})
    if not summaries or summary_type.value not in summaries:
        return None
    return summaries[summary_type.value]


async def get_recent_peer_summaries(
    db: AsyncSession,
    workspace_name: str,
    peer_names: Sequence[str],
    *,
    limit: int,
    offset: int = 0,
    session_name: str | None = None,
) -> list[tuple[str, Summary]]:
    """
    Get the latest summary of the sessions a set of peers most recently shared.

    A session qualifies when every named peer has a membership row in it, current
    or ended, except that a scope peer needs a current one: a session removed from
    a scope stops granting it access, as it does for message search. Each session
    contributes whichever of its summaries reaches the later message: both are
    cumulative, and the short one is rewritten more often, so it is usually the
    more current. On a tie the long one wins, since it is the more detailed. Sessions are ordered by their
    newest summary, most recent first, as a proxy for recent activity that needs
    no message scan.

    Args:
        db: Database session
        workspace_name: The workspace name
        peer_names: Peers that must all be members of a returned session
        limit: Maximum number of sessions to return
        offset: Number of most recent sessions to skip

    Returns:
        (session name, summary) pairs, most recently summarized first
    """
    summaries = models.Session.internal_metadata[SUMMARIES_KEY]
    long_summarized_at = cast(
        summaries[SummaryType.LONG.value]["created_at"].astext,
        DateTime(timezone=True),
    )
    short_summarized_at = cast(
        summaries[SummaryType.SHORT.value]["created_at"].astext,
        DateTime(timezone=True),
    )
    last_summarized_at = func.greatest(long_summarized_at, short_summarized_at)

    stmt = (
        select(models.Session.name, summaries)
        .where(models.Session.workspace_name == workspace_name)
        .where(models.Session.is_active.is_(True))
        .where(last_summarized_at.is_not(None))
    )
    if session_name is not None:
        stmt = stmt.where(models.Session.name == session_name)
    # A card refresh cannot use summaries of sessions that explicitly opted out.
    for feature, option in (
        ("dream", "enabled"),
        ("reasoning", "enabled"),
        ("peer_card", "create"),
    ):
        stmt = stmt.where(
            models.Session.configuration[feature][option].astext.is_distinct_from(
                "false"
            )
        )
    for peer_name in dict.fromkeys(peer_names):
        stmt = stmt.where(
            observer_scope_clause(workspace_name, peer_name, models.Session.name)
        )
    stmt = (
        stmt.order_by(last_summarized_at.desc(), models.Session.id.asc())
        .limit(limit)
        .offset(offset)
    )

    rows = (await db.execute(stmt)).all()
    results: list[tuple[str, Summary]] = []
    for session_name, session_summaries in rows:
        stored: dict[str, Summary] = session_summaries or {}
        long_summary = stored.get(SummaryType.LONG.value)
        short_summary = stored.get(SummaryType.SHORT.value)
        if long_summary is None:
            summary = short_summary
        elif short_summary is None:
            summary = long_summary
        elif short_summary["message_id"] > long_summary["message_id"]:
            summary = short_summary
        else:
            summary = long_summary
        if summary is not None:
            results.append((session_name, summary))
    return results


async def get_both_summaries(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
) -> tuple[Summary | None, Summary | None]:
    """
    Get both short and long summaries for a given session.

    Args:
        db: Database session
        workspace_name: The workspace name
        session_name: The session name

    Returns:
        A tuple of the short and long summaries, or None if no summary exists
    """
    try:
        session = await crud.get_session(db, session_name, workspace_name)
    except ResourceNotFoundException:
        # If session doesn't exist, there's no summary to retrieve
        return None, None

    summaries: dict[str, Summary] = session.internal_metadata.get(SUMMARIES_KEY, {})
    return summaries.get(SummaryType.SHORT.value), summaries.get(SummaryType.LONG.value)


async def get_session_context(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    token_limit: int,
    *,
    cutoff: int | None = None,
    include_summary: bool = True,
) -> tuple[schemas.Summary | None, list[models.Message]]:
    """
    Get session context similar to the API endpoint but for internal use.

    Args:
        db: Database session
        workspace_name: The workspace name
        session_name: The session name
        token_limit: Maximum tokens for the context
        cutoff: Optional message ID to stop at (exclusive)
        include_summary: Whether to include summary if available

    Returns:
        Tuple of (summary, messages) where summary is a Summary pydantic model (or None)
        and messages is the list of message objects
    """
    if token_limit <= 0:
        return None, []

    summary = None
    messages_tokens = token_limit
    messages_start_id = 0

    if include_summary:
        # Allocate 40% of tokens to summary, 60% to messages
        summary_tokens_limit = int(token_limit * 0.4)

        latest_short_summary, latest_long_summary = await get_both_summaries(
            db, workspace_name, session_name
        )

        long_len = latest_long_summary["token_count"] if latest_long_summary else 0
        short_len = latest_short_summary["token_count"] if latest_short_summary else 0

        # Return the longest summary that fits within the token limit
        if (
            latest_long_summary
            and long_len <= summary_tokens_limit
            and long_len > short_len
        ):
            summary = schemas.Summary(
                content=latest_long_summary["content"],
                message_id=latest_long_summary["message_id"],
                summary_type=latest_long_summary["summary_type"],
                created_at=latest_long_summary["created_at"],
                token_count=latest_long_summary["token_count"],
                message_public_id=latest_long_summary.get("message_public_id", ""),
            )
            messages_tokens = token_limit - latest_long_summary["token_count"]
            messages_start_id = latest_long_summary["message_id"]
        elif (
            latest_short_summary and short_len <= summary_tokens_limit and short_len > 0
        ):
            summary = schemas.Summary(
                content=latest_short_summary["content"],
                message_id=latest_short_summary["message_id"],
                summary_type=latest_short_summary["summary_type"],
                created_at=latest_short_summary["created_at"],
                token_count=latest_short_summary["token_count"],
                message_public_id=latest_short_summary.get("message_public_id", ""),
            )
            messages_tokens = token_limit - latest_short_summary["token_count"]
            messages_start_id = latest_short_summary["message_id"]
        elif latest_short_summary or latest_long_summary:
            # A summary exists but does not fit the 40% allocation. The caller
            # receives `summary: null`, which is indistinguishable from a session
            # that has none, so this is reported rather than left at debug.
            logger.info(
                "Summary dropped: budget %s too small (short=%s, long=%s, limit=%s)",
                summary_tokens_limit,
                short_len or None,
                long_len or None,
                token_limit,
            )
        else:
            logger.debug(
                "No summary for get_context with token limit %s. Normal for a new session.",
                token_limit,
            )

    # Get recent messages after summary
    messages = await crud.get_messages_id_range(
        db,
        workspace_name,
        session_name,
        start_id=messages_start_id,
        end_id=cutoff,
        token_limit=messages_tokens,
    )

    return summary, messages


async def get_session_context_formatted(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    token_limit: int,
    *,
    cutoff: int | None = None,
    include_summary: bool = True,
) -> str:
    """
    Get formatted session context as a string for internal use (e.g., deriver).

    This is a convenience wrapper around get_session_context that formats
    the output as a string.
    """
    if token_limit <= 0:
        return ""

    summary, messages = await get_session_context(
        db,
        workspace_name,
        session_name,
        token_limit,
        cutoff=cutoff,
        include_summary=include_summary,
    )

    # Format the messages
    messages_text = _format_messages(messages)
    summary_content = summary.content if summary else ""

    if summary_content and messages_text:
        return f"""<summary>
{summary_content}
</summary>

<recent_messages>
{messages_text}
</recent_messages>"""
    elif summary_content:
        return f"""<summary>
{summary_content}
</summary>"""
    elif messages_text:
        return messages_text
    else:
        return ""


def _format_local_timestamp(dt: datetime | None) -> str:
    """Format a message timestamp in ``settings.REPRESENTATION.TIMEZONE``."""
    if dt is None:
        return ""
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    try:
        local = aware.astimezone(ZoneInfo(settings.REPRESENTATION.TIMEZONE))
    except Exception:
        local = aware.astimezone(UTC)
    return local.strftime("%Y-%m-%d %H:%M")


def _format_messages(messages: list[models.Message]) -> str:
    """
    Format a list of messages into a string with local timestamps and display names
    (``name(short_id)`` when ``metadata.user_name`` is present, falling back to ``peer_name``).
    """
    if len(messages) == 0:
        return ""
    return "\n".join(_message_prefix(msg) + msg.content for msg in messages)


def _message_prefix(msg: models.Message) -> str:
    """Keep timestamps and stable IDs in both full and budgeted windows."""
    raw_name = (msg.h_metadata or {}).get("user_name")
    speaker = (
        f"{raw_name.strip()}({crud.short_peer_id(msg.peer_name)})"
        if isinstance(raw_name, str) and raw_name.strip()
        else msg.peer_name
    )
    ts = _format_local_timestamp(msg.created_at)
    return (f"[{ts}] " if ts else "") + f"{speaker}: "


# Covers prompt text the scaffold estimate leaves out: the "no previous summary"
# placeholder and the digits of the target length.
_PROMPT_SLACK_TOKENS = 64

_TRUNCATION_MARKER = " [truncated]"


def _count_prompt_tokens(text: str) -> int:
    """Count `text`'s tokens as they will appear in a summary prompt.

    The prompt builders run `inspect.cleandoc`, which expands tabs, so tabs are
    counted expanded. Text that looks like a tokenizer control token is counted
    as ordinary text rather than falling back to an estimate from its length.
    """
    return len(tokenizer.encode(text.expandtabs(), disallowed_special=()))


def _fit_messages_to_budget(
    messages: list[models.Message], budget_tokens: int
) -> tuple[list[models.Message], str, bool]:
    """Keep the newest messages whose formatted lines fit in `budget_tokens`.

    Messages are taken newest first and the older ones dropped. If even the
    newest does not fit, its content is clipped to the budget and marked as
    truncated. The messages themselves are never modified; clipping only
    changes the formatted text.

    Args:
        messages: The summary window, oldest first.
        budget_tokens: Tokens available for the formatted messages.

    Returns:
        The kept messages, oldest first; their text formatted as by
        `_format_messages`; and whether the one kept message was clipped. The
        messages and text are empty when nothing fits.
    """
    lines: list[str] = []
    used_tokens = 0
    for message in reversed(messages):
        line = _message_prefix(message) + message.content
        # One more token for the newline that joins this line to the next.
        cost = _count_prompt_tokens(line) + 1
        if used_tokens + cost > budget_tokens:
            break
        lines.append(line)
        used_tokens += cost

    clipped = False
    if not lines and messages:
        clipped_line = _clip_message_line(messages[-1], budget_tokens - 1)
        if clipped_line is not None:
            lines.append(clipped_line)
            clipped = True

    kept = messages[len(messages) - len(lines) :] if lines else []
    return kept, "\n".join(reversed(lines)), clipped


def _clip_message_line(message: models.Message, budget_tokens: int) -> str | None:
    """Format `message` with its content clipped to fit in `budget_tokens`.

    Keeps the longest prefix of the content that fits. The line is measured as
    the prompt will see it (tabs expanded), which can be far longer than the raw
    content's tokens, so the prefix is found by binary search over raw tokens
    rather than by subtracting an overflow.

    Returns None when no content fits beside the peer name and truncation
    marker.
    """
    prefix = _message_prefix(message)
    content_tokens = tokenizer.encode(message.content, disallowed_special=())

    def line_of(kept_tokens: int) -> str:
        """The line keeping the first `kept_tokens` tokens of the content."""
        return (
            prefix + tokenizer.decode(content_tokens[:kept_tokens]) + _TRUNCATION_MARKER
        )

    best: str | None = None
    low, high = 1, len(content_tokens)
    while low <= high:
        middle = (low + high) // 2
        line = line_of(middle)
        if _count_prompt_tokens(line) <= budget_tokens:
            best = line
            low = middle + 1
        else:
            high = middle - 1
    return best
