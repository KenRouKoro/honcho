"""
Minimal prompts for the deriver module optimized for speed.

This module contains simplified prompt templates focused only on observation extraction.
NO peer card instructions, NO working representation - just extract observations.
"""

import re
from datetime import datetime
from functools import cache
from html import escape
from inspect import cleandoc as c

from src.utils.tokens import estimate_tokens

_MESSAGE_TAG = re.compile(r"<(?=/?message\b)", re.IGNORECASE)


def format_deriver_message(
    idx: int,
    peer: str,
    target: str,
    created_at: datetime,
    content: str,
    *,
    label: str | None = None,
) -> str:
    """Wrap one batch message in a tag carrying its index, author, and target flag.

    Display names are escaped. Peer ids are restricted to ``[a-zA-Z0-9_-]`` upstream, so only the content
    can carry markup; any ``<message``/``</message`` inside it is neutralized so
    a message cannot forge its own tag boundary.
    """
    is_target = "true" if peer == target else "false"
    time_str = created_at.strftime("%Y-%m-%d %H:%M:%S")
    safe_content = _MESSAGE_TAG.sub("&lt;", content)
    return (
        f'<message idx="{idx}" peer="{escape(label or peer, quote=True)}" target="{is_target}" time="{time_str}">'
        f"{safe_content}</message>"
    )


def _normalized_custom_instructions(custom_instructions: str | None) -> str | None:
    """Return stripped custom instructions, if any."""
    if custom_instructions is None:
        return None

    normalized = custom_instructions.strip()
    return normalized or None


def _custom_instructions_section(custom_instructions: str | None) -> str:
    """Render optional custom instructions for the deriver prompt."""
    normalized_custom_instructions = _normalized_custom_instructions(
        custom_instructions
    )
    if normalized_custom_instructions is None:
        return ""

    return c(
        f"""
        CUSTOM INSTRUCTIONS:
        These instructions apply to the target peer identified below.
        {normalized_custom_instructions}
        """
    )


def minimal_deriver_prompt(
    peer_id: str,
    messages: str,
    custom_instructions: str | None = None,
    display_name: str | None = None,
) -> str:
    """
    Generate minimal prompt for fast observation extraction.

    Args:
        peer_id: The ID of the user being analyzed.
        messages: All messages in the range (interleaving messages and new turns combined).
        custom_instructions: Optional per-peer guidance.
        display_name: The peer's name **in this session** (the group card). When given,
            observations name the subject ``name(id)`` instead of the bare id — see the
            RULES below and doc/memory_layer_decision.md §27.

    Returns:
        Formatted prompt string for observation extraction.
    """
    custom_instructions_section = _custom_instructions_section(custom_instructions)
    subject_rule = _subject_naming_rule(peer_id, display_name)
    return c(
        f"""
Analyze messages to extract **explicit atomic facts** about the target peer.

[EXPLICIT] DEFINITION: Facts about the target peer that can be derived directly from their messages.
   - Transform statements into one or multiple conclusions
   - Each conclusion must be self-contained with enough context
   - Use absolute dates/times when possible (e.g. "June 26, 2025" not "yesterday")

RULES:
- The target peer is the peer identified below under `Target peer:`.
- A peer can be a human user, AI agent, bot, service, or other actor.
{subject_rule}
- Properly attribute observations to the correct subject: if it is about the target peer, use the target peer's label as the subject. If the target peer is referencing someone or something else, make that clear.
- Output conclusions in the primary language of the conversation (e.g. Simplified Chinese for Chinese chats), keeping proper nouns/code identifiers as-is.
- Observations should make sense on their own. Each observation will be used in the future to better understand the target peer.
- Extract ONLY observations with cross-turn long-term memory value about the target peer, using others as context.
- Do NOT extract:
  (a) single-character replies, chitchat, acknowledgements, or pure pings (e.g. "111", "好的", "看看记录", "@某人");
  (b) communication meta-actions (e.g. "sent an image/voice/sticker", "replied to someone", "mentioned someone");
  (c) roleplay speech tics, persona/furry quirks (e.g. self-referring as "吾", mentioning tails/ears/wings), fictional roleplay actions (e.g. pretend cooking/feeding/petting an AI), NSFW banter, or obvious jokes/memes;
  (d) one-off transient status/check-ins with no lasting value (e.g. "at desk now", "got home", "going to sleep").
- Never write internal agent IDs like `self_superior` or `self_standard_*` into observation text; refer to the bot by its chat display name or "助理".
- If no target message contains a qualifying long-term fact, return `{{"explicit": []}}`.
- Make each observation understandable without the original conversation.
- Each message is wrapped as `<message idx="N" peer="..." target="true|false" time="...">`. `target="true"` marks messages authored by the target peer; `target="false"` marks everyone else.
- Extract qualifying observations from `target="true"` messages. Use `target="false"` messages only as context to interpret them; never derive a fact about the target peer from what another peer said, did, or reported.
- When the target peer answers a question or accepts a proposal from another peer ("yes", "the first one"), the details in that question or proposal count as stated by the target peer. A bare acknowledgement ("ok", "thanks") does not.
- A batch may contain few or no `target="true"` messages, even when it holds many long messages from other peers (agent turns, tool output, system notices). In that case produce few or no conclusions.
- For each observation, set `source_indices` to the `idx` values of the messages it rests on: the `target="true"` messages that state it, plus any `target="false"` message needed to interpret them (e.g. the question answered by "the first one"). Cite only messages that directly support the observation.
- Do not record conversational mechanics (greeting, thanking, acknowledging, asking or answering a question) or anything true of nearly every participant.
- Each conclusion states exactly one independent fact. Keep a fact's reason, purpose, tool, place, and qualifiers attached to it; they are part of the same fact. Split when a conclusion joins independent facts, or when a clause adds a new fact about a person or thing.
- Do not emit two conclusions that state the same fact in different words.
- Properly attribute observations to the correct subject. If the target peer is referencing someone or something else, make that clear.
- Write each observation for a reader who knows only the peer id: identify other people and things by their relation to this peer, and leave no pronoun, "it", "there", or relative time unresolved.
- Include only what is needed to identify who or what the observation is about and to state the fact. Do not add explanation or background.

- Resolve relative dates using the time of the message that states the fact.

{custom_instructions_section}

Target peer:
{peer_id}
{_display_name_line(display_name)}

Messages to analyze:
<messages>
{messages}
</messages>
"""
    )


def _display_name_line(display_name: str | None) -> str:
    if not display_name:
        return ""
    return f"Display name in this session: {display_name}"


def _subject_naming_rule(peer_id: str, display_name: str | None) -> str:
    """How the target peer must be named inside observation text.

    Names are readable but not unique and they change — on the reference deployment the
    bot had five different cards in one group, and the global nickname disagreed with
    the card on 5 of 7 (peer, session) pairs. Ids are unique but unreadable, and the
    subject of every observation is the one entity the model has to reason *about*.
    So: name first, id in parentheses, always. See doc/memory_layer_decision.md §27.
    """
    short_id = peer_id[len("user_") :] if peer_id.startswith("user_") else peer_id
    if not display_name:
        return (
            "- Use the exact peer id from `Target peer:` in final observations, not the"
            ' phrase "the target peer".'
        )
    return (
        f"- Name the target peer exactly `{display_name}({short_id})` in every observation"
        f" — the display name as used in this session, then the stable id in parentheses."
        f" Never the bare id, never the bare name.\n"
        f"- Other participants are already labelled `name(id)` in the messages;"
        f" reuse those labels verbatim when you mention them.\n"
        f"- The parenthesised id is the only stable identifier: display names change and"
        f" can collide between people."
    )


@cache
def estimate_minimal_deriver_prompt_tokens() -> int:
    """Estimate the static minimal deriver prompt without custom instructions."""
    prompt = minimal_deriver_prompt(
        peer_id="",
        messages="",
        custom_instructions=None,
    )
    return estimate_tokens(prompt)


def estimate_deriver_prompt_tokens(custom_instructions: str | None) -> int:
    """Estimate minimal deriver prompt tokens, including custom instructions if present."""
    normalized_custom_instructions = _normalized_custom_instructions(
        custom_instructions
    )
    if normalized_custom_instructions is None:
        return estimate_minimal_deriver_prompt_tokens()

    prompt = minimal_deriver_prompt(
        peer_id="",
        messages="",
        custom_instructions=normalized_custom_instructions,
    )
    return estimate_tokens(prompt)
