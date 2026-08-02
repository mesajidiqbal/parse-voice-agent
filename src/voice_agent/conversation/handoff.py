"""Builds the ``/handoff`` payload from accumulated session state.

Pure and unit-testable: no client, no I/O. The receiving human needs to be able
to call the guest back, so ``customer_phone`` carries the **raw** normalized
number — that field is the one place a full phone number legitimately travels.
The prose summary uses the masked form, and :func:`handoff_log_fields` is the
only shape that should ever reach a log line.
"""

from __future__ import annotations

from voice_agent.conversation.state import SessionState
from voice_agent.reservations.schemas import HandoffRequest
from voice_agent.restaurant import mask_confirmation_code, mask_phone

#: The mock API accepts any length; a human reads this aloud off a screen, so
#: keep it to something speakable.
HANDOFF_SUMMARY_MAX_CHARS = 600

_NEXT_ACTION_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("party", "large", "group"),
        "Call back to arrange large-party seating (above the standard maximum).",
    ),
    (
        ("error", "fail", "outage", "system", "unavailable", "timeout"),
        "Verify the booking system state before calling back; the agent could not confirm it.",
    ),
    (("cancel",), "Confirm the cancellation with the guest."),
    (("modify", "change"), "Confirm the requested change with the guest."),
)
_DEFAULT_NEXT_ACTION = "Call the guest back to finish the request."


def recommended_next_action(session: SessionState, reason: str) -> str:
    """Pick a next action from the handoff reason and what actually went wrong."""
    haystack = " ".join([reason, *session.api_errors]).casefold()
    for keywords, action in _NEXT_ACTION_RULES:
        if any(keyword in haystack for keyword in keywords):
            return action
    if session.api_errors:
        return _NEXT_ACTION_RULES[1][1]
    return _DEFAULT_NEXT_ACTION


def _truncate(text: str, limit: int = HANDOFF_SUMMARY_MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    clipped = text[: limit - 1]
    cut = clipped.rfind(" ")
    if cut > limit // 2:
        clipped = clipped[:cut]
    return f"{clipped.rstrip()}…"


def build_summary(session: SessionState, reason: str) -> str:
    """Assemble a concise, human-readable handoff summary (<= 600 chars).

    Sections are dropped when empty so a short call produces a short summary.

    The two sections a human acts on — ``UNRESOLVED WRITE`` and ``Next:`` — are
    composed first and reserved out of the budget, then the narrative middle
    (attempted operations, system errors, notes) is truncated to fit around
    them. Appending them last and clipping the tail, as this did originally, hid
    exactly the line that says a booking may exist unaccounted for.
    """
    draft = session.draft
    parts: list[str] = [f"Reason: {reason}."]

    if session.intent:
        parts.append(f"Intent: {session.intent}.")

    caller_bits: list[str] = []
    if draft.name:
        caller_bits.append(draft.name)
    if draft.phone:
        caller_bits.append(f"phone {mask_phone(draft.phone)} (full number in customer_phone)")
    if caller_bits:
        parts.append(f"Caller: {', '.join(caller_bits)}.")

    collected: list[str] = []
    if draft.date:
        collected.append(f"date {draft.date}")
    if draft.time:
        collected.append(f"time {draft.time}")
    if draft.party_size is not None:
        collected.append(f"party {draft.party_size}")
    if draft.notes:
        collected.append(f"notes '{draft.notes}'")
    if collected:
        parts.append(f"Collected: {', '.join(collected)}.")

    if session.selected_snapshot is not None:
        snapshot = session.selected_snapshot
        parts.append(
            f"Existing booking {mask_confirmation_code(snapshot.confirmation_code)} "
            f"on {snapshot.date} at {snapshot.time} for {snapshot.party_size} "
            f"({snapshot.status})."
        )

    if session.confirmed_reservations:
        confirmed = ", ".join(
            f"{mask_confirmation_code(r.confirmation_code)} {r.date} {r.time} party {r.party_size}"
            for r in session.confirmed_reservations
        )
        parts.append(f"Confirmed this call: {confirmed}.")

    if session.operations:
        attempted = "; ".join(
            f"{op.kind} -> {op.outcome}" + (f" ({op.detail})" if op.detail else "")
            for op in session.operations
        )
        parts.append(f"Attempted: {attempted}.")

    if session.api_errors:
        parts.append(f"System errors: {'; '.join(session.api_errors)}.")

    if session.facts:
        parts.append(f"Notes: {'; '.join(session.facts)}.")

    reserved: list[str] = []
    if session.unreconciled_keys:
        reserved.append(
            f"UNRESOLVED WRITE: {len(session.unreconciled_keys)} booking attempt(s) with an "
            "unknown outcome — check for a duplicate before rebooking."
        )
    reserved.append(f"Next: {recommended_next_action(session, reason)}")

    tail = " ".join(reserved)
    if len(tail) >= HANDOFF_SUMMARY_MAX_CHARS:
        return _truncate(tail)
    body = _truncate(" ".join(parts), HANDOFF_SUMMARY_MAX_CHARS - len(tail) - 1)
    return f"{body} {tail}"


def build_handoff_request(session: SessionState, reason: str) -> HandoffRequest:
    """Build the ``POST /handoff`` payload. Raw phone here, masked everywhere else."""
    return HandoffRequest(
        reason=reason,
        customer_phone=session.draft.phone,
        conversation_summary=build_summary(session, reason),
    )


def handoff_log_fields(session: SessionState, reason: str) -> dict[str, object]:
    """Log-safe view of a handoff: masked phone, sizes instead of content."""
    return {
        "reason": reason,
        "masked_phone": session.masked_phone(),
        "summary_chars": len(build_summary(session, reason)),
        "operations": len(session.operations),
        "api_errors": len(session.api_errors),
        "unreconciled_writes": len(session.unreconciled_keys),
    }


__all__ = [
    "HANDOFF_SUMMARY_MAX_CHARS",
    "build_handoff_request",
    "build_summary",
    "handoff_log_fields",
    "recommended_next_action",
]
