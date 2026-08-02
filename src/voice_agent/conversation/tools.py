"""The typed tool layer: six async handlers the CP4 pipeline will register.

Each tool is a pair: a JSON-schema-style definition in
:data:`TOOL_DEFINITIONS` (re-exported from
:mod:`voice_agent.conversation.tool_specs`) and an
``async def handle_<tool>(session, client, args) -> ToolResult``. Handlers are
plain async functions — no Pipecat, no audio, no LLM — so every workflow in the
test matrix is scriptable as a sequence of calls.

Two rules hold across every handler:

* **Nothing raises at the caller.** Argument problems, API failures and domain
  errors all come back as a :class:`ToolResult` with a status and a speakable
  hint. The LLM never sees a traceback and never has to interpret a status code.
* **Mutations execute at most once per confirmed instance.** The confirmation
  machine in :mod:`voice_agent.conversation.state` is consumed under the session
  lock; the in-flight registry and the executed cache absorb duplicate tool
  calls. A create that ends uncertain is replayed with the *same* idempotency
  key; an uncertain PATCH is reconciled by GET-and-compare, never blind-retried.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from types import TracebackType
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from voice_agent.conversation.confirmation import (
    ConfirmationOutcome,
    PendingKind,
    has_question_signal,
)
from voice_agent.conversation.handoff import build_handoff_request, handoff_log_fields
from voice_agent.conversation.state import (
    MAX_FULL_READBACKS,
    ExecutedOperation,
    ExecutionAdmission,
    SessionState,
)
from voice_agent.conversation.tool_specs import (
    TOOL_DEFINITIONS,
    CancelReservationArgs,
    CheckAvailabilityArgs,
    CreateReservationArgs,
    FindReservationArgs,
    ModifyReservationArgs,
    RequestHandoffArgs,
)
from voice_agent.core.config import settings
from voice_agent.core.logging_setup import log_operation
from voice_agent.reservations.client import ReservationApiClient
from voice_agent.reservations.schemas import (
    AlreadyCancelledError,
    AlternativeSlot,
    AvailabilityResponse,
    NotFoundError,
    Reservation,
    ReservationApiError,
    ReservationCreateRequest,
    ReservationUpdateRequest,
    SlotInvalidError,
    SlotUnavailableError,
    TemporaryAPIError,
    UncertainWriteError,
)
from voice_agent.restaurant import (
    DateResolutionError,
    PhoneValidationError,
    RestaurantProfile,
    get_restaurant,
    mask_confirmation_code,
    mask_phone,
    normalize_phone,
    resolve_date,
    validate_reservation_request,
)

logger = structlog.get_logger(__name__)

#: Hard cap on the fan-out of an open-ended "what's available that day?" probe.
MAX_DAY_PROBE_SLOTS = 12


class ToolStatus(StrEnum):
    """Outcome vocabulary shared by every handler.

    ``handoff_suggested``, ``needs_more_info`` and ``needs_disambiguation`` are
    conversational states, not failures — they tell the LLM which question to
    ask next rather than reporting that something broke.
    """

    OK = "ok"
    NEEDS_CONFIRMATION = "needs_confirmation"
    NEEDS_MORE_INFO = "needs_more_info"
    NEEDS_DISAMBIGUATION = "needs_disambiguation"
    CORRECTION_APPLIED = "correction_applied"
    UNAVAILABLE = "unavailable"
    INVALID = "invalid"
    BUSY = "busy"
    API_ERROR = "api_error"
    HANDOFF = "handoff"
    HANDOFF_SUGGESTED = "handoff_suggested"
    ALREADY_DONE = "already_done"
    #: The call ended (``SessionState.aclose``) before this call could finish.
    #: Terminal and distinct from ``BUSY``: there is nothing left to retry.
    SESSION_CLOSED = "session_closed"


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a handler returns. ``message`` is a hint for the LLM, not a script."""

    status: ToolStatus
    message: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Flat, JSON-serializable form for handing back to the LLM (CP4)."""
        return {"status": self.status.value, "message": self.message, **self.payload}


class TimeFormatError(ValueError):
    """A time argument could not be read as a clock time."""


_TIME_24H_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::\d{2})?$")
_TIME_MERIDIEM_RE = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?$")


def normalize_time(raw: str) -> str:
    """Normalize ``"19:30"`` / ``"7:30 pm"`` / ``"7pm"`` to 24h ``HH:MM``.

    A bare hour with no meridiem is **not** guessed at ("7:00" stays 07:00 and
    then fails the seating-hours check with a hint) — silently turning a morning
    time into an evening booking is exactly the kind of helpfulness that books
    the wrong table.
    """
    text = raw.strip().casefold()
    meridiem = _TIME_MERIDIEM_RE.match(text)
    if meridiem is not None:
        hour, minute = int(meridiem.group(1)), int(meridiem.group(2) or 0)
        if not 1 <= hour <= 12 or minute >= 60:
            raise TimeFormatError(f"{raw!r} is not a valid clock time")
        hour = hour % 12 + (12 if meridiem.group(3) == "p" else 0)
        return f"{hour:02d}:{minute:02d}"
    match = _TIME_24H_RE.match(text)
    if match is not None:
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour >= 24 or minute >= 60:
            raise TimeFormatError(f"{raw!r} is not a valid clock time")
        return f"{hour:02d}:{minute:02d}"
    raise TimeFormatError(f"{raw!r} is not a valid clock time")


# --- small result builders ----------------------------------------------------


def _invalid(message: str, **payload: Any) -> ToolResult:
    return ToolResult(ToolStatus.INVALID, message, payload)


def _api_error(message: str, **payload: Any) -> ToolResult:
    return ToolResult(ToolStatus.API_ERROR, message, payload)


def _alternatives_payload(alternatives: list[AlternativeSlot]) -> list[dict[str, Any]]:
    return [
        {"date": alt.date, "time": alt.time, "remaining_capacity": alt.remaining_capacity}
        for alt in alternatives
    ]


def _reservation_payload(reservation: Reservation) -> dict[str, Any]:
    """LLM-facing view of a reservation. The phone is masked: the agent never
    needs to read back a number the caller did not just give it."""
    return {
        "reservation_id": reservation.reservation_id,
        "confirmation_code": reservation.confirmation_code,
        "name": reservation.name,
        "date": reservation.date,
        "time": reservation.time,
        "party_size": reservation.party_size,
        "notes": reservation.notes,
        "status": reservation.status,
        "phone_masked": mask_phone(reservation.phone),
    }


def _parse_args[ModelT: BaseModel](
    model: type[ModelT], raw: dict[str, Any], tool: str
) -> tuple[ModelT | None, ToolResult | None]:
    """Validate raw tool arguments. Never raises; returns an INVALID result instead."""
    try:
        return model.model_validate(raw), None
    except ValidationError as exc:
        errors = exc.errors()
        missing = [str(err["loc"][0]) for err in errors if err["type"] == "missing" and err["loc"]]
        if missing:
            return None, _invalid(
                f"Missing required detail(s): {', '.join(missing)}. Ask the caller for "
                f"them, then call {tool} again.",
                missing_fields=missing,
            )
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or tool}: {err['msg']}" for err in errors
        ]
        return None, _invalid(
            f"Those details did not look right ({'; '.join(problems)}). Ask the caller to "
            "repeat them.",
            problems=problems,
        )


def _slot_minutes(hh_mm: str) -> int:
    hour, _, minute = hh_mm.partition(":")
    return int(hour) * 60 + int(minute)


def _slot_grid(profile: RestaurantProfile) -> list[str]:
    """Every seating time the profile allows, earliest first (bounded)."""
    first = _slot_minutes(profile.hours_open)
    last = _slot_minutes(profile.hours_close) - profile.slot_minutes
    grid = [
        f"{minutes // 60:02d}:{minutes % 60:02d}"
        for minutes in range(first, last + 1, profile.slot_minutes)
    ]
    return grid[:MAX_DAY_PROBE_SLOTS]


def _resolve_date_arg(raw_date: str) -> tuple[str | None, ToolResult | None]:
    try:
        return resolve_date(raw_date, settings.reference_today), None
    except DateResolutionError:
        return None, _invalid(
            f"I could not work out what date {raw_date!r} means. Ask the caller for the "
            "day, then try again."
        )


def _resolve_time_arg(raw_time: str) -> tuple[str | None, ToolResult | None]:
    try:
        return normalize_time(raw_time), None
    except TimeFormatError:
        return None, _invalid(
            f"I could not read {raw_time!r} as a time. Ask the caller for the time again."
        )


def _validation_failure(
    profile: RestaurantProfile, date: str, time: str, party_size: int
) -> ToolResult | None:
    """Structural checks before any API call. ``None`` means the request is sane."""
    result = validate_reservation_request(profile, date, time, party_size)
    if result.ok:
        return None
    if result.needs_handoff:
        return ToolResult(
            ToolStatus.HANDOFF_SUGGESTED,
            f"{result.detail} Offer to put the caller through to a team member who can "
            "arrange it, and call request_handoff if they agree.",
            {"reason": result.reason, "detail": result.detail, "party_size": party_size},
        )
    payload: dict[str, Any] = {"reason": result.reason, "detail": result.detail}
    hint = result.detail
    if result.reason == "outside_hours":
        evening = _evening_equivalent(profile, time)
        if evening is not None:
            hint = f"{result.detail} Check whether they meant {evening}."
            payload["did_you_mean"] = evening
    return _invalid(f"{hint} Ask the caller for a different time or day.", **payload)


def _evening_equivalent(profile: RestaurantProfile, time: str) -> str | None:
    """For a morning time, the pm reading of it — but only as a question to ask.

    Returned as a ``did_you_mean`` hint, never applied silently: the caller has
    to say the evening time themselves before anything is booked.
    """
    try:
        minutes = _slot_minutes(time)
    except ValueError:
        return None
    if minutes >= 12 * 60:
        return None
    shifted = minutes + 12 * 60
    first = _slot_minutes(profile.hours_open)
    last = _slot_minutes(profile.hours_close) - profile.slot_minutes
    if not first <= shifted <= last or (shifted - first) % profile.slot_minutes:
        return None
    return f"{shifted // 60:02d}:{shifted % 60:02d}"


def _already_done_result(cached: ExecutedOperation) -> ToolResult:
    verb = {
        PendingKind.CREATE: "already booked",
        PendingKind.MODIFY: "already updated",
        PendingKind.CANCEL: "already cancelled",
    }[cached.kind]
    return ToolResult(
        ToolStatus.ALREADY_DONE,
        f"That was {verb} a moment ago — do not do it again. Confirm the existing "
        "details to the caller.",
        {"already_done": True, "reservation": _reservation_payload(cached.reservation)},
    )


def _busy_result() -> ToolResult:
    return ToolResult(
        ToolStatus.BUSY,
        "Another change is being applied for this caller right now. Do not retry yet — "
        "tell them you are just finishing the previous step.",
        {"retry_after_current_operation": True},
    )


def _session_closed_result() -> ToolResult:
    """Terminal result for a call that ended while this handler was still working."""
    return ToolResult(
        ToolStatus.SESSION_CLOSED,
        "This call has ended, so nothing further can be booked or changed. Do not retry "
        "and do not tell the caller anything was applied.",
        {"session_closed": True, "executed": False},
    )


async def _await_duplicate(
    session: SessionState, event: asyncio.Event, fingerprint: tuple[str, ...]
) -> ToolResult:
    """An identical mutation is already running: wait it out, then replay its result.

    Three distinct endings, deliberately not collapsed: the twin succeeded (the
    cache replays it), the twin failed (nothing changed), or the session was
    closed underneath both of us — in which case the empty cache means "we do
    not know", not "nothing happened", so it must not be reported as a failure.
    """
    await event.wait()
    async with session.lock:
        if session.closed:
            return _session_closed_result()
        cached = session.cached_result(fingerprint)
    if cached is not None:
        return _already_done_result(cached)
    return ToolResult(
        ToolStatus.BUSY,
        "The previous attempt did not complete, so nothing was changed. Tell the caller "
        "that and ask whether they would like to try again.",
        {"previous_attempt_failed": True},
    )


def _caller_asked_question(session: SessionState, outcome: ConfirmationOutcome) -> bool:
    """Whether an UNCLEAR verdict came from a question rather than from a non-answer.

    Read from the same utterance the confirmation machine judged, so the two
    cannot disagree about what the caller said.
    """
    return outcome is ConfirmationOutcome.UNCLEAR and has_question_signal(
        session.last_utterance or ""
    )


#: Per-operation wording for :func:`_confirmation_result`: what did not happen,
#: and the one short closed question to fall back on. Both are hints for the LLM
#: — the *decision* to ask a closed question rather than re-read is made here, in
#: code, and the prompt's confirmation protocol carries it out.
_OPERATION_WORDING: dict[PendingKind, tuple[str, str]] = {
    PendingKind.CREATE: ("the booking", "Shall I book it — yes or no?"),
    PendingKind.MODIFY: ("the change", "Shall I make that change — yes or no?"),
    PendingKind.CANCEL: ("the cancellation", "Shall I cancel it — yes or no?"),
}


def _confirmation_result(
    outcome: ConfirmationOutcome,
    readback: dict[str, Any],
    kind: PendingKind,
    repeats: int = 1,
    *,
    caller_asked_question: bool = False,
) -> ToolResult:
    """Turn a non-APPROVED confirmation outcome into the right conversational move.

    Two separate routes end at the same short closed question, for two different
    reasons, and collapsing them would lose one of the fixes:

    * **UNCLEAR** — the caller answered and it was not a yes. Re-reading the
      whole thing at someone who has just replied to it is what made the live
      2026-08-02 caller feel the agent asked twice, so this asks the closed
      question *immediately*, on the first unclear answer.
    * **PROPOSED past** :data:`~voice_agent.conversation.state.MAX_FULL_READBACKS`
      — the anti-livelock valve. ``repeats`` is
      :attr:`~voice_agent.conversation.state.SessionState.readback_repeats`: how
      many times these same details have gone back to the LLM without the
      operation running. A readback that has already not worked twice is not
      going to work by being read a third time.

    ``caller_asked_question`` splits the first of those in two. "Not a yes"
    covers both "no notes" and "is that the window table?", and answering the
    second with nothing but "Shall I book it — yes or no?" is how the agent ends
    up talking over a caller who asked something perfectly fair. The instruction
    then leads with answering them; the closed question still follows, so the
    confirmation protocol is unchanged and nothing may execute without a yes.

    The full readback survives where it is still informative: the first proposal
    of an operation, and every proposal of a *changed* one (a new fingerprint
    resets the count, so a corrected booking is read out in full).
    """
    what, closed_question = _OPERATION_WORDING[kind]
    if outcome is ConfirmationOutcome.REJECTED:
        return ToolResult(
            ToolStatus.OK,
            f"The caller declined, so {what} did NOT happen. Ask what they would like "
            "to do instead.",
            {"executed": False, "declined": True},
        )
    if outcome is ConfirmationOutcome.CORRECTION:
        return ToolResult(
            ToolStatus.CORRECTION_APPLIED,
            f"The caller changed something, so {what} did NOT happen. Take the corrected "
            "value from what they just said and call this tool again with it to get a "
            "fresh readback — only ask them again if you could not make out the value. "
            "Do not make them repeat something they just told you.",
            {"executed": False, "readback": readback},
        )
    if outcome is ConfirmationOutcome.UNCLEAR and caller_asked_question:
        return ToolResult(
            ToolStatus.NEEDS_CONFIRMATION,
            "The caller asked a question instead of answering. Answer it first, in one "
            "short sentence and only from what the tools have told you — say you do not "
            "know rather than guessing. Then ask one short closed question and stop and "
            f'listen — for example "{closed_question}". Do NOT read the details again. '
            "Nothing has been booked or changed yet.",
            {
                "readback": readback,
                "unclear": True,
                "caller_asked_question": True,
                "answer_question_first": True,
                "ask_closed_question": True,
                "closed_question": closed_question,
            },
        )
    if outcome is ConfirmationOutcome.UNCLEAR:
        return ToolResult(
            ToolStatus.NEEDS_CONFIRMATION,
            "That was not a clear yes, and the caller has already heard the details. Do "
            "NOT read them again. Ask one short closed question and then stop and listen "
            f'— for example "{closed_question}". Nothing has been booked or changed yet.',
            {
                "readback": readback,
                "unclear": True,
                "ask_closed_question": True,
                "closed_question": closed_question,
            },
        )
    if repeats > MAX_FULL_READBACKS:
        return ToolResult(
            ToolStatus.NEEDS_CONFIRMATION,
            f"You have already read these details out {repeats - 1} times and {what} still "
            "has not happened. Do NOT read them again. Ask one short closed question and "
            f'then stop and listen — for example "{closed_question}". Nothing '
            "has been booked or changed yet.",
            {
                "readback": readback,
                "ask_closed_question": True,
                "closed_question": closed_question,
                "readbacks": repeats,
            },
        )
    return ToolResult(
        ToolStatus.NEEDS_CONFIRMATION,
        "Read these details back to the caller word for word and ask them to confirm. "
        "Nothing has been booked or changed yet.",
        {"readback": readback},
    )


# --- check_availability -------------------------------------------------------


@log_operation("TOOL_CHECK_AVAILABILITY", redact=("raw_args",))
async def handle_check_availability(
    session: SessionState, client: ReservationApiClient, raw_args: dict[str, Any]
) -> ToolResult:
    """Read-only availability lookup. Never fabricates a slot the API did not return."""
    args, failure = _parse_args(CheckAvailabilityArgs, raw_args, "check_availability")
    if args is None:
        return failure if failure is not None else _invalid("Invalid arguments.")

    profile = get_restaurant()
    date, failure = _resolve_date_arg(args.date)
    if date is None:
        return failure if failure is not None else _invalid("Invalid date.")

    time: str | None = None
    if args.time is not None:
        time, failure = _resolve_time_arg(args.time)
        if time is None:
            return failure if failure is not None else _invalid("Invalid time.")

    # Structural gate before any API call. Without a time we still want the
    # party-size and closed-day verdicts, so probe with the opening time.
    failure = _validation_failure(profile, date, time or profile.hours_open, args.party_size)
    if failure is not None:
        return failure

    async with session.lock:
        # Shopping for a different date or party size is not a confirmation of
        # the one already read back — invalidate rather than leave it standing.
        session.note_field_change(session.draft.update(date=date, party_size=args.party_size))

    if time is None and not args.list_day:
        return ToolResult(
            ToolStatus.NEEDS_MORE_INFO,
            f"Luma Bistro seats from {profile.hours_open}. Ask the caller what time they "
            "would like on that date, then check again.",
            {"date": date, "party_size": args.party_size},
        )

    if time is None:
        return await _probe_day(session, client, profile, date, args.party_size)

    try:
        availability = await client.check_availability(
            date=date, time=time, party_size=args.party_size
        )
    except SlotInvalidError:
        return _invalid(
            f"We do not have a {time} seating on {date}. Offer another time on the same "
            "day or another day.",
            date=date,
            time=time,
        )
    except TemporaryAPIError as exc:
        session.record_api_error(f"availability lookup failed for {date} {time}")
        return _api_error(
            "The booking system is not responding. Apologise, and either try once more "
            "in a moment or offer to put the caller through to a team member.",
            retry_advice="retry once, then offer a handoff",
            retry_after_ms=exc.retry_after_ms,
        )
    except ReservationApiError as exc:
        session.record_api_error(f"availability lookup error: {type(exc).__name__}")
        return _api_error(
            "The booking system returned an unexpected error. Apologise and offer to put "
            "the caller through to a team member.",
            retry_advice="offer a handoff",
        )

    if availability.available:
        async with session.lock:
            session.last_checked_slot = (date, time, args.party_size)
            session.note_field_change(session.draft.update(time=time))
        session.note_fact(f"{date} {time} confirmed available for {args.party_size}")
        return ToolResult(
            ToolStatus.OK,
            f"{time} on {date} is available for {args.party_size}. Offer to book it and "
            "collect the name and phone number if you do not have them yet.",
            {
                "available": True,
                "date": date,
                "time": time,
                "party_size": args.party_size,
                "remaining_capacity": availability.remaining_capacity,
            },
        )

    session.note_fact(f"{date} {time} unavailable for {args.party_size}")
    alternatives = _alternatives_payload(availability.alternatives)
    return ToolResult(
        ToolStatus.UNAVAILABLE,
        f"{time} on {date} is fully booked for {args.party_size}. Offer ONLY the "
        "alternatives listed here — they come from the live booking system.",
        {
            "available": False,
            "date": date,
            "time": time,
            "party_size": args.party_size,
            "alternatives": alternatives,
        },
    )


async def _probe_day(
    session: SessionState,
    client: ReservationApiClient,
    profile: RestaurantProfile,
    date: str,
    party_size: int,
) -> ToolResult:
    """Bounded parallel probe of the profile's slot grid for one date."""
    grid = _slot_grid(profile)
    outcomes = await asyncio.gather(
        *(client.check_availability(date=date, time=slot, party_size=party_size) for slot in grid),
        return_exceptions=True,
    )

    open_slots: list[dict[str, Any]] = []
    answered = 0
    temporary_failures = 0
    for slot, outcome in zip(grid, outcomes, strict=True):
        if isinstance(outcome, AvailabilityResponse):
            answered += 1
            if outcome.available:
                open_slots.append(
                    {
                        "date": date,
                        "time": slot,
                        "remaining_capacity": outcome.remaining_capacity,
                    }
                )
        elif isinstance(outcome, TemporaryAPIError):
            temporary_failures += 1
        elif isinstance(outcome, SlotInvalidError):
            continue
        elif isinstance(outcome, BaseException):
            logger.warning("DAY_PROBE_SLOT_ERROR", date=date, error_type=type(outcome).__name__)

    logger.info(
        "DAY_PROBE_COMPLETED",
        date=date,
        probed=len(grid),
        answered=answered,
        open_slots=len(open_slots),
        temporary_failures=temporary_failures,
    )

    if answered == 0 and temporary_failures:
        session.record_api_error(f"day availability probe failed for {date}")
        return _api_error(
            "The booking system is not responding. Apologise and offer to put the caller "
            "through to a team member.",
            retry_advice="offer a handoff",
        )
    if answered == 0:
        return _invalid(f"We are not taking bookings for {date}. Offer another date.", date=date)
    if not open_slots:
        return ToolResult(
            ToolStatus.UNAVAILABLE,
            f"{date} is fully booked for {party_size}. Offer another date.",
            {"date": date, "party_size": party_size, "alternatives": []},
        )
    async with session.lock:
        session.last_checked_slot = (date, open_slots[0]["time"], party_size)
    return ToolResult(
        ToolStatus.OK,
        f"These are the real open times on {date} for {party_size}, straight from the "
        "booking system. Read out two or three of them; do not invent others.",
        {"date": date, "party_size": party_size, "slots": open_slots},
    )


# --- create_reservation -------------------------------------------------------


@log_operation("TOOL_CREATE_RESERVATION", redact=("raw_args",))
async def handle_create_reservation(
    session: SessionState, client: ReservationApiClient, raw_args: dict[str, Any]
) -> ToolResult:
    """Propose a booking, then execute it once the caller's own words approve it."""
    args, failure = _parse_args(CreateReservationArgs, raw_args, "create_reservation")
    if args is None:
        return failure if failure is not None else _invalid("Invalid arguments.")
    session.set_intent("book a new reservation")

    try:
        phone = normalize_phone(args.phone)
    except PhoneValidationError:
        return _invalid(
            "That phone number did not come through properly. Ask the caller to repeat "
            "it digit by digit, then try again.",
            field="phone",
        )

    profile = get_restaurant()
    date, failure = _resolve_date_arg(args.date)
    if date is None:
        return failure if failure is not None else _invalid("Invalid date.")
    time, failure = _resolve_time_arg(args.time)
    if time is None:
        return failure if failure is not None else _invalid("Invalid time.")
    failure = _validation_failure(profile, date, time, args.party_size)
    if failure is not None:
        return failure

    notes = args.notes or None
    fingerprint = ("create", args.name, phone, date, time, str(args.party_size), notes or "")
    # Decision-critical first. The readback is handed to the LLM as the sentence
    # it has to say, and the caller may answer as soon as it starts speaking —
    # so the three fields delivery is judged on have to be the ones at the front
    # (Gemini's refinement of the 2026-08-02 fix; the prompt says the same thing
    # in words, and `conversation/readback.py` is what enforces it).
    readback = {
        "date": date,
        "time": time,
        "party_size": args.party_size,
        "name": args.name,
        "phone": phone,
        "notes": notes,
    }

    wait_event: asyncio.Event | None = None
    outcome = ConfirmationOutcome.PROPOSED
    idempotency_key = ""
    async with session.lock:
        if session.closed:
            return _session_closed_result()
        changed = session.draft.update(
            name=args.name,
            phone=phone,
            date=date,
            time=time,
            party_size=args.party_size,
            notes=notes,
        )
        session.note_field_change(changed)

        cached = session.cached_result(fingerprint)
        if cached is not None:
            return _already_done_result(cached)

        admission = session.admit_execution(fingerprint)
        if admission is ExecutionAdmission.BUSY:
            return _busy_result()
        if admission is ExecutionAdmission.DUPLICATE_IN_FLIGHT:
            wait_event = session.inflight_event
        else:
            outcome, pending = session.resolve_confirmation(
                PendingKind.CREATE, fingerprint, readback
            )
            if outcome is ConfirmationOutcome.APPROVED:
                idempotency_key = pending.idempotency_key or uuid.uuid4().hex
                session.begin_execution(fingerprint)

    if wait_event is not None:
        return await _await_duplicate(session, wait_event, fingerprint)
    if outcome is not ConfirmationOutcome.APPROVED:
        return _confirmation_result(
            outcome,
            readback,
            PendingKind.CREATE,
            session.readback_repeats,
            caller_asked_question=_caller_asked_question(session, outcome),
        )

    # --- execution phase: lock released, in-flight slot held ------------------
    payload = ReservationCreateRequest(
        name=args.name,
        phone=phone,
        date=date,
        time=time,
        party_size=args.party_size,
        notes=notes,
    )
    logger.info(
        "CREATE_EXECUTING",
        session_id=session.session_id,
        masked_phone=mask_phone(phone),
        date=date,
        time=time,
        party_size=args.party_size,
    )
    async with _ExecutionSlot(session, fingerprint, PendingKind.CREATE) as slot:
        try:
            reservation = await _create_with_same_key_replay(client, payload, idempotency_key)
        except SlotUnavailableError as exc:
            await slot.failed()
            session.record_operation("create", "slot_unavailable", f"{date} {time}")
            return ToolResult(
                ToolStatus.UNAVAILABLE,
                f"{time} on {date} was taken before we could book it. Apologise and offer "
                "ONLY these alternatives from the booking system; booking one needs a fresh "
                "confirmation.",
                {"alternatives": _alternatives_payload(exc.alternatives)},
            )
        except SlotInvalidError:
            await slot.failed()
            session.record_operation("create", "invalid_slot", f"{date} {time}")
            return _invalid(
                f"We do not have a {time} seating on {date}. Offer another time.",
                date=date,
                time=time,
            )
        except UncertainWriteError:
            await slot.failed(retain_key=idempotency_key)
            session.record_api_error(f"create outcome unknown after replay for {date} {time}")
            session.record_operation("create", "uncertain", f"{date} {time}")
            return _api_error(
                "I could not get a clear answer from the booking system, so I cannot promise "
                "the table is held. Do NOT try to book again. Tell the caller honestly and "
                "offer to put them through to a team member who can check.",
                retry_advice="do not retry; offer a handoff",
                suggest_handoff=True,
            )
        except TemporaryAPIError as exc:
            await slot.failed()
            session.record_api_error(f"create failed (temporary) for {date} {time}")
            session.record_operation("create", "temporary_failure", f"{date} {time}")
            return _api_error(
                "The booking system is briefly unavailable, so nothing was booked. Offer to "
                "try once more in a moment or to put the caller through to a team member.",
                retry_advice="one retry, then offer a handoff",
                retry_after_ms=exc.retry_after_ms,
            )
        except ReservationApiError as exc:
            await slot.failed()
            session.record_api_error(f"create error: {type(exc).__name__}")
            session.record_operation("create", "error", type(exc).__name__)
            return _api_error(
                "The booking system returned an unexpected error and nothing was booked. "
                "Offer to put the caller through to a team member.",
                retry_advice="offer a handoff",
            )

        if not await slot.succeeded(reservation):
            # The caller hung up mid-write. The booking exists, but this session
            # is gone; say nothing about it rather than reporting success.
            return _session_closed_result()

    session.record_operation(
        "create",
        "succeeded",
        f"{reservation.date} {reservation.time} party {reservation.party_size}",
    )
    return ToolResult(
        ToolStatus.OK,
        "Booked. Read the confirmation code back to the caller one character at a time.",
        {"reservation": _reservation_payload(reservation)},
    )


async def _create_with_same_key_replay(
    client: ReservationApiClient, payload: ReservationCreateRequest, key: str
) -> Reservation:
    """Retry an uncertain create exactly once with the SAME key (API replay guarantee)."""
    try:
        return await client.create_reservation(payload, key)
    except UncertainWriteError:
        logger.warning("CREATE_UNCERTAIN_REPLAYING_SAME_KEY", date=payload.date, time=payload.time)
        return await client.create_reservation(payload, key)


class _ExecutionSlot:
    """Owns the in-flight execution slot for one mutation and guarantees release.

    The slot is claimed under the session lock and then held across an HTTP
    round trip with the lock released. Every outcome the handler maps releases
    it explicitly; :meth:`__aexit__` is the backstop for the outcomes nobody
    maps — an ``asyncio.CancelledError`` when the call drops mid-write, or an
    unexpected exception. Without that backstop the slot leaks: the session
    stays BUSY for the rest of the call and every duplicate waiter blocks
    forever on an event that is never set.

    Releases are idempotent and ownership-checked in
    :meth:`SessionState.finish_execution`, so a backstop release after a normal
    one is free, and a release arriving after ``aclose`` cannot resurrect a
    closed session.
    """

    __slots__ = ("_fingerprint", "_kind", "_released", "_session")

    def __init__(
        self, session: SessionState, fingerprint: tuple[str, ...], kind: PendingKind
    ) -> None:
        self._session = session
        self._fingerprint = fingerprint
        self._kind = kind
        self._released = False

    async def __aenter__(self) -> _ExecutionSlot:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if not self._released:
            logger.warning(
                "EXECUTION_SLOT_RELEASED_BY_BACKSTOP",
                session_id=self._session.session_id,
                kind=self._kind.value,
                error_type=exc_type.__name__ if exc_type is not None else None,
            )
            await self._release(None)
        return False  # never swallow: CancelledError must keep propagating

    async def succeeded(self, reservation: Reservation) -> bool:
        """Cache the outcome, release the slot, select the booking.

        Returns ``False`` when the session closed underneath the write, in which
        case nothing was recorded and the handler must not claim success.
        """
        return await self._release(reservation)

    async def failed(self, *, retain_key: str | None = None) -> bool:
        """Release the slot after a failed mutation; cache nothing."""
        return await self._release(None, retain_key=retain_key)

    async def _release(
        self, reservation: Reservation | None, *, retain_key: str | None = None
    ) -> bool:
        self._released = True
        try:
            async with self._session.lock:
                return self._apply(reservation, retain_key)
        except asyncio.CancelledError:
            # Cancelled again while waiting for the lock. The slot still has to
            # go, and ``finish_execution`` is synchronous, so running it without
            # the lock is atomic with respect to the event loop regardless.
            self._apply(reservation, retain_key)
            raise

    def _apply(self, reservation: Reservation | None, retain_key: str | None) -> bool:
        released = self._session.finish_execution(self._fingerprint, self._kind, reservation)
        if not released:
            return False
        if reservation is not None:
            self._session.select_reservation(reservation)
        if retain_key:
            self._session.retain_idempotency_key(self._fingerprint, retain_key)
        return True


# --- find_reservation ---------------------------------------------------------


@log_operation("TOOL_FIND_RESERVATION", redact=("raw_args",))
async def handle_find_reservation(
    session: SessionState, client: ReservationApiClient, raw_args: dict[str, Any]
) -> ToolResult:
    """Search by phone or confirmation code, and record which one the caller means."""
    args, failure = _parse_args(FindReservationArgs, raw_args, "find_reservation")
    if args is None:
        return failure if failure is not None else _invalid("Invalid arguments.")

    # A selection wins over any identifier sent alongside it. Models routinely
    # echo the phone number back with the index; requiring the index to arrive
    # alone made that call re-search, re-offer the same two candidates and loop
    # the caller through the disambiguation forever.
    if args.selection_index is not None and session.candidates:
        return await _select_candidate(session, args.selection_index)

    phone: str | None = None
    if args.phone:
        try:
            phone = normalize_phone(args.phone)
        except PhoneValidationError:
            return _invalid(
                "That phone number did not come through properly. Ask the caller to "
                "repeat it digit by digit.",
                field="phone",
            )
    code = args.confirmation_code.strip().upper() if args.confirmation_code else None
    if not phone and not code:
        return _invalid(
            "I need either the phone number on the booking or the confirmation code. "
            "Ask the caller for one of them.",
            missing_fields=["phone", "confirmation_code"],
        )

    try:
        found = await client.search(phone=phone, confirmation_code=code)
    except TemporaryAPIError as exc:
        session.record_api_error("reservation search failed")
        return _api_error(
            "I cannot reach the booking system to look that up. Offer to try again in a "
            "moment or to put the caller through to a team member.",
            retry_advice="retry once, then offer a handoff",
            retry_after_ms=exc.retry_after_ms,
        )
    except ReservationApiError as exc:
        session.record_api_error(f"search error: {type(exc).__name__}")
        return _api_error(
            "The booking system returned an unexpected error on that lookup. Offer a "
            "handoff to a team member.",
            retry_advice="offer a handoff",
        )

    results = found.results
    if phone:
        async with session.lock:
            session.draft.update(phone=phone)

    if not results:
        async with session.lock:
            session.set_candidates([])
        return ToolResult(
            ToolStatus.OK,
            "No reservation matches those details. Ask the caller to double-check the "
            "phone number or confirmation code — do not guess at a booking.",
            {"found": 0, "results": []},
        )

    if len(results) == 1:
        reservation = results[0]
        async with session.lock:
            session.set_candidates(results)
            session.select_reservation(reservation)
        session.note_fact(
            f"found booking {mask_confirmation_code(reservation.confirmation_code)} "
            f"on {reservation.date} at {reservation.time}"
        )
        return ToolResult(
            ToolStatus.OK,
            "Found it. Read the date, time and party size back so the caller can confirm "
            "it is the right booking.",
            {"found": 1, "reservation": _reservation_payload(reservation)},
        )

    async with session.lock:
        session.set_candidates(results)
    return ToolResult(
        ToolStatus.NEEDS_DISAMBIGUATION,
        "There is more than one booking on that number. Read these out and ask which one "
        "they mean, then call find_reservation again with selection_index or the "
        "confirmation code.",
        {
            "found": len(results),
            "candidates": [
                {
                    "selection_index": index,
                    "confirmation_code": reservation.confirmation_code,
                    "date": reservation.date,
                    "time": reservation.time,
                    "party_size": reservation.party_size,
                    "status": reservation.status,
                    "phone_masked": mask_phone(reservation.phone),
                }
                for index, reservation in enumerate(results, start=1)
            ],
        },
    )


async def _select_candidate(session: SessionState, selection_index: int) -> ToolResult:
    async with session.lock:
        candidates = list(session.candidates)
        if not 1 <= selection_index <= len(candidates):
            return _invalid(
                "That was not one of the options I read out. Read the choices again and "
                "ask the caller which one they mean.",
                candidate_count=len(candidates),
            )
        reservation = candidates[selection_index - 1]
        session.select_reservation(reservation)
    return ToolResult(
        ToolStatus.OK,
        "Selected. Read the date, time and party size back to confirm it is the right booking.",
        {"found": 1, "reservation": _reservation_payload(reservation)},
    )


# --- modify_reservation -------------------------------------------------------


@log_operation("TOOL_MODIFY_RESERVATION", redact=("raw_args",))
async def handle_modify_reservation(
    session: SessionState, client: ReservationApiClient, raw_args: dict[str, Any]
) -> ToolResult:
    """Change the selected booking. Confirmation binds to the id plus the target state."""
    args, failure = _parse_args(ModifyReservationArgs, raw_args, "modify_reservation")
    if args is None:
        return failure if failure is not None else _invalid("Invalid arguments.")
    session.set_intent("change an existing reservation")

    snapshot = session.selected_snapshot
    if snapshot is None or session.selected_reservation_id is None:
        return _invalid(
            "I do not have a booking selected yet. Look it up first with "
            "find_reservation using the phone number or confirmation code.",
            needs_tool="find_reservation",
        )
    if snapshot.status == "cancelled":
        return _invalid(
            "That booking is already cancelled, so it cannot be changed. Offer to make a "
            "new reservation instead.",
            status=snapshot.status,
        )

    profile = get_restaurant()
    target_date, target_time = snapshot.date, snapshot.time
    if args.date is not None:
        target_date, failure = _resolve_date_arg(args.date)
        if target_date is None:
            return failure if failure is not None else _invalid("Invalid date.")
    if args.time is not None:
        target_time, failure = _resolve_time_arg(args.time)
        if target_time is None:
            return failure if failure is not None else _invalid("Invalid time.")
    target_party = args.party_size if args.party_size is not None else snapshot.party_size
    target_notes = args.notes if args.notes is not None else snapshot.notes

    if (target_date, target_time, target_party, target_notes) == (
        snapshot.date,
        snapshot.time,
        snapshot.party_size,
        snapshot.notes,
    ):
        return _invalid(
            "Nothing would actually change. Ask the caller what they would like to move or adjust.",
            needs_change=True,
        )

    failure = _validation_failure(profile, target_date, target_time, target_party)
    if failure is not None:
        return failure

    reservation_id = session.selected_reservation_id
    fingerprint = (
        "modify",
        reservation_id,
        target_date,
        target_time,
        str(target_party),
        target_notes or "",
    )
    # Same ordering rule as create: the new values first, then which booking they
    # belong to. ``previously`` is what tells the delivery check *which* of them
    # this operation actually moves — see `readback.changed_fields`.
    readback = {
        "date": target_date,
        "time": target_time,
        "party_size": target_party,
        "notes": target_notes,
        "confirmation_code": snapshot.confirmation_code,
        "previously": {
            "date": snapshot.date,
            "time": snapshot.time,
            "party_size": snapshot.party_size,
        },
    }

    wait_event: asyncio.Event | None = None
    outcome = ConfirmationOutcome.PROPOSED
    async with session.lock:
        if session.closed:
            return _session_closed_result()
        cached = session.cached_result(fingerprint)
        if cached is not None:
            return _already_done_result(cached)
        admission = session.admit_execution(fingerprint)
        if admission is ExecutionAdmission.BUSY:
            return _busy_result()
        if admission is ExecutionAdmission.DUPLICATE_IN_FLIGHT:
            wait_event = session.inflight_event
        else:
            outcome, _pending = session.resolve_confirmation(
                PendingKind.MODIFY, fingerprint, readback
            )
            if outcome is ConfirmationOutcome.APPROVED:
                session.begin_execution(fingerprint)

    if wait_event is not None:
        return await _await_duplicate(session, wait_event, fingerprint)
    if outcome is not ConfirmationOutcome.APPROVED:
        return _confirmation_result(
            outcome,
            readback,
            PendingKind.MODIFY,
            session.readback_repeats,
            caller_asked_question=_caller_asked_question(session, outcome),
        )

    update = ReservationUpdateRequest(
        date=target_date,
        time=target_time,
        party_size=target_party,
        notes=target_notes if target_notes != snapshot.notes else None,
    )
    logger.info(
        "MODIFY_EXECUTING",
        session_id=session.session_id,
        confirmation_code=mask_confirmation_code(snapshot.confirmation_code),
        date=target_date,
        time=target_time,
        party_size=target_party,
    )
    async with _ExecutionSlot(session, fingerprint, PendingKind.MODIFY) as slot:
        try:
            reservation = await client.update_reservation(reservation_id, update)
        except AlreadyCancelledError:
            await slot.failed()
            session.record_operation("modify", "already_cancelled", reservation_id)
            return _invalid(
                "That booking has already been cancelled, so there is nothing to change. "
                "Offer to make a new reservation.",
                status="cancelled",
            )
        except SlotUnavailableError as exc:
            await slot.failed()
            session.record_operation("modify", "slot_unavailable", f"{target_date} {target_time}")
            return ToolResult(
                ToolStatus.UNAVAILABLE,
                f"{target_time} on {target_date} cannot take {target_party}. The original "
                "booking is untouched. Offer ONLY these alternatives from the booking system.",
                {"alternatives": _alternatives_payload(exc.alternatives)},
            )
        except SlotInvalidError:
            await slot.failed()
            session.record_operation("modify", "invalid_slot", f"{target_date} {target_time}")
            return _invalid(
                f"We do not have a {target_time} seating on {target_date}. The original "
                "booking is untouched. Offer another time.",
                date=target_date,
                time=target_time,
            )
        except NotFoundError:
            await slot.failed()
            session.record_operation("modify", "not_found", reservation_id)
            return _invalid(
                "I can no longer find that booking. Ask the caller to confirm the "
                "confirmation code and look it up again.",
                needs_tool="find_reservation",
            )
        except UncertainWriteError:
            return await _reconcile_modify(
                session,
                client,
                slot,
                snapshot,
                target_date,
                target_time,
                target_party,
                target_notes,
            )
        except TemporaryAPIError as exc:
            await slot.failed()
            session.record_api_error(f"modify failed (temporary) for {reservation_id}")
            session.record_operation("modify", "temporary_failure", reservation_id)
            return _api_error(
                "The booking system is briefly unavailable, so nothing was changed. Offer to "
                "try again shortly or to put the caller through to a team member.",
                retry_advice="one retry, then offer a handoff",
                retry_after_ms=exc.retry_after_ms,
            )
        except ReservationApiError as exc:
            await slot.failed()
            session.record_api_error(f"modify error: {type(exc).__name__}")
            session.record_operation("modify", "error", type(exc).__name__)
            return _api_error(
                "The booking system returned an unexpected error and nothing was changed. "
                "Offer a handoff to a team member.",
                retry_advice="offer a handoff",
            )

        if not await slot.succeeded(reservation):
            return _session_closed_result()

    session.record_operation(
        "modify",
        "succeeded",
        f"{reservation.date} {reservation.time} party {reservation.party_size}",
    )
    return ToolResult(
        ToolStatus.OK,
        "Updated. Read the new date, time and party size back to the caller.",
        {"reservation": _reservation_payload(reservation)},
    )


async def _reconcile_modify(
    session: SessionState,
    client: ReservationApiClient,
    slot: _ExecutionSlot,
    snapshot: Reservation,
    target_date: str,
    target_time: str,
    target_party: int,
    target_notes: str | None,
) -> ToolResult:
    """Uncertain PATCH: GET and compare before deciding. Never a blind retry.

    The comparison covers **every** field in the modify fingerprint, notes
    included. Comparing only date/time/party read a PATCH that never landed as
    applied whenever the only difference was the note.
    """
    logger.warning(
        "MODIFY_UNCERTAIN_RECONCILING",
        confirmation_code=mask_confirmation_code(snapshot.confirmation_code),
    )
    try:
        found = await client.search(confirmation_code=snapshot.confirmation_code)
    except ReservationApiError:
        await slot.failed()
        session.record_api_error("modify outcome unknown and could not be reconciled")
        session.record_operation("modify", "uncertain", snapshot.reservation_id)
        return _api_error(
            "I could not confirm whether that change went through. Do NOT try again. "
            "Tell the caller honestly and offer to put them through to a team member.",
            retry_advice="do not retry; offer a handoff",
            suggest_handoff=True,
        )

    current = next((r for r in found.results if r.reservation_id == snapshot.reservation_id), None)
    if current is not None and (
        current.date,
        current.time,
        current.party_size,
        current.notes or "",
    ) == (target_date, target_time, target_party, target_notes or ""):
        if not await slot.succeeded(current):
            return _session_closed_result()
        session.record_operation("modify", "succeeded_after_reconciliation", current.reservation_id)
        return ToolResult(
            ToolStatus.OK,
            "The change did go through. Read the new date, time and party size back to the caller.",
            {"reservation": _reservation_payload(current), "reconciled": True},
        )

    await slot.failed()
    session.record_api_error("modify timed out; booking still shows the original details")
    session.record_operation("modify", "not_applied", snapshot.reservation_id)
    return _api_error(
        "The change did not go through and the original booking still stands. Tell the "
        "caller that, and ask whether to try again or put them through to a team member.",
        retry_advice="ask the caller before retrying",
        reservation=_reservation_payload(current) if current is not None else None,
    )


# --- cancel_reservation -------------------------------------------------------


@log_operation("TOOL_CANCEL_RESERVATION", redact=("raw_args",))
async def handle_cancel_reservation(
    session: SessionState, client: ReservationApiClient, raw_args: dict[str, Any]
) -> ToolResult:
    """Cancel the selected booking, once the caller has confirmed in their own words."""
    _args, failure = _parse_args(CancelReservationArgs, raw_args, "cancel_reservation")
    if failure is not None:
        return failure
    session.set_intent("cancel an existing reservation")

    snapshot = session.selected_snapshot
    if snapshot is None or session.selected_reservation_id is None:
        return _invalid(
            "I do not have a booking selected yet. Look it up first with "
            "find_reservation using the phone number or confirmation code.",
            needs_tool="find_reservation",
        )
    if snapshot.status == "cancelled":
        return ToolResult(
            ToolStatus.OK,
            "That booking is already cancelled. Reassure the caller that there is "
            "nothing further to do.",
            {"reservation": _reservation_payload(snapshot), "already_cancelled": True},
        )

    reservation_id = session.selected_reservation_id
    fingerprint = ("cancel", reservation_id)
    readback = {
        "date": snapshot.date,
        "time": snapshot.time,
        "party_size": snapshot.party_size,
        "confirmation_code": snapshot.confirmation_code,
    }

    wait_event: asyncio.Event | None = None
    outcome = ConfirmationOutcome.PROPOSED
    async with session.lock:
        if session.closed:
            return _session_closed_result()
        cached = session.cached_result(fingerprint)
        if cached is not None:
            return _already_done_result(cached)
        admission = session.admit_execution(fingerprint)
        if admission is ExecutionAdmission.BUSY:
            return _busy_result()
        if admission is ExecutionAdmission.DUPLICATE_IN_FLIGHT:
            wait_event = session.inflight_event
        else:
            outcome, _pending = session.resolve_confirmation(
                PendingKind.CANCEL, fingerprint, readback
            )
            if outcome is ConfirmationOutcome.APPROVED:
                session.begin_execution(fingerprint)

    if wait_event is not None:
        return await _await_duplicate(session, wait_event, fingerprint)
    if outcome is not ConfirmationOutcome.APPROVED:
        return _confirmation_result(
            outcome,
            readback,
            PendingKind.CANCEL,
            session.readback_repeats,
            caller_asked_question=_caller_asked_question(session, outcome),
        )

    logger.info(
        "CANCEL_EXECUTING",
        session_id=session.session_id,
        confirmation_code=mask_confirmation_code(snapshot.confirmation_code),
    )
    async with _ExecutionSlot(session, fingerprint, PendingKind.CANCEL) as slot:
        try:
            reservation = await client.cancel_reservation(reservation_id)
        except NotFoundError:
            await slot.failed()
            session.record_operation("cancel", "not_found", reservation_id)
            return _invalid(
                "I can no longer find that booking. Ask the caller to confirm the "
                "confirmation code and look it up again.",
                needs_tool="find_reservation",
            )
        except UncertainWriteError:
            await slot.failed()
            session.record_api_error("cancel outcome unknown after the client's retry")
            session.record_operation("cancel", "uncertain", reservation_id)
            return _api_error(
                "I could not confirm the cancellation went through. Tell the caller honestly "
                "and offer to put them through to a team member who can check.",
                retry_advice="do not retry; offer a handoff",
                suggest_handoff=True,
            )
        except TemporaryAPIError as exc:
            await slot.failed()
            session.record_api_error(f"cancel failed (temporary) for {reservation_id}")
            session.record_operation("cancel", "temporary_failure", reservation_id)
            return _api_error(
                "The booking system is briefly unavailable, so the booking still stands. "
                "Offer to try again shortly or to put the caller through to a team member.",
                retry_advice="one retry, then offer a handoff",
                retry_after_ms=exc.retry_after_ms,
            )
        except ReservationApiError as exc:
            await slot.failed()
            session.record_api_error(f"cancel error: {type(exc).__name__}")
            session.record_operation("cancel", "error", type(exc).__name__)
            return _api_error(
                "The booking system returned an unexpected error and the booking still "
                "stands. Offer a handoff to a team member.",
                retry_advice="offer a handoff",
            )

        if not await slot.succeeded(reservation):
            return _session_closed_result()

    session.record_operation("cancel", "succeeded", reservation_id)
    return ToolResult(
        ToolStatus.OK,
        "Cancelled. Confirm to the caller that the table has been released.",
        {"reservation": _reservation_payload(reservation)},
    )


# --- request_handoff ----------------------------------------------------------


@log_operation("TOOL_REQUEST_HANDOFF", redact=("raw_args",))
async def handle_request_handoff(
    session: SessionState, client: ReservationApiClient, raw_args: dict[str, Any]
) -> ToolResult:
    """Queue a human handoff. Success is claimed only on a 2xx from the API."""
    args, failure = _parse_args(RequestHandoffArgs, raw_args, "request_handoff")
    if args is None:
        return failure if failure is not None else _invalid("Invalid arguments.")

    request = build_handoff_request(session, args.reason)
    logger.info(
        "HANDOFF_SUBMITTING",
        session_id=session.session_id,
        **handoff_log_fields(session, args.reason),
    )
    try:
        response = await client.submit_handoff(request)
    except ReservationApiError as exc:
        session.record_api_error(f"handoff submission failed: {type(exc).__name__}")
        session.record_operation("handoff", "failed", args.reason)
        logger.warning(
            "HANDOFF_SUBMISSION_FAILED",
            session_id=session.session_id,
            error_type=type(exc).__name__,
        )
        return _api_error(
            "I could not queue the transfer. Do NOT tell the caller they are being "
            "transferred. Apologise, give them the restaurant's number, and say someone "
            "will call them back.",
            transfer_queued=False,
            summary=request.conversation_summary,
        )

    session.record_operation("handoff", "queued", args.reason)
    return ToolResult(
        ToolStatus.HANDOFF,
        "A team member has been asked to take over. Tell the caller someone will be with "
        "them shortly, and stay on the line.",
        {
            "transfer_queued": True,
            "handoff_id": response.handoff_id,
            "status": response.status,
            "summary": response.conversation_summary,
        },
    )


ToolHandler = Callable[[SessionState, ReservationApiClient, dict[str, Any]], Awaitable[ToolResult]]

#: Name -> handler, for CP4's dispatch. Keys match ``TOOL_DEFINITIONS``.
TOOL_HANDLERS: dict[str, ToolHandler] = {
    "check_availability": handle_check_availability,
    "create_reservation": handle_create_reservation,
    "find_reservation": handle_find_reservation,
    "modify_reservation": handle_modify_reservation,
    "cancel_reservation": handle_cancel_reservation,
    "request_handoff": handle_request_handoff,
}

__all__ = [
    "MAX_DAY_PROBE_SLOTS",
    "TOOL_DEFINITIONS",
    "TOOL_HANDLERS",
    "TimeFormatError",
    "ToolHandler",
    "ToolResult",
    "ToolStatus",
    "handle_cancel_reservation",
    "handle_check_availability",
    "handle_create_reservation",
    "handle_find_reservation",
    "handle_modify_reservation",
    "handle_request_handoff",
    "normalize_time",
]
