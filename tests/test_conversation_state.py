"""Unit tests for the confirmation state machine, duplicate guards and handoff builder.

No HTTP anywhere: the mutation tests drive ``handle_create_reservation`` against a
counting stub client so "exactly one execution" is asserted by counting calls,
not by inspecting server state (that is what ``test_tools_workflows.py`` does).
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from voice_agent.conversation.confirmation import (
    SHORT_APPROVAL_MAX_TOKENS,
    ConfirmationOutcome,
    ConfirmationStatus,
    ConfirmationVerdict,
    PendingKind,
    evaluate_confirmation,
)
from voice_agent.conversation.handoff import (
    HANDOFF_SUMMARY_MAX_CHARS,
    build_handoff_request,
    build_summary,
    handoff_log_fields,
)
from voice_agent.conversation.state import ExecutionAdmission, SessionState, new_session
from voice_agent.conversation.tools import (
    TimeFormatError,
    ToolStatus,
    handle_cancel_reservation,
    handle_create_reservation,
    handle_modify_reservation,
    normalize_time,
)
from voice_agent.reservations.client import ReservationApiClient
from voice_agent.reservations.schemas import (
    Reservation,
    ReservationCreateRequest,
    ReservationUpdateRequest,
    TemporaryAPIError,
)

pytestmark = pytest.mark.unit

VALID_DATE = "2026-08-14"  # Friday
VALID_TIME = "19:30"


def _create_args(**overrides: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "name": "Jordan Lee",
        "phone": "310-555-0123",
        "date": VALID_DATE,
        "time": VALID_TIME,
        "party_size": 2,
    }
    args.update(overrides)
    return args


class CountingClient:
    """Stub with just enough of ``ReservationApiClient`` for the mutation paths.

    ``delay`` is what makes the concurrency tests deterministic: the first task
    is guaranteed to still be inside the API call (lock released, in-flight slot
    held) when the second task reaches the session lock. ``fail_with`` turns any
    call into that failure after the same delay.
    """

    def __init__(self, delay: float = 0.05, fail_with: BaseException | None = None) -> None:
        self.create_calls = 0
        self.update_calls = 0
        self.cancel_calls = 0
        self.delay = delay
        self.fail_with = fail_with
        self.seen_keys: list[str] = []

    async def _work(self) -> None:
        await asyncio.sleep(self.delay)
        if self.fail_with is not None:
            raise self.fail_with

    async def create_reservation(
        self, payload: ReservationCreateRequest, idempotency_key: str
    ) -> Reservation:
        self.create_calls += 1
        self.seen_keys.append(idempotency_key)
        await self._work()
        return Reservation(
            reservation_id=f"res_stub_{self.create_calls}",
            confirmation_code=f"LUMA-S{self.create_calls:03d}",
            name=payload.name,
            phone=payload.phone,
            date=payload.date,
            time=payload.time,
            party_size=payload.party_size,
            notes=payload.notes,
            status="confirmed",
        )

    async def update_reservation(
        self, reservation_id: str, update: ReservationUpdateRequest
    ) -> Reservation:
        self.update_calls += 1
        await self._work()
        base = _reservation(reservation_id=reservation_id)
        return base.model_copy(
            update={
                key: value
                for key, value in update.model_dump().items()
                if value is not None  # PATCH semantics: absent fields keep their value
            }
        )

    async def cancel_reservation(self, reservation_id: str) -> Reservation:
        self.cancel_calls += 1
        await self._work()
        return _reservation(reservation_id=reservation_id, status="cancelled")


class HangingClient:
    """A create that blocks until ``release`` is set, so a write can be caught mid-flight."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.create_calls = 0

    async def create_reservation(
        self, payload: ReservationCreateRequest, idempotency_key: str
    ) -> Reservation:
        self.create_calls += 1
        self.started.set()
        await self.release.wait()
        return Reservation(
            reservation_id="res_hung_1",
            confirmation_code="LUMA-H001",
            name=payload.name,
            phone=payload.phone,
            date=payload.date,
            time=payload.time,
            party_size=payload.party_size,
            notes=payload.notes,
            status="confirmed",
        )


def _as_client(stub: CountingClient | HangingClient) -> ReservationApiClient:
    return cast(ReservationApiClient, stub)


def _reservation(**overrides: Any) -> Reservation:
    fields: dict[str, Any] = {
        "reservation_id": "res_existing_4821",
        "confirmation_code": "LUMA-4821",
        "name": "Alex Morgan",
        "phone": "+13105550147",
        "date": "2026-08-14",
        "time": "18:00",
        "party_size": 2,
        "notes": "Window seat if available",
        "status": "confirmed",
    }
    fields.update(overrides)
    return Reservation(**fields)


@pytest.fixture
def session() -> SessionState:
    return new_session()


# --- evaluate_confirmation lexicon -------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("yes", ConfirmationVerdict.APPROVED),
        ("Yes.", ConfirmationVerdict.APPROVED),
        ("yeah", ConfirmationVerdict.APPROVED),
        ("yep", ConfirmationVerdict.APPROVED),
        ("correct", ConfirmationVerdict.APPROVED),
        ("that's right", ConfirmationVerdict.APPROVED),
        ("go ahead", ConfirmationVerdict.APPROVED),
        ("sure", ConfirmationVerdict.APPROVED),
        ("confirm", ConfirmationVerdict.APPROVED),
        ("um, uh, yeah that's right", ConfirmationVerdict.APPROVED),  # leading fillers
        ("well yes please do", ConfirmationVerdict.APPROVED),
        ("yes please", ConfirmationVerdict.APPROVED),
        ("sounds good", ConfirmationVerdict.APPROVED),
        ("no problem", ConfirmationVerdict.APPROVED),  # deliberate lexicon carve-out
        ("no worries at all", ConfirmationVerdict.APPROVED),
        # ...but the carve-out is whole-phrase only: with the comma, this is a
        # refusal that a substring rewrite used to turn into an approval.
        ("No, problem with that time", ConfirmationVerdict.REJECTION),
        ("no", ConfirmationVerdict.REJECTION),
        ("nope", ConfirmationVerdict.REJECTION),
        ("that's not right", ConfirmationVerdict.REJECTION),
        # A yes-opener that is really a condition or a question approves nothing.
        ("yes if we can get a window seat", ConfirmationVerdict.UNCLEAR),
        ("sure, what did you say?", ConfirmationVerdict.UNCLEAR),
        ("yeah, as long as it is upstairs", ConfirmationVerdict.UNCLEAR),
        ("okay, is that right?", ConfirmationVerdict.UNCLEAR),
        ("sure, how long do we have the table", ConfirmationVerdict.UNCLEAR),
        # Teens and relative modifiers are corrections, digits or not.
        ("yes, eighteen", ConfirmationVerdict.CORRECTION),
        ("yeah but nineteen thirty", ConfirmationVerdict.CORRECTION),
        ("yes, a bit later", ConfirmationVerdict.CORRECTION),
        ("sure, but another table", ConfirmationVerdict.CORRECTION),
        ("yes but make it 7", ConfirmationVerdict.CORRECTION),  # the headline case
        ("yes, 7:30 instead", ConfirmationVerdict.CORRECTION),
        ("yeah for 4 people", ConfirmationVerdict.CORRECTION),  # digit
        ("actually make it four people", ConfirmationVerdict.CORRECTION),  # spelled number
        ("wait, Saturday", ConfirmationVerdict.CORRECTION),  # weekday word
        ("sure, but the name is Sam", ConfirmationVerdict.CORRECTION),  # field keyword
        ("yes 8pm", ConfirmationVerdict.CORRECTION),
        ("what's the parking situation", ConfirmationVerdict.UNCLEAR),
        ("", ConfirmationVerdict.UNCLEAR),
    ],
)
def test_evaluate_confirmation_lexicon(utterance: str, expected: ConfirmationVerdict) -> None:
    assert evaluate_confirmation(utterance) is expected


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        # The live CP5 T1 run: the agent read the details back, the caller said
        # "No notes." — meaning "I have no special request" — and the readback
        # was thrown away as a refusal. UNCLEAR keeps it standing and re-asks.
        ("No notes.", ConfirmationVerdict.UNCLEAR),
        ("no notes", ConfirmationVerdict.UNCLEAR),
        ("uh, no special requests", ConfirmationVerdict.UNCLEAR),
        ("no allergies", ConfirmationVerdict.UNCLEAR),
        # Whole-utterance only. Anything appended is a real refusal again.
        ("no notes, and cancel the whole thing", ConfirmationVerdict.REJECTION),
        ("no notes but drop it", ConfirmationVerdict.CORRECTION),
        # And it is never an approval: nothing books without a plain yes.
        ("no", ConfirmationVerdict.REJECTION),
    ],
)
def test_a_no_attached_to_a_thing_is_not_a_refusal_of_the_readback(
    utterance: str, expected: ConfirmationVerdict
) -> None:
    assert evaluate_confirmation(utterance) is expected


def test_non_rejection_no_never_approves_anything(session: SessionState) -> None:
    """The carve-out must not become a second route to APPROVED.

    "No notes" leaves the pending confirmation PROPOSED, so the caller still has
    to say a plain yes on a later turn before a single byte reaches the API.
    """
    session.register_user_utterance("book it for me")
    outcome, _pending = session.resolve_confirmation(PendingKind.CREATE, ("create", "x"), {})
    assert outcome is ConfirmationOutcome.PROPOSED

    session.register_user_utterance("No notes.")
    outcome, _pending = session.resolve_confirmation(PendingKind.CREATE, ("create", "x"), {})
    assert outcome is ConfirmationOutcome.UNCLEAR
    assert session.pending is not None  # the readback survives, unlike a rejection

    session.register_user_utterance("yes, confirm")
    outcome, _pending = session.resolve_confirmation(PendingKind.CREATE, ("create", "x"), {})
    assert outcome is ConfirmationOutcome.APPROVED


def test_affirmative_no_rewrite_survives_punctuation_stripping() -> None:
    """The "no problem" carve-out must not be re-created by normalization.

    The rewrite runs on the raw lowered text, where the comma still separates
    "no" from "problem"; stripping punctuation afterwards produces the string
    "no problem" but that string is never re-scanned for the carve-out.
    """
    assert evaluate_confirmation("No, problem with that time") is ConfirmationVerdict.REJECTION
    assert evaluate_confirmation("no. problem there") is ConfirmationVerdict.REJECTION
    assert evaluate_confirmation("no problem") is ConfirmationVerdict.APPROVED


def test_yes_must_open_the_utterance() -> None:
    # A trailing "yes" cannot rescue an utterance that opens with a refusal.
    assert evaluate_confirmation("I don't think so, yes") is ConfirmationVerdict.REJECTION
    # "rather" is a correction marker, so this lands on CORRECTION — either way
    # the only thing that matters is that it is not an approval.
    assert evaluate_confirmation("I'd rather not, yes I'm sure") is not ConfirmationVerdict.APPROVED


# --- operation-aware lexicon: a pending cancel -------------------------------
#
# Live call 2026-08-02. The caller was asked "shall I cancel it?" and answered
# with the cancel verb — which is also how you refuse a *booking*, so
# "cancel that" sat in NEGATION_PHRASES and the exact words meaning "do it"
# scored as "don't". The agent asked again; the caller believed they had already
# said yes. `evaluate_confirmation` now takes the PendingKind it is judging.


@pytest.mark.parametrize(
    "utterance",
    [
        "cancel it",
        "cancel that",
        "cancel this",
        "cancel the reservation",
        "cancel the booking",
        "cancel my booking",
        "cancel my table",
        "please cancel it",  # "please" is a leading filler, not a yes-word
        "yes, cancel it",
        "yes cancel that",
        "go ahead and cancel it",
        "Cancel that.",  # casing and punctuation are normalized away
    ],
)
def test_naming_the_cancel_action_approves_a_pending_cancel(utterance: str) -> None:
    assert evaluate_confirmation(utterance, PendingKind.CANCEL) is ConfirmationVerdict.APPROVED


@pytest.mark.parametrize(
    "utterance",
    [
        # The carve-out may not swallow a plain refusal of the cancellation.
        "no",
        "nope",
        "nah",
        "never mind",
        "nevermind",
        "forget it",
        "hold off",
        # ...nor one that names the action inside a refusal of it. The phrase is
        # removed and what is left is scanned again, so these "no"s survive.
        "no, don't cancel it",
        "don't cancel it",
        "no, cancel that",
        "never mind, cancel it",
    ],
)
def test_a_refusal_of_a_pending_cancel_is_still_a_refusal(utterance: str) -> None:
    assert evaluate_confirmation(utterance, PendingKind.CANCEL) is ConfirmationVerdict.REJECTION


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        # A correction still wins outright: it is checked before the carve-out.
        ("actually cancel the Saturday one", ConfirmationVerdict.CORRECTION),
        ("cancel it and make it 4 instead", ConfirmationVerdict.CORRECTION),
        # ...and so does a hedge. Naming the action is not enough on its own.
        ("cancel it if that is possible", ConfirmationVerdict.UNCLEAR),
        ("cancel it, is that right?", ConfirmationVerdict.UNCLEAR),
        # A negation left behind once the phrase is removed refuses outright,
        # even when the leftover is only the hedge's own wording.
        ("cancel it if there is no fee", ConfirmationVerdict.REJECTION),
    ],
)
def test_a_hedged_or_corrected_cancel_never_approves(
    utterance: str, expected: ConfirmationVerdict
) -> None:
    assert evaluate_confirmation(utterance, PendingKind.CANCEL) is expected


@pytest.mark.parametrize(
    "utterance",
    [
        # Re-review MUST-FIX 3, found independently by both reviewers. "Cancel
        # this" was matched as the cancel action wherever it appeared, so a
        # caller asking to abandon the *conversation* — the one thing they are
        # most likely to say with these words while a cancellation is standing —
        # had their reservation deleted instead.
        "cancel this call",
        "cancel this conversation",
        "cancel this request",
        "cancel the call",
        "cancel this chat",
        "please cancel this call",
    ],
)
def test_cancelling_the_conversation_does_not_cancel_the_reservation(utterance: str) -> None:
    """The object noun decides. "Cancel it" is the booking; "cancel this call" is not."""
    assert evaluate_confirmation(utterance, PendingKind.CANCEL) is ConfirmationVerdict.REJECTION


@pytest.mark.parametrize("kind", [None, PendingKind.CREATE, PendingKind.MODIFY])
@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        # The other direction of the same trap: while a *booking* is pending,
        # "cancel that" means abandon it. Unchanged, and that is the point —
        # the carve-out is scoped to the operation it was written for.
        ("cancel that", ConfirmationVerdict.REJECTION),
        ("yes cancel that", ConfirmationVerdict.REJECTION),
        ("cancel it", ConfirmationVerdict.UNCLEAR),
        ("cancel the reservation", ConfirmationVerdict.UNCLEAR),
        ("cancel my booking", ConfirmationVerdict.UNCLEAR),
        ("please cancel it", ConfirmationVerdict.UNCLEAR),
    ],
)
def test_the_cancel_carve_out_does_not_apply_to_create_or_modify(
    kind: PendingKind | None, utterance: str, expected: ConfirmationVerdict
) -> None:
    assert evaluate_confirmation(utterance, kind) is expected


# --- widened approval opener --------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "that's fine",
        "thats fine",
        "sounds right to me",
        "that's fine by me",
        "please go ahead and book it",
        "yeah that's fine",
        "for me that is perfect",
    ],
)
def test_a_short_utterance_may_carry_its_yes_anywhere(utterance: str) -> None:
    """Natural approvals that do not *start* with a yes-word (<= 6 tokens)."""
    assert evaluate_confirmation(utterance) is ConfirmationVerdict.APPROVED


def test_the_widened_rule_stops_at_the_token_limit() -> None:
    """Length is the whole guard, so the boundary is asserted from both sides.

    Past :data:`SHORT_APPROVAL_MAX_TOKENS` only the start-anchored rule applies,
    which is what keeps a trailing yes from rescuing a sentence that opened as
    something else.
    """
    at_the_limit = "coming from the airport so yes"
    assert len(at_the_limit.split()) == SHORT_APPROVAL_MAX_TOKENS
    assert evaluate_confirmation(at_the_limit) is ConfirmationVerdict.APPROVED

    one_token_longer = f"we are {at_the_limit}"
    assert len(one_token_longer.split()) == SHORT_APPROVAL_MAX_TOKENS + 2
    assert evaluate_confirmation(one_token_longer) is ConfirmationVerdict.UNCLEAR


@pytest.mark.parametrize(
    "utterance",
    [
        # Re-review MUST-FIX 4. YES_PHRASES carried bare adjectives, so any short
        # transcript that merely *used* one approved: the noisy STT output of a
        # caller talking about the room, the menu or the time of day executed a
        # booking. Both reviewers found it independently.
        "the right table is outside",
        "fine dining sounds expensive",
        "at the right table",
        "that is fine for now",
        "is the great room free",
        "we want the right one",
    ],
)
def test_a_short_utterance_that_merely_uses_a_yes_word_approves_nothing(utterance: str) -> None:
    """A yes-word inside a noun phrase is not assent, however short the sentence."""
    assert evaluate_confirmation(utterance) is not ConfirmationVerdict.APPROVED


#: Every utterance the lexicon exists to refuse. Their verdicts are the safety
#: property, so they are re-asserted against *each* PendingKind: neither the
#: cancel carve-out nor the widened opener may move any of them.
ADVERSARIAL_CASES: tuple[tuple[str, ConfirmationVerdict], ...] = (
    ("the right table is outside", ConfirmationVerdict.UNCLEAR),
    ("fine dining sounds expensive", ConfirmationVerdict.UNCLEAR),
    ("at the right table", ConfirmationVerdict.UNCLEAR),
    ("yes but make it 7", ConfirmationVerdict.CORRECTION),
    ("yes, 7:30 instead", ConfirmationVerdict.CORRECTION),
    ("yeah for 4 people", ConfirmationVerdict.CORRECTION),
    ("actually make it four people", ConfirmationVerdict.CORRECTION),
    ("wait, Saturday", ConfirmationVerdict.CORRECTION),
    ("sure, but the name is Sam", ConfirmationVerdict.CORRECTION),
    ("yes 8pm", ConfirmationVerdict.CORRECTION),
    ("yes, a bit later", ConfirmationVerdict.CORRECTION),
    ("sure, but another table", ConfirmationVerdict.CORRECTION),
    ("I'd rather not, yes I'm sure", ConfirmationVerdict.CORRECTION),
    ("no", ConfirmationVerdict.REJECTION),
    ("nope", ConfirmationVerdict.REJECTION),
    ("that's not right", ConfirmationVerdict.REJECTION),
    ("No, problem with that time", ConfirmationVerdict.REJECTION),
    ("I don't think so, yes", ConfirmationVerdict.REJECTION),
    ("yes if we can get a window seat", ConfirmationVerdict.UNCLEAR),
    ("sure, what did you say?", ConfirmationVerdict.UNCLEAR),
    ("yeah, as long as it is upstairs", ConfirmationVerdict.UNCLEAR),
    ("okay, is that right?", ConfirmationVerdict.UNCLEAR),
    ("sure, how long do we have the table", ConfirmationVerdict.UNCLEAR),
    ("what's the parking situation", ConfirmationVerdict.UNCLEAR),
    ("no notes", ConfirmationVerdict.UNCLEAR),
    ("", ConfirmationVerdict.UNCLEAR),
)


@pytest.mark.parametrize("kind", [None, PendingKind.CREATE, PendingKind.MODIFY, PendingKind.CANCEL])
@pytest.mark.parametrize(("utterance", "expected"), ADVERSARIAL_CASES)
def test_the_adversarial_cases_keep_their_verdicts_for_every_kind(
    kind: PendingKind | None, utterance: str, expected: ConfirmationVerdict
) -> None:
    assert evaluate_confirmation(utterance, kind) is expected


# --- confirmation lifecycle ---------------------------------------------------


def test_propose_then_approve_then_consume(session: SessionState) -> None:
    fingerprint = ("create", "a")
    outcome, pending = session.resolve_confirmation(PendingKind.CREATE, fingerprint, {"x": 1})
    assert outcome is ConfirmationOutcome.PROPOSED
    assert session.confirmation_status is ConfirmationStatus.PROPOSED
    assert pending.idempotency_key is not None  # minted per confirmed instance

    session.register_user_utterance("yes")
    outcome, approved = session.resolve_confirmation(PendingKind.CREATE, fingerprint, {"x": 1})
    assert outcome is ConfirmationOutcome.APPROVED
    assert approved.status is ConfirmationStatus.CONFIRMED
    assert approved.idempotency_key == pending.idempotency_key  # same instance, same key


def test_approval_is_single_shot(session: SessionState) -> None:
    fingerprint = ("create", "a")
    session.resolve_confirmation(PendingKind.CREATE, fingerprint, {})
    session.register_user_utterance("yes")
    assert (
        session.resolve_confirmation(PendingKind.CREATE, fingerprint, {})[0]
        is ConfirmationOutcome.APPROVED
    )
    # Same "yes", asked again: must fall back to proposing, never approve twice.
    outcome, _ = session.resolve_confirmation(PendingKind.CREATE, fingerprint, {})
    assert outcome is ConfirmationOutcome.PROPOSED


def test_utterance_before_the_readback_never_approves(session: SessionState) -> None:
    session.register_user_utterance("yes")  # said before anything was read back
    outcome, _ = session.resolve_confirmation(PendingKind.CREATE, ("create", "a"), {})
    assert outcome is ConfirmationOutcome.PROPOSED
    outcome, _ = session.resolve_confirmation(PendingKind.CREATE, ("create", "a"), {})
    assert outcome is ConfirmationOutcome.PROPOSED


def test_generation_bump_invalidates_a_proposed_confirmation(session: SessionState) -> None:
    fingerprint = ("create", "a")
    session.resolve_confirmation(PendingKind.CREATE, fingerprint, {})
    session.draft.update(name="Jordan", party_size=2)

    session.record_barge_in(reason="barge_in")

    assert session.pending is None
    assert session.confirmation_status is ConfirmationStatus.NONE
    # Collected data survives the interruption (T3).
    assert session.draft.name == "Jordan"
    assert session.draft.party_size == 2

    session.register_user_utterance("yes")
    outcome, _ = session.resolve_confirmation(PendingKind.CREATE, fingerprint, {})
    assert outcome is ConfirmationOutcome.PROPOSED  # a fresh cycle, not an approval


def test_interruption_after_the_utterance_makes_it_stale(session: SessionState) -> None:
    fingerprint = ("create", "a")
    session.resolve_confirmation(PendingKind.CREATE, fingerprint, {})
    session.register_user_utterance("yes")
    session.generation += 1  # barge-in that bypasses the pending-clearing hook

    outcome, _ = session.resolve_confirmation(PendingKind.CREATE, fingerprint, {})
    assert outcome is ConfirmationOutcome.PROPOSED


def test_field_change_invalidates_a_proposed_confirmation(session: SessionState) -> None:
    session.resolve_confirmation(PendingKind.CREATE, ("create", "party2"), {})
    changed = session.draft.update(party_size=4)
    session.note_field_change(changed)
    assert changed == ("party_size",)
    assert session.pending is None


def test_different_fingerprint_reproposes_rather_than_approving(session: SessionState) -> None:
    session.resolve_confirmation(PendingKind.CREATE, ("create", "party2"), {})
    session.register_user_utterance("yes")
    outcome, pending = session.resolve_confirmation(PendingKind.CREATE, ("create", "party4"), {})
    assert outcome is ConfirmationOutcome.PROPOSED
    assert pending.fingerprint == ("create", "party4")


def test_rejection_and_correction_clear_the_pending_operation(session: SessionState) -> None:
    for utterance, expected in (
        ("no", ConfirmationOutcome.REJECTED),
        ("actually make it 4", ConfirmationOutcome.CORRECTION),
    ):
        fresh = new_session()
        fresh.resolve_confirmation(PendingKind.CREATE, ("create", "a"), {})
        fresh.register_user_utterance(utterance)
        outcome, _ = fresh.resolve_confirmation(PendingKind.CREATE, ("create", "a"), {})
        assert outcome is expected
        assert fresh.pending is None


def test_selecting_a_different_reservation_invalidates_confirmation(
    session: SessionState,
) -> None:
    session.select_reservation(_reservation())
    session.resolve_confirmation(PendingKind.CANCEL, ("cancel", "res_existing_4821"), {})
    session.select_reservation(_reservation(reservation_id="res_other", confirmation_code="LUMA-9"))
    assert session.pending is None


# --- execution slot / duplicate prevention -----------------------------------


def test_admit_execution_classifies_the_slot(session: SessionState) -> None:
    assert session.admit_execution(("create", "a")) is ExecutionAdmission.PROCEED
    session.begin_execution(("create", "a"))
    assert session.admit_execution(("create", "a")) is ExecutionAdmission.DUPLICATE_IN_FLIGHT
    assert session.admit_execution(("cancel", "res_1")) is ExecutionAdmission.BUSY
    session.finish_execution(("create", "a"), PendingKind.CREATE, _reservation())
    assert session.admit_execution(("cancel", "res_1")) is ExecutionAdmission.PROCEED


def test_cancelling_clears_the_cached_create_so_a_rebooking_is_possible(
    session: SessionState,
) -> None:
    booking = _reservation(reservation_id="res_1", confirmation_code="LUMA-0001")
    session.begin_execution(("create", "same-details"))
    session.finish_execution(("create", "same-details"), PendingKind.CREATE, booking)
    assert session.cached_result(("create", "same-details")) is not None

    session.begin_execution(("cancel", "res_1"))
    session.finish_execution(
        ("cancel", "res_1"),
        PendingKind.CANCEL,
        _reservation(reservation_id="res_1", status="cancelled"),
    )

    assert session.cached_result(("create", "same-details")) is None
    assert session.cached_result(("cancel", "res_1")) is not None


def test_only_the_latest_operation_per_reservation_stays_cached(session: SessionState) -> None:
    """Modify A->B then B->C must retire the A->B entry.

    Otherwise a later request for C->B replays the stale A->B result and reports
    ``already_done`` for a change that never reached the API.
    """
    to_b = ("modify", "res_1", "2026-08-14", "19:30", "2", "")
    to_c = ("modify", "res_1", "2026-08-14", "20:00", "2", "")

    session.begin_execution(to_b)
    session.finish_execution(to_b, PendingKind.MODIFY, _reservation(reservation_id="res_1"))
    session.begin_execution(to_c)
    session.finish_execution(to_c, PendingKind.MODIFY, _reservation(reservation_id="res_1"))

    assert session.cached_result(to_b) is None, "the superseded modify must not be replayable"
    assert session.cached_result(to_c) is not None

    # A different reservation's cache entry is untouched by all of that.
    other = ("cancel", "res_2")
    session.begin_execution(other)
    session.finish_execution(other, PendingKind.CANCEL, _reservation(reservation_id="res_2"))
    session.begin_execution(to_b)
    session.finish_execution(to_b, PendingKind.MODIFY, _reservation(reservation_id="res_1"))
    assert session.cached_result(other) is not None


def test_finish_execution_ignores_a_fingerprint_that_does_not_own_the_slot(
    session: SessionState,
) -> None:
    session.begin_execution(("create", "a"))
    assert session.finish_execution(("create", "b"), PendingKind.CREATE, _reservation()) is False
    assert session.inflight_fingerprint == ("create", "a")
    assert session.cached_result(("create", "b")) is None
    assert session.finish_execution(("create", "a"), PendingKind.CREATE, None) is True
    # Idempotent for the owner: a second release (e.g. from a finally block) is a no-op.
    assert session.finish_execution(("create", "a"), PendingKind.CREATE, None) is False


async def test_finish_execution_after_aclose_is_refused(session: SessionState) -> None:
    session.begin_execution(("create", "a"))
    await session.aclose()
    assert session.closed is True
    assert session.finish_execution(("create", "a"), PendingKind.CREATE, _reservation()) is False
    assert session.cached_result(("create", "a")) is None
    assert session.confirmed_reservations == []


def test_failed_execution_caches_nothing(session: SessionState) -> None:
    session.begin_execution(("create", "a"))
    session.finish_execution(("create", "a"), PendingKind.CREATE, None)
    assert session.cached_result(("create", "a")) is None
    assert session.inflight_fingerprint is None


async def test_repeated_identical_create_returns_already_done(session: SessionState) -> None:
    client = CountingClient(delay=0)
    args = _create_args()

    first = await handle_create_reservation(session, _as_client(client), args)
    assert first.status is ToolStatus.NEEDS_CONFIRMATION
    assert client.create_calls == 0  # nothing executed on the proposal

    session.register_user_utterance("yes, that's right")
    second = await handle_create_reservation(session, _as_client(client), args)
    assert second.status is ToolStatus.OK
    assert client.create_calls == 1

    third = await handle_create_reservation(session, _as_client(client), args)
    assert third.status is ToolStatus.ALREADY_DONE
    assert third.payload["already_done"] is True
    assert client.create_calls == 1, "the executed-operation cache must absorb the duplicate"


async def test_concurrent_duplicate_creates_execute_exactly_once(
    session: SessionState,
) -> None:
    client = CountingClient(delay=0.05)
    args = _create_args()

    await handle_create_reservation(session, _as_client(client), args)
    session.register_user_utterance("yes")

    results = await asyncio.gather(
        handle_create_reservation(session, _as_client(client), args),
        handle_create_reservation(session, _as_client(client), args),
    )

    assert client.create_calls == 1, "a duplicate tool call must never reach the API twice"
    assert {result.status for result in results} == {ToolStatus.OK, ToolStatus.ALREADY_DONE}
    assert len(set(client.seen_keys)) == 1


async def test_a_different_mutation_while_one_is_in_flight_is_refused(
    session: SessionState,
) -> None:
    client = CountingClient(delay=0.05)
    approved = _create_args()

    await handle_create_reservation(session, _as_client(client), approved)
    session.register_user_utterance("yes")

    other = _create_args(time="20:00")
    first, second = await asyncio.gather(
        handle_create_reservation(session, _as_client(client), approved),
        handle_create_reservation(session, _as_client(client), other),
    )

    assert first.status is ToolStatus.OK
    assert second.status is ToolStatus.BUSY  # refused, not queued: cannot deadlock
    assert client.create_calls == 1


async def test_concurrent_duplicate_modifies_execute_exactly_once(session: SessionState) -> None:
    client = CountingClient(delay=0.05)
    session.select_reservation(_reservation())
    changes = {"time": "19:30"}

    await handle_modify_reservation(session, _as_client(client), changes)
    session.register_user_utterance("yes")
    results = await asyncio.gather(
        handle_modify_reservation(session, _as_client(client), changes),
        handle_modify_reservation(session, _as_client(client), changes),
    )

    assert client.update_calls == 1
    assert {result.status for result in results} == {ToolStatus.OK, ToolStatus.ALREADY_DONE}


async def test_concurrent_duplicate_cancels_execute_exactly_once(session: SessionState) -> None:
    client = CountingClient(delay=0.05)
    session.select_reservation(_reservation())

    await handle_cancel_reservation(session, _as_client(client), {})
    session.register_user_utterance("yes")
    results = await asyncio.gather(
        handle_cancel_reservation(session, _as_client(client), {}),
        handle_cancel_reservation(session, _as_client(client), {}),
    )

    assert client.cancel_calls == 1
    assert {result.status for result in results} == {ToolStatus.OK, ToolStatus.ALREADY_DONE}


async def test_a_failed_write_wakes_the_duplicate_with_nothing_changed(
    session: SessionState,
) -> None:
    """A duplicate waiting on a write that FAILED must never hear "already done"."""
    client = CountingClient(delay=0.05, fail_with=TemporaryAPIError(retry_after_ms=10))
    args = _create_args()

    await handle_create_reservation(session, _as_client(client), args)
    session.register_user_utterance("yes")
    first, second = await asyncio.gather(
        handle_create_reservation(session, _as_client(client), args),
        handle_create_reservation(session, _as_client(client), args),
    )

    assert first.status is ToolStatus.API_ERROR
    assert second.status is ToolStatus.BUSY
    assert second.payload["previous_attempt_failed"] is True
    assert session.inflight_fingerprint is None, "a failure must still release the slot"


async def test_cancelling_a_task_mid_write_releases_the_slot(session: SessionState) -> None:
    """The killer case: an ``asyncio.CancelledError`` inside the HTTP call.

    Nothing maps that exception, so before the slot guard it leaked — the
    session stayed BUSY for the rest of the call and any duplicate waiter hung
    on an event nobody would ever set.
    """
    hanging = HangingClient()
    args = _create_args()
    await handle_create_reservation(session, _as_client(hanging), args)
    session.register_user_utterance("yes")

    writing = asyncio.create_task(handle_create_reservation(session, _as_client(hanging), args))
    await hanging.started.wait()
    event = session.inflight_event
    assert event is not None and session.inflight_fingerprint is not None

    writing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await writing

    assert session.inflight_fingerprint is None, "the slot must not leak"
    assert event.is_set(), "a duplicate waiter must always be woken"

    # And the session is usable again: a fresh confirmation cycle still executes.
    healthy = CountingClient(delay=0)
    reproposed = await handle_create_reservation(session, _as_client(healthy), args)
    assert reproposed.status is ToolStatus.NEEDS_CONFIRMATION
    session.register_user_utterance("yes")
    booked = await handle_create_reservation(session, _as_client(healthy), args)
    assert booked.status is ToolStatus.OK
    assert healthy.create_calls == 1


async def test_aclose_during_a_write_closes_out_the_waiter_and_the_writer(
    session: SessionState,
) -> None:
    hanging = HangingClient()
    args = _create_args()
    await handle_create_reservation(session, _as_client(hanging), args)
    session.register_user_utterance("yes")

    writing = asyncio.create_task(handle_create_reservation(session, _as_client(hanging), args))
    await hanging.started.wait()
    waiting = asyncio.create_task(handle_create_reservation(session, _as_client(hanging), args))
    await asyncio.sleep(0.01)  # let the duplicate reach the in-flight event

    await session.aclose()

    waited = await waiting
    assert waited.status is ToolStatus.SESSION_CLOSED, (
        "a waiter woken by teardown must not be told 'nothing changed' — the write "
        "may still be in flight"
    )

    hanging.release.set()
    written = await writing
    assert written.status is ToolStatus.SESSION_CLOSED
    assert session.confirmed_reservations == [], "a late finish must not repopulate the session"
    assert session.inflight_fingerprint is None
    assert session.pending is None


async def test_a_closed_session_refuses_new_mutations(session: SessionState) -> None:
    client = CountingClient(delay=0)
    await session.aclose()

    result = await handle_create_reservation(session, _as_client(client), _create_args())

    assert result.status is ToolStatus.SESSION_CLOSED
    assert client.create_calls == 0


# --- draft ---------------------------------------------------------------------


def test_draft_reports_missing_fields_and_tracks_changes() -> None:
    session = new_session()
    assert set(session.draft.missing_fields()) == {"name", "phone", "date", "time", "party_size"}
    assert session.draft.update(name="Jordan", party_size=2) == ("name", "party_size")
    assert session.draft.update(name="Jordan") == ()  # no-op change
    assert set(session.draft.missing_fields()) == {"phone", "date", "time"}


# --- time normalization ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("19:30", "19:30"),
        ("7:30 pm", "19:30"),
        ("7pm", "19:00"),
        ("7 p.m.", "19:00"),
        ("12am", "00:00"),
        ("12pm", "12:00"),
        ("9:05", "09:05"),
    ],
)
def test_normalize_time(raw: str, expected: str) -> None:
    assert normalize_time(raw) == expected


@pytest.mark.parametrize("raw", ["half seven", "25:00", "19:75", "", "evening"])
def test_normalize_time_rejects_nonsense(raw: str) -> None:
    with pytest.raises(TimeFormatError):
        normalize_time(raw)


# --- handoff summary builder ------------------------------------------------------


def test_handoff_summary_masks_the_phone_but_the_payload_keeps_it() -> None:
    session = new_session()
    session.draft.update(name="Jordan Lee", phone="+13105550123", date="2026-08-14", party_size=12)
    session.set_intent("book a large party")
    session.record_operation("create", "handoff_suggested", "party of 12")
    session.record_api_error("availability lookup failed for 2026-08-14 19:00")

    request = build_handoff_request(session, "party of 12 exceeds the standard maximum")

    assert request.customer_phone == "+13105550123"
    assert "+13105550123" not in request.conversation_summary
    assert "+1********23" in request.conversation_summary
    assert "Jordan Lee" in request.conversation_summary
    assert "party of 12" in request.conversation_summary
    assert "Next:" in request.conversation_summary
    assert len(request.conversation_summary) <= HANDOFF_SUMMARY_MAX_CHARS


def test_handoff_summary_is_bounded_even_with_a_long_history() -> None:
    session = new_session()
    session.draft.update(name="A" * 90, phone="+13105550123", notes="B" * 200)
    for index in range(30):
        session.record_operation("create", "temporary_failure", f"attempt {index}")
        session.record_api_error(f"error {index}")
    summary = build_summary(session, "repeated booking system failures")
    assert len(summary) <= HANDOFF_SUMMARY_MAX_CHARS
    assert "…" in summary, "the middle is what gets clipped"
    assert summary.endswith("confirm it."), "the next action survives truncation"


def test_handoff_summary_keeps_the_action_lines_when_it_overflows() -> None:
    """Truncation must never eat "UNRESOLVED WRITE" or "Next:".

    Both are appended last but are the only two lines the receiving human acts
    on — clipping the tail dropped exactly the warning that a booking may exist
    that nobody has accounted for.
    """
    session = new_session()
    session.draft.update(name="A" * 90, phone="+13105550123", notes="B" * 200)
    for index in range(40):
        session.record_operation("create", "temporary_failure", f"attempt {index}")
        session.record_api_error(f"error {index}")
        session.note_fact(f"fact {index}")
    session.retain_idempotency_key(("create", "x"), "key-123")

    summary = build_summary(session, "booking system did not respond")

    assert len(summary) <= HANDOFF_SUMMARY_MAX_CHARS
    assert "UNRESOLVED WRITE" in summary
    assert "Next:" in summary
    assert "key-123" not in summary


def test_handoff_summary_flags_an_unresolved_write() -> None:
    session = new_session()
    session.retain_idempotency_key(("create", "x"), "key-123")
    summary = build_summary(session, "booking system did not respond")
    assert "UNRESOLVED WRITE" in summary
    assert "key-123" not in summary


def test_handoff_log_fields_never_carry_a_raw_phone() -> None:
    session = new_session()
    session.draft.update(phone="+13105550123")
    fields = handoff_log_fields(session, "system errors")
    assert fields["masked_phone"] == "+1********23"
    assert "+13105550123" not in str(fields)


async def test_aclose_clears_state_without_touching_the_client() -> None:
    session = new_session()
    session.begin_execution(("create", "a"))
    session.set_candidates([_reservation()])
    event = session.inflight_event
    await session.aclose()
    assert session.candidates == []
    assert session.inflight_fingerprint is None
    assert session.pending is None
    assert session.closed is True
    assert event is not None and event.is_set(), "teardown wakes anyone waiting on the write"
    await session.aclose()  # idempotent
