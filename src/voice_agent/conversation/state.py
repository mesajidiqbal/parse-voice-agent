"""Per-session conversation state: draft, confirmation machine, duplicate guards.

This is the safety core. Everything the agent is allowed to *do* to a caller's
reservation passes through the invariants enforced here:

* **Collected is not confirmed.** A mutation is executable only when a
  :class:`~voice_agent.conversation.confirmation.PendingOperation` with the exact
  fingerprint is ``PROPOSED``, a user utterance was registered *after* that
  proposal, no interruption has happened since, that utterance has not already
  been spent on another approval, and
  :func:`~voice_agent.conversation.confirmation.evaluate_confirmation` reads it
  as ``APPROVED``. The LLM has no way to assert any of that.
* **At most one execution per confirmed instance.** ``resolve_confirmation``,
  ``begin_execution`` and ``finish_execution`` all run under the session lock.
  A fingerprint that is executing is in the in-flight registry; a fingerprint
  that finished successfully is in the executed cache. Duplicate tool calls hit
  one or the other and never reach the API twice.
* **Interruptions invalidate, they do not erase.** ``record_barge_in()`` (the
  barge-in hook) clears a pending confirmation but keeps every collected field,
  so a correction updates one value and retains the rest.
* **A closed session accepts nothing.** ``aclose()`` sets ``closed`` under the
  lock; every later state transition is refused, so a handler still inside an
  HTTP call when the caller hangs up cannot repopulate a dead session.

Wiring contract for CP4 (getting this wrong disarms the safety core): call
:meth:`SessionState.register_user_utterance` once per final user transcript, and
:meth:`SessionState.record_barge_in` **only** on an actual barge-in. Calling
both on every turn would invalidate every confirmation before it could ever be
approved.

Locking discipline: the lock guards *state transitions*, which are all short and
synchronous. Handlers deliberately release it across network I/O — holding a
lock over an HTTP round trip would serialize the whole session behind a slow API
and is not what makes the duplicate guarantee work; the in-flight registry and
the executed cache do, and both are only ever mutated under the lock.

No Pipecat imports live here or anywhere else in ``conversation/`` — CP4 wires
these plain async structures into the pipeline.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import structlog

from voice_agent.conversation.confirmation import (
    ConfirmationOutcome,
    ConfirmationStatus,
    ConfirmationVerdict,
    OperationFingerprint,
    PendingKind,
    PendingOperation,
    evaluate_confirmation,
    has_correction_signal,
)
from voice_agent.core.logging_setup import bind_session
from voice_agent.reservations.schemas import Reservation
from voice_agent.restaurant import mask_confirmation_code, mask_phone

logger = structlog.get_logger(__name__)

DRAFT_FIELDS: tuple[str, ...] = ("name", "phone", "date", "time", "party_size", "notes")
#: Fields that must be present before a create can even be proposed.
REQUIRED_DRAFT_FIELDS: tuple[str, ...] = ("name", "phone", "date", "time", "party_size")


@dataclass(slots=True)
class DraftReservation:
    """Fields collected so far. Mutable, updated one field at a time.

    ``phone`` is always stored normalized (``+<digits>``); the tool layer
    normalizes before assigning and reprompts on
    :class:`~voice_agent.restaurant.PhoneValidationError`.
    """

    name: str | None = None
    phone: str | None = None
    date: str | None = None
    time: str | None = None
    party_size: int | None = None
    notes: str | None = None

    def update(
        self,
        *,
        name: str | None = None,
        phone: str | None = None,
        date: str | None = None,
        time: str | None = None,
        party_size: int | None = None,
        notes: str | None = None,
    ) -> tuple[str, ...]:
        """Apply the non-``None`` arguments; return the names of fields that changed."""
        incoming: dict[str, Any] = {
            "name": name,
            "phone": phone,
            "date": date,
            "time": time,
            "party_size": party_size,
            "notes": notes,
        }
        changed: list[str] = []
        for key, value in incoming.items():
            if value is None or getattr(self, key) == value:
                continue
            setattr(self, key, value)
            changed.append(key)
        return tuple(changed)

    def missing_fields(self) -> tuple[str, ...]:
        return tuple(name for name in REQUIRED_DRAFT_FIELDS if getattr(self, name) is None)

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in DRAFT_FIELDS}


@dataclass(frozen=True, slots=True)
class ExecutedOperation:
    """A mutation that definitely happened, keyed by fingerprint in the session cache."""

    kind: PendingKind
    fingerprint: OperationFingerprint
    reservation: Reservation


@dataclass(frozen=True, slots=True)
class AttemptedOperation:
    """One entry in the handoff context's "what we tried" trail."""

    kind: str
    outcome: str
    detail: str


class ExecutionAdmission(StrEnum):
    """What a mutation handler is allowed to do with the execution slot.

    ``PROCEED`` means the caller now owns the slot and must call
    :meth:`SessionState.finish_execution`. ``DUPLICATE_IN_FLIGHT`` means an
    identical mutation is already running: wait on
    :attr:`SessionState.inflight_event` (outside the lock) and then re-read the
    cache. ``BUSY`` means a *different* mutation is running and this one must be
    refused rather than queued — refusing cannot deadlock, queueing behind an
    unrelated write could.
    """

    PROCEED = "proceed"
    DUPLICATE_IN_FLIGHT = "duplicate_in_flight"
    BUSY = "busy"


class SessionState:
    """All mutable state for one caller session. Not shared between sessions."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.lock = asyncio.Lock()
        #: Set by :meth:`aclose` under the lock. Once true, no mutation may be
        #: proposed or executed and every late :meth:`finish_execution` is a
        #: no-op, so a handler that was mid-HTTP when the call dropped cannot
        #: resurrect the session.
        self.closed = False

        # --- collected data ------------------------------------------------
        self.draft = DraftReservation()
        self.last_checked_slot: tuple[str, str, int] | None = None

        # --- found-reservation context (modify / cancel) --------------------
        self.candidates: list[Reservation] = []
        self.selected_reservation_id: str | None = None
        self.selected_snapshot: Reservation | None = None

        # --- confirmation machine ------------------------------------------
        self.pending: PendingOperation | None = None
        self.confirmation_status = ConfirmationStatus.NONE
        self.generation = 0
        self.last_utterance: str | None = None
        self.last_utterance_generation = -1
        self._spent_utterance_generations: set[int] = set()

        # --- duplicate prevention -------------------------------------------
        self._executed: dict[OperationFingerprint, ExecutedOperation] = {}
        self._inflight: OperationFingerprint | None = None
        self._inflight_event: asyncio.Event | None = None
        #: Idempotency keys whose outcome is still unknown (double-uncertain
        #: create). Kept for human reconciliation and surfaced in the handoff.
        self.unreconciled_keys: list[tuple[OperationFingerprint, str]] = []

        # --- handoff context -------------------------------------------------
        self.intent: str | None = None
        self.facts: list[str] = []
        self.operations: list[AttemptedOperation] = []
        self.api_errors: list[str] = []
        self.confirmed_reservations: list[Reservation] = []

    # --- turn / utterance bookkeeping ------------------------------------

    def register_user_utterance(self, text: str) -> int:
        """Record a new user turn: bumps the generation and stores the utterance.

        This *is* the new-user-turn hook (it bumps internally), and it does not
        invalidate a pending confirmation — the post-readback "yes" arrives on a
        new turn by definition. Use :meth:`record_barge_in` for barge-in, and
        only for barge-in.
        """
        self.generation += 1
        self.last_utterance = text
        self.last_utterance_generation = self.generation
        logger.debug(
            "USER_UTTERANCE_REGISTERED",
            session_id=self.session_id,
            generation=self.generation,
            chars=len(text),
        )
        return self.generation

    def record_barge_in(self, *, reason: str = "interruption") -> int:
        """Barge-in / interruption hook: bump the turn generation and invalidate.

        Collected data survives; only the pending confirmation dies. Called by
        the CP4 pipeline on user barge-in **only** — the name says so on purpose,
        because calling this on every turn would kill every confirmation before
        it could be approved.
        """
        self.generation += 1
        self.invalidate_pending(reason)
        logger.info(
            "TURN_GENERATION_BUMPED",
            session_id=self.session_id,
            generation=self.generation,
            reason=reason,
        )
        return self.generation

    # --- confirmation machine ---------------------------------------------

    def invalidate_pending(self, reason: str) -> bool:
        """Drop a PROPOSED confirmation. Returns True when something was dropped.

        Never touches an operation that is already executing: the in-flight
        registry owns that fingerprint until :meth:`finish_execution`.
        """
        pending = self.pending
        if pending is None:
            return False
        if self._inflight is not None and self._inflight == pending.fingerprint:
            return False
        self.pending = None
        self.confirmation_status = ConfirmationStatus.NONE
        logger.info(
            "CONFIRMATION_INVALIDATED",
            session_id=self.session_id,
            kind=pending.kind.value,
            reason=reason,
        )
        return True

    def note_field_change(self, changed_fields: tuple[str, ...]) -> None:
        """Invalidate any pending confirmation when a relevant field moves."""
        if changed_fields:
            self.invalidate_pending(f"fields_changed:{','.join(changed_fields)}")

    def resolve_confirmation(
        self,
        kind: PendingKind,
        fingerprint: OperationFingerprint,
        readback: dict[str, Any],
    ) -> tuple[ConfirmationOutcome, PendingOperation]:
        """Decide whether ``fingerprint`` may execute. Call with the lock held.

        Proposes (or re-proposes) when there is nothing to approve; consumes the
        pending operation exactly once when the caller's own words approve it.
        """
        pending = self.pending
        if (
            pending is None
            or pending.status is not ConfirmationStatus.PROPOSED
            or pending.fingerprint != fingerprint
        ):
            return ConfirmationOutcome.PROPOSED, self._propose(kind, fingerprint, readback)

        utterance = self.last_utterance
        if utterance is None or self.last_utterance_generation <= pending.generation:
            # Nothing said since the readback was handed to the LLM.
            return ConfirmationOutcome.PROPOSED, pending
        if self.generation != self.last_utterance_generation:
            # An interruption landed after that utterance: it is stale.
            logger.info(
                "CONFIRMATION_UTTERANCE_STALE",
                session_id=self.session_id,
                utterance_generation=self.last_utterance_generation,
                generation=self.generation,
            )
            return ConfirmationOutcome.PROPOSED, pending
        if self.last_utterance_generation in self._spent_utterance_generations:
            # Approval is single-shot: one "yes" approves one operation.
            return ConfirmationOutcome.PROPOSED, pending

        verdict = evaluate_confirmation(utterance)
        logger.info(
            "CONFIRMATION_EVALUATED",
            session_id=self.session_id,
            kind=pending.kind.value,
            verdict=verdict.value,
            correction_signal=has_correction_signal(utterance.casefold()),
        )
        if verdict is ConfirmationVerdict.APPROVED:
            pending.status = ConfirmationStatus.CONFIRMED
            self.confirmation_status = ConfirmationStatus.CONFIRMED
            self._spent_utterance_generations.add(self.last_utterance_generation)
            return ConfirmationOutcome.APPROVED, pending
        if verdict is ConfirmationVerdict.REJECTION:
            self.invalidate_pending("rejected_by_caller")
            return ConfirmationOutcome.REJECTED, pending
        if verdict is ConfirmationVerdict.CORRECTION:
            self.invalidate_pending("correction_in_utterance")
            return ConfirmationOutcome.CORRECTION, pending
        return ConfirmationOutcome.UNCLEAR, pending

    def _propose(
        self,
        kind: PendingKind,
        fingerprint: OperationFingerprint,
        readback: dict[str, Any],
    ) -> PendingOperation:
        pending = PendingOperation(
            kind=kind,
            fingerprint=fingerprint,
            readback=dict(readback),
            generation=self.generation,
            # Random UUID per confirmed instance (never fingerprint-derived, so
            # an intentional identical re-booking is not swallowed as a replay).
            idempotency_key=uuid.uuid4().hex if kind is PendingKind.CREATE else None,
        )
        self.pending = pending
        self.confirmation_status = ConfirmationStatus.PROPOSED
        logger.info(
            "CONFIRMATION_PROPOSED",
            session_id=self.session_id,
            kind=kind.value,
            generation=self.generation,
        )
        return pending

    # --- duplicate prevention ---------------------------------------------

    def cached_result(self, fingerprint: OperationFingerprint) -> ExecutedOperation | None:
        """The completed mutation for ``fingerprint``, if it already ran."""
        return self._executed.get(fingerprint)

    @property
    def inflight_fingerprint(self) -> OperationFingerprint | None:
        return self._inflight

    @property
    def inflight_event(self) -> asyncio.Event | None:
        """Await this **without** the session lock to wait out an in-flight mutation."""
        return self._inflight_event

    def admit_execution(self, fingerprint: OperationFingerprint) -> ExecutionAdmission:
        """Classify ``fingerprint`` against the in-flight slot. Call with the lock held.

        Read-only: it does not claim the slot (a create still has to pass the
        confirmation machine first). :meth:`begin_execution` claims it.
        """
        if self._inflight is None:
            return ExecutionAdmission.PROCEED
        if self._inflight == fingerprint:
            return ExecutionAdmission.DUPLICATE_IN_FLIGHT
        return ExecutionAdmission.BUSY

    def begin_execution(self, fingerprint: OperationFingerprint) -> None:
        """Claim the execution slot for ``fingerprint``. Call with the lock held."""
        if self._inflight is not None:
            raise RuntimeError(f"execution slot already held by {self._inflight!r}")
        self._inflight = fingerprint
        self._inflight_event = asyncio.Event()
        logger.debug("EXECUTION_STARTED", session_id=self.session_id, kind=fingerprint[0])

    def finish_execution(
        self,
        fingerprint: OperationFingerprint,
        kind: PendingKind,
        reservation: Reservation | None,
    ) -> bool:
        """Release the execution slot. Call with the lock held. Returns whether it did.

        A non-``None`` ``reservation`` caches the outcome so a duplicate tool
        call replays it as ``already_done``. Failures cache nothing: the
        operation did not happen (or its outcome is unknown), and a later
        attempt must be free to try again after the caller re-confirms.

        Refused (logged, otherwise a no-op) when the session is closed or when
        ``fingerprint`` does not own the slot. That makes the call idempotent
        for the owner — a ``finally``-block release after a success is free —
        and stops a handler that was still mid-HTTP when the caller hung up from
        repopulating a dead session or clearing someone else's slot.
        """
        if self.closed or self._inflight != fingerprint:
            logger.info(
                "EXECUTION_FINISH_IGNORED",
                session_id=self.session_id,
                kind=kind.value,
                reason="session_closed" if self.closed else "not_slot_owner",
            )
            return False
        if reservation is not None:
            # Only the LATEST completed operation per reservation may be
            # replayed. A cancel frees the slot, so a rebooking of the same
            # details must not be swallowed as a duplicate; and a second modify
            # (A->B then B->C) must retire the A->B entry, or a later request
            # for C->B would replay that stale entry and never execute.
            self._executed = {
                cached_fingerprint: cached
                for cached_fingerprint, cached in self._executed.items()
                if cached.reservation.reservation_id != reservation.reservation_id
            }
            self._executed[fingerprint] = ExecutedOperation(kind, fingerprint, reservation)
            self.confirmed_reservations.append(reservation)
        self._inflight = None
        event, self._inflight_event = self._inflight_event, None
        if event is not None:
            event.set()
        self.pending = None
        self.confirmation_status = ConfirmationStatus.NONE
        logger.info(
            "EXECUTION_FINISHED",
            session_id=self.session_id,
            kind=kind.value,
            succeeded=reservation is not None,
            confirmation_code=(
                mask_confirmation_code(reservation.confirmation_code)
                if reservation is not None
                else None
            ),
        )
        return True

    def retain_idempotency_key(self, fingerprint: OperationFingerprint, key: str) -> None:
        """Keep a key whose write outcome is unknown, for human reconciliation."""
        self.unreconciled_keys.append((fingerprint, key))

    # --- found-reservation context ----------------------------------------

    def set_candidates(self, candidates: list[Reservation]) -> None:
        self.candidates = list(candidates)
        self.clear_selection("new_search")

    def select_reservation(self, reservation: Reservation) -> None:
        """Bind subsequent modify/cancel confirmations to this id + snapshot."""
        changed = self.selected_reservation_id != reservation.reservation_id
        self.selected_reservation_id = reservation.reservation_id
        self.selected_snapshot = reservation
        if changed:
            self.invalidate_pending("selection_changed")
        logger.info(
            "RESERVATION_SELECTED",
            session_id=self.session_id,
            confirmation_code=mask_confirmation_code(reservation.confirmation_code),
            status=reservation.status,
        )

    def clear_selection(self, reason: str) -> None:
        if self.selected_reservation_id is not None:
            self.invalidate_pending(f"selection_cleared:{reason}")
        self.selected_reservation_id = None
        self.selected_snapshot = None

    # --- handoff context accumulation -------------------------------------

    def set_intent(self, intent: str) -> None:
        self.intent = intent

    def note_fact(self, fact: str) -> None:
        if fact not in self.facts:
            self.facts.append(fact)

    def record_operation(self, kind: str, outcome: str, detail: str) -> None:
        self.operations.append(AttemptedOperation(kind=kind, outcome=outcome, detail=detail))

    def record_api_error(self, detail: str) -> None:
        self.api_errors.append(detail)

    def masked_phone(self) -> str | None:
        return mask_phone(self.draft.phone) if self.draft.phone else None

    # --- lifecycle ----------------------------------------------------------

    async def aclose(self) -> None:
        """Release per-session state on disconnect. Idempotent.

        Runs under the session lock and sets :attr:`closed` first, so a handler
        that is still inside an HTTP round trip cannot race the teardown: its
        later :meth:`finish_execution` is refused rather than repopulating a
        closed session, and any duplicate waiter it left behind is woken here
        and told the session ended instead of "nothing changed".

        Deliberately does **not** close the ``ReservationApiClient``: the CP4 app
        owns exactly one client for its whole lifespan and passes it into every
        handler (CP2 review item 7).
        """
        async with self.lock:
            if self.closed:
                return
            self.closed = True
            self.candidates.clear()
            self.pending = None
            self.confirmation_status = ConfirmationStatus.NONE
            self._executed.clear()
            self._inflight = None
            if self._inflight_event is not None:
                self._inflight_event.set()
                self._inflight_event = None
        logger.info("SESSION_CLOSED", session_id=self.session_id)


def new_session(session_id: str | None = None) -> SessionState:
    """Create a session with a server-generated id and bind it to the log context."""
    resolved = session_id or uuid.uuid4().hex
    bind_session(resolved)
    logger.info("SESSION_STARTED", session_id=resolved)
    return SessionState(resolved)


__all__ = [
    "DRAFT_FIELDS",
    "REQUIRED_DRAFT_FIELDS",
    "AttemptedOperation",
    "ConfirmationOutcome",
    "ConfirmationStatus",
    "ConfirmationVerdict",
    "DraftReservation",
    "ExecutedOperation",
    "ExecutionAdmission",
    "OperationFingerprint",
    "PendingKind",
    "PendingOperation",
    "SessionState",
    "evaluate_confirmation",
    "has_correction_signal",
    "new_session",
]
