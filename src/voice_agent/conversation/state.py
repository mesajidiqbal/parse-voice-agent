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
* **Interruptions invalidate what the caller has not heard.**
  ``record_barge_in()`` (the barge-in hook) clears a pending confirmation whose
  readback never reached the caller, and keeps every collected field, so a
  correction updates one value and retains the rest. Once the readback's own
  details have been played out (``mark_readback_delivered()``, which checks the
  operation's id *and* the words that were actually spoken), the overlap is the
  caller answering early rather than the caller cutting in blind, so the
  confirmation survives the interruption and their words are judged normally —
  a correction or a rejection in them still invalidates. See ADR §6 and
  ``pipeline/session_wiring.py`` for why "delivered" is a fact about playout and
  not about whether audio happened to still be running.
* **A closed session accepts nothing.** ``aclose()`` sets ``closed`` under the
  lock; every later state transition is refused, so a handler still inside an
  HTTP call when the caller hangs up cannot repopulate a dead session.

Wiring contract for CP4 (getting this wrong disarms the safety core): call
:meth:`SessionState.register_user_utterance` once per final user transcript,
:meth:`SessionState.record_barge_in` **only** on an actual barge-in, and
:meth:`SessionState.mark_readback_delivered` for played-out speech together with
the readback id it was *authored* under. Calling the first two on every turn
would invalidate every confirmation before it could ever be approved; passing
the third an id read off current session state rather than off authorship would
let a "yes" approve details that were never read to the caller.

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
from voice_agent.conversation.readback import (
    delivery_requirement,
    evidenced_fields,
    readback_reached_caller,
)
from voice_agent.core.logging_setup import bind_session
from voice_agent.reservations.schemas import Reservation
from voice_agent.restaurant import mask_confirmation_code, mask_phone

logger = structlog.get_logger(__name__)

DRAFT_FIELDS: tuple[str, ...] = ("name", "phone", "date", "time", "party_size", "notes")
#: Fields that must be present before a create can even be proposed.
REQUIRED_DRAFT_FIELDS: tuple[str, ...] = ("name", "phone", "date", "time", "party_size")

#: How many times the same unexecuted operation may be *re-proposed* as a full
#: readback before the anti-livelock valve opens. Beyond this the tool result
#: tells the LLM to ask one short closed question instead of reading the whole
#: thing again — see :attr:`SessionState.readback_repeats`. Two is the point at
#: which a caller has demonstrably heard the details and repeating them is no
#: longer informative; the live 2026-08-02 call repeated them forever.
#:
#: This bounds the *proposal* path only. An UNCLEAR verdict — the caller answered
#: and it was not a yes — goes to the closed question immediately, without
#: waiting for the valve: re-reading a paragraph the caller has just responded to
#: is what made the same call feel like it asked twice.
MAX_FULL_READBACKS = 2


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
        #: Anti-livelock counter: how many times running the *same* fingerprint
        #: has been handed back to the LLM to read out without executing. Reset
        #: when the fingerprint changes (a correction) and when the operation
        #: finally runs, so it only ever counts a genuine repeat.
        self._readback_fingerprint: OperationFingerprint | None = None
        self._readback_repeats = 0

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
        """Barge-in / interruption hook: bump the turn generation, invalidate if unheard.

        Collected data always survives. The pending confirmation dies only when
        its readback has **not** been delivered — the caller cut in before the
        details reached them, so there is nothing they could be approving.

        When the readback *has* been delivered the confirmation stands and the
        overlapping utterance is treated as a normal answering turn. That is not
        a hole in "collected is not confirmed": the utterance still has to reach
        :meth:`resolve_confirmation` on a later generation than the proposal, be
        unspent, and be read as ``APPROVED`` by
        :func:`~voice_agent.conversation.confirmation.evaluate_confirmation` —
        anything carrying a correction or a rejection invalidates on the normal
        path. Without this, natural overlapping speech ("yes" over the tail of
        the sentence the caller has already heard) livelocked the whole
        confirmation protocol; see ADR §6.

        Called by the CP4 pipeline on user barge-in **only** — the name says so
        on purpose, because calling this on every turn would kill every
        confirmation before it could be approved.
        """
        self.generation += 1
        pending = self.pending
        if pending is not None and pending.readback_delivered:
            logger.info(
                "BARGE_IN_OVER_DELIVERED_READBACK",
                session_id=self.session_id,
                kind=pending.kind.value,
                generation=self.generation,
            )
        else:
            self.invalidate_pending(reason)
        logger.info(
            "TURN_GENERATION_BUMPED",
            session_id=self.session_id,
            generation=self.generation,
            reason=reason,
        )
        return self.generation

    # --- confirmation machine ---------------------------------------------

    @property
    def readback_repeats(self) -> int:
        """How many times the standing operation's readback has been issued unexecuted.

        1 on the first proposal. Above :data:`MAX_FULL_READBACKS` the tool layer
        stops asking the LLM to re-read the details and asks for one short
        closed question instead.
        """
        return self._readback_repeats

    def note_readback_issued(self, fingerprint: OperationFingerprint) -> int:
        """Count one hand-back of ``fingerprint``'s readback to the LLM. Lock held."""
        if fingerprint != self._readback_fingerprint:
            self._readback_fingerprint = fingerprint
            self._readback_repeats = 0
        self._readback_repeats += 1
        return self._readback_repeats

    def mark_readback_delivered(self, readback_id: str, spoken: str) -> bool:
        """Record played-out speech against this readback; report whether it completes it.

        Called by the CP4 pipeline's
        :class:`~voice_agent.pipeline.session_wiring.BotSpeechGate` for each
        spoken segment that has been played out by the output transport, tagged
        with the ``readback_id`` it was *authored* under. Two things have to be
        true and neither of them is "the bot said something":

        * ``readback_id`` must be this proposal's own. Speech written before this
          operation was proposed carries another id (or none), so it delivers
          nothing however late its audio drains — the hole a filler still playing
          when the tool proposed used to open.
        * the accumulated text must actually carry **every decision-critical
          field of this operation**, judged against this readback's own values by
          :func:`~voice_agent.conversation.readback.readback_reached_caller`. A
          turn that opens "Great." has delivered nothing yet; a create is
          delivered once the date, the time *and* the party size have played, and
          not one field earlier — the field the caller has not heard is exactly
          the one they might have rejected (2026-08-02).

        Returns whether *this* call was the one that completed the readback, so
        the caller can log the transition exactly once.
        """
        pending = self.pending
        if (
            pending is None
            or pending.status is not ConfirmationStatus.PROPOSED
            or pending.readback_delivered
            or pending.readback_id != readback_id
        ):
            return False
        segment = spoken.strip()
        if segment:
            pending.spoken_readback = f"{pending.spoken_readback} {segment}".strip()
        if not readback_reached_caller(pending.readback, pending.spoken_readback, pending.kind):
            logger.debug(
                "READBACK_PARTIALLY_SPOKEN",
                session_id=self.session_id,
                kind=pending.kind.value,
                fields=sorted(evidenced_fields(pending.readback, pending.spoken_readback)),
                critical=[
                    sorted(option)
                    for option in delivery_requirement(pending.readback, pending.kind)
                ],
            )
            return False
        pending.readback_delivered = True
        logger.info(
            "READBACK_DELIVERED",
            session_id=self.session_id,
            kind=pending.kind.value,
            generation=self.generation,
        )
        return True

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

        # The pending kind is part of the judgement, not context for it: during a
        # cancel the caller approves with the same verb they would refuse with.
        verdict = evaluate_confirmation(utterance, pending.kind)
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
        # The caller answered and it was not a yes. The tool layer answers an
        # UNCLEAR with one short closed question rather than the whole readback,
        # but this operation has still gone another round without executing, so
        # it counts: a later *re-proposal* of the same fingerprint must not
        # restart the caller at a full readback they have already sat through.
        self.note_readback_issued(fingerprint)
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
        # Only a real (re-)proposal counts: the "nothing said yet" and "already
        # spent" branches above return the standing pending without issuing a
        # new readback, and a duplicate tool call inside one turn must not push
        # the valve open.
        repeats = self.note_readback_issued(fingerprint)
        logger.info(
            "CONFIRMATION_PROPOSED",
            session_id=self.session_id,
            kind=kind.value,
            generation=self.generation,
            readback_repeats=repeats,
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
        # The operation ran (or definitively failed): the next readback for this
        # fingerprint starts a fresh count.
        self._readback_fingerprint = None
        self._readback_repeats = 0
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
    "MAX_FULL_READBACKS",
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
