"""The CP4 wiring contract, driven by real frames through a real pipeline.

``SessionState``'s docstring states it: ``register_user_utterance`` once per
final user transcript, ``record_barge_in`` **only** on a genuine interruption of
bot speech, never both for the same event. Getting this wrong does not raise —
it silently invalidates every confirmation before the caller's "yes" can be
evaluated, and nothing is ever booked.

So these tests assert the consequence, not the call: the same frames are played
into the pipeline while a real reservation flows through the real in-process
mock API, and the assertion is whether the booking completes.

The trap this pins down: in Pipecat 1.6 the user aggregator broadcasts an
``InterruptionFrame`` at the start of *every* user turn, including the turn that
carries the caller's approval. Treating that frame as a barge-in on its own
would be the exact failure mode above.

Frames go through a real ``PipelineWorker`` rather than into a hand-called
method, and with the correct direction for each: after the CP4 review the wiring
lives in :class:`~voice_agent.pipeline.session_wiring.SessionGate`, a pipeline
stage, and the directions are load-bearing (the bot-speaking and turn-start
broadcasts reach it as their *upstream* twins). Ordering against the LLM is a
separate concern, proved in ``test_pipeline_ordering``.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from conftest import Recorder, Step, run_pipeline
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    TextFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.conversation.state import SessionState, new_session
from voice_agent.conversation.tools import ToolStatus, handle_create_reservation
from voice_agent.pipeline.session_wiring import (
    IdleAction,
    IdlePolicy,
    SessionGate,
    SessionWiring,
)
from voice_agent.reservations.client import ReservationApiClient

pytestmark = pytest.mark.integration

FRIDAY = "2026-08-14"
CALLER_PHONE_RAW = "310-555-0123"

#: How the output transport broadcasts bot-speaking state: the twin that reaches
#: a processor sitting above the transport travels upstream.
UP = FrameDirection.UPSTREAM


def _create_args(**overrides: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "name": "Jordan Lee",
        "phone": CALLER_PHONE_RAW,
        "date": FRIDAY,
        "time": "19:30",
        "party_size": 2,
    }
    args.update(overrides)
    return args


def _transcript(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(
        text=text, user_id="caller", timestamp=str(time.time()), finalized=True
    )


async def _play(wiring: SessionWiring, steps: list[Step]) -> Recorder:
    """Play ``steps`` through a real pipeline containing only the gate."""
    recorder = Recorder(Frame, lambda frame: frame)
    await run_pipeline([SessionGate(wiring), recorder], steps)
    return recorder


class _CountingSession(SessionState):
    """A real session that also counts which turn hook was used."""

    def __init__(self, session_id: str) -> None:
        super().__init__(session_id)
        self.utterances: list[str] = []
        self.barge_ins: int = 0

    def register_user_utterance(self, text: str) -> int:
        self.utterances.append(text)
        return super().register_user_utterance(text)

    def record_barge_in(self, *, reason: str = "interruption") -> int:
        self.barge_ins += 1
        return super().record_barge_in(reason=reason)


@pytest.fixture
def session() -> _CountingSession:
    return _CountingSession(new_session().session_id)


async def _propose_a_booking(
    session: SessionState, api_client: ReservationApiClient
) -> dict[str, Any]:
    """Get the session to a PROPOSED create, i.e. the readback was just spoken."""
    args = _create_args()
    first = await handle_create_reservation(session, api_client, args)
    assert first.status is ToolStatus.NEEDS_CONFIRMATION
    assert session.pending is not None
    return args


async def test_normal_turn_registers_the_utterance_and_the_booking_completes(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    wiring = SessionWiring(session)
    args = await _propose_a_booking(session, api_client)
    pending_before = session.pending

    await _play(
        wiring,
        [
            # The bot reads the details back and finishes speaking.
            Step(BotStartedSpeakingFrame(), UP),
            Step(BotStoppedSpeakingFrame(), UP),
            # The caller now takes their turn. 1.6 broadcasts an interruption at
            # every turn start — with the bot silent this is NOT a barge-in.
            Step(InterruptionFrame(), UP),
            Step(_transcript("yes that's right")),
        ],
    )

    assert session.barge_ins == 0
    assert session.pending is pending_before, "a normal turn must not invalidate the readback"
    assert session.utterances == ["yes that's right"]

    second = await handle_create_reservation(session, api_client, args)
    assert second.status is ToolStatus.OK
    assert second.payload["reservation"]["date"] == FRIDAY


async def test_barge_in_invalidates_the_pending_confirmation_but_keeps_the_draft(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    wiring = SessionWiring(session)
    args = await _propose_a_booking(session, api_client)

    await _play(
        wiring,
        [
            # The caller cuts in while the bot is still reading the details back.
            Step(BotStartedSpeakingFrame(), UP),
            Step(InterruptionFrame(), UP),
            Step(_transcript("actually make it four")),
        ],
    )

    assert session.barge_ins == 1
    assert session.pending is None, "a barge-in must invalidate the readback"
    # Collected data survives an interruption (T3): only the confirmation dies.
    assert session.draft.name == "Jordan Lee"
    assert session.draft.party_size == 2
    assert session.utterances == ["actually make it four"]

    # The same arguments must now be re-proposed, not executed.
    again = await handle_create_reservation(session, api_client, args)
    assert again.status is ToolStatus.NEEDS_CONFIRMATION
    found = await api_client.search(phone="+13105550123")
    assert found.results == []


async def test_a_yes_after_a_barge_in_does_not_execute_the_stale_readback(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    wiring = SessionWiring(session)
    args = await _propose_a_booking(session, api_client)

    await _play(
        wiring,
        [
            Step(BotStartedSpeakingFrame(), UP),
            Step(InterruptionFrame(), UP),
            Step(_transcript("yes")),
        ],
    )

    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    assert result.payload["readback"]["party_size"] == 2


async def test_the_two_hooks_are_never_both_used_for_one_event(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    wiring = SessionWiring(session)
    await _propose_a_booking(session, api_client)

    await _play(wiring, [Step(BotStartedSpeakingFrame(), UP), Step(InterruptionFrame(), UP)])
    assert (session.barge_ins, session.utterances) == (1, [])

    await _play(wiring, [Step(_transcript("yes"))])
    assert (session.barge_ins, session.utterances) == (1, ["yes"])


async def test_both_twins_of_one_broadcast_interruption_count_once(
    session: _CountingSession,
) -> None:
    # `broadcast_frame` makes two frame instances, one per direction. A gate
    # sitting mid-pipeline normally meets only one of them, but a gate at the
    # head of this test pipeline can be handed both — and the barge-in must
    # still be recorded once, which is what the self-disarming latch is for.
    wiring = SessionWiring(session)

    await _play(
        wiring,
        [
            Step(BotStartedSpeakingFrame(), UP),
            Step(InterruptionFrame()),
            Step(InterruptionFrame(), UP),
        ],
    )

    assert session.barge_ins == 1


async def test_the_gate_acts_on_upstream_frames_because_that_is_how_they_arrive(
    session: _CountingSession,
) -> None:
    # The pre-fix observer ignored upstream frames and de-duplicated by frame
    # id. As a pipeline stage between STT and the aggregator, the gate sees the
    # bot-speaking broadcast only as its upstream twin — ignoring it would
    # disarm barge-in detection completely.
    wiring = SessionWiring(session)

    await _play(wiring, [Step(BotStartedSpeakingFrame(), UP)])

    assert wiring.bot_speaking is True


async def test_unrelated_frames_are_forwarded_untouched(session: _CountingSession) -> None:
    wiring = SessionWiring(session)

    recorder = await _play(wiring, [Step(TextFrame("some bot text"))])

    assert (session.barge_ins, session.utterances, session.generation) == (0, [], 0)
    # The gate is in the audio path: it must pass everything through unchanged.
    assert any(
        isinstance(frame, TextFrame) and frame.text == "some bot text" for frame in recorder.frames
    )


async def test_bot_stopping_disarms_barge_in_detection(session: _CountingSession) -> None:
    wiring = SessionWiring(session)

    await _play(
        wiring,
        [
            Step(BotStartedSpeakingFrame(), UP),
            Step(BotStoppedSpeakingFrame(), UP),
            Step(InterruptionFrame(), UP),
        ],
    )

    assert session.barge_ins == 0


async def test_a_barge_in_disarms_itself_until_the_bot_speaks_again(
    session: _CountingSession,
) -> None:
    wiring = SessionWiring(session)

    await _play(
        wiring,
        [
            Step(BotStartedSpeakingFrame(), UP),
            Step(InterruptionFrame(), UP),
            Step(InterruptionFrame(), UP),  # a second, distinct frame
        ],
    )

    assert session.barge_ins == 1
    assert wiring.bot_speaking is False


async def test_transcript_segments_of_one_turn_are_registered_as_one_sentence(
    session: _CountingSession,
) -> None:
    # STT emits several final transcripts for one spoken turn. The confirmation
    # machine judges the caller's whole sentence, so "yes," followed by "that's
    # right" must never be evaluated as "that's right" on its own.
    wiring = SessionWiring(session)

    await _play(
        wiring,
        [
            Step(InterruptionFrame(), UP),
            Step(_transcript("yes,")),
            Step(_transcript("that's right")),
        ],
    )

    assert session.last_utterance == "yes, that's right"
    # A new turn starts the sentence over.
    await _play(wiring, [Step(InterruptionFrame(), UP), Step(_transcript("actually no"))])
    assert session.last_utterance == "actually no"


def test_an_empty_transcript_is_not_a_turn(session: _CountingSession) -> None:
    wiring = SessionWiring(session)

    assert wiring.handle_user_turn_final("") is False
    assert wiring.handle_user_turn_final("   ") is False
    assert wiring.handle_user_turn_final(None) is False
    assert (session.utterances, session.generation) == ([], 0)


def test_transcripts_are_stripped_before_registration(session: _CountingSession) -> None:
    wiring = SessionWiring(session)

    assert wiring.handle_user_turn_final("  yes please  ") is True
    assert session.utterances == ["yes please"]


def test_idle_policy_reprompts_once_then_ends_the_call() -> None:
    idle = IdlePolicy(reprompt="Are you still there?", goodbye="Goodbye.")

    assert idle.next_action() is IdleAction.REPROMPT
    assert idle.next_action() is IdleAction.END_CALL
    assert idle.next_action() is IdleAction.NOTHING


def test_a_user_turn_resets_the_idle_escalation() -> None:
    idle = IdlePolicy(reprompt="r", goodbye="g")

    assert idle.next_action() is IdleAction.REPROMPT
    idle.note_user_turn_started()
    assert idle.idle_count == 0
    assert idle.next_action() is IdleAction.REPROMPT
