"""The two CP4 MUST-FIX orderings, proved on a real pipeline with real scheduling.

The review's finding was that the old fake-event tests could not see the bugs:
they awaited the wiring's hooks directly, so the hooks were "before" the LLM by
construction. These tests instead run a real ``PipelineWorker`` — real per
-processor queues, real system-frame priority, real detached event tasks — and
put a probe *at the position the LLM occupies*. Every assertion is about what
the session already knew at the instant the ``LLMContextFrame`` arrived there,
because that frame is what starts inference and therefore the tool path.

Two things are pinned down:

* **Finding 2** — the final transcript is registered on the session before the
  aggregated context reaches the LLM. In 1.6
  ``_maybe_emit_user_turn_stopped`` calls ``push_aggregation()`` (which writes
  the user message and pushes the context frame) and only then fires
  ``on_user_turn_stopped``, in a detached task. Registering from that event is
  therefore always late.
* **Finding 1** — a genuine barge-in has already invalidated the pending
  confirmation by the time the LLM sees the turn, so a stale readback cannot be
  executed by a tool call made from that inference.

``test_registering_from_the_turn_stopped_event_is_too_late`` is the
falsification check for the first one, kept as a test rather than performed once
by hand: it wires the *old* placement into the same pipeline and asserts it
loses the race. If SessionGate's placement ever stops mattering, that test fails
too.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from conftest import Recorder, Step, run_pipeline
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    LLMContextFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from voice_agent.conversation.state import SessionState, new_session
from voice_agent.conversation.tools import ToolStatus, handle_create_reservation
from voice_agent.pipeline.session_wiring import SessionGate, SessionWiring
from voice_agent.reservations.client import ReservationApiClient

pytestmark = pytest.mark.integration

FRIDAY = "2026-08-14"

#: The production stop strategy waits ``user_speech_timeout`` after VAD stop
#: before ending the turn. Shortened here so a test turn ends in milliseconds —
#: the ordering under test is inside the aggregator and does not depend on how
#: long the strategy waited to get there.
TURN_STOP_TIMEOUT = 0.05


def _user_aggregator() -> LLMUserAggregator:
    """The user aggregator exactly as ``build_call`` configures it, minus VAD.

    ``vad_analyzer`` is left unset so the test can feed
    ``VADUserStartedSpeakingFrame`` / ``VADUserStoppedSpeakingFrame`` itself
    instead of synthesising audio; the turn strategies are the real ones and
    consume those frames the same way.
    """
    context = LLMContext(messages=[{"role": "system", "content": "test"}])
    pair = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TURN_STOP_TIMEOUT)],
            ),
        ),
    )
    return pair.user()


def _spoken_turn(text: str) -> list[Step]:
    """The frames one spoken user turn produces, in the order the pipeline sees them."""
    return [
        Step(VADUserStartedSpeakingFrame()),
        Step(
            TranscriptionFrame(
                text=text, user_id="caller", timestamp=str(time.time()), finalized=True
            )
        ),
        Step(VADUserStoppedSpeakingFrame(stop_secs=0.2), settle=0.4),
    ]


def _last_user_message(context: LLMContext) -> str | None:
    for message in reversed(context.get_messages()):
        if message.get("role") == "user":
            content = message.get("content")
            return content if isinstance(content, str) else str(content)
    return None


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
    args: dict[str, Any] = {
        "name": "Jordan Lee",
        "phone": "310-555-0123",
        "date": FRIDAY,
        "time": "19:30",
        "party_size": 2,
    }
    first = await handle_create_reservation(session, api_client, args)
    assert first.status is ToolStatus.NEEDS_CONFIRMATION
    assert session.pending is not None
    return args


async def test_the_transcript_is_registered_before_the_context_reaches_the_llm(
    session: _CountingSession,
) -> None:
    wiring = SessionWiring(session)
    aggregator = _user_aggregator()

    def probe(_frame: Frame) -> tuple[str | None, str | None]:
        # What the session knows, and what the LLM is about to be told — read at
        # the same instant, from the LLM's own position in the pipeline.
        return session.last_utterance, _last_user_message(aggregator.context)

    recorder = Recorder(LLMContextFrame, probe)
    await run_pipeline([SessionGate(wiring), aggregator, recorder], _spoken_turn("book me a table"))

    assert recorder.readings, "the aggregator never handed a context to the LLM"
    registered, sent_to_llm = recorder.readings[-1]
    assert sent_to_llm == "book me a table"
    assert registered == "book me a table", (
        "the LLM was given the turn before the session had registered it: any tool "
        "call from this inference would evaluate the previous turn's words"
    )


async def test_registering_from_the_turn_stopped_event_is_too_late(
    session: _CountingSession,
) -> None:
    """Falsification check: the pre-fix placement loses this race, in this pipeline.

    Same pipeline, same frames — only the wiring point moves back to
    ``on_user_turn_stopped``, which is where CP4 originally had it. If this ever
    starts passing, the ordering guarantee has stopped depending on placement
    and the test above has stopped proving anything.
    """
    wiring = SessionWiring(session)
    aggregator = _user_aggregator()

    @aggregator.event_handler("on_user_turn_stopped")
    async def _on_user_turn_stopped(
        _aggregator: object, _strategy: object, message: UserTurnStoppedMessage
    ) -> None:
        wiring.handle_user_turn_final(message.content)

    recorder = Recorder(LLMContextFrame, lambda _frame: session.last_utterance)
    await run_pipeline([aggregator, recorder], _spoken_turn("book me a table"))

    assert recorder.readings, "the aggregator never handed a context to the LLM"
    assert recorder.readings[-1] is None, (
        "on_user_turn_stopped now runs before push_aggregation reaches the LLM — "
        "re-check the SessionGate ordering argument against the installed pipecat"
    )


async def test_a_barge_in_invalidates_the_readback_before_the_llm_sees_the_turn(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)
    aggregator = _user_aggregator()
    recorder = Recorder(LLMContextFrame, lambda _frame: session.pending)

    await run_pipeline(
        [SessionGate(wiring), aggregator, recorder],
        # The bot-speaking frame arrives upstream, the way the output transport
        # broadcasts it: the gate sits above the transport in the real pipeline.
        [Step(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM), *_spoken_turn("no, wait")],
    )

    assert session.barge_ins == 1
    assert recorder.readings, "the aggregator never handed a context to the LLM"
    assert recorder.readings[-1] is None, (
        "the readback was still pending when the LLM got the turn: a tool call "
        "from this inference could execute a booking the caller interrupted"
    )
    # T3: the interruption invalidates the confirmation, it does not erase data.
    assert session.draft.name == "Jordan Lee"


async def test_a_normal_turn_leaves_the_readback_pending_for_the_llm(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The other half of the gate: 1.6 opens every turn with an interruption.

    Treating that as a barge-in would invalidate the readback on exactly the
    turn that carries the caller's "yes", and nothing would ever be booked.
    """
    await _propose_a_booking(session, api_client)
    pending_before = session.pending
    wiring = SessionWiring(session)
    aggregator = _user_aggregator()
    recorder = Recorder(LLMContextFrame, lambda _frame: session.pending)

    await run_pipeline(
        [SessionGate(wiring), aggregator, recorder], _spoken_turn("yes that's right")
    )

    assert session.barge_ins == 0
    assert recorder.readings[-1] is pending_before
    assert session.last_utterance == "yes that's right"
