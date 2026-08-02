"""The deterministic greeting, and the one fact the whole design rests on.

The greeting is spoken without the LLM. That saves a cold round trip and a
generative request, and it creates exactly one new way to be wrong: the model
never sees the sentence it supposedly just said. There are two failure modes,
one on each side of "exactly one":

* **Zero** assistant messages — the model opens the caller's first turn believing
  it has not spoken, and greets them a second time over the top of their answer.
* **Two** assistant messages — the model believes it repeated itself, and
  apologises for a stutter that never happened.

Neither shows up in a unit test of the connect handler, because neither is a fact
about the handler: both are facts about what Pipecat's TTS service and assistant
aggregator do to a ``TTSSpeakFrame`` between them. So the count is asserted on a
real ``PipelineWorker`` carrying the real aggregator pair, the real 1.6
``TTSSpeakFrame`` path, and the real ``SpeechOriginGate`` / ``BotSpeechGate``
taps the livelock fix installed around the output transport.

Two stages of the production pipeline are absent and both absences are deliberate:

* **The output transport.** ``SmallWebRTCTransport`` needs a negotiated peer
  connection; there is no browser here. It is a media sink, not a participant in
  context writing, and it preserves the order it is handed
  (``transports/base_output.py``: no ``pts`` -> ``handle_sync_frame`` -> the same
  ``_audio_queue`` as the audio, drained in order) — so the orderings measured
  below are the orderings that reach the caller.
* **STT and the LLM service.** The greeting never reaches either: it is queued
  below STT and the LLM pushes nothing during a ``TTSSpeakFrame`` utterance.

:class:`_FakeTTS` stands in for Deepgram because the real service needs a
websocket. It is a real :class:`~pipecat.services.tts_service.TTSService`
subclass and runs the real base-class machinery — text aggregation, audio
contexts, the ``append_to_context`` stamping, the
``LLMAssistantPushAggregationFrame`` push on ``TTSStoppedFrame``. But it is
HTTP-style (``push_stop_frames=True``; ``run_tts`` yields its audio
synchronously), and production is not, so the re-review asked whether "exactly
once" is a fact about the pipeline or a fact about the fake.

It is a fact about the pipeline, and rather than argue that,
:class:`_WebsocketStyleTTS` at the bottom of this module reproduces the websocket
shape from ``services/deepgram/tts.py`` — request sent, ``yield None``, audio and
a self-emitted ``TTSStoppedFrame`` appended later by a receive task — and the
count is asserted on it directly. Downstream of that appended stopped frame the
two paths really are the same base-class code, which is *why* the count matches.

The equivalence stops there, and the second websocket test says where: the two
paths order text and audio differently, which is the fact
``pipeline/session_wiring.py`` relies on for readback delivery. That is measured
here and its consequence is recorded in ADR §6, not glossed.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator

import pytest
from conftest import Recorder, Step, run_pipeline
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.tts_service import TTSService
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from voice_agent.conversation.state import SessionState, new_session
from voice_agent.pipeline.prompt import GREETING_TEMPLATE, build_greeting, build_system_prompt
from voice_agent.pipeline.session_wiring import BotSpeechGate, SessionWiring, SpeechOriginGate
from voice_agent.restaurant import RestaurantProfile, get_restaurant

pytestmark = pytest.mark.integration

FIRST_TURN = "hi, I'd like a table for four on Friday"

#: See ``test_pipeline_ordering``: the production strategy waits for real silence,
#: which a test does not have to sit through.
TURN_STOP_TIMEOUT = 0.05

#: Long enough for one whole ``TTSSpeakFrame`` utterance to finish — synthesis,
#: audio, the text frame and the stopped frame that commits it — before the
#: caller's turn starts. Racing the two would prove nothing about the count.
GREETING_SETTLE = 0.4

#: Stands in for the websocket round trip in :class:`_WebsocketStyleTTS`. Any
#: value above zero is enough: the point is only that the receive side cannot run
#: before ``run_tts`` has yielded and returned, which is true of a real socket by
#: physics and true here by the sleep.
SOCKET_ROUND_TRIP = 0.02


class _FakeTTS(TTSService):
    """A real ``TTSService`` with the network removed. See the module docstring."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(push_start_frame=True, push_stop_frames=True, **kwargs)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None]:
        yield TTSAudioRawFrame(
            audio=b"\x00\x00" * 160, sample_rate=self.sample_rate, num_channels=1
        )


def _aggregator_pair(context: LLMContext) -> LLMContextAggregatorPair:
    """The pair ``build_call`` builds, minus VAD (the test feeds VAD frames itself)."""
    return LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TURN_STOP_TIMEOUT)],
            ),
        ),
        assistant_params=LLMAssistantAggregatorParams(),
    )


def _spoken_turn(text: str) -> list[Step]:
    return [
        Step(VADUserStartedSpeakingFrame()),
        Step(
            TranscriptionFrame(
                text=text, user_id="caller", timestamp=str(time.time()), finalized=True
            )
        ),
        Step(VADUserStoppedSpeakingFrame(stop_secs=0.2), settle=0.4),
    ]


class _CountingSession(SessionState):
    """A real session that also counts readback deliveries."""

    def __init__(self, session_id: str) -> None:
        super().__init__(session_id)
        self.deliveries = 0

    def mark_readback_delivered(self, readback_id: str, spoken: str) -> bool:
        self.deliveries += 1
        return super().mark_readback_delivered(readback_id, spoken)


async def _run_connect_then_first_turn(
    *, first_turn: str | None, append_to_context: bool = True
) -> tuple[LLMContext, _CountingSession]:
    """Connect (greeting) and optionally one caller turn, through a real pipeline."""
    greeting = build_greeting()
    context = LLMContext(messages=[{"role": "system", "content": "system prompt"}])
    pair = _aggregator_pair(context)
    session = _CountingSession(new_session().session_id)
    wiring = SessionWiring(session)

    steps = [
        # Exactly the frame `on_client_connected` queues.
        Step(
            TTSSpeakFrame(greeting, append_to_context=append_to_context),
            settle=GREETING_SETTLE,
        )
    ]
    if first_turn is not None:
        steps += _spoken_turn(first_turn)

    await run_pipeline(
        [
            pair.user(),
            _FakeTTS(),
            SpeechOriginGate(wiring),
            BotSpeechGate(wiring),
            pair.assistant(),
        ],
        steps,
    )
    return context, session


def _messages(context: LLMContext, role: str) -> list[str]:
    return [
        str(message.get("content"))
        for message in context.get_messages()
        if message.get("role") == role
    ]


# --- the greeting in context --------------------------------------------------


async def test_the_greeting_lands_in_the_context_exactly_once() -> None:
    """The load-bearing assertion: one greeting spoken, one assistant message.

    Zero would make the agent greet the caller twice; two would make it think it
    had stuttered. Both are silent — the pipeline runs happily either way — which
    is why this is asserted rather than reasoned about.
    """
    context, _ = await _run_connect_then_first_turn(first_turn=None)

    assert _messages(context, "assistant") == [build_greeting()]


async def test_the_callers_first_turn_is_appended_after_the_greeting() -> None:
    context, _ = await _run_connect_then_first_turn(first_turn=FIRST_TURN)

    roles = [message.get("role") for message in context.get_messages()]
    assert roles == ["system", "assistant", "user"], (
        "the model must see the greeting as its own turn *before* the caller's first "
        f"sentence, not alongside or after it; got {roles}"
    )
    assert _messages(context, "assistant") == [build_greeting()]
    assert _messages(context, "user") == [FIRST_TURN]


async def test_it_is_append_to_context_that_puts_the_greeting_there() -> None:
    """Falsification check, kept as a test rather than performed once by hand.

    Same pipeline, same frame, ``append_to_context=False``: the greeting must
    then be absent. If this ever starts producing an assistant message, the
    mechanism the test above claims to prove has stopped being the mechanism, and
    that test has stopped proving anything.
    """
    context, _ = await _run_connect_then_first_turn(first_turn=None, append_to_context=False)

    assert _messages(context, "assistant") == [], (
        "1.6 appended a TTSSpeakFrame's text to the context with "
        "append_to_context=False — re-check the mechanism against the installed pipecat"
    )


async def test_the_greeting_cannot_deliver_a_readback() -> None:
    """The livelock fix's taps still see the greeting, and correctly ignore it.

    ``SpeechOriginGate`` stamps every spoken segment with the confirmation that
    was pending when it was synthesized. Nothing is pending at connect, so the
    greeting is stamped ``None``, and ``BotSpeechGate`` must not treat its playout
    as a delivered readback — a greeting that could deliver one would let the
    first thing the agent ever says satisfy a confirmation made much later.
    """
    _, session = await _run_connect_then_first_turn(first_turn=FIRST_TURN)

    assert session.deliveries == 0


# --- one source of truth for the words ----------------------------------------


def test_the_greeting_text_comes_from_the_restaurant_profile() -> None:
    profile = get_restaurant()

    assert (
        build_greeting() == build_greeting(profile) == GREETING_TEMPLATE.format(name=profile.name)
    )
    assert profile.name in build_greeting()


def test_a_different_restaurant_gets_its_own_greeting() -> None:
    # A second profile must need no new string: the greeting is parameterized,
    # not a Luma-specific literal.
    other = RestaurantProfile(
        name="The Nightjar",
        timezone="UTC",
        closed_weekdays=frozenset(),
        hours_open="17:00",
        hours_close="22:00",
        slot_minutes=30,
        max_party=8,
    )

    assert (
        build_greeting(other)
        == "Thanks for calling The Nightjar. How can I help with your reservation?"
    )


def test_the_system_prompt_quotes_the_greeting_verbatim() -> None:
    """Prompt and greeting cannot drift: the prompt interpolates the real string.

    The prompt tells the model the greeting is already its first turn. If the
    quoted words differed from the spoken ones, the model would be told it said
    something it did not.
    """
    prompt = build_system_prompt()

    assert build_greeting() in prompt


def test_the_prompt_no_longer_tells_the_agent_to_greet_the_caller() -> None:
    prompt = build_system_prompt().casefold()

    assert "do not greet the caller again" in prompt
    assert "start by greeting the caller" not in prompt, (
        "the old opening instruction would make the agent greet a caller it has already greeted"
    )


# --- the websocket TTS path (re-review QUESTION 7) ----------------------------
#
# Codex asked whether "exactly once" is a fact about the pipeline or a fact about
# :class:`_FakeTTS`. The fake is HTTP-style — it yields its audio synchronously
# from ``run_tts`` and lets the base class close the context — while production
# runs ``DeepgramTTSService``, which sends over a websocket, yields ``None``, and
# emits its own ``TTSStoppedFrame`` from the receive loop when Deepgram answers a
# flush. Rather than argue the two are equivalent, the stand-in below reproduces
# the websocket shape (verified line by line against
# ``services/deepgram/tts.py`` in the installed 1.6.0) and the claim is asserted
# on it directly.


class _WebsocketStyleTTS(TTSService):
    """``DeepgramTTSService``'s shape with the socket replaced by a queue.

    The three things that make the websocket path different from
    :class:`_FakeTTS`, all copied from ``services/deepgram/tts.py``:

    * ``push_stop_frames=False`` — the base class does not close the context;
    * ``run_tts`` sends the text and yields ``None``, so ``tts_process_generator``
      returns before any audio exists;
    * a receive task appends the audio and then a ``TTSStoppedFrame(context_id=…)``
      to the audio context and removes it, which is what the real service does on
      Deepgram's ``"Flushed"`` message.
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(push_start_frame=True, push_stop_frames=False, **kwargs)
        self._requests: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self._receive_task: asyncio.Task | None = None

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if self._receive_task is None:
            self._receive_task = self.create_task(self._receive_messages())

    async def stop(self, frame: EndFrame) -> None:
        await self._stop_receiving()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        await self._stop_receiving()
        await super().cancel(frame)

    async def _stop_receiving(self) -> None:
        if self._receive_task is not None:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None]:
        await self._requests.put((context_id, text))
        yield None  # audio arrives on the receive task, exactly as Deepgram's does

    async def _receive_messages(self) -> None:
        while True:
            context_id, _text = await self._requests.get()
            # The socket round trip. Any value > 0 is enough to order the
            # receive task behind the caller that just yielded None.
            await asyncio.sleep(SOCKET_ROUND_TRIP)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=b"\x00\x00" * 160, sample_rate=self.sample_rate, num_channels=1
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)


async def _run_greeting_through(tts: TTSService) -> tuple[LLMContext, list[Frame]]:
    """Queue the connect greeting through ``tts`` and record what comes out of it."""
    context = LLMContext(messages=[{"role": "system", "content": "system prompt"}])
    pair = _aggregator_pair(context)
    session = _CountingSession(new_session().session_id)
    wiring = SessionWiring(session)
    recorder = Recorder(Frame, lambda frame: frame)

    await run_pipeline(
        [
            pair.user(),
            tts,
            SpeechOriginGate(wiring),
            recorder,
            BotSpeechGate(wiring),
            pair.assistant(),
        ],
        [Step(TTSSpeakFrame(build_greeting(), append_to_context=True), settle=GREETING_SETTLE)],
    )
    return context, recorder.frames


async def test_the_greeting_lands_exactly_once_on_the_websocket_tts_path_too() -> None:
    """The answer to the QUESTION: the count is a pipeline fact, not a fake-TTS fact.

    It holds for the same reason on both paths, and the reason is base-class code:
    whoever appends the ``TTSStoppedFrame``, ``TTSService.push_frame`` is what
    turns it into the single ``LLMAssistantPushAggregationFrame`` that commits the
    turn, and the assistant aggregator clears its timestamp there so the
    ``EndFrame``'s own flush finds nothing left to append.
    """
    context, frames = await _run_greeting_through(_WebsocketStyleTTS())

    assert _messages(context, "assistant") == [build_greeting()]
    assert sum(isinstance(frame, TTSStoppedFrame) for frame in frames) == 1


async def test_the_websocket_path_emits_its_text_frame_ahead_of_its_audio() -> None:
    """...but the two paths are NOT equivalent in the order text and audio leave TTS.

    This is the fact the readback-delivery argument in ``session_wiring`` turns
    on, so it is measured rather than assumed. On the HTTP path
    ``_push_tts_frames`` appends the ``TTSTextFrame`` *after* ``run_tts`` has
    yielded every audio frame, so it is queued behind that audio and reaching the
    transport's far side means the audio was written. On the websocket path
    ``run_tts`` yields ``None`` and returns before any audio exists, so the same
    append puts the text frame **in front of** the audio the receive loop has not
    been handed yet.

    The consequence is recorded in ADR §6 and in EVALUATION_RESULTS.md's known
    limitations, not worked around: it widens the same window as the playout
    residual (below the transport proves a write, not an ear) from one output
    buffer to one utterance. What still holds either way is that the details were
    synthesized while that exact operation was pending — which is what the origin
    stamp and the content check in ``conversation/readback.py`` establish.
    """
    _, http_style = await _run_greeting_through(_FakeTTS())
    _, websocket_style = await _run_greeting_through(_WebsocketStyleTTS())

    assert _first_index(http_style, TTSAudioRawFrame) < _first_index(http_style, TTSTextFrame), (
        "the HTTP path is what session_wiring's ordering argument describes; if this "
        "flips, that argument is wrong for both paths and not just for one"
    )
    assert _first_index(websocket_style, TTSTextFrame) < _first_index(
        websocket_style, TTSAudioRawFrame
    ), (
        "if this ever passes the other way round, the websocket path has started "
        "ordering its text behind its audio and the ADR §6 limitation can be dropped"
    )


def _first_index(frames: list[Frame], kind: type[Frame]) -> int:
    return next(index for index, frame in enumerate(frames) if isinstance(frame, kind))
