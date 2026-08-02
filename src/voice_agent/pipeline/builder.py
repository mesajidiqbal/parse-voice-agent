"""Per-connection pipeline assembly (Pipecat 1.6 idiom).

One caller, one :class:`~pipecat.pipeline.worker.PipelineWorker`, one
:class:`~pipecat.workers.runner.WorkerRunner`, one
:class:`~voice_agent.conversation.state.SessionState`::

    transport.input -> STT -> SessionGate -> user aggregator -> LLM -> TTS
        -> transport.output -> assistant aggregator

Three 1.6 specifics shape this file:

* VAD and turn-taking configuration hang off the **user aggregator**
  (``LLMUserAggregatorParams``), not off the transport as in earlier versions.
  Interruptions are enabled by the turn *start strategy*
  (``enable_interruptions=True``, the default) — there is no
  ``allow_interruptions`` flag any more.
* The user turn stop strategy is
  :class:`~pipecat.turns.user_stop.SpeechTimeoutUserTurnStopStrategy` rather
  than the 1.6 default ``TurnAnalyzerUserTurnStopStrategy``, which would pull in
  the Smart Turn v3 model. VAD silence plus a finalized transcript is the
  behaviour this agent wants and adds no model download to the demo path.
* :class:`~voice_agent.pipeline.session_wiring.SessionGate` is a pipeline stage,
  not an observer, and its position between STT and the user aggregator is
  load-bearing: observers run on their own queues and the aggregator hands the
  context to the LLM before ``on_user_turn_stopped`` fires, so neither can
  register an utterance or invalidate a confirmation in time. See that module's
  docstring for the ordering argument.

``enable_metrics`` is on because the latency observer is fed entirely by
``MetricsFrame``; turning it off silently produces an empty latency table.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from voice_agent.conversation.state import SessionState
from voice_agent.core.config import settings
from voice_agent.pipeline.latency_observer import LatencyObserver
from voice_agent.pipeline.prompt import build_system_prompt
from voice_agent.pipeline.providers import build_llm, build_stt, build_tts
from voice_agent.pipeline.session_wiring import (
    IdleAction,
    IdlePolicy,
    SessionGate,
    SessionWiring,
)
from voice_agent.pipeline.tools_adapter import build_tool_schemas
from voice_agent.reservations.client import ReservationApiClient

logger = structlog.get_logger(__name__)

AUDIO_IN_SAMPLE_RATE = 16000  # Silero VAD supports 8k/16k only.
AUDIO_OUT_SAMPLE_RATE = 24000

IDLE_REPROMPT = "Are you still there?"
IDLE_GOODBYE = "I'll let you go for now. Please call back any time. Goodbye."


@dataclass(slots=True)
class CallResources:
    """Shared, per-session bag handed to Pipecat as ``app_resources``.

    The tool handlers close over these already; exposing them on the worker as
    well means anything that only has a ``FunctionCallParams`` (a future tool, a
    debug hook) can reach the same objects without a second wiring path.
    """

    session: SessionState
    client: ReservationApiClient


@dataclass(slots=True)
class VoiceCall:
    """Everything one connection owns. :meth:`run` returns when the call ends."""

    session: SessionState
    worker: PipelineWorker
    runner: WorkerRunner
    latency: LatencyObserver
    wiring: SessionWiring

    async def run(self) -> None:
        """Run the pipeline until the caller disconnects or the bot ends the call."""
        await self.runner.add_workers(self.worker)
        await self.runner.run()


def build_call(
    connection: SmallWebRTCConnection,
    session: SessionState,
    client: ReservationApiClient,
) -> VoiceCall:
    """Assemble the full pipeline for one WebRTC connection."""
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
        ),
    )

    stt = build_stt()
    llm = build_llm()
    tts = build_tts()

    context = LLMContext(
        messages=[{"role": "system", "content": build_system_prompt()}],
        tools=ToolsSchema(standard_tools=build_tool_schemas(session, client)),
    )

    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams()),
            user_idle_timeout=settings.idle_timeout_secs,
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                # TODO(pipecat-2.0): SpeechTimeoutUserTurnStopStrategy overrides
                # `reset`, deprecated since 1.6.0 and removed in 2.0.0 (the
                # DeprecationWarning is emitted from the class body, so it shows
                # up on import, not here). On the 2.0 upgrade either move to the
                # `handle_user_turn_started`/`handle_user_turn_stopped` hooks
                # upstream now prefers, or re-evaluate
                # TurnAnalyzerUserTurnStopStrategy — the reason it was not
                # chosen (a Smart Turn v3 model download on the demo path) is a
                # deployment constraint, not a behavioural preference.
                stop=[SpeechTimeoutUserTurnStopStrategy()],
            ),
        ),
        assistant_params=LLMAssistantAggregatorParams(),
    )
    user_aggregator = aggregators.user()

    wiring = SessionWiring(session)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            # Between STT and the aggregator on purpose: every final transcript
            # must pass through here before the aggregator can turn it into the
            # context frame the LLM acts on, and the turn-opening interruption
            # arrives here (as a system frame) ahead of that transcript.
            SessionGate(wiring),
            user_aggregator,
            llm,
            tts,
            transport.output(),
            aggregators.assistant(),
        ]
    )

    latency = LatencyObserver(session.session_id)
    idle = IdlePolicy(reprompt=IDLE_REPROMPT, goodbye=IDLE_GOODBYE)

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        # Latency only. Nothing correctness-critical may live in an observer:
        # 1.6 drains each observer from its own queue, so observers see the
        # pipeline eventually, never in order with it.
        observers=[latency],
        app_resources=CallResources(session=session, client=client),
        conversation_id=session.session_id,
        # No RTVI client in this demo: the browser page speaks plain WebRTC, so
        # the RTVI processor would only add a hop and an unanswered data channel.
        enable_rtvi=False,
    )

    _wire_events(
        transport=transport,
        user_aggregator=user_aggregator,
        assistant_aggregator=aggregators.assistant(),
        worker=worker,
        session=session,
        idle=idle,
    )

    runner = WorkerRunner(handle_sigint=False)
    logger.info(
        "PIPELINE_BUILT",
        session_id=session.session_id,
        stt=type(stt).__name__,
        llm=type(llm).__name__,
        tts=type(tts).__name__,
    )
    return VoiceCall(session=session, worker=worker, runner=runner, latency=latency, wiring=wiring)


def _wire_events(
    *,
    transport: SmallWebRTCTransport,
    user_aggregator: LLMUserAggregator,
    assistant_aggregator: LLMAssistantAggregator,
    worker: PipelineWorker,
    session: SessionState,
    idle: IdlePolicy,
) -> None:
    """Attach every event handler. Kept separate so ``build_call`` stays readable."""

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport: object, _client: object) -> None:
        logger.info("CLIENT_CONNECTED", session_id=session.session_id)
        # The agent speaks first: run the LLM against the system prompt alone.
        await worker.queue_frame(LLMRunFrame())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport: object, _client: object) -> None:
        logger.info("CLIENT_DISCONNECTED", session_id=session.session_id)
        await worker.cancel(reason="client_disconnected")

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(_aggregator: object, _strategy: object) -> None:
        idle.note_user_turn_started()

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(
        _aggregator: object, _strategy: object, message: UserTurnStoppedMessage
    ) -> None:
        # Telemetry only. This event fires *after* `push_aggregation()` has
        # already handed the context to the LLM, and in a detached task at that
        # (it is registered without `sync=True`), so the session's utterance is
        # registered from SessionGate instead — see session_wiring.
        logger.debug(
            "USER_TURN_STOPPED",
            session_id=session.session_id,
            chars=len(message.content or ""),
        )

    @user_aggregator.event_handler("on_user_turn_idle")
    async def on_user_turn_idle(_aggregator: object) -> None:
        action = idle.next_action()
        logger.info(
            "USER_IDLE", session_id=session.session_id, action=action.value, count=idle.idle_count
        )
        if action is IdleAction.REPROMPT:
            await worker.queue_frame(TTSSpeakFrame(idle.reprompt))
        elif action is IdleAction.END_CALL:
            # The EndFrame is a control frame, so the goodbye ahead of it is
            # spoken in full before the pipeline shuts down.
            await worker.queue_frames([TTSSpeakFrame(idle.goodbye), EndFrame()])

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(
        _aggregator: object, message: AssistantTurnStoppedMessage
    ) -> None:
        logger.info(
            "BOT_TRANSCRIPT",
            session_id=session.session_id,
            chars=len(message.content),
            interrupted=message.interrupted,
        )


__all__ = [
    "AUDIO_IN_SAMPLE_RATE",
    "AUDIO_OUT_SAMPLE_RATE",
    "IDLE_GOODBYE",
    "IDLE_REPROMPT",
    "CallResources",
    "VoiceCall",
    "build_call",
]
