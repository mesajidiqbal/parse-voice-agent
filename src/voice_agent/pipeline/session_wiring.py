"""The wiring contract: which Pipecat event means "utterance", which means "barge-in".

``SessionState``'s module docstring states the contract this module implements,
and why getting it wrong disarms the confirmation machine:

* :meth:`SessionState.register_user_utterance` is called **once per final user
  transcript**, before that text can reach the LLM.
* :meth:`SessionState.record_barge_in` is called **only** when the user
  genuinely interrupts bot speech.

Both are turn-generation bumps, but only the second invalidates a pending
confirmation. Calling both for the same event would invalidate every
confirmation before the caller's "yes" could ever be evaluated, and no booking
would ever complete.

The subtlety that makes this a real decision rather than a rename: in Pipecat
1.6 the user aggregator broadcasts an ``InterruptionFrame`` at the start of
*every* user turn (``BaseUserTurnStartStrategy(enable_interruptions=True)`` is
the default, which is what "allow interruptions" means in this version). An
``InterruptionFrame`` is therefore **not** by itself evidence of a barge-in. It
only is one when the bot was speaking at the time, which is why
:class:`SessionWiring` tracks ``BotStartedSpeakingFrame`` /
``BotStoppedSpeakingFrame`` and gates on that.

Why this is a frame processor and not an observer (CP4 review findings 1 & 2 —
both verified against the installed pipecat-ai 1.6.0 source):

* ``pipeline/worker_observer.py`` gives every observer its own
  ``asyncio.Queue`` drained by its own task, so an observer's view of the
  pipeline is *eventually* consistent, never ordered against frame flow. A
  barge-in seen by an observer can therefore land after the tool path has
  already read ``session.pending``.
* ``LLMUserAggregator._maybe_emit_user_turn_stopped`` calls
  ``push_aggregation()`` — which writes the user message into the context and
  pushes the ``LLMContextFrame`` at the LLM — and only *then* calls
  ``on_user_turn_stopped``; that event is registered without ``sync=True``, so
  it runs in a detached ``asyncio.create_task``. Registering the utterance from
  that event means live confirmations evaluate the *previous* turn's text and
  every confirmation re-proposes forever.

:class:`SessionGate` therefore sits **between the STT service and the user
aggregator** and does both jobs inside ``process_frame``. That position is an
ordering guarantee by construction, not a scheduling bet:

* ``LLMUserAggregator.process_frame`` *consumes* ``TranscriptionFrame`` (it is
  never pushed downstream), so every final transcript must traverse this
  processor before the aggregator can turn it into a context frame. Registration
  therefore always precedes the LLM seeing that text.
* The ``InterruptionFrame`` that opens a user turn is broadcast by the
  aggregator itself (``_on_user_turn_started`` -> ``broadcast_interruption``)
  and reaches this processor as the upstream twin, before any transcript for
  that turn exists. It is a ``SystemFrame``, which ``FrameProcessor``'s input
  task runs inline, ahead of the ``DataFrame`` transcripts queued behind it. So
  for any one turn: barge-in gate, then registration, then the aggregator, then
  the LLM.
* ``BotStartedSpeakingFrame``/``BotStoppedSpeakingFrame`` are pushed **both**
  directions by the output transport (``transports/base_output.py`` pushes a
  downstream frame and an upstream twin with a shared ``broadcast_sibling_id``),
  so the upstream twin reaches this processor through tts -> llm -> aggregator.

:class:`SessionWiring` holds the decision logic as plain synchronous methods so
every branch is reachable from a test without a pipeline;
:class:`SessionGate` is the thin Pipecat adapter that feeds it frames.
"""

from __future__ import annotations

from enum import StrEnum

import structlog
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.conversation.state import SessionState

logger = structlog.get_logger(__name__)


class SessionWiring:
    """Turns pipeline events into exactly one ``SessionState`` turn call each.

    Deliberately synchronous and Pipecat-free: every branch of the contract is
    reachable from a test without a pipeline.
    """

    def __init__(self, session: SessionState) -> None:
        self._session = session
        self._bot_speaking = False
        self._turn_text = ""

    @property
    def session_id(self) -> str:
        """The id of the session this wiring drives (for log context)."""
        return self._session.session_id

    @property
    def bot_speaking(self) -> bool:
        """Whether the bot is mid-utterance, i.e. whether an interruption barges in."""
        return self._bot_speaking

    @property
    def turn_text(self) -> str:
        """The transcript segments registered so far for the current user turn."""
        return self._turn_text

    def note_bot_started_speaking(self) -> None:
        """``BotStartedSpeakingFrame``: from here an interruption is a barge-in."""
        self._bot_speaking = True

    def note_bot_stopped_speaking(self) -> None:
        """``BotStoppedSpeakingFrame``: the bot has nothing left to interrupt."""
        self._bot_speaking = False

    def note_user_turn_started(self) -> None:
        """A new user turn is starting: the transcript accumulator starts empty."""
        self._turn_text = ""

    def handle_interruption(self) -> bool:
        """An ``InterruptionFrame`` was seen. Returns whether it was a barge-in.

        A barge-in invalidates the pending confirmation and keeps every
        collected field (T3). An interruption raised while the bot is silent is
        just the normal start of a user turn and must NOT touch the
        confirmation — the caller's "yes" arrives on exactly such a turn.
        """
        if not self._bot_speaking:
            logger.debug("INTERRUPTION_IGNORED_BOT_SILENT", session_id=self._session.session_id)
            return False
        # Self-disarming latch: the pipeline cancels the bot's audio as part of
        # handling this same interruption, so from here there is nothing left to
        # barge in on. Without this, the broadcast twin of one interruption (or
        # a second interruption before the next BotStartedSpeakingFrame) would
        # count as a further barge-in and bump the turn generation again.
        self._bot_speaking = False
        self._session.record_barge_in(reason="user_barge_in")
        logger.info("USER_BARGE_IN", session_id=self._session.session_id)
        return True

    def handle_user_turn_final(self, text: str | None) -> bool:
        """A final user transcript segment. Returns whether it was registered.

        Empty turns (VAD fired but STT produced nothing) are dropped: an empty
        string is not an approval, and registering it would spend a turn
        generation the confirmation machine uses to tell "said something new"
        from "has not answered yet".

        Segments are accumulated across the turn and the *whole turn so far* is
        registered each time, because STT services emit several final
        transcripts for one spoken turn and the confirmation machine has to
        judge the caller's whole sentence: "yes, that's right" split into
        "yes," and "that's right" must not be evaluated as "that's right"
        alone. :meth:`note_user_turn_started` clears the accumulator.
        """
        if not text or not text.strip():
            logger.debug("USER_TURN_EMPTY_IGNORED", session_id=self._session.session_id)
            return False
        segment = text.strip()
        self._turn_text = f"{self._turn_text} {segment}".strip() if self._turn_text else segment
        self._session.register_user_utterance(self._turn_text)
        return True


class SessionGate(FrameProcessor):
    """Feeds :class:`SessionWiring` from inside the pipeline's frame flow.

    Belongs immediately after the STT service and immediately before the user
    aggregator; the module docstring explains why that position is what makes
    the ordering a guarantee rather than a race. Every frame is passed through
    unchanged — this processor only reads.
    """

    def __init__(self, wiring: SessionWiring, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._wiring = wiring

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Run the wiring decisions for this frame, then forward it untouched."""
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._wiring.note_bot_started_speaking()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._wiring.note_bot_stopped_speaking()
        elif isinstance(frame, InterruptionFrame):
            # 1.6 opens every user turn with an interruption broadcast, so this
            # is a turn boundary first and a barge-in only if the bot was
            # speaking.
            self._wiring.note_user_turn_started()
            self._wiring.handle_interruption()
        elif isinstance(frame, VADUserStartedSpeakingFrame | UserStartedSpeakingFrame):
            # Belt and braces for a turn that starts without an interruption
            # broadcast (``enable_interruptions=False``): the accumulator must
            # never carry text across a turn boundary.
            self._wiring.note_user_turn_started()
        elif isinstance(frame, TranscriptionFrame):
            self._register_transcript(frame)

        await self.push_frame(frame, direction)

    def _register_transcript(self, frame: TranscriptionFrame) -> None:
        """THE utterance hook: one registration per final transcript segment.

        Runs before the aggregator — which consumes this frame rather than
        forwarding it — can turn the text into the context frame the LLM acts
        on, which is the whole reason this lives in a processor.
        """
        if not self._wiring.handle_user_turn_final(frame.text):
            return
        logger.info(
            "USER_TRANSCRIPT",
            session_id=self._wiring.session_id,
            chars=len(frame.text or ""),
        )


class IdleAction(StrEnum):
    """What to do when the user has gone quiet for ``idle_timeout_secs``."""

    NOTHING = "nothing"
    REPROMPT = "reprompt"
    END_CALL = "end_call"


class IdlePolicy:
    """One reprompt, then a polite goodbye and a graceful end.

    Pipecat 1.6 re-arms its idle timer every time the bot stops speaking, so a
    silent caller produces a steady stream of idle events. Counting them here
    keeps the escalation explicit: first is a nudge, second ends the call, and
    anything after that is a no-op rather than a loop of goodbyes.
    """

    def __init__(self, *, reprompt: str, goodbye: str) -> None:
        self.reprompt = reprompt
        self.goodbye = goodbye
        self._idle_count = 0

    @property
    def idle_count(self) -> int:
        return self._idle_count

    def note_user_turn_started(self) -> None:
        """The caller spoke: the escalation starts over."""
        self._idle_count = 0

    def next_action(self) -> IdleAction:
        """Consume one idle event and say what the pipeline should do."""
        self._idle_count += 1
        if self._idle_count == 1:
            return IdleAction.REPROMPT
        if self._idle_count == 2:
            return IdleAction.END_CALL
        return IdleAction.NOTHING


__all__ = [
    "IdleAction",
    "IdlePolicy",
    "SessionGate",
    "SessionWiring",
]
