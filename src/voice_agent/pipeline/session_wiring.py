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

Readback delivery (the 2026-08-02 livelock fix, re-reviewed)
-----------------------------------------------------------

A barge-in may only throw away a confirmation the caller has not heard. Deciding
that needs one fact the session cannot see for itself: **have the readback's own
details been played out to the caller?** Three things have to be true, and they
are observable at three different points, so the mechanism is a pair of taps
around the output transport plus a content test in the safety core:

* :class:`SpeechOriginGate` sits between the TTS service and
  ``transport.output()`` and stamps every ``TTSTextFrame`` with the
  ``readback_id`` of the operation that was pending **when that speech was
  authored** — not when the frame emerges. Authorship is observable exactly
  once per bot turn, as the ``LLMFullResponseStartFrame`` that opens it: the TTS
  service pushes that frame straight through on arrival
  (``services/tts_service.py``: ``LLMFullResponseStartFrame`` -> ``push_frame``,
  not the serialization queue), while everything it will later *say* is held
  behind the audio context. So a filler, a greeting or a retried request written
  before the tool proposed anything carries the id it was written under —
  ``None`` — however long its audio keeps draining afterwards. Reading
  ``session.pending`` at emergence instead was the second MUST-FIX of the
  re-review, and the reason ``TTSSpeakFrame`` speech (the connect greeting, the
  idle reprompt, the goodbye) cannot deliver anything: it opens no LLM response,
  so there is nothing to stamp it with.
* The stamp is frozen per TTS ``context_id`` — one per bot utterance
  (``create_context_id``/``_turn_context_id``) — so every sentence of a turn
  carries the id its turn was authored under even if the next turn starts while
  its audio is still draining.
* :class:`BotSpeechGate` sits immediately after ``transport.output()`` and hands
  each played-out segment's *text* and stamp to
  :meth:`~voice_agent.conversation.state.SessionState.mark_readback_delivered`,
  which accumulates the words and asks
  :func:`~voice_agent.conversation.readback.readback_reached_caller` whether they
  carry the details. One arbitrary segment is not enough — a turn that opens
  "Great." has delivered nothing, which was the first MUST-FIX of the re-review;
  the same turn is delivered once the sentence naming the date, the time and the
  party size has played.

What that last position does and does not prove, verified in the installed
pipecat-ai 1.6.0:

* ``BaseOutputTransport._handle_frame`` routes a frame with no ``pts`` to
  ``MediaSender.handle_sync_frame``, which puts it on the *same* ``_audio_queue``
  as the audio. ``MediaSender._audio_task_handler`` drains that queue in order,
  writes each audio chunk to the transport, and only then pushes the frame
  downstream. A ``TTSTextFrame`` arriving below the transport therefore means
  every audio chunk **queued ahead of it** has been written out.
* ``MediaSender.handle_interruptions`` cancels and recreates the audio task (or
  resets the queue), discarding whatever was still queued. Speech the caller
  interrupted before it played is dropped there and never reaches
  :class:`BotSpeechGate` — that half of the invariant holds by construction
  rather than by a comparison we have to get right.
* **How much audio is queued ahead of it depends on the TTS transport, and the
  two production services are the weak case.** Both leave
  ``push_text_frames=True`` (``services/tts_service.py`` default), so
  ``_push_tts_frames`` appends the ``TTSTextFrame`` to the audio context once
  ``tts_process_generator`` returns. For an HTTP-style service that is after
  every audio frame has been yielded, so the text really is behind its audio.
  ``DeepgramTTSService`` and ``SarvamTTSService`` are websocket services whose
  ``run_tts`` sends the request and ``yield None`` (audio arrives later on a
  receive task), so the same append puts the text frame **in front of** the audio
  it describes. ``tests/test_greeting.py`` measures both orderings on a real
  pipeline rather than leaving this as an argument.

``BotStoppedSpeakingFrame`` was the obvious alternative and does not work: it
fires at the end of the whole bot turn, and the bug *is* the caller answering
before the turn ends. Requiring the turn's *final* segment, or its
``TTSStoppedFrame`` (the one marker that is behind the audio on every path),
fails for exactly the same reason. Matching the spoken words against the raw
readback values does not work either — the agent is instructed to say "seven
thirty" for ``19:30`` and "Friday the fourteenth" for ``2026-08-14`` — which is
why :mod:`voice_agent.conversation.readback` generates the spoken forms of those
values and looks for those instead.

Residual, deliberately left and recorded in ADR §6 and EVALUATION_RESULTS.md:
**delivery is proven to synthesis and to the transport, not to the caller's
ear.** Two windows stack. Below the transport proves a server-side write, not
browser playout, and client buffering makes that window one output buffer wide;
on the websocket TTS path the text frame precedes its own audio, which widens it
to roughly one utterance. What survives both is the part the re-review's
MUST-FIXes were about: the details were *authored while this exact operation was
pending* and were actually sent for synthesis, which is what the origin stamp and
the content check establish. Closing the rest needs a playout acknowledgement
from the client, and this demo's plain-WebRTC page has no data channel to send
one on. The anti-livelock valve in
:class:`~voice_agent.conversation.state.SessionState` covers the opposite corner
(a readback whose delivery is never observed).

:class:`SessionWiring` holds the decision logic as plain synchronous methods so
every branch is reachable from a test without a pipeline;
:class:`SessionGate`, :class:`SpeechOriginGate` and :class:`BotSpeechGate` are
the thin Pipecat adapters that feed it frames.
"""

from __future__ import annotations

from enum import StrEnum

import structlog
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.conversation.state import SessionState

logger = structlog.get_logger(__name__)

#: Where :class:`SpeechOriginGate` records, on a speech frame, the ``readback_id``
#: of the confirmation that was pending when that speech was *authored*.
#: Namespaced because ``Frame.metadata`` is shared with everything else in the
#: pipeline.
SPEECH_ORIGIN_KEY = "voice_agent.readback_origin"

#: How many TTS contexts keep an origin binding. The output transport plays
#: contexts in order, so a handful is already more than can be in flight; the cap
#: only exists so a long call cannot grow the mapping without bound.
MAX_TRACKED_SPEECH_CONTEXTS = 8


class SessionWiring:
    """Turns pipeline events into exactly one ``SessionState`` turn call each.

    Deliberately synchronous and Pipecat-free: every branch of the contract is
    reachable from a test without a pipeline.
    """

    def __init__(self, session: SessionState) -> None:
        self._session = session
        self._bot_speaking = False
        self._turn_text = ""
        #: The readback id the bot turn currently being written inherits, set at
        #: its ``LLMFullResponseStartFrame``. ``None`` means nothing was pending
        #: when the agent started composing, so nothing it says in that turn can
        #: deliver a readback.
        self._authored_readback_id: str | None = None
        #: TTS ``context_id`` -> the id that context's turn was authored under.
        #: Bounded: the transport plays contexts in order, so anything older than
        #: the last few is finished and unreachable.
        self._speech_origins: dict[str, str | None] = {}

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

    def note_utterance_authored(self) -> str | None:
        """A bot turn has started being written. Returns the readback id it inherits.

        Called for the ``LLMFullResponseStartFrame`` that opens each LLM turn —
        the one point in the pipeline where "when was this said?" is still the
        current moment (see the module docstring). Everything the turn goes on to
        say is stamped with the answer captured here, so a turn written before
        the tool proposed anything can never be read as that proposal's readback.
        """
        pending = self._session.pending
        self._authored_readback_id = pending.readback_id if pending is not None else None
        return self._authored_readback_id

    def origin_of_speech(self, context_id: str | None) -> str | None:
        """The readback id a spoken segment belongs to, frozen per TTS context.

        Pipecat gives every bot utterance one ``context_id``, so binding on first
        sight and reusing the binding keeps a turn's later sentences on the id its
        turn was authored under even if the next turn has started meanwhile.
        Segments with no context fall back to the id authored most recently.
        """
        if context_id is None:
            return self._authored_readback_id
        if context_id not in self._speech_origins:
            if len(self._speech_origins) >= MAX_TRACKED_SPEECH_CONTEXTS:
                self._speech_origins.pop(next(iter(self._speech_origins)))
            self._speech_origins[context_id] = self._authored_readback_id
        return self._speech_origins[context_id]

    def note_speech_interrupted(self) -> None:
        """Bot speech was cancelled: drop the bindings and the authorship cursor.

        Whatever was queued below has been discarded by the transport, and the
        next thing the agent says will open its own LLM response. Leaving the
        cursor set would let a ``TTSSpeakFrame`` queued after the interruption
        inherit an id it was never written under.
        """
        self._speech_origins.clear()
        self._authored_readback_id = None

    def note_speech_delivered(self, origin: str | None, text: str) -> bool:
        """A synthesized segment finished playing. Returns whether it completed a readback.

        ``origin`` is the id :meth:`origin_of_speech` gave this segment. Speech
        authored before any proposal carries ``None`` and delivers nothing; the
        session checks the id against the standing proposal and the *words*
        against that proposal's own details before anything counts.
        """
        if origin is None:
            return False
        return self._session.mark_readback_delivered(origin, text)

    def handle_interruption(self) -> bool:
        """An ``InterruptionFrame`` was seen. Returns whether it was a barge-in.

        A barge-in keeps every collected field (T3) and invalidates the pending
        confirmation only if its readback never reached the caller; see
        :meth:`~voice_agent.conversation.state.SessionState.record_barge_in`. An
        interruption raised while the bot is silent is just the normal start of a
        user turn and must NOT touch the confirmation — the caller's "yes"
        arrives on exactly such a turn.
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


class SpeechOriginGate(FrameProcessor):
    """Stamps bot speech with the readback that was pending when it was *written*.

    Belongs between the TTS service and ``transport.output()``, and does two
    things there that cannot be done anywhere else:

    * ``LLMFullResponseStartFrame`` arrives here at the moment the LLM turn
      begins, because the TTS service forwards it immediately rather than
      queueing it behind the audio it is about to synthesize. That is the
      authorship instant, and it is what the stamp records.
    * ``TTSTextFrame`` arrives here in playout order, already too late to ask
      "when was this said?" — so it is stamped from the record above, keyed by
      its TTS ``context_id``, never from current session state.

    Every frame is passed through unchanged; this processor only annotates.
    """

    def __init__(self, wiring: SessionWiring, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._wiring = wiring

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Stamp outbound speech frames, then forward them untouched."""
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._wiring.note_speech_interrupted()
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._wiring.note_utterance_authored()
        elif isinstance(frame, TTSTextFrame) and direction == FrameDirection.DOWNSTREAM:
            frame.metadata[SPEECH_ORIGIN_KEY] = self._wiring.origin_of_speech(frame.context_id)
        await self.push_frame(frame, direction)


class BotSpeechGate(FrameProcessor):
    """Marks a pending readback delivered once its details have actually played out.

    Belongs immediately after ``transport.output()``; the module docstring sets
    out why a ``TTSTextFrame`` reaching this position means the audio ahead of it
    was written to the caller, and why interrupted speech never gets here. It
    hands the session the segment's stamp *and* its text, because reaching this
    point is only half of "the caller heard the readback" — the other half is
    whether the words carry the details. Every frame is passed through unchanged.
    """

    def __init__(self, wiring: SessionWiring, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._wiring = wiring

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Record delivery for played-out speech frames, then forward them untouched."""
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, TTSTextFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._wiring.note_speech_delivered(
                frame.metadata.get(SPEECH_ORIGIN_KEY), frame.text
            )
        ):
            logger.info("READBACK_SPOKEN", session_id=self._wiring.session_id)
        await self.push_frame(frame, direction)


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
    "MAX_TRACKED_SPEECH_CONTEXTS",
    "SPEECH_ORIGIN_KEY",
    "BotSpeechGate",
    "IdleAction",
    "IdlePolicy",
    "SessionGate",
    "SessionWiring",
    "SpeechOriginGate",
]
