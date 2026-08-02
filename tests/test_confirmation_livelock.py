"""The overlapping-approval livelock, found by live voice on 2026-08-02.

Beat 3 of ``docs/DEMO_SCRIPT.md`` never completed in a real browser call: the
agent read the reservation details back, the caller said "yes" *while the tail
of that sentence was still playing*, and the agent read the same details back
again — forever.

Every guard behaved as designed; the composition failed. In natural speech the
caller answers before the bot has finished, so the turn opens with an
``InterruptionFrame`` while ``BotStartedSpeakingFrame`` is still in effect.
``SessionGate`` correctly reads that as a barge-in, ``record_barge_in``
correctly invalidated the PROPOSED confirmation, and the caller's "yes" then
arrived against a pending operation that no longer existed — so the tool
re-proposed, the bot read back again, and the caller answered early again.

These tests run the real pipeline (``conftest.run_pipeline``, same style as
``test_pipeline_ordering``) and assert the only thing that matters to the
caller: whether the booking they approved actually got made. The safety
invariant is asserted alongside it, because the fix must not buy the happy path
with a confirmation the caller never heard:

* readback played out, caller answers over the tail -> the "yes" executes;
* caller cuts in before any of the readback reached them -> unchanged, the
  confirmation dies and the tool re-proposes;
* caller cuts in after the readback but *corrects* something -> the lexicon
  still invalidates, nothing is booked;
* speech authored before the tool proposed anything delivers nothing, no matter
  when its audio finishes;
* a segment carrying none of the readback's details delivers nothing either,
  however completely it plays out.

The last two were the re-review's MUST-FIX 2 and 1: the first version of this
mechanism failed both, and each failure ends with a mutation the caller never
approved.

The mechanism under test is the pair of taps around the output transport
(``SpeechOriginGate`` above it, ``BotSpeechGate`` below it) plus the content test
in :mod:`voice_agent.conversation.readback`. Here the taps sit on either side of
nothing, because the harness plays the transport's part by queueing the frames
itself; ``session_wiring``'s docstring carries the 1.6-source argument for what
the real position does and does not prove, and ``test_greeting`` measures the
part of it that differs between TTS providers.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from conftest import Step, run_pipeline
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from voice_agent.conversation.state import MAX_FULL_READBACKS, SessionState, new_session
from voice_agent.conversation.tools import (
    ToolStatus,
    handle_cancel_reservation,
    handle_create_reservation,
    handle_find_reservation,
)
from voice_agent.pipeline.session_wiring import (
    BotSpeechGate,
    SessionGate,
    SessionWiring,
    SpeechOriginGate,
)
from voice_agent.reservations.client import ReservationApiClient

pytestmark = pytest.mark.integration

FRIDAY = "2026-08-14"
CALLER_PHONE = "+13105550123"

TURN_STOP_TIMEOUT = 0.05

#: How the output transport broadcasts bot-speaking state to anything above it.
UP = FrameDirection.UPSTREAM

#: What the bot actually said, as one played-out TTS segment. The content is
#: irrelevant to the mechanism (the agent says "seven thirty", the readback
#: holds "19:30"); what matters is that a whole segment of the readback turn
#: reached the caller's ear before they answered.
READBACK_SPEECH = (
    "That's a table for two under Jordan Lee, Friday the fourteenth of August at seven thirty."
)

#: The same turn, cut off before the time. Everything the caller has heard is
#: true and specific — the name, their phone number, the party size, the day —
#: and none of it is the one field they would have objected to. This is the
#: 2026-08-02 live turn: the agent was still working through the name and the
#: number when the caller said "yes", and the booking executed because
#: everything-but-one-field was already satisfied.
SPEECH_WITHOUT_THE_TIME = (
    "That's Jordan Lee, on three one zero, five five five, zero one two three, "
    "a table for two on Friday the fourteenth of August."
)

#: The rest of that sentence: the one decision-critical field the caller had not
#: heard yet.
SPEECH_WITH_ONLY_THE_TIME = "At seven thirty."


def _user_aggregator() -> LLMUserAggregator:
    """The user aggregator exactly as ``build_call`` configures it, minus VAD."""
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
    """The frames one spoken user turn produces, in the order the pipeline sees them.

    With ``VADUserTurnStartStrategy``'s default ``enable_interruptions=True``,
    the aggregator broadcasts an ``InterruptionFrame`` when this turn opens —
    which is exactly the frame the bug rides in on.
    """
    return [
        Step(VADUserStartedSpeakingFrame()),
        Step(
            TranscriptionFrame(
                text=text, user_id="caller", timestamp=str(time.time()), finalized=True
            )
        ),
        Step(VADUserStoppedSpeakingFrame(stop_secs=0.2), settle=0.4),
    ]


def _readback_authored() -> Step:
    """The frame that opens the bot turn the readback is written into.

    ``SpeechOriginGate`` stamps everything that turn goes on to say with whatever
    was pending at this instant. That is what makes the stamp a fact about when
    the sentence was *written* rather than about when its audio finished
    draining, and the TTS service forwards this frame immediately instead of
    queueing it behind the audio, so the instant is real.
    """
    return Step(LLMFullResponseStartFrame())


def _played_segment(text: str = READBACK_SPEECH) -> Step:
    """One TTS text segment, synthesized and then played out to the caller.

    In the real pipeline the two halves of that sentence happen at two different
    processors, either side of ``transport.output()``:
    ``BaseOutputTransport._handle_frame`` puts a non-timed frame on the same
    queue as the audio (``MediaSender.handle_sync_frame``) and
    ``MediaSender._audio_task_handler`` pushes it downstream only once the audio
    queued ahead of it has been written. Here the frame simply traverses both
    taps in order, which is the same sequence with the wait removed.
    """
    return Step(TTSTextFrame(text, aggregated_by="sentence"))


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


def _create_args() -> dict[str, Any]:
    return {
        "name": "Jordan Lee",
        "phone": "310-555-0123",
        "date": FRIDAY,
        "time": "19:30",
        "party_size": 2,
    }


async def _propose_a_booking(
    session: SessionState, api_client: ReservationApiClient
) -> dict[str, Any]:
    """Get the session to a PROPOSED create: the readback has just been handed to the LLM."""
    args = _create_args()
    first = await handle_create_reservation(session, api_client, args)
    assert first.status is ToolStatus.NEEDS_CONFIRMATION
    assert session.pending is not None
    return args


def _pipeline(wiring: SessionWiring) -> list[FrameProcessor]:
    """Every adapter ``build_call`` places, in its order, minus the services between them."""
    return [
        SessionGate(wiring),
        _user_aggregator(),
        SpeechOriginGate(wiring),
        BotSpeechGate(wiring),
    ]


async def test_a_yes_over_the_tail_of_a_delivered_readback_still_books(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The live bug, end to end: the caller answers early and the booking happens.

    Before the fix this failed on the last assertion — the tool re-proposed the
    identical readback instead of executing it, which is the livelock the caller
    sat through.
    """
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            # The readback turn is written, with the operation pending.
            _readback_authored(),
            # The output transport starts playing it. Queued upstream, the way
            # the transport's broadcast reaches a processor sitting above it.
            Step(BotStartedSpeakingFrame(), UP),
            # The whole details sentence reaches the caller.
            _played_segment(),
            # ...and they answer over the trailing "shall I book that?".
            *_spoken_turn("yes"),
        ],
    )

    assert session.barge_ins == 1, "the overlap must still be seen as a barge-in"
    assert session.utterances == ["yes"]
    assert session.draft.name == "Jordan Lee"
    assert session.pending is not None and session.pending.readback_delivered

    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.OK, (
        "the caller's 'yes' was thrown away and the identical readback re-proposed: "
        "this is the confirmation livelock from the 2026-08-02 live call"
    )
    found = await api_client.search(phone=CALLER_PHONE)
    assert [(r.date, r.time, r.party_size) for r in found.results] == [(FRIDAY, "19:30", 2)]


async def test_a_barge_in_before_the_readback_reached_the_caller_still_invalidates(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The invariant the fix must not spend: you cannot approve what you have not heard.

    Same frames as above minus the played-out segment — the caller cut in before
    any of the details left the transport, so the confirmation dies and the tool
    asks again.
    """
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            _readback_authored(),
            Step(BotStartedSpeakingFrame(), UP),
            *_spoken_turn("yes"),
        ],
    )

    assert session.barge_ins == 1
    assert session.pending is None, "nothing was heard, so nothing may stand approved"

    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == []


async def test_a_correction_over_a_delivered_readback_still_invalidates(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """Surviving the barge-in is not approval: the lexicon still gets the last word."""
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            _readback_authored(),
            Step(BotStartedSpeakingFrame(), UP),
            _played_segment(),
            *_spoken_turn("yes but make it four"),
        ],
    )

    assert session.pending is not None, "a delivered readback survives the overlap itself"

    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.CORRECTION_APPLIED
    assert session.pending is None
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == []


async def test_a_rejection_over_a_delivered_readback_books_nothing(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The other half of the last-word rule: a plain "no" over the tail declines."""
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            _readback_authored(),
            Step(BotStartedSpeakingFrame(), UP),
            _played_segment(),
            *_spoken_turn("no"),
        ],
    )

    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.OK
    assert result.payload == {"executed": False, "declined": True}
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == []


async def test_speech_synthesized_before_the_proposal_does_not_deliver_the_readback(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """Delivery is per pending operation, not "the bot said something at some point".

    A filler line whose audio is still draining when the tool proposes must not
    leave the next readback pre-approved. That is what the origin stamp is for:
    the segment is tagged with the confirmation standing when it was
    *synthesized*, so it is worthless however late it finishes playing.
    """
    wiring = SessionWiring(session)
    filler = TTSTextFrame("Let me check that for you.", aggregated_by="sentence")

    # Synthesized before anything was pending: the stamp happens above the
    # transport, so only SpeechOriginGate sees this frame for now.
    await run_pipeline([SpeechOriginGate(wiring)], [Step(filler)])

    args = await _propose_a_booking(session, api_client)
    assert session.pending is not None
    assert session.pending.readback_delivered is False

    # Its audio only finishes draining now, after the proposal, so the same
    # frame reaches the delivery tap below the transport — carrying the stamp it
    # was given when it was made, not the one it would get today.
    await run_pipeline(
        [SessionGate(wiring), _user_aggregator(), BotSpeechGate(wiring)],
        [Step(BotStartedSpeakingFrame(), UP), Step(filler), *_spoken_turn("yes")],
    )

    assert session.pending is None
    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == []


# --- what "delivered" has to mean (re-review MUST-FIX 1 and 2) ----------------
#
# Two independent reviewers found the same pair of holes in the first version of
# this mechanism, and both of them end with a mutation the caller never approved:
#
# 1. *Any* played-out segment of the readback turn armed the confirmation, so a
#    content-free opener ("Great.") marked the whole readback delivered before a
#    single detail had been spoken.
# 2. The origin was read off ``session.pending`` when the frame *emerged* from
#    TTS, so speech authored before the proposal — a filler, a greeting, a
#    retried request — was stamped as the readback of an operation that did not
#    exist when it was written.
#
# The tests below are written from the caller's side of both: the words they
# actually heard, and whether a booking happened.


async def test_a_content_free_opening_sentence_does_not_deliver_the_readback(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """MUST-FIX 1: "Great." is not the readback, however completely it plays out.

    The prompt tells the agent to lead with the details, but the prompt is
    guidance and this is the safety core. If one arbitrary segment can arm the
    confirmation, a caller who cuts in after the opener — before the date, the
    time or the party size has been said — books a table they never heard.
    """
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            # The readback turn is authored now, with the operation pending.
            Step(LLMFullResponseStartFrame()),
            Step(BotStartedSpeakingFrame(), UP),
            # ...but the only thing that reaches the caller is the throat-clearing.
            Step(TTSTextFrame("Great.", aggregated_by="sentence")),
            # They answer over the details they have not heard yet.
            *_spoken_turn("yes"),
        ],
    )

    assert session.pending is None, (
        "a segment carrying none of the readback marked the whole readback delivered, "
        "so a barge-in before the details reached the caller left the confirmation standing"
    )
    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == []


async def test_the_details_still_deliver_when_they_are_spoken_after_an_opener(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The other side of MUST-FIX 1: an opener delays delivery, it does not block it.

    Same turn as above, except the agent goes on to say the details. The caller
    has now heard them, so answering over the tail must still book — otherwise
    the fix has bought safety back by re-creating the 2026-08-02 livelock.
    """
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            Step(LLMFullResponseStartFrame()),
            Step(BotStartedSpeakingFrame(), UP),
            Step(TTSTextFrame("Great.", aggregated_by="sentence")),
            _played_segment(),
            *_spoken_turn("yes"),
        ],
    )

    assert session.pending is not None and session.pending.readback_delivered
    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.OK
    found = await api_client.search(phone=CALLER_PHONE)
    assert [(r.date, r.time, r.party_size) for r in found.results] == [(FRIDAY, "19:30", 2)]


# --- delivery must cover the decision-critical fields (2026-08-02, both reviewers) ---
#
# The rule above was "all but one of the readback's fields, minimum two". Both
# reviewers rejected it independently and for the same reason: the omitted field
# may be exactly the one the caller would have rejected. On the live call the
# agent was still saying the name and the phone number when the caller cut in
# with "yes", and everything-but-the-time was enough to execute. Nothing about
# that turn tells the caller what time they just booked.


async def test_a_yes_before_the_time_was_spoken_books_nothing(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The safety item: you cannot approve a slot you have never heard.

    Every field of this readback except the time has played out — three of the
    four the old rule counted, which is what made it "delivered". The caller
    answers over what they assume is the tail, and the one thing they were never
    told is the one thing a reservation is *for*.
    """
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            _readback_authored(),
            Step(BotStartedSpeakingFrame(), UP),
            _played_segment(SPEECH_WITHOUT_THE_TIME),
            *_spoken_turn("yes"),
        ],
    )

    assert session.pending is None, (
        "the time had not been spoken, so the caller cut in before the details they "
        "were agreeing to reached them: that confirmation must not survive the barge-in"
    )
    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == [], "a booking was made at a time the caller never heard"


async def test_the_same_call_books_once_the_time_has_played_too(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The other half: the bar is cleared the moment the last critical field lands.

    Same turn as above, uninterrupted for one more segment. Requiring every
    decision-critical field must not buy safety by re-creating the 2026-08-02
    livelock — approval becomes valid as soon as the critical content has played,
    and the caller may still answer over the trailing words.
    """
    args = await _propose_a_booking(session, api_client)
    wiring = SessionWiring(session)

    await run_pipeline(
        _pipeline(wiring),
        [
            _readback_authored(),
            Step(BotStartedSpeakingFrame(), UP),
            _played_segment(SPEECH_WITHOUT_THE_TIME),
            _played_segment(SPEECH_WITH_ONLY_THE_TIME),
            *_spoken_turn("yes"),
        ],
    )

    assert session.pending is not None and session.pending.readback_delivered
    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.OK
    found = await api_client.search(phone=CALLER_PHONE)
    assert [(r.date, r.time, r.party_size) for r in found.results] == [(FRIDAY, "19:30", 2)]


async def test_an_impatient_caller_gets_a_bounded_retry_not_a_livelock(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """Both reviewers raised this and both concluded it is acceptable — so assert it.

    A caller who keeps cutting in before the time lands keeps invalidating the
    confirmation, which is the shape of the original livelock. It terminates for
    two independent reasons, and this test walks through both: the 2-strike valve
    converts the third proposal into one short closed question rather than the
    paragraph again, and approval becomes valid the instant the critical content
    has played — so the loop ends on the first turn the caller lets run that far.
    """
    args = await _propose_a_booking(session, api_client)
    assert session.readback_repeats == 1
    wiring = SessionWiring(session)

    # Two early cut-ins, each before the time is spoken. Each one costs a turn
    # and re-proposes the same details in full.
    for expected_repeats in (2, 3):
        await run_pipeline(
            _pipeline(wiring),
            [
                _readback_authored(),
                Step(BotStartedSpeakingFrame(), UP),
                _played_segment(SPEECH_WITHOUT_THE_TIME),
                *_spoken_turn("yes"),
            ],
        )
        assert session.pending is None
        result = await handle_create_reservation(session, api_client, args)
        assert result.status is ToolStatus.NEEDS_CONFIRMATION
        assert session.readback_repeats == expected_repeats
        assert (await api_client.search(phone=CALLER_PHONE)).results == []

    # The third readback is the short closed question, not the details again.
    assert result.payload["ask_closed_question"] is True
    assert result.payload["closed_question"] == "Shall I book it — yes or no?"
    assert "Do NOT read them again" in result.message

    # ...and once the caller does hear the whole critical content, their approval
    # over the tail executes. The retry was bounded, not a loop.
    await run_pipeline(
        _pipeline(wiring),
        [
            _readback_authored(),
            Step(BotStartedSpeakingFrame(), UP),
            _played_segment(),
            *_spoken_turn("yes"),
        ],
    )

    assert session.pending is not None and session.pending.readback_delivered
    executed = await handle_create_reservation(session, api_client, args)
    assert executed.status is ToolStatus.OK
    found = await api_client.search(phone=CALLER_PHONE)
    assert [(r.date, r.time, r.party_size) for r in found.results] == [(FRIDAY, "19:30", 2)]


async def test_speech_authored_before_the_proposal_cannot_deliver_a_later_readback(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """MUST-FIX 2: the stamp is a fact about authorship, not about emergence.

    The turn below is written while nothing is pending. Only afterwards does the
    tool propose, and only then does the sentence emerge from TTS. Reading
    ``session.pending`` at that point stamps it as the new operation's readback
    — which is how a filler, a greeting or a retried TTS request pre-approves a
    booking the caller has not heard a word of.

    The words are deliberately the readback's own: content alone must not be
    enough, or a repeat of an earlier turn would still deliver.
    """
    wiring = SessionWiring(session)

    # Authored with nothing pending.
    await run_pipeline([SpeechOriginGate(wiring)], [Step(LLMFullResponseStartFrame())])

    args = await _propose_a_booking(session, api_client)
    assert session.pending is not None

    # ...and only now does its audio finish draining, after the proposal.
    await run_pipeline(
        _pipeline(wiring),
        [Step(BotStartedSpeakingFrame(), UP), _played_segment(), *_spoken_turn("yes")],
    )

    assert session.pending is None, (
        "speech authored before the proposal was stamped with the operation pending when "
        "it emerged, so it delivered a readback that did not exist when it was written"
    )
    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == []


async def test_a_repeated_readback_switches_to_a_short_closed_question(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The anti-livelock valve: the same details never go out a third time.

    Belt to the fix's braces. Whatever else goes wrong — a delivery the pipeline
    never observes, an STT transcript the lexicon cannot read as a yes — the
    caller must not sit through the same paragraph forever, which is the symptom
    they actually reported.
    """
    args = await _propose_a_booking(session, api_client)
    assert session.readback_repeats == 1

    for expected in range(2, MAX_FULL_READBACKS + 1):
        session.invalidate_pending("test_barge_in")
        result = await handle_create_reservation(session, api_client, args)
        assert result.status is ToolStatus.NEEDS_CONFIRMATION
        assert session.readback_repeats == expected
        assert "ask_closed_question" not in result.payload

    session.invalidate_pending("test_barge_in")
    result = await handle_create_reservation(session, api_client, args)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    assert result.payload["ask_closed_question"] is True
    assert "yes or no?" in result.message
    assert "Do NOT read them again" in result.message
    found = await api_client.search(phone=CALLER_PHONE)
    assert found.results == []


async def test_correcting_a_detail_restarts_the_readback_count(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The valve counts *the same* details, so a corrected booking gets read out in full."""
    args = await _propose_a_booking(session, api_client)
    for _ in range(MAX_FULL_READBACKS + 2):
        session.invalidate_pending("test_barge_in")
        await handle_create_reservation(session, api_client, args)
    assert session.readback_repeats > MAX_FULL_READBACKS

    corrected = {**args, "party_size": 4}
    result = await handle_create_reservation(session, api_client, corrected)
    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    assert session.readback_repeats == 1
    assert "ask_closed_question" not in result.payload


# --- an unclear answer asks, it does not re-read ------------------------------
#
# The valve above only opens after MAX_FULL_READBACKS, which means the *first*
# answer the lexicon could not read as a yes still bought the caller the whole
# paragraph again. On the 2026-08-02 call that is what "it asked me twice" was.
# An UNCLEAR verdict now goes straight to one short closed question; the full
# readback is kept for the first proposal and for any change to the details.


async def test_an_unclear_answer_asks_a_closed_question_on_the_first_try(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    args = await _propose_a_booking(session, api_client)
    assert session.readback_repeats == 1

    # "No notes." is the live CP5 T1 utterance: not a yes, not a refusal.
    session.register_user_utterance("No notes.")
    result = await handle_create_reservation(session, api_client, args)

    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    assert result.payload["unclear"] is True
    assert result.payload["ask_closed_question"] is True
    assert result.payload["closed_question"] == "Shall I book it — yes or no?"
    assert "Do NOT read them again" in result.message
    # ...and this is the *first* unclear answer, so it is not the valve opening.
    assert session.readback_repeats <= MAX_FULL_READBACKS
    # Nothing was booked, and the readback is still standing to be approved.
    assert session.pending is not None
    assert (await api_client.search(phone=CALLER_PHONE)).results == []


async def test_the_closed_question_names_the_operation(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """ "Shall I cancel it" for a cancel, not "shall I book it"."""
    found = await handle_find_reservation(session, api_client, {"phone": "(310) 555-0147"})
    assert found.status is ToolStatus.OK
    proposal = await handle_cancel_reservation(session, api_client, {})
    assert proposal.status is ToolStatus.NEEDS_CONFIRMATION
    assert "ask_closed_question" not in proposal.payload, "the first proposal reads it in full"

    session.register_user_utterance("what's the parking situation")
    result = await handle_cancel_reservation(session, api_client, {})

    assert result.payload["ask_closed_question"] is True
    assert result.payload["closed_question"] == "Shall I cancel it — yes or no?"
    still_live = await api_client.search(confirmation_code="LUMA-4821")
    assert still_live.results[0].status == "confirmed"


async def test_a_caller_question_is_answered_before_the_closed_question_is_asked(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """ "Not a yes" is two different conversations, and only one of them is a non-answer.

    A caller who asks something fair — "is that the window table?" — got the same
    "Shall I book it — yes or no?" as a caller who mumbled, on every turn, for as
    long as they kept asking. The confirmation protocol is unchanged (nothing
    executes without a yes); what changes is that the agent is told to answer
    first.
    """
    args = await _propose_a_booking(session, api_client)

    session.register_user_utterance("Is that the window table?")
    result = await handle_create_reservation(session, api_client, args)

    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    assert result.payload["caller_asked_question"] is True
    assert result.payload["answer_question_first"] is True
    # ...and the closed question still follows it, rather than replacing it.
    assert result.payload["ask_closed_question"] is True
    assert result.payload["closed_question"] == "Shall I book it — yes or no?"
    assert "Answer it first" in result.message
    assert session.pending is not None
    assert (await api_client.search(phone=CALLER_PHONE)).results == []


async def test_a_non_answer_that_is_not_a_question_still_just_asks(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The other branch, kept distinct: "no notes" has nothing to answer."""
    args = await _propose_a_booking(session, api_client)

    session.register_user_utterance("No notes.")
    result = await handle_create_reservation(session, api_client, args)

    assert "caller_asked_question" not in result.payload
    assert "Do NOT read them again" in result.message


async def test_a_changed_detail_goes_back_to_the_full_readback(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The closed question is for details already heard; new details get read out."""
    args = await _propose_a_booking(session, api_client)
    session.register_user_utterance("No notes.")
    unclear = await handle_create_reservation(session, api_client, args)
    assert unclear.payload["ask_closed_question"] is True

    corrected = {**args, "party_size": 4}
    result = await handle_create_reservation(session, api_client, corrected)

    assert result.status is ToolStatus.NEEDS_CONFIRMATION
    assert "ask_closed_question" not in result.payload
    assert result.payload["readback"]["party_size"] == 4
    assert session.readback_repeats == 1


async def test_a_yes_after_the_closed_question_still_books(
    session: _CountingSession, api_client: ReservationApiClient
) -> None:
    """The short question is a shortcut through the loop, not a dead end."""
    args = await _propose_a_booking(session, api_client)
    session.register_user_utterance("No notes.")
    assert (await handle_create_reservation(session, api_client, args)).payload["unclear"] is True

    session.register_user_utterance("yes")
    result = await handle_create_reservation(session, api_client, args)

    assert result.status is ToolStatus.OK
    found = await api_client.search(phone=CALLER_PHONE)
    assert [(r.date, r.time, r.party_size) for r in found.results] == [(FRIDAY, "19:30", 2)]
