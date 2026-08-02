"""Connect-time behaviour: the fixed greeting goes out first, the warm-up cannot hurt.

Two things happen at ``on_client_connected`` and their relationship is the point:
the greeting is queued, and *then* a throwaway LLM request is scheduled in the
background. The warm-up exists only to move a cold-start cost off the caller's
first real turn, so every one of its failure modes has to be inert. These tests
assert the inertness directly, because a warm-up that occasionally takes a call
down with it is strictly worse than no warm-up at all:

* it must not be awaited anywhere on the connection path,
* it must not raise into it,
* it must not touch the conversation's ``LLMContext``,
* it must not outlive the call.

``_wire_events`` is called directly with recording stand-ins rather than through
``build_call``: the assertions here are about *which frame is queued, carrying
which flag, in which order relative to the warm-up* — statements about the
handler itself. What the pipeline then does with that frame is a different claim
and is proved on a real pipeline in ``test_greeting``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import structlog
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from structlog.testing import capture_logs

from voice_agent.conversation.state import new_session
from voice_agent.pipeline import builder
from voice_agent.pipeline import warm_start as warm_start_module
from voice_agent.pipeline.builder import VoiceCall
from voice_agent.pipeline.prompt import build_greeting
from voice_agent.pipeline.session_wiring import IdlePolicy
from voice_agent.pipeline.warm_start import WARM_START_MAX_TOKENS, WarmStart

pytestmark = pytest.mark.unit

SESSION_ID = "warm-start-test"


class _FakeLLM:
    """Records what ``run_inference`` was asked for; optionally fails or blocks."""

    def __init__(self, *, error: Exception | None = None, block: bool = False) -> None:
        self.calls: list[tuple[LLMContext, int | None]] = []
        self._error = error
        self._block = block
        self.started = asyncio.Event()

    async def run_inference(
        self, context: LLMContext, max_tokens: int | None = None, **_kwargs: object
    ) -> str | None:
        self.calls.append((context, max_tokens))
        self.started.set()
        if self._error is not None:
            raise self._error
        if self._block:
            await asyncio.Event().wait()  # never completes; only cancellation ends this
        return "ok"


def _warm_start(llm: object, *, enabled: bool = True) -> WarmStart:
    return WarmStart(llm, session_id=SESSION_ID, enabled=enabled)  # type: ignore[arg-type]


def _warm_start_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event.get("event") == "WARM_START"]


@contextmanager
def _captured_logs(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """``capture_logs``, made robust against the app's own logging configuration.

    ``capture_logs`` swaps structlog's *processors* and nothing else, which is not
    enough here once any earlier test in the session has run
    :func:`~voice_agent.core.logging_setup.configure_logging`:

    * that installs a ``make_filtering_bound_logger(WARNING)`` wrapper (the test
      env sets ``LOG_LEVEL=WARNING``), and a filtering bound logger drops
      ``.info()`` before any processor — capturing or not — ever runs;
    * it also sets ``cache_logger_on_first_use=True``, and a cached logger keeps
      the chain it was built with, so replacing this module's logger inside the
      capture is what makes the swap take effect.

    Without both, this test passes alone and silently records nothing in a full
    run — which is the worst of both worlds, since the assertion it drops is the
    one about the WARM_START event existing at all.
    """
    saved = structlog.get_config()
    try:
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG),
            cache_logger_on_first_use=False,
        )
        with capture_logs() as events:
            monkeypatch.setattr(
                warm_start_module, "logger", structlog.get_logger("warm-start-test")
            )
            yield events
    finally:
        structlog.configure(**saved)


async def _let_it_finish(warm: WarmStart) -> None:
    """Yield until the warm-up has run to completion, then close it.

    Not ``await warm.aclose()`` on its own: closing immediately after
    :meth:`~voice_agent.pipeline.warm_start.WarmStart.start` would cancel the
    task before the event loop had ever scheduled it — correct behaviour for a
    caller who hangs up instantly, useless for asserting what the request was.
    """
    while warm.running:
        await asyncio.sleep(0)
    await warm.aclose()


# --- what the warm-up asks for ------------------------------------------------


async def test_the_warm_up_asks_for_one_token_and_discards_the_answer() -> None:
    llm = _FakeLLM()
    warm = _warm_start(llm)

    warm.start()
    await _let_it_finish(warm)

    assert len(llm.calls) == 1
    _context, max_tokens = llm.calls[0]
    assert max_tokens == WARM_START_MAX_TOKENS == 1


async def test_the_warm_up_never_touches_the_calls_context() -> None:
    """A shared context would put a phantom turn in front of the caller's first."""
    call_context = LLMContext(messages=[{"role": "system", "content": "the real prompt"}])
    llm = _FakeLLM()
    warm = _warm_start(llm)

    warm.start()
    await _let_it_finish(warm)

    warm_context, _ = llm.calls[0]
    assert warm_context is not call_context
    assert call_context.get_messages() == [{"role": "system", "content": "the real prompt"}]
    # And its own context is a throwaway with nothing conversational in it.
    assert [message["role"] for message in warm_context.get_messages()] == ["user"]


async def test_a_disabled_warm_up_issues_no_request_at_all() -> None:
    """The toggle exists for a key whose per-day request cap is the binding limit."""
    llm = _FakeLLM()
    warm = _warm_start(llm, enabled=False)

    warm.start()
    await asyncio.sleep(0)
    await warm.aclose()

    assert warm.enabled is False
    assert llm.calls == []


async def test_starting_twice_does_not_issue_two_requests() -> None:
    llm = _FakeLLM(block=True)
    warm = _warm_start(llm)

    warm.start()
    await llm.started.wait()
    warm.start()
    await warm.aclose()

    assert len(llm.calls) == 1


# --- it cannot hurt the call --------------------------------------------------


async def test_a_failing_warm_up_is_swallowed_and_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dead key, an exhausted quota, a DNS failure: none of these is a call failure."""
    llm = _FakeLLM(error=RuntimeError("quota exhausted"))
    warm = _warm_start(llm)

    with _captured_logs(monkeypatch) as events:
        warm.start()
        await _let_it_finish(warm)  # must not raise

    logged = _warm_start_events(events)
    assert len(logged) == 1
    assert logged[0]["success"] is False
    assert logged[0]["error_type"] == "RuntimeError"
    assert isinstance(logged[0]["elapsed_ms"], float)


async def test_a_successful_warm_up_logs_one_event_with_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _FakeLLM()
    warm = _warm_start(llm)

    with _captured_logs(monkeypatch) as events:
        warm.start()
        await _let_it_finish(warm)

    logged = _warm_start_events(events)
    assert len(logged) == 1
    assert logged[0]["success"] is True
    assert logged[0]["error_type"] is None
    assert logged[0]["elapsed_ms"] >= 0


async def test_start_returns_before_the_request_does() -> None:
    """Nothing on the connection path may wait for the warm-up."""
    llm = _FakeLLM(block=True)
    warm = _warm_start(llm)

    warm.start()

    assert llm.calls == []  # not even begun: `start` did not yield to the loop
    await llm.started.wait()
    assert warm.running is True
    await warm.aclose()


async def test_an_in_flight_warm_up_is_cancelled_cleanly_when_the_call_ends() -> None:
    llm = _FakeLLM(block=True)
    warm = _warm_start(llm)

    warm.start()
    await llm.started.wait()
    await warm.aclose()  # must not raise, must not hang

    assert warm.running is False


async def test_closing_a_warm_up_that_never_started_is_a_no_op() -> None:
    warm = _warm_start(_FakeLLM())

    await warm.aclose()
    await warm.aclose()

    assert warm.running is False


class _StubbornLLM:
    """A provider that swallows cancellation, which is the whole risk in ``aclose``.

    Every fake above unwinds the moment it is cancelled, so they can never show
    the failure the re-review named: ``aclose`` runs from ``VoiceCall.run``'s
    ``finally``, and an unbounded await there hangs the disconnect on a request
    whose answer is discarded either way.
    """

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancellations = 0

    async def run_inference(
        self, _context: LLMContext, max_tokens: int | None = None, **_kwargs: object
    ) -> str | None:
        self.started.set()
        while not self.release.is_set():
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancellations += 1
        return "far too late"


async def test_closing_does_not_wait_forever_on_a_provider_that_ignores_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(warm_start_module, "WARM_START_CLOSE_TIMEOUT_SECS", 0.05)
    llm = _StubbornLLM()
    warm = _warm_start(llm)

    warm.start()
    await llm.started.wait()
    inflight = next(
        task for task in asyncio.all_tasks() if task.get_name().startswith("warm-start-")
    )

    async with asyncio.timeout(2.0):
        await warm.aclose()  # must return, not hang

    assert llm.cancellations == 1, "the warm-up was cancelled; the provider simply ignored it"
    assert warm.running is False

    # Let the abandoned task go, so nothing outlives this test either.
    llm.release.set()
    await asyncio.wait({inflight}, timeout=1.0)


async def test_start_issues_a_new_request_once_the_previous_one_has_finished() -> None:
    """``is not None`` was the wrong guard: a *finished* task is not a running one."""
    llm = _FakeLLM()
    warm = _warm_start(llm)

    warm.start()
    while warm.running:
        await asyncio.sleep(0)

    # The first warm-up is done but has not been closed, which is exactly the
    # state a reconnect on the same session arrives in.
    warm.start()
    await _let_it_finish(warm)

    assert len(llm.calls) == 2


# --- the call closes it, however the call ends --------------------------------


class _FakeRunner:
    def __init__(self, *, error: Exception | None = None) -> None:
        self._error = error
        self.ran = False

    async def add_workers(self, *_workers: object) -> None:
        return None

    async def run(self) -> None:
        self.ran = True
        if self._error is not None:
            raise self._error


def _voice_call(runner: _FakeRunner, warm: WarmStart) -> VoiceCall:
    return VoiceCall(
        session=new_session(),
        worker=None,  # type: ignore[arg-type]
        runner=runner,  # type: ignore[arg-type]
        latency=None,  # type: ignore[arg-type]
        wiring=None,  # type: ignore[arg-type]
        warm_start=warm,
    )


async def test_a_normal_call_ending_closes_the_warm_up() -> None:
    """A bot-initiated end_call never fires ``on_client_disconnected``."""
    llm = _FakeLLM(block=True)
    warm = _warm_start(llm)
    warm.start()
    await llm.started.wait()

    await _voice_call(_FakeRunner(), warm).run()

    assert warm.running is False


async def test_a_call_that_dies_mid_run_still_closes_the_warm_up() -> None:
    llm = _FakeLLM(block=True)
    warm = _warm_start(llm)
    warm.start()
    await llm.started.wait()

    with pytest.raises(RuntimeError):
        await _voice_call(_FakeRunner(error=RuntimeError("transport died")), warm).run()

    assert warm.running is False


# --- the connect handler ------------------------------------------------------


class _Recorder:
    """Captures Pipecat ``@thing.event_handler("name")`` registrations."""

    def __init__(self) -> None:
        self.handlers: dict[str, Callable[..., Any]] = {}

    def event_handler(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def register(func: Callable[..., Any]) -> Callable[..., Any]:
            self.handlers[name] = func
            return func

        return register


class _RecordingWorker:
    """Records queued frames, and whether the warm-up was scheduled before them."""

    def __init__(self) -> None:
        self.frames: list[object] = []
        self.cancelled: list[str] = []

    async def queue_frame(self, frame: object, *_args: object) -> None:
        self.frames.append(frame)

    async def queue_frames(self, frames: list[object]) -> None:
        self.frames.extend(frames)

    async def cancel(self, reason: str = "") -> None:
        self.cancelled.append(reason)


class _OrderTrackingWarmStart(WarmStart):
    """A warm start that records how many frames were already queued when it started."""

    def __init__(self, worker: _RecordingWorker) -> None:
        super().__init__(_FakeLLM(), session_id=SESSION_ID, enabled=False)  # type: ignore[arg-type]
        self._worker = worker
        self.frames_queued_at_start: int | None = None
        self.closed = 0

    def start(self) -> None:
        self.frames_queued_at_start = len(self._worker.frames)

    async def aclose(self) -> None:
        self.closed += 1


def _wire(worker: _RecordingWorker, warm: WarmStart, greeting: str) -> _Recorder:
    transport = _Recorder()
    builder._wire_events(
        transport=transport,  # type: ignore[arg-type]
        user_aggregator=_Recorder(),  # type: ignore[arg-type]
        assistant_aggregator=_Recorder(),  # type: ignore[arg-type]
        worker=worker,  # type: ignore[arg-type]
        session=new_session(),
        idle=IdlePolicy(reprompt="r", goodbye="g"),
        greeting=greeting,
        warm_start=warm,
    )
    return transport


async def test_connecting_queues_the_greeting_as_a_context_appending_speak_frame() -> None:
    """No ``LLMRunFrame``: the opening line costs one TTS round trip, not a generation."""
    worker = _RecordingWorker()
    warm = _OrderTrackingWarmStart(worker)
    transport = _wire(worker, warm, build_greeting())

    await transport.handlers["on_client_connected"](None, None)

    assert len(worker.frames) == 1
    frame = worker.frames[0]
    assert isinstance(frame, TTSSpeakFrame)
    assert frame.text == build_greeting()
    assert frame.append_to_context is True, (
        "without this the model never learns it greeted the caller, and greets them again"
    )


async def test_the_warm_up_is_started_after_the_greeting_is_queued() -> None:
    worker = _RecordingWorker()
    warm = _OrderTrackingWarmStart(worker)
    transport = _wire(worker, warm, build_greeting())

    await transport.handlers["on_client_connected"](None, None)

    assert warm.frames_queued_at_start == 1, (
        "the warm-up was scheduled before the greeting reached the worker"
    )


async def test_disconnecting_closes_the_warm_up_before_cancelling_the_worker() -> None:
    worker = _RecordingWorker()
    warm = _OrderTrackingWarmStart(worker)
    transport = _wire(worker, warm, build_greeting())

    await transport.handlers["on_client_disconnected"](None, None)

    assert warm.closed == 1
    assert worker.cancelled == ["client_disconnected"]
