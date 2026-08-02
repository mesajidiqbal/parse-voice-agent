"""Connect-time LLM warm-up: pay the cold-start cost while the caller hears hello.

The deterministic greeting removed the LLM from the critical path at connect,
which is what made the first *real* turn the new cold turn: the caller's opening
sentence now pays the connection setup, TLS handshake and model-routing cost that
the greeting used to absorb. This module spends that cost during the ~2 seconds
the greeting is playing instead.

What it is: one fire-and-forget request for **one output token**, issued against a
throwaway context, whose answer is dropped on the floor. Nothing about the reply
matters — the point is the socket and the route, not the words.

Four properties are the whole design, and each of them is a way this could
otherwise break a call rather than help it:

* **It never touches the call's ``LLMContext``.** :meth:`_run` builds its own
  one-message :class:`~pipecat.processors.aggregators.llm_context.LLMContext` and
  never sees the conversation's. A warm-up that shared the real context would put
  a phantom turn in front of the caller's first sentence.
* **It never delays the greeting.** :meth:`start` only calls
  ``asyncio.create_task``; the coroutine does not begin until the connect handler
  next awaits, which is after the greeting frame is already queued.
* **It never raises into the connection path.** A dead key, an exhausted quota, a
  DNS failure — all of them are logged and swallowed. A warm-up failure is not a
  call failure: the same request will be retried for real on the caller's first
  turn, and failing *there* is the error the caller should hear about.
* **It is cancelled cleanly, and never at the cost of the disconnect.**
  :meth:`aclose` cancels the task and waits for it, so a call that ends
  mid-warm-up leaves nothing behind; the LLM service closes its client on
  shutdown and an in-flight request outliving it would log noise from a
  torn-down connection. That wait is bounded
  (:data:`WARM_START_CLOSE_TIMEOUT_SECS`) because a provider that ignores
  cancellation would otherwise hang ``VoiceCall.run`` on a request whose answer
  is discarded either way.

``run_inference`` is the mechanism, verified in the installed pipecat-ai 1.6.0:
:meth:`pipecat.services.llm_service.LLMService.run_inference` is the documented
"one-shot, out-of-band (i.e. out-of-pipeline) inference" hook, implemented by both
configured providers (``services/google/llm.py``, ``services/openai/base_llm.py``)
and taking ``max_tokens`` directly. It pushes no frames, so it cannot reach the
pipeline even by accident.

The cost is honest and stated in ADR §2: this is one cheap request per session
against the same capped free-tier key, traded for one *generative* request saved
by the fixed greeting.
"""

from __future__ import annotations

import asyncio
import time

import structlog
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService

logger = structlog.get_logger(__name__)

#: One token out. Enough to force a real completion round trip, small enough that
#: the response is unambiguously worthless.
WARM_START_MAX_TOKENS = 1

#: The throwaway prompt. Deliberately content-free: it must not look like a turn
#: in a reservation conversation to anything reading provider-side logs.
WARM_START_PROMPT = "ping"

#: How long :meth:`WarmStart.aclose` waits for a cancelled warm-up to unwind
#: before abandoning it. Generous for a cooperative client (cancellation lands on
#: the next await) and short enough that a provider that ignores cancellation
#: cannot hold a disconnect open. See :meth:`WarmStart.aclose`.
WARM_START_CLOSE_TIMEOUT_SECS = 2.0


class WarmStart:
    """A cancellable, failure-swallowing background LLM warm-up for one call.

    Constructed by ``build_call``, started from ``on_client_connected``, closed
    when the call ends. Disabled instances are inert: :meth:`start` is a no-op, so
    the caller never needs to branch on the setting.
    """

    def __init__(self, llm: LLMService, *, session_id: str, enabled: bool = True) -> None:
        self._llm = llm
        self._session_id = session_id
        self._enabled = enabled
        self._task: asyncio.Task[None] | None = None

    @property
    def enabled(self) -> bool:
        """Whether this warm-up will do anything when started."""
        return self._enabled

    @property
    def running(self) -> bool:
        """Whether a warm-up request is in flight."""
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        """Schedule the warm-up. Returns immediately; never awaits the request.

        Synchronous on purpose. The connect handler's job is to get the greeting
        onto the wire, and anything awaited here lands in front of it.

        Re-entrant only against a warm-up that is still running. ``is not None``
        alone would make a second call after the first finished a silent no-op,
        which is the wrong answer for a caller who reconnects on the same session.
        """
        if not self._enabled or self.running:
            return
        self._task = asyncio.create_task(self._run(), name=f"warm-start-{self._session_id}")

    async def aclose(self) -> None:
        """Cancel the warm-up if it is still running and wait — briefly — for it to unwind.

        Idempotent, and safe to call from a path that is already shutting the
        call down.

        The wait is bounded, and that bound is the point. ``aclose`` runs from
        ``VoiceCall.run``'s ``finally``, so an SDK that swallows cancellation or
        holds it behind a socket read with no timeout would hang the whole
        disconnect path on a request whose answer is thrown away. Past
        :data:`WARM_START_CLOSE_TIMEOUT_SECS` the task is abandoned to the event
        loop instead: it is already cancelled, it touches nothing but its own
        throwaway context, and the process is tearing the call down regardless.
        :func:`asyncio.wait` is used rather than :func:`asyncio.wait_for` because
        the latter re-cancels on timeout and then awaits again — the same hang
        with an extra step.
        """
        task, self._task = self._task, None
        if task is None or task.done():
            return
        task.cancel()
        _done, still_running = await asyncio.wait({task}, timeout=WARM_START_CLOSE_TIMEOUT_SECS)
        if still_running:
            logger.warning(
                "WARM_START_CANCEL_TIMEOUT",
                session_id=self._session_id,
                timeout_secs=WARM_START_CLOSE_TIMEOUT_SECS,
            )
            return
        try:
            await task
        except asyncio.CancelledError:
            # Ours, not this coroutine's: the call is ending and the warm-up was
            # never load-bearing. Re-raising would abort the shutdown path over a
            # request whose result we were going to discard anyway.
            logger.debug("WARM_START_CANCELLED", session_id=self._session_id)

    async def _run(self) -> None:
        started = time.perf_counter()
        success = False
        error_type: str | None = None
        try:
            # A context of this warm-up's own. The call's LLMContext is never
            # passed in and never reachable from here.
            await self._llm.run_inference(
                LLMContext(messages=[{"role": "user", "content": WARM_START_PROMPT}]),
                max_tokens=WARM_START_MAX_TOKENS,
            )
            success = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Swallowed by contract. The caller's first real turn will make the
            # same request and surface any genuine problem there, where it means
            # something.
            error_type = type(exc).__name__
        logger.info(
            "WARM_START",
            session_id=self._session_id,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            success=success,
            error_type=error_type,
        )


__all__ = [
    "WARM_START_CLOSE_TIMEOUT_SECS",
    "WARM_START_MAX_TOKENS",
    "WARM_START_PROMPT",
    "WarmStart",
]
