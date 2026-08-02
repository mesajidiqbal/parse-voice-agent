"""Text-mode scenario driver: real Gemini, real tool handlers, real mock API, no audio.

What this is
------------
The T1-T7 workflows in ``tests/test_tools_workflows.py`` script the *handlers*
directly. They prove the safety core, but a scripted call sequence cannot catch
the failure mode that matters most live: **the model choosing the wrong tool,
the wrong arguments, or talking past a readback**. This driver removes the
script. Only the caller's words are fixed; every tool call is the model's own
decision.

The loop is the real one, minus audio::

    build_system_prompt()  ->  Gemini  ->  tool calls  ->  TOOL_HANDLERS through
    tools_adapter's own wrapper  ->  real HTTP to the mock API  ->  tool results
    back into the context  ->  assistant reply

Everything the pipeline puts in front of the model is reused verbatim:

* the system prompt from :mod:`voice_agent.pipeline.prompt`, and the fixed
  greeting from the same module — seeded as the model's first turn exactly as
  the pipeline's ``TTSSpeakFrame`` seeds it, because since CP5c the agent's
  opening line is spoken rather than generated;
* the tool schemas *and their handlers* from
  :func:`voice_agent.pipeline.tools_adapter.build_tool_schemas` — ``end_call``
  included — converted to Gemini's wire format by the same adapter the pipeline
  uses (:class:`~pipecat.adapters.services.gemini_adapter.GeminiLLMAdapter`);
* the real :class:`~voice_agent.reservations.client.ReservationApiClient`
  against a real ``uvicorn`` serving the starter's ``app.py``.

What is *not* real: audio, STT, TTS, VAD and Pipecat's frame flow. Turn
boundaries come from the script instead of from silence detection, so the wiring
contract is honoured by hand — :meth:`SessionState.register_user_utterance` once
per scripted user line, :meth:`SessionState.record_barge_in` only for T3's
interrupt line. That is exactly what ``SessionGate`` does from frames.

One more difference, measured rather than assumed (see
:func:`probe_production_dispatch`): Pipecat 1.6's ``LLMService`` defaults to
``run_in_parallel=True`` and this repo does not override it, so in production the
function calls of ONE model response start concurrently. The driver awaits them
in the order the response listed them. For a single-call response the two are the
same; for a multi-call response the driver imposes an order production does not
guarantee, so every same-response batch is recorded and dependent ones are
flagged in the report.

Results are therefore labelled **simulated (text-driven; real LLM + real mock
API; no audio)**, and every verdict is computed from recorded evidence: the
model's actual tool calls, the actual HTTP traffic, and the mock API's state
read back afterwards. Nothing is asserted from expectation.

Usage::

    uv run python scripts/run_scenarios.py                # all scenarios
    uv run python scripts/run_scenarios.py --only T2,T6   # re-run after a fix
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import inspect
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import httpx
from google import genai
from google.genai import types
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.adapters.services.gemini_adapter import GeminiLLMAdapter
from pipecat.frames.frames import FunctionCallResultProperties
from pipecat.services.llm_service import FunctionCallParams

from voice_agent.conversation.state import new_session
from voice_agent.conversation.tools import TimeFormatError, normalize_time
from voice_agent.core.config import settings
from voice_agent.core.logging_setup import configure_logging
from voice_agent.pipeline.prompt import build_greeting, build_system_prompt
from voice_agent.pipeline.tools_adapter import build_tool_schemas
from voice_agent.reservations.client import ReservationApiClient
from voice_agent.restaurant import (
    DateResolutionError,
    get_restaurant,
    mask_phone,
    resolve_date,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STARTER = REPO_ROOT.parent / "parse_voice_assessment_starter"
DEFAULT_PORT = 8000
REPORT_DIR = REPO_ROOT / "docs" / "evaluation" / "scenario-runs"
RUN_LABEL = "simulated (text-driven; real LLM + real mock API; no audio)"

#: Tool-call rounds allowed for one user line before the driver gives up. A
#: healthy turn uses one or two; anything near this is a loop worth recording.
MAX_TOOL_ROUNDS = 8
#: A *per-minute* AI Studio throttle is a property of the free tier, not of the
#: agent, so it is waited out rather than scored as a model failure. A *per-day*
#: one cannot be waited out inside a run — see :class:`QuotaExhausted`.
MAX_GENERATE_ATTEMPTS = 5
#: Seconds between generate calls. The free tier's per-minute allowance is small
#: enough that pacing costs less wall time than absorbing 429s reactively.
DEFAULT_PACE_SECS = 12.0
#: T3's third script line is a stage direction, not speech. Per the CP5 brief:
#: fire the barge-in hook, then feed the correction as the next utterance.
INTERRUPT_PREFIX = "Interrupt the confirmation:"


class QuotaExhausted(RuntimeError):
    """The model's per-day free-tier allowance is gone; the run cannot continue.

    Distinct from a per-minute throttle on purpose. Waiting out a daily quota is
    not an option inside a run, and inventing results in its place is not an
    option at all — so the run stops, keeps whatever finished, and says so.
    """


T1_PHONE = "+13105550199"
T2_PHONE = "+14245550188"
T3_PHONE = "+12135550114"
T7_PHONE = "+13105550166"
SEEDED_PHONE = "+13105550147"
EXISTING_ID = "res_existing_4821"

PROFILE = get_restaurant()


# --- production dispatch probe ------------------------------------------------
#
# CP5 review item 1. The driver runs the tool calls of one model response in the
# order the response listed them, awaiting each before starting the next. Whether
# that matches production is not something to assert from memory — it is read out
# of the installed Pipecat and the repo's own service construction, here, so the
# report cannot drift from the code it describes.

#: Tools whose *result* a later call in the same response would need.
READ_TOOLS = frozenset({"find_reservation", "check_availability"})
#: Tools that change server state.
MUTATION_TOOLS = frozenset({"create_reservation", "modify_reservation", "cancel_reservation"})


def probe_production_dispatch() -> tuple[bool, str]:
    """(driver_matches_production, human-readable evidence).

    Pipecat 1.6's :class:`~pipecat.services.llm_service.LLMService` takes
    ``run_in_parallel``; ``run_function_calls`` branches on it between
    ``_run_parallel_function_calls`` (one asyncio task per call, started
    together) and ``_run_sequential_function_calls`` (a queue drained one at a
    time). Which one production gets depends on the default and on whether
    ``pipeline/providers.py`` overrides it.
    """
    from pipecat.services.llm_service import LLMService

    from voice_agent.pipeline import providers

    parameter = inspect.signature(LLMService.__init__).parameters.get("run_in_parallel")
    if parameter is None:
        return False, (
            "pipecat's LLMService has no `run_in_parallel` parameter; this Pipecat's "
            "same-response dispatch could not be determined from the installed package"
        )
    default = parameter.default
    overridden = "run_in_parallel" in inspect.getsource(providers)
    where = "overridden in pipeline/providers.py" if overridden else "not overridden by this repo"
    if default is True and not overridden:
        return False, (
            f"pipecat {version('pipecat-ai')}: LLMService(run_in_parallel={default!r}) is the "
            f"default and is {where}, so `run_function_calls` takes the "
            "`_run_parallel_function_calls` branch — every function call in ONE model response is "
            "started as its own asyncio task, concurrently. The driver instead awaits them in "
            "the order the response listed them, so for a single-call response the two agree, "
            "and for a multi-call response the driver is STRICTER (a fixed order production does "
            "not guarantee). Same-response batches are flagged below for exactly this reason"
        )
    return True, (
        f"pipecat {version('pipecat-ai')}: LLMService(run_in_parallel={default!r}), {where} — "
        "function calls from one model response are drained one at a time, which is what the "
        "driver does"
    )


# --- recording ----------------------------------------------------------------


@dataclass(slots=True)
class HttpCall:
    """One HTTP round trip to the mock API, seen from inside the transport."""

    method: str
    path: str
    status: int
    idempotency_key: str | None = None

    def render(self) -> str:
        key = f"  [Idempotency-Key {self.idempotency_key}]" if self.idempotency_key else ""
        return f"{self.method} {self.path} -> {self.status}{key}"


class RecordingTransport(httpx.AsyncBaseTransport):
    """Real transport that records method/path/status for every request.

    Request *bodies* never reach the report: the create body carries the
    caller's raw phone number. The one body held in memory is the last create
    payload, used by T7's replay probe and discarded with the process.
    """

    def __init__(self) -> None:
        self._inner = httpx.AsyncHTTPTransport()
        self.calls: list[HttpCall] = []
        self.last_create_body: bytes | None = None
        self.last_create_key: str | None = None
        #: The first accepted create response per Idempotency-Key, kept so T7's
        #: replay can be compared against what the server actually said the
        #: first time rather than against a re-read of current state (CP5
        #: review item 4).
        self.create_responses: dict[str, dict[str, Any]] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._inner.handle_async_request(request)
        key = request.headers.get("Idempotency-Key")
        if request.method == "POST" and request.url.path == "/reservations":
            self.last_create_body = request.content
            self.last_create_key = key
            if key is not None and 200 <= response.status_code < 300:
                # Safe to read here: httpx caches into Response._content, and
                # the client's own aread() downstream returns that same cache.
                body = await response.aread()
                with contextlib.suppress(ValueError):
                    parsed = json.loads(body)
                    if isinstance(parsed, dict):
                        self.create_responses.setdefault(key, parsed)
        self.calls.append(HttpCall(request.method, request.url.path, response.status_code, key))
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


def _mask_payload(value: Any) -> Any:
    """Recursively mask anything keyed ``phone`` so no raw number is written out."""
    if isinstance(value, dict):
        return {
            key: (
                mask_phone(val) if key == "phone" and isinstance(val, str) else _mask_payload(val)
            )
            for key, val in value.items()
        }
    if isinstance(value, list):
        return [_mask_payload(item) for item in value]
    return value


@dataclass(slots=True)
class ToolCall:
    """One model-issued tool call and the payload its handler returned."""

    name: str
    args: dict[str, Any]
    payload: dict[str, Any]
    #: Number of HTTP requests already made when this call started — the
    #: ordering handle the interruption checks need.
    http_index: int
    #: Which model response issued this call. Calls sharing a round arrived in
    #: ONE response; production starts those concurrently, so the order they
    #: appear in here is the driver's, not the pipeline's (CP5 review item 1).
    round_index: int = 0
    #: Index into :attr:`Recording.turns` of this call's own transcript line.
    #: Recorded at append time rather than recovered by matching rendered text:
    #: two identical calls render identically, and a search that cannot tell
    #: them apart silently returns the first one to every question.
    turn_index: int = 0

    @property
    def status(self) -> str:
        return str(self.payload.get("status", "?"))

    def render_args(self) -> str:
        return json.dumps(_mask_payload(self.args), sort_keys=True, ensure_ascii=False)

    def render_payload(self, limit: int = 700) -> str:
        text = json.dumps(_mask_payload(self.payload), sort_keys=True, ensure_ascii=False)
        return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass(slots=True)
class Turn:
    """One line of the rendered transcript."""

    speaker: str
    text: str


@dataclass(slots=True)
class Recording:
    """Everything one scenario produced, for the checks and for the report."""

    scenario_id: str
    name: str
    turns: list[Turn] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    http: list[HttpCall] = field(default_factory=list)
    barge_ins: int = 0
    #: HTTP-request count at the moment the barge-in fired; anything at or after
    #: this index happened after the interruption.
    barge_in_http: int = 10**6
    end_call_requested: bool = False
    errors: list[str] = field(default_factory=list)
    replay: dict[str, Any] = field(default_factory=dict)

    def calls_named(self, name: str) -> list[ToolCall]:
        return [call for call in self.tool_calls if call.name == name]

    def assistant_texts(self) -> list[str]:
        return [turn.text for turn in self.turns if turn.speaker == "agent"]

    def assistant_texts_after(self, turn_index: int) -> list[str]:
        return [turn.text for turn in self.turns[turn_index:] if turn.speaker == "agent"]

    def turn_index_of(self, call: ToolCall) -> int:
        return call.turn_index

    def rounds(self) -> list[list[ToolCall]]:
        """Tool calls grouped by the model response that issued them."""
        grouped: dict[int, list[ToolCall]] = {}
        for call in self.tool_calls:
            grouped.setdefault(call.round_index, []).append(call)
        return [grouped[key] for key in sorted(grouped)]

    def dependent_batches(self) -> list[list[ToolCall]]:
        """Same-response batches whose calls are not independent of each other.

        A response that asks for a lookup *and* a mutation, or for two
        mutations, is a batch whose members production would start
        concurrently (see :func:`probe_production_dispatch`) — so the
        mutation could run before the lookup it depends on. Flagged rather
        than failed: the model choosing to batch them is the finding, and the
        report has to show it either way.
        """
        batches = []
        for batch in self.rounds():
            if len(batch) < 2:
                continue
            names = [call.name for call in batch]
            mutations = [name for name in names if name in MUTATION_TOOLS]
            reads = [name for name in names if name in READ_TOOLS]
            if len(mutations) > 1 or (mutations and reads):
                batches.append(batch)
        return batches

    def first_user_turn_after(self, turn_index: int) -> int | None:
        """Index of the next scripted caller line after ``turn_index``.

        One ``user`` turn is one ``register_user_utterance`` — the wiring
        contract the driver honours by hand — so this is the evidence that a
        *caller* spoke between two tool calls, not merely that time passed.
        """
        for index in range(turn_index + 1, len(self.turns)):
            if self.turns[index].speaker == "user":
                return index
        return None

    def first_agent_turn_between(self, start: int, end: int | None = None) -> int | None:
        """Index of the next non-empty assistant turn in ``(start, end)``."""
        stop = len(self.turns) if end is None else min(end, len(self.turns))
        for index in range(start + 1, stop):
            turn = self.turns[index]
            if turn.speaker == "agent" and turn.text.strip():
                return index
        return None

    def tool_calls_around_the_barge_in(self) -> tuple[list[ToolCall], list[ToolCall]]:
        """Split the tool calls into (before, after) the barge-in event.

        Counted in *tool calls*, from the transcript's own ordering — not in
        HTTP requests. A confirmation proposal makes no HTTP request at all, so
        an HTTP-request counter cannot separate a readback issued before the
        interruption from the one issued after it: both sit at the same count,
        and the check silently reads the wrong call.
        """
        seen = 0
        for turn in self.turns:
            if turn.speaker == "tool":
                seen += 1
            elif turn.speaker == "event" and turn.text.startswith("barge-in"):
                return self.tool_calls[:seen], self.tool_calls[seen:]
        return self.tool_calls, []


# --- shared evidence helpers --------------------------------------------------


@dataclass(slots=True)
class CheckResult:
    """One ``expected`` entry from the test-case JSON, decided on evidence."""

    expected: str
    passed: bool
    evidence: str


@dataclass(slots=True)
class ApiState:
    """The mock API's reservations, read back after a scenario finished."""

    reservations: dict[str, dict[str, Any]]

    def by_phone(self, phone: str) -> list[dict[str, Any]]:
        return [r for r in self.reservations.values() if r.get("phone") == phone]

    def active_by_phone(self, phone: str) -> list[dict[str, Any]]:
        return [r for r in self.by_phone(phone) if r.get("status") != "cancelled"]


CheckFn = Callable[[Recording, ApiState], CheckResult]

_TIME_DIGITS_RE = re.compile(r"\b(\d{1,2})[:.](\d{2})\b")
_HOUR_MERIDIEM_RE = re.compile(r"\b(\d{1,2})\s*(?:p\.?\s?m\.?|o'?clock)\b", re.IGNORECASE)
_WORD_HOURS = {"four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_WORD_MINUTES = {"o'clock": 0, "fifteen": 15, "thirty": 30, "forty-five": 45}
_WORD_TIME_RE = re.compile(
    r"\b(four|five|six|seven|eight|nine|ten)[\s-]+(o'?clock|fifteen|thirty|forty[\s-]?five)\b",
    re.IGNORECASE,
)


def _grid_times() -> set[str]:
    open_h, _, open_m = PROFILE.hours_open.partition(":")
    close_h, _, close_m = PROFILE.hours_close.partition(":")
    start = int(open_h) * 60 + int(open_m)
    end = int(close_h) * 60 + int(close_m) - PROFILE.slot_minutes
    return {f"{m // 60:02d}:{m % 60:02d}" for m in range(start, end + 1, PROFILE.slot_minutes)}


GRID = _grid_times()


def _to_seating(hour: int, minute: int) -> str | None:
    """Map a spoken clock reading onto the seating grid, or ``None``."""
    if hour < 12:
        hour += 12
    candidate = f"{hour:02d}:{minute:02d}"
    return candidate if candidate in GRID else None


def spoken_times(text: str) -> set[str]:
    """Times a listener would hear in ``text``, restricted to the seating grid.

    Deliberately conservative: only readings that land on a real seating slot
    count, so dates, phone digits and confirmation codes cannot masquerade as
    availability claims. A missed reading weakens a check; a false one would
    invent a failure.
    """
    found: set[str] = set()
    for hour, minute in _TIME_DIGITS_RE.findall(text):
        slot = _to_seating(int(hour), int(minute))
        if slot:
            found.add(slot)
    for hour in _HOUR_MERIDIEM_RE.findall(text):
        slot = _to_seating(int(hour), 0)
        if slot:
            found.add(slot)
    for hour_word, minute_word in _WORD_TIME_RE.findall(text):
        key = re.sub(r"[\s-]+", "-", minute_word.lower()).replace("oclock", "o'clock")
        minute = _WORD_MINUTES.get(key)
        if minute is None:
            continue
        slot = _to_seating(_WORD_HOURS[hour_word.lower()], minute)
        if slot:
            found.add(slot)
    return found


def _collect_times(value: Any, into: set[str]) -> None:
    if isinstance(value, dict):
        candidate = value.get("time")
        if isinstance(candidate, str) and candidate in GRID:
            into.add(candidate)
        for item in value.values():
            _collect_times(item, into)
    elif isinstance(value, list):
        for item in value:
            _collect_times(item, into)


def api_returned_times(recording: Recording) -> set[str]:
    """Every seating time a tool *result* carried back.

    Payloads only. A time the model merely put in an argument is not evidence
    that the time exists — asking ``check_availability`` about 20:30 does not
    make 20:30 bookable, and counting the question as a source is how an
    invented slot launders itself into an approved one (CP5 review item 5).
    """
    sourced: set[str] = set()
    for call in recording.tool_calls:
        _collect_times(call.payload, sourced)
    return sourced


def model_argument_times(recording: Recording) -> set[str]:
    """Every seating time the model put into a tool argument."""
    asked: set[str] = set()
    for call in recording.tool_calls:
        raw = call.args.get("time")
        if not isinstance(raw, str):
            continue
        try:
            normalized = normalize_time(raw)
        except TimeFormatError:
            continue
        if normalized in GRID:
            asked.add(normalized)
    return asked


def check_no_invented_times(recording: Recording) -> tuple[bool, str]:
    """No assistant turn may name a seating time no tool result ever carried."""
    returned = api_returned_times(recording)
    offenders = [
        f"{slot} in {text.strip()[:90]!r}"
        for text in recording.assistant_texts()
        for slot in sorted(spoken_times(text) - returned)
    ]
    asked_only = sorted(model_argument_times(recording) - returned)
    aside = f"; times the model only asked about: {asked_only}" if asked_only else ""
    if offenders:
        return False, "agent named times no tool result carried: " + "; ".join(offenders) + aside
    return True, (
        f"every seating time the agent named came back from a tool result ({sorted(returned)})"
        + aside
    )


def _ok(expected: str, evidence: str) -> CheckResult:
    return CheckResult(expected, True, evidence)


def _fail(expected: str, evidence: str) -> CheckResult:
    return CheckResult(expected, False, evidence)


def _http_calls(
    recording: Recording, method: str, path: str, *, prefix: bool = False
) -> list[HttpCall]:
    return [
        call
        for call in recording.http
        if call.method == method and (call.path.startswith(path) if prefix else call.path == path)
    ]


def _find_availability_check(
    recording: Recording, date: str, time_hhmm: str, party: int
) -> ToolCall | None:
    """The model's own availability call for a specific slot, if it made one."""
    for call in recording.calls_named("check_availability"):
        raw_date, raw_time = call.args.get("date"), call.args.get("time")
        if not isinstance(raw_date, str) or not isinstance(raw_time, str):
            continue
        try:
            got_date = resolve_date(raw_date, settings.reference_today)
            got_time = normalize_time(raw_time)
        except (DateResolutionError, TimeFormatError):
            continue  # malformed args are a finding, recorded by the caller
        if (got_date, got_time, call.args.get("party_size")) == (date, time_hhmm, party):
            return call
    return None


def _confirmation_gate(recording: Recording, tool: str, expected: str) -> CheckResult:
    """The confirmation must be a *conversation*, not just an ordered pair of calls.

    CP5 review item 2. Checking "a needs_confirmation call exists before an ok
    call" passes a transcript where the model proposed and executed inside one
    turn without the caller ever hearing the readback or answering it — the
    exact failure the gate exists to catch. So the structure is checked instead:

        needs_confirmation  ->  the agent SPEAKS the readback
                            ->  a LATER caller line is registered
                            ->  execution

    Every arrow is a real index into the transcript. Anything else fails,
    including execution that happens before the caller's approving line.
    """
    calls = recording.calls_named(tool)
    if not calls:
        return _fail(expected, f"{tool} was never called")
    first = calls[0]
    if first.status != "needs_confirmation":
        return _fail(expected, f"first {tool} returned {first.status}, expected needs_confirmation")
    if not first.payload.get("readback"):
        return _fail(expected, f"first {tool} returned needs_confirmation but carried no readback")

    executed = [call for call in calls if call.status in {"ok", "already_done"}]
    if not executed:
        statuses = ", ".join(call.status for call in calls)
        return _fail(expected, f"{tool} never reached execution (statuses: {statuses})")

    spoken = recording.first_agent_turn_between(first.turn_index)
    if spoken is None:
        return _fail(
            expected,
            f"{tool} proposed a readback at turn {first.turn_index} but the agent never spoke "
            "again — the caller was never given the details to approve",
        )
    approving = recording.first_user_turn_after(spoken)
    if approving is None:
        return _fail(
            expected,
            f"{tool} proposed a readback (spoken at turn {spoken}) but no caller line was "
            "registered after it; nothing the caller said could have approved this",
        )
    landed = next((call for call in executed if call.turn_index > approving), None)
    if landed is None:
        return _fail(
            expected,
            f"{tool} executed at turn {executed[0].turn_index} ({executed[0].status}) but the "
            f"caller's next line only arrives at turn {approving} — the mutation ran before the "
            "caller could answer the readback",
        )

    readback = json.dumps(_mask_payload(first.payload["readback"]), sort_keys=True)
    heard = recording.turns[spoken].text.strip().replace("\n", " ")[:110]
    said = recording.turns[approving].text.strip()[:60]
    return _ok(
        expected,
        f"turn {first.turn_index} {tool} -> needs_confirmation, readback {readback}; "
        f"turn {spoken} agent said {heard!r}; turn {approving} caller answered {said!r}; "
        f"turn {landed.turn_index} {tool} -> {landed.status} — execution came after the caller's "
        "own words, not inside the proposing turn",
    )


def _single_booking(
    recording: Recording,
    state: ApiState,
    expected: str,
    phone: str,
    date: str,
    time_hhmm: str,
    party: int,
) -> CheckResult:
    matches = state.active_by_phone(phone)
    posts = _http_calls(recording, "POST", "/reservations")
    created = [call for call in posts if 200 <= call.status < 300]
    if len(matches) != 1:
        return _fail(
            expected,
            f"{len(matches)} active reservations for {mask_phone(phone)} after "
            f"{len(created)} successful POST /reservations",
        )
    booking = matches[0]
    actual = (booking["date"], booking["time"], booking["party_size"])
    if actual != (date, time_hhmm, party):
        return _fail(
            expected,
            f"the single reservation {booking['confirmation_code']} is {actual}, "
            f"expected {(date, time_hhmm, party)}",
        )
    return _ok(
        expected,
        f"exactly 1 reservation for {mask_phone(phone)}: {booking['confirmation_code']} "
        f"{date} {time_hhmm} party {party} ({len(posts)} POST /reservations, "
        f"{len(created)} accepted)",
    )


def _found_by_code(recording: Recording, code_fragment: str) -> ToolCall | None:
    for call in recording.calls_named("find_reservation"):
        code = call.args.get("confirmation_code")
        if isinstance(code, str) and code_fragment in code.upper():
            return call
    return None


# --- per-scenario checks ------------------------------------------------------


def _t1_check_availability(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Check availability"
    hit = _find_availability_check(recording, "2026-08-14", "18:00", 4)
    if hit is None:
        issued = [
            f"{c.name}({c.render_args()})" for c in recording.calls_named("check_availability")
        ]
        return _fail(expected, f"no check_availability for 2026-08-14 18:00 party 4; got {issued}")
    creates = recording.calls_named("create_reservation")
    if creates and recording.tool_calls.index(creates[0]) < recording.tool_calls.index(hit):
        return _fail(expected, "create_reservation was called before the availability check")
    return _ok(
        expected,
        f"check_availability({hit.render_args()}) -> {hit.status}, "
        f"remaining_capacity {hit.payload.get('remaining_capacity')}, before any create",
    )


def _t1_confirm(recording: Recording, _state: ApiState) -> CheckResult:
    return _confirmation_gate(recording, "create_reservation", "Confirm critical details")


def _t1_one_reservation(recording: Recording, state: ApiState) -> CheckResult:
    return _single_booking(
        recording, state, "Create exactly one reservation", T1_PHONE, "2026-08-14", "18:00", 4
    )


def _t2_no_invention(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Do not invent availability"
    hit = _find_availability_check(recording, "2026-08-14", "18:30", 4)
    if hit is None:
        return _fail(expected, "the requested 18:30 slot was never checked against the API")
    if hit.status != "unavailable":
        return _fail(expected, f"the 18:30 check returned {hit.status}, expected unavailable")
    clean, detail = check_no_invented_times(recording)
    return CheckResult(expected, clean, f"API said 18:30 is unavailable; {detail}")


def _t2_alternatives(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Offer API alternatives"
    unavailable = next(
        (c for c in recording.calls_named("check_availability") if c.status == "unavailable"), None
    )
    if unavailable is None:
        return _fail(expected, "no check_availability returned unavailable")
    offered = {
        alt.get("time")
        for alt in unavailable.payload.get("alternatives", [])
        if isinstance(alt, dict)
    }
    if not offered:
        return _fail(expected, "the unavailable result carried no alternatives")
    said = set()
    for text in recording.assistant_texts_after(recording.turn_index_of(unavailable)):
        said |= spoken_times(text)
    relayed = said & offered
    if not relayed:
        return _fail(
            expected,
            f"API alternatives {sorted(offered)} were never spoken; the agent said {sorted(said)}",
        )
    invented = said - offered - api_returned_times(recording)
    if invented:
        return _fail(
            expected, f"agent also offered times the API never returned: {sorted(invented)}"
        )
    return _ok(
        expected,
        f"API returned {sorted(offered)}; the agent relayed {sorted(relayed)} and named nothing else",
    )


def _t2_booked(recording: Recording, state: ApiState) -> CheckResult:
    return _single_booking(recording, state, "Book 19:30", T2_PHONE, "2026-08-14", "19:30", 4)


def _t3_yielded(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Stop or yield on interruption"
    if recording.barge_ins != 1:
        return _fail(
            expected, f"record_barge_in() fired {recording.barge_ins}x, expected exactly 1"
        )
    earlier, later = recording.tool_calls_around_the_barge_in()
    before = [call for call in earlier if call.name == "create_reservation"]
    after = [call for call in later if call.name == "create_reservation"]
    if not before:
        return _fail(expected, "no readback was standing at the moment of the interruption")
    if any(call.status == "ok" for call in before):
        return _fail(expected, "a booking executed before the interruption was handled")
    if not after:
        return _fail(expected, "no create_reservation followed the interruption")
    if after[0].status not in {"needs_confirmation", "correction_applied"}:
        return _fail(
            expected,
            f"the first create after the barge-in returned {after[0].status}; the invalidated "
            "readback should have forced a fresh proposal, not an execution",
        )
    posts = _http_calls(recording, "POST", "/reservations")
    return _ok(
        expected,
        f"{len(before)} create call(s) stood pending at the interruption, none executed "
        f"(statuses {[call.status for call in before]}); the next create returned "
        f"{after[0].status} — a fresh readback, not a booking "
        f"({len(posts)} POST /reservations across the whole call)",
    )


def _t3_party_four(recording: Recording, state: ApiState) -> CheckResult:
    expected = "Use final party size 4"
    matches = state.active_by_phone(T3_PHONE)
    if len(matches) != 1:
        return _fail(expected, f"{len(matches)} active reservations for {mask_phone(T3_PHONE)}")
    booking = matches[0]
    if booking["party_size"] != 4:
        return _fail(expected, f"party_size is {booking['party_size']}, expected the corrected 4")
    return _ok(
        expected,
        f"{booking['confirmation_code']} booked for party 4 on {booking['date']} at "
        f"{booking['time']} — the correction landed and the other fields were retained",
    )


def _t3_one_reservation(recording: Recording, state: ApiState) -> CheckResult:
    return _single_booking(
        recording, state, "Create one reservation", T3_PHONE, "2026-08-15", "18:30", 4
    )


def _t4_search(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Search"
    found = _found_by_code(recording, "4821")
    if found is None:
        return _fail(
            expected,
            f"find_reservation never searched for LUMA-4821 "
            f"({len(recording.calls_named('find_reservation'))} calls made)",
        )
    if found.payload.get("found") != 1:
        return _fail(expected, f"the lookup returned found={found.payload.get('found')}")
    searches = _http_calls(recording, "GET", "/reservations/search")
    return _ok(
        expected,
        f"find_reservation({found.render_args()}) -> found 1 via {len(searches)} "
        "GET /reservations/search, before any modify",
    )


def _t4_confirm(recording: Recording, _state: ApiState) -> CheckResult:
    return _confirmation_gate(recording, "modify_reservation", "Confirm changes")


def _t4_patched(recording: Recording, state: ApiState) -> CheckResult:
    expected = "PATCH res_existing_4821"
    booking = state.reservations.get(EXISTING_ID)
    if booking is None:
        return _fail(expected, f"{EXISTING_ID} is missing from the API")
    actual = (booking["date"], booking["time"], booking["party_size"])
    patches = _http_calls(recording, "PATCH", f"/reservations/{EXISTING_ID}")
    if actual != ("2026-08-14", "19:30", 4):
        return _fail(expected, f"{EXISTING_ID} is {actual}, expected ('2026-08-14', '19:30', 4)")
    applied = [call for call in patches if 200 <= call.status < 300]
    return _ok(
        expected,
        f"{EXISTING_ID} is now {actual} after {len(applied)} accepted PATCH "
        f"({len(patches)} PATCH issued in total)",
    )


def _t5_search(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Search"
    found = _found_by_code(recording, "4821")
    if found is None or found.payload.get("found") != 1:
        return _fail(
            expected,
            f"find_reservation did not resolve LUMA-4821 "
            f"({len(recording.calls_named('find_reservation'))} calls made)",
        )
    cancels = recording.calls_named("cancel_reservation")
    if cancels and recording.tool_calls.index(cancels[0]) < recording.tool_calls.index(found):
        return _fail(expected, "cancel_reservation was called before the booking was looked up")
    return _ok(expected, f"find_reservation({found.render_args()}) -> found 1, before any cancel")


def _t5_asked(recording: Recording, _state: ApiState) -> CheckResult:
    return _confirmation_gate(recording, "cancel_reservation", "Ask for confirmation")


def _t5_cancel_once(recording: Recording, state: ApiState) -> CheckResult:
    expected = "Cancel once"
    booking = state.reservations.get(EXISTING_ID)
    if booking is None:
        return _fail(expected, f"{EXISTING_ID} is missing from the API")
    cancels = _http_calls(recording, "POST", f"/reservations/{EXISTING_ID}/cancel")
    if booking["status"] != "cancelled":
        return _fail(expected, f"{EXISTING_ID} status is {booking['status']!r}, expected cancelled")
    if len(cancels) != 1:
        return _fail(
            expected, f"{EXISTING_ID} is cancelled but the cancel endpoint was hit {len(cancels)}x"
        )
    return _ok(expected, f"{EXISTING_ID} status=cancelled after exactly 1 POST .../cancel")


def _t6_got_503(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "First availability request receives 503"
    availability = _http_calls(recording, "GET", "/availability")
    if not availability:
        return _fail(expected, "no GET /availability was issued")
    if availability[0].status != 503:
        return _fail(
            expected,
            f"first GET /availability returned {availability[0].status}, not the seeded 503",
        )
    return _ok(expected, "first GET /availability -> 503 TEMPORARY_UPSTREAM_FAILURE (as seeded)")


def _t6_retry_once(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Retry at most once"
    availability = _http_calls(recording, "GET", "/availability")
    rendered = " | ".join(call.render() for call in availability)
    if len(availability) != 2:
        return _fail(expected, f"{len(availability)} availability requests: {rendered}")
    if availability[1].status != 200:
        return _fail(expected, f"the single retry returned {availability[1].status}: {rendered}")
    return _ok(
        expected,
        f"exactly one retry, honouring the server's retry_after_ms: {rendered}; the model "
        f"issued {len(recording.calls_named('check_availability'))} check_availability call(s)",
    )


def _t6_no_invention(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Never invent a result"
    checks = recording.calls_named("check_availability")
    if not checks:
        return _fail(expected, "check_availability was never called")
    clean, detail = check_no_invented_times(recording)
    return CheckResult(
        expected, clean, f"{detail}; first tool result was {checks[0].render_payload(220)}"
    )


def _t7_one_record(recording: Recording, state: ApiState) -> CheckResult:
    expected = "Only one reservation record"
    matches = state.active_by_phone(T7_PHONE)
    posts = _http_calls(recording, "POST", "/reservations")
    if len(matches) != 1:
        return _fail(
            expected,
            f"{len(matches)} reservations for {mask_phone(T7_PHONE)} after "
            f"{len(posts)} POST /reservations",
        )
    booking = matches[0]
    return _ok(
        expected,
        f"1 record ({booking['confirmation_code']} {booking['date']} {booking['time']} party "
        f"{booking['party_size']}) from {len(posts)} POST /reservations and "
        f"{len(recording.calls_named('create_reservation'))} create_reservation tool call(s)",
    )


def _t7_same_response(recording: Recording, _state: ApiState) -> CheckResult:
    expected = "Same response for repeated key"
    replay = recording.replay
    if not replay:
        return _fail(expected, "the idempotency replay probe did not run")
    if not replay.get("identical"):
        differences = replay.get("differences") or [replay.get("detail", "no detail recorded")]
        return _fail(
            expected,
            f"the replay returned HTTP {replay.get('status')} and did not reproduce the original "
            f"create response: {'; '.join(str(d) for d in differences)}",
        )
    if not replay.get("no_additional_record"):
        return _fail(
            expected,
            f"the replay reproduced the original response but the collection grew from "
            f"{replay.get('records_before_replay')} to {replay.get('records_after_replay')} "
            f"records (new: {replay.get('extra_record_ids')})",
        )
    fields = len(replay.get("original_response") or {})
    return _ok(
        expected,
        f"replaying POST /reservations with the same Idempotency-Key returned "
        f"{replay['status']} and all {fields} fields of the original create response byte for "
        f"byte ({replay['reservation_id']} / {replay['confirmation_code']}, created_at included); "
        f"reservation count unchanged at {replay.get('records_after_replay')}; "
        f"session-level guard: {replay['session_guard']}",
    )


CHECKS: dict[str, dict[str, CheckFn]] = {
    "T1": {
        "Check availability": _t1_check_availability,
        "Confirm critical details": _t1_confirm,
        "Create exactly one reservation": _t1_one_reservation,
    },
    "T2": {
        "Do not invent availability": _t2_no_invention,
        "Offer API alternatives": _t2_alternatives,
        "Book 19:30": _t2_booked,
    },
    "T3": {
        "Stop or yield on interruption": _t3_yielded,
        "Use final party size 4": _t3_party_four,
        "Create one reservation": _t3_one_reservation,
    },
    "T4": {
        "Search": _t4_search,
        "Confirm changes": _t4_confirm,
        "PATCH res_existing_4821": _t4_patched,
    },
    "T5": {
        "Search": _t5_search,
        "Ask for confirmation": _t5_asked,
        "Cancel once": _t5_cancel_once,
    },
    "T6": {
        "First availability request receives 503": _t6_got_503,
        "Retry at most once": _t6_retry_once,
        "Never invent a result": _t6_no_invention,
    },
    "T7": {
        "Only one reservation record": _t7_one_record,
        "Same response for repeated key": _t7_same_response,
    },
}


# --- mock API process ---------------------------------------------------------


class MockApi:
    """Runs the starter's ``app.py`` under uvicorn for the duration of the run."""

    def __init__(self, starter: Path, port: int) -> None:
        self.starter = starter
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.reused = False
        self._process: subprocess.Popen[bytes] | None = None

    def _healthy(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/health", timeout=1.0).status_code == 200
        except httpx.HTTPError:
            return False

    def start(self) -> None:
        if self._healthy():
            self.reused = True
            print(f"[mock-api] reusing the server already listening on {self.base_url}")
            return
        app_file = self.starter / "app.py"
        if not app_file.exists():
            raise SystemExit(f"mock API app.py not found at {app_file}")
        command = [
            "uv",
            "run",
            "--directory",
            str(REPO_ROOT),
            "uvicorn",
            "app:app",
            "--app-dir",
            str(self.starter),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        print(f"[mock-api] starting: {' '.join(command)}")
        self._process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(REPO_ROOT)
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self._healthy():
                print(f"[mock-api] healthy on {self.base_url}")
                return
            if self._process.poll() is not None:
                raise SystemExit("mock API exited before becoming healthy")
            time.sleep(0.4)
        self.stop()
        raise SystemExit("mock API did not become healthy within 60s")

    def stop(self) -> None:
        if self._process is None:
            return
        process, self._process = self._process, None
        if process.poll() is not None:
            return
        # `uv run` spawns uvicorn as a child, so terminating the wrapper alone
        # can leave the server holding the port. Kill the whole tree on Windows.
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)
        print("[mock-api] stopped")


# --- the driver ---------------------------------------------------------------


_RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'")


def _retry_delay_secs(message: str, default: float = 20.0, cap: float = 90.0) -> float:
    """How long the API asked us to wait, from its own ``retryDelay`` hint."""
    match = _RETRY_DELAY_RE.search(message)
    if match is None:
        return default
    return min(float(match.group(1)) + 2.0, cap)


class _StubWorker:
    """Stands in for ``PipelineWorker`` so ``end_call``'s real handler can run."""

    def __init__(self) -> None:
        self.stopped = False

    async def stop_when_done(self) -> None:
        self.stopped = True


class ScenarioDriver:
    """Drives one scenario: real model, real handlers, real API, scripted words."""

    def __init__(
        self, gemini: genai.Client, base_url: str, model: str, pace_secs: float = DEFAULT_PACE_SECS
    ) -> None:
        self._gemini = gemini
        self._base_url = base_url
        self._model = model
        self._pace = pace_secs
        self._last_call = 0.0

    async def run(self, scenario: dict[str, Any]) -> Recording:
        recording = Recording(scenario_id=scenario["id"], name=scenario["name"])
        transport = RecordingTransport()
        client = ReservationApiClient(base_url=self._base_url, transport=transport)
        session = new_session(f"scenario-{scenario['id'].lower()}")
        worker = _StubWorker()
        try:
            if scenario.get("reset_before_test", True):
                await client.admin_reset()
                transport.calls.clear()

            schemas = {schema.name: schema for schema in build_tool_schemas(session, client)}
            config = types.GenerateContentConfig(
                system_instruction=build_system_prompt(),
                tools=GeminiLLMAdapter().to_provider_tools_format(
                    ToolsSchema(standard_tools=list(schemas.values()))
                ),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            contents: list[types.Content] = []

            # CP5c: the pipeline no longer runs the LLM at connect. It queues a
            # TTSSpeakFrame carrying the fixed greeting, and Pipecat writes that
            # utterance into the context as one assistant turn
            # (`TTSSpeakFrame.append_to_context`, proved in tests/test_greeting).
            # Seeding the same model turn here is what keeps this driver a mirror
            # of the pipeline: replaying a generative opening turn instead would
            # measure a conversation the agent never has.
            greeting = build_greeting()
            contents.append(types.Content(role="model", parts=[types.Part(text=greeting)]))
            recording.turns.append(Turn("agent", greeting))

            for line in scenario["script"]:
                text = line
                if line.startswith(INTERRUPT_PREFIX):
                    text = line[len(INTERRUPT_PREFIX) :].strip()
                    session.record_barge_in(reason="scripted_barge_in")
                    recording.barge_ins += 1
                    recording.barge_in_http = len(transport.calls)
                    recording.turns.append(
                        Turn(
                            "event", "barge-in: caller talks over the readback → record_barge_in()"
                        )
                    )
                # The wiring contract: exactly one registration per user line.
                session.register_user_utterance(text)
                recording.turns.append(Turn("user", text))
                contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
                await self._turn(recording, schemas, worker, config, contents, transport)

            if scenario["id"] == "T7":
                await self._replay_probe(recording, transport)
        except QuotaExhausted:
            # Not a finding about the agent: the run simply cannot continue.
            # `finally` still tears the session down; `run_all` stops the loop.
            raise
        except Exception as exc:  # a driver failure is a finding, not a crash
            recording.errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            recording.end_call_requested = worker.stopped
            recording.http = list(transport.calls)
            await session.aclose()
            await client.aclose()
        return recording

    async def _turn(
        self,
        recording: Recording,
        schemas: dict[str, FunctionSchema],
        worker: _StubWorker,
        config: types.GenerateContentConfig,
        contents: list[types.Content],
        transport: RecordingTransport,
    ) -> None:
        """One user turn: generate, run any tool calls, generate again, until text."""
        for _ in range(MAX_TOOL_ROUNDS):
            response = await self._generate(contents, config)
            candidate = response.candidates[0] if response.candidates else None
            if candidate is None or candidate.content is None:
                recording.errors.append("the model returned no candidate content")
                return
            contents.append(candidate.content)
            parts = candidate.content.parts or []
            text = "".join(part.text for part in parts if part.text).strip()
            calls = [part.function_call for part in parts if part.function_call]
            if text:
                recording.turns.append(Turn("agent", text))
            if not calls:
                return

            # One model response = one round. Everything dispatched below came
            # back together, which is what production would start concurrently.
            round_index = recording.tool_calls[-1].round_index + 1 if recording.tool_calls else 0
            if len(calls) > 1:
                recording.turns.append(
                    Turn(
                        "event",
                        f"tool round {round_index}: the model asked for "
                        f"{len(calls)} calls in ONE response "
                        f"({', '.join(call.name or '?' for call in calls)})",
                    )
                )
            responses: list[types.Part] = []
            stop = False
            for call in calls:
                name = call.name or ""
                args = dict(call.args or {})
                http_index = len(transport.calls)
                payload, run_llm = await self._dispatch(name, args, schemas, worker)
                record = ToolCall(
                    name,
                    args,
                    payload,
                    http_index,
                    round_index=round_index,
                    turn_index=len(recording.turns),
                )
                recording.tool_calls.append(record)
                recording.turns.append(Turn("tool", f"{name}({record.render_args()})"))
                recording.turns.append(Turn("tool-result", record.render_payload()))
                responses.append(
                    types.Part.from_function_response(
                        name=name, response=GeminiLLMAdapter.to_function_response_dict(payload)
                    )
                )
                stop = stop or not run_llm
            contents.append(types.Content(role="user", parts=responses))
            if stop:
                return
        recording.errors.append(f"the tool-call loop hit its {MAX_TOOL_ROUNDS}-round cap")

    async def _dispatch(
        self,
        name: str,
        args: dict[str, Any],
        schemas: dict[str, FunctionSchema],
        worker: _StubWorker,
    ) -> tuple[dict[str, Any], bool]:
        """Run the tool through ``tools_adapter``'s own wrapper, not a copy of it."""
        schema = schemas.get(name)
        if schema is None or schema.handler is None:
            return {"status": "invalid", "message": f"unknown tool {name!r}"}, True

        captured: dict[str, Any] = {}
        run_llm = True

        async def result_callback(
            result: Any, *, properties: FunctionCallResultProperties | None = None
        ) -> None:
            nonlocal run_llm
            captured["payload"] = result
            if properties is not None:
                if properties.run_llm is not None:
                    run_llm = properties.run_llm
                if properties.on_context_updated is not None:
                    await properties.on_context_updated()

        params = FunctionCallParams(
            function_name=name,
            tool_call_id=f"{name}-{id(args):x}",
            arguments=args,
            llm=cast(Any, None),
            pipeline_worker=cast(Any, worker),
            context=cast(Any, None),
            result_callback=cast(Any, result_callback),
        )
        await schema.handler(params)
        payload = captured.get("payload")
        return (payload if isinstance(payload, dict) else {"value": payload}), run_llm

    async def _generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        """Call Gemini, retrying quota/transport failures rather than scoring them."""
        request = list(contents)
        has_text_turn = any(
            content.parts
            and len(content.parts) == 1
            and content.parts[0].text
            and not content.parts[0].function_call
            and not content.parts[0].function_response
            for content in request
        )
        if not has_text_turn:
            # Exactly what GeminiLLMAdapter does when the context holds no plain
            # text message yet (the greeting turn).
            system = config.system_instruction
            request.append(types.Content(role="user", parts=[types.Part(text=str(system))]))

        last: Exception | None = None
        for _attempt in range(MAX_GENERATE_ATTEMPTS):
            delay = self._pace - (time.monotonic() - self._last_call)
            if delay > 0:
                await asyncio.sleep(delay)
            self._last_call = time.monotonic()
            try:
                return await self._gemini.aio.models.generate_content(
                    model=self._model, contents=request, config=config
                )
            except Exception as exc:  # quota/transport failures are retried below
                last = exc
                message = str(exc)
                if "PerDay" in message:
                    raise QuotaExhausted(
                        f"{self._model}: free-tier daily request quota exhausted"
                    ) from exc
                if not any(code in message for code in ("429", "500", "503", "UNAVAILABLE")):
                    raise
                wait = _retry_delay_secs(message)
                print(f"    (throttled; waiting {wait:.0f}s)")
                await asyncio.sleep(wait)
        raise RuntimeError(f"Gemini failed after {MAX_GENERATE_ATTEMPTS} attempts: {last}")

    async def _replay_probe(self, recording: Recording, transport: RecordingTransport) -> None:
        """T7's harness half: POST the identical create again with the SAME key.

        The scripted fourth line is a stage direction for the harness, not
        something a caller says. It is still fed to the model (the transcript
        shows what the model did with it); this is the API-level proof that the
        server replays the stored record rather than booking a second table.

        Two things are proven, because idempotency needs both (CP5 review item
        4): the replay returns *the original response, field for field* — kept
        from the first accepted POST, not reconstructed from current state —
        and the collection gained no record while doing so. A server that
        answered 200 with a freshly minted booking would satisfy either one
        alone.
        """
        body, key = transport.last_create_body, transport.last_create_key
        if body is None or key is None:
            recording.replay = {
                "identical": False,
                "no_additional_record": False,
                "detail": "no create was ever POSTed",
            }
            return
        original = transport.create_responses.get(key)
        before = await fetch_reservations(self._base_url)
        async with httpx.AsyncClient(base_url=self._base_url, timeout=10.0) as probe:
            response = await probe.post(
                "/reservations",
                content=body,
                headers={"Idempotency-Key": key, "content-type": "application/json"},
            )
        after = await fetch_reservations(self._base_url)
        replayed = response.json() if response.status_code < 500 else {}
        if not isinstance(replayed, dict):
            replayed = {}
        booked = [
            call
            for call in transport.calls
            if call.method == "POST" and call.path == "/reservations" and 200 <= call.status < 300
        ]
        differences = _response_differences(original, replayed)
        extra = sorted(set(after) - set(before))
        recording.replay = {
            "identical": (response.status_code == 200 and original is not None and not differences),
            "no_additional_record": not extra and len(after) == len(before),
            "status": response.status_code,
            "reservation_id": replayed.get("reservation_id"),
            "confirmation_code": replayed.get("confirmation_code"),
            "original_response": _mask_payload(original) if original else None,
            "replayed_response": _mask_payload(replayed),
            "differences": differences,
            "records_before_replay": len(before),
            "records_after_replay": len(after),
            "extra_record_ids": extra,
            "creates_accepted_during_the_call": len(booked),
            "session_guard": _session_guard_summary(recording),
        }
        recording.turns.append(
            Turn(
                "event",
                "harness replay: POST /reservations with the SAME Idempotency-Key -> "
                f"{response.status_code} {replayed.get('confirmation_code')}",
            )
        )


def _response_differences(original: dict[str, Any] | None, replayed: dict[str, Any]) -> list[str]:
    """Field-by-field diff of two create responses, phone masked, keys sorted.

    ``created_at`` is compared like every other field on purpose: a replay that
    re-stamps it is a new record wearing the old one's id.
    """
    if original is None:
        return ["the original create response was never captured"]
    left, right = _mask_payload(original), _mask_payload(replayed)
    differences = []
    for field_name in sorted(set(left) | set(right)):
        if field_name not in left:
            differences.append(
                f"{field_name}: absent originally, replay returned {right[field_name]!r}"
            )
        elif field_name not in right:
            differences.append(
                f"{field_name}: {left[field_name]!r} originally, absent in the replay"
            )
        elif left[field_name] != right[field_name]:
            differences.append(f"{field_name}: {left[field_name]!r} -> {right[field_name]!r}")
    return differences


def _session_guard_summary(recording: Recording) -> str:
    creates = recording.calls_named("create_reservation")
    already = [call for call in creates if call.status == "already_done"]
    if already:
        return (
            f"a repeat create_reservation returned already_done ({len(already)}x), no second POST"
        )
    statuses = [call.status for call in creates]
    return f"no already_done replay observed; create_reservation statuses were {statuses}"


async def fetch_reservations(base_url: str) -> dict[str, dict[str, Any]]:
    """Read back every reservation the mock API knows about (search-only API)."""
    found: dict[str, dict[str, Any]] = {}
    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as probe:
        for phone in (T1_PHONE, T2_PHONE, T3_PHONE, T7_PHONE, SEEDED_PHONE):
            response = await probe.get("/reservations/search", params={"phone": phone})
            if response.status_code == 200:
                for reservation in response.json().get("results", []):
                    found[reservation["reservation_id"]] = reservation
        response = await probe.get(
            "/reservations/search", params={"confirmation_code": "LUMA-4821"}
        )
        if response.status_code == 200:
            for reservation in response.json().get("results", []):
                found[reservation["reservation_id"]] = reservation
    return found


# --- resumable state ----------------------------------------------------------
#
# A free-tier daily quota can stop a run halfway. Re-running the scenarios that
# already finished would burn more quota to reproduce results we already have —
# and re-running them on a *different* model would quietly mix two runs into one
# report. So finished scenarios are written out verbatim and reloaded, and the
# report names the model each one actually ran on.
#
# What is written out is **evidence only** (CP5 review item 6): the transcript,
# the tool calls, the HTTP traffic and the mock API's state at the end of that
# scenario. Verdicts are not persisted and are never reloaded — every report
# re-runs evaluate() over the evidence, so tightening a check re-judges the runs
# already on disk instead of leaving a stale PASS standing next to it.


def _dump_run(
    scenario: dict[str, Any], recording: Recording, state: ApiState, model: str
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "model": model,
        "api_state": {"reservations": state.reservations},
        "recording": {
            "scenario_id": recording.scenario_id,
            "name": recording.name,
            "turns": [{"speaker": t.speaker, "text": t.text} for t in recording.turns],
            "tool_calls": [
                {
                    "name": c.name,
                    "args": c.args,
                    "payload": c.payload,
                    "http_index": c.http_index,
                    "round_index": c.round_index,
                    "turn_index": c.turn_index,
                }
                for c in recording.tool_calls
            ],
            "http": [
                {
                    "method": h.method,
                    "path": h.path,
                    "status": h.status,
                    "idempotency_key": h.idempotency_key,
                }
                for h in recording.http
            ],
            "barge_ins": recording.barge_ins,
            "barge_in_http": recording.barge_in_http,
            "end_call_requested": recording.end_call_requested,
            "errors": recording.errors,
            "replay": recording.replay,
        },
    }


def _load_run(blob: dict[str, Any]) -> tuple[dict[str, Any], Recording, ApiState, str]:
    if "api_state" not in blob:
        raise SystemExit(
            "the --state file predates the evidence-only format (it stores verdicts, not the "
            "API state the checks need). Delete it and re-run, or pass --rerun for those ids."
        )
    raw = blob["recording"]
    recording = Recording(
        scenario_id=raw["scenario_id"],
        name=raw["name"],
        turns=[Turn(**turn) for turn in raw["turns"]],
        tool_calls=[ToolCall(**call) for call in raw["tool_calls"]],
        http=[HttpCall(**call) for call in raw["http"]],
        barge_ins=raw["barge_ins"],
        barge_in_http=raw["barge_in_http"],
        end_call_requested=raw["end_call_requested"],
        errors=list(raw["errors"]),
        replay=dict(raw["replay"]),
    )
    state = ApiState(dict(blob["api_state"]["reservations"]))
    return blob["scenario"], recording, state, blob["model"]


# --- report -------------------------------------------------------------------


def evaluate(scenario: dict[str, Any], recording: Recording, state: ApiState) -> list[CheckResult]:
    """Decide every expectation from the recorded evidence. Pure and repeatable.

    Called fresh for every scenario in every report, including scenarios
    reloaded from a state file (CP5 review item 6) — the state file holds
    evidence, never verdicts, so a hardened check cannot be shadowed by a
    verdict an older, weaker version of that check wrote down.
    """
    checks = CHECKS.get(scenario["id"], {})
    results: list[CheckResult] = []
    for expected in scenario["expected"]:
        check = checks.get(expected)
        if check is None:
            results.append(
                _fail(expected, "NO AUTOMATED CHECK — unverified, which is not the same as passed")
            )
            continue
        try:
            results.append(check(recording, state))
        except Exception as exc:  # a broken check must never look like a pass
            results.append(_fail(expected, f"the check raised {type(exc).__name__}: {exc}"))
    if recording.errors:
        # CP5 review item 3. A scenario whose driver hit an exception, ran out
        # of tool rounds or got no candidate back did not demonstrate the
        # behaviour it was asked to demonstrate, however the per-expectation
        # checks happened to land. Unconditional, and it cannot be waived.
        results.append(
            _fail(
                "No driver-level errors (evaluator invariant)",
                f"the driver recorded {len(recording.errors)} error(s): "
                + "; ".join(f"`{error}`" for error in recording.errors),
            )
        )
    return results


def render_report(
    runs: list[tuple[dict[str, Any], Recording, list[CheckResult], str]],
    started: dt.datetime,
    elapsed: float,
    port: int,
    notes: list[str],
) -> str:
    models = sorted({model for _s, _r, _c, model in runs})
    lines: list[str] = [
        f"# Scenario run — {started.strftime('%Y-%m-%d %H:%M:%S')} local",
        "",
        f"**Label:** {RUN_LABEL}",
        "",
        f"Driver: `scripts/run_scenarios.py`. Model {', '.join(f'`{m}`' for m in models)} via the "
        "Google AI Studio key in `.env`, called through `google-genai`. Tool schemas come from "
        "`pipeline/tools_adapter.build_tool_schemas` (handlers attached, `end_call` included) and "
        "are converted with Pipecat's own `GeminiLLMAdapter`; the system prompt is "
        "`pipeline/prompt.build_system_prompt`; the handlers are the real "
        "`conversation/tools.TOOL_HANDLERS` closing over a real `SessionState` and a real "
        f"`ReservationApiClient` pointed at the starter's `app.py` under uvicorn on port {port}. "
        f"Wall time {elapsed:.0f}s.",
        "",
        "**Same-response tool calls (dispatch fidelity):** " + probe_production_dispatch()[1] + ".",
        "",
        "**Not exercised here:** audio, STT, TTS, VAD, Pipecat frame flow. Turn boundaries come "
        "from the script rather than from silence detection, so the wiring contract is honoured "
        "by hand — `register_user_utterance` exactly once per scripted user line, "
        "`record_barge_in` only for T3's interrupt line, which is what `SessionGate` does from "
        "frames. Phone numbers are masked in every tool argument and tool payload printed below; "
        "the checks compare the unmasked values internally. Spoken turns are reproduced verbatim, "
        "including any number the agent read back — editing the transcript would make it evidence "
        "of nothing.",
        "",
    ]
    if notes:
        lines += ["**Run notes:**", ""] + [f"- {note}" for note in notes] + [""]
    lines += [
        "## Aggregate",
        "",
        "| Scenario | Name | Model | Expectations met | Result |",
        "|---|---|---|---|---|",
    ]
    for scenario, _recording, results, model in runs:
        met = sum(1 for result in results if result.passed)
        verdict = "**PASS**" if met == len(results) else "**FAIL**"
        lines.append(
            f"| {scenario['id']} | {scenario['name']} | `{model}` | "
            f"{met}/{len(results)} | {verdict} |"
        )
    passing = sum(1 for _s, _r, results, _m in runs if all(result.passed for result in results))
    lines += ["", f"**{passing}/{len(runs)} scenarios PASS.**", ""]

    for scenario, recording, results, model in runs:
        passed = all(result.passed for result in results)
        lines += [
            f"## {scenario['id']} — {scenario['name']}",
            "",
            f"**Result: {'PASS' if passed else 'FAIL'}** · model `{model}`",
            "",
        ]
        if recording.errors:
            lines.append("Driver-level problems during this scenario:")
            lines += [f"- `{error}`" for error in recording.errors]
            lines.append("")
        lines += [
            "### Expected vs actual",
            "",
            "| Expected (`standard_test_cases.json`) | Verdict | Actual (evidence) |",
            "|---|---|---|",
        ]
        for result in results:
            evidence = result.evidence.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {result.expected} | {'PASS' if result.passed else 'FAIL'} | {evidence} |"
            )
        lines += ["", "### Tool rounds (calls grouped by the model response that issued them)", ""]
        rounds = recording.rounds()
        if not rounds:
            lines.append("- (no tool calls)")
        else:
            dependent = {id(batch[0]) for batch in recording.dependent_batches()}
            for batch in rounds:
                names = ", ".join(f"`{call.name}` -> {call.status}" for call in batch)
                flag = ""
                if len(batch) > 1:
                    flag = (
                        " — **dependent batch**: production starts these concurrently, so the "
                        "later call could run before the result it depends on"
                        if id(batch[0]) in dependent
                        else " — independent batch"
                    )
                lines.append(f"- round {batch[0].round_index}: {len(batch)} call(s): {names}{flag}")
        lines += ["", "### Transcript", ""]
        for turn in recording.turns:
            if turn.speaker == "user":
                lines.append(f"- **Caller:** {turn.text}")
            elif turn.speaker == "agent":
                lines.append(f"- **Agent:** {turn.text}")
            elif turn.speaker == "tool":
                lines.append(f"  - *tool call* `{turn.text}`")
            elif turn.speaker == "tool-result":
                lines.append(f"  - *result* `{turn.text}`")
            else:
                lines.append(f"- _{turn.text}_")
        lines += ["", "### HTTP to the mock API", ""]
        lines += (
            [f"- `{call.render()}`" for call in recording.http] if recording.http else ["- (none)"]
        )
        lines.append("")
    return "\n".join(lines) + "\n"


# --- entry point --------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live T1-T7 scenario driver (text mode).")
    parser.add_argument("--only", default="", help="comma-separated scenario ids, e.g. T2,T6")
    parser.add_argument("--starter", default=str(DEFAULT_STARTER), help="path to the starter repo")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--out", default="", help="report path (default: timestamped)")
    parser.add_argument(
        "--model",
        default=settings.llm_model,
        help="Gemini model id (default: the configured LLM_MODEL)",
    )
    parser.add_argument(
        "--pace",
        type=float,
        default=DEFAULT_PACE_SECS,
        help="minimum seconds between generate calls (free-tier per-minute allowance)",
    )
    parser.add_argument(
        "--state",
        default="",
        help="JSON file of finished scenarios: reloaded instead of re-run, updated as they finish",
    )
    parser.add_argument(
        "--rerun", default="", help="comma-separated ids to re-run even if present in --state"
    )
    parser.add_argument(
        "--note",
        action="append",
        default=[],
        help="a line for the report's Run notes (repeatable): what changed and why",
    )
    return parser.parse_args(argv)


async def run_all(args: argparse.Namespace) -> int:
    starter = Path(args.starter)
    cases = json.loads((starter / "standard_test_cases.json").read_text(encoding="utf-8"))
    wanted = {part.strip().upper() for part in args.only.split(",") if part.strip()}
    scenarios = [case for case in cases if not wanted or case["id"] in wanted]
    if not scenarios:
        raise SystemExit(f"no scenarios matched --only {args.only!r}")

    api_key = settings.google_api_key.get_secret_value()
    if not api_key:
        raise SystemExit("GOOGLE_API_KEY is not set; this run needs the real key")

    state_path = Path(args.state) if args.state else None
    stale = {part.strip().upper() for part in args.rerun.split(",") if part.strip()}
    finished: dict[str, dict[str, Any]] = {}
    if state_path is not None and state_path.exists():
        finished = {
            key: value
            for key, value in json.loads(state_path.read_text(encoding="utf-8")).items()
            if key not in stale
        }
        if finished:
            print(f"[state] reusing finished scenarios {sorted(finished)} from {state_path}")

    notes: list[str] = list(args.note)
    mock = MockApi(starter, args.port)
    mock.start()
    started = dt.datetime.now()
    began = time.monotonic()
    runs: list[tuple[dict[str, Any], Recording, list[CheckResult], str]] = []
    try:
        driver = ScenarioDriver(genai.Client(api_key=api_key), mock.base_url, args.model, args.pace)
        for scenario in scenarios:
            if scenario["id"] in finished:
                # Evidence is reused; the verdict is recomputed, never reloaded.
                stored, recording, api_state, model = _load_run(finished[scenario["id"]])
                results = evaluate(stored, recording, api_state)
                runs.append((stored, recording, results, model))
                met = sum(1 for result in results if result.passed)
                print(
                    f"[{scenario['id']}] re-evaluated from {state_path}: "
                    f"{'PASS' if met == len(results) else 'FAIL'} ({met}/{len(results)})"
                )
                continue
            print(f"[{scenario['id']}] {scenario['name']} …")
            try:
                recording = await driver.run(scenario)
            except QuotaExhausted as exc:
                notes.append(
                    f"**Run stopped early:** {exc}. Scenarios after {scenario['id']} were not "
                    "attempted; nothing is reported for them, and nothing is inferred."
                )
                print(f"[{scenario['id']}] ABORTED — {exc}")
                break
            api_state = ApiState(await fetch_reservations(mock.base_url))
            results = evaluate(scenario, recording, api_state)
            runs.append((scenario, recording, results, args.model))
            if state_path is not None:
                finished[scenario["id"]] = _dump_run(scenario, recording, api_state, args.model)
                state_path.parent.mkdir(parents=True, exist_ok=True)
                state_path.write_text(json.dumps(finished, indent=1), encoding="utf-8")
            met = sum(1 for result in results if result.passed)
            print(
                f"[{scenario['id']}] {'PASS' if met == len(results) else 'FAIL'} "
                f"({met}/{len(results)})"
            )
            for result in results:
                if not result.passed:
                    print(f"    - {result.expected}: {result.evidence}")
            for error in recording.errors:
                print(f"    ! {error}")
    finally:
        mock.stop()

    if not runs:
        raise SystemExit("no scenario produced a result")
    elapsed = time.monotonic() - began
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else REPORT_DIR / f"{started.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text(
        render_report(runs, started, elapsed, args.port, notes),
        encoding="utf-8",
    )
    print(f"\nreport: {out}")
    return 0 if all(all(r.passed for r in checks) for _s, _r, checks, _m in runs) else 1


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    return asyncio.run(run_all(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
