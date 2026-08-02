"""Deterministic failure-path tests for ``ReservationApiClient``.

Unlike ``test_reservations_client.py`` (which drives the real in-process
starter mock app), these tests use a small scripted transport that returns a
fixed, ordered sequence of responses/exceptions and counts every request it
receives. That lets us assert exact request counts and retry/no-retry
behavior for scenarios the real mock API can't easily produce on demand
(double-503, a create/update timeout, a cancel timeout-then-success, and an
unmapped 5xx) without relying on timing or server-side state.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from structlog.testing import capture_logs

from voice_agent.reservations.client import ReservationApiClient
from voice_agent.reservations.schemas import (
    ReservationCreateRequest,
    ReservationUpdateRequest,
    TemporaryAPIError,
    UncertainWriteError,
    UnexpectedApiError,
)

pytestmark = pytest.mark.unit


class ScriptedTransport(httpx.AsyncBaseTransport):
    """Plays back a fixed script of responses/exceptions, in order, one per request.

    Each scripted step is either an ``httpx.Response`` to return or an
    ``Exception`` instance to raise. ``request_count`` tracks every request
    handled, regardless of whether it was scripted to succeed or fail.
    """

    def __init__(self, steps: list[httpx.Response | Exception]) -> None:
        self._steps = list(steps)
        self.request_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.request_count += 1
        if not self._steps:
            raise AssertionError(
                f"ScriptedTransport received an unscripted request #{self.request_count} "
                f"({request.method} {request.url})"
            )
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def _response(status_code: int, json_body: object | None = None) -> httpx.Response:
    return httpx.Response(status_code, json=json_body)


def _reservation_body(reservation_id: str = "res_scripted_1") -> dict:
    return {
        "reservation_id": reservation_id,
        "confirmation_code": "LUMA-TEST",
        "name": "Scripted Tester",
        "phone": "+13105550100",
        "date": "2026-08-20",
        "time": "18:00",
        "party_size": 2,
        "notes": None,
        "status": "confirmed",
        "created_at": "2026-08-20T00:00:00Z",
    }


def _client_with(
    steps: list[httpx.Response | Exception],
) -> tuple[ReservationApiClient, ScriptedTransport]:
    transport = ScriptedTransport(steps)
    client = ReservationApiClient(base_url="http://test", transport=transport)
    return client, transport


# --- (a) read double-503 -> TemporaryAPIError, 2 requests, honors retry_after_ms ----


async def test_read_double_503_raises_temporary_api_error_with_exactly_two_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client, transport = _client_with(
        [
            _response(
                503, {"detail": {"code": "TEMPORARY_UPSTREAM_FAILURE", "retry_after_ms": 250}}
            ),
            _response(
                503, {"detail": {"code": "TEMPORARY_UPSTREAM_FAILURE", "retry_after_ms": 250}}
            ),
        ]
    )

    with pytest.raises(TemporaryAPIError) as exc_info:
        await client.health()

    assert transport.request_count == 2
    assert sleep_calls == [0.25], "must sleep exactly retry_after_ms/1000 seconds, once"
    assert exc_info.value.retry_after_ms == 250


# --- (b) create timeout -> UncertainWriteError, exactly 1 request (no auto-retry) --


async def test_create_timeout_raises_uncertain_write_error_with_exactly_one_request() -> None:
    client, transport = _client_with([httpx.TimeoutException("timed out")])

    payload = ReservationCreateRequest(
        name="Jordan Lee", phone="+13105550199", date="2026-08-20", time="18:00", party_size=2
    )

    with pytest.raises(UncertainWriteError) as exc_info:
        await client.create_reservation(payload, idempotency_key="key-1")

    assert transport.request_count == 1
    assert exc_info.value.operation == "create"
    # The idempotency key must NOT leak into the exception text (item 7): the
    # caller already owns it and re-logging it here would be redundant/noisy.
    assert "key-1" not in str(exc_info.value)


# --- (c) update timeout -> UncertainWriteError, exactly 1 request -------------------


async def test_update_timeout_raises_uncertain_write_error_with_exactly_one_request() -> None:
    client, transport = _client_with([httpx.TimeoutException("timed out")])

    with pytest.raises(UncertainWriteError) as exc_info:
        await client.update_reservation("res_existing_4821", ReservationUpdateRequest(time="19:00"))

    assert transport.request_count == 1
    assert exc_info.value.operation == "update"


# --- (d) cancel timeout then 200 -> success, exactly 2 requests --------------------


async def test_cancel_timeout_then_success_makes_exactly_two_requests() -> None:
    client, transport = _client_with(
        [httpx.TimeoutException("timed out"), _response(200, _reservation_body())]
    )

    result = await client.cancel_reservation("res_scripted_1")

    assert transport.request_count == 2
    assert result.reservation_id == "res_scripted_1"


# --- (e) create 503 -> TemporaryAPIError, no client-side retry (1 request) ---------


async def test_create_503_raises_temporary_api_error_with_exactly_one_request() -> None:
    client, transport = _client_with(
        [_response(503, {"detail": {"code": "TEMPORARY_UPSTREAM_FAILURE", "retry_after_ms": 100}})]
    )

    payload = ReservationCreateRequest(
        name="Jordan Lee", phone="+13105550199", date="2026-08-20", time="18:00", party_size=2
    )

    with pytest.raises(TemporaryAPIError) as exc_info:
        await client.create_reservation(payload, idempotency_key="key-2")

    assert transport.request_count == 1
    assert exc_info.value.retry_after_ms == 100


# --- (f) create unexpected 500 -> UnexpectedApiError -------------------------------


async def test_create_unexpected_500_raises_unexpected_api_error() -> None:
    client, transport = _client_with([_response(500, {"detail": "internal server error"})])

    payload = ReservationCreateRequest(
        name="Jordan Lee", phone="+13105550199", date="2026-08-20", time="18:00", party_size=2
    )

    with pytest.raises(UnexpectedApiError) as exc_info:
        await client.create_reservation(payload, idempotency_key="key-3")

    assert transport.request_count == 1
    assert exc_info.value.status_code == 500
    assert "internal server error" in exc_info.value.body_snippet


# --- (g) the error snippet must not carry PII into a log line ---------------------
#
# UnexpectedApiError is raised from inside @log_operation-decorated methods, so
# its message reaches a logger.exception traceback. Truncating a 200-char
# snippet never made that safe: a body that echoes a reservation puts the phone
# number and the confirmation code in the first eighty characters (CP5 sweep).


async def test_unexpected_error_snippet_masks_phone_and_confirmation_code() -> None:
    echoed = _reservation_body()
    client, _transport = _client_with([_response(500, echoed)])

    with pytest.raises(UnexpectedApiError) as exc_info:
        await client.cancel_reservation("res_scripted_1")

    snippet = exc_info.value.body_snippet
    assert echoed["phone"].lstrip("+") not in snippet
    assert echoed["confirmation_code"] not in snippet
    assert str(exc_info.value).count(echoed["confirmation_code"]) == 0


async def test_search_redacts_both_criteria_from_the_error_parameter_dump() -> None:
    # `log_operation`'s `redact=` names the parameters it must never echo when a
    # call fails. The confirmation code is the credential that authorises modify
    # and cancel, so it belongs there next to the phone number.
    client, _transport = _client_with([_response(500, {"detail": "boom"})])

    with capture_logs() as events, pytest.raises(UnexpectedApiError):
        await client.search(phone="+13105550147", confirmation_code="LUMA-4821")

    params = [event["params"] for event in events if "params" in event]
    assert params, f"expected a parameter dump on the error path, got {events}"
    assert params[0]["phone"] == "<redacted>"
    assert params[0]["confirmation_code"] == "<redacted>"
    assert "LUMA-4821" not in repr(events)
    assert "3105550147" not in repr(events)
