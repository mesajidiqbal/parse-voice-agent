"""App boot: the demo page is served and /health degrades instead of crashing.

``TestClient`` as a context manager runs the real lifespan, so this also proves
the process-wide wiring works: logging configured, exactly one
``ReservationApiClient`` created and closed, WebRTC handler ready in
single-connection mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
import pytest
from fastapi.testclient import TestClient
from pipecat.transports.smallwebrtc.request_handler import ConnectionMode

from voice_agent import main
from voice_agent.conversation.state import new_session
from voice_agent.main import CLIENT_PAGE, app
from voice_agent.reservations.client import ReservationApiClient
from voice_agent.reservations.schemas import HealthResponse, TemporaryAPIError

pytestmark = pytest.mark.integration


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_root_serves_the_browser_demo_page(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "<!doctype html>" in body.lower()
    assert "/api/offer" in body, "the page must know where to send its SDP offer"
    assert "getUserMedia" in body, "the page must capture the microphone"


def test_health_reports_ok_when_the_reservation_api_answers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def healthy(_self: ReservationApiClient) -> HealthResponse:
        return HealthResponse(status="ok")

    monkeypatch.setattr(ReservationApiClient, "health", healthy)

    body = client.get("/health").json()
    assert body == {"agent": "ok", "reservation_api": "ok", "degraded": False}


@pytest.mark.parametrize(
    "failure",
    [
        TemporaryAPIError(500),
        httpx.ConnectError("connection refused"),
        RuntimeError("something unexpected"),
    ],
    ids=["temporary", "connect_error", "unexpected"],
)
def test_health_degrades_instead_of_crashing_when_the_api_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    async def broken(_self: ReservationApiClient) -> HealthResponse:
        raise failure

    monkeypatch.setattr(ReservationApiClient, "health", broken)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "agent": "ok",
        "reservation_api": "unreachable",
        "degraded": True,
    }


def test_offer_endpoint_rejects_a_malformed_body_cleanly(client: TestClient) -> None:
    # No SDP: the signalling contract is enforced before any peer connection is
    # created, so a bad client cannot leave a half-open connection behind.
    response = client.post("/api/offer", json={"type": "offer"})
    assert response.status_code == 422


def test_ice_patch_for_an_unknown_connection_is_a_404(client: TestClient) -> None:
    response = client.patch("/api/offer", json={"pc_id": "nope", "candidates": []})
    assert response.status_code == 404


@dataclass
class _LiveConnection:
    """Stands in for an already-connected peer in the handler's map."""

    pc_id: str = "existing-pc"


def test_the_webrtc_handler_runs_in_single_connection_mode(client: TestClient) -> None:
    assert app.state.webrtc._connection_mode is ConnectionMode.SINGLE


def test_a_second_caller_is_refused_at_signalling_instead_of_getting_a_pipeline(
    client: TestClient,
) -> None:
    # With a call already up, a fresh offer (no pc_id) must be rejected before
    # any peer connection or pipeline is created. In the 1.6 default MULTIPLE
    # mode this would quietly start a second call in the same process.
    app.state.webrtc._pcs_map["existing-pc"] = _LiveConnection()
    try:
        response = client.post("/api/offer", json={"sdp": "v=0", "type": "offer"})
    finally:
        app.state.webrtc._pcs_map.clear()

    assert response.status_code == 400


def test_the_demo_page_styles_a_failed_connection_as_an_error() -> None:
    # The status element's error class is toggled by setStatus, so a caller that
    # sets it after disconnect() has it wiped: the flag has to be plumbed
    # through disconnect itself.
    page = CLIENT_PAGE.read_text(encoding="utf-8")

    assert 'function disconnect(message = "Not connected", { error = false } = {})' in page
    assert "setStatus(message, { error })" in page
    assert "{ error: failed }" in page, "a failed WebRTC state must disconnect as an error"
    assert "#status.error" in page, "the error class must actually be styled"


def test_the_demo_page_shows_a_connecting_state_on_the_button() -> None:
    page = CLIENT_PAGE.read_text(encoding="utf-8")

    assert 'toggle.textContent = "Connecting…"' in page
    assert 'toggle.textContent = "Hang up"' in page


# --- one call's lifecycle -----------------------------------------------------


@dataclass
class _FakeCall:
    """Stands in for the assembled VoiceCall."""

    latency: object
    fail: bool = False
    ran: bool = False

    async def run(self) -> None:
        self.ran = True
        if self.fail:
            raise RuntimeError("transport died mid-call")


@dataclass
class _FakeLatency:
    summaries: int = 0

    def log_summary(self) -> dict:
        self.summaries += 1
        return {}


async def test_a_failure_while_assembling_the_pipeline_still_closes_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # build_call constructs the services and the transport, any of which can
    # raise on a bad key. Outside the try that leaked the session — which holds
    # the confirmation machine and is bound to the log context — for the life of
    # the process.
    session = new_session()
    monkeypatch.setattr(main, "new_session", lambda: session)

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("bad API key")

    monkeypatch.setattr(main, "build_call", explode)

    await main.run_call(connection=None, client=None)  # type: ignore[arg-type]

    assert session.closed is True


async def test_a_failure_during_the_call_closes_the_session_and_still_logs_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = new_session()
    latency = _FakeLatency()
    call = _FakeCall(latency=latency, fail=True)
    monkeypatch.setattr(main, "new_session", lambda: session)
    monkeypatch.setattr(main, "build_call", lambda *_a, **_k: call)

    await main.run_call(connection=None, client=None)  # type: ignore[arg-type]

    assert call.ran is True
    assert session.closed is True
    assert latency.summaries == 1


async def test_a_normal_call_closes_the_session_and_logs_one_latency_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = new_session()
    latency = _FakeLatency()
    monkeypatch.setattr(main, "new_session", lambda: session)
    monkeypatch.setattr(main, "build_call", lambda *_a, **_k: _FakeCall(latency=latency))

    await main.run_call(connection=None, client=None)  # type: ignore[arg-type]

    assert session.closed is True
    assert latency.summaries == 1
