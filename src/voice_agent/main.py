"""FastAPI app: browser demo page, health, and the SmallWebRTC signalling endpoints.

One process owns:

* exactly one :class:`~voice_agent.reservations.client.ReservationApiClient` for
  the whole lifespan (CP2 review item 7 — handlers never create their own), and
* one :class:`~pipecat.transports.smallwebrtc.request_handler.SmallWebRTCRequestHandler`
  that maps offers to peer connections.

Each accepted offer starts one background call: a fresh ``SessionState``, a
pipeline built around that connection, and — when the call ends, however it ends
— ``session.aclose()`` plus one latency summary line.

The signalling contract (``POST``/``PATCH /api/offer``) is the one the installed
1.6 transport expects; it mirrors ``pipecat.runner.run``'s own routes so the
bundled Pipecat clients would work against this app unchanged.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog
from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import FileResponse
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    ConnectionMode,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from voice_agent.conversation.state import new_session
from voice_agent.core.config import settings
from voice_agent.core.logging_setup import configure_logging
from voice_agent.pipeline.builder import VoiceCall, build_call
from voice_agent.reservations.client import ReservationApiClient

logger = structlog.get_logger(__name__)

CLIENT_PAGE = Path(__file__).parent / "static" / "client.html"

#: Not 8000: that is the mock reservation API's port.
DEFAULT_PORT = 7860


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the process-wide resources: logging, one API client, one WebRTC handler."""
    configure_logging()
    app.state.reservation_client = ReservationApiClient()
    # SINGLE, not the 1.6 default MULTIPLE: this demo is one caller at a time.
    # In SINGLE mode a second offer arriving while a connection is live is
    # refused at signalling time (HTTP 400 from the request handler) instead of
    # quietly starting a second pipeline; a re-offer carrying the live `pc_id`
    # still renegotiates the existing connection, so reconnects keep working.
    app.state.webrtc = SmallWebRTCRequestHandler(connection_mode=ConnectionMode.SINGLE)
    logger.info(
        "AGENT_STARTED",
        reservation_api=settings.reservation_api_base_url,
        llm_provider=settings.llm_provider,
        stt_provider=settings.stt_provider,
        tts_provider=settings.tts_provider,
    )
    try:
        yield
    finally:
        await app.state.webrtc.close()
        await app.state.reservation_client.aclose()
        logger.info("AGENT_STOPPED")


app = FastAPI(title="Luma Bistro voice agent", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def client_page() -> FileResponse:
    """The single-file browser demo (mic capture + WebRTC + audio playback)."""
    return FileResponse(CLIENT_PAGE, media_type="text/html")


@app.get("/health")
async def health() -> dict[str, Any]:
    """Agent health plus reservation-API reachability.

    Always 200: the agent being up is a different fact from the reservation API
    being up, and a monitoring check that cannot distinguish them is useless.
    A reservation API that is down is reported as a degraded dependency.
    """
    client: ReservationApiClient = app.state.reservation_client
    try:
        response = await client.health()
        reservation_api: str = response.status
    except Exception as exc:
        logger.warning("RESERVATION_API_UNREACHABLE", error_type=type(exc).__name__)
        reservation_api = "unreachable"
    return {
        "agent": "ok",
        "reservation_api": reservation_api,
        "degraded": reservation_api != "ok",
    }


@app.post("/api/offer")
async def offer(request: SmallWebRTCRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    """Answer a browser SDP offer and start the call in the background."""
    handler: SmallWebRTCRequestHandler = app.state.webrtc
    client: ReservationApiClient = app.state.reservation_client

    async def on_connection(connection: SmallWebRTCConnection) -> None:
        background_tasks.add_task(run_call, connection, client)

    answer = await handler.handle_web_request(
        request=request, webrtc_connection_callback=on_connection
    )
    if answer is None:
        # handle_web_request raises on real failures; None means "no answer yet",
        # which the client should treat as a retryable signalling failure.
        logger.warning("WEBRTC_NO_ANSWER")
        return {}
    return answer


@app.patch("/api/offer")
async def ice_candidate(request: SmallWebRTCPatchRequest) -> dict[str, str]:
    """Accept trickled ICE candidates for an existing peer connection."""
    handler: SmallWebRTCRequestHandler = app.state.webrtc
    await handler.handle_patch_request(request)
    return {"status": "success"}


async def run_call(connection: SmallWebRTCConnection, client: ReservationApiClient) -> None:
    """Run one caller's pipeline from connect to disconnect.

    ``build_call`` is inside the ``try`` on purpose: assembly constructs the
    STT/LLM/TTS services and the transport, any of which can raise on a bad key
    or an unsupported sample rate. Outside the ``try`` that failure would leak
    the session — it is already bound to the log context and holds the
    confirmation machine — and skip the latency summary. Inside, every exit path
    closes the session, and the summary is emitted whenever there is an observer
    to emit it (there is none if assembly failed before building one).
    """
    session = new_session()
    call: VoiceCall | None = None
    try:
        call = build_call(connection, session, client)
        await call.run()
    except Exception:
        logger.exception("CALL_FAILED", session_id=session.session_id, assembled=call is not None)
    finally:
        await session.aclose()
        if call is not None:
            call.latency.log_summary()


__all__ = ["DEFAULT_PORT", "app", "lifespan", "run_call"]
