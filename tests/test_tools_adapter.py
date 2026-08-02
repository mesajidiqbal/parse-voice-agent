"""The Pipecat function-calling adapter: schema shape, result payload, end_call.

No pipeline and no LLM here — a fake ``FunctionCallParams`` is enough, because
the adapter's whole job is the translation between two well-defined shapes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import pytest
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import FunctionCallResultProperties

from voice_agent.conversation.state import SessionState, new_session
from voice_agent.conversation.tool_specs import TOOL_DEFINITIONS
from voice_agent.conversation.tools import TOOL_HANDLERS, ToolResult, ToolStatus
from voice_agent.pipeline.tools_adapter import (
    END_CALL_TOOL_NAME,
    build_end_call_schema,
    build_tool_schemas,
    tool_result_payload,
)
from voice_agent.reservations.client import ReservationApiClient

pytestmark = pytest.mark.unit


@dataclass
class _RecordedResult:
    payload: Any = None
    properties: FunctionCallResultProperties | None = None
    calls: int = 0


@dataclass
class _FakeWorker:
    """Stands in for the PipelineWorker; records the graceful-end request."""

    stop_when_done_calls: int = 0

    async def stop_when_done(self) -> None:
        self.stop_when_done_calls += 1


@dataclass
class _FakeParams:
    """Structural stand-in for ``FunctionCallParams`` (a plain dataclass in 1.6)."""

    function_name: str
    arguments: dict[str, Any]
    recorded: _RecordedResult
    pipeline_worker: _FakeWorker
    tool_call_id: str = "call-1"
    llm: Any = None
    context: Any = None
    app_resources: Any = None

    async def result_callback(
        self, result: Any, *, properties: FunctionCallResultProperties | None = None
    ) -> None:
        self.recorded.payload = result
        self.recorded.properties = properties
        self.recorded.calls += 1


@pytest.fixture
def session() -> SessionState:
    return new_session()


@pytest.fixture
async def client() -> AsyncIterator[ReservationApiClient]:
    # Never called in this module: every exercised path fails validation first.
    api_client = ReservationApiClient(base_url="http://unused")
    try:
        yield api_client
    finally:
        await api_client.aclose()


def _schema(schemas: list[FunctionSchema], name: str) -> FunctionSchema:
    return next(schema for schema in schemas if schema.name == name)


def test_every_definition_becomes_a_schema_plus_end_call(
    session: SessionState, client: ReservationApiClient
) -> None:
    schemas = build_tool_schemas(session, client)
    names = [schema.name for schema in schemas]
    assert names == [definition["name"] for definition in TOOL_DEFINITIONS] + [END_CALL_TOOL_NAME]
    assert all(schema.handler is not None for schema in schemas)


def test_schema_preserves_parameters_and_the_confirmation_note(
    session: SessionState, client: ReservationApiClient
) -> None:
    schemas = build_tool_schemas(session, client)
    create = _schema(schemas, "create_reservation")
    definition = next(d for d in TOOL_DEFINITIONS if d["name"] == "create_reservation")

    assert create.properties == definition["parameters"]["properties"]
    assert create.required == definition["parameters"]["required"]
    assert "cannot confirm on the caller's behalf" in create.description
    # The LLM must never be able to assert the caller agreed.
    assert "confirmed" not in create.properties


def test_tool_result_payload_is_the_flat_to_dict_form() -> None:
    result = ToolResult(ToolStatus.UNAVAILABLE, "fully booked", {"alternatives": [], "date": "x"})
    assert tool_result_payload(result) == {
        "status": "unavailable",
        "message": "fully booked",
        "alternatives": [],
        "date": "x",
    }


async def test_handler_result_reaches_the_llm_as_the_tool_result_dict(
    session: SessionState, client: ReservationApiClient
) -> None:
    schemas = build_tool_schemas(session, client)
    cancel = _schema(schemas, "cancel_reservation")
    recorded = _RecordedResult()

    # No reservation selected: the handler refuses in-process, no API call.
    await cancel.handler(
        _FakeParams(
            function_name="cancel_reservation",
            arguments={},
            recorded=recorded,
            pipeline_worker=_FakeWorker(),
        )
    )

    assert recorded.calls == 1
    assert recorded.payload["status"] == ToolStatus.INVALID.value
    assert recorded.payload["needs_tool"] == "find_reservation"
    assert isinstance(recorded.payload["message"], str)


async def test_a_raising_handler_still_returns_a_speakable_result(
    session: SessionState, client: ReservationApiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_args: object, **_kwargs: object) -> ToolResult:
        raise RuntimeError("handler bug")

    monkeypatch.setitem(TOOL_HANDLERS, "request_handoff", boom)
    schemas = build_tool_schemas(session, client)
    recorded = _RecordedResult()

    await _schema(schemas, "request_handoff").handler(
        _FakeParams(
            function_name="request_handoff",
            arguments={"reason": "party of 12"},
            recorded=recorded,
            pipeline_worker=_FakeWorker(),
        )
    )

    assert recorded.payload["status"] == ToolStatus.API_ERROR.value
    assert recorded.payload["executed"] is False


async def test_end_call_ends_the_pipeline_gracefully_without_another_llm_turn(
    session: SessionState,
) -> None:
    schema = build_end_call_schema(session)
    worker = _FakeWorker()
    recorded = _RecordedResult()

    await schema.handler(
        _FakeParams(
            function_name=END_CALL_TOOL_NAME,
            arguments={},
            recorded=recorded,
            pipeline_worker=worker,
        )
    )

    assert recorded.payload["status"] == ToolStatus.OK.value
    assert recorded.properties is not None
    assert recorded.properties.run_llm is False
    # The end is deferred to on_context_updated so the farewell is already in
    # the context (and its audio already queued) before the EndFrame goes out.
    assert worker.stop_when_done_calls == 0
    await recorded.properties.on_context_updated()
    assert worker.stop_when_done_calls == 1


def test_end_call_takes_no_arguments(session: SessionState) -> None:
    schema = build_end_call_schema(session)
    assert schema.properties == {}
    assert schema.required == []
