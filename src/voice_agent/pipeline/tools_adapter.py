"""Adapts the framework-agnostic tool layer to Pipecat 1.6 function calling.

``conversation/tool_specs.py`` holds plain JSON-schema dicts and
``conversation/tools.py`` holds plain async handlers. This module is the only
place that knows either of them exists in a Pipecat pipeline:

* each definition becomes a :class:`~pipecat.adapters.schemas.function_schema.FunctionSchema`
  carrying its handler, so ``LLMContext(tools=[...])`` registers it
  automatically — no ``register_function`` bookkeeping;
* each handler is wrapped in a closure over the per-connection
  :class:`~voice_agent.conversation.state.SessionState` and the app-lifespan
  :class:`~voice_agent.reservations.client.ReservationApiClient`, and its
  :class:`~voice_agent.conversation.tools.ToolResult` is delivered to the LLM as
  ``ToolResult.to_dict()``;
* one extra, pipeline-level tool is added: ``end_call``.

The descriptions (including the "you cannot confirm on the caller's behalf"
note) are passed through unchanged — they are part of the safety design, not
decoration.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

import structlog
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import FunctionCallResultProperties
from pipecat.services.llm_service import FunctionCallParams

from voice_agent.conversation.state import SessionState
from voice_agent.conversation.tools import (
    TOOL_DEFINITIONS,
    TOOL_HANDLERS,
    ToolHandler,
    ToolResult,
    ToolStatus,
)
from voice_agent.reservations.client import ReservationApiClient

logger = structlog.get_logger(__name__)

#: Name of the pipeline-level tool that ends the call. Not in
#: ``TOOL_DEFINITIONS``: it touches the pipeline, not the reservation domain.
END_CALL_TOOL_NAME = "end_call"

END_CALL_DESCRIPTION = (
    "Hang up. Call this only after you have already said goodbye out loud and "
    "the caller has nothing further — booking, changing or cancelling must be "
    "finished first. There are no arguments."
)


def tool_result_payload(result: ToolResult) -> dict[str, Any]:
    """The exact payload handed back to Pipecat as a function-call result."""
    return result.to_dict()


def _handler_failure_payload(tool_name: str) -> dict[str, Any]:
    """What the LLM sees when a handler raises. Handlers are not supposed to.

    :mod:`voice_agent.conversation.tools` guarantees every handler returns a
    ``ToolResult``, so reaching this means a genuine bug. The LLM still needs a
    speakable, non-fabricating instruction rather than a dropped tool call.
    """
    return {
        "status": ToolStatus.API_ERROR.value,
        "message": (
            "Something went wrong on my side and nothing was changed. Apologise and offer "
            "to put the caller through to a team member."
        ),
        "tool": tool_name,
        "executed": False,
    }


def _wrap(
    tool_name: str,
    handler: ToolHandler,
    session: SessionState,
    client: ReservationApiClient,
) -> Callable[[FunctionCallParams], Coroutine[Any, Any, None]]:
    """Close a plain ``(session, client, args) -> ToolResult`` handler over its deps."""

    async def call(params: FunctionCallParams) -> None:
        try:
            result = await handler(session, client, dict(params.arguments))
        except Exception:
            logger.exception("TOOL_HANDLER_RAISED", tool=tool_name, session_id=session.session_id)
            await params.result_callback(_handler_failure_payload(tool_name))
            return
        logger.debug(
            "TOOL_RESULT_DELIVERED",
            tool=tool_name,
            session_id=session.session_id,
            status=result.status.value,
        )
        await params.result_callback(tool_result_payload(result))

    call.__name__ = f"call_{tool_name}"
    return call


def _schema_from_definition(
    definition: dict[str, Any],
    session: SessionState,
    client: ReservationApiClient,
) -> FunctionSchema:
    name = definition["name"]
    parameters = definition.get("parameters", {})
    return FunctionSchema(
        name=name,
        description=definition["description"],
        properties=parameters.get("properties", {}),
        required=list(parameters.get("required", [])),
        handler=_wrap(name, TOOL_HANDLERS[name], session, client),
    )


def build_end_call_schema(session: SessionState) -> FunctionSchema:
    """The ``end_call`` tool: graceful pipeline end after the farewell.

    ``run_llm=False`` stops the tool result from triggering another LLM turn
    (there is nothing left to say), and ``on_context_updated`` fires once the
    result has landed in the context — at which point
    :meth:`PipelineWorker.stop_when_done` queues an ``EndFrame``. That frame is
    a control frame, so it travels behind everything already queued: the
    farewell audio drains through the output transport before the pipeline
    shuts down.
    """

    async def call(params: FunctionCallParams) -> None:
        worker = params.pipeline_worker

        async def finish() -> None:
            logger.info("CALL_END_REQUESTED", session_id=session.session_id)
            await worker.stop_when_done()

        await params.result_callback(
            {"status": ToolStatus.OK.value, "message": "Ending the call now. Say nothing further."},
            properties=FunctionCallResultProperties(run_llm=False, on_context_updated=finish),
        )

    call.__name__ = "call_end_call"
    return FunctionSchema(
        name=END_CALL_TOOL_NAME,
        description=END_CALL_DESCRIPTION,
        properties={},
        required=[],
        handler=call,
    )


def build_tool_schemas(session: SessionState, client: ReservationApiClient) -> list[FunctionSchema]:
    """Every tool advertised to the LLM for one call, handlers attached."""
    schemas = [
        _schema_from_definition(definition, session, client) for definition in TOOL_DEFINITIONS
    ]
    schemas.append(build_end_call_schema(session))
    logger.debug(
        "TOOLS_ADAPTED", session_id=session.session_id, tools=[schema.name for schema in schemas]
    )
    return schemas


__all__ = [
    "END_CALL_DESCRIPTION",
    "END_CALL_TOOL_NAME",
    "build_end_call_schema",
    "build_tool_schemas",
    "tool_result_payload",
]
