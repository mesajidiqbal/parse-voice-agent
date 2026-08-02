"""``end_call`` on a real pipeline: the farewell drains, then the worker stops.

The CP4 review's point (finding 6) was that the adapter test awaits
``properties.on_context_updated()`` itself, which is the one thing 1.6 does not
do: the assistant aggregator runs that callback in a **detached task** and
cancels any still in flight when it handles the ``EndFrame``. A test that awaits
it inline cannot tell a callback that wins that race from one that loses it.

So this module runs the real thing. A minimal :class:`~pipecat.services.llm_service.LLMService`
subclass — real tool registration from the real ``LLMContext``, real
``run_function_calls``, real ``FunctionCallParams`` carrying the real
``PipelineWorker`` — calls ``end_call`` exactly the way a provider service
would, and the assertions are:

* the pipeline shut itself down (nothing in the test ever queues an
  ``EndFrame``), so the detached callback did reach ``stop_when_done()``;
* the farewell queued before the tool call reached the end of the pipeline, and
  reached it **before** the ``EndFrame`` — that is what "say the goodbye first;
  end_call hangs up" depends on.
"""

from __future__ import annotations

import pytest
from conftest import Recorder, Step, run_pipeline
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    LLMContextFrame,
    TTSSpeakFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService

from voice_agent.conversation.state import SessionState, new_session
from voice_agent.pipeline.tools_adapter import END_CALL_TOOL_NAME, build_end_call_schema

pytestmark = pytest.mark.integration

FAREWELL = "Thanks for calling Luma Bistro. Goodbye."


class _EndCallLLM(LLMService):
    """Calls ``end_call`` once, through 1.6's real function-calling machinery.

    Deliberately not a stub callback: ``run_function_calls`` is what a provider
    service calls, and it is what builds the ``FunctionCallParams`` (with the
    live ``pipeline_worker``) and turns the handler's ``result_callback`` into
    the ``FunctionCallInProgressFrame`` / ``FunctionCallResultFrame`` pair the
    assistant aggregator reacts to.
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and not self.calls:
            self.calls += 1
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name=END_CALL_TOOL_NAME,
                        tool_call_id="call-end-1",
                        arguments={},
                        context=frame.context,
                    )
                ]
            )


@pytest.fixture
def session() -> SessionState:
    return new_session()


def _first_index(frames: list[Frame], frame_type: type[Frame]) -> int:
    return next(i for i, frame in enumerate(frames) if isinstance(frame, frame_type))


async def test_end_call_drains_the_farewell_then_terminates_the_worker(
    session: SessionState,
) -> None:
    context = LLMContext(
        messages=[{"role": "system", "content": "test"}],
        tools=ToolsSchema(standard_tools=[build_end_call_schema(session)]),
    )
    aggregators = LLMContextAggregatorPair(context)
    llm = _EndCallLLM()
    recorder = Recorder(EndFrame, lambda _frame: None)

    run = await run_pipeline(
        [aggregators.user(), llm, recorder, aggregators.assistant()],
        [
            # The farewell is already on its way out when the tool fires — the
            # LLM says goodbye and calls end_call in the same turn.
            Step(TTSSpeakFrame(FAREWELL)),
            Step(LLMContextFrame(context), settle=0.5),
        ],
        # Nothing here queues an EndFrame: if the detached on_context_updated
        # callback never reaches stop_when_done(), this run times out.
        send_end_frame=False,
    )

    assert llm.calls == 1
    assert run.ran_to_completion

    farewell_at = _first_index(recorder.frames, TTSSpeakFrame)
    result_at = _first_index(recorder.frames, FunctionCallResultFrame)
    end_at = _first_index(recorder.frames, EndFrame)
    assert farewell_at < result_at < end_at, (
        "the EndFrame overtook the farewell: the caller would be hung up on mid-goodbye"
    )


async def test_end_call_does_not_ask_the_llm_for_another_turn(session: SessionState) -> None:
    """``run_llm=False``: there is nothing left to say after the farewell.

    Checked on the real pipeline because the aggregator, not the adapter,
    decides whether a tool result triggers another inference — and it would
    push a fresh ``LLMContextFrame`` upstream if it did.
    """
    context = LLMContext(
        messages=[{"role": "system", "content": "test"}],
        tools=ToolsSchema(standard_tools=[build_end_call_schema(session)]),
    )
    aggregators = LLMContextAggregatorPair(context)
    llm = _EndCallLLM()
    recorder = Recorder(EndFrame, lambda _frame: None)

    await run_pipeline(
        [aggregators.user(), llm, recorder, aggregators.assistant()],
        [Step(LLMContextFrame(context), settle=0.5)],
        send_end_frame=False,
    )

    # One context frame: the one the test pushed. A second would mean the tool
    # result had asked for another LLM turn after the goodbye.
    assert llm.calls == 1
    assert sum(isinstance(f, LLMContextFrame) for f in recorder.frames) == 1
