"""Shared pytest fixtures.

Required env vars are set BEFORE anything under ``voice_agent`` is imported,
so ``pydantic-settings`` reads them when the module-level ``Settings()``
singleton is constructed (env-override-before-import pattern).

The reservation-API integration tests load the REAL starter mock app
in-process (not a hand-rolled stub) via ``importlib.util.spec_from_file_location``
and serve it to ``ReservationApiClient`` through ``httpx.ASGITransport`` — no
network socket involved, but the exact contract code under test.

:func:`run_pipeline` is the same idea one layer down: pipeline tests run a real
``PipelineWorker`` on a real ``WorkerRunner`` with real ``asyncio`` scheduling,
because the CP4 review's two MUST-FIX findings were both ordering races that a
test calling handlers directly cannot see.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

os.environ.setdefault("GOOGLE_API_KEY", "test-google-key")
os.environ.setdefault("DEEPGRAM_API_KEY", "test-deepgram-key")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("SARVAM_API_KEY", "test-sarvam-key")
os.environ.setdefault("RESERVATION_API_BASE_URL", "http://test")
os.environ.setdefault("REFERENCE_TODAY", "2026-08-13")
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("LOG_FORMAT", "console")

import httpx
import pytest
from pipecat.frames.frames import EndFrame, Frame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from voice_agent.reservations.client import ReservationApiClient

# Default: the starter is a sibling of this repo's root
# (<repo>/../parse_voice_assessment_starter/app.py). Override with the
# MOCK_API_APP_PATH env var when the starter lives somewhere else.
_DEFAULT_MOCK_APP_PATH = (
    Path(__file__).resolve().parents[2] / "parse_voice_assessment_starter" / "app.py"
)
_MOCK_APP_PATH = (
    Path(os.environ["MOCK_API_APP_PATH"])
    if "MOCK_API_APP_PATH" in os.environ
    else _DEFAULT_MOCK_APP_PATH
)

if not _MOCK_APP_PATH.is_file():
    # Fail collection immediately with a clear, actionable message rather than
    # letting every test using the mock_app/api_client fixtures fail one by
    # one with an opaque spec-loader error.
    raise pytest.UsageError(
        f"Mock API starter app.py not found at {_MOCK_APP_PATH}. Set the "
        "MOCK_API_APP_PATH environment variable to the starter's app.py path, "
        "or place the starter repo as a sibling of this repo's root "
        "(<repo>/../parse_voice_assessment_starter/app.py)."
    )


def _load_mock_app() -> ModuleType:
    spec = importlib.util.spec_from_file_location("luma_mock_api", _MOCK_APP_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def mock_app() -> ModuleType:
    """The real starter mock API, imported once per test session."""
    return _load_mock_app()


@pytest.fixture
async def api_client(mock_app: ModuleType) -> AsyncIterator[ReservationApiClient]:
    """A ``ReservationApiClient`` wired to the in-process mock app, reset before and after."""
    transport = httpx.ASGITransport(app=mock_app.app)
    client = ReservationApiClient(base_url="http://test", transport=transport)
    await client.admin_reset()
    try:
        yield client
    finally:
        await client.admin_reset()
        await client.aclose()


# --- real-pipeline harness ---------------------------------------------------

#: Pause after each queued frame, in seconds. Long enough for the frame to reach
#: every processor and for any same-turn broadcast to come back, short enough
#: that a whole test module still runs in well under a second.
SETTLE_SECS = 0.05


@dataclass(slots=True)
class Step:
    """One frame to queue into a running pipeline, plus how long to wait after it.

    ``direction`` matters: a downstream frame enters at the head of the
    pipeline, an upstream frame at the tail — which is how a processor placed
    mid-pipeline sees the two halves of a Pipecat broadcast.
    """

    frame: Frame
    direction: FrameDirection = FrameDirection.DOWNSTREAM
    settle: float = SETTLE_SECS


class Recorder(FrameProcessor):
    """A tail processor that snapshots state at the moment a frame reaches it.

    ``probe`` is called with each frame that matches ``watch`` and its return
    value is appended to :attr:`readings`. That is the whole point of the
    pipeline tests: the assertion is about what was true *when the frame
    arrived*, not what is true after the pipeline has drained.

    Runs in Pipecat's ``enable_direct_mode`` (the same thing pipecat's own
    ``run_test`` sink does), so the probe executes inside the upstream
    processor's ``push_frame`` rather than whenever a queue happens to be
    drained. The pipeline around it is fully real; this only removes the probe's
    own scheduling from the measurement, which is what makes "was the session
    already updated when this frame was pushed at the LLM?" a deterministic
    question instead of a coin toss.
    """

    def __init__(self, watch: type[Frame] | tuple[type[Frame], ...], probe, **kwargs: object):
        super().__init__(enable_direct_mode=True, **kwargs)
        self._watch = watch
        self._probe = probe
        self.readings: list = []
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.frames.append(frame)
            if isinstance(frame, self._watch):
                self.readings.append(self._probe(frame))
        await self.push_frame(frame, direction)


@dataclass(slots=True)
class PipelineRun:
    """What a :func:`run_pipeline` call produced."""

    worker: PipelineWorker
    ran_to_completion: bool = False
    steps_completed: int = 0
    extra: dict = field(default_factory=dict)


async def run_pipeline(
    processors: Sequence[FrameProcessor],
    steps: Sequence[Step],
    *,
    send_end_frame: bool = True,
    timeout: float = 10.0,
    lead_in: float = 0.05,
) -> PipelineRun:
    """Run ``processors`` as a real pipeline and queue ``steps`` into it.

    A real :class:`~pipecat.pipeline.worker.PipelineWorker` on a real
    :class:`~pipecat.workers.runner.WorkerRunner`: every processor gets its own
    input/process tasks, system frames really do jump the queue, and event
    handlers really do run detached. Returns once the worker has finished.
    """
    worker = PipelineWorker(
        Pipeline(list(processors)),
        params=PipelineParams(),
        cancel_on_idle_timeout=False,
        enable_rtvi=False,
    )
    run = PipelineRun(worker=worker)

    async def drive() -> None:
        await asyncio.sleep(lead_in)  # let the runner get ahead of the first frame
        for step in steps:
            await worker.queue_frame(step.frame, step.direction)
            run.steps_completed += 1
            await asyncio.sleep(step.settle)
        if send_end_frame:
            await worker.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    async with asyncio.timeout(timeout):
        await asyncio.gather(runner.run(), drive())
    run.ran_to_completion = True
    return run
