"""Latency observer: synthetic MetricsFrames in, correct percentiles out."""

from __future__ import annotations

import time

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    InterruptionFrame,
    MetricsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, TTFBMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.pipeline.latency_observer import (
    END_TO_END_STAGE,
    LLM_STAGE,
    STT_STAGE,
    TTS_STAGE,
    LatencyObserver,
    percentile,
)

pytestmark = pytest.mark.unit


async def _push(
    observer: LatencyObserver,
    frame: Frame,
    direction: FrameDirection = FrameDirection.DOWNSTREAM,
) -> None:
    await observer.on_push_frame(
        FramePushed(source=None, destination=None, frame=frame, direction=direction, timestamp=0)  # type: ignore[arg-type]
    )


def _ttfb(processor: str, seconds: float) -> MetricsFrame:
    return MetricsFrame(data=[TTFBMetricsData(processor=processor, value=seconds)])


@pytest.fixture
def observer() -> LatencyObserver:
    return LatencyObserver("test-session")


@pytest.mark.parametrize(
    ("values", "fraction", "expected"),
    [
        ([5.0], 0.5, 5.0),
        ([5.0], 0.95, 5.0),
        ([1.0, 2.0, 3.0, 4.0], 0.5, 2.0),
        ([1.0, 2.0, 3.0, 4.0], 0.95, 4.0),
        ([float(n) for n in range(1, 101)], 0.5, 50.0),
        ([float(n) for n in range(1, 101)], 0.95, 95.0),
        ([3.0, 1.0, 2.0], 0.5, 2.0),  # unsorted input
    ],
)
def test_percentile_is_nearest_rank(values: list[float], fraction: float, expected: float) -> None:
    assert percentile(values, fraction) == expected


async def test_ttfb_metrics_are_bucketed_by_stage(observer: LatencyObserver) -> None:
    await _push(observer, _ttfb("DeepgramSTTService#0", 0.10))
    await _push(observer, _ttfb("GoogleLLMService#0", 0.40))
    await _push(observer, _ttfb("DeepgramTTSService#0", 0.20))

    assert observer.samples(STT_STAGE) == [100.0]
    assert observer.samples(LLM_STAGE) == [400.0]
    assert observer.samples(TTS_STAGE) == [200.0]


async def test_summary_reports_count_p50_and_p95_per_stage(observer: LatencyObserver) -> None:
    for value in (0.100, 0.200, 0.300, 0.400):
        await _push(observer, _ttfb("DeepgramSTTService#0", value))

    summary = observer.summary()
    assert summary[STT_STAGE] == {"count": 4, "p50_ms": 200.0, "p95_ms": 400.0}
    assert LLM_STAGE not in summary, "stages with no samples are omitted, not reported as zero"


async def test_end_to_end_spans_user_silence_to_first_bot_audio(
    observer: LatencyObserver,
) -> None:
    # VAD confirmed the stop 0.8s ago after 0.3s of required silence, so the
    # caller actually went quiet 1.1s ago.
    await _push(
        observer,
        VADUserStoppedSpeakingFrame(stop_secs=0.3, timestamp=time.time() - 0.8),
    )
    await _push(observer, BotStartedSpeakingFrame())

    samples = observer.samples(END_TO_END_STAGE)
    assert len(samples) == 1
    assert 1000 <= samples[0] < 1500


def test_the_end_to_end_stage_names_itself_as_observer_time() -> None:
    # The reading is taken when this observer dequeues BotStartedSpeakingFrame,
    # not from a frame timestamp, so it carries whatever backlog the observer's
    # own queue had. The name has to say so or the number reads as ground truth.
    assert END_TO_END_STAGE == "end_to_end_observer_time"


async def test_a_second_bot_start_without_a_new_user_turn_is_not_measured(
    observer: LatencyObserver,
) -> None:
    await _push(observer, VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await _push(observer, BotStartedSpeakingFrame())
    await _push(observer, BotStartedSpeakingFrame())

    assert len(observer.samples(END_TO_END_STAGE)) == 1


async def test_a_new_user_turn_discards_a_pending_measurement(
    observer: LatencyObserver,
) -> None:
    await _push(observer, VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await _push(observer, VADUserStartedSpeakingFrame(start_secs=0.2))
    await _push(observer, BotStartedSpeakingFrame())

    assert observer.samples(END_TO_END_STAGE) == []


async def test_an_interruption_discards_a_pending_measurement(
    observer: LatencyObserver,
) -> None:
    await _push(observer, VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await _push(observer, InterruptionFrame())
    await _push(observer, BotStartedSpeakingFrame())

    assert observer.samples(END_TO_END_STAGE) == []


async def test_zero_valued_and_unclassifiable_metrics_are_dropped(
    observer: LatencyObserver,
) -> None:
    await _push(observer, _ttfb("DeepgramSTTService#0", 0.0))
    await _push(observer, _ttfb("SomeOtherProcessor#0", 0.5))
    await _push(
        observer,
        MetricsFrame(data=[ProcessingMetricsData(processor="GoogleLLMService#0", value=0.9)]),
    )

    assert observer.summary() == {}


async def test_repeated_sightings_of_one_frame_count_once(observer: LatencyObserver) -> None:
    frame = _ttfb("DeepgramTTSService#0", 0.25)
    for _ in range(5):  # one per processor hop
        await _push(observer, frame)

    assert observer.samples(TTS_STAGE) == [250.0]


async def test_upstream_and_unrelated_frames_are_ignored(observer: LatencyObserver) -> None:
    await _push(observer, _ttfb("DeepgramSTTService#0", 0.1), direction=FrameDirection.UPSTREAM)
    await _push(observer, TranscriptionFrame(text="hi", user_id="u", timestamp="t"))

    assert observer.summary() == {}


async def test_samples_are_bounded_per_stage() -> None:
    observer = LatencyObserver("bounded", max_samples=3)
    for value in (0.1, 0.2, 0.3, 0.4, 0.5):
        await _push(observer, _ttfb("DeepgramSTTService#0", value))

    assert observer.samples(STT_STAGE) == [300.0, 400.0, 500.0]


async def test_log_summary_returns_the_same_report(observer: LatencyObserver) -> None:
    await _push(observer, _ttfb("GoogleLLMService#0", 0.5))
    assert observer.log_summary() == observer.summary()
