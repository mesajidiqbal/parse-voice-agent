"""Per-session latency capture from Pipecat ``MetricsFrame`` data.

Four series are kept, all in milliseconds:

* ``stt`` / ``llm`` / ``tts`` — time-to-first-byte per stage, from
  :class:`~pipecat.metrics.metrics.TTFBMetricsData` (requires
  ``PipelineParams(enable_metrics=True)``; each service reports its own).
* ``end_to_end_observer_time`` — roughly the number the caller feels: from the
  moment the user really stopped speaking (``VADUserStoppedSpeakingFrame.timestamp``
  minus the ``stop_secs`` of silence the VAD had to observe first) to
  ``BotStartedSpeakingFrame``, which the output transport emits when the first
  TTS audio goes out.

  The name carries a caveat, deliberately (CP4 review item 7). The start of that
  interval is a frame *timestamp*, but the end is ``time.time()`` read when this
  observer dequeues the frame — observers are drained from their own
  ``asyncio.Queue`` by their own task, so a busy pipeline adds its queue backlog
  to every sample. The number is therefore an upper bound on the real
  speech-to-speech latency, not the latency itself, and it is labelled that way
  so a reader never mistakes it for a frame-to-frame measurement.
  ``BotStartedSpeakingFrame`` carries no timestamp field in 1.6, so closing that
  gap means adding one upstream or timestamping from an in-pipeline processor;
  neither is worth a hop on the audio path for a demo metric.

Samples are bounded per series, so a long call cannot grow this without limit.
Each sample logs ``STAGE_LATENCY`` at DEBUG; :meth:`LatencyObserver.log_summary`
emits one ``CALL_LATENCY_SUMMARY`` at INFO when the session ends. No Prometheus,
no OTel — the numbers are read from the log line of the run that produced them.
"""

from __future__ import annotations

import math
import time
from collections import deque

import structlog
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterruptionFrame,
    MetricsFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection

logger = structlog.get_logger(__name__)

STT_STAGE = "stt"
LLM_STAGE = "llm"
TTS_STAGE = "tts"
#: Labelled observer-time on purpose: measured at observer-dequeue, not from a
#: frame timestamp, so it includes any observer-queue backlog. See the module
#: docstring.
END_TO_END_STAGE = "end_to_end_observer_time"

STAGES: tuple[str, ...] = (STT_STAGE, LLM_STAGE, TTS_STAGE, END_TO_END_STAGE)

#: Samples kept per stage. ~200 turns is far more than one phone call.
MAX_SAMPLES = 200


def _stage_for_processor(processor: str) -> str | None:
    """Classify a Pipecat processor name (e.g. ``"DeepgramSTTService#0"``)."""
    name = processor.upper()
    if "STT" in name:
        return STT_STAGE
    if "TTS" in name:
        return TTS_STAGE
    if "LLM" in name:
        return LLM_STAGE
    return None


def percentile(samples: list[float], fraction: float) -> float:
    """Nearest-rank percentile of an unsorted list. ``samples`` must be non-empty.

    Nearest rank (``ceil(fraction * n)``) rather than an interpolating variant:
    every reported number is a latency that was actually measured, which is what
    a latency table should claim.
    """
    ordered = sorted(samples)
    rank = max(1, min(len(ordered), math.ceil(fraction * len(ordered))))
    return ordered[rank - 1]


class LatencyObserver(BaseObserver):
    """Collects per-stage TTFB and end-to-end response latency for one session."""

    def __init__(
        self, session_id: str, *, max_samples: int = MAX_SAMPLES, **kwargs: object
    ) -> None:
        super().__init__(**kwargs)
        self._session_id = session_id
        self._samples: dict[str, deque[float]] = {
            stage: deque(maxlen=max_samples) for stage in STAGES
        }
        self._seen: set[int] = set()
        self._history: deque[int] = deque(maxlen=256)
        self._user_stopped_at: float | None = None

    # --- collection -------------------------------------------------------

    def _first_sighting(self, frame_id: int) -> bool:
        if frame_id in self._seen:
            return False
        self._seen.add(frame_id)
        self._history.append(frame_id)
        if len(self._seen) > len(self._history):
            self._seen = set(self._history)
        return True

    async def on_push_frame(self, data: FramePushed) -> None:
        """Accumulate latency samples from the frames flowing downstream."""
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame = data.frame
        if not isinstance(
            frame,
            MetricsFrame
            | VADUserStartedSpeakingFrame
            | VADUserStoppedSpeakingFrame
            | BotStartedSpeakingFrame
            | InterruptionFrame,
        ):
            return
        if not self._first_sighting(frame.id):
            return

        if isinstance(frame, MetricsFrame):
            self._handle_metrics(frame)
        elif isinstance(frame, VADUserStartedSpeakingFrame | InterruptionFrame):
            # A new user turn (or a cancelled bot turn) makes any pending
            # end-to-end measurement meaningless; the next one starts fresh.
            self._user_stopped_at = None
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_stopped_at = frame.timestamp - frame.stop_secs
        else:  # BotStartedSpeakingFrame
            if self._user_stopped_at is not None:
                # `time.time()` here is observer-dequeue time, not the frame's
                # own time — hence the stage name. See the module docstring.
                self._record(END_TO_END_STAGE, (time.time() - self._user_stopped_at) * 1000)
                self._user_stopped_at = None

    def _handle_metrics(self, frame: MetricsFrame) -> None:
        for entry in frame.data:
            if not isinstance(entry, TTFBMetricsData) or entry.value <= 0:
                continue
            stage = _stage_for_processor(entry.processor)
            if stage is None:
                continue
            self._record(stage, entry.value * 1000, processor=entry.processor)

    def _record(self, stage: str, value_ms: float, processor: str | None = None) -> None:
        self._samples[stage].append(value_ms)
        logger.debug(
            "STAGE_LATENCY",
            session_id=self._session_id,
            stage=stage,
            processor=processor,
            value_ms=round(value_ms, 1),
        )

    # --- reporting ---------------------------------------------------------

    def samples(self, stage: str) -> list[float]:
        """The retained samples for ``stage``, oldest first."""
        return list(self._samples[stage])

    def summary(self) -> dict[str, dict[str, float | int]]:
        """``{stage: {"count", "p50_ms", "p95_ms"}}`` for every stage with data."""
        report: dict[str, dict[str, float | int]] = {}
        for stage in STAGES:
            values = list(self._samples[stage])
            if not values:
                continue
            report[stage] = {
                "count": len(values),
                "p50_ms": round(percentile(values, 0.50), 1),
                "p95_ms": round(percentile(values, 0.95), 1),
            }
        return report

    def log_summary(self) -> dict[str, dict[str, float | int]]:
        """Emit ``CALL_LATENCY_SUMMARY`` at INFO. Called once, at session end."""
        report = self.summary()
        logger.info("CALL_LATENCY_SUMMARY", session_id=self._session_id, stages=report)
        return report


__all__ = [
    "END_TO_END_STAGE",
    "LLM_STAGE",
    "MAX_SAMPLES",
    "STAGES",
    "STT_STAGE",
    "TTS_STAGE",
    "LatencyObserver",
    "percentile",
]
