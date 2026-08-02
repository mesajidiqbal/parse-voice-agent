"""The real-time voice pipeline: Pipecat 1.6 wiring around the conversation core.

Everything Pipecat-specific lives here. ``conversation/`` and ``reservations/``
stay framework-agnostic; this package adapts them:

* :mod:`voice_agent.pipeline.providers` — settings -> constructed STT/LLM/TTS
  services (flat dict dispatch, ADR §2).
* :mod:`voice_agent.pipeline.prompt` — the ONLY place restaurant knowledge
  reaches the LLM.
* :mod:`voice_agent.pipeline.tools_adapter` — ``TOOL_DEFINITIONS`` ->
  ``FunctionSchema`` with handlers closing over the session and API client,
  plus the pipeline-level ``end_call`` tool.
* :mod:`voice_agent.pipeline.session_wiring` — the safety-critical glue that
  decides, per event, whether a turn is a normal utterance or a barge-in.
* :mod:`voice_agent.pipeline.latency_observer` — per-stage TTFB + end-to-end
  latency from ``MetricsFrame`` data.
* :mod:`voice_agent.pipeline.builder` — per-connection pipeline assembly.
"""
