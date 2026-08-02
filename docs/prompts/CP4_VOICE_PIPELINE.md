# Checkpoint 4 — real-time voice pipeline

Connect the safety core to a working browser voice experience using the installed Pipecat version.
Verify Pipecat APIs against the installed package rather than memory.

Implement provider builders, the WebRTC FastAPI offer endpoint and demo page, pipeline assembly,
function-tool adaptation, a deterministic greeting, silence handling, graceful end-call behaviour,
and per-call cleanup. The pipeline must stream STT and TTS, allow interruption, and maintain natural
turn taking.

Place confirmation-critical transcript and interruption handling synchronously in the pipeline,
between STT and the user aggregator; do not use an asynchronously drained observer for correctness.
Register each final transcript once and record barge-in only when the bot is actually speaking.
Use observers only for stage TTFB and end-of-speech-to-first-audio measurements, reporting p50/p95
at session close. Add fake-provider and real-pipeline tests for ordering, greeting context, tool
wiring, graceful termination, and application boot. Provide PowerShell launchers for both services.
