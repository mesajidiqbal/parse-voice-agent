# Checkpoint 1 — architecture and assessment plan

Review the Parse AI starter package and design a small, reliable real-time voice reservation agent
for Luma Bistro. Do not modify the starter. Keep the design plausible for a 4–6 hour assessment and
prefer a narrow working path over infrastructure breadth.

Produce the initial repository skeleton and an architecture plan covering:

- browser WebRTC transport with streaming STT, function-calling LLM, and streaming TTS;
- Pipecat as the voice pipeline, with Deepgram and Gemini as the evaluated defaults;
- a plain-Python conversation safety core separated from Pipecat and HTTP I/O;
- reservation workflows for create, modify, cancel, retry, duplicate prevention, and handoff;
- explicit confirmation before every mutation;
- structured logging, latency measurement, testing, security, scaling, and known limitations.

Map every assessment requirement and standard scenario to a component and test strategy. Record
major trade-offs, especially why session state is in memory, why WebRTC is the only transport, and
why business and mutation safety rules must be enforced in code rather than only in the prompt.
