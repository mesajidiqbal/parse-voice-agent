# Checkpoint 6 — live-call safety and delivery

Run the browser pipeline end to end and fix defects that only overlapping speech and real TTS
ordering can expose. Preserve the assessment's explicit-confirmation guarantee.

Prevent confirmation livelock when a caller answers over the end of a readback. Stamp spoken text
with the pending operation at authorship, observe it after transport output, and consider a readback
delivered only when every decision-critical field for that operation is present. Create requires
date, time, and party size; modify requires every changed field; cancel requires identifying booking
content. Do not accept filler speech or a stale turn as delivery, and do not guess when coverage is
uncertain. Bound repeated readbacks with a short closed confirmation question.

Add deterministic greeting warm-up, configurable VAD/turn timing, unified application/provider
logging, and regression tests using the real Pipecat frame ordering. Produce the filled standard
evaluation template, detailed evidence-linked results, architecture answers, and an under-five-minute
demo runbook. Clearly disclose that transport delivery is not a browser playout acknowledgement.
