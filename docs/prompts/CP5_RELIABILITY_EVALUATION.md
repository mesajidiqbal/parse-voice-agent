# Checkpoint 5 — reliability and standard scenarios

Harden the working voice agent against the assessment's failure cases and create a repeatable
text-mode scenario evaluator using the real mock API and configured LLM.

Run T1–T7 after an API reset and record tool rounds, HTTP calls, final state, duplicate or wrong
writes, and evidence for each expected outcome. Treat scripted lines as caller input, not as trusted
state. Fail the evaluator if tool arguments are not traceable to caller input or API results, if a
mutation occurs in its proposing turn, or if the final API state is wrong. Exercise transient read
retry, invalid arguments, corrections, repeated calls, create reconciliation, and handoff paths in
unit tests.

Improve speakability: short turns, one question at a time, digit-by-digit phone readback, genuine
API alternatives only, and confirmation codes character by character. Keep text-mode scenario
latency labelled unmeasured because it has no microphone, VAD, STT, or TTS path. Perform a PII and
secret sweep and retain only masked evidence required to support the reported results.
