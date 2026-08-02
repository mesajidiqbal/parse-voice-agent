# Checkpoint 3 — conversation and mutation safety

Build the framework-independent conversation core and tool handlers for availability, create,
lookup, modify, cancel, handoff, and session end.

Mutation tools must not accept a `confirmed` flag. A tool call first proposes an operation and
returns a canonical readback. Code must evaluate the caller's next utterance as approval, rejection,
correction, or unclear, and approval must be single-use. Corrections and barge-in must invalidate
stale proposals. Serialize identical concurrent executions, cache completed fingerprints within the
session, and use a fresh UUID idempotency key for each genuinely confirmed create. Reconcile
uncertain create or modify outcomes without issuing unsafe duplicate writes.

Preserve collected details for a simulated handoff. Enforce opening hours, closed Mondays, slot
boundaries, and maximum party size before network I/O. Add adversarial tests for confirmation
language, repeated calls, cancellation during execution, concurrency, API failures, and all T1–T7
workflow branches. Keep this package free of Pipecat imports.
