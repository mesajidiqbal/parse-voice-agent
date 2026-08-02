# Checkpoint 2 — foundation and reservation API

Implement the typed, testable foundation without adding the voice pipeline yet.

Create configuration and structured logging, a Luma Bistro restaurant profile, Pydantic request and
response schemas, and an async HTTP client for every supplied reservation API endpoint. Validate
dates, times, party size, phone numbers, and API error payloads. Reads may retry once for a declared
temporary failure and must honour `retry_after_ms`; writes must not blind-retry. Creation must always
send a caller-operation idempotency key. Mask phone numbers, confirmation codes, and unstructured
error text in logs.

Add hermetic tests against the unmodified starter app for availability, alternatives, lookup,
create replay, modify, cancel, handoff, invalid arguments, 409 conflicts, 422 responses, transient
503 recovery, and client cleanup. Keep all restaurant facts in the profile layer and all HTTP
details in the reservation layer.
