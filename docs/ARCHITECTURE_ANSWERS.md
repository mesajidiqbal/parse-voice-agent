# Architecture Questions — Answers

The twelve questions from the assessment starter's `ARCHITECTURE_QUESTIONS.md`, answered against
what this repository actually does. Where an answer rests on a measurement, the measurement's
source file is named; where it rests on an assumption, the assumption is labelled as one.

The README contains the architecture diagram, setup, operational decisions, limitations, and
scaling plan; this document answers the starter package's twelve walkthrough questions directly.

---

## 1. Why this voice framework, STT, LLM, TTS, and transport?

**Framework — Pipecat 1.6.0.** Cascaded real-time voice pipelines are a solved problem with a
small number of mature frameworks, and Pipecat is the one whose frame-level model exposes the
things this assessment is actually graded on: interruption handling, per-stage metrics, and the
ability to insert my own processors into the frame path. That last one turned out to be decisive —
the confirmation safety core needs to observe speech *emerging below the output transport*, and a
framework that only offers callbacks could not have expressed it. 1.6.0 was the latest at build
time; the CP2 dependency spike confirmed it installs and imports cleanly on Windows / Python 3.13
(aiortc 1.15.0, av 17.1.0) before any code was written against it.

**STT — Deepgram `nova-3`.** True streaming with interim and final transcripts, sub-second TTFB
(measured: p50 491.6 ms), a generous free trial, and first-class Pipecat support. Sarvam
(`saaras:v3`) is wired as an alternative and is one config line away, but was never evaluated.

**LLM — Google Gemini, flash tier.** Function calling is the whole interface between the model and
this system, and the flash tier is the latency choice — a voice caller notices a second. It runs on
a free AI Studio key, which matters for an assessment someone else has to reproduce. The default is
`gemini-3.5-flash-lite` specifically because **it is the model the evidence covers**: it is the
only id that completed a full live T1–T7 run on this key *and* has a per-day allowance large
enough to do it again. `gemini-3.6-flash` is the stronger tier and a one-line switch, but it
exhausted its 20-request/day cap mid-run, so its live behaviour is unmeasured and shipping it as
the default would make the evaluation document describe something other than what runs. OpenAI is
wired as an alternative provider.

**TTS — Deepgram `aura-2-helena-en`.** Streaming synthesis, low TTFB (measured: p50 309.2 ms),
same vendor and key as STT which halves the account setup a reader has to do. ElevenLabs was
considered and set aside: its 2026 free tier is web-oriented with a minimal API allowance and an
attribution requirement — not dependable for a dev loop.

**Transport — `SmallWebRTCTransport`, browser mic and speakers.** Real bidirectional audio with
real jitter and real barge-in, served by the same FastAPI process that runs the agent, with no
account, no tunnel and no phone number. Telephony (Twilio/Daily) would add accounts and tunneling
without demonstrating more of the rubric. A WebSocket fallback was fully specified in advance and
deliberately left unbuilt after the spike succeeded — one working transport beats two half-built
ones (CP1 review, findings C15/G5).

**One deliberate non-choice: speech-to-speech models.** The brief requires distinct streaming STT
and TTS, and a cascaded pipeline is also what makes the confirmation gate possible — there is a
text frame to inspect. A speech-to-speech model would have removed the seam the safety design
lives in.

---

## 2. How is session and reservation state stored?

**Reservation state: not stored at all.** The mock API is the single source of truth. No SQLite,
no Redis, no second database, no cache of bookings. Anything the agent says about a reservation
came from an API response in that call.

**Session state: in memory, one `SessionState` per call**
(`conversation/state.py`), created in `main.run_call` and closed on every exit path. It holds the
draft reservation fields collected so far, the pending operation and its typed fingerprint, the
executed-operation cache, the in-flight execution registry, retained idempotency keys, the
turn-generation counter, candidate reservations from a search, and the handoff narrative. Every
transition runs under one per-session `asyncio.Lock`.

**The documented cost:** sessions do not survive an agent restart. That is deliberate for a demo
and it is the item that breaks first in production — see question 9. The narrow fix is durable
storage for `unreconciled_keys` alone, not general session persistence.

---

## 3. How do you cancel generation during barge-in?

Pipecat handles the mechanics: an `InterruptionFrame` cancels the in-flight LLM generation and the
output transport discards whatever audio was still queued. What this project adds is the part that
decides **what the interruption means for pending state**, because getting that wrong broke a live
call.

Three things, in order:

1. **An interruption is not automatically a barge-in.** Pipecat 1.6 broadcasts an
   `InterruptionFrame` at the start of *every* user turn. `SessionWiring` tracks
   `BotStartedSpeakingFrame` / `BotStoppedSpeakingFrame` and only treats it as a barge-in when the
   bot was actually speaking. Without this, the caller's "yes" — which arrives on exactly such a
   turn — would invalidate the confirmation it was answering.
2. **A barge-in keeps collected data and only voids the pending confirmation.** Correcting the
   party size retains the name, phone and date (scenario T3). The turn generation bumps, which is
   what makes a late "yes" unable to resurrect the interrupted proposal.
3. **It only voids a confirmation whose readback was not delivered.** This is the subtle one.
   Keying on "was audio still playing?" livelocked a real call on 2026-08-02: callers answer over
   the tail of a sentence, which raises an interruption, which invalidated the confirmation they
   were answering, so the agent re-read the identical details indefinitely. Keying on *delivery*
   keeps the invariant ("you cannot approve what you have not heard") while letting natural
   overlapping speech work.

`SessionGate` does this from **inside the frame path**, between STT and the user aggregator, not
from an observer. Observers in 1.6 drain from their own queues, so a barge-in seen there can land
after the tool path already read `session.pending`. That was CP4 review finding 1.

---

## 4. How are tool arguments validated?

In layers, none of which trust the model:

- **Schema.** Pydantic models per tool in `conversation/tool_specs.py`. Unknown keys are ignored
  deliberately, so a chatty model cannot fail a call on a stray field.
- **Parse.** `tools._parse_args` turns every `ValidationError` into an `INVALID` result that names
  the missing or bad fields, so the model gets a speakable correction rather than a traceback.
- **Domain normalization.** `normalize_time` ("6 PM" → `18:00`), `resolve_date` (relative dates
  against a configurable `reference_today`, default 2026-08-13), `normalize_phone` (strip
  punctuation, 10-digit US → `+1…`, E.164-ish sanity of 7–15 digits). Each is guarded at its call
  site and each failure has its own reprompt.
- **Business rules, in code, before any API call.** `validate_reservation_request` enforces party
  size 1–8, Monday closed, and 17:00–22:00 hours. A party of twelve never reaches the network — it
  becomes a handoff offer. The model is never trusted to remember a rule that has a safety
  consequence.
- **Slot existence is the API's authority.** The code does not carry a hardcoded grid; a 422
  `INVALID_SLOT` is handled as a graceful conversational outcome.
- **Backstop.** `tools_adapter._handler_failure_payload` returns a speakable result if a handler
  ever raises at all.

**And the argument that does not exist:** mutation tools carry no `confirmed` parameter. The model
has no vocabulary in which to assert that the caller approved something.

---

## 5. How are duplicate writes prevented?

Four independent layers, because a double booking is the failure that matters:

| Layer | Mechanism |
|---|---|
| **Idempotency key** | A random UUID minted per *confirmed instance* — never derived from the fingerprint, so a caller deliberately booking the same table twice is not silently swallowed. Sent as `Idempotency-Key`, reused across retries of that instance, retired on a definitive result |
| **Executed cache** | A repeated identical tool call returns `already_done` with the cached outcome instead of executing. A success purges older cached entries for the same reservation, so a modify chain A→B→C→B is not answered from a stale entry |
| **In-flight registry** | A second mutation arriving while one is in flight is refused (`busy`) or waits on the first's result. The slot is released through `finally`, so a `CancelledError` — which Pipecat raises on barge-in — cannot leak it. That leak was found independently by both reviewers at CP3 |
| **Uncertain-write reconciliation** | An uncertain create is replayed with the **same key**, never a new one. An uncertain PATCH triggers a GET-and-compare across every fingerprinted field, notes included. Cancel is idempotent server-side and retries once |

Measured: **0 duplicate writes across 6 intended state changes** in the T1–T7 evidence run, and the
T7 replay probe confirmed the server returned all 10 fields byte-identical with no new record.

---

## 6. Which failures are retried?

The rule is: **reads retry, writes reconcile.**

| Failure | Policy |
|---|---|
| Read (availability, search) 503 or timeout | Retry **once**, honouring the server's `retry_after_ms`. A second failure becomes a speakable `api_error` carrying retry advice, and feeds a handoff offer |
| Create timeout / unknown outcome | **Replay the same idempotency key** once. Still unknown → retain the key for a human and offer a handoff. Never a second key |
| Create 503 | `TemporaryAPIError`, no blind retry inside the client |
| PATCH uncertain | GET the reservation and compare the target state field by field; only then decide. Never a blind retry |
| Cancel timeout | One retry — cancel is idempotent server-side |
| 409 `SLOT_UNAVAILABLE` | Not a failure. Relay the API's own alternatives |
| 422 `INVALID_SLOT` | Not a failure. A graceful conversational outcome |
| `admin_reset` | Routed through the read-retry path despite being a POST. Deliberate (test-only, idempotent by definition) and flagged as the one place a POST may be auto-retried |

Retry counts are asserted by test, not assumed: `test_client_failure_paths.py` pins "exactly one
request" and "exactly two requests" per case.

---

## 7. How is context preserved during handoff?

`conversation/handoff.py` builds a bounded (600-char) human-readable summary and posts it to
`/handoff`. Three properties matter:

1. **The action lines are composed first and get a reserved budget.** `UNRESOLVED WRITE` and
   `Next:` are the two lines a human actually acts on, so truncation eats the narrative middle
   around them rather than clipping the tail. A CP3 reviewer found the original clipped exactly the
   lines that mattered.
2. **Success is claimed only on a 2xx.** On failure the agent discloses it and the collected state
   is preserved in session state and logs. It never reassures a caller about a transfer that did
   not happen.
3. **The raw phone number is in the payload and nowhere else.** `customer_phone` carries it
   unmasked because a human has to call the guest back; the summary and every log field carry
   `mask_phone` output. Both directions are pinned by test.

The summary carries the intent, the collected fields, what was attempted and what happened, any
unresolved write with its retained idempotency key, and a recommended next action.

---

## 8. Which production metrics and logs matter?

**Latency, per stage, not just end to end.** `CALL_LATENCY_SUMMARY` reports STT / LLM / TTS TTFB
percentiles separately because they have different owners and different fixes. An end-to-end
number alone tells you the call felt slow; the split tells you which vendor to call.

**The confirmation funnel is the metric nobody asks for and everybody needs:**
`CONFIRMATION_PROPOSED` → `READBACK_SPOKEN` → `CONFIRMATION_EVALUATED` → `EXECUTION_FINISHED`. A
drop between any two of those is a *safety* regression, not a performance one. A rise in
`readback_repeats` means callers are being made to listen to details twice. An execution without a
preceding `READBACK_SPOKEN` would be a P1.

**Then the ordinary ones:** tool-call outcomes by status, `RESERVATION_API_*` `elapsed_ms` and
error rates, retry and reconciliation counts, `USER_BARGE_IN` frequency (a proxy for the agent
talking too long), idle timeouts, `WARM_START success`, and `CALL_FAILED`.

**What is deliberately not logged:** caller utterances as text — only `chars=<n>`. No recordings,
no transcript store. Phone numbers and confirmation codes are masked at every seam; provider keys
are `SecretStr`.

**One honest gap this project found in itself:** the resolved LLM model id is *not* logged at
startup, which is why the live call's latency figures cannot be attributed to a specific model.
Adding it to `AGENT_STARTED` is a one-line fix and has not been made.

---

## 9. How would the system change at 10, 100, and 1,000 concurrent calls?

Answered in full in the README's [scaling section](../README.md#deployment-and-scaling). In brief:

- **10** — mostly configuration. Leave `SINGLE` WebRTC connection mode; measure CPU, because each
  call runs its own Silero VAD and VAD is the CPU-hungry part; `LOG_FORMAT=json` to an aggregator;
  a paid LLM key stops being optional. Session state can stay in memory.
- **100** — now distributed. Replicas behind a load balancer with session affinity (WebRTC is
  stateful), or a media layer that decouples media from application state. **Idempotency keys must
  become durable** — this is the first thing that genuinely breaks, and the fix is narrow (Redis
  for `unreconciled_keys`, not general session persistence). Connection pooling and circuit
  breaking to the reservation API. Autoscale on concurrent calls, not CPU.
- **1,000** — separate the media plane from the logic plane; they scale on different resources.
  Provider economics dominate: committed throughput, regional endpoints, and a fallback provider
  per stage. The reservation system becomes the bottleneck, and two callers racing for the last
  table becomes a real problem needing a hold/lease protocol.

**What would not change: the safety core.** `SessionState`, `confirmation.py` and `readback.py`
are plain Python with no I/O and no framework coupling, per-session by construction. They scale by
replication without modification.

---

## 10. What would you improve in the supplied API?

Working from the starter's `app.py` as given:

1. **`GET /availability` takes one slot at a time.** Answering "what do you have Sunday evening?"
   costs one request per slot — this project probes a bounded 10–12 and it is the single largest
   source of API traffic in a call (13 of the 22 calls in the live call were availability probes).
   A date-range or whole-day endpoint would remove that entirely.
2. **Idempotency is create-only.** `PATCH` and `cancel` accept no `Idempotency-Key`, which is why
   this project has to reconcile an uncertain PATCH with a GET-and-compare rather than simply
   replaying it. Accepting the header on every mutation would delete a whole class of client-side
   complexity.
3. **No optimistic concurrency.** No `ETag`, no `If-Match`, no version field on a reservation. Two
   agents modifying the same booking silently last-write-wins.
4. **No capacity hold or lease.** Between "the slot is available" and "the booking succeeded" there
   is nothing reserving it. At any real concurrency this is a race that the client cannot fix.
5. **`POST /handoff` returns `status: "queued"` and nothing actionable** — no queue position, no
   ETA, no way to check whether a human ever picked it up. The agent can only claim "arranged".
6. **Error bodies are inconsistent in shape.** Some carry `detail.code`, some carry `detail` with
   extra fields such as `alternatives` or `retry_after_ms`, and FastAPI's own validation 422 has a
   completely different shape from the application's 422 `INVALID_SLOT`. Conflating those two was a
   real defect in this codebase, found at CP2 by both reviewers.
7. **`GET /reservations/search` cannot filter by status**, so a cancelled booking and a live one
   come back together and the client has to sort it out.
8. **`created_at` uses a deprecated naive `utcnow()`** and no reservation carries an `updated_at`,
   so there is no way to tell whether a PATCH landed by looking at the record.

---

## 11. How would you protect PII, recordings, transcripts, and secrets?

**What this repo already does** (verified by a sweep over all 71 logging sites — method and results
in the reliability checklist kept with the working notes):

- **No recordings and no transcript store exist.** Audio is never written to disk. Caller
  utterances are logged as `chars=<n>`, never as text. This is the strongest privacy property here
  and it is a design choice, not an omission.
- Phone numbers masked (`+1********99`) and confirmation codes masked (`LUMA-***1`) at every seam.
  The raw phone exists in exactly one place: the `/handoff` payload, because a human must call back.
- Unstructured API error bodies pass through `mask_pii_in_text` before they can reach a traceback.
- Secrets are `SecretStr`; `.env` is gitignored and `git log -p -- .env` is empty; `.env.example`
  holds placeholders only.

**What production would additionally need**, none of which is here:

- Secrets from a managed store (Vault, AWS/GCP Secrets Manager) with rotation — not a `.env` file.
- TLS everywhere, and DTLS-SRTP is already mandatory for WebRTC media.
- Encryption at rest and a retention policy with automatic expiry for anything that *is* kept.
- If recordings are ever introduced: explicit caller consent, a documented retention window,
  and per-recording deletion — plus the two-party-consent rules that vary by jurisdiction.
- Access control and audit logging on the reservation data itself.
- A DPA with each provider, and a decision about whether transcripts may be used for model
  training (Deepgram and Google both have settings for this).
- PCI scope if payment is ever taken by voice — which is a strong argument for never doing so.

---

## 12. Estimate cost per five-minute call

**The measured half first**, because that is the part this repo can actually evidence. All
quantities below are from the one live browser call
([`docs/evaluation/evidence/agent-call-rereview.log`](evaluation/evidence/agent-call-rereview.log),
a committed, masked copy of `logs/agent-call-rereview.log` — `logs/` itself is gitignored)
(2026-08-02, 4 min 30 s), scaled to 5 minutes:

| Resource | Measured (4.5 min) | Scaled to 5 min | Source |
|---|---|---|---|
| STT audio | 4.5 min streamed | **5.0 min** | Call duration |
| TTS characters synthesized | 1,836 chars over 52 bot turns | **≈ 2,040 chars** | Sum of `BOT_TRANSCRIPT chars=` |
| LLM requests | 51 | **≈ 57** | `llm` stage sample count |
| Caller speech transcribed | 833 chars over 35 segments | ≈ 925 chars | Sum of `USER_TRANSCRIPT chars=` |
| Reservation API calls | 22 | ≈ 24 | `RESERVATION_API_*` lines |

**LLM tokens are the number that surprises people.** Every request resends the whole context. The
fixed prefix alone is **6,412 characters of system prompt + 4,172 characters of tool schemas ≈
2,650 tokens** (measured by calling `build_system_prompt()` and serializing `TOOL_DEFINITIONS`),
before any conversation history. With history growing through the call, a reasonable average is
~3,600 input tokens per request:

- **Input: ≈ 57 × 3,600 ≈ 205,000 tokens.**
- **Output: ≈ 1,300 tokens** (2,040 chars of speech ≈ 510 tokens, plus tool-call arguments).

The input figure is ~160× the output figure. **Prompt caching on the fixed 2,650-token prefix is
therefore the single highest-leverage cost optimization available**, and it is not implemented
here.

**The estimated half.** Provider list prices are not in this repository's evidence and change
often, so they are *not* asserted as fact. Use this table as the calculation, with rates you have
verified on the day:

| Component | Quantity per 5-min call | × your rate | = cost |
|---|---|---|---|
| STT streaming | 5.0 min | $ ____ /min | |
| TTS | 2,040 characters | $ ____ /1k chars | |
| LLM input | 205,000 tokens | $ ____ /1M tokens | |
| LLM output | 1,300 tokens | $ ____ /1M tokens | |
| WebRTC/media | 5 min, self-hosted here | $0 today; a hosted SFU or telephony leg is the added line at scale | |
| **Total** | | | **$ ____** |

**Order of magnitude, stated as an estimate and not as a measurement:** with 2026 flash-tier LLM
pricing and standard streaming STT/TTS rates, a call of this shape lands in the region of **$0.05
to $0.15**, and the mix is roughly *STT and TTS dominate, LLM input is the fastest-growing term as
the conversation lengthens*. **This range is an informed estimate, not something this repository
measured** — no billing data was collected, and the entire evaluation ran on free-tier keys.
Anyone quoting a figure should run the table above against current rates.

**Three things that move it materially:** prompt caching (large win, not implemented); the
availability-probe pattern in question 10 (13 of 22 API calls, and each one costs an LLM round trip
to interpret); and call duration itself, since STT is billed by the minute whether anyone is
talking or not.
