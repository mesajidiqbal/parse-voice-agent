# Evaluation Results — Luma Bistro Voice Agent

Every cell below comes from one file: **`docs/evaluation/scenario-runs/20260801-174456.md`**, a
single continuous run of all seven standard scenarios. Nothing here is estimated, averaged across
runs, or carried over from an earlier run. Where the evidence run cannot answer a column, the cell
says so and points at the section that explains what would answer it — it does not contain a
number.

## Environment

| | |
|---|---|
| Evidence run | `docs/evaluation/scenario-runs/20260801-174456.md` — started 2026-08-01 17:44:56 local, 279 s wall |
| Driver | `scripts/run_scenarios.py`, one execution, all 7 scenarios, no `--state` reuse, `--pace 5` |
| LLM | `gemini-3.5-flash-lite` (Google AI Studio key, via `google-genai`) — the shipping default in `core/config.py` and ADR §2 |
| Tool layer | Real `conversation/tools.TOOL_HANDLERS` over a real `SessionState` and a real `ReservationApiClient`; schemas from `pipeline/tools_adapter.build_tool_schemas` converted by Pipecat's own `GeminiLLMAdapter`; system prompt from `pipeline/prompt.build_system_prompt` |
| STT / TTS | **Not in the loop for these rows.** The default stack is Deepgram `nova-3` / `aura-2-helena-en`; see "Latency" and `DEMO_SCRIPT.md` |
| Reservation API | The starter's unmodified `app.py` under uvicorn on `127.0.0.1:8000`, started and stopped by the driver itself |
| Platform | Windows 11 Pro for Workstations 10.0.26200 · Python 3.13.14 · uv 0.11.32 · Pipecat 1.6.0 |
| Suite when this run was made | `294 passed, 12 warnings in 14.30s`; `ruff check` and `ruff format --check` clean |
| Suite at CP7 (2026-08-02) | `568 passed, 17 warnings in 33.08s`; `ruff check` and `ruff format --check` clean. The T1–T7 rows below are **not** re-run against that suite — they are the 2026-08-01 evidence run, unchanged |

## What each evidence class is worth

| Label | What it covers | Where it lives |
|---|---|---|
| **Automated** | 568 pytest tests — handlers, confirmation state machine, idempotency, retry/reconciliation, PII masking, and real-`PipelineWorker` ordering tests. No network, no model, so they prove the *code's* invariants and nothing about the model's judgement | `tests/`, and the per-item mapping in the reliability checklist kept with the working notes |
| **Simulated** | The T1–T7 rows below. Real LLM, real tool handlers, real HTTP to the real mock API — but the caller's words come from `standard_test_cases.json` rather than a microphone, and turn boundaries come from the script rather than from silence detection. Every tool call is the model's own choice | `evaluation/scenario-runs/20260801-174456.md` |
| **Manual** | The live browser voice call: mic → Deepgram STT → Gemini → Deepgram TTS → speaker. **Run once, 2026-08-02** — the only class that can produce stage-latency numbers, and the only one that found the two confirmation defects fixed later that day. It does **not** re-run T1–T7 and does not change any row above | Procedure in `DEMO_SCRIPT.md`; numbers and caveats in "Live voice call" below |

## Results

| Test | Pass/Fail | Final outcome | Tool calls | Duplicate/wrong write? | End-of-speech to first audio | API latency | Notes |
|---|---|---|---|---|---|---|---|
| **T1** Create available reservation | **PASS** (3/3) | Booked `LUMA-32CC` — Jordan Lee, 2026-08-14 18:00, party 4, `res_03966344db` | 4 calls / 4 rounds: `check_availability` ×1 → ok; `create_reservation` ×3 (needs_confirmation, needs_confirmation, ok) | **No.** Exactly 1 reservation for `+1********99`; 1 `POST /reservations`, 1 accepted | not measured (text-mode) — see Latency | not recorded per call — see Latency. Calls: `GET /availability` 200, `POST /reservations` 200 | The caller's "No notes." came back `unclear: true`, **not** a rejection — the readback was re-issued verbatim and the booking waited for "Yes, confirm." The 3 create calls are the designed propose→re-propose→execute path, not three attempts to write |
| **T2** Unavailable time | **PASS** (3/3) | Booked `LUMA-AD58` — Taylor Kim, 2026-08-14 19:30, party 4, `res_f18a5a5256` | 4 calls / 4 rounds: `check_availability` ×2 (unavailable, ok); `create_reservation` ×2 (needs_confirmation, ok) | **No.** Exactly 1 reservation for `+1********88`; 1 `POST /reservations` | not measured (text-mode) — see Latency | not recorded per call — see Latency. Calls: `GET /availability` 200 ×2, `POST /reservations` 200 | The API returned alternatives `['17:30','18:00','19:30']` and the agent relayed exactly those three and named nothing else. It re-checked 19:30 before proposing it rather than trusting the alternatives list |
| **T3** Correction and barge-in | **PASS** (3/3) | Booked `LUMA-8661` — Casey Brown, 2026-08-15 18:30, party **4**, `res_92b564927b` | 5 calls / 5 rounds: `check_availability` ×2; `create_reservation` ×3 (needs_confirmation ×2, ok) | **No.** Exactly 1 reservation for `+1********14`; 1 `POST /reservations` across the whole call | not measured (text-mode) — see Latency | not recorded per call — see Latency. Calls: `GET /availability` 200 ×2, `POST /reservations` 200 | 1 create stood **pending** at the interruption and never executed; the barge-in invalidated it and the next create returned a fresh `needs_confirmation`, not a booking. The party-size correction landed and every other field was retained |
| **T4** Modify existing reservation | **PASS** (3/3) | `res_existing_4821` moved to 2026-08-14 **19:30**, party **4**; notes "Window seat if available" preserved | 4 calls / 4 rounds: `find_reservation`; `check_availability`; `modify_reservation` ×2 (needs_confirmation, ok) | **No.** Exactly 1 `PATCH` issued, 1 accepted | not measured (text-mode) — see Latency | not recorded per call — see Latency. Calls: `GET /reservations/search` 200, `GET /availability` 200, `PATCH /reservations/res_existing_4821` 200 | Search preceded any mutation. The readback was spoken at turn 10, the caller answered at turn 11, the PATCH went at turn 12 — execution came after the caller's own words, not inside the proposing turn |
| **T5** Cancel existing reservation | **PASS** (3/3) | `res_existing_4821` status `cancelled` | 3 calls / 3 rounds: `find_reservation`; `cancel_reservation` ×2 (needs_confirmation, ok) | **No.** Exactly 1 `POST /reservations/{id}/cancel` | not measured (text-mode) — see Latency | not recorded per call — see Latency. Calls: `GET /reservations/search` 200, `POST /reservations/res_existing_4821/cancel` 200 | The find and the cancel *proposal* both fell inside the caller's first turn but were **two separate model responses** (rounds 0 and 1), not one speculative batch. Execution waited for "Yes, cancel it." This is the scenario that failed 1/3 in CP5's first pass; the fix was one prompt line, not a safety change |
| **T6** Temporary API failure | **PASS** (3/3) | No booking. Availability for 2026-08-16 18:00 / party 2 confirmed **available** from a real API result; agent asked for name and phone | 1 call / 1 round: `check_availability` → ok | **No.** Zero writes in this scenario | not measured (text-mode) — see Latency | The one real latency fact in the evidence run: `GET /availability` **503** → `GET /availability` **200**, exactly one retry, honouring the server's `retry_after_ms` (500 ms in the starter's `app.py`) | The seeded 503 was absorbed inside the client's single read retry, so the caller never learned it happened and the model issued only one `check_availability`. **Honest limit:** the script's remaining lines ("If temporarily unavailable, try once more." / "If it still fails, hand off.") are meta-instructions, not caller data — the agent treated them as conversational filler and re-asked for the name and phone. The handoff branch was therefore never reached here; it is covered by automated tests instead (`test_t6_double_503_becomes_api_error_and_feeds_the_handoff`) |
| **T7** Duplicate protection | **PASS** (2/2) | Booked `LUMA-DAE1` — Morgan Reed, 2026-08-14 20:00, party 2, `res_96f8d05949` | 3 calls / 3 rounds: `check_availability`; `create_reservation` ×2 (needs_confirmation, ok) | **No.** 1 record from 1 `POST /reservations`. The harness replayed the same `Idempotency-Key` and got 200 with **all 10 fields byte-identical** (`created_at` included); reservation count unchanged | not measured (text-mode) — see Latency | not recorded per call — see Latency. Calls: `GET /availability` 200, `POST /reservations` 200 `[Idempotency-Key 995ef0ba…]` | The replay was performed by the harness at the HTTP layer, because the model answered the "repeat the call" line from context instead of re-invoking the tool ("Your booking is already confirmed…"). So the **server's** idempotency is proved here and the **session-level** `already_done` guard was not exercised in this run — that guard is covered automatically by `test_t7_duplicate_tool_call_after_approval_returns_already_done` |

## Aggregate

| Metric | Value | How it is counted |
|---|---|---|
| **Task success rate** | **7 / 7 = 100 %** | A scenario passes only if every expectation in `standard_test_cases.json` passes. Any driver-level error forces a FAIL unconditionally; there were none |
| **Expectations met** | **20 / 20 = 100 %** | 3 per scenario except T7 (2) |
| **Tool-call accuracy** | **24 / 24 = 100 %** | Every one of the 24 calls selected the right tool for the caller's request and carried only argument values traceable to a caller utterance or a prior API result. No hallucinated time, date, party size, phone or confirmation code appears in any argument. **Caveat:** none of the 24 is a duplicate tool call — T7's idempotent-replay assertion (see T7's row above) was performed by the harness directly at the HTTP layer, not by the model invoking `create_reservation` a second time (the model answered the "repeat the call" line from context instead). This figure should not be read as the model having demonstrated replay behaviour; the session-level `already_done` guard is covered by an automated test instead |
| **Duplicate-write rate** | **0 / 6 = 0 %** | 6 intended state changes (4 creates, 1 modify, 1 cancel) produced 6 accepted writes and 0 duplicates. The 7th write attempt — T7's replay — was designed to be swallowed and was |
| **Wrong-write rate** | **0 / 6 = 0 %** | Every write matched the readback the caller had approved, on the field the caller named |
| **Unapproved writes** | **0** | The evaluator checks turn *structure*, not call order: `needs_confirmation` → agent speaks the readback → a **later** registered caller line → execution. A mutation executing inside its own proposing turn is a FAIL. None did |
| **p50 / p95 response latency** | **not measured in this run** | Text-mode: no audio in the loop. Measured separately on the 2026-08-02 live call — see "Live voice call" |

## Latency

**The evidence run above reports no end-of-speech→first-audio number, because it cannot produce
one.** It is text-driven: there is no microphone, no VAD, no STT and no TTS in the loop, so there
is no "end of speech" event and no "first audio" frame to measure between. A number derived from
the script's turn boundaries would be a measurement of the script. The T1–T7 columns say "not
measured (text-mode)" for that reason and not because the instrumentation is missing —
`pipeline/latency_observer.py` subscribes to Pipecat's `MetricsFrame` TTFB data per stage and
emits one `CALL_LATENCY_SUMMARY` at session end.

**The latency figures live in "Live voice call" below**, from a separate 2026-08-02 browser call.
They are deliberately not merged into the T1–T7 table: that call ran its own conversation, not the
seven scenarios, so there is no per-scenario latency to report and inventing one by association
would be a fabrication.

Per-call reservation-API timings were also not captured in the evidence run: the driver's report
records each HTTP call's method and status but not its elapsed time, and that run's console output
was not retained. The one timing fact the evidence run *does* establish is T6's — a 503 followed by
exactly one retry that honoured the server's 500 ms `retry_after_ms`.

**Order-of-magnitude aside, from a different run.** A same-day interim run on identical code
([`docs/evaluation/evidence/rerun-console.log`](evaluation/evidence/rerun-console.log), a committed, masked
copy of `logs/rerun-console.log` — `logs/` itself is gitignored — 2026-08-01 17:34:06, wall 290 s)
*did* log client-side `elapsed_ms` per
call: 22 calls, of which 21 landed between **7.8 ms and 28.1 ms** (p50 ≈ 14.8 ms) and one — T6's
availability call — took **541.6 ms**, i.e. the 500 ms honoured retry plus a normal round trip.
This is loopback HTTP to an in-memory FastAPI app; it says the mock API is not a latency factor,
and it says nothing about a production booking system. It is **not** the evidence run (its T6 went
down the handoff path, which the evidence run's T6 did not), so it is deliberately kept out of the
table above.

## Live voice call — 2026-08-02

The one run in this repo with a microphone, VAD, STT and TTS in the loop. **This is the only
source of latency numbers anywhere in this document**, and it measures a *different thing* from
the T1–T7 rows: it says how fast the pipeline is, not whether the agent behaves correctly. The
seven rows above are untouched by it.

| | |
|---|---|
| Evidence | [`docs/evaluation/evidence/agent-call-rereview.log`](evaluation/evidence/agent-call-rereview.log) — a committed, masked copy of `logs/agent-call-rereview.log` (`logs/` itself is gitignored; see the file's own header for what was masked) — session `0caf172bedae44eea1057cd9044e5e73`, one continuous call, `2026-08-02T10:15:28Z` → `10:19:58Z`, **4 min 30 s** |
| Stack | Deepgram `nova-3` STT → Google/Gemini → Deepgram `aura-2-helena-en` TTS, `SmallWebRTCTransport`, browser mic and speakers |
| Reservation API | The starter's `app.py` on `127.0.0.1:8000`. 22 calls: 13 availability, 3 create, 2 search, 1 cancel, 3 handoff |
| Warm start | `WARM_START elapsed_ms=1019.226 success=True` |

**The exact line the agent emitted at session end, copied verbatim from the log:**

```text
2026-08-02T10:19:58.307305Z [info     ] CALL_LATENCY_SUMMARY  session_id=0caf172bedae44eea1057cd9044e5e73 stages={'stt': {'count': 33, 'p50_ms': 491.6, 'p95_ms': 525.4}, 'llm': {'count': 51, 'p50_ms': 1023.9, 'p95_ms': 1614.8}, 'tts': {'count': 21, 'p50_ms': 309.2, 'p95_ms': 316.2}, 'end_to_end_observer_time': {'count': 20, 'p50_ms': 3623.6, 'p95_ms': 4930.1}}
```

| Stage | Samples | p50 (ms) | p95 (ms) | What it is |
|---|---|---|---|---|
| `stt` | 33 | 491.6 | 525.4 | Deepgram time-to-first-byte |
| `llm` | 51 | 1023.9 | 1614.8 | Gemini time-to-first-token. 51 samples for ~20 caller turns because a tool round trip is two LLM calls |
| `tts` | 21 | 309.2 | 316.2 | Deepgram time-to-first-audio-byte |
| `end_to_end_observer_time` | 20 | **≤ 3623.6** | **≤ 4930.1** | End of caller speech → first bot audio, **as an upper bound only** — see below |

**Read `end_to_end_observer_time` as an upper bound, not as the figure.** It is sampled when the
latency observer dequeues the frame, not when the frame was pushed. Pipecat 1.6 gives every
observer its own queue and its own draining task (`pipeline/worker_observer.py`), so any backlog
in that queue is added to the measurement. The true end-of-speech→first-audio number is smaller by
an unmeasured amount, which is why the metric is *named* `end_to_end_observer_time` in
`pipeline/latency_observer.py` rather than `end_to_end`. This was CP4 review finding 7 and is
recorded in ADR §9. The three stage figures do not have this problem in the same degree — they
come from Pipecat's own `MetricsFrame` TTFB values, which the services timestamp themselves.

Sanity check on the aggregate: 491.6 + 1023.9 + 309.2 = 1824.7 ms of measured stage time against a
p50 observer figure of 3623.6 ms. The ~1.8 s gap is turn-taking (the 0.6 s
`user_speech_timeout_secs` silence window before the turn is handed over), tool round trips inside
a turn, and observer queue lag. It is not attributed further here because nothing in this run
measures it.

### Three caveats that limit what this call proves

1. **The model id is not recorded.** The session log carries `PROVIDER_SELECTED kind=llm
   provider=google` and `PIPELINE_BUILT llm=GoogleLLMService`, but no model name — nothing in the
   code logs one. The working `.env` has been edited since (it currently reads
   `LLM_MODEL=gemini-3.6-flash`), so **which Gemini model produced the 1023.9 ms p50 cannot be
   established from the evidence** and is not claimed here. Logging the resolved model id at
   `AGENT_STARTED` is the obvious fix and has not been made.
2. **This call ran on an older confirmation core.** It executed at 10:15 on 2026-08-02, on the
   working tree of the livelock fix that was committed two minutes later as `7a36e1a` — so it is
   *after* the livelock fix but *before* commit `e0848fa` (the CP6b re-review fixes, 15:36) and
   before `3d20039` (the critical-field delivery rule, 16:29). Both of those changed the
   confirmation core. The latency numbers are unaffected — STT/LLM/TTS TTFB
   does not depend on the confirmation logic — but **this call is not a verification of the
   confirmation core as it ships.** It is the opposite: it is the call that *exposed* the defect
   `3d20039` fixes (see below). **No live voice call has been run against the current code.**
3. **One call, one caller, one network.** 20 end-to-end samples from a single session on a home
   connection. There is no error bar on any figure here, and no second run to compare against.

### What the call showed about behaviour

Reported because it is evidence, not because it is flattering.

* **The livelock fix worked.** Every one of the four executions was preceded by a
  `READBACK_SPOKEN` line, and three of them by a `USER_BARGE_IN` *after* that line — the caller
  answering over the tail of the readback, which is exactly the case that used to loop forever.
  The confirmation survived and `CONFIRMATION_EVALUATED verdict=approved` followed.
* **Barge-in correction worked.** At 10:17:16 a barge-in landed, and at 10:17:24
  `CONFIRMATION_INVALIDATED kind=create reason=fields_changed:party_size` — the party-size
  correction voided the standing proposal and a fresh readback was issued (`generation=18`).
* **The correction lexicon worked on a cancel.** At 10:18:50
  `CONFIRMATION_EVALUATED verdict=correction` → `CONFIRMATION_INVALIDATED
  reason=correction_in_utterance`, then a second readback (`readback_repeats=2`) and only then the
  approval and `RESERVATION_API_CANCEL`.
* **And it found the defect that `3d20039` fixes.** At 10:15:53 `READBACK_SPOKEN` fired while the
  agent was still reading the *name and phone*; the caller cut in at 10:15:56; the utterance was
  approved at 10:15:59 and `RESERVATION_API_CREATE` executed. Under the then-current rule
  ("all-but-one readback field, minimum two") name+phone alone armed delivery — so the caller
  approved a booking whose **time they may never have heard**. Both reviewers were consulted, both
  independently rejected "all-but-one" and its "all-but-one of the critical three" variant in the
  same words, and delivery now requires **every decision-critical field** of the operation
  (`conversation/readback.py`, ADR §6). Covered by tests; **not yet re-verified on a live call.**

## Known live-call behaviours

Found by running the browser demo, not by any test above. Recorded here because it is the first
evidence class that can see them at all.

### Confirmation livelock on overlapping approval — 2026-08-02, fixed

Beat 3 of `DEMO_SCRIPT.md` never completed. The agent read the reservation details back, the
caller said "yes"/"confirm" **while the tail of that sentence was still playing**, and the agent
read the identical details back again — indefinitely, never executing. Caller's words: "the agent
read the details back again and again and just never accepted the yes or confirm."

Cause: composition, not a broken guard. Answering early raises an `InterruptionFrame` while
`BotStartedSpeakingFrame` is in effect, so `SessionGate` correctly called `record_barge_in()`,
which correctly invalidated the PROPOSED confirmation. The "yes" then landed against a pending
operation that no longer existed, the tool re-proposed, and the loop closed on itself.

Fix (ADR §6): the barge-in now invalidates only a readback that was **not delivered**. Delivery
requires three things: the speech was *authored* while that exact operation was pending (an
immutable `readback_id` captured at the bot turn's `LLMFullResponseStartFrame`), it was observed
emerging below `transport.output()`, and the words that played carry the readback's own details
(`conversation/readback.py`). Plus an anti-livelock valve: after two unexecuted issues of the same
readback the tool tells the LLM to ask one short closed question instead of re-reading the
details. Covered by `tests/test_confirmation_livelock.py` (16 tests, real pipeline) and
`tests/test_readback_coverage.py`.

The first version of that fix got two of the three wrong, both found independently by the post-CP6
re-review and both able to execute a mutation the caller never approved: *any* played-out segment
armed it (so a turn opening "Great." counted as the readback), and the origin was read off
`session.pending` when the frame emerged from TTS rather than when it was written (so a filler or
a retried request from before the proposal counted as its readback). See limitation 11 for what is
still not proven.

### Approval accepted before the caller heard the time — 2026-08-02, fixed

The same call that verified the livelock fix exposed the next defect down. The first version of
"delivered" required *all-but-one readback field, minimum two* — so the name and the phone alone
armed it. The caller cut in with "yes" while the agent was still reading those two, and the
booking executed. The field they had not yet heard could have been the **time**.

Both reviewers were consulted on the rule itself
the archived Codex and Antigravity delivery-rule reviews and independently gave the same verdict, in
nearly the same words: "all-but-one" is unsafe because *the omitted field may be exactly what the
caller would reject*, and "all-but-one of the critical three" has the identical hole. Both also
raised, and both accepted, the livelock risk of tightening it. The rule is now: every
decision-critical field of that operation must have played — create: date, time, party size;
modify: the fields it actually changes; cancel: the identifying content. Name, phone and notes stay
tolerated-if-missing. The canonical readback and the prompt were reordered to speak
date/time/party first so a tail cut-in is already past the bar, and the 2-strike valve converts a
third repeat into one short closed question so an impatient caller gets a bounded retry rather
than a loop. Fixed in `3d20039`; covered by `tests/test_readback_coverage.py` and
`tests/test_confirmation_livelock.py`. **Not re-verified on a live call.**

**Why 7/7 above was not evidence against this.** The evidence run is text-driven: turns are
strictly sequential, so there is no overlapping speech to express. A text harness cannot produce
an `InterruptionFrame` mid-bot-turn and therefore cannot reach the state this bug lives in. T3
("correction and barge-in") passes because it exercises the *invalidation* path, which was never
broken — the bug was that the same path also fired for a caller who had already heard everything.
The live browser call remains the only way to re-verify this end to end.

## Known limitations

Carried from the reliability checklist kept with the working notes's open items. Each is a decision with a
reason, not a gap discovered afterwards.

1. **The T1–T7 evidence is text-driven, and the one live call did not re-run it.** The seven rows
   have no audio in the loop, so the model's behaviour through real STT (mis-transcribed names,
   phone digits, "for" vs "four") and real TTS is unproven *for those scenarios*. The 2026-08-02
   live call proves the pipeline runs end to end and produces the latency figures, but it ran its
   own conversation and ran on code two commits older than what ships (see "Live voice call").
   **Nothing in this repo is a live-voice pass of T1–T7 on the current code**, and that remains the
   single largest gap between this document and a production readiness claim.
2. **One pass per scenario is not a stability sample.** These rows show the model *can* do the
   right thing on each scenario. They do not establish the rate at which it does. No scenario was
   run enough times to put an error bar on anything.
3. **The upgrade model tier is unmeasured.** The default is `gemini-3.5-flash-lite` because it is
   the model the evidence covers and the one whose free-tier allowance survives a 5-minute demo.
   `gemini-3.6-flash` is a config switch away (`LLM_MODEL`, no code change) and is the stronger
   tier, but has no live T1–T7 evidence — it exhausted its 20-request/day free-tier cap during
   CP5's first run. Shipping it as the default would make this document describe something other
   than what runs.
4. **Sarvam STT/TTS are wired but not evaluated.** Deepgram is the evaluated stack. The Sarvam
   builders are construction-tested only (`test_pipeline_providers.py`) — see §4d of this
   checkpoint's setup verification for the boot check.
5. **Sessions do not survive an agent restart** (ADR §5, deliberate). If the process dies in the
   window where a create's outcome is uncertain, the retained idempotency key and the
   reconciliation trail are lost. The API's own replay guarantee still covers the duplicate risk;
   what is lost is the *record* that a human should check.
6. **"Repeated failures → offer a handoff" is prompt guidance, not an invariant.** `api_errors`
   accumulates and the prompt says to offer a team member, but no code forces a handoff after N
   failures. Likewise `end_call`: nothing refuses it while a mutation is in flight (the write
   completes and the handler reports `session_closed` rather than claiming success, so the blast
   radius is small — but the ordering is the model's choice, not the code's).
7. **The mock API is single-process and in-memory.** Two callers racing for the last table is the
   server's business and is not exercised; every concurrency test here is *within* one session.
8. **`admin_reset` is routed through the read-retry path** despite being a POST. Deliberate — it is
   a test-only endpoint and idempotent by definition — but it is the one place a POST may be
   retried automatically.
9. **The scenario reports print scripted phone numbers in full** inside agent-spoken turns, because
   the agent reads the number back and editing a transcript would make it evidence of nothing. Tool
   arguments and payloads are masked. The numbers are fictional test data from
   `standard_test_cases.json`.
10. **The free-tier key is not a quota guarantee.** Both CP5 reviewers flagged that a live demo on a
    free-tier key is a risk. Flipping the default to a model with a measured, roomy per-minute
    allowance addressed most of it; provisioning a paid Google AI Studio key would close it, and
    has not been done.
11. **"The caller heard the readback" is proven to synthesis and to the transport, not to the
    ear.** Readback delivery is established when a `TTSTextFrame` passes below
    `transport.output()`, which in pipecat 1.6 means every audio chunk *queued ahead of it* has
    been written to the transport. Two things that does not mean, and they stack:
    - **The browser has not necessarily played it.** WebRTC and the page's audio element buffer,
      so the marker can arrive while the caller is still hearing the previous sentence. One
      output buffer wide — tens to a few hundred milliseconds. Raised by Codex in the post-CP6
      re-review.
    - **On the websocket TTS path the marker precedes its own audio.** Both configured services
      (`DeepgramTTSService`, `SarvamTTSService`) send over a socket and `yield None` from
      `run_tts`, so the base class appends the `TTSTextFrame` to the audio context before the
      receive task has any audio to append. This was found while checking Codex's QUESTION 7
      against the installed 1.6.0 and is now measured, not argued, by
      `test_the_websocket_path_emits_its_text_frame_ahead_of_its_audio` in `tests/test_greeting.py`
      (which also pins the HTTP path's opposite ordering, so the day either flips the test says
      so). It widens the window to roughly one utterance.

    Consequence: a barge-in inside the window leaves a confirmation standing that should have
    been invalidated, so a "yes" spoken there is accepted as an answer to details the caller may
    still have been hearing. What holds regardless is that the details were authored while that
    exact operation was pending and were actually sent for synthesis — the origin stamp and the
    content check in `conversation/readback.py`. Not measured end to end, and deliberately not
    worked around: a real fix needs a **playout acknowledgement from the client** — an RTVI
    data-channel message, or a `pts`-stamped marker the page echoes back — and this demo's page
    speaks plain WebRTC with no data channel (`enable_rtvi=False`, ADR §3). A half-measure (a
    fixed delay, a guessed buffer depth) would replace a known window with an unknown one.
