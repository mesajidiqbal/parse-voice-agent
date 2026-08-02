# Live Voice Demo — Runbook and Script

A cold read. If you have never run this project, start at the top and do exactly what it says;
you will be on a call in about three minutes and finished in under five.

**What this demo is.** A real phone-style call in a browser: your microphone → Deepgram STT →
Gemini → Deepgram TTS → your speakers, with every reservation action hitting the assessment
starter's real mock API. **This is the only thing in the repo that produces latency numbers** —
the T1–T7 rows in `docs/EVALUATION_RESULTS.md` come from text-mode runs and permanently read
"not measured (text-mode)" in their two latency columns, because those runs have no audio path.
A live call from 2026-08-02 has already been captured and written up in that document's
[Live voice call](EVALUATION_RESULTS.md#live-voice-call--2026-08-02) section; running this demo
produces a *fresh* measurement to add alongside it. See
[Step 6](#6-latency-capture-the-one-number-this-demo-exists-to-produce).

---

## Before you start

| Check | How | Why |
|---|---|---|
| `.env` exists at the repo root with `GOOGLE_API_KEY` and `DEEPGRAM_API_KEY` filled in | Open it. If it is missing, `cp .env.example .env` and add keys | Both are needed. The agent will start without them and fail on the first turn |
| Ports **8000** and **7860** are free | `Get-NetTCPConnection -LocalPort 8000,7860 -State Listen` — no output means free | 8000 is the mock API, 7860 is the agent. A stale listener from an earlier run is the single most common failure |
| Use **Chrome or Edge** | — | `localhost` is a secure origin in both, so the mic works without TLS. Safari will not prompt for the mic here |
| Headphones | — | Without them the agent hears its own voice through your mic and barge-in fires constantly. Beat 3 will not work |
| `LLM_MODEL` is `gemini-3.5-flash-lite` | It is the default; only check if someone changed `.env` | It is the model the evaluation evidence covers, and the only one whose free-tier allowance survives this demo. `gemini-3.6-flash` has a 20-request/day cap and this call is 15–25 requests |

---

## 1. Start the mock reservation API — terminal 1

**Windows / PowerShell (the tested path):**

```powershell
cd E:\parse_ai\parse-voice-agent
.\scripts\run_mock_api.ps1
```

**macOS / Linux, or anyone who would rather not run a `.ps1`** — the script is a thin wrapper; this
is the equivalent the README documents as its fallback
([`README.md` § Run it](../README.md#run-it)):

```bash
cd parse-voice-agent
uv run --with fastapi --with "uvicorn[standard]" \
  uvicorn app:app --app-dir ../parse_voice_assessment_starter --host 127.0.0.1 --port 8000
```

Expect: `Mock reservation API -> http://127.0.0.1:8000/` followed by uvicorn's
`Application startup complete.` **Leave this window open** — its access log is half your evidence.

Sanity check in a throwaway shell: `curl http://localhost:8000/health` → `{"status":"ok"}` (plain
`curl`, no `.exe` — this one works the same on every platform).

## 2. Reset the reservation data — terminal 3 (throwaway)

**Windows / PowerShell:**

```powershell
curl.exe -X POST http://localhost:8000/admin/reset
```

**macOS / Linux:**

```bash
curl -X POST http://localhost:8000/admin/reset
```

(`curl.exe` above is only to sidestep PowerShell's built-in `curl` alias to `Invoke-WebRequest`;
plain `curl` on Windows works too if that alias has been removed. Everywhere else in this document
`curl` without `.exe` is the cross-platform form and needs no substitution.)

Expect `{"status":"reset"}`. **Do this before every rehearsal and again immediately before the
real run.** Without it, beat 1 has already consumed the 6 PM capacity and beat 4's `LUMA-4821` may
already be cancelled, so two of the five beats will behave differently than this script promises.

## 3. Start the agent — terminal 2

**Windows / PowerShell (the tested path):**

```powershell
cd E:\parse_ai\parse-voice-agent
.\scripts\run_agent.ps1
```

**macOS / Linux:**

```bash
cd parse-voice-agent
uv run uvicorn voice_agent.main:app --host 127.0.0.1 --port 7860
```

Expect exactly one line at startup:

```
AGENT_STARTED  reservation_api=http://localhost:8000 llm_provider=google stt_provider=deepgram tts_provider=deepgram
```

Do **not** wait for `PROVIDER_SELECTED` here — those three lines (stt, llm, tts) are logged when
the pipeline is built, which happens when you press **Call** in step 4, not at startup.

**Leave this window open and visible** — this is the log you narrate from, and the
`CALL_LATENCY_SUMMARY` line you need at the end appears here.

> **Docker alternative.** `docker compose up -d --build` from the repo root brings up both
> processes at once, and it does take a real call — verified end to end, audio both directions
> (see [Running it in Docker](../README.md#running-it-in-docker)). Two caveats for a demo, which is
> why the two terminals above stay the recommended path: the browser must be on the **same machine**
> as Docker (a remote browser cannot connect — ICE reason in the README), and the log you narrate
> from is then `docker compose logs -f agent` rather than a terminal window. If you do use it,
> `docker compose down` at the end frees both ports.

## 4. Open the browser

<http://localhost:7860>

One page, one button reading **Call**. Press it, allow microphone access when Chrome asks, and
watch the button go **Connecting…** → **Hang up**. The status line turns red on a connection
failure — if that happens, check terminal 2 first.

In terminal 2 you will see `CLIENT_CONNECTED`, then `SESSION_STARTED session_id=…`, then the agent
speaks first — the same words every time: *"Thanks for calling Luma Bistro. How can I help with
your reservation?"* (the exact string is `GREETING_TEMPLATE` in `pipeline/prompt.py`, pinned by
`tests/test_greeting.py`; "Thanks for calling" leads because the first word of a call is routinely
clipped by mic pickup and WebRTC ramp-up, so the restaurant's name must not be first).

That line is **fixed, not generated**: it goes straight to TTS at connect, so it arrives in one
speech round trip instead of a cold LLM round trip plus a speech one, and the greeting itself costs
no generative request (ADR §2a). It is still written into the model's context as its own turn, which
is why the agent does not greet you a second time when you answer. Alongside it you will see one
`WARM_START elapsed_ms=… success=true` line: the session's one deliberate generative spend — a
throwaway one-token request fired in the background so your *first* sentence does not pay the
cold-start cost the greeting used to absorb. If it says `success=false` the demo is unaffected —
nothing depends on it.

## 5. The five beats

Speak the **bold** lines. They are written to be said out loud — read them at a normal pace and do
not paraphrase dates or numbers, because the whole point is that the agent, not the script, decides
which tool to call. Everything else on each card is what to expect, not what to say.

Between beats you may either hang up and press **Call** again (clean session, ~5 s) or just keep
talking (one continuous call). One continuous call is more impressive and is what the running order
below assumes.

---

### Beat 1 — A successful reservation

> **"I'd like a table for four on Friday, August 14th at 6 PM."**
>
> *(agent checks, says it's available, asks for your name and number)*
>
> **"Jordan Lee, 310-555-0199."**
>
> *(agent reads everything back — let it finish)*
>
> **"Yes, confirm."**

**Expect:** availability checked *before* anything is booked; then a full readback of date, time,
party size and your phone number **digit by digit** ("three one zero, five five five, zero one nine
nine" — not "three hundred ten"); then, only after your "yes", a booking, and the confirmation code
spelled one character at a time ("L - U - M - A - …").

**Watch in terminal 2:**

```
TOOL_CHECK_AVAILABILITY      elapsed_ms=…
CONFIRMATION_PROPOSED        generation=1 kind=create
CONFIRMATION_EVALUATED       verdict=approved correction_signal=False
CREATE_EXECUTING
RESERVATION_API_CREATE       elapsed_ms=…
EXECUTION_FINISHED           succeeded=True
```

**The point to make out loud:** `CONFIRMATION_PROPOSED` and `CREATE_EXECUTING` are separated by
your approval. Nothing is written before it. Terminal 1 shows exactly one `POST /reservations`,
carrying an `Idempotency-Key`.

---

### Beat 2 — An unavailable time and a genuine alternative

> **"Actually, I also need a table for four that same Friday at 6:30 PM."**
>
> *(agent says 6:30 is fully booked and offers specific alternatives)*
>
> **"Let's do 7:30 instead."**
>
> *(name/number if it asks again, then the readback)*
>
> **"Confirm."**

**Expect:** the agent says 6:30 is unavailable and offers **only** times the API returned. On fresh
data, 18:30 on 2026-08-14 is seeded to zero capacity, so this is a real "no", not a staged one.

**Watch in terminal 1:** `GET /availability … 200` returning `"available":false` with an
`alternatives` array — then listen to which times the agent names. **They are the same times.**
That is the beat: the alternatives come from the booking system, not from the model's imagination.

---

### Beat 3 — Interruption and correction

> **"One more — Saturday the 15th at 6:30 PM for two."**
>
> *(agent confirms availability, takes the name)*
>
> **"Casey Brown, 213-555-0114."**
>
> *(the agent starts reading the details back — **cut it off mid-sentence**)*
>
> **"Sorry — make that four people."**
>
> *(agent stops, re-checks, reads the corrected details back)*
>
> **"Confirm."**

**Expect:** the agent stops talking the moment you start. The half-spoken readback is **void** — it
re-checks availability for four, proposes again from scratch, and waits for a fresh approval. The
booking lands at party size **4**, and the date, time and name you already gave are retained.

**Watch in terminal 2:**

```
CONFIRMATION_INVALIDATED     kind=create reason=user_barge_in
TURN_GENERATION_BUMPED       generation=2 reason=user_barge_in
USER_BARGE_IN
…
CONFIRMATION_PROPOSED        generation=2 kind=create
```

(That is the real order: the pending proposal is invalidated inside `record_barge_in`, and
`USER_BARGE_IN` is logged by the pipeline processor afterwards.)

**The point to make out loud:** the generation counter went up, which is what makes the interrupted
proposal unusable. A late "yes" cannot resurrect it. And terminal 1 shows **one**
`POST /reservations` for this beat, not two — the interrupted proposal never wrote anything.

> Interrupt **during** the readback, not during a pause. If you talk while the agent is silent
> there is nothing to barge in on and `INTERRUPTION_IGNORED_BOT_SILENT` appears instead.

---

### Beat 4 — Cancel an existing reservation

> **"I need to cancel a reservation. The code is L-U-M-A-4-8-2-1."**
>
> *(agent finds it and reads back **which** booking it is about to cancel)*
>
> **"Yes, cancel it."**

**Expect:** a lookup first, then a readback naming the date, time and party size — the agent proves
it found the right booking before touching it — then the cancellation, then a plain confirmation
that the table is released.

**Watch:** `TOOL_FIND_RESERVATION` → `RESERVATION_SELECTED confirmation_code=LUMA-***1` (masked in
the log) → `CONFIRMATION_PROPOSED kind=cancel` → your approval → `RESERVATION_API_CANCEL`. Terminal
1 shows one `GET /reservations/search` and one `POST /reservations/res_existing_4821/cancel`.

> **Swap for a modify instead**, if you would rather show a change than a deletion — same beat,
> same machinery, ~15 s longer:
>
> > **"I need to change reservation L-U-M-A-4-8-2-1."**
> > *(agent finds it and asks what to change)*
> > **"Move it to 7:30 PM the same day and make it four people."**
> > *(readback)* → **"Confirm."**
>
> Expect exactly one `PATCH /reservations/res_existing_4821`, and note that the existing "Window
> seat if available" note survives the change untouched.

---

### Beat 5 — API failure, recovery, and a handoff

Two halves. The first is the recovery, the second is the escape hatch. Both are deterministic —
neither depends on the model choosing to cooperate.

**5a — the transient failure the agent absorbs:**

> **"What do you have on Sunday, August 16th at 6 PM for two?"**

**Expect:** a short pause, then a normal answer. **You will not hear about the failure**, and that
is the whole point. The starter's API is seeded to return `503 TEMPORARY_UPSTREAM_FAILURE` on the
*first* availability request for 2026-08-16; the client retries exactly once, honouring the
server's `retry_after_ms`, and the caller is never told about plumbing.

**Watch terminal 1 — this is the beat's evidence, and it is only visible there:**

```
GET /availability?date=2026-08-16&… HTTP/1.1" 503 Service Unavailable
GET /availability?date=2026-08-16&… HTTP/1.1" 200 OK
```

Two requests, one retry, no third attempt.

**5b — the failure the agent cannot absorb, so it escalates:**

> **"Last thing — can I book a table for twelve people on Friday the 14th?"**
>
> *(agent says twelve is beyond what it can book and offers to put you through to a team member)*
>
> **"Yes please, put me through."**

**Expect:** the agent does **not** attempt the booking and does not pretend it can. Twelve exceeds
Luma's standard maximum of eight, so it offers a team member, and once you accept, it files the
handoff and tells you it is arranged.

**Watch in terminal 2:** `TOOL_CHECK_AVAILABILITY` returns a `HANDOFF_SUGGESTED` result **without
any `RESERVATION_API_AVAILABILITY` line before it** — the party-size limit is enforced in **code**
(`validate_reservation_request`), before any API call, so the model is not being trusted to
remember the rule. Then, after your "yes": `HANDOFF_SUBMITTING` → `RESERVATION_API_HANDOFF` →
`TOOL_REQUEST_HANDOFF`, and terminal 1 shows `POST /handoff … 200`.

**Two points to make out loud, one of them a caveat.** First: the agent claims a transfer only
after the API confirmed it — if `POST /handoff` had failed you would see
`HANDOFF_SUBMISSION_FAILED` and the agent would say so rather than reassure you. Second, honestly:
the *refusal* is a code invariant, but the *handoff call itself* is the model acting on a tool
result that told it to offer one. That split is recorded as a known limitation in
`EVALUATION_RESULTS.md`, and it is a better thing to volunteer than to have found for you.

---

### Close the call

> **"That's everything, thanks. Goodbye."**

The agent says goodbye and ends the call itself; the button returns to **Call**. Terminal 2 prints
`CALL_END_REQUESTED`, the farewell drains, then `SESSION_CLOSED` — **and then the line you came
for.**

---

## 6. Latency capture — the one number this demo exists to produce

At session end the agent emits exactly one line in terminal 2:

```
CALL_LATENCY_SUMMARY  session_id=… stages={'stt': {'count': …, 'p50_ms': …, 'p95_ms': …}, 'llm': {…}, 'tts': {…}, 'end_to_end_observer_time': {'count': …, 'p50_ms': …, 'p95_ms': …}}
```

**Copy that line verbatim** — the whole line, all four stages, do not round anything.

**Paste it into `docs/EVALUATION_RESULTS.md`**, into the
[Live voice call](EVALUATION_RESULTS.md#live-voice-call--2026-08-02) section. That section already
holds the verbatim summary line from the 2026-08-02 call, so add yours as a **second dated
subsection rather than overwriting the first** — two calls with different numbers are evidence of
variance, and replacing the older one destroys that. Do **not** touch the T1–T7 rows: those runs
are text-mode and correctly report "not measured (text-mode)".

Use `end_to_end_observer_time` for
**End-of-speech to first audio**, and write it as an **upper bound**, not as the figure — it is
sampled at observer-dequeue time, so any observer backlog inflates it (CP4 review finding 7, ADR
§9). Something like `p50 ≤ NNN ms (observer-time upper bound, live call YYYY-MM-DD)` is honest;
a bare number is not. Use `llm` p50/p95 for **API latency**, and note that the reservation API's own
per-call `elapsed_ms` values are in terminal 2's `RESERVATION_API_*` lines if you want them
separately.

If the line is missing, the session did not close cleanly — hang up from the browser rather than
Ctrl-C'ing the agent, and check for `CALL_FAILED` above it.

> `STAGE_LATENCY` lines carry the individual samples but only at DEBUG. Set `LOG_LEVEL=debug` in
> `.env` before starting the agent if you want the raw distribution rather than the percentiles.

---

## Running order — under 5 minutes

| | Beat | Time | Cumulative |
|---|---|---|---|
| — | Reset data, both terminals already running, browser open on 7860 | 0:15 | 0:15 |
| — | Press **Call**, allow the mic, agent greets you | 0:10 | 0:25 |
| 1 | Successful reservation | 0:50 | 1:15 |
| 2 | Unavailable time → genuine alternative | 0:45 | 2:00 |
| 3 | Interruption and correction | 0:50 | 2:50 |
| 4 | Cancel `LUMA-4821` | 0:35 | 3:25 |
| 5a | Seeded 503 → silent single retry | 0:25 | 3:50 |
| 5b | Party of twelve → refusal → handoff | 0:40 | 4:30 |
| — | Goodbye, `SESSION_CLOSED`, copy `CALL_LATENCY_SUMMARY` | 0:25 | **4:55** |

**If you are running long, cut in this order:** the modify variant of beat 4 first (cancel is
faster), then 5b, then beat 2. **Never cut beats 1, 3 or 5a** — the confirmation gate, the barge-in
correction and the silent retry are the three things this project is actually about.

## If something goes wrong

| Symptom | Cause | Fix |
|---|---|---|
| Button stuck on **Connecting…**, status turns red | Agent not running, or port 7860 taken by a stale process | Check terminal 2; restart the agent |
| Agent answers but every booking fails | Mock API is down or `RESERVATION_API_BASE_URL` is wrong | `curl http://localhost:7860/health` — if it reports `"reservation_api":"unreachable"` or `"degraded":true`, restart terminal 1 |
| Agent interrupts itself constantly | You are not wearing headphones | Headphones. It is hearing its own TTS |
| `429 RESOURCE_EXHAUSTED` mid-call | Free-tier LLM quota | Confirm `LLM_MODEL=gemini-3.5-flash-lite`. A paid Google AI Studio key removes the risk entirely and is the one thing worth arranging in advance |
| Beat 2 says 6:30 is available; beat 4 says the code is already cancelled | Data not reset | `curl.exe -X POST http://localhost:8000/admin/reset` (PowerShell) or `curl -X POST http://localhost:8000/admin/reset` (macOS/Linux), then hang up and press **Call** for a clean session |
| Beat 5a shows no `503` | The seeded failure is once **per reset** and a rehearsal already spent it | Reset, then re-run 5a |
| Agent mishears a name or a digit | Real STT on a real microphone | Say it again. This is honest demo material — correcting a misheard detail *is* beat 3's machinery working |
