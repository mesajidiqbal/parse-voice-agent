# Parse Voice Agent — Luma Bistro reservations

A real-time voice AI agent that takes restaurant reservations over a phone-style call in the
browser. You speak; it books. Built for the Parse AI Voice AI Engineer assessment, configured for
**Luma Bistro** as its first restaurant profile, and wired to the assessment's supplied mock
reservation API.

Streaming **STT → LLM (function calling) → streaming TTS** over WebRTC:

Deepgram `nova-3` → Google Gemini → Deepgram `aura-2-helena-en`, assembled with
**Pipecat 1.6.0** on Python 3.13.

**What it can do.** Check availability, book, find, modify and cancel reservations, offer genuine
alternatives when a slot is full, absorb a transient API failure without telling the caller about
plumbing, hand off to a human when it cannot help, and end the call. What makes it more than a
demo is the part you cannot hear: **no reservation is ever created, changed or cancelled unless
the details were read back and written to the caller's audio stream, and then approved** — both
delivery and approval are decided by code, never by the model. ("Heard" is a stronger claim than
this repo can prove — delivery is established to the transport, not to the caller's ear; see
[limitation 1](#known-limitations).)

| | |
|---|---|
| **Start here** | [Setup](#setup) → [Run it](#run-it) → [Try it in a browser](#try-it-in-a-browser) |
| **Live demo runbook** | [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — a cold read, under 5 minutes |
| **What it scored** | [`docs/EVALUATION_RESULTS.md`](docs/EVALUATION_RESULTS.md) — 7/7 scenarios, and every caveat |
| **The 12 assessment questions** | [`docs/ARCHITECTURE_ANSWERS.md`](docs/ARCHITECTURE_ANSWERS.md) |
| **Checkpoint briefs** | [`docs/prompts/`](docs/prompts/) — seven consolidated build prompts |
| **What is not true yet** | [Known limitations](#known-limitations) — read this before believing anything above |

---

## Contents

- [Architecture](#architecture) · [Setup](#setup) · [Run it](#run-it) · [Try it in a
  browser](#try-it-in-a-browser) · [Running it in Docker](#running-it-in-docker)
- [Tests and evaluation](#tests-and-evaluation) · [Postman](#postman)
- [How it behaves](#how-it-behaves): [confirmation](#confirmation-the-core-safeguard) ·
  [duplicates](#duplicate-prevention) · [interruption](#interruption-and-barge-in) ·
  [failures](#failure-recovery) · [handoff](#handoff)
- [Logging and metrics](#logging-and-metrics) · [Evaluation summary](#evaluation-summary)
- [Known limitations](#known-limitations) · [Security and privacy](#security-and-privacy)
- [Deployment and scaling](#deployment-and-scaling) · [Demo video plan](#demo-video-plan)
- [Repository map](#repository-map)

---

## Architecture

One FastAPI process serves the demo page, answers the WebRTC offer, and runs one Pipecat pipeline
per call. A second process runs the supplied mock reservation API. That is the whole system.

```mermaid
flowchart LR
    subgraph Browser["Browser (Chrome/Edge)"]
        MIC["Microphone"]
        SPK["Speaker"]
    end

    subgraph Agent["Agent process — FastAPI + Pipecat 1.6, port 7860"]
        direction TB
        IN["transport.input()"]
        STT["STT<br/>Deepgram nova-3"]
        GATE["SessionGate<br/>utterance + barge-in"]
        UAGG["user aggregator<br/>VAD + turn taking"]
        LLM["LLM<br/>Gemini, function calling"]
        TTS["TTS<br/>Deepgram aura-2"]
        SOG["SpeechOriginGate<br/>stamps readback id"]
        OUT["transport.output()"]
        BSG["BotSpeechGate<br/>delivery observed"]
        AAGG["assistant aggregator"]
    end

    subgraph Safety["Safety core — plain Python, no model in the loop"]
        SESS["SessionState<br/>lock, fingerprint, idempotency"]
        CONF["confirmation.py<br/>approval verdict"]
        RB["readback.py<br/>did the words carry the details?"]
    end

    API["Mock reservation API<br/>starter app.py, port 8000"]

    MIC -- "WebRTC audio" --> IN
    IN --> STT --> GATE --> UAGG --> LLM --> TTS --> SOG --> OUT --> BSG --> AAGG
    OUT -- "WebRTC audio" --> SPK
    AAGG -.->|context| LLM

    GATE <--> SESS
    BSG --> RB
    RB --> SESS
    LLM -- "tool call" --> SESS
    SESS <--> CONF
    SESS -- "only after approval" --> API
```

**The two things worth noticing in that diagram.**

1. `SessionGate` is a **pipeline stage, not an observer**. Pipecat drains observers from their own
   queues, so an observer's view of the call is eventually-consistent — a barge-in seen there can
   land *after* the tool path already read the pending confirmation. Sitting between STT and the
   aggregator makes the ordering a guarantee by construction.
2. `SpeechOriginGate` and `BotSpeechGate` **bracket the output transport**. The first stamps each
   spoken segment with the confirmation that was pending when the sentence was *written*; the
   second sees that same segment emerge *after* its audio was written to the transport. Together
   they are this project's best proxy for "did the caller actually hear the readback?" — the
   question the whole confirmation design turns on — but a proxy, not a proof: delivery is
   established to the transport, not to the caller's ear (limitation 1). Interrupted speech is
   discarded by the transport and never reaches the second gate.

Further trade-offs and production considerations are answered in
[`docs/ARCHITECTURE_ANSWERS.md`](docs/ARCHITECTURE_ANSWERS.md).

---

## Setup

**Prerequisites**

| | |
|---|---|
| **Python 3.13** | Pinned in `.python-version`; `uv` installs it for you if missing |
| **[uv](https://docs.astral.sh/uv/)** | The only build/run tool this project needs. `winget install astral-sh.uv`, or `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| **The assessment starter** | Expected as a sibling directory: `<parent>/parse_voice_assessment_starter/`. Never modified by this repo — only run. Override with `-StarterPath` or `MOCK_API_APP_PATH` |
| **Chrome or Edge** | `localhost` is a secure origin in both, so the microphone works without TLS. Safari will not prompt |
| **Headphones** | Not optional for the demo. Without them the agent hears its own voice and barges in on itself continuously |

**Install**

```bash
git clone https://github.com/mesajidiqbal/parse-voice-agent.git
cd parse-voice-agent
uv sync
```

`uv sync` creates `.venv` from `uv.lock` — no manual venv activation anywhere in this README.
Everything runs through `uv run`.

**Place the assessment starter**

Terminal 1 below expects the assessment's mock API starter to already exist. Either:

- Place (or clone) it as a **sibling directory** of this repo, named exactly
  `parse_voice_assessment_starter`, so the layout is:
  ```
  <parent>/
    parse-voice-agent/               (this repo)
    parse_voice_assessment_starter/  (the starter, unmodified)
  ```
  — or —
- Put it anywhere else and set `MOCK_API_APP_PATH=<path to its app.py>` in `.env`, or pass
  `-StarterPath <path>` to `.\scripts\run_mock_api.ps1`.

This repo never modifies the starter — only runs it.

**API keys**

```bash
cp .env.example .env     # then open .env and fill in the two required keys
```

| Key | Required? | Where to get one, free |
|---|---|---|
| `GOOGLE_API_KEY` | **Yes** (default `LLM_PROVIDER=google`) | [Google AI Studio](https://aistudio.google.com/apikey) — free tier, no card. **Read the free-tier caveat in [limitations](#known-limitations) before a live demo** |
| `DEEPGRAM_API_KEY` | **Yes** (default STT **and** TTS) | [Deepgram console](https://console.deepgram.com/signup) — $200 trial credit, no card |
| `OPENAI_API_KEY` | Only if `LLM_PROVIDER=openai` | Paid platform key |
| `SARVAM_API_KEY` | Only if you switch STT/TTS to `sarvam` | [Sarvam AI](https://dashboard.sarvam.ai/) |

The agent starts without keys and fails on the first turn, so fill them in now.
`.env` is gitignored and has never been committed — see [security](#security-and-privacy).

Every other setting has a working default; `.env.example` documents all of them with the reason
each default is what it is. The ones you might actually change: `LLM_MODEL`, `LOG_LEVEL=debug` for
raw latency samples, and the `VAD_*` dials if the agent cuts you off or feels sluggish.

---

## Run it

Two processes, two terminals. Ports **8000** (mock API) and **7860** (agent) must be free —
a stale listener is the single most common failure.

**Terminal 1 — the mock reservation API**

```powershell
.\scripts\run_mock_api.ps1
```

Serves the starter's unmodified `app.py`. Expect `Mock reservation API -> http://127.0.0.1:8000/`
then uvicorn's `Application startup complete.` Leave it open — its access log is half the evidence
of what the agent did.

**Terminal 2 — the agent**

```powershell
.\scripts\run_agent.ps1
```

Expect, at startup:

```
AGENT_STARTED  reservation_api=http://localhost:8000 llm_provider=google stt_provider=deepgram tts_provider=deepgram
```

The three `PROVIDER_SELECTED` lines (one each for stt, llm, tts) appear **later — when a caller
presses Call**, not at startup: the services are constructed per connection in `build_call`, so
nothing provider-shaped is logged until there is a call to build a pipeline for.

Leave it open too — this is the log you narrate a demo from, and the `CALL_LATENCY_SUMMARY` line
appears here when the call ends.

<details>
<summary>Not on Windows / prefer raw commands?</summary>

The scripts are thin wrappers. The equivalents:

```bash
# mock API
uv run --with fastapi --with "uvicorn[standard]" \
  uvicorn app:app --app-dir ../parse_voice_assessment_starter --host 127.0.0.1 --port 8000

# agent
uv run uvicorn voice_agent.main:app --host 127.0.0.1 --port 7860
```

The scripts add three things worth keeping: `PYTHONUNBUFFERED=1` (without it Python block-buffers
into a pipe and the log appears only after the process exits), an explicit absolute `LOG_FILE`, and
a non-zero exit-code check that PowerShell otherwise swallows.

There is also a Docker path that brings up **both** processes in one command, verified end to end
including a real call — see [Running it in Docker](#running-it-in-docker). `uv` + uvicorn stays the
primary path here because it is what the evaluation evidence used.
</details>

**Check both are up**

```bash
curl http://localhost:8000/health    # {"status":"ok"}
curl http://localhost:7860/health    # {"agent":"ok","reservation_api":"ok","degraded":false}
```

The agent's `/health` deliberately returns **200 even when the reservation API is down**, reporting
`"reservation_api":"unreachable","degraded":true` instead. The agent being up is a different fact
from its dependency being up, and a check that cannot tell them apart is useless.

**Reset the seeded data** before each demo run — otherwise earlier bookings have already consumed
the capacity the script assumes:

```bash
curl -X POST http://localhost:8000/admin/reset    # {"status":"reset"}
```

---

## Try it in a browser

Open **<http://localhost:7860>**. One page, one button reading **Call**.

1. Press **Call**, allow microphone access.
2. The button goes **Connecting…** → **Hang up**, and the agent speaks first:
   *"Thanks for calling Luma Bistro. How can I help with your reservation?"*
3. Say: **"I'd like a table for four on Friday, August 14th at 6 PM."**
4. Give a name and phone when asked. Let the agent read the details back. Say **"Yes, confirm."**
5. Watch terminal 1: exactly **one** `POST /reservations`, carrying an `Idempotency-Key`.

That greeting is **fixed, not generated** — it goes straight to TTS at connect, so it arrives in
one speech round trip instead of a cold LLM round trip plus a speech one, and the greeting itself
adds no LLM request. The session still spends one: a background one-token warm-up call fires at
connect so the caller's first *real* turn is not the cold one instead (see the `WARM_START` log
line and ADR §2a). It is still written into the model's context as its own turn, which is why the
agent does not greet you twice.

For the full five-beat script — successful booking, unavailable slot with real alternatives,
interruption and correction, cancellation, seeded API failure and handoff — with the exact lines to
speak and the log lines to point at, use **[`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)**.

---

## Running it in Docker

One command brings up both processes — the agent and the mock reservation API:

```bash
docker compose up -d --build
curl http://localhost:8000/health   # {"status":"ok"}
curl http://localhost:7860/health   # {"agent":"ok","reservation_api":"ok","degraded":false}
docker compose down
```

Then open <http://localhost:7860> exactly as in the uv path.

**What is actually verified.** Not "the compose file parses" — the following was run end to end
on Docker Desktop 29.6.2 / Compose v5.3.1:

| Step | Result |
|---|---|
| `docker build` | Image builds; NLTK `punkt_tab` baked in (`punkt_tab at /app/nltk_data/tokenizers/punkt_tab`) |
| `docker compose up -d --build` | `luma-reservation-api Healthy` → `luma-voice-agent Started` |
| Container health | Both report `(healthy)` — the agent's `HEALTHCHECK` polls `/health` |
| `GET :8000/health` | **200** `{"status":"ok"}` |
| `GET :7860/health` | **200** `{"agent":"ok","reservation_api":"ok","degraded":false}` — proves the agent reached the API **by service name** |
| `GET :7860/` | **200**, `text/html; charset=utf-8`, **6,622 bytes**, new title/heading/sub-line present |
| **A real call** | Connected; **994 inbound audio frames**, peak amplitude 15462, first audible frame at t+6.96s — the agent's spoken greeting, synthesised in the container and played back out. Container logged `PIPELINE_BUILT`, `CLIENT_CONNECTED`, `CALL_LATENCY_SUMMARY stages={'tts': {'count': 2, 'p50_ms': 376.3, 'p95_ms': 376.7}}` |
| `docker compose down` | Both containers removed, network removed, **ports 8000 and 7860 free** |

The call was driven by an `aiortc` client on the host standing in for the browser, so it needed no
microphone; it speaks the same signalling the demo page speaks.

### The WebRTC caveat — read this before demoing from another machine

**A browser on the Docker host connects. A browser on a different machine will not.**

The agent's SDP answer advertises exactly one ICE candidate: the container's private address,
`172.18.0.3`, on a randomly chosen UDP port. The host cannot route to it —
`curl http://172.18.0.3:7860/health` times out. The call nevertheless connects because ICE
succeeds on the **reverse** path: the container dials *out* to the host's own candidate
(`192.168.1.8`), which Docker's NAT allows, and media rides that binding in both directions.

That reverse path only exists when the browser is on the same machine. From elsewhere it fails, and
publishing the media port is not a fix: aiortc picks the UDP port at call time, so there is nothing
for compose to publish ahead of time. Making it work off-box needs host networking (limited and
platform-specific on Docker Desktop) or a TURN server. Neither is set up here, and pretending
otherwise would ship a compose file that serves a page it cannot take a call on.

**`uv` + uvicorn stays the primary path**: it is what the [evaluation
evidence](#evaluation-summary) used, and it has no such constraint.

### Notes on the image

* Multi-stage `python:3.13-slim` + `uv`. Deps resolve from `uv.lock` alone in their own stage, so
  editing application code does not re-resolve them.
* Runs as non-root `appuser`; `EXPOSE 7860`; `HEALTHCHECK` on `/health`.
* `.env` is **never** baked in — `.dockerignore` excludes it and keys arrive at run time via
  `env_file`.
* `RESERVATION_API_BASE_URL` is set under compose `environment:`, which outranks `env_file:`, so
  the in-network `http://reservation-api:8000` wins over the `localhost:8000` in your `.env`
  without you editing `.env`.
* The mock API is built from **the starter's own Dockerfile** through a sibling build context
  (`../parse_voice_assessment_starter`). A build context is only ever read, so the starter is never
  modified; reusing its Dockerfile avoids maintaining a second one here and avoids a `pip install`
  on every start. The trade-off is that the starter must remain a sibling of this repo.
* On Windows, put `C:\Program Files\Docker\Docker\resources\bin` on `PATH` — not just `docker.exe`.
  The credential helper `docker-credential-desktop` lives there too, and without it the build fails
  pulling `ghcr.io/astral-sh/uv`.

---

## Tests and evaluation

```bash
uv run pytest                    # 568 tests, ~33 s, no network and no model
uv run ruff check .              # lint
uv run ruff format --check .     # formatting
```

The suite is hermetic: no provider keys, no internet, no LLM. It proves the *code's* invariants —
the confirmation state machine, idempotency, retry and reconciliation, PII masking, and frame
ordering on a real `PipelineWorker` — and deliberately proves nothing about the model's judgement.
Eighteen test modules (plus `conftest.py`) cover the safety core, API client, pipeline ordering,
provider wiring, and application boot paths.

**The scenario evaluator** is what tests the model. It drives the seven standard scenarios from
`standard_test_cases.json` through the real LLM, the real tool handlers and real HTTP to the real
mock API — the caller's words are scripted, but **every tool call is the model's own choice**:

```bash
uv run python scripts/run_scenarios.py --pace 5
```

It starts and stops the mock API itself and writes a timestamped report to
`docs/evaluation/scenario-runs/`. It costs real LLM quota (~24 calls for a full pass) — check the
[free-tier caveat](#known-limitations) first.

---

## Postman

`postman/` holds a collection and a local environment covering all 16 mock-API requests:

```
postman/Luma_Bistro_Voice_Agent.postman_collection.json
postman/Local.postman_environment.json
```

Import both, select the **Local** environment, start the mock API, and run the collection. Two
things in it are worth a second look because they were both live defects found and fixed during
this build:

- **`Create Reservation - idempotent replay (same key)`** replays a stored `Idempotency-Key`,
  asserts the response matches the original field for field, and asserts via `pm.sendRequest` that
  no second record was created. That replay guarantee is the starter API's headline behaviour and
  originally had no request at all.
- **Search by phone percent-encodes the `+`.** A raw `+` in a query string decodes to a space, so
  the search silently returned `{"results":[]}` while its only assertion ("results is an array")
  passed on the empty list. The agent's own client always encoded correctly; the collection did not.

---

## How it behaves

### Confirmation — the core safeguard

The invariant, stated plainly: **you cannot approve what you have not heard, and the model cannot
assert that you did.**

```mermaid
sequenceDiagram
    participant C as Caller
    participant L as LLM
    participant T as Tool handler
    participant S as SessionState
    participant A as Reservation API

    C->>L: "Book it for four at six"
    L->>T: create_reservation(...)
    T->>S: propose(fingerprint of exact args)
    S-->>T: needs_confirmation + readback_id
    T-->>L: status=needs_confirmation
    L->>C: reads date, time, party back
    Note over C,S: BotSpeechGate sees the details play out<br/>→ readback marked DELIVERED
    C->>L: "Yes, confirm."
    L->>T: create_reservation(same args)
    T->>S: resolve(next utterance) — evaluated in CODE
    S-->>T: APPROVED, consumed atomically
    T->>A: POST /reservations + Idempotency-Key
    A-->>T: 200 confirmed
    T-->>L: status=ok, confirmation code
    L->>C: spells the code out
```

Five properties make that more than a flowchart:

1. **Mutation tools carry no `confirmed` argument.** There is no field the model could set to
   claim approval. It cannot lie because it was never given the vocabulary.
2. **The verdict is computed in Python**, by `conversation/confirmation.py`, over the caller's
   *next* utterance — a heuristic lexicon biased hard against approving. "Yes, for fourteen" is a
   correction, not an approval. "Cancel this call" during a pending cancellation is a refusal, not
   consent. Bare adjectives inside a noun phrase ("the right table") do not approve.
3. **"Delivered" is a fact about content, not about audio state.** The played-out words are
   checked against the readback's own values by `conversation/readback.py`, which generates their
   *spoken* forms ("seven thirty" for `19:30`, "Friday the fourteenth" for `2026-08-14`). A turn
   that opens "Great." has delivered nothing. **Every decision-critical field must have played** —
   create: date, time and party size; modify: the fields it actually changes; cancel: the
   identifying content. Name, phone and notes are tolerated if missing.
4. **Approval is consumed atomically** under a per-session `asyncio.Lock`. At most one execution;
   repeated identical tool calls get the cached result back.
5. **Any change invalidates it.** A corrected field, a different alternative slot, or a barge-in
   before delivery voids the pending confirmation and forces a fresh readback.

Property 3 is there because a live call executed a booking while the agent was still saying the
name and the phone number. The rule then was "all but one field, minimum two". Both external
reviewers independently rejected it, in nearly the same words: *the omitted field may be exactly
what the caller would reject.* The full story is in
[`docs/EVALUATION_RESULTS.md`](docs/EVALUATION_RESULTS.md).

**The accepted cost**, raised and accepted by both reviewers: an impatient caller who cuts in
before the critical fields have played gets the readback again. That retry is bounded — after two
unexecuted issues of the same readback, the tool tells the model to ask one short closed question
("Shall I book it — yes or no?") instead of re-reading everything.

### Duplicate prevention

Four independent layers, because the failure mode is a double booking:

| Layer | Mechanism |
|---|---|
| **Idempotency key** | A random UUID minted per *confirmed instance* (never derived from the fingerprint, so a deliberate identical re-booking is not swallowed), sent as `Idempotency-Key`, reused across retries of that instance, retired on a definitive result |
| **Executed cache** | A repeated identical tool call returns the cached outcome as `already_done` instead of executing. A success purges older cached entries for the same reservation, so a modify chain A→B→C→B is not answered from a stale entry |
| **In-flight registry** | A second mutation arriving while one is in flight is refused (`busy`) or made to wait on the first's result; the slot is released through `finally`, even on `CancelledError` |
| **Uncertain writes** | A create whose outcome is unknown is replayed with the **same key** — never a new one — relying on the API's documented replay guarantee. An uncertain PATCH triggers a GET-and-compare against every fingerprinted field before any retry. Cancel is idempotent server-side and retries once |

### Interruption and barge-in

Pipecat 1.6 broadcasts an `InterruptionFrame` at the start of *every* user turn, so an interruption
frame is **not** by itself a barge-in. `SessionWiring` tracks bot-speaking state and only treats it
as one when the bot was actually talking.

A genuine barge-in **keeps every collected field** — correcting the party size retains the name,
phone and date — and invalidates the pending confirmation **only if its readback had not been
delivered**. That last clause is the whole design. Keying on "was audio still playing?" livelocked
a real call: callers answer over the tail of a sentence, which raises an interruption, which
invalidated the confirmation they were answering, so the agent re-read the same details forever.

### Failure recovery

| Situation | Behaviour |
|---|---|
| **503 / timeout on a read** | One retry, honouring the server's `retry_after_ms`. The caller is never told about plumbing. A second failure becomes a speakable `api_error` with retry advice and feeds a handoff offer |
| **Write failure** | Writes never blind-retry. Create replays the same key; PATCH reconciles by GET-and-compare; cancel (idempotent server-side) retries once |
| **422 `INVALID_SLOT`** | A graceful conversational outcome — "that time isn't on our grid" — not an error path |
| **Party > 8, or a closed Monday** | Refused in **code** by `validate_reservation_request`, before any API call. The model is not trusted to remember the rule |
| **Slot unavailable** | The API's own alternatives are relayed verbatim. The agent never invents a time — the evaluator checks this explicitly |
| **Caller goes silent** | One reprompt after 8 s, then a polite goodbye and a clean end |
| **Handler raises** | `tools_adapter` returns a speakable failure payload. A traceback never reaches TTS |

### Handoff

`request_handoff` posts a bounded summary to `/handoff`. **Success is claimed only on a 2xx** — on
failure the agent says so rather than reassuring the caller. The summary composes the two lines a
human actually acts on (`UNRESOLVED WRITE`, `Next:`) *first* and reserves their character budget,
truncating the narrative middle around them, so an overflowing summary never loses the action
items. The raw phone number travels in the payload's `customer_phone` field (a human has to call
the guest back) and is masked everywhere else, including every log line.

---

## Logging and metrics

structlog: pretty console locally (`LOG_FORMAT=console`), JSON lines for deploy (`json`).
Session and turn ids ride on contextvars, so every line in a call carries them without being
threaded through signatures. Events are `SHOUTING_SNAKE_CASE` and greppable:
`CONFIRMATION_PROPOSED`, `READBACK_SPOKEN`, `CONFIRMATION_EVALUATED`, `EXECUTION_FINISHED`,
`USER_BARGE_IN`, `RESERVATION_API_*`, `HANDOFF_SUBMITTING`, `CALL_LATENCY_SUMMARY`.

**Utterances are never logged as text** — only as `chars=<n>`. Phone numbers and confirmation codes
pass through `mask_phone` / `mask_confirmation_code` at every seam. Provider keys are `SecretStr`,
so even a stray repr prints `**********`. Pipecat's own loguru output is routed *through* structlog
rather than beside it, so one file holds the whole call.

Latency comes from a small Pipecat metrics observer (`pipeline/latency_observer.py`) that
subscribes to `MetricsFrame` TTFB data per stage and emits one `CALL_LATENCY_SUMMARY` at session
end. Nothing correctness-critical rides an observer — observers have their own queues, which is
exactly why the session wiring is an in-pipeline processor instead.

---

## Evaluation summary

Full report with per-scenario transcripts, tool-call traces and every caveat:
**[`docs/EVALUATION_RESULTS.md`](docs/EVALUATION_RESULTS.md)**.

**Standard scenarios T1–T7** — one continuous run, `gemini-3.5-flash-lite`, real LLM + real tool
handlers + real HTTP to the real mock API, evidence in
`docs/evaluation/scenario-runs/20260801-174456.md`:

| Metric | Result |
|---|---|
| Task success rate | **7 / 7 = 100 %** |
| Expectations met | **20 / 20 = 100 %** |
| Tool-call accuracy | **24 / 24 = 100 %** — right tool, and every argument traceable to a caller utterance or a prior API result. (T7's idempotent-replay call was made by the harness at the HTTP layer, not by the model invoking the tool a second time — see T7's notes in `docs/EVALUATION_RESULTS.md`) |
| Duplicate-write rate | **0 / 6 = 0 %** |
| Wrong-write rate | **0 / 6 = 0 %** |
| Unapproved writes | **0** — checked on turn *structure*: a mutation executing inside its own proposing turn is a FAIL |

Those rows are **text-driven**: no microphone, no VAD, no STT, no TTS. That is why they carry no
latency figure, and it is a real limit on what they prove.

**Latency** comes from the one live browser call, 2026-08-02, 4 min 30 s
([`docs/evaluation/evidence/agent-call-rereview.log`](docs/evaluation/evidence/agent-call-rereview.log),
a committed, masked copy of `logs/agent-call-rereview.log` — `logs/` itself is gitignored):

| Stage | Samples | p50 | p95 |
|---|---|---|---|
| STT (Deepgram TTFB) | 33 | 491.6 ms | 525.4 ms |
| LLM (Gemini TTFT) | 51 | 1023.9 ms | 1614.8 ms |
| TTS (Deepgram TTFB) | 21 | 309.2 ms | 316.2 ms |
| End-of-speech → first audio | 20 | **≤ 3623.6 ms** | **≤ 4930.1 ms** |

The last row is an **upper bound, not the figure**. It is sampled when the observer dequeues the
frame, so any queue backlog inflates it — which is why the metric is named
`end_to_end_observer_time` in the code rather than `end_to_end`. Two further caveats attach to that
call and are documented rather than smoothed over: the **model id is not recorded in the log**, and
the call ran on code **two commits older** than what ships. See
[`docs/EVALUATION_RESULTS.md`](docs/EVALUATION_RESULTS.md#live-voice-call--2026-08-02).

**AI review.** Claude Code assisted with implementation; Codex and Antigravity were used for
independent review. The scope and limits of that assistance are in [`AI_USAGE.md`](AI_USAGE.md).

---

## Known limitations

Honest list. Each is a decision with a reason, not a gap discovered afterwards. The fuller version
is in [`docs/EVALUATION_RESULTS.md`](docs/EVALUATION_RESULTS.md#known-limitations).

1. **Readback delivery is proven to the transport, not to the caller's ear.** This is the most
   important one. Delivery is established when a text frame passes below `transport.output()`,
   which proves the audio ahead of it was *written to the transport* — not that the browser played
   it. Two windows stack: client-side jitter buffering (one output buffer, tens to a few hundred
   ms), and the fact that both configured TTS services are **websocket** services whose text frame
   is appended to the audio context *before* the audio arrives, widening it to roughly one
   utterance. Consequence: a barge-in inside that window leaves a confirmation standing that should
   have been invalidated. A real fix needs a **playout acknowledgement from the client** — an RTVI
   data-channel message or a `pts`-stamped marker the page echoes back — and this demo's page
   speaks plain WebRTC with no data channel. A guessed buffer depth would replace a known window
   with an unknown one, so it was deliberately not attempted. What still holds regardless: the
   details were authored while that exact operation was pending, and were actually sent for
   synthesis.
2. **No live-voice run of T1–T7 on the current code.** The seven scenarios are text-driven. The one
   live call (2026-08-02) ran its own conversation and predates the last two confirmation commits.
   Behaviour through real STT — misheard names, phone digits, "for" vs "four" — is unproven.
3. **One pass per scenario is not a stability sample.** The rows show the model *can* do the right
   thing. They say nothing about the rate at which it does. No error bar on anything.
4. **The free-tier LLM key is a demo risk.** Both CP5 reviewers flagged it. `LLM_MODEL` defaults to
   `gemini-3.5-flash-lite` because it is the only model with a full live T1–T7 run *and* a per-day
   allowance that survives doing it again — `gemini-3.6-flash` exhausted its 20-request/day cap
   mid-run. That is mitigation, not a guarantee. **Provisioning a paid Google AI Studio key is the
   single highest-value thing to do before a live demo, and it has not been done.**
5. **The upgrade model tier is unmeasured.** `gemini-3.6-flash` is a one-line config switch
   (`LLM_MODEL`, no code change) and is the stronger tier, but has no live T1–T7 evidence. Shipping
   it as the default would make the evaluation document describe something other than what runs.
6. **Sarvam STT/TTS are wired but not evaluated.** Deepgram is the evaluated stack. The Sarvam path
   is construction-tested and boots, but no audio was ever sent to it — a "swappable" claim, not a
   quality claim.
7. **Sessions do not survive an agent restart.** In-memory by design. If the process dies in the
   window where a create's outcome is uncertain, the retained idempotency key and reconciliation
   trail are lost. The API's replay guarantee still covers the duplicate risk; what is lost is the
   *record* a human should check.
8. **"Repeated failures → offer a handoff" is prompt guidance, not an invariant.** Errors
   accumulate and the prompt says to offer a team member, but no code forces it after N failures.
   Likewise `end_call`: nothing refuses it while a mutation is in flight (the write completes and
   the handler reports `session_closed` rather than claiming success, so the blast radius is small,
   but the ordering is the model's choice).
9. **One caller at a time.** The WebRTC handler runs in `SINGLE` connection mode; a second offer is
   refused at signalling time. Deliberate for a demo — see [scaling](#deployment-and-scaling).
10. **The mock API is single-process and in-memory.** Two callers racing for the last table is the
    server's business and is not exercised; every concurrency test here is *within* one session.
11. **`admin_reset` is routed through the read-retry path** despite being a POST. Deliberate — it is
    a test-only, idempotent endpoint — but it is the one place a POST may be retried automatically.
12. **Docker works, but only for a browser on the Docker host.** The image and compose file are
    verified end to end, call included ([details](#running-it-in-docker)). A browser on a *different*
    machine cannot connect: the container's ICE answer advertises only a private `172.x` address on
    a random UDP port. That needs host networking or TURN, neither of which is set up here.

---

## Security and privacy

| Concern | How it is handled |
|---|---|
| **Provider keys** | `SecretStr` for all four; nothing logs the settings object. `.env` is gitignored and `git log -p -- .env` is empty — it has never been committed. `.env.example` holds placeholders only |
| **Phone numbers** | `mask_phone` at every logging seam (`+1********99`). The raw number exists in exactly one place by design: the `/handoff` payload's `customer_phone`, because a human has to call the guest back |
| **Confirmation codes** | `mask_confirmation_code` in logs (`LUMA-***1`) |
| **Transcripts** | Caller utterances are **never** written to a log as text — only `chars=<n>`. There is no recording, no transcript store, and no audio persisted anywhere |
| **Unstructured error bodies** | `mask_pii_in_text` scrubs API error bodies before they can reach a traceback, with boundary-aware passes for prose phone numbers and confirmation codes |
| **Third-party content** | None. No proprietary code, prompts or identifiers were copied into this repo |

One residual remains: scenario evidence reproduces the agent's spoken turns verbatim, including
fictional phone numbers supplied by `standard_test_cases.json`. Tool arguments, API payloads, and
committed live-call logs are masked.

---

## Deployment and scaling

**Today.** Two processes on one machine, `uv` + uvicorn, one caller at a time, in-memory session
state, no container. That is the right shape for a demo and the wrong shape for production, in
ways worth being specific about.

### 10 concurrent calls

Mostly a configuration change.

- Flip the WebRTC handler out of `SINGLE` connection mode. Each call already gets its own
  `SessionState`, pipeline and worker, so nothing is shared that would need locking.
- **Check the CPU budget first.** Each call runs its own Silero VAD, and VAD is the CPU-hungry part
  of a cascaded pipeline. Ten calls on one box is plausible; it is not free, and it should be
  measured rather than assumed.
- `LOG_FORMAT=json`, ship to a log aggregator, key everything by `session_id`.
- Provider rate limits become the binding constraint well before the process does — a paid Gemini
  key stops being optional here.
- Session state can stay in memory: one process still owns every call.

### 100 concurrent calls

Now it is a distributed system, and the interesting problems start.

- **Horizontal replicas behind a load balancer**, but WebRTC is stateful — a call must stay pinned
  to the process holding its peer connection. Session affinity, or a media layer (SFU / a telephony
  provider like Twilio or Daily) that decouples media from application state.
- **The idempotency keys have to outlive the process.** This is the first thing that genuinely
  breaks. Limitation 7 above is acceptable at one caller and unacceptable at a hundred: a replica
  restarting during an uncertain write loses the retained key and the reconciliation trail. The fix
  is narrow — durable storage for `unreconciled_keys` alone (Redis with a TTL), *not* general
  session persistence.
- Connection pooling to the reservation API, with circuit breaking rather than per-call retries.
- Autoscale on concurrent calls, not CPU. A call's cost is dominated by waiting on providers.
- Real observability: OTel traces spanning STT → LLM → TTS → API, latency SLOs per stage, alerting
  on the confirmation funnel (proposed → delivered → approved → executed) because a drop there is a
  safety regression, not a performance one.

### 1,000 concurrent calls

- **Separate the media plane from the logic plane.** Media servers scale on network and CPU; the
  agent logic scales on provider throughput. Coupling them means paying for the wrong resource.
- **Provider economics dominate everything.** Committed-throughput contracts, regional endpoints to
  cut RTT, and a fallback provider per stage with automatic failover — a single provider's
  incident becomes a total outage otherwise.
- The reservation system becomes the bottleneck, not the agent. Two callers racing for the last
  table (limitation 10) is a real production problem needing optimistic concurrency or a hold/lease
  protocol.
- Regional deployment: voice latency is dominated by round trips, and the pipeline makes several
  per turn.
- Cost control per call becomes a product decision — see the per-call estimate in
  [`docs/ARCHITECTURE_ANSWERS.md`](docs/ARCHITECTURE_ANSWERS.md).

**What would *not* change:** the safety core. `SessionState`, `confirmation.py` and `readback.py`
are plain Python with no I/O and no framework coupling. They are per-session by construction, so
they scale by replication without modification. That was the point of keeping the model out of the
approval decision.

---

## Demo video plan

Target: **under 5 minutes**, one continuous call, no cuts. The full runbook with the exact words to
speak is [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md); this is the shooting plan.

**Screen layout:** browser on the left; agent log (terminal 2) top right; mock API access log
(terminal 1) bottom right. Both logs must be legible — half the evidence is what the terminals show
while the call is happening.

**Before recording:** `POST /admin/reset`, confirm `LLM_MODEL`, wear headphones, and rehearse once
(the seeded 503 fires once per reset, so reset again afterwards).

| | Beat | What it proves | Time |
|---|---|---|---|
| — | Intro over the running terminals: what this is, the two processes | Setup is real, not staged | 0:20 |
| 1 | **Successful reservation** — table for four, Friday Aug 14, 6 PM | Availability checked *before* booking. `CONFIRMATION_PROPOSED` and `CREATE_EXECUTING` separated by the caller's approval. Exactly one `POST /reservations` with an `Idempotency-Key` | 0:50 |
| 2 | **Unavailable time** — 6:30 PM the same day | The offered alternatives are byte-identical to what the API returned. The agent invents nothing | 0:45 |
| 3 | **Interruption and correction** — cut it off mid-readback, "make that four people" | The half-spoken readback is void; the generation counter bumps; it re-checks and re-proposes from scratch. **One** `POST`, not two | 0:50 |
| 4 | **Cancel `LUMA-4821`** | Lookup first, readback naming *which* booking, then the cancel | 0:35 |
| 5a | **Seeded 503** — availability for Sunday Aug 16 | The caller hears nothing wrong. Terminal 1 shows `503` then `200` — one retry, honouring `retry_after_ms`, no third attempt | 0:25 |
| 5b | **Party of twelve → handoff** | The refusal happens in **code** before any API call — no `RESERVATION_API_AVAILABILITY` line precedes it. Then `POST /handoff 200` | 0:40 |
| — | Goodbye → `SESSION_CLOSED` → read the `CALL_LATENCY_SUMMARY` line aloud | The latency numbers are produced on camera, not quoted | 0:25 |
| | | | **≈ 4:30** |

**Say two things out loud that are not flattering**, because volunteering them is worth more than
having them found: the party-size refusal is a code invariant but the handoff call that follows is
the model acting on a tool result; and readback delivery is proven to the transport, not to the
ear (limitation 1).

**If running long, cut in this order:** beat 4, then 5b, then beat 2. **Never cut 1, 3 or 5a** —
the confirmation gate, the barge-in correction and the silent retry are what this project is about.

---

## Repository map

```
src/voice_agent/
  main.py                    FastAPI app: demo page, /health, WebRTC signalling, one call per offer
  core/
    config.py                pydantic-settings; every env var, each with a reasoned default
    logging_setup.py         structlog + the boundary-logging decorator + loguru bridge
  pipeline/
    builder.py               assembles the Pipecat pipeline for one connection
    session_wiring.py        SessionGate / SpeechOriginGate / BotSpeechGate + idle policy
    providers.py             flat dict-dispatch: provider name -> service constructor
    prompt.py                system prompt and the fixed greeting, from the profile
    tools_adapter.py         tool schemas + the Pipecat function-call bridge, incl. end_call
    latency_observer.py      MetricsFrame -> per-stage percentiles -> CALL_LATENCY_SUMMARY
    warm_start.py            one throwaway 1-token request at connect
  conversation/
    state.py                 SessionState: lock, fingerprints, idempotency, execution slots
    confirmation.py          the approval verdict, computed in code
    readback.py              spoken forms of values; did the played words carry the details?
    tools.py                 the six tool handlers
    tool_specs.py            argument models and tool definitions
    handoff.py               the bounded human-readable summary
  reservations/
    client.py                httpx client for the mock API; retry and reconciliation policy
    schemas.py               request/response models and the typed error taxonomy
  restaurant/
    profile.py               RestaurantProfile + profile-parameterized pure helpers
    luma_bistro.py           Luma's facts, as data. Add a second restaurant here
  static/client.html         the one-page browser demo

tests/                       18 test modules + conftest.py, 568 tests
scripts/                     run_agent.ps1, run_mock_api.ps1, run_scenarios.py
postman/                     collection + local environment
docs/                        see the table at the top of this file
```

**Adding a second restaurant** is one profile module and one dict entry — plus prompt tuning.
Nothing else. `RestaurantProfile` is a frozen dataclass and every helper that uses it takes it as a
parameter, so no restaurant fact is hardcoded in the pipeline, the tools or the prompt.

---

## AI assistance disclosure

This project was built with AI assistance, disclosed in full — which models did what, what was
human-reviewed, and which reviewer failures were hit — in **[`AI_USAGE.md`](AI_USAGE.md)**.
