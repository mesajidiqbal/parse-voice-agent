# AI assistance disclosure

AI coding tools were used throughout this assessment. Claude Code generated much of the initial
implementation, tests, and documentation from the seven checkpoint briefs in `docs/prompts/`.
Codex and Antigravity were used as independent, read-only reviewers for selected architecture,
safety, and reliability checks.

The repository owner directed the work and remains responsible for the submission. Human work
included defining scope, choosing the provider and framework trade-offs, running the application
and assessment scenarios, reproducing live-call failures, deciding which reviewer findings to
accept, validating the fixes, and preparing the final demo. Generated changes were not accepted
solely because a model proposed them: behaviour was checked through the hermetic test suite, the
starter API, scenario runs, and a browser voice call.

Important owner-directed decisions included:

- keeping the solution to one browser WebRTC transport and one mock reservation API;
- isolating a plain-Python safety core from Pipecat so mutation rules are directly testable;
- preventing the model from asserting confirmation through tool arguments;
- using code to evaluate approval and protect duplicate writes;
- evaluating Deepgram plus Gemini while labelling alternative providers as untested;
- reporting text-mode and live-voice measurements separately instead of manufacturing latency;
- documenting the remaining browser playout-acknowledgement and restart-persistence limitations.

AI review was useful but not treated as proof. The most important confirmation defects were found
through a real browser call and then protected with regression tests. The owner should be prepared
to explain and modify every submitted component during the technical walkthrough.

Tools used:

| Purpose | Tool |
|---|---|
| Primary implementation assistance | Claude Code |
| Independent code and safety review | Codex CLI |
| Independent review | Antigravity CLI |

No provider secrets, recordings, or real customer data are committed. The reservation names and
phone numbers in the evaluation evidence are fictional values supplied by the assessment package.
