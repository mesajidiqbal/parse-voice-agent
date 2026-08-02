# Checkpoint 7 — submission packaging

Prepare the repository for an assessor who has not seen its development history.

Make the README the single entry point: architecture, prerequisites, keys, local and Docker setup,
browser instructions, workflows, confirmation and duplicate guarantees, failure handling, logging,
evaluation summary, limitations, security, scaling, repository map, and AI disclosure. Keep setup
commands reproducible from a clean clone beside the unmodified starter package.

Retain only assessor-facing documentation and the minimum masked evidence needed to substantiate
test-success and latency numbers. Provide exactly one demo script covering successful creation,
unavailable alternatives, interruption/correction, modification or cancellation, transient API
recovery, and handoff. Verify Docker only to the extent actually exercised and document the
same-host WebRTC limitation. Run secret and PII checks, Ruff lint and format checks, the full test
suite, link validation, and a final clean-tree review. Disclose AI assistance plainly and ensure the
owner can explain every design trade-off and safety invariant.
