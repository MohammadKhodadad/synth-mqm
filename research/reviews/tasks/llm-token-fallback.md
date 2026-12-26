# Task llm-token-fallback - Fix OpenAI token parameter fallback

- Created (UTC): 2026-12-26 18:40
- Owner: supervisor
- Goal: avoid switching to the legacy token parameter on misleading HTTP 400s.
- Scope: token-limit fallback and regression tests; preserve the live run ID,
  model, configuration, response cache, checkpoints and recorded spending.

## Plan
- Reproduce with mocked errors; fix and independently review.
- Run offline regression suite, deploy, and verify the existing service resumes.

## Implementation (developer)
- Sync and Batch now switch token parameters only on explicit rejection of
  `max_completion_tokens`, using the parameter the failed request sent.
  Range/context errors surface without modifying the next request. Offline
  targeted tests: 42 passed; Ruff passed.

## Independent review (quality-controller)
- Initial review: QC VERDICT: CHANGES_REQUESTED (P1: checkpoint key changes).
  Fixed operationally by rekeying only the five deterministic checkpoints,
  verifying identical payloads and preserving the originals.
- Follow-up: QC VERDICT: APPROVED. Offline migration fixture verifies
  payload identity, metadata checks, and protection against overwriting.

## Final verification
- Pending.
