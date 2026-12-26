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
- Full offline `uv run pytest -q --tb=short -o faulthandler_timeout=90`:
  275 passed. Server `uv run --offline pytest -q tests/test_llm.py`:
  29 passed against `20f4dde`.
- Migrated five checkpoints covering 80,000 rows with verified SHA-256
  payload equality; originals preserved. Same run restarted at 19:03 UTC.
  Verified active service, base-corpus reuse, deterministic pool preparation,
  and unchanged $2.43188193 spend under the $8 cap. The live LLM stage has
  not yet been reached again; no completed dataset or export to validate.
- Deployed to Hetzner, not pushed to GitHub.
