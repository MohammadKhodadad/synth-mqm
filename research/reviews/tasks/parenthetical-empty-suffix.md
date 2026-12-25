# Task parenthetical-empty-suffix - Restore pilot run

- Created (UTC): 2026-12-25 14:38
- Owner: supervisor
- Goal: fix the deterministic `parenthetical_delete` crash at end of text,
  preserve the punctuation guard, and resume the existing server run.
- Scope: targeted fix and regression test; preserve data, config and run ID.

## Plan
- Reproduce, patch and test the empty suffix case.
- Independently review before server deployment; verify startup and progress.

## Implementation (developer)
- Added a nonempty suffix guard and public-operation regressions for
  end-of-text and tab-only suffixes. Both raised `IndexError` before the fix.
- `uv run --offline pytest -q tests/test_deterministic_text_policy.py`:
  11 passed. Ruff and `git diff --check` passed.

## Independent review (quality-controller)
- QC VERDICT: APPROVED. Independently reproduced both failures, verified
  punctuation behavior and reran focused pytest and Ruff successfully.

## Final verification
- Pending.
