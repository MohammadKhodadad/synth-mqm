# Task pipeline-package-refactor - Package the dataset runners

- Created (UTC): 2026-12-24 18:23
- Owner: supervisor
- Goal: preserve full and base CLI behavior and dataset outputs; add `main.py base`
  and restore both historical script paths as wrappers, per user selection.
- Scope: launchers, package boundaries, tests and docs. Preserve the existing
  staged rename/deletion in the index, other worktree edits and all data.

## Plan
- Package the CLI and remove the orchestrator's dependency on scripts for validation.
- Compare offline fixture outputs to the pre-edit worktree, exercise all entry
  points, run pytest and Ruff, and obtain independent read-only review.

## Implementation (developer)
- Package CLI, pilot contract and validators; main and compatibility scripts;
  runner tests, README and orchestrator guide. No staging or commits.
- Developer: `uv run pytest -q` offline with `PYTEST_ADDOPTS="--basetemp=.pilot-suite-trace -o faulthandler_timeout=65"`:
  258 passed in 284.52s after stopping an initial stalled run. README Ruff
  command, isolated package validation and `git diff --check` passed.
- Both offline fixture exports verified; 9/16 files identical, 16/16 matched
  after normalizing timestamps, timings, rates and dependent hashes.
  Normalized SHA256: `1002f060921c5a30c62c4b79f5dd64ead7cc57d2a59e2933d8673e372a148e40`.
  No live calls or production artifacts changed.

## Independent review (quality-controller)
- Round 1: QC VERDICT: APPROVED. No P0/P1/P2 findings.
- Verified both launcher pairs from outside the repo, compatibility aliases,
  unchanged full CLI logic and AST equivalence of all 24 stock validator
  functions. Reviewed developer parity evidence without recomputing its hash.

## Final verification
- QC: `uv run pytest -q tests\test_pilot1000_runner.py tests\test_pilot_base.py`
  offline: 53 passed in 60.25s. Ruff and `git diff --check` passed.
- Pylance syntax checks passed on main, both runner scripts and package CLI.
- Final working tree including new untracked modules and wrappers:
  QC VERDICT: APPROVED. No production export; offline hash recorded above.
