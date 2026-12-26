# Task cx-2000-reset - Fresh single-config CX pipeline

- Owner: supervisor
- Goal: one active config, 2,000 anchors with at least one verified CX target
  each (up to 16,000 documents), fresh preparation and generation state.
- Scope: stop old jobs, remove obsolete generated artifacts and configs,
  preserve model caches and test fixtures, verify and publish code.

## Plan
- Consolidate the config and dependent entry points and docs.
- Inventory and remove only confirmed old pipeline data; verify no old job runs.
- Test and independently review before publishing.

## Implementation and independent review
- `configs/triplets-cx-2000.json` is the only active config. Retired
  configs used by tests remain only as fixtures. Fresh CX inputs and all
  run-specific caches use a new namespace. Existing $8 and 20-hour caps
  are unchanged.
- Developer: 317 offline tests passed before data cleanup. Scoped Ruff
  passed; repository-wide findings are pre-existing in untouched scripts.
- QC VERDICT: APPROVED for the working tree. 82 focused tests, scoped Ruff
  and diff check passed. Live source capacity has not been verified.

## Cleanup verification
- Hetzner pipeline, prep and preflight all verified stopped (MainPID=0);
  old persistent service disabled. No replacement run started.
- Removed prior generated datasets, source inputs and run caches on both
  machines. Model assets and local replay fixtures retained; no old
  data paths used by the new config.
- Post-cleanup `UV_OFFLINE=1 uv run pytest -q --tb=short -o faulthandler_timeout=90`:
  316 passed, 1 skipped (legacy local pilot artifacts absent).
