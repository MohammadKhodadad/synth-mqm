# Task cx-only-training-input - Require parallel training anchors

- Owner: supervisor
- Created (UTC): 2026-12-26 20:08
- Goal: feed the training runner only Wikimedia Content Translation post-edits
  with a verifiable shared ordered English source; reject incomplete anchors.
- Scope: fail closed on linked article inputs; retain old artifacts as
  auxiliary data. No new paid run or production publication.

## Plan
- Stop the linked-article service without deleting data.
- Reuse original CX section evidence, integrate a strict base gate, and
  check local availability before proposing another production run.
- Run tests and independent review, including refusal of old artifacts.

## Implementation (developer)
- Operations: Hetzner service stopped and disabled at 20:08 UTC. Verified
  base manifest, progress log, budget ledger and 11 checkpoint JSON files.
- The master runner accepts only locally prepared published Wikimedia CX
  records. Requires the same English revision and exact normalized ordered
  source sections across all configured targets; no langlinks or MT fallback.
  Logs, outputs and export paths cannot overwrite or alias native inputs.
- Local availability audit: 23,851 processed records checked against cached
  Wikimedia section dumps and publication metadata. No exact shared
  two-target anchor met the audit's eight-section, 2,000-characters-per-side
  benchmark. German is the only requested pilot target in those local files.
  This is a local availability result, not a finding about all Wikimedia CX.

## Independent review (quality-controller)
- Round 1: QC VERDICT: CHANGES_REQUESTED. Legacy Python builder, validator
  schema/provenance checks, provenance in checkpoint keys, and output
  collisions corrected.
- Round 2: QC VERDICT: CHANGES_REQUESTED. Directory-valued export targets
  and hard-linked log sinks corrected.
- Round 3: QC VERDICT: APPROVED on final working tree. Targeted offline
  tests: 85 passed. Full offline suite: 302 passed. Ruff passed on changed
  Python files.

## Final verification
- Developer and QC verified the final offline pytest suite (302 passed);
  `git diff --check` passed. A real offline English-German smoke build
  before the final path-only fixes produced one anchor and one triplet
  (9,992/11,576 characters). Both validators and ZIP round-trip passed.
  Manifest SHA-256 `cfc6953c619932436e31c80543d6def45bd79c680e9982983b63d691e9fed9bc`;
  ZIP SHA-256 `1c646a5aa8133da05fd32258099e8748e13ca80f43ca233399bce480e959553e`.
- No production build or new server deployment. Structural CX evidence
  does not establish semantic accuracy or guarantee human editing.
