# Task cx-variable-coverage - Build the 1,000-anchor parallel pilot

- Owner: supervisor
- Goal: at least one qualifying CX target per English anchor; prefer greater
  coverage across the seven requested targets. Aim for 1,000 distinct anchors.
- Scope: preserve strict CX provenance, downstream stages and old server data.
  No fallback; only start the full run after input checks, with the $8 cap.

## Plan
- Adapt selection, artifact validation and downstream consumers to sparse
  language coverage. Independently assess official source availability.
- Verify with offline fixtures and real CX; deploy only once gates pass.

## Implementation (developer)
- One sparse multilingual corpus, preferring greater verified coverage.
  Production config targets 1,000 anchors and retains the $8 cap.
- 306 offline tests passed in four shards; Ruff and diff checks passed.
  Local German-only diagnostic: 1,000 anchors and 2,000 documents;
  base validator 56/56 checks and verified reuse.
- Final delta: the master config pins snapshot `20261225`. Both main and
  base commands can stream and atomically stage missing CX inputs before
  selection; offline misses fail closed. 315 offline tests passed.

## Independent review (quality-controller)
- QC VERDICT: CHANGES_REQUESTED for production rollout: all requested
  native CX inputs must be staged and the joint counts verified first.
  89 focused tests and Ruff passed; joint fixture verified 2 anchors,
  5 documents, and 6 present-only ordered pairs.
- Auto-fetch review: 315 tests, Ruff, and diff checks passed; one official
  German sample joined successfully. Production-only P1 still open: the
  seven real inputs and a qualifying joint base must be checked before spend.

## Final verification
- Official snapshot `20261225` lists all seven pair dumps (~1.60 GB
  compressed). Hetzner responded HTTP 200 to metadata and dump probes.
  Legacy no-spend preparation completed German (12,778 candidate records)
  but hit the 12 GiB memory limit while parsing French. Use the new
  streaming preparation path for the server preflight instead.
- Full build not started; awaiting the joint preflight and quality review.
