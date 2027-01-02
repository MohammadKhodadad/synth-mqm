# Offline seven-source token Base

`synth_mqm.pairwise_token_base` builds from the **original pinned raw inputs**, not old Base rows or
manifests. Training sources are MultiEURLEX TRAIN, UN-PC, Par3, SciELO, OPUS-100 TRAIN, DocHPLT,
and Wikimedia CX. Global Voices, the [Wikimedia candidate diagnostic](pairwise-wikimedia-token-candidates.md)
and output from the [strict revision importer](pairwise-wikimedia-cx-importer.md) are not build inputs.

## Supply pinned inputs

- For GLASS v2 start from `configs/pairwise/pairwise-token-base-v2.json`; use
  `configs/pairwise/pairwise-token-base-v1.json` for the original profile. Paths are relative to the invocation
  directory or absolute. The config pins the original object inventory `inventories/pairwise-v1.json`.
  Provision every listed object beneath `<raw.root>/raw/<repo>/<revision>/<path>`, including the
  pinned WMT24++ and OPUS-100 test objects. The command checks every file's publisher digest and
  length, and records the full local SHA-256. Keep inputs immutable during build and verification.
- Reuse the pinned Wikimedia `20261225` capture, its saved official `index.html`, and all 42
  selected text-JSON dump shards. The config pins the staged `capture-checksums.json` verbatim.
  That receipt has `release`, `index_sha256`, and a `dumps` object mapping each filename to its
  full compressed SHA-256. The pinned index supplies exact filenames and file sizes. Do not use
  prefix digests, substitute pilot output, or add fabricated evidence. No publication/revision
  receipt or per-section human-edit proof is required. Zero retained Wikimedia rows fails the
  seven-source build.
- Reuse the receipt-checked, SHA-256-pinned `holdout-inclusive.jsonl` for `multi_eurlex_dev_test`,
  `opus100_test` and `wmt24pp_all`. Entries have `scope` and at least one of `work_keys` (exact
  alias SHA-256s) or `sides` (two language/text objects). The builder checks the exact digest and
  requires all three scopes. It also derives identities from the original pinned holdout objects
  without admitting them to training. Pin mismatch, missing input, or missing scope fails closed.
- Provision the regular offline XLM-R `tokenizer.json` and `tokenizers==0.22.2` as documented
  [here](pairwise-wikimedia-token-candidates.md#local-inputs), and a compatible local `pyarrow` wheel
  for Parquet. The build reads no weights and records the exact tokenizer and PyArrow versions.
  Create or verify the configured output parent with `pairwise_wikimedia.private_workspace(path,
  create=True)`. It must be Git-excluded and private (owner-only on POSIX; owner/SYSTEM on Windows).
  `out` must be new for `build` unless explicitly resuming a checkpoint. The server run uses
  SQLite scratch under the private output parent. Allow ample free disk for staging, graph,
  ranking and replay; put SQLite temporary files under the same private parent.

On Hetzner, run from the repository root. Adjust paths in a local config copy if the staged
paths differ, keeping the SHA-256 pins intact. Use the same config bytes for verification.

```sh
PY=/root/seven-source-token-base-v1-run/venv/bin/python
CONFIG=configs/pairwise/pairwise-token-base-v2.json
"$PY" -c 'from pathlib import Path; from synth_mqm.pairwise_wikimedia import private_workspace; private_workspace(Path("data/token-base-private"), create=True)'
export SQLITE_TMPDIR="$PWD/data/token-base-private"
"$PY" -m synth_mqm.pairwise_token_base build --config "$CONFIG"
VERIFY_RECEIPT="$SQLITE_TMPDIR/verify-receipt.json"
"$PY" -m synth_mqm.pairwise_token_base verify --config "$CONFIG" --manifest-sha256 REVIEWED_MANIFEST_SHA256 > "$VERIFY_RECEIPT.partial" &&
  mv "$VERIFY_RECEIPT.partial" "$VERIFY_RECEIPT"
```

```powershell
uv run --offline --locked --no-sync python -m synth_mqm.pairwise_token_base build `
  --config configs\pairwise\pairwise-token-base-v2.json
uv run --offline --locked --no-sync python -m synth_mqm.pairwise_token_base verify `
  --config configs\pairwise\pairwise-token-base-v2.json --manifest-sha256 REVIEWED_MANIFEST_SHA256
```

## Recovery and selection policy

The shipped `selection.packing_targets` enables v2 processing while keeping the v1 row contract.
Progress goes to stderr. After interruption, append `--resume` to the same build or verify
command with unchanged code, inputs, runtime and config. Never run concurrent writers. Private
SQLite checkpoints cover holdouts, every 250,000 CX observations, completed CX, each original
file and the indexed graph. Partial CX recovery restages dumps and skips ingested observations.
Before the first checkpoint, start a fresh build in a new private directory instead.

Optional: `verify --keep-index` retains the private, potentially large `selection.sqlite`
and its SHA-256 sidecar after successful replay. For changed selection quotas only, use a
new output directory and `build --reuse-index PATH_TO_SELECTION_SQLITE`. Keep the index
and sidecar together. The runner checks the digest, input pins, scan policy, code and runtime.
Never share an index between simultaneous writers. Verify the new build from raw inputs;
verification does not use the cached index.

V2 preserves available paragraph breaks, rotates language directions within a source and tier,
and prioritizes longer fitting rows. Packing prefers one work before mixing works, aiming for
768/1,536 medium and 2,560/3,584/5,120/7,168 long tokens. These are goals, not further cutoffs.
Source receipts report native and bundled counts in 512-token bins and single-work bundle counts.

## Selection and verification

The longer of the independently encoded sides (including specials) selects short **1–512**,
medium **513–2,048** or long **2,049–8,192**. No truncation. Counts apply before retention to all
sources, including token-aware selection of a released Par3 alternative and aligned legal/web
joins. Oversized aligned runs split only at eligible aligned boundaries. Released roles and
direction are preserved; unknown original direction is not inferred. The configured training
parser limits (40,000 rows and 128 sampled row groups per pinned raw object for GLASS v2,
20,000 and 64 for v1) and the per-source
surplus pool bound make this a sampled, deterministic rebuild, not exhaustive corpus search.
Wikimedia and holdout scans are not subject to those training caps. MultiEURLEX dev/test
lines use a separate 64 MiB limit because a single act includes all translations.
Invalid or oversized holdout records stop the build rather than being skipped.

Wikimedia keeps the actual released section pairs and their source-to-target direction, including
non-English pairs. Records are grouped by translation ID for duplicate and direction checks and
translation-level holdout linkage. Missing, malformed, copied or known raw-MT-identical sections
are excluded. A distinct MT blob (or a `null` MT field) does not establish human editing: the
target role is `cx_user_target`, editing origin `unknown`. The release, dump URL, digest, record
location, translation and section IDs, and observed MT status identify the source. These text
dumps do not establish article title/revision or row-level license evidence; this private build
does not invent them or clear the material for publication. Dump location and opaque section IDs
are not page order, so the build does not concatenate them as supposedly contiguous excerpts.

Per source, GLASS v2 has base targets of 2,000 short, 6,000 medium and 6,000 long with an 80,000-short
surplus pool; the original profile targets half those amounts. Selection retains
genuine long and medium before packing surplus short rows. `selection.max_bundles_per_source`
sets independent `medium` and `long` caps (4,000 each in GLASS v2, 2,000 in v1); an unused budget in one tier
does not carry into the other. Long bundles are packed first from the same bounded surplus pool
used for medium bundles, so unused medium capacity does not guarantee enough leftover passages
to meet its target. The optional `selection.min_long_bundles_per_source` (1,000 in the
shipped v2 profile) raises the long bundle budget when the ordinary budget is smaller.
Additional long bundles use only passages left after ordinary packing in both tiers.
For example, 5,900 native long records allow up to 1,000 bundles, for up to 6,900 long
records. The floor does not reduce native quotas, cap larger ordinary yields, or guarantee
eligible bundles. The default output path for this profile is separate from the frozen
snapshot; use the original config and code revision to replay that snapshot.
Reserved shorts are not reused in bundles. Bundles use disjoint short leaves
with the same source, ordered language/role layout and split. V2 uses blank lines instead of
legacy markers and recounts both joined sides; character spans identify each leaf. For Wikimedia, longer fitting
shorts are considered first so the bounded pool is not dominated by very short headings. Exact
section records and duplicate directed text cannot be reused. The final closure checks bundle text with *and without* markers
and all member/work aliases. Newly discovered overlap is quarantined without backfill. A negative
match only establishes non-overlap under the recorded exact identity policy; it is not semantic
deduplication, publication or quality certification.

The replay-derived `ordered_pair_yields` reports each source, ordered language pair, and tier,
including zero yields in configured training lanes. For undirected material, the order is the
training orientation, not a claim about translation direction. `eligible_genuine` counts distinct
fitting observations passing quality checks before holdout filtering; `available_genuine` excludes
observations reached by the pre-bundle holdout graph. These counts precede selection and can include
duplicate content or overlapping excerpts. `eligible_bundled` counts actual bundles proposed by
the bounded packer before the final holdout check, not all theoretical combinations.
`retained_genuine` and `retained_bundled` count final rows. `available_genuine_not_retained` and
`eligible_bundled_not_retained` show yield not retained in that lane (including genuine passages
used inside bundles, selection constraints, or final holdout quarantine as applicable). They
are not deficits against lane quotas. `source_eligibility.shortage_<tier>` measures the
unfilled base target, and `shortage_long_bundle_floor` measures the unfilled bundle
floor after final checks. Neither is allocated across lanes.

`token-base-rows.jsonl` and `token-base-manifest.json` are a new contract, not an old approval
artifact. Keep the printed manifest SHA-256 out-of-band. `verify` pins the manifest first,
checks every final row including exact token lengths, directions and bundle lineage, and
independently replays them from the pinned raw, holdout, and CX dump inputs. It
matches the replay's canonical manifest bytes, including JSON value types, and row digest to the written artifacts. Verification
does not confer independent approval; the manifest remains `built_not_independently_approved`.
