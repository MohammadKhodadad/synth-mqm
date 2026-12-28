# Pairwise final v1 (private run)

Use the legacy fixture `tests/fixtures/legacy_configs/pairwise-final-v1.json` from offline source append through final validation and private Hugging Face staging. The config pins the immutable 11,250-row original Base as the **append input**, not the production candidate pool. The expanded Base is reviewed separately: its exact manifest hash authorizes its row-file SHA-256, byte size and row count, which subsequent stages reverify. Global Voices, Wikimedia and other Base sources appear in the private pool and per-source counts without being sent to the judge.

The complete Base streams from its pinned on-disk input. Reviewed Global Voices and Wikimedia CX follow verified original-publication-to-translation roles, including when English is the target. Par3 follows its released direction, from the non-English original to the human English alternative. Undirected rows use English first when present, otherwise language-code order. No ordering convention changes roles, text or provenance. Missing RTT support for a language is recorded as a slot outcome.

Only supervised MQM selects **100 short, 200 medium and 300 long** native MultiEURLEX training pairs total across EN–DE/ES/FR/PT. Short and medium may be official native single-article excerpts or complete acts; long requires a complete act. Protected non-TRAIN rows remain unchanged in the private Base; their overlapping TRAIN rows are quarantined before the pool is generated.

The selector verifies exact pair identity and legal provenance, measures both complete sides against a combined 120,000 UTF-8 byte limit, and checks for a priceable seeded baseline rule. A deterministic capped flow finds an exact cohort if available; the same act can supply at most six pairs across tiers. It tries medium/long act caps of 1/1, 1/2, then 2/2; the short cap never changes. It favors cheaper whole-document prompts while preferring lane and work diversity. The receipts report every selected pair ID, split, cap attempt, per-tier/lane pair and work counts, excluded options, and work reuse. A shortfall is not filled from another source, split, or tier.

## Offline: diagnose the original Base without source packs

```bash
umask 077
CONF=tests/fixtures/legacy_configs/pairwise-final-v1.json
uv run --locked --offline python -m synth_mqm.pairwise_final cleaning-plan \
  --config "$CONF" --out-dir data/pairwise-base-cleaning-diagnostic
```

Use a fresh, private diagnostic directory separate from the immutable Base and production workspaces. This reads the exact pinned original rows, not the Global Voices or Wikimedia packs. It writes `cleaning-plan.json` with counts by source, lane and tier and a digest-addressed private reasons JSONL with pair IDs, reason/flag codes, duplicate winner IDs and reached holdout aliases. It writes no cleaned Base, bundles or negatives; stdout contains only summary counts, external verification status and the report SHA-256. With a null external inventory pin the report checks only original protected rows and explicitly records that external coverage was not verified. With a configured pin, missing, changed or incomplete inventory fails closed. Neither diagnostic is promotable; run `append` separately.

## Offline: clean and append reviewed sources, then verify the expanded Base

Provision the original Base, the [Global Voices local cache](global-voices-xml-pilot-usage.md) and review evidence, and the [Wikimedia CX dump and rights evidence](pairwise-wikimedia-cx-importer.md) before running. `append` never fetches anything. Paths are relative to the invocation directory unless absolute. Set the two source review SHA-256 values in the config once verified; null defaults fail closed rather than producing an old-Base run.

The pinned [Global Voices review file](pairwise-global-voices-importer.md) is JSON with `inputs` (cache-relative object name to SHA-256) and `reviews` (review key to `ExcerptReview` including `source` and `target` publications). A capped discovery receipt cannot promote. The pinned Wikimedia file is JSON with `release`, `index_sha256`, `dumps` (all inventoried dump filenames to SHA-256), and `evidence_sha256` for the independently corroborated section evidence. Keep the expanded Base directory outside Git or in a Git-ignored, untracked directory such as the configured `data/` path. The Wikimedia importer creates and removes a private scratch directory there. The original Base remains unmodified; both append streams must scan their configured inventory and emit eligible, non-held-out rows or no expanded manifest is published.

Provision a separately reviewed, SHA-256-pinned external holdout JSONL inventory for `multi_eurlex_dev_test`, `opus100_test`, and `wmt24pp_all`. Each entry carries its `scope` and at least one of `work_keys` (exact alias digests) or `sides` (two `language`/`text` identities). The original published Base was all TRAIN; it cannot supply this inventory. Before quality filtering, promotion checks normalized undirected exact content and transitive work aliases across the original Base, both fully verified append inputs, and the external inventory. It follows nested bundle member IDs, work aliases and exact bilingual identities recovered from their character spans. Reached original TRAIN rows are quarantined. An overlap involving either reviewed import still blocks append with a private digest-only receipt, even if quality filtering would remove that row. Protected rows and the inventory are not edited. The final graph is rebuilt over retained rows and new bundles, seeded with all reached aliases from the first graph so that removing a bridge cannot erase a known holdout identity. Any remaining overlap, including an exact match exposed only by a new joined bundle, blocks promotion. Exact identity does not guarantee semantic disjointness or inventory completeness.

The required `pipeline.base_cleaning` config selects `pairwise-base-cleaning-v1`. It drops TRAIN pairs with blank/control-only sides, sides made entirely of standalone URL/DOI/ISBN reference lines, or high-confidence copied cross-language prose (exact after NFC, whitespace and case normalization, at least 24 words, 12 distinct words, at least two sentence endings and four lowercase grammar markers from one of the supported English, German, Spanish, French or Portuguese sides). It applies these checks to existing bundle spans as well. Short identical names and shared scripts are not reject signals. Exact duplicates compare case-sensitive normalized text in verified source-to-target order within the same split, regardless of how the importer spells the lane label; a genuinely reversed translation remains separate. Precedence is original before imported, then native before merged before bundle, then lowest pair ID. Extreme length imbalance is only flagged when both sides use the same supported measurement family (word tokens or CJK units), with a longer side of at least 100 units and at least an 8:1 ratio. Different single distinct years (both sides, 1800–2099) are flags only. Neither flag establishes translation quality. No text, role, provenance or license is rewritten. The manifest records import emitted versus retained counts, private reasons and aggregates, and the holdout receipts. Allow space for private on-disk candidate and graph working files during append.

`append` adds independent long bundles only after source-evidence verification, quarantine and quality screening, without replacing eligible native long pairs. It groups eligible TRAIN shorts by source, directed language lane and roles, and split. Within each group, ascending pair IDs determine membership; it emits each group of consecutive unused members as soon as their measured length reaches 1,000 units, discards an undersized tail, and stops at `pipeline.long_bundle_policy.max_per_source` new bundles per source across all lanes. This required config value is an integer from `0` to `2000`, set to `2000` in the final config; `0` disables new bundles without skipping source, quality or holdout checks. No topical model or similarity is used. Length is measured with the members' existing language-specific policy (including CJK units when applicable) and excludes the matched `[PAIRWISE_LONG_BUNDLE_BOUNDARY]` markers. Each bundle keeps ordered member IDs, original side order, provenance and exact bilingual character spans. The append receipt lists the separately added counts and their policy. Changing the cap changes the append identity and requires a new expanded Base and independent approval.

```bash
umask 077
CONF=tests/fixtures/legacy_configs/pairwise-final-v1.json
uv run --locked --offline python -m synth_mqm.pairwise_final append --config "$CONF"
uv run --locked --offline python -m synth_mqm.pairwise_final verify-base \
  --config "$CONF" --confirm-base-sha256 "$REVIEWED_EXPANDED_BASE_SHA256"
```

Run `verify-base` only after independent approval of the exact cleaned expanded manifest. It verifies the row file and private reasons artifact and binds the manifest, full configuration, source-import receipts, cleaning receipt and holdout receipt in `base-approval.json`. Initial approval reads the pinned original Base to distinguish originals by pair ID, excludes rows bearing the reserved generated-bundle origin, and reconciles each retained import count and digest against the verified output. Approval and downstream modes also recheck the source receipts against the non-null review pins, reviewed object and lane inventories, full-scan evidence and emitted row counts/digests. Keep the two pinned source review JSON files and the pinned Wikimedia index available; these checks do not reopen the source cache or dumps. Every downstream mode requires the approval for the configured expanded Base; inline Base pins, diagnostics and the original unexpanded Base are not accepted.

The append manifest and approval receipt must both name the current leakage policy, `exact-content-work-alias-bundle-spans-v4`. Earlier manifests and approvals are rejected even if they report zero suspects. Preserve them unchanged, use fresh private directories for `expanded_base_dir` and `out_dir`, re-run `append`, and obtain independent approval of the new manifest SHA-256 before `verify-base`. Do not copy old approvals or checkpoints to the new run directories.

## Offline: select and check the minimum before running RTT

Selection and planning use the expanded Base and private output paths from the same config. Neither uses API credentials.

```bash
uv run --locked --offline python -m synth_mqm.pairwise_final select --config "$CONF"
uv run --locked --offline python -m synth_mqm.pairwise_final plan --config "$CONF"
```

The first command writes `selection.json`. The second generates and checkpoints the complete rule pool over the entire Base, then writes `preview.json` and prints its exact file SHA-256. Allow substantial private disk space for checkpoints and both pool snapshots. Inspect this receipt before approving RTT: it quotes unchanged targets and priceable negatives and reports any shortfall against all 600 groups. Missing coverage or a minimum above $5 blocks sealing and paid submission, not local generation. Do not reduce quotas, shorten documents, or change approved rates to bypass the check.

## Offline: expand with approved local Argos, then seal the plan

After reviewing the rules-only preview, provision the local Argos and MiniSBD assets on Linux as described in the [private negatives guide](pairwise-negatives-v1-usage.md). Use the same output directory and approved preview SHA-256:

```bash
uv run --locked --offline python -m synth_mqm.pairwise_final plan \
  --config "$CONF" --confirm-preview-sha256 "$PREVIEW_SHA256"
```

The exact confirmation hash must refer to a completed, verified rules-only preview. The private rule and RTT pool is separate from the reserved supervised subset. Local RTT is checkpointed per candidate under a 20-hour cumulative budget, including time conservatively retained for abandoned leases. Interrupt with `SIGINT`/`SIGTERM` and rerun the same command, preserving `pool/checkpoint.sqlite`, to resume pending work. Budget exhaustion and candidate shortfalls remain in the pool receipts; no paid model generates candidates. After local completion the command succeeds, writes a nonpayable `offline-plan.json` and prints its exact file SHA-256. Inspect `live_blockers` in the summary to determine paid eligibility independently. If affordable, the plan assigns one unchanged target and one negative to each group before using remaining budget for diverse rule families, tiers, lanes and viable RTT. The existing judge pricing reserves for the full serialized prompt in UTF-8 bytes plus framing, and the entire 4,096 output-token ceiling. Oversize optional candidates stay unscored. No source or target is truncated.

RTT uses a repeatable disk-backed schedule interleaving sources and their language lanes; the checked private grouped artifact retains its canonical ordering. The schedule hash and shortfalls are recorded. Disk space must also accommodate the transient RTT schedule.

## Offline: build and verify private synthetic triplets

```bash
uv run --locked --offline python -m synth_mqm.pairwise_final build --config "$CONF"
uv run --locked --offline python -m synth_mqm.pairwise_final verify-synthetic --config "$CONF"
```

The private synthetic artifact projects every replayable rule candidate into an exact source/unchanged-positive/one-negative triplet, even when source release rights are unresolved. It never includes RTT variants or claims MQM scores or preferences. It can be built from a complete rules preview even if the MQM budget blocks paid work.

For an independent long bundle, each rule or local RTT candidate edits only one deterministically chosen target passage. The selected member ID and bundle-relative offsets make the edits replayable; the unchanged source, untouched passages, and boundary markers are preserved. Rule evidence points to the exact span in the resulting negative. These bundles are not native legal documents, never enter the MQM cohort, and remain private without bundle-level rights clearance.

## Paid submission requires approval of the sealed plan

Provision an explicitly private, durable reservation state directory on storage outside the output and its backup/restore domain. Do not restore it from any artifact backup. It holds paid attempt digests, not texts. After independent review of the offline plan, bind it to the reservation authority with this still-offline command:

```bash
uv run --locked --offline python -m synth_mqm.pairwise_final seal \
  --config "$CONF" --confirm-offline-plan-sha256 "$OFFLINE_PLAN_SHA256"
```

The command writes and prints the SHA-256 of a new `plan.json`. After separate approval of that exact sealed hash, use the approved process environment to supply `OPENAI_API_KEY`. Do not log or put it in any artifact. The sealed plan, original local ledger and independent reservation authority are required; do not create a new directory to work around a previously reserved request.

```bash
uv run --locked --offline python -m synth_mqm.pairwise_final submit \
  --config "$CONF" --confirm-plan-sha256 "$PLAN_SHA256"
uv run --locked --offline python -m synth_mqm.pairwise_final verify --config "$CONF"
```

`--offline` applies to `uv`, not the explicitly authorized judge transport. `submit` reconstructs the exact plan against the same Base, source code and frozen pool before opening the judge transport. It uses the [pilot's blinded prompt, score schema and durable reservation ledger](pairwise-mqm-v1-usage.md), not its $2 pilot cap. The $5 budget is for the full run, not each resume. An unresolved, ambiguous or policy-violating paid outcome halts new submissions; do not restore or replace either ledger to continue. Usage estimates are not invoices.

The manifest identifies the complete private candidate pool under `pool/`, a candidate-level outcomes file including unscored/failed results, grouped scored storage, and flat scored triplets. Each scored triplet has a valid unchanged-target score and one valid negative score. Ties and reversals stay in the dataset without preference labels. No invalid or missing score is replaced by zero. All scores are machine judgments, not human gold. The offline verifier reconstructs planned assignments and projections, checks hashes/rows/bytes, and reconciles artifacts with the original paid checkpoint. Exit `2` indicates a blocked plan or incomplete scoring, even if some training groups are valid. Keep these artifacts private.

## Offline: stage verified training for Hugging Face

```bash
uv run --locked --offline python -m synth_mqm.pairwise_final export --config "$CONF" \
  --confirm-mqm-rights-sha256 "$REVIEWED_MQM_RIGHTS_RECEIPT_SHA256"
uv run --locked --offline python -m synth_mqm.pairwise_final export-synthetic \
  --config "$CONF" --confirm-synthetic-sha256 "$REVIEWED_SYNTHETIC_TRIPLET_SHA256"
```

The two datasets have distinct private directories and export settings. Scored export revalidates the completed MQM output and additionally requires an independently reviewed rights receipt at `pipeline.hf_export.mqm.rights_receipt_file`. Confirm its exact file digest at export. The JSON receipt must have `stage` equal to `pairwise-final-mqm-export-rights-v1`, the exact `plan_sha256` and `triplets_sha256`, and a `pairs` object covering exactly the exported pair IDs. Every value supplies the public `license`, `license_url`, `source_url`, and `attribution` confirmed for staging that pair and its derivative; both URLs must be HTTPS. Missing, mismatched or unverified rights block scored staging altogether. Synthetic export requires review of the exact private triplet hash and includes only rights-verified training rows from sources with verifiable attribution evidence; omissions are counted and an empty subset fails closed. Both project explicit public attribution and hash identifiers rather than copying raw review evidence or private provenance. Neither includes grouped storage, Base, pool, failed outcomes, credentials or ledgers. Each directory includes JSONL, a dataset card and integrity manifest. The repo IDs are bookkeeping only; no command contacts Hugging Face or publishes.
