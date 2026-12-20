# 17 — Flexible perturbation strength tiers (`multi_perturbation.strength_tiers` + `llm_perturbation.strength_tiers`)

Status: implementation + offline tests only (2026-12-19). **No full v3 40-doc build, live LLM
calls, evaluation run, export/staging, or HF upload was performed.** Existing v1/v2 datasets,
exports/staging, evaluations and configs are untouched and still validate.

## 1. Why strength tiers

The historical `counts` maps (`multi_perturbation.counts`, `llm_perturbation.counts`) pin a
dataset-wide row target to one exact injected-error/edit count `n`. Strength tiers instead map
an arbitrary tier name to an **inclusive range** of `n` and a dataset-wide row target, so a build
can request e.g. `sparse` (1–2 errors), `medium` (3–5), `heavy` (6–8) without hand-splitting
counts over each `n`. Strength tiers are optional and backward compatible: configs/datasets using
`counts` or legacy `count/min_errors/max_errors` behave exactly as before.

## 2. Config schema

### 2.1 Deterministic (`multi_perturbation.strength_tiers`)

Modes are mutually exclusive: `strength_tiers` cannot be combined with `counts` or legacy
`count` / `min_errors` / `max_errors` (clear validation error). Possible shapes:

- legacy: `{enabled, count, min_errors, max_errors, ops, seed}`
- counts: `{enabled, counts: {"1": "all"|int, ...}, ops, seed}`
- **strength_tiers**: `{enabled, strength_tiers, ops, seed}`

Each tier entry must have exactly:

- `errors`: `[lo, hi]`, two ints with `1 <= lo <= hi <= len(multi_perturbation.ops)`;
- `count`: int >= 0 — **dataset-wide target rows for that tier** (explicit int only, no `"all"`);
- `distinct_sentences`: optional bool, default `false`; when true every injected error span must
  map to a different prose sentence in the final candidate text.

Tier names are arbitrary non-empty strings without whitespace (trimmed/blank/internal whitespace
rejected); duplicate tier names are rejected as duplicate JSON keys. Tier ranges must be
**pairwise disjoint inclusive intervals** (e.g. `[1,2]` and `[3,5]` are disjoint; `[1,2]` and
`[2,3]` overlap and are rejected). The tiers object must be non-empty; all-zero counts are valid
and produce valid empty info/manifest stats. In strength-tier mode `triplets.negative_ops` must
equal `multi_perturbation.ops` (omitted => derived from ops; mismatch rejected), matching the
counts-mode unified-ops rule.

### 2.2 LLM (`llm_perturbation.strength_tiers`)

`enabled=true` requires either a non-empty `counts` object or a non-empty `strength_tiers`
object, mutually exclusive (mixing rejected); `enabled=false` may omit both. Each tier entry must
have exactly:

- `edits`: `[lo, hi]`, two ints with `1 <= lo <= hi <= len(llm_perturbation.ops)`; each edit is
  one requested LLM op/error and is already placed in a distinct sentence by the existing
  excluded-edited-region generator logic;
- `count`: int >= 0 — dataset-wide target rows.

Names/ranges/disjointness/type validation are identical to deterministic tiers.
`base_tier`, `verify`, `ops`, `seed` are unchanged.

Defaults are normalized explicitly on load (`distinct_sentences: false` appears in normalized
tiers); validator rejects non-canonical strength configs.

### 2.3 v3 config (`configs/triplets-8lang-5docs-v3.json`)

Only the not-yet-built v3 config was updated; `configs/triplets-8lang.json` (v2) and
`configs/triplets-8lang-5docs-v1.json` are unchanged. RTT v3 selection/density settings are
unchanged.

```json
"multi_perturbation": {
  "enabled": true,
  "strength_tiers": {
    "sparse": {"errors": [1, 2], "count": 1000},
    "medium": {"errors": [3, 5], "count": 600, "distinct_sentences": true},
    "heavy":  {"errors": [6, 8], "count": 300, "distinct_sentences": true}
  },
  "ops": ["char_typo", "word_drop", "word_swap", "punct_delete", "punct_add",
          "sentence_delete", "sentence_duplicate", "sentence_truncate", "span_repeat",
          "num_swap", "case_error", "ne_swap", "parenthetical_delete", "unrelated_insert"],
  "seed": 13
},
"llm_perturbation": {
  "enabled": true,
  "strength_tiers": {
    "sparse": {"edits": [1, 2], "count": 80},
    "medium": {"edits": [3, 5], "count": 40},
    "heavy":  {"edits": [6, 8], "count": 20}
  },
  "ops": ["negation", "antonym", "hypernym", "gender_pronoun", "tense", "aspect", "case",
          "preposition_article", "pos_shift", "interrogative", "omit_conjunction",
          "omit_subject", "omit_ne", "plausible_insert", "mask_infill", "unit_substitution",
          "terminology_substitution", "modality_change", "lexical_consistency",
          "tense_consistency", "conjunction_substitution"],
  "seed": 13, "verify": true, "base_tier": "better"
}
```

Resulting deterministic allocation (`k = hi-lo+1`, base/rem):
`sparse` 1000 over 1–2 => `{1: 500, 2: 500}`; `medium` 600 over 3–5 => `{3: 200, 4: 200, 5: 200}`;
`heavy` 300 over 6–8 => `{6: 100, 7: 100, 8: 100}`. LLM: `sparse` 80 => `{1: 40, 2: 40}`;
`medium` 40 over 3–5 => `{3: 14, 4: 13, 5: 13}`; `heavy` 20 over 6–8 => `{6: 7, 7: 7, 8: 6}`.

## 3. Target allocation and deterministic generation

**Even per-n allocation:** for a tier with `count = N` over `[lo, hi]` (`k = hi-lo+1`),
`base = N // k`, `rem = N % k`; ascending `n` values get `base + 1` for the first `rem` values
and `base` otherwise (sum = N). Example: one row across `[1, 2]` => `{1: 1, 2: 0}`. Documented
and implemented by `triplets.allocate_tier_count` / `strength_tier_targets`.

**Deterministic mode (`build_strength_tier_negative_rows`):** each tier allocates its count
across its `n` values, then for each `n` generates its target rows with the same deterministic
machinery as counts mode:

- `n=1`: single-error schema (`complexity="single"`, `record_id=<anchor>:<lang>:<tier>:neg_<op>`),
  op attempts per base, seeded round-robin sampling over shuffled bases and valid instances
  without replacement.
- `n>=2`: `_compose_multi_perturbation` sequential composition in canonical ops order (unordered
  op subsets, mapped non-overlapping gold spans), seeded round-robin over shuffled bases and
  op-subset queues, bounded deterministic retries (`COUNT_COMBO_ATTEMPTS=3` per combo).
- Global `seen_texts_by_base` and canonical `(base, op-subset)` queues ensure no duplicate
  `(base, op-subset)` and no duplicate per-base candidate text across all tiers/`n`. Honest
  shortfall/exhausted; `count=0` tiers generate no rows/attempts.
- **`distinct_sentences=true`:** after composition, each gold error span is mapped to a
  final-candidate sentence (`split_sentences` offsets; non-empty spans must overlap exactly one
  sentence; zero-length deletion points map inclusively to the containing sentence, robust for
  CJK/Latin punctuation). If any span is unmapped or two errors map to the same sentence, the
  candidate is rejected with skip reason `not_distinct_sentences` and bounded retries continue.
  Gold spans/scores remain unchanged for accepted rows.
- Rows keep `annotations.label_status="gold_by_construction"`, gold errors/scores/spans, and add
  top-level `perturbation_tier`, `provenance.selection="strength_tiers"`,
  `provenance.perturbation_tier`, `provenance.tier_errors_range`, and
  `provenance.distinct_sentences`.

**LLM mode (`build_llm_strength_tier_rows`, dispatched by `build_llm_perturb_rows`):** each tier
allocates `count` over its edit range and for each `n` schedules `(base, n-op-subset)` jobs through
the **unchanged** `_run_llm_perturb_job` generation/QC/verification/replay machinery (same request
ids, replay fixture compatibility, pending-audit labels `llm_generated_pending_audit`, replayable
`annotations.llm.edits`). Rows add top-level `perturbation_tier` and
`provenance.selection="strength_tiers"` / `provenance.perturbation_tier`; no duplicate
`(base, op-subset)`/candidate text per base across tiers; calls/failures/orphan accounting is
preserved per tier and per `n`.

## 4. Manifest, triplets, report/reader, evaluator

- `manifest.negatives.mode` / `multi_perturbation.mode` / `llm_perturbation.mode` =
  `"strength_tiers"` for strength configs.
- `negatives.strength_tiers_config`, `negatives.per_tier`, `negatives.per_n`,
  `negatives.multi_perturbation.{strength_tiers_config,strength_tiers,per_tier,per_n,total_requested,total_generated,total_generated_single,total_generated_multi,total_shortfall,attempts_total,skip_counts,base_rows_total}`.
  Each `per_tier` entry has `tier`, `errors_range`/`edits_range`, `count`, `distinct_sentences`
  (rule-based), `requested`, `generated`, `shortfall`, `exhausted`, `requested_by_n`,
  `generated_by_n`, `shortfall_by_n`, `attempts_total` (plus `verify_attempts_total`,
  `llm_calls`, `verify_calls`, orphaned counts, `call_summary` for LLM), `skip_counts`,
  `k_distribution`/`ops_distribution`/`ops_combo_counts`, `bases_covered`, `per_base_counts`,
  `per_base_attempts`, `pool_sizes`, `by_lang`, `by_n`. `per_n` is the flattened compatibility
  map `n -> stats` (each `by_n` entry carries `tier`, `n`, ranges, requested/generated/shortfall/
  attempts/skip/combos/per-base/pool stats; LLM adds calls/verify/orphans/sentence outcomes).
- Triplets referencing a negative row with `perturbation_tier` copy `perturbation_tier` to the
  triplet row and inside `llm_negative` / `gold_negative` conditionally; legacy rows/triplets
  without tier are unchanged (no tier key).
- `manifest.counts` adds `by_rule_strength_tier`, `by_llm_strength_tier`,
  `by_perturbation_tier` (when a strength config is active); `manifest.sampling.counts` adds
  `by_perturbation_tier`. REPORT.md and `reader.html` render deterministic/LLM strength-tier
  config/tables/schema.
- `evaluate_triplets.py`: carries `perturbation_tier` into trip result rows, adds
  `by_perturbation_tier` breakdown and markdown section, and allows `perturbation_tier` as a
  stratum key. Existing evaluation artifacts are untouched; `evaluate_rtt_types.py` is
  unaffected.

## 5. Validator

`scripts/validate_triplets.py` validates strict strength configs (keys, names, integer non-bool
ranges/bounds, disjointness, non-negative counts, mode mutual exclusion, `negative_ops` equality,
canonical normalized shape), row `perturbation_tier`/provenance selection/tier and `n` within the
tier range and nonzero allocation, recomputes deterministic `distinct_sentences` from final
spans/sentences, keeps full LLM pending-audit/edit replay/QC/verifier checks with tier metadata,
checks triplet row and `gold_negative`/`llm_negative` tier matches, and recomputes manifest
`per_tier`/`per_n`/totals/attempts/skips/distributions/calls/orphans/counts/sampling counts
against actual rows and usage calls. v1/v2 datasets (counts/legacy modes) validate unchanged.

**Empty/zero-target stats contract:** every per-n/per-tier stats object — including zero-allocation
`n`, enabled all-zero tiers, `enabled=false`, `--no-llm`, and no-eligible-base paths — emits
populated zero-count `pool_sizes` (all existing base language/tier pairs with `total: 0`) and
`by_lang` (all existing `(lang, base_tier)` pairs with 0) rather than `{}` whenever eligible base
rows exist. The validator enforces this exact shape (and rejects tampered non-zero/incorrect
values), along with exact `exhausted` (false for disabled/zero-target; deterministic `n=1`
exhaustion uses selected-vs-valid-pool, `n>=2` uses combinations attempted vs possible; LLM uses
shortfall/combinations attempted vs possible). It also recomputes LLM tier `call_summary`,
`orphaned_request_ids`/verify orphan IDs, `failure_records`, tier `sentence_attempt_outcomes`,
actual usage call counts and top-level strength `total_requested`/`total_shortfall`/
`attempts_total`/`verify_attempts_total`, plus deterministic nested/top `strength_tiers_config`
and `multi_pool_sizes`.

## 6. Tests + toy evidence

`tests/test_perturbation_strength_tiers.py` (11 tests) plus existing suite: **158 passed**
(`uv run pytest -q`). Covered: all config edge cases both modes (valid/invalid keys, bool/float/
negative/reversed/out-of-ops ranges, empty tiers, overlapping ranges, whitespace/duplicate tier
names, mutual exclusion, negative_ops equality, all-zero tiers, legacy/counts unchanged), v3
config + v1/v2 snapshots, distinct-sentence mapping (Latin/CJK/zero-length), deterministic
toy generation with two tiers (per-n allocation, metadata/provenance, `distinct_sentences=true`
rejection + acceptance, global uniqueness, shortfall/exhausted, per-tier/per-n stats),
LLM offline fake-backend strength generation (allocation, tier metadata, pending labels, per-tier
calls/verify/orphans, disabled/no-llm/all-zero/shortfall), triplet payload copy for gold+LLM
(conditional), e2e toy build with deterministic + LLM strength tiers, REPORT/reader tokens,
evaluator breakdown/stratum, validator-accepted offline toy datasets for enabled all-zero
tiers (deterministic + LLM), non-divisible allocation with a zero-target `n`, LLM
`enabled=false`, `--no-llm=True`, and deterministic `enabled=false`; hash-resynced validator
tamper cases (overlap config, invalid tier, n outside range, distinct-sentences violation,
triplet/payload tier mismatch, manifest stats/counts/sampling, provenance), plus manifest-only
tamper coverage for deterministic `strength_tiers_config`, `multi_pool_sizes`, exact
`exhausted` (tier and per-n) and LLM tier `call_summary`, orphan IDs, `failure_records`,
tier `exhausted`/`sentence_attempt_outcomes`, tier calls and top-level strength totals.

Toy e2e evidence (1 anchor x 8 languages, replay LLM fixture, deterministic ops
`punct_delete/sentence_delete/sentence_duplicate/num_swap`, LLM ops 4 test ops, tiers
`sparse [1,2] count 4`, `medium [3,3] count 2 distinct_sentences true` for rule-based and
`sparse [1,2] count 4`, `medium [3,3] count 2` for LLM):

- Deterministic: **6 rows = 2 single + 4 multi**, attempts 63, skips
  `{"not_distinct_sentences": 2, "skipped_unavailable": 1}`. `sparse`: requested/generated
  4/4, `requested_by_n {"1": 2, "2": 2}`, `generated_by_n {"1": 2, "2": 2}`; `medium`:
  2/2, `requested_by_n {"3": 2}`, `generated_by_n {"3": 2}`, skips 3 (includes 2
  `not_distinct_sentences` + 1 unavailable).
- LLM replay: **6 rows = 2 single + 4 multi**; `sparse` 4/4 (`{1:2, 2:2}`), `medium` 2/2
  (`{3:2}`); 12/12 generation calls accepted and 12/12 verifier calls accepted, 0 orphaned, 0
  failures, cost $0 (offline replay fixture).
- Manifest counts: `by_rule_strength_tier {"medium":2, "sparse":4}`,
  `by_llm_strength_tier {"medium":2, "sparse":4}`,
  `by_perturbation_tier {"medium":4, "sparse":8}`; validator accepted the toy dataset with 0
  errors; all tamper variants rejected.

## 7. Limitations / residual caveats

- **No full v3 build/evaluation yet:** the v3 config is validated offline only; LLM tiers remain
  pending audit and would incur live API cost on a future build (not measured here; local replay
  tests cost $0). RTT density tiers are separate and unchanged by strength tiers.
- **Deterministic shortfalls:** `distinct_sentences=true` can reject otherwise valid candidates
  when edits collide in one sentence or when a candidate has too few prose sentences; retries are
  bounded and shortfalls are honest (no filter loosening). Very high tier counts can exhaust the
  finite op-subset space.
- **LLM distinct sentences by construction:** each edit step excludes previously edited sentence
  regions, so accepted multi-edit rows place edits in distinct sentences; this is enforced by the
  existing generator rather than a separate strength-tier filter.
- **Tier-name/range strictness:** whitespace in tier names and overlapping ranges are rejected;
  ranges are inclusive, so `[1,2]` and `[2,3]` cannot both exist. Allocation is deterministic
  remainder-to-lowest-n, not proportional weighting within a tier.
- **Row/triplet compatibility:** `perturbation_tier` appears only on strength-tier rows/triplets;
  legacy rows remain byte/semantically unchanged, and validator keeps both schemas.
- **Existing artifacts:** v1/v2 configs, datasets, exports, staging and evaluations were not
  modified; validation of them is part of the regression checks reported by the developer.
- **Validator sentence-index helper:** the final-candidate sentence-index mapping used by the
  deterministic `distinct_sentences` check is implemented as the same logic in the generator and
  in `scripts/validate_triplets.py` (duplicated rather than an independent oracle); regression
  tests cover both acceptance and same-sentence rejection but not an independent sentence
  tokenizer implementation.
