# 20 - No-op BETTER exclusion and human fallback (`triplets.exclude_noop_better=true`)

Status: implementation + offline tests + read-only v2 audit (2026-12-20). **No live API/network call,
no full v3 rebuild, export, staging, evaluation or HF upload was performed.** Existing v1/v2 datasets,
exports, staging, evaluations, configs and foreign files are untouched and still validate.

## 1. Policy, schema and eligibility

- New optional config key **`triplets.exclude_noop_better`** (boolean). Normalized/default configs for
  new builds set it to **`true`** (`DEFAULT_CONFIG["triplets"]` and `load_triplets_config`); invalid
  values (`"yes"`, `1`, `null`, lists) are rejected. `configs/triplets-8lang-5docs-v3.json` explicitly
  adds `"exclude_noop_better": true` inside `triplets`. The raw v1/v2 config files
  (`configs/triplets-8lang-5docs-v1.json`, `configs/triplets-8lang.json`) are unchanged and still
  load (normalized default true only for new builds). Legacy manifests without the key remain
  validator-legacy.
- A BETTER response/row is zero-edit/no-op when it has no effective edits:
  - `edits` is empty, all edits are `original == improved`, or no edit changes the target;
  - validation `n_edits == 0` or `valid_edits_applied == 0`;
  - `improved_text == TARGET` / `candidate_text == default_text` / `candidate_text == base_text` /
    `candidate_text == human_text`.
- Reusable helper **`is_eligible_better_row(row, *, human_text=None)`** in `synth_mqm/improve.py`
  returns false for `no_op_better is True`, non-boolean marker, empty/no-op `edits` when present,
  validation `n_edits`/`valid_edits_applied <= 0`, or `candidate_text` equal to
  default/base/human text. Legacy better rows without a `no_op_better` field remain readable when
  they carry effective edits and differ from human/default text.
- `build_improved_row` writes an explicit boolean **`no_op_better`** field on every new BETTER row:
  `false` for valid improvements, `true` if a legacy/opt-out build accepted a zero-edit payload.
  Existing v2 rows have no field.
- `validate_improve_payload(..., exclude_noop_better=True)` rejects zero-effective-edit payloads with
  problem text containing **`no_effective_edits`** / **`no_op_better_rejected`** and returns
  info `no_op_better: true`, `rejection_reason: "no_op_better_rejected"`. No-op edits are ignored
  for effective-edit counting; any zero-effective result is rejected by default. Passing
  `exclude_noop_better=False` keeps legacy payload acceptance but still flags `no_op_better: true`.

## 2. Improve rejection and human fallback

- `run_triplet_improvements` passes the configured `exclude_noop_better` policy to the request
  validator and final revalidation. A rejected zero-edit response is logged as a **rejected
  `improve` call/failure** (not accepted): `failures.jsonl` records
  `status: "rejected"`, `reason: "no_op_better_rejected"`, `no_op_better: true`, `lang`, `problems`,
  and no better row is emitted. Classic `pipeline.run_llm_improvements` and anchored
  `anchored.run_anchored_llm_improvements` use the same default rejection and failure reason.
- BETTER availability is filtered with `is_eligible_better_row` everywhere:
  - `better_by_id` and deterministic base rows in the triplet builder (and defensively inside
    `build_triplets`, `build_negative_rows`, `build_multi_negative_rows`,
    `build_counts_negative_rows`, `build_strength_tier_negative_rows`, LLM counts/strength-tier
    builders and RTT `_eligible_rtt_bases`);
  - triplet `source_roles` omit `better` when the source document has no eligible better row
    (human source remains); triplet `positive_tiers` omit `better` when the target document has no
    eligible better row (human positive remains);
  - deterministic, LLM (`base_tier="better"` / `"both"`) and RTT (`base_tier="better"` / `"both"`)
    negative bases fall back to the human row / exclude no-op better rows; `base_tier="human"` is
    unchanged;
  - no-op/excluded better rows are never referenced by any negative row or triplet; whole
    pairs/combos are not deleted just because better is missing — human role/tier combos remain.
- Manifest/report/reader:
  - `manifest.config.exclude_noop_better` mirrors the configured policy;
    `manifest.better.exclude_noop_better` mirrors it too; `manifest.better.no_op_rejected` and
    `no_op_rejected_by_lang` count rejected improve failures with the no-op reason/problem;
    `manifest.better.rejected` / `rejected_by_lang` include them and remain consistent with
    `failures.jsonl` / `usage.json` calls.
  - `manifest.better.note`, `REPORT.md` and `reader.html` describe the policy/rejection counts when
    `exclude_noop_better=true`. Valid new BETTER rows carry `no_op_better: false`.

## 3. Validator rules and legacy compatibility (`scripts/validate_triplets.py`)

- Validates `manifest.config.exclude_noop_better` is boolean when present. If the policy is present,
  `manifest.better.exclude_noop_better` must be present/boolean and match config;
  `manifest.better.no_op_rejected` / `no_op_rejected_by_lang` must be present and equal counts
  recomputed from rejected improve failures in `usage.json`; extra policy keys without config are
  rejected.
- **No-op policy active** when manifest config `exclude_noop_better is True` **or** any better row
  has a `no_op_better` field (marker mode). In that mode:
  - every BETTER row must have a boolean `no_op_better` marker and satisfy
    `is_eligible_better_row` (zero-edit/candidate==human/default/base/no-op edits/marker true is
    rejected with an explicit ineligible/no-op better row error);
  - triplets whose `source_record_id`, `positive_record_id` or negative `base_record_id` points to
    an ineligible/no-op better row are rejected; better source/positive triplets with
    `candidate_text == human text` are rejected;
  - deterministic/LLM/RTT negative rows whose `base_record_id` references an ineligible/no-op better
    row are rejected; expected eligible LLM/RTT base sets exclude ineligible better rows;
  - `REPORT.md` and `reader.html` must contain the no-op BETTER exclusion policy note when policy
    true.
- **Legacy v1/v2 compatibility:** manifests/configs without the policy key and rows without the
  marker skip these policy checks, so existing v2 zero-edit better rows and their 6 positive/12
  source triplets/241 negatives remain valid and unchanged; v1 remains valid.
- Hash-resynced tamper tests (`tests/test_better_noop_exclusion.py`) cover: zero-edit better row,
  marker true/wrong type/missing, triplet positive/source pointing to no-op better, negative row
  base pointing to no-op better, manifest config/better policy missing/mismatch/wrong type/extra,
  no_op_rejected count/by-lang mismatch, REPORT/reader note removal, and legacy stripping/extra
  policy key rejection.

## 4. Read-only audit of existing v2 artifacts

`scripts/audit_better_noop.py` (read-only) verified hashes match `manifest.files` and printed:
`manifest.json` `c6ec784e…ab2f3`, `documents.jsonl` `b4847b91…08623`, `candidates.jsonl` 3197 rows
`c4c6fe8f…5e929`, `triplets.jsonl` 210 rows `52e92aee…1092e204` (all unchanged; no artifact written).

- BETTER rows: **35 total**, **5 zero-edit/no-op** (`edits=[]`, validation `n_edits=0`,
  candidate==default/base, no `no_op_better` field in legacy v2):
  - `en:marginal-cost:de:better` (doc `en:marginal-cost:de`, static de)
  - `en:timothy-snyder:fr:better` (doc `en:timothy-snyder:fr`)
  - `en:poetry:de:better` (doc `en:poetry:de`)
  - `en:poetry:es:better` (doc `en:poetry:es`)
  - `en:vaccine:de:better` (doc `en:vaccine:de`)
- Affected triplets (210 total): **6 positive** point to a zero-edit better positive, **12 source**
  point to a zero-edit better source, **0 overlap**, **18 union**:
  - Positive (6, all target `de`, positive record `en:poetry:de:better`):
    `en:poetry:fr>de:human>better:multi_3_num_swap+parenthetical_delete`,
    `en:poetry:fr>de:human>better:llm_conjunction_substitution`,
    `en:poetry:fr>de:human>better:rtt_3_fr`,
    `en:poetry:fr>de:better>better:llm_multi_1_llm_tense+llm_omit_ne`,
    `en:poetry:fr>de:better>better:neg_word_swap`,
    `en:poetry:fr>de:better>better:rtt_4_hi`.
  - Source (12): 6 from source record `en:marginal-cost:de:better` (`source_lang=de`, target `zh`):
    `en:marginal-cost:de>zh:better>human:multi_3_punct_delete+ne_swap`,
    `en:marginal-cost:de>zh:better>human:neg_punct_delete`,
    `en:marginal-cost:de>zh:better>human:neg_sentence_delete`,
    `en:marginal-cost:de>zh:better>better:multi_14_punct_delete+num_swap`,
    `en:marginal-cost:de>zh:better>better:neg_unrelated_insert`,
    `en:marginal-cost:de>zh:better>better:rtt_2_fr`; and 6 from source record
    `en:timothy-snyder:fr:better` (`source_lang=fr`, target `pt`):
    `en:timothy-snyder:fr>pt:better>human:multi_1_punct_delete+sentence_delete`,
    `en:timothy-snyder:fr>pt:better>human:neg_punct_add`,
    `en:timothy-snyder:fr>pt:better>human:neg_char_typo`,
    `en:timothy-snyder:fr>pt:better>better:multi_5_word_swap+punct_delete`,
    `en:timothy-snyder:fr>pt:better>better:llm_conjunction_substitution`,
    `en:timothy-snyder:fr>pt:better>better:rtt_1_fr`.
  - `en:poetry:es:better` and `en:vaccine:de:better` are referenced by no triplet in v2.
- Negative rows with a zero-edit better base (`base_record_id`): **241 total** (`base_tier=better`):
  **184 perturbed/deterministic**, **27 LLM perturbed**, **30 RTT perturbed**:

  | zero-edit better base | deterministic | LLM | RTT | total |
  |-----------------------|---------------|-----|-----|-------|
  | `en:marginal-cost:de:better` | 36 | 6 | 6 | 48 |
  | `en:timothy-snyder:fr:better` | 36 | 6 | 6 | 48 |
  | `en:poetry:de:better` | 38 | 4 | 4 | 46 |
  | `en:poetry:es:better` | 37 | 6 | 7 | 50 |
  | `en:vaccine:de:better` | 37 | 5 | 7 | 49 |

- Human fallback implication for a future v3 rebuild (v2 itself is not repaired): those five docs
  have no eligible better row, so `better` is omitted as source role/positive tier for them and
  human rows remain; the affected pairs/combos are not deleted (human role/tier combos remain), and
  the 241 zero-better negative rows would not be generated; deterministic/LLM/RTT base selection
  would use the human row where `better` is requested (`human` mode unchanged). Existing human rows
  in v2 already have deterministic negatives (36–37 each) and no LLM/RTT negatives in this build;
  human-positive/source triplets already present: `en:poetry:de:human` 6 positive,
  `en:marginal-cost:de:human` 6 source, `en:timothy-snyder:fr:human` 6 source, the other two human
  rows 0. v2 legacy acceptance does not change until the combined v3 rebuild.

## 5. Tests, audit command and verification

- New `tests/test_better_noop_exclusion.py` (4 tests):
  - improve zero-edit rejection (`edits=[]`, all-no-op, explicit improved_text==TARGET), opt-out
    flagging, `no_op_better` row marker, `is_eligible_better_row` matrix, config default/v3/raw
    snapshots/false/bad values;
  - offline mixed replay toy (5 valid better rows, zero-edit `de`/`fr` rejected with
    `no_op_better_rejected`, manifest better counts/no_op counts, report/reader notes, no better
    negatives/triplet refs for zero docs, human negatives/triplets remain) validating 0 errors;
  - direct fallback unit tests for `build_triplets` source/positive roles, LLM `better`/`both` base
    selection (valid fr better kept, de no-op fallback to human), RTT `_eligible_rtt_bases`
    better/both/human, and deterministic `build_negative_rows`;
  - hash-resynced policy tamper tests (zero-edit row, marker true/wrong/missing, triplet positive/
    source refs, negative base ref, manifest policy missing/mismatch/wrong-type/extra/count/by-lang,
    REPORT/reader note) and legacy strip/extra-key compatibility; existing v2 dataset validation is
    asserted when present locally.
- Existing fixtures/tests updated for zero-edit improve responses now being rejected:
  `tests/test_validators.py` zero-edit/no-op expectations + helper assertions;
  `tests/test_pipeline_e2e.py` workspace/batch fixtures use effective `doctor -> physician` /
  `price was low -> price was high` edits and audit-sheet assertion;
  `tests/test_anchored.py` replay fixture uses a minimal effective edit;
  `tests/test_rtt_multisegment.py`/`tests/test_perturbation_strength_tiers.py` allow the new v3
  `triplets.exclude_noop_better` key while keeping v1/v2 raw snapshots unchanged.
- Audit: `uv run python scripts/audit_better_noop.py data/datasets/triplets-8lang-5docs-v2`
  (read-only; JSON results above).
- Verification: `uv run pytest -q` -> **177 passed**; scoped ruff on touched Python/scripts/tests ->
  All checks passed; `validate_triplets.py` plain and `--env-file .env` (secret scan) on v2 dataset,
  v2 staging and v1 dataset -> OK; `validate_dataset.py` plain and `--env-file .env` on v1/v2
  datasets -> OK.

## 6. Limitations and residual caveats

- **v2/v1 legacy artifacts unrepaired:** v2 keeps its 5 zero-edit better rows, 18 referencing
  triplets and 241 zero-better negatives until the combined v3 rebuild; legacy validators accept
  them because the policy key/markers are absent. The 241-row human-fallback expectation is a
  read-only implication, not a regenerated artifact.
- **Eligibility is textual/metadata-based, not a semantic quality judge:** any effective edit makes
  a better row eligible even if its quality is later disputed; a payload that changes then
  effectively returns TARGET (`final_text == TARGET`) is rejected.
- **Opt-out behavior:** raw/normalized config `exclude_noop_better=false` disables improve-time
  rejection and legacy acceptance flags `no_op_better: true`, but new rows still carry the boolean
  marker; because any marker activates validator marker mode, a stored zero-edit better row in a
  new dataset is still rejected unless the policy/markers are stripped for legacy compatibility.
- **Human fallback reduces BETTER source/positive coverage** for affected docs (no whole pair is
  deleted, but some `better` source/target combos are skipped); LLM/RTT/deterministic negative
  counts and manifest distributions shift accordingly in a future v3 build. No live LLM calls,
  full v3 build, export, staging or evaluation were run here.
