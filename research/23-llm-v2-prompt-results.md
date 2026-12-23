# 23 — Prompt-v2 severe semantic LLM perturbations: LLM-only rerun, blind evaluation and cost comparison

- **Task record:** `research/reviews/tasks/llm-prompt-v2-experiment.md` (task `llm-prompt-v2-experiment`, 2026-12-22/23 UTC).
- **Scope:** prompt-only v2 severe semantic LLM perturbation pipeline + LLM-only rerun on the existing v4 anchors/bases + blind perturbation-tier judge evaluation + old-vs-new quality/cost comparison + **independent qualitative audit of all 140 new rows / 360 edits** against the v4 rubric. **No deterministic/RTT/BETTER rows were rebuilt; the published v4 dataset/export/evaluations were not modified** (read-only baseline hash check: 32/32 old v4 files unchanged, 0 changed, 0 new; no HF/GitHub upload/staging in this task). **New LLM rows remain `llm_generated_pending_audit` and are NOT gold**; the independent qualitative audit is an advisory review, not a human MQM gold annotation or replacement for formal annotation.
- **Overall verdict:** **Yes — a genuine qualitative improvement over the old v4 LLM tier** (complete-audit non-PASS 52.9% → 7.9%, FAIL 2 → 0, all old systemic error classes closed), and the higher cost is **worth it for this 140-row quality-critical tier** ($1.1934 all-in incl. the 70-row judge sample vs $0.2707 old; 4.41×), but scaling requires reducing orphan waste ($0.2259 = 22.7% of new gen+verify spend), hard-op skip bias and using Batch. For a clean strict subset, exclude or hand-fix the 11 PARTIAL rows. See §4–§6 for the audit, cost-worth verdict, residual P2 caveats and QC P2 notes.
- **Implementation commit:** see the task's developer report/git history (code: `synth_mqm/llm_perturb.py`, `synth_mqm/triplets.py`, `synth_mqm/llm.py`, `scripts/validate_triplets.py`, new `scripts/rerun_llm_perturb.py`, new `configs/triplets-8lang-5docs-v4-llm-v2.json`, tests `tests/test_llm_prompt_v2.py` + catalogue update).
- **Artifacts (git-ignored data, preserved locally):**
  - generation bundle: `data/experiments/v4-llm-v2/` (`candidates.jsonl`, `dataset/manifest.json`, `dataset/candidates.jsonl`, `calls.jsonl`, `failures.jsonl`, `usage.json`, `experiment_summary.json`, `progress.jsonl`, `budget_state.json`, `checkpoint/…/{sparse-n1,sparse-n2,medium-n3,medium-n4,heavy-n5}.json`); row text sha256 `9c1cddb87cdbea0ce4ef081d049f6a7f7beebf5cb293da09d5fe3cba4b3016da` (12,620,866 B, 140 rows)
  - blind evaluation: `data/evaluations/triplets-8lang-5docs-v4-llm-v2-perturbation-tiers/` (`summary.json`, `usage.json`, `judge_calls.jsonl`, `results/perturbation_tiers.jsonl`, `summary_tables.md`)
  - config: `configs/triplets-8lang-5docs-v4-llm-v2.json` (sha256 `5298a39fd9d2b23b49824331c158f43af951822ad9f175314b8c7e787b50b035`, 5,769 B); v4 config unchanged (sha256 `600376c8ddd74fd99b1edcda6f547b9d7b8b1cb9ecbec6ae6ce15c79266c1bf3`).

## 1. Prompt-v2 design and version compatibility

**Prompt-only change, no new deterministic language rules.** The v2 change lives in the LLM prompt/validator/schema path; deterministic perturbations, RTT, BETTER and all existing v1 data remain untouched.

- **Config-selectable prompt version:** optional `llm_perturbation.prompt_version` (`"v1"` default / `"v2"`), normalized to concrete prompt IDs `perturb-v1` / `perturb-v2-severe` and verifier IDs `perturb-verify-v1` / `perturb-verify-v2`. Legacy configs omit the key and behave exactly as v1 (existing v1 replay/validator tests pass unchanged). v2 config accepts only the 8 semantic ops below; unknown values/ops are rejected at config load.
- **v2 generator prompt (`perturb-v2-severe`)** targets **only major/critical meaning-changing edits**:
  - severity rubric: **critical (5)** = reverses truth/polarity, changes a number/unit/date/entity, or introduces a false claim; **major (4)** = substantive proposition/relation/scope error; **minor (1–3)** = punctuation/grammar/style/register/near-synonym/weak word-choice, explicitly disallowed;
  - reject weak edits rather than force (`skip=true` with reason); **no punctuation-only**, **no pro-drop subject deletion**, **no near-synonym/register/style swaps**, **no neutral/hedging fills**, no English gloss/markup; requires natural target-language output and one minimal contiguous edit with everything else verbatim;
  - concise positive/weak few-shot examples + op-specific `v2_instruction`/`v2_avoid` guidance for all 8 ops.
- **Semantic 8-op subset:** `negation`, `antonym`, `omit_ne`, `plausible_insert`, `mask_infill`, `unit_substitution`, `modality_change`, plus **new LLM op `num_swap`** (number/date/quantity change; MQM accuracy/mistranslation critical, Levenshtein ≤ 0.20, any single contiguous edit because numeric length changes such as `8 -> 18` diff as insertion). Tightened v2 instructions: `negation`/`antonym` target core truth content; `omit_ne` deletes a real non-subject named entity; `plausible_insert` adds a substantive false condition/claim (never negation/polarity/restrictive particles); `mask_infill` changes meaning clearly (not antonym-only/weak synonym); `unit_substitution` uses a real different-magnitude unit preserving the number; `modality_change` shifts possibility/obligation/ability/permission/certainty; `num_swap` changes one factual numeric/date/quantity value materially. `LLM_OPS` is now 22 entries; legacy configs keep their 21-op lists.
- **Structured severity evidence (v2 only):** generator schema `PERTURB_V2_SCHEMA` requires `severity_score` (integer 1–5) and `semantic_effect` (non-empty) besides edited sentence/note/skip/reason. Deterministic v2 payload validation rejects scores below the op minimum (5 for critical ops, 4 for major ops), missing/empty effects, non-integers, and style-level scores 1–3. Each v2 edit row stores `severity_score`/`semantic_effect`; the MQM error `note` includes `severity N/5 | effect: …`.
- **Verifier v2 (`perturb-verify-v2`):** schema `PERTURB_VERIFY_V2_SCHEMA` requires `valid`, a **non-empty `reason` for BOTH `valid=true` and `valid=false`**, plus `type_ok`, `severity_ok`, `naturalness_ok`, `severity_score`. Validation rejects `valid=true` when any check is false or the score is below the op minimum, and rejects `valid=false` when all checks are true with sufficient score; stored verifier records carry the check flags and score. v1 verifier schema/behavior (null/empty reason allowed for `valid=true`) is unchanged.
- **Config v4-llm-v2:** same 5 documents/40 docs/8 languages/setup as v4 (acquisition, multi_perturbation, rtt_perturbation, triplets, evaluation, llm sections identical), `name="triplets-8lang-5docs-v4-llm-v2"`, `output.out_dir="data/experiments/v4-llm-v2/dataset"`, `llm_perturbation.prompt_version="v2"`, 8 ops, `verify=true`, `base_tier="better"`, seed 13, strength tiers **sparse edits [1,2] count 80 / medium [3,4] count 40 / heavy [5,5] count 20** (same 140-row target; medium/heavy edit ranges differ from v4 [3,5]/[6,8], a comparability caveat). Existing v4 and v4-no-single configs untouched.
- **LLM-only rerun script (`scripts/rerun_llm_perturb.py`):** streams the existing v4 `anchors.jsonl` + `candidates.jsonl` (human/better bases = 75 rows; 1,900 deterministic rule rows used only for candidate-text uniqueness; old LLM/RTT rows ignored), runs **only `build_llm_strength_tier_rows`**, and writes the experiment bundle above with an evaluator-compatible `dataset/` view (`dataset_type="triplets"`, only the 140 new `llm_perturbed` rows). No deterministic/RTT/BETTER call or dataset write. Supports `--config`, `--backend {openai,replay}`, `--model`, `--reasoning-effort`, `--concurrency`, `--max-cost-usd`, `--max-semantic-retries`, `--out-dir`, `--resume`, `--no-checkpoint`.
- **Hard cost-cap guard:** `BudgetGuard` wraps the backend; before each call it refuses with `LLMBudgetExceeded` (before any API request) if `spent + reserved in-flight + conservative call upper bound` (2 tokens/char prompt/schema/feedback, max_output_tokens per semantic attempt up to retries+1, cache-write rate) would exceed `--max-cost-usd`. Billed cost (including `LLMValidationError` usage) is accumulated and persisted in `budget_state.json`; the builder catches budget exhaustion, keeps completed chunk results, skips remaining work honestly, records `budget_stopped`/shortfall, and does not checkpoint an interrupted mid-unit (completed-unit checkpoints + LLM cache allow resume without double-billing).
- **Validator compatibility (`scripts/validate_triplets.py`):** accepts legacy v1 manifests/rows (`perturb-v1`/`perturb-verify-v1`, absent `prompt_version`) and v2 manifests/rows (`config.prompt_version="v2"` + `perturb-v2-severe`/`perturb-verify-v2`, v2 severity/verifier fields); rejects mismatched v1/v2 prompt versions, v2 ops outside the semantic subset, empty v2 verifier reasons, low severity scores, missing verifier flags, and tampered evidence. Old v4 dataset validation passes plain and with `--env-file .env` secret scan.

## 2. Live LLM-only generation (prompt v2, sync OpenAI `gpt-6-luna` / low, concurrency 6)

Exact command (run in background with progress log; `.env` loaded without printing):

```powershell
uv run --env-file .env python scripts/rerun_llm_perturb.py `
  --config configs/triplets-8lang-5docs-v4-llm-v2.json `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --max-cost-usd 3.0 --out-dir data/experiments/v4-llm-v2
```

- **Result:** completed `2026-12-23T04:35:42Z → 05:35:41Z` (elapsed **3,598.9 s ≈ 60.0 min**), status `completed`, budget guard **not stopped** (`denied_calls=0`, max $3.00, spent **$0.99641425**, remaining $2.00358575). **140/140 rows, 0 shortfall**; 360 edits; 38/40 bases covered; all rows `llm_generated_pending_audit`, not gold.
- **Tier counts:** sparse 80/80 (n=1 40, n=2 40; 120 edits), medium 40/40 (n=3 20, n=4 20; 140 edits), heavy 20/20 (n=5 20; 100 edits).
- **Calls/failures:** 3,238 recorded calls = 2,409 generation (`llm_perturb`: 829 accepted, 1,480 skipped, 100 rejected) + 829 verifier (`llm_perturb_verify`: 567 accepted, 262 rejected); 258 cached hits (new v2 prompt/schema strings do not match old v1 cache keys; cache reuse is within this run), 2,980 live calls; **1,842 failure records** (= 1,480 gen skips + 100 gen rejects + 262 verifier rejects); 2,409 generation attempts + 829 verifier attempts; **orphaned accepted calls: 469 generation + 207 verifier** (accepted steps from multi-edit combinations that later failed/retried; billed and included in cost).
- **Skip/rejection behaviour:** strict v2 rejected weak/unsuitable edits rather than forcing them: 1,480/2,409 (61.4%) generation calls were model `skip=true`; 100/2,409 (4.2%) failed deterministic QC/schema validation after semantic retries; 262/829 (31.6%) candidate edits were rejected by verifier v2 (mostly type/severity/naturalness failures). Tier combination `skip_counts`: sparse `{skipped 33, skipped_no_sentence 2, rejected 1, verifier_rejected 4}`; medium `{skipped 57, skipped_no_sentence 5, rejected 2, verifier_rejected 7}`; heavy `{skipped 50, skipped_no_sentence 3, rejected 1, verifier_rejected 4}`.
- **Op distribution (360 edits):** `plausible_insert` 58, `negation` 54, `modality_change` 54, `antonym` 53, `mask_infill` 53, `num_swap` 42, `omit_ne` 27, `unit_substitution` 19. `omit_ne`/`unit_substitution` are scarcer (fewer valid loci; strict skips).
- **Language distribution (140 rows):** de 23, en 22, es 19, fr 16, ja 13, pt 13, ru 16, zh 18. By base tier: better 118, human 22. By complexity: single 40, multi 100.
- **Per-tier distribution:**

| tier | edits range | n allocation (req/gen) | rows req/gen | edits | gen calls (acc/skip/rej) | verify calls (acc/rej) | attempts gen/verify | combinations skip_counts | gen+verify cost USD | cost/row USD | cost/edit USD |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---:|
| sparse | [1,2] | 1:40/40, 2:40/40 | 80/80 | 120 | 565 (200/352/13) | 200 (134/66) | 565/200 | skipped 33, no_sentence 2, rejected 1, verifier 4 | 0.24325167 | 0.0030406459 | 0.0020270972 |
| medium | [3,4] | 3:20/20, 4:20/20 | 40/40 | 140 | 987 (335/606/46) | 335 (229/106) | 987/335 | skipped 57, no_sentence 5, rejected 2, verifier 7 | 0.41525527 | 0.0103813818 | 0.0029661091 |
| heavy | [5,5] | 5:20/20 | 20/20 | 100 | 857 (294/522/41) | 294 (204/90) | 857/294 | skipped 50, no_sentence 3, rejected 1, verifier 4 | 0.33790731 | 0.0168953655 | 0.0033790731 |
| **total** | | | **140/140** | **360** | **2,409 (829/1,480/100)** | **829 (567/262)** | **2,409/829** | | **0.99641425** | **0.0071172446** | **0.0027678174** |

- **Tier × language rows:**

| tier | en | fr | de | pt | es | zh | ja | ru | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse | 13 | 10 | 13 | 6 | 10 | 10 | 10 | 8 | 80 |
| medium | 5 | 4 | 7 | 4 | 6 | 6 | 3 | 5 | 40 |
| heavy | 4 | 2 | 3 | 3 | 3 | 2 | 0 | 3 | 20 |
| **total** | **22** | **16** | **23** | **13** | **19** | **18** | **13** | **16** | **140** |

- **Tokens / usage (artifact `usage.json`, `cost_complete=true`, `unpriced_calls=0`, no Batch):**

| kind | requests | accepted | skipped | rejected | input | cached input | cache write | output | reasoning | total | cost USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_perturb` | 2,409 | 829 | 1,480 | 100 | 3,265,790 | 169,391 | 3,088,566 | 730,019 | 489,983 | 3,995,809 | 0.75356075 |
| `llm_perturb_verify` | 829 | 567 | 0 | 262 | 991,854 | 0 | 989,526 | 237,858 | 175,107 | 1,229,712 | 0.24285350 |
| **total** | **3,238** | **1,396** | **1,480** | **362** | **4,257,644** | **169,391** | **4,078,092** | **967,877** | **665,090** | **5,225,521** | **0.99641425** |

- **Prompt provenance:** `perturb-v2-severe` / `perturb-verify-v2`; generator system-prompt sha256 per language (en `ee52966e…`, fr `6e3e2465…`, de `efd78ffd…`, pt `cc64c012…`, es `e0ee330d…`, zh `22d53869…`, ja `2608dcf8…`, ru `438f6d67…`), verifier system-prompt sha256 `43826d84…` (full hashes in `experiment_summary.json`). Build key `45d2a18196dbc6e69da104d84e9ea1468767138e79ca959d6c7d31b9ca09ce66`; checkpoint dir `data/experiments/v4-llm-v2/checkpoint/<key>/llm_strength-6bfb60d8849eaff7/` (5 unit files).

## 3. Blind perturbation-tier evaluation (same judge `judge-v1`, `gpt-6-luna` / low, concurrency 6)

Exact command:

```powershell
uv run --env-file .env python scripts/evaluate_perturbation_tiers.py `
  --dataset data/experiments/v4-llm-v2/dataset `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --max-cost-usd 0.75 `
  --out-dir data/evaluations/triplets-8lang-5docs-v4-llm-v2-perturbation-tiers
```

- Stratified sample: **70/70 judged** (25 sparse, 25 medium, 20 heavy; 70 unique judge inputs, 0 duplicates, 0 failed). Judge prompts unchanged `judge-v1`, blind (language names + SOURCE=`base_text` / TARGET=`candidate_text` only).
- Cost: **$0.19698085** of $0.75 cap (not stopped; 70/70 live, 0 cached, ledger sum matches `usage.json`); tokens input 1,503,620 / output 18,067 (reasoning 5,669) / total 1,521,687.
- **These are blind LLM-judge proxy metrics on pending-audit LLM rows, NOT human gold and NOT gold MQM labels.** Only the LLM (pending-audit) family is present; there are no rule-based gold rows in this experiment view.

### 3.1 Old v4 LLM (pending-audit) sample vs new prompt-v2 LLM sample — overall

Old = `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers` LLM family (`n=70` = 25/25/20); new = this evaluation (`n=70` = 25/25/20).

| metric | old v4 LLM (n=70) | new v2 LLM (n=70) | delta (new − old) |
|---|---:|---:|---:|
| mean penalty total | 10.1686 | **13.5571** | +3.3885 |
| median penalty total | 10.5 | **15.0** | +4.5 |
| mean judge error count | 3.1857 | 3.1571 | −0.0286 |
| flagged % | 100.0 | 100.0 | 0.0 |
| meaning % (accuracy/terminology error) | 94.29 | **100.0** | +5.71 |
| any major/critical % | 81.43 | **98.57** | +17.14 |
| major/critical + meaning % | 80.0 | **98.57** | +18.57 |
| fluency-only % | 5.71 | **0.0** | −5.71 |
| mean accuracy penalty | 9.5571 | **13.4571** | +3.9 |
| mean terminology penalty | 0.0286 | 0.0 | −0.0286 |
| mean fluency penalty | 0.5686 | **0.1** | −0.4686 |
| mean meaning penalty | 9.5857 | **13.4571** | +3.8714 |

### 3.2 Old vs new by tier (LLM family only)

| tier | n old/new | mean penalty old | mean penalty new | delta | median old/new | mean errors old/new | meaning % old/new | major/critical % old/new | fluency-only % old/new | mean fluency penalty old/new |
|---|---|---:|---:|---:|---|---|---|---|---|---|
| sparse | 25/25 | 3.64 | **6.24** | +2.60 | 5.0/5.0 | 1.24/1.44 | 84.0/**100.0** | 56.0/**96.0** | 16.0/**0.0** | 0.2/0.0 |
| medium | 25/25 | 12.452 | **15.56** | +3.108 | 11.0/16.0 | 3.6/3.56 | 100.0/100.0 | 92.0/**100.0** | 0.0/0.0 | 0.732/0.04 |
| heavy | 20/20 | 15.475 | **20.2** | +4.725 | 16.5/21.0 | 5.1/4.8 | 100.0/100.0 | 100.0/100.0 | 0.0/0.0 | 0.825/0.3 |

New-v2 judge metrics are higher in every tier on mean penalty, with meaning 100% across all tiers and major/critical ≥96% (old sparse meaning 84% / major 56%); the judge still flags 100% of both old and new rows and mean judge error counts are similar (3.16 vs 3.19), so the gain is in **severity/type mix** (more meaning/major errors, less fluency-only), not in the number of judge errors. By injected edit count new mean penalty: n=1 5.0, n=2 7.5833, n=3 12.9, n=4 17.3333, n=5 20.2 (n=13/12/10/15/20 sampled; all mean errors 1.0/1.92/2.9/4.0/4.8). New by-language means range 10.75 (es, n=12) to 18.0 (fr, n=6); small per-language samples are descriptive only.

### 3.3 Independent qualitative audit — all 140 new rows / 360 edits (old v4 vs new v2)

The independent qualitative auditor reviewed **every one of the 140 new v2 rows (360 edits)** against the same rubric used for the old v4 LLM audit (66 PASS / 72 PARTIAL / 2 FAIL on 140 old rows) and classified each row as PASS (requested semantic error genuinely introduced), PARTIAL (weak/misplaced/ambiguous edit or secondary artifact) or FAIL (no genuine error / invalid).

| qualitative audit (140 rows) | old v4 LLM | new prompt-v2 LLM |
|---|---:|---:|
| PASS | 66 (47.1%) | **129 (92.1%)** |
| PARTIAL | 72 | **11** |
| FAIL | 2 | **0** |
| non-PASS (PARTIAL + FAIL) | 52.9% | **7.9%** |

**By tier (non-PASS % old → new):** sparse **32.5% → 6.25%**, medium **72.5% → 12.5%**, heavy **95% → 5.0%**. **Caveat:** the tier edit ranges changed — new medium has 3–4 edits and heavy has 5 edits, whereas old medium had 3–5 and old heavy 6–8; **sparse ([1,2]) is like-for-like**, and the medium/heavy non-PASS drop is partly confounded by the changed edit counts (still directionally large: heavy 95% → 5.0% despite new heavy being capped at 5 edits vs old 6–8).

**By language (non-PASS):** zh has the highest count at **4/18** rows; **ja and pt have 0** non-PASS rows; the remaining languages are lower and cells are small (descriptive only). **By op (weak/non-PASS edits):** concentrated in `plausible_insert` **4/58** and `mask_infill` **1/53**; all other ops had 0 weak edits in the audit, including `num_swap` **42/42 semantically clean**, `omit_ne` **27/27 genuine** proper-entity deletions, and `unit_substitution` **19/19 real** unit changes.

**Old systemic error classes closed in v2:**

| old v4 class | old count | new v2 count |
|---|---:|---:|
| interrogative — punctuation-only edit | 18/22 | **0** |
| pro-drop — `omit_subject` deletion | 17/18 | **0** |
| weak lexical / terminology substitution | present | **gone (0)** |
| empty verifier reasons | 418/418 | **0/360** (all non-empty; all 360 verifier checks pass) |
| `plausible_insert` weak/trivial/neutral | 15/26 | **4/58** |
| `mask_infill` weak/antonym-like | 19/29 | **1/53** |
| `omit_ne` deleting a real named entity | — | **27/27 genuine** |
| `unit_substitution` real unit magnitude change | — | **19/19 real** |
| `num_swap` semantically clean | n/a (new op) | **42/42 clean** |

All 360 v2 edits carry `severity_score`, `semantic_effect` and a non-empty verifier reason; all 360 verifier checks pass.

**The 11 PARTIAL rows (none FAIL):**

- **9** — `unit_substitution` conversion-parenthetical duplicate: `100 m (330 ft)` → `100 ft (330 ft)` (number and unit not consistently converted).
- **52** — `plausible_insert` inserted into a citation fragment rather than substantive prose.
- **59, 60, 90** — weak or possibly-true `plausible_insert` (`在巴黎`, `granitique`, `bei Nacht`) that was scored critical 5.
- **64** — `mask_infill` changed a citation year 2000 → 2001.
- **96** — `unit_substitution` parenthetical duplicate (same class as row 9).
- **104, 117** — `antonym` 北坡 → 南坡 produced a duplicated/conflicting slope clause.
- **116** — `antonym` inside a citation title `Past & Present` → `Future & Present` (plus year).
- **136** — Chinese `modality_change` awkward/ungrammatical `必须在…的`.

### 3.4 Judge sanity check and caveats

- **Audit vs judge on the 70-row sampled set:** of the new 70 judged rows, **65 are PASS and 5 PARTIAL** by the qualitative audit. Judge mean penalty for PASS rows is **13.52** vs **14.0** for PARTIAL rows — i.e. the weak rows are **not** driving the penalty gain; in fact judge penalty is slightly higher on the audited PARTIAL rows, so the overall metric improvement is not an artifact of the few weak rows.
- **Judge error mix:** new sample **182 major / 39 minor / 0 critical** vs old **124 major / 99 minor / 0 critical**. The new sample contains **fewer edits (227 vs 273)** yet receives a **higher mean penalty**; the gain is more major errors and fewer minor/fluency errors.
- **Judge noise/under-severity:** counterexamples include row **73** (major edits judged as only 2 minor errors, under-severity) and row **128** (extra-error noise from the judge); the 70-row sample composition differs between old and new (e.g. same 25/25/20 tier quota but different rows/tier edit mixes).
- **Saturation / single pass:** **100% flagged** on both old and new samples; single judge pass, no human calibration, same-model judge; judge metrics are a **proxy, not human gold**. Read the mean-penalty delta alongside the qualitative audit and the meaning/major type-mix shift, not as an absolute quality score.

## 4. Old vs new cost comparison (artifact-recorded, exact)

**Old v4 LLM generation+verification** (from `data/datasets/triplets-8lang-5docs-v4/{manifest,usage}.json`): `llm_perturb` $0.072439 + `llm_perturb_verify` $0.0089918 = **$0.0814308** for 140 rows / 418 edits. Calls: generation 4,952 requests (1,574 accepted, 3,327 skipped, 51 rejected) + verifier 1,574 requests (949 accepted, 625 rejected); **6,272 cache hits (4,758 gen + 1,514 verify), only 254 live calls** (194 gen + 60 verify); 1,156 gen + 531 verify orphaned accepted calls. Tokens: gen input 224,765 / output 99,925 (reasoning 75,521) / total 324,690; verify input 37,958 / output 10,392 (reasoning 8,329) / total 48,350; combined input 262,723 / output 110,317 (reasoning 83,850) / total 373,040.
**Old LLM subset judge cost** (from `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/judge_calls.jsonl` joined to the 70 `results/perturbation_tiers.jsonl` rows with `family=llm`): **$0.18931784**; tokens input 1,415,752 / output 24,708 (reasoning 12,298) / total 1,440,460. (Old full evaluation cost $0.35891927 included 75 rule-based rows as well; only the LLM subset is compared here.)

**New v2:** generation+verification **$0.99641425** (140 rows / 360 edits; 3,238 recorded calls incl. 258 cached, 2,980 live; 469 gen + 207 verify orphaned accepted calls; tokens input 4,257,644 / cached 169,391 / cache write 4,078,092 / output 967,877 (reasoning 665,090) / total 5,225,521). Blind judge on the 70-row LLM sample **$0.19698085** (tokens input 1,503,620 / output 18,067 (reasoning 5,669) / total 1,521,687).

| cost item | old v4 LLM | new prompt-v2 LLM | delta (new − old) | ratio (new / old) |
|---|---:|---:|---:|---:|
| generation+verification total (140 rows) | $0.08143080 | **$0.99641425** | +$0.91498345 | **12.2363×** |
| per generated row (140 rows) | $0.0005816486 | **$0.0071172446** | +$0.0065355960 | 12.2363× |
| per edit (old 418 / new 360 edits) | $0.0001948105 | **$0.0027678174** | +$0.0025730069 | 14.2077× |
| judge cost, 70-row LLM sample | $0.18931784 | **$0.19698085** | +$0.00766301 | 1.0405× |
| judge cost per sampled row | $0.0027045406 | **$0.0028140121** | +$0.0001094715 | 1.0405× |
| **generation+verification + LLM judge sample** | **$0.27074864** | **$1.19339510** | **+$0.92264646** | **4.4078×** |
| total incl. judge per generated row | $0.0019339189 | **$0.0085242507** | +$0.0065903318 | 4.4078× |
| total incl. judge per edit (old 418 / new 360) | $0.0006477240 | **$0.0033149864** | +$0.0026672624 | 5.1179× |

**Caveats:** (1) Old v4 generation cost is the artifact-recorded final-build cost and **excludes earlier failed-attempt live calls and the Dec-20 cache-overwrite live BETTER re-calls** (see `research/21-v4-test-build-results.md` / `research/22-v4-quality-audit.md`); it also benefited from 6,272 cached calls (only 254 live), whereas new v2 prompt/schema text is new and required mostly live calls (2,980 live of 3,238; 258 within-run cache hits). (2) Cost per edit divides by different edit counts (old 418 vs new 360) because prompt v2 produced fewer edits per row in several rows/steps; per-row comparison is the cleaner cost ratio. (3) Totals include generation+verification and the 70-row LLM-subset judge only (not the old 75-row rule-based judge rows and no new rule-based rows exist). (4) All costs are standard sync Chat Completions at the repo price table (2026-12-16), no Batch API.

### 4.1 Cost-worth verdict

**Verdict: the extra cost is worth it for this 140-row quality-critical tier, conditional on waste reduction before scaling.**

- **Qualitative + quantitative evidence agree:** audited non-PASS fell from 52.9% to 7.9% with FAIL 2 → 0 and every old systemic class closed; blind-judge meaning rose 94.29% → 100%, major/critical 81.43% → 98.57%, and mean penalty rose in every tier — while judge penalty on audited PASS rows (13.52) is essentially the same as on PARTIAL rows (14.0), so the gain reflects genuinely better edits.
- **All-in cost:** **$0.2707 → $1.1934 (4.41×)** (gen+verify + 70-row LLM judge sample); **generation+verification $0.0814 → $0.9964 (12.24×)**. The judge-sample cost is nearly unchanged ($0.1893 → $0.1970).
- **Cost per PASS row:** **$0.001234 → $0.007724** using gen+verify spend over audited PASS rows 66 → 129 (**$0.0814308/66 = $0.001234; $0.99641425/129 = $0.007724**, ~**6.3×**). Per accepted edit: old $0.000195 → new $0.002768 (14.21×; different edit counts).
- **Waste/inefficiency:** orphaned accepted calls (469 gen + 207 verify) cost **$0.22590339 = 22.7%** of new gen+verify spend ($0.99641425). Hard-op skip bias persists: `omit_ne` **90.2%** skipped and `unit_substitution` **93.4%** skipped; 2,980 live sync calls over ~60 min.
- **Recommendation:** worth it for a 140-row, quality-critical tier where each row matters and ~$1.19 all-in is negligible. For scaling to larger builds, cut orphan waste (avoid speculative multi-edit combinations before accepted steps), reduce hard-op skip bias, and use **Batch API** (50% cheaper; sync path was used here) plus cache reuse. **Keep the rows `llm_generated_pending_audit` / not gold**; for a clean strict subset, **exclude or hand-fix the 11 PARTIAL rows** (11/140 = 7.9% removal/hand-fix for 100% PASS on the remainder).

## 5. Residual P2 caveats and QC P2 notes

**P2 residuals from the independent qualitative audit (none blocking; documented, not fixed):**

- **Severity fields weakly calibrated:** **18** edits have `severity_score` 5 while the qualitative audit classifies the error as MQM major; **27** edits have verifier `severity_score` 5 while the edit itself is scored 4; `severity_score` is largely **op-determined** (ranges map to the op minimum) rather than independently calibrated per edit.
- **Weak/absurd insertions:** a few `plausible_insert` edits are absurd/trivial false inserts (e.g. moon/Mars-style claims) or possibly-true statements; 4/58 `plausible_insert` edits were flagged weak in the audit (rows 52, 59, 60, 90).
- **Over-severe modest edits:** some ±1-year date edits and citation-fragment edits are over-severe/awkward (e.g. rows 64, 116, 136).
- **Taxonomy overlap:** `mask_infill` overlaps `num_swap`/`unit_substitution` — **14** digit-containing `mask_infill` edits.
- **Duplication:** **9 duplicate edits across 16 rows** (repeated edits/combinations within the generated set).
- **Internal contradictions / stale conversions:** rows **92, 120, 135, 86, 90, 122, 97** contain stale conversions or internal contradictions (conversion-parenthetical mismatches, conflicting clauses).
- **Op/language scarcity:** `omit_ne`/`unit_substitution` scarce (27/19 edits; 90.2%/93.4% skip rates); **ja 0 heavy rows**, **es 1 `num_swap` edit**; small per-lang/per-op cells are descriptive only.

**QC P2 notes (from independent read-only QC of commit `a03615e` + artifacts; both documented, neither triggered in this run):**

- **`BudgetGuard` fails open for unpriced models:** a price-table miss returns 0.0 cost bound, so a call for an unpriced model would not be cost-guarded. **Not triggered here:** `gpt-6-luna` is priced and the $3.00 cap was genuinely enforced (`denied_calls=0`; 0 unpriced calls; spent $0.99641425). Should be made fail-closed/documented in a future change.
- **Resume accounting nuance:** live spend from an interrupted, non-checkpointed unit is accumulated only in `budget_state.json` (`spent_usd`) and not in `calls.jsonl`/recorded cost; on a resumed run `budget_state.spent_usd` is the cumulative live spend while recorded cost is the sum over calls. **Not triggered here:** no resume occurred; `spent_usd == recorded_calls_cost_usd == $0.99641425`, `cost_complete=true`.

## 6. Limitations and status

- **Pending audit, not gold:** all 140 new rows are `llm_generated_pending_audit` with requested op/severity labels, deterministic QC, prompt-v2 severity evidence and verifier-v2 acceptance. The independent qualitative audit (all 140 rows / 360 edits) is complete: **PASS 129 / PARTIAL 11 / FAIL 0** (92.1% PASS; 7.9% non-PASS vs old 52.9%; FAIL 2 → 0), with all old systemic classes closed and 11 PARTIAL rows listed in §3.3. This audit is an advisory qualitative review against the v4 rubric, **not human MQM gold annotation**; rows remain pending-audit, judge-v1 metrics are a blind LLM proxy, and the 11 PARTIAL rows should be excluded or hand-fixed for a strict 100%-PASS subset.
- **Judge saturation/noise:** both old and new LLM samples are 100% flagged with ~3.2 judge errors per row; new meaning/major rates are at/near ceiling (100% / 98.57%), so overall mean-penalty differences (+3.39) should be read alongside the qualitative audit, type/severity mix and per-tier/token caveats. Audit PASS rows (13.52) and PARTIAL rows (14.0) have nearly identical mean penalty; judge error mix is 182 major/39 minor (new) vs 124 major/99 minor (old), 0 critical both; new sample has fewer edits (227 vs 273); counterexamples row 73 (under-severity) and row 128 (extra-error noise); sample composition differs old vs new. Single judge pass; no human calibration; same-language SOURCE/TARGET judge may over-flag long documents. Judge proxy is **not gold**.
- **Sampling/power:** evaluation samples 25 sparse, 25 of 40 medium, and all 20 heavy rows (70 total); per-language and per-op cells are small and descriptive only. No per-op significance tests.
- **Changed tier edit ranges:** sparse is [1,2] as in v4, but medium is [3,4] (v4 [3,5]) and heavy is [5,5] (v4 [6,8]); new heavy rows all have exactly 5 edits (old heavy included 6–8). This changes the difficulty/composition comparison for medium/heavy.
- **Generation strictness/yield/cost:** v2 required 3,238 calls / ~60 min / $0.996 to fill 140 rows (no shortfall, no cap stop) vs old v4's recorded 6,526 calls with 6,272 cache hits / $0.0814; strict rejection reduced available ops (unit_substitution 19, omit_ne 27 edits; ja 0 heavy rows) and produced 469+207 orphaned accepted calls (billed and included). The $3.00 cap was not approached; judge cost $0.19698 was well under the $0.75 cap.
- **No rebuild/upload:** deterministic/RTT/BETTER stages were not rerun; old v4 artifacts and old evaluations are byte-unchanged; this experiment view is LLM-only and is not a publishable full triplet dataset. No HF/GitHub upload was performed.
- **Status / verdict:** generation, blind evaluation, exact cost comparison, independent qualitative audit (all 140 rows/360 edits) and QC review of commit `a03615e` are complete. **Verdict: genuinely improved and worth the cost for this 140-row quality tier**, with residual P2 calibration/taxonomy/duplication/judge caveats and two non-triggered QC P2 notes documented in §3.3–§5; rows remain pending-audit/not gold, and the 11 PARTIAL rows should be excluded or hand-fixed for a clean strict subset.
