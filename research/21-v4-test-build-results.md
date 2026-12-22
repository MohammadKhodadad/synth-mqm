# 21 — v4 full build, validations/export and blind evaluations

- Task record: `research/reviews/tasks/v4-test-build-eval.md` **v4-test-build-eval** (2026-12-21/22).
- Config: `configs/triplets-8lang-5docs-v4.json` — sha256 `600376c8ddd74fd99b1edcda6f547b9d7b8b1cb9ecbec6ae6ce15c79266c1bf3` (6,026 B; v1/v2/v3 configs untouched: v1 snapshot `configs/triplets-8lang-5docs-v1.json` sha256 `7ffe95b0cfa3b29e49f5a1efff037bad5abb090cb057493285be324c1781fd44`, v2 `configs/triplets-8lang.json` sha256 `8efe444c2bd636e4d819547145e7684bb5ef0c275d12e0157f508242332140d5` (no separate v2 config file), v3 snapshot sha256 `a07b5a422b853f0a64bd08d224c611e1c5a2eb7ef590f728541ef0589e2c8848`).
- Dataset: `data/datasets/triplets-8lang-5docs-v4/` (40 docs, **2,290 candidates**, **210 triplets**, `created_utc 2026-12-22T06:58:32Z`, manifest `elapsed_sec 2343.5`).
- Export: `data/exports/triplets-8lang-5docs-v4.zip` — **100,882,917 B**, sha256 `0d87dfbd906e1504dca7cc85850ff141030dd9985e31ac09ac883139931becce`; sidecar `data/exports/triplets-8lang-5docs-v4.zip.sha256` (`0d87dfbd…  triplets-8lang-5docs-v4.zip`); 16/16 entries byte-identical to the dataset folder, CRC clean. **No HF upload or staging was performed.**
- Evaluations (all live sync OpenAI `gpt-6-luna` / reasoning `low`, blind `judge-v1`):
  - full triplet + direct: `data/evaluations/triplets-8lang-5docs-v4/` — **$0.57561546**
  - all-RTT direct type evaluation: `data/evaluations/triplets-8lang-5docs-v4-rtt-types/` — **$0.16691260**
  - perturbation-tier candidate evaluation: `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/` — **$0.35891927**
- Total recorded live spend for this task: build **$0.0814308** + evaluations **$1.10144733** = **$1.18287813** (artifact-recorded costs; earlier failed/retried build attempts and the Dec-20 live improve re-calls noted in §2/§7 incurred extra unrecorded API spend). No Batch API was used.
- **Gold vs pending-audit:** only the 1,900 deterministic `perturbed` rows are `gold_by_construction`. `llm_perturbed` (140, label `llm_generated_pending_audit`), `rtt_perturbed` (175, label `rtt_generated_pending_audit`) are **pending audit and never gold**; human/anchor/BETTER rows carry no constructed gold MQM labels/scores. Gold-only metrics and pending-audit metrics are reported separately where applicable, but **several overall/breakdown tables mix gold and pending-audit groups** (some are marked in their headings, e.g. the overall triplet table mixes 166 gold + 44 pending negatives and the §5.3 overall table mixes gold rule-based + pending LLM rows, while other breakdowns mix groups without a heading qualifier, e.g. §5.1 By source role, By positive tier, By source role × positive tier, By direction, By negative complexity, By injected error count, By anchor and §5.3 By perturbation tier, By injected error count, By language; §5.2 RTT has only pending rows).

## 1. Config snapshot and implementation changes

`configs/triplets-8lang-5docs-v4.json` is derived from v3 (`configs/triplets-8lang-5docs-v3.json`, untouched) with unchanged languages `[en, fr, de, pt, es, zh, ja, ru]`, seed `13`, 5-title Wikipedia acquisition (Marginal cost, Timothy Snyder, Mount Everest, Poetry, Vaccine), sync OpenAI `gpt-6-luna`/low/concurrency 6 and seed 13 throughout:

- `multi_perturbation`: enabled, `ne_swap_policy="strict_v1"`, `text_policy="strict_v1"`, 14 ops, `strength_tiers`: `sparse` errors [1,2] count 1000; `medium` errors [3,5] count 600 `distinct_sentences=true`; `heavy` errors [6,8] count 300 `distinct_sentences=true`.
- `llm_perturbation`: enabled, `base_tier="better"`, 21 ops, seed 13, `verify=true`, `strength_tiers`: `sparse` edits [1,2] count 80; `medium` [3,5] count 40; `heavy` [6,8] count 20.
- `rtt_perturbation`: enabled, `base_tier="better"`, local Argos provider, `selection`: `distinct_paragraphs=true`, `risk_aware=true`, `min_sentences=1`, `max_sentences=10`, density tiers `light` fraction [0.02,0.05] count 1, `medium` [0.05,0.10] count 1, `heavy` [0.10,0.20] count 1 (**P=3 paired plans/doc**), seed 13; types `single` (`single_round`, count 3, pivots [en,fr]), `multi_hop` (hops [3,4], pivots [en,fr,de,pt,es,zh,ja,ru]), `low_resource` (count 3, hops [1], pivots [hi,sw,bn,id]); `max_attempts_per_row=24`, Levenshtein ratio 0.01–0.35, word-length ratio 0.6–1.7, seed 13.
- `triplets`: `source_roles=[human,better]`, `positive_tiers=[human,better]`, `exclude_noop_better=true`, `pairs_per_anchor=4`, `negatives_per_positive=3`, `multi_negatives_per_positive=1`, `rtt_negatives_per_positive=1`, 14 negative ops.
- `evaluation`: `sample_triplets=null`, `sample_direct_pairs=null`, `sample_seed=13`, `stratify_by=[source_role, positive_tier, negative_complexity, target_lang, perturbation_tier, rtt_type, rtt_density_tier]`.

Code/config changes in this task (all uncommitted before the final commit):

- `synth_mqm/build_progress.py` + `synth_mqm/cli.py` + `synth_mqm/triplets.py`: build-wide `BuildProgress` JSONL + flushed console heartbeat ticker (default 10 s; `--progress-file`, `--progress-tick-seconds`) and content-keyed atomic `StageCheckpoint` per deterministic/LLM per-n unit (`--checkpoint-dir`, `--no-checkpoint`); deterministic and LLM tier stages reuse saved units and merge their rows/stats/calls identically to a fresh build; BETTER has no `StageCheckpoint` and replays from the persistent LLM response cache; RTT rows are recomputed from the deterministic selection plan reusing the persistent Argos translation cache `data/cache/rtt/`.
- `synth_mqm/rtt_perturb.py`: bounded local Argos model cache (LRU eviction cap of 8 direct CTranslate2 packages, lazy reload, one-time full model release + GC + retry) to fix the `bad allocation` commit-limit failure reached after all 22 directions loaded.
- `synth_mqm/evaluate_perturbation_tiers.py` + `scripts/evaluate_perturbation_tiers.py` + `tests/test_evaluate_perturbation_tiers.py`: new offline-testable blind candidate-level evaluator (same-language SOURCE=`base_text` vs TARGET=`candidate_text` using unchanged `judge-v1` prompts; stratified up to 25 rows per `(negative_family, perturbation_tier)`, cap 150; cache/replay/budget/failure guards; `summary.json`, `usage.json`, `judge_calls.jsonl`, `summary_tables.md`, `results/perturbation_tiers.jsonl`; explicit gold-vs-pending separation).
- `scripts/validate_triplets.py` **performance + exactness fix** (needed to run v4 validation): `_check_text_policy_strict` used full-document char-level `difflib.SequenceMatcher(autojunk=False)` in `_diff_changed`/`_sim` (4–99 s per deterministic row), while a later token-level `autojunk=True` speedup was too coarse: on long multi-error rows popular tokens became junk, changed blocks ballooned to include unchanged words and wrongly grounded tampered strict_v1 metadata (`word_drop.removed_text`). The fixed `_diff_changed` trims the common token prefix/suffix, aligns long spans by content-defined chunking (CDC) over tokens, and runs exact `autojunk=False` token diff only on bounded changed blocks; `_sim` keeps the character-weighted token matching ratio for long-document similarity. New long-document (>200-token, multi-error) `word_drop` metadata-tamper regression tests reject unchanged-word tampering that the old `autojunk=True` diff accepted; all 1,900 valid v4 rule rows still pass strict checks (0 errors) and the full validator passes v4/v1/v2. Details/results in §4 and §7.
- `tests/test_build_progress_checkpoint.py`, `tests/test_rtt_perturbation.py` (LRU tests), `tests/test_evaluate_perturbation_tiers.py`, `tests/test_deterministic_text_policy.py` (existing tamper coverage).

## 2. Build history, runtime, checkpoints and cost

**History (from progress JSONL / task record):** attempts 1–5 failed/were interrupted before any full dataset write (attempt 1 `bad allocation` on RTT; attempt 2 killed; attempt 3 `bad allocation` → LRU fix; attempts 4–5 externally terminated; no dataset). Attempt 6 (pid 19880, 2026-12-21T22:36:28Z → 2026-12-22T02:47:27Z) ran with checkpoints enabled, saved all 16 deterministic/LLM unit checkpoints, finished deterministic (1,900) and LLM (140) rows, and reached RTT 98/360 (27.22%) before an Argos `bad allocation` provider error (`ru->de`, doc `en:mount-everest:ja`). Attempt 7 (pid 24716, **2026-12-22T03:15:32Z → killed 2026-12-22T05:28:54Z**) hit all 16 saved deterministic/LLM checkpoints (no new checkpoint writes) and reached RTT 166/360 (46.11%) before cancellation, reusing the persisted RTT translation cache.

**Resume (attempt 8, this task):** exact command

```powershell
$env:PYTHONIOENCODING='utf-8'; uv run --env-file .env --with argostranslate synth-mqm build-triplets `
  --config configs/triplets-8lang-5docs-v4.json --backend openai --model gpt-6-luna `
  --reasoning-effort low --concurrency 6
```

- Started `2026-12-22T06:19:26Z`, exited `0` at `06:58:38Z`; **wall clock 2,352.2 s (39.2 min)** including `uv` startup; manifest `elapsed_sec=2343.5`; build stage done at `2348.0 s`.
- Same build key `f148ad1ab687903ad6d0847ed6410eb81ced57478edd84c02ef3c322759abe0d`; checkpoint dir `data/cache/v4_build/f148ad1ab687903ad6d0847ed6410eb81ced57478edd84c02ef3c322759abe0d/{deterministic-53c9e9b245b7eab2,llm_strength-ca4694b8df5ac7ad}` (8 + 8 unit JSON files).
- Stage timings on resume (from `v4_build_attempt8.log` / progress JSONL): acquisition 0.3 s; BETTER cached replay ~744.7 s (progress elapsed 1.48 → 746.22 s; 35/35 cached, 0 new failures; replayed from the LLM response cache, no StageCheckpoint); deterministic checkpoint replay 1.1 s (1,900 rows, 0 shortfall); LLM checkpoint replay 0.6 s (140 rows, 0 shortfall); RTT resume `757.6 → 2340.9 s` (**1,583.2 s**, replaying docs 1–36 from cache then generating docs 37–40, 166→175 rows); sampling + write `2340.9 → 2348.0 s` (7.1 s).
- Progress observability: `data/cache/v4_build_progress.jsonl` (4,013 lines total across attempts; live flushed 10 s ticker + per-unit + per-leg events); attempt 8 log `C:\Users\khoda\AppData\Local\Temp\opencode\v4_build_attempt8.log` (unbuffered; timing file `v4_build_attempt8_timing.txt`). No new log leaks; `.env` stays git-ignored and is never printed.
- RTT translation cache: `data/cache/rtt/` **15,038 files** after the build (14,164 before attempt 8; 874 cache misses in attempt 8, 10,256 memory hits).

**Build cost/usage (artifact `manifest.json` / `usage.json`; sync Chat Completions, no Batch, price table 2026-12-16):**

| item | value |
|---|---|
| backend / model / provider | openai / gpt-6-luna / openai (reasoning low; `batch=false`, `batch_ids=[]`, `batch_requests=0`) |
| requests / accepted / skipped / rejected / cached hits | 6,561 / 2,558 / 3,327 / 676 / 6,307 |
| input tokens (cached / cache-write) | 262,723 (0 / 0) |
| output tokens (reasoning) | 110,317 (83,850) |
| total tokens | 373,040 |
| cost USD (`cost_complete=true`, `unpriced_calls=0`) | **0.0814308** |
| improve stage | 35 requests, 35 accepted, all cached, cost $0 |
| `llm_perturb` calls | 4,952 requests (1,574 accepted incl. 1,156 orphaned accepted calls, 3,327 skipped, 51 rejected), 324,690 tokens, **$0.072439** |
| `llm_perturb_verify` calls | 1,574 requests (949 accepted incl. 531 orphaned accepted calls, 625 rejected), 48,350 tokens, **$0.0089918** |
| RTT (local Argos) | $0.0 (no API calls) |

Only 254 calls (194 `llm_perturb` + 60 `llm_perturb_verify`) carry nonzero tokens/cost in the artifact ledger; the remaining calls are cache hits / checkpoint-replayed call records with zero recorded usage. Earlier failed/retried attempts also made live API calls that are **not** part of the final dataset manifest spend; the artifact-recorded build cost is $0.0814308.

**BETTER cache-overwrite nuance:** the 5 formerly-no-op BETTER docs were live re-called on Dec 20, 2026 after their zero-edit cached responses failed the new no-op validator; those live calls overwrote the same `improve:*` LLM cache keys, so attempt 8 reports all 35 BETTER rows `cached: true` / $0 improve cost and `usage.json` has `improve` input/output tokens 0. The artifact build cost $0.0814308 therefore **excludes those Dec-20 live improve calls** (unrecorded API spend). No dataset rows/triplets were changed by this nuance.

## 3. Dataset composition and build statistics

Manifest identity: `dataset_type=triplets`, `pipeline_version=0.2.0`, `schema_version=1.0`, `seed=13`, 5 anchors, 40 documents, 2,290 candidates, 210 triplets.

### 3.1 Candidate groups, labels and subsets

| group | rows | docs with items | per-doc min/median/max | kind / label status |
|---|---|---|---|---|
| `positive` | 40 | 40 | 1/1/1 | `human` (5 `anchor_reference` en + 35 `clean_seed_assumed`) |
| `better` | 35 | 35 | 0/1/1 | `better` (non-English only; `agent_claimed_improvement`; 0 no-op) |
| `negative_rule_based` | **1,900** | 40 | 23/51/56 | `perturbed`; **`gold_by_construction`** (only gold rows) |
| `negative_llm` | 140 | 38 | 0/3/8 | `llm_perturbed`; `llm_generated_pending_audit` (not gold) |
| `negative_rtt` | 175 | 35 | 0/5/8 | `rtt_perturbed`; `rtt_generated_pending_audit` (not gold; no typed errors/scores) |

- By language: en 187, fr 326, de 313, pt 319, es 311, zh 263, ja 263, ru 308.
- By anchor: marginal-cost 436, timothy-snyder 448, mount-everest 467, poetry 468, vaccine 471.
- Negative base tiers: rule-based human 1,007 / better 893; LLM human 20 / better 120; RTT human 31 / better 144 (all negatives human 1,058 / better 1,157).
- Better: 35/35 expected non-English docs accepted (fr/de/pt/es/zh/ja/ru 5 each), 0 rejected, 0 `no_op_better_rejected`, 0 English BETTER rows.

### 3.2 Deterministic strength tiers (`perturbed`, gold_by_construction)

| tier | errors range | distinct_sentences | requested | generated | shortfall | attempts (all n) | by n (requested=generated) |
|---|---|---|---|---|---|---|---|
| sparse | [1,2] | false | 1,000 | 1,000 | 0 | 2,035 | n=1 500, n=2 500 (attempts 1,050 / 985) |
| medium | [3,5] | true | 600 | 600 | 0 | 23,114 | n=3 200, n=4 200, n=5 200 (691 / 4,004 / 18,419) |
| heavy | [6,8] | true | 300 | 300 | 0 | 209,862 | n=6 100, n=7 100, n=8 100 (46,809 / 73,517 / 89,536) |
| **total** | | | **1,900** | **1,900** | **0** | **235,011** | 500 single (n=1) + 1,400 multi |

Skip counts across generation: `skipped_unavailable` 143,438; `conflict_overlap` 67,736; `skipped_non_prose` 13,650; `not_distinct_sentences` 5,661; `overlap_after_mapping` 2,222. Ops across all 1,900 rows (multi-error rows count each op): punct_delete 527, sentence_duplicate 566, sentence_delete 514, unrelated_insert 499, num_swap 494, char_typo 472, span_repeat 413, word_drop 409, case_error 397, punct_add 380, parenthetical_delete 353, word_swap 345, ne_swap 329, sentence_truncate 302. All rows carry `provenance.selection="strength_tiers"`, `provenance.ne_swap_policy="strict_v1"` (where ne_swap present), `provenance.text_policy="strict_v1"`.

### 3.3 LLM strength tiers (`llm_perturbed`, pending audit, NOT gold)

| tier | edits range | requested | generated | shortfall | attempts | verify attempts | by n (req=gen) |
|---|---|---|---|---|---|---|---|
| sparse | [1,2] | 80 | 80 | 0 | 783 | 237 | n=1 40, n=2 40 |
| medium | [3,5] | 40 | 40 | 0 | 1,618 | 520 | n=3 14, n=4 13, n=5 13 |
| heavy | [6,8] | 20 | 20 | 0 | 2,551 | 817 | n=6 7, n=7 7, n=8 6 |
| **total** | | **140** | **140** | **0** | **4,952** | **1,574** | 40 single + 100 multi |

Base rows: 40 eligible bases (better 120 rows, human 20 rows; 38 docs). `orphaned_accepted_calls=1,156` (accepted intermediate edits later superseded/unused) and verify `531`; failure log `failures.jsonl` has 4,003 records: `llm_perturb` 3,327 skipped + 51 rejected; `llm_perturb_verify` 625 rejected (`verifier_invalid`, `rejected`). Orphan accounting from `manifest.negatives.llm_perturbation.call_summary` + `usage.json`: 1,156 generation + 531 verification = **1,687 orphaned accepted calls**, **$0.0168697** (~**20.7%** of the $0.0814308 artifact-recorded build cost; 79 nonzero-cost calls). All **418/418** accepted row edits have `verifier.valid=true` with an **empty `reason` string** (verifier rationales are not persisted). LLM rows are pending audit with no gold labels.

### 3.4 RTT selection negatives (`rtt_perturbed`, pending audit, NOT gold)

- Requested **360** = 40 docs × 9 rows (P=3 paired plans × 3 enabled types); generated **175** (**48.61%**); shortfall **185**; docs covered 35/40 (docs with 0 RTT rows: `en:marginal-cost:ja`, `en:mount-everest:zh`, `en:mount-everest:ja`, `en:poetry:zh`, `en:poetry:ja`); attempts 3,732; Argos translation cache hits/misses 10,256 / 874; cost $0.0; manifest `model_versions` has **114 direction keys** (92 composite + 22 direct) mapping to **97 distinct descriptor strings**; generated rows reference **93 distinct direction/version pairs** (all 93 present in manifest; 21 manifest entries unused).
- Skip reasons: `levenshtein_ratio_out_of_range` 2,523; `row_abandoned_shortfall` 255; `noop` 23; `word_length_ratio_out_of_range` 7; `duplicate_text` 3; `script_or_length_check_failed` 2. No thresholds were loosened.

| by type | requested | generated | shortfall | yield | attempts | segments generated | by density (light/medium/heavy) | by hops |
|---|---|---|---|---|---|---|---|---|
| single_round | 120 | 90 | 30 | 75.00% | 992 | 507 | 34 / 31 / 25 | 1: 90 |
| multi_hop | 120 | 24 | 96 | 20.00% | 1,482 | 78 | 16 / 6 / 2 | 3: 17, 4: 7 |
| low_resource | 120 | 61 | 59 | 50.83% | 1,258 | 334 | 23 / 23 / 15 | 1: 61 |
| **all** | **360** | **175** | **185** | **48.61%** | **3,732** | **919** | **73 / 60 / 42** | 1: 151, 3: 17, 4: 7 |

| density tier | requested | generated | shortfall | yield | segments generated |
|---|---|---|---|---|---|
| light | 120 | 73 | 47 | 60.83% | 254 |
| medium | 120 | 60 | 60 | 50.00% | 345 |
| heavy | 120 | 42 | 78 | 35.00% | 320 |

Segment-count distribution (generated rows): 1: 39, 2: 20, 3: 20, 4: 15, 5: 9, 6: 4, 7: 6, 8: 4, 9: 3, 10: 55 (919 segments total). `plan_pairing`: 120 plans = 19 complete (all 3 types), 74 partial, 27 missing; exact full-plan coverage 0.158333; per-type plan coverage single_round 90/120 (0.75), low_resource 61/120 (0.508), multi_hop 24/120 (0.2). By language: de 18, en 31, es 29, fr 33, ja 2, pt 30, ru 25, zh 7. By base tier: better 144, human 31. By pivot (first/primary): fr 50, en 49, hi 23, id 20, sw 16, pt 4, ja 3, zh 3, bn 2, de 1, es 2, ru 2 (full `pivot_chain` histogram in manifest `by_pivot_chain`: **30 distinct chains = 6 single-pivot chains** `fr` 45, `en` 45, `hi` 23, `id` 20, `sw` 16, `bn` 2 (151 rows) **+ 24 multi-hop chains** (24 rows, each count 1; total 175)).

### 3.5 Triplets (210; sampled from 20 pairs: 4 per anchor, 0 skipped combos)

| field | distribution |
|---|---|
| anchors | 42 triplets per anchor (5 anchors) |
| source_role | anchor 12, better 99, human 99 |
| positive_tier | human 114, better 96 |
| negative_group | negative_rule_based 166 (**gold**), negative_llm 9 (pending), negative_rtt 35 (pending) |
| negative_complexity | single 105, multi 70, rtt 35 |
| perturbation_tier (top-level) | sparse 133, medium 27, heavy 15, none/RTT 35 |
| injected error count (non-RTT) | 1: 105, 2: 28, 3: 9, 4: 11, 5: 7, 6: 3, 7: 3, 8: 9 |
| negative_group × tier | rule_based: sparse 126 / medium 26 / heavy 14; llm: sparse 7 / medium 1 / heavy 1; rtt: 35 (own density tiers) |
| RTT triplets (35) | type single_round 17 / multi_hop 3 / low_resource 15; density light 16 / medium 13 / heavy 6; hops 1: 32, 3: 3; segments 1: 9, 2: 6, 3: 5, 5: 3, 6: 2, 8: 1, 10: 9; pivot_chain fr 9, en 8, id 7, hi 5, sw 3, pt→en→ja 1, fr→es→de 1, en→fr→es 1 |
| source settings | source_lang: de 24, en 12, es 24, fr 36, ja 18, pt 36, ru 30, zh 30; target_lang: de 24, en 18, es 36, fr 36, ja 24, pt 24, ru 18, zh 30 |
| quota_fallbacks | `single_filling_rtt_quota` 35; all other fallbacks 0 |

Payload exclusivity in `triplets.jsonl`: 166 rows carry `gold_negative` only, 9 carry `llm_negative` only, 35 carry `rtt_negative` only; no `gold_positive` field exists anywhere. Triplets with pending-audit negatives (**44 = 9 LLM + 35 RTT**) never carry `gold_negative`.

## 4. Validation, export, hashes and tests

- `uv run pytest -q` → **191 passed in 274.56 s (4:34)** at the v4-test-build-eval commit; after `v4-audit-integrity-fixes` (3 new regression tests) `uv run pytest -q` → **194 passed in 277.80 s (4:37)**; scoped `ruff check` on touched code/scripts/tests (including `scripts/validate_triplets.py`) → **All checks passed**.
- Validator/export matrix (all 16 runs exit 0, total 846.3 s; plain and `uv run --env-file .env` secret scan; no key material found/printed):
  - `scripts/validate_triplets.py data/datasets/triplets-8lang-5docs-v4` → **OK** (40 documents, 2290 candidates, 210 triplets), plain 192.1 s and `.env` 152.2 s; post-fix revalidation (`v4-audit-integrity-fixes`): plain **153.7 s** and `.env` **152.4 s**, both OK; v1/v2 plain triplet + dataset validators also OK.
  - `scripts/validate_dataset.py data/datasets/triplets-8lang-5docs-v4` → **OK**, plain 148.7 s and `.env` 145.7 s.
  - `validate_triplets.py` v1 plain/env **OK** (3050 candidates, 16.8/16.6 s), v2 plain/env **OK** (3197 candidates, 17.6/17.8 s); staging `hf-triplets-8lang-5docs-v1` plain/env **OK** (16.9/16.5 s), staging `hf-triplets-8lang-5docs-v2` plain/env **OK** (17.6/18.6 s).
  - `validate_dataset.py` v1 plain/env **OK** (17.1/16.6 s), v2 plain/env **OK** (17.6/17.7 s).
- `.env` is ignored (`git check-ignore -v .env` → `.gitignore:21:.env`); no secret found by the env secret scans; v1/v2/v3 datasets, configs, exports, staging and evaluations were not modified.
- Export verification (independent round-trip): zip 100,882,917 B sha256 `0d87dfbd…becce`; sidecar line matches (`<sha256>  triplets-8lang-5docs-v4.zip`); 16 entries = 10 root files + 6 `subsets/` files, CRC test clean, all 16 entries byte-identical to the folder.

Dataset file hashes (`data/datasets/triplets-8lang-5docs-v4/`):

| file | bytes | sha256 |
|---|---|---|
| anchors.jsonl | 11,235 | `b4bd1d5abc59a01392371c1eab9359632388f1de2f07027ddfeb9002848940a5` |
| candidates.jsonl | 167,842,639 | `04bbebfdf63427c02ed236293704d44cd1fbcd3e9a5bb101f87b812c61997d16` |
| documents.jsonl | 1,387,871 | `69f149efb3191396f7f30eaae16e21f74712b6fd89c5d997545bd4f45036bbee` |
| failures.jsonl | 3,279,080 | `ef01f1441abd11b2afacf503db40f0f45393d19ed0cb3d5f8f0a46bb91db86a8` |
| LICENSE-DATA.md | 1,685 | `47924fefd005a7c73f62eab0fae9e43693047f1c7e7df88f45f34004d79e7901` |
| manifest.json | 8,353,217 | `38b1ea6bad7ffc77abef0e91a642a91b3f734997b2947d4cc6186b5bb75cbf12` |
| reader.html | 1,489,958 | `a5432186ae3492f7ea9d94c651329fbbcfd78be681851e93fcb8cfc0d2696254` |
| REPORT.md | 154,682 | `d5cd1b2ed0bc2c56deae4be7cfe63ff21366f5a9b3477e899f25b7a67e8f37a3` |
| subsets/better.jsonl | 3,466,231 | `2b1f582ed34ee798928b044b7961ff15e69dc42d98336ffdfdfdf0152276b50a` |
| subsets/document_groups.jsonl | 1,557,997 | `ce2b0222917ece6c989ffb385778f43caa860d7011460269ace0036fd4845cd8` |
| subsets/negative_llm.jsonl | 12,597,219 | `da61f4029a91b2345d324ecd5a4351236a5559b3ff3c44a9dce96279ff8188c0` |
| subsets/negative_rtt.jsonl | 14,782,526 | `137048abd45218b7e30ae9466af7a3164e6153e4047f11f3741105baf8863a6a` |
| subsets/negative_rule_based.jsonl | 135,581,972 | `63b33915ba176533a3635fb10b115c8bd709d879cfd47aeef59af5ef375c4826` |
| subsets/positive.jsonl | 1,414,691 | `ecbd70b032e758fce833795b1ccf59de6c85b55b350105df6515fc7b563e4aac` |
| triplets.jsonl | 23,301,471 | `bee00d5a74ba9e284b4266d381e5cd22343d9f515c352edb2465334bac8102dd` |
| usage.json | 7,857,446 | `ce044c6fa3fdbab3f36fd811235754b60ba916c3f03fe17f10bef70cc6ffc671` |

Evaluation artifact hashes:

| artifact | bytes | sha256 |
|---|---|---|
| `data/evaluations/triplets-8lang-5docs-v4/summary.json` | 346,181 | `05bee7cffd19117f3f425937bf49ccf6b658811260d5b12dafc791a88814cf9b` |
| `data/evaluations/triplets-8lang-5docs-v4/usage.json` | 98,449 | `b1294c9c2327bec5ca3be1e645bdc3e51ca2cd4003c127699bd0ce369e97b72c` |
| `data/evaluations/triplets-8lang-5docs-v4/summary_tables.md` | 48,116 | `e25ffd457d9e0514a342610086c4e46c0041f978209643c501d2fe3c20b6d148` |
| `data/evaluations/triplets-8lang-5docs-v4/judge_calls.jsonl` | 140,112 | `103b9a0755fe082a3820e3dfa881b8b6dc6af961de6bc901649b1d546e0300c6` |
| `data/evaluations/triplets-8lang-5docs-v4/results/triplets.jsonl` | 1,764,740 | `929fba10e88b86c6a0a3a3902c5afc4d41fbca8250b34faaae35c90e1dadced2` |
| `data/evaluations/triplets-8lang-5docs-v4/results/direct_human_vs_better.jsonl` | 227,425 | `e033534fadf0417ea744e0f2d4a1ac465c1a6915d919094af9d5264282ef3a11` |
| `data/evaluations/triplets-8lang-5docs-v4-rtt-types/summary.json` | 86,774 | `3efe1d7ede230ff23851858672ced230be55328177e904d50bbb64e2935eabb3` |
| `data/evaluations/triplets-8lang-5docs-v4-rtt-types/usage.json` | 1,940 | `14b62fd839b12aa2fbc14031bacbd64b84fda5e3d0802b4e02831ed39521e83e` |
| `data/evaluations/triplets-8lang-5docs-v4-rtt-types/summary_tables.md` | 17,353 | `0307c1f220048a43e257bd26a8dca8b10c2713749c1fb23be29ed9af870c5e14` |
| `data/evaluations/triplets-8lang-5docs-v4-rtt-types/judge_calls.jsonl` | 460,959 | `d20de18f24d1e8c4cf254362f6fc49852ec255f61896e77b2af09b610c7cec3b` |
| `data/evaluations/triplets-8lang-5docs-v4-rtt-types/results/rtt_rows.jsonl` | 2,602,424 | `5c5bb19a18afaa9656ed41e49a76b55d01e25481f2d0470d4d7204e378a4d4ac` |
| `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/summary.json` | 193,437 | `551b99ed7264f0ed9f84e6f42ab59822bfe211eb5b5d6154913ed412511ca291` |
| `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/usage.json` | 19,228 | `716d3d06b6ecd4f7a6ec949eab4fcd09f478b1ceb1bbe3e0081290b766dff5fa` |
| `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/summary_tables.md` | 30,881 | `2dde35ac78a1100df5a93c4c1fa80e3fe050f6352dd138ab353694ce4c99bd4c` |
| `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/judge_calls.jsonl` | 95,372 | `a0e7add86eb7dcadbb002813d655ce587d2c017419e78f4b0adf47810f6d32a7` |
| `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/results/perturbation_tiers.jsonl` | 11,744,971 | `6f5badcc2dc9939f54a49b62bc39f594f7afc8791d2f195c1db407e7040889cb` |

## 5. Blind evaluations (live `gpt-6-luna` / `low`, unchanged `judge-v1`)

All three evaluations used the existing blind MQM-judge prompt `judge-v1` (system prompt sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`), weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1, CJK-aware word counts, sync OpenAI `gpt-6-luna` reasoning `low`, concurrency 6, `max_attempts=2`, shared content-addressed judge cache `data/cache/judge`. Judge outputs are single-pass LLM proxy scores, not human gold MQM labels.

### 5.1 Full blind triplet + direct human-vs-BETTER evaluation (`data/evaluations/triplets-8lang-5docs-v4/`)

Command:

```powershell
uv run --env-file .env python scripts/evaluate_triplets.py --dataset data/datasets/triplets-8lang-5docs-v4 `
  --config configs/triplets-8lang-5docs-v4.json --backend openai --model gpt-6-luna `
  --reasoning-effort low --concurrency 6 --max-cost-usd 1.0 --out-dir data/evaluations/triplets-8lang-5docs-v4
```

- Generated `2026-12-22T07:15:15Z`. Sampling `sample_triplets=null`, `sample_direct_pairs=null`, seed 13, 7 stratifiers: **all 210/210 triplets** (116 strata, 0 excluded) and **all 35/35 direct docs** (7 strata, 0 excluded) evaluated; subset=false.
- Inputs/usage: 490 judge occurrences (210 triplet positives + 210 triplet negatives + 70 direct) → **346 unique judge inputs** (144 duplicates collapsed; 280 unique triplet inputs, 70 direct, 4 shared); 346 requests, 346 accepted, **0 failed**; 126 cached hits, 220 live requests; input 3,849,915 (cache_write 3,849,255); output 188,785 (reasoning 101,653); total 4,038,700 tokens; **cost $0.57561546** (`cost_complete=true`); budget cap $1.0 not reached (`stopped=false`, 346 executed / 0 unexecuted, 0 failure kinds).

**Overall triplet metrics (210/210 judged; gold AND pending triplets are mixed in this table — separator note below):**

| n | judged | failed | pos wins | ties | pos worse | win% | tie% | worse% | mean pos pen | median pos pen | mean neg pen | median neg pen | mean margin | median margin | mean pos err | mean neg err | pos flagged% | neg detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 210 | 0 | 112 | 19 | 79 | 53.33 | 9.05 | 37.62 | 29.00 | 25.00 | 35.3838 | 26.00 | 6.3838 | 3.00 | 5.6857 | 6.9524 | 100.0 | 100.0 |

**Gold-only vs pending-audit separation for the triplet evaluation (`summary.json` → `triplets.gold_agreement` / `pending_audit_negatives`):**

- **Gold-only (construction gold) negatives = 166 triplets (`negative_rule_based`).** Judge flagged all 166 (detection 100%); mean construction-gold penalty 10.9681 (median 5.0) vs mean judge penalty 34.088 (median 25.0); mean delta judge−gold +23.1199; ratio judge/gold mean 3.1079; mean judge error count 6.7229 vs mean gold error count 2.1446; severity exact 53.61%, within-one-level 98.80%; Spearman penalty 0.1224. By complexity: multi (65): 100% detected, Spearman 0.04, mean gold 20.1215 vs judge 37.48 (+17.3585), exact 60.0% / within-1 100%; single (101): 100% detected, Spearman 0.04, mean gold 5.08 vs judge 31.91 (+26.83), exact 49.50% / within-1 98.02%. By injected error count (gold n / mean gold pen / mean judge pen / Spearman): 1:101/5.08/31.91/0.04; 2:25/10.07/32.60/−0.21; 3:9/11.73/42.12/−0.55; 4:10/20.17/32.41/0.26; 5:7/26.90/67.86/0.39; 6:3/42.13/30.33/0.87; 7:3/35.73/32.67/−1.00; 8:8/40.88/31.75/0.50. (Full per-op gold agreement table is in `summary_tables.md` §"Judge vs construction gold".)
- **Pending-audit negatives = 44 triplets** (9 `llm_generated_pending_audit` `negative_llm` + 35 `rtt_generated_pending_audit` `negative_rtt`), all 44 judged; **excluded from construction-gold agreement** because they have no gold typed MQM labels. In the main triplet table they are the `negative_llm` and `negative_rtt` rows below (pending-audit, not gold).
- Positive rows are assumed-clean/claimed references, not gold: **positive flagged (clean FPR) = 210/210 (100%)** — better 96/96 (mean penalty 32.375, mean errors 6.5); human 114/114 (mean penalty 26.1579, mean errors 5.0).

**Key breakdowns (verbatim metrics from `summary_tables.md`):**

By source role:

| source_role | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | 12 | 12 | 8 | 66.67 | 0 | 4 | 31.25 | 37.92 | 6.67 | 3.50 | 7.25 | 8.58 | 100.00 | 100.00 |
| better | 99 | 99 | 56 | 56.57 | 5 | 38 | 26.58 | 34.50 | 7.92 | 5.00 | 5.24 | 6.85 | 100.00 | 100.00 |
| human | 99 | 99 | 48 | 48.48 | 14 | 37 | 31.15 | 35.96 | 4.81 | 0.00 | 5.94 | 6.86 | 100.00 | 100.00 |

By positive tier:

| positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | 96 | 96 | 46 | 47.92 | 6 | 44 | 32.38 | 35.09 | 2.71 | 0.00 | 6.50 | 7.03 | 100.00 | 100.00 |
| human | 114 | 114 | 66 | 57.89 | 13 | 35 | 26.16 | 35.63 | 9.48 | 5.00 | 5.00 | 6.89 | 100.00 | 100.00 |

By source role × positive tier:

| source_role | positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin |
|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | better | 6 | 6 | 5 | 83.33 | 0 | 1 | 29.50 | 37.17 | 7.67 | 8.50 |
| anchor | human | 6 | 6 | 3 | 50.00 | 0 | 3 | 33.00 | 38.67 | 5.67 | -2.00 |
| better | better | 45 | 45 | 26 | 57.78 | 2 | 17 | 25.80 | 37.07 | 11.27 | 5.00 |
| better | human | 54 | 54 | 30 | 55.56 | 3 | 21 | 27.22 | 32.36 | 5.13 | 5.00 |
| human | better | 45 | 45 | 15 | 33.33 | 4 | 26 | 39.33 | 32.83 | -6.51 | -5.00 |
| human | human | 54 | 54 | 33 | 61.11 | 10 | 11 | 24.33 | 38.58 | 14.24 | 5.00 |

By direction:

| direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | mean_pos_err | mean_neg_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| en->non_en | 12 | 12 | 8 | 66.67 | 0 | 4 | 31.25 | 37.92 | 6.67 | 7.25 | 8.58 |
| non_en->en | 18 | 18 | 11 | 61.11 | 2 | 5 | 24.33 | 42.89 | 18.56 | 5.00 | 8.72 |
| non_en->non_en | 180 | 180 | 93 | 51.67 | 17 | 70 | 29.32 | 34.46 | 5.15 | 5.65 | 6.67 |

By negative group (HF subset; **gold vs pending-audit** separated by group):

| negative_group | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| negative_rule_based | 166 | 166 | 91 | 54.82 | 16 | 59 | 28.58 | 34.09 | 5.50 | 3.50 | 5.57 | 6.72 | **gold_by_construction** |
| negative_llm | 9 | 9 | 3 | 33.33 | 2 | 4 | 28.67 | 37.44 | 8.78 | 0.00 | 5.56 | 7.22 | pending audit (not gold) |
| negative_rtt | 35 | 35 | 18 | 51.43 | 1 | 16 | 31.06 | 41.00 | 9.94 | 5.00 | 6.26 | 7.97 | pending audit (not gold) |

By negative complexity:

| negative_complexity | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 70 | 70 | 40 | 57.14 | 6 | 24 | 29.00 | 37.89 | 8.89 | 5.00 | 5.69 | 7.46 |
| rtt (pending audit) | 35 | 35 | 18 | 51.43 | 1 | 16 | 31.06 | 41.00 | 9.94 | 5.00 | 6.26 | 7.97 |
| single | 105 | 105 | 54 | 51.43 | 12 | 39 | 28.31 | 31.84 | 3.53 | 1.00 | 5.50 | 6.28 |

RTT triplets in this evaluation (all pending audit, NOT gold; n=35):

| rtt_type | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | mean_pos_err | mean_neg_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| low_resource | 15 | 15 | 6 | 40.00 | 1 | 8 | 29.00 | 45.73 | 16.73 | 6.33 | 9.47 |
| multi_hop | 3 | 3 | 1 | 33.33 | 0 | 2 | 55.33 | 58.33 | 3.00 | 10.00 | 11.67 |
| single_round | 17 | 17 | 11 | 64.71 | 0 | 6 | 28.59 | 33.76 | 5.18 | 5.53 | 6.00 |

| rtt_hops | n | pos_win% | mean_neg_pen | mean_margin | | rtt_density_tier | n | pos_win% | mean_neg_pen | mean_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 53.12 | 39.38 | 10.59 | | light | 16 | 68.75 | 56.44 | 25.94 |
| 3 | 3 | 33.33 | 58.33 | 3.00 | | medium | 13 | 30.77 | 28.00 | -6.23 |
| | | | | | | heavy | 6 | 50.00 | 28.00 | 2.33 |

Perturbation strength tiers in the triplet evaluation (rows whose negative carries a tier; **pending audit for LLM rows, gold for rule rows — mixed here**, see candidate-level separation in §5.3):

| perturbation_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heavy | 15 | 15 | 7 | 46.67 | 1 | 7 | 27.47 | 31.20 | 3.73 | 0.00 | 5.33 | 6.13 |
| medium | 27 | 27 | 18 | 66.67 | 2 | 7 | 29.33 | 45.67 | 16.34 | 10.00 | 6.22 | 9.15 |
| sparse | 133 | 133 | 69 | 51.88 | 15 | 49 | 28.56 | 32.29 | 3.72 | 1.00 | 5.47 | 6.33 |

By injected error count (105 single + 61 multi non-RTT; RTT 35 have no typed error count and are excluded):

| n_errors | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 105 | 105 | 54 | 51.43 | 12 | 39 | 28.31 | 31.84 | 3.53 |
| 2 | 28 | 28 | 15 | 53.57 | 3 | 10 | 29.50 | 33.96 | 4.46 |
| 3 | 9 | 9 | 5 | 55.56 | 1 | 3 | 34.00 | 42.12 | 8.12 |
| 4 | 11 | 11 | 7 | 63.64 | 1 | 3 | 26.36 | 34.46 | 8.10 |
| 5 | 7 | 7 | 6 | 85.71 | 0 | 1 | 28.00 | 67.86 | 39.86 |
| 6 | 3 | 3 | 0 | 0.00 | 0 | 3 | 42.33 | 30.33 | -12.00 |
| 7 | 3 | 3 | 2 | 66.67 | 0 | 1 | 21.00 | 32.67 | 11.67 |
| 8 | 9 | 9 | 5 | 55.56 | 1 | 3 | 24.67 | 31.00 | 6.33 |

By target language (all triplets mixed gold/pending):

| target_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin |
|---|---|---|---|---|---|---|---|---|---|
| de | 24 | 24 | 6 | 25.00 | 7 | 11 | 36.75 | 30.04 | -6.71 |
| en | 18 | 18 | 11 | 61.11 | 2 | 5 | 24.33 | 42.89 | 18.56 |
| es | 36 | 36 | 25 | 69.44 | 1 | 10 | 37.00 | 47.98 | 10.97 |
| fr | 36 | 36 | 15 | 41.67 | 2 | 19 | 29.33 | 28.56 | -0.77 |
| ja | 24 | 24 | 12 | 50.00 | 3 | 9 | 21.00 | 27.92 | 6.92 |
| pt | 24 | 24 | 17 | 70.83 | 2 | 5 | 20.75 | 39.38 | 18.63 |
| ru | 18 | 18 | 11 | 61.11 | 0 | 7 | 24.00 | 29.56 | 5.56 |
| zh | 30 | 30 | 15 | 50.00 | 2 | 13 | 31.60 | 34.50 | 2.90 |

By anchor: marginal-cost 25/42 wins (59.52%), timothy-snyder 23/42 (54.76%), mount-everest 29/42 (69.05%), poetry 17/42 (40.48%), vaccine 18/42 (42.86%); full stats in `summary_tables.md`.

Source-role comparison (matched combos; only SOURCE differs human vs BETTER; **14 matched pairs overall**: de 2, es 3, fr 1, ja 1, pt 4, ru 2, zh 1): `summary_tables.md` now displays `n_pairs` correctly (overall 14; P2 `[1:]` slice bug fixed). Overall human_src_win% 57.14, better_src_win% 50.00, both_win 5, human_only 3, better_only 2, neither 4, mean_margin_human_src 8.51, mean_margin_better_src 1.15, mean_diff_better-human −7.36, better_margin_higher 6, human_margin_higher 8, equal 0 (excluded anchor rows 12; unmatched human-only groups 85 / better-only 85).

**Direct human vs BETTER translation quality (SOURCE = English anchor; 35/35 docs):**

| n | judged | mean_human_pen | med_human_pen | mean_better_pen | med_better_pen | mean_delta_b-h | med_delta_b-h | better_wins | ties | better_losses | better_win% | mean_h_err | mean_b_err | identical_text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 35 | 35 | 31.80 | 28.00 | 28.00 | 25.00 | -3.80 | -6.00 | 22 | 1 | 12 | 62.86 | 6.46 | 5.63 | 0 |

- Delta = BETTER penalty − human penalty; negative = BETTER judged better. 22 wins / 1 tie / 12 losses; no identical-text pairs (no-op exclusion effective).
- By language (wins/ties/losses, mean delta): fr 2/0/3 (−0.20), de 3/0/2 (+6.20), pt 4/0/1 (−19.20), es 3/0/2 (+3.20), zh 3/0/2 (−1.40), ja 4/0/1 (−9.00), ru 3/1/1 (−6.20). By anchor: marginal-cost 3/1/3 (−1.70), timothy-snyder 7/0/0 (−12.29), mount-everest 3/0/4 (+5.57), poetry 4/0/3 (+0.70), vaccine 5/0/2 (−11.29).

### 5.2 All-RTT-row direct type/density/hop/segment evaluation (`data/evaluations/triplets-8lang-5docs-v4-rtt-types/`)

Command:

```powershell
uv run --env-file .env python scripts/evaluate_rtt_types.py --dataset data/datasets/triplets-8lang-5docs-v4 `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --max-cost-usd 1.5 --out-dir data/evaluations/triplets-8lang-5docs-v4-rtt-types
```

- Generated `2026-12-22T07:20:30Z`; scope **all generated RTT rows** (175/175), same-language `SOURCE=source_sentence` vs `TARGET=back_translated_sentence`; all are **`rtt_generated_pending_audit` (NOT gold; no typed errors/scores)**. Multi-segment: 919 segment judge occurrences across 175 rows (max 10 segments/row; legacy rows 0).
- Inputs/usage: unique judge inputs **803** (116 duplicates collapsed); 803 requests, 803 accepted, **0 failed**; 16 cached hits, 787 live; input 634,596; output 206,906 (reasoning 135,364); total 841,502 tokens; **cost $0.16691260** (`cost_complete=true`); cap $1.5 not reached (stopped=false, 803 executed / 0 unexecuted, 0 failure kinds).

Overall RTT judge-proxy metrics (pending audit; NOT human gold):

| n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 175 | 175 | 0 | 25.4709 | 18 | 8.1657 | 93.14 | 84 | 90.29 | 83.43 | 2.29 | 6.86 | 22.5486 | 23.4743 | 1.8194 |

By RTT type:

| rtt_type | n | judged | mean_penalty | median | mean_errs | flagged% | major+% | meaning% | major+meaning% | clean% | mean_acc_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single_round | 90 | 90 | 17.3067 | 13.6 | 6.2333 | 92.22 | 77.78 | 86.67 | 77.78 | 7.78 | 14.5111 | 1.4844 |
| multi_hop | 24 | 24 | 23.0167 | 16 | 6.1667 | 91.67 | 83.33 | 91.67 | 83.33 | 8.33 | 21.3333 | 1.35 |
| low_resource | 61 | 61 | 38.482 | 36 | 11.8033 | 95.08 | 93.44 | 95.08 | 91.8 | 4.92 | 34.8852 | 2.4984 |

By hops:

| hops | n | judged | mean_penalty | median | mean_errs | flagged% | major+% | meaning% | major+meaning% | clean% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 151 | 151 | 25.8609 | 19.3 | 8.4834 | 93.38 | 84.11 | 90.07 | 83.44 | 6.62 |
| 3 | 17 | 17 | 23.0824 | 15 | 6.3529 | 88.24 | 82.35 | 88.24 | 82.35 | 11.76 |
| 4 | 7 | 7 | 22.8571 | 21 | 5.7143 | 100 | 85.71 | 100 | 85.71 | 0 |

Type × hops: low_resource/1 n=61 mean 38.482; multi_hop/3 n=17 mean 23.0824 (meaning 88.24%); multi_hop/4 n=7 mean 22.8571 (meaning 100%); single_round/1 n=90 mean 17.3067 (meaning 86.67%).

By density tier:

| density_tier | n | judged | mean_penalty | median | mean_errs | flagged% | major+% | meaning% | major+meaning% | clean% | mean_acc_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| light | 73 | 73 | 18.3644 | 12 | 5.9589 | 90.41 | 75.34 | 86.3 | 73.97 | 9.59 | 16.5616 |
| medium | 60 | 60 | 28.61 | 23.55 | 9.1833 | 93.33 | 90 | 93.33 | 90 | 6.67 | 25.3333 |
| heavy | 42 | 42 | 33.3381 | 28 | 10.5476 | 97.62 | 90.48 | 92.86 | 90.48 | 2.38 | 28.9762 |

By RTT type × density tier (mean penalty, meaning%): single_round light 11.1176/79.41 (n=34), medium 20.0903/93.55 (n=31), heavy 22.272/88 (n=25); multi_hop light 21.2/93.75 (n=16), medium 23.3667/83.33 (n=6), heavy 36.5/100 (n=2); low_resource light 27.1043/91.3 (n=23), medium 41.4609/95.65 (n=23), heavy 51.36/100 (n=15).

By segment count (row-level penalty sums over segments):

| segment_count | n | judged | mean_penalty | median | mean_errs | flagged% | major+% | meaning% | clean% |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 39 | 39 | 5.1051 | 5 | 1.4359 | 71.79 | 51.28 | 66.67 | 28.21 |
| 2 | 20 | 20 | 10.38 | 10.55 | 3.25 | 95 | 75 | 90 | 5 |
| 3 | 20 | 20 | 16.45 | 15.5 | 5.45 | 100 | 90 | 95 | 0 |
| 4 | 15 | 15 | 26.28 | 23 | 7.7333 | 100 | 100 | 100 | 0 |
| 5 | 9 | 9 | 28.4667 | 29 | 9.1111 | 100 | 88.89 | 88.89 | 0 |
| 6 | 4 | 4 | 25.775 | 18.5 | 8 | 100 | 100 | 100 | 0 |
| 7 | 6 | 6 | 26.3667 | 19.55 | 9.3333 | 100 | 100 | 100 | 0 |
| 8 | 4 | 4 | 23.05 | 21.55 | 7.5 | 100 | 100 | 100 | 0 |
| 9 | 3 | 3 | 27.3333 | 28 | 10 | 100 | 100 | 100 | 0 |
| 10 | 55 | 55 | 47.9236 | 50 | 15.5091 | 100 | 98.18 | 100 | 0 |

Segment-level judge summary: n=919, judged 919, failed 0, mean penalty 4.8503, median 5, mean errors 1.555, flagged 76.39%, major+ 54.84%, meaning 68.44%, major+meaning 53.97%, fluency_only 6.42%, clean 23.61%, mean accuracy penalty 4.2938, mean meaning penalty 4.4701, mean fluency penalty 0.3465.

By pivot (first/primary pivot; 12 pivots): fr n=50 mean 18.012 meaning 88%; en n=49 mean 17.1265 meaning 85.71%; hi n=23 mean 40.2826 meaning 95.65%; id n=20 mean 37.745 meaning 90%; sw n=16 mean 40.6875 meaning 100%; pt n=4 mean 22.5; ja n=3 mean 27.6667; zh n=3 mean 5.6667; bn n=2 mean 7.5; de n=1 mean 100.1; es n=2 mean 16.5; ru n=2 mean 23.55. By language: de 18 mean 29.0944; en 31 mean 39.3484; es 29 mean 22.669; fr 33 mean 26.6061; ja 2 mean 6; pt 30 mean 21.9167; ru 25 mean 17.812; zh 7 mean 9.1. By base tier: better n=144 mean 22.4833 meaning 88.89%; human n=31 mean 39.3484 meaning 96.77%.

Exploratory rankings (LLM-judge proxy; pending audit, NOT human gold; lower penalty/meaning-error = less degraded): type mean penalty single_round (17.3067) < multi_hop (23.0167) < low_resource (38.482); meaning-error rate single_round 86.67% < multi_hop 91.67% < low_resource 95.08%; density mean penalty light 18.3644 < medium 28.61 < heavy 33.3381; segment count mean penalty rises from 5.1051 (1 segment) to 47.9236 (10 segments). **Confounding caveat:** row-level penalties are sums over segments, and segment counts vary substantially across types/density tiers (10-segment rows average 47.92 vs 5.11 for 1-segment rows; heavy tier has 27 target-10 rows; 54/175 density labels fall outside nominal tier fractions; 919 segments reuse only 446 unique source keys) — treat them as descriptive, not intrinsic degradation rankings. Full rankings and all pivot/language tables are in `data/evaluations/triplets-8lang-5docs-v4-rtt-types/summary_tables.md`.

### 5.3 Candidate-level perturbation strength evaluation (`data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/`)

Command:

```powershell
uv run --env-file .env python scripts/evaluate_perturbation_tiers.py --dataset data/datasets/triplets-8lang-5docs-v4 `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --max-cost-usd 0.5 --out-dir data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers
```

- Generated `2026-12-22T07:27:06Z`; same-language SOURCE=`base_text` vs TARGET=`candidate_text` using unchanged `judge-v1` (`binary/major/minor/fluency` MQM proxy). Eligible rows 2,040 of 2,290 candidates (1,900 deterministic `perturbed` + 140 LLM `llm_perturbed`); stratified sample **145 selected** (25 per `(negative_family, perturbation_tier)` except `llm:heavy` total 20): `rule_based:sparse/medium/heavy` 25/25/25 of 1,000/600/300; `llm:sparse/medium/heavy` 25/25/20 of 80/40/20 (cap 150, seed 13).
- Inputs/usage: 145 unique judge inputs (0 duplicates; 145 candidates); 145 requests, 145 accepted, **0 failed**; 0 cached hits, 145 live; input 2,670,700; cache_write 2,670,265; output 50,185 (reasoning 21,703); total 2,720,885 tokens; **cost $0.35891927** (`cost_complete=true`); cap $0.5 not reached (stopped=false, 145 executed / 0 unexecuted, 0 failure kinds).

**Gold-vs-pending separation is built into this evaluator** (`by_label_status`): `rule_based` deterministic `perturbed` rows are `gold_by_construction` (75 sampled); `llm` `llm_perturbed` rows are `llm_generated_pending_audit` with no gold labels (70 sampled). Judge scores below are a blind LLM-judge proxy for comparing tiers, **NOT human gold**; never report pending-audit rows as gold.

Overall perturbation-tier judge-proxy metrics (mixed families; see family/label tables for separation):

| n | judged | failed | mean_penalty | median | mean_errs | flagged% | meaning% | meaning_error_rate% | major+% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 145 | 145 | 0 | 10.0731 | 10 | 3.5517 | 100 | 93.1 | 93.1 | 80 | 77.93 | 6.9 | 0 | 8.9034 | 8.9241 | 1.1283 |

By label status (gold vs pending audit):

| label_status | family | n | judged | mean_penalty | median | mean_errs | flagged% | meaning% | major+% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **gold_by_construction** | rule_based | 75 | 75 | 9.984 | 10 | 3.8933 | 100 | 92 | 78.67 | 76 | 8 | 0 | 8.2933 | 8.3067 | 1.6507 |
| **llm_generated_pending_audit** | llm | 70 | 70 | 10.1686 | 10.5 | 3.1857 | 100 | 94.29 | 81.43 | 80 | 5.71 | 0 | 9.5571 | 9.5857 | 0.5686 |

By perturbation tier:

| perturbation_tier | n | judged | mean_penalty | median | mean_errs | flagged% | meaning% | major+% | major+meaning% | fluency_only% | clean% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse | 50 | 50 | 3.728 | 5 | 1.32 | 100 | 82 | 54 | 50 | 18 | 0 |
| medium | 50 | 50 | 10.538 | 11 | 3.52 | 100 | 98 | 88 | 86 | 2 | 0 |
| heavy | 45 | 45 | 16.6067 | 17 | 6.0667 | 100 | 100 | 100 | 100 | 0 | 0 |

By family × perturbation tier (gold vs pending separated):

| family (status) | tier | n | judged | mean_penalty | median | mean_errs | flagged% | meaning% | major+% | major+meaning% | fluency_only% | clean% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_based (**gold_by_construction**) | sparse | 25 | 25 | 3.816 | 5 | 1.4 | 100 | 80 | 52 | 44 | 20 | 0 |
| rule_based (**gold_by_construction**) | medium | 25 | 25 | 8.624 | 10.1 | 3.44 | 100 | 96 | 84 | 84 | 4 | 0 |
| rule_based (**gold_by_construction**) | heavy | 25 | 25 | 17.512 | 17.1 | 6.84 | 100 | 100 | 100 | 100 | 0 | 0 |
| llm (pending audit, not gold) | sparse | 25 | 25 | 3.64 | 5 | 1.24 | 100 | 84 | 56 | 56 | 16 | 0 |
| llm (pending audit, not gold) | medium | 25 | 25 | 12.452 | 11 | 3.6 | 100 | 100 | 92 | 88 | 0 | 0 |
| llm (pending audit, not gold) | heavy | 20 | 20 | 15.475 | 16.5 | 5.1 | 100 | 100 | 100 | 100 | 0 | 0 |

By injected error count (`n_errors`; sampled rows only):

| n_errors | n | judged | mean_penalty | median | mean_errs | flagged% | meaning% | major+% | major+meaning% | fluency_only% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 29 | 29 | 2.7621 | 1 | 1 | 100 | 68.97 | 44.83 | 37.93 | 31.03 |
| 2 | 21 | 21 | 5.0619 | 6 | 1.7619 | 100 | 100 | 66.67 | 66.67 | 0 |
| 3 | 22 | 22 | 7.05 | 6.55 | 2.7727 | 100 | 95.45 | 72.73 | 72.73 | 4.55 |
| 4 | 15 | 15 | 10.8333 | 11.1 | 3.4 | 100 | 100 | 100 | 93.33 | 0 |
| 5 | 13 | 13 | 16.1 | 17 | 4.9231 | 100 | 100 | 100 | 100 | 0 |
| 6 | 13 | 13 | 14.9077 | 17 | 5.3077 | 100 | 100 | 100 | 100 | 0 |
| 7 | 19 | 19 | 16.4421 | 16.2 | 5.9474 | 100 | 100 | 100 | 100 | 0 |
| 8 | 13 | 13 | 18.5462 | 18.1 | 7 | 100 | 100 | 100 | 100 | 0 |

By language: de n=19 mean 12.5895; en n=23 mean 11.2174; es n=17 mean 10.8529; fr n=22 mean 9.1364; ja n=14 mean 6.8714; pt n=12 mean 10.6167; ru n=24 mean 9.5375; zh n=14 mean 8.9571. The full >100-row per-op table (candidate text tuples are mostly unique) is in `data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers/summary_tables.md`; avoid reading per-op rows with n=1–3 as stable estimates.

## 6. Reproduce

```powershell
# build (resume uses data/cache/v4_build checkpoints + data/cache/rtt cache automatically)
$env:PYTHONIOENCODING='utf-8'; uv run --env-file .env --with argostranslate synth-mqm build-triplets `
  --config configs/triplets-8lang-5docs-v4.json --backend openai --model gpt-6-luna `
  --reasoning-effort low --concurrency 6

# validations (plain + secret scan with .env) and regression
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v4
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v4
uv run python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v4
uv run --env-file .env python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v4
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v2
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v2
uv run python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v1
uv run python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v2
uv run --env-file .env python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v2
uv run python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v2
uv run --env-file .env python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v2
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v4

# evaluations
uv run --env-file .env python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v4 `
  --config configs\triplets-8lang-5docs-v4.json --backend openai --model gpt-6-luna `
  --reasoning-effort low --concurrency 6 --max-cost-usd 1.0 --out-dir data\evaluations\triplets-8lang-5docs-v4
uv run --env-file .env python scripts\evaluate_rtt_types.py --dataset data\datasets\triplets-8lang-5docs-v4 `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --max-cost-usd 1.5 `
  --out-dir data\evaluations\triplets-8lang-5docs-v4-rtt-types
uv run --env-file .env python scripts\evaluate_perturbation_tiers.py --dataset data\datasets\triplets-8lang-5docs-v4 `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --max-cost-usd 0.5 `
  --out-dir data\evaluations\triplets-8lang-5docs-v4-perturbation-tiers

uv run pytest -q
```

## 7. Limitations and caveats

- **Gold vs pending audit:** only `gold_by_construction` deterministic `perturbed` rows (1,900 candidates; 166 evaluated triplets; 75 sampled candidate-tier rows) have constructed gold MQM labels/scores; they are synthetic per-error injections, not independent human MQM labels. LLM `llm_perturbed` (140; **44 pending triplets total = 9 LLM + 35 RTT**; the **70 LLM candidate-tier sample = sparse 25 / medium 25 / heavy 20**) and RTT `rtt_perturbed` (175; 35 triplets; full-RTT evaluation) remain `*_pending_audit` with no gold typed errors/scores; their judge metrics must never be reported as gold MQM scores. Human/anchor/BETTER positives are assumed-clean/claimed references with no constructed gold labels.
- **Judge bias/limits:** single blind LLM-judge pass (`judge-v1`, `gpt-6-luna`, reasoning low), same model family as BETTER generation; no repeated sampling/aggregation; whole-document prompts up to ~184k chars in the triplet/direct eval can under-detect localized errors; no segment alignment for long docs. Candidate-tier evaluation uses same-language base vs candidate full text; RTT uses short same-language sentence pairs (919 segments), whose calibration may differ from document judging.
- **Positive clean FPR is 100% / judge saturation:** **210/210 (100%) assumed-clean positives flagged** (mean penalty human 26.16 / better 32.38 in triplets; direct human mean 31.80, BETTER 28.00) and **166/166 (100%) construction-gold negatives detected**; mean judge penalty 34.088 vs construction-gold mean 10.968 (~3.1×), i.e. the judge saturates/over-flags and is not calibrated to gold severity. Wikipedia human translations and claimed BETTER edits contain real/background issues as judged; `flagged` is not a gold error label. Triplet positive win rate 53.33% overall (112/19/79) and direct BETTER win rate 62.86% (22/1/12) are judge-proxy outcomes, not human gold; positive tier `better` wins are lower than `human` positives (47.92% vs 57.89%).
- **Gold agreement is weak in magnitude/rank:** judge penalty is ~3.1× construction-gold mean penalty (mean delta +23.12) and rank correlation is low (Spearman 0.12 overall; −0.55…0.87 by error count; severity exact 53.61%, within-1 98.8%); the judge detects all 166 gold negatives but is not calibrated to construction-gold severity. Construction-gold counts (single n=1, multi n=2..8) are deterministic injections of distinct ops; low correlation partly reflects injected vs judged error-type differences and judge over-flagging background errors.
- **Triplet sampling:** full census of 210 triplets (all selected), but treated as independent samples though they share sources/targets/positives; 35 RTT triplets use `single_filling_rtt_quota` fallback because RTT yield was low; triplet RTT stats are small (e.g., multi_hop n=3, hops 3 n=3). Negative-op table in `summary_tables.md` has many n=1–3 cells — not stable estimates.
- **RTT shortfall/cost:** 175/360 requested (48.61% yield, shortfall 185); yields drop with hops (multi_hop 20%, hops 4 12.5%) and density (heavy 35%, medium 50%, light 60.83%); 5 docs have 0 RTT rows (mostly zh/ja); thresholds were not loosened. Because yield is non-random, RTT type/density/hop comparisons are over selected successful rows only. Argos non-English pairs are composite translations via English (`a->en + en->b`) with recorded composite model descriptors (114 `model_versions` direction keys / 97 distinct descriptor strings; rows reference 93 distinct direction/version pairs), not direct bilingual Argos models; `en`/`fr` pivots dominate the generated rows (90/175 have single pivot en or fr). **Density-clamp caveat:** 54/175 rows fall outside their nominal tier fraction (light 15/73, medium 18/60, heavy 21/42); the 10-sentence cap applies to 55 rows, 47/55 target-10 rows are below 0.10 (e.g. heavy 10/502 = 0.01992), so tier labels are not strictly density-monotone. **Segment reuse caveat:** 919 segment occurrences use only 446 unique `(doc_id, span, source_sentence)` keys (and 803 unique judge inputs), so segment-level rows are not independent and repeated source sentences can dominate aggregates.
- **Build resumption/history:** v4 is the first full dataset built under checkpoint/resume + bounded Argos model cache + strict_v1 text/ne_swap + strength tiers + multi-segment RTT selection; earlier attempts 1–7 failed/were killed (no dataset written then) and their extra API spend is not in the final manifest cost ($0.0814308 artifact-recorded). On attempt 8, BETTER rows were replayed from the persistent LLM response cache (no StageCheckpoint; ~744.7 s duration, progress elapsed 1.48→746.22 s), deterministic/LLM strength-tier rows from the 8+8 saved StageCheckpoint units, and RTT rows from the persistent Argos cache plus docs 37–40 generation (see §2). The 5 formerly-no-op BETTER docs were live re-called Dec-20 and overwrote the same LLM cache keys, so the artifact reports BETTER cached/$0 and excludes those Dec-20 live improve calls (see §2). `data/cache/v4_build/` and `data/cache/rtt/` are git-ignored build caches. `validate_triplets.py` strict_v1 diffing was fixed in `v4-audit-integrity-fixes` from the coarse token-level `autojunk=True` diff to prefix/suffix-trimmed exact token diff with CDC alignment + bounded exact changed-block diff (plus character-weighted token similarity for long docs); it is precise (all 1,900 valid v4 rule rows pass strict checks; all 409 word_drop rows reject unchanged-word metadata tamper) and fast (standalone strict-check pass over all 1,900 rule rows measured 93–132 s across runs vs ~151 s for the prior autojunk version, max ~1.5 s/row; full v4 validator 153.7 s plain / 152.4 s `.env`, both recorded in §4). New long-document (>200-token, multi-error) tamper regression tests in `tests/test_deterministic_text_policy.py` fail the old autojunk code and pass the fixed code.
- **Validator substring-grounding residual (pre-existing; follow-up hardening, not part of the autojunk P1 fix):** in `scripts/validate_triplets.py`, `_ground_removed` accepts `word_drop` metadata retargeted to a substring of the actually removed word because its `_in_segments` / `str.count` grounding (outside `_diff_changed`) matches substrings; e.g. on row `en:timothy-snyder:es:human:multi_15_word_drop+punct_add+sentence_delete+sentence_duplicate+num_swap`, retargeting `"historiador"` → `"historia"` passes strict_v1. This pre-dates and is independent of the autojunk regression; whole unchanged-token `word_drop` tamper is rejected (409/409 rows). Tracked as a follow-up validator hardening item.
- **Evaluator/report caveats:** `evaluate_triplets.py` now makes the zero-edit BETTER limitation bullet conditional on `inputs.direct_identical_text_pairs` (v4 has 0, so the stale "5 accepted BETTER docs claimed 0 edits" bullet is omitted; logs with >0 identical pairs still emit it) and fixes the source-role table column slice (`n_pairs` now displays 14 overall instead of shifting columns; P2). Main v4 `summary.json`/`summary_tables.md` were regenerated offline from existing results with the fixed formatter (no judge calls; `results/*.jsonl`, `usage.json`, `judge_calls.jsonl` byte-identical); hashes above reflect the regenerated files. These are reporting-only P2 fixes; **P1-6 (LLM verifier/selection quality) and P1-7 (broader gold/pending-audit reporting separation) remain open** — see next bullet.
- **Open audit findings (not fixed in this task):** P1-6 (LLM verifier/selection semantic quality: false accepts across op families, 418/418 empty verifier reasons, 1,687 orphan calls/$0.0168697) and P1-7 (gold/pending reporting: several overall tables still mix gold and pending-audit rows; full separation/reporting redesign) remain open for follow-up. Judge over-flagging/saturation (100% positives flagged, 100% gold detected, mean judge 34.088 vs gold 10.968, ~3.1×) also remains a caveat.
- **Deep audit follow-up:** a separate read-only deep audit of v4 was completed under `v4-deep-quality-audit` (findings summarized in the open P1-6/P1-7 caveats above; consolidated `research/22-v4-quality-audit.md` remains a follow-up). No HF staging/upload was requested or performed.
