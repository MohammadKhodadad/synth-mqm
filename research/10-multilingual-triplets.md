# 10 — Multilingual all-to-all triplets (8 languages) + MQM judge evaluation

**Status:** **Phase 1 and Phase 2 complete (per-error-count negatives `counts` + configurable sampled MQM evaluation).** Phase 1: triplet pipeline, offline tests, live 5-document x 8-language dataset, validation, export (§1–§6). Current dataset uses counts mode (`multi_perturbation.counts = {"1": "all", "2": 1000, "3": 500, "4": 250}`, unified 14 ops, seed 13): **2692 perturbed rows = 942 single (n=1 all) + 1000 double + 500 triple + 250 quadruple** (no repetition; canonical op order; zero shortfall) → **2767 candidates**, **140 triplets** = 70 multi (44 n=2 + 15 n=3 + 11 n=4) + 70 single (error counts 1→70, 2→44, 3→15, 4→11). Phase 2: configurable sampled blind MQM-judge evaluation (§7) ran on a deterministic stratified subset of **60/140 triplets and 20/35 direct human-vs-BETTER docs** (`sample_seed=13`, `stratify_by=source_role,positive_tier,negative_complexity,target_lang`; 160 occurrences -> 137 unique judge inputs, 82 cached hits + 55 live calls, 0 failures, cost **$0.16421979**). Headline (sampled): the judge flags errors in **100% of positives and negatives**, so binary detection/FPR are saturated; on raw penalty the positive beats its negative in **28/60 (46.67%)** triplets (ties 5, positive worse 27 = 45.0%; mean margin **-0.465**); **multi-error negatives** (n=31: 41.94% wins, mean margin −1.5774; 17/8/6 by n=2/3/4) and **single-error negatives** (n=29: 51.72%, +0.7241) separate weakly. On the 20 sampled direct human-vs-BETTER docs, **BETTER is judged better on average** (mean penalty 30.405 vs 33.6, paired mean delta −3.195, 9 wins / 3 ties / 8 losses; 3 ties are zero-edit identical docs); no matched human-vs-better source-role pairs survived in this sampled triplet subset (paired n=0), so source-role evidence is unpaired/inconclusive; by positive tier better positives had 53.57% wins (n=28, margin +1.0) vs human positives 40.62% (n=32, −1.7469) in this sample. Judge-vs-gold: overall Spearman −0.0417, severity exact 53.33% / within one level 98.33%; multi gold mean 12.0871 vs single 4.7069. See §7.6 for the explicit answers and §7.4 for all generated tables.

Task record: `research/reviews/tasks/multilingual-triplets-8lang.md`. Dataset: `data/datasets/triplets-8lang-5docs-v1/`; export: `data/exports/triplets-8lang-5docs-v1.zip`.

## 1. Goal and design

The previous pipelines only translated **from English** (`en→target`). This task builds a **language-agnostic triplet pipeline** over eight languages

`["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]`

where **every language can be a triplet source or target** (ordered pairs `s→t`, `s≠t`), and the English anchor is used **only to generate BETTER translations for the other languages**:

| element | rule |
|---|---|
| candidate `human` | one row per anchor × language. English: the anchor article (`role="anchor"`, `label_status="anchor_reference"`). Non-English: the human Wikipedia translation (`role="human"`, `label_status="clean_seed_assumed"`). **No gold MQM annotation/score:** `annotations.errors = []`, `annotations.scores = null` (assumed-clean reference/positive; residual errors may exist). |
| candidate `better` | non-English languages **only**: LLM minimal-edit improvement of the human Wikipedia translation, generated **against the English anchor article** (`improve-v2` edit-only contract; `role="better"`, `label_status="agent_claimed_improvement"`, `annotations.errors=[]`, `annotations.scores=null`, edits + validation + provenance). **Never created for `en`** (enforced in code and in the validator; there is no English better row or English better base). Not gold-scored. |
| candidate `perturbed` (single) | deterministic single-error perturbation of a base row (`base_tier="human"` for all 8 languages, or `base_tier="better"` for non-English languages when a better row exists); `role="perturbed"`, `label_status="gold_by_construction"`, `complexity="single"`, `perturbation_ops=[op]`, `n_injected_errors=1`, one exact gold MQM error + recomputed `score_errors` (constructed gold only on perturbed rows); `record_id="<anchor_id>:<lang>:<base_tier>:neg_<op>"`. |
| candidate `perturbed` (multi, n>=2) | deterministic **n-error negative** configured per error count by `multi_perturbation.counts[n]` (`"all"` or non-negative integer N; unified `multi_perturbation.ops` 14 ops incl. `punct_add`, `seed`): an n-perturbation uses **n distinct ops without repetition** in canonical configured ops order (unordered op-subset combinations, so order-permutation duplicates cannot occur), applied sequentially on the same base row with earlier gold spans mapped through the unchanged prefix/suffix around each edit and conflicting/overlapping attempts rejected. Schema: `complexity="multi"`, `perturbation_ops=[op1..opn]` (canonical order), `n_injected_errors=n`, `perturbation="op1+...+opn"`, `record_id="<anchor_id>:<lang>:<base_tier>:multi_<seq>_<op1+...+opn>"`; gold `errors` has one entry per op in application order with valid non-overlapping final spans, `scores.error_count==n` and `scores.penalty_total==sum(weights)`. `"all"` exhaustively enumerates every n-op subset for every base row; numeric N samples up to N distinct valid rows seeded and round-robin over shuffled bases without replacement (bounded deterministic retries for conflicts; honest shortfall/exhausted when fewer valid rows exist). `0` generates none for that n. At most one row per `(base, op-subset)` and no duplicate final candidate text per base across all n/single rows; per-n attempts/skips/combo/base/op stats are recorded in `manifest.negatives.multi_perturbation.per_n` (aliased at `negatives.per_n`). |
| triplet | one `(source, positive, negative)` record: source role is `anchor` if `s=="en"` else one of the configured `source_roles` (`human`, `better`) filtered by availability; positive tier is `human` if `t=="en"` else one of `positive_tiers` (`human`, `better`) filtered by availability; negative is one of `negatives_per_positive` distinct valid negatives of the **same base tier as the positive** (`negative.base_tier == positive_tier`), chosen deterministically with a triplet-context seed. Per `(source_role, positive_tier)` combo the negative quota is up to `multi_negatives_per_positive` (`1`) multi negatives plus the remainder single negatives, filled from the other pool when one pool is short (fallback counts recorded; combo skipped only if the combined pool is too small). Triplets carry `negative_ops` / `negative_complexity` consistent with `negative_op` / the referenced negative row. |
| `triplet_id` | `"<anchor_id>:<s>><t>:<source_role>><positive_tier>:<negative_suffix>"` where `negative_suffix` is the last `:`-component of the negative record id (`neg_<op>` for single, `multi_<seq>_<op+op>` for multi) — a deterministic function of anchor, `s`, `t`, source role, positive tier and the negative record. |

This lets Phase 2 compare `human` vs `better` both as translation quality against the English anchor and as triplet source roles.

**Why `human` translations are current Wikipedia article revisions (not CX):** CX published-translation dumps only cover a handful of language pairs and lag current Wikipedia; for 8 languages (including zh/ja/ru) the only uniform, attributable human translation of the same source article is the current article revision in each language wiki. The pipeline therefore acquires plain-text Wikipedia extracts via the MediaWiki API and records per-language URL, revision id, revision timestamp and retrieval time for every document and every triplet.

**Per-error-count negatives are the default config.** `multi_perturbation` is `{"enabled": true, "counts": {"1": "all", "2": 1000, "3": 500, "4": 250}, "ops": [14 ops incl. punct_add], "seed": 13}` and `triplets.negative_ops` is unified to the same 14-op list. Counts keys are positive integer strings `"1"`..`"n"` (`n <= len(ops)`); values are `"all"` or non-negative integers (`0` = none). A numeric N is a target count across all bases, not per base; `"all"` has no cap and should be used carefully for large n because of combinatorial growth (`C(14,5)=2002` op subsets per base; default only n=1 is `"all"`). Config validation rejects unknown/duplicate keys, non-canonical keys (`"01"`, `"0"`, non-integers), keys `n > len(ops)`, bad values, duplicate/unknown/excluded ops, and combining `counts` with legacy `count`/`min_errors`/`max_errors` in the same config; duplicate JSON keys are rejected on load. If raw config omits `triplets.negative_ops` in counts mode it is auto-unified to `multi_perturbation.ops`; if specified differently the config is rejected. **Legacy configs** without `counts` (old `count`/`min_errors`/`max_errors`, no `counts`) remain supported: old per-op single pool from `triplets.negative_ops`, plus `count` legacy multi rows with k in `[min_errors, max_errors]` (deprecated; documented in code/report). `enabled=false` in counts mode disables count-driven negative generation entirely; in legacy mode it only disables multi rows (single pool remains). Unit tests call the counts generator directly with config-like dicts, while production validation normalizes keys.

**`untranslated_insert` is excluded** from both single and multi negative pools: it inserts a fragment of the *source* language into the target, which is ill-defined for arbitrary `s→t` pairs (e.g. `zh→ja` or `fr→de`) and would require a source-aware implementation. Config validation rejects it explicitly; the unified live op list has 14 ops (adding `punct_add` to the historical 13).

**Configurable sampled MQM evaluation:** the `evaluation` config block (`sample_triplets`, `sample_direct_pairs`, `sample_seed`, `stratify_by`) lets the blind judge run on a deterministic stratified subset of triplets and direct human-vs-BETTER docs instead of the full set. `scripts/evaluate_triplets.py` accepts `--config PATH` to read the config file's `evaluation` block (otherwise the dataset `manifest.config.evaluation` is used), with CLI overrides `--sample-triplets`, `--sample-direct-pairs` (null/<=0 = all), `--sample-seed` and `--no-stratify`. Selection is stratified round-robin over seeded-shuffled strata (default `source_role`, `positive_tier`, `negative_complexity`, `target_lang`; `target_lang` maps to doc `lang` and `anchor_id` stays `anchor_id` for direct docs), with seeded within-stratum shuffles; only sampled inputs are judged, and summary/usage/tables/results record the sampling metadata plus total/selected/excluded counts and selected IDs. `build_judged_pairs` supports these partial results (verifying result rows against the evaluation sampling selected IDs and dataset keys) and rejects stale/unknown rows or keys.

## 1.1 Optional LLM perturbation tier (single + multi-error; pending audit, NOT gold)

An optional top-level `llm_perturbation` config object adds an LLM-generated negative tier to `build-triplets` (sync `openai` or `replay`; no Batch API):

```json
"llm_perturbation": {
  "enabled": false,
  "counts": {"1": 0, "2": 0},
  "ops": ["negation", "antonym", "hypernym", "gender_pronoun", "tense", "aspect", "case",
          "preposition_article", "pos_shift", "interrogative", "omit_conjunction", "omit_subject",
          "omit_ne", "plausible_insert", "mask_infill", "unit_substitution",
          "terminology_substitution", "modality_change", "lexical_consistency",
          "tense_consistency", "conjunction_substitution"],
  "seed": 13,
  "verify": true
}
```

- **Config semantics/validation:** `enabled` boolean (default false); `verify` boolean (default **true**; validated); `counts` maps canonical positive-integer strings (`"1"`, `"2"`, ..., `n <= len(ops)`) to `"all"` or a non-negative integer (same shape/semantics as deterministic `multi_perturbation.counts`; `enabled=true` requires a non-empty counts object, while disabled builds may omit the block or use zero counts); `ops` is a non-empty unique list of raw `LLM_OPS` keys; `seed` is an integer or null (defaults to `config.seed`). Unknown keys/types/duplicates/unknown ops/`n > len(ops)`/negative or boolean values are rejected with clear errors. The LLM tier is independent of deterministic `multi_perturbation` (both can be enabled/disabled independently).
- **Shared catalogue extension (`synth_mqm/llm_perturb.py`) — MetaDocEval-inspired QC/ops/prompts (Dahan, Bawden & Yvon, EAMT 2026, https://aclanthology.org/2026.eamt-1.19/):** total **21 ops**: the previous 18 (including `unit_substitution`, `terminology_substitution`, `modality_change`) plus the three missing MetaDocEval-style semantic ops `lexical_consistency` (accuracy/terminology, major: replace one occurrence of a repeated content term with a near-synonym to break cross-sentence lexical/terminology consistency, only when the term recurs, skip otherwise), `tense_consistency` (accuracy/mistranslation, major: switch ONE verb to another valid tense form same lemma without added time expressions to create temporal incoherence, skip if no appropriate verb/valid alternation), and `conjunction_substitution` (accuracy/mistranslation, major: replace ONE conjunction/connective with a near-synonym that weakens/distorts the discourse relation, skip if no conjunction); `gender_pronoun` is refined with MetaDocEval PRO anaphoric-pronoun constraints (only genuine anaphoric gendered pronoun/possessive; not impersonal/fixed/expletive or explicit same-sentence antecedent making the change nonsensical; skip if uncertain; single contiguous edit). Every op declares an explicit character-level Levenshtein ratio threshold `max_levenshtein_ratio` (default 0.20; `tense`/`aspect`/`tense_consistency`/`interrogative` 0.30; `plausible_insert`/`mask_infill` 0.35; `omit_subject`/`omit_ne` 0.25) and edit shape. `levenshtein_distance`/`levenshtein_ratio` compute `d_lev(s,s') / max(|s|,|s'|)`; `validate_llm_perturb_payload` enforces the per-op threshold, no-op/line-break/length/bracket rules, difflib single-hunk validation (non-equal opcodes separated only by punctuation/whitespace count as one edit; multiple changed hunks separated by alphanumeric text are rejected), and deterministic op-shape checks (pure insertion 1-5 added words for `plausible_insert`; pure deletion 1-8 removed words for `omit_conjunction`/`omit_subject`/`omit_ne`; non-empty replacement both sides for substitution/morphology ops including `mask_infill` with original/edit span 1-4 words; `negation`/`interrogative` allow insertion/deletion/replacement), returning QC metadata (`similarity`, `levenshtein_ratio`, `max_levenshtein_ratio`, `sentence_words`, `edit_shape`, `qc_checks`). `validate_edited_sentence(orig, edited)` remains backward-compatible with 2 arguments. Prompts: the system prompt is a professional linguist/post-editor contract (edit target sentence only, one minimal contiguous edit, preserve everything else including names/numbers/units unless targeted, grammatical/natural/faithful aside from requested error, JSON only); the user prompt includes an optional deterministic **target-language context window** (up to 2 neighbouring prose sentences each side, marked "context only — do not edit") before the target sentence, explicit operation/QC constraints, and "return skip rather than force an edit" (no valid locus / multiple edits / unnatural). Classic and anchored callers also pass a deterministic context window (they retain legacy replay validation compatibility; MetaDocEval QC + verifier are enforced in the triplet LLM tier). `lang_name` now covers `fr` French, `pt` Portuguese, `es` Spanish, `zh` Chinese, `ja` Japanese and `ru` Russian (plus existing names).
- **Second-pass LLM verifier (triplet tier):** `PERTURB_VERIFY_SCHEMA` (`{"valid": bool, "reason": str}`), `build_perturb_verify_system_prompt`, `build_perturb_verify_user_prompt`, `validate_perturb_verify_payload`; verifier independently checks exactly the requested single edit was made, no unrelated drift, target language/grammar/naturalness maintained, names/numbers/meaning preserved except intended error, no added explanation, valid=false with reason otherwise. When `llm_perturbation.verify` is true (default), each candidate passing deterministic QC must also pass the verifier call before acceptance; invalid/failed verification behaves like a rejected candidate (retry next eligible sentence attempt; no row; failures/logged). When false, no verifier calls and rows record `verified:false`. Verifier calls use `kind="llm_perturb_verify"` and deterministic request id `<gen_rid>:verify`, logged with provider/model/usage/cost (cache/replay supported); per-n stats and manifest distinguish generation vs verification calls/accepted/rejected/skipped/attempts and disclose orphaned accepted calls for both kinds (`orphaned_accepted_calls`/`orphaned_request_ids` and `verify_orphaned_accepted_calls`/`verify_orphaned_request_ids` + call_summary.generation/verification). Triplet LLM rows store `annotations.llm.edits[i].qc` (`similarity`, `levenshtein_ratio`, `threshold`, `checks`), `edits[i].verifier` (`provider`, `model`, `request_id`, `cached`, `valid`, `reason`; null when verify=false), and `annotations.llm.quality_control` (`qc_version="metadoceval-qc-v1"`, `verified`, `verify`, ops/thresholds/edit shapes, prompt/verify versions); manifest `prompt_versions.perturb_verify="perturb-verify-v1"`. The validator replays edits/QC (per-op thresholds, op-shape checks, difflib single-hunk check rejecting multiple disjoint changes, and full `quality_control` field/key enforcement for explicit-verify schema rows) and verifies verifier provenance/validity against accepted `llm_perturb_verify` calls. Legacy prior no-QC LLM rows lacking `qc`/`quality_control`/`verifier` are accepted **only when the `verify` config key is absent**; explicit `verify:false` still requires the new QC/shape metadata (with `verified:false` and verifier null) but no verifier fields/calls.
- **Default config / current dataset unchanged:** `configs/triplets-8lang.json` now contains a visible `llm_perturbation` block **disabled with zero counts, `verify: true`, and the full 21-op catalogue** as available ops. Therefore the default config produces no LLM rows/calls and the existing dataset `data/datasets/triplets-8lang-5docs-v1/` (2767 candidates, 140 triplets) is unchanged and still passes the updated validator; no live rebuild/export/upload was done for this task.
- **Single-error (n=1):** eligible bases are **non-English** target base rows (`human` for all non-English languages + `better` where present); English anchor rows are never LLM-perturbed. Each (base, op) job selects an eligible unique prose-like sentence (10–40 CJK-aware words, `_is_prose_like`, unique in the current text), sends one single-edit request using `build_perturb_system_prompt`/`build_perturb_user_prompt`/`PERTURB_SCHEMA`/`validate_llm_perturb_payload` (`perturb-v1`), splices the validated edited sentence, computes the exact span with `single_edit_region`, takes requested type/severity/weight from `LLM_OPS[op]`, and scores claimed errors with `score_errors(errors, max(1, word_count(final_text)))` (CJK-aware). Row: `candidate_kind="llm_perturbed"`, `role="perturbed"`, `perturbation="llm_<op>"`, `perturbation_ops=["llm_<op>"]`, `n_injected_errors=1`, `complexity="single"`, record id `<anchor>:<lang>:<base_tier>:llm_<op>`.
- **Multi-error (n>=2):** sequential composition of n **distinct** LLM ops in canonical configured ops order on the same base text (unordered op-subset combinations; no repeated op; at most one row per `(base_record_id, op-subset)`; no duplicate `candidate_text` per base across base/deterministic/LLM rows). Each step selects an eligible unique prose-like sentence in the **current** text that does not overlap any existing error span or previously edited sentence, validates the single edit, splices it, maps all previous error spans through the unchanged prefix/suffix, and rejects conflicts/misalignment/overlaps. Final errors stay in ops/application order with valid non-overlapping spans in the final candidate. A step's skipped/rejected call tries the next eligible sentence attempt (bounded deterministic up to 8 or exhausted list); if no edit succeeds the whole `(base, op-subset)` job fails/skips without a row, and the failed combo is consumed (no repeat). Row: `perturbation_ops=["llm_<op1>", ...]`, `n_injected_errors=n`, `complexity="multi"`, `perturbation="+".join(perturbation_ops)`, record id `<anchor>:<lang>:<base_tier>:llm_multi_<seq>_<perturbation>` with deterministic per-base `<seq>`.
- **Labels/schema (NOT gold):** every LLM row has `annotations.label_status="llm_generated_pending_audit"`; error fields carry the requested LLM_OPS category/subcategory/type/severity/weight and exact spans (`removed_text` for deletion spans, `original_span_text` for replacements, neither for pure insertions), with computed `scores` for the claimed errors but **never gold**. `annotations.llm` stores `prompt_version` and ordered replayable `edits` (`op`, `perturbation`, `original_sentence`, `edited_sentence`, `note`, `similarity`, `orig_start`, `orig_end`, `provenance{provider,model,request_id,cached}`). Provenance records `generator` `llm` (single) / `llm_multi`, ops, seed, base tier/id/text info, n, prompt version. The validator independently replays these edits from `base_text` to reproduce `candidate_text`, and checks each step is a valid single-edit payload and final errors/spans/weights/scores/non-overlap match.
- **Generation scheduling and stats:** for each configured n, `"all"` attempts every `(base, op-subset)` combination once (combinatorial and potentially enormous/costly: A × C(len(ops), n) jobs, each costing one or more LLM calls); numeric N samples distinct valid combinations seeded round-robin over shuffled bases/combos without replacement and stops at N accepted rows, recording honest `shortfall`/`exhausted`; `N=0` generates none; `enabled=false` or `--no-llm` makes no rows/calls. `manifest.negatives.llm_perturbation` records `config`, `per_n` (requested/generated/shortfall/exhausted/total and attempted/unattempted combinations/attempts/skip reasons/k-ops-combo distributions/base coverage/per-base counts/pool sizes/by_lang/LLM call counts/orphans), totals, call summary and orphaned accepted call ids; `manifest.config.llm_perturbation`, `manifest.prompt_versions.perturb="perturb-v1"`, and `manifest.label_trust.llm_generated_pending_audit` document the tier. Manifest/report/reader counts include LLM rows (`llm_perturbed_total`, combined `by_perturbation`/`by_complexity`/`by_error_count`, `by_candidate_kind`/`by_label_status`, `by_triplet_negative_kind`); REPORT.md and reader.html display pending-audit warnings and never call LLM labels gold.
- **Calls/failures/orphans:** LLM perturb calls use `kind="llm_perturb"` and unique deterministic request ids encoding base/n/combo/step/op/sentence-attempt/prompt version (`perturb:llm:<base_record_id>:n<n>:<combo>:step<step>:<op>:attempt<attempt>:perturb-v1`). Accepted/skipped/rejected calls are logged via `_log_call`/`_log_rejected_error` with provider/model/usage/cost; skipped/rejected calls appear in `failures.jsonl` with `request_id`/`op`; no-call no-eligible-sentence failures are counted only in manifest skip stats (never as usage failures with a null request id). Accepted calls from a multi row whose later step failed remain billed and are disclosed as `orphaned_accepted_calls`/`orphaned_request_ids`; every edit's `request_id` corresponds to an accepted call. Independent row jobs may use `llm.concurrency` with deterministic aggregation/order; replay runs sequentially; keys are never logged/printed. `--no-llm` skips BETTER and LLM perturbations and records `no_llm` explicitly.
- **Triplets integration:** LLM negative rows join `neg_rows`; the existing selection quota logic (`negatives_per_positive`, `multi_negatives_per_positive`, combined single/multi pools) applies deterministically to the combined deterministic+LLM pools. Triplets referencing an LLM row keep `negative_op`/`negative_ops`/`negative_complexity`/`negative_injected_error_count`, have **no `gold_negative`**, and carry `llm_negative` (`label_status="llm_generated_pending_audit"`, matching row errors/scores/penalty_total/error_count). Deterministic triplets keep `gold_negative` exactly and never contain `llm_negative`/`gold_positive`; there is no `gold_positive` anywhere.
- **Validator & evaluation compatibility:** `scripts/validate_triplets.py` remains backward compatible with the existing no-LLM dataset (absent `llm_perturbation` block accepted) and validates all new config/row/replay/triplet/manifest/usage/cross-kind-uniqueness invariants above, including tamper cases. `synth_mqm/evaluate_triplets.py` evaluates mixed gold+pending datasets without crashing: LLM negatives are labelled `llm_generated_pending_audit` (gold fields null/empty), never `gold_by_construction`; construction-gold judge agreement/groupings use only deterministic `gold_negative` triplets (correct grouping, no zip misalignment); summary/tables report `pending_audit_negatives` / `n_pending_audit_excluded` counts; `build_judged_pairs` still works on mixed datasets. Existing dataset evaluation behavior is unchanged.
- **Offline tests:** `tests/test_llm_perturbation_triplets.py` (9 tests) covers config validation (`verify` bool/default)/catalogue/lang names, direct single+multi generation (`all`/numeric/shortfall/zero/disabled/`--no-llm`), skip/reject/retry/no-sentence/orphan disclosure, MetaDocEval new-op generation + QC, verifier accept/reject-then-retry/invalid-payload/orphans, `verify=false`, replay e2e with both generation+verifier calls + validator + report/reader, and validator tamper cases (QC/verifier/usage/manifest); `tests/test_validators.py` adds 3 tests for Levenshtein thresholds/QC metadata, op-shape checks/skip, and prompts/context/verifier; `tests/test_triplet_eval.py` adds 1 mixed gold/LLM evaluation + judged-pairs export test; classic/anchored legacy replay compatibility remains covered by the existing 106 tests. Full suite passes offline (`replay` or fake backend; no live API calls). Scoped ruff passed on all touched Python files; `scripts/validate_triplets.py` passed plain and with `--env-file .env` on the unchanged existing dataset `data/datasets/triplets-8lang-5docs-v1`.

## 2. Wikimedia acquisition

New module `synth_mqm/wikipages.py`:

1. **Title resolution (English Wikipedia):**
   `https://en.wikipedia.org/w/api.php?action=query&titles=<en title>&prop=langlinks&lllimit=500&redirects=1&format=json&formatversion=2`
   → resolved English title + per-language titles.
2. **Page fetch (each language wiki):**
   `https://<lang>.wikipedia.org/w/api.php?action=query&titles=<lang title>&prop=extracts|revisions&explaintext=1&exsectionformat=plain&rvprop=ids|timestamp&redirects=1&format=json&formatversion=2`
   → plain-text extract + `revid` + revision timestamp.
3. **Politeness / robustness:** shared `RateLimiter` with a minimum interval between requests (config `acquisition.min_interval_sec`, default 2.0 s); HTTP 429 retried with exponential backoff (`backoff_base=5 s`, doubling) that respects `Retry-After` (never sleeps less than the backoff step, capped at 120 s); 5xx and transport errors retried with backoff; descriptive `User-Agent`; failures raise `WikipediaAcquisitionError` with the URL/prop (never an API key).
   During live probing the API **did return HTTP 429** (`3× 429` in the final pre-build probe with a 2.5 s spacing); all were retried successfully with no lost requests.
4. **Raw cache:** per `(lang, title)` under `data/raw/wikipedia_pages/<lang>/<safe-title>-<sha1[:10]>.json` with `retrieved_at`, `lang`, `requested_title`, `resolved_title`, `pageid`, `revision_id`, `revision_timestamp`, `url`, `extract`, `warnings`; langlinks under `data/raw/wikipedia_pages/_langlinks/`. Cache is reused on rerun (no duplicate fetches); `--refresh-pages` forces refetch; `acquisition.fetch_missing=false` fails if a page is not cached (CLI `--fetch-missing` overrides).
5. **Validation / substitution:** every candidate title is validated in all 8 languages: non-empty plain-text extract, revision id + timestamp + URL, no disambiguation/list markers, and `min_words ≤ word_count ≤ max_words` (words = whitespace tokens, with CJK characters counted individually since zh/ja are written without word spaces). A title failing in any language is replaced by the next configured `fallback_titles` entry (recorded in `manifest.acquisition.substitutions` / `rejected`).

### 2.1 Title verification, threshold choice and fallbacks (recorded choice)

All 5 preferred titles and all 6 fallback titles were fetched into the raw cache **before** the live build and verified in all 8 wikis (11 langlinks + 88 cached pages = 88 page fetches; langlinks calls 11). None is missing or disambiguation/list-like in any language. Word-unit counts (`en fr de pt es zh ja ru`):

| title | en | fr | de | pt | es | zh | ja | ru | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Marginal cost** (preferred, Business & economics) | 3008 | 1177 | 1990 | 422 | 1209 | 629 | 1691 | **159** | 159 | 3008 |
| **Timothy Snyder** (preferred, History) | 4551 | 1092 | 2733 | **107** | 799 | 7759 | 1405 | 2642 | 107 | 7759 |
| **Mount Everest** (preferred, Geography & environment) | 14688 | 10653 | 10600 | 15965 | 13106 | 10730 | 16967 | 5791 | 5791 | 16967 |
| **Poetry** (preferred, Literature & writing) | 9257 | 5956 | 3370 | 1186 | 4456 | 9088 | **25239** | 4520 | 1186 | 25239 |
| **Vaccine** (preferred, Medicine & Health) | 7610 | 5461 | 4636 | 3081 | 3621 | 4571 | 10566 | 4075 | 3081 | 10566 |
| Coffee (fallback) | 9084 | 13750 | 11337 | 24868 | 15247 | 9975 | 24501 | 5265 | 5265 | 24868 |
| Marie Curie (fallback) | 7115 | 6963 | 7727 | 6634 | 8363 | 9924 | 25642 | 6828 | 6634 | 25642 |
| William Shakespeare (fallback) | 7279 | 8576 | 6883 | 5089 | 13136 | 12427 | 15251 | 5386 | 5089 | 15251 |
| Malaria (fallback) | 10558 | 15705 | 9040 | 8141 | 7460 | 14161 | 12858 | 5704 | 5704 | 15705 |
| Association football (fallback) | 7797 | 21224 | 8393 | 11948 | 11848 | 12176 | 22742 | 3863 | 3863 | 22742 |
| World War II (fallback) | 12805 | 27969 | 36725 | 12088 | 71675 | 26198 | 202000 | 16759 | 12088 | 202000 |

**Verification outcome:** real Wikipedia article revisions are considerably larger than assumed when the preferred set was proposed (moderate-length expectation): two cells are short stubs (`Marginal cost`/ru = 159 words, 1268 chars; `Timothy Snyder`/pt = 107 words, 679 chars, 3 prose sentences), and several preferred articles exceed 8,000 word units in some languages (`Mount Everest` 10.6k–17.0k in 7 languages; `Poetry` en 9,257, zh 9,088, ja 25,239; `Vaccine` ja 10,566). **Substitution was evaluated and rejected:** every designated fallback is equally or more oversized (all six have a max cell between 15,251 and 202,000 units, and none is uniformly ≤8,000), so substituting would have *increased* document sizes while breaking the 5 requested topics (e.g. no fallback is Business & economics or Geography & environment; World War II is 202,000 ja units). Instead the validation bounds were set to **`min_words=100`, `max_words=26000`** in `configs/triplets-8lang.json`, keeping all 5 preferred titles and 5 distinct topics (Business & economics, History, Geography & environment, Literature & writing, Medicine & Health), with **no substitutions** (`substitutions: []`, `rejected: []` in the manifest). This decision and the per-cell sizes are recorded in `manifest.json` (`acquisition.min_words/max_words`, pages) and `REPORT.md`.

Probe fetch history (all cached under `data/raw/wikipedia_pages/`; the live build itself reused the cache with 0 HTTP requests: 5 langlinks cache hits + 40 page cache hits):
- first pre-build probe (slot 1 + all 6 fallbacks): 7 langlinks + 56 pages = 63 cached fetches;
- `build-triplets --no-llm` precheck added `Timothy Snyder` (1 langlink + 8 pages);
- final pre-build probe for the remaining 3 preferred titles: 30 HTTP requests, **3× HTTP 429 retried**, 3 langlinks + 24 pages fetched, 16 page cache hits + 2 langlink cache hits.

## 3. Implementation

New/changed files:
- `synth_mqm/wikipages.py` — MediaWiki API acquisition, rate limiter/backoff, raw cache, validation/substitution.
- `synth_mqm/triplets.py` — config loading/validation (incl. `multi_perturbation` counts/legacy modes, unified ops, `triplets.multi_negatives_per_positive`, `evaluation`; duplicate JSON keys rejected), reference rows (`human`/`better`), legacy single/multi negative generation, **per-error-count counts-mode generator** (`build_counts_negative_rows`: n=1 single pool all/numeric, n>=2 canonical unordered op-subset composition all/numeric with seeded round-robin without replacement, bounded retries, honest shortfall/exhausted, no repeated `(base, op-subset)` or per-base candidate text), balanced pair sampling, quota/fallback triplet negative selection, staged atomic outputs, `manifest.json`/`usage.json`/`failures.jsonl`/`REPORT.md`/`LICENSE-DATA.md`/`reader.html` (per-n stats in `manifest.negatives.multi_perturbation.per_n`, per-n report/reader table).
- `synth_mqm/improve.py` — `_lang_name` extended with French, Portuguese, Spanish, Chinese, Japanese, Russian (prompts/schema/validator unchanged; still `improve-v2`).
- `synth_mqm/perturb.py` — CJK-aware support without changing behaviour on Latin/Cyrillic texts: sentence splitting also splits on `。！？` (no following space required), `word_count()` counts CJK characters individually, `sentence_start_ok()` accepts uppercase/digit/quotes/CJK, `punct_delete` also removes sentence-final `。`, `ne_swap` entity regex covers Cyrillic uppercase, `_CLAUSE_STARTERS` extended with Russian and more Spanish/Portuguese starters, CJK/Cyrillic junk markers added. Existing 60 tests still pass unchanged.
- `synth_mqm/anchored.py` — `_is_prose_like` uses `sentence_start_ok` (accepts CJK/digit starts; no change for existing datasets).
- `synth_mqm/cli.py` — new `build-triplets` command (sync `openai`/`replay` only; `--no-llm`, `--fetch-missing`, `--refresh-pages`, `--titles`, `--seed`, `--concurrency`, …).
- `scripts/validate_triplets.py` — dedicated triplet validator (single+multi negative schema, per-error semantics, non-overlapping spans, canonical ops order/no repetition in counts mode, no duplicate `(base, op-subset)` or per-base candidate text, triplet negative fields/gold, sampling quota/fallback/counts, per-n manifest stats mode/value/requested/generated/shortfall/exhausted/attempts/skip/distributions/base coverage/`pool_sizes` vs actual rows, legacy multi stats); `scripts/validate_dataset.py` auto-delegates when `manifest.dataset_type == "triplets"`.
- `configs/triplets-8lang.json` — the 8-language 5-anchor config (seed 13, pairs_per_anchor 4, negatives_per_positive 2, unified 14-op `negative_ops` incl. `punct_add`; **`multi_perturbation`**: `enabled=true`, `counts={"1":"all","2":1000,"3":500,"4":250}`, 14 ops, `seed=13`; `multi_negatives_per_positive=1`; `evaluation`: sample_triplets 60/sample_direct_pairs 20/sample_seed 13/4 strata keys; LLM `gpt-6-luna` reasoning `low`, sync `openai`, concurrency 4, improve max output 8000, semantic retries 2).
- `tests/test_triplets.py` — **19 offline tests** (config validation incl. counts/legacy modes, duplicate JSON keys, unified ops, bad keys/values/legacy combinations; sampling determinism/balance; CJK/Russian perturbations; mocked acquisition + cache reuse + substitution + 429 backoff; replay e2e with one rejected language; `--no-llm`; legacy multi-perturbation determinism/schema/stats; negative quota/fallback selection; legacy multi-enabled e2e + validator; counts-mode `all`/numeric/no-repetition/shortfall/exhausted/N=0/disabled determinism tests; counts-mode e2e replay + validator + report/reader; validator positive + legacy/counts tamper cases; deterministic export).
- `synth_mqm/evaluate_triplets.py` + `scripts/evaluate_triplets.py` — evaluation config resolution (`resolve_evaluation_config`/`normalize_evaluation_config`: defaults < manifest < `--config` < CLI overrides), deterministic stratified subset selector (`select_stratified`: seeded within-stratum shuffle + round-robin over seeded-shuffled strata), sampling metadata in summary/usage/tables/results, `by_negative_complexity` + `by_negative_injected_error_count` breakdowns, partial `build_judged_pairs` consistency checks; `scripts/export_judged_pairs.py` reports partial counts.
- `tests/test_triplet_eval.py` — 19 offline tests (blindness/dedupe, config resolution/overrides, stratified selection determinism/coverage, sampled replay metadata/only-sampled judging, full replay metrics, failure/budget guards, source-role comparison, partial judged-pairs export, stale/unknown/missing rejection, CLI sampling flags/config, judged-pairs export full).

Reference rows and BETTER:
- human row per anchor×language: `record_id="<anchor_id>:<lang>:human"`, `candidate_kind="human"`, `base_tier="human"`; en `role="anchor"` / `anchor_reference`; non-en `role="human"` / `clean_seed_assumed`; `annotations={"label_status", "errors": [], "scores": null, "note": ...}` — **no constructed gold MQM score** (positives are assumed-clean references; the blind judge found residual background errors in every language, so a constructed gold score was dropped: zeros would misrepresent them). The note says this explicitly.
- better row for each non-English anchor×language: request id `improve:en2<lang>:<document doc_id>:improve-v2` (same convention as the anchored pipeline); system/user prompts from `improve.py` with source = English anchor text, target = human Wikipedia translation; response validated with `validate_improve_payload` (unique verbatim originals, allowed categories/severities, paragraph breaks preserved, char similarity ≥ 0.75; no-op edits ignored and counted) and row built with `build_improved_row`; `default_text`/`base_text` = human translation; `annotations.errors = []`, `annotations.scores = null` (BETTER is a claimed improvement, not gold); `provenance` carries provider (`improver`), model, request_id, cached flag, prompt_version `improve-v2`, improve_against `en`. Semantic/schema failures after retries are logged as rejected in `failures.jsonl` (with `lang`) and the doc simply gets no better row; triplets that would need that better source/positive are omitted (availability-filtered roles/tiers, combos recorded in `manifest.sampling`). English is skipped before any request is built.
- Execution: synchronous Chat Completions through the existing `OpenAIJSONBackend`/content cache `data/cache/llm` with `ThreadPoolExecutor` concurrency (`llm.concurrency=4`), **no Batch API**; usage/cost computed by the existing backend (`cost_complete`, price table date 2026-12-16). `--backend replay --replay-file` is supported for offline tests; `--no-llm` skips BETTER entirely.

Deterministic negative pool:
- Cross-document sentence/entity pools per language are built over the 5 anchor documents of that language (CJK-aware; same idea as the classic `build_pools`).
- For every base row and every configured op (in config order): `seed_key = "<seed>:<anchor_id>:<lang>:<base_tier>:neg:<op>"`; `apply_perturbation(base_text, op, random.Random(seed_key), ctx)` where `ctx = {source_text: English anchor text, sentence_pool, entity_pool}`. If the op returns `None` it is recorded as `skipped_unavailable`; if it lands on a non-prose/citation/template sentence (`_is_prose_like`), up to 12 derived-seed retries (`"<seed_key>:retry<k>"`) are tried and then recorded as `skipped_non_prose`; duplicate candidate texts are `skipped_duplicate`. Applied negatives are checked for exact span (`candidate_text[span_start:span_end] == span_text`) and gold scores `score_errors([error], max(1, word_count(candidate_text)))`.
- Skips/yields are aggregated in `manifest.negatives.by_lang[lang][tier][op]` (`applied`, `skipped_unavailable`, `skipped_non_prose`, `skipped_duplicate`), pool sizes (`min/median/max`) in `negatives.pool_sizes`, and example skips in `negatives.skipped_examples`. In zh/ja, full-width punctuation and missing word spaces make `sentence_truncate` and (mostly) `parenthetical_delete` unavailable; `word_swap`, `word_drop`, `char_typo`, `case_error`, `span_repeat` apply only to Latin-script tokens/sentences embedded in those articles, while `ne_swap` uses Latin names present in the text; `num_swap`, `punct_delete` (also for `。`), `sentence_delete`, `sentence_duplicate` and `unrelated_insert` work broadly. Every base row still had ≥6 valid distinct negatives in the precheck and in the live dataset.

Per-error-count negative generation (counts mode; default):
- **Group** = base row `(anchor_id, lang, base_tier)` (human for all 8 languages + better for non-English with a better row = 75 bases in the live config). **No repetition** means: n distinct ops in an n-perturbation; each `(base, op-subset)` used at most once; no duplicate final candidate text per base across all n/single rows; unique record ids. Combinations are unordered op subsets applied in canonical `multi_perturbation.ops` order, so permuting ops never creates another row.
- **n=1**: uses the existing single-op perturber and single-row schema (`complexity="single"`, `perturbation_ops=[op]`, `n_injected_errors=1`, `perturbation=op`, `record_id="<anchor>:<lang>:<tier>:neg_<op>"`) over the unified ops list (so `punct_add` is included in the default `"1": "all"` pool). `"all"` emits every valid single-op perturbation per base (unavailable/duplicate skipped); numeric N builds the valid single pool deterministically then samples N rows by seeded round-robin over shuffled bases, recording `discarded_unselected = valid_pool_size - generated`, `shortfall = N - generated` if N exceeds the pool, and `exhausted`.
- **n>=2**: `_compose_multi_perturbation` applies the canonical op subset sequentially to the same base text, maps earlier gold error spans through the unchanged prefix/suffix around each edit, rejects any combo attempt whose earlier error touches the changed region or whose mapped/new spans overlap (`spans_conflict`), and emits the multi-row schema (`complexity="multi"`, `perturbation_ops` canonical, `n_injected_errors=n`, `perturbation="op1+...+opn"`, `record_id="<anchor>:<lang>:<tier>:multi_<seq>_<ops>"`). Each combo is retried with up to `COUNT_COMBO_ATTEMPTS=3` deterministic seeds on conflict/overlap/duplicate outcomes (not on `skipped_unavailable`, which is deterministic per op/text); failed attempts are counted by reason. `"all"` enumerates every op subset (in canonical order) for every base row exhaustively (`shortfall=0`, `exhausted=true`); numeric N samples without replacement using seeded shuffled base order and per-base shuffled op-subset queues, visiting bases round-robin and taking one valid row per base per pass (one target count across all bases, not per base) until N valid rows are produced or all combinations are exhausted; remaining shortfall/exhausted is recorded honestly. `N=0` attempts nothing for that n.
- **Manifest stats**: `manifest.negatives.multi_perturbation` has `mode="counts"`, `enabled`, `config` (normalized counts/ops/seed/enabled), `counts`, `per_n` (aliased at `negatives.per_n`), `multi_pool_sizes` (aggregate n>=2 pool sizes), `total_generated`, `total_generated_single`, `total_generated_multi`, `base_rows_total`. Each `per_n[n]` records `n`, `mode` (`all`/`numeric`), `value`, `requested`, `generated`, `shortfall`, `exhausted`, `total_possible_combinations` (`len(base_rows) * C(len(ops), n)`), `combinations_per_base`, `combinations_attempted` (unique `(base, combo)` attempted), `unattempted_combinations`, `attempts_total` (composition/application calls including retries; invariant `attempts_total == generated + discarded_unselected + sum(skip_counts)`), `skip_counts` by reason, `discarded_unselected`, `valid_pool_size`, `k_distribution`, `ops_distribution`, `ops_combo_counts`, `base_rows_total`, `bases_covered`, per-base `per_base_counts` / `per_base_attempts` / `per_base_combinations_attempted`, per-language/tier `pool_sizes`, `by_lang`, capped `skipped_examples`, and optional `passes_completed`. Top-level `manifest.counts.by_complexity`, `by_error_count`, `by_perturbation` and triplet counts are derived from actual rows. `REPORT.md` and `reader.html` include a per-n table with mode/value, requested/generated/shortfall/exhausted, combinations, attempts, skips, bases covered and op distributions; the legacy report sections remain for legacy-mode configs.

Pair sampling and triplets:
- All ordered pairs `(s,t)`, `s≠t` (8×7 = 56) are enumerated. For each anchor, `pairs_per_anchor` (4) pairs are chosen greedily: prefer source/target not yet used in that anchor, then minimal global source+target usage counts (balanced), ties broken by a shuffled priority from `random.Random(f"{seed}:triplet_pair_sampling")` and language order. With 5 anchors → 20 pairs; each language appears 2–3 times as source and 2–3 times as target across the 5 anchors (5×4 = 20 of 8 languages ⇒ floor 2, ceil 3).
- For each pair: roles/tiers are availability-filtered; for each `(role, tier)` combo a fresh `random.Random(f"{seed}:triplet:{anchor}:{s}:{t}:{role}:{tier}")` shuffles the valid multi-error and single-error pools of the target base tier separately (empty shuffles consume no RNG, so the all-single path is unchanged when multi is disabled), takes up to `multi_negatives_per_positive` multi negatives first and the remainder from single negatives, fills any deficit from the other pool (recorded as `quota_fallbacks`), and skips the combo only if the combined pool has fewer than `negatives_per_positive` rows; triplets requiring a missing better row (rejected doc) are skipped and recorded.
- `triplets.jsonl` rows are self-contained: `triplet_id`, `anchor_id`, `topic`, `source_lang`, `target_lang`, `source_role`, `positive_tier`, `positive_record_id`, `negative_record_id`, `negative_op`, `negative_ops`, `negative_complexity`, `source_record_id`, `source_text`, `positive_text`, `negative_text`, `gold_negative` (penalty_total, error_count, errors, scores), `source_doc_id`/`target_doc_id`, `source_title`/`target_title`, `source_url`/`target_url`, `source_revision_id`/`target_revision_id`.

Validation (`scripts/validate_triplets.py`) checks: required files; manifest hashes/rows/bytes for all 4 jsonl files; unique ids; languages; anchors↔documents↔human rows; en anchor/reference rules and no better for en; **positives (`human`/`better`) must have `annotations.errors == []` and `annotations.scores is None`** (no gold MQM score); **`gold_positive` is forbidden anywhere** (recursive check over manifest/documents/anchors/candidates/triplets); better edit replay/no-op/paragraph/validation/provenance/prompt-version; perturbed **single and multi** schema consistency (`complexity`, `perturbation_ops`, `n_injected_errors`, `perturbation`, record_id pattern), per-error span/type/severity/weight/removed/original semantics, single-op structural replay, non-overlapping gold spans (adjacent non-empty spans allowed; zero-length points may not touch), error count/penalty sum and recomputed scores. **Counts mode** additionally validates the counts config (keys `"1"`..`<=len(ops)`, values `"all"`/non-negative int, no legacy keys combined, `triplets.negative_ops == multi_perturbation.ops`), canonical ops order and no repeated ops within each multi row, row `n` configured/nonzero, **no duplicate `(base, op-subset)` across all perturbed rows and no duplicate candidate text per base** (and candidate text differs from base), and per-n manifest stats against actual rows: `mode`/`value`/`requested`/`generated`/`shortfall`/`exhausted` (shortfall 0 & exhausted true for `all`; `shortfall == max(0, value-generated)` and exhausted true when shortfall>0 for numeric), `total_possible_combinations`/`combinations_per_base`, `attempts_total == generated + discarded_unselected + sum(skip_counts)`, `combinations_attempted`/`unattempted_combinations` (`all` must attempt all combos, discard 0), `valid_pool_size`, `k_distribution`/`ops_distribution`/`ops_combo_counts`, `bases_covered`/per-base counts, attempts and combination attempts, and `pool_sizes`/`by_lang`; alias `negatives.per_n` equality. Triplet refs/texts/role+tier rules/negative base tier/op/`negative_ops`/`negative_complexity`/`gold_negative` present and matching/attribution; sampling pairs/combos (quota/selected/available/fallbacks/complexities/error counts/counts) vs actual; manifest counts/negatives incl. counts/legacy `multi_perturbation` stats/better/llm blocks vs usage calls/failures; batch=false; secret scan with `OPENAI_API_KEY` (never printed). Offline negative tests cover bad refs, en better, `s==t`, wrong `base_tier`, tampered hash, tampered gold, tampered span, missing human row, secret leak, sampling mismatch, human/better row carrying scores/errors, `gold_positive` (top-level and nested), missing `gold_negative`, overlapping multi spans, multi field/error-semantics tampering, triplet negative/gold mismatch, legacy multi manifest tampering, **counts-mode** duplicate `(base, op-subset)`, duplicate per-base candidate text, non-canonical ops order, per-n stats/alias tampering and counts config tampering.

## 4. Live build facts

Command (live, synchronous, no Batch API):

```powershell
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
```

- **Artifact:** `data/datasets/triplets-8lang-5docs-v1/` — current artifact rebuilt `2026-12-18T19:08:07Z` (elapsed `873.06 s` / log `875.5 s`, **0 new API calls**, cost **$0.00000000**, 35/35 BETTER responses from the LLM content cache), pipeline v0.2.0, schema 1.0, seed 13. The dataset history: original live build `2026-12-17T21:08:26Z` (elapsed 1081.7 s, cost $0.10111464); `2026-12-18T07:39:43Z` cached rebuild dropped the zero-score baseline on `human` positives; `2026-12-18T17:39:55Z` added 80 multi-error negatives (legacy count mode); **this build replaces the single count with per-error-count generation** (`counts`: `1: all`, `2: 1000`, `3: 500`, `4: 250`; unified 14-op pool). `documents.jsonl` (1,383,431 B, sha256 `1b02db77…33b1`), `anchors.jsonl` (11,235 B, `b4bd1d5a…40a5`), `usage.json` (17,967 B, `4ac72aeb…07ff`) and `LICENSE-DATA.md` (1,041 B, `4a0bd70c…1537`) are byte-identical to the previous artifact; `candidates.jsonl`, `triplets.jsonl`, `manifest.json`, `REPORT.md` and `reader.html` changed. Cost history: only the original live BETTER run cost money ($0.10111464); all cached rebuilds cost $0.
- **Config:** `languages=["en","fr","de","pt","es","zh","ja","ru"]`, `source_roles=["human","better"]`, `positive_tiers=["human","better"]`, `pairs_per_anchor=4`, `negatives_per_positive=2`, **unified `triplets.negative_ops` = `multi_perturbation.ops` = 14 ops** (`char_typo`, `word_drop`, `word_swap`, `punct_delete`, `punct_add`, `sentence_delete`, `sentence_duplicate`, `sentence_truncate`, `span_repeat`, `num_swap`, `case_error`, `ne_swap`, `parenthetical_delete`, `unrelated_insert`; no `untranslated_insert`); **`multi_perturbation`**: `enabled=true`, `counts={"1":"all","2":1000,"3":500,"4":250}`, 14 ops, `seed=13`; **`triplets.multi_negatives_per_positive=1`**; **`evaluation`**: `sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`; `llm.backend=openai`, `model=gpt-6-luna`, `reasoning_effort=low`, `concurrency=4`, `improve_max_output_tokens=8000`, `max_semantic_retries=2`, acquisition `min_words=100`, `max_words=26000`, `min_interval_sec=2.0`.
- **Anchors / documents:** 5 anchors × 8 languages = **40 documents**; requested = selected = `Marginal cost` (Business & economics), `Timothy Snyder` (History), `Mount Everest` (Geography & environment), `Poetry` (Literature & writing), `Vaccine` (Medicine & Health); **no substitutions, no rejected titles**. Snapshot `2026-12-17`; retrieved `2026-12-17T20:29:51Z … 2026-12-17T20:49:13Z`; revision timestamps `2023-11-10T03:34:50Z … 2026-12-17T17:31:35Z`. The build reused the raw cache (`fetch_stats`: 0 HTTP requests, 5 langlink cache hits, 40 page cache hits).
- **Revision ids** (`en / fr / de / pt / es / zh / ja / ru`; full titles/URLs/timestamps in `manifest.acquisition.pages` and `documents.jsonl`):
  - Marginal cost: 1386401928 / 229968075 / 260965239 / 73414740 / 175174498 / 95632096 / 97825701 / 144274755
  - Timothy Snyder: 1391417987 / 241439743 / 272603513 / 73287514 / 172553163 / 96045686 / 110402460 / 155954590
  - Mount Everest: 1392090992 / 242135611 / 272969920 / 73530637 / 176792404 / 95833096 / 111780784 / 155262492
  - Poetry: 1389802214 / 241802771 / 264215596 / 73115193 / 176394064 / 94836826 / 110886924 / 156706766
  - Vaccine: 1391276427 / 241929186 / 271846371 / 73332956 / 174693757 / 93513589 / 112115227 / 156218020
- **LLM backend / usage (`usage.json`, `manifest.llm`):** backend `openai`, provider `openai`, model `gpt-6-luna` (all rows), `improve-v2`, judge `null`, **sync only** (`batch: false`, `batch_ids: []`, `batch_requests: 0`). **Current (2026-12-18 build):** 35 requests = 35 accepted, 0 skipped, 0 rejected, **35 cached hits**, input 0 / output 0 / total 0 tokens, **cost USD 0.00000000** (`cost_complete: true`, `unpriced_calls: 0`); `failures.jsonl` is empty (0 bytes). The original live build (2026-12-17) had 35 requests = 35 accepted, 0 cached, input 700,079 (cache-write 699,968), output 27,215 (reasoning 16,334), total 727,294 tokens, cost **$0.10111464** (price table 2026-12-16).
- **BETTER:** accepted **35/35** non-English docs (fr 5, de 5, pt 5, es 5, zh 5, ja 5, ru 5; **0 rejected**); **no better row for English**. **99 claimed edits** (1 harmless no-op edit ignored on `en:mount-everest:pt`); **5 accepted docs had 0 edits** (`en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`). All rows have `reconstructs_improved_text: true`, `same_paragraph_breaks: true`, empty `problems`; texts/edits unchanged from the original live build.
- **Candidates:** **2767 rows** = 40 `human` (5 `anchor_reference` English anchors + 35 `clean_seed_assumed` human translations; `annotations.errors: []`, `annotations.scores: null`, no constructed gold MQM score) + 35 `better` (`agent_claimed_improvement`; `errors: []`, `scores: null`, `provenance.cached: true`) + **2692 `perturbed`** (`gold_by_construction`; 1432 human-base + 1260 better-base; the **only** rows with gold MQM annotations/scores). Perturbed breakdown by injected errors / complexity: **n=1 single 942**; **n=2 multi 1000**; **n=3 multi 500**; **n=4 multi 250** (complexity single 942 / multi 1750; `counts.by_error_count` = `{"1": 942, "2": 1000, "3": 500, "4": 250}`). Multi candidate distinct ordered op combinations: n=2 91/91 possible, n=3 256/364 possible, n=4 211/1001 possible. Candidate totals by language: en 191, fr 379, de 383, pt 378, es 380, zh 340, ja 340, ru 376; by anchor: marginal-cost 533, timothy-snyder 552, mount-everest 560, poetry 565, vaccine 557.
- **Per-error-count negative generation (`manifest.negatives.multi_perturbation`, mode `counts`; per-n stats in `per_n`, aliased at `negatives.per_n`):** 75 base rows (40 human + 35 non-English better), unified 14 ops, `total_generated=2692` (single 942, multi 1750). Per n:

| n | mode / value | requested | generated | shortfall | exhausted | total possible combinations | combinations attempted | attempts | skip reasons | bases covered | passes |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| 1 | all | all | 942 | 0 | true | 1,050 (75×14) | 1,050 | 1,050 | `skipped_unavailable` 108 | 75 | — |
| 2 | numeric 1000 | 1000 | 1,000 | 0 | false | 6,825 (75×91) | 1,451 | 1,468 | `conflict_overlap` 20, `skipped_unavailable` 448 | 75 | 14 |
| 3 | numeric 500 | 500 | 500 | 0 | false | 27,300 (75×364) | 1,170 | 1,192 | `conflict_overlap` 28, `skipped_unavailable` 664 | 75 | 7 |
| 4 | numeric 250 | 250 | 250 | 0 | false | 75,075 (75×1,001) | 1,107 | 1,149 | `conflict_overlap` 55, `overlap_after_mapping` 1, `skipped_unavailable` 843 | 75 | 4 |

  All per-n records satisfy `attempts_total == generated + discarded_unselected (0) + sum(skip_counts)` (all n numeric target counts were reached with zero shortfall; only `all` n=1 is exhaustive with `exhausted=true`; `combinations_attempted` counts unique `(base, combo)` attempted, `unattempted_combinations` = total − attempted). Every n covers all 75 bases (n=1 pool per base 6–14 by language/script; n=2 per-base pool 13–14; n=3 6–7; n=4 3–4). Op participation across generated rows (full per-n `ops_distribution`/`ops_combo_counts` and per-base `pool_sizes` are in `manifest.negatives.multi_perturbation.per_n`): n=1 `punct_delete` 75, `sentence_delete` 75, `sentence_duplicate` 75, `unrelated_insert` 75, `char_typo` 73, `ne_swap` 73, `word_drop` 69, `num_swap` 69, `span_repeat` 67, `case_error` 63, `punct_add` 61, `word_swap` 61, `parenthetical_delete` 59, `sentence_truncate` 47; n=2 distributions sum 2,000 errors (range `sentence_truncate` 97 to `sentence_delete` 172), n=3 sum 1,500 (range 78–139), n=4 sum 1,000 (range 48–101), with all 14 ops used at every n. No `(base, op-subset)` is repeated, no candidate text is duplicated per base (including vs base text) across all n/single rows, multi ops are canonical `ops` order, and all gold/score/weight/non-overlap checks pass.
- **Sampling:** total possible ordered pairs 56; sampled **20 pairs** (4 per anchor), `skipped_combos=[]`, quota fallbacks both 0 (`single_filling_multi_quota=0`, `multi_filling_single_quota=0`). Source pair counts en 2, fr 3, de 2, pt 3, es 2, zh 3, ja 2, ru 3; target pair counts en 3, fr 3, de 2, pt 2, es 3, zh 3, ja 2, ru 2. Pairs (with triplet counts; 20 pairs → 140 triplets): `marginal-cost`: `zh→fr` 8, `de→zh` 8, `ja→en` 4, `ru→es` 8; `timothy-snyder`: `es→de` 8, `pt→ja` 8, `en→ru` 4, `fr→pt` 8; `mount-everest`: `de→pt` 8, `pt→fr` 8, `fr→es` 8, `ru→en` 4; `poetry`: `ja→ru` 8, `en→zh` 4, `zh→ja` 8, `fr→de` 8; `vaccine`: `es→fr` 8, `zh→en` 4, `ru→zh` 8, `pt→es` 8.
- **Triplet counts:** total **140**, 28 per anchor. Negatives per `(source_role, positive_tier)` combo = up to 1 multi (n>=2 pool) + remainder single (n=1 pool), no fallbacks needed; **`negative_complexity`: multi 70 / single 70**; **negative error count (injected errors): 1→70, 2→44, 3→15, 4→11** (multi 70 = 44 two-error + 15 three-error + 11 four-error). Across the 70 multi triplets there are **61 distinct ordered multi-op combinations (61 unordered op sets)**; across all 140 triplets there are **75 `negative_op` labels overall (61 multi + 14 single)**. Overall source role: `anchor` 8, `human` 66, `better` 66. Positive tier: `human` 76, `better` 64. Role×tier: `anchor|human` 4, `anchor|better` 4, `human|human` 36, `human|better` 30, `better|human` 36, `better|better` 30. Direction: `en→non_en` 8, `non_en→en` 12, `non_en→non_en` 120. Source language: fr 24, pt 24, zh 20, ru 20, de 16, es 16, ja 12, en 8. Target language: fr 24, es 24, zh 20, de 16, pt 16, ja 16, en 12, ru 12. Error-count by role: anchor 1/2/3/4 = 4/1/2/1; human 33/19/7/7; better 33/24/6/3; by positive tier: human 38/26/8/4; better 32/18/7/7. Every triplet carries `negative_ops`/`negative_complexity` matching its negative row; `triplet_id` suffix is `neg_<op>` (single) or `multi_<seq>_<ops>` (multi), e.g. a 4-error negative uses the 4 canonical ops joined by `+`.
- **Files (`manifest.files`, sha256):**
  - `documents.jsonl`: 40 rows, 1,383,431 B, `1b02db776988e58b6f0f213874db7e05cb0976c26e21082bf3c92ce834e333b1` (byte-identical)
  - `anchors.jsonl`: 5 rows, 11,235 B, `b4bd1d5abc59a01392371c1eab9359632388f1de2f07027ddfeb9002848940a5` (byte-identical)
  - `candidates.jsonl`: 2767 rows, 193,509,085 B, `e2d517025af43b2226a9a949a4795399b79bd39c979faaaf6486675c0211f029`
  - `triplets.jsonl`: 140 rows, 15,505,229 B, `3ee19f77d40b3a2bfa1a1f594a968e66fc834cf5e1ea2bb2152362790d2d94ab`
  - Other files: `manifest.json` 1,155,438 B (sha256 `b4670d23448395779c58f06079b9fead3732bdc1e4ba2330e213497b905f9067`; larger because of per-n stats incl. per-base/ops-combo maps), `usage.json` 17,967 B (`4ac72aebd24388d8e599a4af4110614fd9306d668e34c27eeb1b832ba8a607ff`), `failures.jsonl` 0 B (`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), `REPORT.md` 22,870 B (`abf093a3ea0a75a15c72d32a363d5c420c2f43c49a359451569fce03a7edd8b7`), `LICENSE-DATA.md` 1,041 B (`4a0bd70cea594077976bc3a746b1d1baad0225143bbdad49fe009b4338311537`), `reader.html` 888,591 B (`8d66d1ec3c4ca3f5fa80c84bbdbff553c04b907d753afb93e42b1c118d398747`).
- **Validation:** `scripts/validate_triplets.py` OK **plain**, OK with `uv run --env-file .env` (secret scan) and OK via `scripts/validate_dataset.py` (delegates to triplet validator): 40 documents, 2767 candidates, 140 triplets, all integrity checks passed. This includes counts-mode checks (canonical 14-op order, no duplicate `(base, op-subset)`, no duplicate candidate text per base, gold/score/span/non-overlap semantics, per-n requested/generated/shortfall/exhausted/attempts/skips/distributions/coverage/`pool_sizes` consistency with actual rows, unified `negative_ops == multi_perturbation.ops`, per-n alias equality). An independent artifact scan also confirmed 2692 unique perturbed record ids/`(base, op-subset)` pairs/per-base candidate texts, distinct ops per row, and zero `gold_positive` keys.
- **Export:** `data/exports/triplets-8lang-5docs-v1.zip` — **56,865,879 B**, sha256 `396e6c5a74c1fdb040d4c610f2bf8d03878c3b19fa7e5759fd60af54d7203437`; sidecar `triplets-8lang-5docs-v1.zip.sha256` matches; `verify_zip` returned no errors (all 10 entries byte-identical to the dataset folder). Existing datasets/exports (`anchored-en-cs-de-v1`, `wiki-5docs-en2is-v1`, `wiki-5docs-en2is-v1-replay` and their zips/sidecars) are unchanged (hashes identical: anchored `21bfcfaad54db9bdd6cb8a99b3689dcd706e01ad9df9ff087e1aaf159d034972`, live wiki `d8ea33809d50294e29449a8d88a5c03742a8cd85242bfcf65b85ed97d994e883`, replay `1b2f61c1519927426aa03b26714e2d4861a33c5d1ba701308acd35b31cea00ab`).
- **Tests / lint:** current suite **98 passed** = 60 pre-existing + 19 in `tests/test_triplets.py` + 19 in `tests/test_triplet_eval.py`; ruff clean on all touched files (`synth_mqm/triplets.py`, `synth_mqm/evaluate_triplets.py`, `scripts/validate_triplets.py`, `scripts/evaluate_triplets.py`, `scripts/export_judged_pairs.py`, `tests/test_triplets.py`, `tests/test_triplet_eval.py`; full `uv run pytest -q` run: 98 passed after docs edits).

## 5. Label trust and scoring conventions

| label_status | rows | meaning |
|---|---|---|
| `anchor_reference` | English `human` rows | assumed-clean English anchor article; used only as the source for BETTER improvements of other languages; never improved; **no constructed gold MQM score** (`errors: []`, `scores: null`) |
| `clean_seed_assumed` | non-English `human` rows | human Wikipedia article revision: assumed-clean seed/positive for the `human` tier; **no constructed gold MQM score** (`errors: []`, `scores: null`; residual errors may exist — evaluation found background errors in every language) |
| `agent_claimed_improvement` | non-English `better` rows | LLM minimal-edit improvement against the English anchor; claimed, not audited; **no constructed gold MQM score** (`errors: []`, `scores: null`) |
| `gold_by_construction` | `perturbed` rows only | deterministic per-error-count perturbation (n=1 single; n>=2 canonical op-subset multi; negatives only); MQM type/severity/span/weight/scores fixed by construction, one gold error per injected op (non-overlapping final spans) |

Gold MQM annotations/scores exist **only on perturbed negatives** (`candidates.jsonl` `perturbed` rows and `triplets.jsonl` `gold_negative`). Positives (`human`/`better`, including the English anchor reference) carry `annotations.errors: []` and `annotations.scores: null`; there is **no `gold_positive` field** anywhere (validator-enforced). Gold scores use WMT-style weights from `scoring.py` (critical 25, major 5, minor 1, minor fluency/punctuation 0.1); `words` for length normalisation is `word_count` (CJK characters counted individually). Perturbed negative rows store `scores = score_errors(errors, words)`: n=1 single rows have one gold error, n>=2 multi rows have `n` gold errors (one per op, non-overlapping final spans) with `error_count == n` and `penalty_total == sum(weights)`; positive rows store `scores = null` and are evaluated blind in §7, never treated as gold.

## 6. Limitations and caveats (Phase 1)

- Human translations are **current Wikipedia article revisions** (plain-text extracts at build time), not CX raw-MT pairs; revisions can change later, so attribution uses revision ids + timestamps recorded in `documents.jsonl`/`manifest.json`/`triplets.jsonl`.
- The chosen 5 articles include two short stub cells (Timothy Snyder/pt 107 words; Marginal cost/ru 159 words) and several long articles (up to Poetry/ja 25,239 CJK units; Everest/pt 95,105 chars). See §2.1.
- `clean_seed_assumed` human translations are not guaranteed error-free; Phase 2 measures their quality with the blind MQM judge (and compares them with BETTER). Positives are therefore **not assigned constructed gold MQM scores** (`annotations.scores: null`, `errors: []`); only perturbed negatives carry gold MQM annotations/scores.
- BETTER rows are single-model claimed improvements (same-model judge in Phase 2 ⇒ self-preference risk); no human audit. 5 of the 35 accepted BETTER rows claimed 0 edits (candidate text identical to the human translation: `en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`), so human-vs-BETTER comparison is a tie by construction for those docs; `en:timothy-snyder:pt` was accepted at char similarity 0.7518 (just above the 0.75 rewrite guard) on a 107-word stub.
- Negative pool has deterministic errors by construction: n=1 rows inject 1 error; counts-mode n>=2 rows inject n distinct ops (canonical unordered op-subset, no repetition) with non-overlapping mapped spans; `"all"` for large n grows combinatorially (`C(14,5)=2002` subsets per base) and is intentionally uncapped (default only n=1 uses `"all"`), while numeric N is a seeded target across bases and may report shortfall/exhausted if fewer valid instances exist. Multi-op composition can fail/skip attempts (per-n reasons in `manifest.negatives.multi_perturbation.per_n[n].skip_counts`), and `untranslated_insert` is excluded from all pools; CJK/Russian op availability differs (see §3 and manifest negatives).
- Plain-text extracts include section headings, formulas flattened to text, and occasional list remnants; perturbation prose filters skip citation/template/non-prose sentences.
- Dataset is large on disk (candidate and triplet rows embed full document texts; per-error-count generation with 2692 perturbed rows makes it substantially larger): `candidates.jsonl` **193.5 MB / 193,509,085 B**, `triplets.jsonl` **15.5 MB / 15,505,229 B**, `manifest.json` 1.16 MB (per-n stats), export zip `data/exports/triplets-8lang-5docs-v1.zip` **56.9 MB / 56,865,879 B** (sha256 `396e6c5a74c1fdb040d4c610f2bf8d03878c3b19fa7e5759fd60af54d7203437`); `reader.html` shows excerpts and full data lives in the JSONL files. The original live build took ≈18 min wall time mostly because edit validation/difflib runs on the very long articles (twice per accepted response: backend validator + post-processing); API latency itself was seconds to a few minutes per request. The cached rebuilds also spend most of their time re-validating cached BETTER edits plus counts-mode generation/writing (2026-12-18 counts-mode cached rebuild: 873.06 s, 0 new calls, $0; standalone counts generation benchmark 53.3 s).

## 7. Phase 2 — blind MQM-judge evaluation (configurable stratified sampling; live sampled run on counts-mode dataset)

### 7.1 Setup, blindness, scoring, sampling config and dedupe

Implementation: `synth_mqm/evaluate_triplets.py` (metrics, paired comparisons, dedupe, guarded concurrent judge runner, config resolution, stratified subset selector, partial judged-pairs consistency checks, markdown renderer) + CLI `scripts/evaluate_triplets.py`; `synth_mqm/evaluate.py` supplies the judge prompt/scoring with the eight `LANG_NAMES` and CJK-aware word counts (`perturb.word_count`). The existing evaluator (`scripts/evaluate_datasets.py`) auto-detects and refuses triplet datasets with a pointer to `scripts/evaluate_triplets.py`; its artifacts are unchanged. Triplet result rows/summary now include `negative_injected_error_count` and `by_negative_injected_error_count` breakdowns alongside `by_negative_complexity`.

- **Judge prompt:** unchanged `judge-v1` system prompt (`build_judge_system_prompt`, sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`, recorded in `summary.json`), error-first JSON schema `mqm_judge` (`errors[{type, severity, span_text, note}]`), validator `validate_judge_payload`.
- **Blindness:** every prompt is `build_judge_user_prompt(source_text, target_text, source_lang, target_lang)` — only language names (English/French/German/Portuguese/Spanish/Chinese/Japanese/Russian) and the SOURCE/TARGET texts. No triplet id, anchor id, source role, positive tier, negative op, negative complexity, injected-error count, gold error/score, record id or candidate kind is passed.
- **Scoring:** scores are derived algorithmically from returned judge errors with `score_judge_errors` / `score_errors` (critical 25, major 5, minor 1, minor fluency/punctuation 0.1; model-supplied scores are never trusted). `words` = CJK-aware `word_count`.
- **Sampling config resolution:** defaults (`sample_triplets=null`, `sample_direct_pairs=null`, `sample_seed=13`, default strata) < dataset `manifest.config.evaluation` < `--config PATH` file's `evaluation` block < explicit CLI overrides `--sample-triplets`, `--sample-direct-pairs`, `--sample-seed`, `--no-stratify`. Null or `<=0` sample sizes mean **evaluate all**; an empty `stratify_by` (or `--no-stratify`) is a single `"all"` stratum (seeded uniform shuffle). The live run used `--config configs\triplets-8lang.json`, resolving **`sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`**.
- **Selection algorithm (`select_stratified`):** each item gets a stratum label from the configured keys (`source_role`, `positive_tier`, `negative_complexity` derived from `negative_complexity`/`negative_ops`/`negative_op`, `source_lang`, `target_lang`, `negative_op`, `anchor_id`, `direction`); direct human-vs-BETTER docs map `target_lang` to the doc `lang`, keep `anchor_id`, and use constants for non-applicable keys (`source_lang=en`, `source_role=direct`, `positive_tier=human_vs_better`, `negative_complexity=n/a`, `negative_op=n/a`, `direction=en->non_en`). Strata order is shuffled with `random.Random(f"{seed}:{collection}:strata")`; within each stratum, items are sorted by id and shuffled with `random.Random(f"{seed}:{collection}:stratum:{label}")`; the selector takes one item per stratum queue per round until the requested count is reached or all queues are exhausted, and emits selected rows in dataset order. This is deterministic for a given dataset/seed/config and spreads selection across strata (round-robin) rather than sampling proportionally.
- **Selected subset (live run):** **triplets 60/140 selected, 80 excluded** — 140 available triplets form **68 strata** (source_role × positive_tier × negative_complexity × target_lang); selected triplets include **31 multi-error negatives and 29 single-error negatives** (`negative_complexity`), by injected error count **n=1 29 / n=2 17 / n=3 8 / n=4 6**, by source_role anchor 8 / human 26 / better 26, by positive_tier human 32 / better 28, by target_lang ru 11, zh 10, de 8, pt 8, fr 7, es 7, ja 5, en 4; **41 distinct negative op labels** (29 multi-op combinations + 12 single ops). **Direct human-vs-BETTER docs 20/35 selected, 15 excluded** — 7 target-language strata (5 docs each; selected fr 3, de 3, pt 3, es 3, zh 3, ru 3, ja 2; by anchor vaccine 6, poetry 5, marginal-cost 4, mount-everest 4, timothy-snyder 1); selected identical-text zero-edit docs: `en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`.
- **Inputs judged (sampled only; excluded triplets/direct docs are never sent to the judge):** for each of the 60 selected triplets, SOURCE=`source_text` vs TARGET=`positive_text` and vs TARGET=`negative_text` (120 occurrences); direct: for each of the 20 selected docs, SOURCE=English anchor text vs TARGET=human and vs TARGET=better (40 occurrences). Total **160 occurrences** -> **137 unique judge inputs** (23 duplicates collapsed: 18 within triplets, 3 within direct, 2 shared between triplet and direct; unique triplet inputs 102 = 42 positive + 60 negative; unique direct inputs 37; direct identical-text pairs 3; prompt chars total unique 9,176,647 / max 168,620). Excluded counts (`excluded_triplets=80`, `excluded_direct_docs=15`) and selected IDs are recorded in `evaluation_sampling` in `summary.json`, `usage.json`, `summary_tables.md` and every result row.
- **Dedupe / cache:** keyed by `judge_input_key(source_lang, target_lang, source_text, target_text)` across triplets and direct inputs; persistent content cache `data/cache/judge/` via `OpenAIJSONBackend`. The live run reused **82 cached judge responses** from the content cache (earlier runs and unchanged direct/positive inputs) and made **55 new live calls** (mostly new n=2/3/4 multi-negative texts); `judge_calls.jsonl` contains the 55 billed non-cached calls for this run.
- **Guards:** `--max-cost-usd 2.0` (stop submitting if live spend exceeds cap) and `--max-consecutive-failures 5`; unexecuted inputs are recorded honestly as failures. Neither triggered (live cost $0.16421979, 0 failures, 137/137 executed).
- **Command (live sampled run):**

```powershell
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 `
  --config configs\triplets-8lang.json `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
```

### 7.2 Usage, dedupe and cost (live run `2026-12-18T19:09:41Z`; 0 failures)

| metric | value |
|---|---:|
| judge occurrences (triplet pos 60 + triplet neg 60 + direct human 20 + direct better 20) | 160 |
| unique judge inputs | 137 |
| duplicates collapsed | 23 |
| unique triplet inputs / positive / negative | 102 / 42 / 60 |
| unique direct inputs | 37 |
| shared between triplet and direct | 2 |
| direct identical-text pairs (0-edit BETTER) | 3 |
| live judge calls: accepted / failed / cached hits | 137 accepted / 0 failed / 82 cached hits (55 live calls) |
| input tokens (cached input / cache-write tokens) | 1,129,503 (0 / 1,129,338) |
| output tokens (reasoning tokens) | 46,072 (27,197) |
| total tokens | 1,175,575 |
| **cost USD** (`cost_complete: true`) | **0.16421979** |
| ledger (`judge_calls.jsonl`) | 55 billed calls, same tokens/cost |
| failures (context-length / validation / transport) | 0 |

Budget guard: live cost $0.16421979 of $2.00 cap; `stopped=false`; 137/137 executed keys, 0 unexecuted. `usage.json` records `requests=137`, `accepted=137`, `cached_hits=82`, `live_requests=55`, providers `openai`, models `gpt-6-luna`, and the resolved `evaluation_sampling` metadata. Sampling in the summary/usage/tables/results: `evaluation_sampling.config`, per-collection `total/selected/excluded/subset/configured_sample/seed/stratify_by/stratum_count/strata/selected_ids`, top-level available/selected/excluded totals, and a per-row `evaluation_sampling` block in both raw results files.

### 7.3 Triplet evaluation (SOURCE vs positive / SOURCE vs negative; 60 sampled triplets, all judged)

Definitions: positive wins if `positive_penalty < negative_penalty`; tie if equal; positive worse if `positive_penalty > negative_penalty`. `margin = negative_penalty − positive_penalty` (higher = positive better). Positive/negative penalties are document-level weighted error sums from the blind judge.

| metric | value |
|---|---:|
| triplets / judged / failed | 60 / 60 / 0 |
| positive wins / ties / positive worse | 28 / 5 / 27 |
| positive win rate % / tie % / positive worse % | 46.67 / 8.33 / 45.0 |
| mean positive penalty / median | 32.1 / 25.0 |
| mean negative penalty / median | 31.635 / 26.0 |
| mean margin / median margin | −0.465 / 0.0 |
| mean positive errors / mean negative errors | 5.7667 / 5.7167 |
| positive flagged % (clean FPR) | 100.0 |
| negative gold detection rate % (flagged ≥1 error) | 100.0 |

**By negative complexity (single vs multi n>=2):**

| negative_complexity | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 29 | 15 | 51.72 | 3 | 11 | 32.1379 | 32.8621 | 0.7241 | 1.00 | 5.6552 | 5.6897 |
| multi | 31 | 13 | 41.94 | 2 | 16 | 32.0645 | 30.4871 | −1.5774 | −2.00 | 5.8710 | 5.7419 |

**By negative injected error count (config counts `n=1..4`):**

| negative_injected_error_count | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 29 | 15 | 51.72 | 3 | 11 | 32.1379 | 32.8621 | 0.7241 | 1.00 | 5.6552 | 5.6897 |
| 2 | 17 | 8 | 47.06 | 2 | 7 | 27.8824 | 29.3529 | 1.4706 | 0.00 | 4.5882 | 4.8824 |
| 3 | 8 | 2 | 25.00 | 0 | 6 | 33.6250 | 25.1250 | −8.5000 | −7.00 | 7.1250 | 5.6250 |
| 4 | 6 | 3 | 50.00 | 0 | 3 | 41.8333 | 40.8500 | −0.9833 | −2.95 | 7.8333 | 8.3333 |

**By source role:** `anchor` n=8, 5 wins / 0 ties / 3 worse (62.5% wins, mean margin +3.125, mean penalties 31.25 vs 34.375); `human` n=26, 11/4/11 (42.31%, mean margin −0.0769, mean penalties 31.3846 vs 31.3077); `better` n=26, 12/1/13 (46.15%, mean margin −1.9577, mean penalties 33.0769 vs 31.1192).
**By positive tier:** `human` n=32, 13 wins / 2 ties / 17 worse (40.62% wins, mean margin −1.7469, mean penalties 31.625 vs 29.8781); `better` n=28, 15/3/10 (53.57% wins, mean margin +1.0, mean penalties 32.6429 vs 33.6429).
**By direction:** `en→non_en` n=8, 5/0/3 (62.5%, margin +3.125); `non_en→en` n=4, 1/0/3 (25.0%, margin −9.25); `non_en→non_en` n=48, 22/5/21 (45.83%, margin −0.3312).
**By source role × positive tier:** `human→human` n=15, 46.67% wins, margin +1.4; `human→better` n=11, 36.36%, margin −2.0909; `better→human` n=13, 23.08%, margin −9.6846; `better→better` n=13, 69.23%, margin +5.7692; `anchor→human` n=4, 75.0%, margin +12.25; `anchor→better` n=4, 50.0%, margin −6.0.
**By language pair (selected pairs with clearest counts):** `ja→ru` 5/7 (71.43%, margin +4.43), `en→ru` 3/4 (75%, +3.75), `en→zh` 2/4 (50%, +2.5), `es→de` 1/2 (50%, +3.0), `de→zh` 1/4 (25%, −4.25), `fr→de` 1/6 (16.67%, −6.67), `pt→ja` 1/2 (50%, +12.5). Full per-op / per-pair / per-anchor tables are in §7.4.

**Source-role paired comparison (`human` vs `better` as non-English source):** **n=0 matched groups** in this sampled subset — no sampled (anchor, s→t, positive_tier, negative_record_id) group contains both a human-source and a better-source triplet (26 unmatched human-only groups, 26 better-only groups, 8 anchor rows excluded, 0 unjudged matched groups). Therefore paired source-role comparison metrics are `null`/zero; this sampled run provides **no paired source-role evidence**, and the unpaired role aggregates above compare different triplets/subsets. (The full sampled-run table in §7.4 shows the empty `n_pairs=0` result.)

**Direct human-vs-BETTER quality (SOURCE = English anchor; 20 sampled docs, all judged):** mean human penalty **33.6** (median 30.5) vs BETTER **30.405** (median 28.0); paired mean delta **−3.195** (median 0.0); **9 wins / 3 ties / 8 losses** (45% wins, 15% ties, 40% losses; human wins 8). The 3 ties are all zero-edit identical-text docs (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`); among the 17 non-identical pairs there are no ties (9 wins / 8 losses). Mean judged errors human 6.8 vs BETTER 6.05; both flagged 100%. By language (n=3 each except ja n=2): pt delta −26.3 (2W/0T/1L), zh −9.0 (2/0/1), ru −5.0 (2/0/1), fr +0.333 (1/0/2), de +8.333 (0/2/1), es +6.667 (1/1/1), ja +5.5 (1/0/1). By anchor: vaccine −22.333 (5W/1T/0L, n=6), timothy-snyder −14.0 (1W/0T/0L, n=1), marginal-cost +2.275 (1/1/2, n=4), poetry +5.0 (1/1/3, n=5), mount-everest +12.5 (1/0/3, n=4).

### 7.4 Generated evaluation tables (`summary_tables.md`, verbatim with headings demoted)

The following tables are generated directly from `data/evaluations/triplets-8lang-5docs-v1/summary.json` for this sampled run; they cover inputs/sampling, usage/cost, all triplet breakdowns (source role, positive tier, role×tier, direction, tier×direction, negative op, **negative complexity**, **negative injected-error count**, source/target language, pair, anchor), paired source-role comparison (n=0 matched groups here), direct human-vs-BETTER by language/anchor, judge-vs-gold by negative op/complexity/injected-error count/target language, and positive clean FPR.

### Triplet MQM-judge evaluation — triplets-8lang-5docs-v1

- Generated: 2026-12-18T19:09:41Z · judge prompt `judge-v1` (system sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`) · **blind** (language names + SOURCE/TARGET only)
- Backend: **openai** · model: **gpt-6-luna** · reasoning effort: `low` · max_output_tokens 4096 · concurrency 6 · max_attempts 2
- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1; words = CJK-aware `word_count`.

#### Evaluation sampling (seeded stratified subset)

- Config: `sample_triplets=60` · `sample_direct_pairs=20` · `sample_seed=13` · `stratify_by=['source_role', 'positive_tier', 'negative_complexity', 'target_lang']` (null/<=0 = all; empty `stratify_by` = seeded uniform shuffle)
- Subset evaluated: **true** · totals/excluded: triplets 60/140 selected (80 excluded), direct docs 20/35 selected (15 excluded).

| collection | total | selected | excluded | strata | configured_sample |
|---|---|---|---|---|---|
| triplets | 140 | 60 | 80 | 68 | 60 |
| direct human-vs-BETTER docs | 35 | 20 | 15 | 7 | 20 |

- Selection: seeded within-stratum shuffle + round-robin over seeded-shuffled strata; one stratum ('all') when stratify_by is empty; selected rows are returned in dataset order. Full strata counts and selected ids are in `summary.json` → `evaluation_sampling` and in `usage.json`; each result row embeds its collection's total/selected/excluded counts.

#### Inputs, dedupe, usage and cost

| metric | value |
|---|---|
| triplet positive occurrences | 60 |
| triplet negative occurrences | 60 |
| direct human-vs-BETTER occurrences | 40 |
| total judge occurrences | 160 |
| unique judge inputs | 137 |
| duplicates collapsed | 23 |
| unique triplet inputs | 102 |
| unique direct inputs | 37 |
| shared between triplet and direct | 2 |
| direct identical-text pairs (0-edit BETTER) | 3 |

| usage | value |
|---|---|
| requests (unique inputs) | 137 |
| accepted | 137 |
| failed | 0 |
| cached hits | 82 |
| live requests | 55 |
| input tokens | 1129503 |
| cached input tokens | 0 |
| cache write tokens | 1129338 |
| output tokens | 46072 |
| reasoning tokens | 27197 |
| total tokens | 1175575 |
| cost USD | 0.16421979 |
| cost_complete | True |
| providers | openai |
| models | gpt-6-luna |

- Cumulative ledger (`judge_calls.jsonl`): 55 billed calls, 1175575 tokens, cost USD 0.16421979 (cost_complete=True).
- Budget guard: live cost USD 0.16421979 of cap 2.0; stopped=False; executed 137 keys, unexecuted 0.

**Failures:** 0.

#### Triplet evaluation (SOURCE vs positive / SOURCE vs negative)

| metric | value |
|---|---|
| triplets | 60 |
| judged | 60 |
| failed | 0 |
| positive wins | 28 |
| ties | 5 |
| positive worse (negative wins) | 27 |
| positive win rate % | 46.67 |
| tie % | 8.33 |
| positive worse % | 45.0 |
| mean positive penalty | 32.1 |
| median positive penalty | 25.0 |
| mean negative penalty | 31.635 |
| median negative penalty | 26.0 |
| mean margin (negative − positive) | -0.465 |
| median margin | 0.0 |
| mean positive errors | 5.7667 |
| mean negative errors | 5.7167 |
| positive flagged % (clean FPR) | 100.0 |
| negative gold detection rate % | 100.0 |

### Triplet MQM-judge evaluation — triplets-8lang-5docs-v1

- Generated: 2026-12-18T19:09:41Z · judge prompt `judge-v1` (system sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`) · **blind** (language names + SOURCE/TARGET only)
- Backend: **openai** · model: **gpt-6-luna** · reasoning effort: `low` · max_output_tokens 4096 · concurrency 6 · max_attempts 2
- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1; words = CJK-aware `word_count`.

#### Evaluation sampling (seeded stratified subset)

- Config: `sample_triplets=60` · `sample_direct_pairs=20` · `sample_seed=13` · `stratify_by=['source_role', 'positive_tier', 'negative_complexity', 'target_lang']` (null/<=0 = all; empty `stratify_by` = seeded uniform shuffle)
- Subset evaluated: **true** · totals/excluded: triplets 60/140 selected (80 excluded), direct docs 20/35 selected (15 excluded).

| collection | total | selected | excluded | strata | configured_sample |
|---|---|---|---|---|---|
| triplets | 140 | 60 | 80 | 68 | 60 |
| direct human-vs-BETTER docs | 35 | 20 | 15 | 7 | 20 |

- Selection: seeded within-stratum shuffle + round-robin over seeded-shuffled strata; one stratum ('all') when stratify_by is empty; selected rows are returned in dataset order. Full strata counts and selected ids are in `summary.json` → `evaluation_sampling` and in `usage.json`; each result row embeds its collection's total/selected/excluded counts.

#### Inputs, dedupe, usage and cost

| metric | value |
|---|---|
| triplet positive occurrences | 60 |
| triplet negative occurrences | 60 |
| direct human-vs-BETTER occurrences | 40 |
| total judge occurrences | 160 |
| unique judge inputs | 137 |
| duplicates collapsed | 23 |
| unique triplet inputs | 102 |
| unique direct inputs | 37 |
| shared between triplet and direct | 2 |
| direct identical-text pairs (0-edit BETTER) | 3 |

| usage | value |
|---|---|
| requests (unique inputs) | 137 |
| accepted | 137 |
| failed | 0 |
| cached hits | 82 |
| live requests | 55 |
| input tokens | 1129503 |
| cached input tokens | 0 |
| cache write tokens | 1129338 |
| output tokens | 46072 |
| reasoning tokens | 27197 |
| total tokens | 1175575 |
| cost USD | 0.16421979 |
| cost_complete | True |
| providers | openai |
| models | gpt-6-luna |

- Cumulative ledger (`judge_calls.jsonl`): 55 billed calls, 1175575 tokens, cost USD 0.16421979 (cost_complete=True).
- Budget guard: live cost USD 0.16421979 of cap 2.0; stopped=False; executed 137 keys, unexecuted 0.

**Failures:** 0.

#### Triplet evaluation (SOURCE vs positive / SOURCE vs negative)

| metric | value |
|---|---|
| triplets | 60 |
| judged | 60 |
| failed | 0 |
| positive wins | 28 |
| ties | 5 |
| positive worse (negative wins) | 27 |
| positive win rate % | 46.67 |
| tie % | 8.33 |
| positive worse % | 45.0 |
| mean positive penalty | 32.1 |
| median positive penalty | 25.0 |
| mean negative penalty | 31.635 |
| median negative penalty | 26.0 |
| mean margin (negative − positive) | -0.465 |
| median margin | 0.0 |
| mean positive errors | 5.7667 |
| mean negative errors | 5.7167 |
| positive flagged % (clean FPR) | 100.0 |
| negative gold detection rate % | 100.0 |

##### By source role

| source_role | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | 8 | 8 | 5 | 62.50 | 0 | 3 | 31.25 | 34.38 | 3.12 | 4.00 | 7.25 | 7.38 | 100.00 | 100.00 |
| better | 26 | 26 | 12 | 46.15 | 1 | 13 | 33.08 | 31.12 | -1.96 | -1.50 | 5.54 | 5.46 | 100.00 | 100.00 |
| human | 26 | 26 | 11 | 42.31 | 4 | 11 | 31.38 | 31.31 | -0.08 | 0.00 | 5.54 | 5.46 | 100.00 | 100.00 |

##### By positive tier

| positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | 28 | 28 | 15 | 53.57 | 3 | 10 | 32.64 | 33.64 | 1.00 | 1.00 | 5.79 | 5.50 | 100.00 | 100.00 |
| human | 32 | 32 | 13 | 40.62 | 2 | 17 | 31.62 | 29.88 | -1.75 | -2.50 | 5.75 | 5.91 | 100.00 | 100.00 |

##### By source role × positive tier

| source_role | positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | better | 4 | 4 | 2 | 50.00 | 0 | 2 | 29.50 | 23.50 | -6.00 | -8.00 | 7.50 | 5.50 | 100.00 | 100.00 |
| anchor | human | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.25 | 12.25 | 14.50 | 7.00 | 9.25 | 100.00 | 100.00 |
| better | better | 13 | 13 | 9 | 69.23 | 1 | 3 | 28.54 | 34.31 | 5.77 | 5.00 | 4.85 | 5.38 | 100.00 | 100.00 |
| better | human | 13 | 13 | 3 | 23.08 | 0 | 10 | 37.62 | 27.93 | -9.68 | -10.00 | 6.23 | 5.54 | 100.00 | 100.00 |
| human | better | 11 | 11 | 4 | 36.36 | 2 | 5 | 38.64 | 36.55 | -2.09 | 0.00 | 6.27 | 5.64 | 100.00 | 100.00 |
| human | human | 15 | 15 | 7 | 46.67 | 2 | 6 | 26.07 | 27.47 | 1.40 | 0.00 | 5.00 | 5.33 | 100.00 | 100.00 |

##### By direction

| direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en->non_en | 8 | 8 | 5 | 62.50 | 0 | 3 | 31.25 | 34.38 | 3.12 | 4.00 | 7.25 | 7.38 | 100.00 | 100.00 |
| non_en->en | 4 | 4 | 1 | 25.00 | 0 | 3 | 40.25 | 31.00 | -9.25 | -11.00 | 8.25 | 7.00 | 100.00 | 100.00 |
| non_en->non_en | 48 | 48 | 22 | 45.83 | 5 | 21 | 31.56 | 31.23 | -0.33 | 0.00 | 5.31 | 5.33 | 100.00 | 100.00 |

##### By positive tier × direction

| positive_tier | direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | en->non_en | 4 | 4 | 2 | 50.00 | 0 | 2 | 29.50 | 23.50 | -6.00 | -8.00 | 7.50 | 5.50 | 100.00 | 100.00 |
| better | non_en->non_en | 24 | 24 | 13 | 54.17 | 3 | 8 | 33.17 | 35.33 | 2.17 | 1.00 | 5.50 | 5.50 | 100.00 | 100.00 |
| human | en->non_en | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.25 | 12.25 | 14.50 | 7.00 | 9.25 | 100.00 | 100.00 |
| human | non_en->en | 4 | 4 | 1 | 25.00 | 0 | 3 | 40.25 | 31.00 | -9.25 | -11.00 | 8.25 | 7.00 | 100.00 | 100.00 |
| human | non_en->non_en | 24 | 24 | 9 | 37.50 | 2 | 13 | 29.96 | 27.13 | -2.83 | -3.00 | 5.12 | 5.17 | 100.00 | 100.00 |

##### By negative op

| negative_op | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 3 | 3 | 3 | 100.00 | 0 | 0 | 34.67 | 50.33 | 15.67 | 13.00 | 8.00 | 10.33 | 100.00 | 100.00 |
| char_typo+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 36.00 | 60.00 | 24.00 | 24.00 | 8.00 | 12.00 | 100.00 | 100.00 |
| char_typo+punct_add+sentence_duplicate+sentence_truncate | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 40.00 | 15.00 | 15.00 | 1.00 | 4.00 | 100.00 | 100.00 |
| ne_swap | 2 | 2 | 1 | 50.00 | 0 | 1 | 38.50 | 29.00 | -9.50 | -9.50 | 8.50 | 7.00 | 100.00 | 100.00 |
| num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 30.00 | 10.00 | 10.00 | 4.00 | 6.00 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 2 | 2 | 1 | 50.00 | 1 | 0 | 17.50 | 20.00 | 2.50 | 2.50 | 1.50 | 2.00 | 100.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 25.00 | -25.00 | -25.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| parenthetical_delete | 4 | 4 | 2 | 50.00 | 1 | 1 | 30.00 | 30.25 | 0.25 | 5.00 | 4.00 | 4.25 | 100.00 | 100.00 |
| punct_add | 2 | 2 | 0 | 0.00 | 1 | 1 | 35.00 | 25.50 | -9.50 | -9.50 | 5.00 | 3.50 | 100.00 | 100.00 |
| punct_add+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 25.00 | -10.00 | -10.00 | 3.00 | 1.00 | 100.00 | 100.00 |
| punct_add+sentence_duplicate+sentence_truncate+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 125.00 | 115.00 | -10.00 | -10.00 | 25.00 | 23.00 | 100.00 | 100.00 |
| punct_delete | 3 | 3 | 1 | 33.33 | 0 | 2 | 23.67 | 27.33 | 3.67 | -4.00 | 5.00 | 6.00 | 100.00 | 100.00 |
| punct_delete+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 35.00 | 10.00 | 10.00 | 5.00 | 7.00 | 100.00 | 100.00 |
| punct_delete+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 26.00 | -24.00 | -24.00 | 6.00 | 6.00 | 100.00 | 100.00 |
| punct_delete+punct_add | 1 | 1 | 1 | 100.00 | 0 | 0 | 6.00 | 20.00 | 14.00 | 14.00 | 2.00 | 4.00 | 100.00 | 100.00 |
| punct_delete+punct_add+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 60.00 | 40.00 | -20.00 | -20.00 | 12.00 | 8.00 | 100.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 30.00 | 15.00 | 15.00 | 3.00 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete | 2 | 2 | 0 | 0.00 | 1 | 1 | 34.00 | 32.50 | -1.50 | -1.50 | 4.00 | 2.50 | 100.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 30.00 | 25.00 | -5.00 | -5.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 27.00 | 6.00 | 6.00 | 5.00 | 7.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 17.00 | 3.00 | 3.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| sentence_delete | 3 | 3 | 0 | 0.00 | 1 | 2 | 35.33 | 22.00 | -13.33 | -15.00 | 3.33 | 3.33 | 100.00 | 100.00 |
| sentence_delete+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 35.00 | 50.00 | 15.00 | 15.00 | 7.00 | 10.00 | 100.00 | 100.00 |
| sentence_duplicate | 2 | 2 | 2 | 100.00 | 0 | 0 | 17.50 | 32.50 | 15.00 | 15.00 | 3.50 | 4.50 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 30.00 | 45.00 | 15.00 | 15.00 | 6.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 11.00 | -9.00 | -9.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+span_repeat+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 23.00 | -2.00 | -2.00 | 5.00 | 7.00 | 100.00 | 100.00 |
| sentence_truncate | 3 | 3 | 1 | 33.33 | 0 | 2 | 43.33 | 33.67 | -9.67 | -5.00 | 6.00 | 5.67 | 100.00 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 15.00 | -30.00 | -30.00 | 9.00 | 3.00 | 100.00 | 100.00 |
| sentence_truncate+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 15.00 | 10.00 | -5.00 | -5.00 | 3.00 | 2.00 | 100.00 | 100.00 |
| span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 40.00 | 30.00 | -10.00 | -10.00 | 8.00 | 2.00 | 100.00 | 100.00 |
| unrelated_insert | 2 | 2 | 1 | 50.00 | 0 | 1 | 47.50 | 53.50 | 6.00 | 6.00 | 9.50 | 7.50 | 100.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 31.00 | 11.00 | 11.00 | 4.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 40.00 | 35.00 | -5.00 | -5.00 | 8.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_truncate | 1 | 1 | 0 | 0.00 | 0 | 1 | 18.00 | 15.00 | -3.00 | -3.00 | 6.00 | 3.00 | 100.00 | 100.00 |
| word_swap | 3 | 3 | 3 | 100.00 | 0 | 0 | 21.33 | 30.33 | 9.00 | 10.00 | 5.33 | 6.33 | 100.00 | 100.00 |
| word_swap+case_error+ne_swap+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 25.00 | -20.00 | -20.00 | 9.00 | 5.00 | 100.00 | 100.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 13.10 | -6.90 | -6.90 | 4.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 25.00 | -20.00 | -20.00 | 9.00 | 5.00 | 100.00 | 100.00 |
| word_swap+sentence_truncate+case_error+ne_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 22.00 | 1.00 | 1.00 | 5.00 | 6.00 | 100.00 | 100.00 |
| word_swap+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 35.00 | 15.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |

##### By negative complexity (single vs multi)

| negative_complexity | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 31 | 31 | 13 | 41.94 | 2 | 16 | 32.06 | 30.49 | -1.58 | -2.00 | 5.87 | 5.74 | 100.00 | 100.00 |
| single | 29 | 29 | 15 | 51.72 | 3 | 11 | 32.14 | 32.86 | 0.72 | 1.00 | 5.66 | 5.69 | 100.00 | 100.00 |

##### By negative error count (injected errors)

| negative_injected_error_count | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 29 | 29 | 15 | 51.72 | 3 | 11 | 32.14 | 32.86 | 0.72 | 1.00 | 5.66 | 5.69 | 100.00 | 100.00 |
| 2 | 17 | 17 | 8 | 47.06 | 2 | 7 | 27.88 | 29.35 | 1.47 | 0.00 | 4.59 | 4.88 | 100.00 | 100.00 |
| 3 | 8 | 8 | 2 | 25.00 | 0 | 6 | 33.62 | 25.12 | -8.50 | -7.00 | 7.12 | 5.62 | 100.00 | 100.00 |
| 4 | 6 | 6 | 3 | 50.00 | 0 | 3 | 41.83 | 40.85 | -0.98 | -2.95 | 7.83 | 8.33 | 100.00 | 100.00 |

##### By source language

| source_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 9 | 9 | 3 | 33.33 | 1 | 5 | 33.56 | 31.11 | -2.44 | -4.00 | 6.00 | 5.78 | 100.00 | 100.00 |
| en | 8 | 8 | 5 | 62.50 | 0 | 3 | 31.25 | 34.38 | 3.12 | 4.00 | 7.25 | 7.38 | 100.00 | 100.00 |
| es | 4 | 4 | 2 | 50.00 | 0 | 2 | 39.25 | 36.50 | -2.75 | 3.00 | 8.25 | 7.50 | 100.00 | 100.00 |
| fr | 12 | 12 | 4 | 33.33 | 3 | 5 | 28.25 | 25.75 | -2.50 | 0.00 | 3.25 | 3.08 | 100.00 | 100.00 |
| ja | 8 | 8 | 6 | 75.00 | 0 | 2 | 24.50 | 29.50 | 5.00 | 9.50 | 3.00 | 3.50 | 100.00 | 100.00 |
| pt | 7 | 7 | 3 | 42.86 | 0 | 4 | 43.14 | 40.57 | -2.57 | -5.00 | 8.86 | 8.57 | 100.00 | 100.00 |
| ru | 3 | 3 | 2 | 66.67 | 0 | 1 | 25.00 | 31.03 | 6.03 | 10.00 | 5.00 | 7.33 | 100.00 | 100.00 |
| zh | 9 | 9 | 3 | 33.33 | 1 | 5 | 33.89 | 30.56 | -3.33 | -2.00 | 6.78 | 6.11 | 100.00 | 100.00 |

##### By target language

| target_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 8 | 8 | 2 | 25.00 | 3 | 3 | 35.62 | 31.38 | -4.25 | 0.00 | 2.62 | 2.88 | 100.00 | 100.00 |
| en | 4 | 4 | 1 | 25.00 | 0 | 3 | 40.25 | 31.00 | -9.25 | -11.00 | 8.25 | 7.00 | 100.00 | 100.00 |
| es | 7 | 7 | 2 | 28.57 | 0 | 5 | 45.43 | 40.44 | -4.99 | -5.00 | 9.43 | 9.14 | 100.00 | 100.00 |
| fr | 7 | 7 | 3 | 42.86 | 0 | 4 | 28.86 | 25.14 | -3.71 | -5.00 | 6.00 | 4.57 | 100.00 | 100.00 |
| ja | 5 | 5 | 4 | 80.00 | 1 | 0 | 23.20 | 32.40 | 9.20 | 10.00 | 4.80 | 6.80 | 100.00 | 100.00 |
| pt | 8 | 8 | 3 | 37.50 | 1 | 4 | 23.62 | 22.88 | -0.75 | -1.50 | 5.62 | 4.88 | 100.00 | 100.00 |
| ru | 11 | 11 | 8 | 72.73 | 0 | 3 | 24.36 | 28.55 | 4.18 | 5.00 | 4.00 | 4.18 | 100.00 | 100.00 |
| zh | 10 | 10 | 5 | 50.00 | 0 | 5 | 38.70 | 40.50 | 1.80 | 3.00 | 7.10 | 7.70 | 100.00 | 100.00 |

##### By anchor

| anchor_id | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en:marginal-cost | 9 | 9 | 3 | 33.33 | 0 | 6 | 31.78 | 29.12 | -2.66 | -6.90 | 5.56 | 5.22 | 100.00 | 100.00 |
| en:mount-everest | 10 | 10 | 5 | 50.00 | 1 | 4 | 21.40 | 22.00 | 0.60 | 0.50 | 4.60 | 4.80 | 100.00 | 100.00 |
| en:poetry | 20 | 20 | 10 | 50.00 | 4 | 6 | 32.35 | 33.65 | 1.30 | 0.50 | 3.95 | 4.45 | 100.00 | 100.00 |
| en:timothy-snyder | 11 | 11 | 7 | 63.64 | 0 | 4 | 21.91 | 25.64 | 3.73 | 5.00 | 5.55 | 5.64 | 100.00 | 100.00 |
| en:vaccine | 10 | 10 | 3 | 30.00 | 0 | 7 | 53.80 | 46.10 | -7.70 | -7.50 | 11.00 | 9.70 | 100.00 | 100.00 |

#### Source-role comparison: human translation vs BETTER as non-English source

Matched triplet combos share anchor, ordered pair (s→t), positive tier and negative record; only the SOURCE text differs (human translation vs BETTER translation of the same source article). margin = negative penalty − positive penalty; diff = better-source margin − human-source margin (positive = BETTER source gives a larger margin).

| scope | n_pairs | human_src_win% | better_src_win% | both_win | human_only_win | better_only_win | neither_win | mean_margin_human_src | mean_margin_better_src | mean_diff_better-human | median_diff_better-human | better_margin_higher | human_margin_higher | equal_margin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | – | – | 0 | 0 | 0 | 0 | – | – | – | – | 0 | 0 | 0 |

- Excluded `anchor` rows (English source): 8 · unmatched human-only groups: 26 · better-only groups: 26 · unjudged matched groups: 0.

#### Direct human vs BETTER translation quality (SOURCE = English anchor)

delta = BETTER penalty − human penalty (negative = BETTER judged better; 0 = tie; positive = human judged better).

| n | judged | mean_human_pen | med_human_pen | mean_better_pen | med_better_pen | mean_delta_b-h | med_delta_b-h | better_wins | ties | better_losses | better_win% | mean_h_err | mean_b_err | human_flagged% | better_flagged% | identical_text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 20 | 33.60 | 30.50 | 30.41 | 28.00 | -3.19 | 0.00 | 9 | 3 | 8 | 45.00 | 6.80 | 6.05 | 100.00 | 100.00 | 3 |

##### By language

| lang | n | judged | mean_human_pen | med_human_pen | mean_better_pen | med_better_pen | mean_delta_b-h | med_delta_b-h | better_wins | ties | better_losses | better_win% | mean_h_err | mean_b_err | human_flagged% | better_flagged% | identical_text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fr | 3 | 3 | 23.67 | 16.00 | 24.00 | 25.00 | 0.33 | 1.00 | 1 | 0 | 2 | 33.33 | 5.00 | 4.00 | 100.00 | 100.00 | 0 |
| de | 3 | 3 | 13.67 | 15.00 | 22.00 | 25.00 | 8.33 | 0.00 | 0 | 2 | 1 | 0.00 | 3.00 | 4.67 | 100.00 | 100.00 | 2 |
| pt | 3 | 3 | 55.33 | 26.00 | 29.03 | 31.10 | -26.30 | -14.00 | 2 | 0 | 1 | 66.67 | 11.33 | 6.67 | 100.00 | 100.00 | 0 |
| zh | 3 | 3 | 37.33 | 36.00 | 28.33 | 20.00 | -9.00 | -11.00 | 2 | 0 | 1 | 66.67 | 8.00 | 5.67 | 100.00 | 100.00 | 0 |
| es | 3 | 3 | 30.67 | 32.00 | 37.33 | 32.00 | 6.67 | 0.00 | 1 | 1 | 1 | 33.33 | 6.67 | 8.00 | 100.00 | 100.00 | 1 |
| ru | 3 | 3 | 41.67 | 35.00 | 36.67 | 30.00 | -5.00 | -5.00 | 2 | 0 | 1 | 66.67 | 7.00 | 6.00 | 100.00 | 100.00 | 0 |
| ja | 2 | 2 | 32.50 | 32.50 | 38.00 | 38.00 | 5.50 | 5.50 | 1 | 0 | 1 | 50.00 | 6.50 | 8.00 | 100.00 | 100.00 | 0 |

##### By anchor

| anchor_id | n | judged | mean_human_pen | med_human_pen | mean_better_pen | med_better_pen | mean_delta_b-h | med_delta_b-h | better_wins | ties | better_losses | better_win% | mean_h_err | mean_b_err | human_flagged% | better_flagged% | identical_text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en:marginal-cost | 4 | 4 | 24.25 | 25.50 | 26.52 | 27.50 | 2.27 | 2.55 | 1 | 1 | 2 | 25.00 | 5.25 | 4.75 | 100.00 | 100.00 | 1 |
| en:timothy-snyder | 1 | 1 | 20.00 | 20.00 | 6.00 | 6.00 | -14.00 | -14.00 | 1 | 0 | 0 | 100.00 | 4.00 | 2.00 | 100.00 | 100.00 | 0 |
| en:mount-everest | 4 | 4 | 20.25 | 17.50 | 32.75 | 28.00 | 12.50 | 17.50 | 1 | 0 | 3 | 25.00 | 4.25 | 6.75 | 100.00 | 100.00 | 0 |
| en:poetry | 5 | 5 | 30.80 | 35.00 | 35.80 | 32.00 | 5.00 | 1.00 | 1 | 1 | 3 | 20.00 | 6.00 | 7.00 | 100.00 | 100.00 | 1 |
| en:vaccine | 6 | 6 | 53.33 | 42.50 | 31.00 | 25.00 | -22.33 | -17.50 | 5 | 1 | 0 | 83.33 | 10.67 | 6.33 | 100.00 | 100.00 | 1 |

#### Judge vs construction gold on perturbed negatives

| n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|
| 60 | 60 | 100.00 | -0.04 | 8.52 | 31.64 | 23.11 | 5.72 | 53.33 | 98.33 |

##### By negative op

| negative_op | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 3 | 3 | 100.00 | – | 1.00 | 50.33 | 49.33 | 10.33 | 0.00 | 100.00 |
| char_typo+num_swap | 1 | 1 | 100.00 | – | 6.00 | 60.00 | 54.00 | 12.00 | 100.00 | 100.00 |
| char_typo+punct_add+sentence_duplicate+sentence_truncate | 1 | 1 | 100.00 | – | 11.10 | 40.00 | 28.90 | 4.00 | 0.00 | 100.00 |
| ne_swap | 2 | 2 | 100.00 | – | 5.00 | 29.00 | 24.00 | 7.00 | 100.00 | 100.00 |
| num_swap | 1 | 1 | 100.00 | – | 5.00 | 30.00 | 25.00 | 6.00 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 2 | 2 | 100.00 | – | 10.00 | 20.00 | 10.00 | 2.00 | 50.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 100.00 | – | 30.00 | 25.00 | -5.00 | 5.00 | 0.00 | 100.00 |
| parenthetical_delete | 4 | 4 | 100.00 | – | 5.00 | 30.25 | 25.25 | 4.25 | 50.00 | 100.00 |
| punct_add | 2 | 2 | 100.00 | – | 0.10 | 25.50 | 25.40 | 3.50 | 0.00 | 50.00 |
| punct_add+parenthetical_delete | 1 | 1 | 100.00 | – | 5.10 | 25.00 | 19.90 | 1.00 | 0.00 | 100.00 |
| punct_add+sentence_duplicate+sentence_truncate+unrelated_insert | 1 | 1 | 100.00 | – | 35.10 | 115.00 | 79.90 | 23.00 | 0.00 | 100.00 |
| punct_delete | 3 | 3 | 100.00 | – | 0.10 | 27.33 | 27.23 | 6.00 | 0.00 | 100.00 |
| punct_delete+case_error | 1 | 1 | 100.00 | – | 1.10 | 35.00 | 33.90 | 7.00 | 0.00 | 100.00 |
| punct_delete+ne_swap | 1 | 1 | 100.00 | – | 5.10 | 26.00 | 20.90 | 6.00 | 100.00 | 100.00 |
| punct_delete+punct_add | 1 | 1 | 100.00 | – | 0.20 | 20.00 | 19.80 | 4.00 | 0.00 | 100.00 |
| punct_delete+punct_add+ne_swap | 1 | 1 | 100.00 | – | 5.20 | 40.00 | 34.80 | 8.00 | 100.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 100.00 | – | 10.20 | 30.00 | 19.80 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete | 2 | 2 | 100.00 | – | 5.10 | 32.50 | 27.40 | 2.50 | 50.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 100.00 | – | 10.10 | 25.00 | 14.90 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 100.00 | – | 5.10 | 27.00 | 21.90 | 7.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate+parenthetical_delete | 1 | 1 | 100.00 | – | 10.10 | 17.00 | 6.90 | 5.00 | 100.00 | 100.00 |
| sentence_delete | 3 | 3 | 100.00 | – | 5.00 | 22.00 | 17.00 | 3.33 | 66.67 | 100.00 |
| sentence_delete+unrelated_insert | 1 | 1 | 100.00 | – | 30.00 | 50.00 | 20.00 | 10.00 | 0.00 | 100.00 |
| sentence_duplicate | 2 | 2 | 100.00 | – | 5.00 | 32.50 | 27.50 | 4.50 | 50.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 100.00 | – | 11.00 | 45.00 | 34.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 100.00 | – | 15.00 | 11.00 | -4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+span_repeat+parenthetical_delete | 1 | 1 | 100.00 | – | 15.00 | 23.00 | 8.00 | 7.00 | 100.00 | 100.00 |
| sentence_truncate | 3 | 3 | 100.00 | – | 5.00 | 33.67 | 28.67 | 5.67 | 66.67 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 100.00 | – | 11.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| sentence_truncate+parenthetical_delete | 1 | 1 | 100.00 | – | 10.00 | 10.00 | 0.00 | 2.00 | 100.00 | 100.00 |
| span_repeat | 1 | 1 | 100.00 | – | 5.00 | 30.00 | 25.00 | 2.00 | 0.00 | 100.00 |
| unrelated_insert | 2 | 2 | 100.00 | – | 25.00 | 53.50 | 28.50 | 7.50 | 50.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 100.00 | – | 6.00 | 31.00 | 25.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_delete | 1 | 1 | 100.00 | – | 10.00 | 35.00 | 25.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_truncate | 1 | 1 | 100.00 | – | 10.00 | 15.00 | 5.00 | 3.00 | 100.00 | 100.00 |
| word_swap | 3 | 3 | 100.00 | – | 1.00 | 30.33 | 29.33 | 6.33 | 0.00 | 100.00 |
| word_swap+case_error+ne_swap+unrelated_insert | 1 | 1 | 100.00 | – | 32.00 | 25.00 | -7.00 | 5.00 | 0.00 | 100.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.10 | 13.10 | 2.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.00 | 25.00 | 14.00 | 5.00 | 100.00 | 100.00 |
| word_swap+sentence_truncate+case_error+ne_swap | 1 | 1 | 100.00 | – | 12.00 | 22.00 | 10.00 | 6.00 | 100.00 | 100.00 |
| word_swap+unrelated_insert | 1 | 1 | 100.00 | – | 26.00 | 35.00 | 9.00 | 3.00 | 100.00 | 100.00 |

##### By negative complexity

| negative_complexity | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| multi | 31 | 31 | 100.00 | 0.00 | 12.09 | 30.49 | 18.40 | 5.74 | 67.74 | 100.00 |
| single | 29 | 29 | 100.00 | 0.13 | 4.71 | 32.86 | 28.16 | 5.69 | 37.93 | 96.55 |

##### By negative error count

| negative_injected_error_count | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 29 | 29 | 100.00 | 0.13 | 4.71 | 32.86 | 28.16 | 5.69 | 37.93 | 96.55 |
| 2 | 17 | 17 | 100.00 | 0.01 | 10.28 | 29.35 | 19.07 | 4.88 | 58.82 | 100.00 |
| 3 | 8 | 8 | 100.00 | -0.47 | 11.05 | 25.12 | 14.07 | 5.62 | 100.00 | 100.00 |
| 4 | 6 | 6 | 100.00 | 0.26 | 18.58 | 40.85 | 22.27 | 8.33 | 50.00 | 100.00 |

##### By target language

| target_lang | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| de | 8 | 8 | 100.00 | 0.33 | 5.78 | 31.38 | 25.60 | 2.88 | 25.00 | 87.50 |
| en | 4 | 4 | 100.00 | 0.00 | 11.55 | 31.00 | 19.45 | 7.00 | 50.00 | 100.00 |
| es | 7 | 7 | 100.00 | 0.20 | 11.21 | 40.44 | 29.23 | 9.14 | 71.43 | 100.00 |
| fr | 7 | 7 | 100.00 | -0.80 | 7.57 | 25.14 | 17.57 | 4.57 | 57.14 | 100.00 |
| ja | 5 | 5 | 100.00 | 0.21 | 5.44 | 32.40 | 26.96 | 6.80 | 80.00 | 100.00 |
| pt | 8 | 8 | 100.00 | -0.51 | 5.17 | 22.88 | 17.70 | 4.88 | 75.00 | 100.00 |
| ru | 11 | 11 | 100.00 | 0.06 | 7.67 | 28.55 | 20.87 | 4.18 | 45.45 | 100.00 |
| zh | 10 | 10 | 100.00 | -0.23 | 13.43 | 40.50 | 27.07 | 7.70 | 40.00 | 100.00 |

##### Positive clean FPR by positive tier

| positive_tier | n | flagged | flagged% | mean_penalty | mean_errors |
|---|---|---|---|---|---|
| better | 28 | 28 | 100.00 | 32.64 | 5.79 |
| human | 32 | 32 | 100.00 | 31.62 | 5.75 |

#### Limitations

- Single judge pass per judge input (no repeated sampling / aggregation); temperature is fixed by reasoning_effort.
- The judge model (gpt-6-luna) is the same model family that generated the BETTER translations: self-preference and self-consistency bias are possible.
- Whole-document judging on very long articles (up to ~184k chars per prompt): localized errors in long texts can be under-detected; no segment alignment or sentence-level FSP loop.
- Human translations are current Wikipedia article revisions (plain-text extracts), not CX raw-MT pairs, and are assumed clean seeds ('clean_seed_assumed'); the MQM judge nevertheless finds real errors in them.
- No human audit of judge errors or of BETTER rows; construction-gold negatives are deterministic per-error-count perturbations (single- and multi-error, n distinct ops with non-overlapping mapped spans), not independent human MQM labels.
- Evaluation may use a seeded stratified subset (evaluation.sample_triplets / sample_direct_pairs) instead of all triplets/direct docs; metrics cover only sampled rows and are not a full-dataset census (total/selected/excluded counts and selected ids are recorded in evaluation_sampling).
- CJK length normalisation counts CJK characters individually via perturb.word_count; penalties are raw additive weighted counts, so length affects per-1k metrics more than raw penalty totals.
- 5 accepted BETTER docs claimed 0 edits (identical text to the human translation): their direct human-vs-BETTER judge inputs collapse to one deduplicated call and are ties by construction.
- Triplet rows are treated as independent samples in aggregate metrics even when they share sources/targets; the paired source_role comparison controls for anchor, language pair, positive tier and negative record.
- Per-row provenance and judge keys refer to the unique deduplicated judge call; usage/cost is counted once per unique call.

### 7.5 Judge vs construction gold on the 60 sampled negatives, and positive clean FPR

- **Overall (n=60 gold negatives):** detection of some error 100% (60/60 flagged; penalty>0 100%); mean gold penalty **8.52** (median 5.1) vs mean judge penalty **31.635** (median 26.0); mean delta +23.115; ratio **3.713×**; **Spearman(gold, judge) = −0.0417**; severity exact agreement **53.33%** / within one level **98.33%**; mean gold errors 1.85 vs mean judge errors 5.7167.
- **By negative complexity:** **multi** (n=31): mean gold penalty 12.0871 vs judge 30.4871 (delta +18.4, 2.5223×), Spearman +0.002, exact severity 67.74% / within one level 100.0%, mean gold errors 2.6452 vs judge 5.7419; **single** (n=29): mean gold penalty 4.7069 vs judge 32.8621 (delta +28.1552, 6.9817×), Spearman +0.1321, exact severity 37.93% / within one level 96.55%, mean gold errors 1.0 vs judge 5.6897.
- **By injected error count:** n=1 (same as single above); n=2 (n=17) gold mean 10.2824 vs judge 29.3529 (2.8547×, Spearman +0.0121, exact severity 58.82%, within one level 100%); n=3 (n=8) gold mean 11.05 vs judge 25.125 (2.2738×, Spearman −0.4661, exact 100%, within 100%); n=4 (n=6) gold mean 18.5833 vs judge 40.85 (2.1982×, Spearman +0.2609, exact 50%, within 100%). Construction-gold penalties rise with n (4.71→10.28→11.05→18.58), while the judge's mean penalties are 32.86→29.35→25.13→40.85 (small n per count; non-monotonic); the judge over-penalises single gold ~7× and multi gold ~2.2–2.9×.
- **By target language (Spearman):** de +0.3292, ja +0.2052, es +0.1982, ru +0.0624, en 0.0, zh −0.227, pt −0.5062, fr −0.7963; severity exact ranges 25.0% (de) – 80.0% (ja), within one level 87.5% (de) – 100.0% (all others). Full per-op / per-complexity / per-error-count / per-language gold tables are in §7.4.
- **Positive clean FPR (positives are assumed-clean seeds / claimed improvements):** **60/60 flagged (100%)**; by positive tier: `human` 32/32 (100%, mean penalty 31.625, mean errors 5.75), `better` 28/28 (100%, mean penalty 32.6429, mean errors 5.7857). Whole-document `judge-v1` finds genuine remaining issues in Wikipedia human translations and claimed improvements, so raw judge penalty on positives is large and flag-level FPR cannot discriminate positives from perturbed negatives; the useful signal is penalty magnitude only.

### 7.6 Findings — direct answers (sampled evaluation on counts-mode dataset)

1. **Do positives beat perturbed negatives on the blind MQM judge?** *Not on this sampled run; roughly a coin flip with a slightly negative mean margin.* Positive wins **28/60 = 46.67%** (ties 5 = 8.33%, positive worse 27 = 45.0%); mean penalty 32.1 vs 31.635, mean margin **−0.465** (median 0.0); mean errors 5.7667 vs 5.7167. Every positive and negative is flagged (100% / 100%). **Multi-error negatives (n>=2)** n=31: 13 wins / 2 ties / 16 losses (41.94% win rate, mean margin −1.5774, mean penalties 32.0645 vs 30.4871, mean errors 5.871 vs 5.7419); **single-error negatives** n=29: 15/3/11 (51.72%, +0.7241, 32.1379 vs 32.8621, 5.6552 vs 5.6897). By injected-error count: n=2 n=17 47.06% (+1.4706); n=3 n=8 25% (−8.5); n=4 n=6 50% (−0.9833); each count cell is tiny (6–17 rows), so no monotonic "more errors = harder negative" ordering is established here. In both single and multi rows the judge's baseline error reports on positives swamp the injected-error penalty signal.
2. **Is the BETTER translation better than the human translation (direct quality vs the English anchor)?** *On average slightly yes, but not uniformly; 20 sampled docs (same direct selection as the previous sampled run; scores unchanged/cached).* Mean penalty **30.405 (BETTER) vs 33.6 (human)**, paired mean delta **−3.195** (median 0.0), **9 wins / 3 ties / 8 losses** (45% wins, 15% ties, 40% losses). The 3 ties are all zero-edit identical docs (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`); among the 17 edited docs: **9 wins / 0 ties / 8 losses**. By language BETTER is judged better on average in **pt** (−26.3, 2W/0T/1L), **zh** (−9.0, 2/0/1), **ru** (−5.0, 2/0/1), roughly neutral in **fr** (+0.333, 1/0/2), and worse on average in **de** (+8.333, 0/2/1), **es** (+6.667, 1/1/1), **ja** (+5.5, 1/0/1, n=2). By anchor it helps most on **Vaccine** (−22.33, 5/1/0, n=6) and **Timothy Snyder** (−14.0, 1/0/0, n=1), and is slightly negative on **Marginal cost** (+2.275, n=4), **Poetry** (+5.0, n=5) and **Mount Everest** (+12.5, n=4). Both human and BETTER are flagged 100% (mean errors 6.8 vs 6.05). Note the direct subset is 20/35 docs stratified by target language, not by anchor, so anchor-level and small-language cells are noisy.
3. **Does BETTER work better as the non-English source (vs human translation as source)?** *Not testable with a paired comparison in this sampled subset; unpaired aggregates are mixed/inconclusive.* **Paired matched combos n=0** (no sampled group contains both human-source and better-source triplets sharing the same positive/negative target record; 26 human-only + 26 better-only unmatched groups, 8 anchor rows excluded). Unpaired: human-source triplets n=26, 42.31% wins, mean margin −0.0769; better-source n=26, 46.15% wins, mean margin −1.9577; anchor n=8, 62.5%, +3.125. Because the unpaired comparison uses different negatives/subsets and the paired design has zero groups here, this run provides **no reliable evidence** either way for source-role quality; a larger sample or forcing shared negative pairs is needed to answer the paired question.
4. **Does BETTER work better as the positive tier (vs human translation as positive)?** *In this sampled run better positives had a higher win rate (53.57% vs 40.62%) and a positive mean margin (+1.0 vs −1.7469), but with small n and no matched comparison this is not a robust claim across samples.* Better positives: n=28, 15 wins / 3 ties / 10 losses (53.57%, mean margin +1.0, mean penalties 32.6429 vs 33.6429); human positives: n=32, 13/2/17 (40.62%, mean margin −1.7469, mean penalties 31.625 vs 29.8781). Role×tier cells: `better→better` 69.23% wins / margin +5.7692 (n=13), `better→human` 23.08% / −9.6846 (n=13), `human→human` 46.67% / +1.4 (n=15), `human→better` 36.36% / −2.0909 (n=11), `anchor→human` 75.0% / +12.25 (n=4), `anchor→better` 50.0% / −6.0 (n=4). The judge's score for a target depends on the source text, and both positive tiers are flagged 100%; the sampled subset cannot isolate a positive-tier effect cleanly.
5. **Judge vs construction gold:** detection of "some error" is 100% on both negatives and positives (saturated; FPR 100%), so only penalty magnitude carries signal. Overall Spearman(gold, judge) = **−0.0417** (essentially no monotonic ranking; by target language −0.7963 fr to +0.3292 de); severity exact agreement **53.33%**, within one level **98.33%**. The judge finds and describes errors in all rows and over-estimates construction-gold penalty (3.713× overall; 2.52× for mixed multi vs 6.98× for single gold penalties). Construction-gold penalty scales with injected error count (means 4.71/10.28/11.05/18.58 for n=1/2/3/4), but the judge's mean penalty does not increase monotonically at n=2/3 (32.86/29.35/25.13, n=6–17 per cell) before rising at n=4 (40.85, n=6); per-op correlation is not estimable for most rows (n=1 groups), and gold weight is constant within a single op.

### 7.7 Phase 2 limitations

- **Sampled subset, not a census:** the live evaluation judged a seeded stratified subset of **60/140 triplets and 20/35 direct docs** (`sample_seed=13`, seed/stratify config in `evaluation_sampling`); 80 triplets and 15 direct docs were excluded and never sent to the judge. Metrics describe the sample only; per-op, per-pair, per-anchor, by-error-count, and by-language cells are small (many n=1–6, max n=48 for non_en→non_en) and should not be read as full-dataset estimates. Re-running with `--sample-triplets 0 --sample-direct-pairs 0` (or different configs/seeds) evaluates all/another subset; the selection is deterministic for a given dataset/config/seed.
- **No matched source-role pairs in this sample:** paired `human`-source vs `better`-source comparison has **n_pairs=0** (no selected negative record appears with both source roles), so source-role claims here rest only on unpaired aggregates over different triplets and are inconclusive.
- Single judge pass per input (no repeated sampling/aggregation); reasoning setting fixed (`low`).
- Same-model judge risk: `gpt-6-luna` judges BETTER rows generated by `gpt-6-luna` (self-preference/self-consistency bias possible); no human audit.
- Whole-document judging on very long articles (up to ~168k prompt chars in the sampled inputs): localized perturbations can be diluted by many baseline errors; no segment alignment or sentence-level FSP loop.
- Human translations are current Wikipedia plain-text revisions (not CX raw-MT pairs), assumed clean seeds; the judge finds real residual errors in them, so positives are not error-free.
- Construction-gold negatives now include counts-mode **single-error rows (n=1)** and **multi-error rows with n=2–4 distinct ops in canonical order, mapped non-overlapping final spans, one gold error per op**; gold weight varies with op/severity and n, but per-op Spearman is undefined/low-n within single-op groups, and the judge mostly over-estimates gold penalties and tends to rate minor-gold ops as major. The live sampled triplet mix is 70 single (n=1) + 31 multi (17 n=2, 8 n=3, 6 n=4), so error-count cells are small.
- CJK length normalisation counts CJK characters individually (`word_count`); raw additive penalty totals are not length-normalised in the main comparisons.
- 3 selected direct docs are zero-edit identical-text BETTER rows (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`) → direct ties, deduplicated to one judge call each; the remaining 17 selected edited docs have 9 wins / 8 losses.
- Triplet rows are aggregated as independent samples even when they reuse sources/targets/positives; the paired source-role comparison would control for anchor, language pair, positive tier and negative record, but has n=0 in this counts-mode run (per-role seeded negative selection rarely picks identical negative records within a 60-triplet subset).
- Judge scores are deterministic functions of reported errors, but error type/severity/span assignment is model-judged; scores of the same target vary with the SOURCE text used.
- Per-row provenance refers to the unique deduplicated judge call; usage/cost counts each unique call once, and **82 of the 137 sampled unique inputs were served from the persistent judge content cache at $0** (only **55 live calls** billed this run).

### 7.8 Evaluation artifacts and hashes

Location: `data/evaluations/triplets-8lang-5docs-v1/` (git-ignored; regenerated for this sampled run; the prior sampled evaluation directory was backed up to a temporary location and is not part of the current artifacts). All timestamps/results below are from the live sampled run `2026-12-18T19:09:41Z`.

| file | rows / bytes | sha256 |
|---|---:|---|
| `summary.json` | 188,120 B | `013aa6485cb1c3601c230f7fe4dd924e38b92df7291dcb42f66fed81a99e913a` |
| `usage.json` | 41,837 B | `f483fdef7bd0280f5e358c7e8ac59896007edcd4696d5239e28142e3920c2627` |
| `summary_tables.md` | 29,406 B | `e3327ae4262e9dbee228096a5d5e14e80dd8e46b35faa07d81c021fc0d77d288` |
| `results/triplets.jsonl` | 60 rows / 474,110 B | `cba94e64f3a647ad7cf56d1fe53e23dd60828c032e08bdcbe7f27858aff3ec09` |
| `results/direct_human_vs_better.jsonl` | 20 rows / 134,811 B | `04ec2158f283f6c01955c4005230efbbc2f0073903284eb77beaa98d8672386b` |
| `judge_calls.jsonl` | 55 ledger entries / 35,186 B | `ee4cd742e8c79ccc9cf79923497eb372310e33356a512338afefca1568622ca6` |

Raw result rows include `evaluation_sampling` (collection, configured_sample, sample_seed, stratify_by, total, selected, excluded, subset), `negative_complexity`, `negative_injected_error_count`, `negative_ops`, per-judgment `judge_errors`, derived `judge_score`, gold fields (negatives), outcome/margin and provenance (provider/model/cached/attempts/usage/cost) for each judge key. Summary/usage/tables also carry the resolved `evaluation_sampling` block with selected IDs and per-stratum totals/selected counts.

### 7.9 Joined pair-level export (`judged_pairs.jsonl`) and HF staging bundle

`synth_mqm/evaluate_triplets.py:build_judged_pairs` / `write_judged_pairs` + CLI `scripts/export_judged_pairs.py` join the current counts-mode dataset with the sampled evaluation (offline; does **not** re-run the judge; supports partial/sampled results):

```powershell
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 `
  --evaluation data\evaluations\triplets-8lang-5docs-v1 `
  --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl
```

- **Consistency guarantees (partial-aware):** every occurrence is re-keyed from dataset texts with `judge_input_key(source_lang, target_lang, source_text, target_text)` and must equal its evaluation result's judge key (stale/mismatched evaluation → error); referenced candidate records must exist with matching text/lang; unjudged/failed occurrences raise (never silently dropped); repeated judge keys must agree on score/errors/request_id; duplicate usage references raise. For sampled/partial evaluations, result triplet IDs and direct `(anchor_id, lang)` pairs must be a subset of the dataset, must **exactly match** `evaluation_sampling` `selected_ids` from `summary.json` (top-level and `inputs` copies must agree), and unknown/stale result rows or keys are rejected. Stats include dataset totals, evaluated counts, excluded counts and `partial`.
- **Result:** **60 evaluated triplets** (out of 140; 80 excluded) and **20 direct docs** (out of 35; 15 excluded) → 160 occurrences (60 triplet positive + 60 triplet negative + 20 direct human + 20 direct better) → **137 unique judged pairs** (23 duplicates collapsed), sorted by `judge_key`; **120 triplet usages + 40 direct usages**; 19 pairs have >1 usage (118×1, 15×2, 4×3; max 3 usages/pair); `partial=true`. Each row has `judge_key`, `judge_prompt_version` (`judge-v1`), `schema_version` (`1.0`), `source_lang`, `target_lang`, `source_text`, `target_text`, sorted unique `source_record_ids` / `candidate_record_ids`, sorted unique `usages` (`{"triplet_id","side"}` and/or `{"direct_anchor_id","target_lang","tier"}`), `judge_score`, normalized `judge_errors`, and `judge_provenance` (`request_id`, `provider`, `model`, `cached`, `attempts`, `cost_usd`, `usage`; prompts not embedded).
- **Artifact:** `data/exports/hf-triplets-8lang-5docs-v1/evaluation/judged_pairs.jsonl` — 137 rows, **11,744,482 B**, sha256 `63c909e2d364c7b2536230c93cb89c9c672a1b8497eaef36dfece3c859f6d4c2`; independently re-verified against the rebuilt counts-mode dataset and all 160 evaluation occurrences (0 mismatches; partial stats `60/140 triplets, 20/35 direct docs`; no `gold_positive` key in dataset JSON).
- **HF staging refreshed** (`data/exports/hf-triplets-8lang-5docs-v1/`, git-ignored; **not uploaded** — Supervisor handles upload): 20 files = root `anchors.jsonl`, `candidates.jsonl`, `documents.jsonl`, `triplets.jsonl`, `manifest.json`, `usage.json`, `failures.jsonl`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html`, rewritten HF card `README.md`, `EVALUATION.md` (copy of this report), `EVALUATION_TABLES.md` (copy of sampled `summary_tables.md`), and `evaluation/` containing `judged_pairs.jsonl`, `judged_triplets.jsonl` (copy of sampled `results/triplets.jsonl`), `judged_direct_human_vs_better.jsonl` (copy of sampled `results/direct_human_vs_better.jsonl`), `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl`. Staging passes `validate_triplets.py` (plain and with `.env` secret scan; no leaks) and its judged-pair/hash counts match the artifacts above.
- **Tests:** `tests/test_triplets.py` adds counts-mode config validation (legacy vs counts, duplicate JSON keys, unified ops, bad keys/values/legacy combinations), `all`/numeric/no-repetition/shortfall/exhausted/N=0/disabled generation tests, counts-mode e2e replay + validator + report/reader, validator counts tamper tests; `tests/test_triplet_eval.py` covers evaluation config resolution/overrides, stratified selection, sampled replay metadata, partial judged-pairs export/stale rejection, CLI flags/config, and negative-complexity stratification; total suite **98 passed** (60 pre-existing + 19 `tests/test_triplets.py` + 19 `tests/test_triplet_eval.py`).

## 8. Reproduce

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm/triplets.py synth_mqm/wikipages.py synth_mqm/cli.py synth_mqm/improve.py synth_mqm/perturb.py synth_mqm/anchored.py synth_mqm/evaluate.py synth_mqm/evaluate_triplets.py scripts/validate_triplets.py scripts/validate_dataset.py scripts/export_dataset.py scripts/evaluate_triplets.py scripts/evaluate_datasets.py scripts/export_judged_pairs.py tests/test_triplets.py tests/test_triplet_eval.py
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
# sampling CLI overrides (all = 0 or negative; --no-stratify disables strata):
#   --sample-triplets 60 --sample-direct-pairs 20 --sample-seed 13 [--no-stratify]
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 --evaluation data\evaluations\triplets-8lang-5docs-v1 --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl
uv run python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v1
```
