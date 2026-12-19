# 10 — Multilingual all-to-all triplets (8 languages) + MQM judge evaluation

**Status:** **Grouped HF subsets + live high-quality LLM-perturbation tier complete (2026-12-19).** The triplet dataset `data/datasets/triplets-8lang-5docs-v1/` now has a canonical five-group taxonomy, per-document group counts, exact per-group HF subset files, 2977 candidates (40 `human` positive + 35 `better` + **2692 deterministic `perturbed`** + **210 live `llm_perturbed` pending-audit negatives** across all 40 documents including English), and 140 triplets (127 deterministic-gold + 13 LLM pending-audit). It was rebuilt live with sync `openai`/`gpt-6-luna` (reasoning `low`, concurrency 6, no Batch API): final build elapsed 2491.16 s, cost **$0.25811372**; 35/35 BETTER cached ($0); 140/140 single + 70/70 double LLM rows with verification (140 single + 70 multi; 184 orphaned accepted generation calls; 23 orphaned accepted verifier calls; 1063 failure/skip records); 2692 deterministic negatives unchanged. The refreshed sampled blind MQM-judge evaluation (`judge-v1`, 60/140 triplets + 20/35 direct docs, seed 13, same strata) cost **$0.08768352** (27 live calls + 110 cached hits, 0 failures); the 60 sampled triplets include 50 deterministic-gold + 10 pending-audit LLM negatives. Headline (sampled): positive wins 28/60 (46.67%; ties 5, positive worse 27; mean margin **+1.2017**); deterministic-gold negatives n=50 show 50.0% wins / mean margin +3.022 while pending-audit LLM negatives n=10 show 30.0% wins / mean margin -7.9 (small exploratory subset, excluded from construction-gold agreement); direct human-vs-BETTER means unchanged (BETTER 30.405 vs human 33.6 penalty, 9 wins / 3 ties / 8 losses). Full facts below; **no HF upload was performed**.

Task record: `research/reviews/tasks/grouped-subsets-live-llm-build.md`. Dataset: `data/datasets/triplets-8lang-5docs-v1/`; export: `data/exports/triplets-8lang-5docs-v1.zip`; staging: `data/exports/hf-triplets-8lang-5docs-v1/` (git-ignored, not uploaded).

## 1. Goal and design

The pipeline builds a language-agnostic triplet dataset over eight languages `["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]` where every language can be a triplet source or target (ordered pairs `s→t`, `s≠t`), and the English anchor article is the reference for generating BETTER improvements for the other languages.

| element | current rule |
|---|---|
| `positive` group (`candidate_kind="human"`) | One row per anchor × language. English: anchor article (`role="anchor"`, `label_status="anchor_reference"`). Non-English: human Wikipedia translation (`role="human"`, `label_status="clean_seed_assumed"`). No gold: `annotations.errors=[]`, `annotations.scores=null`. |
| `better` group (`candidate_kind="better"`) | Non-English languages **only**: LLM minimal-edit improvement of the human translation against the English anchor (`improve-v2`; `role="better"`, `label_status="agent_claimed_improvement"`; not gold-scored; `annotations.errors=[]`, `annotations.scores=null`). **English has 0 better rows** (code + validator enforced). |
| `negative_rule_based` group (`candidate_kind="perturbed"`, `negative_family="rule_based"`) | Deterministic per-error-count perturbations of a base row (`base_tier="human"` all 8 languages, `base_tier="better"` non-English where present). `label_status="gold_by_construction"`, exact gold MQM errors + recomputed `scores`; the **only** rows with constructed gold MQM labels. |
| `negative_llm` group (`candidate_kind="llm_perturbed"`, `negative_family="llm"`) | LLM single/multi perturbations of eligible base rows (`llm_perturbation.base_tier`, default/live `"better"`: better row when available else human — so non-English uses `better` and English uses its human/anchor row). `label_status="llm_generated_pending_audit"`, deterministic QC + optional verifier; **pending audit, never gold**. |
| `negative_translation_model` group | **Reserved** for future translation-model negatives (e.g. `candidate_kind="mt_perturbed"`, `negative_family="translation_model"`); mapping/definitions present in `manifest.groups`, **0 rows** in this build, no subset file. |
| triplets | `(source, positive, negative)` where source role is `anchor` if `s=="en"` else configured `human`/`better` filtered by availability; positive tier is `human` if `t=="en"` else configured `human`/`better`; negative is chosen from the target base tier pool (combined deterministic + LLM rows) with `negatives_per_positive=2` (up to 1 multi + remainder single per `(source_role, positive_tier)` combo). Triplets carry `negative_group` (matching the negative row's `group`), `negative_op(s)`, `negative_complexity`, `negative_injected_error_count`, and either `gold_negative` (deterministic) or `llm_negative` (LLM pending audit) — never both, never `gold_positive`. |

## 2. Candidate groups and HF subsets

Canonical order: `positive` → `better` → `negative_rule_based` → `negative_llm` → `negative_translation_model`. Every candidate row carries `group`; negatives also carry `negative_family` (`rule_based`/`llm`/`translation_model`); every triplet carries `negative_group`; every `documents.jsonl` row carries `group_counts` for all five groups.

| group | kind / family | rows | docs with items | subset file | per-doc min/median/max |
|---|---|---:|---:|---|---|
| `positive` | `human` / — | 40 | 40 | `subsets/positive.jsonl` | 1 / 1 / 1 |
| `better` | `better` / — | 35 | 35 | `subsets/better.jsonl` | 0 / 1 / 1 |
| `negative_rule_based` | `perturbed` / `rule_based` | 2692 | 40 | `subsets/negative_rule_based.jsonl` | 36 / 73 / 76 |
| `negative_llm` | `llm_perturbed` / `llm` | 210 | 40 | `subsets/negative_llm.jsonl` | 1 / 6 / 8 |
| `negative_translation_model` | reserved (`mt_perturbed`) / `translation_model` | 0 | 0 | *(no file while empty)* | 0 / 0 / 0 |

- **Subset files:** each non-empty group is written as `subsets/<group>.jsonl`, preserving the full candidate schema and the **exact deterministic candidate order**; the subsets are an exact partition of `candidates.jsonl` by `group` (validator-checked row-for-row). No `subsets/negative_translation_model.jsonl` is created while the group is empty.
- **`subsets/document_groups.jsonl`** (always written): one row per document (40 rows, same order as `documents.jsonl`) with document metadata/attribution/text/stats, `group_counts` (all five groups), and `group_record_ids` per group. `documents.jsonl` carries `group_counts` too.
- **English exception:** all 5 English docs have `group_counts.better == 0` and `group_counts.positive == 1`; since the live LLM tier includes English human/anchor bases, all 5 English docs have `group_counts.negative_llm > 0` (6, 6, 4, 7, 6 = 29 English LLM rows), and all 40 docs have `negative_llm > 0`. Group note/README/REPORT/reader state that `better` excludes English while `negative_llm` is allowed for English.
- **Manifest:** `groups` block contains `order`, `definitions` (mapping/description/reserved flag for all five groups), `counts`, `docs_with_items`, `per_doc_count_stats`, `subset_files`, `document_groups_file="subsets/document_groups.jsonl"`, `reserved_empty_groups`, and a note; `counts` adds `by_group`, `by_negative_family`, `by_triplet_negative_group`; `files` includes every root file plus every written subset and `document_groups.jsonl` with rows/bytes/sha256. Existing non-group fields remain.
- **Validator (`scripts/validate_triplets.py`):** validates `group`/`negative_family`/`negative_group` mappings, per-document `group_counts` vs actual rows, subset exact partition/order/hashes/rows/bytes, `document_groups.jsonl` consistency (metadata, counts, record IDs), English docs have 0 better, reserved group has 0 rows and no file, and `manifest.groups`/`files` entries. Pre-group datasets (missing `groups` block/group fields) remain accepted; legacy pre-group LLM eligibility (non-English human+better) is preserved for old datasets lacking `base_tier`.
- **Exporter (`scripts/export_dataset.py`):** the generic zip exporter now includes every regular file recursively (sorted relative posix paths, deterministic timestamp), so `subsets/*.jsonl` are inside `data/exports/triplets-8lang-5docs-v1.zip` (15 entries) and verified byte-identical; `verify_zip` detects missing/extra/tampered subset files.

## 3. LLM perturbation tier (paper-quality config; pending audit, NOT gold)

`configs/triplets-8lang.json` now has:

```json
"llm_perturbation": {
  "enabled": true,
  "counts": {"1": 140, "2": 70},
  "base_tier": "better",
  "ops": ["negation", "antonym", "hypernym", "gender_pronoun", "tense", "aspect", "case",
          "preposition_article", "pos_shift", "interrogative", "omit_conjunction", "omit_subject",
          "omit_ne", "plausible_insert", "mask_infill", "unit_substitution",
          "terminology_substitution", "modality_change", "lexical_consistency",
          "tense_consistency", "conjunction_substitution"],
  "seed": 13,
  "verify": true
}
```

- **Config semantics/validation:** `enabled` boolean (default false); `verify` boolean (default true); `base_tier` must be one of `"better"` (default), `"human"`, `"both"` — strict validation rejects unknown/invalid values; `counts` maps canonical positive-integer strings `"1"`..`"n"` (`n <= len(ops)`) to `"all"` or non-negative integers (`enabled=true` requires non-empty counts); `ops` is a non-empty unique list of raw `LLM_OPS` keys (live: all **21**); `seed` integer or null (13 live). Unknown keys/types/duplicates/unknown ops are rejected on config load and by the validator.
- **English eligibility & `base_tier` selection:** English human/anchor base rows are eligible for LLM perturbations; `base_tier` controls which base rows are used:
  - `"better"` (default/live): **one base per document** — use the document's `better` row when present, else fall back to `human`. Non-English docs use `better` (35 rows); English docs (no better row) use their `human`/anchor row (5 rows) → **40 eligible bases** live. Non-English docs missing a better row would also fall back to human.
  - `"human"`: only human base rows (all 8 languages).
  - `"both"`: both human and better base rows (previous behavior; 75 bases live).
  Manifest `config.llm_perturbation` and `negatives.llm_perturbation.config` include `base_tier`; `negatives.llm_perturbation.base_tier` and `base_rows_total` reflect the selected eligible set (live: `"better"`, 40); per-n combination totals / sampling use the eligible set. Validator enforces allowed config value, the selected base tier for every LLM row and every per-base stats entry (under `"better"`: English → human, non-English with better → better, non-English without better → human; `"human"` only human; `"both"` either), and rejects LLM rows for ineligible bases.
- **Catalogue / MetaDocEval-inspired QC (21 ops):** `synth_mqm/llm_perturb.py` defines 21 ops with MQM category/subcategory/severity, instruction, research origin, mandatory `max_levenshtein_ratio` (default 0.20; tense/aspect/tense_consistency/interrogative 0.30; plausible_insert/mask_infill 0.35; omit_subject/omit_ne 0.25) and `edit_shape`; `gender_pronoun` follows MetaDocEval PRO anaphoric-pronoun constraints; the three MetaDocEval-style ops `lexical_consistency`, `tense_consistency`, `conjunction_substitution` are included. `validate_llm_perturb_payload` enforces thresholds, no-op/line-break/length/bracket rules, difflib single-hunk validation, and op-shape/word-count checks, returning QC metadata (`similarity`, `levenshtein_ratio`, `max_levenshtein_ratio`, `sentence_words`, `edit_shape`, `qc_checks`).
- **Prompts & verifier:** single-edit system prompt (`perturb-v1`) for `src != tgt` is a professional linguist and `source->target` translation post-editor; **for `src == tgt` (English target) it treats the model as a professional English linguist and target-language editor** (no "en->en translation post-editor"). The user prompt passes up to 2 neighbouring prose sentences of target-language context (marked "context only — do not edit"), the op instruction/QC constraint, and "skip rather than force an edit". The second-pass verifier prompt/schema (`PERTURB_VERIFY_SCHEMA`, `perturb-verify-v1`) is language-neutral ("independent professional linguist and language-quality verifier"; original sentence / target language, no translation-only wording); with `verify=true` (live) every candidate passing deterministic QC must also pass an independent verifier call (`<generation_rid>:verify`, `kind="llm_perturb_verify"`) before acceptance.
- **Single-error rows (n=1):** selects an eligible unique prose-like sentence (10–40 CJK-aware words, not overlapping prior errors/edited intervals), calls generator with context, validates QC, splices the edit, maps spans, tags requested errors/scores; record id `<anchor>:<lang>:<base_tier>:llm_<op>`; `complexity="single"`, `n_injected_errors=1`, `group="negative_llm"`, `negative_family="llm"`.
- **Multi-error rows (n>=2):** sequential composition of n **distinct** LLM ops in canonical configured ops order on one base (unordered op-subset combinations; canonical op order; no repeated `(base, op-subset)`; no duplicate `candidate_text` per base across base/deterministic/LLM rows). Each step picks a unique sentence outside existing error spans/edited sentence intervals, validates/splices, maps previous spans through unchanged prefix/suffix, rejects conflicts/mapping mismatches/overlaps. Row: `perturbation_ops=["llm_<op1>", ...]`, `n_injected_errors=n`, `complexity="multi"`, `perturbation="+".join(ops)`, record id `<anchor>:<lang>:<base_tier>:llm_multi_<seq>_<perturbation>`.
- **Labels/schema (NOT gold):** every LLM row has `annotations.label_status="llm_generated_pending_audit"`; requested LLM error type/severity/weight and exact spans are mechanically verified and replayable from `annotations.llm.edits` (each edit records `op`, `perturbation`, `original_sentence`, `edited_sentence`, `note`, `similarity`, `orig_start`, `orig_end`, `provenance{provider,model,request_id,cached}`, `qc{similarity,levenshtein_ratio,threshold,checks}`, `verifier{provider,model,request_id,cached,valid,reason}` or null when verify=false); `annotations.llm.quality_control` records `qc_version="metadoceval-qc-v1"`, `verified`, `verify`, ops/thresholds/edit shapes, prompt/verify versions; computed `annotations.scores` are for claimed errors only — **never gold_by_construction**; `gold_negative`/`gold_positive` absent. Manifest `label_trust.llm_generated_pending_audit` states pending audit/not gold.
- **Scheduling/stats:** for each n, `"all"` attempts every `(base, op-subset)` once; numeric N samples distinct combos seeded round-robin over shuffled bases/op-subset queues without replacement and stops at N accepted rows, recording honest `shortfall`/`exhausted`; `0` generates none; disabled/`--no-llm` makes no calls/rows. `manifest.negatives.llm_perturbation` records `config` (incl. `base_tier`), `base_tier`, `per_n` (requested/generated/shortfall/exhausted/total & attempted/unattempted combos/attempts/skip counts/k-ops-combo distributions/per-base counts/attempts/combinations/pool sizes/by_lang/coverage/passes/call stats/orphans), totals, `base_rows_total`, call summary (flat + generation/verification), orphaned request IDs; REPORT.md and reader.html show base_tier, per-n tables and pending-audit warnings.
- **Calls/failures/orphans:** generation calls `kind="llm_perturb"` and verifier calls `kind="llm_perturb_verify"` are logged with provider/model/usage/cost; skipped/rejected calls appear in `failures.jsonl` with `request_id`/`op` (no-call no-eligible-sentence combos are manifest-only skips). Accepted calls from attempts later rejected/retried or from multi rows failing at a later step remain billed and are disclosed as `orphaned_accepted_calls`/`orphaned_request_ids` (generation and verification separately). `--no-llm` skips BETTER and LLM perturbations.
- **Triplet integration:** LLM negative rows join the negative pool (`neg_rows`); existing deterministic selection quota applies to combined pools. Triplets referencing LLM rows carry `negative_group="negative_llm"`, `negative_op(s)`/complexity/error count, `llm_negative` payload (`label_status="llm_generated_pending_audit"`, matching errors/scores/penalty_total/error_count), **no `gold_negative`**; deterministic triplets keep `negative_group="negative_rule_based"`, `gold_negative`, no `llm_negative`.
- **Validator & evaluation compatibility:** validator independently replays each LLM edit from `base_text` (single-edit payload, QC metadata, verifier provenance, final errors/spans/weights/scores/non-overlap), checks call/failure/orphan stats, orphan request IDs, config/base_tier eligibility, and tamper cases. `synth_mqm/evaluate_triplets.py` evaluates mixed gold+pending datasets: LLM-negative triplets are labelled `llm_generated_pending_audit` (gold fields null/empty), **never `gold_by_construction`**, and are excluded from construction-gold agreement/groupings (counts reported in `pending_audit_negatives`/`n_pending_audit_excluded`); result rows now include `negative_group` and summary/tables include `by_negative_group` alongside `by_negative_complexity`/`by_negative_injected_error_count`; `build_judged_pairs` works on the mixed sampled evaluation.
- **Offline tests:** `tests/test_llm_perturbation_triplets.py` (10 tests) covers live config/catalogue, config validation (`verify`, `base_tier` enum/default), unit generation default `"better"` with English base rows, **all three base_tier modes + fallback + missing default**, skip/reject/retry/no-sentence/orphan disclosure, new-op QC, verifier accept/reject/retry/orphans, replay e2e with English LLM rows + validator + report/reader, verify=false, no-llm, and tamper cases (QC/verifier/usage/manifest/base_tier eligibility). `tests/test_validators.py` adds prompt wording assertions for English target editor + language-neutral verifier. `tests/test_triplet_groups.py` (2 tests) covers grouped schema/subsets/document_groups/partitions/English no-better/validator and tamper cases (group/family/triplet negative_group mismatch, subset missing/extra/tampered, group_counts/document_groups mismatch, manifest groups/files tamper). `tests/test_triplet_eval.py` covers mixed gold/LLM evaluation, `negative_group` breakdown, pending-audit exclusion and partial judged-pairs export. Full suite: **116 passed**; scoped ruff clean.

## 4. Deterministic negative tier (counts mode; unchanged counts)

Config: `multi_perturbation = {"enabled": true, "counts": {"1":"all","2":1000,"3":500,"4":250}, "ops": [14 unified ops incl. punct_add], "seed": 13}`; `triplets.negative_ops` equals `multi_perturbation.ops`; `multi_negatives_per_positive=1`; `pairs_per_anchor=4`, `negatives_per_positive=2`; `untranslated_insert` excluded. 75 base rows (40 human + 35 better). `n=1` uses the single schema; `n>=2` sequentially composes n distinct ops in canonical order with mapped non-overlapping spans, no repeated `(base, op-subset)`, no duplicate candidate text per base across base/deterministic/LLM rows, bounded deterministic retries, honest shortfall/exhausted. Per-n stats in `manifest.negatives.multi_perturbation.per_n` (aliased at `negatives.per_n`):

| n | mode / value | requested | generated | shortfall | exhausted | total possible combos | combos attempted | attempts | skip reasons | bases covered | passes |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| 1 | all | all | 942 | 0 | true | 1,050 | 1,050 | 1,050 | `skipped_unavailable` 108 | 75 | — |
| 2 | numeric 1000 | 1000 | 1,000 | 0 | false | 6,825 | 1,451 | 1,468 | `conflict_overlap` 20, `skipped_unavailable` 448 | 75 | 14 |
| 3 | numeric 500 | 500 | 500 | 0 | false | 27,300 | 1,170 | 1,192 | `conflict_overlap` 28, `skipped_unavailable` 664 | 75 | 7 |
| 4 | numeric 250 | 250 | 250 | 0 | false | 75,075 | 1,107 | 1,149 | `conflict_overlap` 55, `overlap_after_mapping` 1, `skipped_unavailable` 843 | 75 | 4 |

Total deterministic = **2692** (1432 human-base + 1260 better-base; complexity single 942 / multi 1750); candidate total by language: en 220 (40 human + 29 LLM + deterministic en-base? see manifest), fr 403, de 404, pt 406, es 408, zh 362, ja 368, ru 406.

## 5. Wikimedia acquisition

Unchanged from the 2026-12-17 acquisition (described in the previous revision of this document): 5 anchors × 8 languages = 40 documents from MediaWiki API plain-text extracts with per-language title/URL/revision id/timestamp; no substitutions; raw cache reused (0 HTTP requests during build). The 5 preferred titles are *Marginal cost* (Business & economics), *Timothy Snyder* (History), *Mount Everest* (Geography & environment), *Poetry* (Literature & writing), *Vaccine* (Medicine & Health). Human translations are current Wikipedia article revisions, not CX raw-MT pairs. In this revision `documents.jsonl` additionally carries per-document `group_counts` (hash changed accordingly); anchor metadata/revisions unchanged (`anchors.jsonl` hash unchanged).

## 6. Live build facts (2026-12-19)

Command (live, synchronous, no Batch API):

```powershell
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6
```

- **Artifact:** `data/datasets/triplets-8lang-5docs-v1/` — created `2026-12-19T07:17:12Z`, manifest elapsed **2491.16 s** (log wall 2493.6 s), pipeline v0.2.0, schema 1.0, seed 13, backend `openai`, model `gpt-6-luna`, reasoning `low`, concurrency 6.
- **Cost/spend:** final build **$0.25811372** (`manifest.llm.cost_usd`; `usage.json.summary.cost_usd`; `cost_complete: true`, `unpriced_calls: 0`, `batch=false`). Breakdown: BETTER 35 cached hits **$0** (0 tokens); LLM-perturb generation 1366 requests / 464 accepted / 875 skipped / 27 rejected, 564,504 input (1,120 cached-input / 2,209 cache-write), 263,205 output (205,648 reasoning), 827,709 total tokens, **$0.18800732**; verifier 464 requests / 303 accepted / 161 rejected, 291,104 input, 81,992 output (66,765 reasoning), 373,096 total tokens, **$0.07010640**. Total usage: 1865 requests = 802 accepted + 875 skipped + 188 rejected; 724 cached hits; 855,608 input tokens (1,120 cached-input / 2,209 cache-write), 345,197 output tokens (272,413 reasoning), 1,200,805 total tokens. `failures.jsonl`: 1063 records = 875 `llm_perturb` skipped + 27 `llm_perturb` rejected + 161 `llm_perturb_verify` rejected. **Superseded interim run:** an earlier live build started before the scope addendum (old non-English-only LLM eligibility) completed and was discarded/replaced under the addendum; its external spend was **$0.4383776** (not in this artifact's `usage.json`). Total research spend across both builds = **$0.69649132**.
- **Config:** languages `["en","fr","de","pt","es","zh","ja","ru"]`; `source_roles=["human","better"]`; `positive_tiers=["human","better"]`; `pairs_per_anchor=4`; `negatives_per_positive=2`; `multi_negatives_per_positive=1`; deterministic `counts={"1":"all","2":1000,"3":500,"4":250}`, unified 14 ops, seed 13; **`llm_perturbation`: enabled true, counts `{"1":140,"2":70}`, `base_tier="better"`, 21 ops, seed 13, verify true**; evaluation `sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`.
- **Anchors/documents:** 5 anchors × 8 = 40 docs; no substitutions; raw cache reuse (5 langlink + 40 page cache hits). Revision ids unchanged (see prior section/manifest).
- **BETTER:** 35/35 accepted non-English docs (fr/de/pt/es/zh/ja/ru 5 each), 35 cached hits, 0 new tokens/cost, no better for English; 99 edits, 1 ignored no-op, 5 docs with 0 edits (same texts as before).
- **Candidates:** **2977 rows** = 40 `human` (`positive`) + 35 `better` + **2692 `perturbed`** (`negative_rule_based`) + **210 `llm_perturbed`** (`negative_llm`, pending audit). Groups/coverage as in section 2. By label status: `anchor_reference` 5, `clean_seed_assumed` 35, `agent_claimed_improvement` 35, `gold_by_construction` 2692, `llm_generated_pending_audit` 210. By complexity: single 1082 (942 deterministic + 140 LLM), multi 1820 (1750 deterministic + 70 LLM). By injected error count: 1→1082, 2→1070 (1000 deterministic + 70 LLM), 3→500, 4→250. Nuance: deterministic counts unchanged (2692; n=1 942, n=2 1000, n=3 500, n=4 250; 1432 human-base + 1260 better-base). LLM tier: **210 rows = 140 single (n=1) + 70 multi (n=2)**, shortfall 0 both; eligible bases 40 (35 better + 5 English human); per-language LLM rows: en 29 (all human base), fr 24, de 21, pt 28, es 28, zh 22, ja 28, ru 30 (all `better` base outside en); all 40 docs have `negative_llm > 0`; 29 English LLM rows across the 5 English docs. Single rows use 20 distinct raw ops (no single `lexical_consistency` accepted; all 21 ops appear across n=1+n=2; n=2 uses all 21). Orphans: **184 accepted generation calls** (82 in n=1, 102 in n=2) and **23 accepted verifier calls** (all in n=2), disclosed with request IDs in `manifest.negatives.llm_perturbation`.

**LLM per-n details (`manifest.negatives.llm_perturbation.per_n`):**

| n | value | generated | shortfall | exhausted | combos per base | total possible | combos attempted | attempts | gen calls (acc/skip/rej) | verify calls (acc/rej) | orphan gen/verify | bases covered | passes | skip reasons |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| 1 | 140 | 140 | 0 | false | 21 | 840 | 182 | 611 | 222 / 371 / 18 | 140 / 82 | 82 / 0 | 40 | 5 | rejected 1, skipped 35, verifier_rejected 6 |
| 2 | 70 | 70 | 0 | false | 210 | 8,400 | 131 | 755 | 242 / 504 / 9 | 163 / 79 | 102 / 23 | 36 | 4 | skipped 53, skipped_no_sentence 2, verifier_rejected 6 |

- **Triplets (140):** 20 ordered pairs (4/anchor), no skipped combos/fallbacks. Source role anchor 8 / human 66 / better 66; positive tier human 76 / better 64; direction en→non-en 8 / non-en→en 12 / non-en→non-en 120; anchor distribution 28 each; complexity multi 70 / single 70; error counts 1→70, 2→46, 3→15, 4→9. **`negative_group`: `negative_rule_based` 127 + `negative_llm` 13**; LLM-negative triplets = 9 single (n=1) + 4 multi (n=2); by target language fr 3, de 3, pt 2, zh 1, en 1, ru 1, es 1, ja 1 (1 target-language-English LLM-negative triplet; 12 English-target triplets total); by source role anchor 1 / human 5 / better 7. Deterministic-gold 127 carry `gold_negative` and no `llm_negative`; LLM 13 carry `llm_negative` and no `gold_negative`; no `gold_positive` anywhere.
- **Files (`manifest.files`, sha256):**
  - `documents.jsonl`: 40 rows, 1,388,431 B, `de0c5d9e404c5b8f3f3ebfb0554543fbb56b83bfb79738d639e297b43daa7b49`
  - `anchors.jsonl`: 5 rows, 11,235 B, `b4bd1d5abc59a01392371c1eab9359632388f1de2f07027ddfeb9002848940a5` (unchanged)
  - `candidates.jsonl`: 2977 rows, 209,604,880 B, `c65c0c4f674a497aabb167a4cb18fbd60152c1df3f7d83734bada3add0ef80d5`
  - `triplets.jsonl`: 140 rows, 15,519,530 B, `cc2fbe1f1c1eab03911de43dae7ffe22e194ce765c032d4e569feb5c1063ac40`
  - `subsets/positive.jsonl`: 40 rows, 1,414,691 B, `ecbd70b032e758fce833795b1ccf59de6c85b55b350105df6515fc7b563e4aac`
  - `subsets/better.jsonl`: 35 rows, 3,461,817 B, `cfa1a433a51ef91c7aa79847c053fd04a79ba3bf6779d2b8222dd154e7c83d50`
  - `subsets/negative_rule_based.jsonl`: 2692 rows, 188,809,062 B, `764a01e9c8fae2b50e40b851113fbfc1b7fa0298eeb65fd48263b2d435a89445`
  - `subsets/negative_llm.jsonl`: 210 rows, 15,919,310 B, `fa2608b6efaa58c779e6df6c1972c5d6bd0b6a70a10e3287b6efd573ca6adc6d`
  - `subsets/document_groups.jsonl`: 40 rows, 1,570,116 B, `d362da34837f9a56ad9a2ae209f7a81b5b46e61dca70d0b84c146d55db1c615c`
  - `manifest.json`: 1,304,761 B, `e25b30f94407096c9704d9a270909b3a0361848f41034f197d65b5d32a66c0ee`
  - `usage.json`: 1,936,867 B, `93d1b8cb23dee96228702e8c25ff5f4c55a83082c53d2f940527eb41be6284e6`
  - `failures.jsonl`: 738,396 B, `30a18f4930d7c0e9da6b01cb3ecd6121482e97206dfa160f1f29e4cabf4da5ce`
  - `REPORT.md`: 36,229 B, `98f102231ac6b80769625f64817c27307387e2045d706209862a90e971d14807`
  - `LICENSE-DATA.md`: 1,327 B, `63dfc7175005b666f9ca6f88c7c5b00e32df808005790978bb5c1b390874cab8`
  - `reader.html`: 903,787 B, `c0fd26455f8f63b755f1b8bbdfd629d280738db2fad82181cf04cca91a21fced`
- **Validation:** `uv run python scripts/validate_triplets.py data/datasets/triplets-8lang-5docs-v1` **OK** and `uv run --env-file .env python scripts/validate_triplets.py ...` **OK** (secret scan; no leaks); `scripts/validate_dataset.py` delegates and OK: 40 documents, 2977 candidates, 140 triplets, all integrity checks passed (groups/subset partitions/document_groups/hashes, LLM base_tier eligibility/QC/verifier/replay/stats, deterministic stats, triplets, secret scan). Legacy pre-group backup dataset also validates.
- **Export:** `uv run python scripts/export_dataset.py data/datasets/triplets-8lang-5docs-v1` → `data/exports/triplets-8lang-5docs-v1.zip` **118,292,193 B**, sha256 `94c7ef0fb9fd92e2b97c02b1cf1ea328eda144c879be6f5020c007696dbde257`; sidecar matches; `verify_zip` OK (15 entries byte-identical incl. 5 `subsets/` files). Existing anchored/wiki/replay exports unchanged.
- **Tests / lint:** full suite **116 passed**; scoped ruff clean on touched Python files (`synth_mqm/triplets.py`, `synth_mqm/llm_perturb.py`, `synth_mqm/evaluate_triplets.py`, `scripts/validate_triplets.py`, `scripts/export_dataset.py`, `tests/test_triplets.py`, `tests/test_triplet_groups.py`, `tests/test_llm_perturbation_triplets.py`, `tests/test_triplet_eval.py`, `tests/test_validators.py`).

## 7. Label trust and scoring conventions

| label_status | rows | meaning |
|---|---|---|
| `anchor_reference` | 5 (English `human`) | assumed-clean English anchor reference; no constructed gold MQM score (`errors: []`, `scores: null`); eligible for LLM negatives in this build |
| `clean_seed_assumed` | 35 (non-English `human`) | human Wikipedia revision; assumed-clean seed/positive; no constructed gold MQM score; residual errors may exist |
| `agent_claimed_improvement` | 35 (non-English `better`) | LLM minimal-edit improvement against English anchor; claimed, not audited; no constructed gold MQM score |
| `gold_by_construction` | 2692 (`perturbed`, `negative_rule_based`) | deterministic per-error-count perturbation (n=1 single; n>=2 canonical op-subset multi); constructed gold MQM errors/scores only here |
| `llm_generated_pending_audit` | 210 (`llm_perturbed`, `negative_llm`) | LLM single/multi perturbations with deterministic QC + independent verifier; requested labels/spans/scores mechanically verified and replayable but **pending independent audit — never gold** |

Gold MQM annotations/scores exist **only on deterministic perturbed negatives** (`candidates.jsonl` `perturbed` rows and `triplets.jsonl` `gold_negative`). Positives (`human`/`better`, including English anchor) carry `annotations.errors: []`, `annotations.scores: null`; `gold_positive` is forbidden/absent everywhere. LLM-perturbed rows carry computed scores for requested LLM errors but are pending audit and excluded from gold agreement. MQM weights: critical 25, major 5, minor 1, minor fluency/punctuation 0.1; CJK-aware word count.

## 8. Limitations and caveats

- LLM negatives are **pending audit** (210 rows / 13 triplets): deterministic QC + verifier prove mechanical edit/span validity, not true error-type presence; treat `negative_llm` as unlabeled/pending, never as gold, until independent audit.
- Live LLM tier accepted many discarded attempts (1063 failures/skips; 184 generation + 23 verifier orphaned accepted calls, billed and disclosed); final build cost $0.25811372; an earlier superseded old-rule interim run spent $0.4383776 (total research spend $0.69649132). No Batch API used.
- English has no `better` rows; English LLM negatives use English human/anchor bases (`base_tier="human"`); English-target prompt is a target-language editor prompt.
- `negative_translation_model` is reserved empty (0 rows, no subset file; documented in manifest definitions/README); no translation-model negatives generated.
- Deterministic counts mode has 2692 rows over 75 bases (14 unified ops); `"all"` at large n is combinatorially expansive; numeric N is seeded round-robin with honest shortfall; yield varies by script/language. Unchanged from previous revision.
- Human translations are current Wikipedia plain-text revisions (2026-12-17; not CX raw-MT pairs); two cells are short stubs, some articles very large. Positives are not gold-scored; judge is single-pass, whole-document, same-model-family; no human audit; construction gold is not independent human MQM.
- Sampled evaluation covers only 60/140 triplets and 20/35 direct docs (80 triplets + 15 direct docs excluded); small cells (e.g. LLM-negative n=10, error-count n=4 = 4) are exploratory. Judge flags 100% of positives and negatives, so binary detection/FPR are saturated; only penalty magnitude separates.
- Dataset size: candidates 209.6 MB, deterministic subset 188.8 MB, LLM subset 15.9 MB, triplets 15.5 MB, manifest 1.30 MB, export zip 118.3 MB; full document texts are embedded per row.
- Staging is refreshed locally under `data/exports/hf-triplets-8lang-5docs-v1/`; **no HF upload performed** (Supervisor uploads after QC).

## 9. Phase 2 — blind MQM-judge evaluation (sampled refresh, 2026-12-19)

### 9.1 Setup, blindness, sampling, dedupe and cost

Implementation: `synth_mqm/evaluate_triplets.py` + `scripts/evaluate_triplets.py`; blind `judge-v1` system prompt (`build_judge_system_prompt`, sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`), schema `mqm_judge`, validator `validate_judge_payload`. Prompts contain only language names + SOURCE/TARGET texts (no role/tier/op/gold/ids). Scores derived algorithmically via `score_judge_errors`/`score_errors` (weights above; CJK-aware word count). Sampling config resolved from `--config configs/triplets-8lang.json`: **`sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`**. Selection algorithm is deterministic seeded round-robin over seeded-shuffled strata with seeded within-stratum shuffles (direct docs map `target_lang`→doc `lang`, keep `anchor_id`, constants for non-applicable keys). Guard: `--max-cost-usd 2.0`, `--max-consecutive-failures 5`; neither triggered.

- **Live command:** `uv run python scripts/evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0`
- **Run:** generated `2026-12-19T07:34:32Z`; 0 failures; 137/137 unique judge inputs accepted; **27 live calls + 110 cached hits**; input 612,032 (cache-write 611,951) / output 22,363 (reasoning 12,203) / total 634,395 tokens; **cost $0.08768352** (`cost_complete: true`); `judge_calls.jsonl` ledger = 27 billed calls (same tokens/cost); budget live cost $0.08768352 of $2.00, `stopped=false`, `executed_keys=137`, `unexecuted_keys=0`.
- **Sampled subset:** **triplets 60/140 selected (80 excluded)** in 68 strata — **50 `negative_rule_based` + 10 `negative_llm`** (pending audit); 31 multi (17 n=2, 8 n=3, 6 n=4) + 29 single; error counts n=1 29 / n=2 19 / n=3 8 / n=4 4; by negative_group×complexity: rule_based multi 28 / single 22, llm single 7 / multi 3; source_role anchor 8 / human 26 / better 26; positive_tier human 32 / better 28; target_lang ru 11, zh 10, de 8, pt 8, fr 7, es 7, ja 5, en 4; 47 distinct negative op labels (31 multi combinations + 16 single ops). **Direct docs 20/35 selected (15 excluded)** in 7 target-language strata (fr/de/pt/es/zh/ru 3 each, ja 2; by anchor vaccine 6, poetry 5, marginal-cost 4, mount-everest 4, timothy-snyder 1; identical zero-edit docs `en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`). Outputs record `evaluation_sampling` metadata/selected IDs.
- **Inputs:** 60 selected triplets × (positive, negative) = 120 occurrences + 20 selected direct docs × (human, better) = 40 occurrences = **160 occurrences → 137 unique judge inputs** (23 duplicates collapsed: 18 within triplets, 3 within direct, 2 shared; unique triplet inputs 102 = 42 positive + 60 negative; unique direct 37; prompt chars total unique 9,177,325 / max 168,674). Excluded rows never sent to judge.

### 9.2 Triplet evaluation (60 sampled, all judged)

Definitions: positive wins if `positive_penalty < negative_penalty`; margin = `negative_penalty - positive_penalty` (higher = positive better).

| metric | value |
|---|---:|
| triplets / judged / failed | 60 / 60 / 0 |
| positive wins / ties / positive worse | 28 / 5 / 27 |
| positive win % / tie % / positive worse % | 46.67 / 8.33 / 45.0 |
| mean positive penalty / median | 32.1 / 25.0 |
| mean negative penalty / median | 33.3017 / 26.5 |
| mean margin / median margin | +1.2017 / 0.0 |
| mean positive errors / negative errors | 5.7667 / 6.1167 |
| positive flagged % / negative detection % | 100.0 / 100.0 |

**By negative group (HF subset):**

| negative_group | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `negative_llm` (pending audit) | 10 | 3 | 30.0 | 2 | 5 | 28.9 | 21.0 | -7.9 | -2.5 | 5.3 | 3.8 |
| `negative_rule_based` (gold) | 50 | 25 | 50.0 | 3 | 22 | 32.74 | 35.762 | +3.022 | +0.5 | 5.86 | 6.58 |

**By negative complexity:**

| negative_complexity | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 29 | 15 | 51.72 | 4 | 10 | 32.1379 | 35.3793 | +3.2414 | +5.0 | 5.6552 | 6.0 |
| multi | 31 | 13 | 41.94 | 1 | 17 | 32.0645 | 31.3581 | -0.7065 | -3.0 | 5.871 | 6.2258 |

**By injected error count:**

| n | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 29 | 15 | 51.72 | 4 | 10 | 32.1379 | 35.3793 | +3.2414 | +5.0 |
| 2 | 19 | 7 | 36.84 | 1 | 11 | 36.4737 | 31.1579 | -5.3158 | -3.0 |
| 3 | 8 | 3 | 37.5 | 0 | 5 | 27.5 | 25.0 | -2.5 | -4.5 |
| 4 | 4 | 3 | 75.0 | 0 | 1 | 20.25 | 45.025 | +24.775 | +8.0 |

**By source role:** `anchor` n=8, 6 wins / 0 ties / 2 worse (75.0%, margin +11.875, mean penalties 31.25 vs 43.125); `human` n=26, 11/4/11 (42.31%, +3.7308, 31.3846 vs 35.1154); `better` n=26, 11/1/14 (42.31%, -4.6115, 33.0769 vs 28.4654).
**By positive tier:** `human` n=32, 15 wins / 2 ties / 15 worse (46.88%, margin +3.7531, 31.625 vs 35.3781); `better` n=28, 13/3/12 (46.43%, -1.7143, 32.6429 vs 30.9286).
**By direction:** `en->non_en` n=8, 75.0%, +11.875; `non_en->en` n=4, 75.0%, +34.75; `non_en->non_en` n=48, 39.58%, -3.3729.
**Source-role paired comparison:** **n=0 matched groups** in this sampled subset (26 human-only + 26 better-only unmatched; 8 anchor rows excluded; 0 unjudged matched); paired metrics null/zero; unpaired role aggregates compare different triplets and are inconclusive.

### 9.3 Direct human-vs-BETTER quality (SOURCE = English anchor; 20 sampled docs, all judged)

Mean human penalty **33.6** (median 30.5) vs BETTER **30.405** (median 28.0); paired mean delta **-3.195** (median 0.0); **9 wins / 3 ties / 8 losses** (45% wins, 15% ties, 40% losses; human wins 8). The 3 ties are zero-edit identical docs (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`); among 17 edited docs: 9 wins / 0 ties / 8 losses. Mean judged errors human 6.8 vs BETTER 6.05; both flagged 100%. By language (n=3 each except ja n=2): pt delta -26.3 (2W/0T/1L), zh -9.0 (2/0/1), ru -5.0 (2/0/1), fr +0.333 (1/0/2), de +8.333 (0/2/1), es +6.667 (1/1/1), ja +5.5 (1/0/1). By anchor: vaccine -22.333 (5W/1T/0L, n=6), timothy-snyder -14.0 (1W/0T/0L, n=1), marginal-cost +2.275 (1/1/2, n=4), poetry +5.0 (1/1/3, n=5), mount-everest +12.5 (1/0/3, n=4). Direct scores/results are unchanged from the previous sampled run (same 20 docs; hash `04ec2158…`).

### 9.4 Judge vs construction gold (50 sampled deterministic-gold negatives; 10 pending-audit LLM negatives excluded)

- **Overall:** detection 100% (50/50 flagged, penalty > 0 100%); mean gold penalty **8.962** (median 5.55) vs judge **35.762** (median 30.0), ratio 3.9904×; mean delta +26.8; **Spearman -0.1916**; severity exact **66.0%** / within one level **92.0%**; mean judge errors 6.58 vs gold 1.88. `n_pending_audit_excluded=10` (10 LLM-negative triplets judged but excluded; never gold).
- **By complexity:** multi n=28, gold 11.8536 vs judge 32.575 (ratio 2.7481×, Spearman -0.2229, exact 78.57%, within 100%); single n=22, gold 5.2818 vs judge 39.8182 (7.5388×, Spearman +0.0917, exact 50.0%, within 81.82%).
- **By injected error count:** n=1 n=22 gold/judge 5.2818/39.8182 (Spearman +0.0917, exact 50.0%/within 81.82%); n=2 n=16 8.7188/33.25 (-0.1061, 75.0%/100%); n=3 n=8 14.8875/25.0 (-0.1991, 87.5%/100%); n=4 n=4 18.325/45.025 (+0.4, 75.0%/100%).
- **Clean positives:** flagged 100% (60/60; human mean penalty 31.625, better 32.6429), so binary detection/FPR are saturated; no positive is treated as carrying a gold MQM score.

### 9.5 Generated evaluation tables (`summary_tables.md`, verbatim with headings demoted)

The tables below are copied from the refreshed `data/evaluations/triplets-8lang-5docs-v1/summary_tables.md` (and staging `EVALUATION_TABLES.md`); they include sampling metadata, usage/cost, all triplet breakdowns (source role, positive tier, role×tier, direction, negative group, negative op, negative complexity, injected-error count, languages, pairs, anchors), source-role comparison, direct comparisons, judge-vs-gold (deterministic gold only), and positive clean FPR.

### Triplet MQM-judge evaluation — triplets-8lang-5docs-v1

- Generated: 2026-12-19T07:34:32Z · judge prompt `judge-v1` (system sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`) · **blind** (language names + SOURCE/TARGET only)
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
| cached hits | 110 |
| live requests | 27 |
| input tokens | 612032 |
| cached input tokens | 0 |
| cache write tokens | 611951 |
| output tokens | 22363 |
| reasoning tokens | 12203 |
| total tokens | 634395 |
| cost USD | 0.08768352 |
| cost_complete | True |
| providers | openai |
| models | gpt-6-luna |

- Cumulative ledger (`judge_calls.jsonl`): 27 billed calls, 634395 tokens, cost USD 0.08768352 (cost_complete=True).
- Budget guard: live cost USD 0.08768352 of cap 2.0; stopped=False; executed 137 keys, unexecuted 0.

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
| mean negative penalty | 33.3017 |
| median negative penalty | 26.5 |
| mean margin (negative − positive) | 1.2017 |
| median margin | 0.0 |
| mean positive errors | 5.7667 |
| mean negative errors | 6.1167 |
| positive flagged % (clean FPR) | 100.0 |
| negative flagged rate % | 100.0 |

##### By source role

| source_role | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | 8 | 8 | 6 | 75.00 | 0 | 2 | 31.25 | 43.12 | 11.88 | 12.50 | 7.25 | 9.12 | 100.00 | 100.00 |
| better | 26 | 26 | 11 | 42.31 | 1 | 14 | 33.08 | 28.47 | -4.61 | -4.00 | 5.54 | 4.96 | 100.00 | 100.00 |
| human | 26 | 26 | 11 | 42.31 | 4 | 11 | 31.38 | 35.12 | 3.73 | 0.00 | 5.54 | 6.35 | 100.00 | 100.00 |

##### By positive tier

| positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | 28 | 28 | 13 | 46.43 | 3 | 12 | 32.64 | 30.93 | -1.71 | 0.00 | 5.79 | 5.21 | 100.00 | 100.00 |
| human | 32 | 32 | 15 | 46.88 | 2 | 15 | 31.62 | 35.38 | 3.75 | 0.00 | 5.75 | 6.91 | 100.00 | 100.00 |

##### By source role × positive tier

| source_role | positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | better | 4 | 4 | 3 | 75.00 | 0 | 1 | 29.50 | 41.00 | 11.50 | 12.50 | 7.50 | 9.00 | 100.00 | 100.00 |
| anchor | human | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.25 | 12.25 | 14.50 | 7.00 | 9.25 | 100.00 | 100.00 |
| better | better | 13 | 13 | 7 | 53.85 | 1 | 5 | 28.54 | 27.15 | -1.38 | 1.00 | 4.85 | 4.08 | 100.00 | 100.00 |
| better | human | 13 | 13 | 4 | 30.77 | 0 | 9 | 37.62 | 29.78 | -7.84 | -6.90 | 6.23 | 5.85 | 100.00 | 100.00 |
| human | better | 11 | 11 | 3 | 27.27 | 2 | 6 | 38.64 | 31.73 | -6.91 | -4.00 | 6.27 | 5.18 | 100.00 | 100.00 |
| human | human | 15 | 15 | 8 | 53.33 | 2 | 5 | 26.07 | 37.60 | 11.53 | 10.00 | 5.00 | 7.20 | 100.00 | 100.00 |

##### By direction

| direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en->non_en | 8 | 8 | 6 | 75.00 | 0 | 2 | 31.25 | 43.12 | 11.88 | 12.50 | 7.25 | 9.12 | 100.00 | 100.00 |
| non_en->en | 4 | 4 | 3 | 75.00 | 0 | 1 | 40.25 | 75.00 | 34.75 | 37.00 | 8.25 | 15.00 | 100.00 | 100.00 |
| non_en->non_en | 48 | 48 | 19 | 39.58 | 5 | 24 | 31.56 | 28.19 | -3.37 | -1.50 | 5.31 | 4.88 | 100.00 | 100.00 |

##### By positive tier × direction

| positive_tier | direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | en->non_en | 4 | 4 | 3 | 75.00 | 0 | 1 | 29.50 | 41.00 | 11.50 | 12.50 | 7.50 | 9.00 | 100.00 | 100.00 |
| better | non_en->non_en | 24 | 24 | 10 | 41.67 | 3 | 11 | 33.17 | 29.25 | -3.92 | 0.00 | 5.50 | 4.58 | 100.00 | 100.00 |
| human | en->non_en | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.25 | 12.25 | 14.50 | 7.00 | 9.25 | 100.00 | 100.00 |
| human | non_en->en | 4 | 4 | 3 | 75.00 | 0 | 1 | 40.25 | 75.00 | 34.75 | 37.00 | 8.25 | 15.00 | 100.00 | 100.00 |
| human | non_en->non_en | 24 | 24 | 9 | 37.50 | 2 | 13 | 29.96 | 27.13 | -2.83 | -3.00 | 5.12 | 5.17 | 100.00 | 100.00 |

##### By negative group (HF subset)

| negative_group | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| negative_llm | 10 | 10 | 3 | 30.00 | 2 | 5 | 28.90 | 21.00 | -7.90 | -2.50 | 5.30 | 3.80 | 100.00 | 100.00 |
| negative_rule_based | 50 | 50 | 25 | 50.00 | 3 | 22 | 32.74 | 35.76 | 3.02 | 0.50 | 5.86 | 6.58 | 100.00 | 100.00 |

##### By negative op

| negative_op | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 2 | 2 | 2 | 100.00 | 0 | 0 | 30.50 | 58.00 | 27.50 | 27.50 | 4.50 | 8.00 | 100.00 | 100.00 |
| char_typo+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 36.00 | 60.00 | 24.00 | 24.00 | 8.00 | 12.00 | 100.00 | 100.00 |
| char_typo+span_repeat | 1 | 1 | 1 | 100.00 | 0 | 0 | 45.00 | 76.00 | 31.00 | 31.00 | 9.00 | 16.00 | 100.00 | 100.00 |
| char_typo+word_drop+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 21.00 | -4.00 | -4.00 | 1.00 | 5.00 | 100.00 | 100.00 |
| llm_conjunction_substitution | 2 | 2 | 1 | 50.00 | 1 | 0 | 23.00 | 25.50 | 2.50 | 2.50 | 3.00 | 3.50 | 100.00 | 100.00 |
| llm_gender_pronoun | 1 | 1 | 0 | 0.00 | 0 | 1 | 52.00 | 16.00 | -36.00 | -36.00 | 12.00 | 4.00 | 100.00 | 100.00 |
| llm_hypernym+llm_unit_substitution | 1 | 1 | 1 | 100.00 | 0 | 0 | 6.00 | 10.00 | 4.00 | 4.00 | 2.00 | 2.00 | 100.00 | 100.00 |
| llm_interrogative | 1 | 1 | 0 | 0.00 | 0 | 1 | 40.00 | 30.00 | -10.00 | -10.00 | 8.00 | 6.00 | 100.00 | 100.00 |
| llm_mask_infill | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 21.00 | 7.00 | 7.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| llm_modality_change | 1 | 1 | 0 | 0.00 | 1 | 0 | 21.00 | 21.00 | 0.00 | 0.00 | 5.00 | 5.00 | 100.00 | 100.00 |
| llm_plausible_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 11.00 | -24.00 | -24.00 | 7.00 | 3.00 | 100.00 | 100.00 |
| llm_pos_shift+llm_lexical_consistency | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 20.00 | -5.00 | -5.00 | 5.00 | 4.00 | 100.00 | 100.00 |
| llm_tense+llm_omit_ne | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 30.00 | -20.00 | -20.00 | 2.00 | 2.00 | 100.00 | 100.00 |
| ne_swap | 2 | 2 | 1 | 50.00 | 0 | 1 | 36.00 | 58.50 | 22.50 | 22.50 | 8.00 | 12.50 | 100.00 | 100.00 |
| num_swap | 2 | 2 | 2 | 100.00 | 0 | 0 | 40.00 | 47.50 | 7.50 | 7.50 | 8.00 | 9.50 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 1 | 1 | 0 | 0.00 | 1 | 0 | 25.00 | 25.00 | 0.00 | 0.00 | 1.00 | 1.00 | 100.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 25.00 | -25.00 | -25.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| punct_add | 1 | 1 | 0 | 0.00 | 1 | 0 | 25.00 | 25.00 | 0.00 | 0.00 | 1.00 | 1.00 | 100.00 | 100.00 |
| punct_add+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 25.00 | -10.00 | -10.00 | 3.00 | 1.00 | 100.00 | 100.00 |
| punct_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 35.00 | 20.00 | 20.00 | 3.00 | 7.00 | 100.00 | 100.00 |
| punct_delete+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 26.00 | -24.00 | -24.00 | 6.00 | 6.00 | 100.00 | 100.00 |
| punct_delete+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 32.00 | 18.00 | 18.00 | 6.00 | 8.00 | 100.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 30.00 | 15.00 | 15.00 | 3.00 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 18.00 | 15.00 | -3.00 | -3.00 | 6.00 | 3.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 30.00 | 25.00 | -5.00 | -5.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 27.00 | 6.00 | 6.00 | 5.00 | 7.00 | 100.00 | 100.00 |
| sentence_delete | 3 | 3 | 0 | 0.00 | 1 | 2 | 35.33 | 22.00 | -13.33 | -15.00 | 3.33 | 3.33 | 100.00 | 100.00 |
| sentence_delete+case_error | 1 | 1 | 0 | 0.00 | 0 | 1 | 60.00 | 35.00 | -25.00 | -25.00 | 12.00 | 7.00 | 100.00 | 100.00 |
| sentence_delete+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 25.00 | 5.00 | 5.00 | 4.00 | 1.00 | 100.00 | 100.00 |
| sentence_duplicate | 4 | 4 | 3 | 75.00 | 0 | 1 | 26.25 | 32.75 | 6.50 | 15.00 | 5.25 | 5.75 | 100.00 | 100.00 |
| sentence_duplicate+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 25.00 | -10.00 | -10.00 | 7.00 | 5.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 30.00 | 45.00 | 15.00 | 15.00 | 6.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 11.00 | -9.00 | -9.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 115.00 | 90.00 | 90.00 | 5.00 | 23.00 | 100.00 | 100.00 |
| sentence_duplicate+sentence_truncate | 1 | 1 | 0 | 0.00 | 0 | 1 | 125.00 | 55.00 | -70.00 | -70.00 | 25.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate | 1 | 1 | 0 | 0.00 | 0 | 1 | 60.00 | 55.00 | -5.00 | -5.00 | 12.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 15.00 | -30.00 | -30.00 | 9.00 | 3.00 | 100.00 | 100.00 |
| span_repeat+parenthetical_delete+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 22.00 | 7.00 | 7.00 | 3.00 | 6.00 | 100.00 | 100.00 |
| unrelated_insert | 2 | 2 | 1 | 50.00 | 0 | 1 | 40.00 | 53.00 | 13.00 | 13.00 | 8.00 | 7.00 | 100.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 31.00 | 11.00 | 11.00 | 4.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 40.00 | 35.00 | -5.00 | -5.00 | 8.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_truncate | 1 | 1 | 0 | 0.00 | 0 | 1 | 18.00 | 15.00 | -3.00 | -3.00 | 6.00 | 3.00 | 100.00 | 100.00 |
| word_drop+span_repeat+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 10.00 | 36.00 | 26.00 | 26.00 | 2.00 | 8.00 | 100.00 | 100.00 |
| word_swap | 4 | 4 | 3 | 75.00 | 0 | 1 | 30.00 | 32.50 | 2.50 | 7.50 | 4.00 | 4.50 | 100.00 | 100.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 13.10 | -6.90 | -6.90 | 4.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 25.00 | -20.00 | -20.00 | 9.00 | 5.00 | 100.00 | 100.00 |
| word_swap+sentence_truncate+case_error+ne_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 22.00 | 1.00 | 1.00 | 5.00 | 6.00 | 100.00 | 100.00 |

##### By negative complexity (single vs multi)

| negative_complexity | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 31 | 31 | 13 | 41.94 | 1 | 17 | 32.06 | 31.36 | -0.71 | -3.00 | 5.87 | 6.23 | 100.00 | 100.00 |
| single | 29 | 29 | 15 | 51.72 | 4 | 10 | 32.14 | 35.38 | 3.24 | 5.00 | 5.66 | 6.00 | 100.00 | 100.00 |

##### By negative error count (injected errors)

| negative_injected_error_count | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 29 | 29 | 15 | 51.72 | 4 | 10 | 32.14 | 35.38 | 3.24 | 5.00 | 5.66 | 6.00 | 100.00 | 100.00 |
| 2 | 19 | 19 | 7 | 36.84 | 1 | 11 | 36.47 | 31.16 | -5.32 | -3.00 | 6.58 | 5.68 | 100.00 | 100.00 |
| 3 | 8 | 8 | 3 | 37.50 | 0 | 5 | 27.50 | 25.00 | -2.50 | -4.50 | 5.00 | 5.50 | 100.00 | 100.00 |
| 4 | 4 | 4 | 3 | 75.00 | 0 | 1 | 20.25 | 45.02 | 24.77 | 8.00 | 4.25 | 10.25 | 100.00 | 100.00 |

##### By source language

| source_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 9 | 9 | 3 | 33.33 | 1 | 5 | 33.56 | 27.11 | -6.44 | -20.00 | 6.00 | 4.89 | 100.00 | 100.00 |
| en | 8 | 8 | 6 | 75.00 | 0 | 2 | 31.25 | 43.12 | 11.88 | 12.50 | 7.25 | 9.12 | 100.00 | 100.00 |
| es | 4 | 4 | 1 | 25.00 | 0 | 3 | 39.25 | 24.25 | -15.00 | -17.50 | 8.25 | 5.25 | 100.00 | 100.00 |
| fr | 12 | 12 | 3 | 25.00 | 4 | 5 | 28.25 | 23.67 | -4.58 | 0.00 | 3.25 | 3.00 | 100.00 | 100.00 |
| ja | 8 | 8 | 5 | 62.50 | 0 | 3 | 24.50 | 38.25 | 13.75 | 10.00 | 3.00 | 4.75 | 100.00 | 100.00 |
| pt | 7 | 7 | 4 | 57.14 | 0 | 3 | 43.14 | 36.71 | -6.43 | 6.00 | 8.86 | 8.14 | 100.00 | 100.00 |
| ru | 3 | 3 | 1 | 33.33 | 0 | 2 | 25.00 | 22.70 | -2.30 | -6.90 | 5.00 | 5.67 | 100.00 | 100.00 |
| zh | 9 | 9 | 5 | 55.56 | 0 | 4 | 33.89 | 44.11 | 10.22 | 5.00 | 6.78 | 9.00 | 100.00 | 100.00 |

##### By target language

| target_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 8 | 8 | 1 | 12.50 | 3 | 4 | 35.62 | 27.62 | -8.00 | -2.50 | 2.62 | 2.62 | 100.00 | 100.00 |
| en | 4 | 4 | 3 | 75.00 | 0 | 1 | 40.25 | 75.00 | 34.75 | 37.00 | 8.25 | 15.00 | 100.00 | 100.00 |
| es | 7 | 7 | 2 | 28.57 | 1 | 4 | 45.43 | 32.59 | -12.84 | -5.00 | 9.43 | 7.57 | 100.00 | 100.00 |
| fr | 7 | 7 | 3 | 42.86 | 0 | 4 | 28.86 | 22.86 | -6.00 | -9.00 | 6.00 | 5.14 | 100.00 | 100.00 |
| ja | 5 | 5 | 4 | 80.00 | 0 | 1 | 23.20 | 33.60 | 10.40 | 15.00 | 4.80 | 7.20 | 100.00 | 100.00 |
| pt | 8 | 8 | 3 | 37.50 | 1 | 4 | 23.62 | 20.88 | -2.75 | -1.50 | 5.62 | 4.38 | 100.00 | 100.00 |
| ru | 11 | 11 | 7 | 63.64 | 0 | 4 | 24.36 | 30.36 | 6.00 | 5.00 | 4.00 | 4.18 | 100.00 | 100.00 |
| zh | 10 | 10 | 5 | 50.00 | 0 | 5 | 38.70 | 42.00 | 3.30 | 0.00 | 7.10 | 8.00 | 100.00 | 100.00 |

##### By anchor

| anchor_id | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en:marginal-cost | 9 | 9 | 3 | 33.33 | 0 | 6 | 31.78 | 33.57 | 1.79 | -9.00 | 5.56 | 6.56 | 100.00 | 100.00 |
| en:mount-everest | 10 | 10 | 6 | 60.00 | 2 | 2 | 21.40 | 24.20 | 2.80 | 2.50 | 4.60 | 5.40 | 100.00 | 100.00 |
| en:poetry | 20 | 20 | 9 | 45.00 | 3 | 8 | 32.35 | 35.95 | 3.60 | 0.00 | 3.95 | 4.95 | 100.00 | 100.00 |
| en:timothy-snyder | 11 | 11 | 7 | 63.64 | 0 | 4 | 21.91 | 26.55 | 4.64 | 5.00 | 5.55 | 5.82 | 100.00 | 100.00 |
| en:vaccine | 10 | 10 | 3 | 30.00 | 0 | 7 | 53.80 | 44.30 | -9.50 | -17.00 | 11.00 | 9.10 | 100.00 | 100.00 |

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

- Pending-audit LLM negatives (labelled `llm_generated_pending_audit`, never gold_by_construction, excluded from construction-gold agreement): 10 triplets (10 judged).

| n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 50 | 100.00 | -0.19 | 8.96 | 35.76 | 26.80 | 6.58 | 66.00 | 92.00 |

##### By negative op

| negative_op | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 2 | 2 | 100.00 | – | 1.00 | 58.00 | 57.00 | 8.00 | 0.00 | 50.00 |
| char_typo+num_swap | 1 | 1 | 100.00 | – | 6.00 | 60.00 | 54.00 | 12.00 | 100.00 | 100.00 |
| char_typo+span_repeat | 1 | 1 | 100.00 | – | 6.00 | 76.00 | 70.00 | 16.00 | 100.00 | 100.00 |
| char_typo+word_drop+span_repeat | 1 | 1 | 100.00 | – | 11.00 | 21.00 | 10.00 | 5.00 | 100.00 | 100.00 |
| ne_swap | 2 | 2 | 100.00 | – | 5.00 | 58.50 | 53.50 | 12.50 | 100.00 | 100.00 |
| num_swap | 2 | 2 | 100.00 | – | 5.00 | 47.50 | 42.50 | 9.50 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 1.00 | 0.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 100.00 | – | 30.00 | 25.00 | -5.00 | 5.00 | 0.00 | 100.00 |
| punct_add | 1 | 1 | 100.00 | – | 0.10 | 25.00 | 24.90 | 1.00 | 0.00 | 0.00 |
| punct_add+parenthetical_delete | 1 | 1 | 100.00 | – | 5.10 | 25.00 | 19.90 | 1.00 | 0.00 | 100.00 |
| punct_delete | 1 | 1 | 100.00 | – | 0.10 | 35.00 | 34.90 | 7.00 | 0.00 | 100.00 |
| punct_delete+ne_swap | 1 | 1 | 100.00 | – | 5.10 | 26.00 | 20.90 | 6.00 | 100.00 | 100.00 |
| punct_delete+num_swap | 1 | 1 | 100.00 | – | 5.10 | 32.00 | 26.90 | 8.00 | 100.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 100.00 | – | 10.20 | 30.00 | 19.80 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete | 1 | 1 | 100.00 | – | 5.10 | 15.00 | 9.90 | 3.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 100.00 | – | 10.10 | 25.00 | 14.90 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 100.00 | – | 5.10 | 27.00 | 21.90 | 7.00 | 100.00 | 100.00 |
| sentence_delete | 3 | 3 | 100.00 | – | 5.00 | 22.00 | 17.00 | 3.33 | 66.67 | 100.00 |
| sentence_delete+case_error | 1 | 1 | 100.00 | – | 6.00 | 35.00 | 29.00 | 7.00 | 100.00 | 100.00 |
| sentence_delete+num_swap | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 1.00 | 0.00 | 100.00 |
| sentence_duplicate | 4 | 4 | 100.00 | – | 5.00 | 32.75 | 27.75 | 5.75 | 75.00 | 100.00 |
| sentence_duplicate+num_swap | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 5.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 100.00 | – | 11.00 | 45.00 | 34.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 100.00 | – | 15.00 | 11.00 | -4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap+unrelated_insert | 1 | 1 | 100.00 | – | 40.00 | 115.00 | 75.00 | 23.00 | 0.00 | 100.00 |
| sentence_duplicate+sentence_truncate | 1 | 1 | 100.00 | – | 10.00 | 55.00 | 45.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate | 1 | 1 | 100.00 | – | 5.00 | 55.00 | 50.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 100.00 | – | 11.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| span_repeat+parenthetical_delete+unrelated_insert | 1 | 1 | 100.00 | – | 35.00 | 22.00 | -13.00 | 6.00 | 0.00 | 100.00 |
| unrelated_insert | 2 | 2 | 100.00 | – | 25.00 | 53.00 | 28.00 | 7.00 | 50.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 100.00 | – | 6.00 | 31.00 | 25.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_delete | 1 | 1 | 100.00 | – | 10.00 | 35.00 | 25.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_truncate | 1 | 1 | 100.00 | – | 10.00 | 15.00 | 5.00 | 3.00 | 100.00 | 100.00 |
| word_drop+span_repeat+parenthetical_delete | 1 | 1 | 100.00 | – | 15.00 | 36.00 | 21.00 | 8.00 | 100.00 | 100.00 |
| word_swap | 4 | 4 | 100.00 | – | 1.00 | 32.50 | 31.50 | 4.50 | 0.00 | 50.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.10 | 13.10 | 2.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.00 | 25.00 | 14.00 | 5.00 | 100.00 | 100.00 |
| word_swap+sentence_truncate+case_error+ne_swap | 1 | 1 | 100.00 | – | 12.00 | 22.00 | 10.00 | 6.00 | 100.00 | 100.00 |

##### By negative complexity

| negative_complexity | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| multi | 28 | 28 | 100.00 | -0.22 | 11.85 | 32.58 | 20.72 | 6.61 | 78.57 | 100.00 |
| single | 22 | 22 | 100.00 | 0.09 | 5.28 | 39.82 | 34.54 | 6.55 | 50.00 | 81.82 |

##### By negative error count

| negative_injected_error_count | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 22 | 22 | 100.00 | 0.09 | 5.28 | 39.82 | 34.54 | 6.55 | 50.00 | 81.82 |
| 2 | 16 | 16 | 100.00 | -0.11 | 8.72 | 33.25 | 24.53 | 6.25 | 75.00 | 100.00 |
| 3 | 8 | 8 | 100.00 | -0.20 | 14.89 | 25.00 | 10.11 | 5.50 | 87.50 | 100.00 |
| 4 | 4 | 4 | 100.00 | 0.40 | 18.32 | 45.02 | 26.70 | 10.25 | 75.00 | 100.00 |

##### By target language

| target_lang | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| de | 6 | 6 | 100.00 | 0.57 | 5.35 | 27.67 | 22.32 | 3.00 | 33.33 | 66.67 |
| en | 4 | 4 | 100.00 | 0.32 | 14.00 | 75.00 | 61.00 | 15.00 | 75.00 | 100.00 |
| es | 6 | 6 | 100.00 | -0.81 | 8.88 | 34.52 | 25.63 | 8.00 | 100.00 | 100.00 |
| fr | 5 | 5 | 100.00 | -0.10 | 15.40 | 22.80 | 7.40 | 5.20 | 60.00 | 100.00 |
| ja | 4 | 4 | 100.00 | -0.21 | 6.53 | 37.00 | 30.48 | 8.00 | 100.00 | 100.00 |
| pt | 6 | 6 | 100.00 | -0.38 | 6.03 | 21.83 | 15.80 | 4.50 | 83.33 | 100.00 |
| ru | 10 | 10 | 100.00 | -0.73 | 5.43 | 31.30 | 25.87 | 4.10 | 40.00 | 80.00 |
| zh | 9 | 9 | 100.00 | -0.23 | 12.57 | 45.44 | 32.88 | 8.56 | 66.67 | 100.00 |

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
- No human audit of judge errors or of BETTER rows; construction-gold negatives are deterministic per-error-count perturbations (single- and multi-error, n distinct ops with non-overlapping mapped spans), not independent human MQM labels. LLM-perturbed negatives (if present) are pending-audit (label_status=llm_generated_pending_audit), never gold_by_construction, and are excluded from construction-gold agreement.
- Evaluation may use a seeded stratified subset (evaluation.sample_triplets / sample_direct_pairs) instead of all triplets/direct docs; metrics cover only sampled rows and are not a full-dataset census (total/selected/excluded counts and selected ids are recorded in evaluation_sampling).
- CJK length normalisation counts CJK characters individually via perturb.word_count; penalties are raw additive weighted counts, so length affects per-1k metrics more than raw penalty totals.
- 5 accepted BETTER docs claimed 0 edits (identical text to the human translation): their direct human-vs-BETTER judge inputs collapse to one deduplicated call and are ties by construction.
- Triplet rows are treated as independent samples in aggregate metrics even when they share sources/targets; the paired source_role comparison controls for anchor, language pair, positive tier and negative record.
- Per-row provenance and judge keys refer to the unique deduplicated judge call; usage/cost is counted once per unique call.

### 9.6 Findings — direct answers (sampled refreshed evaluation)

1. **Does the positive beat its negative?** On raw penalty, **28/60 (46.67%)** positive wins, 5 ties, 27 positive worse (45.0%); mean margin **+1.2017** (median 0). With 100% flag rates on both sides, separation is weak and sample-specific.
2. **Do deterministic-gold vs LLM negatives differ?** Sampled deterministic-gold (n=50): 50.0% wins, mean margin +3.022; sampled pending-audit LLM negatives (n=10): 30.0% wins, mean margin -7.9. The LLM subset is small, pending audit, and excluded from gold agreement; treat as exploratory only.
3. **Single vs multi-error negative:** single n=29 51.72% wins / +3.2414; multi n=31 41.94% / -0.7065. By injected-error count: n=1 51.72% (+3.2414, n=29), n=2 36.84% (-5.3158, n=19), n=3 37.5% (-2.5, n=8), n=4 75.0% (+24.775, n=4). Small cells; no monotonic trend.
4. **Does BETTER beat human in direct comparison?** Yes on average: 30.405 vs 33.6 penalty, mean delta -3.195, 9 wins / 3 ties / 8 losses; 3 ties are zero-edit identical docs; 17 edited docs: 9W/8L. Same 20 docs/results as prior run.
5. **Does BETTER as source role / positive tier help?** Paired source-role n=0 → no paired evidence; unpaired anchor 75.0% (n=8, +11.875), human/better both 42.31% (margins +3.7308 vs -4.6115). Positive tier: human 46.88% (+3.7531, n=32) vs better 46.43% (-1.7143, n=28).
6. **Does the judge agree with construction gold?** Only weak/negative rank agreement on the 50 deterministic-gold sampled negatives: Spearman -0.1916, detection 100% (saturated), mean judge penalty 3.99× gold, exact severity 66.0% / within one level 92.0%. LLM negatives are pending audit and excluded.

### 9.7 Phase 2 limitations

Single judge pass, whole-document judging (large prompts up to ~168k chars), same-model-family judge (`gpt-6-luna` judges BETTER generated by `gpt-6-luna`), no human audit, construction gold is fixed by perturbation design and not independent human MQM, 100% flag rate on clean positives/negatives saturates binary metrics, sampled subset only (60/140 triplets, 20/35 direct docs; 10 pending-audit LLM negatives exploratory), tiny per-cell counts, pair sampling is deterministic 20-pair subset, 3 direct pairs are identical-text zero-edit ties, and cost accounting is per unique deduped judge call.

### 9.8 Evaluation artifacts and hashes (`data/evaluations/triplets-8lang-5docs-v1/`)

| artifact | rows | bytes | sha256 |
|---|---:|---:|---|
| `summary.json` | — | 192,576 | `f087f4a1c063a84d4a463edda4aef34c8ddff28868505c16e23ef57cd65fa32c` |
| `usage.json` | — | 41,712 | `bab42030e28968077f309aaa7cb0837789a69fc5ecba09f8c61a4469b5c0c337` |
| `summary_tables.md` | — | 30,586 | `06398e975572449b10f3997a26f8a4d07a0d4c1a26db87e2a09ddfc34791dc44` |
| `results/triplets.jsonl` | 60 | 473,797 | `9ca8dd1cddae51524e0a2f4c256e86a766e2eb46fd727a7292da2bc93ff0226f` |
| `results/direct_human_vs_better.jsonl` | 20 | 134,811 | `04ec2158f283f6c01955c4005230efbbc2f0073903284eb77beaa98d8672386b` |
| `judge_calls.jsonl` | 27 ledger entries | 17,201 | `c25e0fceb4f2aa837f7ada6c545efeb9c6d380ffaf94d3640a6c73cd89161270` |

### 9.9 Joined pair-level export (`judged_pairs.jsonl`) and HF staging bundle (refreshed; NOT uploaded)

`synth_mqm/evaluate_triplets.py:build_judged_pairs` / `write_judged_pairs` + `scripts/export_judged_pairs.py` join the dataset with the sampled evaluation (offline; partial-aware; result rows must exactly match `evaluation_sampling` selected IDs; stale/unknown/unjudged raise; duplicates collapse once per unique judge key).

- **Command:** `uv run python scripts/export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 --evaluation data\evaluations\triplets-8lang-5docs-v1 --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl`
- **Result:** **137 unique judged pairs** from **160 occurrences** (60 triplet positive + 60 triplet negative + 20 direct human + 20 direct better; 120 triplet usages + 40 direct usages; 23 duplicates collapsed; 19 multi-usage pairs: 118×1, 15×2, 4×3; max 3); `partial=true`, `60/140 triplets`, `20/35 direct docs`, 80 triplets + 15 direct docs excluded. Each row: `judge_key`, `judge_prompt_version` (`judge-v1`), `schema_version` (`1.0`), `source_lang`, `target_lang`, `source_text`, `target_text`, sorted unique `source_record_ids`/`candidate_record_ids`, sorted unique `usages`, `judge_score`, `judge_errors`, `judge_provenance`.
- **Artifact (staging):** `data/exports/hf-triplets-8lang-5docs-v1/evaluation/judged_pairs.jsonl` — 137 rows, **11,749,816 B**, sha256 `dd391a93f5412afed76a26559169c12fcb2f835b5162ee86fed9490d0c6892b8`.
- **HF staging bundle** (`data/exports/hf-triplets-8lang-5docs-v1/`, git-ignored; **not uploaded** — Supervisor handles upload): **25 files** = dataset root `anchors.jsonl`, `candidates.jsonl`, `documents.jsonl`, `triplets.jsonl`, `manifest.json`, `usage.json`, `failures.jsonl`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html`; `subsets/` `positive.jsonl`, `better.jsonl`, `negative_rule_based.jsonl`, `negative_llm.jsonl`, `document_groups.jsonl`; rewritten HF card `README.md` (YAML configs: `positive`, `better`, `negative_rule_based`, `negative_llm`, `triplets`, `documents`, `anchors`, `document_groups`→`subsets/document_groups.jsonl`, `judged_pairs`, legacy `candidates`; `negative_translation_model` documented as reserved, not listed); `EVALUATION.md` (copy of this report); `EVALUATION_TABLES.md` (copy of sampled `summary_tables.md`); and `evaluation/` containing `judged_pairs.jsonl`, `judged_triplets.jsonl` (copy of sampled `results/triplets.jsonl`), `judged_direct_human_vs_better.jsonl` (copy of sampled `results/direct_human_vs_better.jsonl`), `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl`. All staging dataset/subset/evaluation hashes match the source artifacts; staging passes `validate_triplets.py` (plain + `.env` secret scan; no leaks).

## 10. Reproduce

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm/triplets.py synth_mqm/llm_perturb.py synth_mqm/evaluate_triplets.py scripts/validate_triplets.py scripts/export_dataset.py tests/test_triplets.py tests/test_triplet_groups.py tests/test_llm_perturbation_triplets.py tests/test_triplet_eval.py tests/test_validators.py
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 --evaluation data\evaluations\triplets-8lang-5docs-v1 --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl
uv run python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v1
```

Sampling CLI overrides (all = 0/negative; `--no-stratify` disables strata): `--sample-triplets 60 --sample-direct-pairs 20 --sample-seed 13 [--no-stratify]`.
