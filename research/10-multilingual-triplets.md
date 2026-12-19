# 10 — Multilingual all-to-all triplets (8 languages) + MQM judge evaluation

> **v1 historical snapshot.** This report documents `data/datasets/triplets-8lang-5docs-v1/` (3050 candidates / 73 RTT rows / 210 triplets), whose artifacts, export, staging and evaluations remain **unchanged and valid**. The current typed-RTT v2 build/evaluation is documented in `research/15-rtt-negative-types.md` (`data/datasets/triplets-8lang-5docs-v2/`, 3197 candidates / 220 typed RTT rows / 210 triplets; config snapshot `configs/triplets-8lang-5docs-v1.json` preserves this v1 config).

**Status:** **RTT negative tier (`negative_rtt`) + grouped subsets + live build/evaluation refreshed (2026-12-19).** The triplet dataset `data/datasets/triplets-8lang-5docs-v1/` now has exactly five candidate groups in stable order (`positive`, `better`, `negative_rule_based`, `negative_llm`, `negative_rtt`; no reserved translation-model group), **3050 candidates** (40 `human` positive + 35 `better` + 2692 deterministic `perturbed` + 210 `llm_perturbed` pending audit + **73 local-Argos round-trip-translation `rtt_perturbed` pending-audit rows** across 38/40 docs), and **210 triplets** (160 deterministic-gold + 13 LLM pending-audit + **37 RTT pending-audit**) with `negatives_per_positive=3` (multi 1 + RTT 1 + single 1). The live build ran with mostly cached LLM/BETTER tiers (207/210 LLM rows reused cached responses; 3 LLM rows regenerated on cache misses) plus local Argos Translate (no Batch API): elapsed 969.8 s (manifest; log 972.5 s), **cost $0.01650293** (32 live LLM/verifier calls that missed the content cache; RTT local cost $0); RTT reached **73/80** requested rows (shortfall 7; 188 attempts; 18 cache hits / 356 misses; 14 installed direction models). The refreshed sampled blind MQM-judge evaluation (`judge-v1`, 60/210 triplets + 20/35 direct docs, seed 13, same strata) cost **$0.04873165** (18 live calls + 116 cached hits, 134 unique inputs, 0 failures); the 60 sampled triplets include 42 deterministic-gold + 10 RTT pending-audit + 8 LLM pending-audit. Headline (sampled): positive wins **29/60 (48.33%)**, ties 7, positive worse 24, mean margin **+0.3183**; by negative group `negative_rule_based` n=42 50.0% wins / +1.4786, `negative_rtt` n=10 50.0% / -2.4, `negative_llm` n=8 37.5% / -2.375; construction-gold agreement uses the 42 deterministic-gold rows only (Spearman -0.108; 18 pending excluded). Direct human-vs-BETTER unchanged (BETTER 30.405 vs human 33.6, delta -3.195, 9W/3T/8L). **No HF upload was performed in this task.**

Task record: `research/reviews/tasks/rtt-negative-tier-build.md`. Dataset: `data/datasets/triplets-8lang-5docs-v1/`; export: `data/exports/triplets-8lang-5docs-v1.zip`; staging: `data/exports/hf-triplets-8lang-5docs-v1/` (git-ignored, not uploaded).

## 1. Goal and design

The pipeline builds a language-agnostic triplet dataset over eight languages (`en, fr, de, pt, es, zh, ja, ru`) where every language can be a triplet source or target (ordered pairs `s→t`, `s≠t`); the English anchor article is the reference for generating BETTER improvements for the other languages.

| element | current rule |
|---|---|
| `positive` group (`candidate_kind="human"`) | One row per anchor × language. English: anchor article (`role="anchor"`, `label_status="anchor_reference"`). Non-English: human Wikipedia translation (`role="human"`, `label_status="clean_seed_assumed"`). No gold: `annotations.errors=[]`, `annotations.scores=null`. |
| `better` group (`candidate_kind="better"`) | Non-English languages **only**: LLM minimal-edit improvement of the human translation against the English anchor (`improve-v2`; `role="better"`, `label_status="agent_claimed_improvement"`; not gold-scored). **English has 0 better rows.** |
| `negative_rule_based` group (`candidate_kind="perturbed"`, `negative_family="rule_based"`) | Deterministic per-error-count perturbations of a base row (`base_tier="human"` all 8 languages, `base_tier="better"` non-English where present). `label_status="gold_by_construction"`, exact gold MQM errors + recomputed `scores`; the **only** rows with constructed gold MQM labels. |
| `negative_llm` group (`candidate_kind="llm_perturbed"`, `negative_family="llm"`) | LLM single/multi perturbations of eligible base rows (`llm_perturbation.base_tier="better"`: better row when available else human — English uses human). `label_status="llm_generated_pending_audit"`, deterministic MetaDocEval-inspired QC + verifier; pending audit, never gold. |
| `negative_rtt` group (`candidate_kind="rtt_perturbed"`, `negative_family="rtt"`) | Local **Argos Translate** round-trip-translation negatives: target sentence -> pivot -> target with exact replayable segment offsets, ratio/word-length filters and script sanity. `label_status="rtt_generated_pending_audit"`, **no typed MQM errors/scores**; pending audit, never gold. |
| triplets | `(source, positive, negative)`; source role `anchor` if `s=="en"` else configured `human`/`better` filtered by availability; positive tier `human` if `t=="en"` else configured `human`/`better`; `negatives_per_positive=3` targeting 1 multi + 1 RTT + 1 single per combo with deterministic fallbacks. Triplets carry `negative_group` matching the negative row's `group`, `negative_op(s)`, `negative_complexity` (`single`/`multi`/`rtt`), `negative_injected_error_count` (null for RTT), and exactly one of `gold_negative` (deterministic), `llm_negative` (LLM pending audit), or `rtt_negative` (RTT pending audit) — never more than one, never `gold_positive`. |

## 2. Candidate groups and HF subsets

Canonical order (exactly five groups): `positive` → `better` → `negative_rule_based` → `negative_llm` → `negative_rtt`. Every candidate row carries `group`; negatives carry `negative_family` (`rule_based`/`llm`/`rtt`); every triplet carries `negative_group`; every `documents.jsonl` row carries `group_counts` for all five groups.

| group | kind / family | rows | docs with items | subset file | per-doc min/median/max |
|---|---|---:|---:|---|---|
| `positive` | `human` / — | 40 | 40 | `subsets/positive.jsonl` | 1 / 1 / 1 |
| `better` | `better` / — | 35 | 35 | `subsets/better.jsonl` | 0 / 1 / 1 |
| `negative_rule_based` | `perturbed` / `rule_based` | 2692 | 40 | `subsets/negative_rule_based.jsonl` | 36 / 73 / 76 |
| `negative_llm` | `llm_perturbed` / `llm` | 210 | 40 | `subsets/negative_llm.jsonl` | 1 / 6 / 8 |
| `negative_rtt` | `rtt_perturbed` / `rtt` | 73 | 38 | `subsets/negative_rtt.jsonl` | 0 / 2 / 2 |

- **Subset files:** each group is written as `subsets/<group>.jsonl` preserving full candidate schema and exact deterministic candidate order; the subsets are an exact partition of `candidates.jsonl` by `group`. All five groups are non-empty in this live build, so five subset files are written; `negative_translation_model` no longer exists as a group/definition/subset.
- **`subsets/document_groups.jsonl`** (40 rows, same order as `documents.jsonl`): document metadata/attribution/text/stats, `group_counts` for all five groups, and `group_record_ids` per group. `documents.jsonl` carries `group_counts` too.
- **English exception/coverage:** all 5 English docs have `group_counts.better == 0` and `group_counts.positive == 1`; all 5 English docs have `group_counts.negative_llm > 0` and **`group_counts.negative_rtt == 2`** (10 English RTT rows total; pivot `fr`). RTT coverage: 38/40 docs have ≥1 RTT row (35 docs have 2; 3 docs—`en:timothy-snyder:pt`, `en:timothy-snyder:ja`, `en:poetry:ja`—have 1; 2 docs—`en:marginal-cost:ja` and `en:poetry:zh`—have 0 due to the configured Levenshtein max 0.35 filter rejecting all their eligible sentences; honest shortfall recorded). All 40 documents still carry a `negative_rtt` key in `group_counts` (0 for those two).
- **Manifest:** `groups` block has `order`, `definitions`, `counts`, `docs_with_items`, `per_doc_count_stats`, `subset_files`, `document_groups_file`, `empty_groups` (`[]` in this build), and note; `counts` includes `by_group`, `by_negative_family`, `by_triplet_negative_group`, `rtt_perturbed_total`, `by_base_tier_rtt_perturbed`, `rtt_negative_triplets`; `files` covers all root files + six `subsets/*.jsonl` files (rows/bytes/sha256).
- **Validator (`scripts/validate_triplets.py`):** enforces canonical five groups, `group`/`negative_family`/`negative_group` mappings, per-doc group counts, exact subset partition/order/hashes/rows/bytes, `document_groups.jsonl` consistency, English 0 better, RTT pending-audit schema/replay/base_tier eligibility/ratio filters, LLM QC/verifier, deterministic gold, triplet payload exclusivity, RTT quota/fallback metadata, per-doc RTT stats, manifest counts/files/usage/secret scan; pre-group datasets and old quota metadata without RTT keys remain accepted.
- **Exporter (`scripts/export_dataset.py`):** includes every regular file recursively; live zip has **16 entries** (10 root + 6 `subsets/*.jsonl`, incl. `subsets/negative_rtt.jsonl`), verified byte-identical.

## 3. Round-trip-translation negatives (`rtt_perturbation`, local Argos, pending audit)

Config (`configs/triplets-8lang.json`, strictly validated; disabled/count 0 defaults for old configs):

```json
"rtt_perturbation": {
  "enabled": true, "count": 2, "base_tier": "better", "provider": "argos",
  "pivots": ["en", "fr"], "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
  "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7, "seed": 13
}
```

- **Config semantics/validation:** allowed keys strict (`enabled`, `count`, `base_tier`, `provider`, `pivots`, four ratios, `seed`); `enabled` bool; `count` non-negative int (target accepted rows **per eligible document**); `base_tier` ∈ `"better"` (default: better row when available else human — English uses human), `"human"` (human only), `"both"` (all eligible human+better rows, per-doc count allocated round-robin); `provider` must be `"argos"`; `pivots` non-empty unique supported Argos codes (`en/fr/de/pt/es/zh/ja/ru`); Levenshtein ratios in `[0,1]` with min ≤ max; word-length ratios positive with min ≤ max; `seed` int/null (default config seed). `count=0`/disabled generates no rows and never imports/instantiates Argos. **`--no-llm` does NOT disable RTT** (local model, not an LLM API); it still skips BETTER/LLM only.
- **Provider/cache:** `synth_mqm/rtt_perturb.py` lazy-imports `argostranslate` only when the tier is active; the base install/tests do not depend on it. Live/run commands use `uv run --with argostranslate ...` (see §11). Installed Argos language packs are stored under `data/cache/argos/packages` (all **14 directions** en↔fr/de/pt/es/ja/ru/zh; installed direction versions: de→en `1.3`, en→de `1.3`, en→es `1.0`, en→fr `1.9`, en→ja `1.1`, en→pt `1.9`, en→ru `1.9`, en→zh `1.9`, es→en `1.9`, fr→en `1.9`, ja→en `1.1`, pt→en `1.9`, ru→en `1.9`, zh→en `1.9`). Argos 1.9's legacy Stanza sentence tokenizers fail under current PyTorch `weights_only=True`; the adapter sets `ARGOS_CHUNK_TYPE=MINISBD` (MiniSBD ONNX sentence splitter) before import. Translations are cached under `data/cache/rtt/` keyed by provider/direction/text/installed model version; cache hits/misses are tracked in manifest stats while rows contain no cache-hit flags, so cached reruns produce identical rows. Local RTT has **no API cost**.
- **Generation:** for each target document (all 40 docs incl. English) eligible base rows are selected per `base_tier`; up to `count` rows per document are attempted. For each row slot: a deterministic pivot from `pivots` is chosen that differs from the target language and has both installed Argos directions; a deterministic shuffled unique prose-like sentence (10–40 CJK-aware words, unique in the base text, `_is_prose_like`) is translated target→pivot→target; filters reject and try the next eligible sentence up to the bounded per-row attempt limit (12): non-empty single-line output, back-translation differs from source (no-op), character Levenshtein ratio in `[min,max]`, word-length ratio in `[min,max]`, script/language sanity (at least one letter + expected target script), and candidate text differs from base and is unique per base across deterministic/LLM/RTT rows. Per-doc/per-base pool sizes, attempts, skip reasons, record IDs and model versions are recorded in `manifest.negatives.rtt_perturbation`.
- **Row schema:** `candidate_kind="rtt_perturbed"`, `group="negative_rtt"`, `negative_family="rtt"`, `role="perturbed"`, `base_tier` human/better, `base_record_id`, `base_text`, `candidate_text`, `perturbation=f"rtt_<pivot>"`, `perturbation_ops=[f"rtt_<pivot>"]`, `complexity="rtt"`, `n_injected_errors=None`, record id `<anchor>:<lang>:<tier>:rtt_<seq>_<pivot>`. `annotations`: `label_status="rtt_generated_pending_audit"`, `errors=[]`, `scores=None`, note stating no typed MQM gold labels, and `rtt` block: `source_sentence`, `pivot_text`, `back_translated_sentence`, `segment_start`, `segment_end` (in `base_text`), `pivot`, `provider`, `models` (direction→installed package version), `levenshtein_ratio`, `similarity`, `word_length_ratio`, `input_words`, `output_words`, `attempt`. `provenance`: generator `rtt`, provider, models, pivots, base tier/id/text stats, seed, filters, note.
- **Exact structural replay invariant (validator-enforced):** from `base_text`: `base_text[segment_start:segment_end] == source_sentence`; `candidate_text == base_text[:segment_start] + back_translated_sentence + base_text[segment_end:]`; source sentence unique/prose-like/non-empty; back-translated sentence differs and is single-line; recomputed `levenshtein_ratio`, `similarity`, word counts and `word_length_ratio` match stored values and configured bounds; no typed errors/scores/gold payloads; pending label; pivot configured and differs from target; model versions match manifest; base selection matches `base_tier`.
- **Live RTT results:** `enabled=true`, `count=2`, `base_tier="better"`, `provider="argos"`, `pivots=["en","fr"]`. **73 rows generated / 80 requested** (`total_shortfall=7`), 38/40 docs covered, 188 attempts; skip reasons: Levenshtein ratio out of range 109, no-op 4, word-length ratio out of range 1, no eligible sentence 1; cache hits/misses 18/356; by pivot `en` 63 / `fr` 10; by base tier `better` 63 / `human` 10; by language `en` 10, `fr` 10, `de` 10, `pt` 9, `es` 10, `zh` 8, `ja` 6, `ru` 10. Shortfalls: `en:marginal-cost:ja` 0/2 (5 eligible sentences, all ratio >0.35), `en:poetry:zh` 0/2 (24 attempts, all ratio >0.35), `en:timothy-snyder:pt` 1/2 (only 1 eligible sentence), `en:timothy-snyder:ja` 1/2, `en:poetry:ja` 1/2; all other 35 docs 2/2. Argos ja↔en/zh↔en round trips frequently paraphrase beyond the 0.35 Levenshtein bound; no filter threshold was loosened and the shortfall is recorded honestly (local cost $0).
- **Triplet payload:** triplets referencing RTT rows carry `negative_group="negative_rtt"`, `negative_ops=["rtt_<pivot>"]`, `negative_complexity="rtt"`, `negative_injected_error_count=None`, `rtt_negative={"label_status":"rtt_generated_pending_audit","errors":[],"scores":None,"pivot":"<pivot>"}` and **no `gold_negative` / no `llm_negative`**.

## 4. LLM perturbation tier (`llm_perturbation`, pending audit)

Config unchanged from the previous build: `enabled=true`, `counts={"1":140,"2":70}`, `base_tier="better"` (one base per document: 35 non-English better rows + 5 English human/anchor rows; all 8 languages eligible; English system prompt is a target-language linguist/editor; verifier prompt language-neutral), all **21** `LLM_OPS` (incl. `lexical_consistency`, `tense_consistency`, `conjunction_substitution`), `seed=13`, `verify=true`. Output in this build: **210 rows = 140 single (n=1) + 70 multi (n=2)**, shortfall 0, per-language counts en 29/fr 24/de 21/pt 28/es 28/zh 22/ja 28/ru 30; all 40 docs have `negative_llm > 0`. Deterministic MetaDocEval-inspired QC (per-op Levenshtein thresholds 0.20 default; 0.30 tense/aspect/tense_consistency/interrogative; 0.35 plausible_insert/mask_infill; 0.25 omit_subject/omit_ne; single-edit/op-shape/word-count checks) + independent verifier (`llm_perturb_verify`). Rows carry `label_status="llm_generated_pending_audit"` with replayable `annotations.llm.edits`, `qc`, `verifier`, `quality_control`; **never gold**. Triplets carry `llm_negative` matching row annotations, no gold/RTT payload.

- **Current build LLM stats** (`manifest.negatives.llm_perturbation` / `usage.json`): 35 cached BETTER hits ($0; 35/35 accepted, 99 edits, 1 no-op, 5 zero-edit docs); LLM generation 1358 requests (461 accepted / 886 skipped / 11 rejected), verifier 461 requests (303 accepted / 158 rejected); orphaned accepted calls **181 generation + 23 verifier**; 1822 cache hits; total usage 1854 requests = 35 improve + 1358 gen + 461 verify; 49,096 input tokens (1,120 cached-input / 3,285 cache-write), 23,224 output (17,822 reasoning), 72,320 total tokens; **cost $0.01650293** (`cost_complete: true`, sync, no Batch API; RTT local cost $0). Per-n: n=1 generated 140/140, 182/840 combos, 603 attempts, 40 bases, generation 218 accepted/379 skipped/6 rejected, verifier 140 accepted/78 rejected, orphans gen 78/verify 0; n=2 generated 70/70, 131/8400 combos, 755 attempts, 36 bases, generation 243/507/5, verifier 163/80, orphans gen 103/verify 23. `failures.jsonl`: 1055 records (886 generation skips, 11 generation rejects, 158 verifier rejects). The cost is nonzero because 32 LLM/verifier requests missed the content cache on this rerun. Relative to the backup: deterministic, human and better rows are unchanged; **207/210 LLM rows differ only in cached provenance flags**; **3 LLM rows were regenerated due to cache misses** (attempt/edit provenance changed) — `en:timothy-snyder:en:human:llm_interrogative` (attempt 7→1), `en:timothy-snyder:de:better:llm_antonym` (attempt 5→4), and `en:mount-everest:es:better:llm_omit_subject` (attempt 5→4) — with **32 live calls and $0.01650293**; labels, counts and pending status are unchanged. The RTT tier itself has no API cost.
- **Deterministic P1.1 deletion-span repair (`fix-llm-deletion-spans`; no LLM/API calls, no regeneration/evaluation rerun):** `_llm_edit_error` now uses the character-minimal `llm_edit_region` for pure deletions (zero-length point span in edited/final text, `span_text=""`, `removed_text` = exact raw deleted substring including whitespace, `original_span_text=null`), keeping non-deletion spans unchanged; validator replay enforces this convention and rejects legacy malformed deletion spans. The existing artifact was patched deterministically from stored `base_text` + replayable `annotations.llm.edits`: **37/38 LLM deletion edits** (37 rows) corrected; the 1 already-correct deletion kept as-is (`en:vaccine:ru:better:llm_multi_2_llm_hypernym+llm_omit_ne`). Candidate counts/labels/texts/weights/scores are unchanged (scores recomputed via `score_errors` and identical); all deterministic/human/better/RTT rows and non-deletion LLM edits are byte/semantically unchanged. One affected triplet (`en:poetry:fr>de:better>better:llm_multi_1_llm_tense+llm_omit_ne`) had its `llm_negative.errors`/`scores` copy updated (penalty/count unchanged); `subsets/negative_llm.jsonl` rebuilt as an exact 210-row partition; `manifest.files` updated only for `candidates.jsonl`, `triplets.jsonl`, and `subsets/negative_llm.jsonl` (all counts/config/stats unchanged); `REPORT.md` regenerated (files table) and `reader.html` regenerated byte-identical (affected deletion span not in displayed excerpt); export zip+sidecar regenerated/verified; evaluation artifacts untouched and none embed candidate LLM deletion spans (judge errors are independent; pending LLM `gold_errors=[]`).

## 5. Deterministic negative tier (counts mode; unchanged)

Config: `multi_perturbation = {"enabled": true, "counts": {"1":"all","2":1000,"3":500,"4":250}, "ops": [14 unified ops incl. punct_add], "seed": 13}`; `triplets.negative_ops` equals `multi_perturbation.ops`; 75 base rows (40 human + 35 better). `n=1` single schema; `n>=2` sequential composition of n distinct ops in canonical order with mapped non-overlapping spans, no repeated `(base, op-subset)`, no duplicate candidate text per base across base/deterministic/LLM/RTT rows. Result: **2692 deterministic rows** = 942 single (n=1 `all`; 1050 combos, 108 unavailable) + 1000 double (1451 combos/1468 attempts; 20 conflict, 448 unavailable; 14 passes) + 500 triple (1170/1192; 28 conflict, 664 unavailable; 7 passes) + 250 quadruple (1107/1149; 55 conflict, 1 overlap_after_mapping, 843 unavailable; 4 passes); shortfall 0; all 75 bases covered at every n; 1432 human-base + 1260 better-base; only rows with constructed gold MQM annotations/scores.

## 6. Wikimedia acquisition

Unchanged from the 2026-12-17 acquisition: 5 anchors × 8 languages = 40 documents from MediaWiki API plain-text extracts with per-language title/URL/revision id/timestamp; no substitutions; raw cache reused (0 HTTP requests during build). Titles: *Marginal cost* (Business & economics), *Timothy Snyder* (History), *Mount Everest* (Geography & environment), *Poetry* (Literature & writing), *Vaccine* (Medicine & Health). Human translations are current Wikipedia article revisions, not CX raw-MT pairs. `documents.jsonl` carries `group_counts`; `anchors.jsonl` unchanged (`b4bd1d5a…40a5`).

## 7. Live build facts (2026-12-19)

Command (live sync LLM tiers + local Argos; no Batch API):

```powershell
uv run --with argostranslate synth-mqm build-triplets --config configs\triplets-8lang.json `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6
```

- **Artifact:** `data/datasets/triplets-8lang-5docs-v1/` — created `2026-12-19T08:41:31Z`, manifest elapsed **969.8 s** (log wall 972.5 s), pipeline v0.2.0, schema 1.0, seed 13, backend `openai`, model `gpt-6-luna`, reasoning `low`, concurrency 6, `--with argostranslate` overlay.
- **Cost/spend:** dataset build **$0.01650293** (LLM tiers; `cost_complete: true`, `unpriced_calls: 0`, `batch=false`; BETTER $0, llm_perturb $0.01562733, llm_perturb_verify $0.00087560); **RTT local Argos cost $0**.
- **Config:** languages `["en","fr","de","pt","es","zh","ja","ru"]`; `source_roles=["human","better"]`; `positive_tiers=["human","better"]`; `pairs_per_anchor=4`; **`negatives_per_positive=3`, `multi_negatives_per_positive=1`, `rtt_negatives_per_positive=1`**; deterministic `counts={"1":"all","2":1000,"3":500,"4":250}`, 14 ops, seed 13; `llm_perturbation` enabled counts `{"1":140,"2":70}`, base_tier `better`, 21 ops, seed 13, verify true; **`rtt_perturbation` enabled, count 2, base_tier `better`, provider `argos`, pivots `["en","fr"]`, ratios 0.01/0.35/0.6/1.7, seed 13**; evaluation `sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`.
- **Candidates:** **3050 rows** = 40 `human` (`positive`) + 35 `better` + 2692 `perturbed` (`negative_rule_based`) + 210 `llm_perturbed` (`negative_llm`) + **73 `rtt_perturbed`** (`negative_rtt`). By label status: `anchor_reference` 5, `clean_seed_assumed` 35, `agent_claimed_improvement` 35, `gold_by_construction` 2692, `llm_generated_pending_audit` 210, `rtt_generated_pending_audit` 73. By complexity: single 1082, multi 1820, rtt 73. Typed error counts (deterministic+LLM): 1→1082, 2→1070, 3→500, 4→250 (RTT has `n_injected_errors=None`). By language: en 230, fr 413, de 414, pt 415, es 418, zh 370, ja 374, ru 416.
- **Triplets (210):** 20 ordered pairs (4/anchor), no skipped combos; source role anchor 12 / human 99 / better 99; positive tier human 114 / better 96; direction en→non-en 12 / non-en→en 18 / non-en→non-en 180; **`negative_group`: `negative_rule_based` 160 + `negative_llm` 13 + `negative_rtt` 37**; **complexity: multi 70 / single 103 / rtt 37**; typed error counts 1→103, 2→46, 3→15, 4→9 (RTT triplets `negative_injected_error_count=null`, excluded from typed count table); 210 triplets = 70 combos × 3 negatives. **Quota fallbacks:** `single_filling_rtt_quota=33` (human-tier non-English target combos have no RTT rows under base_tier=`better`, so the single pool fills the RTT quota; honest fallback), all other fallback counters 0. RTT triplets = 37 (target/tier: fr6, en6, es6, zh4, de4, ja4, pt4, ru3). Deterministic-gold 160 carry `gold_negative` only; LLM 13 carry `llm_negative` only; RTT 37 carry `rtt_negative` only; no `gold_positive`.
- **RTT stats:** see §3 (73/80, shortfall 7, 38/40 docs, 188 attempts, cache 18 hits/356 misses, skip reasons, model versions 14 directions).
- **Files (`manifest.files`, sha256):**
  - `documents.jsonl`: 40 rows, 1,387,871 B, `afbe03a039ff6252c51200304b1c5b96d3bd6cd86116f8342b43d96c4ba1dbcd`
  - `anchors.jsonl`: 5 rows, 11,235 B, `b4bd1d5abc59a01392371c1eab9359632388f1de2f07027ddfeb9002848940a5` (unchanged)
  - `candidates.jsonl`: 3050 rows, 214,915,403 B, `801fb7579cb4ac4a47d49c806d7c370a12c15e6a2bcd4e9182970527704c70b9`
  - `triplets.jsonl`: 210 rows, 23,224,460 B, `7dcde6c22b8459737d07b31aef583822ce2f1bddce1fa114ddc038f192ca4cac`
  - `subsets/positive.jsonl`: 40 rows, 1,414,691 B, `ecbd70b032e758fce833795b1ccf59de6c85b55b350105df6515fc7b563e4aac`
  - `subsets/better.jsonl`: 35 rows, 3,461,817 B, `cfa1a433a51ef91c7aa79847c053fd04a79ba3bf6779d2b8222dd154e7c83d50`
  - `subsets/negative_rule_based.jsonl`: 2692 rows, 188,809,062 B, `764a01e9c8fae2b50e40b851113fbfc1b7fa0298eeb65fd48263b2d435a89445`
  - `subsets/negative_llm.jsonl`: 210 rows, 15,918,268 B, `2c0a968901e8d36ba8220e3d6a80a9d754b1ceac8c938df0de9535ab02799896`
  - `subsets/negative_rtt.jsonl`: 73 rows, 5,311,565 B, `5fc6488a3cc6fe302e23046159489c1424f5487b8ea5ccf10597eab29a162e6a`
  - `subsets/document_groups.jsonl`: 40 rows, 1,571,584 B, `3f86b62dc2a0fed57c996530cd0ba53036c56b5fe8f51353f3caed13f048ecdf`
  - `manifest.json`: 1,362,807 B, `141c9ef1239284cd41ff8280fcb13cb13ef430c9b666b2f4be847c125f5db589`
  - `usage.json`: 1,896,311 B, `235917b032db714285f7181128c2002bb124205306f6ec2a7ec7aadb40208933`
  - `failures.jsonl`: 728,873 B, `92a510968100ad0020a99bc8cc19d51a4bca23460094195a7b01fb2944bd3475`
  - `REPORT.md`: 46,081 B, `2acf4344bc83627dabc533633d778f8894bc6c1e98f3398b38f0ff7a329fb91e`
  - `LICENSE-DATA.md`: 1,685 B, `47924fefd005a7c73f62eab0fae9e43693047f1c7e7df88f45f34004d79e7901`
  - `reader.html`: 1,332,101 B, `6c23fa3b21137b0cbaad034be5e508056df64d7001ac509ec00d5448d25c6251`
- **Validation:** `uv run python scripts/validate_triplets.py data/datasets/triplets-8lang-5docs-v1` **OK** and `uv run --env-file .env python scripts/validate_triplets.py ...` **OK** (secret scan; no leaks); `scripts/validate_dataset.py` OK: 40 documents, 3050 candidates, 210 triplets, all integrity checks passed (groups/subsets/document_groups/hashes, RTT replay/filters/base_tier, LLM QC/verifier, deterministic stats, triplets/quota/fallback, secret scan).
- **Export:** `uv run python scripts/export_dataset.py data/datasets/triplets-8lang-5docs-v1` → `data/exports/triplets-8lang-5docs-v1.zip` **123,756,048 B**, sha256 `af2504d00f8b2c3c5821f25732b2d4e0c8a8bcd4656bcf9475a08ce8dc5cde5c`; sidecar matches; `verify_zip` OK (16 entries byte-identical incl. `subsets/negative_rtt.jsonl`). Existing anchored/wiki/replay exports unchanged.
- **Tests / lint:** full suite **128 passed**; scoped ruff clean on touched Python files (`synth_mqm/llm_perturb.py`, `synth_mqm/triplets.py`, `synth_mqm/rtt_perturb.py`, `synth_mqm/evaluate_triplets.py`, `scripts/validate_triplets.py`, `scripts/export_dataset.py`, `tests/test_rtt_perturbation.py`, `tests/test_triplets.py`, `tests/test_triplet_groups.py`, `tests/test_llm_perturbation_triplets.py`, `tests/test_triplet_eval.py`, `tests/test_validators.py`).

## 8. Label trust and scoring conventions

| label_status | rows | meaning |
|---|---|---|
| `anchor_reference` | 5 (English `human`) | assumed-clean English anchor reference; no constructed gold MQM score; eligible for LLM/RTT negatives |
| `clean_seed_assumed` | 35 (non-English `human`) | human Wikipedia revision; assumed-clean seed/positive; no constructed gold MQM score; residual errors may exist |
| `agent_claimed_improvement` | 35 (non-English `better`) | LLM minimal-edit improvement against English anchor; claimed, not audited; no constructed gold MQM score |
| `gold_by_construction` | 2692 (`perturbed`, `negative_rule_based`) | deterministic per-error-count perturbation (n=1 single; n>=2 canonical op-subset multi); constructed gold MQM errors/scores only here |
| `llm_generated_pending_audit` | 210 (`llm_perturbed`, `negative_llm`) | LLM single/multi perturbations with deterministic QC + verifier; requested labels/spans/scores mechanically verified/replayable but **pending audit — never gold** |
| `rtt_generated_pending_audit` | 73 (`rtt_perturbed`, `negative_rtt`) | local Argos round-trip-translation negatives; exact segment replay + ratio/word-length filters, but **no typed MQM error labels or scores** (`errors=[]`, `scores=null`); **pending audit — never gold** |

Gold MQM annotations/scores exist **only on deterministic perturbed negatives** (`candidates.jsonl` `perturbed` rows and `triplets.jsonl` `gold_negative`). Positives carry `errors: []`, `scores: null`; `gold_positive` absent everywhere. LLM rows carry computed scores for requested LLM errors but are pending audit; RTT rows carry no typed errors/scores; both are excluded from construction-gold agreement. MQM weights: critical 25, major 5, minor 1, minor fluency/punctuation 0.1; CJK-aware word count.

## 9. Limitations and caveats

- **RTT is pending audit with no typed gold labels:** 73 rows / 37 triplets are label `rtt_generated_pending_audit`, errors `[]`, scores `null`; structural replay and ratio filters are verified, but whether the round-trip change constitutes a meaningful translation error is unknown and must be independently audited before gold use. RTT negatives are excluded from construction-gold agreement.
- **RTT shortfall (honest):** 73/80 target rows; 38/40 docs covered; two docs (`en:marginal-cost:ja`, `en:poetry:zh`) have 0 RTT rows because Argos ja/zh round trips exceeded the configured Levenshtein max 0.35 on every attempted sentence (109 ratio-out-of-range rejections overall), and three docs have 1/2; all five English docs have 2/2 via the `fr` pivot. No thresholds were loosened; model versions/cache/attempts are recorded in manifest.
- **Local Argos dependency/cache:** `argostranslate` is an optional runtime dependency imported lazily (`uv run --with argostranslate ...`); models are installed under `data/cache/argos/packages`; translation cache `data/cache/rtt/`; `ARGOS_CHUNK_TYPE=MINISBD` is required with Argos 1.9 / current PyTorch (legacy packaged Stanza tokenizers fail `weights_only=True`). Local RTT has no API cost; model translations are deterministic for the pinned package versions.
- **LLM tier pending audit + attempt noise:** 210 rows / 13 triplets carry `llm_generated_pending_audit`; deterministic QC + verifier are not gold. Current build incurred 1055 failure/skip records, 181 generation + 23 verifier orphaned accepted calls and cost $0.01650293 (32 requests missed content cache on this rerun; relative to backup, deterministic/human/better rows are unchanged, 207/210 LLM rows differ only in cached provenance flags, and 3 LLM rows were regenerated with changed attempt/edit provenance — labels, counts and pending status unchanged; previous live artifact ledger was $0.25811372).
- **Group taxonomy changed:** exactly five groups now; `negative_translation_model` reserved group was removed. Pre-group datasets and old two-pool quota metadata without RTT keys remain validator-compatible, but the old pre-RTT grouped taxonomy (`negative_translation_model`) is **not accepted by the new validator by design**; the live artifact uses the new five-group schema (`negative_rtt` has 73 rows across 38 docs).
- **RTT residual limitations (QC P2s, documented):** `base_tier="both"` round-robin allocation does not retry the other base when one base has a shortfall (slots stay assigned to their round-robin base); some RTT validator hardening checks are generator-enforced only rather than independently re-derived by the validator; and the old pre-RTT grouped taxonomy (`negative_translation_model`) is not accepted by the new validator by design.
- **Triplet quotas:** `negatives_per_positive=3` (multi 1 + RTT 1 + single 1); human-tier non-English target combos lack RTT rows under RTT `base_tier="better"` (RTT rows there are better-base only), so 33 combo fallbacks use single negatives for the RTT quota (`single_filling_rtt_quota=33`); all other fallback counters 0; 210 triplets, no skipped combos.
- Deterministic counts mode unchanged (2692 rows over 75 bases, 14 unified ops; `"all"` at large n exhaustive, numeric N seeded round-robin with honest shortfall); yield varies by language/script.
- Human translations are current Wikipedia plain-text revisions (2026-12-17; not CX raw-MT pairs); two cells are short stubs, some articles very large. Positives are not gold-scored; judge is single-pass, whole-document, same-model-family; no human audit; construction gold is not independent human MQM.
- Sampled evaluation covers only 60/210 triplets and 20/35 direct docs (150 triplets + 15 direct docs excluded); pending-audit RTT (n=10 sampled) and LLM (n=8) cells and error-count cells (n=3/4 → 3/4) are tiny; 100% flag rates saturate binary metrics.
- Dataset size: candidates 214.9 MB, deterministic subset 188.8 MB, LLM subset 15.9 MB, RTT subset 5.3 MB, triplets 23.2 MB, manifest 1.36 MB, export zip 123.8 MB. Staging is refreshed locally under `data/exports/hf-triplets-8lang-5docs-v1/`; **no HF upload performed** (Supervisor after QC).

## 10. Phase 2 — blind MQM-judge evaluation (sampled refresh, 2026-12-19)

### 10.1 Setup, blindness, sampling, dedupe and cost

Implementation: `synth_mqm/evaluate_triplets.py` + `scripts/evaluate_triplets.py`; blind `judge-v1` system prompt (sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`), schema `mqm_judge`, validator `validate_judge_payload`. Prompts contain only language names + SOURCE/TARGET texts (no role/tier/op/gold/ids). Scores derived algorithmically via `score_judge_errors`/`score_errors` (weights above; CJK-aware word count). Sampling config resolved from `--config configs/triplets-8lang.json`: **`sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`**. Selection: deterministic seeded round-robin over seeded-shuffled strata with seeded within-stratum shuffles. Evaluation now handles `negative_complexity="rtt"` and pending `rtt_negative` (label `rtt_generated_pending_audit`, no gold fields, `negative_injected_error_count=null`, excluded from gold agreement and typed error-count breakdowns); pending counts are reported by negative group.

- **Live command:** `uv run python scripts/evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0`
- **Run:** generated `2026-12-19T08:58:11Z`; 0 failures; 134/134 unique judge inputs accepted; **18 live calls + 116 cached hits**; input 334,452 (cache-write 334,398) / output 13,853 (reasoning 7,607) / total 348,305 tokens; **cost $0.04873165** (`cost_complete: true`); `judge_calls.jsonl` ledger = 18 billed calls (same tokens/cost); budget live cost $0.04873165 of $2.00, `stopped=false`, `executed_keys=134`, `unexecuted_keys=0`.
- **Sampled subset:** **triplets 60/210 selected (150 excluded)** in 85 strata — **42 `negative_rule_based` + 10 `negative_rtt` + 8 `negative_llm`** (18 pending-audit); 28 multi + 22 single + 10 rtt; typed error counts n=1 22 / n=2 17 / n=3 8 / n=4 3 (10 RTT n/a); source_role anchor 9 / human 26 / better 25; positive_tier human 27 / better 33; target_lang ru 12, zh 11, fr 8, de 8, es 6, pt 6, ja 5, en 4; 45 distinct negative op labels (28 multi combinations + 17 single). **Direct docs 20/35 selected (15 excluded)** in 7 target-language strata (same 20 docs; 3 zero-edit identical-text docs). Excluded rows never sent to judge.
- **Inputs:** 160 occurrences (60 triplet positive + 60 triplet negative + 20 direct human + 20 direct better) → **134 unique judge inputs** (26 duplicates collapsed: unique triplet inputs 99 = 39 positive + 60 negative; unique direct 37; 2 shared; direct identical-text pairs 3; prompt chars total unique 8,441,774 / max 168,674). Excluded counts/selected IDs recorded in `evaluation_sampling`.

### 10.2 Triplet evaluation (60 sampled, all judged)

Definitions: positive wins if `positive_penalty < negative_penalty`; margin = `negative_penalty - positive_penalty` (higher = positive better).

| metric | value |
|---|---:|
| triplets / judged / failed | 60 / 60 / 0 |
| positive wins / ties / positive worse | 29 / 7 / 24 |
| positive win % / tie % / positive worse % | 48.33 / 11.67 / 40.0 |
| mean positive penalty / median | 33.2333 / 25.0 |
| mean negative penalty / median | 33.5517 / 26.5 |
| mean margin / median margin | +0.3183 / 0.0 |
| mean positive errors / negative errors | 6.2333 / 5.9 |
| positive flagged % / negative detection % | 100.0 / 100.0 |

**By negative group (HF subset):**

| negative_group | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `negative_llm` (pending audit) | 8 | 3 | 37.5 | 2 | 3 | 25.25 | 22.875 | -2.375 | 0.0 | 4.25 | 3.875 |
| `negative_rtt` (pending audit) | 10 | 5 | 50.0 | 2 | 3 | 35.0 | 32.6 | -2.4 | +2.5 | 6.6 | 5.0 |
| `negative_rule_based` (gold) | 42 | 21 | 50.0 | 3 | 18 | 34.3333 | 35.8119 | +1.4786 | +2.5 | 6.5238 | 6.5 |

**By negative complexity:**

| negative_complexity | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 22 | 12 | 54.55 | 4 | 6 | 33.8182 | 38.9545 | +5.1364 | +5.0 | 6.1818 | 6.4091 |
| multi | 28 | 12 | 42.86 | 1 | 15 | 32.1429 | 29.6464 | -2.4964 | -3.0 | 6.1429 | 5.8214 |
| rtt | 10 | 5 | 50.0 | 2 | 3 | 35.0 | 32.6 | -2.4 | +2.5 | 6.6 | 5.0 |

**By typed injected error count (pending-audit RTT rows excluded):**

| n | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 22 | 12 | 54.55 | 4 | 6 | 33.8182 | 38.9545 | +5.1364 | +5.0 |
| 2 | 17 | 8 | 47.06 | 1 | 8 | 35.8824 | 33.0 | -2.8824 | 0.0 |
| 3 | 8 | 3 | 37.5 | 0 | 5 | 27.5 | 25.125 | -2.375 | -4.0 |
| 4 | 3 | 1 | 33.33 | 0 | 2 | 23.3333 | 22.7 | -0.6333 | -6.9 |

**By source role:** `anchor` n=9, 8 wins / 0 ties / 1 worse (88.89%, margin +17.4444, mean penalties 29.3333 vs 46.7778); `human` n=26, 8/6/12 (30.77%, -6.8077, 40.0385 vs 33.2308); `better` n=25, 13/1/11 (52.0%, +1.564, 27.56 vs 29.124).
**By positive tier:** `human` n=27, 14 wins / 2 ties / 11 worse (51.85%, margin +5.1889, 29.1852 vs 34.3741); `better` n=33, 15/5/13 (45.45%, -3.6667, 36.5455 vs 32.8788).
**By direction:** `en->non_en` n=9, 88.89%, +17.4444; `non_en->en` n=4, 75.0%, +26.0; `non_en->non_en` n=47, 38.3%, -5.1468.
**Source-role paired comparison:** **n_pairs=1** matched group (source language ru) in this sampled subset: human-source win rate 100% vs better-source 0%, mean margins +5.0 vs -19.0 (diff -24.0); 25 human-only + 24 better-only unmatched groups; 9 anchor rows excluded; 0 unjudged matched groups. One matched pair is far too small to support a source-role conclusion.

### 10.3 Direct human-vs-BETTER quality (SOURCE = English anchor; 20 sampled docs, all judged)

Mean human penalty **33.6** (median 30.5) vs BETTER **30.405** (median 28.0); paired mean delta **-3.195** (median 0.0); **9 wins / 3 ties / 8 losses** (45% wins, 15% ties, 40% losses; human wins 8). The 3 ties are zero-edit identical docs (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`); among 17 edited docs: 9 wins / 0 ties / 8 losses. Mean judged errors human 6.8 vs BETTER 6.05; both flagged 100%. By language (n=3 each except ja n=2): pt delta -26.3 (2W/0T/1L), zh -9.0 (2/0/1), ru -5.0 (2/0/1), fr +0.333 (1/0/2), de +8.333 (0/2/1), es +6.667 (1/1/1), ja +5.5 (1/0/1). By anchor: vaccine -22.333, timothy-snyder -14.0, marginal-cost +2.275, poetry +5.0, mount-everest +12.5. Direct scores/results are unchanged from the previous sampled run (same 20 docs; hash `04ec2158…`).

### 10.4 Judge vs construction gold (42 sampled deterministic-gold negatives; 18 pending-audit negatives excluded)

- **Overall:** detection 100% (42/42 flagged); mean gold penalty **9.9048** (median 6.0) vs judge **35.8119** (median 30.0), ratio 3.6156×; mean delta +25.9071; **Spearman -0.108**; severity exact **66.67%** / within one level **95.24%**; mean judge errors 6.5 vs gold 1.9286. `n_pending_audit_excluded=18` (10 RTT + 8 LLM pending-audit judged rows excluded from gold agreement; never gold).
- **By complexity:** multi n=25, gold 12.796 vs judge 30.804 (ratio 2.4073×, Spearman -0.2872, exact 80.0%, within 100%); single n=17, gold 5.6529 vs judge 43.1765 (7.6379×, Spearman +0.3643, exact 47.06%, within 88.24%).
- **By injected error count:** n=1 n=17 gold/judge 5.6529/43.1765 (Spearman +0.3643, exact 47.06%/within 88.24%); n=2 n=14 10.6643/35.7857 (-0.0383, 78.57%/100%); n=3 n=8 14.275/25.125 (-0.1367, 87.5%/100%); n=4 n=3 18.8/22.7 (-0.5, 66.67%/100%).
- **Clean positives:** flagged 100% (60/60; human mean penalty 29.1852, better 36.5455), so binary detection/FPR are saturated; no positive is treated as carrying a gold MQM score.

### 10.5 Generated evaluation tables (`summary_tables.md`, verbatim with headings demoted)

The tables below are copied from the refreshed `data/evaluations/triplets-8lang-5docs-v1/summary_tables.md` (and staging `EVALUATION_TABLES.md`); they include sampling metadata, usage/cost, triplet breakdowns (source role, positive tier, role×tier, direction, negative group, negative op, negative complexity, injected-error count, languages, pairs, anchors), source-role comparison, direct comparisons, judge-vs-gold (deterministic gold only), and positive clean FPR.

### Triplet MQM-judge evaluation — triplets-8lang-5docs-v1

- Generated: 2026-12-19T08:58:11Z · judge prompt `judge-v1` (system sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`) · **blind** (language names + SOURCE/TARGET only)
- Backend: **openai** · model: **gpt-6-luna** · reasoning effort: `low` · max_output_tokens 4096 · concurrency 6 · max_attempts 2
- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1; words = CJK-aware `word_count`.

#### Evaluation sampling (seeded stratified subset)

- Config: `sample_triplets=60` · `sample_direct_pairs=20` · `sample_seed=13` · `stratify_by=['source_role', 'positive_tier', 'negative_complexity', 'target_lang']` (null/<=0 = all; empty `stratify_by` = seeded uniform shuffle)
- Subset evaluated: **true** · totals/excluded: triplets 60/210 selected (150 excluded), direct docs 20/35 selected (15 excluded).

| collection | total | selected | excluded | strata | configured_sample |
|---|---|---|---|---|---|
| triplets | 210 | 60 | 150 | 85 | 60 |
| direct human-vs-BETTER docs | 35 | 20 | 15 | 7 | 20 |

- Selection: seeded within-stratum shuffle + round-robin over seeded-shuffled strata; one stratum ('all') when stratify_by is empty; selected rows are returned in dataset order. Full strata counts and selected ids are in `summary.json` → `evaluation_sampling` and in `usage.json`; each result row embeds its collection's total/selected/excluded counts.

#### Inputs, dedupe, usage and cost

| metric | value |
|---|---|
| triplet positive occurrences | 60 |
| triplet negative occurrences | 60 |
| direct human-vs-BETTER occurrences | 40 |
| total judge occurrences | 160 |
| unique judge inputs | 134 |
| duplicates collapsed | 26 |
| unique triplet inputs | 99 |
| unique direct inputs | 37 |
| shared between triplet and direct | 2 |
| direct identical-text pairs (0-edit BETTER) | 3 |

| usage | value |
|---|---|
| requests (unique inputs) | 134 |
| accepted | 134 |
| failed | 0 |
| cached hits | 116 |
| live requests | 18 |
| input tokens | 334452 |
| cached input tokens | 0 |
| cache write tokens | 334398 |
| output tokens | 13853 |
| reasoning tokens | 7607 |
| total tokens | 348305 |
| cost USD | 0.04873165 |
| cost_complete | True |
| providers | openai |
| models | gpt-6-luna |

- Cumulative ledger (`judge_calls.jsonl`): 18 billed calls, 348305 tokens, cost USD 0.04873165 (cost_complete=True).
- Budget guard: live cost USD 0.04873165 of cap 2.0; stopped=False; executed 134 keys, unexecuted 0.

**Failures:** 0.

#### Triplet evaluation (SOURCE vs positive / SOURCE vs negative)

| metric | value |
|---|---|
| triplets | 60 |
| judged | 60 |
| failed | 0 |
| positive wins | 29 |
| ties | 7 |
| positive worse (negative wins) | 24 |
| positive win rate % | 48.33 |
| tie % | 11.67 |
| positive worse % | 40.0 |
| mean positive penalty | 33.2333 |
| median positive penalty | 25.0 |
| mean negative penalty | 33.5517 |
| median negative penalty | 26.5 |
| mean margin (negative − positive) | 0.3183 |
| median margin | 0.0 |
| mean positive errors | 6.2333 |
| mean negative errors | 5.9 |
| positive flagged % (clean FPR) | 100.0 |
| negative flagged rate % | 100.0 |

##### By source role

| source_role | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | 9 | 9 | 8 | 88.89 | 0 | 1 | 29.33 | 46.78 | 17.44 | 22.00 | 7.11 | 9.89 | 100.00 | 100.00 |
| better | 25 | 25 | 13 | 52.00 | 1 | 11 | 27.56 | 29.12 | 1.56 | 4.00 | 5.00 | 4.84 | 100.00 | 100.00 |
| human | 26 | 26 | 8 | 30.77 | 6 | 12 | 40.04 | 33.23 | -6.81 | 0.00 | 7.12 | 5.54 | 100.00 | 100.00 |

##### By positive tier

| positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | 33 | 33 | 15 | 45.45 | 5 | 13 | 36.55 | 32.88 | -3.67 | 0.00 | 6.97 | 5.48 | 100.00 | 100.00 |
| human | 27 | 27 | 14 | 51.85 | 2 | 11 | 29.19 | 34.37 | 5.19 | 5.00 | 5.33 | 6.41 | 100.00 | 100.00 |

##### By source role × positive tier

| source_role | positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | better | 5 | 5 | 5 | 100.00 | 0 | 0 | 26.40 | 48.20 | 21.80 | 22.00 | 7.20 | 10.60 | 100.00 | 100.00 |
| anchor | human | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.00 | 12.00 | 14.50 | 7.00 | 9.00 | 100.00 | 100.00 |
| better | better | 13 | 13 | 8 | 61.54 | 1 | 4 | 23.77 | 27.00 | 3.23 | 5.00 | 4.38 | 3.92 | 100.00 | 100.00 |
| better | human | 12 | 12 | 5 | 41.67 | 0 | 7 | 31.67 | 31.43 | -0.24 | -4.00 | 5.67 | 5.83 | 100.00 | 100.00 |
| human | better | 15 | 15 | 2 | 13.33 | 4 | 9 | 51.00 | 32.87 | -18.13 | -10.00 | 9.13 | 5.13 | 100.00 | 100.00 |
| human | human | 11 | 11 | 6 | 54.55 | 2 | 3 | 25.09 | 33.73 | 8.64 | 10.00 | 4.36 | 6.09 | 100.00 | 100.00 |

##### By direction

| direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en->non_en | 9 | 9 | 8 | 88.89 | 0 | 1 | 29.33 | 46.78 | 17.44 | 22.00 | 7.11 | 9.89 | 100.00 | 100.00 |
| non_en->en | 4 | 4 | 3 | 75.00 | 0 | 1 | 36.50 | 62.50 | 26.00 | 30.00 | 7.50 | 12.50 | 100.00 | 100.00 |
| non_en->non_en | 47 | 47 | 18 | 38.30 | 7 | 22 | 33.70 | 28.56 | -5.15 | 0.00 | 5.96 | 4.57 | 100.00 | 100.00 |

##### By positive tier × direction

| positive_tier | direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | en->non_en | 5 | 5 | 5 | 100.00 | 0 | 0 | 26.40 | 48.20 | 21.80 | 22.00 | 7.20 | 10.60 | 100.00 | 100.00 |
| better | non_en->non_en | 28 | 28 | 10 | 35.71 | 5 | 13 | 38.36 | 30.14 | -8.21 | 0.00 | 6.93 | 4.57 | 100.00 | 100.00 |
| human | en->non_en | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.00 | 12.00 | 14.50 | 7.00 | 9.00 | 100.00 | 100.00 |
| human | non_en->en | 4 | 4 | 3 | 75.00 | 0 | 1 | 36.50 | 62.50 | 26.00 | 30.00 | 7.50 | 12.50 | 100.00 | 100.00 |
| human | non_en->non_en | 19 | 19 | 8 | 42.11 | 2 | 9 | 26.84 | 26.22 | -0.63 | 0.00 | 4.53 | 4.58 | 100.00 | 100.00 |

##### By negative group (HF subset)

| negative_group | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| negative_llm | 8 | 8 | 3 | 37.50 | 2 | 3 | 25.25 | 22.88 | -2.38 | 0.00 | 4.25 | 3.88 | 100.00 | 100.00 |
| negative_rtt | 10 | 10 | 5 | 50.00 | 2 | 3 | 35.00 | 32.60 | -2.40 | 2.50 | 6.60 | 5.00 | 100.00 | 100.00 |
| negative_rule_based | 42 | 42 | 21 | 50.00 | 3 | 18 | 34.33 | 35.81 | 1.48 | 2.50 | 6.52 | 6.50 | 100.00 | 100.00 |

##### By negative op

| negative_op | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 45.00 | 67.00 | 22.00 | 22.00 | 9.00 | 15.00 | 100.00 | 100.00 |
| char_typo | 1 | 1 | 0 | 0.00 | 0 | 1 | 21.00 | 16.00 | -5.00 | -5.00 | 5.00 | 4.00 | 100.00 | 100.00 |
| char_typo+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 36.00 | 60.00 | 24.00 | 24.00 | 8.00 | 12.00 | 100.00 | 100.00 |
| char_typo+punct_delete+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 22.00 | -3.00 | -3.00 | 5.00 | 6.00 | 100.00 | 100.00 |
| char_typo+span_repeat | 1 | 1 | 1 | 100.00 | 0 | 0 | 45.00 | 76.00 | 31.00 | 31.00 | 9.00 | 16.00 | 100.00 | 100.00 |
| llm_conjunction_substitution | 2 | 2 | 1 | 50.00 | 1 | 0 | 23.00 | 25.50 | 2.50 | 2.50 | 3.00 | 3.50 | 100.00 | 100.00 |
| llm_hypernym+llm_unit_substitution | 1 | 1 | 1 | 100.00 | 0 | 0 | 6.00 | 10.00 | 4.00 | 4.00 | 2.00 | 2.00 | 100.00 | 100.00 |
| llm_interrogative | 1 | 1 | 0 | 0.00 | 0 | 1 | 40.00 | 30.00 | -10.00 | -10.00 | 8.00 | 6.00 | 100.00 | 100.00 |
| llm_mask_infill | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 21.00 | 7.00 | 7.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| llm_modality_change | 1 | 1 | 0 | 0.00 | 1 | 0 | 21.00 | 21.00 | 0.00 | 0.00 | 5.00 | 5.00 | 100.00 | 100.00 |
| llm_pos_shift+llm_lexical_consistency | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 20.00 | -5.00 | -5.00 | 5.00 | 4.00 | 100.00 | 100.00 |
| llm_tense+llm_omit_ne | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 30.00 | -20.00 | -20.00 | 2.00 | 2.00 | 100.00 | 100.00 |
| ne_swap | 2 | 2 | 2 | 100.00 | 0 | 0 | 26.00 | 72.50 | 46.50 | 46.50 | 6.00 | 14.50 | 100.00 | 100.00 |
| num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 60.00 | 65.00 | 5.00 | 5.00 | 12.00 | 13.00 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 1 | 1 | 0 | 0.00 | 1 | 0 | 25.00 | 25.00 | 0.00 | 0.00 | 1.00 | 1.00 | 100.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 25.00 | -25.00 | -25.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| parenthetical_delete+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 35.00 | 15.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| punct_add | 1 | 1 | 0 | 0.00 | 1 | 0 | 25.00 | 25.00 | 0.00 | 0.00 | 1.00 | 1.00 | 100.00 | 100.00 |
| punct_delete+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 32.00 | 18.00 | 18.00 | 6.00 | 8.00 | 100.00 | 100.00 |
| punct_delete+num_swap+ne_swap+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 25.00 | -10.00 | -10.00 | 7.00 | 5.00 | 100.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 30.00 | 15.00 | 15.00 | 3.00 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 18.00 | 15.00 | -3.00 | -3.00 | 6.00 | 3.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 30.00 | 25.00 | -5.00 | -5.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 27.00 | 6.00 | 6.00 | 5.00 | 7.00 | 100.00 | 100.00 |
| rtt_en | 9 | 9 | 4 | 44.44 | 2 | 3 | 37.78 | 29.00 | -8.78 | 0.00 | 7.11 | 4.11 | 100.00 | 100.00 |
| rtt_fr | 1 | 1 | 1 | 100.00 | 0 | 0 | 10.00 | 65.00 | 55.00 | 55.00 | 2.00 | 13.00 | 100.00 | 100.00 |
| sentence_delete | 2 | 2 | 0 | 0.00 | 0 | 2 | 42.50 | 22.50 | -20.00 | -20.00 | 2.50 | 2.50 | 100.00 | 100.00 |
| sentence_delete+case_error | 1 | 1 | 0 | 0.00 | 0 | 1 | 60.00 | 35.00 | -25.00 | -25.00 | 12.00 | 7.00 | 100.00 | 100.00 |
| sentence_delete+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 25.00 | 5.00 | 5.00 | 4.00 | 1.00 | 100.00 | 100.00 |
| sentence_duplicate | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 20.00 | -25.00 | -25.00 | 9.00 | 4.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 25.00 | -10.00 | -10.00 | 7.00 | 5.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 30.00 | 45.00 | 15.00 | 15.00 | 6.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 11.00 | -9.00 | -9.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+sentence_truncate | 1 | 1 | 0 | 0.00 | 0 | 1 | 125.00 | 55.00 | -70.00 | -70.00 | 25.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 15.00 | -30.00 | -30.00 | 9.00 | 3.00 | 100.00 | 100.00 |
| span_repeat | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 50.00 | 30.00 | 30.00 | 4.00 | 2.00 | 100.00 | 100.00 |
| span_repeat+parenthetical_delete+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 22.00 | 7.00 | 7.00 | 3.00 | 6.00 | 100.00 | 100.00 |
| unrelated_insert | 2 | 2 | 1 | 50.00 | 0 | 1 | 80.00 | 73.00 | -7.00 | -7.00 | 16.00 | 9.00 | 100.00 | 100.00 |
| word_drop | 1 | 1 | 0 | 0.00 | 1 | 0 | 20.00 | 20.00 | 0.00 | 0.00 | 4.00 | 4.00 | 100.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 31.00 | 11.00 | 11.00 | 4.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 40.00 | 35.00 | -5.00 | -5.00 | 8.00 | 7.00 | 100.00 | 100.00 |
| word_drop+span_repeat+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 10.00 | 36.00 | 26.00 | 26.00 | 2.00 | 8.00 | 100.00 | 100.00 |
| word_swap | 4 | 4 | 4 | 100.00 | 0 | 0 | 22.50 | 33.75 | 11.25 | 10.00 | 4.50 | 5.75 | 100.00 | 100.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 13.10 | -6.90 | -6.90 | 4.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 25.00 | -20.00 | -20.00 | 9.00 | 5.00 | 100.00 | 100.00 |

##### By negative complexity (single vs multi)

| negative_complexity | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 28 | 28 | 12 | 42.86 | 1 | 15 | 32.14 | 29.65 | -2.50 | -3.00 | 6.14 | 5.82 | 100.00 | 100.00 |
| rtt | 10 | 10 | 5 | 50.00 | 2 | 3 | 35.00 | 32.60 | -2.40 | 2.50 | 6.60 | 5.00 | 100.00 | 100.00 |
| single | 22 | 22 | 12 | 54.55 | 4 | 6 | 33.82 | 38.95 | 5.14 | 5.00 | 6.18 | 6.41 | 100.00 | 100.00 |

##### By negative error count (injected errors)

Typed negative error-count breakdown (pending-audit RTT negatives have no typed injected-error count and are excluded here; see the negative-group and negative-complexity tables).

| negative_injected_error_count | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 22 | 22 | 12 | 54.55 | 4 | 6 | 33.82 | 38.95 | 5.14 | 5.00 | 6.18 | 6.41 | 100.00 | 100.00 |
| 2 | 17 | 17 | 8 | 47.06 | 1 | 8 | 35.88 | 33.00 | -2.88 | 0.00 | 6.71 | 5.94 | 100.00 | 100.00 |
| 3 | 8 | 8 | 3 | 37.50 | 0 | 5 | 27.50 | 25.12 | -2.38 | -4.00 | 5.50 | 5.62 | 100.00 | 100.00 |
| 4 | 3 | 3 | 1 | 33.33 | 0 | 2 | 23.33 | 22.70 | -0.63 | -6.90 | 4.67 | 5.67 | 100.00 | 100.00 |

##### By source language

| source_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 7 | 7 | 3 | 42.86 | 0 | 4 | 31.71 | 27.29 | -4.43 | -10.00 | 6.00 | 4.43 | 100.00 | 100.00 |
| en | 9 | 9 | 8 | 88.89 | 0 | 1 | 29.33 | 46.78 | 17.44 | 22.00 | 7.11 | 9.89 | 100.00 | 100.00 |
| es | 4 | 4 | 1 | 25.00 | 0 | 3 | 41.25 | 31.50 | -9.75 | -10.00 | 8.25 | 6.50 | 100.00 | 100.00 |
| fr | 10 | 10 | 2 | 20.00 | 5 | 3 | 27.50 | 24.70 | -2.80 | 0.00 | 2.70 | 2.70 | 100.00 | 100.00 |
| ja | 9 | 9 | 6 | 66.67 | 2 | 1 | 20.67 | 38.33 | 17.67 | 10.00 | 3.33 | 5.44 | 100.00 | 100.00 |
| pt | 8 | 8 | 3 | 37.50 | 0 | 5 | 58.38 | 34.75 | -23.62 | -4.00 | 11.88 | 7.25 | 100.00 | 100.00 |
| ru | 5 | 5 | 2 | 40.00 | 0 | 3 | 28.00 | 23.82 | -4.18 | -6.90 | 5.60 | 4.80 | 100.00 | 100.00 |
| zh | 8 | 8 | 4 | 50.00 | 0 | 4 | 34.38 | 35.75 | 1.38 | 0.00 | 6.88 | 6.25 | 100.00 | 100.00 |

##### By target language

| target_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 8 | 8 | 1 | 12.50 | 4 | 3 | 32.50 | 27.62 | -4.88 | 0.00 | 2.50 | 2.62 | 100.00 | 100.00 |
| en | 4 | 4 | 3 | 75.00 | 0 | 1 | 36.50 | 62.50 | 26.00 | 30.00 | 7.50 | 12.50 | 100.00 | 100.00 |
| es | 6 | 6 | 1 | 16.67 | 1 | 4 | 71.83 | 36.52 | -35.32 | -28.45 | 14.50 | 7.33 | 100.00 | 100.00 |
| fr | 8 | 8 | 4 | 50.00 | 0 | 4 | 28.75 | 29.88 | 1.12 | -1.00 | 5.75 | 5.38 | 100.00 | 100.00 |
| ja | 5 | 5 | 2 | 40.00 | 0 | 3 | 24.40 | 26.00 | 1.60 | -3.00 | 5.20 | 6.00 | 100.00 | 100.00 |
| pt | 6 | 6 | 3 | 50.00 | 0 | 3 | 23.50 | 18.50 | -5.00 | 0.50 | 5.50 | 3.83 | 100.00 | 100.00 |
| ru | 12 | 12 | 8 | 66.67 | 2 | 2 | 21.83 | 29.42 | 7.58 | 6.00 | 4.50 | 4.42 | 100.00 | 100.00 |
| zh | 11 | 11 | 7 | 63.64 | 0 | 4 | 36.55 | 44.55 | 8.00 | 10.00 | 7.09 | 8.18 | 100.00 | 100.00 |

##### By anchor

| anchor_id | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en:marginal-cost | 10 | 10 | 5 | 50.00 | 0 | 5 | 26.60 | 40.51 | 13.91 | 1.55 | 5.00 | 7.00 | 100.00 | 100.00 |
| en:mount-everest | 8 | 8 | 5 | 62.50 | 1 | 2 | 20.38 | 22.38 | 2.00 | 5.50 | 4.38 | 4.88 | 100.00 | 100.00 |
| en:poetry | 19 | 19 | 9 | 47.37 | 6 | 4 | 30.37 | 35.68 | 5.32 | 0.00 | 4.05 | 4.95 | 100.00 | 100.00 |
| en:timothy-snyder | 12 | 12 | 7 | 58.33 | 0 | 5 | 22.33 | 27.50 | 5.17 | 5.00 | 5.67 | 6.17 | 100.00 | 100.00 |
| en:vaccine | 11 | 11 | 3 | 27.27 | 0 | 8 | 65.45 | 38.27 | -27.18 | -19.00 | 13.09 | 7.00 | 100.00 | 100.00 |

#### Source-role comparison: human translation vs BETTER as non-English source

Matched triplet combos share anchor, ordered pair (s→t), positive tier and negative record; only the SOURCE text differs (human translation vs BETTER translation of the same source article). margin = negative penalty − positive penalty; diff = better-source margin − human-source margin (positive = BETTER source gives a larger margin).

| scope | n_pairs | human_src_win% | better_src_win% | both_win | human_only_win | better_only_win | neither_win | mean_margin_human_src | mean_margin_better_src | mean_diff_better-human | median_diff_better-human | better_margin_higher | human_margin_higher | equal_margin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 100.00 | 0.00 | 0 | 1 | 0 | 0 | 5.00 | -19.00 | -24.00 | -24.00 | 0 | 1 | 0 |
| src=ru | 100.00 | 0.00 | 0 | 1 | 0 | 0 | 5.00 | -19.00 | -24.00 | -24.00 | 0 | 1 | 0 |

- Excluded `anchor` rows (English source): 9 · unmatched human-only groups: 25 · better-only groups: 24 · unjudged matched groups: 0.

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

- Pending-audit LLM negatives (`llm_generated_pending_audit`) and RTT negatives (`rtt_generated_pending_audit`) are never gold_by_construction and are excluded from construction-gold agreement: 18 triplets (18 judged; by negative group {"negative_llm": 8, "negative_rtt": 10}).

| n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 42 | 100.00 | -0.11 | 9.90 | 35.81 | 25.91 | 6.50 | 66.67 | 95.24 |

##### By negative op

| negative_op | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 1 | 1 | 100.00 | – | 1.00 | 67.00 | 66.00 | 15.00 | 0.00 | 100.00 |
| char_typo | 1 | 1 | 100.00 | – | 1.00 | 16.00 | 15.00 | 4.00 | 0.00 | 100.00 |
| char_typo+num_swap | 1 | 1 | 100.00 | – | 6.00 | 60.00 | 54.00 | 12.00 | 100.00 | 100.00 |
| char_typo+punct_delete+num_swap | 1 | 1 | 100.00 | – | 6.10 | 22.00 | 15.90 | 6.00 | 100.00 | 100.00 |
| char_typo+span_repeat | 1 | 1 | 100.00 | – | 6.00 | 76.00 | 70.00 | 16.00 | 100.00 | 100.00 |
| ne_swap | 2 | 2 | 100.00 | – | 5.00 | 72.50 | 67.50 | 14.50 | 100.00 | 100.00 |
| num_swap | 1 | 1 | 100.00 | – | 5.00 | 65.00 | 60.00 | 13.00 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 1.00 | 0.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 100.00 | – | 30.00 | 25.00 | -5.00 | 5.00 | 0.00 | 100.00 |
| parenthetical_delete+unrelated_insert | 1 | 1 | 100.00 | – | 30.00 | 35.00 | 5.00 | 3.00 | 100.00 | 100.00 |
| punct_add | 1 | 1 | 100.00 | – | 0.10 | 25.00 | 24.90 | 1.00 | 0.00 | 0.00 |
| punct_delete+num_swap | 1 | 1 | 100.00 | – | 5.10 | 32.00 | 26.90 | 8.00 | 100.00 | 100.00 |
| punct_delete+num_swap+ne_swap+unrelated_insert | 1 | 1 | 100.00 | – | 35.10 | 25.00 | -10.10 | 5.00 | 0.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 100.00 | – | 10.20 | 30.00 | 19.80 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete | 1 | 1 | 100.00 | – | 5.10 | 15.00 | 9.90 | 3.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 100.00 | – | 10.10 | 25.00 | 14.90 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 100.00 | – | 5.10 | 27.00 | 21.90 | 7.00 | 100.00 | 100.00 |
| sentence_delete | 2 | 2 | 100.00 | – | 5.00 | 22.50 | 17.50 | 2.50 | 50.00 | 100.00 |
| sentence_delete+case_error | 1 | 1 | 100.00 | – | 6.00 | 35.00 | 29.00 | 7.00 | 100.00 | 100.00 |
| sentence_delete+num_swap | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 1.00 | 0.00 | 100.00 |
| sentence_duplicate | 1 | 1 | 100.00 | – | 5.00 | 20.00 | 15.00 | 4.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 5.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 100.00 | – | 11.00 | 45.00 | 34.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 100.00 | – | 15.00 | 11.00 | -4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+sentence_truncate | 1 | 1 | 100.00 | – | 10.00 | 55.00 | 45.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 100.00 | – | 11.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| span_repeat | 1 | 1 | 100.00 | – | 5.00 | 50.00 | 45.00 | 2.00 | 0.00 | 100.00 |
| span_repeat+parenthetical_delete+unrelated_insert | 1 | 1 | 100.00 | – | 35.00 | 22.00 | -13.00 | 6.00 | 0.00 | 100.00 |
| unrelated_insert | 2 | 2 | 100.00 | – | 25.00 | 73.00 | 48.00 | 9.00 | 100.00 | 100.00 |
| word_drop | 1 | 1 | 100.00 | – | 5.00 | 20.00 | 15.00 | 4.00 | 100.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 100.00 | – | 6.00 | 31.00 | 25.00 | 7.00 | 100.00 | 100.00 |
| word_drop+sentence_delete | 1 | 1 | 100.00 | – | 10.00 | 35.00 | 25.00 | 7.00 | 100.00 | 100.00 |
| word_drop+span_repeat+parenthetical_delete | 1 | 1 | 100.00 | – | 15.00 | 36.00 | 21.00 | 8.00 | 100.00 | 100.00 |
| word_swap | 4 | 4 | 100.00 | – | 1.00 | 33.75 | 32.75 | 5.75 | 0.00 | 75.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.10 | 13.10 | 2.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.00 | 25.00 | 14.00 | 5.00 | 100.00 | 100.00 |

##### By negative complexity

| negative_complexity | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| multi | 25 | 25 | 100.00 | -0.29 | 12.80 | 30.80 | 18.01 | 6.20 | 80.00 | 100.00 |
| single | 17 | 17 | 100.00 | 0.36 | 5.65 | 43.18 | 37.52 | 6.94 | 47.06 | 88.24 |

##### By negative error count

| negative_injected_error_count | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 17 | 17 | 100.00 | 0.36 | 5.65 | 43.18 | 37.52 | 6.94 | 47.06 | 88.24 |
| 2 | 14 | 14 | 100.00 | -0.04 | 10.66 | 35.79 | 25.12 | 6.64 | 78.57 | 100.00 |
| 3 | 8 | 8 | 100.00 | -0.14 | 14.28 | 25.12 | 10.85 | 5.62 | 87.50 | 100.00 |
| 4 | 3 | 3 | 100.00 | -0.50 | 18.80 | 22.70 | 3.90 | 5.67 | 66.67 | 100.00 |

##### By target language

| target_lang | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| de | 5 | 5 | 100.00 | 0.52 | 6.22 | 28.20 | 21.98 | 3.40 | 40.00 | 80.00 |
| en | 3 | 3 | 100.00 | -0.87 | 5.33 | 61.67 | 56.33 | 12.33 | 100.00 | 100.00 |
| es | 4 | 4 | 100.00 | 0.20 | 14.07 | 43.27 | 29.20 | 8.50 | 100.00 | 100.00 |
| fr | 6 | 6 | 100.00 | -0.38 | 13.67 | 27.33 | 13.67 | 4.67 | 50.00 | 100.00 |
| ja | 4 | 4 | 100.00 | 0.80 | 5.80 | 27.50 | 21.70 | 6.50 | 75.00 | 100.00 |
| pt | 3 | 3 | 100.00 | 0.50 | 7.03 | 20.00 | 12.97 | 4.00 | 100.00 | 100.00 |
| ru | 8 | 8 | 100.00 | -0.18 | 8.40 | 29.00 | 20.60 | 4.50 | 62.50 | 87.50 |
| zh | 9 | 9 | 100.00 | -0.42 | 13.23 | 48.78 | 35.54 | 9.22 | 55.56 | 100.00 |

##### Positive clean FPR by positive tier

| positive_tier | n | flagged | flagged% | mean_penalty | mean_errors |
|---|---|---|---|---|---|
| better | 33 | 33 | 100.00 | 36.55 | 6.97 |
| human | 27 | 27 | 100.00 | 29.19 | 5.33 |

#### Limitations

- Single judge pass per judge input (no repeated sampling / aggregation); temperature is fixed by reasoning_effort.
- The judge model (gpt-6-luna) is the same model family that generated the BETTER translations: self-preference and self-consistency bias are possible.
- Whole-document judging on very long articles (up to ~184k chars per prompt): localized errors in long texts can be under-detected; no segment alignment or sentence-level FSP loop.
- Human translations are current Wikipedia article revisions (plain-text extracts), not CX raw-MT pairs, and are assumed clean seeds ('clean_seed_assumed'); the MQM judge nevertheless finds real errors in them.
- No human audit of judge errors or of BETTER rows; construction-gold negatives are deterministic per-error-count perturbations (single- and multi-error, n distinct ops with non-overlapping mapped spans), not independent human MQM labels. LLM-perturbed (llm_generated_pending_audit) and round-trip-translation (rtt_generated_pending_audit) negatives are pending-audit, never gold_by_construction, and are excluded from construction-gold agreement; RTT negatives have no typed MQM error count.
- Evaluation may use a seeded stratified subset (evaluation.sample_triplets / sample_direct_pairs) instead of all triplets/direct docs; metrics cover only sampled rows and are not a full-dataset census (total/selected/excluded counts and selected ids are recorded in evaluation_sampling).
- CJK length normalisation counts CJK characters individually via perturb.word_count; penalties are raw additive weighted counts, so length affects per-1k metrics more than raw penalty totals.
- 5 accepted BETTER docs claimed 0 edits (identical text to the human translation): their direct human-vs-BETTER judge inputs collapse to one deduplicated call and are ties by construction.
- Triplet rows are treated as independent samples in aggregate metrics even when they share sources/targets; the paired source_role comparison controls for anchor, language pair, positive tier and negative record.
- Per-row provenance and judge keys refer to the unique deduplicated judge call; usage/cost is counted once per unique call.

### 10.6 Findings — direct answers (sampled refreshed evaluation)

1. **Does the positive beat its negative?** On raw penalty, **29/60 (48.33%)** positive wins, 7 ties, 24 positive worse (40.0%); mean margin **+0.3183** (median 0). All rows flagged on both sides; separation is weak and sample-specific.
2. **Do negative groups differ?** Sampled deterministic-gold (n=42): 50.0% wins, mean margin +1.4786; pending-audit RTT (n=10): 50.0% wins, mean margin -2.4; pending-audit LLM (n=8): 37.5% wins, mean margin -2.375. RTT/LLM subsets are small and pending audit; only deterministic-gold rows enter construction-gold agreement.
3. **Single vs multi vs RTT:** single n=22 54.55% wins / +5.1364; multi n=28 42.86% / -2.4964; RTT n=10 50.0% / -2.4. Typed injected-error counts: n=1 54.55% (+5.1364, n=22), n=2 47.06% (-2.8824, n=17), n=3 37.5% (-2.375, n=8), n=4 33.33% (-0.6333, n=3).
4. **Does BETTER beat human in direct comparison?** Yes on average: 30.405 vs 33.6 penalty, mean delta -3.195, 9 wins / 3 ties / 8 losses; 3 ties are zero-edit identical docs; 17 edited docs: 9W/8L. Same 20 docs/results as prior run.
5. **Does BETTER as source role / positive tier help?** Paired source-role n=1 only (human+5.0 vs better-19.0; far too small for conclusions); unpaired anchor 88.89% (n=9, +17.4444), better 52.0% (n=25, +1.564), human 30.77% (n=26, -6.8077). Positive tier: human 51.85% (+5.1889, n=27) vs better 45.45% (-3.6667, n=33).
6. **Does the judge agree with construction gold?** Only weak/negative rank agreement on 42 deterministic-gold sampled negatives: Spearman -0.108, detection 100% (saturated), mean judge penalty 3.62× gold, exact severity 66.67% / within one level 95.24%. RTT/LLM pending-audit negatives are excluded.

### 10.7 Phase 2 limitations

Single judge pass, whole-document judging (prompts up to ~168k chars), same-model-family judge (`gpt-6-luna` judges BETTER generated by `gpt-6-luna`), no human audit, construction gold is fixed by perturbation design and not independent human MQM, 100% flag rate on clean positives/negatives saturates binary metrics, sampled subset only (60/210 triplets, 20/35 direct docs; 18 pending-audit negatives incl. only 10 RTT/8 LLM exploratory), tiny per-cell counts, pair sampling is deterministic 20-pair subset, 3 direct pairs are identical-text zero-edit ties, and cost accounting is per unique deduped judge call.

### 10.8 Evaluation artifacts and hashes (`data/evaluations/triplets-8lang-5docs-v1/`)

| artifact | rows | bytes | sha256 |
|---|---:|---:|---|
| `summary.json` | — | 197,418 | `bccae71c9ac312eb95e91c69d96db8f5ec3c21a7149703593265ad6ed5bdc683` |
| `usage.json` | — | 46,882 | `831cc33de556af433579823fb126963833ee6ead933114577d5518d289cd6d00` |
| `summary_tables.md` | — | 30,707 | `1bbae2ecd8febb2b30839a4f494ba38e342165a98bfa53bf3f809403b027333f` |
| `results/triplets.jsonl` | 60 | 470,600 | `dadfda3f08937de7b9724455ac75a738f0f7250ceb123645165c8ad974949e0a` |
| `results/direct_human_vs_better.jsonl` | 20 | 134,811 | `04ec2158f283f6c01955c4005230efbbc2f0073903284eb77beaa98d8672386b` |
| `judge_calls.jsonl` | 18 ledger entries | 11,199 | `cfd0f72c7b9f82743263cbd0ed590d4313886b95cebbf1183716f64fbc537a89` |

### 10.9 Joined pair-level export (`judged_pairs.jsonl`) and HF staging bundle (refreshed; NOT uploaded)

- **Command:** `uv run python scripts/export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 --evaluation data\evaluations\triplets-8lang-5docs-v1 --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl`
- **Result:** **134 unique judged pairs** from **160 occurrences** (60 triplet positive + 60 triplet negative + 20 direct human + 20 direct better; 120 triplet usages + 40 direct usages; 26 duplicates collapsed; usage distribution 115×1, 13×2, 5×3, 1×4; max 4 usages/pair); `partial=true`, `60/210 triplets`, `20/35 direct docs`, 150 triplets + 15 direct docs excluded. Each row: `judge_key`, `judge_prompt_version` (`judge-v1`), `schema_version` (`1.0`), `source_lang`, `target_lang`, `source_text`, `target_text`, sorted unique `source_record_ids`/`candidate_record_ids`, sorted unique `usages`, `judge_score`, `judge_errors`, `judge_provenance`.
- **Artifact (staging):** `data/exports/hf-triplets-8lang-5docs-v1/evaluation/judged_pairs.jsonl` — 134 rows, **10,950,623 B**, sha256 `ab2d5b12ea3873e6bd4376440326e686da3a9799221f8de4ae3fb1713ff1d586`.
- **HF staging bundle** (`data/exports/hf-triplets-8lang-5docs-v1/`, git-ignored; **not uploaded** — Supervisor handles upload): **26 files** = dataset root 10 files (`anchors.jsonl`, `candidates.jsonl`, `documents.jsonl`, `triplets.jsonl`, `manifest.json`, `usage.json`, `failures.jsonl`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html`); `subsets/` 6 files (`positive.jsonl`, `better.jsonl`, `negative_rule_based.jsonl`, `negative_llm.jsonl`, **`negative_rtt.jsonl`**, `document_groups.jsonl`); `README.md` card (YAML configs `positive`, `better`, `negative_rule_based`, `negative_llm`, **`negative_rtt`**, `triplets`, `documents`, `anchors`, `document_groups`→`subsets/document_groups.jsonl`, `judged_pairs`, legacy `candidates`); `EVALUATION.md` (copy of this report); `EVALUATION_TABLES.md` (copy of sampled `summary_tables.md`); `evaluation/` 7 files (`judged_pairs.jsonl`, `judged_triplets.jsonl`, `judged_direct_human_vs_better.jsonl`, `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl`). All staging dataset/subset/evaluation hashes match the source artifacts; staging passes `validate_triplets.py` (plain + `.env` secret scan; no leaks).

## 11. Reproduce

```powershell
# install local Argos Translate language packs into data/cache/argos/packages (14 en<->xx directions),
# using the argostranslate overlay (packages are read from ARGOS_PACKAGES_DIR; the adapter sets MINISBD for Argos 1.9):
$env:ARGOS_PACKAGES_DIR = (Resolve-Path data\cache\argos\packages).Path
uv run --with argostranslate python -c "from argostranslate import package; want={(a,b) for a in ['fr','de','pt','es','zh','ja','ru'] for b in [('en',a),(a,'en')]}; [package.install_from_path(p.download()) for p in package.get_available_packages() if (p.from_code,p.to_code) in want and (p.from_code,p.to_code) not in {(q.from_code,q.to_code) for q in package.get_installed_packages()}]"

uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm/rtt_perturb.py synth_mqm/triplets.py synth_mqm/evaluate_triplets.py scripts/validate_triplets.py scripts/export_dataset.py tests/test_rtt_perturbation.py tests/test_triplets.py tests/test_triplet_groups.py tests/test_llm_perturbation_triplets.py tests/test_triplet_eval.py tests/test_validators.py
uv run --with argostranslate synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 --evaluation data\evaluations\triplets-8lang-5docs-v1 --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl
uv run python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v1
```

Local cache locations: Argos language packs `data/cache/argos/packages/` (14 directions; MiniSBD ONNX sentence-splitter cache under the Argos user data directory); RTT translation cache `data/cache/rtt/`; LLM content cache `data/cache/llm/`; judge cache `data/cache/judge/`. Sampling CLI overrides (all = 0/negative; `--no-stratify` disables strata): `--sample-triplets 60 --sample-direct-pairs 20 --sample-seed 13 [--no-stratify]`.
