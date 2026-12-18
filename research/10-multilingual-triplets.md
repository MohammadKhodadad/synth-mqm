# 10 — Multilingual all-to-all triplets (8 languages) + MQM judge evaluation

**Status:** **Phase 1 and Phase 2 complete (random multi-error negatives + configurable sampled MQM evaluation).** Phase 1: triplet pipeline, offline tests, live 5-document x 8-language dataset, validation, export (§1–§6); the current dataset adds **80 random deterministic multi-error negatives** (961 perturbed rows = 881 single + 80 multi; 1036 candidates) and triplets include multi negatives by configured quota (**140 triplets = 70 multi + 70 single**). Phase 2: configurable sampled blind MQM-judge evaluation (§7) ran on a deterministic stratified subset of **60/140 triplets and 20/35 direct human-vs-BETTER docs** (`sample_seed=13`, `stratify_by=source_role,positive_tier,negative_complexity,target_lang`; 160 occurrences -> 135 unique judge inputs, 31 live calls, 0 failures, cost **$0.09535969**). Headline (sampled): the judge flags errors in **100% of positives and negatives**, so binary detection/FPR are saturated; on raw penalty the positive beats its negative in **30/60 (50.0%)** triplets (ties 7, positive worse 23 = 38.33%; mean margin +2.835); **multi-error negatives** (n=31: 48.39% wins, mean margin +3.6484) and **single-error negatives** (n=29: 51.72%, +1.9655) separate similarly. On the 20 sampled direct human-vs-BETTER docs, **BETTER is judged better on average** (mean penalty 30.405 vs 33.6, paired mean delta -3.195, 9 wins / 3 ties / 8 losses; 3 ties are zero-edit identical docs), but as the **positive tier** BETTER underperforms human (35.71% vs 62.5% win rate) while as the **non-English source role** the paired comparison is mixed/small-n (n=8: 62.5% vs 50.0% win rate; mean margin diff -5.8875). Judge-vs-gold: Spearman -0.0052, severity exact 51.67% / within one level 95.0%. See §7.6 for the explicit answers and §7.4 for all generated tables.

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
| candidate `perturbed` (multi) | **random deterministic multi-error negative** (`multi_perturbation` block: `enabled`, `count`, `min_errors`/`max_errors` 2–3, `ops` 14 incl. `punct_add`, `seed`): `k` distinct ops applied sequentially on the same base row, with earlier gold spans mapped through the unchanged prefix/suffix around each edit and conflicting/overlapping attempts rejected. Schema: `complexity="multi"`, `perturbation_ops=[op1..opk]`, `n_injected_errors=k`, `perturbation="op1+...+opk"`, `record_id="<anchor_id>:<lang>:<base_tier>:multi_<seq>_<op1+...+opk>"`; gold `errors` has one entry per op in application order with valid non-overlapping final spans, `scores.error_count==k` and `scores.penalty_total==sum(weights)`. `count` rows are spread deterministically across the base rows (seeded shuffled list, round-robin visits) and all attempts/skips/base/k/op stats are recorded in `manifest.negatives.multi_perturbation`. Single-error rows are retained as controls. |
| triplet | one `(source, positive, negative)` record: source role is `anchor` if `s=="en"` else one of the configured `source_roles` (`human`, `better`) filtered by availability; positive tier is `human` if `t=="en"` else one of `positive_tiers` (`human`, `better`) filtered by availability; negative is one of `negatives_per_positive` distinct valid negatives of the **same base tier as the positive** (`negative.base_tier == positive_tier`), chosen deterministically with a triplet-context seed. Per `(source_role, positive_tier)` combo the negative quota is up to `multi_negatives_per_positive` (`1`) multi negatives plus the remainder single negatives, filled from the other pool when one pool is short (fallback counts recorded; combo skipped only if the combined pool is too small). Triplets carry `negative_ops` / `negative_complexity` consistent with `negative_op` / the referenced negative row. |
| `triplet_id` | `"<anchor_id>:<s>><t>:<source_role>><positive_tier>:<negative_suffix>"` where `negative_suffix` is the last `:`-component of the negative record id (`neg_<op>` for single, `multi_<seq>_<op+op>` for multi) — a deterministic function of anchor, `s`, `t`, source role, positive tier and the negative record. |

This lets Phase 2 compare `human` vs `better` both as translation quality against the English anchor and as triplet source roles.

**Why `human` translations are current Wikipedia article revisions (not CX):** CX published-translation dumps only cover a handful of language pairs and lag current Wikipedia; for 8 languages (including zh/ja/ru) the only uniform, attributable human translation of the same source article is the current article revision in each language wiki. The pipeline therefore acquires plain-text Wikipedia extracts via the MediaWiki API and records per-language URL, revision id, revision timestamp and retrieval time for every document and every triplet.

**`untranslated_insert` is excluded** from both single and multi negative pools: it inserts a fragment of the *source* language into the target, which is ill-defined for arbitrary `s→t` pairs (e.g. `zh→ja` or `fr→de`) and would require a source-aware implementation. Config validation rejects it explicitly. The 13 single ops and 14 multi ops (adding `punct_add`) are configured.

**Configurable sampled MQM evaluation:** the `evaluation` config block (`sample_triplets`, `sample_direct_pairs`, `sample_seed`, `stratify_by`) lets the blind judge run on a deterministic stratified subset of triplets and direct human-vs-BETTER docs instead of the full set. `scripts/evaluate_triplets.py` accepts `--config PATH` to read the config file's `evaluation` block (otherwise the dataset `manifest.config.evaluation` is used), with CLI overrides `--sample-triplets`, `--sample-direct-pairs` (null/<=0 = all), `--sample-seed` and `--no-stratify`. Selection is stratified round-robin over seeded-shuffled strata (default `source_role`, `positive_tier`, `negative_complexity`, `target_lang`; `target_lang` maps to doc `lang` and `anchor_id` stays `anchor_id` for direct docs), with seeded within-stratum shuffles; only sampled inputs are judged, and summary/usage/tables/results record the sampling metadata plus total/selected/excluded counts and selected IDs. `build_judged_pairs` supports these partial results (verifying result rows against the evaluation sampling selected IDs and dataset keys) and rejects stale/unknown rows or keys.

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
- `synth_mqm/triplets.py` — config loading/validation (incl. `multi_perturbation`, `triplets.multi_negatives_per_positive`, `evaluation`), reference rows (`human`/`better`), deterministic single-error negative pool, random deterministic multi-error composition (unchanged-prefix/suffix span mapping, conflict/overlap rejection), balanced pair sampling, quota/fallback triplet negative selection, staged atomic outputs, `manifest.json`/`usage.json`/`failures.jsonl`/`REPORT.md`/`LICENSE-DATA.md`/`reader.html`.
- `synth_mqm/improve.py` — `_lang_name` extended with French, Portuguese, Spanish, Chinese, Japanese, Russian (prompts/schema/validator unchanged; still `improve-v2`).
- `synth_mqm/perturb.py` — CJK-aware support without changing behaviour on Latin/Cyrillic texts: sentence splitting also splits on `。！？` (no following space required), `word_count()` counts CJK characters individually, `sentence_start_ok()` accepts uppercase/digit/quotes/CJK, `punct_delete` also removes sentence-final `。`, `ne_swap` entity regex covers Cyrillic uppercase, `_CLAUSE_STARTERS` extended with Russian and more Spanish/Portuguese starters, CJK/Cyrillic junk markers added. Existing 60 tests still pass unchanged.
- `synth_mqm/anchored.py` — `_is_prose_like` uses `sentence_start_ok` (accepts CJK/digit starts; no change for existing datasets).
- `synth_mqm/cli.py` — new `build-triplets` command (sync `openai`/`replay` only; `--no-llm`, `--fetch-missing`, `--refresh-pages`, `--titles`, `--seed`, `--concurrency`, …).
- `scripts/validate_triplets.py` — dedicated triplet validator (single+multi negative schema, per-error semantics, non-overlapping spans, triplet negative fields/gold, sampling quota/fallback/counts, multi perturbation manifest stats); `scripts/validate_dataset.py` auto-delegates when `manifest.dataset_type == "triplets"`.
- `configs/triplets-8lang.json` — the 8-language 5-anchor config (seed 13, pairs_per_anchor 4, negatives_per_positive 2, 13 single negative ops, `multi_perturbation`: enabled/count 80/min_errors 2/max_errors 3/14 ops incl. `punct_add`/seed 13, `multi_negatives_per_positive` 1, `evaluation`: sample_triplets 60/sample_direct_pairs 20/sample_seed 13/4 strata keys, LLM `gpt-6-luna` reasoning `low`, sync `openai`, concurrency 4, improve max output 8000, semantic retries 2).
- `tests/test_triplets.py` — 16 offline tests (config validation incl. new blocks/defaults, sampling determinism/balance, CJK/Russian perturbations, mocked acquisition + cache reuse + substitution + 429 backoff, replay end-to-end with one rejected language, `--no-llm`, multi-perturbation determinism/schema/stats, negative quota/fallback selection, multi-enabled e2e + validator, validator positive + multi tamper cases, deterministic export).
- `synth_mqm/evaluate_triplets.py` + `scripts/evaluate_triplets.py` — evaluation config resolution (`resolve_evaluation_config`/`normalize_evaluation_config`: defaults < manifest < `--config` < CLI overrides), deterministic stratified subset selector (`select_stratified`: seeded within-stratum shuffle + round-robin over seeded-shuffled strata), sampling metadata in summary/usage/tables/results, `by_negative_complexity` breakdowns, partial `build_judged_pairs` consistency checks; `scripts/export_judged_pairs.py` reports partial counts.
- `tests/test_triplet_eval.py` — 18 offline tests (blindness/dedupe, config resolution/overrides, stratified selection determinism/coverage, sampled replay metadata/only-sampled judging, full replay metrics, failure/budget guards, source-role comparison, partial judged-pairs export, stale/unknown/missing rejection, CLI sampling flags/config, judged-pairs export full).

Reference rows and BETTER:
- human row per anchor×language: `record_id="<anchor_id>:<lang>:human"`, `candidate_kind="human"`, `base_tier="human"`; en `role="anchor"` / `anchor_reference`; non-en `role="human"` / `clean_seed_assumed`; `annotations={"label_status", "errors": [], "scores": null, "note": ...}` — **no constructed gold MQM score** (positives are assumed-clean references; the blind judge found residual background errors in every language, so a constructed gold score was dropped: zeros would misrepresent them). The note says this explicitly.
- better row for each non-English anchor×language: request id `improve:en2<lang>:<document doc_id>:improve-v2` (same convention as the anchored pipeline); system/user prompts from `improve.py` with source = English anchor text, target = human Wikipedia translation; response validated with `validate_improve_payload` (unique verbatim originals, allowed categories/severities, paragraph breaks preserved, char similarity ≥ 0.75; no-op edits ignored and counted) and row built with `build_improved_row`; `default_text`/`base_text` = human translation; `annotations.errors = []`, `annotations.scores = null` (BETTER is a claimed improvement, not gold); `provenance` carries provider (`improver`), model, request_id, cached flag, prompt_version `improve-v2`, improve_against `en`. Semantic/schema failures after retries are logged as rejected in `failures.jsonl` (with `lang`) and the doc simply gets no better row; triplets that would need that better source/positive are omitted (availability-filtered roles/tiers, combos recorded in `manifest.sampling`). English is skipped before any request is built.
- Execution: synchronous Chat Completions through the existing `OpenAIJSONBackend`/content cache `data/cache/llm` with `ThreadPoolExecutor` concurrency (`llm.concurrency=4`), **no Batch API**; usage/cost computed by the existing backend (`cost_complete`, price table date 2026-12-16). `--backend replay --replay-file` is supported for offline tests; `--no-llm` skips BETTER entirely.

Deterministic negative pool:
- Cross-document sentence/entity pools per language are built over the 5 anchor documents of that language (CJK-aware; same idea as the classic `build_pools`).
- For every base row and every configured op (in config order): `seed_key = "<seed>:<anchor_id>:<lang>:<base_tier>:neg:<op>"`; `apply_perturbation(base_text, op, random.Random(seed_key), ctx)` where `ctx = {source_text: English anchor text, sentence_pool, entity_pool}`. If the op returns `None` it is recorded as `skipped_unavailable`; if it lands on a non-prose/citation/template sentence (`_is_prose_like`), up to 12 derived-seed retries (`"<seed_key>:retry<k>"`) are tried and then recorded as `skipped_non_prose`; duplicate candidate texts are `skipped_duplicate`. Applied negatives are checked for exact span (`candidate_text[span_start:span_end] == span_text`) and gold scores `score_errors([error], max(1, word_count(candidate_text)))`.
- Skips/yields are aggregated in `manifest.negatives.by_lang[lang][tier][op]` (`applied`, `skipped_unavailable`, `skipped_non_prose`, `skipped_duplicate`), pool sizes (`min/median/max`) in `negatives.pool_sizes`, and example skips in `negatives.skipped_examples`. In zh/ja, full-width punctuation and missing word spaces make `sentence_truncate` and (mostly) `parenthetical_delete` unavailable; `word_swap`, `word_drop`, `char_typo`, `case_error`, `span_repeat` apply only to Latin-script tokens/sentences embedded in those articles, while `ne_swap` uses Latin names present in the text; `num_swap`, `punct_delete` (also for `。`), `sentence_delete`, `sentence_duplicate` and `unrelated_insert` work broadly. Every base row still had ≥6 valid distinct negatives in the precheck and in the live dataset.

Pair sampling and triplets:
- All ordered pairs `(s,t)`, `s≠t` (8×7 = 56) are enumerated. For each anchor, `pairs_per_anchor` (4) pairs are chosen greedily: prefer source/target not yet used in that anchor, then minimal global source+target usage counts (balanced), ties broken by a shuffled priority from `random.Random(f"{seed}:triplet_pair_sampling")` and language order. With 5 anchors → 20 pairs; each language appears 2–3 times as source and 2–3 times as target across the 5 anchors (5×4 = 20 of 8 languages ⇒ floor 2, ceil 3).
- For each pair: roles/tiers are availability-filtered; for each `(role, tier)` combo a fresh `random.Random(f"{seed}:triplet:{anchor}:{s}:{t}:{role}:{tier}")` shuffles the valid multi-error and single-error pools of the target base tier separately (empty shuffles consume no RNG, so the all-single path is unchanged when multi is disabled), takes up to `multi_negatives_per_positive` multi negatives first and the remainder from single negatives, fills any deficit from the other pool (recorded as `quota_fallbacks`), and skips the combo only if the combined pool has fewer than `negatives_per_positive` rows; triplets requiring a missing better row (rejected doc) are skipped and recorded.
- `triplets.jsonl` rows are self-contained: `triplet_id`, `anchor_id`, `topic`, `source_lang`, `target_lang`, `source_role`, `positive_tier`, `positive_record_id`, `negative_record_id`, `negative_op`, `negative_ops`, `negative_complexity`, `source_record_id`, `source_text`, `positive_text`, `negative_text`, `gold_negative` (penalty_total, error_count, errors, scores), `source_doc_id`/`target_doc_id`, `source_title`/`target_title`, `source_url`/`target_url`, `source_revision_id`/`target_revision_id`.

Validation (`scripts/validate_triplets.py`) checks: required files; manifest hashes/rows/bytes for all 4 jsonl files; unique ids; languages; anchors↔documents↔human rows; en anchor/reference rules and no better for en; **positives (`human`/`better`) must have `annotations.errors == []` and `annotations.scores is None`** (no gold MQM score); **`gold_positive` is forbidden anywhere** (recursive check over manifest/documents/anchors/candidates/triplets); better edit replay/no-op/paragraph/validation/provenance/prompt-version; perturbed **single and multi** schema consistency (`complexity`, `perturbation_ops`, `n_injected_errors`, `perturbation`, record_id pattern), per-error span/type/severity/weight/removed/original semantics, single-op structural replay, non-overlapping gold spans (adjacent non-empty spans allowed; zero-length points may not touch), error count/penalty sum and recomputed scores; triplet refs/texts/role+tier rules/negative base tier/op/`negative_ops`/`negative_complexity`/`gold_negative` present and matching/attribution; sampling pairs/combos (quota/selected/available/fallbacks/complexities/counts) vs actual; manifest counts/negatives incl. `multi_perturbation` stats/better/llm blocks vs usage calls/failures; batch=false; secret scan with `OPENAI_API_KEY` (never printed). Offline negative tests cover bad refs, en better, `s==t`, wrong `base_tier`, tampered hash, tampered gold, tampered span, missing human row, secret leak, sampling mismatch, human/better row carrying scores/errors, `gold_positive` (top-level and nested), missing `gold_negative`, overlapping multi spans, multi field/error-semantics tampering, triplet negative/gold mismatch, and tampered multi manifest stats.

## 4. Live build facts

Command (live, synchronous, no Batch API):

```powershell
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
```

- **Artifact:** `data/datasets/triplets-8lang-5docs-v1/` — current artifact rebuilt `2026-12-18T17:39:55Z` (elapsed `865.09 s` / log `866.3 s`, **0 new API calls**, cost **$0.00000000**, 35/35 BETTER responses from the LLM content cache), pipeline v0.2.0, schema 1.0, seed 13. The dataset history: original live build `2026-12-17T21:08:26Z` (elapsed 1081.7 s, cost $0.10111464); `2026-12-18T07:39:43Z` cached rebuild dropped the zero-score baseline on `human` positives; this build adds the **80 random multi-error negatives** and the multi-negative triplet quota. `documents.jsonl` (1,383,431 B, sha256 `1b02db77…33b1`), `anchors.jsonl` (11,235 B, `b4bd1d5a…40a5`), `usage.json` (17,967 B, `4ac72aeb…07ff`) and `LICENSE-DATA.md` (1,041 B) are byte-identical to the previous artifact; `candidates.jsonl`, `triplets.jsonl`, `manifest.json`, `REPORT.md` and `reader.html` changed (multi rows/fields, quota split, report/reader). Cost history: only the original live BETTER run cost money ($0.10111464); both cached rebuilds cost $0.
- **Config:** `languages=["en","fr","de","pt","es","zh","ja","ru"]`, `source_roles=["human","better"]`, `positive_tiers=["human","better"]`, `pairs_per_anchor=4`, `negatives_per_positive=2`, 13 single negative ops (no `untranslated_insert`); **`multi_perturbation`**: `enabled=true`, `count=80`, `min_errors=2`, `max_errors=3`, 14 ops (the 13 single ops plus `punct_add`, still no `untranslated_insert`), `seed=13`; **`triplets.multi_negatives_per_positive=1`**; **`evaluation`**: `sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`; `llm.backend=openai`, `model=gpt-6-luna`, `reasoning_effort=low`, `concurrency=4`, `improve_max_output_tokens=8000`, `max_semantic_retries=2`, acquisition `min_words=100`, `max_words=26000`, `min_interval_sec=2.0`.
- **Anchors / documents:** 5 anchors × 8 languages = **40 documents**; requested = selected = `Marginal cost` (Business & economics), `Timothy Snyder` (History), `Mount Everest` (Geography & environment), `Poetry` (Literature & writing), `Vaccine` (Medicine & Health); **no substitutions, no rejected titles**. Snapshot `2026-12-17`; retrieved `2026-12-17T20:29:51Z … 2026-12-17T20:49:13Z`; revision timestamps `2023-11-10T03:34:50Z … 2026-12-17T17:31:35Z`. The build reused the raw cache (`fetch_stats`: 0 HTTP requests, 5 langlink cache hits, 40 page cache hits).
- **Revision ids** (`en / fr / de / pt / es / zh / ja / ru`; full titles/URLs/timestamps in `manifest.acquisition.pages` and `documents.jsonl`):
  - Marginal cost: 1386401928 / 229968075 / 260965239 / 73414740 / 175174498 / 95632096 / 97825701 / 144274755
  - Timothy Snyder: 1391417987 / 241439743 / 272603513 / 73287514 / 172553163 / 96045686 / 110402460 / 155954590
  - Mount Everest: 1392090992 / 242135611 / 272969920 / 73530637 / 176792404 / 95833096 / 111780784 / 155262492
  - Poetry: 1389802214 / 241802771 / 264215596 / 73115193 / 176394064 / 94836826 / 110886924 / 156706766
  - Vaccine: 1391276427 / 241929186 / 271846371 / 73332956 / 174693757 / 93513589 / 112115227 / 156218020
- **LLM backend / usage (`usage.json`, `manifest.llm`):** backend `openai`, provider `openai`, model `gpt-6-luna` (all rows), `improve-v2`, judge `null`, **sync only** (`batch: false`, `batch_ids: []`, `batch_requests: 0`). **Current (2026-12-18 build):** 35 requests = 35 accepted, 0 skipped, 0 rejected, **35 cached hits**, input 0 / output 0 / total 0 tokens, **cost USD 0.00000000** (`cost_complete: true`, `unpriced_calls: 0`); `failures.jsonl` is empty (0 bytes). The original live build (2026-12-17) had 35 requests = 35 accepted, 0 cached, input 700,079 (cache-write 699,968), output 27,215 (reasoning 16,334), total 727,294 tokens, cost **$0.10111464** (price table 2026-12-16).
- **BETTER:** accepted **35/35** non-English docs (fr 5, de 5, pt 5, es 5, zh 5, ja 5, ru 5; **0 rejected**); **no better row for English**. **99 claimed edits** (1 harmless no-op edit ignored on `en:mount-everest:pt`); **5 accepted docs had 0 edits** (`en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`). All rows have `reconstructs_improved_text: true`, `same_paragraph_breaks: true`, empty `problems`; texts/edits unchanged from the original live build.
- **Candidates:** **1036 rows** = 40 `human` (5 `anchor_reference` English anchors + 35 `clean_seed_assumed` human translations; `annotations.errors: []`, `annotations.scores: null`, no constructed gold MQM score) + 35 `better` (`agent_claimed_improvement`; `errors: []`, `scores: null`, `provenance.cached: true`) + **961 `perturbed`** (`gold_by_construction`; 517 human-base + 444 better-base; the **only** rows with gold MQM annotations/scores). Perturbed breakdown: **881 single-error** (473 human-base + 408 better-base; each carries `complexity="single"`, `perturbation_ops=[op]`, `n_injected_errors=1`, 1 gold error) + **80 random multi-error** (44 human-base + 36 better-base; `complexity="multi"`, `k` distinct ops, `n_injected_errors=k`, `k` gold errors). Multi rows by language: en 5, fr 10, de 12, pt 11, es 11, zh 9, ja 11, ru 11; by anchor: marginal-cost 16, timothy-snyder 15, mount-everest 16, poetry 17, vaccine 16. Candidate totals by language: en 75, fr 148, de 152, pt 145, es 149, zh 107, ja 115, ru 145; by anchor: marginal-cost 193, timothy-snyder 202, mount-everest 210, poetry 219, vaccine 212.
- **Single-error negative pool:** every base row (40 human + 35 better) has **≥6** valid distinct single negatives; human-tier pool sizes per language (min/median/max): en 13/13/13, fr 12/13/13, de 13/13/13, pt 11/13/13, es 12/13/13, zh 6/8/11, ja 8/9/12, ru 10/13/13. 94 single-op applications were `skipped_unavailable` (all recorded; 0 non-prose/duplicate skips); applied single ops: `punct_delete` 75, `sentence_delete` 75, `sentence_duplicate` 75, `unrelated_insert` 75, `char_typo` 73, `ne_swap` 73, `word_drop` 69, `num_swap` 69, `span_repeat` 67, `case_error` 63, `word_swap` 61, `parenthetical_delete` 59, `sentence_truncate` 47. (Per-language/op skip details are in `manifest.negatives.by_lang` and `REPORT.md`.)
- **Multi-error negative generation (`manifest.negatives.multi_perturbation`):** requested **80** across the **75** base rows (40 human + 35 non-English better), generated **80**, **shortfall 0**; deterministic seeded round-robin over the shuffled base list stopped after 2 passes (`bases_covered=73`; 66 bases got 1 multi row, 7 got 2, 2 bases got 0). **124 total attempts** = 80 generated + **44 `skipped_unavailable`** (no conflict/overlap/duplicate skips); per-base attempts sum 124 (range 1–8). `k` distribution: **44 two-error** + **36 three-error** rows; each row's ops are distinct, applied sequentially on the same base with old→new unchanged-prefix/suffix span mapping and conflict/overlap rejection, and gold errors are in application order with valid non-overlapping final spans. Op participation across the 80 multi rows (sum 200 injected errors, all 14 ops used): `case_error` 20, `sentence_delete` 20, `ne_swap` 18, `punct_add` 18, `unrelated_insert` 17, `span_repeat` 16, `word_swap` 13, `char_typo` 12, `punct_delete` 12, `sentence_duplicate` 12, `num_swap` 11, `parenthetical_delete` 11, `sentence_truncate` 10, `word_drop` 6. Multi gold penalty mean 12.4125 vs single 5.3910; `counts.by_error_count` = `{"1": 881, "2": 44, "3": 36}`. `multi_pool_sizes` mirrors the per-base multi-row distribution in the manifest.
- **Sampling:** total possible ordered pairs 56; sampled **20 pairs** (4 per anchor), `skipped_combos=[]`, quota fallbacks both 0 (`single_filling_multi_quota=0`, `multi_filling_single_quota=0`). Source pair counts en 2, fr 3, de 2, pt 3, es 2, zh 3, ja 2, ru 3; target pair counts en 3, fr 3, de 2, pt 2, es 3, zh 3, ja 2, ru 2. Pairs (in manifest order):
  - `en:marginal-cost`: `zh→fr` (8), `de→zh` (8), `ja→en` (4; tiers human), `ru→es` (8)
  - `en:timothy-snyder`: `es→de` (8), `pt→ja` (8), `en→ru` (4; role anchor), `fr→pt` (8)
  - `en:mount-everest`: `de→pt` (8), `pt→fr` (8), `fr→es` (8), `ru→en` (4; tiers human)
  - `en:poetry`: `ja→ru` (8), `en→zh` (4; role anchor), `zh→ja` (8), `fr→de` (8)
  - `en:vaccine`: `es→fr` (8), `zh→en` (4; tiers human), `ru→zh` (8), `pt→es` (8)
  - (parenthesised numbers are triplets per pair; 20 pairs → **140 triplets**.)
- **Triplet counts:** total **140**, 28 per anchor. Negatives per `(source_role, positive_tier)` combo = up to 1 multi + remainder single, no fallbacks needed; **`negative_complexity`: multi 70 / single 70**; `negative_error_count` (len `negative_ops`): 1→70, 2→30, 3→40. Across the 70 multi-error triplets there are **39 distinct ordered multi-op combinations (38 unordered op sets)**; across all 140 triplets there are **52 `negative_op` labels overall (39 multi + 13 single)**, and the 80 multi candidate rows contain **73 distinct ordered combinations** (`manifest.negatives.multi_perturbation.ops_combo_counts` has 73 entries). The multi/single split is perfectly balanced across source roles (anchor 4/4, human 33/33, better 33/33), positive tiers (human 38/38, better 32/32), directions (en→non_en 4/4, non_en→en 6/6, non_en→non_en 60/60), and target languages (per language identical single/multi counts: fr 12/12, es 12/12, zh 10/10, de 8/8, pt 8/8, ja 8/8, en 6/6, ru 6/6). Overall source role: `anchor` 8, `human` 66, `better` 66. Positive tier: `human` 76, `better` 64. Role×tier: `anchor|human` 4, `anchor|better` 4, `human|human` 36, `human|better` 30, `better|human` 36, `better|better` 30. Direction: `en→non_en` 8, `non_en→en` 12, `non_en→non_en` 120. By source language: fr 24, pt 24, zh 20, ru 20, de 16, es 16, ja 12, en 8. By target language: fr 24, es 24, zh 20, de 16, pt 16, ja 16, en 12, ru 12. Every triplet carries `negative_ops`/`negative_complexity` matching its negative row; `triplet_id` suffix is `neg_<op>` (single) or `multi_<seq>_<ops>` (multi), e.g. `en:marginal-cost:zh>fr:human>human:multi_1_sentence_delete+punct_add+ne_swap`.
- **Files (`manifest.files`, sha256):**
  - `documents.jsonl`: 40 rows, 1,383,431 B, `1b02db776988e58b6f0f213874db7e05cb0976c26e21082bf3c92ce834e333b1` (byte-identical)
  - `anchors.jsonl`: 5 rows, 11,235 B, `b4bd1d5abc59a01392371c1eab9359632388f1de2f07027ddfeb9002848940a5` (byte-identical)
  - `candidates.jsonl`: 1036 rows, 73,120,752 B, `a01f1f9731db1b70fb61f9a02fd9772988f60f1fcc3fce73226b0f159c0735ab`
  - `triplets.jsonl`: 140 rows, 15,502,601 B, `7c5a1bc547fb70360d74d165d893ae3fa7cac99c8a3fa388167da1f8ab68b8d3`
  - Other files: `manifest.json` 236,289 B (sha256 `084bdaeb9d6d809a06c4321747796225ec6d791d515ff6c6845b0ad0f379490d`), `usage.json` 17,967 B (`4ac72aebd24388d8e599a4af4110614fd9306d668e34c27eeb1b832ba8a607ff`), `failures.jsonl` 0 B (sha256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), `REPORT.md` 21,277 B (`9e41377ed09a09da4aa4c8e9a47b30a155658d8db2065bfc699166e7f8ab0a7e`), `LICENSE-DATA.md` 1,041 B (`4a0bd70cea594077976bc3a746b1d1baad0225143bbdad49fe009b4338311537`), `reader.html` 880,523 B (`22aa761967242119f939c2ff250fd025dd3fd11c1d49654e1522f36bb6852662`).
- **Validation:** `scripts/validate_triplets.py` OK **plain**, OK with `uv run --env-file .env` (secret scan) and OK via `scripts/validate_dataset.py` (delegates to triplet validator): 40 documents, 1036 candidates, 140 triplets, all integrity checks passed (single+multi schema, per-error semantics, non-overlapping spans, quota/fallback metadata, multi manifest stats). The validator now checks single and multi rows, per-error span/type/severity/weight/removed/original semantics, no overlapping gold spans, triplet `negative_ops`/`negative_complexity`/`gold_negative`, sampling quota/selected/available/fallback/counts, and manifest `multi_perturbation` stats.
- **Export:** `data/exports/triplets-8lang-5docs-v1.zip` — **24,849,435 B**, sha256 `0bc77007ce1756e1e795282496de36d2f5e3b209480e7eceb5f6f9cadab517bf`; sidecar `triplets-8lang-5docs-v1.zip.sha256` matches; all 10 zip entries verified byte-identical to the dataset folder. Existing datasets/exports (`anchored-en-cs-de-v1`, `wiki-5docs-en2is-v1`, `wiki-5docs-en2is-v1-replay` and their zips/sidecars) are unchanged (hashes identical: anchored `21bfcfaad54db9bdd6cb8a99b3689dcd706e01ad9df9ff087e1aaf159d034972`, live wiki `d8ea33809d50294e29449a8d88a5c03742a8cd85242bfcf65b85ed97d994e883`, replay `1b2f61c1519927426aa03b26714e2d4861a33c5d1ba701308acd35b31cea00ab`).
- **Tests / lint:** current suite **94 passed** = 60 pre-existing + 16 in `tests/test_triplets.py` + 18 in `tests/test_triplet_eval.py`; ruff clean on all touched files (`synth_mqm/triplets.py`, `synth_mqm/evaluate_triplets.py`, `scripts/validate_triplets.py`, `scripts/evaluate_triplets.py`, `scripts/export_judged_pairs.py`, `tests/test_triplets.py`, `tests/test_triplet_eval.py`).

## 5. Label trust and scoring conventions

| label_status | rows | meaning |
|---|---|---|
| `anchor_reference` | English `human` rows | assumed-clean English anchor article; used only as the source for BETTER improvements of other languages; never improved; **no constructed gold MQM score** (`errors: []`, `scores: null`) |
| `clean_seed_assumed` | non-English `human` rows | human Wikipedia article revision: assumed-clean seed/positive for the `human` tier; **no constructed gold MQM score** (`errors: []`, `scores: null`; residual errors may exist — evaluation found background errors in every language) |
| `agent_claimed_improvement` | non-English `better` rows | LLM minimal-edit improvement against the English anchor; claimed, not audited; **no constructed gold MQM score** (`errors: []`, `scores: null`) |
| `gold_by_construction` | `perturbed` rows only | deterministic single- or random multi-error perturbation (negatives only); MQM type/severity/span/weight/scores fixed by construction, one gold error per injected op (non-overlapping final spans) |

Gold MQM annotations/scores exist **only on perturbed negatives** (`candidates.jsonl` `perturbed` rows and `triplets.jsonl` `gold_negative`). Positives (`human`/`better`, including the English anchor reference) carry `annotations.errors: []` and `annotations.scores: null`; there is **no `gold_positive` field** anywhere (validator-enforced). Gold scores use WMT-style weights from `scoring.py` (critical 25, major 5, minor 1, minor fluency/punctuation 0.1); `words` for length normalisation is `word_count` (CJK characters counted individually). Perturbed negative rows store `scores = score_errors(errors, words)`: single-error rows have one gold error, random multi-error rows have `k` gold errors (one per op, non-overlapping final spans) with `error_count == k` and `penalty_total == sum(weights)`; positive rows store `scores = null` and are evaluated blind in §7, never treated as gold.

## 6. Limitations and caveats (Phase 1)

- Human translations are **current Wikipedia article revisions** (plain-text extracts at build time), not CX raw-MT pairs; revisions can change later, so attribution uses revision ids + timestamps recorded in `documents.jsonl`/`manifest.json`/`triplets.jsonl`.
- The chosen 5 articles include two short stub cells (Timothy Snyder/pt 107 words; Marginal cost/ru 159 words) and several long articles (up to Poetry/ja 25,239 CJK units; Everest/pt 95,105 chars). See §2.1.
- `clean_seed_assumed` human translations are not guaranteed error-free; Phase 2 measures their quality with the blind MQM judge (and compares them with BETTER). Positives are therefore **not assigned constructed gold MQM scores** (`annotations.scores: null`, `errors: []`); only perturbed negatives carry gold MQM annotations/scores.
- BETTER rows are single-model claimed improvements (same-model judge in Phase 2 ⇒ self-preference risk); no human audit. 5 of the 35 accepted BETTER rows claimed 0 edits (candidate text identical to the human translation: `en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`), so human-vs-BETTER comparison is a tie by construction for those docs; `en:timothy-snyder:pt` was accepted at char similarity 0.7518 (just above the 0.75 rewrite guard) on a 107-word stub.
- Negative pool has deterministic errors by construction: single-error rows inject 1 error; random multi-error rows inject `k` distinct ops (2–3 in the live config) with non-overlapping mapped spans. Multi-op composition can fail/skip attempts (recorded in `manifest.negatives.multi_perturbation.skip_counts`), and `untranslated_insert` is excluded from both pools; CJK/Russian op availability differs (see §3 and manifest negatives).
- Plain-text extracts include section headings, formulas flattened to text, and occasional list remnants; perturbation prose filters skip citation/template/non-prose sentences.
- Dataset is large on disk (candidate and triplet rows embed full document texts: `candidates.jsonl` 73.1 MB / 73,120,752 B, `triplets.jsonl` 15.5 MB / 15,502,601 B, export zip `data/exports/triplets-8lang-5docs-v1.zip` 24.8 MB / 24,849,435 B, sha256 `0bc77007ce1756e1e795282496de36d2f5e3b209480e7eceb5f6f9cadab517bf`); `reader.html` shows excerpts and full data lives in the JSONL files. The original live build took ≈18 min wall time mostly because edit validation/difflib runs on the very long articles (twice per accepted response: backend validator + post-processing); API latency itself was seconds to a few minutes per request. The cached rebuilds also spend most of their time re-validating cached BETTER edits (2026-12-18 cached rebuild: 865.09 s, 0 new calls, $0).

## 7. Phase 2 — blind MQM-judge evaluation (configurable stratified sampling; live sampled run)

### 7.1 Setup, blindness, scoring, sampling config and dedupe

Implementation: `synth_mqm/evaluate_triplets.py` (metrics, paired comparisons, dedupe, guarded concurrent judge runner, config resolution, stratified subset selector, partial judged-pairs consistency checks, markdown renderer) + CLI `scripts/evaluate_triplets.py`; `synth_mqm/evaluate.py` supplies the judge prompt/scoring with the eight `LANG_NAMES` and CJK-aware word counts (`perturb.word_count`). The existing evaluator (`scripts/evaluate_datasets.py`) auto-detects and refuses triplet datasets with a pointer to `scripts/evaluate_triplets.py`; its artifacts are unchanged.

- **Judge prompt:** unchanged `judge-v1` system prompt (`build_judge_system_prompt`, sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`, recorded in `summary.json`), error-first JSON schema `mqm_judge` (`errors[{type, severity, span_text, note}]`), validator `validate_judge_payload`.
- **Blindness:** every prompt is `build_judge_user_prompt(source_text, target_text, source_lang, target_lang)` — only language names (English/French/German/Portuguese/Spanish/Chinese/Japanese/Russian) and the SOURCE/TARGET texts. No triplet id, anchor id, source role, positive tier, negative op, negative complexity, gold error/score, record id or candidate kind is passed.
- **Scoring:** scores are derived algorithmically from returned judge errors with `score_judge_errors` / `score_errors` (critical 25, major 5, minor 1, minor fluency/punctuation 0.1; model-supplied scores are never trusted). `words` = CJK-aware `word_count`.
- **Sampling config resolution:** defaults (`sample_triplets=null`, `sample_direct_pairs=null`, `sample_seed=13`, default strata) < dataset `manifest.config.evaluation` < `--config PATH` file's `evaluation` block < explicit CLI overrides `--sample-triplets`, `--sample-direct-pairs`, `--sample-seed`, `--no-stratify`. Null or `<=0` sample sizes mean **evaluate all**; an empty `stratify_by` (or `--no-stratify`) is a single `"all"` stratum (seeded uniform shuffle). The live run used `--config configs\triplets-8lang.json`, resolving **`sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`**.
- **Selection algorithm (`select_stratified`):** each item gets a stratum label from the configured keys (`source_role`, `positive_tier`, `negative_complexity` derived from `negative_complexity`/`negative_ops`/`negative_op`, `source_lang`, `target_lang`, `negative_op`, `anchor_id`, `direction`); direct human-vs-BETTER docs map `target_lang` to the doc `lang`, keep `anchor_id`, and use constants for non-applicable keys (`source_lang=en`, `source_role=direct`, `positive_tier=human_vs_better`, `negative_complexity=n/a`, `negative_op=n/a`, `direction=en->non_en`). Strata order is shuffled with `random.Random(f"{seed}:{collection}:strata")`; within each stratum, items are sorted by id and shuffled with `random.Random(f"{seed}:{collection}:stratum:{label}")`; the selector takes one item per stratum queue per round until the requested count is reached or all queues are exhausted, and emits selected rows in dataset order. This is deterministic for a given dataset/seed/config and spreads selection across strata (round-robin) rather than sampling proportionally.
- **Selected subset (live run):** **triplets 60/140 selected, 80 excluded** — 140 available triplets form **68 strata** (source_role × positive_tier × negative_complexity × target_lang); selected triplets include **31 multi-error negatives and 29 single-error negatives** (`negative_complexity`), by source_role anchor 8 / human 26 / better 26, by positive_tier human 32 / better 28, by target_lang ru 11, zh 10, de 8, pt 8, fr 7, es 7, ja 5, en 4; 35 distinct negative op labels (single ops + multi-op combinations) and negative error counts 1->29, 2->17, 3->14. **Direct human-vs-BETTER docs 20/35 selected, 15 excluded** — 7 target-language strata (5 docs each; selected fr 3, de 3, pt 3, es 3, zh 3, ru 3, ja 2; by anchor vaccine 6, poetry 5, marginal-cost 4, mount-everest 4, timothy-snyder 1); selected identical-text zero-edit docs: `en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`.
- **Inputs judged (sampled only; excluded triplets/direct docs are never sent to the judge):** for each of the 60 selected triplets, SOURCE=`source_text` vs TARGET=`positive_text` and vs TARGET=`negative_text` (120 occurrences); direct: for each of the 20 selected docs, SOURCE=English anchor text vs TARGET=human and vs TARGET=better (40 occurrences). Total **160 occurrences** -> **135 unique judge inputs** (25 duplicates collapsed: 20 within triplets, 3 within direct, 2 shared between triplet and direct; unique triplet inputs 100 = 42 positive + 58 negative; unique direct inputs 37; direct identical-text pairs 3; prompt chars total 9,153,169 / max 168,620). Excluded counts (`excluded_triplets=80`, `excluded_direct_docs=15`) and selected IDs are recorded in `evaluation_sampling` in `summary.json`, `usage.json`, `summary_tables.md` and every result row.
- **Dedupe / cache:** keyed by `judge_input_key(source_lang, target_lang, source_text, target_text)` across triplets and direct inputs; persistent content cache `data/cache/judge/` via `OpenAIJSONBackend`. The live run reused **104 cached judge responses** from the content cache (earlier full-run and shared direct/positive inputs) and made **31 new live calls**; `judge_calls.jsonl` contains the 31 billed non-cached calls for this run.
- **Guards:** `--max-cost-usd 2.0` (stop submitting if live spend exceeds cap) and `--max-consecutive-failures 5`; unexecuted inputs are recorded honestly as failures. Neither triggered (live cost $0.09535969, 0 failures, 135/135 executed).
- **Command (live sampled run):**

```powershell
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 `
  --config configs\triplets-8lang.json `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
```

### 7.2 Usage, dedupe and cost (live run `2026-12-18T17:40:42Z`; 0 failures)

| metric | value |
|---|---:|
| judge occurrences (triplet pos 60 + triplet neg 60 + direct human 20 + direct better 20) | 160 |
| unique judge inputs | 135 |
| duplicates collapsed | 25 |
| unique triplet inputs / positive / negative | 100 / 42 / 58 |
| unique direct inputs | 37 |
| shared between triplet and direct | 2 |
| direct identical-text pairs (0-edit BETTER) | 3 |
| live judge calls: accepted / failed / cached hits | 135 accepted / 0 failed / 104 cached hits (31 live calls) |
| input tokens (cached input / cache-write tokens) | 652,436 (0 / 652,343) |
| output tokens (reasoning tokens) | 27,615 (15,757) |
| total tokens | 680,051 |
| **cost USD** (`cost_complete: true`) | **0.09535969** |
| ledger (`judge_calls.jsonl`) | 31 billed calls, same tokens/cost |
| failures (context-length / validation / transport) | 0 |

Budget guard: live cost $0.09535969 of $2.00 cap; `stopped=false`; 135/135 executed keys, 0 unexecuted. `usage.json` records `requests=135`, `accepted=135`, `cached_hits=104`, `live_requests=31`, providers `openai`, models `gpt-6-luna`, and the resolved `evaluation_sampling` metadata. Sampling in the summary/usage/tables/results: `evaluation_sampling.config`, per-collection `total/selected/excluded/subset/configured_sample/seed/stratify_by/stratum_count/strata/selected_ids`, top-level available/selected/excluded totals, and a per-row `evaluation_sampling` block in both raw results files.

### 7.3 Triplet evaluation (SOURCE vs positive / SOURCE vs negative; 60 sampled triplets, all judged)

Definitions: positive wins if `positive_penalty < negative_penalty`; tie if equal; positive worse if `positive_penalty > negative_penalty`. `margin = negative_penalty − positive_penalty` (higher = positive better). Positive/negative penalties are document-level weighted error sums from the blind judge.

| metric | value |
|---|---:|
| triplets / judged / failed | 60 / 60 / 0 |
| positive wins / ties / positive worse | 30 / 7 / 23 |
| positive win rate % / tie % / positive worse % | 50.0 / 11.67 / 38.33 |
| mean positive penalty / median | 32.1 / 25.0 |
| mean negative penalty / median | 34.935 / 27.5 |
| mean margin / median margin | 2.835 / 0.5 |
| mean positive errors / mean negative errors | 5.7667 / 6.4167 |
| positive flagged % (clean FPR) | 100.0 |
| negative gold detection rate % (flagged ≥1 error) | 100.0 |

**By negative complexity (single vs random multi):**

| negative_complexity | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 29 | 15 | 51.72 | 4 | 10 | 32.1379 | 34.1034 | 1.9655 | 2.00 | 5.6552 | 5.9655 |
| multi | 31 | 15 | 48.39 | 3 | 13 | 32.0645 | 35.7129 | 3.6484 | 0.00 | 5.8710 | 6.8387 |

**By source role:** `anchor` n=8, 3 wins / 1 tie / 4 worse (37.5% wins, mean margin +2.00); `human` n=26, 14/3/9 (53.85%, +5.1577); `better` n=26, 13/3/10 (50.0%, +0.7692).
**By positive tier:** `human` n=32, 20 wins / 2 ties / 10 worse (62.5% wins, mean margin +7.875, mean penalties 31.625 vs 39.5); `better` n=28, 10/5/13 (35.71%, mean margin −2.925, mean penalties 32.6429 vs 29.7179).
**By direction:** `en→non_en` n=8, 3/1/4 (37.5%, margin +2.0); `non_en→en` n=4, 4/0/0 (100%, margin +41.0); `non_en→non_en` n=48, 23/6/19 (47.92%, margin −0.2062).
**By source role × positive tier:** `human→human` n=15, 73.33% wins, margin +16.0; `human→better` n=11, 27.27%, margin −9.6273; `better→human` n=13, 61.54%, margin −0.0769; `better→better` n=13, 38.46%, margin +1.6154; `anchor→human` n=4, 25.0%, margin +3.25; `anchor→better` n=4, 50.0%, margin +0.75.
**By language pair (selected pairs with largest evidence):** strongest `fr→pt` 3/3 wins (100%, margin +4.67), `ja→ru` 4/7 (57.14%, +11.43), `de→pt` 3/5 (60%, +0.22), `zh→en` 3/3 (100%, +36.67); weakest `fr→de` 1/6 (16.67%, −10.83), `zh→ja` 0/3 (0%, −8.33), `es→fr` 0/2 (0%, −20.5), `pt→es` 1/3 (33.33%, −20.0). Full per-op / per-pair / per-anchor tables are in §7.4.

**Source-role paired comparison (`human` vs `better` as non-English source):** matched combos share anchor, `s→t`, positive tier and negative record, so only SOURCE differs: **n=8** matched groups; human-source win rate 50.0% (mean margin +9.3875, median +0.5) vs better-source 62.5% (mean margin +3.5, median +5.5); mean margin diff (better − human) **−5.8875** (median 0.0; better margin higher 3, human higher 3, equal 2); mean positive penalty 29.75 vs 29.875, mean negative penalty 39.1375 vs 33.375. With n=8 this is weak/mixed evidence only. Full unpaired source-role aggregates are above and in §7.4.

**Direct human-vs-BETTER quality (SOURCE = English anchor; 20 sampled docs, all judged):** mean human penalty **33.6** (median 30.5) vs BETTER **30.405** (median 28.0); paired mean delta **−3.195** (median 0.0); **9 wins / 3 ties / 8 losses** (45% wins, 15% ties, 40% losses; human wins 8). The 3 ties are all zero-edit identical-text docs (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`); among the 17 non-identical pairs there are no ties (9 wins / 8 losses). Mean judged errors human 6.8 vs BETTER 6.05; both flagged 100%. By language (n=3 each except ja n=2): pt delta −26.3 (2W/0T/1L), zh −9.0 (2/0/1), ru −5.0 (2/0/1), fr +0.333 (1/0/2), de +8.333 (0/2/1), es +6.667 (1/1/1), ja +5.5 (1/0/1). By anchor: vaccine −22.333 (5W/1T/0L, n=6), timothy-snyder −14.0 (1W/0T/0L, n=1), marginal-cost +2.275 (1/1/2, n=4), poetry +5.0 (1/1/3, n=5), mount-everest +12.5 (1/0/3, n=4).

### 7.4 Generated evaluation tables (`summary_tables.md`, verbatim with headings demoted)

The following tables are generated directly from `data/evaluations/triplets-8lang-5docs-v1/summary.json` for this sampled run; they cover inputs/sampling, usage/cost, all triplet breakdowns (source role, positive tier, role×tier, direction, tier×direction, negative op, **negative complexity**, source/target language, pair, anchor), paired source-role comparison, direct human-vs-BETTER by language/anchor, judge-vs-gold by negative op/complexity/target language, and positive clean FPR.

### Triplet MQM-judge evaluation — triplets-8lang-5docs-v1

- Generated: 2026-12-18T17:40:42Z · judge prompt `judge-v1` (system sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`) · **blind** (language names + SOURCE/TARGET only)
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
| unique judge inputs | 135 |
| duplicates collapsed | 25 |
| unique triplet inputs | 100 |
| unique direct inputs | 37 |
| shared between triplet and direct | 2 |
| direct identical-text pairs (0-edit BETTER) | 3 |

| usage | value |
|---|---|
| requests (unique inputs) | 135 |
| accepted | 135 |
| failed | 0 |
| cached hits | 104 |
| live requests | 31 |
| input tokens | 652436 |
| cached input tokens | 0 |
| cache write tokens | 652343 |
| output tokens | 27615 |
| reasoning tokens | 15757 |
| total tokens | 680051 |
| cost USD | 0.09535969 |
| cost_complete | True |
| providers | openai |
| models | gpt-6-luna |

- Cumulative ledger (`judge_calls.jsonl`): 31 billed calls, 680051 tokens, cost USD 0.09535969 (cost_complete=True).
- Budget guard: live cost USD 0.09535969 of cap 2.0; stopped=False; executed 135 keys, unexecuted 0.

**Failures:** 0.

#### Triplet evaluation (SOURCE vs positive / SOURCE vs negative)

| metric | value |
|---|---|
| triplets | 60 |
| judged | 60 |
| failed | 0 |
| positive wins | 30 |
| ties | 7 |
| positive worse (negative wins) | 23 |
| positive win rate % | 50.0 |
| tie % | 11.67 |
| positive worse % | 38.33 |
| mean positive penalty | 32.1 |
| median positive penalty | 25.0 |
| mean negative penalty | 34.935 |
| median negative penalty | 27.5 |
| mean margin (negative − positive) | 2.835 |
| median margin | 0.5 |
| mean positive errors | 5.7667 |
| mean negative errors | 6.4167 |
| positive flagged % (clean FPR) | 100.0 |
| negative gold detection rate % | 100.0 |

##### By source role

| source_role | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | 8 | 8 | 3 | 37.50 | 1 | 4 | 31.25 | 33.25 | 2.00 | -1.50 | 7.25 | 7.75 | 100.00 | 100.00 |
| better | 26 | 26 | 13 | 50.00 | 3 | 10 | 33.08 | 33.85 | 0.77 | 1.00 | 5.54 | 6.00 | 100.00 | 100.00 |
| human | 26 | 26 | 14 | 53.85 | 3 | 9 | 31.38 | 36.54 | 5.16 | 3.00 | 5.54 | 6.42 | 100.00 | 100.00 |

##### By positive tier

| positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | 28 | 28 | 10 | 35.71 | 5 | 13 | 32.64 | 29.72 | -2.92 | 0.00 | 5.79 | 5.04 | 100.00 | 100.00 |
| human | 32 | 32 | 20 | 62.50 | 2 | 10 | 31.62 | 39.50 | 7.88 | 5.00 | 5.75 | 7.62 | 100.00 | 100.00 |

##### By source role × positive tier

| source_role | positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | better | 4 | 4 | 2 | 50.00 | 0 | 2 | 29.50 | 30.25 | 0.75 | 1.50 | 7.50 | 7.25 | 100.00 | 100.00 |
| anchor | human | 4 | 4 | 1 | 25.00 | 1 | 2 | 33.00 | 36.25 | 3.25 | -1.50 | 7.00 | 8.25 | 100.00 | 100.00 |
| better | better | 13 | 13 | 5 | 38.46 | 2 | 6 | 28.54 | 30.15 | 1.62 | 0.00 | 4.85 | 4.62 | 100.00 | 100.00 |
| better | human | 13 | 13 | 8 | 61.54 | 1 | 4 | 37.62 | 37.54 | -0.08 | 4.00 | 6.23 | 7.38 | 100.00 | 100.00 |
| human | better | 11 | 11 | 3 | 27.27 | 3 | 5 | 38.64 | 29.01 | -9.63 | 0.00 | 6.27 | 4.73 | 100.00 | 100.00 |
| human | human | 15 | 15 | 11 | 73.33 | 0 | 4 | 26.07 | 42.07 | 16.00 | 10.00 | 5.00 | 7.67 | 100.00 | 100.00 |

##### By direction

| direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en->non_en | 8 | 8 | 3 | 37.50 | 1 | 4 | 31.25 | 33.25 | 2.00 | -1.50 | 7.25 | 7.75 | 100.00 | 100.00 |
| non_en->en | 4 | 4 | 4 | 100.00 | 0 | 0 | 40.25 | 81.25 | 41.00 | 34.50 | 8.25 | 16.25 | 100.00 | 100.00 |
| non_en->non_en | 48 | 48 | 23 | 47.92 | 6 | 19 | 31.56 | 31.36 | -0.21 | 0.00 | 5.31 | 5.38 | 100.00 | 100.00 |

##### By positive tier × direction

| positive_tier | direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | en->non_en | 4 | 4 | 2 | 50.00 | 0 | 2 | 29.50 | 30.25 | 0.75 | 1.50 | 7.50 | 7.25 | 100.00 | 100.00 |
| better | non_en->non_en | 24 | 24 | 8 | 33.33 | 5 | 11 | 33.17 | 29.63 | -3.54 | 0.00 | 5.50 | 4.67 | 100.00 | 100.00 |
| human | en->non_en | 4 | 4 | 1 | 25.00 | 1 | 2 | 33.00 | 36.25 | 3.25 | -1.50 | 7.00 | 8.25 | 100.00 | 100.00 |
| human | non_en->en | 4 | 4 | 4 | 100.00 | 0 | 0 | 40.25 | 81.25 | 41.00 | 34.50 | 8.25 | 16.25 | 100.00 | 100.00 |
| human | non_en->non_en | 24 | 24 | 15 | 62.50 | 1 | 8 | 29.96 | 33.08 | 3.12 | 5.00 | 5.12 | 6.08 | 100.00 | 100.00 |

##### By negative op

| negative_op | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 3 | 3 | 0 | 0.00 | 0 | 3 | 46.67 | 23.33 | -23.33 | -25.00 | 4.00 | 2.00 | 100.00 | 100.00 |
| case_error+char_typo | 2 | 2 | 2 | 100.00 | 0 | 0 | 42.50 | 95.00 | 52.50 | 52.50 | 8.50 | 19.00 | 100.00 | 100.00 |
| case_error+ne_swap+word_drop | 1 | 1 | 0 | 0.00 | 0 | 1 | 30.00 | 22.00 | -8.00 | -8.00 | 6.00 | 6.00 | 100.00 | 100.00 |
| case_error+num_swap | 1 | 1 | 0 | 0.00 | 1 | 0 | 35.00 | 35.00 | 0.00 | 0.00 | 7.00 | 7.00 | 100.00 | 100.00 |
| case_error+punct_add | 1 | 1 | 0 | 0.00 | 0 | 1 | 30.00 | 10.00 | -20.00 | -20.00 | 6.00 | 2.00 | 100.00 | 100.00 |
| case_error+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 22.00 | 2.00 | 2.00 | 4.00 | 6.00 | 100.00 | 100.00 |
| char_typo | 2 | 2 | 2 | 100.00 | 0 | 0 | 18.00 | 27.00 | 9.00 | 9.00 | 4.00 | 7.00 | 100.00 | 100.00 |
| ne_swap | 2 | 2 | 1 | 50.00 | 0 | 1 | 28.00 | 37.50 | 9.50 | 9.50 | 6.00 | 7.50 | 100.00 | 100.00 |
| ne_swap+punct_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 65.00 | 44.00 | 44.00 | 5.00 | 13.00 | 100.00 | 100.00 |
| num_swap | 2 | 2 | 1 | 50.00 | 0 | 1 | 47.50 | 42.50 | -5.00 | -5.00 | 7.50 | 8.50 | 100.00 | 100.00 |
| num_swap+char_typo+case_error | 1 | 1 | 0 | 0.00 | 0 | 1 | 125.00 | 76.00 | -49.00 | -49.00 | 25.00 | 16.00 | 100.00 | 100.00 |
| num_swap+char_typo+word_drop | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 35.00 | -10.00 | -10.00 | 9.00 | 7.00 | 100.00 | 100.00 |
| parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 50.00 | 30.00 | 30.00 | 4.00 | 2.00 | 100.00 | 100.00 |
| punct_add+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 36.00 | 33.00 | -3.00 | -3.00 | 8.00 | 9.00 | 100.00 | 100.00 |
| punct_add+sentence_truncate+sentence_delete | 2 | 2 | 0 | 0.00 | 1 | 1 | 37.50 | 25.00 | -12.50 | -12.50 | 1.50 | 1.00 | 100.00 | 100.00 |
| punct_delete | 3 | 3 | 1 | 33.33 | 1 | 1 | 28.33 | 26.67 | -1.67 | 0.00 | 5.67 | 5.33 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 25.00 | 4.00 | 4.00 | 5.00 | 5.00 | 100.00 | 100.00 |
| punct_delete+span_repeat | 2 | 2 | 1 | 50.00 | 0 | 1 | 12.50 | 11.50 | -1.00 | -1.00 | 2.50 | 3.50 | 100.00 | 100.00 |
| sentence_delete | 2 | 2 | 0 | 0.00 | 1 | 1 | 38.50 | 28.00 | -10.50 | -10.50 | 8.50 | 6.00 | 100.00 | 100.00 |
| sentence_delete+case_error+sentence_truncate | 2 | 2 | 1 | 50.00 | 0 | 1 | 30.00 | 27.50 | -2.50 | -2.50 | 6.00 | 5.50 | 100.00 | 100.00 |
| sentence_delete+ne_swap+char_typo | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 20.00 | -5.00 | -5.00 | 5.00 | 4.00 | 100.00 | 100.00 |
| sentence_delete+punct_add+ne_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 35.00 | 15.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| sentence_delete+unrelated_insert | 2 | 2 | 2 | 100.00 | 0 | 0 | 22.50 | 52.50 | 30.00 | 30.00 | 2.50 | 2.50 | 100.00 | 100.00 |
| sentence_duplicate | 3 | 3 | 3 | 100.00 | 0 | 0 | 38.33 | 45.00 | 6.67 | 5.00 | 7.67 | 9.00 | 100.00 | 100.00 |
| sentence_truncate+punct_add | 2 | 2 | 1 | 50.00 | 0 | 1 | 25.50 | 18.55 | -6.95 | -6.95 | 5.50 | 5.00 | 100.00 | 100.00 |
| span_repeat | 2 | 2 | 1 | 50.00 | 0 | 1 | 19.50 | 16.50 | -3.00 | -3.00 | 3.50 | 4.50 | 100.00 | 100.00 |
| span_repeat+sentence_duplicate+ne_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 56.00 | 41.00 | 41.00 | 3.00 | 12.00 | 100.00 | 100.00 |
| span_repeat+unrelated_insert+char_typo | 2 | 2 | 2 | 100.00 | 0 | 0 | 18.00 | 24.00 | 6.00 | 6.00 | 6.00 | 8.00 | 100.00 | 100.00 |
| unrelated_insert | 2 | 2 | 1 | 50.00 | 0 | 1 | 38.50 | 35.50 | -3.00 | -3.00 | 6.50 | 3.50 | 100.00 | 100.00 |
| unrelated_insert+ne_swap | 2 | 2 | 0 | 0.00 | 0 | 2 | 50.00 | 36.00 | -14.00 | -14.00 | 6.00 | 8.00 | 100.00 | 100.00 |
| unrelated_insert+span_repeat | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 22.00 | 8.00 | 8.00 | 6.00 | 6.00 | 100.00 | 100.00 |
| word_drop | 3 | 3 | 1 | 33.33 | 2 | 0 | 25.00 | 28.33 | 3.33 | 0.00 | 3.67 | 4.33 | 100.00 | 100.00 |
| word_swap | 4 | 4 | 3 | 75.00 | 0 | 1 | 29.25 | 48.75 | 19.50 | 14.50 | 6.25 | 8.75 | 100.00 | 100.00 |
| word_swap+case_error+sentence_truncate | 1 | 1 | 0 | 0.00 | 1 | 0 | 35.00 | 35.00 | 0.00 | 0.00 | 3.00 | 3.00 | 100.00 | 100.00 |
| word_swap+unrelated_insert+sentence_duplicate | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 36.00 | -9.00 | -9.00 | 9.00 | 8.00 | 100.00 | 100.00 |

##### By negative complexity (single vs random multi)

| negative_complexity | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 31 | 31 | 15 | 48.39 | 3 | 13 | 32.06 | 35.71 | 3.65 | 0.00 | 5.87 | 6.84 | 100.00 | 100.00 |
| single | 29 | 29 | 15 | 51.72 | 4 | 10 | 32.14 | 34.10 | 1.97 | 2.00 | 5.66 | 5.97 | 100.00 | 100.00 |

##### By source language

| source_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 9 | 9 | 4 | 44.44 | 0 | 5 | 33.56 | 30.01 | -3.54 | -10.00 | 6.00 | 6.56 | 100.00 | 100.00 |
| en | 8 | 8 | 3 | 37.50 | 1 | 4 | 31.25 | 33.25 | 2.00 | -1.50 | 7.25 | 7.75 | 100.00 | 100.00 |
| es | 4 | 4 | 1 | 25.00 | 0 | 3 | 39.25 | 27.75 | -11.50 | -10.00 | 8.25 | 5.75 | 100.00 | 100.00 |
| fr | 12 | 12 | 6 | 50.00 | 2 | 4 | 28.25 | 31.08 | 2.83 | 1.00 | 3.25 | 5.08 | 100.00 | 100.00 |
| ja | 8 | 8 | 5 | 62.50 | 2 | 1 | 24.50 | 41.25 | 16.75 | 15.00 | 3.00 | 3.75 | 100.00 | 100.00 |
| pt | 7 | 7 | 4 | 57.14 | 0 | 3 | 43.14 | 38.43 | -4.71 | 1.00 | 8.86 | 8.14 | 100.00 | 100.00 |
| ru | 3 | 3 | 2 | 66.67 | 1 | 0 | 25.00 | 29.00 | 4.00 | 2.00 | 5.00 | 6.33 | 100.00 | 100.00 |
| zh | 9 | 9 | 5 | 55.56 | 1 | 3 | 33.89 | 43.33 | 9.44 | 5.00 | 6.78 | 8.22 | 100.00 | 100.00 |

##### By target language

| target_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 8 | 8 | 2 | 25.00 | 1 | 5 | 35.62 | 26.88 | -8.75 | -12.50 | 2.62 | 2.38 | 100.00 | 100.00 |
| en | 4 | 4 | 4 | 100.00 | 0 | 0 | 40.25 | 81.25 | 41.00 | 34.50 | 8.25 | 16.25 | 100.00 | 100.00 |
| es | 7 | 7 | 4 | 57.14 | 1 | 2 | 45.43 | 49.29 | 3.86 | 2.00 | 9.43 | 10.43 | 100.00 | 100.00 |
| fr | 7 | 7 | 3 | 42.86 | 0 | 4 | 28.86 | 22.71 | -6.14 | -3.00 | 6.00 | 4.43 | 100.00 | 100.00 |
| ja | 5 | 5 | 2 | 40.00 | 1 | 2 | 23.20 | 24.00 | 0.80 | 0.00 | 4.80 | 4.80 | 100.00 | 100.00 |
| pt | 8 | 8 | 6 | 75.00 | 0 | 2 | 23.62 | 25.51 | 1.89 | 6.00 | 5.62 | 6.62 | 100.00 | 100.00 |
| ru | 11 | 11 | 6 | 54.55 | 3 | 2 | 24.36 | 32.45 | 8.09 | 5.00 | 4.00 | 3.73 | 100.00 | 100.00 |
| zh | 10 | 10 | 3 | 30.00 | 1 | 6 | 38.70 | 37.10 | -1.60 | -4.00 | 7.10 | 7.90 | 100.00 | 100.00 |

##### By anchor

| anchor_id | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en:marginal-cost | 9 | 9 | 5 | 55.56 | 0 | 4 | 31.78 | 34.33 | 2.56 | 2.00 | 5.56 | 6.78 | 100.00 | 100.00 |
| en:mount-everest | 10 | 10 | 6 | 60.00 | 1 | 3 | 21.40 | 29.81 | 8.41 | 5.00 | 4.60 | 6.70 | 100.00 | 100.00 |
| en:poetry | 20 | 20 | 6 | 30.00 | 4 | 10 | 32.35 | 32.20 | -0.15 | -1.50 | 3.95 | 3.60 | 100.00 | 100.00 |
| en:timothy-snyder | 11 | 11 | 8 | 72.73 | 1 | 2 | 21.91 | 26.18 | 4.27 | 5.00 | 5.55 | 6.55 | 100.00 | 100.00 |
| en:vaccine | 10 | 10 | 5 | 50.00 | 1 | 4 | 53.80 | 55.70 | 1.90 | 2.50 | 11.00 | 11.30 | 100.00 | 100.00 |

#### Source-role comparison: human translation vs BETTER as non-English source

Matched triplet combos share anchor, ordered pair (s→t), positive tier and negative record; only the SOURCE text differs (human translation vs BETTER translation of the same source article). margin = negative penalty − positive penalty; diff = better-source margin − human-source margin (positive = BETTER source gives a larger margin).

| scope | n_pairs | human_src_win% | better_src_win% | both_win | human_only_win | better_only_win | neither_win | mean_margin_human_src | mean_margin_better_src | mean_diff_better-human | median_diff_better-human | better_margin_higher | human_margin_higher | equal_margin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 50.00 | 62.50 | 3 | 1 | 2 | 2 | 9.39 | 3.50 | -5.89 | 0.00 | 3 | 3 | 2 |
| src=de | 0.00 | 50.00 | 0 | 0 | 1 | 1 | -18.45 | -2.50 | 15.95 | 15.95 | 1 | 0 | 1 |
| src=es | 0.00 | 100.00 | 0 | 0 | 1 | 0 | -10.00 | 5.00 | 15.00 | 15.00 | 1 | 0 | 0 |
| src=fr | 50.00 | 50.00 | 1 | 0 | 0 | 1 | 3.00 | -9.50 | -12.50 | -12.50 | 0 | 1 | 1 |
| src=ja | 100.00 | 100.00 | 1 | 0 | 0 | 0 | 25.00 | 35.00 | 10.00 | 10.00 | 1 | 0 | 0 |
| src=pt | 100.00 | 0.00 | 0 | 1 | 0 | 0 | 1.00 | -3.00 | -4.00 | -4.00 | 0 | 1 | 0 |
| src=zh | 100.00 | 100.00 | 1 | 0 | 0 | 0 | 90.00 | 15.00 | -75.00 | -75.00 | 0 | 1 | 0 |

- Excluded `anchor` rows (English source): 8 · unmatched human-only groups: 18 · better-only groups: 18 · unjudged matched groups: 0.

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
| 60 | 60 | 100.00 | -0.01 | 9.41 | 34.94 | 25.53 | 6.42 | 51.67 | 95.00 |

##### By negative op

| negative_op | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| case_error | 3 | 3 | 100.00 | – | 1.00 | 23.33 | 22.33 | 2.00 | 0.00 | 33.33 |
| case_error+char_typo | 2 | 2 | 100.00 | – | 2.00 | 95.00 | 93.00 | 19.00 | 0.00 | 100.00 |
| case_error+ne_swap+word_drop | 1 | 1 | 100.00 | – | 11.00 | 22.00 | 11.00 | 6.00 | 100.00 | 100.00 |
| case_error+num_swap | 1 | 1 | 100.00 | – | 6.00 | 35.00 | 29.00 | 7.00 | 100.00 | 100.00 |
| case_error+punct_add | 1 | 1 | 100.00 | – | 1.10 | 10.00 | 8.90 | 2.00 | 0.00 | 100.00 |
| case_error+unrelated_insert | 1 | 1 | 100.00 | – | 26.00 | 22.00 | -4.00 | 6.00 | 0.00 | 100.00 |
| char_typo | 2 | 2 | 100.00 | – | 1.00 | 27.00 | 26.00 | 7.00 | 0.00 | 100.00 |
| ne_swap | 2 | 2 | 100.00 | – | 5.00 | 37.50 | 32.50 | 7.50 | 100.00 | 100.00 |
| ne_swap+punct_delete | 1 | 1 | 100.00 | – | 5.10 | 65.00 | 59.90 | 13.00 | 100.00 | 100.00 |
| num_swap | 2 | 2 | 100.00 | – | 5.00 | 42.50 | 37.50 | 8.50 | 100.00 | 100.00 |
| num_swap+char_typo+case_error | 1 | 1 | 100.00 | – | 7.00 | 76.00 | 69.00 | 16.00 | 100.00 | 100.00 |
| num_swap+char_typo+word_drop | 1 | 1 | 100.00 | – | 11.00 | 35.00 | 24.00 | 7.00 | 100.00 | 100.00 |
| parenthetical_delete | 1 | 1 | 100.00 | – | 5.00 | 50.00 | 45.00 | 2.00 | 0.00 | 100.00 |
| punct_add+ne_swap | 1 | 1 | 100.00 | – | 5.10 | 33.00 | 27.90 | 9.00 | 100.00 | 100.00 |
| punct_add+sentence_truncate+sentence_delete | 2 | 2 | 100.00 | – | 10.10 | 25.00 | 14.90 | 1.00 | 0.00 | 100.00 |
| punct_delete | 3 | 3 | 100.00 | – | 0.10 | 26.67 | 26.57 | 5.33 | 0.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 100.00 | – | 5.10 | 25.00 | 19.90 | 5.00 | 100.00 | 100.00 |
| punct_delete+span_repeat | 2 | 2 | 100.00 | – | 5.10 | 11.50 | 6.40 | 3.50 | 100.00 | 100.00 |
| sentence_delete | 2 | 2 | 100.00 | – | 5.00 | 28.00 | 23.00 | 6.00 | 100.00 | 100.00 |
| sentence_delete+case_error+sentence_truncate | 2 | 2 | 100.00 | – | 11.00 | 27.50 | 16.50 | 5.50 | 100.00 | 100.00 |
| sentence_delete+ne_swap+char_typo | 1 | 1 | 100.00 | – | 11.00 | 20.00 | 9.00 | 4.00 | 100.00 | 100.00 |
| sentence_delete+punct_add+ne_swap | 1 | 1 | 100.00 | – | 10.10 | 35.00 | 24.90 | 3.00 | 0.00 | 100.00 |
| sentence_delete+unrelated_insert | 2 | 2 | 100.00 | – | 30.00 | 52.50 | 22.50 | 2.50 | 100.00 | 100.00 |
| sentence_duplicate | 3 | 3 | 100.00 | – | 5.00 | 45.00 | 40.00 | 9.00 | 100.00 | 100.00 |
| sentence_truncate+punct_add | 2 | 2 | 100.00 | – | 5.10 | 18.55 | 13.45 | 5.00 | 100.00 | 100.00 |
| span_repeat | 2 | 2 | 100.00 | – | 5.00 | 16.50 | 11.50 | 4.50 | 100.00 | 100.00 |
| span_repeat+sentence_duplicate+ne_swap | 1 | 1 | 100.00 | – | 15.00 | 56.00 | 41.00 | 12.00 | 100.00 | 100.00 |
| span_repeat+unrelated_insert+char_typo | 2 | 2 | 100.00 | – | 31.00 | 24.00 | -7.00 | 8.00 | 0.00 | 100.00 |
| unrelated_insert | 2 | 2 | 100.00 | – | 25.00 | 35.50 | 10.50 | 3.50 | 50.00 | 100.00 |
| unrelated_insert+ne_swap | 2 | 2 | 100.00 | – | 30.00 | 36.00 | 6.00 | 8.00 | 0.00 | 100.00 |
| unrelated_insert+span_repeat | 1 | 1 | 100.00 | – | 30.00 | 22.00 | -8.00 | 6.00 | 0.00 | 100.00 |
| word_drop | 3 | 3 | 100.00 | – | 5.00 | 28.33 | 23.33 | 4.33 | 66.67 | 100.00 |
| word_swap | 4 | 4 | 100.00 | – | 1.00 | 48.75 | 47.75 | 8.75 | 0.00 | 75.00 |
| word_swap+case_error+sentence_truncate | 1 | 1 | 100.00 | – | 7.00 | 35.00 | 28.00 | 3.00 | 0.00 | 100.00 |
| word_swap+unrelated_insert+sentence_duplicate | 1 | 1 | 100.00 | – | 31.00 | 36.00 | 5.00 | 8.00 | 0.00 | 100.00 |

##### By negative complexity

| negative_complexity | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| multi | 31 | 31 | 100.00 | 0.09 | 13.87 | 35.71 | 21.84 | 6.84 | 54.84 | 100.00 |
| single | 29 | 29 | 100.00 | 0.06 | 4.63 | 34.10 | 29.47 | 5.97 | 48.28 | 89.66 |

##### By target language

| target_lang | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| de | 8 | 8 | 100.00 | 0.68 | 9.28 | 26.88 | 17.60 | 2.38 | 50.00 | 75.00 |
| en | 4 | 4 | 100.00 | -0.32 | 2.50 | 81.25 | 78.75 | 16.25 | 25.00 | 100.00 |
| es | 7 | 7 | 100.00 | 0.04 | 9.73 | 49.29 | 39.56 | 10.43 | 85.71 | 100.00 |
| fr | 7 | 7 | 100.00 | 0.40 | 8.90 | 22.71 | 13.81 | 4.43 | 57.14 | 100.00 |
| ja | 5 | 5 | 100.00 | -0.55 | 3.48 | 24.00 | 20.52 | 4.80 | 40.00 | 100.00 |
| pt | 8 | 8 | 100.00 | 0.15 | 9.91 | 25.51 | 15.60 | 6.62 | 37.50 | 100.00 |
| ru | 11 | 11 | 100.00 | 0.23 | 12.18 | 32.45 | 20.27 | 3.73 | 54.55 | 90.91 |
| zh | 10 | 10 | 100.00 | -0.26 | 11.91 | 37.10 | 25.19 | 7.90 | 50.00 | 100.00 |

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
- No human audit of judge errors or of BETTER rows; construction-gold negatives are deterministic single- or random multi-error perturbations, not independent human MQM labels.
- Evaluation may use a seeded stratified subset (evaluation.sample_triplets / sample_direct_pairs) instead of all triplets/direct docs; metrics cover only sampled rows and are not a full-dataset census (total/selected/excluded counts and selected ids are recorded in evaluation_sampling).
- CJK length normalisation counts CJK characters individually via perturb.word_count; penalties are raw additive weighted counts, so length affects per-1k metrics more than raw penalty totals.
- 5 accepted BETTER docs claimed 0 edits (identical text to the human translation): their direct human-vs-BETTER judge inputs collapse to one deduplicated call and are ties by construction.
- Triplet rows are treated as independent samples in aggregate metrics even when they share sources/targets; the paired source_role comparison controls for anchor, language pair, positive tier and negative record.
- Per-row provenance and judge keys refer to the unique deduplicated judge call; usage/cost is counted once per unique call.


### 7.5 Judge vs construction gold on the 60 sampled negatives, and positive clean FPR

- **Overall (n=60 gold negatives):** detection of some error 100% (60/60 flagged; penalty>0 100%); mean gold penalty **9.4067** vs mean judge penalty **34.935** (3.7138×; mean delta +25.5283); **Spearman(gold, judge) = −0.0052**; severity exact agreement **51.67%** / within one level **95.0%**; mean gold errors 1.75 vs mean judge errors 6.4167.
- **By negative complexity:** **multi** (n=31): mean gold penalty 13.8742 vs judge 35.7129 (delta +21.8387, 2.5741×), Spearman +0.0896, exact severity 54.84% / within one level 100.0%, mean gold errors 2.4516 vs judge 6.8387; **single** (n=29): mean gold penalty 4.631 vs judge 34.1034 (delta +29.4724, 7.3642×), Spearman +0.0598, exact severity 48.28% / within one level 89.66%, mean gold errors 1.0 vs judge 5.9655. Multi negatives carry larger construction gold penalties (mean ~3× single) and the judge over-penalises them by ~2.6× vs ~7.4× for single, but detection is saturated for both.
- **By target language (Spearman):** de +0.6806, fr +0.40, ru +0.2279, pt +0.1534, es +0.0371, zh −0.2602, en −0.3162, ja −0.5526; severity exact ranges 25.0% (en) – 85.71% (es), within one level 75.0% (de) – 100.0% (others except ru 90.91%). Full per-op / per-complexity / per-language gold tables are in §7.4.
- **Positive clean FPR (positives are assumed-clean seeds / claimed improvements):** **60/60 flagged (100%)**; by positive tier: `human` 32/32 (100%, mean penalty 31.625, mean errors 5.75), `better` 28/28 (100%, mean penalty 32.6429, mean errors 5.7857). This reproduces the Phase-1 finding: whole-document `judge-v1` finds genuine remaining issues in Wikipedia human translations and claimed improvements, so raw judge penalty on positives is large and flag-level FPR cannot discriminate positives from perturbed negatives; the useful signal is penalty magnitude only.

### 7.6 Findings — direct answers (sampled evaluation)

1. **Do positives beat perturbed negatives on the blind MQM judge?** *Weakly on average, not reliably.* Positive wins **30/60 = 50.0%** (ties 7 = 11.67%, positive worse 23 = 38.33%); mean penalty 32.1 vs 34.935, mean margin **+2.835** (median +0.5); mean errors 5.7667 vs 6.4167. Every positive and negative is flagged (100% / 100%). **Multi-error negatives behave similarly to single-error negatives** in this sample: multi n=31, 15 wins / 3 ties / 13 losses (48.39% win rate, mean margin +3.6484, mean penalties 32.0645 vs 35.7129, mean errors 5.871 vs 6.8387); single n=29, 15/4/10 (51.72%, +1.9655, 32.1379 vs 34.1034, 5.6552 vs 5.9655). The judge often does not raise total penalty above the positive's baseline for either small single edits or 2–3-op multi negatives (it still reports errors on positives); multi negatives have a slightly larger mean penalty margin but a lower win rate and median margin (0.0 vs 2.0). Per-op and per-pair samples are small (most rows n≤3), so apparent extremes in §7.4 should not be over-interpreted.
2. **Is the BETTER translation better than the human translation (direct quality vs the English anchor)?** *On average slightly yes, but not uniformly; 20 sampled docs.* Mean penalty **30.405 (BETTER) vs 33.6 (human)**, paired mean delta **−3.195** (median 0.0), **9 wins / 3 ties / 8 losses**. The 3 ties are all zero-edit identical docs (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`); among the 17 edited docs: **9 wins / 0 ties / 8 losses**. By language BETTER is judged better on average in **pt** (−26.3, 2W/0T/1L), **zh** (−9.0, 2/0/1), **ru** (−5.0, 2/0/1), roughly neutral in **fr** (+0.333, 1/0/2), and worse on average in **de** (+8.333, 0/2/1), **es** (+6.667, 1/1/1), **ja** (+5.5, 1/0/1, n=2). By anchor it helps most on **Vaccine** (−22.33, 5/1/0, n=6) and **Timothy Snyder** (−14.0, 1/0/0, n=1), and is slightly negative on **Marginal cost** (+2.275, n=4), **Poetry** (+5.0, n=5) and **Mount Everest** (+12.5, n=4). Both human and BETTER are flagged 100% (mean errors 6.8 vs 6.05). Note the direct subset is 20/35 docs (stratified by target language, not by anchor), so anchor-level and small-language cells are noisy.
3. **Does BETTER work better as the non-English source (vs human translation as source)?** *Mixed/small-n, no reliable edge.* Unpaired: human-source triplets 53.85% wins / mean margin +5.1577 (n=26) vs better-source 50.0% / +0.7692 (n=26). Paired matched combos (same positive/negative targets, only SOURCE differs; **n=8**): human-source win rate 50.0% vs better-source 62.5%; mean margin human +9.3875 vs better +3.5; mean diff (better − human) **−5.8875** (better higher in 3, human in 3, equal 2); positive penalty 29.75 vs 29.875, negative penalty 39.1375 vs 33.375. Verdict: **too few matched pairs (8) and conflicting win-rate/margin signs** to claim a clear source-role benefit.
4. **Does BETTER work better as the positive tier (vs human translation as positive)?** *No in this triplet design.* Human positives: n=32, **62.5%** wins, mean margin **+7.875**, mean penalty 31.625, mean negative penalty 39.5. Better positives: n=28, **35.71%** wins, mean margin **−2.925**, mean penalty 32.6429, mean negative penalty 29.7179. In the paired role×tier cell `human source → better positive` the margin is strongly negative (−9.6273; 3 wins / 3 ties / 5 worse), whereas `human source → human positive` is +16.0 (11 wins, 4 worse, 73.33%). The same human positive is judged differently depending on the source text, and better positives are penalised more when paired with a human source.
5. **Judge vs construction gold:** detection of "some error" is 100% on both negatives and positives (saturated; FPR 100%), so only penalty magnitude carries signal. Overall Spearman(gold, judge) = **−0.0052** (essentially no monotonic ranking; by target language ranges −0.5526 ja to +0.6806 de); severity exact agreement **51.67%**, within one level **95.0%**. The judge finds and describes errors in all rows and over-estimates construction-gold penalty (3.71× overall; 2.57× for multi vs 7.36× for single gold penalties). With 60 sampled negatives (single and multi mixed) and different ops/severities, per-op correlation is not estimable for most rows (`n=1` groups), and gold weight is constant within a single op.

### 7.7 Phase 2 limitations

- **Sampled subset, not a census:** the live evaluation judged a seeded stratified subset of **60/140 triplets and 20/35 direct docs** (`sample_seed=13`, seed/stratify config in `evaluation_sampling`); 80 triplets and 15 direct docs were excluded and never sent to the judge. Metrics describe the sample only; per-op, per-pair, per-anchor, and by-language cells are small (many n=1–3) and should not be read as full-dataset estimates. Re-running with `--sample-triplets 0 --sample-direct-pairs 0` (or different configs/seeds) evaluates all/another subset; the selection is deterministic for a given dataset/config/seed.
- Single judge pass per input (no repeated sampling/aggregation); reasoning setting fixed (`low`).
- Same-model judge risk: `gpt-6-luna` judges BETTER rows generated by `gpt-6-luna` (self-preference/self-consistency bias possible); no human audit.
- Whole-document judging on very long articles (up to ~168k prompt chars in the sampled inputs): localized perturbations can be diluted by many baseline errors; no segment alignment or sentence-level FSP loop.
- Human translations are current Wikipedia plain-text revisions (not CX raw-MT pairs), assumed clean seeds; the judge finds real residual errors in them, so positives are not error-free.
- Construction-gold negatives now mix **single-error rows (1 gold error)** and **random multi-error rows (2–3 distinct ops, non-overlapping mapped final spans, gold errors in application order)**; gold weight varies with op/severity and multi rows have larger total gold penalty, but per-op Spearman is undefined/very low-n within single-op groups, and the judge mostly over-estimates gold penalties and tends to rate minor-gold ops as major.
- CJK length normalisation counts CJK characters individually (`word_count`); raw additive penalty totals are not length-normalised in the main comparisons.
- 3 selected direct docs are zero-edit identical-text BETTER rows (`en:marginal-cost:de`, `en:poetry:es`, `en:vaccine:de`) → direct ties, deduplicated to one judge call each; the remaining 17 selected edited docs have 9 wins / 8 losses.
- Paired source-role comparison covers only 8 matched combo groups (selected subset; per-role seeding usually selects different negative ops), so most source-role evidence is unpaired and the paired comparison is low-powered.
- Triplet rows are aggregated as independent samples even when they reuse sources/targets/positives (positive targets are reused across negatives/roles); the paired source-role comparison controls for anchor, language pair, positive tier and negative record.
- Judge scores are deterministic functions of reported errors, but error type/severity/span assignment is model-judged; scores of the same target vary with the SOURCE text used.
- Per-row provenance refers to the unique deduplicated judge call; usage/cost counts each unique call once, and 104 of the 135 sampled unique inputs were served from the persistent judge content cache at $0 (only 31 live calls billed).

### 7.8 Evaluation artifacts and hashes

Location: `data/evaluations/triplets-8lang-5docs-v1/` (git-ignored; regenerated for this sampled run; the prior full-run evaluation directory was moved to a temporary backup and is not part of the current artifacts). All timestamps/results below are from the live sampled run `2026-12-18T17:40:42Z`.

| file | rows / bytes | sha256 |
|---|---:|---|
| `summary.json` | 177,165 B | `6b28b9ff0ab095773f1e5cc31799a085bab0482ca2e3b79dbf0d01014291fd85` |
| `usage.json` | 41,366 B | `b066e9aa56cc5f52dc44022d1ae02f1a505d93afb27c292801ef66d14d273db5` |
| `summary_tables.md` | 26,792 B | `078d6ad4eebddaa2025c9f9af71af71fe9aeec1da75323a51b5b09692034e9b4` |
| `results/triplets.jsonl` | 60 rows / 477,316 B | `9908f138f1a504ee7032fb42627b447bee62724137b6024eba0eb1765d5879d9` |
| `results/direct_human_vs_better.jsonl` | 20 rows / 134,811 B | `04ec2158f283f6c01955c4005230efbbc2f0073903284eb77beaa98d8672386b` |
| `judge_calls.jsonl` | 31 ledger entries / 19,982 B | `9b14248bf6c7ab4d82bde266451dbc9b2088894729daad2f72eb7ecfff2882ef` |

Raw result rows include `evaluation_sampling` (collection, configured_sample, sample_seed, stratify_by, total, selected, excluded, subset), per-judgment `judge_errors`, derived `judge_score`, gold fields (negatives, incl. `negative_complexity`/`negative_ops` on triplet rows and gold errors/scores), outcome/margin and provenance (provider/model/cached/attempts/usage/cost) for each judge key. Summary/usage/tables also carry the resolved `evaluation_sampling` block with selected IDs and per-stratum totals/selected counts.

### 7.9 Joined pair-level export (`judged_pairs.jsonl`) and HF staging bundle

`synth_mqm/evaluate_triplets.py:build_judged_pairs` / `write_judged_pairs` + CLI `scripts/export_judged_pairs.py` join the current dataset with the sampled evaluation (offline; does **not** re-run the judge; supports partial/sampled results):

```powershell
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 `
  --evaluation data\evaluations\triplets-8lang-5docs-v1 `
  --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl
```

- **Consistency guarantees (partial-aware):** every occurrence is re-keyed from dataset texts with `judge_input_key(source_lang, target_lang, source_text, target_text)` and must equal its evaluation result's judge key (stale/mismatched evaluation → error); referenced candidate records must exist with matching text/lang; unjudged/failed occurrences raise (never silently dropped); repeated judge keys must agree on score/errors/request_id; duplicate usage references raise. For sampled/partial evaluations, result triplet IDs and direct `(anchor_id, lang)` pairs must be a subset of the dataset, must **exactly match** `evaluation_sampling` `selected_ids` from `summary.json` (top-level and `inputs` copies must agree), and unknown/stale result rows or keys are rejected. Stats include dataset totals, evaluated counts, excluded counts and `partial`.
- **Result:** **60 evaluated triplets** (out of 140; 80 excluded) and **20 direct docs** (out of 35; 15 excluded) → 160 occurrences (60 triplet positive + 60 triplet negative + 20 direct human + 20 direct better) → **135 unique judged pairs** (25 duplicates collapsed), sorted by `judge_key`; **120 triplet usages + 40 direct usages**; 21 pairs have >1 usage (114×1, 17×2, 4×3; max 3 usages/pair); `partial=true`. Each row has `judge_key`, `judge_prompt_version` (`judge-v1`), `schema_version` (`1.0`), `source_lang`, `target_lang`, `source_text`, `target_text`, sorted unique `source_record_ids` / `candidate_record_ids`, sorted unique `usages` (`{"triplet_id","side"}` and/or `{"direct_anchor_id","target_lang","tier"}`; `target_lang` identifies the anchor×language direct doc), `judge_score`, normalized `judge_errors`, and `judge_provenance` (`request_id`, `provider`, `model`, `cached`, `attempts`, `cost_usd`, `usage`; prompts not embedded).
- **Artifact:** `data/exports/hf-triplets-8lang-5docs-v1/evaluation/judged_pairs.jsonl` — 135 rows, **11,721,431 B**, sha256 `89ca205cec406b540bc6426a8f9e8cf563239d6767c734d8ee3bd19017d776d9`; independently re-verified against the rebuilt dataset and all 160 evaluation occurrences (0 mismatches; partial stats `60/140 triplets, 20/35 direct docs`; no `gold_positive` key in dataset JSON).
- **HF staging refreshed** (`data/exports/hf-triplets-8lang-5docs-v1/`, git-ignored; **not uploaded** — Supervisor handles upload): 20 files = root `anchors.jsonl`, `candidates.jsonl`, `documents.jsonl`, `triplets.jsonl`, `manifest.json`, `usage.json`, `failures.jsonl`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html`, rewritten HF card `README.md`, `EVALUATION.md` (copy of this report), `EVALUATION_TABLES.md` (copy of `summary_tables.md`), and `evaluation/` containing `judged_pairs.jsonl`, `judged_triplets.jsonl` (copy of sampled `results/triplets.jsonl`), `judged_direct_human_vs_better.jsonl` (copy of sampled `results/direct_human_vs_better.jsonl`), `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl`. Staging passes `validate_triplets.py` (plain and with `.env` secret scan; no leaks) and its judged-pair/hash counts match the artifacts above.
- **Tests:** `tests/test_triplets.py` adds multi-perturbation determinism/schema/stats, quota/fallback, multi-enabled replay e2e, and validator positive/tamper tests; `tests/test_triplet_eval.py` adds evaluation config resolution/overrides, stratified-selection determinism/coverage, sampled replay metadata/only-sampled judging, partial judged-pairs export, stale/unknown/missing rejection, CLI sampling flags/config, and negative-complexity/direct stratification tests; total suite **94 passed**.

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
