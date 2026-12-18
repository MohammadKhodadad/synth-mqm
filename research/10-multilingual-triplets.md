# 10 — Multilingual all-to-all triplets (8 languages) + MQM judge evaluation

**Status:** **Phase 1 and Phase 2 complete.** Phase 1: triplet pipeline, offline tests, live 5-document × 8-language dataset, validation, export (§1–§6). Phase 2: blind MQM-judge evaluation of all 140 triplets, paired source-role comparison (human vs BETTER as non-English source), direct human-vs-BETTER quality comparison against the English anchor (35 docs), judge-vs-gold analysis, usage/cost (§7). Headline: the judge flags errors in **100% of positives and negatives**, so binary detection/FPR are saturated; on raw penalty the positive beats its perturbed negative in **75/140 (53.57%)** of triplets (ties 13, positive worse 52; mean margin +3.64); **BETTER is judged better than the human translation on average** (35 docs: mean penalty 27.89 vs 31.80, paired mean delta −3.91, 18 wins / 6 ties / 11 losses; excluding 5 zero-edit ties: 18 wins / 1 tie / 11 losses), but as the **positive tier** BETTER underperforms human (43.75% vs 61.84% triplet win rate) while as the **non-English source role** it gives a small margin edge (mean +4.82 vs +2.44; paired n=10: +5.8 mean margin difference, same 40% win rate). See §7.7 for the explicit answers.

Task record: `research/reviews/tasks/multilingual-triplets-8lang.md`. Dataset: `data/datasets/triplets-8lang-5docs-v1/`; export: `data/exports/triplets-8lang-5docs-v1.zip`.

## 1. Goal and design

The previous pipelines only translated **from English** (`en→target`). This task builds a **language-agnostic triplet pipeline** over eight languages

`["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]`

where **every language can be a triplet source or target** (ordered pairs `s→t`, `s≠t`), and the English anchor is used **only to generate BETTER translations for the other languages**:

| element | rule |
|---|---|
| candidate `human` | one row per anchor × language. English: the anchor article (`role="anchor"`, `label_status="anchor_reference"`). Non-English: the human Wikipedia translation (`role="human"`, `label_status="clean_seed_assumed"`). **No gold MQM annotation/score:** `annotations.errors = []`, `annotations.scores = null` (assumed-clean reference/positive; residual errors may exist). |
| candidate `better` | non-English languages **only**: LLM minimal-edit improvement of the human Wikipedia translation, generated **against the English anchor article** (`improve-v2` edit-only contract; `role="better"`, `label_status="agent_claimed_improvement"`, `annotations.errors=[]`, `annotations.scores=null`, edits + validation + provenance). **Never created for `en`** (enforced in code and in the validator; there is no English better row or English better base). Not gold-scored. |
| candidate `perturbed` | deterministic perturbation of a base row (`base_tier="human"` for all 8 languages, or `base_tier="better"` for non-English languages when a better row exists); `role="perturbed"`, `label_status="gold_by_construction"`, one exact gold MQM error + recomputed `score_errors` (the **only** rows with constructed gold MQM annotations/scores); `record_id="<anchor_id>:<lang>:<base_tier>:neg_<op>"`. |
| triplet | one `(source, positive, negative)` record: source role is `anchor` if `s=="en"` else one of the configured `source_roles` (`human`, `better`) filtered by availability; positive tier is `human` if `t=="en"` else one of `positive_tiers` (`human`, `better`) filtered by availability; negative is one of `negatives_per_positive` distinct valid negatives of the **same base tier as the positive** (`negative.base_tier == positive_tier`), chosen deterministically with a triplet-context seed. |
| `triplet_id` | `"<anchor_id>:<s>><t>:<source_role>><positive_tier>:neg_<op>"` — a deterministic function of anchor, `s`, `t`, source role, positive tier and the negative record id (`<anchor>:<t>:<tier>:neg_<op>`). |

This lets Phase 2 compare `human` vs `better` both as translation quality against the English anchor and as triplet source roles.

**Why `human` translations are current Wikipedia article revisions (not CX):** CX published-translation dumps only cover a handful of language pairs and lag current Wikipedia; for 8 languages (including zh/ja/ru) the only uniform, attributable human translation of the same source article is the current article revision in each language wiki. The pipeline therefore acquires plain-text Wikipedia extracts via the MediaWiki API and records per-language URL, revision id, revision timestamp and retrieval time for every document and every triplet.

**`untranslated_insert` is excluded** from the triplet negative pool: it inserts a fragment of the *source* language into the target, which is ill-defined for arbitrary `s→t` pairs (e.g. `zh→ja` or `fr→de`) and would require a source-aware implementation. Config validation rejects it explicitly. The other 13 deterministic ops are configured.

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
- `synth_mqm/triplets.py` — config loading/validation, reference rows (`human`/`better`), deterministic negative pool, balanced pair sampling, triplet emission, staged atomic outputs, `manifest.json`/`usage.json`/`failures.jsonl`/`REPORT.md`/`LICENSE-DATA.md`/`reader.html`.
- `synth_mqm/improve.py` — `_lang_name` extended with French, Portuguese, Spanish, Chinese, Japanese, Russian (prompts/schema/validator unchanged; still `improve-v2`).
- `synth_mqm/perturb.py` — CJK-aware support without changing behaviour on Latin/Cyrillic texts: sentence splitting also splits on `。！？` (no following space required), `word_count()` counts CJK characters individually, `sentence_start_ok()` accepts uppercase/digit/quotes/CJK, `punct_delete` also removes sentence-final `。`, `ne_swap` entity regex covers Cyrillic uppercase, `_CLAUSE_STARTERS` extended with Russian and more Spanish/Portuguese starters, CJK/Cyrillic junk markers added. Existing 60 tests still pass unchanged.
- `synth_mqm/anchored.py` — `_is_prose_like` uses `sentence_start_ok` (accepts CJK/digit starts; no change for existing datasets).
- `synth_mqm/cli.py` — new `build-triplets` command (sync `openai`/`replay` only; `--no-llm`, `--fetch-missing`, `--refresh-pages`, `--titles`, `--seed`, `--concurrency`, …).
- `scripts/validate_triplets.py` — dedicated triplet validator; `scripts/validate_dataset.py` auto-delegates when `manifest.dataset_type == "triplets"`.
- `configs/triplets-8lang.json` — the 8-language 5-anchor config (seed 13, pairs_per_anchor 4, negatives_per_positive 2, 13 negative ops, LLM `gpt-6-luna` reasoning `low`, sync `openai`, concurrency 4, improve max output 8000, semantic retries 2).
- `tests/test_triplets.py` — 11 offline tests (config validation, sampling determinism/balance, CJK/Russian perturbations, mocked acquisition + cache reuse + substitution + 429 backoff, replay end-to-end with one rejected language, `--no-llm`, validator positive + 14 negative tamper cases, deterministic export).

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
- For each pair: roles/tiers are availability-filtered; for each `(role, tier)` combo a fresh `random.Random(f"{seed}:triplet:{anchor}:{s}:{t}:{role}:{tier}")` shuffles the valid negative rows of the target base tier and picks the first `negatives_per_positive` (2); triplets requiring a missing better row (rejected doc) are skipped and recorded.
- `triplets.jsonl` rows are self-contained: `triplet_id`, `anchor_id`, `topic`, `source_lang`, `target_lang`, `source_role`, `positive_tier`, `positive_record_id`, `negative_record_id`, `negative_op`, `source_record_id`, `source_text`, `positive_text`, `negative_text`, `gold_negative` (penalty_total, error_count, errors, scores), `source_doc_id`/`target_doc_id`, `source_title`/`target_title`, `source_url`/`target_url`, `source_revision_id`/`target_revision_id`.

Validation (`scripts/validate_triplets.py`) checks: required files; manifest hashes/rows/bytes for all 4 jsonl files; unique ids; languages; anchors↔documents↔human rows; en anchor/reference rules and no better for en; **positives (`human`/`better`) must have `annotations.errors == []` and `annotations.scores is None`** (no gold MQM score); **`gold_positive` is forbidden anywhere** (recursive check over manifest/documents/anchors/candidates/triplets); better edit replay/no-op/paragraph/validation/provenance/prompt-version; perturbed base-row match, exact spans, op-specific structural replay, non-empty gold errors, gold weight and recomputed scores; triplet refs/texts/role+tier rules/negative base tier/op/`gold_negative` present and matching/attribution; sampling pairs/combos/counts vs actual; manifest counts/negatives/better/llm blocks vs usage calls/failures; batch=false; secret scan with `OPENAI_API_KEY` (never printed). Offline negative tests cover bad refs, en better, `s==t`, wrong `base_tier`, tampered hash, tampered gold, tampered span, missing human row, secret leak, sampling mismatch, human/better row carrying scores/errors, `gold_positive` (top-level and nested) and missing `gold_negative`.

## 4. Live build facts

Command (live, synchronous, no Batch API):

```powershell
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
```

- **Artifact:** `data/datasets/triplets-8lang-5docs-v1/` — current artifact rebuilt `2026-12-18T07:39:43Z` (elapsed `539.26 s` ≈ 9 min client-side difflib, **0 API calls**, cost **$0.00000000**), pipeline v0.2.0, schema 1.0, seed 13. The original live build was `2026-12-17T21:08:26Z` (elapsed `1081.7 s`; API latencies 1.4–84 s normal docs, 259–514 s for four Mount Everest calls; cost $0.10111464). **2026-12-18 rebuild delta (drop constructed gold scores for positives):** same config/seed and cached BETTER; `documents.jsonl`, `anchors.jsonl`, `triplets.jsonl`, `failures.jsonl`, `LICENSE-DATA.md` are **byte-identical** to the 2026-12-17 artifact; `candidates.jsonl` changed only in 40 `human` rows (`annotations.scores`: zero-score dict → `null`; longer no-gold note) and 35 `better` rows (`annotations.note`; `provenance.cached`: `false` → `true`), with all 881 `perturbed` rows and all BETTER texts/edits/validation unchanged; `manifest.json`, `usage.json`, `REPORT.md`, `reader.html` regenerated.
- **Config:** `languages=["en","fr","de","pt","es","zh","ja","ru"]`, `source_roles=["human","better"]`, `positive_tiers=["human","better"]`, `pairs_per_anchor=4`, `negatives_per_positive=2`, 13 negative ops (no `untranslated_insert`), `llm.backend=openai`, `model=gpt-6-luna`, `reasoning_effort=low`, `concurrency=4`, `improve_max_output_tokens=8000`, `max_semantic_retries=2`, acquisition `min_words=100`, `max_words=26000`, `min_interval_sec=2.0`.
- **Anchors / documents:** 5 anchors × 8 languages = **40 documents**; requested = selected = `Marginal cost` (Business & economics), `Timothy Snyder` (History), `Mount Everest` (Geography & environment), `Poetry` (Literature & writing), `Vaccine` (Medicine & Health); **no substitutions, no rejected titles**. Snapshot `2026-12-17`; retrieved `2026-12-17T20:29:51Z … 2026-12-17T20:49:13Z`; revision timestamps `2023-11-10T03:34:50Z … 2026-12-17T17:31:35Z`. The live build reused the raw cache (`fetch_stats`: 0 HTTP requests, 5 langlink cache hits, 40 page cache hits).
- **Revision ids** (`en / fr / de / pt / es / zh / ja / ru`; full titles/URLs/timestamps in `manifest.acquisition.pages` and `documents.jsonl`):
  - Marginal cost: 1386401928 / 229968075 / 260965239 / 73414740 / 175174498 / 95632096 / 97825701 / 144274755
  - Timothy Snyder: 1391417987 / 241439743 / 272603513 / 73287514 / 172553163 / 96045686 / 110402460 / 155954590
  - Mount Everest: 1392090992 / 242135611 / 272969920 / 73530637 / 176792404 / 95833096 / 111780784 / 155262492
  - Poetry: 1389802214 / 241802771 / 264215596 / 73115193 / 176394064 / 94836826 / 110886924 / 156706766
  - Vaccine: 1391276427 / 241929186 / 271846371 / 73332956 / 174693757 / 93513589 / 112115227 / 156218020
- **LLM backend / usage (`usage.json`, `manifest.llm`):** backend `openai`, provider `openai`, model `gpt-6-luna` (all rows), `improve-v2`, judge `null`, **sync only** (`batch: false`, `batch_ids: []`, `batch_requests: 0`). **Current (2026-12-18 cached rebuild):** 35 requests = 35 accepted, 0 skipped, 0 rejected, **35 cached hits** (all BETTER responses reused from `data/cache/llm`), input 0 / output 0 / total 0 tokens, **cost USD 0.00000000** (`cost_complete: true`, `unpriced_calls: 0`); `failures.jsonl` is empty (0 bytes). For history, the original live build (2026-12-17) had 35 requests = 35 accepted, 0 cached hits, input 700,079 (cache-write 699,968), output 27,215 (reasoning 16,334), total 727,294 tokens, cost **$0.10111464** (price table 2026-12-16).
- **BETTER:** accepted **35/35** non-English docs (fr 5, de 5, pt 5, es 5, zh 5, ja 5, ru 5; **0 rejected**); **no better row for English**. **99 claimed edits** in total (1 harmless no-op edit ignored on `en:mount-everest:pt`); **5 accepted docs had 0 edits** (text unchanged: `en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`). Char similarity 0.7518–1.0; the lowest (`en:timothy-snyder:pt`, 107-word stub → 5 edits, 63 changed words) passed the 0.75 rewrite guard narrowly. All rows have `reconstructs_improved_text: true`, `same_paragraph_breaks: true`, empty `problems`.
- **Candidates:** **956 rows** = 40 `human` (5 `anchor_reference` English anchors + 35 `clean_seed_assumed` human translations; `annotations.errors: []`, `annotations.scores: null`, no constructed gold MQM score) + 35 `better` (`agent_claimed_improvement`; `errors: []`, `scores: null`, `provenance.cached: true` in the cached rebuild) + **881 `perturbed`** (`gold_by_construction`: 473 human-base + 408 better-base; the **only** rows with gold MQM errors/scores). By language: en 70, fr 138, de 140, pt 134, es 138, zh 98, ja 104, ru 134. Per anchor: marginal-cost 177, timothy-snyder 187, mount-everest 194, poetry 202, vaccine 196.
- **Negative pool:** every base row (40 human + 35 better) has **≥6** valid distinct negatives; human-tier pool sizes per language (min/median/max): en 13/13/13, fr 12/13/13, de 13/13/13, pt 11/13/13, es 12/13/13, zh 6/8/11, ja 8/9/12, ru 10/13/13. Total valid negatives per language and skip counts by language/op are identical between the human-base and better-base pools (fr 64/64, de 65/65, pt 62/62, es 64/64, zh 44/44, ja 47/47, ru 62/62; en has human only, 65), but the per-doc distribution for pt differs slightly between tiers: `pt.human` = 11/13/13 (marginal-cost 11, mount-everest 13, poetry 12, timothy-snyder 13, vaccine 13) vs `pt.better` = 12/12/13 (marginal-cost 12, mount-everest 13, poetry 12, timothy-snyder 12, vaccine 13), i.e. median 13 vs 12; all other languages have identical per-doc pools across tiers. 94 op applications were `skipped_unavailable` (all recorded; 0 non-prose/duplicate skips). Applied counts by op across the 75 base rows: `punct_delete` 75, `sentence_delete` 75, `sentence_duplicate` 75, `unrelated_insert` 75, `char_typo` 73, `ne_swap` 73, `word_drop` 69, `num_swap` 69, `span_repeat` 67, `case_error` 63, `word_swap` 61, `parenthetical_delete` 59, `sentence_truncate` 47. Skips per language/base tier (identical for human and better): fr `sentence_truncate` 1; pt `sentence_truncate` 1, `num_swap` 2; es `sentence_truncate` 1; ru `sentence_truncate` 1, `num_swap` 1, `ne_swap` 1; zh `char_typo` 1, `word_drop` 2, `word_swap` 3, `sentence_truncate` 5, `span_repeat` 2, `case_error` 3, `parenthetical_delete` 5; ja `word_drop` 1, `word_swap` 4, `sentence_truncate` 5, `span_repeat` 2, `case_error` 3, `parenthetical_delete` 3; en/de none. (In zh/ja the ops that did apply mostly acted on Latin-script names embedded in the articles; `sentence_truncate` and mostly `parenthetical_delete` were unavailable because of full-width punctuation.)
- **Sampling:** total possible ordered pairs 56; sampled **20 pairs** (4 per anchor), `skipped_combos=[]`; source pair counts en 2, fr 3, de 2, pt 3, es 2, zh 3, ja 2, ru 3; target pair counts en 3, fr 3, de 2, pt 2, es 3, zh 3, ja 2, ru 2. Pairs (in manifest order; roles and tiers shown only where restricted by English rules — every other pair uses roles/tiers `human,better` × `human,better`):
  - `en:marginal-cost`: `zh→fr` (8), `de→zh` (8), `ja→en` (4; tiers human), `ru→es` (8)
  - `en:timothy-snyder`: `es→de` (8), `pt→ja` (8), `en→ru` (4; role anchor), `fr→pt` (8)
  - `en:mount-everest`: `de→pt` (8), `pt→fr` (8), `fr→es` (8), `ru→en` (4; tiers human)
  - `en:poetry`: `ja→ru` (8), `en→zh` (4; role anchor), `zh→ja` (8), `fr→de` (8)
  - `en:vaccine`: `es→fr` (8), `zh→en` (4; tiers human), `ru→zh` (8), `pt→es` (8)
  - (parenthesised numbers are triplets per pair; 20 pairs → **140 triplets**.)
- **Triplet counts:** total **140**, 28 per anchor. Source role: `anchor` 8, `human` 66, `better` 66. Positive tier: `human` 76, `better` 64. Role×tier: `anchor|human` 4, `anchor|better` 4, `human|human` 36, `human|better` 30, `better|human` 36, `better|better` 30. Direction: `en→non_en` 8, `non_en→en` 12, `non_en→non_en` 120. By source language: fr 24, pt 24, zh 20, ru 20, de 16, es 16, ja 12, en 8. By target language: fr 24, es 24, zh 20, de 16, pt 16, ja 16, en 12, ru 12. By negative op: `ne_swap` 17, `sentence_delete` 15, `word_drop` 14, `sentence_duplicate` 13, `word_swap` 11, `span_repeat` 11, `num_swap` 11, `unrelated_insert` 10, `parenthetical_delete` 10, `case_error` 9, `sentence_truncate` 7, `punct_delete` 6, `char_typo` 6. By pair: each of the 15 non-English→non-English pairs has 8 triplets (120 total); each of the 2 `en→non-English` pairs (`en→ru`, `en→zh`) and each of the 3 `non-English→en` pairs (`ja→en`, `ru→en`, `zh→en`) has 4 triplets (8 + 12).
- **Files (`manifest.files`, sha256):**
  - `documents.jsonl`: 40 rows, 1,383,431 B, `1b02db776988e58b6f0f213874db7e05cb0976c26e21082bf3c92ce834e333b1`
  - `anchors.jsonl`: 5 rows, 11,235 B, `b4bd1d5abc59a01392371c1eab9359632388f1de2f07027ddfeb9002848940a5`
  - `candidates.jsonl`: 956 rows, 67,394,175 B, `2107039598e07e3feb2911cf35c518a6666cf4e49368867c02526db6fbaf7c0a` (v1 was 67,394,029 B, `fd8c0033dbb6dda805c8d3809bba3d52f615a23d5afef3441de3d15c6aeb526a`)
  - `triplets.jsonl`: 140 rows, 15,438,150 B, `d3b3cc4e19a82913eaa1670c0c2a6a4304baabbf425d5522a90f7d077f1be884` (byte-identical to v1)
  - Other files: `manifest.json` 168,103 B (sha256 `851ae9a7ea7399a63341beb355dcce5fd4edefe18a20a047f2e99c182d79c2f6`), `usage.json` 17,967 B (`4ac72aebd24388d8e599a4af4110614fd9306d668e34c27eeb1b832ba8a607ff`), `failures.jsonl` 0 B, `REPORT.md` 17,557 B (`4538dec95057eac11865645e4d14d6a73db6b0bcf847a7058f2b9cb5db096dbf`), `LICENSE-DATA.md` 1,041 B (unchanged), `reader.html` 840,229 B (`420eefc0f6aa802e812167de83c3bda711d6c0e07d6dc891c3c202ca8083c303`).
- **Validation:** `scripts/validate_triplets.py` OK (plain and `uv run --env-file .env` secret scan) and `scripts/validate_dataset.py` OK (delegates to the triplet validator): 40 documents, 956 candidates, 140 triplets, all integrity checks passed.
- **Export:** `data/exports/triplets-8lang-5docs-v1.zip` — **23,280,351 B**, sha256 `135420f0c83b1cbf4219eec81b46e53877f6773d2acf2005ea62b7373fbc3359` (v1 export was 23,280,316 B, `d86d9d7bbb7f3a21b5a82a0bad4cb7612e8e059142eb61693e168289de54fd89`); sidecar `triplets-8lang-5docs-v1.zip.sha256` matches; all 10 zip entries verified byte-identical to the dataset folder. Existing datasets/exports (`anchored-en-cs-de-v1`, `wiki-5docs-en2is-v1`, `wiki-5docs-en2is-v1-replay` and their zips/sidecars) are unchanged (hashes identical).
- **Tests / lint:** current suite **83 passed** = 60 pre-existing + 11 in `tests/test_triplets.py` + 12 in `tests/test_triplet_eval.py` (Phase 2 evaluation + judged-pairs export); ruff clean on all touched files (`synth_mqm/triplets.py`, `synth_mqm/wikipages.py`, `synth_mqm/cli.py`, `synth_mqm/improve.py`, `synth_mqm/perturb.py`, `synth_mqm/anchored.py`, `synth_mqm/evaluate.py`, `synth_mqm/evaluate_triplets.py`, `scripts/validate_triplets.py`, `scripts/validate_dataset.py`, `scripts/export_dataset.py`, `scripts/evaluate_triplets.py`, `scripts/evaluate_datasets.py`, `scripts/export_judged_pairs.py`, `tests/test_triplets.py`, `tests/test_triplet_eval.py`).

## 5. Label trust and scoring conventions

| label_status | rows | meaning |
|---|---|---|
| `anchor_reference` | English `human` rows | assumed-clean English anchor article; used only as the source for BETTER improvements of other languages; never improved; **no constructed gold MQM score** (`errors: []`, `scores: null`) |
| `clean_seed_assumed` | non-English `human` rows | human Wikipedia article revision: assumed-clean seed/positive for the `human` tier; **no constructed gold MQM score** (`errors: []`, `scores: null`; residual errors may exist — evaluation found background errors in every language) |
| `agent_claimed_improvement` | non-English `better` rows | LLM minimal-edit improvement against the English anchor; claimed, not audited; **no constructed gold MQM score** (`errors: []`, `scores: null`) |
| `gold_by_construction` | `perturbed` rows only | deterministic perturbation (negatives only); MQM type/severity/span/weight/scores fixed by construction |

Gold MQM annotations/scores exist **only on perturbed negatives** (`candidates.jsonl` `perturbed` rows and `triplets.jsonl` `gold_negative`). Positives (`human`/`better`, including the English anchor reference) carry `annotations.errors: []` and `annotations.scores: null`; there is **no `gold_positive` field** anywhere (validator-enforced). Gold scores use WMT-style weights from `scoring.py` (critical 25, major 5, minor 1, minor fluency/punctuation 0.1); `words` for length normalisation is `word_count` (CJK characters counted individually). Perturbed negative rows store `scores = score_errors([err], words)`; positive rows store `scores = null` and are evaluated blind in §7, never treated as gold.

## 6. Limitations and caveats (Phase 1)

- Human translations are **current Wikipedia article revisions** (plain-text extracts at build time), not CX raw-MT pairs; revisions can change later, so attribution uses revision ids + timestamps recorded in `documents.jsonl`/`manifest.json`/`triplets.jsonl`.
- The chosen 5 articles include two short stub cells (Timothy Snyder/pt 107 words; Marginal cost/ru 159 words) and several long articles (up to Poetry/ja 25,239 CJK units; Everest/pt 95,105 chars). See §2.1.
- `clean_seed_assumed` human translations are not guaranteed error-free; Phase 2 measures their quality with the blind MQM judge (and compares them with BETTER). Positives are therefore **not assigned constructed gold MQM scores** (`annotations.scores: null`, `errors: []`); only perturbed negatives carry gold MQM annotations/scores.
- BETTER rows are single-model claimed improvements (same-model judge in Phase 2 ⇒ self-preference risk); no human audit. 5 of the 35 accepted BETTER rows claimed 0 edits (candidate text identical to the human translation: `en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`), so human-vs-BETTER comparison is a tie by construction for those docs; `en:timothy-snyder:pt` was accepted at char similarity 0.7518 (just above the 0.75 rewrite guard) on a 107-word stub.
- Negative pool has 1 deterministic error per row (by construction); `untranslated_insert` is excluded; CJK/Russian op availability differs (see §3 and manifest negatives).
- Plain-text extracts include section headings, formulas flattened to text, and occasional list remnants; perturbation prose filters skip citation/template/non-prose sentences.
- Dataset is large on disk (candidate and triplet rows embed full document texts: `candidates.jsonl` 67.4 MB, `triplets.jsonl` 15.4 MB, export 23.3 MB); `reader.html` shows excerpts and full data lives in the JSONL files. The live build took ≈18 min wall time mostly because edit validation/difflib runs on the very long articles (twice per accepted response: backend validator + post-processing); API latency itself was seconds to a few minutes per request.

## 7. Phase 2 — blind MQM-judge evaluation (complete)

### 7.1 Setup, blindness, scoring, dedupe and cache

Implementation: `synth_mqm/evaluate_triplets.py` (metrics, paired comparisons, dedupe, guarded concurrent judge runner, markdown renderer) + CLI `scripts/evaluate_triplets.py`; `synth_mqm/evaluate.py` was extended with the six new language names in `LANG_NAMES` and CJK-aware word counts in `score_judge_errors` (`perturb.word_count`; identical to `len(split())` for non-CJK text). Existing evaluator (`scripts/evaluate_datasets.py`) auto-detects triplet datasets and refuses them with a pointer to `scripts/evaluate_triplets.py` (its outputs under `data/evaluations/` are unchanged).

- **Judge prompt:** unchanged `judge-v1` system prompt (`build_judge_system_prompt`, sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`, recorded in `summary.json`), error-first JSON schema `mqm_judge` (`errors[{type, severity, span_text, note}]`), validator `validate_judge_payload`.
- **Blindness:** every prompt is `build_judge_user_prompt(source_text, target_text, source_lang, target_lang)` — only language names (English/French/German/Portuguese/Spanish/Chinese/Japanese/Russian) and the SOURCE/TARGET texts. No triplet id, anchor id, source role, positive tier, negative op, gold error/score, record id or candidate kind is passed. (The words `gold`/`triplet` can occur inside article prose — e.g. gold on Mount Everest — but no metadata fields are in the prompts; unit tests assert blindness on metadata distinct from text.)
- **Scoring:** scores are derived algorithmically from returned judge errors with `score_judge_errors` / `score_errors` (critical 25, major 5, minor 1, minor fluency/punctuation 0.1; model-supplied scores are never trusted). `words` = CJK-aware `word_count`.
- **Inputs judged:** for each of the 140 triplets, SOURCE=`source_text` vs TARGET=`positive_text` and vs TARGET=`negative_text` (280 occurrences); plus direct human-vs-BETTER: for each of the 35 non-English docs with a `better` row, SOURCE=English anchor text vs TARGET=human text and vs TARGET=better text (70 occurrences). Total **350 occurrences**.
- **Dedupe / cache:** keyed by `judge_input_key(source_lang, target_lang, source_text, target_text)` across triplets and direct inputs → **263 unique judge inputs**, **87 duplicates collapsed** (78 within triplets: positive targets reused across the 2 negatives/roles per combo; 5 within direct: the 5 zero-edit identical human/better pairs; 4 unique inputs shared between triplet and direct: the English-anchor→target positives of the `en→ru` and `en→zh` pairs, which equal the direct human/better inputs). Unique triplet inputs 202 (64 positives, 138 negatives); unique direct inputs 65. Persistent content cache `data/cache/judge/` via `OpenAIJSONBackend`; csv/http calls run with sync `--backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --max-output-tokens 4096 --max-attempts 2` (no Batch API).
- **Guards:** `--max-cost-usd 2.0` (stop submitting if live spend exceeds cap) and `--max-consecutive-failures 5`; unexecuted inputs would be recorded as failures (never silently dropped). Neither triggered (live cost $0.7227, 0 failures, 0 context-length/validation errors).
- **Command:**

```powershell
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
```

### 7.2 Usage, dedupe and cost (live run `2026-12-17T21:28:59Z`, ~5.8 min; 0 failures)

| metric | value |
|---|---:|
| judge occurrences (triplet pos 140 + triplet neg 140 + direct human 35 + direct better 35) | 350 |
| unique judge inputs | 263 |
| duplicates collapsed | 87 |
| unique triplet inputs / positive / negative | 202 / 64 / 138 |
| unique direct inputs | 65 |
| shared between triplet and direct | 4 |
| direct identical-text pairs (0-edit BETTER) | 5 |
| live judge calls: accepted / failed / cached hits | 263 / 0 / 0 |
| input tokens (cache-write tokens) | 4,863,782 (4,862,993) |
| output tokens (reasoning tokens) | 229,572 (133,496) |
| total tokens | 5,093,354 |
| **cost USD** (`cost_complete: true`) | **0.72273914** |
| ledger (`judge_calls.jsonl`) | 263 billed calls, same tokens/cost |
| failures (context-length / validation / transport) | 0 |

Budget guard: live cost $0.72273914 of $2.00 cap; stopped=false; 263/263 executed keys. **Cached rerun** (`--out-dir data\evaluations\triplets-8lang-5docs-v1-cached-rerun`, same cache): **263/263 cached hits, 0 tokens, cost $0.00000000, 4.17 s**; all metrics/scores identical (raw result files differ only in the per-call `cached` provenance flag and the rerun `usage.json` reflecting the cached run). Live run artifacts are in `data/evaluations/triplets-8lang-5docs-v1/`; the cumulative ledger of that output dir is the 263 billed calls above. The previous evaluation's global `data/evaluations/judge_calls.jsonl` / summary files are untouched.

### 7.3 Triplet evaluation (SOURCE vs positive / SOURCE vs negative; 140 triplets, all judged)

Definitions: positive wins if `positive_penalty < negative_penalty`; tie if equal; positive worse if `positive_penalty > negative_penalty`. `margin = negative_penalty − positive_penalty` (higher = positive better). Positive/negative penalties are document-level weighted error sums from the blind judge.

**Overall**

| metric | value |
|---|---:|
| triplets / judged / failed | 140 / 140 / 0 |
| positive wins / ties / positive worse | 75 / 13 / 52 |
| positive win rate % / tie % / positive worse % | 53.57 / 9.29 / 37.14 |
| mean positive penalty / median | 29.6286 / 25.0 |
| mean negative penalty / median | 33.2729 / 27.0 |
| mean margin / median margin | 3.6443 / 2.0 |
| mean positive errors / mean negative errors | 5.7429 / 6.4286 |
| positive flagged % (clean FPR) | 100.0 |
| negative gold detection rate % (flagged ≥1 error) | 100.0 |

Penalty ranges (linear-interpolated percentiles, `(n−1)·q`): positives 6.0–125.0 (p25 18.0, median 25.0, p75 36.0); negatives 5.0–156.0 (p25 20.75, median 27.0, p75 41.0). Judge errors across triplet pairs: `accuracy/addition` 808, `accuracy/omission` 455, `accuracy/mistranslation` 415, `fluency/grammar` 12, `fluency/inconsistency` 5, `fluency/spelling` 5, `terminology/inappropriate for context` 2, `fluency/punctuation` 2; severities: positives major 716 / critical 20 / minor 68, negatives major 808 / critical 22 / minor 70. Output is varied (not constant), but the judge always reports at least one error in both positives and negatives, so flag-level detection/FPR are saturated at 100%.

**By source role**

| source_role | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anchor | 8 | 4 | 50.00 | 2 | 2 | 31.25 | 35.12 | 3.88 | 1.00 | 7.25 | 7.62 | 100.00 | 100.00 |
| human | 66 | 34 | 51.52 | 6 | 26 | 30.39 | 32.83 | 2.44 | 1.00 | 5.91 | 6.23 | 100.00 | 100.00 |
| better | 66 | 37 | 56.06 | 5 | 24 | 28.67 | 33.49 | 4.82 | 2.00 | 5.39 | 6.48 | 100.00 | 100.00 |

**By positive tier**

| positive_tier | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| human | 76 | 47 | 61.84 | 6 | 23 | 27.08 | 33.25 | 6.17 | 5.00 | 5.08 | 6.42 | 100.00 | 100.00 |
| better | 64 | 28 | 43.75 | 7 | 29 | 32.66 | 33.30 | 0.64 | 0.00 | 6.53 | 6.44 | 100.00 | 100.00 |

**By source role × positive tier**

| source_role | positive_tier | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anchor | human | 4 | 2 | 50.00 | 1 | 1 | 33.00 | 39.25 | 6.25 | 5.50 |
| anchor | better | 4 | 2 | 50.00 | 1 | 1 | 29.50 | 31.00 | 1.50 | 1.00 |
| human | human | 36 | 23 | 63.89 | 2 | 11 | 24.33 | 31.08 | 6.75 | 5.00 |
| human | better | 30 | 11 | 36.67 | 4 | 15 | 37.67 | 34.93 | −2.73 | −0.50 |
| better | human | 36 | 22 | 61.11 | 3 | 11 | 29.17 | 34.75 | 5.59 | 4.50 |
| better | better | 30 | 15 | 50.00 | 2 | 13 | 28.07 | 31.97 | 3.90 | 1.00 |

**By direction** (`en->non_en` 8; `non_en->en` 12; `non_en->non_en` 120)

| direction | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| en->non_en | 8 | 4 | 50.00 | 2 | 2 | 31.25 | 35.12 | 3.88 | 1.00 | 7.25 | 7.62 |
| non_en->en | 12 | 10 | 83.33 | 0 | 2 | 24.33 | 45.33 | 21.00 | 12.00 | 5.00 | 9.00 |
| non_en->non_en | 120 | 61 | 50.83 | 11 | 48 | 30.05 | 31.94 | 1.89 | 1.00 | 5.72 | 6.09 |

By positive tier × direction: `human` en->non_en 4 rows 2 wins (50%), non_en->en 12 rows 10 wins (83.33%, margin 21.00), non_en->non_en 60 rows 35 wins (58.33%, margin 3.20); `better` en->non_en 4 rows 2 wins (50%, margin 1.50), non_en->non_en 60 rows 26 wins (43.33%, margin 0.59).

**By negative op**

| negative_op | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| case_error | 9 | 3 | 33.33 | 1 | 5 | 33.33 | 24.68 | −8.66 | −15.00 |
| char_typo | 6 | 3 | 50.00 | 0 | 3 | 20.83 | 24.83 | 4.00 | −1.00 |
| ne_swap | 17 | 10 | 58.82 | 1 | 6 | 30.00 | 36.36 | 6.36 | 5.00 |
| num_swap | 11 | 8 | 72.73 | 0 | 3 | 28.18 | 29.64 | 1.45 | 4.00 |
| parenthetical_delete | 10 | 5 | 50.00 | 2 | 3 | 26.40 | 37.20 | 10.80 | 10.00 |
| punct_delete | 6 | 1 | 16.67 | 1 | 4 | 48.33 | 32.00 | −16.33 | −17.00 |
| sentence_delete | 15 | 8 | 53.33 | 2 | 5 | 27.53 | 30.87 | 3.33 | 3.00 |
| sentence_duplicate | 13 | 9 | 69.23 | 0 | 4 | 29.77 | 31.54 | 1.77 | 5.00 |
| sentence_truncate | 7 | 4 | 57.14 | 0 | 3 | 21.14 | 42.43 | 21.29 | 2.00 |
| span_repeat | 11 | 5 | 45.45 | 2 | 4 | 23.09 | 25.91 | 2.82 | 0.00 |
| unrelated_insert | 10 | 4 | 40.00 | 0 | 6 | 42.50 | 38.20 | −4.30 | −4.50 |
| word_drop | 14 | 9 | 64.29 | 3 | 2 | 26.00 | 33.21 | 7.21 | 4.50 |
| word_swap | 11 | 6 | 54.55 | 1 | 4 | 32.55 | 43.36 | 10.82 | 5.00 |

**By source language**

| source_lang | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| de | 16 | 6 | 37.50 | 0 | 10 | 32.13 | 28.38 | −3.75 | −8.00 |
| en | 8 | 4 | 50.00 | 2 | 2 | 31.25 | 35.12 | 3.88 | 1.00 |
| es | 16 | 4 | 25.00 | 3 | 9 | 40.13 | 33.56 | −6.56 | −6.00 |
| fr | 24 | 12 | 50.00 | 1 | 11 | 24.75 | 31.55 | 6.80 | 0.50 |
| ja | 12 | 9 | 75.00 | 1 | 2 | 21.00 | 40.42 | 19.42 | 14.50 |
| pt | 24 | 15 | 62.50 | 1 | 8 | 36.25 | 36.88 | 0.62 | 4.00 |
| ru | 20 | 14 | 70.00 | 1 | 5 | 22.80 | 29.91 | 7.11 | 5.00 |
| zh | 20 | 11 | 55.00 | 4 | 5 | 28.50 | 33.05 | 4.55 | 5.00 |

**By target language**

| target_lang | n | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| de | 16 | 4 | 25.00 | 3 | 9 | 36.75 | 29.56 | −7.19 | −8.50 |
| en | 12 | 10 | 83.33 | 0 | 2 | 24.33 | 45.33 | 21.00 | 12.00 |
| es | 24 | 17 | 70.83 | 2 | 5 | 37.00 | 50.63 | 13.63 | 7.50 |
| fr | 24 | 11 | 45.83 | 1 | 12 | 29.33 | 24.92 | −4.42 | −1.50 |
| ja | 16 | 9 | 56.25 | 4 | 3 | 21.00 | 26.50 | 5.50 | 3.50 |
| pt | 16 | 9 | 56.25 | 0 | 7 | 20.63 | 23.69 | 3.06 | 1.50 |
| ru | 12 | 8 | 66.67 | 2 | 2 | 24.00 | 31.25 | 7.25 | 5.00 |
| zh | 20 | 7 | 35.00 | 1 | 12 | 36.10 | 32.50 | −3.60 | −4.50 |

**By anchor** (28 triplets each): `en:marginal-cost` 16 wins (57.14%), mean margin 4.93; `en:timothy-snyder` 15 (53.57%), 1.46; `en:mount-everest` 18 (64.29%), 10.75; `en:poetry` 11 (39.29%, 7 ties), 0.89; `en:vaccine` 15 (53.57%), 0.18. The full 20-pair table is in `summary.json` (`triplets.by_pair`) and `summary_tables.md`.

### 7.4 Source-role comparison: human translation vs BETTER as non-English source

Matched triplet combos share anchor, ordered pair `s→t`, positive tier and **negative record id** (same positive and negative target texts); only the SOURCE text differs (human translation vs BETTER translation of the same source article). `margin = negative penalty − positive penalty`; `diff = better-source margin − human-source margin` (positive → BETTER source gives a larger margin). Anchor-source rows are excluded (8).

Coverage caveat: because negative selection is seeded per source role (`…:{role}:{tier}`), the two roles usually pick different negative ops; only **10 matched pair-groups** exist (56 human-only rows and 56 better-only rows remain unmatched, plus 8 anchor rows). Paired results are therefore low-powered; the unpaired aggregates over all 66 vs 66 rows are shown in §7.3.

| scope | n_pairs | human_src_win% | better_src_win% | both_win | human_only_win | better_only_win | neither_win | mean_margin_human_src | mean_margin_better_src | mean_diff_better−human | median_diff | better_margin_higher | human_margin_higher | equal_margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 10 | 40.00 | 40.00 | 3 | 1 | 1 | 5 | −6.90 | −1.10 | 5.80 | 0.00 | 3 | 4 | 3 |
| src=de | 3 | 0.00 | 33.33 | 0 | 0 | 1 | 2 | −19.67 | −5.00 | 14.67 | 0.00 | 1 | 0 | 2 |
| src=es | 2 | 0.00 | 0.00 | 0 | 0 | 0 | 2 | −15.00 | −5.50 | 9.50 | 9.50 | 1 | 1 | 0 |
| src=pt | 1 | 100.00 | 100.00 | 1 | 0 | 0 | 0 | 20.00 | 3.00 | −17.00 | −17.00 | 0 | 1 | 0 |
| src=ru | 3 | 100.00 | 66.67 | 2 | 1 | 0 | 0 | 6.67 | 10.67 | 4.00 | −5.00 | 1 | 2 | 0 |
| src=zh | 1 | 0.00 | 0.00 | 0 | 0 | 0 | 1 | −20.00 | −20.00 | 0.00 | 0.00 | 0 | 0 | 1 |

Mean positive penalty with human source 38.30 vs better source 24.10; negative penalty 31.40 vs 23.00. Overall on the 10 matched pairs: better-source margin is higher on average (+5.8) but win rate is identical (40% each), and the direction is mixed (3 better / 4 human / 3 equal). **No source language shows a significantly better win rate with BETTER source in this small paired sample.** Combined with the unpaired aggregates (human-source 51.52% wins / margin 2.44; better-source 56.06% wins / margin 4.82), BETTER as source gives at most a **small, mixed edge in margin**, not a clear improvement in positive-vs-negative separation.

### 7.5 Direct human-vs-BETTER quality comparison (SOURCE = English anchor; 35 docs, all judged)

For every anchor × non-English language with a `better` row (5 × 7 = 35), the judge compares the English anchor article against the human translation and against the BETTER translation, blind. `delta = better penalty − human penalty` (negative = BETTER judged better; 0 = tie; positive = human judged better).

**Overall**

| metric | value |
|---|---:|
| docs / judged / failed | 35 / 35 / 0 |
| mean human penalty / median | 31.8029 / 28.0 |
| mean BETTER penalty / median | 27.8886 / 25.0 |
| mean delta (better − human) / median delta | −3.9143 / −5.0 |
| BETTER wins / ties / losses | 18 / 6 / 11 |
| BETTER win rate % / tie % / loss % | 51.43 / 17.14 / 31.43 |
| mean human errors / mean BETTER errors | 6.4571 / 5.7429 |
| human flagged % / BETTER flagged % | 100.0 / 100.0 |
| identical-text pairs (0-edit BETTER) | 5 (all 5 ties) |
| non-identical pairs: wins / ties / losses | 30: 18 / 1 / 11 (mean delta −4.5667, median −8.5) |

**By language** (all 5 docs per language; `identical` = zero-edit identical-text docs, always ties)

| lang | n | mean human pen | median human | mean better pen | median better | mean delta | median delta | better wins | ties | losses | better win% | identical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fr | 5 | 23.00 | 16.0 | 25.00 | 25.0 | +2.00 | +1.0 | 1 | 1 | 3 | 20.00 | 1 |
| de | 5 | 28.20 | 25.0 | 30.20 | 26.0 | +2.00 | 0.0 | 1 | 3 | 1 | 20.00 | 3 |
| pt | 5 | 42.42 | 25.1 | 23.22 | 16.0 | −19.20 | −9.1 | 4 | 0 | 1 | 80.00 | 0 |
| es | 5 | 26.60 | 24.0 | 31.00 | 32.0 | +4.40 | 0.0 | 2 | 1 | 2 | 40.00 | 1 |
| zh | 5 | 35.60 | 36.0 | 34.20 | 20.0 | −1.40 | −5.0 | 3 | 0 | 2 | 60.00 | 0 |
| ja | 5 | 32.60 | 31.0 | 23.60 | 17.0 | −9.00 | −12.0 | 4 | 0 | 1 | 80.00 | 0 |
| ru | 5 | 34.20 | 30.0 | 28.00 | 30.0 | −6.20 | −5.0 | 3 | 1 | 1 | 60.00 | 0 |

Non-identical docs only (`n` = 30): fr n=4 (1 win / 0 tie / 3 losses, mean delta +2.5), de n=2 (1/0/1, +5.0), pt n=5 (4/0/1, −19.2), es n=4 (2/0/2, +5.5), zh n=5 (3/0/2, −1.4), ja n=5 (4/0/1, −9.0), ru n=5 (3/1/1, −6.2).

**By anchor** (7 non-English docs each)

| anchor_id | n | mean human pen | mean better pen | mean delta | median delta | better wins | ties | losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| en:marginal-cost | 7 | 26.00 | 24.87 | −1.13 | 0.00 | 2 | 2 | 3 |
| en:timothy-snyder | 7 | 26.71 | 16.00 | −10.71 | −14.00 | 6 | 1 | 0 |
| en:mount-everest | 7 | 20.00 | 25.57 | +5.57 | +9.00 | 3 | 0 | 4 |
| en:poetry | 7 | 33.44 | 35.71 | +2.27 | 0.00 | 2 | 2 | 3 |
| en:vaccine | 7 | 52.86 | 37.29 | −15.57 | −15.00 | 5 | 1 | 1 |

Ties (6): the five zero-edit identical docs (`en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`) plus one non-identical tie (`en:marginal-cost:ru`, 16.0 vs 16.0). This confirms the dedupe/identical-text sanity check.

### 7.6 Judge vs construction gold on perturbed negatives, and positive clean FPR

Negatives are gold-by-construction with one deterministic error each (gold weights: 0.1 `punct_delete`; 1.0 `char_typo`/`case_error`/`word_swap`; 5.0 other major ops; 25.0 `unrelated_insert`). Judge scores are compared on the 140 negative judgments (occurrences; unique negative inputs 138).

**Overall**

| metric | value |
|---|---:|
| n gold-error negatives / judge flagged | 140 / 140 |
| detection rate % (flagged ≥1 error) / penalty > 0 | 100.0 / 100.0 |
| Spearman(gold penalty, judge penalty) | 0.0909 |
| mean gold penalty / median | 5.4757 / 5.0 |
| mean judge penalty / median | 33.2729 / 27.0 |
| mean delta judge − gold / ratio | 27.7972 / 6.0765× |
| mean judge errors / mean gold errors | 6.4286 / 1.0 |
| severity exact agreement % / within one level % | 65.71 / 96.43 |

**By negative op** (Spearman is `null` within every op because the gold penalty is constant per op — same severity/weight — so the judge score ordering within an op cannot correlate with a constant)

| negative_op | n | flagged | detection% | mean gold pen | mean judge pen | mean judge errors | severity exact% | within 1 level% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| case_error | 9 | 9 | 100.0 | 1.0 | 24.68 | 4.33 | 0.00 | 77.78 |
| char_typo | 6 | 6 | 100.0 | 1.0 | 24.83 | 6.17 | 0.00 | 100.00 |
| ne_swap | 17 | 17 | 100.0 | 5.0 | 36.36 | 7.47 | 94.12 | 100.00 |
| num_swap | 11 | 11 | 100.0 | 5.0 | 29.64 | 6.00 | 90.91 | 100.00 |
| parenthetical_delete | 10 | 10 | 100.0 | 5.0 | 37.20 | 6.40 | 80.00 | 100.00 |
| punct_delete | 6 | 6 | 100.0 | 0.1 | 32.00 | 5.33 | 0.00 | 83.33 |
| sentence_delete | 15 | 15 | 100.0 | 5.0 | 30.87 | 6.33 | 100.00 | 100.00 |
| sentence_duplicate | 13 | 13 | 100.0 | 5.0 | 31.54 | 5.69 | 84.62 | 100.00 |
| sentence_truncate | 7 | 7 | 100.0 | 5.0 | 42.43 | 9.29 | 100.00 | 100.00 |
| span_repeat | 11 | 11 | 100.0 | 5.0 | 25.91 | 4.45 | 81.82 | 100.00 |
| unrelated_insert | 10 | 10 | 100.0 | 25.0 | 38.20 | 6.60 | 30.00 | 100.00 |
| word_drop | 14 | 14 | 100.0 | 5.0 | 33.21 | 6.64 | 92.86 | 100.00 |
| word_swap | 11 | 11 | 100.0 | 1.0 | 43.36 | 8.45 | 0.00 | 81.82 |

**By target language** (detection 100% in all; FPR/flagged 100% in all)

| target_lang | n | Spearman(gold, judge) | mean gold pen | mean judge pen | severity exact% | within 1 level% |
|---|---:|---:|---:|---:|---:|---:|
| de | 16 | 0.2307 | 6.00 | 29.56 | 37.50 | 81.25 |
| en | 12 | −0.1672 | 7.67 | 45.33 | 75.00 | 100.00 |
| es | 24 | −0.0809 | 6.13 | 50.63 | 83.33 | 100.00 |
| fr | 24 | −0.0118 | 4.59 | 24.92 | 66.67 | 95.83 |
| ja | 16 | 0.1712 | 5.44 | 26.50 | 75.00 | 100.00 |
| pt | 16 | 0.2135 | 3.69 | 23.69 | 68.75 | 100.00 |
| ru | 12 | 0.3581 | 4.33 | 31.25 | 41.67 | 91.67 |
| zh | 20 | −0.3268 | 6.16 | 32.50 | 65.00 | 100.00 |

**Positive clean FPR (positives are assumed clean seeds / claimed improvements):** 140/140 flagged (**100%**); by positive tier: `human` 76/76 (100%), mean penalty 27.08, mean errors 5.08; `better` 64/64 (100%), mean penalty 32.66, mean errors 6.53. This reproduces the Phase-1 evaluator finding: whole-document `judge-v1` finds genuine remaining issues in Wikipedia human translations (and claimed improvements), so raw judge penalty on clean positives is large (mean ~27–33) and flag-level FPR cannot discriminate positives from perturbed negatives. Judge–gold penalty correlation is weak (Spearman +0.09 overall; non-monotonic within ops because gold weight is constant per op); the judge mostly over-estimates penalties relative to construction gold (~6×) and tends to rate minor-gold ops (`case_error`, `char_typo`, `punct_delete`, `word_swap`) as major.

### 7.7 Findings — direct answers

1. **Do positives beat perturbed negatives on the blind MQM judge?** *Weakly on average, not reliably.* Positive wins 75/140 = **53.57%** (ties 13, positive worse 52 = 37.14%); mean penalty 29.63 vs 33.27 (mean margin +3.64, median +2.0); mean errors 5.74 vs 6.43. Every positive and every negative is flagged (100% / 100%). Separation is strongest for `num_swap` (72.73% wins), `sentence_duplicate` (69.23%), `word_drop` (64.29%), `ne_swap` (58.82%), and for `non_en->en` triplets (83.33%, margin +21.0); it is negative for `punct_delete` (16.67%, margin −16.33), `case_error` (33.33%), `unrelated_insert` (40%) and `span_repeat` (45.45%). Why: the judge reports baseline errors on every clean positive, so a single small deterministic perturbation often does not raise total penalty above the positive's baseline (the same phenomenon seen for `cx_pe`/`perturbed` in the Phase-1 evaluation).
2. **Is the BETTER translation better than the human translation (direct quality vs the English anchor)?** *On average yes, but only modestly and not uniformly.* Across 35 non-English docs: mean penalty **27.89 (BETTER) vs 31.80 (human)**, paired mean delta **−3.91** (median −5.0), **18 wins / 6 ties / 11 losses**. The 6 ties include the 5 zero-edit identical docs; among the 30 edited docs: **18 wins / 1 tie / 11 losses**, mean delta −4.57. By language BETTER wins on average in **pt** (80% wins, delta −19.2), **ja** (80%, −9.0), **ru** (60%, −6.2), **zh** (60%, −1.4), but is judged *worse* on average in **fr** (20% wins, +2.0), **de** (20% wins, +2.0, 3 ties), **es** (40% wins, +4.4). By anchor it helps most on **Timothy Snyder** (−10.71, 6 wins / 1 tie / 0 losses) and **Vaccine** (−15.57, 5/1/1), is slightly positive on **Marginal cost** (−1.13), and slightly negative on **Poetry** (+2.27) and **Mount Everest** (+5.57). Both human and BETTER are flagged 100% (mean errors 6.46 vs 5.74).
3. **Does BETTER work better as the non-English source (vs human translation as source)?** *Slight edge in margin, no clear win-rate advantage.* Unpaired aggregates: better-source triplets 56.06% wins / mean margin +4.82 vs human-source 51.52% / +2.44. Paired matched combos (same positive/negative targets, only SOURCE differs; n=10): win rate 40% for both; mean margin −1.10 (better source) vs −6.90 (human source), mean diff **+5.8** (better-source higher in 3 pairs, human-source higher in 4, equal in 3); positive penalty 24.10 vs 38.30, negative penalty 23.00 vs 31.40. Verdict: **weak/mixed evidence** that using BETTER as source yields larger, cleaner margins (mostly through lower judged penalty on the positive target); it does not reliably increase triplet win rate, and the paired sample is small.
4. **Does BETTER work better as the positive tier (vs human translation as positive)?** *No in this triplet design.* Human positives: 76 rows, 61.84% wins, mean margin +6.17, mean penalty 27.08. Better positives: 64 rows, 43.75% wins, mean margin +0.64, mean penalty 32.66. In the paired role×tier cell `human source → better positive` the margin is negative (−2.73; 11 wins, 15 worse), whereas `human source → human positive` is +6.75 (63.89% wins). Note the judge score of the same target text depends on the source used (e.g. human positives judged against better sources average 29.17 vs 24.33 against human sources), so BETTER positives are penalized more when the source is a human translation.
5. **Judge vs gold:** detection of "some error" is 100% on negatives and 100% on positives (saturated; FPR 100%), so the useful signal is penalty magnitude only. Overall Spearman(gold, judge) = **+0.0909**; by language ranges −0.33 (zh) to +0.36 (ru); severity exact agreement 65.71%, within one level 96.43%. The judge finds and describes errors in all rows, detects semantic perturbations with high severity agreement (`sentence_delete`/`sentence_truncate` 100%, `ne_swap` 94.12%, `word_drop` 92.86%, `num_swap` 90.91%), and over-rates minor-gold ops.

### 7.8 Phase 2 limitations

- Single judge pass per input (no repeated sampling/aggregation); reasoning setting fixed (`low`).
- Same-model judge risk: `gpt-6-luna` judges BETTER rows generated by `gpt-6-luna` (self-preference/self-consistency bias possible); no human audit.
- Whole-document judging on very long articles (up to 184,543 prompt chars for an Everest doc): localized perturbations can be diluted by many baseline errors; no segment alignment or sentence-level FSP loop.
- Human translations are current Wikipedia plain-text revisions (not CX raw-MT pairs), assumed clean seeds; the judge finds real residual errors in them, so positives are not error-free.
- Construction-gold negatives carry one deterministic error each; gold weight is constant within an op, so per-op penalty Spearman is undefined and overall correlation mixes ops/severities.
- CJK length normalisation counts CJK characters individually (`word_count`); raw additive penalty totals are not length-normalised in the main comparisons.
- 5 accepted BETTER docs claimed 0 edits (identical text → direct ties, deduped to one judge call each); `en:timothy-snyder:pt` BETTER was accepted at char similarity 0.7518.
- Paired source-role comparison covers only 10 matched combo groups because per-role seeding usually selects different negative ops; most source-role evidence is unpaired.
- Triplet rows are aggregated as independent samples even when they reuse sources/targets/positives (positive targets are reused across the 2 negatives per combo); the paired source-role comparison controls for anchor, language pair, positive tier and negative record.
- Judge scores are deterministic functions of reported errors, but error type/severity/span assignment is model-judged; scores of the same target vary with the SOURCE text used.
- Per-row provenance refers to the unique deduplicated judge call; usage/cost counts each unique call once.

### 7.9 Evaluation artifacts and hashes

Location: `data/evaluations/triplets-8lang-5docs-v1/` (git-ignored); cached rerun check: `data/evaluations/triplets-8lang-5docs-v1-cached-rerun/`.

| file | rows / bytes | sha256 |
|---|---:|---|
| `summary.json` | 101,380 B | `d1e4e8088a78f2f6657ef9365b4561e61718d5634123bd092964e62b27d1cfae` |
| `usage.json` | 2,354 B | `f664892f95389ae95737210be3a368528b721389b97a739b2be7b8e6cb951225` |
| `summary_tables.md` | 19,372 B | `0b9e1c377f7a50052fc1095312ccbeaecb7310e7e2f2f199ff531ed4614a0ba5` |
| `results/triplets.jsonl` | 140 rows / 1,012,609 B | `ef0cf661bc5abbd1d1ada11f155eed40e4c381d98d9831f6baf3142135e580df` |
| `results/direct_human_vs_better.jsonl` | 35 rows / 219,024 B | `45c58d7ffd09a252d45e448c0a0fad856171d3c71133bbee8cefa2ec4c3d2c20` |
| `judge_calls.jsonl` | 263 ledger entries / 161,691 B | `fbb39296b6dd52e320ec497320239cee160b274393b47eeb469fea9a1f1394ce` |

Raw result rows include per-judgment `judge_errors`, derived `judge_score`, gold fields (negatives), outcome/margin and provenance (provider/model/cached/attempts/usage/cost) for each judge key. Evaluation code/tests are committed (see §8); data/evaluation artifacts remain git-ignored.

### 7.10 Joined pair-level export (`judged_pairs.jsonl`) and HF staging bundle

Added `synth_mqm/evaluate_triplets.py:build_judged_pairs` / `write_judged_pairs` + CLI `scripts/export_judged_pairs.py` (offline; does **not** re-run the judge) to join the rebuilt dataset with the existing evaluation artifacts:

```powershell
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 `
  --evaluation data\evaluations\triplets-8lang-5docs-v1 `
  --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl
```

- **Consistency guarantees:** every occurrence is re-keyed from dataset texts with `judge_input_key(source_lang, target_lang, source_text, target_text)` and must equal its evaluation result's judge key (stale/mismatched evaluation → error); referenced candidate records must exist with matching text/lang; unjudged/failed occurrences raise (never silently dropped); repeated judge keys must agree on score/errors/request_id; duplicate usage references raise.
- **Result:** 350 occurrences (140 triplet positive + 140 triplet negative + 35 direct human + 35 direct better) → **263 unique judged pairs** (87 duplicates collapsed), sorted by `judge_key`; **280 triplet usages + 70 direct usages**; 71 pairs have >1 usage (192×1, 61×2, 4×3, 6×4; max 4 usages/pair). Each row has `judge_key`, `judge_prompt_version` (`judge-v1`), `schema_version` (`1.0`), `source_lang`, `target_lang`, `source_text`, `target_text`, sorted unique `source_record_ids` / `candidate_record_ids`, sorted unique `usages` (`{"triplet_id","side"}` and/or `{"direct_anchor_id","target_lang","tier"}`; `target_lang` identifies the anchor×language direct doc), `judge_score`, normalized `judge_errors`, and `judge_provenance` (`request_id`, `provider`, `model`, `cached`, `attempts`, `cost_usd`, `usage`; prompts not embedded).
- **Artifact:** `data/exports/hf-triplets-8lang-5docs-v1/evaluation/judged_pairs.jsonl` — 263 rows, **20,782,942 B**, sha256 `a52f3ec9baba122e49cf3673b9de797550846f4fcd701e9243b2c854a60ab642`; independently re-verified against the rebuilt dataset and all 350 evaluation occurrences (0 mismatches; no `gold_positive` key in dataset JSON).
- **HF staging refreshed** (`data/exports/hf-triplets-8lang-5docs-v1/`, git-ignored; **not uploaded** — Supervisor will upload the new revision): root = rebuilt dataset files (`anchors.jsonl`, `candidates.jsonl`, `documents.jsonl`, `triplets.jsonl`, `manifest.json`, `usage.json`, `failures.jsonl`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html`), `EVALUATION.md` (copy of this report), `EVALUATION_TABLES.md` (copy of `summary_tables.md`), rewritten `README.md` (HF card: new hashes/sizes, `judged_pairs` config, no-gold-positive note, `evaluation/` description), and `evaluation/` containing `judged_pairs.jsonl`, `judged_triplets.jsonl` (copy of `results/triplets.jsonl`), `judged_direct_human_vs_better.jsonl` (copy of `results/direct_human_vs_better.jsonl`), `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl`. 20 files; staging secret scan (current `.env` key value, never printed) found no leaks; `validate_triplets.py` passes on the staging root.
- **Tests:** `tests/test_triplet_eval.py` adds 2 tests (judged-pairs dedupe/usages/fields/CLI determinism on the tiny replay fixture; rejection of stale judge keys, unjudged occurrences and changed dataset texts); suite total **83 passed**.
- **Documentation updates:** `README.md` triplet section/dataset paragraph (no gold score on positives, gold only on perturbed negatives, `judged_pairs` export, rebuilt hashes/export hash/cost, 83 tests) and staging `README.md`.

## 8. Reproduce

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm/triplets.py synth_mqm/wikipages.py synth_mqm/cli.py synth_mqm/improve.py synth_mqm/perturb.py synth_mqm/anchored.py synth_mqm/evaluate.py synth_mqm/evaluate_triplets.py scripts/validate_triplets.py scripts/validate_dataset.py scripts/export_dataset.py scripts/evaluate_triplets.py scripts/evaluate_datasets.py scripts/export_judged_pairs.py tests/test_triplets.py tests/test_triplet_eval.py
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
# cached rerun (0 new calls, $0; separate out-dir so the live usage/cost stays canonical)
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v1-cached-rerun --max-cost-usd 2.0
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v1 --evaluation data\evaluations\triplets-8lang-5docs-v1 --out data\exports\hf-triplets-8lang-5docs-v1\evaluation\judged_pairs.jsonl
```
