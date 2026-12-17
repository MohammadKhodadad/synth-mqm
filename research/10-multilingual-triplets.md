# 10 — Multilingual all-to-all triplets (8 languages) + MQM judge evaluation

**Status:** Phase 1 (pipeline, offline tests, live 5-document × 8-language dataset, validation, export) is complete.
**Phase 2** (blind MQM-judge evaluation of the triplets, judge-vs-gold analysis, human-vs-BETTER comparison) is pending and will complete §7 and the dataset section below.

Task record: `research/reviews/tasks/multilingual-triplets-8lang.md`. Dataset: `data/datasets/triplets-8lang-5docs-v1/`; export: `data/exports/triplets-8lang-5docs-v1.zip`.

## 1. Goal and design

The previous pipelines only translated **from English** (`en→target`). This task builds a **language-agnostic triplet pipeline** over eight languages

`["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]`

where **every language can be a triplet source or target** (ordered pairs `s→t`, `s≠t`), and the English anchor is used **only to generate BETTER translations for the other languages**:

| element | rule |
|---|---|
| candidate `human` | one row per anchor × language. English: the clean anchor article (`role="anchor"`, `label_status="anchor_reference"`). Non-English: the human Wikipedia translation (`role="human"`, `label_status="clean_seed_assumed"`). `scores = score_errors([], word_count(text))`. |
| candidate `better` | non-English languages **only**: LLM minimal-edit improvement of the human Wikipedia translation, generated **against the English anchor article** (`improve-v2` edit-only contract; `role="better"`, `label_status="agent_claimed_improvement"`, `annotations.scores=null`, edits + validation + provenance). **Never created for `en`** (enforced in code and in the validator; there is no English better row or English better base). |
| candidate `perturbed` | deterministic perturbation of a base row (`base_tier="human"` for all 8 languages, or `base_tier="better"` for non-English languages when a better row exists); `role="perturbed"`, `label_status="gold_by_construction"`, one exact gold MQM error + recomputed `score_errors`; `record_id="<anchor_id>:<lang>:<base_tier>:neg_<op>"`. |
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
- `tests/test_triplets.py` — 11 offline tests (config validation, sampling determinism/balance, CJK/Russian perturbations, mocked acquisition + cache reuse + substitution + 429 backoff, replay end-to-end with one rejected language, `--no-llm`, validator positive + 10 negative tamper cases, deterministic export).

Reference rows and BETTER:
- human row per anchor×language: `record_id="<anchor_id>:<lang>:human"`, `candidate_kind="human"`, `base_tier="human"`; en `role="anchor"` / `anchor_reference`; non-en `role="human"` / `clean_seed_assumed`; `annotations={"label_status", "errors": [], "scores": score_errors([], words)}` (consistent with existing clean rows).
- better row for each non-English anchor×language: request id `improve:en2<lang>:<document doc_id>:improve-v2` (same convention as the anchored pipeline); system/user prompts from `improve.py` with source = English anchor text, target = human Wikipedia translation; response validated with `validate_improve_payload` (unique verbatim originals, allowed categories/severities, paragraph breaks preserved, char similarity ≥ 0.75; no-op edits ignored and counted) and row built with `build_improved_row`; `default_text`/`base_text` = human translation; `annotations.scores = null` (BETTER is a claimed improvement, not gold); `provenance` carries provider (`improver`), model, request_id, cached flag, prompt_version `improve-v2`, improve_against `en`. Semantic/schema failures after retries are logged as rejected in `failures.jsonl` (with `lang`) and the doc simply gets no better row; triplets that would need that better source/positive are omitted (availability-filtered roles/tiers, combos recorded in `manifest.sampling`). English is skipped before any request is built.
- Execution: synchronous Chat Completions through the existing `OpenAIJSONBackend`/content cache `data/cache/llm` with `ThreadPoolExecutor` concurrency (`llm.concurrency=4`), **no Batch API**; usage/cost computed by the existing backend (`cost_complete`, price table date 2026-12-16). `--backend replay --replay-file` is supported for offline tests; `--no-llm` skips BETTER entirely.

Deterministic negative pool:
- Cross-document sentence/entity pools per language are built over the 5 anchor documents of that language (CJK-aware; same idea as the classic `build_pools`).
- For every base row and every configured op (in config order): `seed_key = "<seed>:<anchor_id>:<lang>:<base_tier>:neg:<op>"`; `apply_perturbation(base_text, op, random.Random(seed_key), ctx)` where `ctx = {source_text: English anchor text, sentence_pool, entity_pool}`. If the op returns `None` it is recorded as `skipped_unavailable`; if it lands on a non-prose/citation/template sentence (`_is_prose_like`), up to 12 derived-seed retries (`"<seed_key>:retry<k>"`) are tried and then recorded as `skipped_non_prose`; duplicate candidate texts are `skipped_duplicate`. Applied negatives are checked for exact span (`candidate_text[span_start:span_end] == span_text`) and gold scores `score_errors([error], max(1, word_count(candidate_text)))`.
- Skips/yields are aggregated in `manifest.negatives.by_lang[lang][tier][op]` (`applied`, `skipped_unavailable`, `skipped_non_prose`, `skipped_duplicate`), pool sizes (`min/median/max`) in `negatives.pool_sizes`, and example skips in `negatives.skipped_examples`. In zh/ja, full-width punctuation and missing word spaces make `sentence_truncate` and (mostly) `parenthetical_delete` unavailable; `word_swap`, `word_drop`, `char_typo`, `case_error`, `span_repeat` apply only to Latin-script tokens/sentences embedded in those articles, while `ne_swap` uses Latin names present in the text; `num_swap`, `punct_delete` (also for `。`), `sentence_delete`, `sentence_duplicate` and `unrelated_insert` work broadly. Every base row still had ≥6 valid distinct negatives in the precheck and in the live dataset.

Pair sampling and triplets:
- All ordered pairs `(s,t)`, `s≠t` (8×7 = 56) are enumerated. For each anchor, `pairs_per_anchor` (4) pairs are chosen greedily: prefer source/target not yet used in that anchor, then minimal global source+target usage counts (balanced), ties broken by a shuffled priority from `random.Random(f"{seed}:triplet_pair_sampling")` and language order. With 5 anchors → 20 pairs; each language appears 2–3 times as source and 2–3 times as target across the 5 anchors (5×4 = 20 of 8 languages ⇒ floor 2, ceil 3).
- For each pair: roles/tiers are availability-filtered; for each `(role, tier)` combo a fresh `random.Random(f"{seed}:triplet:{anchor}:{s}:{t}:{role}:{tier}")` shuffles the valid negative rows of the target base tier and picks the first `negatives_per_positive` (2); triplets requiring a missing better row (rejected doc) are skipped and recorded.
- `triplets.jsonl` rows are self-contained: `triplet_id`, `anchor_id`, `topic`, `source_lang`, `target_lang`, `source_role`, `positive_tier`, `positive_record_id`, `negative_record_id`, `negative_op`, `source_record_id`, `source_text`, `positive_text`, `negative_text`, `gold_negative` (penalty_total, error_count, errors, scores), `source_doc_id`/`target_doc_id`, `source_title`/`target_title`, `source_url`/`target_url`, `source_revision_id`/`target_revision_id`.

Validation (`scripts/validate_triplets.py`) checks: required files; manifest hashes/rows/bytes for all 4 jsonl files; unique ids; languages; anchors↔documents↔human rows; en anchor/reference rules and no better for en; better edit replay/no-op/paragraph/validation/provenance/prompt-version; perturbed base-row match, exact spans, op-specific structural replay, gold weight and recomputed scores; triplet refs/texts/role+tier rules/negative base tier/op/gold/attribution; sampling pairs/combos/counts vs actual; manifest counts/negatives/better/llm blocks vs usage calls/failures; batch=false; secret scan with `OPENAI_API_KEY` (never printed). Offline negative tests cover bad refs, en better, `s==t`, wrong `base_tier`, tampered hash, tampered gold, tampered span, missing human row, secret leak, sampling mismatch.

## 4. Live build facts

Command (live, synchronous, no Batch API):

```powershell
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
```

- **Artifact:** `data/datasets/triplets-8lang-5docs-v1/` — created `2026-12-17T21:08:26Z`, elapsed `1081.7 s` (≈18 min; most wall time was client-side edit validation/difflib on the very long articles — API call latencies were 1.4–84 s for normal docs and 259–514 s for four Mount Everest calls), pipeline v0.2.0, schema 1.0, seed 13.
- **Config:** `languages=["en","fr","de","pt","es","zh","ja","ru"]`, `source_roles=["human","better"]`, `positive_tiers=["human","better"]`, `pairs_per_anchor=4`, `negatives_per_positive=2`, 13 negative ops (no `untranslated_insert`), `llm.backend=openai`, `model=gpt-6-luna`, `reasoning_effort=low`, `concurrency=4`, `improve_max_output_tokens=8000`, `max_semantic_retries=2`, acquisition `min_words=100`, `max_words=26000`, `min_interval_sec=2.0`.
- **Anchors / documents:** 5 anchors × 8 languages = **40 documents**; requested = selected = `Marginal cost` (Business & economics), `Timothy Snyder` (History), `Mount Everest` (Geography & environment), `Poetry` (Literature & writing), `Vaccine` (Medicine & Health); **no substitutions, no rejected titles**. Snapshot `2026-12-17`; retrieved `2026-12-17T20:29:51Z … 2026-12-17T20:49:13Z`; revision timestamps `2023-11-10T03:34:50Z … 2026-12-17T17:31:35Z`. The live build reused the raw cache (`fetch_stats`: 0 HTTP requests, 5 langlink cache hits, 40 page cache hits).
- **Revision ids** (`en / fr / de / pt / es / zh / ja / ru`; full titles/URLs/timestamps in `manifest.acquisition.pages` and `documents.jsonl`):
  - Marginal cost: 1386401928 / 229968075 / 260965239 / 73414740 / 175174498 / 95632096 / 97825701 / 144274755
  - Timothy Snyder: 1391417987 / 241439743 / 272603513 / 73287514 / 172553163 / 96045686 / 110402460 / 155954590
  - Mount Everest: 1392090992 / 242135611 / 272969920 / 73530637 / 176792404 / 95833096 / 111780784 / 155262492
  - Poetry: 1389802214 / 241802771 / 264215596 / 73115193 / 176394064 / 94836826 / 110886924 / 156706766
  - Vaccine: 1391276427 / 241929186 / 271846371 / 73332956 / 174693757 / 93513589 / 112115227 / 156218020
- **LLM backend / usage (`usage.json`, `manifest.llm`):** backend `openai`, provider `openai`, model `gpt-6-luna` (all rows), `improve-v2`, judge `null`, **sync only** (`batch: false`, `batch_ids: []`, `batch_requests: 0`). **35 requests = 35 accepted, 0 skipped, 0 rejected, 0 cached hits**; input **700,079** tokens (cached input 0, cache-write 699,968), output **27,215** (reasoning 16,334), total **727,294** tokens; **cost USD 0.10111464** (`cost_complete: true`, `unpriced_calls: 0`, standard sync rates, price table 2026-12-16). `failures.jsonl` is empty (0 bytes).
- **BETTER:** accepted **35/35** non-English docs (fr 5, de 5, pt 5, es 5, zh 5, ja 5, ru 5; **0 rejected**); **no better row for English**. **99 claimed edits** in total (1 harmless no-op edit ignored on `en:mount-everest:pt`); **5 accepted docs had 0 edits** (text unchanged: `en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`). Char similarity 0.7518–1.0; the lowest (`en:timothy-snyder:pt`, 107-word stub → 5 edits, 63 changed words) passed the 0.75 rewrite guard narrowly. All rows have `reconstructs_improved_text: true`, `same_paragraph_breaks: true`, empty `problems`.
- **Candidates:** **956 rows** = 40 `human` (5 `anchor_reference` English anchors + 35 `clean_seed_assumed` human translations) + 35 `better` (`agent_claimed_improvement`) + **881 `perturbed`** (`gold_by_construction`: 473 human-base + 408 better-base). By language: en 70, fr 138, de 140, pt 134, es 138, zh 98, ja 104, ru 134. Per anchor: marginal-cost 177, timothy-snyder 187, mount-everest 194, poetry 202, vaccine 196.
- **Negative pool:** every base row (40 human + 35 better) has **≥6** valid distinct negatives; pool sizes (min/median/max): en 13/13/13, fr 12/13/13, de 13/13/13, pt 11/13/13, es 12/13/13, zh 6/8/11, ja 8/9/12, ru 10/13/13 (human and better pools identical in yield). 94 op applications were `skipped_unavailable` (all recorded; 0 non-prose/duplicate skips). Applied counts by op across the 75 base rows: `punct_delete` 75, `sentence_delete` 75, `sentence_duplicate` 75, `unrelated_insert` 75, `char_typo` 73, `ne_swap` 73, `word_drop` 69, `num_swap` 69, `span_repeat` 67, `case_error` 63, `word_swap` 61, `parenthetical_delete` 59, `sentence_truncate` 47. Skips per language/base tier (identical for human and better): fr `sentence_truncate` 1; pt `sentence_truncate` 1, `num_swap` 2; es `sentence_truncate` 1; ru `sentence_truncate` 1, `num_swap` 1, `ne_swap` 1; zh `char_typo` 1, `word_drop` 2, `word_swap` 3, `sentence_truncate` 5, `span_repeat` 2, `case_error` 3, `parenthetical_delete` 5; ja `word_drop` 1, `word_swap` 4, `sentence_truncate` 5, `span_repeat` 2, `case_error` 3, `parenthetical_delete` 3; en/de none. (In zh/ja the ops that did apply mostly acted on Latin-script names embedded in the articles; `sentence_truncate` and mostly `parenthetical_delete` were unavailable because of full-width punctuation.)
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
  - `candidates.jsonl`: 956 rows, 67,394,029 B, `fd8c0033dbb6dda805c8d3809bba3d52f615a23d5afef3441de3d15c6aeb526a`
  - `triplets.jsonl`: 140 rows, 15,438,150 B, `d3b3cc4e19a82913eaa1670c0c2a6a4304baabbf425d5522a90f7d077f1be884`
  - Other files: `manifest.json` 167,830 B, `usage.json` 18,906 B, `failures.jsonl` 0 B, `REPORT.md` 17,798 B (threshold/substitution note appended from the same template now emitted by `_write_triplet_report`), `LICENSE-DATA.md` 1,041 B, `reader.html` 840,054 B.
- **Validation:** `scripts/validate_triplets.py` OK (plain and `uv run --env-file .env` secret scan) and `scripts/validate_dataset.py` OK (delegates to the triplet validator): 40 documents, 956 candidates, 140 triplets, all integrity checks passed.
- **Export:** `data/exports/triplets-8lang-5docs-v1.zip` — **23,280,316 B**, sha256 `d86d9d7bbb7f3a21b5a82a0bad4cb7612e8e059142eb61693e168289de54fd89`; sidecar `triplets-8lang-5docs-v1.zip.sha256` matches; all 10 zip entries verified byte-identical to the dataset folder. Existing datasets/exports (`anchored-en-cs-de-v1`, `wiki-5docs-en2is-v1`, `wiki-5docs-en2is-v1-replay` and their zips/sidecars) are unchanged (hashes identical).
- **Tests / lint:** `uv run pytest -q` → **71 passed** (60 pre-existing + 11 new in `tests/test_triplets.py`); `uv run ruff check` on all touched files (`synth_mqm/triplets.py`, `synth_mqm/wikipages.py`, `synth_mqm/cli.py`, `synth_mqm/improve.py`, `synth_mqm/perturb.py`, `synth_mqm/anchored.py`, `scripts/validate_triplets.py`, `scripts/validate_dataset.py`, `scripts/export_dataset.py`, `tests/test_triplets.py`) → clean.

## 5. Label trust and scoring conventions

| label_status | rows | meaning |
|---|---|---|
| `anchor_reference` | English `human` rows | clean English anchor article; used only as the source for BETTER improvements of other languages; never improved |
| `clean_seed_assumed` | non-English `human` rows | human Wikipedia article revision treated as clean seed / gold positive for the `human` tier; not guaranteed MQM-clean in reality |
| `agent_claimed_improvement` | non-English `better` rows | LLM minimal-edit improvement against the English anchor; claimed, not audited; `annotations.scores=null` |
| `gold_by_construction` | `perturbed` rows | deterministic perturbation; MQM type/severity/span/weight/scores fixed by construction |

Gold scores use WMT-style weights from `scoring.py` (critical 25, major 5, minor 1, minor fluency/punctuation 0.1); `words` for length normalisation is `word_count` (CJK characters counted individually). Human/perturbed rows store `scores = score_errors(errors, words)`; better rows store `scores = null` until Phase 2 evaluation.

## 6. Limitations and caveats (Phase 1)

- Human translations are **current Wikipedia article revisions** (plain-text extracts at build time), not CX raw-MT pairs; revisions can change later, so attribution uses revision ids + timestamps recorded in `documents.jsonl`/`manifest.json`/`triplets.jsonl`.
- The chosen 5 articles include two short stub cells (Timothy Snyder/pt 107 words; Marginal cost/ru 159 words) and several long articles (up to Poetry/ja 25,239 CJK units; Everest/pt 95,105 chars). See §2.1.
- `clean_seed_assumed` human translations are not guaranteed error-free; Phase 2 measures their quality with the blind MQM judge (and compares them with BETTER).
- BETTER rows are single-model claimed improvements (same-model judge in Phase 2 ⇒ self-preference risk); no human audit. 5 of the 35 accepted BETTER rows claimed 0 edits (candidate text identical to the human translation: `en:marginal-cost:de`, `en:timothy-snyder:fr`, `en:poetry:de`, `en:poetry:es`, `en:vaccine:de`), so human-vs-BETTER comparison is a tie by construction for those docs; `en:timothy-snyder:pt` was accepted at char similarity 0.7518 (just above the 0.75 rewrite guard) on a 107-word stub.
- Negative pool has 1 deterministic error per row (by construction); `untranslated_insert` is excluded; CJK/Russian op availability differs (see §3 and manifest negatives).
- Plain-text extracts include section headings, formulas flattened to text, and occasional list remnants; perturbation prose filters skip citation/template/non-prose sentences.
- Dataset is large on disk (candidate and triplet rows embed full document texts: `candidates.jsonl` 67.4 MB, `triplets.jsonl` 15.4 MB, export 23.3 MB); `reader.html` shows excerpts and full data lives in the JSONL files. The live build took ≈18 min wall time mostly because edit validation/difflib runs on the very long articles (twice per accepted response: backend validator + post-processing); API latency itself was seconds to a few minutes per request.

## 7. Phase 2 — MQM judge evaluation (pending)

To be completed in Phase 2:
- Extend/add triplet-aware evaluation (auto-detecting `dataset_type=="triplets"`): blind `judge-v1` with all 8 language names, judging SOURCE vs positive and SOURCE vs negative for every sampled triplet; reuse judge cache/dedupe (`data/cache/judge/`) and usage accounting.
- Report triplet positive-wins accuracy/margins by source_role, positive_tier, source_lang, target_lang, negative_op, direction; pairwise preference of BETTER vs human as source role; judge-vs-gold detection/FPR/correlation; human-vs-BETTER direct judge comparison against the English anchor for all 5×7 non-English docs (does BETTER lower penalty vs human?).
- Record artifacts under `data/evaluations/`, usage/cost, limitations; update this document and README.

## 8. Reproduce

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm/triplets.py synth_mqm/wikipages.py synth_mqm/cli.py synth_mqm/improve.py synth_mqm/perturb.py synth_mqm/anchored.py scripts/validate_triplets.py scripts/validate_dataset.py scripts/export_dataset.py tests/test_triplets.py
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v1
```
