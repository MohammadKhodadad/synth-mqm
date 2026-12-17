# 09 — Blind MQM-judge evaluation over all datasets

Date: 2026-12-17. Scope: an independent, **blind**, error-first MQM judge (`gpt-6-luna`, prompt version `judge-v1`, reasoning effort `low`, max output tokens 4096) evaluated every row of the three datasets on disk (559 rows → 423 unique judge inputs): `wiki-5docs-en2is-v1` (live 5-doc, 162 rows), `anchored-en-cs-de-v1` (234 rows), and `wiki-5docs-en2is-v1-replay` (replay archive, 163 rows). Code: `synth_mqm/evaluate.py`, `scripts/evaluate_datasets.py`, offline tests `tests/test_evaluate.py`. Artifacts (git-ignored): `data/evaluations/summary.json`, `data/evaluations/usage.json`, `data/evaluations/results/<dataset>.jsonl`, `data/evaluations/judge_calls.jsonl`, `data/evaluations/summary_tables.md`; judge content cache under `data/cache/judge/`.

This is a **single-pass, same-model judge evaluation**, not a human MQM audit. It measures what one `gpt-6-luna` judge reports when shown only SOURCE and TARGET; the limitations are stated in §6 and are essential to reading the numbers.

---

## 0. TL;DR

- **Usage/cost:** 423 unique judge inputs, 423 accepted, **0 failed**, 0 cache hits (first live run); 2,608,431 input / 378,726 output (149,536 reasoning) tokens = **2,987,157 tokens**; estimated cost **$0.51538512** (`cost_complete: true`, standard rates incl. cache-write 1.25×; 2,607,162 of 2,608,431 input tokens (99.95%) were reported as cache-write, 1,269 as regular input and 0 as cached input, since each unique prompt was sent once). 136 duplicate rows (all in the replay dataset, reusing identical live rows) were collapsed without re-calling the API. A cached rerun of the 162-row live dataset returned **162/162 cache hits at $0.00000000** (resumability/cache verified).
- **BETTER vs DEFAULT:** the judge scores BETTER (claimed minimal-edit improvement) better than DEFAULT in **all three datasets on average**:
  - live 5-doc: `cx_pe` 59.20 → `agent_improved` 28.04 penalty, paired mean delta **−31.16**, **5/5 docs improved** (0 ties, 0 regressions).
  - anchored: `cx_pe` 52.33 → `agent_improved` 32.33, mean delta **−20.00**, **5/6 rows improved** (cs −24.33, de −15.67; one cs document regressed).
  - replay archive: `cx_pe` 59.20 → `agent_improved` 24.80, mean delta **−34.40**, 4/5 docs improved.
- **WORSE tiers are not cleanly separated from DEFAULT on translated text.** Because the judge already finds many genuine issues in the human CX post-edits (mean penalty 59.20 live / 52.33 anchored; 14.4 / 13.7 errors per doc), deterministic perturbations (live 48.42, delta −11.66), LLM perturbations (50.15, delta −9.63) and even doc-stress (30.63, delta −28.57) often receive **lower** total penalties than `cx_pe` on the same documents. The judge's absolute penalty is dominated by its baseline assessment of each translation, not by the injected error alone.
- **Where the judge works cleanly:** identical-text English anchor `anchor_clean` scored **0 errors / 0.00 penalty** on all 3 anchors (0% FPR); English `anchor_perturbed` was flagged on **41/42 rows (97.6%)**, 41/42 judged worse than clean, mean delta +2.19; `anchor_doc_stress` 18/18 worse (delta +18.33). Empty, gibberish, shuffled and unrelated doc-stress rows were each flagged with **one critical error (25 points; `doc_empty` as `accuracy/omission` with an empty span, the other three as `accuracy/mistranslation`)**; deterministic spelling/punctuation perturbations on the English anchor were flagged with the expected type/weight (e.g. `char_typo` → minor `fluency/spelling`, penalty 1.00; `punct_add`/`punct_delete` → minor `fluency/punctuation`, penalty 0.10).
- **Judge vs construction gold:** detection of gold-error rows is near-ceiling (live 147/147 = 100%, anchored 215/216 = 99.54%, replay 148/148 = 100%), but that metric is not discriminative because `cx_pe` is also flagged 100% of the time. Penalty correlation with gold is **negative or ~zero** on mixed translated rows (live Spearman **−0.30**, anchored **+0.05**, replay **−0.29**); it is positive inside the English-anchor tiers (anchor_perturbed **+0.77**, anchor_doc_stress **+0.63**). The judge emits ~3.6–4.7× the gold penalty total and ~9–11× the gold error count (it reports all background issues too). Severity of the flagged error matched the gold max severity exactly in 61.9% (live) / 66.5% (anchored) of rows and was within one level in 100%.
- **Replay vs live:** shared rows are identical judge inputs and identical scores (cx_pe, cx_mt, perturbed, doc_stress 100% identical; 24/44 matched LLM-perturbed pairs identical). BETTER rows differ on all 5 docs (different model outputs); replay BETTER mean 24.80 vs live 28.04 (delta replay−live −3.24; live better on 3 docs, replay on 2). LLM-perturbed mean delta replay−live +0.40; live has `2096638:llm_gender_pronoun` only, replay has `2044571:llm_aspect` and `2735663:llm_aspect` only.
- **Caveats:** single pass; same model family as generator (self-preference/self-consistency risk); whole-document judging; no human audit; construction gold is not independent human MQM; `cx_pe` "clean seed" is only assumed clean (the judge's flagged errors are often real, e.g. `mögum`→`mörgum`, `jafna 1`→`mynd 1`); no segmentation/sentence alignment; tiny per-tier n. Details in §6.

---

## 1. Methodology

### 1.1 Judge task and blindness

- **Source / target:** for each candidate row, `source_text` is loaded from the dataset's `documents.jsonl` for the row's `doc_id`; the target is the row's `candidate_text`. Anchored English rows (en→en) are handled by the same prompt ("SOURCE is authoritative; TARGET may be a translation **or a same-language variant** of SOURCE").
- **Blind prompt:** `synth_mqm/evaluate.py::build_judge_system_prompt()` and `build_judge_user_prompt(source_text, target_text, source_lang, target_lang)` are the only prompt builders; the user prompt contains only language names and the SOURCE/TARGET texts in explicit `=== SOURCE ===` / `=== TARGET ===` delimiters. **No** `candidate_kind`, `perturbation`/op, `anchor_scope`, `record_id`, `doc_id`, `plan_id`, `default_text`, edits, labels, gold scores or scores are passed to the model. `tests/test_evaluate.py` asserts the prompt contains no tier/op/gold vocabulary and that the user-prompt signature accepts only texts and language codes.
- **System prompt (`judge-v1`):** defines the task (compare TARGET to SOURCE; report genuine errors in TARGET only; do not report SOURCE problems), the procedure (scan TARGET sentence by sentence; check meaning, terminology, fluency; be conservative; do not invent errors), the empty-TARGET rule (report one critical `accuracy/omission` with `span_text: ""`), verbatim `span_text` requirement, MQM typology equal to `improve.ALLOWED_CATEGORIES` (12 types), and severity definitions/weights: **critical = 25**, **major = 5**, **minor = 1**, with **minor fluency/punctuation = 0.1**.
- **Output schema:** strict JSON `{"errors": [{"type": <enum of 12 MQM types>, "severity": "minor"|"major"|"critical", "span_text": str, "note": str}], "additionalProperties": false}`. `validate_judge_payload` re-checks structure/types/exact keys/allowed enums/non-empty note and the backend retries with validator feedback on invalid output. The model is **never asked for a score**.

### 1.2 Scoring and metrics

- Each judge error is mapped to `category/subcategory` and weighted with `synth_mqm.scoring.error_weight(category, subcategory, severity)`; document scores come from `score_errors(errors, words)` with `words = len(target.split())` (minimum 1 in the scorer): `error_count`, `penalty_total`, `wmt_mqm_like_score`, `penalty_per_1k_words`, `raw_quality_score_0_100`, `raw_quality_score_0_100_clipped`, `words`.
- Per dataset × tier (and anchored × language and × `anchor_scope`, plus per operation) we report: n, judged, mean/median `penalty_total`, mean `penalty_per_1k_words`, mean clipped raw quality score, mean error count, % rows flagged (≥1 judge error), judge severity mix, judge type mix.
- **Paired effects:** each `other` row is compared with the base row of the same `doc_id`; `delta = other − base` (negative = other judged better), with wins/ties/losses. For 5-doc/anchored this pairs `cx_pe` with `agent_improved`, `cx_mt`, `perturbed` (anchored also split by `anchor_scope`), `llm_perturbed`, `doc_stress`; anchored English pairs `anchor_clean` with `anchor_perturbed`/`anchor_doc_stress`.
- **Judge–gold:** gold-error rows are rows with `annotations.scores` and `label_status` in `{gold_by_construction, llm_generated_pending_audit}` with `gold penalty_total > 0` (deterministic perturbed, LLM-perturbed, doc-stress, anchored perturbed/stress). Metrics: detection rate (% with ≥1 judge error), Spearman rank correlation (average ranks for ties) between gold and judge `penalty_total`, mean/median gold vs judge penalty, delta/ratio, judge vs gold error count, exact/±1 severity agreement of the row's maximum severity. Clean seeds (`cx_pe`, `anchor_clean`) are evaluated separately for false-positive rate (FPR = % flagged).

### 1.3 Dedupe, cache, concurrency, retries, accounting

- **Judge inputs** are keyed by `sha256(source_lang, target_lang, source_text, target_text)`; identical inputs across rows/datasets are called once per run and mapped back to every row (`reused_in_run: true` for later occurrences). The request id is `judge:<key[:24]>`.
- **Persistent cache:** `OpenAIJSONBackend` content cache in `data/cache/judge/` (unique temp filenames + atomic replace); reruns of cached inputs return `cached: true` at $0. `--backend replay --replay-file <jsonl>` is supported for offline runs/tests (request ids are the same deterministic ids).
- **Concurrency:** `ThreadPoolExecutor` (CLI `--concurrency`, default 6; live run used 6). Backend transport retries (`max_retries=4`) + validator-feedback retries (`--max-semantic-retries 2`) + outer attempts (`--max-attempts 2`). Failures are recorded in `summary.json["failures"]`, in `usage.json`, in per-row `judged: false`/`failure`, and in the ledger; no row is silently dropped (0 failures in the live run).
- **Usage/cost:** each unique non-cached call's usage/cost (`estimate_cost_usd`, model price table 2026-12-16, cache-write 1.25×) is appended to `data/evaluations/judge_calls.jsonl`; `summary.json["usage"]` is this run's unique-call usage and `summary.json["cumulative_usage"]` is the ledger total. Per-row `provenance` echoes its unique call (shared usage is counted once in the summary).

### 1.4 Exact commands

```powershell
cd D:\jobs\Jobs\Synthmqm\synth-mqm
# offline tests + lint
uv run pytest -q
uv run ruff check synth_mqm/evaluate.py scripts/evaluate_datasets.py tests/test_evaluate.py synth_mqm/cli.py synth_mqm/reader.py scripts/validate_dataset.py scripts/export_dataset.py scripts/build_replay_fixture.py scripts/make_reader.py synth_mqm/anchored.py tests/
# live evaluation over all three datasets (this produced data/evaluations/*)
uv run python scripts/evaluate_datasets.py --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --render-markdown data/evaluations/summary_tables.md
# resumability/cache check (throwaway out-dir, same cache):
uv run python scripts/evaluate_datasets.py --datasets wiki-5docs-en2is-v1 --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir "$env:TEMP\synthmqm\eval_cached_rerun"
```

---

## 2. Usage, dedupe, failures, cost

| item | value |
|---|---:|
| datasets / total rows | 3 / 559 (`wiki-5docs-en2is-v1` 162, `anchored-en-cs-de-v1` 234, `wiki-5docs-en2is-v1-replay` 163) |
| unique judge inputs | **423** |
| duplicate rows collapsed | **136** (all in the replay dataset: shared rows reuse identical live judge inputs) |
| accepted / failed / cached hits (live run) | **423 / 0 / 0** |
| input tokens (regular / cached input / cache-write) | 2,608,431 (1,269 / 0 / 2,607,162) |
| output tokens (reasoning) | 378,726 (149,536) |
| total tokens | 2,987,157 |
| estimated cost USD (`cost_complete: true`) | **$0.51538512** |
| cumulative ledger USD | $0.51538512 (423 billed calls) |
| cached rerun of live dataset | 162/162 cache hits, 0 tokens, **$0.00000000** |

Judge prompt version `judge-v1`, backend `openai`, model `gpt-6-luna`, reasoning effort `low`, max output tokens 4096, system-prompt sha256 recorded in `summary.json`. Live evaluation spend ($0.51538512) plus the Part A dataset build spend ($0.01580376) totals **$0.53118888**; note the evaluation was slightly above the ~$0.5 "cheap" target because long anchored documents and 423 unique calls produced 2.6M input tokens, of which 2,607,162 (99.95%) were billed as cache writes (1,269 regular input tokens; 0 cached-input hits on first send).

---

## 3. Findings

### 3.1 Does the judge show BETTER > DEFAULT?

**Yes on average in every dataset, with one anchored regression.**

| dataset | base mean pen. | BETTER mean pen. | mean delta (BETTER−DEFAULT) | wins/ties/losses | better % |
|---|---:|---:|---:|---:|---:|
| live 5-doc (`cx_pe` → `agent_improved`, n=5 docs) | 59.20 | 28.04 | **−31.16** | 5/0/0 | 100% |
| anchored (`cx_pe` → `agent_improved`, n=6) | 52.33 | 32.33 | **−20.00** | 5/0/1 | 83.3% |
| anchored cs only (n=3) | 62.33 | 38.00 | −24.33 | 2/0/1 | 66.7% |
| anchored de only (n=3) | 42.33 | 26.67 | −15.67 | 3/0/0 | 100% |
| replay archive (`cx_pe` → `agent_improved`, n=5) | 59.20 | 24.80 | **−34.40** | 4/0/1 | 80% |

Per-document live penalties: `cx_pe` → `agent_improved`: 1288174 42.0 → 40.2; 2096638 43.0 → 28.0; 2044571 29.0 → 16.0; 3645134 97.0 → 40.0; 2735663 85.0 → 16.0. All 5 live BETTER rows still carry judge-reported residual errors (mean 9.2 errors, penalty 28.04); the judge treats them as improvements, not as clean text. In anchored cs, the only regression was `en:minin-and-pozharsky-square:cs` (`cx_pe` 35.0 → BETTER 37.0, delta +2.0), while `en:covaxin:cs` improved 54.0 → 2.0 and `en:1983-soviet-nuclear-false-alarm-incident:cs` improved 98.0 → 75.0 (delta −23.0); de improved on all 3 documents (`en:covaxin:de` 71.0 → 41.0, `en:1983-soviet-nuclear-false-alarm-incident:de` 26.0 → 16.0, `en:minin-and-pozharsky-square:de` 30.0 → 23.0). Because the judge is the same model family as the BETTER generator, self-preference is a real caveat, but the direction is consistent across live, anchored and replay inputs.

### 3.2 Does it detect injected deterministic/LLM errors vs clean seeds?

- **Detection (≥1 judge error) on gold-error rows:** live 147/147 = **100%**; anchored 215/216 = **99.54%** (the single miss is `en:covaxin:en:p_word_swap`, gold penalty 1.0); replay 148/148 = **100%**. This is near-ceiling because the judge also reports background issues on human translations; on its own it does not discriminate tiers.
- **False-positive rate on clean seeds:** `cx_pe` (human post-edited CX translations, `clean_seed_assumed`) is flagged on **5/5 (100%) live and 6/6 (100%) anchored** rows (mean penalty 59.20 / 52.33). Inspection shows these are mostly *real* translation issues the judge is designed to find (omissions, mistranslations, typos such as `mögum`→`mörgum`, `jafna 1`→`mynd 1`), i.e. `cx_pe` is a "clean seed" only by assumption, not judge-verified clean. In contrast, `anchor_clean` (English source compared with itself) is flagged on **0/3 (0% FPR)**, mean penalty 0.00, and English `anchor_perturbed` on **41/42 (97.6%)** — the judge does not hallucinate errors on identical text and does detect injected English perturbations.
- **English anchor specificity:** `anchor_clean` 0.00 → `anchor_perturbed` 2.19 (delta +2.19, 41/42 worse, median +1.00); `anchor_doc_stress` 18.33 (18/18 worse). Per-op English results match the injected MQM type/weight closely: `char_typo` 1.00 (minor spelling), `punct_add`/`punct_delete` 0.10 (minor punctuation), `case_error` 0.73, `ne_swap`/`sentence_delete`/`unrelated_insert` 5.00 (major), `num_swap` 3.67, `parenthetical_delete` 1.00; 100% flagged except `word_swap` 66.7% (2/3 flagged).
- **Judge vs gold agreement (gold-error rows):**

| dataset | gold rows | detected | Spearman (penalty) | mean gold pen. | mean judge pen. | delta | ratio | judge/gold errors | severity exact | severity ±1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| live 5-doc | 147 | 147 (100%) | **−0.30** | 9.70 | 45.32 | +35.62 | 4.67× | 10.88 / 1.00 | 61.90% | 100% |
| anchored | 216 | 215 (99.54%) | **+0.05** | 10.20 | 36.49 | +26.29 | 3.58× | 8.92 / 1.00 | 66.51% | 100% |
| replay | 148 | 148 (100%) | **−0.29** | 9.53 | 45.39 | +35.86 | 4.76× | 10.97 / 1.00 | 62.84% | 100% |

  The overall Spearman is dragged negative/zero by mixing clean-ish translated rows (high judge baseline, gold penalty 1–5) with doc-stress rows (gold and judge both 25 for empty/gibberish/shuffle/unrelated). Inside anchored English tiers Spearman is positive and meaningful: `anchor_perturbed` **0.77**, `anchor_doc_stress` **0.63**; per-tier translated Spearman is ~0 (`perturbed` 0.04, `llm_perturbed` 0.02, `doc_stress` −0.18; live `perturbed` −0.09, `llm_perturbed` 0.02, `doc_stress` −0.29). The judge's error count is ~9–11× the single gold error per row because it enumerates all perceived background errors; max-severity agreement is high (within one level 100%, exact 62–67%) but the absolute penalties do not rank injected error severity on translated documents.

- **WORSE translated tiers vs DEFAULT (live):** deterministic `perturbed` mean 48.42 vs paired `cx_pe` base 60.08 → delta **−11.66** (50 better / 3 tie / 19 worse); `llm_perturbed` 50.15 vs 59.78 → delta **−9.63** (32/1/12); `cx_mt` 63.20 vs 59.20 → delta +4.00 (2/0/3, 60% worse). Anchored targets: `perturbed` 52.97 vs 52.33 → delta **+0.64** (38/3/49; anchored-scope +3.62 12/2/20, language-local −1.17 26/1/29); `llm_perturbed` 50.80 → delta **−1.53** (15/2/13; cs −5.06, de +2.00); `cx_mt` (cs only) 48.00 vs cs `cx_pe` 62.33 → delta **−14.33** (2/0/1). Per-op means for deterministic and LLM perturbations vary little (live deterministic ops 37.60–59.20, LLM ops 38.50–60.44, anchored deterministic 42.00–75.85, LLM 41.33–61.68) and mostly reflect each document's baseline, not the op severity; exact per-op tables are in §4. **Conclusion:** injection detection is high only for clean-baseline English anchors and gross doc-stress; on translated `cx_pe` text the judge's baseline errors swamp a single injected perturbation, and the additive whole-document penalty can even be lower than `cx_pe`'s.

### 3.3 How do doc-stress variants score?

- **Live 5-doc (`doc_stress`, 30 rows, mean 30.63, median 25):** `doc_empty` (5/5, target empty, clipped quality 0.00) is flagged with **exactly one critical `accuracy/omission` error with an empty `span_text` (penalty 25.00)**, while `doc_gibberish`, `doc_shuffle` and `doc_unrelated` (5/5 each) are each flagged with **exactly one critical `accuracy/mistranslation` error (span quoting a short TARGET fragment, penalty 25.00)**. `doc_duplicate` 46.00 (10.8 errors: repeated-content additions/mistranslations) and `doc_tail_truncate` 37.80 (10.6 errors, tail omissions) produce many major/minor errors. Severity mix across live doc_stress: 29 minor / 78 major / 20 critical.
- **Anchored target languages (`doc_stress`, 36 rows, mean 32.48):** the same pattern (`doc_empty` 6/6 → single critical `accuracy/omission`, 25.00; `doc_gibberish` and `doc_shuffle` 6/6 each → single critical `accuracy/mistranslation`, 25.00; `doc_unrelated` 5/6 single critical `accuracy/mistranslation` 25.00 and 1 row with 1 major `fluency/grammar` + 6 critical, mean 25.83; `doc_duplicate` 48.83; `doc_tail_truncate` 45.18).
- **Anchored English (`anchor_doc_stress`, 18 rows, mean 18.33):** the same pattern (`doc_empty` 3/3 → single critical `accuracy/omission`; `doc_gibberish`/`doc_shuffle`/`doc_unrelated` 3/3 each → single critical `accuracy/mistranslation`; all penalty 25.00); `doc_duplicate` 5.00 and `doc_tail_truncate` 5.00 (single major omission/addition because the English baseline is error-free, so the judge sees only the injected doc-level change).
- Because the judge caps a completely broken document at one critical error (25 points), doc-stress mean penalties (30.63 live, 32.48 anchored targets) are **lower** than the translated `cx_pe` baseline (59.20 / 52.33) despite total content destruction; per-1k-word means for empty targets are extreme (25,000) because the scorer uses a minimum one-word denominator, so use clipped quality score (0 for empty) alongside penalties.

### 3.4 Anchored vs 5-doc consistency

- Both show BETTER < DEFAULT (live delta −31.16, anchored −20.00) and both flag human CX targets heavily (live `cx_pe` 59.20 / 14.4 errors; anchored `cx_pe` 52.33 / 13.7 errors).
- Both show weak/absent separation of WORSE translated tiers from DEFAULT (live perturbed/LLM negative deltas; anchored perturbed ~0, LLM ~0/−1.53) while doc-stress is lower than DEFAULT for the same baseline-cap reason.
- The anchored design adds a clean control (English anchor): `anchor_clean` 0.00 vs `anchor_perturbed` 2.19 vs `anchor_doc_stress` 18.33, proving the judge detects injected errors when the baseline has none; the absence of that separation on translated documents is therefore attributable to baseline translation noise/over-flagging, not to judge insensitivity.
- Language split (anchored): cs baselines and BETTER deltas are larger (`cx_pe` 62.33 vs de 42.33; BETTER cs 38.00 vs de 26.67; delta cs −24.33 vs de −15.67); de LLM-perturbed is slightly worse than base (+2.00) whereas cs is better (−5.06). `cx_mt` exists for cs only (48.00, delta −14.33 vs cs `cx_pe`, 2 better / 1 worse).
- Judge–gold correlation is slightly better anchored overall (+0.05 vs −0.30 live) but still near zero on translated tiers; English-anchor tiers drive the only strong positive rank correlations (+0.77 / +0.63).

### 3.5 Replay vs live

- 136 replay rows (cx_pe 5, cx_mt 5, perturbed 72, doc_stress 30, plus 24 LLM-perturbed rows) have **identical judge inputs** to live rows and identical judge penalties; replay tier means for those tiers equal live exactly (cx_pe 59.20, cx_mt 63.20, perturbed 48.42, doc_stress 30.63).
- BETTER differs on all 5 documents (live vs replay edits differ). Per-doc live/replay penalties: 1288174 40.2/15.0 (delta −25.2), 2044571 16.0/37.0 (+21.0), 2096638 28.0/18.0 (−10.0), 2735663 16.0/7.0 (−9.0), 3645134 40.0/47.0 (+7.0); means 28.04 vs 24.80, mean delta (replay−live) **−3.24**. Both versions still beat `cx_pe` on average (live 5/5, replay 4/5).
- LLM-perturbed: 44 matched `(doc,op)` pairs, 24 identical judge inputs, mean delta replay−live **+0.40**; live has `2096638:llm_gender_pronoun` only, replay has `2044571:llm_aspect` and `2735663:llm_aspect` only (yield 45 vs 46). Tier mean 50.15 live vs 50.27 replay.

---

## 4. Full result tables (generated from `data/evaluations/summary.json`)

```json
{
  "judge_prompt_version": "judge-v1",
  "backend": "openai",
  "model": "gpt-6-luna",
  "reasoning_effort": "low",
  "max_output_tokens": 4096,
  "dedupe": {
    "total_rows": 559,
    "unique_judge_inputs": 423,
    "duplicate_rows_collapsed": 136,
    "per_dataset": {
      "wiki-5docs-en2is-v1": {
        "rows": 162,
        "unique_judge_inputs_within_dataset": 162,
        "rows_reusing_duplicate_input": 0
      },
      "anchored-en-cs-de-v1": {
        "rows": 234,
        "unique_judge_inputs_within_dataset": 234,
        "rows_reusing_duplicate_input": 0
      },
      "wiki-5docs-en2is-v1-replay": {
        "rows": 163,
        "unique_judge_inputs_within_dataset": 163,
        "rows_reusing_duplicate_input": 136
      }
    }
  },
  "usage": {
    "requests": 423,
    "accepted": 423,
    "failed": 0,
    "cached_hits": 0,
    "live_requests": 423,
    "input_tokens": 2608431,
    "cached_input_tokens": 0,
    "cache_write_tokens": 2607162,
    "output_tokens": 378726,
    "reasoning_tokens": 149536,
    "total_tokens": 2987157,
    "cost_usd": 0.51538512,
    "cost_complete": true,
    "providers": [
      "openai"
    ],
    "models": [
      "gpt-6-luna"
    ]
  },
  "cumulative_usage": {
    "billed_calls": 423,
    "input_tokens": 2608431,
    "cached_input_tokens": 0,
    "cache_write_tokens": 2607162,
    "output_tokens": 378726,
    "reasoning_tokens": 149536,
    "total_tokens": 2987157,
    "cost_usd": 0.51538512,
    "cost_complete": true
  },
  "failures": []
}
```

### wiki-5docs-en2is-v1

| tier | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|
| agent_improved | 5 | 5 | 28.04 | 28.00 | 45.61 | 95.44 | 9.20 | 100.00 | 22/24/0 |
| cx_mt | 5 | 5 | 63.20 | 61.00 | 99.71 | 90.03 | 16.00 | 100.00 | 21/59/0 |
| cx_pe | 5 | 5 | 59.20 | 43.00 | 93.15 | 90.68 | 14.40 | 100.00 | 16/56/0 |
| doc_stress | 30 | 30 | 30.63 | 25.00 | 4206.6 | 79.34 | 4.23 | 100.00 | 29/78/20 |
| llm_perturbed | 45 | 45 | 50.15 | 49.00 | 81.25 | 91.87 | 12.80 | 100.00 | 154/422/0 |
| perturbed | 72 | 72 | 48.42 | 43.55 | 78.60 | 92.14 | 12.44 | 100.00 | 252/643/1 |

**By operation**

| tier | op | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|---|
| doc_stress | doc_duplicate | 5 | 5 | 46.00 | 42.00 | 38.04 | 96.20 | 10.80 | 100.00 | 10/44/0 |
| doc_stress | doc_empty | 5 | 5 | 25.00 | 25.00 | 25000.0 | 0.00 | 1.00 | 100.00 | 0/0/5 |
| doc_stress | doc_gibberish | 5 | 5 | 25.00 | 25.00 | 41.05 | 95.90 | 1.00 | 100.00 | 0/0/5 |
| doc_stress | doc_shuffle | 5 | 5 | 25.00 | 25.00 | 41.05 | 95.90 | 1.00 | 100.00 | 0/0/5 |
| doc_stress | doc_tail_truncate | 5 | 5 | 37.80 | 38.00 | 80.03 | 92.00 | 10.60 | 100.00 | 19/34/0 |
| doc_stress | doc_unrelated | 5 | 5 | 25.00 | 25.00 | 39.28 | 96.07 | 1.00 | 100.00 | 0/0/5 |
| llm_perturbed | llm_antonym | 5 | 5 | 50.22 | 52.00 | 82.17 | 91.79 | 12.80 | 100.00 | 17/47/0 |
| llm_perturbed | llm_aspect | 3 | 3 | 50.37 | 51.00 | 86.98 | 91.30 | 13.33 | 100.00 | 12/28/0 |
| llm_perturbed | llm_gender_pronoun | 2 | 2 | 38.50 | 38.50 | 62.07 | 93.80 | 10.50 | 100.00 | 7/14/0 |
| llm_perturbed | llm_hypernym | 5 | 5 | 46.60 | 42.00 | 74.84 | 92.51 | 12.20 | 100.00 | 18/43/0 |
| llm_perturbed | llm_interrogative | 5 | 5 | 60.44 | 55.00 | 98.39 | 90.16 | 13.60 | 100.00 | 9/59/0 |
| llm_perturbed | llm_mask_infill | 5 | 5 | 55.86 | 63.00 | 91.73 | 90.83 | 14.80 | 100.00 | 22/52/0 |
| llm_perturbed | llm_negation | 5 | 5 | 52.40 | 41.00 | 82.19 | 91.78 | 12.40 | 100.00 | 12/50/0 |
| llm_perturbed | llm_pos_shift | 5 | 5 | 45.40 | 40.00 | 73.42 | 92.66 | 11.80 | 100.00 | 17/42/0 |
| llm_perturbed | llm_preposition_article | 5 | 5 | 51.42 | 36.10 | 81.25 | 91.87 | 13.20 | 100.00 | 18/48/0 |
| llm_perturbed | llm_tense | 5 | 5 | 43.40 | 41.00 | 70.27 | 92.97 | 12.20 | 100.00 | 22/39/0 |
| perturbed | case_error | 5 | 5 | 51.22 | 39.00 | 82.33 | 91.77 | 13.00 | 100.00 | 17/48/0 |
| perturbed | char_typo | 5 | 5 | 52.40 | 52.00 | 87.24 | 91.28 | 13.20 | 100.00 | 17/49/0 |
| perturbed | ne_swap | 4 | 4 | 54.50 | 53.00 | 91.04 | 90.90 | 14.50 | 100.00 | 18/40/0 |
| perturbed | num_swap | 5 | 5 | 46.02 | 60.00 | 74.80 | 92.52 | 11.80 | 100.00 | 16/43/0 |
| perturbed | parenthetical_delete | 4 | 4 | 46.25 | 47.00 | 72.35 | 92.77 | 12.25 | 100.00 | 15/34/0 |
| perturbed | punct_add | 5 | 5 | 46.06 | 51.00 | 73.08 | 92.69 | 12.20 | 100.00 | 18/43/0 |
| perturbed | punct_delete | 5 | 5 | 53.82 | 43.10 | 90.05 | 91.00 | 14.00 | 100.00 | 20/50/0 |
| perturbed | sentence_delete | 5 | 5 | 48.00 | 40.00 | 84.04 | 91.60 | 12.00 | 100.00 | 15/45/0 |
| perturbed | sentence_duplicate | 5 | 5 | 49.00 | 45.00 | 79.55 | 92.04 | 13.00 | 100.00 | 20/45/0 |
| perturbed | sentence_truncate | 4 | 4 | 39.75 | 42.50 | 61.79 | 93.82 | 12.75 | 100.00 | 24/27/0 |
| perturbed | span_repeat | 5 | 5 | 59.20 | 57.00 | 96.14 | 90.39 | 14.40 | 100.00 | 16/56/0 |
| perturbed | unrelated_insert | 5 | 5 | 42.60 | 41.00 | 66.89 | 93.31 | 9.00 | 100.00 | 8/36/1 |
| perturbed | untranslated_insert | 5 | 5 | 37.60 | 33.00 | 60.66 | 93.93 | 10.40 | 100.00 | 18/34/0 |
| perturbed | word_drop | 5 | 5 | 46.60 | 43.00 | 74.83 | 92.52 | 12.20 | 100.00 | 18/43/0 |
| perturbed | word_swap | 5 | 5 | 52.40 | 49.00 | 82.12 | 91.79 | 12.40 | 100.00 | 12/50/0 |

**Clean seeds (false-positive check)**

| tier | n | flagged | FPR % | mean pen. | median pen. | mean errs |
|---|---:|---:|---:|---:|---:|---:|
| cx_pe | 5 | 5 | 100.00 | 59.20 | 43.00 | 14.40 |

**Judge vs construction gold**

| scope | gold rows | flagged | detection % | Spearman | mean gold | mean judge | delta | ratio | judge/gold errs | sev exact % | sev ±1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| all | 147 | 147 | 100.00 | -0.30 | 9.70 | 45.32 | 35.62 | 4.67 | 10.88/1.00 | 61.90 | 100.00 |
| doc_stress | 30 | 30 | 100.00 | -0.29 | 21.67 | 30.63 | 8.97 | 1.41 | 4.23/1.00 | 83.33 | 100.00 |
| llm_perturbed | 45 | 45 | 100.00 | 0.02 | 9.44 | 50.15 | 40.71 | 5.31 | 12.80/1.00 | 51.11 | 100.00 |
| perturbed | 72 | 72 | 100.00 | -0.09 | 4.88 | 48.42 | 43.55 | 9.93 | 12.44/1.00 | 59.72 | 100.00 |

**Paired effects (delta = other - base; negative = other judged better)**

| base | other | pairs | docs | base mean | other mean | mean delta | median delta | better/tie/worse | worse % |
|---|---|---|---|---|---|---|---|---|---|
| cx_pe | agent_improved | 5 | 5 | 59.20 | 28.04 | -31.16 | -15.00 | 5/0/0 | 0.00 |
| cx_pe | cx_mt | 5 | 5 | 59.20 | 63.20 | 4.00 | 19.00 | 2/0/3 | 60.00 |
| cx_pe | perturbed | 72 | 5 | 60.08 | 48.42 | -11.66 | -12.00 | 50/3/19 | 26.39 |
| cx_pe | llm_perturbed | 45 | 5 | 59.78 | 50.15 | -9.63 | -9.00 | 32/1/12 | 26.67 |
| cx_pe | doc_stress | 30 | 5 | 59.20 | 30.63 | -28.57 | -18.00 | 28/1/1 | 3.33 |

### anchored-en-cs-de-v1

| tier | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|
| agent_improved | 6 | 6 | 32.33 | 30.00 | 18.63 | 98.14 | 9.00 | 100.00 | 19/35/0 |
| anchor_clean | 3 | 3 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0/0/0 |
| anchor_doc_stress | 18 | 18 | 18.33 | 25.00 | 4172.9 | 82.71 | 1.00 | 100.00 | 0/6/12 |
| anchor_perturbed | 42 | 42 | 2.19 | 1.00 | 0.95 | 99.90 | 1.02 | 97.62 | 29/14/0 |
| cx_mt | 3 | 3 | 48.00 | 37.00 | 70.32 | 92.97 | 12.00 | 100.00 | 9/27/0 |
| cx_pe | 6 | 6 | 52.33 | 44.50 | 30.67 | 96.93 | 13.67 | 100.00 | 24/58/0 |
| doc_stress | 36 | 36 | 32.48 | 25.00 | 4183.7 | 81.63 | 4.72 | 100.00 | 40/106/24 |
| llm_perturbed | 30 | 30 | 50.80 | 45.00 | 30.30 | 96.97 | 13.37 | 100.00 | 120/281/0 |
| perturbed | 90 | 90 | 52.97 | 45.50 | 31.39 | 96.86 | 14.38 | 100.00 | 429/864/1 |

**By language and tier**

| lang | tier | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|---|
| cs | agent_improved | 3 | 3 | 38.00 | 37.00 | 24.10 | 97.59 | 10.00 | 100.00 | 9/21/0 |
| cs | cx_mt | 3 | 3 | 48.00 | 37.00 | 70.32 | 92.97 | 12.00 | 100.00 | 9/27/0 |
| cs | cx_pe | 3 | 3 | 62.33 | 54.00 | 41.41 | 95.86 | 15.67 | 100.00 | 12/35/0 |
| cs | doc_stress | 18 | 18 | 32.06 | 25.00 | 4185.2 | 81.48 | 4.56 | 100.00 | 18/52/12 |
| cs | llm_perturbed | 15 | 15 | 57.27 | 60.00 | 39.00 | 96.10 | 14.40 | 100.00 | 55/161/0 |
| cs | perturbed | 45 | 45 | 63.12 | 53.00 | 41.39 | 95.86 | 15.78 | 100.00 | 181/528/1 |
| de | agent_improved | 3 | 3 | 26.67 | 23.00 | 13.16 | 98.68 | 8.00 | 100.00 | 10/14/0 |
| de | cx_pe | 3 | 3 | 42.33 | 30.00 | 19.94 | 98.01 | 11.67 | 100.00 | 12/23/0 |
| de | doc_stress | 18 | 18 | 32.89 | 25.00 | 4182.3 | 81.77 | 4.89 | 100.00 | 22/54/12 |
| de | llm_perturbed | 15 | 15 | 44.33 | 38.00 | 21.60 | 97.84 | 12.33 | 100.00 | 65/120/0 |
| de | perturbed | 45 | 45 | 42.82 | 40.00 | 21.39 | 97.86 | 12.98 | 100.00 | 248/336/0 |
| en | anchor_clean | 3 | 3 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0/0/0 |
| en | anchor_doc_stress | 18 | 18 | 18.33 | 25.00 | 4172.9 | 82.71 | 1.00 | 100.00 | 0/6/12 |
| en | anchor_perturbed | 42 | 42 | 2.19 | 1.00 | 0.95 | 99.90 | 1.02 | 97.62 | 29/14/0 |

**By tier and anchor scope**

| tier | scope | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|---|
| agent_improved | anchored | 6 | 6 | 32.33 | 30.00 | 18.63 | 98.14 | 9.00 | 100.00 | 19/35/0 |
| anchor_clean | anchor_source | 3 | 3 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0/0/0 |
| anchor_doc_stress | anchor_source | 18 | 18 | 18.33 | 25.00 | 4172.9 | 82.71 | 1.00 | 100.00 | 0/6/12 |
| anchor_perturbed | anchor_local | 28 | 28 | 1.49 | 1.00 | 0.61 | 99.94 | 1.04 | 96.43 | 24/5/0 |
| anchor_perturbed | anchored | 14 | 14 | 3.57 | 5.00 | 1.64 | 99.84 | 1.00 | 100.00 | 5/9/0 |
| cx_mt | language_local | 3 | 3 | 48.00 | 37.00 | 70.32 | 92.97 | 12.00 | 100.00 | 9/27/0 |
| cx_pe | language_local | 6 | 6 | 52.33 | 44.50 | 30.67 | 96.93 | 13.67 | 100.00 | 24/58/0 |
| doc_stress | language_local | 36 | 36 | 32.48 | 25.00 | 4183.7 | 81.63 | 4.72 | 100.00 | 40/106/24 |
| llm_perturbed | language_local | 30 | 30 | 50.80 | 45.00 | 30.30 | 96.97 | 13.37 | 100.00 | 120/281/0 |
| perturbed | anchored | 34 | 34 | 55.36 | 43.50 | 33.71 | 96.63 | 14.71 | 100.00 | 154/346/0 |
| perturbed | language_local | 56 | 56 | 51.53 | 46.00 | 29.99 | 97.00 | 14.18 | 100.00 | 275/518/1 |

**By operation**

| tier | op | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_doc_stress | doc_duplicate | 3 | 3 | 5.00 | 5.00 | 1.08 | 99.89 | 1.00 | 100.00 | 0/3/0 |
| anchor_doc_stress | doc_empty | 3 | 3 | 25.00 | 25.00 | 25000.0 | 0.00 | 1.00 | 100.00 | 0/0/3 |
| anchor_doc_stress | doc_gibberish | 3 | 3 | 25.00 | 25.00 | 10.85 | 98.92 | 1.00 | 100.00 | 0/0/3 |
| anchor_doc_stress | doc_shuffle | 3 | 3 | 25.00 | 25.00 | 10.85 | 98.92 | 1.00 | 100.00 | 0/0/3 |
| anchor_doc_stress | doc_tail_truncate | 3 | 3 | 5.00 | 5.00 | 3.35 | 99.66 | 1.00 | 100.00 | 0/3/0 |
| anchor_doc_stress | doc_unrelated | 3 | 3 | 25.00 | 25.00 | 11.21 | 98.88 | 1.00 | 100.00 | 0/0/3 |
| anchor_perturbed | case_error | 3 | 3 | 0.73 | 1.00 | 0.36 | 99.96 | 1.33 | 100.00 | 4/0/0 |
| anchor_perturbed | char_typo | 3 | 3 | 1.00 | 1.00 | 0.43 | 99.96 | 1.00 | 100.00 | 3/0/0 |
| anchor_perturbed | ne_swap | 3 | 3 | 5.00 | 5.00 | 2.17 | 99.78 | 1.00 | 100.00 | 0/3/0 |
| anchor_perturbed | num_swap | 3 | 3 | 3.67 | 5.00 | 1.79 | 99.82 | 1.00 | 100.00 | 1/2/0 |
| anchor_perturbed | parenthetical_delete | 3 | 3 | 1.00 | 1.00 | 0.43 | 99.96 | 1.00 | 100.00 | 3/0/0 |
| anchor_perturbed | punct_add | 3 | 3 | 0.10 | 0.10 | 0.04 | 100.00 | 1.00 | 100.00 | 3/0/0 |
| anchor_perturbed | punct_delete | 3 | 3 | 0.10 | 0.10 | 0.04 | 100.00 | 1.00 | 100.00 | 3/0/0 |
| anchor_perturbed | sentence_delete | 3 | 3 | 5.00 | 5.00 | 2.19 | 99.78 | 1.00 | 100.00 | 0/3/0 |
| anchor_perturbed | sentence_duplicate | 3 | 3 | 1.00 | 1.00 | 0.43 | 99.96 | 1.00 | 100.00 | 3/0/0 |
| anchor_perturbed | sentence_truncate | 3 | 3 | 3.67 | 5.00 | 1.52 | 99.85 | 1.00 | 100.00 | 1/2/0 |
| anchor_perturbed | span_repeat | 3 | 3 | 2.33 | 1.00 | 0.81 | 99.92 | 1.00 | 100.00 | 2/1/0 |
| anchor_perturbed | unrelated_insert | 3 | 3 | 5.00 | 5.00 | 2.16 | 99.79 | 1.00 | 100.00 | 0/3/0 |
| anchor_perturbed | word_drop | 3 | 3 | 1.33 | 1.00 | 0.61 | 99.94 | 1.33 | 100.00 | 4/0/0 |
| anchor_perturbed | word_swap | 3 | 3 | 0.67 | 1.00 | 0.34 | 99.97 | 0.67 | 66.67 | 2/0/0 |
| doc_stress | doc_duplicate | 6 | 6 | 48.83 | 45.00 | 14.85 | 98.51 | 11.50 | 100.00 | 13/56/0 |
| doc_stress | doc_empty | 6 | 6 | 25.00 | 25.00 | 25000.0 | 0.00 | 1.00 | 100.00 | 0/0/6 |
| doc_stress | doc_gibberish | 6 | 6 | 25.00 | 25.00 | 15.49 | 98.45 | 1.00 | 100.00 | 0/0/6 |
| doc_stress | doc_shuffle | 6 | 6 | 25.00 | 25.00 | 15.49 | 98.45 | 1.00 | 100.00 | 0/0/6 |
| doc_stress | doc_tail_truncate | 6 | 6 | 45.18 | 40.05 | 40.74 | 95.93 | 12.67 | 100.00 | 27/49/0 |
| doc_stress | doc_unrelated | 6 | 6 | 25.83 | 25.00 | 15.82 | 98.42 | 1.17 | 100.00 | 0/1/6 |
| llm_perturbed | llm_antonym | 6 | 6 | 41.33 | 36.50 | 23.51 | 97.65 | 12.00 | 100.00 | 28/44/0 |
| llm_perturbed | llm_hypernym | 6 | 6 | 45.00 | 47.50 | 26.55 | 97.34 | 12.33 | 100.00 | 25/49/0 |
| llm_perturbed | llm_mask_infill | 6 | 6 | 53.33 | 43.50 | 33.93 | 96.61 | 14.00 | 100.00 | 25/59/0 |
| llm_perturbed | llm_negation | 6 | 6 | 61.68 | 54.00 | 37.51 | 96.25 | 15.17 | 100.00 | 21/70/0 |
| llm_perturbed | llm_tense | 6 | 6 | 52.67 | 51.00 | 29.98 | 97.00 | 13.33 | 100.00 | 21/59/0 |
| perturbed | case_error | 6 | 6 | 43.83 | 34.50 | 25.91 | 97.41 | 11.83 | 100.00 | 23/48/0 |
| perturbed | char_typo | 6 | 6 | 56.83 | 51.00 | 32.72 | 96.73 | 15.50 | 100.00 | 31/62/0 |
| perturbed | ne_swap | 6 | 6 | 47.50 | 38.00 | 28.68 | 97.13 | 12.17 | 100.00 | 20/53/0 |
| perturbed | num_swap | 6 | 6 | 75.85 | 50.00 | 44.45 | 95.55 | 20.00 | 100.00 | 36/84/0 |
| perturbed | parenthetical_delete | 6 | 6 | 55.68 | 51.05 | 33.15 | 96.68 | 15.17 | 100.00 | 30/61/0 |
| perturbed | punct_add | 6 | 6 | 44.68 | 45.55 | 26.03 | 97.39 | 13.50 | 100.00 | 34/47/0 |
| perturbed | punct_delete | 6 | 6 | 64.70 | 56.00 | 38.78 | 96.12 | 16.33 | 100.00 | 25/73/0 |
| perturbed | sentence_delete | 6 | 6 | 55.33 | 40.50 | 34.23 | 96.58 | 14.00 | 100.00 | 22/62/0 |
| perturbed | sentence_duplicate | 6 | 6 | 51.52 | 48.50 | 32.53 | 96.75 | 13.67 | 100.00 | 25/57/0 |
| perturbed | sentence_truncate | 6 | 6 | 51.17 | 52.50 | 30.74 | 96.93 | 15.17 | 100.00 | 37/54/0 |
| perturbed | span_repeat | 6 | 6 | 42.00 | 41.00 | 24.30 | 97.57 | 12.00 | 100.00 | 27/45/0 |
| perturbed | unrelated_insert | 6 | 6 | 51.52 | 43.55 | 29.02 | 97.10 | 13.00 | 100.00 | 25/52/1 |
| perturbed | untranslated_insert | 6 | 6 | 45.17 | 46.00 | 25.90 | 97.41 | 13.17 | 100.00 | 31/48/0 |
| perturbed | word_drop | 6 | 6 | 64.50 | 45.00 | 37.25 | 96.28 | 17.17 | 100.00 | 32/71/0 |
| perturbed | word_swap | 6 | 6 | 44.33 | 43.00 | 27.22 | 97.28 | 13.00 | 100.00 | 31/47/0 |

**Clean seeds (false-positive check)**

| tier | n | flagged | FPR % | mean pen. | median pen. | mean errs |
|---|---:|---:|---:|---:|---:|---:|
| cx_pe | 6 | 6 | 100.00 | 52.33 | 44.50 | 13.67 |
| anchor_clean | 3 | 0 | 0.00 | 0.00 | 0.00 | 0.00 |

**Judge vs construction gold**

| scope | gold rows | flagged | detection % | Spearman | mean gold | mean judge | delta | ratio | judge/gold errs | sev exact % | sev ±1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| all | 216 | 215 | 99.54 | 0.05 | 10.20 | 36.49 | 26.29 | 3.58 | 8.92/1.00 | 66.51 | 100.00 |
| anchor_doc_stress | 18 | 18 | 100.00 | 0.63 | 21.67 | 18.33 | -3.33 | 0.85 | 1.00/1.00 | 83.33 | 100.00 |
| anchor_perturbed | 42 | 41 | 97.62 | 0.77 | 4.87 | 2.19 | -2.69 | 0.45 | 1.02/1.00 | 60.98 | 100.00 |
| doc_stress | 36 | 36 | 100.00 | -0.18 | 21.67 | 32.48 | 10.81 | 1.50 | 4.72/1.00 | 83.33 | 100.00 |
| llm_perturbed | 30 | 30 | 100.00 | 0.02 | 13.00 | 50.80 | 37.80 | 3.91 | 13.37/1.00 | 60.00 | 100.00 |
| perturbed | 90 | 90 | 100.00 | 0.04 | 4.88 | 52.97 | 48.09 | 10.86 | 14.38/1.00 | 61.11 | 100.00 |

**Paired effects (delta = other - base; negative = other judged better)**

| base | other | pairs | docs | base mean | other mean | mean delta | median delta | better/tie/worse | worse % |
|---|---|---|---|---|---|---|---|---|---|
| cx_pe | agent_improved | 6 | 6 | 52.33 | 32.33 | -20.00 | -16.50 | 5/0/1 | 16.67 |
| cx_pe | cx_mt | 3 | 3 | 62.33 | 48.00 | -14.33 | -8.00 | 2/0/1 | 33.33 |
| cx_pe | perturbed | 90 | 6 | 52.33 | 52.97 | 0.64 | 2.00 | 38/3/49 | 54.44 |
| cx_pe | llm_perturbed | 30 | 6 | 52.33 | 50.80 | -1.53 | -0.50 | 15/2/13 | 43.33 |
| cx_pe | doc_stress | 36 | 6 | 52.33 | 32.48 | -19.86 | -10.00 | 31/0/5 | 13.89 |
| cx_pe | perturbed[anchored] | 34 | 6 | 51.74 | 55.36 | 3.62 | 4.50 | 12/2/20 | 58.82 |
| cx_pe | perturbed[language_local] | 56 | 6 | 52.70 | 51.53 | -1.17 | 1.00 | 26/1/29 | 51.79 |
| anchor_clean | anchor_perturbed | 42 | 3 | 0.00 | 2.19 | 2.19 | 1.00 | 0/1/41 | 97.62 |
| anchor_clean | anchor_doc_stress | 18 | 3 | 0.00 | 18.33 | 18.33 | 25.00 | 0/0/18 | 100.00 |

**Paired effects — cs**

| base | other | pairs | docs | base mean | other mean | mean delta | median delta | better/tie/worse | worse % |
|---|---|---|---|---|---|---|---|---|---|
| cx_pe | agent_improved | 3 | 3 | 62.33 | 38.00 | -24.33 | -23.00 | 2/0/1 | 33.33 |
| cx_pe | cx_mt | 3 | 3 | 62.33 | 48.00 | -14.33 | -8.00 | 2/0/1 | 33.33 |
| cx_pe | perturbed | 45 | 3 | 62.33 | 63.12 | 0.79 | 2.00 | 22/0/23 | 51.11 |
| cx_pe | llm_perturbed | 15 | 3 | 62.33 | 57.27 | -5.06 | -32.00 | 10/0/5 | 33.33 |
| cx_pe | doc_stress | 18 | 3 | 62.33 | 32.06 | -30.27 | -29.00 | 16/0/2 | 11.11 |

**Paired effects — de**

| base | other | pairs | docs | base mean | other mean | mean delta | median delta | better/tie/worse | worse % |
|---|---|---|---|---|---|---|---|---|---|
| cx_pe | agent_improved | 3 | 3 | 42.33 | 26.67 | -15.67 | -10.00 | 3/0/0 | 0.00 |
| cx_pe | perturbed | 45 | 3 | 42.33 | 42.82 | 0.49 | 2.00 | 16/3/26 | 57.78 |
| cx_pe | llm_perturbed | 15 | 3 | 42.33 | 44.33 | 2.00 | 1.00 | 5/2/8 | 53.33 |
| cx_pe | doc_stress | 18 | 3 | 42.33 | 32.89 | -9.44 | -5.00 | 15/0/3 | 16.67 |

### wiki-5docs-en2is-v1-replay

| tier | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|
| agent_improved | 5 | 5 | 24.80 | 18.00 | 41.91 | 95.81 | 8.00 | 100.00 | 19/21/0 |
| cx_mt | 5 | 5 | 63.20 | 61.00 | 99.71 | 90.03 | 16.00 | 100.00 | 21/59/0 |
| cx_pe | 5 | 5 | 59.20 | 43.00 | 93.15 | 90.68 | 14.40 | 100.00 | 16/56/0 |
| doc_stress | 30 | 30 | 30.63 | 25.00 | 4206.6 | 79.34 | 4.23 | 100.00 | 29/78/20 |
| llm_perturbed | 46 | 46 | 50.27 | 46.50 | 80.96 | 91.90 | 13.04 | 100.00 | 171/429/0 |
| perturbed | 72 | 72 | 48.42 | 43.55 | 78.60 | 92.14 | 12.44 | 100.00 | 252/643/1 |

**By operation**

| tier | op | n | judged | mean pen. | median pen. | mean pen/1k | mean RQS clip | mean errs | flagged % | min/maj/crit |
|---|---|---|---|---|---|---|---|---|---|---|
| doc_stress | doc_duplicate | 5 | 5 | 46.00 | 42.00 | 38.04 | 96.20 | 10.80 | 100.00 | 10/44/0 |
| doc_stress | doc_empty | 5 | 5 | 25.00 | 25.00 | 25000.0 | 0.00 | 1.00 | 100.00 | 0/0/5 |
| doc_stress | doc_gibberish | 5 | 5 | 25.00 | 25.00 | 41.05 | 95.90 | 1.00 | 100.00 | 0/0/5 |
| doc_stress | doc_shuffle | 5 | 5 | 25.00 | 25.00 | 41.05 | 95.90 | 1.00 | 100.00 | 0/0/5 |
| doc_stress | doc_tail_truncate | 5 | 5 | 37.80 | 38.00 | 80.03 | 92.00 | 10.60 | 100.00 | 19/34/0 |
| doc_stress | doc_unrelated | 5 | 5 | 25.00 | 25.00 | 39.28 | 96.07 | 1.00 | 100.00 | 0/0/5 |
| llm_perturbed | llm_antonym | 5 | 5 | 47.60 | 40.00 | 76.91 | 92.31 | 12.40 | 100.00 | 18/44/0 |
| llm_perturbed | llm_aspect | 5 | 5 | 43.44 | 35.00 | 72.33 | 92.77 | 12.60 | 100.00 | 24/39/0 |
| llm_perturbed | llm_gender_pronoun | 1 | 1 | 49.00 | 49.00 | 79.55 | 92.05 | 13.00 | 100.00 | 4/9/0 |
| llm_perturbed | llm_hypernym | 5 | 5 | 46.80 | 34.00 | 73.77 | 92.62 | 12.40 | 100.00 | 19/43/0 |
| llm_perturbed | llm_interrogative | 5 | 5 | 62.24 | 56.00 | 101.18 | 89.88 | 14.60 | 100.00 | 13/60/0 |
| llm_perturbed | llm_mask_infill | 5 | 5 | 56.40 | 46.00 | 88.45 | 91.15 | 13.20 | 100.00 | 12/54/0 |
| llm_perturbed | llm_negation | 5 | 5 | 52.80 | 42.00 | 82.97 | 91.70 | 12.00 | 100.00 | 9/51/0 |
| llm_perturbed | llm_pos_shift | 5 | 5 | 49.00 | 40.00 | 79.10 | 92.09 | 13.80 | 100.00 | 25/44/0 |
| llm_perturbed | llm_preposition_article | 5 | 5 | 45.00 | 47.00 | 73.32 | 92.67 | 13.80 | 100.00 | 30/39/0 |
| llm_perturbed | llm_tense | 5 | 5 | 49.40 | 50.00 | 80.87 | 91.91 | 12.60 | 100.00 | 17/46/0 |
| perturbed | case_error | 5 | 5 | 51.22 | 39.00 | 82.33 | 91.77 | 13.00 | 100.00 | 17/48/0 |
| perturbed | char_typo | 5 | 5 | 52.40 | 52.00 | 87.24 | 91.28 | 13.20 | 100.00 | 17/49/0 |
| perturbed | ne_swap | 4 | 4 | 54.50 | 53.00 | 91.04 | 90.90 | 14.50 | 100.00 | 18/40/0 |
| perturbed | num_swap | 5 | 5 | 46.02 | 60.00 | 74.80 | 92.52 | 11.80 | 100.00 | 16/43/0 |
| perturbed | parenthetical_delete | 4 | 4 | 46.25 | 47.00 | 72.35 | 92.77 | 12.25 | 100.00 | 15/34/0 |
| perturbed | punct_add | 5 | 5 | 46.06 | 51.00 | 73.08 | 92.69 | 12.20 | 100.00 | 18/43/0 |
| perturbed | punct_delete | 5 | 5 | 53.82 | 43.10 | 90.05 | 91.00 | 14.00 | 100.00 | 20/50/0 |
| perturbed | sentence_delete | 5 | 5 | 48.00 | 40.00 | 84.04 | 91.60 | 12.00 | 100.00 | 15/45/0 |
| perturbed | sentence_duplicate | 5 | 5 | 49.00 | 45.00 | 79.55 | 92.04 | 13.00 | 100.00 | 20/45/0 |
| perturbed | sentence_truncate | 4 | 4 | 39.75 | 42.50 | 61.79 | 93.82 | 12.75 | 100.00 | 24/27/0 |
| perturbed | span_repeat | 5 | 5 | 59.20 | 57.00 | 96.14 | 90.39 | 14.40 | 100.00 | 16/56/0 |
| perturbed | unrelated_insert | 5 | 5 | 42.60 | 41.00 | 66.89 | 93.31 | 9.00 | 100.00 | 8/36/1 |
| perturbed | untranslated_insert | 5 | 5 | 37.60 | 33.00 | 60.66 | 93.93 | 10.40 | 100.00 | 18/34/0 |
| perturbed | word_drop | 5 | 5 | 46.60 | 43.00 | 74.83 | 92.52 | 12.20 | 100.00 | 18/43/0 |
| perturbed | word_swap | 5 | 5 | 52.40 | 49.00 | 82.12 | 91.79 | 12.40 | 100.00 | 12/50/0 |

**Clean seeds (false-positive check)**

| tier | n | flagged | FPR % | mean pen. | median pen. | mean errs |
|---|---:|---:|---:|---:|---:|---:|
| cx_pe | 5 | 5 | 100.00 | 59.20 | 43.00 | 14.40 |

**Judge vs construction gold**

| scope | gold rows | flagged | detection % | Spearman | mean gold | mean judge | delta | ratio | judge/gold errs | sev exact % | sev ±1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| all | 148 | 148 | 100.00 | -0.29 | 9.53 | 45.39 | 35.86 | 4.76 | 10.97/1.00 | 62.84 | 100.00 |
| doc_stress | 30 | 30 | 100.00 | -0.29 | 21.67 | 30.63 | 8.97 | 1.41 | 4.23/1.00 | 83.33 | 100.00 |
| llm_perturbed | 46 | 46 | 100.00 | 0.08 | 8.91 | 50.27 | 41.36 | 5.64 | 13.04/1.00 | 54.35 | 100.00 |
| perturbed | 72 | 72 | 100.00 | -0.09 | 4.88 | 48.42 | 43.55 | 9.93 | 12.44/1.00 | 59.72 | 100.00 |

**Paired effects (delta = other - base; negative = other judged better)**

| base | other | pairs | docs | base mean | other mean | mean delta | median delta | better/tie/worse | worse % |
|---|---|---|---|---|---|---|---|---|---|
| cx_pe | agent_improved | 5 | 5 | 59.20 | 24.80 | -34.40 | -27.00 | 4/0/1 | 20.00 |
| cx_pe | cx_mt | 5 | 5 | 59.20 | 63.20 | 4.00 | 19.00 | 2/0/3 | 60.00 |
| cx_pe | perturbed | 72 | 5 | 60.08 | 48.42 | -11.66 | -12.00 | 50/3/19 | 26.39 |
| cx_pe | llm_perturbed | 46 | 5 | 60.02 | 50.27 | -9.75 | -8.00 | 32/1/13 | 28.26 |
| cx_pe | doc_stress | 30 | 5 | 59.20 | 30.63 | -28.57 | -18.00 | 28/1/1 | 3.33 |

### wiki-5docs-en2is-v1_vs_wiki-5docs-en2is-v1-replay

| tier | live n | replay n | matched | identical input key | identical penalty | mean live | mean replay | mean delta (replay-live) | only live | only replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_improved | 5 | 5 | 5 | 0 | 0 | 28.04 | 24.80 | -3.24 | 0 | 0 |
| cx_mt | 5 | 5 | 5 | 5 | 5 | 63.20 | 63.20 | 0.00 | 0 | 0 |
| cx_pe | 5 | 5 | 5 | 5 | 5 | 59.20 | 59.20 | 0.00 | 0 | 0 |
| doc_stress | 30 | 30 | 30 | 30 | 30 | 30.63 | 30.63 | 0.00 | 0 | 0 |
| llm_perturbed | 45 | 46 | 44 | 24 | 24 | 50.15 | 50.27 | 0.40 | 1 | 2 |
| perturbed | 72 | 72 | 72 | 72 | 72 | 48.42 | 48.42 | 0.00 | 0 | 0 |

**BETTER per document (live vs replay)**

| record_id | live pen. | replay pen. | delta (replay-live) | live errs | replay errs | identical input key |
|---|---:|---:|---:|---:|---:|---|
| en2is-1288174-better | 40.2 | 15.0 | -25.20 | 14 | 7 | False |
| en2is-2044571-better | 16.0 | 37.0 | 21.00 | 8 | 9 | False |
| en2is-2096638-better | 28.0 | 18.0 | -10.00 | 8 | 6 | False |
| en2is-2735663-better | 16.0 | 7.0 | -9.00 | 4 | 7 | False |
| en2is-3645134-better | 40.0 | 47.0 | 7.00 | 12 | 11 | False |

LLM-perturbed matched (doc,op): 44 (identical judge input: 24, mean delta replay-live: 0.40); only live: ['2096638:llm_gender_pronoun']; only replay: ['2044571:llm_aspect', '2735663:llm_aspect'].

---

## 5. Artifacts

- `data/evaluations/summary.json` — full summary: dedupe, usage, failures, per-dataset tiers/tiers_by_lang/tiers_by_scope/ops/clean_seeds/gold/gold_by_tier/effects/live_vs_replay, limitations.
- `data/evaluations/usage.json` — run + cumulative usage/cost, ledger totals, dedupe, failures.
- `data/evaluations/results/<dataset>.jsonl` — one row per dataset candidate: `record_id`, `doc_id`, `tier`, `lang`, `anchor_scope`, `op`, `judge_key`, `request_id`, `reused_in_run`, `judged`, `failure`, normalized `judge_errors` (with category/subcategory/weight), derived `judge_score`, gold scores, and unique-call `provenance`.
- `data/evaluations/judge_calls.jsonl` — append-only ledger of the 423 billed calls (tokens/cost/object ids/model/prompt version via summary); no secrets.
- `data/evaluations/summary_tables.md` — markdown rendering of the summary tables included in §4.
- `data/cache/judge/` — persistent judge content cache (OpenAIJSONBackend keyed by model/system/user/schema/effort/max tokens), git-ignored; reruns are free.

---

## 6. Limitations

1. **Single pass, not aggregated.** Research/01 recommends repeated sampling (GEMBA-MQM V2 uses 10 runs with outlier removal/RRWA) because single-pass MQM judgments are noisy; this run is one pass per unique input. Rerunning the same prompt would be free from cache but would not add samples.
2. **Same-model judge.** The judge (`gpt-6-luna`) is the same model family that generated BETTER and LLM-perturbed rows; self-preference/self-consistency bias could inflate BETTER scores and/or LLM-perturbation plausibility. No independent model key was available.
3. **Whole-document judge.** One call per document over long texts (up to ~23k characters source+target, ~3.5k words) can under-detect localized errors or over-flag in long documents; no sentence/segment alignment (FSP/SEGALE) and no per-segment aggregation; empty-target scoring uses the scorer's one-word minimum denominator.
4. **No human audit; gold is by construction.** Gold MQM penalties/types are fixed by perturbation design, not independent human annotations; BETTER/LLM-perturbed rows have no gold quality label. `cx_pe` "clean seeds" are assumed clean only — the judge finds real errors in them, so the 100% `cx_pe` FPR measures disagreement with the assumption (and baseline over-flagging), not necessarily false positives; `anchor_clean` 0% FPR is the cleaner false-positive check.
5. **Same-language anchored English rows** (`anchor_clean`/`anchor_perturbed`/`anchor_doc_stress`) are reference comparisons (English source vs English variant), not translations; their judge behaviour is cleaner than translation tiers, so anchored/5-doc consistency is partly limited to the structure of effects rather than absolute scores.
6. **Judge baseline & rating scale.** The judge reports ~9–11 errors per translated doc and penalty means 30–63; textual gold perturbations add 1 error. Additive whole-document penalties are length-dependent and cap gross doc-stress at one critical (25) unless the judge lists many sub-errors, which is why doc-stress means can be below `cx_pe`.
7. **Small n.** 5 live documents, 3 anchored documents (3 cs + 3 de targets), 2–6 rows per op; paired effects are descriptive (no significance tests, no confidence intervals).
8. **Cost model.** Evaluation cost is an estimate from reported tokens at standard rates with cache-write 1.25×; 2,607,162 of 2,608,431 input tokens (99.95%) were reported as `cache_write_tokens` (1,269 regular input tokens; each unique prompt sent once), and `cached_input_tokens` was 0, so no prompt-cache discount was realized. Verify against the OpenAI dashboard.
9. **Not wired into `synth-mqm` CLI**; invocation is via `scripts/evaluate_datasets.py` (the task allowed a script).

### Recommended follow-up

- Add repeated sampling (e.g., 3–10 runs, majority/variance or RRWA aggregation) or segment-level judging (GEMBA-MQM V2 / FSP) to reduce whole-document noise and enable detection of localized perturbations on translated text.
- Add a human-audited subset (especially flagged `cx_pe` errors and BETTER edits) to calibrate whether the judge's baseline penalties are genuine; consider a second/independent judge model to test self-preference.
- Use judge residuals (judge penalty of perturbed row minus judge penalty of its own doc's `cx_pe`) or a clean-anchor comparison for tier separation rather than raw penalties; current raw penalties on translated text do not separate WORSE from DEFAULT.
- Revisit `cx_pe` "clean seed" labeling (`clean_seed_assumed` is accurate; it should not be treated as judge-verified clean).

---

## 7. Reproduce / verification

```powershell
cd D:\jobs\Jobs\Synthmqm\synth-mqm
uv run pytest -q
uv run ruff check synth_mqm/evaluate.py scripts/evaluate_datasets.py tests/test_evaluate.py synth_mqm/cli.py synth_mqm/reader.py scripts/validate_dataset.py scripts/export_dataset.py scripts/build_replay_fixture.py scripts/make_reader.py synth_mqm/anchored.py tests/
uv run python scripts/evaluate_datasets.py --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --render-markdown data/evaluations/summary_tables.md
```

Expected validation state at commit time: full suite 60 passed; scoped ruff clean; both live validators (plain + `--env-file .env` secret scan) OK; live 5-doc export sha256 `d8ea33809d50294e29449a8d88a5c03742a8cd85242bfcf65b85ed97d994e883` (192,521 B); replay export `1b2f61c1519927426aa03b26714e2d4861a33c5d1ba701308acd35b31cea00ab` and anchored export `21bfcfaad54db9bdd6cb8a99b3689dcd706e01ad9df9ff087e1aaf159d034972` unchanged.
