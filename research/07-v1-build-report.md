# v1 build report — uv pipeline + gpt-6-luna integration + 5-document dataset

Date: 2026-12-16 (updated 23:55 UTC after the QC/guide audit). Code: `b351359` (uv pipeline) → `69dca0c`/`13e64e8`/`3eabae3` (review fixes) → `def4f0e` (rebuilt replay dataset) → `f1be0b2` (Batch API backend) → **QC-fix commit: `10bd915`**. Scope: research refresh → production pipeline (uv) → small 5-Wikipedia-document dataset across 5 topics → independent agent reviews (research/design, code, dataset, QC/guide).

## 1. TL;DR

- **Done:** uv-managed project (`pyproject.toml`, `uv.lock`, `.python-version` = Python 3.12), console entry `synth-mqm`, OpenAI **`gpt-6-luna`** backend with two live transports — synchronous Chat Completions (`--backend openai`) and **Batch API (`--backend openai-batch`, 50% cheaper, journaled/resumable, retries/backoff, per-request failures become logged rejections)** — both with Structured Outputs + `json_object` fallback (schema embedded per attempt), reasoning-effort/temperature rules, content cache, usage incl. cached/cache-write/reasoning tokens, cost estimate incl. cache-write premium and rejected/refused/truncated calls; explicit offline **replay** backend; Wikipedia topic classifier + diverse selection; BETTER (edit-only `improve-v2` contract) / DEFAULT / WORSE builder; atomic dataset finalization; dataset validator; deterministic export script; **36 tests**, ruff-clean.
- **Dataset currently on disk (canonical `wiki-5docs-en2is-v1`):** replay build v2 — **5 Wikipedia CX documents, 5 topics** (Medicine & Health, Business & economics, Geography & environment, History, Literature & writing), **163 candidate rows**: 5 clean PE, 5 raw MT (unlabeled), 5 BETTER claimed improvements (61 edits), 72 deterministic perturbed (`gold_by_construction`), 46 LLM-perturbed (`llm_generated_pending_audit`), 30 doc-level stress (`gold_by_construction`); prompt versions improve `improve-v2`, perturb `perturb-v1`; `backend: replay`, provider `subagent_fallback`, cost $0 — **not live luna**. A byte-identical archive exists at `data/datasets/wiki-5docs-en2is-v1-replay/`.
- **Exports** (via `scripts/export_dataset.py`, deterministic zip + correctly named sha256 sidecar): `data/exports/wiki-5docs-en2is-v1.zip` (`sha256 7b1c7f0445d8d42191354f7de05e74b1e47e55e2b702ca892ea4f8f9eb1c558d`) and `data/exports/wiki-5docs-en2is-v1-replay.zip` (`sha256 1b2f61c1519927426aa03b26714e2d4861a33c5d1ba701308acd35b31cea00ab`).
- **API key / live luna status:** the original `.env` key had expired (401) so the first v1 dataset was built with `--backend replay`. The user supplied a **fresh key**; live `gpt-6-luna` calls now work: sync probe cost **$0.00643**, Batch API probe (`batch_6b23092ebd94819093bfd837f3d42e51`) cost **$0.00051** at batch rates. The live batch build's BETTER job (`batch_6b23098192a081909aa0307cd059e61c`, 4 uncached requests) has been **queued (`in_progress`) for >2 h** (variance of the Batch queue: one 1-request probe job completed in 69 s). The first live attempt was launched before the batch-journal/resume code existed and will hit its 2 h poll timeout; the pending job can be attached with `--batch-resume batch_6b23098192a081909aa0307cd059e61c` using the current code, or regenerated with the sync backend (~10–20 min). **Until a live build exits 0 and atomically replaces the folder, the dataset on disk is the replay build.**
- **Scope:** no MQM judge/annotation pass this iteration ("no need to do mqm so far"); construction labels, claimed-improvement status and pending-audit flags are explicit.
- **Reviews:** four independent subagent reviews, findings and dispositions in `research/reviews/01`–`04`.

## 2. Research refresh (`research/06-production-pipeline-research.md`)

- **`luna` = `gpt-6-luna`**: Standard $0.10 input / $0.50 output / $1M tokens, cached input $0.01 / $1M, cache writes 1.25× input; **Batch API 50% off: $0.05 in / $0.25 out / $1M, cached input $0.005**; Structured Outputs supported; Chat Completions requests sent synchronously or through Batch (`/v1/chat/completions`); `reasoning_effort` ∈ {none, low (used), medium (default if omitted — always sent explicitly), high, xhigh, max}; `temperature`/`top_p`/`logprobs` only accepted with `reasoning_effort="none"` (temperature omitted when reasoning is on, with 400 fallbacks); use `max_completion_tokens`; reasoning tokens billed as output (`completion_tokens_details.reasoning_tokens`); live usage also reports `prompt_tokens_details.cache_write_tokens`.
- **Structured Outputs practice:** strict schemas (object root, all fields required, nullable via `null`, `additionalProperties:false`), business-rule validation + validator-feedback retries, explicit refusal / `finish_reason="length"` / content-filter handling; `json_object` fallback embeds the schema in the system prompt of every attempt.
- **Cost model (estimate from reported usage):** `cost = (regular_input + 1.25×cache_write_tokens)×$0.10/1M + cached_input×$0.01/1M + output×$0.50/1M`, `regular_input = input − cached − cache_write`, output includes reasoning tokens; ×0.5 for Batch. Unknown-model usage is flagged (`cost_complete=false`, `unpriced_calls`) rather than silently counted as $0. Verify against the OpenAI dashboard for real billing.
- **Topic diversity:** auditable keyword rules over real English Wikipedia categories + short descriptions (cached, `Retry-After` backoff, no retries on permanent 4xx/missing pages), custom coarse labels mapped to the ORES taxonomy, raw categories/scores stored per document. Default 5-topic mix: Medicine & Health, Business & economics, Geography & environment, History, Literature & writing (all available in the 21-doc en→is pilot).
- **Batch API:** implemented as `--backend openai-batch` with JSONL upload, poll, output/error download, 24 h window, 50k-request/200 MB limits (guarded), journal/resume clock, semantic-retry follow-up rounds, cache-hit filtering, per-request failure outcomes, batch-rate billing, artifacts under `data/cache/llm_batch/`.

## 3. Engineering changes

| Area | Files | Notes |
|---|---|---|
| uv project | `pyproject.toml`, `uv.lock`, `.python-version`, `LICENSE` (MIT code), `.env.example`, `.gitignore` | `uv sync --locked` (Python 3.12); console script `synth-mqm`; `.env` ignored + `.env.example` allowed; `requirements.txt` removed |
| LLM backends | `synth_mqm/llm.py` | `OpenAIJSONBackend` (sync): `gpt-6-luna` default + `luna` alias, `OPENAI_MODEL` env honored, json_schema→json_object fallback with schema embedded per attempt, adaptive max_tokens/reasoning/temperature fallbacks, refusal/length/content_filter handling, auth/permission/404 non-retryable, 429/5xx/timeout retries with backoff, cache key v2, unique temp cache writes, usage incl. cached/cache-write/reasoning tokens + cost estimate (cache-write 1.25×). **`OpenAIBatchBackend` (`openai-batch`)**: one JSONL/Batch job per stage per round (cache hits excluded), poll/download with retries/backoff, 24 h timeout default, journal (`batch_journal.jsonl`) written before/while polling, `--batch-resume` by id, per-request error-file/400/429-5xx-exhaustion/missing-output/non-completed-job → `LLMValidationError` rejected outcomes with batch provenance instead of aborting the build, semantic-retry rounds as follow-up batches, narrow style fallback, 50k/200 MB guards, batch-rate billing; `LLMValidationError` carries billed usage/cost/attempts, raw `response_text`, `batch`/`batch_id`. `run_json_requests(backend, requests)` executes `JSONRequest` lists on sync/batch/replay. `ReplayBackend` keyed by request_id with provider/model labels. |
| BETTER | `synth_mqm/improve.py` | Prompt version `improve-v2`; **edit-only schema** `{doc_id, edits[{original, improved, category, severity, reason}]}` — the improved text is reconstructed mechanically by applying edits to DEFAULT; validator: unique verbatim originals, allowed category/severity + reason, first, no structural rewrite (similarity ≥0.75), paragraph-break preservation, no-op entries (`original == improved`) ignored only when their metadata is valid and counted (`ignored_noop_edits`); legacy payloads with `improved_text` still accepted if they equal the reconstruction; rows carry normalized edits + `validation.ignored_noop_edits`, no wall-clock timestamps |
| WORSE (LLM) | `synth_mqm/llm_perturb.py` | 15-op DEMETR/SMAUG-inspired catalogue; prompt/schema (`edited_sentence`, `note`, `skip`, `reason`); deterministic sentence choice per (seed, doc, ops); validator (single line, differs, similarity ≥0.55, no new bracket chars, skip requires non-empty reason and no edited sentence); `single_edit_region` word-boundary spans; rows store `original_sentence` + `edited_sentence` + provenance |
| WORSE (deterministic) | `synth_mqm/perturb.py`, `synth_mqm/doc_stress.py` | `split_sentences` citation-aware (`.[1][2]`) and guards abbreviations/ordinals/initials (`s.s.`, `D.Phil.`, `25. september`, `Thomas W.`); `_entity_spans` token-boundary + abbreviation/stopword/hyphen guards; 15 deterministic batch 1–2 ops + 6 doc-stress variants with exact MQM spans/weights/scores |
| Topics/selection | `synth_mqm/topics.py` | Metadata fetch/cache/backoff, graceful per-doc fallback to `Other` with recorded error, deterministic classifier (`tests/test_topics.py` golden on real categories), selection (explicit topics deduped & capped by `--num-docs`, `auto`, `--doc-ids` fetching only chosen docs, fallback fill, unfilled reported) |
| Orchestrator/CLI | `synth_mqm/pipeline.py`, `synth_mqm/cli.py` | `synth-mqm build-dataset` (backend `{openai,openai-batch,replay}`, batch poll interval/timeout/resume, topics/doc-ids/num-docs/seed/model/reasoning-effort/llm-ops/no-llm/token budgets/semantic retries), `render`; both LLM stages build `JSONRequest` lists via `run_json_requests`; staged output dir → atomic swap, reader failure fails the build; `--no-llm` needs no API client; URL normalization; reproduce commands serialize non-default flags (incl. `--backend openai-batch` and non-default batch flags); manifest embeds selection/wiki metadata/counts/hashes/usage/config/batch history/`resumed_batch_ids`; `usage.json` per-call tokens (incl. cache-write)/status/cost/batch ids incl. rejects, `cost_complete`; `audit_sheet.csv` one row per BETTER edit + per LLM row with `[[marked]]` context; REPORT provenance-first, batch job ids + 50% batch price, label trust, applied/N yields, failures |
| Reader | `synth_mqm/reader.py` (+ thin `scripts/make_reader.py`) | Dataset mode and legacy pilot mode; backend/replay provenance banner; BETTER/LLM card provenance; selected-vs-pilot counts; topic badges; doc-stress cards |
| Tools | `scripts/build_replay_fixture.py`, `scripts/validate_dataset.py`, `scripts/export_dataset.py` | Fixture builder strict (fails on missing/duplicate/unknown results unless `--allow-missing`, uses current prompt versions); validator checks hashes/counts/topics/labels/span invariants/usage consistency/failures equality/BETTER reconstruction + no surviving no-ops/LLM sentence & span invariants/URL sanity/prompt versions vs request ids (calls + row provenance)/batch provenance/secret scan (loads `.env`); export script writes deterministic zip + correctly named sha256 sidecar and verifies entries |
| Tests | `tests/test_validators.py`, `test_topics.py`, `test_llm.py`, `test_pipeline_e2e.py` | **36 passed**; ruff clean on `synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py scripts/export_dataset.py`. Includes mocked sync + Batch API tests (JSONL bodies, polling, cache, batch pricing incl. cache-write premium, semantic/style retries, timeout journal + resume, failed status partial output, transient upload/poll retries, error-file rejected outcomes, rejection billing/provenance), mocked batch pipeline build, real-fixture replay rebuild regression, export script test |

Validation commands: `uv run pytest -q` → 36 passed; `uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py scripts/export_dataset.py` → all checks passed; `uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1` → OK (5 docs, 163 candidates).

## 4. Dataset v1 — `wiki-5docs-en2is-v1` (current canonical = replay build v2)

Location: `data/datasets/wiki-5docs-en2is-v1/` (git-ignored; created `2026-12-16T23:48:59Z` from the regenerated replay fixture). Archive copy: `data/datasets/wiki-5docs-en2is-v1-replay/` (identical `candidates.jsonl`). Export: `data/exports/wiki-5docs-en2is-v1.zip` (`sha256 7b1c7f04…c558d`), replay archive `data/exports/wiki-5docs-en2is-v1-replay.zip` (`sha256 1b2f61c1…00ab`). Rebuild reproducibility: two replay builds >2 s apart produced byte-identical `documents.jsonl`, `candidates.jsonl`, `audit_sheet.csv` and `reader.html`.

**LLM provenance:** backend `replay`, provider `subagent_fallback`, model `subagent-fallback`; 55 requests logged, 51 accepted (5 improve + 46 llm_perturb), 4 skipped, 0 rejected, 0 tokens, cost $0 (recorded responses; NOT live luna output). Prompt versions: improve `improve-v2`, perturb `perturb-v1`. File hashes: `documents.jsonl` (161,649 B, sha256 `fb902ca9…a43b6`), `candidates.jsonl` (163 rows, 1,124,977 B, sha256 `6b9fa975…93c92`).

### Documents (selected deterministically, one per requested topic)

| doc_id | topic | source title | target title | src words | tgt words | sections | MT engines | classifier score |
|---:|---|---|---|---:|---:|---:|---|---|
| 1288174 | Medicine & Health | Audiology | Heyrnarfræði | 633 | 508 | 10 | Google ×10 | 10 |
| 2096638 | Business & economics | Marginal cost | Jaðarkostnaður | 679 | 628 | 13 | Flores ×13 | 6 |
| 2044571 | Geography & environment | Bernardo O'Higgins National Park | Bernardo O'Higgins þjóðgarður | 745 | 560 | 16 | Flores ×16 | 10 |
| 3645134 | History | Timothy Snyder | Timothy Snyder | 920 | 616 | 14 | MinT ×14 | 9 |
| 2735663 | Literature & writing | Johan Harstad | Johan Harstad | 933 | 807 | 9 | MinT ×9 | 6 |

Selected stats: source words median 745 / p90 920 / max 933; target words median 616; sections median 13; PE edit-rate (proxy) median 0.61; MT engines Google 10, Flores 29, MinT 23. CX snapshot `20261211`; pilot funnel 21 passing filters / 858 reconstructed. Attribution URLs normalized (Timothy Snyder `https://en.wikipedia.org/wiki/Timothy_Snyder`, `https://is.wikipedia.org/wiki/Timothy_Snyder`).

### Candidate counts (163 rows)

| candidate_kind | rows | label_status | trust |
|---|---:|---|---|
| `cx_pe` (DEFAULT human post-edit) | 5 | `clean_seed_assumed` | assumed clean seed |
| `cx_mt` (raw CX MT) | 5 | `unlabeled_proxy_only` | unlabeled (proxy stats only) |
| `agent_improved` (BETTER) | 5 | `agent_claimed_improvement` | claimed minimal-edit improvement, pending audit |
| `perturbed` (deterministic batch 1–2, 15 ops) | 72 | `gold_by_construction` | exact spans/type/severity/weight/scores by construction |
| `llm_perturbed` (LLM perturber, 10 ops) | 46 | `llm_generated_pending_audit` | span exact by diff, requested error type pending audit |
| `doc_stress` (6 doc-level variants) | 30 | `gold_by_construction` | whole-document failure modes, gold by construction |

Topics: Medicine & Health 32, Business & economics 32, Geography & environment 32, History 34, Literature & writing 33.

**Deterministic perturbations (all 5 docs unless noted):** `num_swap`, `ne_swap` (4/5 — Marginal cost has no named entity), `punct_delete`, `word_swap`, `span_repeat`, `sentence_duplicate`, `sentence_delete`, `untranslated_insert`, `unrelated_insert`, `char_typo`, `punct_add`, `case_error`, `parenthetical_delete` (4/5), `word_drop`, `sentence_truncate` (4/5). **Doc stress (5/5 each):** `doc_empty`, `doc_gibberish`, `doc_unrelated`, `doc_duplicate`, `doc_shuffle`, `doc_tail_truncate`.

**LLM perturbation yield (5 docs × 10 ops = 50 recorded responses):**

| op | MQM type / severity | accepted | skipped | rejected |
|---|---|---:|---:|---:|
| negation | accuracy/mistranslation · critical (25) | 5 | 0 | 0 |
| antonym | accuracy/mistranslation · critical | 5 | 0 | 0 |
| hypernym | accuracy/mistranslation · major (5) | 5 | 0 | 0 |
| gender_pronoun | accuracy/mistranslation · critical | **1** (`Hann→Hún`, 3645134) | **4** (no gendered pronoun in selected sentence) | 0 |
| tense | fluency/grammar · major | 5 | 0 | 0 |
| aspect | fluency/grammar · major | 5 | 0 | 0 |
| preposition_article | fluency/grammar · minor (1) | 5 | 0 | 0 |
| pos_shift | fluency/grammar · minor | 5 | 0 | 0 |
| mask_infill | accuracy/mistranslation · major | 5 | 0 | 0 |
| interrogative | fluency/grammar · major | 5 | 0 | 0 |

All 46 accepted replay edits pass the mechanical validators (single line, similarity 0.936–0.998, single contiguous changed region, no introduced bracket/mask chars); spans are whole words/phrases. 4 skips documented in `failures.jsonl`.

**BETTER tier (5/5 docs accepted, replay):** 61 claimed edits (1288174: 11, 2096638: 10, 2044571: 17, 3645134: 10, 2735663: 13); every edit reconstructs the candidate text, preserves paragraph breaks, char similarity 0.956–0.992; categories/severity/rationales in `edits`; `validation.ignored_noop_edits` present (0 for these legacy-format recorded responses).

### Output files (dataset folder)

`documents.jsonl` (5 docs), `candidates.jsonl` (163 rows), `manifest.json` (config/selection/wiki metadata/funnel 21/21/858 + docs_selected 5/counts/files hashes/usage/prompt versions/reproduce commands; LLM block has `batch:false`, `batch_ids:[]`, `cost_basis`), `usage.json` (per-call + summary, 55 calls, `failures == failures.jsonl`), `failures.jsonl` (4 skips), `audit_sheet.csv` (66,698 B; 107 data rows = 61 BETTER edit rows + 46 LLM rows with `[[marked]]` context + MQM type/severity columns), `REPORT.md`, `LICENSE-DATA.md`, `reader.html` (dataset-mode reader with replay provenance banner, topic badges, BETTER/LLM provenance, doc-stress cards). Validator: `uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1` → OK.

### Example snippets (replay dataset)

- **LLM negation (1288174):** `… hjá ungbörnum og [[ekki ]] hjálpa til við að kenna fullorðnum …` (insertion of `ekki `, accuracy/mistranslation, critical).
- **LLM tense (2735663):** `fjögur af verkum hans [[eru]] gefin út árið 2008 …` (`voru→eru`, fluency/grammar, major).
- **LLM gender_pronoun (3645134):** `[[Hún]] er af kvekaraættum og hlaut menntun að hætti kvekara.` (`Hann→Hún`, accuracy/mistranslation, critical).
- **LLM pos_shift (2096638):** `… er jaðarkostnaður [[jafnt]] breytingunni á heildarkostnaði …` (`jafn→jafnt`, word-level span covering both words, fluency/grammar, minor).
- **BETTER (3645134):** `'Hann er af kvekaraættum og hlaut menntun að hætti kvekara.' → 'Hann hlaut menntun að hætti kvekara.'` (accuracy/addition, minor, removes unsupported claim) — claimed edit, pending audit.
- **Doc stress (1288174):** `doc_tail_truncate` — last paragraph omitted (104 words, 20% of document), accuracy/omission, major, w=5.

## 5. API key / live-luna status

- `.env` at repo root holds `OPENAI_API_KEY` (git-ignored via `.gitignore:21:.env`; not in `git ls-files`; no key value in tracked files, datasets, replay fixture, caches, or zip archives — checked programmatically with the current key).
- **History:** the original key returned `401 Your API key has expired`; the first v1 dataset was therefore built with the offline replay backend (recorded responder-subagent outputs, provenance `subagent_fallback`).
- **Fresh key supplied by the user:** live `gpt-6-luna` calls work.
  - Live sync probe (`--backend openai`, 1 doc, old `improve` contract): improve rejected after 3 attempts (`applying edits does not reproduce improved_text`, 11k output tokens) + 1 accepted perturbation → **$0.00643** at standard rates. Diagnosis: luna rewrote/formatted `improved_text` instead of listing pure substring edits. **Fix:** BETTER changed to the edit-only `improve-v2` contract (reconstruct improved text mechanically from edits; ignore valid no-ops); one-doc retest accepted on first attempt with 7 sensible edits ($0.00083).
  - Live Batch probe (`--backend openai-batch`, 1 doc, `improve-v2`): batch `batch_6b23092ebd94819093bfd837f3d42e51` completed (1 request, HTTP 200, 2851 prompt / 1487 completion / 531 reasoning tokens, 2848 cache-write tokens) → **$0.00051** at batch rates (with the cache-write premium now modelled, the recomputed estimate is ~$0.00055); the perturbation was a cache hit ($0). Expected full live build cost is a few cents (well under $0.05 sync / well under $0.03 batch).
  - Full live Batch build launched 21:58 UTC: BETTER job `batch_6b23098192a081909aa0307cd059e61c` (4 uncached requests; doc 1288174 was a cache hit from the probe) was still `in_progress` with 0/4 completed after >2 h (Batch queue latency is variable: a 1-request job took 69 s at 21:57, another 1-request job took >1 h). That job was submitted before journaling/resume existed, so when its 2 h poll timeout fires the batch id is only recoverable from the saved input artifact (`data/cache/llm_batch/file-FwzeVFAPApdxvPiAP2taGk.input.jsonl`) / the error message; the backend now journals batch ids + request ids before polling and supports:
    ```powershell
    uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai-batch --model gpt-6-luna --reasoning-effort low --seed 13 --batch-resume batch_6b23098192a081909aa0307cd059e61c
    ```
    (or `--backend openai` for the synchronous path, ~10–20 min of sequential calls at standard rates).
  - The live run, when it succeeds, atomically replaces `data/datasets/wiki-5docs-en2is-v1/` (and will have `backend: openai-batch`, `model: gpt-6-luna`, `prompt_versions.improve: improve-v2`, real batch ids, batch-rate `cost_usd > 0`). Re-run `scripts/validate_dataset.py`, `scripts/export_dataset.py`, update the README hash/claims and this report afterwards. The replay archive stays at `wiki-5docs-en2is-v1-replay`.

## 6. Independent reviews

### 6.1 Research & design — `research/reviews/01-research-design-review.md`
Reviewer `ses_d7f7cd468ffehMgjHwnqJrTV84`. 15 findings (luna params/endpoints/pricing, cost model incl. reasoning tokens & retries, refusal/truncation failure modes, default topic mix availability in pilot pool, real-category topic rules, secret hygiene/no silent fallback, BETTER validator gaps, span bugs, yield reporting, dataset-mode reader, manifest/usage/audit sheet, determinism/atomicity, prompt hardening, packaging). Fixed in code/docs; deferred items documented (op-specific semantic validators, multi-sentence retry on skip, request hash beyond prompt versions, concurrency/batch/budget guard). Prompt version is now `improve-v2` (edit-only contract).

### 6.2 Code review — `research/reviews/02-code-review.md`
Reviewer `ses_d7f698a3bffeWQeDwiPJfdO4Wb`. No P0; 7 P1 fixed: JSON-object fallback didn't embed schema; wall-clock `created_utc` in rows broke byte determinism; rejected/truncated calls lost token/cost accounting; non-atomic finalization + swallowed reader errors; incomplete reproduce commands; reader lacked replay/backend provenance; `--doc-ids` fetched all docs & permanent wiki errors retried. P2 fixed: CLI bounds/`0`-retry options, cache key/temp races, unknown-model cost, price table for non-openai, punctuation span swap swallowing preceding word, skip-reason validation, manifest funnel/provider/count semantics, `--topics auto`/`none`, dedupe, `OPENAI_MODEL` env honored, validator `.env` loading, strict fixture builder, mocked OpenAI tests + e2e tests. Deferred: multi-region scatter detector.

### 6.3 Dataset audit — `research/reviews/03-dataset-review.md`
Reviewer `ses_d7f678814ffeamBiGpGYL0trNX` audited the earlier 162-row build. Found and fixed: P0 corrupted deterministic rows from abbreviation/ordinal/citation sentence splitting and `Phil` inside `D.Phil.`; malformed Snyder URLs; unusable audit sheet; sub-word/zero-length LLM spans; all `ne_swap` rows targeting non-entities; P2 funnel `docs_in_pilot=5`, byte non-determinism, misleading REPORT notes, `gender_pronoun` all skipped, README `--llm-ops all` vs 10 ops, missing reader provenance banner. The LLM-perturb sentence pool was regenerated on the corrected sentences (50 tasks → 46 accepted / 4 skipped) and the dataset rebuilt (163 rows, byte-identical across delayed rebuilds). Documented residual: History/Literature docs are both biographies; one deterministic sentence per LLM op.

### 6.4 Batch API backend (added on user request)
`--backend openai-batch` (`OpenAIBatchBackend`, `run_json_requests`, `JSONRequest`): per-stage/per-round Batch jobs (JSONL of Chat Completions requests, `custom_id`=request_id; `batches.create` endpoint `/v1/chat/completions`, window `24h`; poll `batches.retrieve`; download output/error files via `files.content`), same cache/validators/semantic-retry rounds/style fallbacks/refusal-length-content-filter handling as sync, batch-rate billing, batch ids/request counts recorded in `manifest.json`/`usage.json`/`REPORT.md`, artifacts under `data/cache/llm_batch/`. Real Batch probe verified against the API (`batch_6b23092ebd94819093bfd837f3d42e51`). Follow-up hardening from the QC audit is in §6.5.

### 6.5 QC/guide audit — `research/reviews/04-qc-guide-audit.md`
Reviewer `ses_d7ecc6786ffeYXdkVQOQohXy8o` audited the full state after the batch/live changes and flagged: broken replay rebuild after the `improve-v2` bump (fixture still `improve-v1`); stale docs on the BETTER contract and the expired-key/replay-only claims; uncommitted v2 changes; missing batch journal/resume (batch id lost on timeout) and 2 h timeout < 24 h window; whole-build abort on single per-request batch errors/non-completed jobs; rejected batch calls missing `batch`/`batch_id` provenance; overstated retry wording; cache-write premium missing from cost; stale/mislabeled export sidecars; validator/test gaps; minor validator/parsing issues. **All fixed** — see the review log for the disposition table: fixture regenerated to `improve-v2`, replay dataset rebuilt + exported, docs rewritten to separate replay/live-probe/live-build states, journal/resume + retries + per-request rejected outcomes + cache-write cost + export script + validator/test extensions added, 36 tests pass.

## 7. Limitations & next steps

- **Live luna dataset pending:** the canonical folder is still the replay build; the live batch job was queued >2 h. Resume the batch by id, or run sync (`--backend openai`). Once live, inspect BETTER yield (edit-only `improve-v2`; expect some rejections/skips to be reported honestly), LLM op yield (could differ from 46/163), actual batch cost, and update all docs/hashes/exports.
- **Batch queue latency is variable** (69 s to >2 h observed); default timeout is now the 24 h API window, with journal + `--batch-resume`.
- **Cost is an estimate** from reported usage including the cache-write premium; verify against the OpenAI dashboard.
- **Pending-audit labels:** LLM-perturbed rows and BETTER docs need independent judge/human verification (`audit_sheet.csv`); no MQM judge scoring per scope.
- **Selection gaps:** `gender_pronoun` skipped on 4/5 docs (one deterministic sentence per op); `ne_swap` 4/5 (no entity in Marginal cost); History and Literature docs are biographies; topic taxonomy is a deterministic keyword heuristic over real categories.
- **Scale/production:** sequential calls for sync; Batch path is the cheaper live option; optional anchored multi-language mode discussed with the user (v2 idea, not implemented).
- **Licensing:** dataset text derived from Wikipedia/CX is CC BY-SA 4.0 (attribution via URLs/titles/revisions + `LICENSE-DATA.md`); code MIT.

## 8. Reproduce (exact commands)

```powershell
cd D:\jobs\Jobs\Synthmqm\synth-mqm
uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py scripts/export_dataset.py
# rebuild the replay dataset deterministically from the recorded improve-v2 fixture (no API key needed):
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend replay --replay-file "data\replay\wiki-5docs-en2is-v1.replay.jsonl" --replay-provider subagent_fallback --replay-model subagent-fallback --seed 13
uv run python scripts\validate_dataset.py data\datasets\wiki-5docs-en2is-v1
uv run python scripts\export_dataset.py data\datasets\wiki-5docs-en2is-v1
# live luna build via Batch API (50% cheaper; journals batch ids; resume with --batch-resume <id> on timeout):
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai-batch --model gpt-6-luna --reasoning-effort low --seed 13
# live synchronous alternative (standard rates):
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai --model gpt-6-luna --reasoning-effort low --seed 13
```
