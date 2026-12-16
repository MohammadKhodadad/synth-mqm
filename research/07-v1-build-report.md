# v1 build report — uv pipeline + gpt-6-luna integration + 5-document dataset

Date: 2026-12-16. Code commits: `b351359` (uv pipeline) → `3eabae3` (review fixes) → final docs commit. Scope: research refresh → production pipeline (uv) → small 5-Wikipedia-document dataset across 5 topics → independent agent reviews (research/design, code, dataset).

## 1. TL;DR

- **Done:** uv-managed project (`pyproject.toml`, `uv.lock`, `.python-version` = Python 3.12), console entry `synth-mqm`, OpenAI **`gpt-6-luna`** backend with **two live transports** — synchronous Chat Completions (`--backend openai`) and **Batch API (`--backend openai-batch`, 50% cheaper, separate queue, ≤ 24 h window, batch ids/artifacts recorded)** — both with Structured Outputs + `json_object` fallback with embedded schema, reasoning-effort/temperature rules, retries/backoff, content cache, usage incl. reasoning tokens, billed cost incl. rejected/refused/truncated calls; explicit offline **replay** backend, Wikipedia metadata/topic classifier + diverse selection, BETTER/DEFAULT/WORSE builder, atomic dataset finalization, dataset integrity validator, **30 tests**, ruff-clean.
- **Dataset built:** `data/datasets/wiki-5docs-en2is-v1/` — **5 Wikipedia CX documents, 5 topics** (Medicine & Health, Business & economics, Geography & environment, History, Literature & writing), **163 candidate rows**: 5 clean PE, 5 raw MT (unlabeled), 5 BETTER claimed improvements (61 edits), 72 deterministic perturbed (`gold_by_construction`), 46 LLM-perturbed (`llm_generated_pending_audit`), 30 doc-level stress (`gold_by_construction`); plus `manifest.json`, `usage.json`, `failures.jsonl`, `audit_sheet.csv` (107 audit lines), `REPORT.md`, `LICENSE-DATA.md`, `reader.html`. Export: `data/exports/wiki-5docs-en2is-v1.zip` (`sha256 f78e06ac462c6dee8f508b7c6a54f176d1788afa5db67e47d4db8cfbd96011be`).
- **API key blocker:** `OPENAI_API_KEY` in `.env` returns **401 "Your API key has expired"** (live `gpt-6-luna` probe aborts in ~1 s, no output folder written). No silent fallback: the v1 dataset is built with **`--backend replay`** from recorded subagent responses, labelled `provider=subagent_fallback`, `model=subagent-fallback` in every row, `usage.json`, `manifest.json`, `REPORT.md` and `reader.html`. Replace the key in `.env` and rerun the `--backend openai` command to regenerate with live luna.
- **Scope:** no MQM judge/annotation pass this iteration ("no need to do mqm so far"); construction labels, claimed-improvement status and pending-audit flags are explicit.
- **Reviews:** three independent subagent reviews; findings and dispositions in `research/reviews/01-research-design-review.md`, `02-code-review.md`, `03-dataset-review.md`.

## 2. Research refresh (`research/06-production-pipeline-research.md`)

- **`luna` = `gpt-6-luna`**: $0.10 input / $0.50 output / $1M tokens, cached input $0.01 / $1M; Structured Outputs supported; Chat Completions / Responses / Batch (do not rely on embeddings/fine-tuning for luna); `reasoning_effort` ∈ {none, low (used for BETTER), medium (default if omitted — always send explicitly), high, xhigh, max}; `temperature`/`top_p`/`logprobs` only accepted with `reasoning_effort="none"` (backend omits temperature when reasoning is on and auto-falls back); use `max_completion_tokens`; reasoning tokens are billed as output (`completion_tokens_details.reasoning_tokens`).
- **Structured Outputs practice:** strict schemas (object root, all fields required, nullable via `null`, `additionalProperties: false`), business-rule validation + validator-feedback retries, handle refusals (`message.refusal`), `finish_reason="length"`, content filter; `json_object` fallback embeds the JSON Schema in the system prompt of every attempt.
- **Cost model:** `(uncached_input×0.10 + cached_input×0.01 + output×0.50)/1e6`, output includes reasoning tokens; cost computed per call from recorded usage, never assumed; unknown-model usage is flagged (`cost_complete=false`, `unpriced_calls`) rather than silently counted as $0.
- **Batch API (added on user request):** 50% of Standard rates for luna — **$0.05 in / $0.25 out / $1M, cached input $0.005**; separate queue, 24 h completion window (typically minutes–hours), ≤ 50k requests / ≤ 200 MB per batch file. Implemented as `--backend openai-batch`; provenance records batch ids, request counts and saved input/output/error JSONL artifacts (`data/cache/llm_batch/`).
- **Topic diversity:** Wikimedia ORES Articletopic taxonomy as reference; we use auditable keyword rules over real English Wikipedia categories + short descriptions (`prop=categories|description`, `clshow=!hidden`, cached, 429 `Retry-After` backoff, no retry on permanent 4xx/missing pages). Custom coarse labels stored with raw categories/scores on every document. Default 5-topic mix fully available in the 21-doc en→is pilot pool: Medicine & Health, Business & economics, Geography & environment, History, Literature & writing (the `Film & media` candidate `Gaga: Five Foot Two` fails the prose-ratio filter and is not in the pilot docs).

## 3. Engineering changes

| Area | Files | Notes |
|---|---|---|
| uv project | `pyproject.toml`, `uv.lock`, `.python-version`, `LICENSE` (MIT code), `.env.example`, `.gitignore` | `uv sync --locked` resolves Python 3.12 env; console script `synth-mqm`; `.env` ignored, `.env.example` allowed; `requirements.txt` removed |
| LLM backends | `synth_mqm/llm.py` | `OpenAIJSONBackend` (sync): `gpt-6-luna` default + `luna` alias, `OPENAI_MODEL` env honored, Chat Completions json_schema→json_object fallback (schema embedded per attempt), adaptive max_tokens/reasoning/temperature fallbacks, refusal & length handling with billed usage carried on `LLMValidationError`, auth/permission/404 non-retryable, 429/5xx/timeout retries with backoff, cache key v2 (model, prompts, schema, temperature, reasoning effort, max_output_tokens), unique temp cache writes, usage incl. cached/reasoning tokens + cost. **`OpenAIBatchBackend` (`openai-batch`)**: uploads one JSONL of Chat Completions requests per stage (`custom_id`=request_id), creates/polls Batch jobs, parses output/error files, applies the same cache/validators/semantic-retry rounds (follow-up batches with feedback), per-request 400 style fallbacks, refusal/truncation/content-filter handling, bills at 50% batch rates, records `batch_history` and saves artifacts under `data/cache/llm_batch/`; `run_json_requests(backend, requests)` executes `JSONRequest` lists on any backend. `ReplayBackend` keyed by request_id with per-entry provider/model labels, unknown id → `LLMConfigError` |
| BETTER | `synth_mqm/improve.py` | Prompt with SOURCE/TARGET sections, strict schema, validator (unique originals, no no-ops, reconstruction, paragraph breaks, char similarity ≥0.75, allowed category/severity, reasons), row builder; **no wall-clock timestamps in rows** (byte-deterministic replay) |
| WORSE (LLM) | `synth_mqm/llm_perturb.py` | 15-op DEMETR/SMAUG-inspired catalogue; prompt/schema (`edited_sentence`, `note`, `skip`, `reason`); deterministic sentence choice per (seed, doc, ops); validator (single line/non-empty/differs, similarity ≥0.55, no new bracket chars, no-op, skip requires non-empty reason and no edited sentence); `single_edit_region` word-boundary spans (substitutions touching word chars, intra-word/word-final insertions, word-touching deletions expand to whole words; between-word insertions and punctuation-only swaps stay minimal); rows store `original_sentence` + `edited_sentence` + provenance |
| WORSE (deterministic) | `synth_mqm/perturb.py`, `synth_mqm/doc_stress.py` | `split_sentences` now citation-aware (`.[1][2]`) and guards abbreviations/ordinals/initials (`s.s.`, `D.Phil.`, `25. september`, `Thomas W.`); `_entity_spans` token-boundary + abbreviation/stopword/hyphen guards; 15 deterministic batch 1–2 ops + 6 doc-level stress variants with exact MQM spans/weights/scores |
| Topics/selection | `synth_mqm/topics.py` | Metadata fetch/caching/backoff; graceful per-doc fallback to `Other` with recorded error; deterministic primary-topic classifier (`tests/test_topics.py` golden on real categories); `select_diverse_docs`: one doc per requested topic (dedup, capped by `--num-docs`), `auto`, explicit `--doc-ids` (only chosen docs fetched), fallback fill, unfilled topics reported |
| Orchestrator/CLI | `synth_mqm/pipeline.py`, `synth_mqm/cli.py` | `synth-mqm build-dataset` (topics/doc-ids/num-docs/seed/backend `{openai,openai-batch,replay}`/replay/provider/model/reasoning-effort/llm-ops/no-llm/token budgets/semantic retries/batch poll interval & timeout), `render`; both LLM stages build `JSONRequest` lists executed via `run_json_requests` (sync, batch or replay); staged output dir + `render_reader` inside staging → atomic swap (`_finalize_staging`) keeping old dataset until success; reader failure fails the build; `--no-llm` needs no API client; reproduce commands serialize all non-default flags (incl. `--backend openai-batch` and non-default batch flags); manifest embeds selection/wiki metadata/counts/hashes/usage/config/batch history; `usage.json` per-call tokens/status/cost/batch ids incl. rejects, `cost_complete`; `audit_sheet.csv` one row per BETTER edit + per LLM row with `[[marked]]` context; REPORT shows backend/provenance first, batch job ids + 50% batch price, label trust levels, applied/N yields, failures |
| Reader | `synth_mqm/reader.py` (+ thin `scripts/make_reader.py`) | Dataset mode (`documents.jsonl` + `candidates.jsonl` + `manifest.json`) and legacy pilot mode; prominent backend/replay provenance banner; BETTER/LLM card provenance; selected-vs-pilot counts; topic badges; doc-level stress cards |
| Tools | `scripts/build_replay_fixture.py`, `scripts/validate_dataset.py` | Fixture builder now strict (fails on missing/duplicate/unknown task results unless `--allow-missing`); validator checks hashes/counts/topics/label status/span invariants/usage consistency/BETTER reconstruction/LLM sentence & span invariants/URL sanity, loads `.env` for secret scan |
| Tests | `tests/test_validators.py`, `test_topics.py`, `test_llm.py`, `test_pipeline_e2e.py` | **30 passed**; ruff clean on `synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py`. Includes mocked Batch API tests (JSONL upload/poll/output parsing, batch pricing, cache hits, semantic-retry rounds, rejected/refused/truncated usage billing, 400 style fallback, error-file abort) and a mocked-client pipeline build asserting batch ids, batch-priced cost and provenance |

Validation commands: `uv run pytest -q` → 30 passed; `uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py` → all checks passed; `uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1` → OK (5 docs, 163 candidates).

## 4. Dataset v1 — `wiki-5docs-en2is-v1`

Location: `data/datasets/wiki-5docs-en2is-v1/` (git-ignored). Export: `data/exports/wiki-5docs-en2is-v1.zip` + `.sha256` (`f78e06ac462c6dee8f508b7c6a54f176d1788afa5db67e47d4db8cfbd96011be`). Rebuild reproducibility: two replay builds >2 s apart produced byte-identical `documents.jsonl`, `candidates.jsonl`, `audit_sheet.csv` and `reader.html`.

**LLM provenance:** backend `replay`, provider `subagent_fallback`, model `subagent-fallback`; 55 requests logged, 51 accepted (5 improve + 46 llm_perturb), 4 skipped, 0 rejected, 0 tokens, cost $0 (recorded responses; NOT live luna output — see key blocker). Prompt versions: improve `improve-v1`, perturb `perturb-v1`.

### Documents (selected deterministically, one per requested topic)

| doc_id | topic | source title | target title | src words | tgt words | sections | MT engines | classifier score |
|---:|---|---|---|---:|---:|---:|---|---|
| 1288174 | Medicine & Health | Audiology | Heyrnarfræði | 633 | 508 | 10 | Google ×10 | 10 |
| 2096638 | Business & economics | Marginal cost | Jaðarkostnaður | 679 | 628 | 13 | Flores ×13 | 6 |
| 2044571 | Geography & environment | Bernardo O'Higgins National Park | Bernardo O'Higgins þjóðgarður | 745 | 560 | 16 | Flores ×16 | 10 |
| 3645134 | History | Timothy Snyder | Timothy Snyder | 920 | 616 | 14 | MinT ×14 | 9 |
| 2735663 | Literature & writing | Johan Harstad | Johan Harstad | 933 | 807 | 9 | MinT ×9 | 6 |

Selected stats: source words median 745 / p90 920 / max 933; target words median 616; sections median 13; PE edit-rate (proxy) median 0.61; MT engines Google 10, Flores 29, MinT 23. CX snapshot `20261211`; pilot funnel 21 passing filters / 858 reconstructed. Attribution URLs normalised (Timothy Snyder source URL fixed from `https:https://…` to `https://en.wikipedia.org/wiki/Timothy_Snyder`).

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

**Deterministic perturbations (all 5 docs unless noted):** `num_swap`, `ne_swap` (4/5 — Marginal cost has no named entity), `punct_delete`, `word_swap`, `span_repeat`, `sentence_duplicate`, `sentence_delete`, `untranslated_insert`, `unrelated_insert`, `char_typo`, `punct_add`, `case_error`, `parenthetical_delete` (4/5), `word_drop`, `sentence_truncate` (4/5). Spans and sentence boundaries were fixed after the dataset review (see §6.3): example `ne_swap` picks now `BSc→STI`, `Los Glaciares→Cerro Torre`, `Volodymyr Zelenskyy→On Tyranny`, `Harstad→Blissard`; `sentence_truncate`/`unrelated_insert` produce well-formed whole-sentence edits. **Doc stress (5/5 each):** `doc_empty`, `doc_gibberish`, `doc_unrelated`, `doc_duplicate`, `doc_shuffle`, `doc_tail_truncate`.

**LLM perturbation yield (5 docs × 10 ops = 50 calls, recorded responses):**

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

All 46 accepted edits passed the mechanical validators (single line, similarity 0.936–0.998 from the producing set, single contiguous changed region, no introduced bracket/mask chars); spans are whole words/phrases (`original_span_text` + `span_text`, e.g. `jafn→jafnt` covers both whole words, `gerist→gerðist` whole word, between-word negation insertion keeps minimal `ekki `). 4 skips documented in `failures.jsonl`.

**BETTER tier (5/5 docs accepted):** 61 claimed edits (1288174: 11, 2096638: 10, 2044571: 17, 3645134: 10, 2735663: 13); every edit reconstructs `improved_text`, preserves paragraph breaks, char similarity 0.956–0.992; categories/severity/rationales in `edits`. (Caveats from review: doc 2044571 has 17 edits vs prompt's “prefer 0–15”; pending audit.)

### Output files (dataset folder)

`documents.jsonl` (5 docs, 161,649 B, sha256 `fb902ca9…a43b6`), `candidates.jsonl` (163 rows, 1,124,852 B, sha256 `f200db09…9f54`), `manifest.json` (config/selection/wiki metadata/funnel 21/21/858 + docs_selected 5/counts/files hashes/usage/reproduce commands), `usage.json` (per-call + summary, 55 calls), `failures.jsonl` (4 skips), `audit_sheet.csv` (66,698 B; 107 data rows = 61 BETTER edit rows + 46 LLM rows with `[[marked]]` context + MQM type/severity columns), `REPORT.md`, `LICENSE-DATA.md`, `reader.html` (322,806 B; dataset-mode reader with REPLAY provenance banner, topic badges, BETTER/LLM provenance, doc-stress cards). Validator: `uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1` → OK.

### Example snippets (rebuilt dataset)

- **LLM negation (1288174):** `… hjá ungbörnum og [[ekki ]] hjálpa til við að kenna fullorðnum …` (insertion of `ekki `, accuracy/mistranslation, critical).
- **LLM tense (2735663):** `fjögur af verkum hans [[eru]] gefin út árið 2008 …` (`voru→eru`, fluency/grammar, major).
- **LLM gender_pronoun (3645134):** `[[Hún]] er af kvekaraættum og hlaut menntun að hætti kvekara.` (`Hann→Hún`, accuracy/mistranslation, critical).
- **LLM pos_shift (2096638):** `… er jaðarkostnaður [[jafnt]] breytingunni á heildarkostnaði …` (`jafn→jafnt`, word-level span covering both words, fluency/grammar, minor).
- **BETTER (3645134):** `'Hann er af kvekaraættum og hlaut menntun að hætti kvekara.' → 'Hann hlaut menntun að hætti kvekara.'` (accuracy/addition, minor, removes unsupported claim) — claimed edit, pending audit.
- **Doc stress (1288174):** `doc_tail_truncate` — last paragraph omitted (accuracy/omission, major, w=5).

## 5. API key issue and live-luna path

- `.env` at repo root holds `OPENAI_API_KEY` (164 chars, git-ignored via `.gitignore:21:.env`; `git ls-files` shows no `.env`, only `.env.example`). No key value appears in any tracked or dataset file (scan of dataset files and repo text files for `sk-…` patterns → empty).
- Live probe of `gpt-6-luna` returned `401 Your API key has expired. Create a new API key to continue.` The CLI exited 1 in ~1 s with `LLMAuthError` and a hint, no output folder created.
- To regenerate with live luna: replace `OPENAI_API_KEY` in `.env`, then run the live reproduce command in `REPORT.md`/README. **Recommended: `--backend openai-batch`** — one Batch job for the 5 BETTER calls and one for the 50 LLM-perturbation calls, billed at 50% of Standard rates (luna batch: **$0.05 in / $0.25 out / $1M, cached input $0.005**; expected cost well under $0.03 for this build; separate queue, typically minutes–hours, ≤ 24 h window). `--backend openai` remains available for synchronous calls at standard rates (estimated < $0.05). Note the live run overwrites the replay-built dataset with the same name.

## 6. Independent reviews

### 6.1 Research & design — `research/reviews/01-research-design-review.md`
Reviewer `ses_d7f7cd468ffehMgjHwnqJrTV84`. 15 findings (luna params/endpoints/pricing, cost model incl. reasoning tokens & retries, refusal/truncation failure modes, default topic mix availability in pilot pool, real-category topic rules, secret hygiene/no silent fallback, BETTER validator gaps, span bugs, yield reporting, dataset-mode reader, manifest/usage/audit sheet, determinism/atomicity, prompt hardening, packaging). Fixed in code/docs; deferred items documented (op-specific semantic validators, multi-sentence retry on skip, request hash beyond prompt versions, concurrency/batch/budget guard).

### 6.2 Code review — `research/reviews/02-code-review.md`
Reviewer `ses_d7f698a3bffeWQeDwiPJfdO4Wb`. No P0; 7 P1 fixed: JSON-object fallback didn't embed schema; wall-clock `created_utc` in rows broke byte determinism; rejected/truncated calls lost token/cost accounting; non-atomic finalization + swallowed reader errors; incomplete reproduce commands; reader lacked replay/backend provenance; `--doc-ids` fetched all docs & permanent wiki errors retried. P2 fixed: CLI bounds/`0`-retry options, cache key/temp races, unknown-model cost, price table for non-openai, punctuation span swap swallowing preceding word, skip-reason validation, manifest funnel/provider/count semantics, `--topics auto`/`none`, dedupe, `OPENAI_MODEL` env honored, validator `.env` loading, strict fixture builder, mocked OpenAI tests + e2e tests (26 total). Deferred: multi-region scatter detector (would reject legitimate interrogative verb fronting).

### 6.3 Dataset audit — `research/reviews/03-dataset-review.md`
Reviewer `ses_d7f678814ffeamBiGpGYL0trNX` audited the earlier 162-row build. Found: P0 corrupted deterministic rows from abbreviation/ordinal/citation sentence splitting and `Phil` inside `D.Phil.`; P0 transient test failure from insertion span expansion; P1 malformed Snyder URLs; unusable audit sheet (truncated/no context, only first 5 BETTER edits); sub-word/zero-length LLM spans (`Fyrsti→Fyrst`, `gerist→gerðist`); all `ne_swap` rows targeting non-entities; P2 funnel `docs_in_pilot=5`, byte non-determinism, misleading REPORT notes, `gender_pronoun` all skipped, biography overlap in History/Literature, README `--llm-ops all` vs 10 ops, missing reader provenance banner.

All fixed: splitter/entity rewrite (`perturb.py`), whole-word span rules (`llm_perturb.py`), URL normalisation, audit-sheet rewrite, entity/stopword/hyphen guards, replay sentence pool regenerated by a perturber subagent for the corrected sentences (50 tasks → 46 accepted / 4 skipped; new fixture `data\replay\wiki-5docs-en2is-v1.replay.jsonl` 55 entries), dataset rebuilt (163 rows), byte-identical across delayed rebuilds, validator extended (URLs, LLM sentence/span invariants, single-letter spans), reader provenance banner, REPORT applied/N notes, README 10-op live command. Documented residual: `History`/`Literature` documents are both biographies (topic labels still primary-topic correct, `Biography` fallback-only); one deterministic sentence per LLM op (no multi-sentence retry); single-token hyphenated technical terms excluded from `ne_swap`.

### 6.4 Batch API backend (added after the reviews, on user request)
`--backend openai-batch` (`OpenAIBatchBackend`, `run_json_requests`, `JSONRequest`) — each LLM stage submits one Batch API job (JSONL upload of Chat Completions bodies with `custom_id`=request_id, `batches.create` with `endpoint=/v1/chat/completions`, `completion_window=24h`, poll `batches.retrieve`, download output/error files), applies the same cache/validators/semantic-retry rounds (failed items are resubmitted in a follow-up batch with feedback), per-request 400 style fallbacks, refusal/length/content_filter handling and usage/cost accounting at the 50% batch discount; batch ids/request counts are recorded in `manifest.json`/`usage.json`/`REPORT.md` and artifacts saved under `data/cache/llm_batch/`. Tested with a mocked Batch client (JSONL/body checks, polling, cache, pricing, retries, rejection billing, style fallback, error file) and an end-to-end mocked batch pipeline build (30 tests total). The v1 dataset itself remains the replay-built artifact (no valid key yet); after replacing the key the batch backend is the recommended live path.

## 7. Limitations & next steps

- **Live pass pending a valid key**: 5 BETTER + 50 LLM-perturb calls with `gpt-6-luna`; the replay-built dataset and all validations exercised the same prompts/schemas/validators but the LLM outputs here came from the perturber/improver subagents (provenance-labelled), not luna.
- **Pending-audit labels:** 46 LLM-perturbed rows and 5 BETTER docs (61 edits) need independent judge/human verification (`audit_sheet.csv`); no MQM judge scoring run per scope.
- **Judge pass** (out of scope now): add an MQM judge/annotation stage to score raw MT, audit LLM/BETTER flags, and populate `audit_verdict`/`audit_notes`.
- **Selection robustness:** `gender_pronoun` skipped on 4/5 docs (one deterministic sentence per op); consider multi-candidate sentence attempts per op and locus-aware pre-filtering; `ne_swap` 4/5 because one doc lacks named entities.
- **Topic taxonomy** is a deterministic keyword heuristic over real Wikipedia categories (not a learned ORES classifier); two of five docs are biographies; categories/scores stored for re-slicing.
- **Scale/production:** synchronous calls are sequential for `--backend openai` (fine for 5 docs; use `--backend openai-batch` for 50% cheaper offline runs), optional bounded concurrency, request content-hash IDs + raw response logging, optional dependency-based shortest-phrase spans (DCSQE), multi-scatter edit detection.
- **Licensing:** dataset text derived from Wikipedia/CX is CC BY-SA 4.0 (attribution via URLs/titles/revisions + `LICENSE-DATA.md`); code MIT.

## 8. Reproduce (exact commands)

```powershell
cd D:\jobs\Jobs\Synthmqm\synth-mqm
uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py
# rebuild v1 deterministically from the recorded fixture (no API key needed):
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend replay --replay-file "data\replay\wiki-5docs-en2is-v1.replay.jsonl" --replay-provider subagent_fallback --replay-model subagent-fallback --seed 13
uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1
uv run synth-mqm render data\datasets\wiki-5docs-en2is-v1
# live luna build via Batch API (recommended, 50% cheaper; after replacing the expired key in .env):
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai-batch --model gpt-6-luna --reasoning-effort low --seed 13
# live synchronous alternative (standard rates):
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai --model gpt-6-luna --reasoning-effort low --seed 13
```
