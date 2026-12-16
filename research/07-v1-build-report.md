# v1 build report — uv pipeline + gpt-6-luna integration + 5-document dataset

Date: 2026-12-16. Commit base: after `b351359` (uv pipeline) + this iteration's review fixes. Scope: research refresh → production pipeline (uv) → small 5-Wikipedia-document dataset across 5 topics → independent agent reviews.

## 1. TL;DR

- **Done:** uv-managed project (`pyproject.toml`, `uv.lock`, `.python-version`, Python 3.12), console entry `synth-mqm`, OpenAI **`gpt-6-luna`** backend (`reasoning_effort` low/none rules, Structured Outputs, cache, retries, usage/cost), offline replay backend, topic classifier + diverse selection, BETTER/DEFAULT/WORSE builder, dataset integrity validator, 14 tests, ruff-clean.
- **Dataset built:** `data/datasets/wiki-5docs-en2is-v1/` — **5 Wikipedia CX documents, 5 topics (Medicine & Health, Business & economics, Geography & environment, History, Literature & writing)**, **162 candidate rows** (5 clean PE, 5 raw MT unlabeled, 5 BETTER claimed improvements, 72 deterministic perturbed gold, 45 LLM-perturbed pending audit, 30 doc-level stress gold), plus manifest/usage/failures/audit sheet/report/HTML reader. Zipped to `data/exports/wiki-5docs-en2is-v1.zip` (`sha256 e803ef50…e2`); see `data/exports/…sha256`.
- **API key blocker:** `OPENAI_API_KEY` in `.env` returned **401 "Your API key has expired"** on the first `gpt-6-luna` call (live probe took 1 s, aborted cleanly with no output folder finalized). Per instructions not to silently fall back, the v1 dataset was built with **`--backend replay`** from recorded subagent outputs; provenance labels say `subagent_fallback` everywhere (rows, `usage.json`, `manifest.json`, `REPORT.md`). Refresh the key in `.env` and rerun the openai reproduce command in `REPORT.md` to regenerate with luna (`uv run synth-mqm build-dataset … --backend openai --model gpt-6-luna`).
- **Scope as agreed:** no MQM judge/annotation pass this iteration ("no need to do mqm so far"); construction labels (type/severity/weight/span/scores) for deterministic perturbations and doc stress, claimed-edit rationales for BETTER, exact-by-diff yet pending-audit spans for LLM perturbations, raw MT unlabeled, `audit_sheet.csv` exported for future audit.
- **Reviews:** three independent subagent reviews — research/design (`research/reviews/01-research-design-review.md`), code, dataset. Findings and dispositions below.

## 2. More research (new this iteration)

Saved in `research/06-production-pipeline-research.md` (reviewer corrections folded in):

- **`luna` = `gpt-6-luna`**: most efficient GPT-6 model; **$0.10 input / $0.50 output / $1M** (cached input $0.01; Batch 50% off); 1.05M context, 128K max output; knowledge cutoff 2026-05-18; Structured Outputs supported; Chat Completions/Responses/Batch; `reasoning_effort` ∈ {none, low (used for BETTER), medium (default if omitted — always send explicitly), high, xhigh, max}. `temperature`/`top_p`/`logprobs` only accepted with `reasoning_effort="none"`; use `max_completion_tokens` (not `max_tokens`); reasoning tokens are billed as output (`usage.completion_tokens_details.reasoning_tokens`).
- **Structured Outputs best practice:** small schemas, all fields required + nullable via `null`, `additionalProperties: false`, validate business rules after parsing, retry with validator feedback, version schemas/prompts, log model/provider/usage/provenance; handle refusals (`message.refusal`), `finish_reason="length"`, content filter; Batch API for large offline jobs.
- **Topic diversity:** Wikimedia ORES Articletopic taxonomy (Culture / Geography / History & Society / STEM with 64 topics; WikiProject→topic mapping via wikitax). We implement lightweight deterministic keyword rules over real Wikipedia categories + short descriptions (auditable, stores raw categories & scores), custom labels mapped to ORES groups, and choose one doc per topic. Default 5-topic mix for v1: Medicine & Health, Business & economics, Geography & environment, History, Literature & writing (all available in the 21-doc en→is pilot pool; Film & media excluded because that pilot doc fails the prose-ratio filter).
- **Cost model:** `(uncached_input × 0.10 + cached_input × 0.01 + output × 0.50) / 1e6` with output including reasoning tokens; actual usage/cost logged per call in `usage.json`. Expected live cost for this 5-doc build is cents (55 calls; inputs mostly single sentences except 5 improvement calls with full docs, max output 8K for improvement).

## 3. Engineering changes

| Area | Files | Notes |
|---|---|---|
| uv project | `pyproject.toml`, `uv.lock`, `.python-version`, `LICENSE`, `.env.example`, `.gitignore` | `uv sync` resolves Python 3.12 venv; console script `synth-mqm`; MIT code license; `.env` ignored + `.env.example` allowed; `requirements.txt` removed |
| LLM backend | `synth_mqm/llm.py` | `OpenAIJSONBackend` (`gpt-6-luna`, alias `luna`, Chat Completions json_schema→json_object fallback, reasoning/temperature rules, max_completion_tokens→max_tokens fallback, refusal/length handling, 401/404 non-retryable, 429/timeout/5xx backoff, cache by request content, usage incl. reasoning tokens + cost); `ReplayBackend` keyed by request_id, validates and returns provider/model labels; never silently falls back |
| Topics | `synth_mqm/topics.py` | Wikipedia API fetch (categories + description; `clshow=!hidden`; cached; Retry-After/backoff; cold-cache spacing), classifier, `select_diverse_docs` (explicit topics / auto / doc_ids; unfilled topics reported) |
| BETTER | `synth_mqm/improve.py` | System/user prompt with SOURCE/TARGET delimiter sections, strict JSON schema (edits with category/severity enums), validator (unique original, no no-op, reconstruction, paragraph-break count, char similarity ≥ 0.75, allowed enums, zero-edit allowed), row builder; candidate text reconstructed from validated edits |
| WORSE (LLM) | `synth_mqm/llm_perturb.py` (+ `perturb.py`) | 15-op DEMETR/SMAUG catalogue; prompt/schema (`edited_sentence`, `note`, `skip`, `reason`); deterministic sentence selection per (seed, doc, ops); validator (single edit, similarity, no newline, no new bracket chars) + word-boundary span expansion; builders; 10 ops used in v1 build |
| Orchestrator | `synth_mqm/pipeline.py`, `synth_mqm/cli.py` | `synth-mqm build-dataset` stages; canonical row ordering; manifest (config, selection, wiki metadata, counts, files sha256/bytes, usage, funnel/stats for reader), `usage.json` (per-call tokens/status/cost), `failures.jsonl`, `audit_sheet.csv`, `REPORT.md`, `LICENSE-DATA.md`, reader; `--no-llm` mode; atomic finalization (no dataset files if LLM error aborts); `render` subcommand |
| Reader | `synth_mqm/reader.py` (moved from scripts), `scripts/make_reader.py` thin shim | Dataset mode (`documents.jsonl` + `candidates.jsonl` + `manifest.json`) and legacy pilot mode; top badges show topic; LLM cards show pending-audit badge; doc-level variants rendered as excerpts |
| Tools | `scripts/build_replay_fixture.py`, `scripts/validate_dataset.py` | Recorded agent outputs → replay JSONL (request ids with prompt versions, provider/model labels); dataset integrity checker (hashes, counts, spans, reconstruction, usage consistency, secret scan) |
| Tests | `tests/test_validators.py`, `test_topics.py` (golden real-category cases + selection), `test_llm.py` (aliases, JSON extraction, usage/cost, replay contract, missing key), `test_pipeline_e2e.py` (2-doc toy replay build, deterministic byte-identical rerun, missing replay entry fails without finalizing, report/audit/reader checks) | **14 passed**, ruff clean on package/tests/new scripts |

Validation commands run: `uv run pytest -q` → 14 passed; `uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py` → all checks passed; `uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1` → OK (5 docs, 162 candidates).

## 4. Dataset v1 — `wiki-5docs-en2is-v1`

Location: `data/datasets/wiki-5docs-en2is-v1/` (git-ignored data). Export: `data/exports/wiki-5docs-en2is-v1.zip` + `.sha256` (`e803ef504cd515c82fd239c17470619954f2535a8f8a78c6c98f57187bba32e2`).

**LLM provenance:** backend `replay`, provider `subagent_fallback`, model label `subagent-fallback`; 55 requests logged, 50 accepted, 5 skipped, 0 rejected, cost $0 (0 tokens — recorded responses). Not live luna output; see §1 key blocker.

### Documents (selected deterministically by topic)

| doc_id | topic (primary classifier) | source title | target title | src words | tgt words | sections | MT engine | classifier score |
|---:|---|---|---|---:|---:|---:|---|---|
| 1288174 | Medicine & Health | Audiology | Heyrnarfræði | 633 | 508 | 10 | Google ×10 | 10 |
| 2096638 | Business & economics | Marginal cost | Jaðarkostnaður | 679 | 628 | 13 | Flores ×13 | 6 |
| 2044571 | Geography & environment | Bernardo O'Higgins National Park | Bernardo O'Higgins þjóðgarður | 745 | 560 | 16 | Flores ×16 | 10 |
| 3645134 | History | Timothy Snyder | Timothy Snyder | 920 | 616 | 14 | MinT ×14 | 9 |
| 2735663 | Literature & writing | Johan Harstad | Johan Harstad | 933 | 807 | 9 | MinT ×9 | 6 |

Selected stats: source words median 745 / p90 920 / max 933; target PE edit-rate (proxy) median 0.61; MT engines Google 10, Flores 29, MinT 23 sections. CX dump snapshot 20261211. Raw English Wikipedia categories, short descriptions and scores are stored in `documents.jsonl` (`wiki` field) and `manifest.json`.

### Candidate counts (162 rows)

| candidate_kind | rows | label_status | trust |
|---|---:|---|---|
| `cx_pe` (DEFAULT human post-edit) | 5 | `clean_seed_assumed` | assumed clean seed |
| `cx_mt` (raw CX MT) | 5 | `unlabeled_proxy_only` | unlabeled (proxy stats only) |
| `agent_improved` (BETTER) | 5 | `agent_claimed_improvement` | claimed minimal-edit improvement, pending audit |
| `perturbed` (deterministic batch 1–2, 15 ops) | 72 | `gold_by_construction` | exact spans/type/severity/weight by construction |
| `llm_perturbed` (LLM perturber, 10 ops) | 45 | `llm_generated_pending_audit` | span exact by diff, requested error type pending audit |
| `doc_stress` (6 doc-level variants) | 30 | `gold_by_construction` | whole-document failure modes, gold by construction |

Topics: Medicine & Health 32, Business & economics 33, Geography & environment 32, History 32, Literature & writing 33.

**Deterministic perturbations (all 5 docs):** num_swap, ne_swap, punct_delete, word_swap, span_repeat, sentence_duplicate, sentence_delete, untranslated_insert, unrelated_insert, char_typo, punct_add, case_error, parenthetical_delete (3/5 applicable), word_drop, sentence_truncate (4/5). **Doc stress (5/5 each):** doc_empty, doc_gibberish, doc_unrelated, doc_duplicate, doc_shuffle, doc_tail_truncate.

**LLM perturbation yield (5 docs × 10 ops = 50 calls):**

| op | MQM type / severity | accepted | skipped | rejected |
|---|---|---:|---:|---:|
| negation | accuracy/mistranslation · critical (25) | 5 | 0 | 0 |
| antonym | accuracy/mistranslation · critical | 5 | 0 | 0 |
| hypernym | accuracy/mistranslation · major (5) | 5 | 0 | 0 |
| gender_pronoun | accuracy/mistranslation · critical | 0 | **5** | 0 |
| tense | fluency/grammar · major | 5 | 0 | 0 |
| aspect | fluency/grammar · major | 5 | 0 | 0 |
| preposition_article | fluency/grammar · minor (1) | 5 | 0 | 0 |
| pos_shift | fluency/grammar · minor | 5 | 0 | 0 |
| mask_infill | accuracy/mistranslation · major | 5 | 0 | 0 |
| interrogative | fluency/grammar · major | 5 | 0 | 0 |

All 5 `gender_pronoun` skips: the deterministically selected sentence had no gendered pronoun/possessive (documented in `failures.jsonl`). No rejections; all LLM edits passed the mechanical validators (single edit, similarity 0.906–0.997 from producing runs, no newline/bracket issues).

**BETTER tier (5/5 docs accepted, 0 rejected):** 61 claimed edits total (1288174: 11, 2096638: 10, 2044571: 17, 3645134: 10, 2735663: 13); all reconstruct the improved text exactly, preserve paragraph breaks, char similarity 0.956–0.992; claimed-fix categories/severity/rationale in row `edits`.

### Output files in dataset folder

`documents.jsonl` (5 docs with topic/wiki metadata/sections), `candidates.jsonl` (162 rows, `schema_version` 1.0, topic on every row), `manifest.json` (config incl. ops/reasoning/provider, selection, wiki metadata, counts, LLM usage, file sha256/bytes: documents 161,586 B / candidates 1,113,402 B, reproduce args), `usage.json` (per-call log + summary), `failures.jsonl` (5 skips), `audit_sheet.csv` (50 pending-audit items: 5 BETTER docs + 45 LLM-perturbed rows), `REPORT.md` (generated report), `LICENSE-DATA.md`, `reader.html` (312 KB browsable HTML with ladder view). Integrity validator: `uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1` → OK.

### Example snippets (from generated rows)

- **LLM negation (1288174):** `Heyrnarfræðingar eru [[ekki ]]menntaðir í líffærafræði …` → accuracy/mistranslation, critical, w=25.
- **LLM hypernym (1288174):** `[[Sérfræðingur]] útskrifast venjulega með eftirfarandi hæfi: BSc, MSc (Audiology)…` (word-boundary span covers full changed word; original `Heyrnarfræðingur`).
- **LLM mask_infill (1288174):** `Notkun hugtakanna heyrnarfræði og heyrnarfræðingur í [[lögum]] hefur aðeins verið rakin allt til ársins 1946.` (fluent meaning-changing replacement of `ritum`).
- **BETTER (3645134):** `'Hann er af kvekaraættum og hlaut menntun að hætti kvekara.' → 'Hann hlaut menntun að hætti kvekara.'` (accuracy/addition, minor, removes unsupported claim) — claimed edit, pending audit.
- **Doc stress (1288174):** `doc_tail_truncate` — last 1 paragraph omitted (104 words, 20% of the document), accuracy/omission major w=5.

## 5. API key issue and live-luna path

- `.env` at the repo root contains `OPENAI_API_KEY` (git-ignored; `git check-ignore -v .env` → `.gitignore:21:.env`). No key value is stored in any project artifact/log.
- First live call to `gpt-6-luna` returned `401 Your API key has expired. Create a new API key to continue.` A live probe (`synth-mqm build-dataset … --backend openai --model luna --llm-ops none`, 1 doc) aborted in ~1 s with `LLMAuthError`, did not create the output folder, and gave a hint to refresh `.env` or use `--backend replay`.
- To regenerate with luna: refresh `.env`, then run the openai command in §4/`REPORT.md` (`uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai --model gpt-6-luna --reasoning-effort low`). The prompt/schema versions, validators, caching, usage/cost logging and `audit_sheet.csv` are already exercised by unit + replay tests and the subagent-recorded outputs.

## 6. Independent reviews

### 6.1 Research & design review — `research/reviews/01-research-design-review.md`
Reviewer `ses_d7f7cd468ffehMgjHwnqJrTV84`. Fixed in response: luna parameter/endpoint/cost/reasoning facts in `research/06`; refusal/truncation handling; `.env.example` + gitignore; word-boundary spans; dataset-mode reader; `audit_sheet.csv`; default topic mix changed to Literature & writing (Film doc not in pilot). Deferred (documented): op-specific semantic validators, multi-sentence retry on skip, request content hash beyond prompt versions, Batch/concurrency/budget guard.

### 6.2 Code review — pending/recorded in `research/reviews/02-code-review.md`
### 6.3 Dataset review — pending/recorded in `research/reviews/03-dataset-review.md`

## 7. Limitations & next steps

- **Pending valid API key** for the actual live `gpt-6-luna` pass (cost expected < $0.05; 55 calls: 5 full-doc improvement + 50 single-sentence perturbation calls).
- **Pending-audit labels:** 45 LLM-perturbed rows and 5 BETTER docs (61 edits) need independent judge/human verification (see `audit_sheet.csv`); no MQM judge scoring run per scope.
- **LLM perturbation quality/gaps:** `gender_pronoun` skipped on all 5 docs (no gendered pronoun in the selected sentence) — improve by trying multiple candidate sentences per op; `aspect`/`pos_shift`/`interrogative` outputs can be awkward (listed by the perturber agent as uncertain); op-specific validators (negation token checks, question mark presence, pronoun lists) would strengthen auto-acceptance.
- **DEFAULT is not guaranteed MQM-clean** (CX human post-edit, PE edit-rate proxy median 0.61); BETTER is a same-model claim; raw MT unlabeled.
- **Scale/production:** sequential API calls (fine for 5 docs; add bounded concurrency + Batch API for larger runs), optional SHA-based request IDs/raw prompt log, optional Stanza/dep-parse shortest-phrase spans (DCSQE-style), and an LLM judge pass later.
- **Data licensing:** dataset text derived from Wikipedia/CX corpora is CC BY-SA 4.0 (attribution via URLs/titles/revisions + `LICENSE-DATA.md`); code under MIT.

## 8. Reproduce (exact commands)

```powershell
cd D:\jobs\Jobs\Synthmqm\synth-mqm
uv sync
uv run pytest -q
uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py
# rebuild v1 deterministically from recorded fixture (no key needed):
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --backend replay --replay-file data\replay\wiki-5docs-en2is-v1.replay.jsonl --replay-provider subagent_fallback --replay-model subagent-fallback --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --seed 13
uv run python scripts/validate_dataset.py data\datasets\wiki-5docs-en2is-v1
uv run synth-mqm render data\datasets\wiki-5docs-en2is-v1
# live luna build after fixing .env:
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai --model gpt-6-luna --reasoning-effort low
```
