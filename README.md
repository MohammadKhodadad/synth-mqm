# synth-mqm

Synthetic **long-text translation dataset** builder built on Wikipedia Content Translation (CX) documents, with a per-document quality ladder:

**BETTER** (LLM minimal-edit improvement of the human post-edit) → **DEFAULT** (published human post-edited translation) → **WORSE** (deterministic + LLM perturbations and document-level stress variants).

- **Code:** Python 3.12 project managed by **[uv](https://docs.astral.sh/uv/)** (dev + test deps included).
- **LLM backend:** OpenAI **`gpt-6-luna`** (model alias `luna`) via Chat Completions with Structured Outputs, prompt caching, retries, usage/cost accounting — synchronous (`--backend openai`) or **Batch API** (`--backend openai-batch`, 50% cheaper, separate queue, ≤ 24 h completion window, batch ids/artifacts recorded); plus an offline **`replay`** backend for deterministic tests/demos and for rebuilding a dataset from recorded LLM responses.
- **Dataset scope:** 5 Wikipedia documents from 5 different topics (plus a 3-anchor en/cs/de demo and a replay archive); construction labels, claimed improvements and pending-audit flags are explicit in the datasets, and a separate **blind MQM-judge evaluation** (`scripts/evaluate_datasets.py`, report `research/09-evaluation.md`) scores all rows without modifying the source datasets. A newer **multilingual all-to-all triplet pipeline** (`build-triplets`, config `configs/triplets-8lang.json`) covers 8 languages (`en, fr, de, pt, es, zh, ja, ru`) where every language can be triplet source or target, English is only the anchor for BETTER improvements of the other languages, and each triplet pairs a source with a positive (`human`/`better`) and a deterministic perturbed negative with gold MQM errors/scores. Its blind MQM-judge evaluation (`scripts/evaluate_triplets.py`, report `research/10-multilingual-triplets.md` §7) judges all 140 triplets and compares human vs BETTER translation quality directly against the English anchor. See `research/06-production-pipeline-research.md`, `research/10-multilingual-triplets.md` and `research/reviews/`.

## Quick start

```powershell
# 1. environment (uv)
uv sync                      # creates .venv from uv.lock (Python 3.12)

# 2. secrets: put the key in .env at the repo root (git-ignored, never commit it)
Copy-Item .env.example .env  # then edit .env: OPENAI_API_KEY=...
# .env is ignored by .gitignore; check with: git check-ignore -v .env

# 3. tests & lint
uv run pytest -q
uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py scripts/export_dataset.py

# 4. build a dataset (live OpenAI gpt-6-luna via Batch API — 50% cheaper; separate queue, up to 24 h)
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 `
  --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" `
  --backend openai-batch --model gpt-6-luna --reasoning-effort low `
  --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative"
# (use --backend openai for the synchronous Chat Completions path instead; same prompts/schemas/validators)
# if a batch job times out, the error prints its batch id; resume it without resubmitting:
#   ... same command ... --backend openai-batch --batch-resume batch_<id>

# offline/deterministic rebuild from recorded responses (no API key needed)
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 `
  --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" `
  --backend replay --replay-file data\replay\wiki-5docs-en2is-v1.replay.jsonl `
  --replay-provider subagent_fallback --replay-model subagent-fallback `
  --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative"

# validate + export a dataset folder as a deterministic zip + sha256 sidecar
uv run python scripts\validate_dataset.py data\datasets\wiki-5docs-en2is-v1
uv run python scripts\export_dataset.py data\datasets\wiki-5docs-en2is-v1

# render a browsable HTML reader for a dataset folder (or legacy pilot folder)
uv run synth-mqm render data\datasets\wiki-5docs-en2is-v1

# 5. multilingual all-to-all triplet dataset (8 languages, 5 Wikipedia anchors x 8 languages; sync OpenAI, no Batch API)
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v1
# offline/deterministic: add --no-llm (human candidates only) or --backend replay --replay-file <fixture.jsonl>
# raw Wikipedia pages/langlinks are cached under data/raw/wikipedia_pages/ (polite 2 s rate limit, 429 backoff);
# use --refresh-pages to refetch or --fetch-missing to override acquisition.fetch_missing=false

# 6. blind MQM-judge evaluation of the triplet dataset (triplets + direct human-vs-BETTER; sync OpenAI, cache data/cache/judge)
uv run python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v1 `
  --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 `
  --out-dir data\evaluations\triplets-8lang-5docs-v1 --max-cost-usd 2.0
```

Prerequisites: the CX pilot acquisition stage has been run (`scripts/run_pilot.py --src en --tgt is`) producing `data/pilot/en2is/pilot_docs.jsonl`; `build-dataset` reads that by default (override with `--docs-jsonl`).

> **Live luna status (2026-12-17):** the original `OPENAI_API_KEY` in `.env` had expired (401), so the first v1 dataset was built with `--backend replay` from recorded subagent responses (`subagent_fallback` provenance). The user then supplied a fresh key: live `gpt-6-luna` calls work — a sync probe cost **$0.00643** and a Batch API probe (batch `batch_6b23092ebd94819093bfd837f3d42e51`, 1 request) cost **$0.00051** at batch rates. The full live Batch build (`batch_6b23098192a081909aa0307cd059e61c`, 4 BETTER requests) stalled `in_progress` with only 1/4 requests completed after ~4 h and was cancelled; the live dataset was then built with the synchronous `--backend openai` fallback (181.19 s, cost **$0.01489733**, `cost_complete: true`). The canonical `data/datasets/wiki-5docs-en2is-v1/` is now the **live luna build** (`backend: openai`, model `gpt-6-luna`, created `2026-12-17T07:42:25Z`, **162 candidate rows**, **BETTER accepted 5/5 docs**, 45 LLM-perturbed rows, prompt versions `improve-v2` / `perturb-v1`); a follow-up sync rerun with `--max-semantic-retries 8` reused 54 cached calls and accepted the previously rejected doc `2096638` for an extra **$0.00090643** (total live sync build spend $0.01489733 + $0.00090643 = **$0.01580376**). The earlier 163-row replay build is preserved unchanged as the archive `data/datasets/wiki-5docs-en2is-v1-replay/`. See `research/07-v1-build-report.md` §4–§5 and the task record `research/reviews/tasks/wiki-5docs-live-en2is.md`.

## CLI

```
synth-mqm --version
synth-mqm build-dataset --help
synth-mqm build-anchored --help
synth-mqm build-triplets --help
synth-mqm render <dataset-or-pilot-folder>
```

`build-triplets` options: `--config` (required), `--out-dir`, `--data-dir`, `--backend {openai,replay}` (sync only — `openai-batch` is rejected), `--model`, `--reasoning-effort`, `--replay-file`, `--replay-provider`, `--replay-model`, `--no-llm` (skip BETTER), `--seed`, `--titles` (comma list; disables fallback substitution), `--fetch-missing`, `--refresh-pages`, `--improve-max-output-tokens`, `--max-semantic-retries`, `--concurrency` (concurrent sync BETTER calls; default `llm.concurrency`).

`build-dataset` options (see `--help`): `--lp`, `--name`, `--topics` (comma list, `auto`, or `none` with `--doc-ids`), `--doc-ids`, `--num-docs`, `--seed`, `--backend {openai,openai-batch,replay}`, `--model` (default `gpt-6-luna`), `--reasoning-effort`, `--replay-file`, `--replay-provider`, `--replay-model`, `--llm-ops` (`all`/`none`/comma list), `--no-llm`, `--improve-max-output-tokens`, `--perturb-max-output-tokens`, `--max-semantic-retries`, `--batch-poll-interval` (default 10 s), `--batch-timeout` (default 86400 s = the 24 h API window), `--batch-resume` (comma-separated batch id(s) to resume from the journal), `--docs-jsonl`, `--data-dir`, `--out-dir`.

**Batch API (`--backend openai-batch`):** each LLM stage (BETTER, then LLM perturbations) submits its uncached requests as a Batch job (a JSONL file of Chat Completions requests with `custom_id` = request id; cache hits are not resubmitted). Jobs are polled until completion and output/error files are parsed with the same cache, refusal/truncation/content-filter handling, validator-feedback retry rounds (failed items go to a follow-up batch), per-request 400 parameter-style fallbacks and transient retries/backoff as the sync path. Per-request errors (error-file entries, non-retryable 400s, exhausted transient retries, missing outputs, non-completed jobs) become logged **rejected** outcomes with their usage/batch provenance instead of aborting the whole build; only batch-level auth/model/timeout failures abort. Batch ids, request ids, statuses and input/output/error artifacts are journaled under `data/cache/llm_batch/` **before and while polling** (`batch_journal.jsonl`), so a timed-out or killed job can be resumed by id (`--batch-resume batch_…`) without resubmitting. Costs are computed at the 50%-discounted batch rates (`gpt-6-luna`: $0.05 in / $0.25 out / $1M, cached input $0.005; cache writes 1.25× input) and batch provenance (ids, request counts, `batch: true`/`batch_id` per call including rejected ones) is recorded in `manifest.json`/`usage.json`/`REPORT.md`. Limits: ≤ 50,000 requests and ≤ 200 MB per batch file (guarded).

**Anchored multi-language build (`synth-mqm build-anchored --config configs/anchored-en.json`)**

One *anchor* = one English Wikipedia source article. Anchors are built with respect to the English source:

- **English anchor language:** `anchor_clean` (clean source article, `anchor_reference`), `anchor_perturbed` (deterministic MQM perturbations of the English text), `anchor_doc_stress` (English doc-level stress). **There is no BETTER/improvement tier for English** (`llm.improve_anchor_lang=true` is rejected by config validation; no `agent_improved`/`llm_perturbed` row can exist for the anchor language).
- **Each target language** (e.g. `cs`, `de`) with a CX document of the same source article: `cx_pe` (DEFAULT human post-edit), `cx_mt` (raw MT if present), `agent_improved` (BETTER LLM improvement against the English source), `perturbed` (deterministic perturbations: **anchored plan** rows share a `plan_id` derived from the English anchor — source sentence + literal anchor token such as a number/proper noun, or the same untranslated English fragment — mirrored into every target language at the aligned sentence/token; `anchor_scope: "anchored"`; otherwise language-local fallback `anchor_scope: "language_local"`), `llm_perturbed` (LLM language-dependent perturbations, pending audit), `doc_stress`.
- **Acquisition:** `build-anchored` indexes the configured languages' documents (processed/pilot docs when present) and, if a language is missing and `acquisition.fetch_missing` / `--fetch-missing` is allowed, downloads the `cxpublishedtranslations` metadata + CX dump from Wikimedia and reconstructs the documents first (same cached `data/raw/cx/<lp>/` + `data/processed/` layout as `run_pilot.py`).
- **Config:** `configs/anchored-en.json` (anchors: mode `titles`/`topics`/`auto`, count, topics/titles, topic overrides, minimum language/word/section thresholds; perturbation: deterministic/anchored/LLM/doc-stress ops; llm: backend/model/reasoning effort/improve flags; acquisition). CLI overrides: `--backend`, `--replay-file`, `--no-llm`, `--llm-ops`, `--seed`, `--num-anchors`, `--titles`, `--fetch-missing`, `--out-dir`, `--data-dir`, `--batch-resume`, ….
- **Outputs:** `anchors.jsonl`, `plans.jsonl` (shared anchor plans with per-language status), `documents.jsonl` (English anchor docs + target-language docs), `candidates.jsonl` (every row carries `anchor_id`, `anchor_lang`, `lang`, `topic`, `anchor_scope`; anchored-plan perturbed rows additionally carry `plan_id`), `manifest.json` (`dataset_type: "anchored"`, anchors, plans, counts by kind/status/topic/lang/anchor, files hashes for documents/candidates/plans, LLM usage), `usage.json`, `failures.jsonl`, `audit_sheet.csv`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html` (anchored mode header/badges/cards; anchor docs show a reference note instead of a BETTER/DEFAULT ladder). Validated by `scripts/validate_dataset.py` (anchored checks: only `anchor_*` kinds for the anchor language, no improvement/LLM rows for English, plan references and plan-status↔row consistency, `plans.jsonl` hash, plus the generic span/usage/prompt-version/batch checks).

```powershell
# anchored build from config; demo uses cs+de (the target languages with overlapping CX docs in the local dump)
uv run synth-mqm build-anchored --config configs\anchored-en.json                 # live luna via Batch API (config default)
uv run synth-mqm build-anchored --config configs\anchored-en.json --backend openai  # live luna synchronous
uv run synth-mqm build-anchored --config configs\anchored-en.json --no-llm          # deterministic + anchor rows only
uv run synth-mqm build-anchored --config configs\my-anchors.json --fetch-missing --titles "Article A,Article B" --num-anchors 2
uv run python scripts\validate_dataset.py data\datasets\anchored-en-cs-de-v1
uv run python scripts\export_dataset.py data\datasets\anchored-en-cs-de-v1
```

**Multilingual all-to-all triplet build (`synth-mqm build-triplets --config configs/triplets-8lang.json`)**

A language-agnostic triplet pipeline over `["en","fr","de","pt","es","zh","ja","ru"]` where **every language can be a source or target** (`s→t`, `s≠t`), seeded by 5 English Wikipedia anchors acquired across all 8 wikis:

- **English anchor is only for better translations of other languages:** English rows are the anchor article (`role="anchor"`, `label_status="anchor_reference"`, `annotations.errors=[]`, `annotations.scores=null`) and the English negatives are perturbations of that anchor (`base_tier="human"`). **There is no BETTER row for English** and English is never a better source role/target tier (`source_role` for `s="en"` is always `anchor`; `positive_tier` for `t="en"` is always `human`). Non-English languages get a `better` row: an LLM minimal-edit improvement (`improve-v2` edit-only contract; source = English anchor article, target = human Wikipedia translation; `label_status="agent_claimed_improvement"`, `annotations.errors=[]`, `annotations.scores=null`).
- **Sources, positives, negatives:** non-English source roles are `human` or `better`; positive tiers are `human` or `better` (both filtered by availability per doc/language). **Positives carry no constructed gold MQM score:** `human` and `better` rows are assumed-clean/claimed references (`annotations.errors=[]`, `annotations.scores=null`) because the blind judge found residual background errors across all languages; there is **no `gold_positive` field**. Negatives are deterministic perturbations of the target base row of the same tier as the positive (`base_tier == positive_tier`), carrying one exact gold MQM error + `score_errors` (`label_status="gold_by_construction"`), with `record_id="<anchor_id>:<lang>:<base_tier>:neg_<op>"`; gold MQM annotations/scores exist **only** on these perturbed negatives (`annotations` in `candidates.jsonl`, `gold_negative` in `triplets.jsonl`).
- **Acquisition (`synth_mqm/wikipages.py`):** resolves titles via English `prop=langlinks&lllimit=500&redirects=1`, then fetches `prop=extracts|revisions&explaintext=1&exsectionformat=plain&rvprop=ids|timestamp&redirects=1` from each `https://<lang>.wikipedia.org/w/api.php`. Polite shared rate limiter (config `min_interval_sec`, default 2 s) + exponential backoff respecting `Retry-After` on HTTP 429 + 5xx/transport retries; raw cache `data/raw/wikipedia_pages/<lang>/` (langlinks under `_langlinks/`) with `retrieved_at`, resolved title, URL, revision id/timestamp, extract; reused on rerun (`--refresh-pages` refetches; `fetch_missing=false` + `--fetch-missing` semantics). Candidate titles are validated in all 8 languages (non-empty extract, revision/url, no disambiguation/list markers, `min_words`/`max_words`) and replaced by configured `fallback_titles` on failure (recorded in `manifest.acquisition.substitutions`/`rejected`). **Human translations are current Wikipedia article revisions (plain-text extracts), not CX raw-MT pairs.**
- **BETTER execution:** synchronous `--backend openai` (no Batch API; `openai-batch` rejected) through the existing content cache `data/cache/llm`, concurrent workers (`llm.concurrency`, default 4; `--concurrency`), semantic retries, usage/cost accounting (`cost_complete`). Rejected docs are logged in `failures.jsonl` with their `lang` and simply have no `better` row (triplets needing that better source/positive are omitted; combos recorded in `manifest.sampling`). `--no-llm` skips BETTER; `--backend replay --replay-file` is offline.
- **Deterministic negatives:** configured `negative_ops` (13 ops; `untranslated_insert` is rejected by config validation because it is source-language-specific across arbitrary pairs). `synth_mqm/perturb.py` was extended to be CJK-aware (`。！？` sentence splitting without following space, CJK character word units, `。` punct-delete, Cyrillic entities, Russian + more Spanish/Portuguese clause starters, CJK/Cyrillic junk markers) without changing Latin/Cyrillic behaviour. For each base row, ops run in config order with `seed_key="<seed>:<anchor>:<lang>:<base_tier>:neg:<op>"`, derived-seed retries (up to 12) if an op lands on a non-prose/citation sentence, duplicate-text rejection, exact span checks. Skips/yields and pool sizes are recorded in `manifest.negatives.by_lang` / `pool_sizes` / `skipped_examples`.
- **Sampling:** all 56 ordered pairs are enumerated; per anchor `pairs_per_anchor` (4) pairs are sampled deterministically and balanced (greedy: unused source/target within the anchor, balanced global source/target counts, seeded shuffled tie-break) → 20 pairs for 5 anchors, each language 2–3× as source and 2–3× as target. Per pair, roles/tiers are availability-filtered; for each `(source_role, positive_tier)` combo, `negatives_per_positive` (2) distinct valid negatives of the target base tier are chosen by `random.Random(f"{seed}:triplet:{anchor}:{s}:{t}:{role}:{tier}")`. `triplet_id = "<anchor_id>:<s>><t>:<source_role>><positive_tier>:neg_<op>"`.
- **Outputs (`dataset_type: "triplets"`):** `anchors.jsonl`, `documents.jsonl` (anchor × language full text + stats + revision/url), `candidates.jsonl` (`human`/`better` with `scores: null`, `perturbed` with gold errors/scores), `triplets.jsonl` (self-contained `source_text`/`positive_text`/`negative_text`, record refs, `gold_negative` only — no `gold_positive`, attribution URLs/revision ids), `manifest.json` (config, acquisition, sampling, negatives, better, counts, file hashes, llm usage, `label_trust`, prompt versions `improve-v2` / judge `null`), `usage.json`, `failures.jsonl`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html` (provenance, roles, counts, triplet excerpts with gold-negative error highlight).
- **Validation/export:** `scripts/validate_triplets.py` (also auto-delegated from `scripts/validate_dataset.py` when `dataset_type=="triplets"`) validates hashes/rows/bytes, anchors↔documents↔human rows, no better for en, better edit replay/validation/provenance, **positives (`human`/`better`) must have `annotations.errors == []` and `annotations.scores is None`**, perturbed base-row/span/op-replay/gold-scores, triplet refs/texts/role+tier rules/negative base tier/`gold_negative`/no `gold_positive` anywhere/attribution, sampling pairs/combos/counts, manifest↔usage/failures consistency, no batch provenance, and the secret scan. `scripts/export_dataset.py` is unchanged (generic deterministic zip + sidecar).
- **Evaluation:** `synth_mqm/evaluate_triplets.py` + `scripts/evaluate_triplets.py` run the blind `judge-v1` evaluation over triplets (SOURCE vs positive and SOURCE vs negative) and direct human-vs-BETTER pairs (SOURCE = English anchor vs human/better target), dedupe/cache by `(source_lang, target_lang, source_text, target_text)` in `data/cache/judge/`, record usage/cost/ledger, and write `results/triplets.jsonl`, `results/direct_human_vs_better.jsonl`, `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl` under `data/evaluations/<dataset>/`. `scripts/evaluate_datasets.py` auto-detects and redirects triplet datasets. `synth_mqm/evaluate_triplets.py:build_judged_pairs` + `scripts/export_judged_pairs.py` join a dataset with its evaluation into deterministic one-row-per-unique-judged-pair `judged_pairs.jsonl` (263 unique pairs from 350 occurrences in the live run; texts re-keyed from the dataset, usages merged, stale/unjudged evaluations rejected).

```powershell
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --no-llm          # human tiers only, offline
uv run synth-mqm build-triplets --config configs\triplets-8lang.json --backend replay --replay-file <fixture.jsonl>
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v1
```

## What the pipeline does

1. **Select topic-diverse documents** (`synth_mqm/topics.py`): fetch English Wikipedia categories + short description per article via the MediaWiki API (cached, retry/backoff on 429/5xx), classify with documented keyword rules into coarse topics (Medicine & Health, Business & economics, Geography & environment, History, Literature & writing, Film & media, Science & technology, Biography, Other), and pick one document per requested topic (deterministic ranking: primary-topic match → shortest source length → doc_id). `--doc-ids` bypasses selection; `--topics auto` picks distinct primary topics. Raw categories, scores and classification are stored per document and every row carries `topic`.
2. **Base candidates:** `cx_pe` clean human post-edit (DEFAULT), `cx_mt` raw machine translation (unlabeled proxy), 15 deterministic perturbations (`perturbed`, gold-by-construction MQM errors) and 6 document-level stress variants (`doc_stress`).
3. **BETTER (`agent_improved`):** one `gpt-6-luna` call per document (source + target with delimiter tags), edit-only Structured Outputs schema `{doc_id, edits[{original, improved, category, severity, reason}]}` (prompt version `improve-v2`). The improved text is reconstructed mechanically by applying the edits to the DEFAULT target; validator checks unique verbatim originals, allowed category/severity + non-empty reason, paragraph-break preservation, similarity ≥ 0.75 (no rewrites); harmless no-op entries (`original == improved` with valid metadata) are ignored and counted (`ignored_noop_edits`). Legacy responses that also include `improved_text` are still accepted if that text equals the reconstructed text. Semantic failures are retried with validator feedback then recorded in `failures.jsonl` (with a bounded `response_excerpt`).
4. **WORSE LLM perturbations (`llm_perturbed`):** one call per (document, op) on a deterministically selected unique prose sentence; 15-op DEMETR/SMAUG-derived catalogue in `synth_mqm/llm_perturb.py` (this 5-doc build uses 10 ops: negation, antonym, tense, aspect, hypernym, gender_pronoun, preposition_article, pos_shift, mask_infill, interrogative). Output may be `skip: true` when the op has no locus. Spans are computed mechanically from the edited sentence (word-boundary diff region) and validated (single line, similarity ≥ 0.55, no newline, no new bracket/mask chars, sentence unique in doc). Rows are `llm_generated_pending_audit`.
5. **Outputs:** `documents.jsonl`, `candidates.jsonl`, `manifest.json` (config, counts, usage, hashes, selection, wiki metadata), `usage.json` (per-request tokens/cost/status), `failures.jsonl`, `audit_sheet.csv`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html`. The build pipeline itself runs no MQM judge pass (labels are construction-based/claimed/pending-audit); evaluation is a separate step (`scripts/evaluate_datasets.py`, results under `data/evaluations/`, report `research/09-evaluation.md`).

### Label trust levels

| `label_status` | Rows | Meaning |
|---|---|---|
| `gold_by_construction` | `perturbed`, `doc_stress` | MQM type/severity/span/weight/scores fixed by construction |
| `clean_seed_assumed` | `cx_pe` | Published human post-edited CX translation; treated as clean seed (not guaranteed MQM-clean) |
| `agent_claimed_improvement` | `agent_improved` | BETTER minimal edits with rationales; same-model claim, pending independent judge/human audit |
| `llm_generated_pending_audit` | `llm_perturbed` | Span exact by diff, but whether the requested error was truly introduced is pending audit |
| `unlabeled_proxy_only` | `cx_mt` | Raw CX machine translation; no MQM label this iteration |

## v1 dataset (5 docs, 5 topics, en→is)

Location: `data/datasets/wiki-5docs-en2is-v1/` (data is git-ignored; regenerate with the commands above).

| doc_id | topic | source article | src words | tgt words | MT engine |
|---:|---|---|---:|---:|---|
| 1288174 | Medicine & Health | Audiology | 633 | 508 | Google |
| 2096638 | Business & economics | Marginal cost | 679 | 628 | Flores (NLLB) |
| 2044571 | Geography & environment | Bernardo O'Higgins National Park | 745 | 560 | Flores (NLLB) |
| 3645134 | History | Timothy Snyder | 920 | 616 | MinT |
| 2735663 | Literature & writing | Johan Harstad | 933 | 807 | MinT |

Current canonical build (live, sync `openai`): built `2026-12-17T07:42:25Z` (elapsed 15.26 s) with `--backend openai` against `gpt-6-luna` (`reasoning_effort: low`, seed 13, prompt versions `improve-v2` / `perturb-v1`, standard rates, rerun cost **$0.00090643** `cost_complete: true`; 55 requests = 50 accepted + 5 skipped + 0 rejected, **54 cache hits**, input 2,972 / cache-write 2,969 / output 1,070 (reasoning 570) tokens; `batch: false`, no batch ids). This run reused 54 cached responses and only re-requested BETTER for doc `2096638` (accepted on attempt 1 with 9 edits, 0.9801 char similarity / 0.9671 word similarity, 25 changed words). The original sync build (`2026-12-17T05:32:09Z`, 181.19 s) cost **$0.01489733** (55 requests = 49 accepted + 5 skipped + 1 rejected, 2 cache hits, input 42,108 / cache-write 22,441 / output 20,251 / reasoning 10,191 tokens), so total live sync build spend is **$0.01489733 + $0.00090643 = $0.01580376**. Dataset: **162 candidate rows** = 5 `cx_pe` + 5 `cx_mt` + **5 `agent_improved`** (BETTER accepted **5/5 docs** — **60 claimed edits**: 1288174 10, 2096638 9, 2044571 16, 3645134 12, 2735663 13; `ignored_noop_edits` 0, `reconstructs_improved_text: true`, `same_paragraph_breaks: true` for all) + 72 deterministic `perturbed` + **45 `llm_perturbed`** (pending audit) + 30 `doc_stress`. LLM ops: 10 (`gender_pronoun` accepted 2/5 — `það`→`hann` on 2096638 and `Hann`→`Hún` on 3645134 — skipped 3/5 with no gendered pronoun; `aspect` accepted 3/5, skipped 2/5 where Icelandic does not mark aspect on the selected verb; the other 8 ops accepted 5/5; `ne_swap` applies to 4/5 docs because `Marginal cost` has no named entity). Deterministic `sentence_truncate` 4/5 and `parenthetical_delete` 4/5 (no eligible locus in one doc). `failures.jsonl` has 5 entries (all 5 skipped LLM perturbations; no rejected calls). The previous replay build (163 rows, `backend: replay`, `subagent_fallback`, cost $0) is preserved unchanged as the archive `data/datasets/wiki-5docs-en2is-v1-replay/`.

Exports (via `scripts/export_dataset.py`, deterministic zip + sidecar with the real zip name): canonical live build `data/exports/wiki-5docs-en2is-v1.zip` (`sha256 d8ea33809d50294e29449a8d88a5c03742a8cd85242bfcf65b85ed97d994e883`, 192,521 B; zip entries verified byte-identical to the folder) and the preserved replay archive `data/exports/wiki-5docs-en2is-v1-replay.zip` (`sha256 1b2f61c1519927426aa03b26714e2d4861a33c5d1ba701308acd35b31cea00ab`, unchanged); anchored export `data/exports/anchored-en-cs-de-v1.zip` (`sha256 21bfcfaad54db9bdd6cb8a99b3689dcd706e01ad9df9ff087e1aaf159d034972`, unchanged).

See `data/datasets/wiki-5docs-en2is-v1/REPORT.md` for counts, yield per op, LLM backend provenance and reproduction commands, `manifest.json` for hashes/config and `research/07-v1-build-report.md` for the full build report. A browsable `reader.html` is generated with every build.

**Anchored multi-language demo dataset (live luna):** `data/datasets/anchored-en-cs-de-v1/` — 3 English anchors (`Covaxin`, `1983 Soviet nuclear false alarm incident`, `Minin and Pozharsky Square`) × target languages `cs` + `de` → **234 rows** (`anchor_clean` 3, `anchor_perturbed` 42, `anchor_doc_stress` 18, `cx_pe` 6, `cx_mt` 3, `agent_improved` 6, `perturbed` 90, `llm_perturbed` 30, `doc_stress` 36), 17 anchor plans, built live with `gpt-6-luna` (`openai`; final artifact refresh `2026-12-17T02:00:19Z` re-used cached responses for all 36 LLM calls at $0.0; last billed run $0.0011089; total demo spend ≈ $0.0207). Export `data/exports/anchored-en-cs-de-v1.zip` (`sha256 21bfcfaad54db9bdd6cb8a99b3689dcd706e01ad9df9ff087e1aaf159d034972`). QC review: `research/reviews/05-anchored-pipeline-review.md` (APPROVED after fixes). Full suite at the time of that task: 60 tests passing (83 now, including the triplet pipeline, triplet evaluation and judged-pairs export tests). See `research/08-anchored-multilang-pipeline.md`.

**Multilingual all-to-all triplet dataset (live luna, 8 languages):** `data/datasets/triplets-8lang-5docs-v1/` — 5 anchors (`Marginal cost` Business & economics, `Timothy Snyder` History, `Mount Everest` Geography & environment, `Poetry` Literature & writing, `Vaccine` Medicine & Health) × 8 languages (`en, fr, de, pt, es, zh, ja, ru`) = **40 documents** (current Wikipedia article revisions, plain-text extracts — not CX pairs), **956 candidates** (40 `human` + 35 `better` + 881 `perturbed`: 473 human-base + 408 better-base), **140 triplets**. **Positives (`human`/`better`) carry no constructed gold MQM score** (`annotations.errors: []`, `annotations.scores: null`, explicit note: assumed-clean/claimed references; residual errors may exist); **gold MQM annotations/scores exist only on the 881 `perturbed` negatives** (`gold_by_construction`; `gold_negative` in triplets) and there is no `gold_positive` field (validator-enforced). Built live with sync `openai`/`gpt-6-luna` (`reasoning_effort low`, concurrency 4, `improve-v2`, no Batch API; original build `2026-12-17T21:08:26Z`): **35/35 BETTER accepted** (5 per non-English language; 0 rejected, `failures.jsonl` empty; 99 claimed edits, 5 accepted docs with 0 edits) for **$0.10111464** (35 requests; 700,079 input / cache-write 699,968, output 27,215 incl. reasoning 16,334, total 727,294 tokens). **Rebuilt `2026-12-18T07:39:43Z` from the LLM cache** after dropping the zero-score baseline on `human` positives: 35/35 requests accepted as **35 cached hits**, 0 tokens, **$0.00000000** (`cost_complete: true`, elapsed 539.26 s); `documents.jsonl`/`anchors.jsonl`/`triplets.jsonl` byte-identical to v1, `candidates.jsonl` differs only in positive `annotations.scores: null`/notes (+ BETTER `provenance.cached: true`), manifest/usage/REPORT/reader refreshed. Acquisition verified all 5 preferred titles in all 8 wikis (no substitution; revisions/timestamps recorded): bounds `min_words=100`, `max_words=26000` were chosen because real article sizes range from two short stubs (`Timothy Snyder`/pt 107 words, `Marginal cost`/ru 159) to long articles (`Poetry`/ja 25,239 CJK units; `Mount Everest`/pt 95,105 chars), while all six fallback titles are equally or more oversized. Triplets: 20 balanced pairs (each language 2–3× source and target), `source_role` anchor 8 / human 66 / better 66, `positive_tier` human 76 / better 64, direction en→non_en 8 / non_en→en 12 / non_en→non_en 120; negative pool ≥6 valid negatives per base row (zh 6–11, ja 8–12, ru 10–13; 94 unavailable op applications recorded, mostly `sentence_truncate`/`parenthetical_delete` in zh/ja). Export `data/exports/triplets-8lang-5docs-v1.zip` (`sha256 135420f0c83b1cbf4219eec81b46e53877f6773d2acf2005ea62b7373fbc3359`, 23,280,351 B; all entries verified byte-identical to the folder). Validated with `scripts/validate_triplets.py` (plain + `uv run --env-file .env` secret scan, incl. human/better `scores: null`, no `gold_positive`) and via `scripts/validate_dataset.py`; **83 tests passing** (71 prior + 12 triplet evaluation tests incl. 2 judged-pairs export tests). Blind evaluation results (2026-12-17, unchanged) and the refreshed HF staging bundle are described below; full facts, per-language revisions/titles, negative yields, Phase 2 evaluation and caveats: `research/10-multilingual-triplets.md`.

## Blind MQM-judge evaluation

`synth_mqm/evaluate.py` + `scripts/evaluate_datasets.py` run a **blind, error-first MQM judge** (`gpt-6-luna`, prompt version `judge-v1`) over every row of the live 5-doc, anchored and replay datasets. The judge sees only SOURCE and TARGET + language names (no candidate kind/op/labels/gold); it returns JSON MQM errors (`type`, `severity`, `span_text`, `note`) and scores are derived algorithmically via `scoring.error_weight`/`score_errors` (critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1). Identical judge inputs are deduped across rows/datasets and cached in `data/cache/judge/` so reruns are free; results are written under `data/evaluations/` (git-ignored).

```powershell
uv run python scripts/evaluate_datasets.py --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --render-markdown data/evaluations/summary_tables.md
```

**Headline results (live run 2026-12-17, 559 rows → 423 unique judge inputs, 0 failures, 2,987,157 tokens, cost $0.51538512 `cost_complete: true`; cached rerun = 162/162 cache hits, $0):**
- The blind judge scores **BETTER > DEFAULT**: live `cx_pe` 59.20 → `agent_improved` 28.04 penalty (paired mean delta **−31.16**, 5/5 docs improved); anchored `cx_pe` 52.33 → `agent_improved` 32.33 (delta **−20.00**, 5/6 rows); replay 59.20 → 24.80 (delta −34.40, 4/5).
- Clean controls work: English `anchor_clean` 0.00 penalty / 0 errors (0% FPR) vs `anchor_perturbed` 2.19 (41/42 flagged, Spearman 0.77 with gold) and `anchor_doc_stress` 18.33; empty/gibberish/shuffled/unrelated doc-stress each flagged as one critical error (25). However, `cx_pe` "clean seeds" are flagged 100% (they contain real errors: 14.4 errors / 59.20 penalty live), so WORSE translated tiers do **not** score worse than DEFAULT in raw penalty (live `perturbed` 48.42, `llm_perturbed` 50.15, `doc_stress` 30.63; anchored `perturbed` 52.97, `llm_perturbed` 50.80) and judge–gold Spearman is negative/zero on mixed translated rows (live −0.30, anchored +0.05; severity within ±1 level 100%).
- Replay shared rows have identical judge scores; BETTER differs on all 5 docs (replay−live mean −3.24).

Limitations: single pass, same-model judge (self-preference risk), whole-document judging, no human audit, construction gold is not human MQM, no segment alignment. Full methodology, all per-tier/lang/scope/op tables and findings: **`research/09-evaluation.md`**.

### Triplet MQM-judge evaluation (Phase 2, completed)

`synth_mqm/evaluate_triplets.py` + `scripts/evaluate_triplets.py` run the same **blind `judge-v1`** judge (`gpt-6-luna`, reasoning `low`, sync `openai`, concurrency 6, cache `data/cache/judge`, cost cap `--max-cost-usd 2.0`) over the triplet dataset:

- **Triplets:** for every one of the 140 triplets, judge SOURCE vs TARGET=`positive_text` and SOURCE vs TARGET=`negative_text` (blind: language names + SOURCE/TARGET only; no id/role/tier/op/gold in prompts). Positive wins if positive penalty < negative penalty; `margin = negative − positive`.
- **Direct human-vs-BETTER:** for all 5×7 = 35 non-English docs with a `better` row, judge SOURCE = English anchor vs TARGET = human translation and vs TARGET = BETTER translation.
- **Dedupe/cache/usage:** 350 judge occurrences (140 triplet positive + 140 triplet negative + 35 direct human + 35 direct better) → **263 unique judge inputs**, 87 duplicates collapsed; **263/263 live calls accepted, 0 failed, 0 context-length errors**, input 4,863,782 / cache-write 4,862,993 / output 229,572 (reasoning 133,496) / total 5,093,354 tokens, **cost $0.72273914** (`cost_complete: true`, ledger 263 billed calls, budget cap $2.00 not reached); cached rerun = 263/263 cache hits, **$0**, 4.17 s, identical metrics.

**Headline results (live run `2026-12-17T21:28:59Z`; artifacts `data/evaluations/triplets-8lang-5docs-v1/`):**
- **Triplets (140 judged):** positive wins **75 (53.57%)**, ties 13 (9.29%), positive worse 52 (37.14%); mean penalty 29.63 (positive) vs 33.27 (negative), mean margin **+3.64** (median +2.0); mean errors 5.74 vs 6.43. **Positive flagged 100% and negative detection 100%** — the judge finds real residual errors in every clean positive, so binary FPR/detection are saturated and separation is weak; win rate is higher for `num_swap` 72.73%, `sentence_duplicate` 69.23%, `word_drop` 64.29%, `ne_swap` 58.82% and `non_en→en` triplets 83.33% (margin +21.0), but below 50% for `punct_delete` 16.67% (margin −16.33), `case_error` 33.33%, `unrelated_insert` 40%, `span_repeat` 45.45%.
- **Human vs BETTER direct quality (35 docs):** BETTER judged better on average — mean penalty **27.89 vs 31.80**, paired mean delta **−3.91** (median −5.0), **18 wins / 6 ties / 11 losses** (the 6 ties include the 5 zero-edit identical docs; among 30 edited docs: 18 wins / 1 tie / 11 losses, mean delta −4.57). By language BETTER wins on average in pt (80% wins, −19.2), ja (80%, −9.0), ru (60%, −6.2), zh (60%, −1.4) but loses in fr (20%, +2.0), de (20%, +2.0, 3 ties), es (40%, +4.4); by anchor it helps most on Timothy Snyder (−10.71) and Vaccine (−15.57), is slightly negative on Poetry (+2.27) and Mount Everest (+5.57).
- **BETTER as source role vs human source:** unpaired 56.06% wins / margin +4.82 (better source) vs 51.52% / +2.44 (human source); paired matched combos (same positive/negative targets, only SOURCE differs; n=10) have equal 40% win rates and mean margin −1.10 vs −6.90 (mean diff +5.8; better source higher in 3, human in 4, equal 3) — a weak/mixed margin edge, no clear win-rate gain.
- **BETTER as positive tier vs human positive:** human positives 61.84% wins / mean margin +6.17 vs better positives 43.75% / +0.64 (human source → better positive: 36.67% wins, margin −2.73) — BETTER positives do not improve triplet separation here.
- **Judge vs construction gold (negatives, 140):** detection 100%, penalty>0 100%; mean judge penalty 33.27 vs gold 5.48 (6.08×), Spearman(gold, judge) **+0.0909** overall (by target lang −0.33 zh … +0.36 ru), severity exact agreement 65.71% / within one level 96.43%, high for semantic ops (`sentence_delete`/`sentence_truncate` 100%, `ne_swap` 94.12%, `word_drop` 92.86%) and low for minor-gold ops (`case_error`/`char_typo`/`punct_delete`/`word_swap` 0% exact).

Full methodology, all tables (overall, source_role, positive_tier, role×tier, direction, negative_op, source/target language, anchor, paired source-role, direct human-vs-BETTER by language/anchor, gold agreement by op/language, positive FPR), artifact hashes and limitations: **`research/10-multilingual-triplets.md` §7**.

**Joined pair export & HF staging (2026-12-18, not uploaded):** `synth_mqm/evaluate_triplets.py:build_judged_pairs` + `scripts/export_judged_pairs.py` join the rebuilt dataset with the existing blind evaluation (no re-run) into deterministic `evaluation/judged_pairs.jsonl`: **263 unique judged pairs** from **350 occurrences** (280 triplet usages + 70 direct usages; 87 duplicates collapsed; 71 pairs with >1 usage, max 4), one row per `(source_lang, target_lang, source_text, target_text)` with `judge_key`, `judge_prompt_version`, `source_lang/target_lang`, `source_text/target_text`, sorted unique `source_record_ids`/`candidate_record_ids`, sorted unique `usages` (`{"triplet_id","side"}` and/or `{"direct_anchor_id","target_lang","tier"}`), `judge_score`, `judge_errors`, `judge_provenance`; stale/unjudged evaluations raise errors. The HF staging folder `data/exports/hf-triplets-8lang-5docs-v1/` was refreshed with the rebuilt dataset files, `EVALUATION.md` (copy of `research/10`), `EVALUATION_TABLES.md` (copy of `summary_tables.md`), rewritten `README.md` (new hashes/sizes, `judged_pairs` config, no-gold-positive note) and `evaluation/` (`judged_pairs.jsonl` sha256 `a52f3ec9baba122e49cf3673b9de797550846f4fcd701e9243b2c854a60ab642`, `judged_triplets.jsonl`, `judged_direct_human_vs_better.jsonl`, `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl`); validated (incl. `validate_triplets.py` on staging) and secret-scanned; no HF upload performed.

## Repo layout

```
synth-mqm/
├─ pyproject.toml / uv.lock / .python-version   # uv-managed project (Python 3.12), console script `synth-mqm`
├─ .env.example                                 # template only (real .env is git-ignored)
├─ LICENSE                                      # MIT for code; data is CC BY-SA 4.0
├─ synth_mqm/
│  ├─ cli.py           # `synth-mqm` CLI (build-dataset, build-anchored, build-triplets, render, --version)
│  ├─ pipeline.py      # end-to-end dataset builder, manifest/usage/report/audit sheet
│  ├─ llm.py           # OpenAI gpt-6-luna backends (sync Chat Completions + Batch API, Structured Outputs, retries, cache, usage) + ReplayBackend
│  ├─ anchored.py      # anchor-based multi-language build (English anchor: perturbed English, no improve; targets: improve + anchored/local perturbations; config-driven + Wikimedia acquisition)
│  ├─ triplets.py      # 8-language all-to-all triplet pipeline (human/better reference rows, deterministic negatives, balanced pair sampling, triplets.jsonl, reader/report/validator support)
│  ├─ wikipages.py     # polite MediaWiki API acquisition (langlinks + plain-text extracts + revisions, rate limiter/429 backoff, raw cache, page validation/fallbacks)
│  ├─ topics.py        # Wikipedia categories/description fetch + topic classifier + diverse selection
│  ├─ improve.py       # BETTER prompt/schema/validator/row builder
│  ├─ llm_perturb.py   # LLM perturber op catalogue (15 DEMETR/SMAUG ops), prompts, validators, row builder
│  ├─ perturb.py       # deterministic batch 1-2 perturbations (15 ops) with exact MQM spans
│  ├─ doc_stress.py    # document-level stress variants (6 ops)
│  ├─ scoring.py       # WMT-style MQM weights + length-normalised doc scores
│  ├─ evaluate.py      # blind MQM-judge evaluation (error-first JSON, derived scores, metrics/effects; 8-language LANG_NAMES, CJK-aware words)
│  ├─ evaluate_triplets.py # blind triplet evaluation (SOURCE vs positive/negative, direct human-vs-BETTER, paired source-role comparison, gold agreement, dedupe/guarded calls, markdown) + build_judged_pairs join export
│  ├─ cx.py            # CX corpus download/reconstruct helpers (acquisition)
│  ├─ reader.py        # HTML reader for dataset folders and legacy pilot folders
│  └─ render.py        # draft "score at the end" rendering
├─ configs/                                      # pipeline configs (anchored-en.json; triplets-8lang.json: 8 languages, 5 anchors, roles/tiers/negative ops, llm, acquisition)
├─ scripts/
│  ├─ run_pilot.py             # acquire/filter CX docs (stage 1; pilot)
│  ├─ build_replay_fixture.py  # convert recorded agent outputs -> replay JSONL fixture
│  ├─ validate_dataset.py      # dataset integrity validator (hashes, counts, spans, usage, prompt versions, batch provenance, secret scan; delegates triplets to validate_triplets.py)
│  ├─ validate_triplets.py     # triplet dataset validator (anchors/docs/candidates/triplets/sampling/manifest/usage/secret scan)
│  ├─ export_dataset.py        # deterministic dataset zip + sha256 sidecar (+ round-trip verification)
│  ├─ evaluate_datasets.py     # blind MQM-judge evaluation CLI (dedupe + cache, summary.json / per-row results; redirects triplet datasets)
│  ├─ evaluate_triplets.py     # blind triplet evaluation CLI (triplets + direct human-vs-BETTER; results/summary/usage/tables/ledger)
│  ├─ export_judged_pairs.py   # join a triplet dataset + evaluation results into deterministic evaluation/judged_pairs.jsonl (263 unique pairs)
│  ├─ agent_improve.py         # prepare/ingest workflow for subagent-driven BETTER outputs (legacy/fallback)
│  ├─ agent_perturb.py         # prepare/ingest workflow for subagent-driven LLM perturbation outputs
│  ├─ add_doc_stress.py        # doc-level stress rows for pilot folders
│  └─ make_reader.py           # thin wrapper -> synth_mqm.reader
├─ research/                   # 01-06 research notes + reviews/ (agent reviews) + build report
├─ tests/                      # pytest suite (validators, llm/cache/cost, topics golden, e2e replay, triplets, triplet evaluation, judged-pairs export; 83 tests)
└─ data/                       # git-ignored: raw dumps, pilot artifacts, caches, datasets/
```

## Research & reviews

- `research/01-mqm-research.md` — MQM framework, scoring conventions, LLM judges, long-text issues, synthetic data prior art.
- `research/02-wikipedia-parallel-sources.md` — Wikipedia CX corpus, WikiMatrix, FLORES, other sources.
- `research/03-pilot-results.md` — en→is / en→cs / en→de pilot results, perturbation inventory, BETTER/DEFAULT/WORSE ladder.
- `research/04-perturbation-taxonomy.md` — DEMETR/SMAUG/xCOMET/MetricX types mapped to MQM, implemented vs planned.
- `research/05-perturbation-methods-and-prompts.md` — exact recipes, models, parameters, validators and verbatim prompts from the source papers + repos.
- `research/06-production-pipeline-research.md` — gpt-6-luna facts, Structured Outputs practices, topic taxonomy, scope decisions.
- `research/07-v1-build-report.md` — what was built/run in the v1 iteration, results, issues, reviews.
- `research/08-anchored-multilang-pipeline.md` — anchored multi-language pipeline (English anchor + cs/de targets).
- `research/09-evaluation.md` — blind MQM-judge evaluation over all datasets/tiers (methodology, results tables, judge–gold agreement, limitations).
- `research/10-multilingual-triplets.md` — 8-language all-to-all triplet pipeline, live 5-doc dataset facts, and Phase 2 blind MQM-judge evaluation (triplet win rates/margins by role/tier/op/language/direction, paired source-role comparison, direct human-vs-BETTER comparison, judge-vs-gold, costs and limitations).
- `research/reviews/` — independent agent reviews (research/design, code, dataset, QC/guide audit) and how findings were addressed.

## Notes

- Legacy pilot/non-uv scripts can still be run with `uv run python scripts/<name>.py`; the pilot dataset folders remain under `data/pilot/`.
- Never commit `.env`, `data/`, or generated corpora (see `.gitignore` and `git check-ignore -v .env data`).
- Wikipedia / Wikimedia Content Translation text, and derivative perturbations/improvements, are **CC BY-SA 4.0**; keep `LICENSE-DATA.md`, source/target URLs, titles and revision IDs with any redistribution. Code is MIT.
