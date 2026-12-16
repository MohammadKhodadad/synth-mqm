# synth-mqm

Synthetic **long-text translation dataset** builder built on Wikipedia Content Translation (CX) documents, with a per-document quality ladder:

**BETTER** (LLM minimal-edit improvement of the human post-edit) → **DEFAULT** (published human post-edited translation) → **WORSE** (deterministic + LLM perturbations and document-level stress variants).

- **Code:** Python 3.12 project managed by **[uv](https://docs.astral.sh/uv/)** (dev + test deps included).
- **LLM backend:** OpenAI **`gpt-6-luna`** (model alias `luna`) via Chat Completions with Structured Outputs, prompt caching, retries, usage/cost accounting — synchronous (`--backend openai`) or **Batch API** (`--backend openai-batch`, 50% cheaper, separate queue, ≤ 24 h completion window, batch ids/artifacts recorded); plus an offline **`replay`** backend for deterministic tests/demos and for rebuilding a dataset from recorded LLM responses.
- **Dataset scope:** 5 Wikipedia documents from 5 different topics; no MQM judge/annotation pass yet (construction labels, claimed improvements and pending-audit flags are explicit). See `research/06-production-pipeline-research.md` and `research/reviews/`.

## Quick start

```powershell
# 1. environment (uv)
uv sync                      # creates .venv from uv.lock (Python 3.12)

# 2. secrets: put the key in .env at the repo root (git-ignored, never commit it)
Copy-Item .env.example .env  # then edit .env: OPENAI_API_KEY=...
# .env is ignored by .gitignore; check with: git check-ignore -v .env

# 3. tests & lint
uv run pytest -q
uv run ruff check synth_mqm tests scripts/build_replay_fixture.py scripts/make_reader.py scripts/validate_dataset.py

# 4. build a dataset (live OpenAI gpt-6-luna via Batch API — 50% cheaper; separate queue, up to 24 h)
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 `
  --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" `
  --backend openai-batch --model gpt-6-luna --reasoning-effort low `
  --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative"
# (use --backend openai for the synchronous Chat Completions path instead; same prompts/schemas/validators)

# offline/deterministic rebuild from recorded responses (no API key needed)
uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 `
  --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" `
  --backend replay --replay-file data\replay\wiki-5docs-en2is-v1.replay.jsonl `
  --replay-provider subagent_fallback --replay-model subagent-fallback `
  --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative"

# render a browsable HTML reader for a dataset folder (or legacy pilot folder)
uv run synth-mqm render data\datasets\wiki-5docs-en2is-v1
```

Prerequisites: the CX pilot acquisition stage has been run (`scripts/run_pilot.py --src en --tgt is`) producing `data/pilot/en2is/pilot_docs.jsonl`; `build-dataset` reads that by default (override with `--docs-jsonl`).

> **API key note (2026-12-16):** the `OPENAI_API_KEY` present in the local `.env` returned `401 Your API key has expired` when tested against `gpt-6-luna`. The v1 dataset was therefore built with `--backend replay` from recorded subagent responses; those rows are provenance-labelled (`subagent_fallback`), not live luna calls. Replace the key in `.env` and rerun the `--backend openai-batch` (or `--backend openai`) command to regenerate with luna.

## CLI

```
synth-mqm --version
synth-mqm build-dataset --help
synth-mqm render <dataset-or-pilot-folder>
```

`build-dataset` options (see `--help`): `--lp`, `--name`, `--topics` (comma list, `auto`, or `none` with `--doc-ids`), `--doc-ids`, `--num-docs`, `--seed`, `--backend {openai,openai-batch,replay}`, `--model` (default `gpt-6-luna`), `--reasoning-effort`, `--replay-file`, `--replay-provider`, `--replay-model`, `--llm-ops` (`all`/`none`/comma list), `--no-llm`, `--improve-max-output-tokens`, `--perturb-max-output-tokens`, `--max-semantic-retries`, `--batch-poll-interval` (default 10 s), `--batch-timeout` (default 7200 s), `--docs-jsonl`, `--data-dir`, `--out-dir`.

**Batch API (`--backend openai-batch`):** each LLM stage (BETTER, then LLM perturbations) is submitted as one Batch job: a JSONL file of Chat Completions requests (`custom_id` = request id) is uploaded, polled until `completed`, and its output/error files are parsed with the same cache, refusal/truncation/content-filter handling, validator-feedback retry rounds (failed items go into a follow-up batch) and parameter-style fallbacks as the sync path. Costs are computed at the 50%-discounted batch rates (`gpt-6-luna`: $0.05 in / $0.25 out / $1M, cached input $0.005); batch ids, request counts and input/output artifacts (`data/cache/llm_batch/`) are recorded in `manifest.json`/`usage.json`/`REPORT.md`. Limits: ≤ 50,000 requests and ≤ 200 MB per batch file; BETTER and LLM-perturb each wait for their batch to complete (5 + 50 requests for the default build).

## What the pipeline does

1. **Select topic-diverse documents** (`synth_mqm/topics.py`): fetch English Wikipedia categories + short description per article via the MediaWiki API (cached, retry/backoff on 429/5xx), classify with documented keyword rules into coarse topics (Medicine & Health, Business & economics, Geography & environment, History, Literature & writing, Film & media, Science & technology, Biography, Other), and pick one document per requested topic (deterministic ranking: primary-topic match → shortest source length → doc_id). `--doc-ids` bypasses selection; `--topics auto` picks distinct primary topics. Raw categories, scores and classification are stored per document and every row carries `topic`.
2. **Base candidates:** `cx_pe` clean human post-edit (DEFAULT), `cx_mt` raw machine translation (unlabeled proxy), 15 deterministic perturbations (`perturbed`, gold-by-construction MQM errors) and 6 document-level stress variants (`doc_stress`).
3. **BETTER (`agent_improved`):** one `gpt-6-luna` call per document (source + target with delimiter tags), Structured Outputs schema `{doc_id, improved_text, edits[{original, improved, category, severity, reason}]}`; validator checks exact substring application, reconstruction of `improved_text`, paragraph-break preservation, similarity ≥ 0.75, allowed categories/severities, no no-op edits; semantic failures are retried with validator feedback then recorded in `failures.jsonl`.
4. **WORSE LLM perturbations (`llm_perturbed`):** one call per (document, op) on a deterministically selected unique prose sentence; 15-op DEMETR/SMAUG-derived catalogue in `synth_mqm/llm_perturb.py` (this 5-doc build uses 10 ops: negation, antonym, tense, aspect, hypernym, gender_pronoun, preposition_article, pos_shift, mask_infill, interrogative). Output may be `skip: true` when the op has no locus. Spans are computed mechanically from the edited sentence (word-boundary diff region) and validated (single line, similarity ≥ 0.55, no newline, no new bracket/mask chars, sentence unique in doc). Rows are `llm_generated_pending_audit`.
5. **Outputs:** `documents.jsonl`, `candidates.jsonl`, `manifest.json` (config, counts, usage, hashes, selection, wiki metadata), `usage.json` (per-request tokens/cost/status), `failures.jsonl`, `audit_sheet.csv`, `REPORT.md`, `LICENSE-DATA.md`, `reader.html`. No MQM judge/annotation pass is run in this iteration.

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

Current build (built with `--backend replay` from recorded subagent responses because the `.env` key is expired — see the note above): **163 candidate rows** = 5 `cx_pe` + 5 `cx_mt` + 5 `agent_improved` + 72 deterministic `perturbed` + 46 `llm_perturbed` (pending audit) + 30 `doc_stress`; LLM ops: 10 (`gender_pronoun` accepted on 1/5 docs — `Hann`→`Hún` — and honestly skipped on 4/5 where the selected sentence has no gendered pronoun; `ne_swap` applies to 4/5 docs because `Marginal cost` has no named entity). Deterministic `sentence_truncate` 4/5 and `parenthetical_delete` 4/5 (no eligible locus in one doc). Export: `data/exports/wiki-5docs-en2is-v1.zip` (`sha256 f78e06ac462c6dee8f508b7c6a54f176d1788afa5db67e47d4db8cfbd96011be`).

See `data/datasets/wiki-5docs-en2is-v1/REPORT.md` for counts, yield per op, LLM backend provenance and reproduction commands, `manifest.json` for hashes/config and `research/07-v1-build-report.md` for the full build report. A browsable `reader.html` is generated with every build.

## Repo layout

```
synth-mqm/
├─ pyproject.toml / uv.lock / .python-version   # uv-managed project (Python 3.12), console script `synth-mqm`
├─ .env.example                                 # template only (real .env is git-ignored)
├─ LICENSE                                      # MIT for code; data is CC BY-SA 4.0
├─ synth_mqm/
│  ├─ cli.py           # `synth-mqm` CLI (build-dataset, render, --version)
│  ├─ pipeline.py      # end-to-end dataset builder, manifest/usage/report/audit sheet
│  ├─ llm.py           # OpenAI gpt-6-luna backends (sync Chat Completions + Batch API, Structured Outputs, retries, cache, usage) + ReplayBackend
│  ├─ topics.py        # Wikipedia categories/description fetch + topic classifier + diverse selection
│  ├─ improve.py       # BETTER prompt/schema/validator/row builder
│  ├─ llm_perturb.py   # LLM perturber op catalogue (15 DEMETR/SMAUG ops), prompts, validators, row builder
│  ├─ perturb.py       # deterministic batch 1-2 perturbations (15 ops) with exact MQM spans
│  ├─ doc_stress.py    # document-level stress variants (6 ops)
│  ├─ scoring.py       # WMT-style MQM weights + length-normalised doc scores
│  ├─ cx.py            # CX corpus download/reconstruct helpers (acquisition)
│  ├─ reader.py        # HTML reader for dataset folders and legacy pilot folders
│  └─ render.py        # draft "score at the end" rendering
├─ scripts/
│  ├─ run_pilot.py             # acquire/filter CX docs (stage 1; pilot)
│  ├─ build_replay_fixture.py  # convert recorded agent outputs -> replay JSONL fixture
│  ├─ validate_dataset.py      # dataset integrity validator (hashes, counts, spans, usage, secret scan)
│  ├─ agent_improve.py         # prepare/ingest workflow for subagent-driven BETTER outputs (legacy/fallback)
│  ├─ agent_perturb.py         # prepare/ingest workflow for subagent-driven LLM perturbation outputs
│  ├─ add_doc_stress.py        # doc-level stress rows for pilot folders
│  └─ make_reader.py           # thin wrapper -> synth_mqm.reader
├─ research/                   # 01-06 research notes + reviews/ (agent reviews) + build report
├─ tests/                      # pytest suite (validators, llm/cache/cost, topics golden, e2e replay)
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
- `research/reviews/` — independent agent reviews (research/design, code, dataset) and how findings were addressed.

## Notes

- Legacy pilot/non-uv scripts can still be run with `uv run python scripts/<name>.py`; the pilot dataset folders remain under `data/pilot/`.
- Never commit `.env`, `data/`, or generated corpora (see `.gitignore` and `git check-ignore -v .env data`).
- Wikipedia / Wikimedia Content Translation text, and derivative perturbations/improvements, are **CC BY-SA 4.0**; keep `LICENSE-DATA.md`, source/target URLs, titles and revision IDs with any redistribution. Code is MIT.
