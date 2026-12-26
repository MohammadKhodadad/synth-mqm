# AGENTS.md — SynthMQM project guide

This repository (`synth-mqm`) is a uv-managed research pipeline that builds synthetic long-text translation datasets (BETTER / DEFAULT / WORSE tiers) from Wikipedia Content Translation (CX) documents. All agents working in this repo must follow this guide.

## Roles

- **Supervisor** (`supervisor`, default primary agent): plans tasks, delegates implementation to `developer` and independent review to `quality-controller` (or `explore` for read-only reconnaissance), maintains the task record, and reports only verified, QC-approved results. The Supervisor does **not** edit code, docs, configs, or datasets — the only files it writes are task records under `research/reviews/tasks/<task-id>.md`.
- **Developer** (`developer`): implements tasks (code, tests, docs, configs, generated datasets/exports) and runs tests, lint, validators, and exports. Reports exact commands, results, and hashes. Does not approve its own work.
- **Quality Controller** (`quality-controller`): read-only, independent reviewer. Verifies the working tree and artifacts against the task requirements, runs tests/lint/validator/export verification and read-only git commands, classifies findings as P0/P1/P2, and issues an explicit `QC VERDICT: APPROVED` or `QC VERDICT: CHANGES_REQUESTED`. Never edits repository files.

## Workflow (required for every task)

1. **Plan** — Supervisor defines the task id/goal/acceptance criteria and writes `research/reviews/tasks/<task-id>.md`.
2. **Implement** — Supervisor delegates to `developer` with the task id and requirements.
3. **Test** — Developer runs the relevant checks and records evidence (commands + results + artifact hashes/costs).
4. **Independent Review** — Supervisor delegates to `quality-controller`, who verifies the implementation and artifacts and returns a verdict with findings.
5. **Correct Issues** — Any `CHANGES_REQUESTED` findings (P0/P1 must be fixed; P2 either fixed or explicitly documented with reviewer agreement) are fixed by `developer` and re-reviewed.
6. **Final Verification** — QC must verify the final artifact/commit. A task is complete only when its task record contains documented verification evidence **and** an explicit `QC VERDICT: APPROVED` for the final artifact/state. Post-approval changes require a delta re-review before claiming completion.

No task may be reported as done on the basis of "should work" or unexecuted checks.

## Task records (`research/reviews/tasks/<task-id>.md`)

The Supervisor owns these files and updates the record at every stage:

```markdown
# Task <task-id> — <short title>

- Created / updated (UTC):
- Owner: supervisor
- Goal / acceptance criteria:
- Scope / non-goals:

## Plan
- Steps, files expected to change, verification plan.

## Implementation (developer)
- Commits / files changed:
- Commands run + results (tests, lint, validator, export verify):
- Artifacts / hashes / costs:

## Independent review (quality-controller)
- Round N — `QC VERDICT: ...`
- Findings (P0/P1/P2) and dispositions:
- Evidence checked:

## Final verification
- Commands + results:
- Final artifact hashes:
- QC approval (final artifact/commit):
```

## Project commands

Run commands from the repository root with `uv`:

- Install/sync environment: `uv sync`
- Tests: `uv run pytest -q`
- Lint (our files; exclude untracked foreign `synth_mqm/acquire.py` — see below):
  `uv run ruff check synth_mqm/anchored.py synth_mqm/cli.py synth_mqm/reader.py tests/ scripts/validate_dataset.py scripts/export_dataset.py scripts/build_replay_fixture.py scripts/make_reader.py`
  (lint any additional files you touch).
- Validate a dataset (integrity + secret scan when `OPENAI_API_KEY` is in the environment):
  `uv run python scripts/validate_dataset.py <dataset-dir>`
  or, to load the key from `.env` without printing it:
  `uv run --env-file .env python scripts/validate_dataset.py <dataset-dir>`
- Export dataset (deterministic zip + matching `.sha256` sidecar, verifies round-trip):
  `uv run python scripts/export_dataset.py <dataset-dir>`
- CX training pipeline: `uv run python main.py --config configs/triplets-cx-2000.json --run-id cx-2000-01`
  (add `base` after `main.py` for acquisition/verification only).
- Auxiliary anchored pipeline: `uv run synth-mqm build-anchored --config <your-anchored-config.json>`
  options: `--backend {openai,openai-batch,replay}`, `--model`, `--reasoning-effort`, `--no-llm`, `--replay-file`, `--out-dir`, `--data-dir`, `--titles`, `--num-anchors`, `--fetch-missing`, `--seed`, `--llm-ops`, `--batch-*`.
- Classic pipeline: `uv run synth-mqm build-dataset --lp en2is --name <name> ...`.

## Data, LLM, and secret rules

- **Secrets:** the OpenAI API key lives only in the git-ignored `.env` (template: `.env.example`). Never print, log, echo, or commit key values; never put them in datasets, docs, exports, task records, or review logs. Verify `.env` stays ignored and run the validator's secret-scan check where relevant.
- **LLM backends:** use OpenAI `gpt-6-luna` via `luna` for LLM tiers. Prefer the Batch API for cost (`--backend openai-batch`); synchronous `--backend openai` for small runs/probes; `--backend replay` is explicit offline replay with **no silent fallback**. Never describe a dataset as live luna unless its `manifest.json` / `usage.json` / `REPORT.md` prove it (correct backend, model, prompt versions, batch history, nonzero billed usage); replay output is labelled `subagent_fallback`.
- **Batch jobs:** never start a duplicate live batch while one is in flight/pending; use the journal/`--batch-resume <batch-id>` after timeouts. Record spend from manifest/usage; cost numbers in docs must match artifacts.
- **Anchored dataset invariants:** `anchor_lang` is `"en"`; English anchor rows are only `anchor_clean`, `anchor_perturbed`, `anchor_doc_stress` (no improvement, LLM-perturbation, or translation tiers for English); target languages get `cx_pe`, `cx_mt` (when the CX doc has MT), `agent_improved` (improved against the English source), `perturbed` (anchored plans share `plan_id` across languages; non-alignable ops fall back language-local), `llm_perturbed` (pending audit), and `doc_stress`. `plan_id` appears only on anchored-plan rows. `plans.jsonl` is covered by the manifest hash. English is never inserted into itself (`untranslated_insert` skipped for the anchor language).
- **Scope:** no MQM judge/annotation pass unless the task explicitly asks for one; keep label statuses/flags explicit in every row/artifact.
- **Attribution/license:** data is CC BY-SA 4.0 with per-record Wikipedia URLs/revisions; preserve attribution and `LICENSE-DATA.md`.
- **Documentation sync:** after any dataset/artifact change, rerun validation + export, and update README/research docs/review logs/manifest numbers and hashes together so every claimed count/hash/cost is backed by an artifact field.
- **Foreign file:** `synth_mqm/acquire.py` is an untracked file not created by this project's pipeline work — leave it untouched and exclude it from lint/quality gates.

## Testing and quality rules

- Prefer offline tests: replay fixtures or `--no-llm`; never require live network/API calls in tests.
- New behavior and bug fixes need tests; negative tests for validator/QC fixes are expected.
- Before reporting completion: `uv run pytest -q` passing, ruff clean on touched files, validator OK (and export verification if dataset artifacts changed), and an independent `QC VERDICT: APPROVED` recorded in the task record.
- Be explicit about limitations and residual P2 caveats; do not hide or overstate results.
