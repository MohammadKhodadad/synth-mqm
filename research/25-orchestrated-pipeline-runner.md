# 25 — Generic config-driven pipeline orchestrator

Historical implementation note: the linked-article acquisition and commands below are
not valid training inputs. See the [README](../README.md#inventory-preflight-and-deployment) for
the current Wikimedia CX inventory workflow, variable target coverage, and offline capacity preflight.

Task record: `research/reviews/tasks/pilot1000-runner.md` (filename retained; the implementation is
generic and not named after any particular corpus size).

## Files

- `synth_mqm/base_corpus.py` — small hook to accept the orchestrator's injected `RunProgress` (single ticker/writer) and skip closing it.
- repo-root `main.py` — delegates to `synth_mqm/pipeline_cli.py` for full runs (`--config <master.json> [--run-id ...]`) or acquisition only (`base --config configs/pilot100.json`). The legacy `scripts/run_pipeline.py` and `scripts/run_pilot_base.py` launch the same respective commands.
- `synth_mqm/orchestrator.py` — config validation, stage runners, shared progress wrapper,
  hashed unit checkpoints, per-doc RTT journal and human-only finalizer.
- `synth_mqm/pilot_validation.py` — offline `validate_pilot_output` (also exposed through `orchestrator`), sharing metadata and file checks via `pilot_contract.py`. Row checks use the packaged `synth_mqm/validate_triplets.py`; `scripts/validate_triplets.py` remains a compatibility launcher for stock datasets.
- `synth_mqm/budget.py` — shared `BudgetGuard` (moved out of `scripts/rerun_llm_perturb.py`,
  which now imports it).
- `configs/triplets-8lang-pilot1000.json` — self-contained example master config (base acquisition
  fields + `paths`/`logging`/`pilot` orchestration fields); `configs/pilot1000.json` remains as the
  seed/reference base-corpus config and all other configs remain unchanged and valid.
- `tests/test_pilot1000_runner.py` — offline mocked tiny-config tests (base acquisition with a fake
  MediaWiki session, fake prompt-v2 LLM backend with response cache/cost, shared fake Argos
  translator; no network, no paid calls, no real Argos run).

## One command

```bash
uv run python main.py --config configs/triplets-8lang-pilot1000.json --run-id pilot1000-server-1
```

All counts/tiers/ops/prompt version/verify flags/budgets/time cap/output paths/run id come from the
config; CLI flags override individual values (`--out-dir`, `--base-out-dir`, `--log-dir`,
`--run-log-dir`, `--run-dir`, `--checkpoint-dir`, `--stage-checkpoint-dir`, `--max-cost-usd`,
`--rtt-max-hours`, `--llm-cache-dir`, `--rtt-cache-dir`, `--backend`, `--replay-file`, `--model`,
`--reasoning-effort`, `--concurrency`, `--no-llm`, `--overwrite`, `--no-export`, `--eval-hook`,
`--refresh-pages`, `--offline`, `--quiet`, `--heartbeat-sec`). The code contains no hardcoded
anchor/row counts, language lists, USD cap, hour cap or config names.

## Config fields used by the orchestrator

- `pilot` (optional object):
  - `out_dir` (fallback `output.out_dir`), `base_corpus_output_dir`/`raw_cache_dir`/`log_dir`/
    `checkpoint_dir`/`stage_checkpoint_dir`/`runs_dir`/`rtt_cache_dir`/`argos_packages_dir`/
    `llm_cache_dir`/`exports_dir` (fallbacks: top-level `paths`, then repo-root-relative defaults);
  - `llm_max_cost_usd` (legacy `llm_perturbation_budget_cap_usd_target` also accepted; CLI
    `--max-cost-usd`); required when the LLM stage is active — the orchestrator refuses to run
    uncapped live LLM generation;
  - `rtt_wall_time_cap_hours` (CLI `--rtt-max-hours`; optional, `null` = no cap);
  - `llm_max_output_tokens`, `run_id` (optional default), `skip_better` (must be true),
    `export_enabled`, `export_name`, `evaluation_hook`;
  - legacy/self-contained base fields: `target_anchors`, `per_topic`, `base_corpus_name`,
    `base_corpus_config` (optional fallback when the acquisition block lacks inline settings).
- `acquisition`: `titles` + title->topic `topics` (or topic->titles lists) + optional
  `target_anchors`, `per_topic`, `seed_source`, `batched_langlinks`, filters/rate limit/user agent.
  The base-corpus config is derived + validated with `base_corpus.validate_base_config`.
- `multi_perturbation.strength_tiers` (required when deterministic enabled), `llm_perturbation.
  strength_tiers` + `ops`/`prompt_version`/`verify`/`base_tier`, `rtt_perturbation` (types,
  selection, `max_attempts_per_row`, base_tier), `triplets` (`source_roles`/`positive_tiers` must be
  `["human"]`, pairs/negatives quotas/ops), `evaluation`, `llm`.
- `paths`/`logging`: base paths + `heartbeat_sec` (validated 0 < x <= 30 s).

## Stages, logs and checkpoints

Stage order: `base` -> `convert` -> `better` -> `deterministic` -> `llm` -> `rtt` -> `finalize`.

- **base**: `base_corpus.run_base_corpus` with the `logging` heartbeat, shared progress/console
  files and base candidate checkpoints/raw cache. An existing complete base corpus matching the
  config's derived base config (pool hash, languages, filters, target anchors) is reused; an
  incompatible existing base dir is only replaced with explicit `--overwrite` or another
  `--base-out-dir`.
- **convert**: reads base `anchors.jsonl`/`documents.jsonl`, builds the builder anchor/doc dicts,
  and creates human rows via `build_human_rows` (English anchors `anchor_reference`, non-English
  `clean_seed_assumed`).
- **better**: logged `stage_skipped`, zero improve calls/rows; final manifest records
  `better.skipped=true`, `expected/accepted/rows=0`, `subset_written=false`.
- **deterministic**: `build_strength_tier_negative_rows` with `_triplet_pools` built once and a
  per-unit hashed checkpoint (`<stage_checkpoint_dir>/<build_key>/deterministic-<deps>/`). Rows are
  returned by the builder (checkpoint hits restore completed `tier-n` units); stage/unit progress,
  attempts, shortfall and rows/sec are logged. Sequential (no cross-tier sharding/workers); resume
  is unit-level. Deterministic stage checkpoint keys include the deterministic stage config
  (tiers/counts/ops/seed) + base-row fingerprint.
- **llm**: `build_llm_strength_tier_rows` behind `BudgetGuard` (`max_cost_usd` hard cap,
  conservative pre-call upper-bound reservation, cumulative `budget_state.json` per run-id). Uses
  the configured prompt version/verify flag (`v2` in the example), human bases only. Partial
  budget stop is graceful: builder returns generated rows + shortfall, stage status is
  `partial_budget_stop`, manifest records `budget_stopped`/`stop_reason`/spent/denied calls, and
  finalization still produces a valid dataset with recorded shortfall. Checkpoint key includes LLM
  stage config + base/deterministic row fingerprints (+ replay fixture hash) and backend/model;
  LLM response cache (content-addressed by request id) is reused across runs/config changes.
- **rtt**: For active local RTT, `uv sync` provides Argos; before acquisition the orchestrator
  prepares the configured languages and enabled pivots in `argos_packages_dir` (both English relay
  directions) plus MiniSBD splitters in the sibling `minisbd` cache. `synth_mqm/argos_models.py`
  pins official downloads by SHA-256. `--offline` requires cached assets and disallows a live LLM
  backend (use replay or `--no-llm`). Injected RTT providers bypass setup.
  `build_rtt_rows` is invoked per document (selection/typed/legacy configs) with one shared
  translator (lazy native models or injected fake) and per-document atomic checkpoints under
  `<stage_checkpoint_dir>/<build_key>/rtt-<deps>/`. Builder progress records every doc/slot/attempt/
  translate-leg; orchestrator logs `doc_work_start`/`doc_done`/`checkpoint_hit` and a wall-time cap
  check before each document. Cap reached: logs `time_cap_reached`, `doc_skipped_time_cap`,
  `partial_stop`, preserves generated rows + completed doc checkpoints, records
  `docs_skipped_time_cap`/`total_shortfall`/`time_cap_reached` and stage status `partial_time_cap`.
  Cap is per invocation; resuming with the same run-id restores completed docs and gets a fresh
  cap. RTT checkpoint key includes RTT config + base/deterministic/LLM row fingerprints; the local
  translation cache (`rtt_cache_dir`) is reused when RTT config changes.
- **finalize**: human-only triplets via `sample_pairs` + `build_triplets` +
  `order_triplets_for_output` + `build_sampling_manifest`, standard artifact layout
  (`documents.jsonl`, `anchors.jsonl`, `candidates.jsonl`, `triplets.jsonl`,
  `subsets/<non-empty group>.jsonl`, `subsets/document_groups.jsonl`, `usage.json`,
  `failures.jsonl`, `LICENSE-DATA.md`, `REPORT.md`, `reader.html`, `eval_plan.json`,
  `manifest.json`), `validate_pilot_output` on staging, atomic publish and deterministic zip +
  `.sha256` export (`export_verified`). The optional evaluation hook only writes `eval_plan.json`
  and logs `eval_hook_prepared`.

Logs per run: `<paths.log_dir>/<run-id>/progress.jsonl` (all stages, shared `BuildProgress`-style
JSONL with `run_id`, plus base-corpus records), `console.log` (flushed human lines), and
`stages/<stage>.jsonl` (per-stage JSONL, including `base`, `better`, `deterministic`, `llm`,
`llm_strength`, `rtt`, `finalize`). Run work dir `<paths.runs_dir>/<run-id>/` holds
`stage_status.json` (atomic per-stage status/counts/timing), `budget_state.json`, stage summaries,
`final_validation.json` and `run_summary.json`.

## Finalization / validation choice

The stock `_write_triplet_outputs` finalizer is coupled to a BETTER/improve stage (manifest
`llm.stages` always starts with `improve`, license always states human translations were minimally
edited by an LLM, report/reader describe BETTER). For a human-only pilot that would misrepresent
the dataset, so finalization is pilot-specific but reuses the stock triplet/sampling/group helpers
and standard artifact layout. `synth_mqm.orchestrator.validate_pilot_output` checks required files,
manifest hashes/rows/bytes, anchor/doc coverage, human-only/no-BETTER invariants, negative
label_status/record_id/perturbation prefixes, `negative_rule_based`/`negative_llm`/`negative_rtt`
groups, subset/document_groups exact partitions, triplet quotas/negative references and stage
statuses, plus a secret scan when `OPENAI_API_KEY` is present. `scripts/validate_triplets.py`
remains the stock-BETTER validator.

## Resume / extension semantics (no silent mixing)

- Same run-id + same config: base corpus reused, deterministic/LLM unit checkpoints hit, RTT doc
  checkpoints hit, LLM response cache used; final output for that same run-id + signature is
  regenerated and atomically replaced.
- Config/count change (e.g. LLM rows 2,500 -> 5,000, deterministic tier counts, RTT plan count):
  the changed stage's checkpoint key changes (new directory); it regenerates rows from scratch for
  that stage, reusing the LLM response cache / RTT translation cache where request/translation
  keys match. Unchanged stages keep checkpoints. RTT's dependency fingerprint includes deterministic
  and LLM rows, so LLM changes invalidate RTT checkpoints (translation cache still reused).
- Output protection: final artifacts (and export zips) are only replaced when the existing output
  manifest has the same `run_id` + dataset `signature` (config + counts + prompt/verify + base
  corpus identity) or `--overwrite` is passed. A changed config into an old output directory fails
  with `OutputConflictError` and leaves old artifacts byte-identical. New run-id starts fresh budget
  state; old run dirs/outputs are not touched. Old and new rows are never appended/mixed.

## Throughput / limitations

- Base acquisition inherits base_corpus rate limiting/checkpointing; deterministic pools are built
  once per stage; deterministic generation is sequential (single process, unit checkpoint resume);
  no worker/sharding flag is implemented.
- LLM stage uses sync backend concurrency from `llm.concurrency`; hard cap applies to live calls
  through the guard. Cached responses are free; partial stop leaves shortfall recorded.
- RTT is per-document checkpointed; per-doc calls filter deterministic/LLM uniqueness rows to the
  doc's bases to keep calls cheap. The cap is wall clock per invocation; a resumed invocation
  resumes completed docs with a fresh cap. Argos must be installed/available for real runs (tests
  inject a fake translator; no live RTT/network runs in this task).
- Pilot finalization differs from the stock BETTER-enabled finalizer (documented above);
  `scripts/validate_triplets.py` is not expected to accept the human-only pilot manifest.

## Offline verification

- `uv run pytest tests/test_pilot1000_runner.py -q` covers config parsing/validation (incl.
  self-contained master config vs `configs/pilot1000.json`), full tiny offline stage run/logs/
  resume, BETTER skip, deterministic/LLM/RTT rows, hard LLM cap partial stop + cached resume,
  RTT wall-time cap partial stop + per-doc resume, config/count extension + output protection
  (deterministic/LLM/RTT changes), tamper detection and one real CLI invocation with a preseeded
  base corpus (`--no-llm`, RTT disabled, deterministic+finalize offline) plus `--help`.


## Corrective delta after Round 1 QC (2026-12-24)

- **P1-1 fail-closed budget:** `BudgetGuard` rejects an unpriced model in `MODEL_PRICES_PER_MTOK` up front (`LLMConfigError`) and `_call_upper_bound` never returns `0.0` for unknown pricing; explicit offline `replay` labels reserve against the default table price rather than bypassing the cap. Pre-call reserve/actual cost accounting remains lock-protected for concurrent/in-flight calls; regression tests verify unknown-model rejection, concurrent denial while one call is in flight, and actual spend never exceeding the cap. The orchestrator validates effective model pricing (and rejects unknown `--model` / unpriced injected backends) in preflight before any stage.
- **P1-2 strengthened `validate_pilot_output`:** reuses lazy-loaded row helpers from `scripts/validate_triplets.py` for deterministic error semantics/strict policies/replay/scores/notes, LLM edit replay/QC/verifier/prompt metadata, and RTT selection/typed/legacy segment replay/ratios/provenance; validates manifest negative totals/per-tier requested/generated/shortfall against actual rows/config (including partial budget/time-cap semantics and normalized `--no-llm`), stage metadata, triplet text equality/document-anchor refs/negative payloads/ids, and counts. Negative tamper tests cover deterministic spans/n/type/scores/notes, LLM edits/errors/prompt, RTT segments/provenance/text, manifest negative counts/stages, and triplet text/refs/payloads.
- **P2-1 checkpoint keys:** LLM stage checkpoint key now includes effective `llm_max_output_tokens`, `max_semantic_retries`, `concurrency`, cost cap, runtime backend/model/effort/replay labels plus stage config/deps; tests mutate each runtime option and assert a new checkpoint directory with no stale checkpoint hit.
- **P2-2 heartbeat/progress:** `--heartbeat-sec` is passed from the CLI into effective overrides and used for both `RunProgress` ticker and base acquisition heartbeat; the orchestrator injects its single `RunProgress` into `base_corpus.run_base_corpus` (base owns no ticker/writer when injected), eliminating duplicate/stale dual tickers. Tests pin heartbeat metadata and fail if a second `PilotProgress` is constructed.
- **P2-3 refresh conflict:** `--refresh-pages` no longer bypasses the incompatible existing base-corpus conflict guard; replacement still requires `--overwrite` or a new base dir (tested with an incompatible min_words base config).
- **P2-4 preflight conflicts:** output-dir and export-archive conflicts/signature checks happen before base/deterministic/LLM/RTT stages, so old artifacts and paid stages are protected even on config/count changes (tested with no backend/translator/base work performed).
- **P2-5 atomic export:** export temp zip+sidecar are built and round-trip verified before any final replace; publish uses backups and rollback so a replace or publish failure leaves old zip/sidecar and dataset untouched with no temp/backup files; finalize prepares/verifies export before publishing the dataset and rolls back the dataset if export publish fails.
- **P2-6 normalized skipped metadata:** `--no-llm` (and disabled stages) normalize `manifest.llm.stages=[]`, `stages.llm.enabled=false/no_llm=true/requested=0/shortfall=0`, `negatives.llm_perturbation.enabled=false/requested=0/shortfall=0/per-tier 0` and skipped stage status; RTT `docs_covered`/pilot cap block count documents with actual generated RTT rows rather than processed/resumed docs (tested for partial cap and --no-llm CLI run).
- **P2-7 preflight validation:** effective config + CLI overrides (required/valid finite cost cap, max_output_tokens>0, concurrency>0, max_semantic_retries>=0, heartbeat range, RTT cap>=0, backend/replay-file/pricing, booleans) are validated before creating stage dirs/running any stage; parametrized tests cover bad overrides and replay-file failures with zero backend/base work.
- **Verification (local delta):** `uv run pytest tests/test_pilot1000_runner.py -q` **32 passed**; `uv run pytest -q` **255 passed** (offline/mocked; no live network/paid calls); `uv run ruff check ...` clean on touched files. No task record edits; old artifacts/datasets untouched.
- **Residual limitations:** same as above (deterministic sequential, per-invocation RTT cap, full 80k validation intentionally thorough/slower); no new known unresolved P1/P2 findings in the delta.
