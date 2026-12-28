# SynthMQM project guide

SynthMQM builds long-document bilingual datasets for translation quality research.

## Workflow

- Answer questions directly. Implement and test small changes yourself.
- Plan new features and architectural changes before editing. Delegate only when useful.
- Routine work needs no task record, role handoff, or formal approval.
- Require full validation and independent review before accepting a production dataset.
  Independently verify final research results before reporting them as confirmed.

## Development

- Run Python commands from the repository root with `uv`.
- Add focused offline tests for new behavior and bug fixes. Use fixtures, not live APIs.
- Run `uv run pytest -q <test-path>` and `uv run ruff check <changed-python-files>`.
  Use `uv run pytest -q` for changes with broad impact.
- Leave the unrelated `synth_mqm/acquire.py` untouched and out of quality checks.
- Report what you verified and any remaining limitations.

## Dataset integrity

- For the seven-source base, use [the token-base config](configs/pairwise/pairwise-token-base-v1.json)
  and follow the [build and replay instructions](research/pairwise-token-base-v1-usage.md).
  The [CX triplet pipeline](README.md) is separate.
- Preserve input pins, provenance, attribution, licensing restrictions, and bundle lineage.
- Keep holdouts and overlapping content out of training. Record exclusions and shortfalls.
- Never silently drop data, substitute inputs, or switch backends.
- Validate changed artifacts and verify any exports. Back counts, hashes, costs, and
  quality claims with evidence from the actual run. Distinguish targets from results.

## Secrets and paid runs

- Keep credentials in the Git-ignored `.env`. Never print, log, export, or commit them.
- Get explicit user approval before paid model calls. Resume pending jobs instead of
  submitting duplicates. Never describe offline replay as a live run.
- Run MQM judging or annotation only when explicitly requested.
