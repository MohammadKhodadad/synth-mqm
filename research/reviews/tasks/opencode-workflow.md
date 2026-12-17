# Task opencode-workflow — Apply approved OpenCode multi-agent workflow config

- Created / updated (UTC): 2026-12-17
- Owner: supervisor
- Goal / acceptance criteria: Apply the user-approved project-level multi-agent OpenCode workflow (Supervisor / Developer / Quality Controller; Plan → Implement → Test → Independent Review → Correct Issues → Final Verification) with task records under `research/reviews/tasks/<task-id>.md`; configuration parses in installed OpenCode 1.18.30 (V1 syntax) and registers the three agents with the intended modes and permissions; no secrets involved.
- Scope / non-goals: Add `opencode.json`, `AGENTS.md`, `.opencode/agents/{supervisor,developer,quality-controller}.md`, `research/reviews/tasks/.gitkeep` and this task record. No changes to pipeline code/datasets. Foreign untracked `synth_mqm/acquire.py` untouched.

## Plan
- Write `opencode.json` (`default_agent: "supervisor"`, `instructions: ["AGENTS.md"]`, `$schema`).
- Write `AGENTS.md` with project guide, commands, secret/LLM/dataset rules, role/workflow rules and the task-record template.
- Write the three markdown agents: Supervisor (primary; edit allowed only for `research/reviews/tasks/*.md`; tasks developer/quality-controller/explore), Developer (`mode: all`; edit/bash allow, task deny), Quality Controller (subagent; edit/task deny; bash allowlist for tests, validator, read-only git with `"*": ask`).
- Verify with `opencode debug config` and `opencode agent list` from the repo root; re-run tests/lint to confirm no regression; commit; independent read-only review of the delta.

## Implementation (developer)
- Files added: `opencode.json`, `AGENTS.md`, `.opencode/agents/supervisor.md`, `.opencode/agents/developer.md`, `.opencode/agents/quality-controller.md`, `research/reviews/tasks/.gitkeep`.
- Verification run:
  - `opencode debug config` → `default_agent: "supervisor"`, `instructions: ["AGENTS.md"]`, agents `supervisor`/`developer`/`quality-controller` loaded with prompts and permission maps.
  - `opencode agent list` → `supervisor (primary)`, `developer (all)`, `quality-controller (subagent)`; Supervisor: `edit * deny` + `research/reviews/tasks/*.md allow`, `task * deny` + `developer`/`quality-controller`/`explore` allow; Developer: `edit allow`, `bash allow`, `task deny`; Quality Controller: `edit deny`, `task deny`, `bash "*": ask` + allowlist (`uv run pytest*`, `uv run ruff*`, `validate_dataset.py*`, `git status/diff/log/show/rev-parse/check-ignore/ls-files/branch*`, `rg`, `grep`; `export_dataset.py*` → ask).
  - `git check-ignore` on the new paths → none ignored (exit 1).
  - `uv run pytest -q` → 46 passed.
  - scoped `uv run ruff check ...` → All checks passed.
  - No `.env` contents read or printed.

## Independent review (quality-controller)
- Round 1 — `QC VERDICT: APPROVED` (independent subagent `ses_d7d9b9778ffePgWYXK5IX8kVJq`, commit `c0f0779`).
- Findings: P0 none; P1 none. P2 (non-blocking, hardening caveat): `edit` restrictions are tool-level only — Supervisor keeps `tools.bash: true` with no bash rule (inherits allow), so "only writes task records" is prompt-enforced for mutating shell commands; similarly QC's `"uv run ruff*": allow` could match `ruff check --fix` / `ruff format` though QC has edit/write disabled and instructions not to modify files. Matches the approved permission spec; optional future tightening of Supervisor bash and ruff patterns.
- Evidence checked: HEAD `c0f0779` adds exactly the 7 requested files (207 insertions), no other changes; `git status --short` only `?? synth_mqm/acquire.py` (untouched); `opencode.json` valid JSON; `opencode debug config` resolves `default_agent: "supervisor"` and `instructions: ["AGENTS.md"]`; `opencode agent list` registers `supervisor (primary)`, `developer (all)`, `quality-controller (subagent)` with the intended edit/task/bash rules (last match wins); none of the 7 files ignored, `.env` ignored and untracked; `uv run pytest -q` → 46 passed; scoped ruff → All checks passed; secret-pattern scan found no key material; AGENTS.md commands match CLI `--help`; task record consistent.

## Final verification
- Commands + results: `opencode debug config` / `opencode agent list` (agents + permissions verified), `uv run pytest -q` → 46 passed, scoped `ruff check` → All checks passed, `git check-ignore` on new paths → exit 1 (tracked), secret scan → clean.
- Final artifact: commit `c0f0779` (plus this task-record update), files `opencode.json`, `AGENTS.md`, `.opencode/agents/{supervisor,developer,quality-controller}.md`, `research/reviews/tasks/.gitkeep`.
- QC approval (final artifact/commit): `QC VERDICT: APPROVED` for `c0f0779` with no P0/P1 findings; only non-blocking P2 hardening caveat documented above.
