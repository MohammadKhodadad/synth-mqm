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
- Pending.

## Final verification
- Pending QC review.
