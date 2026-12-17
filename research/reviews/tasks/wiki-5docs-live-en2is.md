# Task wiki-5docs-live-en2is — Live gpt-6-luna 5-document envelope (sync after Batch cancellation)

- Created / updated (UTC): 2026-12-17
- Owner: supervisor
- Goal / acceptance criteria: Produce the live `gpt-6-luna` 5-document en→is dataset `data/datasets/wiki-5docs-en2is-v1` using the synchronous `--backend openai` path after cancelling the stalled Batch job; validate, export, and update docs/hashes/costs; keep the replay archive `wiki-5docs-en2is-v1-replay` intact; independent QC approval before completion.
- Scope / non-goals: Live LLM build + validation + export + docs/review logs. No pipeline code changes unless a defect appears; no MQM judge pass; foreign untracked `synth_mqm/acquire.py` untouched; never print `.env`/API keys.

## Plan
1. Check batch `batch_6b23098192a081909aa0307cd059e61c` (started ~2026-12-16T21:58Z, >4 h in_progress with only 1/4 requests completed) → request cancellation; stop local resume processes.
2. Run the synchronous build:
   `uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai --model gpt-6-luna --reasoning-effort low --seed 13`
3. Run `validate_dataset.py` (incl. secret scan), inspect manifest/usage/rows (BETTER yield, edit-only `improve-v2`, span validity, prompt versions, costs), export via `scripts/export_dataset.py`, verify zip vs folder.
4. Update `README.md`, `research/07-v1-build-report.md`, and add review log entry; record the cancellation and sequential fallback (batch id, timestamps, status/counts).
5. Independent QC review of final artifact/commit; fix any findings; record approval.

## Implementation (developer)
- Batch: `batch_6b23098192a081909aa0307cd059e61c` was `in_progress` for ~4 h with only 1/4 requests completed (created 2026-12-16T21:58Z); cancel requested via `POST /v1/batches/{id}/cancel` → HTTP 200, status `cancelling`; local resume processes terminated. (OpenAI still reported `cancelling` with counts total 4 / completed 1 / failed 0 at the time of the live build.)
- Synchronous build run (181.3 s, exit 0): `uv run synth-mqm build-dataset --lp en2is --name wiki-5docs-en2is-v1 --topics "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing" --llm-ops "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative" --backend openai --model gpt-6-luna --reasoning-effort low --seed 13`.
- Dataset `data/datasets/wiki-5docs-en2is-v1`: `created_utc 2026-12-17T05:32:09Z`; `backend: openai`, `model: gpt-6-luna`, provider `openai`, reasoning `low`, price table 2026-12-16; `prompt_versions`: `improve-v2` / `perturb-v1`; sync provenance (`batch: false`, `batch_ids: []`, `batch_requests: 0`); 5 docs / 5 topics (funnel 21/21/858/5).
- Rows 161: `cx_pe` 5, `cx_mt` 5, `agent_improved` 4, `perturbed` 72, `llm_perturbed` 45, `doc_stress` 30. Labels: `clean_seed_assumed` 5, `unlabeled_proxy_only` 5, `agent_claimed_improvement` 4, `gold_by_construction` 102, `llm_generated_pending_audit` 45. Deterministic 72 + doc_stress 30 unchanged from replay (`ne_swap` 4, `parenthetical_delete` 4, `sentence_truncate` 4).
- BETTER 4/5 accepted (51 edits): 1288174 10 edits sim 0.9107 (cache hit), 2044571 16 edits sim 0.9583 (accepted attempt 2), 3645134 12 edits sim 0.9719, 2735663 13 edits sim 0.9879; all `reconstructs_improved_text: true`, `same_paragraph_breaks: true`, `ignored_noop_edits: 0`, `problems: []`. Failed doc 2096638 (Marginal cost): rejected after 3 attempts ($0.00297315; 9,075 in / 3,678 out / 1,572 reasoning); errors: edit 4 `'Í annar dæmi'` not found (0), edit 7 `'engin framleiðsluþáttanna eru fastir'` not found (0), edit 9 `'lögmálið um minnkandi jaðarframleiðslu).'` found 2; recorded in `failures.jsonl` with bounded `response_excerpt`.
- LLM-perturbed 50 requests: 45 accepted, 5 skipped, 0 rejected. 5/5 for negation, antonym, hypernym, tense, preposition_article, pos_shift, mask_infill, interrogative; `gender_pronoun` 2/5 accepted (`það→hann` 2096638, `Hann→Hún` 3645134) / 3 skipped (no gendered pronoun: 1288174, 2044571, 2735663); `aspect` 3/5 accepted (1288174, 2096638, 3645134) / 2 skipped (2044571, 2735663 — Icelandic doesn't mark aspect on selected verb). vs replay 46: lost 2 aspect, gained 1 gender_pronoun → 45. Similarity range 0.9077–0.9958. Per-doc LLM rows: 2096638 10, 3645134 10, 1288174 9, 2044571 8, 2735663 8.
- Usage/cost: 55 requests = 49 accepted + 5 skipped + 1 rejected; 2 cached hits (improve 1288174, perturb 1288174 negation); tokens input 42,108 (cached 0, cache-write 22,441), output 20,251 (reasoning 10,191), total 62,359; cost **$0.01489733** (`cost_complete: true`, `unpriced_calls: 0`). Improve: 5 req / 4 acc / 1 rej, 22,462 in / 9,123 out / 3,394 reasoning, $0.00736873. LLM perturb: 50 / 45 / 5 / 0, 19,646 in / 11,128 out / 6,797 reasoning, $0.0075286.
- Files: `documents.jsonl` 161,649 B sha256 `fb902ca9…a43b6`; `candidates.jsonl` 1,097,769 B sha256 `3039be73…1571f`; `manifest.json` 15,854 B; `usage.json` 34,600 B (`failures == failures.jsonl`); `failures.jsonl` 4,419 B (6 entries: 1 rejected improve + 5 skips); `audit_sheet.csv` 54,468 B (96 data rows = 51 BETTER edits + 45 LLM rows); `REPORT.md` 9,392 B; `reader.html` 305,384 B; `LICENSE-DATA.md` 788 B. Dataset artifacts agree and contain no stale replay claims.
- Export: `data/exports/wiki-5docs-en2is-v1.zip` 192,650 B sha256 `25031bbafe03d96acd5c4f9acb8be40be6981c8f99337111aed4afcc5abd472f`; sidecar matches; zip test clean; all 9 entries byte-identical to folder. Replay archive/export unchanged (`candidates.jsonl` `6b9fa975…93c92`, replay zip `1b2f61c1…00ab`); anchored export unchanged (`21bfcfaad…34972`).
- Docs commit: `6b73a0f` — "Update README and research docs for live gpt-6-luna sync dataset (161 rows, BETTER 4/5, 45 LLM-perturbed, cost 0.01489733)"; files `README.md`, `research/07-v1-build-report.md`, `research/06-production-pipeline-research.md` (one stale sentence); historical review logs `03`/`04` left as historical records.
- Checks run by Developer: `validate_dataset.py` OK (plain and with `--env-file .env` secret scan, 5 docs / 161 candidates); `uv run pytest -q` → 46 passed; scoped ruff → All checks passed. No pipeline code changes.

## Independent review (quality-controller)
- Pending.

## Final verification
- Pending.
