# synth-mqm

Building a synthetic **MQM** (Multidimensional Quality Metrics) dataset of long-text translation triplets with MQM scores.

> Status: research + pilot done. Working pipeline extracts long, section-aligned Wikipedia Content Translation documents (source / raw MT / human post-edit) and generates MQM-typed perturbed candidates with exact gold spans and scores.

## Repo layout

```
synth-mqm/
├─ README.md
├─ requirements.txt
├─ research/
│  ├─ 01-mqm-research.md               # MQM framework, scoring, LLM judges, long-text issues, synthetic data prior art
│  ├─ 02-wikipedia-parallel-sources.md # Wikipedia CX corpus, WikiMatrix, FLORES, other parallel sources
│  ├─ 03-pilot-results.md              # pilot on en→is / en→cs / en→de: numbers, perturbation inventory, caveats, next steps
│  ├─ 04-perturbation-taxonomy.md      # DEMETR/SMAUG/xCOMET/MetricX perturbation types → MQM mapping, status, batch-3 plans
│  └─ 05-perturbation-methods-and-prompts.md # exact recipes/models/params/prompts from DEMETR, SMAUG, xCOMET, MetricX, MQMQE/CBSQE/DCSQE, InstructScore
├─ synth_mqm/
│  ├─ cx.py        # fetch CX metadata + dumps, rebuild docs, doc stats, selection filters
│  ├─ perturb.py   # research-inspired deterministic perturbations with exact MQM spans (DEMETR/SMAUG/xCOMET/MetricX)
│  ├─ scoring.py   # WMT-style MQM weights + length-normalised doc scores
│  └─ render.py    # draft "score at the end" rendering
├─ scripts/
│  ├─ run_pilot.py     # end-to-end pilot: docs + clean PE + raw MT + perturbed candidates + reports
│  ├─ agent_improve.py # prepare/ingest the BETTER tier (agent minimal-edit improvement over DEFAULT PE)
│  └─ make_reader.py   # readable HTML reader: ladder BETTER → DEFAULT → WORSE, edits, tri-view, candidates
└─ data/           # gitignored: raw dumps, processed docs, pilot outputs, reader.html
```

Per doc quality ladder: **BETTER** (agent-improved PE with claimed MQM edit rationales) → **DEFAULT** (published human post-edited CX translation) → **WORSE** (perturbed copies with exact gold MQM errors). See `research/03-pilot-results.md` §9.

## Quick start

```powershell
pip install -r requirements.txt

# en→is: 21 long docs, 350 candidate rows (21 PE + 21 raw MT + 308 perturbed)
python scripts/run_pilot.py --src en --tgt is

# en→cs: 12 docs spread over the length range (710 docs pass filters)
python scripts/run_pilot.py --src en --tgt cs --max-docs 12 --min-source-words 800
```

Outputs land in `data/pilot/<src>2<tgt>/`: `pilot_docs.jsonl`, `pilot_candidates.jsonl`, `summary.json`, `report.md`, `preview.md`.

## Pilot snapshot (CX dump 2026-12-11)

| | en→is | en→cs |
|---|---:|---:|
| Docs passing filters → in pilot | 21 → 21 | 710 → 12 |
| Candidate rows | 350 | 199 |
| — clean human PE / raw MT / perturbed (gold) | 21 / 21 / 308 | 12 / 12 / 175 |
| Source words median / max | 1,381 / 6,537 | 1,184 / 9,110 |
| MT engines | Google, Flores (NLLB), MinT | Google |

See `research/03-pilot-results.md` for details (including why en→de currently yields no raw-MT docs).

## Open questions

See the "Open questions" section at the end of `research/01-mqm-research.md` and "Next decisions for scaling" in `research/03-pilot-results.md`.
