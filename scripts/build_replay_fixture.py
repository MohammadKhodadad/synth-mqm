"""Build a replay fixture (JSONL keyed by request_id) from recorded agent outputs.

Used when the OpenAI API is unavailable (e.g. expired key): the pipeline can run with
`--backend replay --replay-file <fixture.jsonl>` and every response is provenance-labelled.

Inputs:
* improve outputs: `--improve-output-dir` + `--improve-doc-ids` (files <doc_id>.json written by
  scripts/agent_improve.py workflow) -> request_id improve:<lp>:<doc_id>:<IMPROVE_PROMPT_VERSION>
* perturb task/result pairs: `--perturb-task-file` and `--perturb-result-file` (may be repeated);
  results contain task_id or request_id -> request_id perturb:<lp>:<doc_id>:<op>:<PERTURB_PROMPT_VERSION>

Usage:
    python scripts/build_replay_fixture.py --lp en2is --out data/replay_fixture.jsonl \
        --improve-output-dir data/pilot/en2is/improve/output --improve-doc-ids 1288174,2096638 \
        --perturb-task-file tasks_a.jsonl --perturb-result-file results_a.jsonl \
        [... --perturb-task-file tasks_b.jsonl --perturb-result-file results_b.jsonl ...] \
        --provider subagent_fallback --model subagent-fallback
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION, PERTURB_PROMPT_VERSION  # noqa: E402


def _read_jsonl(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp", required=True, help="language pair, e.g. en2is")
    ap.add_argument("--out", required=True, help="output replay fixture JSONL")
    ap.add_argument("--provider", default="subagent_fallback")
    ap.add_argument("--model", default="subagent-fallback")
    ap.add_argument("--improve-output-dir", default=None)
    ap.add_argument("--improve-doc-ids", default="")
    ap.add_argument("--perturb-task-file", action="append", default=[])
    ap.add_argument("--perturb-result-file", action="append", default=[])
    args = ap.parse_args()

    if len(args.perturb_task_file) != len(args.perturb_result_file):
        raise SystemExit("--perturb-task-file and --perturb-result-file must be given in matching pairs")

    entries = {}
    # -- improve outputs ----------------------------------------------------------------------
    if args.improve_output_dir:
        out_dir = Path(args.improve_output_dir)
        for did in [x.strip() for x in args.improve_doc_ids.split(",") if x.strip()]:
            f = out_dir / f"{did}.json"
            if not f.exists():
                print(f"[warn] missing improve output: {f}")
                continue
            obj = json.loads(f.read_text(encoding="utf-8"))
            payload = {k: obj[k] for k in ("doc_id", "improved_text", "edits") if k in obj}
            payload["_provider"] = args.provider
            payload["_model"] = args.model
            rid = f"improve:{args.lp}:{did}:{IMPROVE_PROMPT_VERSION}"
            entries[rid] = {"request_id": rid, "response": payload}

    # -- perturb results ----------------------------------------------------------------------
    missing_tasks = 0
    for task_file, res_file in zip(args.perturb_task_file, args.perturb_result_file, strict=True):
        tasks = {str(t["task_id"]): t for t in _read_jsonl(Path(task_file))}
        results = {}
        for r in _read_jsonl(Path(res_file)):
            tid = str(r.get("task_id") or r.get("request_id") or "")
            if not tid:
                print(f"[warn] result without task_id in {res_file}")
                continue
            results[tid] = r
        for tid, t in tasks.items():
            if tid not in results:
                missing_tasks += 1
                print(f"[warn] no result for task {tid} (file {res_file})")
                continue
            r = results[tid]
            doc_id = str(t["doc_id"])
            op = t["op"]
            payload = {k: v for k, v in r.items() if k not in ("task_id", "request_id")}
            payload["_provider"] = args.provider
            payload["_model"] = args.model
            rid = f"perturb:{args.lp}:{doc_id}:{op}:{PERTURB_PROMPT_VERSION}"
            entries[rid] = {"request_id": rid, "response": payload}
        unknown = set(results) - set(tasks)
        if unknown:
            print(f"[warn] {len(unknown)} results have unknown task_ids for {task_file}: {sorted(unknown)[:5]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rid in sorted(entries):
            fh.write(json.dumps(entries[rid], ensure_ascii=False) + "\n")
    n_imp = sum(1 for k in entries if k.startswith("improve:"))
    n_per = sum(1 for k in entries if k.startswith("perturb:"))
    print(f"wrote {out}: {len(entries)} entries (improve={n_imp}, perturb={n_per}, missing_tasks={missing_tasks}) provider={args.provider} model={args.model}")


if __name__ == "__main__":
    main()
