"""Generate doc-level stress variants for the pilot docs.

Usage: python scripts/add_doc_stress.py --lp en2is
Reads  data/pilot/<lp>/pilot_docs.jsonl
Writes data/pilot/<lp>/doc_stress_candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.doc_stress import DOC_STRESS_OPS, make_doc_stress_rows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp", required=True)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir) / "pilot" / args.lp
    docs = [json.loads(l) for l in (data_dir / "pilot_docs.jsonl").open(encoding="utf-8")]
    rows = make_doc_stress_rows(args.lp, docs, seed=args.seed)
    out = data_dir / "doc_stress_candidates.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter(r["perturbation"] for r in rows)
    print("docs:", len(docs), "rows:", len(rows), "| per op:", {k: counts.get(k, 0) for k in DOC_STRESS_OPS})
    print("wrote", out)


if __name__ == "__main__":
    main()
