"""Read-only audit of existing triplet dataset for zero-edit/no-op BETTER rows (P1-5).

Usage: python scripts/audit_better_noop.py [dataset-dir]
Reports artifact hashes vs manifest.files, zero/no-op better rows, affected triplets
positive/source/overlap, linked negative rows by base_record_id, and human-row fallback counts.
Never writes dataset artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.improve import is_eligible_better_row  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(dataset_dir: Path) -> dict[str, Any]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    hashes: dict[str, Any] = {}
    for fname in ("documents.jsonl", "candidates.jsonl", "triplets.jsonl"):
        p = dataset_dir / fname
        got = _sha256(p)
        exp = (files.get(fname) or {}).get("sha256")
        hashes[fname] = {"sha256": got, "manifest_sha256": exp, "match": got == exp}
    hashes["manifest.json"] = {"sha256": _sha256(dataset_dir / "manifest.json")}

    rows = _read_jsonl(dataset_dir / "candidates.jsonl")
    triplets = _read_jsonl(dataset_dir / "triplets.jsonl")
    better_rows = [r for r in rows if r.get("candidate_kind") == "better"]
    human_by_doc = {
        str(r.get("doc_id")): r for r in rows if r.get("candidate_kind") == "human"
    }
    zero_better = [r for r in better_rows if not is_eligible_better_row(r)]
    zero_ids = {str(r.get("record_id")) for r in zero_better}
    zero_meta = [
        {
            "record_id": r.get("record_id"), "doc_id": r.get("doc_id"), "lang": r.get("lang"),
            "edits": len(r.get("edits") or []),
            "validation_n_edits": (r.get("validation") or {}).get("n_edits"),
            "candidate_equals_default": r.get("candidate_text") == r.get("default_text"),
            "candidate_equals_base": r.get("candidate_text") == r.get("base_text"),
            "no_op_better": r.get("no_op_better"),
        }
        for r in zero_better
    ]
    pos = [t for t in triplets if str(t.get("positive_record_id")) in zero_ids]
    src = [t for t in triplets if str(t.get("source_record_id")) in zero_ids]
    pos_ids = {str(t.get("triplet_id")) for t in pos}
    src_ids = {str(t.get("triplet_id")) for t in src}
    neg_rows = [
        r for r in rows
        if r.get("candidate_kind") in ("perturbed", "llm_perturbed", "rtt_perturbed")
    ]
    linked = [r for r in neg_rows if str(r.get("base_record_id")) in zero_ids]
    by_zero: dict[str, Counter[str]] = defaultdict(Counter)
    for r in linked:
        by_zero[str(r.get("base_record_id"))][str(r.get("candidate_kind"))] += 1
    neg_by_kind = dict(Counter(str(r.get("candidate_kind")) for r in linked))
    neg_by_base_tier = dict(Counter(str(r.get("base_tier")) for r in linked))
    fallback_by_doc: dict[str, Any] = {}
    for z in zero_better:
        did = str(z.get("doc_id"))
        h = human_by_doc.get(did)
        hrid = str((h or {}).get("record_id"))
        h_negs = [r for r in neg_rows if str(r.get("base_record_id")) == hrid]
        fallback_by_doc[did] = {
            "human_record_id": hrid,
            "human_candidate_text_equals_zero_better": bool(
                h and h.get("candidate_text") == z.get("candidate_text")
            ),
            "existing_negative_rows_by_kind": dict(
                Counter(str(r.get("candidate_kind")) for r in h_negs)
            ),
            "existing_human_positive_triplets": sum(
                1 for t in triplets if str(t.get("positive_record_id")) == hrid
            ),
            "existing_human_source_triplets": sum(
                1 for t in triplets if str(t.get("source_record_id")) == hrid
            ),
        }
    return {
        "dataset": str(dataset_dir),
        "hashes": hashes,
        "hashes_all_match_manifest": all(
            v.get("match", True) for v in hashes.values()
        ),
        "rows_total": len(rows),
        "better_rows_total": len(better_rows),
        "zero_noop_better_count": len(zero_better),
        "zero_noop_better": zero_meta,
        "triplets_total": len(triplets),
        "positive_triplets_on_zero_better": len(pos),
        "source_triplets_on_zero_better": len(src),
        "overlap_positive_source": len(pos_ids & src_ids),
        "union_affected_triplets": len(pos_ids | src_ids),
        "positive_triplet_ids": [t.get("triplet_id") for t in pos],
        "source_triplet_ids": [t.get("triplet_id") for t in src],
        "negative_rows_on_zero_better": len(linked),
        "negative_rows_by_kind": neg_by_kind,
        "negative_rows_by_base_tier": neg_by_base_tier,
        "negative_rows_by_zero_better": {k: dict(v) for k, v in sorted(by_zero.items())},
        "human_fallback_by_doc": fallback_by_doc,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "dataset", nargs="?",
        default=str(REPO_ROOT / "data/datasets/triplets-8lang-5docs-v2"),
    )
    args = ap.parse_args()
    print(json.dumps(run_audit(Path(args.dataset)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
