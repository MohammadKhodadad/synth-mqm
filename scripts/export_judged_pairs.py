"""Export one deterministic row per unique judged pair by joining a triplet dataset with its MQM-judge evaluation.

Usage:
  uv run python scripts/export_judged_pairs.py \
    --dataset data/datasets/triplets-8lang-5docs-v1 \
    --evaluation data/evaluations/triplets-8lang-5docs-v1 \
    --out data/exports/hf-triplets-8lang-5docs-v1/evaluation/judged_pairs.jsonl

Every occurrence in the evaluation results (triplet positive/negative, direct human/better) is
re-keyed from the dataset texts with `judge_input_key(source_lang, target_lang, source_text,
target_text)`; stale/mismatched evaluations, unknown result rows/keys, unjudged occurrences and
duplicate usages raise an error (nothing is silently dropped). Sampled/partial evaluations are
supported: result rows must match the evaluation summary's `evaluation_sampling` selected triplet
ids and direct `(anchor_id, lang)` pairs (and all result ids/keys must exist in the dataset); the
stats include dataset totals, evaluated counts, excluded counts and `partial`. Occurrences sharing a judge key collapse into one row:

  judge_key, judge_prompt_version, schema_version, source_lang, target_lang, source_text,
  target_text, source_record_ids (sorted unique), candidate_record_ids (sorted unique),
  usages (sorted unique references: {"triplet_id", "side": "positive"|"negative"} and/or
  {"direct_anchor_id", "target_lang", "tier": "human"|"better"}; target_lang identifies the
  anchor x language direct doc), judge_score, judge_errors, judge_provenance
  (request_id, provider, model, cached, attempts, cost_usd, usage).

Rows are sorted by `judge_key`; output uses UTF-8 JSONL with LF newlines. Prompt texts are not
embedded (reconstruct them from dataset/evaluation code with the same judge prompt version).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.evaluate_triplets import build_judged_pairs, write_judged_pairs  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Join a triplet dataset with its MQM-judge evaluation into judged_pairs.jsonl.")
    ap.add_argument("--dataset", required=True, help="triplet dataset folder (e.g. data/datasets/triplets-8lang-5docs-v1)")
    ap.add_argument("--evaluation", required=True, help="evaluation results folder (e.g. data/evaluations/triplets-8lang-5docs-v1)")
    ap.add_argument("--out", required=True, help="output judged_pairs.jsonl path")
    args = ap.parse_args(argv)

    dataset_dir = Path(args.dataset)
    evaluation_dir = Path(args.evaluation)
    out_path = Path(args.out)
    try:
        rows, stats = build_judged_pairs(dataset_dir, evaluation_dir)
        write_judged_pairs(rows, out_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    data = out_path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    print(
        f"wrote {out_path}: {stats['unique_judged_pairs']} unique judged pairs from {stats['total_occurrences']} occurrences "
        f"(triplet usages {stats['triplet_usages']}, direct usages {stats['direct_usages']}, "
        f"duplicates collapsed {stats['duplicates_collapsed']}, multi-usage pairs {stats['multi_usage_pairs']}, "
        f"max usages/pair {stats['max_usages_per_pair']}); {len(data)} bytes; sha256 {sha}; judge {stats['judge_prompt_version']}"
        + (f"; partial sampled evaluation: {stats['triplets']}/{stats['dataset_triplets_total']} triplets, "
           f"{stats['direct_docs']}/{stats['dataset_direct_docs_total']} direct docs" if stats.get("partial") else "")
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
