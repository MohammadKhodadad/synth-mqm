"""Run the blind MQM-judge evaluation over datasets on disk.

Usage:
  uv run python scripts/evaluate_datasets.py --backend openai --model gpt-6-luna --reasoning-effort low
  uv run python scripts/evaluate_datasets.py --backend replay --replay-file data/evaluations/judge_replay.jsonl

Outputs (default under data/evaluations/, git-ignored):
  results/<dataset>.jsonl   one judged row per dataset row (scores derived from judge errors)
  summary.json              per dataset/tier/lang/scope/op metrics, effects, gold agreement, usage
  usage.json                this-run + cumulative judge usage/cost, dedupe stats, failures
  judge_calls.jsonl         append-only ledger of billed (non-cached) judge calls
  summary_tables.md         markdown tables rendered from summary.json (when --render-markdown is given)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.evaluate import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    evaluate_datasets,
    summary_to_markdown,
)
from synth_mqm.llm import OpenAIJSONBackend, ReplayBackend  # noqa: E402

DEFAULT_DATASETS = "wiki-5docs-en2is-v1,anchored-en-cs-de-v1,wiki-5docs-en2is-v1-replay"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blind MQM-judge evaluation over synth-mqm datasets.")
    parser.add_argument("--datasets", default=DEFAULT_DATASETS,
                        help="comma-separated dataset names under <data-dir>/datasets or paths")
    parser.add_argument("--data-dir", default="data", help="data directory (default: data)")
    parser.add_argument("--backend", choices=["openai", "replay"], default="openai")
    parser.add_argument("--model", default=None, help="model name (default: gpt-6-luna for openai; replay for replay)")
    parser.add_argument("--reasoning-effort", default="low", help="reasoning effort (default: low)")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--concurrency", type=int, default=6, help="max concurrent judge calls (default: 6)")
    parser.add_argument("--max-semantic-retries", type=int, default=2, help="backend validator-feedback retries")
    parser.add_argument("--max-attempts", type=int, default=2, help="outer attempts per unique judge input")
    parser.add_argument("--cache-dir", default=None, help="judge content cache dir (default: <data-dir>/cache/judge)")
    parser.add_argument("--out-dir", default=None, help="output dir (default: <data-dir>/evaluations)")
    parser.add_argument("--replay-file", default=None, help="replay JSONL/JSON file for --backend replay")
    parser.add_argument("--replay-provider", default="replay")
    parser.add_argument("--render-markdown", default=None, help="write rendered markdown tables to this path")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "evaluations"
    cache_dir = Path(args.cache_dir) if args.cache_dir else data_dir / "cache" / "judge"
    dataset_dirs: list[Path] = []
    for item in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        p = Path(item)
        if not p.exists():
            p = data_dir / "datasets" / item
        if not (p / "candidates.jsonl").exists() or not (p / "documents.jsonl").exists():
            parser.error(f"dataset not found or incomplete: {item} ({p})")
        dataset_dirs.append(p)
    from synth_mqm.evaluate_triplets import is_triplet_dataset

    triplet_dirs = [d.name for d in dataset_dirs if is_triplet_dataset(d)]
    if triplet_dirs:
        parser.error(
            f"triplet dataset(s) {triplet_dirs} are evaluated with scripts/evaluate_triplets.py "
            "(blind SOURCE-vs-positive/negative triplet judge + direct human-vs-BETTER comparison), not evaluate_datasets.py"
        )

    model = args.model or ("replay" if args.backend == "replay" else "gpt-6-luna")
    if args.backend == "openai":
        backend = OpenAIJSONBackend(
            model=model, cache_dir=cache_dir, reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens, max_semantic_retries=args.max_semantic_retries,
            max_retries=4,
        )
    else:
        if not args.replay_file:
            parser.error("--backend replay requires --replay-file")
        backend = ReplayBackend.from_file(
            Path(args.replay_file), model=model, default_provider=args.replay_provider,
        )

    print(f"[eval] backend={args.backend} model={model} effort={args.reasoning_effort} datasets={[d.name for d in dataset_dirs]}")
    summary = evaluate_datasets(
        dataset_dirs, backend, model=model, reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens, concurrency=args.concurrency,
        out_dir=out_dir, max_attempts=args.max_attempts, progress=print,
    )
    if args.render_markdown:
        rp = Path(args.render_markdown)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(summary_to_markdown(summary), encoding="utf-8")
        print(f"[eval] markdown tables written to {rp}")

    u = summary["usage"]
    print(
        f"[done] requests={u['requests']} accepted={u['accepted']} failed={u['failed']} cached_hits={u['cached_hits']} "
        f"input={u['input_tokens']} output={u['output_tokens']} reasoning={u['reasoning_tokens']} "
        f"cost_usd={u['cost_usd']:.8f} cost_complete={u['cost_complete']} dedupe={summary['dedupe']['duplicate_rows_collapsed']} rows"
    )
    for name, ds in summary["results"].items():
        better = (ds["effects"].get("default_vs_better") or {})
        print(
            f"[dataset] {name}: rows={ds['rows']} judged={ds['judged']} failed={ds['failed']} "
            f"unique_inputs={ds['unique_judge_inputs']} better_mean_delta={better.get('mean_delta_other_minus_base')}"
        )
    print(f"[eval] outputs under {out_dir}")
    if summary["failures"]:
        print(json.dumps(summary["failures"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
