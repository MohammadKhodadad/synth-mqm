"""Run the blind MQM-judge evaluation on a triplet dataset (triplets + direct human-vs-BETTER).

Usage:
  uv run python scripts/evaluate_triplets.py --dataset data/datasets/triplets-8lang-5docs-v1 \
      --config configs/triplets-8lang.json \
      --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 \
      --out-dir data/evaluations/triplets-8lang-5docs-v1
  uv run python scripts/evaluate_triplets.py --dataset triplets-8lang-5docs-v1 --backend replay \
      --replay-file data/evaluations/triplets-8lang-5docs-v1/judge_replay.jsonl --out-dir <tmp>

Sampling config: `evaluation` block read from `--config PATH` if given (otherwise from the dataset
`manifest.config.evaluation`), with defaults `< none` (evaluate all). CLI overrides:
`--sample-triplets N`, `--sample-direct-pairs N` (null/<=0 = all), `--sample-seed S`, `--no-stratify`.
Selection is deterministic: strata are shuffled with the seed, items within each stratum are shuffled
with the seed, and items are taken round-robin across strata; unsupported strata keys map via
`target_lang`->doc lang and `anchor_id` for direct human-vs-BETTER docs. Only sampled rows are judged;
summary/usage/tables/results record the sampling metadata plus total/selected/excluded counts.

Outputs under --out-dir (default <data-dir>/evaluations/<dataset-name>/):
  results/triplets.jsonl                  one row per triplet (positive + negative judge results, gold)
  results/direct_human_vs_better.jsonl    one row per anchor x non-English doc with a better row
  summary.json                            all metrics/tables, dedupe, usage, cost, failures
  usage.json                              this-run + cumulative ledger usage/cost, budget, failures
  summary_tables.md                       markdown tables rendered from summary.json
  judge_calls.jsonl                       append-only ledger of billed (non-cached) judge calls
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.evaluate import DEFAULT_MAX_OUTPUT_TOKENS  # noqa: E402
from synth_mqm.evaluate_triplets import (  # noqa: E402
    evaluate_triplet_dataset,
    is_triplet_dataset,
    triplet_summary_to_markdown,
)
from synth_mqm.llm import OpenAIJSONBackend, ReplayBackend  # noqa: E402


def _resolve_dataset(item: str, data_dir: Path) -> Path:
    p = Path(item)
    if p.exists():
        return p
    alt = data_dir / "datasets" / item
    if alt.exists():
        return alt
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Blind MQM-judge evaluation for synth-mqm triplet datasets.")
    ap.add_argument("--dataset", required=True, help="triplet dataset folder (or name under <data-dir>/datasets)")
    ap.add_argument("--config", default=None,
                    help="triplet config JSON whose evaluation block supplies sampling defaults "
                         "(default: dataset manifest.config.evaluation, else evaluate all)")
    ap.add_argument("--sample-triplets", type=int, default=None,
                    help="override number of triplets to evaluate (null/<=0 = all; default: config or all)")
    ap.add_argument("--sample-direct-pairs", type=int, default=None,
                    help="override number of direct human-vs-BETTER docs to evaluate (null/<=0 = all; default: config or all)")
    ap.add_argument("--sample-seed", type=int, default=None, help="override evaluation sampling seed (default: config)")
    ap.add_argument("--no-stratify", action="store_true",
                    help="disable stratified sampling (empty stratify_by -> seeded uniform shuffle)")
    ap.add_argument("--data-dir", default="data", help="data directory (default: data)")
    ap.add_argument("--out-dir", default=None, help="output dir (default: <data-dir>/evaluations/<dataset-name>)")
    ap.add_argument("--cache-dir", default=None, help="judge content cache dir (default: <data-dir>/cache/judge)")
    ap.add_argument("--backend", choices=["openai", "replay"], default="openai")
    ap.add_argument("--model", default=None, help="model name (default: gpt-6-luna for openai; replay for replay)")
    ap.add_argument("--reasoning-effort", default="low", help="reasoning effort (default: low)")
    ap.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    ap.add_argument("--concurrency", type=int, default=6, help="max concurrent judge calls (default: 6)")
    ap.add_argument("--max-semantic-retries", type=int, default=2, help="backend validator-feedback retries per attempt")
    ap.add_argument("--max-attempts", type=int, default=2, help="outer attempts per unique judge input")
    ap.add_argument("--max-cost-usd", type=float, default=2.0,
                    help="live-spend cap in USD: stop submitting new judge inputs once accumulated live cost exceeds this "
                         "value (default: 2.0; a negative value disables the cap; 0 stops after the first live call with "
                         "positive cost, while cached-only reruns are unaffected)")
    ap.add_argument("--max-consecutive-failures", type=int, default=5,
                    help="stop submitting new judge inputs after this many consecutive failed calls (default: 5)")
    ap.add_argument("--replay-file", default=None, help="replay JSONL/JSON file for --backend replay")
    ap.add_argument("--replay-provider", default="replay")
    ap.add_argument("--render-markdown", default=None, help="optional extra markdown output path")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    dataset_dir = _resolve_dataset(args.dataset, data_dir)
    if not dataset_dir.exists() or not (dataset_dir / "triplets.jsonl").exists() or not is_triplet_dataset(dataset_dir):
        ap.error(f"not a triplet dataset folder (needs manifest.dataset_type=='triplets' or triplets.jsonl): {dataset_dir}")
    if args.config is not None and not Path(args.config).exists():
        ap.error(f"--config file not found: {args.config}")
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "evaluations" / dataset_dir.name
    cache_dir = Path(args.cache_dir) if args.cache_dir else data_dir / "cache" / "judge"
    model = args.model or ("replay" if args.backend == "replay" else "gpt-6-luna")
    if args.backend == "openai":
        backend = OpenAIJSONBackend(
            model=model, cache_dir=cache_dir, reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens, max_semantic_retries=args.max_semantic_retries, max_retries=4,
        )
    else:
        if not args.replay_file:
            ap.error("--backend replay requires --replay-file")
        backend = ReplayBackend.from_file(Path(args.replay_file), model=model, default_provider=args.replay_provider)

    max_cost = args.max_cost_usd if args.max_cost_usd is not None and args.max_cost_usd >= 0 else None
    print(f"[eval] dataset={dataset_dir.name} backend={args.backend} model={model} effort={args.reasoning_effort} "
          f"concurrency={args.concurrency} max_cost_usd={max_cost} out_dir={out_dir}", flush=True)
    summary = evaluate_triplet_dataset(
        dataset_dir, backend, model=model, reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens, concurrency=args.concurrency, out_dir=out_dir,
        max_attempts=args.max_attempts, max_cost_usd=max_cost,
        max_consecutive_failures=args.max_consecutive_failures if args.max_consecutive_failures > 0 else None,
        cache_dir=cache_dir, progress=lambda m: print(m, flush=True),
        config_path=args.config, sample_triplets=args.sample_triplets,
        sample_direct_pairs=args.sample_direct_pairs, sample_seed=args.sample_seed,
        no_stratify=args.no_stratify,
    )
    if args.render_markdown:
        rp = Path(args.render_markdown)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(triplet_summary_to_markdown(summary), encoding="utf-8")
        print(f"[eval] markdown tables written to {rp}")
    u = summary["usage"]
    inp = summary["inputs"]
    tr = summary["triplets"]
    o = tr["overall"]
    hv = summary["human_vs_better"]
    ho = hv["overall"]
    print(
        f"[done] occurrences={inp['total_occurrences']} unique_inputs={inp['unique_judge_inputs']} "
        f"duplicates_collapsed={inp['duplicates_collapsed']} requests={u['requests']} accepted={u['accepted']} "
        f"failed={u['failed']} cached_hits={u['cached_hits']} input={u['input_tokens']} output={u['output_tokens']} "
        f"reasoning={u['reasoning_tokens']} cost_usd={u['cost_usd']:.8f} cost_complete={u['cost_complete']}"
    )
    print(
        f"[triplets] rows={tr['rows']} judged={tr['judged']} failed={tr['failed']} "
        f"positive_wins={o['positive_wins']} ties={o['ties']} worse={o['positive_worse']} win_rate={o['positive_win_rate_pct']}% "
        f"mean_pos_pen={o['mean_positive_penalty_total']} mean_neg_pen={o['mean_negative_penalty_total']} mean_margin={o['mean_margin']}"
    )
    print(
        f"[human_vs_better] docs={hv['rows']} judged={hv['judged']} failed={hv['failed']} "
        f"mean_human_pen={ho['mean_human_penalty_total']} mean_better_pen={ho['mean_better_penalty_total']} "
        f"mean_delta={ho['mean_delta_better_minus_human']} better_wins={ho['better_wins']} ties={ho['ties']} losses={ho['better_losses']}"
    )
    if summary["failures"]:
        print(f"[eval] failures={len(summary['failures'])} (see {out_dir / 'summary.json'})")
    print(f"[eval] outputs under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
