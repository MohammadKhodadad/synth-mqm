"""User-facing config-driven orchestrator entry point for the full triplet pipeline.

Runs every stage from one config file with shared structured progress logs, checkpoints and resume:
base-corpus acquisition -> conversion to human base rows -> BETTER skipped (human-only) ->
deterministic strength-tier negatives -> LLM prompt-versioned strength-tier negatives behind a hard
USD budget guard -> local RTT negatives with a wall-time cap and per-document checkpoints ->
triplets/subsets/manifest/report/reader/eval-plan/export finalization.

Repository training config::

    uv run python main.py --config tests/fixtures/legacy_configs/triplets-cx-2000.json --run-id cx-2000-01

Any supported config is driven by its own counts/tiers/ops/prompt version/verify flag/budgets/
time cap/output paths; CLI flags override individual values. See
``synth_mqm.orchestrator`` for resume/extension semantics and output-conflict protection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import cx_training, orchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_CONFIG = "tests/fixtures/legacy_configs/triplets-cx-2000.json"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["base"]:
        return base_main(args[1:], prog=f"{Path(sys.argv[0]).name} base")
    return full_main(args)


def _configure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - best effort on legacy consoles
            pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Config-driven end-to-end triplet pipeline orchestrator (base corpus -> human rows -> "
            "deterministic/LLM/RTT negatives -> triplets/manifest/report/export) with shared logs, "
            "checkpoints and resume. BETTER is intentionally skipped (human-only)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", required=True, help=f"master CX pipeline config JSON (repository config: {TRAINING_CONFIG})")
    p.add_argument("--run-id", default=None, help="run id (default: config pilot.run_id or generated timestamp id)")
    p.add_argument("--out-dir", default=None, help="override final dataset output dir (config output.out_dir / pilot.out_dir)")
    p.add_argument("--export-dir", default=None, help="override deterministic zip export dir (use --no-export to disable export)")
    p.add_argument("--base-out-dir", default=None, help="override base-corpus output dir")
    p.add_argument("--log-dir", default=None, help="override base log dir (run logs go to <log-dir>/<run-id>/)")
    p.add_argument("--run-log-dir", default=None, help="exact override for this run's log dir (progress.jsonl, console.log, stages/)")
    p.add_argument("--checkpoint-dir", default=None, help="override parent of the stage checkpoint root")
    p.add_argument("--stage-checkpoint-dir", default=None, help="override stage checkpoint root (deterministic/LLM/RTT)")
    p.add_argument("--run-dir", default=None, help="exact override for this run's working dir (stage_status.json, budget_state.json)")
    p.add_argument("--llm-cache-dir", default=None, help="override LLM response cache dir")
    p.add_argument("--rtt-cache-dir", default=None, help="override RTT translation cache dir")
    p.add_argument("--argos-packages-dir", default=None, help="override local Argos packages dir")
    p.add_argument("--backend", choices=["openai", "replay"], default=None, help="override llm.backend")
    p.add_argument("--model", default=None, help="override llm.model")
    p.add_argument("--reasoning-effort", default=None, help="override llm.reasoning_effort")
    p.add_argument("--concurrency", type=int, default=None, help="override llm.concurrency")
    p.add_argument("--replay-file", default=None, help="replay fixture (required for --backend replay if config has none)")
    p.add_argument("--replay-provider", default=None, help="replay provider label")
    p.add_argument("--replay-model", default=None, help="replay model label")
    p.add_argument("--max-cost-usd", type=float, default=None, help="hard LLM cost cap in USD (override pilot.llm_max_cost_usd)")
    p.add_argument("--rtt-max-hours", type=float, default=None, help="RTT wall-time cap in hours for this invocation (override pilot.rtt_wall_time_cap_hours)")
    p.add_argument("--max-output-tokens", type=int, default=None, help="LLM perturb max output tokens (override pilot.llm_max_output_tokens)")
    p.add_argument("--no-llm", action="store_true", help="skip the LLM perturbation stage (no LLM calls/rows); deterministic/RTT still run")
    p.add_argument("--rebuild-base", "--refresh-pages", action="store_true", help="rebuild the CX base without refreshing staged JSONLs")
    p.add_argument("--offline", action="store_true", help="require staged CX and RTT models; disallow live OpenAI")
    p.add_argument("--overwrite", action="store_true", help="allow replacing incompatible CX base/output; never reuse or replace a legacy base")
    p.add_argument("--no-export", action="store_true", help="do not write the deterministic zip export")
    p.add_argument("--eval-hook", action="store_true", help="enable the optional sampled-evaluation hook plan (no automatic network/paid calls)")
    p.add_argument("--heartbeat-sec", type=float, default=None, help="progress heartbeat interval seconds (override config logging.heartbeat_sec)")
    p.add_argument("--progress-tick-seconds", type=float, default=None, help="optional explicit progress ticker interval seconds (default: effective heartbeat_sec; 0 disables ticker)")
    p.add_argument("--quiet", action="store_true", help="do not echo progress lines to stdout (JSONL/console.log still written)")
    return p


def full_main(argv: list[str] | None = None) -> int:
    _configure_streams()
    args = build_parser().parse_args(argv)
    overrides = {
        "out_dir": args.out_dir,
        "base_out_dir": args.base_out_dir,
        "log_dir": args.log_dir,
        "run_log_dir": args.run_log_dir,
        "checkpoint_dir": args.checkpoint_dir,
        "stage_checkpoint_dir": args.stage_checkpoint_dir,
        "run_dir": args.run_dir,
        "llm_cache_dir": args.llm_cache_dir,
        "rtt_cache_dir": args.rtt_cache_dir,
        "argos_packages_dir": args.argos_packages_dir,
        "export_dir": args.export_dir,
        "backend": args.backend,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "concurrency": args.concurrency,
        "replay_file": args.replay_file,
        "replay_provider": args.replay_provider,
        "replay_model": args.replay_model,
        "max_cost_usd": args.max_cost_usd,
        "rtt_max_hours": args.rtt_max_hours,
        "max_output_tokens": args.max_output_tokens,
        "no_llm": bool(args.no_llm),
        "rebuild_base": bool(args.rebuild_base),
        "offline": bool(args.offline),
        "overwrite": bool(args.overwrite),
        "export_enabled": False if args.no_export else None,
        "run_eval_hook": bool(args.eval_hook),
        "heartbeat_sec": args.heartbeat_sec,
    }
    try:
        result = orchestrator.run_pipeline(
            args.config, run_id=args.run_id, overrides=overrides, repo_root=REPO_ROOT,
            echo=not args.quiet,
            tick_interval=(float(args.progress_tick_seconds) if args.progress_tick_seconds is not None else None),
        )
    except (ValueError, OSError, orchestrator.OrchestratorError) as exc:
        print(f"[pipeline] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    print(
        f"[pipeline] FINAL status={result['status']} run_id={result['run_id']} out={result['out_dir']} "
        f"anchors={result['manifest']['counts']['total_anchors']} docs={result['manifest']['counts']['total_documents']} "
        f"candidates={result['manifest']['counts']['total_candidates']} triplets={result['manifest']['counts']['total_triplets']} "
        f"det_rows={result['deterministic_rows']} llm_rows={result['llm_rows']} rtt_rows={result['rtt_rows']} "
        f"budget_spent_usd={(result.get('budget') or {}).get('spent_usd')} "
        f"manifest_sha256={result['manifest_sha256']} partial_stages={result['partial_stages']}",
        flush=True,
    )
    print(
        f"[pipeline] logs={result['paths']['run_log_dir']} run_dir={result['paths']['run_dir']} "
        f"stage_checkpoints={result['paths']['stage_checkpoint_dir']}",
        flush=True,
    )
    if result.get("export", {}).get("zip_path"):
        print(
            f"[pipeline] export={result['export']['zip_path']} sha256={result['export']['sha256']} "
            f"bytes={result['export']['bytes']}",
            flush=True,
        )
    return 0


def build_base_parser(*, prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Prepare or verify the strict Wikimedia CX training base (no perturbations or paid API calls).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", required=True, help=f"same master CX config as the full runner (e.g. {TRAINING_CONFIG})")
    p.add_argument("--out-dir", "--base-out-dir", default=None, help="override the CX base output directory")
    p.add_argument("--rebuild-base", "--refresh-pages", action="store_true", help="rebuild the CX base without refreshing staged JSONLs")
    p.add_argument("--overwrite", action="store_true", help="allow replacing an incompatible CX base, never a legacy base")
    p.add_argument("--allow-shortfall", action="store_true",
                   help="write an incomplete corpus manifest/report for capacity assessment and exit 2")
    p.add_argument("--offline", action="store_true", help="require existing CX JSONLs and disable Wikimedia downloads")
    p.add_argument("--quiet", action="store_true", help="suppress the success summary")
    return p


def base_main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    _configure_streams()
    args = build_base_parser(prog=prog).parse_args(argv)
    try:
        spec = orchestrator.load_orchestrator_config(args.config, repo_root=REPO_ROOT)
        paths = orchestrator.resolve_run_paths(spec, repo_root=REPO_ROOT, run_id="base",
                                               overrides={"base_out_dir": args.out_dir})
        out = paths["base_out_dir"]
        selected = orchestrator.select_cx_base(spec, REPO_ROOT, output_dirs=(out,), offline=args.offline)
        manifest, sha, reused = cx_training.write_or_reuse(
            out, spec["base_cfg"], selected, overwrite=args.overwrite, rebuild=args.rebuild_base,
            allow_shortfall=args.allow_shortfall,
        )
    except (ValueError, OSError) as exc:
        print(f"[cx-base] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    if not args.quiet or not manifest["complete"]:
        print(f"[cx-base] FINAL status={manifest['status']} "
              f"anchors={manifest['counts']['anchors']} docs={manifest['counts']['documents']} "
              f"target_anchors={manifest['target_anchors']} reused={reused} output={out} manifest_sha256={sha}")
    return 0 if manifest["complete"] else 2
