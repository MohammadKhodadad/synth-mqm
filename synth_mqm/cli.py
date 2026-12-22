"""Command line interface for synth-mqm."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .topics import DEFAULT_TOPICS


def _nonneg_int(name: str):
    def parse(value: str) -> int:
        try:
            n = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} must be an integer") from exc
        if n < 0:
            raise argparse.ArgumentTypeError(f"{name} must be >= 0")
        return n
    return parse


def _pos_int(name: str):
    def parse(value: str) -> int:
        try:
            n = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} must be an integer") from exc
        if n < 1:
            raise argparse.ArgumentTypeError(f"{name} must be >= 1")
        return n
    return parse


def _pos_float(name: str):
    def parse(value: str) -> float:
        try:
            x = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} must be a number") from exc
        if not x > 0:
            raise argparse.ArgumentTypeError(f"{name} must be > 0")
        return x
    return parse


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="synth-mqm",
        description="Synthetic long-text translation dataset builder (BETTER / DEFAULT / WORSE ladder) from Wikipedia CX documents.",
    )
    ap.add_argument("--version", action="version", version=f"synth-mqm {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    b = sub.add_parser(
        "build-dataset",
        help="Select topic-diverse Wikipedia documents and build a dataset (documents.jsonl, candidates.jsonl, manifest.json, REPORT.md, reader.html)",
    )
    b.add_argument("--lp", required=True, help="language pair, e.g. en2is (source2target)")
    b.add_argument("--name", default=None, help="dataset name (folder under data/datasets/); default wiki-<n>docs-<lp>-v1")
    b.add_argument("--docs-jsonl", default=None, help="documents JSONL (default: data/pilot/<lp>/pilot_docs.jsonl)")
    b.add_argument("--out-dir", default=None, help="explicit output folder (default: data/datasets/<name>)")
    b.add_argument("--data-dir", default=None, help="data directory (default: <repo>/data)")
    b.add_argument(
        "--topics", default=",".join(DEFAULT_TOPICS),
        help="comma-separated topics -> one document per topic; 'auto' for distinct primary topics; 'none' with --doc-ids",
    )
    b.add_argument("--doc-ids", default=None, help="comma-separated explicit doc ids (overrides --topics)")
    b.add_argument("--num-docs", type=int, default=5, help="number of documents to select (default 5)")
    b.add_argument("--seed", type=int, default=13, help="random seed for deterministic ops / sentence selection")
    b.add_argument(
        "--backend", choices=["openai", "openai-batch", "replay"], default="openai",
        help="LLM backend: openai (sync Chat Completions), openai-batch (Batch API, 50%% cheaper; separate queue, "
             "up to 24h completion window) or replay (offline recorded responses)",
    )
    b.add_argument("--model", default=None, help="OpenAI model id (default: OPENAI_MODEL env or gpt-6-luna; alias 'luna' accepted)")
    b.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort for the OpenAI model (default low; temperature is only sent when effort is none)")
    b.add_argument("--replay-file", default=None, help="JSON/JSONL replay responses keyed by request_id (required with --backend replay)")
    b.add_argument("--replay-provider", default="replay", help="provenance provider label for replay responses (default replay)")
    b.add_argument("--replay-model", default="replay", help="provenance model label for replay responses (default replay)")
    b.add_argument("--llm-ops", default="all", help="'all', 'none', or comma-separated LLM perturbation ops (default all)")
    b.add_argument("--no-llm", action="store_true", help="skip BETTER and LLM-perturbed tiers (deterministic + base only)")
    b.add_argument("--improve-max-output-tokens", type=_pos_int("--improve-max-output-tokens"), default=8000, help="max output tokens for BETTER improvement calls")
    b.add_argument("--perturb-max-output-tokens", type=_pos_int("--perturb-max-output-tokens"), default=1024, help="max output tokens for single-sentence perturbation calls")
    b.add_argument("--max-semantic-retries", type=_nonneg_int("--max-semantic-retries"), default=2, help="semantic-validation retries for OpenAI calls (>= 0)")
    b.add_argument("--batch-poll-interval", type=_pos_float("--batch-poll-interval"), default=10.0,
                   help="seconds between Batch API status polls (default 10)")
    b.add_argument("--batch-timeout", type=_pos_float("--batch-timeout"), default=86400.0,
                   help="max seconds to wait for a Batch API job to finish (default 86400 = the 24h API window)")
    b.add_argument("--batch-resume", default=None,
                   help="comma-separated Batch API job id(s) to resume from the batch journal instead of resubmitting "
                        "(use the id printed on a previous batch timeout)")

    r = sub.add_parser("render", help="Render reader.html for a dataset folder or pilot folder")
    r.add_argument("path", help="dataset folder (documents.jsonl + candidates.jsonl + manifest.json) or pilot folder")
    r.add_argument("--lp", default=None, help="language pair label (optional)")

    a = sub.add_parser(
        "build-anchored",
        help="Anchor-based multi-language build from a config (English anchor + target languages; acquires Wikimedia CX docs if missing)",
    )
    a.add_argument("--config", required=True, help="anchored pipeline config JSON (see configs/anchored-en.json)")
    a.add_argument("--out-dir", default=None, help="explicit output folder (overrides config/name default)")
    a.add_argument("--data-dir", default=None, help="data directory (default: <repo>/data)")
    a.add_argument("--backend", choices=["openai", "openai-batch", "replay"], default=None, help="override config llm.backend")
    a.add_argument("--model", default=None, help="override config llm.model")
    a.add_argument("--reasoning-effort", default=None, choices=["none", "low", "medium", "high", "xhigh", "max"], help="override config llm.reasoning_effort")
    a.add_argument("--replay-file", default=None, help="replay fixture JSONL (with --backend replay)")
    a.add_argument("--replay-provider", default=None)
    a.add_argument("--replay-model", default=None)
    a.add_argument("--no-llm", action="store_true", help="skip BETTER and LLM-perturbed tiers (deterministic + anchor rows only)")
    a.add_argument("--llm-ops", default=None, help="override config llm_ops: 'all', 'none', or comma list")
    a.add_argument("--seed", type=int, default=None, help="override config seed")
    a.add_argument("--num-anchors", type=int, default=None, help="override config anchors.count")
    a.add_argument("--titles", default=None, help="comma-separated explicit anchor source titles (sets anchors.mode=titles)")
    a.add_argument("--fetch-missing", action="store_true", help="download missing language docs from Wikimedia CX instead of failing")
    a.add_argument("--improve-max-output-tokens", type=_pos_int("--improve-max-output-tokens"), default=None)
    a.add_argument("--perturb-max-output-tokens", type=_pos_int("--perturb-max-output-tokens"), default=None)
    a.add_argument("--max-semantic-retries", type=_nonneg_int("--max-semantic-retries"), default=None)
    a.add_argument("--batch-poll-interval", type=_pos_float("--batch-poll-interval"), default=None)
    a.add_argument("--batch-timeout", type=_pos_float("--batch-timeout"), default=None)
    a.add_argument("--batch-resume", default=None, help="comma-separated Batch API job id(s) to resume")

    t = sub.add_parser(
        "build-triplets",
        help="Multilingual all-to-all triplet build from a config (8 languages, English anchor only for BETTER improvements, "
             "human/better sources and positives, deterministic perturbed negatives, sampled triplets)",
    )
    t.add_argument("--config", required=True, help="triplet pipeline config JSON (see configs/triplets-8lang.json)")
    t.add_argument("--out-dir", default=None, help="explicit output folder (overrides config/name default)")
    t.add_argument("--data-dir", default=None, help="data directory (default: <repo>/data)")
    t.add_argument("--backend", choices=["openai", "replay"], default=None, help="override config llm.backend (sync only; no Batch API)")
    t.add_argument("--model", default=None, help="override config llm.model")
    t.add_argument("--reasoning-effort", default=None, choices=["none", "low", "medium", "high", "xhigh", "max"],
                   help="override config llm.reasoning_effort")
    t.add_argument("--replay-file", default=None, help="replay fixture JSONL (with --backend replay)")
    t.add_argument("--replay-provider", default=None)
    t.add_argument("--replay-model", default=None)
    t.add_argument("--no-llm", action="store_true", help="skip the BETTER tier (human candidates + human-base negatives only)")
    t.add_argument("--seed", type=int, default=None, help="override config seed")
    t.add_argument("--titles", default=None, help="comma-separated explicit English anchor titles (disables fallback substitution)")
    t.add_argument("--fetch-missing", action="store_true", help="fetch uncached pages from the MediaWiki API (default: config acquisition.fetch_missing)")
    t.add_argument("--refresh-pages", action="store_true", help="ignore cached raw pages/langlinks and refetch from the MediaWiki API")
    t.add_argument("--improve-max-output-tokens", type=_pos_int("--improve-max-output-tokens"), default=None)
    t.add_argument("--max-semantic-retries", type=_nonneg_int("--max-semantic-retries"), default=None)
    t.add_argument("--concurrency", type=_pos_int("--concurrency"), default=None, help="concurrent sync BETTER requests (default: config llm.concurrency)")
    t.add_argument("--progress-file", dest="progress_path", default=None,
                   help="progress JSONL/heartbeat file (default: <data-dir>/cache/v4_build_progress.jsonl)")
    t.add_argument("--progress-tick-seconds", type=_pos_float("--progress-tick-seconds"), default=None,
                   help="heartbeat interval seconds (default 10)")
    t.add_argument("--checkpoint-dir", default=None,
                   help="stage checkpoint root (default: <data-dir>/cache/v4_build)")
    t.add_argument("--no-checkpoint", action="store_true",
                   help="disable stage checkpoint reuse/writes for this run")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "build-dataset":
        from .pipeline import REPO_ROOT, build_dataset

        if args.data_dir is None:
            args.data_dir = str(REPO_ROOT / "data")
        if args.name is None:
            args.name = f"wiki-{args.num_docs}docs-{args.lp}-v1"
        try:
            build_dataset(args)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "build-anchored":
        from .anchored import build_anchored_dataset

        overrides = {k: getattr(args, k) for k in (
            "out_dir", "data_dir", "backend", "model", "reasoning_effort", "replay_file", "replay_provider",
            "replay_model", "llm_ops", "seed", "num_anchors", "titles", "improve_max_output_tokens",
            "perturb_max_output_tokens", "max_semantic_retries", "batch_poll_interval", "batch_timeout",
            "batch_resume",
        )}
        overrides["no_llm"] = bool(args.no_llm)
        overrides["fetch_missing"] = bool(args.fetch_missing)
        try:
            build_anchored_dataset(args.config, overrides=overrides)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "build-triplets":
        from .triplets import build_triplets_dataset

        overrides = {k: getattr(args, k) for k in (
            "out_dir", "data_dir", "backend", "model", "reasoning_effort", "replay_file", "replay_provider",
            "replay_model", "seed", "titles", "improve_max_output_tokens", "max_semantic_retries", "concurrency",
            "progress_path", "progress_tick_seconds", "checkpoint_dir",
        )}
        overrides["no_llm"] = bool(args.no_llm)
        overrides["no_checkpoint"] = bool(args.no_checkpoint)
        overrides["fetch_missing"] = bool(args.fetch_missing)
        overrides["refresh_pages"] = bool(args.refresh_pages)
        try:
            build_triplets_dataset(args.config, overrides=overrides)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "render":
        from .reader import render_reader

        p = Path(args.path)
        if not p.exists():
            print(f"error: path not found: {p}", file=sys.stderr)
            return 1
        lp = args.lp or ("dataset" if (p / "manifest.json").exists() else "pilot")
        out = render_reader(lp, p)
        print(out, out.stat().st_size)
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
