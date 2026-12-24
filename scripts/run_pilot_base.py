"""Base-corpus pilot runner: 100 English Wikipedia anchors x 8 languages = 800 documents.

Acquisition-only (Wikipedia MediaWiki API via ``synth_mqm.wikipages``): no LLM calls, no paid
API calls, no perturbations.  Writes ``anchors.jsonl``, ``documents.jsonl``, ``manifest.json``,
``REPORT.md``, ``README.md`` and ``LICENSE-DATA.md`` under the configured output directory,
plus structured progress logs (``progress.jsonl`` / ``console.log`` / ``stages/*.jsonl``) under
the configured log directory.  Safe to re-run after interruption: raw pages and per-candidate
checkpoints are reused (see ``synth_mqm/base_corpus.py``).

Usage:
    uv run python scripts/run_pilot_base.py --config configs/pilot100.json
    uv run python scripts/run_pilot_base.py --config configs/pilot100.json --log-dir /var/log/pilot100
    uv run python scripts/run_pilot_base.py --config configs/pilot100.json --offline   # cached-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm import base_corpus  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run (or resume) the topic-balanced Wikipedia base-corpus pilot (no LLM calls).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default="configs/pilot100.json", help="base-corpus config JSON")
    p.add_argument("--out-dir", default=None, help="override paths.output_dir")
    p.add_argument("--raw-cache-dir", default=None, help="override paths.raw_cache_dir (shared MediaWiki raw cache)")
    p.add_argument("--log-dir", default=None, help="override paths.log_dir (progress.jsonl, console.log, stages/)")
    p.add_argument("--progress-file", default=None, help="override structured JSONL progress file path")
    p.add_argument("--console-log", default=None, help="override flushed console log file path")
    p.add_argument("--checkpoint-dir", default=None, help="override paths.checkpoint_dir")
    p.add_argument("--heartbeat-sec", type=float, default=None, help="progress heartbeat interval in seconds (0 < x <= 30)")
    p.add_argument("--refresh-pages", action="store_true", help="bypass attempt checkpoints + raw cache and re-fetch fresh revisions")
    p.add_argument("--offline", action="store_true", help="never call the network: use only cached langlinks/pages (cache miss = transient error)")
    p.add_argument("--quiet", action="store_true", help="do not echo progress lines to stdout (JSONL/console.log still written)")
    p.add_argument("--run-id", default=None, help="optional run id recorded in progress records")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - best effort on legacy consoles
            pass
    args = build_parser().parse_args(argv)
    try:
        cfg = base_corpus.load_base_config(args.config)
        result = base_corpus.run_base_corpus(
            cfg,
            root=REPO_ROOT,
            output_dir=args.out_dir,
            raw_cache_dir=args.raw_cache_dir,
            log_dir=args.log_dir,
            progress_file=args.progress_file,
            console_log=args.console_log,
            checkpoint_dir=args.checkpoint_dir,
            refresh=bool(args.refresh_pages),
            offline=bool(args.offline),
            heartbeat_sec=args.heartbeat_sec,
            echo=not args.quiet,
            run_id=args.run_id,
        )
    except ValueError as exc:
        print(f"[pilot100] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    ok = bool(result["complete"]) and bool(result["validation"]["ok"])
    print(
        f"[pilot100] FINAL status={result['status']} complete={result['complete']} "
        f"anchors={result['anchors']}/{result['target_anchors']} docs={result['documents']}/{result['target_documents']} "
        f"attempts={result['attempts']} rejected={result['rejected']} failures={result['failures']} "
        f"checkpoint_hits={result['checkpoint_hits']} validation_ok={result['validation']['ok']} "
        f"elapsed_sec={result['elapsed_sec']} output={result['output_dir']} manifest_sha256={result['manifest_sha256']} "
        f"cost_usd=0.0 llm_calls=0",
        flush=True,
    )
    if not result["validation"]["ok"]:
        for err in result["validation"]["errors"][:20]:
            print(f"[pilot100] VALIDATION ERROR: {err}", file=sys.stderr, flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
