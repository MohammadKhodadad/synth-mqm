"""Offline validator for base-corpus pilot artifacts (``data/base_corpus/pilot100``).

Checks manifest schema/hashes/rows/bytes, unexpected files, anchors/documents schemas, language
coverage (all languages for every anchor), unique anchor ids/titles and per-language doc titles,
min/max word filters recomputed from stored text, attribution URL/revision/timestamp, zero
LLM/paid calls and absence of perturbed/LLM rows or files.

Usage:
    uv run python scripts/validate_base_corpus.py data/base_corpus/pilot100
    uv run python scripts/validate_base_corpus.py data/base_corpus/pilot100 --allow-incomplete
    uv run python scripts/validate_base_corpus.py data/base_corpus/pilot100 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm import base_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    p = argparse.ArgumentParser(description="Validate a base-corpus pilot output folder offline.")
    p.add_argument("out_dir", help="base-corpus output directory (contains manifest.json)")
    p.add_argument("--allow-incomplete", action="store_true", help="accept status=incomplete/error (structural checks only)")
    p.add_argument("--json", action="store_true", help="print the full validation result as JSON")
    args = p.parse_args(argv)
    result = base_corpus.validate_base_corpus(args.out_dir, require_complete=not args.allow_incomplete)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        s = result["summary"]
        checks = result["checks"]
        passed = sum(1 for c in checks.values() if c["ok"])
        print(
            f"[validate_base_corpus] dir={args.out_dir} ok={result['ok']} status={s.get('status')} "
            f"complete={s.get('complete')} anchors={s.get('anchors')} documents={s.get('documents')} "
            f"languages={s.get('languages')} topics={s.get('topics')} min_words={s.get('min_words')} "
            f"max_words={s.get('max_words')} rejected={s.get('rejected')} failures={s.get('failures')} "
            f"checks={passed}/{len(checks)} manifest_sha256={s.get('manifest_sha256')}",
            flush=True,
        )
        if s.get("files"):
            for name, sha in s["files"].items():
                print(f"  {name}: {sha}", flush=True)
        for err in result["errors"]:
            print(f"  ERROR: {err}", flush=True)
        print(f"[validate_base_corpus] {'VALIDATION OK' if result['ok'] else 'VALIDATION FAILED'}", flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
