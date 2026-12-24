"""Compatibility launcher for base acquisition (also available via main.py base)."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.pipeline_cli import base_main as main  # noqa: E402
from synth_mqm.pipeline_cli import build_base_parser as build_parser  # noqa: E402

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
