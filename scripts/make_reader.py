"""Thin wrapper around `synth_mqm.reader` (kept for backwards compatibility).

Usage: python scripts/make_reader.py --lp en2is [--dataset-dir data/datasets/<name>]
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.reader import main  # noqa: E402

if __name__ == "__main__":
    main()
