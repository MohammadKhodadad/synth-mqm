"""Shared runner metadata and file checks for pilot production and validation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

RUNNER_NAME = "main.py"
RUNNER_SCHEMA_VERSION = 3
STAGE_ORDER = ("base", "convert", "better", "deterministic", "llm", "rtt", "finalize")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())
