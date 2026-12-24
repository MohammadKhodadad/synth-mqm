"""Compatibility launcher and import surface for the stock triplet validator."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm import validate_triplets  # noqa: E402

main = validate_triplets.main
validate = validate_triplets.validate


def __getattr__(name: str):
    """Keep historical helper imports available, including private row checks."""
    return getattr(validate_triplets, name)


if __name__ == "__main__":
    raise SystemExit(main())
