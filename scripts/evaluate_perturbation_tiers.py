"""Run the blind same-language MQM-judge evaluation over perturbation strength tiers.

Example:
  uv run python scripts/evaluate_perturbation_tiers.py \
      --dataset data/datasets/triplets-8lang-5docs-v4 \
      --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 \
      --max-cost-usd 0.5 \
      --out-dir data/evaluations/triplets-8lang-5docs-v4-perturbation-tiers
  uv run python scripts/evaluate_perturbation_tiers.py --dataset <dataset> --backend replay \
      --replay-file <perturbation-judge-replay.jsonl> --out-dir <tmp>
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.evaluate_perturbation_tiers import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
