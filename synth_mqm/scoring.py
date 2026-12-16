"""MQM scoring utilities.

Two conventions are stored side by side:

* WMT / Google / AutoMQM weights (what MetricX, COMET, xCOMET are trained on):
    critical / non-translation = 25, major = 5, minor = 1,
    minor fluency/punctuation = 0.1, neutral = 0.
  Segment score is additive:  -(sum of weights), i.e. "MQM-like".
* Length-normalised scores (needed for long documents):
    penalty_per_1k_words = penalty_total / words * 1000
    raw_quality_score_0_100 = 100 * (1 - penalty_total / words)   (MQM 2.0 raw linear)
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

SEVERITY_WEIGHTS: dict[str, float] = {
    "neutral": 0.0,
    "minor": 1.0,
    "major": 5.0,
    "critical": 25.0,
}
MINOR_PUNCTUATION_WEIGHT = 0.1


def error_weight(category: str, subcategory: str, severity: str) -> float:
    """WMT-style weight for one error instance."""
    if severity == "neutral":
        return 0.0
    if severity == "minor" and category == "fluency" and subcategory == "punctuation":
        return MINOR_PUNCTUATION_WEIGHT
    return SEVERITY_WEIGHTS[severity]


def make_error(
    category: str,
    subcategory: str,
    severity: str,
    span_start: int,
    span_end: int,
    span_text: str,
    *,
    perturbation: str | None = None,
    original_span_text: str | None = None,
    removed_text: str | None = None,
    note: str | None = None,
    source_inspiration: str | None = None,
) -> dict[str, Any]:
    """Create an MQM error record with WMT-style weight."""
    return {
        "category": category,
        "subcategory": subcategory,
        "type": f"{category}/{subcategory}",
        "severity": severity,
        "weight": error_weight(category, subcategory, severity),
        "span_start": span_start,
        "span_end": span_end,
        "span_text": span_text,
        "original_span_text": original_span_text,
        "removed_text": removed_text,
        "perturbation": perturbation,
        "source_inspiration": source_inspiration,
        "note": note,
    }


def score_errors(errors: Iterable[dict[str, Any]], words: int) -> dict[str, Any]:
    """Roll up error annotations into document-level scores."""
    errors = list(errors)
    penalty_total = float(sum(e["weight"] for e in errors))
    words = max(int(words), 1)
    raw = 100.0 * (1.0 - penalty_total / words)
    return {
        "error_count": len(errors),
        "penalty_total": round(penalty_total, 4),
        "wmt_mqm_like_score": round(-penalty_total, 4),  # additive, lower/negative = worse
        "penalty_per_1k_words": round(penalty_total / words * 1000.0, 3),
        "raw_quality_score_0_100": round(raw, 2),
        "raw_quality_score_0_100_clipped": round(max(0.0, raw), 2),
        "words": words,
    }
