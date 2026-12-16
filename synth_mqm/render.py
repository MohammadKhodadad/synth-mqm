"""Draft text rendering with the MQM annotation/score at the end (preview only)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def format_error_brief(err: dict[str, Any]) -> str:
    span = err.get("span_text") or ""
    if not span and err.get("removed_text"):
        span = f"[removed: {err['removed_text']}]"
    if len(span) > 120:
        span = span[:117] + "..."
    return f"{err['type']} ({err['severity']}): \"{span}\""


def annotation_line(errors: Iterable[dict[str, Any]], scores: dict[str, Any]) -> str:
    errors = list(errors)
    briefs = "; ".join(format_error_brief(e) for e in errors) if errors else "none"
    return (
        f"MQM annotation: penalty_total={scores['penalty_total']:.1f}; "
        f"penalty_per_1k_words={scores['penalty_per_1k_words']:.2f}; "
        f"raw_quality_score={scores['raw_quality_score_0_100']:.2f}/100; "
        f"errors=[{briefs}]"
    )


def render_sft_text(
    source_lang: str,
    target_lang: str,
    source_text: str,
    translation_text: str,
    errors: Iterable[dict[str, Any]],
    scores: dict[str, Any],
) -> str:
    """Draft SFT-style string: source, translation, then the MQM score/annotation at the end."""
    return (
        f"Source ({source_lang}):\n{source_text}\n\n"
        f"Translation ({target_lang}):\n{translation_text}\n\n"
        f"{annotation_line(errors, scores)}"
    )
