"""Blind MQM-judge evaluation for synth-mqm datasets.

The judge is error-first: the model returns a JSON list of MQM errors (type, severity, verbatim
span, note) and scores are derived algorithmically with `synth_mqm.scoring.error_weight` /
`score_errors`. The prompt never reveals candidate kind, operation, record id, gold labels or
scores; the source text is loaded from the dataset's `documents.jsonl` and the target is the row's
`candidate_text`.

Results are deduplicated by identical (source_lang, target_lang, source_text, target_text) judge
inputs across rows and datasets, cached persistently through `OpenAIJSONBackend`'s content cache
(`data/cache/judge`) and summarised per dataset / tier / language / scope / operation.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .improve import ALLOWED_CATEGORIES, ALLOWED_SEVERITIES
from .llm import (
    ChatResponse,
    LLMAuthError,
    LLMConfigError,
    LLMError,
    LLMValidationError,
    estimate_cost_usd,
)
from .perturb import word_count
from .scoring import error_weight, score_errors

JUDGE_PROMPT_VERSION = "judge-v1"
JUDGE_SCHEMA_NAME = "mqm_judge"
DEFAULT_MAX_OUTPUT_TOKENS = 4096

LANG_NAMES: dict[str, str] = {
    "en": "English", "fr": "French", "de": "German", "pt": "Portuguese", "es": "Spanish",
    "zh": "Chinese", "ja": "Japanese", "ru": "Russian", "is": "Icelandic", "cs": "Czech", "da": "Danish",
    "sv": "Swedish", "nb": "Norwegian", "fi": "Finnish",
}

GOLD_LABEL_STATUSES = {"gold_by_construction", "llm_generated_pending_audit"}
CLEAN_SEED_TIERS = ("cx_pe", "anchor_clean")
SEVERITY_ORDER = {"minor": 1, "major": 2, "critical": 3}

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "errors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(ALLOWED_CATEGORIES)},
                    "severity": {"type": "string", "enum": list(ALLOWED_SEVERITIES)},
                    "span_text": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["type", "severity", "span_text", "note"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["errors"],
    "additionalProperties": False,
}


def build_judge_system_prompt() -> str:
    """System prompt for the blind MQM judge (English; no dataset labels or metadata)."""
    types = ", ".join(ALLOWED_CATEGORIES)
    return (
        "You are an expert translation quality evaluator (MQM annotator) performing a blind, "
        "error-first assessment.\n\n"
        "You receive a SOURCE text and a TARGET text. SOURCE is authoritative. TARGET may be a "
        "translation of SOURCE into another language, or a same-language variant of SOURCE "
        "(for example English compared with English). Judge only whether TARGET contains genuine "
        "errors relative to SOURCE. Do not report problems in SOURCE, and do not rewrite TARGET.\n\n"
        "Procedure:\n"
        "- Read the full SOURCE and the full TARGET.\n"
        "- Scan TARGET sentence by sentence against SOURCE. Check meaning (omissions, additions, "
        "mistranslations, untranslated text), terminology, and fluency (grammar, spelling, "
        "punctuation, register, inconsistency, awkward style).\n"
        "- Report only genuine, defensible errors; be conservative and do not invent errors. "
        "If TARGET is faithful and fluent, return an empty errors list.\n"
        "- If TARGET is empty, report one critical accuracy/omission error with an empty span_text.\n"
        "- For every error, quote a short VERBATIM substring of TARGET in span_text (copy the "
        "exact characters from TARGET; use an empty string only for an omission).\n"
        "- Do not report mere stylistic preferences as errors. Use minor only for real issues that "
        "do not impede understanding.\n\n"
        f"MQM error types (type must be exactly one of): {types}.\n\n"
        "Severity definitions and penalty weights (for your calibration only; do not output scores):\n"
        "- critical (25 points): blocks comprehension, is non-translation/gibberish, grossly "
        "misrepresents SOURCE, or is an empty TARGET.\n"
        "- major (5 points): meaning is changed or lost, or the text is clearly disrupted, but the "
        "overall message is still partly recoverable.\n"
        "- minor (1 point; minor fluency/punctuation errors weigh 0.1): a real issue that does not "
        "impede understanding.\n\n"
        "Return ONLY a JSON object with a single key \"errors\": an array of objects, each with "
        "exactly these keys: \"type\" (one of the types above), \"severity\" "
        "(\"minor\", \"major\" or \"critical\"), \"span_text\" (short verbatim TARGET substring, or "
        "\"\" for an omission), and \"note\" (one concise sentence explaining the error relative to "
        "SOURCE). Return {\"errors\": []} when TARGET has no genuine errors. "
        f"[{JUDGE_PROMPT_VERSION}]"
    )


def build_judge_user_prompt(
    source_text: str,
    target_text: str,
    source_lang: str = "en",
    target_lang: str = "is",
) -> str:
    """User prompt with only language names and SOURCE/TARGET text in explicit delimiters."""
    src_name = LANG_NAMES.get(source_lang, source_lang)
    tgt_name = LANG_NAMES.get(target_lang, target_lang)
    return (
        f"Source language: {src_name}\n"
        f"Target language: {tgt_name}\n\n"
        f"=== SOURCE ({src_name}, authoritative) ===\n{source_text}\n=== END SOURCE ===\n\n"
        f"=== TARGET ({tgt_name}, evaluate against SOURCE) ===\n{target_text}\n=== END TARGET ===\n\n"
        "Return the JSON object listing all genuine TARGET errors (or an empty errors list)."
    )


def _problems_text(problems: Any) -> str:
    if problems is None:
        return ""
    if isinstance(problems, str):
        return problems
    if isinstance(problems, (list, tuple)):
        return "; ".join(str(p) for p in problems)
    return str(problems)


def validate_judge_payload(parsed: Any) -> tuple[bool, Any]:
    """Structural/type validator for a judge response (used by the backend retry loop)."""
    if not isinstance(parsed, dict):
        return False, "response must be a JSON object"
    if set(parsed.keys()) != {"errors"}:
        return False, f"response must have exactly the key 'errors' (got {sorted(parsed.keys())})"
    errors = parsed.get("errors")
    if not isinstance(errors, list):
        return False, "'errors' must be an array"
    problems: list[str] = []
    for i, e in enumerate(errors):
        if not isinstance(e, dict):
            problems.append(f"errors[{i}] must be an object")
            continue
        keys = set(e.keys())
        expected = {"type", "severity", "span_text", "note"}
        if keys != expected:
            problems.append(f"errors[{i}] keys must be exactly {sorted(expected)} (got {sorted(keys)})")
            continue
        if e["type"] not in ALLOWED_CATEGORIES:
            problems.append(f"errors[{i}].type {e['type']!r} is not an allowed MQM type")
        if e["severity"] not in ALLOWED_SEVERITIES:
            problems.append(f"errors[{i}].severity {e['severity']!r} is not minor/major/critical")
        if not isinstance(e["span_text"], str):
            problems.append(f"errors[{i}].span_text must be a string")
        if not isinstance(e["note"], str) or not e["note"].strip():
            problems.append(f"errors[{i}].note must be a non-empty string")
    if problems:
        return False, problems
    return True, None


def judge_input_key(source_lang: str, target_lang: str, source_text: str, target_text: str) -> str:
    payload = json.dumps(
        {"source_lang": source_lang, "target_lang": target_lang, "source": source_text, "target": target_text},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def judge_request_id(key: str) -> str:
    return f"judge:{key[:24]}"


def normalize_judge_errors(raw_errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach split category/subcategory and WMT/MQM weight to each judge error."""
    out: list[dict[str, Any]] = []
    for e in raw_errors:
        etype = str(e["type"])
        category, _, subcategory = etype.partition("/")
        severity = str(e["severity"])
        out.append({
            "type": etype,
            "category": category,
            "subcategory": subcategory,
            "severity": severity,
            "weight": error_weight(category, subcategory, severity),
            "span_text": str(e.get("span_text") or ""),
            "note": str(e.get("note") or ""),
        })
    return out


def score_judge_errors(raw_errors: list[dict[str, Any]], target_text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize errors and derive document-level MQM metrics (never trust a model-given score).

    ``words`` uses the pipeline's CJK-aware ``word_count`` (whitespace tokens with CJK characters
    counted individually); for non-CJK texts it equals ``len(target_text.split())``.
    """
    errors = normalize_judge_errors(raw_errors)
    words = word_count(target_text)
    return errors, score_errors(errors, words)


def load_dataset_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    """Load candidate rows and join each with its document source text (blind inputs only)."""
    dataset_dir = Path(dataset_dir)
    docs = [json.loads(line) for line in (dataset_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_rows = [json.loads(line) for line in (dataset_dir / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    docs_by_id = {d["doc_id"]: d for d in docs}
    out: list[dict[str, Any]] = []
    for row in raw_rows:
        doc_id = row.get("doc_id")
        if doc_id not in docs_by_id:
            raise ValueError(f"{dataset_dir}: candidate {row.get('record_id')!r} references missing doc_id {doc_id!r}")
        doc = docs_by_id[doc_id]
        source_text = str(doc.get("source_text") or "")
        target_text = row.get("candidate_text")
        target_text = "" if target_text is None else str(target_text)
        source_lang = str(row.get("source_lang") or doc.get("source_lang") or "en")
        target_lang = str(row.get("target_lang") or doc.get("target_lang") or source_lang)
        lang = str(row.get("lang") or target_lang)
        ann = row.get("annotations") if isinstance(row.get("annotations"), dict) else {}
        gold_scores = ann.get("scores") if isinstance(ann.get("scores"), dict) else None
        gold_errors = ann.get("errors") if isinstance(ann.get("errors"), list) else []
        gold_sevs = [str(e.get("severity")) for e in gold_errors if isinstance(e, dict) and e.get("severity")]
        gold_max = max(gold_sevs, key=lambda s: SEVERITY_ORDER.get(s, 0)) if gold_sevs else None
        key = judge_input_key(source_lang, target_lang, source_text, target_text)
        out.append({
            "record_id": str(row.get("record_id") or ""),
            "doc_id": str(doc_id),
            "tier": str(row.get("candidate_kind") or ""),
            "lang": lang,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "anchor_scope": row.get("anchor_scope"),
            "op": row.get("perturbation"),
            "label_status": ann.get("label_status"),
            "gold_scores": gold_scores,
            "gold_penalty_total": float(gold_scores["penalty_total"]) if gold_scores and "penalty_total" in gold_scores else None,
            "gold_error_count": int(gold_scores["error_count"]) if gold_scores and "error_count" in gold_scores else None,
            "gold_max_severity": gold_max,
            "judge_key": key,
            "request_id": judge_request_id(key),
            "user_prompt": build_judge_user_prompt(source_text, target_text, source_lang, target_lang),
            "target_text": target_text,
        })
    return out


# -------------------------------------------------------------------------------------------------
# Derived metrics
# -------------------------------------------------------------------------------------------------

def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 4) if xs else None


def _rank_average(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_correlation(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation with average ranks for ties (None if undefined)."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    rx, ry = _rank_average(xs), _rank_average(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return round(cov / math.sqrt(vx * vy), 4)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    judged = [r for r in rows if r.get("judged")]
    nj = len(judged)
    if not judged:
        return {
            "n": n, "judged": 0, "failed": n - nj,
            "mean_penalty_total": None, "median_penalty_total": None,
            "mean_penalty_per_1k_words": None, "median_penalty_per_1k_words": None,
            "mean_raw_quality_score_0_100": None, "mean_raw_quality_score_0_100_clipped": None,
            "mean_error_count": None, "flagged": 0, "flagged_pct": None,
            "severity_mix": {"minor": 0, "major": 0, "critical": 0},
            "type_mix": {}, "mean_words": None,
        }
    penalties = [float(r["judge_score"]["penalty_total"]) for r in judged]
    per1k = [float(r["judge_score"]["penalty_per_1k_words"]) for r in judged]
    raw = [float(r["judge_score"]["raw_quality_score_0_100"]) for r in judged]
    raw_clip = [float(r["judge_score"]["raw_quality_score_0_100_clipped"]) for r in judged]
    ecounts = [int(r["judge_score"]["error_count"]) for r in judged]
    flagged = sum(1 for c in ecounts if c >= 1)
    sev = Counter({"minor": 0, "major": 0, "critical": 0})
    types: Counter[str] = Counter()
    for r in judged:
        for e in r["judge_errors"]:
            sev[e["severity"]] += 1
            types[e["type"]] += 1
    return {
        "n": n,
        "judged": nj,
        "failed": n - nj,
        "mean_penalty_total": _mean(penalties),
        "median_penalty_total": _median(penalties),
        "mean_penalty_per_1k_words": _mean(per1k),
        "median_penalty_per_1k_words": _median(per1k),
        "mean_raw_quality_score_0_100": _mean(raw),
        "mean_raw_quality_score_0_100_clipped": _mean(raw_clip),
        "mean_error_count": _mean([float(c) for c in ecounts]),
        "flagged": flagged,
        "flagged_pct": round(100.0 * flagged / nj, 2),
        "severity_mix": dict(sev),
        "type_mix": dict(types.most_common()),
        "mean_words": _mean([float(r["judge_score"]["words"]) for r in judged]),
    }


def group_table(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(f) for f in fields)].append(r)
    out: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda k: tuple("" if x is None else str(x) for x in k)):
        entry: dict[str, Any] = {f: v for f, v in zip(fields, key, strict=True)}
        entry.update(summarize_rows(groups[key]))
        out.append(entry)
    return out


def clean_seed_stats(rows: list[dict[str, Any]], tier: str) -> dict[str, Any]:
    sel = [r for r in rows if r.get("tier") == tier and r.get("judged")]
    n = len(sel)
    if n == 0:
        return {"tier": tier, "n": 0, "judged": 0}
    flagged = [r for r in sel if r["judge_score"]["error_count"] > 0]
    return {
        "tier": tier,
        "n": n,
        "judged": n,
        "flagged": len(flagged),
        "false_positive_rate_pct": round(100.0 * len(flagged) / n, 2),
        "mean_penalty_total": _mean([float(r["judge_score"]["penalty_total"]) for r in sel]),
        "median_penalty_total": _median([float(r["judge_score"]["penalty_total"]) for r in sel]),
        "mean_error_count": _mean([float(r["judge_score"]["error_count"]) for r in sel]),
        "flagged_record_ids": [r["record_id"] for r in flagged],
    }


def gold_agreement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Judge vs construction-gold agreement on gold-error rows (never clean seeds)."""
    sel = [
        r for r in rows
        if r.get("judged") and r.get("gold_scores") and r.get("gold_penalty_total") is not None
        and r.get("label_status") in GOLD_LABEL_STATUSES and r["gold_penalty_total"] > 0
    ]
    n = len(sel)
    if n == 0:
        return {"n_gold_error": 0, "n_flagged": 0, "detection_rate_pct": None, "spearman_penalty": None}
    judge_pen = [float(r["judge_score"]["penalty_total"]) for r in sel]
    gold_pen = [float(r["gold_penalty_total"]) for r in sel]
    flagged = [r for r in sel if r["judge_score"]["error_count"] > 0]
    sev_agree = 0
    sev_adjacent = 0
    for r in flagged:
        jsevs = [str(e["severity"]) for e in r["judge_errors"]]
        jmax = max(jsevs, key=lambda s: SEVERITY_ORDER.get(s, 0))
        gmax = r.get("gold_max_severity")
        if gmax and jmax == gmax:
            sev_agree += 1
            sev_adjacent += 1
        elif gmax and abs(SEVERITY_ORDER.get(jmax, 0) - SEVERITY_ORDER.get(gmax, 0)) <= 1:
            sev_adjacent += 1
    mean_gold = _mean(gold_pen)
    mean_judge = _mean(judge_pen)
    return {
        "n_gold_error": n,
        "n_flagged": len(flagged),
        "detection_rate_pct": round(100.0 * len(flagged) / n, 2),
        "detection_rate_penalty_pct": round(100.0 * sum(1 for p in judge_pen if p > 0) / n, 2),
        "spearman_penalty": spearman_correlation(gold_pen, judge_pen),
        "mean_gold_penalty_total": mean_gold,
        "median_gold_penalty_total": _median(gold_pen),
        "mean_judge_penalty_total": mean_judge,
        "median_judge_penalty_total": _median(judge_pen),
        "mean_delta_judge_minus_gold": round(mean_judge - mean_gold, 4) if mean_judge is not None and mean_gold is not None else None,
        "ratio_judge_over_gold_mean": round(mean_judge / mean_gold, 4) if mean_judge is not None and mean_gold else None,
        "mean_judge_error_count": _mean([float(r["judge_score"]["error_count"]) for r in sel]),
        "mean_gold_error_count": _mean([float(r["gold_error_count"]) for r in sel if r.get("gold_error_count") is not None]),
        "severity_exact_agreement_pct": round(100.0 * sev_agree / len(flagged), 2) if flagged else None,
        "severity_within_one_level_pct": round(100.0 * sev_adjacent / len(flagged), 2) if flagged else None,
    }


def paired_tier_effect(
    rows: list[dict[str, Any]],
    base_tier: str,
    other_tier: str,
    *,
    other_filter: Callable[[dict[str, Any]], bool] | None = None,
    base_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any] | None:
    """Compare each `other_tier` row with the base row for the same doc_id.

    delta = other penalty - base penalty; negative means `other` was judged better.
    """
    base: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("tier") == base_tier and r.get("judged") and (base_filter is None or base_filter(r)):
            base.setdefault(r["doc_id"], r)
    others = [
        r for r in rows
        if r.get("tier") == other_tier and r.get("judged") and (other_filter is None or other_filter(r))
    ]
    pairs = [(r, base[r["doc_id"]]) for r in others if r["doc_id"] in base]
    if not pairs:
        return None
    deltas = [float(o["judge_score"]["penalty_total"]) - float(b["judge_score"]["penalty_total"]) for o, b in pairs]
    per_doc: dict[str, list[float]] = defaultdict(list)
    for o, b in pairs:
        per_doc[o["doc_id"]].append(float(o["judge_score"]["penalty_total"]) - float(b["judge_score"]["penalty_total"]))
    doc_means = [sum(v) / len(v) for v in per_doc.values()]
    wins = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    losses = sum(1 for d in deltas if d > 0)
    return {
        "base_tier": base_tier,
        "other_tier": other_tier,
        "n_pairs": len(pairs),
        "n_docs": len(per_doc),
        "mean_base_penalty_total": _mean([float(b["judge_score"]["penalty_total"]) for _, b in pairs]),
        "mean_other_penalty_total": _mean([float(o["judge_score"]["penalty_total"]) for o, _ in pairs]),
        "mean_delta_other_minus_base": _mean(deltas),
        "median_delta_other_minus_base": _median(deltas),
        "per_doc_mean_delta": _mean(doc_means),
        "wins_other_better": wins,
        "ties": ties,
        "losses_other_worse": losses,
        "other_better_pct": round(100.0 * wins / len(deltas), 2),
        "other_worse_pct": round(100.0 * losses / len(deltas), 2),
        "sign_convention": "delta = other - base (negative = other judged better)",
    }


def _effects_for_dataset(rows: list[dict[str, Any]], *, anchored: bool) -> dict[str, Any]:
    tiers = {r.get("tier") for r in rows}
    effects: dict[str, Any] = {}
    if "cx_pe" in tiers:
        if "agent_improved" in tiers:
            effects["default_vs_better"] = paired_tier_effect(rows, "cx_pe", "agent_improved")
        if "cx_mt" in tiers:
            effects["default_vs_cx_mt"] = paired_tier_effect(rows, "cx_pe", "cx_mt")
        worse: dict[str, Any] = {}
        spec: list[tuple[str, dict[str, Any] | None]] = [
            ("perturbed", None),
            ("llm_perturbed", None),
            ("doc_stress", None),
        ]
        if anchored:
            spec += [
                ("perturbed[anchored]", {"other_filter": lambda r: r.get("anchor_scope") == "anchored"}),
                ("perturbed[language_local]", {"other_filter": lambda r: r.get("anchor_scope") == "language_local"}),
            ]
        for label, opts in spec:
            tier = label.split("[")[0]
            eff = paired_tier_effect(rows, "cx_pe", tier, **(opts or {}))
            if eff is not None:
                if label != tier:
                    eff["other_label"] = label
                worse[label] = eff
        effects["default_vs_worse"] = worse
        if anchored and len({r.get("lang") for r in rows if r.get("tier") == "cx_pe"}) > 1:
            by_lang: dict[str, Any] = {}
            for lang in sorted({r.get("lang") for r in rows if r.get("tier") in ("cx_pe", "agent_improved", "cx_mt") and r.get("lang")}):
                lang_eff: dict[str, Any] = {}
                for label, btier, otier in [
                    ("default_vs_better", "cx_pe", "agent_improved"),
                    ("default_vs_cx_mt", "cx_pe", "cx_mt"),
                    ("default_vs_perturbed", "cx_pe", "perturbed"),
                    ("default_vs_llm_perturbed", "cx_pe", "llm_perturbed"),
                    ("default_vs_doc_stress", "cx_pe", "doc_stress"),
                ]:
                    e = paired_tier_effect(rows, btier, otier, base_filter=lambda r, lg=lang: r.get("lang") == lg,
                                           other_filter=(lambda r, lg=lang: r.get("lang") == lg))
                    if e is not None:
                        lang_eff[label] = e
                if lang_eff:
                    by_lang[lang] = lang_eff
            effects["by_lang"] = by_lang
    if anchored and "anchor_clean" in tiers:
        anchor_eff: dict[str, Any] = {}
        for tier in ("anchor_perturbed", "anchor_doc_stress"):
            e = paired_tier_effect(rows, "anchor_clean", tier)
            if e is not None:
                anchor_eff[tier] = e
        effects["anchor_clean_vs_anchor_worse"] = anchor_eff
    return effects


def compare_live_vs_replay(live_rows: list[dict[str, Any]], replay_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare row-level judge scores between the live dataset and its replay archive."""
    live_by_id = {r["record_id"]: r for r in live_rows}
    replay_by_id = {r["record_id"]: r for r in replay_rows}
    common = sorted(set(live_by_id) & set(replay_by_id))
    tiers = sorted({r["tier"] for r in live_rows} | {r["tier"] for r in replay_rows})
    tier_cmp: list[dict[str, Any]] = []
    for tier in tiers:
        lr = [r for r in live_rows if r["tier"] == tier]
        rr = [r for r in replay_rows if r["tier"] == tier]
        lid, rid = {r["record_id"] for r in lr}, {r["record_id"] for r in rr}
        both = sorted(lid & rid)
        both_judged = [i for i in both if live_by_id[i].get("judged") and replay_by_id[i].get("judged")]
        identical_key = sum(1 for i in both_judged if live_by_id[i].get("judge_key") == replay_by_id[i].get("judge_key"))
        identical_pen = sum(
            1 for i in both_judged
            if live_by_id[i]["judge_score"]["penalty_total"] == replay_by_id[i]["judge_score"]["penalty_total"]
        )
        deltas = [
            float(replay_by_id[i]["judge_score"]["penalty_total"]) - float(live_by_id[i]["judge_score"]["penalty_total"])
            for i in both_judged
        ]
        tier_cmp.append({
            "tier": tier,
            "live_n": len(lr), "replay_n": len(rr),
            "matched": len(both),
            "matched_judged": len(both_judged),
            "identical_judge_key": identical_key,
            "identical_penalty_total": identical_pen,
            "mean_live_penalty_total": _mean([float(r["judge_score"]["penalty_total"]) for r in lr if r.get("judged")]),
            "mean_replay_penalty_total": _mean([float(r["judge_score"]["penalty_total"]) for r in rr if r.get("judged")]),
            "mean_delta_replay_minus_live": _mean(deltas),
            "only_live": len(lid - rid),
            "only_replay": len(rid - lid),
        })
    # BETTER per document (same record_id `en2is-<doc>-better`)
    better_pairs: list[dict[str, Any]] = []
    for rid in sorted(i for i in common if live_by_id[i]["tier"] == "agent_improved" and replay_by_id[i]["tier"] == "agent_improved"):
        live_row, replay_row = live_by_id[rid], replay_by_id[rid]
        if not (live_row.get("judged") and replay_row.get("judged")):
            continue
        better_pairs.append({
            "record_id": rid,
            "doc_id": live_row["doc_id"],
            "live_penalty_total": live_row["judge_score"]["penalty_total"],
            "replay_penalty_total": replay_row["judge_score"]["penalty_total"],
            "delta_replay_minus_live": round(
                float(replay_row["judge_score"]["penalty_total"]) - float(live_row["judge_score"]["penalty_total"]), 4
            ),
            "live_errors": live_row["judge_score"]["error_count"],
            "replay_errors": replay_row["judge_score"]["error_count"],
            "identical_judge_key": live_row.get("judge_key") == replay_row.get("judge_key"),
        })
    # LLM-perturbed rows matched by (doc_id, op)
    llm_live = {(r["doc_id"], r.get("op")): r for r in live_rows if r["tier"] == "llm_perturbed"}
    llm_reply = {(r["doc_id"], r.get("op")): r for r in replay_rows if r["tier"] == "llm_perturbed"}
    llm_keys = sorted(set(llm_live) & set(llm_reply))
    llm_deltas = []
    llm_pairs: list[dict[str, Any]] = []
    for k in llm_keys:
        live_row, replay_row = llm_live[k], llm_reply[k]
        if not (live_row.get("judged") and replay_row.get("judged")):
            continue
        d = float(replay_row["judge_score"]["penalty_total"]) - float(live_row["judge_score"]["penalty_total"])
        llm_deltas.append(d)
        llm_pairs.append({
            "doc_id": k[0], "op": k[1],
            "live_penalty_total": live_row["judge_score"]["penalty_total"],
            "replay_penalty_total": replay_row["judge_score"]["penalty_total"],
            "delta_replay_minus_live": round(d, 4),
            "identical_judge_key": live_row.get("judge_key") == replay_row.get("judge_key"),
        })
    return {
        "tiers": tier_cmp,
        "better_per_doc": better_pairs,
        "better_mean_delta_replay_minus_live": _mean([float(p["delta_replay_minus_live"]) for p in better_pairs]),
        "llm_perturbed": {
            "matched_doc_op": len(llm_pairs),
            "only_live": [f"{d}:{o}" for d, o in sorted(set(llm_live) - set(llm_reply))],
            "only_replay": [f"{d}:{o}" for d, o in sorted(set(llm_reply) - set(llm_live))],
            "identical_judge_key": sum(1 for p in llm_pairs if p["identical_judge_key"]),
            "mean_delta_replay_minus_live": _mean(llm_deltas),
            "pairs": llm_pairs,
        },
    }


# -------------------------------------------------------------------------------------------------
# Judge calls / orchestration
# -------------------------------------------------------------------------------------------------

def _zero_usage() -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0,
            "cache_write_tokens": 0, "reasoning_tokens": 0}


def _add_usage(total: dict[str, int], usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    for k in total:
        total[k] += int(usage.get(k, 0) or 0)


def _call_judge(
    backend: Any,
    request_id: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_output_tokens: int,
    max_attempts: int,
) -> dict[str, Any]:
    """Call the backend for one unique judge input with bounded outer retries."""
    total_usage = _zero_usage()
    total_cost: float | None = 0.0
    total_attempts = 0
    last_error: str | None = None
    last_response_text: str | None = None
    cost_complete = True
    for outer in range(max(1, max_attempts)):
        try:
            resp: ChatResponse = backend.complete_json(
                request_id, system_prompt, user_prompt,
                schema_name=JUDGE_SCHEMA_NAME, schema=JUDGE_SCHEMA,
                validator=validate_judge_payload, max_output_tokens=max_output_tokens,
            )
            _add_usage(total_usage, resp.usage)
            total_attempts += int(resp.attempts or 0)
            if resp.cost_usd is None:
                cost_complete = False
            else:
                total_cost = (total_cost or 0.0) + float(resp.cost_usd)
            return {
                "ok": True, "response": resp, "error": None, "usage": total_usage,
                "cost_usd": round(total_cost, 8) if total_cost is not None else None,
                "cost_complete": cost_complete, "attempts": total_attempts,
                "cached": bool(resp.cached), "provider": getattr(resp, "provider", None),
                "model": getattr(resp, "model", None),
            }
        except (LLMConfigError, LLMAuthError):
            raise
        except LLMValidationError as exc:
            last_error = str(exc)
            last_response_text = exc.response_text
            total_attempts += int(exc.attempts or 0)
            _add_usage(total_usage, exc.usage)
            if exc.cost_usd is None:
                if exc.usage:
                    cost_complete = False
            else:
                total_cost = (total_cost or 0.0) + float(exc.cost_usd)
        except LLMError as exc:
            last_error = str(exc)
        except Exception as exc:  # noqa: BLE001 - record unexpected backend failures, do not drop rows
            last_error = f"{type(exc).__name__}: {exc}"
        if outer + 1 < max(1, max_attempts) and getattr(backend, "name", "") == "openai":
            time.sleep(min(4.0, 1.0 * (outer + 1)))
    if total_cost is None or (total_usage.get("total_tokens", 0) and total_cost == 0.0):
        est = estimate_cost_usd(getattr(backend, "model", ""), total_usage)
        if est is not None:
            total_cost = est
        elif total_usage.get("total_tokens", 0):
            cost_complete = False
    return {
        "ok": False, "response": None, "error": last_error, "usage": total_usage,
        "cost_usd": round(total_cost, 8) if total_cost is not None else None,
        "cost_complete": cost_complete, "attempts": total_attempts, "cached": False,
        "provider": getattr(backend, "name", None), "model": getattr(backend, "model", None),
        "response_excerpt": (last_response_text or "")[:1000] if last_response_text else None,
    }


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _ledger_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    usage = _zero_usage()
    cost = 0.0
    complete = True
    for e in entries:
        _add_usage(usage, e.get("usage"))
        c = e.get("cost_usd")
        if c is None:
            complete = False
        else:
            cost += float(c)
    return {
        "billed_calls": len(entries),
        "input_tokens": usage["input_tokens"],
        "cached_input_tokens": usage["cached_input_tokens"],
        "cache_write_tokens": usage["cache_write_tokens"],
        "output_tokens": usage["output_tokens"],
        "reasoning_tokens": usage["reasoning_tokens"],
        "total_tokens": usage["total_tokens"],
        "cost_usd": round(cost, 8),
        "cost_complete": complete,
    }


def _assemble_row(sub: dict[str, Any], call: dict[str, Any], *, reused_in_run: bool) -> dict[str, Any]:
    base = {
        "record_id": sub["record_id"],
        "doc_id": sub["doc_id"],
        "tier": sub["tier"],
        "lang": sub["lang"],
        "source_lang": sub["source_lang"],
        "target_lang": sub["target_lang"],
        "anchor_scope": sub["anchor_scope"],
        "op": sub["op"],
        "label_status": sub["label_status"],
        "judge_key": sub["judge_key"],
        "request_id": sub["request_id"],
        "reused_in_run": reused_in_run,
        "judged": bool(call["ok"]),
        "failure": call.get("error"),
        "judge_errors": [],
        "judge_score": None,
        "gold_scores": sub["gold_scores"],
        "gold_penalty_total": sub["gold_penalty_total"],
        "gold_error_count": sub["gold_error_count"],
        "gold_max_severity": sub["gold_max_severity"],
        "provenance": {
            "provider": call.get("provider"),
            "model": call.get("model"),
            "cached": bool(call.get("cached")),
            "attempts": int(call.get("attempts") or 0),
            "cost_usd": call.get("cost_usd"),
            "usage": call.get("usage") or _zero_usage(),
            "note": "provenance of the unique judge call for judge_key; usage/cost counted once globally",
        },
    }
    if call["ok"]:
        resp: ChatResponse = call["response"]
        parsed = resp.parsed or {}
        raw_errors = parsed.get("errors") if isinstance(parsed.get("errors"), list) else []
        errors, scores = score_judge_errors(raw_errors, sub["target_text"])
        base["judge_errors"] = errors
        base["judge_score"] = scores
    return base


def evaluate_datasets(
    dataset_dirs: list[Path],
    backend: Any,
    *,
    model: str | None = None,
    reasoning_effort: str | None = "low",
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    concurrency: int = 6,
    out_dir: Path | None = None,
    max_attempts: int = 2,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate all rows of the given datasets with a blind MQM judge and return the summary."""
    dataset_dirs = [Path(d) for d in dataset_dirs]
    system_prompt = build_judge_system_prompt()
    backend_name = str(getattr(backend, "name", type(backend).__name__))
    model_label = model or getattr(backend, "model", None)
    generated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def log(msg: str) -> None:
        if progress:
            progress(msg)

    # 1. Load all rows and build the global unique-input table (dedupe across rows/datasets).
    per_dataset_subs: dict[str, list[dict[str, Any]]] = {}
    unique_inputs: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for ddir in dataset_dirs:
        name = ddir.name
        subs = load_dataset_rows(ddir)
        per_dataset_subs[name] = subs
        total_rows += len(subs)
        for s in subs:
            key = s["judge_key"]
            if key not in unique_inputs:
                unique_inputs[key] = {
                    "key": key,
                    "request_id": s["request_id"],
                    "user_prompt": s["user_prompt"],
                    "first_dataset": name,
                    "first_record_id": s["record_id"],
                }
    log(f"[load] datasets={len(dataset_dirs)} rows={total_rows} unique_inputs={len(unique_inputs)}")

    # 2. Run all unique judge calls concurrently; append billed usage to the ledger as they finish.
    ledger_path = (out_dir / "judge_calls.jsonl") if out_dir is not None else None
    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
    calls: dict[str, dict[str, Any]] = {}
    keys = list(unique_inputs.keys())
    if keys:
        with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
            futures = {
                pool.submit(
                    _call_judge, backend, unique_inputs[k]["request_id"], system_prompt, unique_inputs[k]["user_prompt"],
                    max_output_tokens=max_output_tokens, max_attempts=max_attempts,
                ): k
                for k in keys
            }
            done = 0
            for fut in as_completed(futures):
                key = futures[fut]
                call = fut.result()
                calls[key] = call
                done += 1
                if ledger_path is not None and not call["cached"] and call.get("provider") != "replay":
                    usage = call.get("usage") or {}
                    if usage.get("total_tokens", 0) or (call.get("cost_usd") or 0) > 0 or not call["ok"]:
                        entry = {
                            "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "request_id": unique_inputs[key]["request_id"],
                            "judge_key": key,
                            "dataset": unique_inputs[key]["first_dataset"],
                            "record_id": unique_inputs[key]["first_record_id"],
                            "provider": call.get("provider"),
                            "model": call.get("model") or model_label,
                            "status": "accepted" if call["ok"] else "failed",
                            "cached": False,
                            "attempts": call.get("attempts"),
                            "usage": usage,
                            "cost_usd": call.get("cost_usd"),
                            "error": call.get("error"),
                        }
                        with ledger_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                if done % 10 == 0 or done == len(keys):
                    failed_so_far = sum(1 for c in calls.values() if not c["ok"])
                    log(f"[judge] {done}/{len(keys)} unique inputs done (failed={failed_so_far})")
    else:
        log("[judge] no unique inputs")

    # 3. Assemble per-row results.
    results_by_dataset: dict[str, list[dict[str, Any]]] = {}
    seen_rows: set[str] = set()
    for ddir in dataset_dirs:
        name = ddir.name
        rows_out: list[dict[str, Any]] = []
        for s in per_dataset_subs[name]:
            key = s["judge_key"]
            call = calls[key]
            reused = key in seen_rows
            seen_rows.add(key)
            row = _assemble_row(s, call, reused_in_run=reused)
            row["dataset"] = name
            rows_out.append(row)
        results_by_dataset[name] = rows_out

    # 4. Usage + dedupe + failures.
    usage_total = _zero_usage()
    cost_total = 0.0
    cost_complete = True
    cached_hits = 0
    accepted = 0
    failed = 0
    failures: list[dict[str, Any]] = []
    providers: set[str] = set()
    models: set[str] = set()
    for key, call in calls.items():
        ok = bool(call["ok"])
        if ok:
            accepted += 1
            if call["cached"]:
                cached_hits += 1
        else:
            failed += 1
            failures.append({
                "request_id": unique_inputs[key]["request_id"],
                "judge_key": key,
                "first_dataset": unique_inputs[key]["first_dataset"],
                "record_id": unique_inputs[key]["first_record_id"],
                "error": call.get("error"),
                "attempts": call.get("attempts"),
                "usage": call.get("usage"),
                "cost_usd": call.get("cost_usd"),
                "response_excerpt": call.get("response_excerpt"),
            })
        _add_usage(usage_total, call.get("usage"))
        if call.get("cost_usd") is None:
            if (call.get("usage") or {}).get("total_tokens", 0):
                cost_complete = False
        else:
            cost_total += float(call["cost_usd"])
        if not call.get("cost_complete", True):
            cost_complete = False
        if call.get("provider"):
            providers.add(str(call["provider"]))
        if call.get("model"):
            models.add(str(call["model"]))
    usage_summary = {
        "requests": len(calls),
        "accepted": accepted,
        "failed": failed,
        "cached_hits": cached_hits,
        "live_requests": len(calls) - cached_hits,
        "input_tokens": usage_total["input_tokens"],
        "cached_input_tokens": usage_total["cached_input_tokens"],
        "cache_write_tokens": usage_total["cache_write_tokens"],
        "output_tokens": usage_total["output_tokens"],
        "reasoning_tokens": usage_total["reasoning_tokens"],
        "total_tokens": usage_total["total_tokens"],
        "cost_usd": round(cost_total, 8),
        "cost_complete": cost_complete,
        "providers": sorted(providers),
        "models": sorted(models),
    }
    if ledger_path is not None:
        ledger_entries = _read_ledger(ledger_path)
        cumulative = _ledger_summary(ledger_entries)
    else:
        ledger_entries = []
        cumulative = None

    # 5. Per-dataset metrics.
    summary: dict[str, Any] = {
        "generated_utc": generated_utc,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "judge_system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "backend": backend_name,
        "model": model_label,
        "reasoning_effort": reasoning_effort,
        "max_output_tokens": max_output_tokens,
        "concurrency": concurrency,
        "datasets": [str(d) for d in dataset_dirs],
        "dedupe": {
            "total_rows": total_rows,
            "unique_judge_inputs": len(unique_inputs),
            "duplicate_rows_collapsed": total_rows - len(unique_inputs),
            "per_dataset": {
                name: {
                    "rows": len(per_dataset_subs[name]),
                    "unique_judge_inputs_within_dataset": len({s["judge_key"] for s in per_dataset_subs[name]}),
                    "rows_reusing_duplicate_input": sum(
                        1 for i, r in enumerate(results_by_dataset[name]) if r["reused_in_run"]
                    ),
                }
                for name in per_dataset_subs
            },
        },
        "usage": usage_summary,
        "cumulative_usage": cumulative,
        "failures": failures,
        "results": {},
    }
    scored_keys: set[str] = set()
    for ddir in dataset_dirs:
        name = ddir.name
        rows = results_by_dataset[name]
        anchored = any(r.get("anchor_scope") not in (None, "") for r in rows)
        has_langs = len({r.get("lang") for r in rows}) > 1
        ds_summary: dict[str, Any] = {
            "name": name,
            "path": str(ddir),
            "rows": len(rows),
            "judged": sum(1 for r in rows if r["judged"]),
            "failed": sum(1 for r in rows if not r["judged"]),
            "unique_judge_inputs": len({r["judge_key"] for r in rows}),
            "tiers": group_table(rows, ["tier"]),
            "ops": group_table([r for r in rows if r.get("op")], ["tier", "op"]),
            "clean_seeds": {
                tier: clean_seed_stats(rows, tier)
                for tier in CLEAN_SEED_TIERS
                if any(r.get("tier") == tier for r in rows)
            },
            "gold": gold_agreement(rows),
            "gold_by_tier": [
                {"tier": tier, **gold_agreement([r for r in rows if r.get("tier") == tier])}
                for tier in sorted({r.get("tier") for r in rows})
                if any(
                    r.get("tier") == tier and r.get("gold_scores") and r.get("label_status") in GOLD_LABEL_STATUSES
                    for r in rows
                )
            ],
            "effects": _effects_for_dataset(rows, anchored=anchored),
        }
        if has_langs:
            ds_summary["tiers_by_lang"] = group_table(rows, ["lang", "tier"])
        if anchored:
            ds_summary["tiers_by_scope"] = group_table([r for r in rows if r.get("anchor_scope")], ["tier", "anchor_scope"])
        summary["results"][name] = ds_summary
        scored_keys.update(r["judge_key"] for r in rows)

    # 6. Live vs replay comparison when both are present.
    replay_names = [n for n in summary["results"] if n.endswith("-replay")]
    live_replay: dict[str, Any] = {}
    for rname in replay_names:
        lname = rname[: -len("-replay")]
        if lname in results_by_dataset:
            live_replay[f"{lname}_vs_{rname}"] = compare_live_vs_replay(
                results_by_dataset[lname], results_by_dataset[rname]
            )
    if live_replay:
        summary["live_vs_replay"] = live_replay

    summary["limitations"] = [
        "Single judge pass per document/row (no repeated sampling or 10-run GEMBA-MQM V2 aggregation).",
        "Judge model is the same family (gpt-6-luna) as the BETTER / LLM-perturbation generator: self-preference and self-consistency bias are possible.",
        "Whole-document judging may under-detect localized errors in long documents or over-flag elsewhere; no segment alignment or sentence-level FSP loop.",
        "No human audit of judge errors or of BETTER/LLM rows; construction-gold scores are fixed by perturbation design and are not independent human MQM labels.",
        "Anchored English rows (anchor_clean/anchor_perturbed/anchor_doc_stress) are same-language reference comparisons (English source vs English variant).",
        "Judge scores are deterministic functions of reported errors (weights 25/5/1, minor fluency/punctuation 0.1) but severity/type assignment is model-judged; results use a single temperature/reasoning setting.",
        "Per-row provenance echoes the unique call shared by duplicate inputs; usage/cost in the summary counts each unique billed call once.",
    ]

    # 7. Write artifacts.
    if out_dir is not None:
        out_dir = Path(out_dir)
        results_dir = out_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in results_by_dataset.items():
            with (results_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        usage_doc = {
            "generated_utc": generated_utc,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "backend": backend_name,
            "model": model_label,
            "reasoning_effort": reasoning_effort,
            "usage": usage_summary,
            "cumulative_usage": cumulative,
            "dedupe": summary["dedupe"],
            "failures": failures,
        }
        (out_dir / "usage.json").write_text(json.dumps(usage_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# -------------------------------------------------------------------------------------------------
# Markdown rendering helpers (used for research/09-evaluation.md)
# -------------------------------------------------------------------------------------------------

def _fmt(x: Any) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.2f}" if abs(x) < 1000 else f"{x:.1f}"
    return str(x)


def markdown_tier_table(table: list[dict[str, Any]], key_fields: list[str], key_headers: list[str]) -> str:
    headers = key_headers + ["n", "judged", "mean pen.", "median pen.", "mean pen/1k", "mean RQS clip",
                             "mean errs", "flagged %", "min/maj/crit"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in table:
        keys = [_fmt(row.get(f)) for f in key_fields]
        sev = row.get("severity_mix") or {}
        cells = keys + [
            str(row.get("n")), str(row.get("judged")),
            _fmt(row.get("mean_penalty_total")), _fmt(row.get("median_penalty_total")),
            _fmt(row.get("mean_penalty_per_1k_words")), _fmt(row.get("mean_raw_quality_score_0_100_clipped")),
            _fmt(row.get("mean_error_count")), _fmt(row.get("flagged_pct")),
            f"{sev.get('minor', 0)}/{sev.get('major', 0)}/{sev.get('critical', 0)}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def markdown_effect_table(effects: dict[str, Any]) -> str:
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()

    def _add(e: Any) -> None:
        if isinstance(e, dict) and "n_pairs" in e and id(e) not in seen:
            rows.append(e)
            seen.add(id(e))

    _add(effects.get("default_vs_better"))
    _add(effects.get("default_vs_cx_mt"))
    for e in (effects.get("default_vs_worse") or {}).values():
        _add(e)
    for e in (effects.get("anchor_clean_vs_anchor_worse") or {}).values():
        _add(e)
    for e in effects.values():
        if isinstance(e, dict):
            _add(e)
    headers = ["base", "other", "pairs", "docs", "base mean", "other mean", "mean delta", "median delta",
               "better/tie/worse", "worse %"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for e in rows:
        cells = [
            str(e["base_tier"]), str(e.get("other_label") or e["other_tier"]), str(e["n_pairs"]), str(e["n_docs"]),
            _fmt(e["mean_base_penalty_total"]), _fmt(e["mean_other_penalty_total"]),
            _fmt(e["mean_delta_other_minus_base"]), _fmt(e["median_delta_other_minus_base"]),
            f"{e['wins_other_better']}/{e['ties']}/{e['losses_other_worse']}", _fmt(e["other_worse_pct"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summary_to_markdown(summary: dict[str, Any]) -> str:
    """Render compact markdown tables from the evaluation summary."""
    out: list[str] = []
    u = summary["usage"]
    out.append("```json")
    out.append(json.dumps({
        "judge_prompt_version": summary["judge_prompt_version"],
        "backend": summary["backend"], "model": summary["model"],
        "reasoning_effort": summary["reasoning_effort"], "max_output_tokens": summary["max_output_tokens"],
        "dedupe": summary["dedupe"], "usage": u, "cumulative_usage": summary.get("cumulative_usage"),
        "failures": summary["failures"],
    }, ensure_ascii=False, indent=2))
    out.append("```")
    for name, ds in summary["results"].items():
        out.append(f"\n### {name}\n")
        out.append(markdown_tier_table(ds["tiers"], ["tier"], ["tier"]))
        if ds.get("tiers_by_lang"):
            out.append("\n**By language and tier**\n")
            out.append(markdown_tier_table(ds["tiers_by_lang"], ["lang", "tier"], ["lang", "tier"]))
        if ds.get("tiers_by_scope"):
            out.append("\n**By tier and anchor scope**\n")
            out.append(markdown_tier_table(ds["tiers_by_scope"], ["tier", "anchor_scope"], ["tier", "scope"]))
        if ds.get("ops"):
            out.append("\n**By operation**\n")
            out.append(markdown_tier_table(ds["ops"], ["tier", "op"], ["tier", "op"]))
        if ds.get("clean_seeds"):
            out.append("\n**Clean seeds (false-positive check)**\n")
            lines = ["| tier | n | flagged | FPR % | mean pen. | median pen. | mean errs |", "|---|---:|---:|---:|---:|---:|---:|"]
            for tier, st in ds["clean_seeds"].items():
                lines.append(
                    f"| {tier} | {st.get('n')} | {st.get('flagged', 0)} | {_fmt(st.get('false_positive_rate_pct'))} | "
                    f"{_fmt(st.get('mean_penalty_total'))} | {_fmt(st.get('median_penalty_total'))} | {_fmt(st.get('mean_error_count'))} |"
                )
            out.append("\n".join(lines))
        g = ds.get("gold") or {}
        out.append("\n**Judge vs construction gold**\n")
        glines = ["| scope | gold rows | flagged | detection % | Spearman | mean gold | mean judge | delta | ratio | judge/gold errs | sev exact % | sev ±1 % |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
        if g.get("n_gold_error"):
            glines.append(
                f"| all | {g['n_gold_error']} | {g['n_flagged']} | {_fmt(g['detection_rate_pct'])} | {_fmt(g['spearman_penalty'])} | "
                f"{_fmt(g['mean_gold_penalty_total'])} | {_fmt(g['mean_judge_penalty_total'])} | {_fmt(g['mean_delta_judge_minus_gold'])} | "
                f"{_fmt(g['ratio_judge_over_gold_mean'])} | {_fmt(g['mean_judge_error_count'])}/{_fmt(g['mean_gold_error_count'])} | "
                f"{_fmt(g['severity_exact_agreement_pct'])} | {_fmt(g['severity_within_one_level_pct'])} |"
            )
        for t in ds.get("gold_by_tier") or []:
            if not t.get("n_gold_error"):
                continue
            glines.append(
                f"| {t['tier']} | {t['n_gold_error']} | {t['n_flagged']} | {_fmt(t['detection_rate_pct'])} | {_fmt(t['spearman_penalty'])} | "
                f"{_fmt(t['mean_gold_penalty_total'])} | {_fmt(t['mean_judge_penalty_total'])} | {_fmt(t['mean_delta_judge_minus_gold'])} | "
                f"{_fmt(t['ratio_judge_over_gold_mean'])} | {_fmt(t['mean_judge_error_count'])}/{_fmt(t['mean_gold_error_count'])} | "
                f"{_fmt(t['severity_exact_agreement_pct'])} | {_fmt(t['severity_within_one_level_pct'])} |"
            )
        out.append("\n".join(glines))
        eff = ds.get("effects") or {}
        if eff:
            out.append("\n**Paired effects (delta = other - base; negative = other judged better)**\n")
            out.append(markdown_effect_table(eff))
            for lang, leff in (eff.get("by_lang") or {}).items():
                out.append(f"\n**Paired effects — {lang}**\n")
                out.append(markdown_effect_table(leff))
    lvr = summary.get("live_vs_replay") or {}
    for comp_name, comp in lvr.items():
        out.append(f"\n### {comp_name}\n")
        lines = ["| tier | live n | replay n | matched | identical input key | identical penalty | mean live | mean replay | mean delta (replay-live) | only live | only replay |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t in comp["tiers"]:
            lines.append(
                f"| {t['tier']} | {t['live_n']} | {t['replay_n']} | {t['matched']} | {t['identical_judge_key']} | {t['identical_penalty_total']} | "
                f"{_fmt(t['mean_live_penalty_total'])} | {_fmt(t['mean_replay_penalty_total'])} | {_fmt(t['mean_delta_replay_minus_live'])} | "
                f"{t['only_live']} | {t['only_replay']} |"
            )
        out.append("\n".join(lines))
        out.append("\n**BETTER per document (live vs replay)**\n")
        lines = ["| record_id | live pen. | replay pen. | delta (replay-live) | live errs | replay errs | identical input key |",
                 "|---|---:|---:|---:|---:|---:|---|"]
        for p in comp["better_per_doc"]:
            lines.append(
                f"| {p['record_id']} | {p['live_penalty_total']} | {p['replay_penalty_total']} | {_fmt(p['delta_replay_minus_live'])} | "
                f"{p['live_errors']} | {p['replay_errors']} | {p['identical_judge_key']} |"
            )
        out.append("\n".join(lines))
        lp = comp["llm_perturbed"]
        out.append(
            f"\nLLM-perturbed matched (doc,op): {lp['matched_doc_op']} (identical judge input: {lp['identical_judge_key']}, "
            f"mean delta replay-live: {_fmt(lp['mean_delta_replay_minus_live'])}); only live: {lp['only_live']}; "
            f"only replay: {lp['only_replay']}."
        )
    return "\n".join(out)
