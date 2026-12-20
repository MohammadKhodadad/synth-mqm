"""Blind same-language MQM-judge evaluation of RTT negative types.

For every generated ``rtt_perturbed`` candidate row, this evaluator judges

* SOURCE = ``annotations.rtt.source_sentence`` (clean source sentence)
* TARGET = ``annotations.rtt.back_translated_sentence`` (round-trip result)

with the unchanged blind ``judge-v1`` prompts and ``source_lang == target_lang == row.lang``.
Prompts contain only language names + SOURCE/TARGET text (no dataset metadata, RTT type, hops,
pivot chain, record id or labels). Judge inputs are deduplicated by ``judge_input_key`` and cached
under ``data/cache/judge`` via the shared ``OpenAIJSONBackend`` / ``ReplayBackend``; usage/cost is
accounted once per unique judge input and billed live calls are appended to ``judge_calls.jsonl``.

All RTT rows remain pending audit (`rtt_generated_pending_audit`) and carry no typed MQM gold
labels/scores; this evaluator's judge-score breakdowns are an LLM-judge proxy for comparing RTT
types, NOT human gold. Budget and consecutive-failure guards stop new submissions honestly.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .evaluate import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    JUDGE_PROMPT_VERSION,
    JUDGE_SCHEMA_NAME,
    _ledger_summary,
    _mean,
    _median,
    _read_ledger,
    _zero_usage,
    build_judge_system_prompt,
    build_judge_user_prompt,
    judge_input_key,
    judge_request_id,
)
from .evaluate_triplets import _assemble_sub, run_judge_inputs

SCORING_WEIGHTS = {
    "critical": 25.0, "major": 5.0, "minor": 1.0, "minor_fluency_punctuation": 0.1, "neutral": 0.0,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_rtt_dataset(dataset_dir: Path) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    candidates_path = dataset_dir / "candidates.jsonl"
    if not manifest_path.exists() or not candidates_path.exists():
        raise ValueError(f"not a triplet dataset folder (manifest.json/candidates.jsonl missing): {dataset_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_type") not in (None, "triplets"):
        raise ValueError(
            f"{dataset_dir}: manifest.dataset_type is {manifest.get('dataset_type')!r}, expected 'triplets'"
        )
    rows = _read_jsonl(candidates_path)
    rtt_rows = [
        r for r in rows
        if r.get("candidate_kind") == "rtt_perturbed" or r.get("group") == "negative_rtt"
    ]
    return {"dataset_dir": dataset_dir, "manifest": manifest, "rtt_rows": rtt_rows}


def prepare_rtt_type_evaluation(data: dict[str, Any]) -> dict[str, Any]:
    """Build deduplicated blind judge inputs for every generated RTT row (legacy = 1 segment)."""
    entries: list[dict[str, Any]] = []
    unique: dict[str, dict[str, Any]] = {}
    total_occ = 0
    total_segments = 0
    rows_with_segments = 0
    legacy_rows = 0
    max_segments = 0
    for row in data["rtt_rows"]:
        ann = row.get("annotations") if isinstance(row.get("annotations"), dict) else {}
        blk = ann.get("rtt") if isinstance(ann.get("rtt"), dict) else None
        if not isinstance(blk, dict):
            raise ValueError(f"RTT row {row.get('record_id')!r} missing annotations.rtt")
        lang = str(row.get("lang"))
        row_id = str(row.get("record_id"))
        is_selection = isinstance(blk.get("segments"), list) and bool(blk.get("segments"))
        if is_selection:
            raw_segments = list(blk["segments"])
            rows_with_segments += 1
        else:
            raw_segments = [{
                "segment_index": 0,
                "source_sentence": blk.get("source_sentence"),
                "back_translated_sentence": blk.get("back_translated_sentence"),
            }]
            legacy_rows += 1
        seg_entries: list[dict[str, Any]] = []
        for s_i, raw_seg in enumerate(raw_segments):
            if not isinstance(raw_seg, dict):
                raise ValueError(f"RTT row {row_id!r} segment[{s_i}] invalid")
            src = raw_seg.get("source_sentence")
            tgt = raw_seg.get("back_translated_sentence")
            if not isinstance(src, str) or not src or not isinstance(tgt, str) or not tgt:
                if is_selection:
                    raise ValueError(
                        f"RTT row {row_id!r} segment[{s_i}] missing source_sentence/back_translated_sentence"
                    )
                raise ValueError(f"RTT row {row_id!r} missing source_sentence/back_translated_sentence")
            seg_idx = int(raw_seg.get("segment_index", s_i)) if is_selection else 0
            occurrence_id = f"{row_id}#seg{seg_idx}" if is_selection else row_id
            key = judge_input_key(lang, lang, src, tgt)
            rid = judge_request_id(key)
            prompt = build_judge_user_prompt(src, tgt, lang, lang)
            entry = unique.get(key)
            if entry is None:
                entry = {
                    "key": key, "request_id": rid, "user_prompt": prompt,
                    "source_lang": lang, "target_lang": lang, "target_text": tgt,
                    "source_chars": len(src), "target_chars": len(tgt), "kind": "rtt_type",
                    "first_occurrence_id": occurrence_id,
                    "occurrences": 0, "occurrence_ids": [],
                }
                unique[key] = entry
            entry["occurrences"] += 1
            entry["occurrence_ids"].append(occurrence_id)
            total_occ += 1
            total_segments += 1
            sub = {
                "kind": "rtt_type", "occurrence_id": occurrence_id,
                "judge_key": key, "request_id": rid,
                "source_lang": lang, "target_lang": lang,
            }
            seg_entries.append({
                "segment_index": int(seg_idx),
                "source_sentence": src,
                "back_translated_sentence": tgt,
                "raw_segment": raw_seg,
                "sub": sub,
            })
        max_segments = max(max_segments, len(seg_entries))
        entries.append({
            "row": row, "rtt_blk": blk, "is_selection": is_selection,
            "segment_entries": seg_entries,
            "sub": seg_entries[0]["sub"],
        })
    total_prompt_chars = sum(len(u["user_prompt"]) for u in unique.values())
    inputs_meta = {
        "rtt_rows": len(data["rtt_rows"]),
        "total_occurrences": total_occ,
        "unique_judge_inputs": len(unique),
        "duplicates_collapsed": total_occ - len(unique),
        "total_segments": total_segments,
        "rows_with_segments": rows_with_segments,
        "legacy_rows": legacy_rows,
        "max_segments_per_row": max_segments,
        "prompt_char_total_unique": total_prompt_chars,
        "prompt_char_max_unique": max((len(u["user_prompt"]) for u in unique.values()), default=0),
        "blind": True,
        "blind_note": (
            "same-language judge prompts use build_judge_user_prompt (language names + "
            "SOURCE=source_sentence / TARGET=back_translated_sentence only); no record id, RTT type, "
            "hops, pivot chain, label status or dataset metadata is passed to the judge."
        ),
    }
    return {
        "entries": entries, "unique_inputs": unique, "inputs_meta": inputs_meta,
        "manifest": data["manifest"], "dataset_dir": data["dataset_dir"],
    }


def _row_breakdown(errors: list[dict[str, Any]], scores: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(scores, dict):
        return {
            "penalty_total": None, "error_count": None, "flagged": None,
            "any_major_critical": None, "any_accuracy_terminology": None,
            "major_plus_accuracy_terminology": None, "fluency_only": None, "clean": None,
            "penalty_accuracy": None, "penalty_terminology": None, "penalty_fluency": None,
            "penalty_style": None, "penalty_meaning": None,
        }
    cat_pen = Counter()
    for e in errors:
        if isinstance(e, dict):
            cat_pen[str(e.get("category") or "")] += float(e.get("weight") or 0.0)
    err_list = [e for e in errors if isinstance(e, dict)]
    meaning = [e for e in err_list if e.get("category") in ("accuracy", "terminology")]
    major_critical = [e for e in err_list if e.get("severity") in ("major", "critical")]
    major_meaning = [
        e for e in meaning if e.get("severity") in ("major", "critical")
    ]
    cnt = int(scores.get("error_count", len(err_list)))
    return {
        "penalty_total": float(scores.get("penalty_total", 0.0)),
        "error_count": cnt,
        "flagged": cnt >= 1,
        "any_major_critical": bool(major_critical),
        "any_accuracy_terminology": bool(meaning),
        "major_plus_accuracy_terminology": bool(major_meaning),
        "fluency_only": bool(err_list) and all(e.get("category") == "fluency" for e in err_list),
        "clean": cnt == 0,
        "penalty_accuracy": round(cat_pen.get("accuracy", 0.0), 4),
        "penalty_terminology": round(cat_pen.get("terminology", 0.0), 4),
        "penalty_fluency": round(cat_pen.get("fluency", 0.0), 4),
        "penalty_style": round(cat_pen.get("style", 0.0), 4),
        "penalty_meaning": round(cat_pen.get("accuracy", 0.0) + cat_pen.get("terminology", 0.0), 4),
    }


def summarize_rtt_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate judge-proxy flags/penalties over RTT rows (pending audit, not human gold)."""
    n = len(rows)
    judged = [r for r in rows if r.get("judged") and isinstance(r.get("penalty_total"), (int, float))]
    nj = len(judged)
    if nj == 0:
        return {
            "n": n, "judged": 0, "failed": n,
            "mean_penalty_total": None, "median_penalty_total": None,
            "mean_error_count": None,
            "flagged": 0, "flagged_pct": None,
            "any_major_critical": 0, "any_major_critical_pct": None,
            "any_accuracy_terminology": 0, "any_accuracy_terminology_pct": None,
            "major_plus_accuracy_terminology": 0, "major_plus_accuracy_terminology_pct": None,
            "fluency_only": 0, "fluency_only_pct": None,
            "clean": 0, "clean_pct": None,
            "mean_meaning_error_rate_pct": None,
            "mean_accuracy_penalty": None, "mean_terminology_penalty": None,
            "mean_fluency_penalty": None, "mean_style_penalty": None, "mean_meaning_penalty": None,
        }
    penalties = [float(r["penalty_total"]) for r in judged]
    err_counts = [int(r.get("error_count") or 0) for r in judged]

    def _pct(field: str) -> float:
        return round(100.0 * sum(1 for r in judged if r.get(field)) / nj, 2)

    def _mean_field(field: str) -> float | None:
        return _mean([float(r.get(field) or 0.0) for r in judged])

    return {
        "n": n, "judged": nj, "failed": n - nj,
        "mean_penalty_total": _mean(penalties),
        "median_penalty_total": _median(penalties),
        "mean_error_count": _mean([float(x) for x in err_counts]),
        "flagged": sum(1 for r in judged if r.get("flagged")),
        "flagged_pct": _pct("flagged"),
        "any_major_critical": sum(1 for r in judged if r.get("any_major_critical")),
        "any_major_critical_pct": _pct("any_major_critical"),
        "any_accuracy_terminology": sum(1 for r in judged if r.get("any_accuracy_terminology")),
        "any_accuracy_terminology_pct": _pct("any_accuracy_terminology"),
        "major_plus_accuracy_terminology": sum(
            1 for r in judged if r.get("major_plus_accuracy_terminology")
        ),
        "major_plus_accuracy_terminology_pct": _pct("major_plus_accuracy_terminology"),
        "fluency_only": sum(1 for r in judged if r.get("fluency_only")),
        "fluency_only_pct": _pct("fluency_only"),
        "clean": sum(1 for r in judged if r.get("clean")),
        "clean_pct": _pct("clean"),
        "mean_meaning_error_rate_pct": _pct("any_accuracy_terminology"),
        "mean_accuracy_penalty": _mean_field("penalty_accuracy"),
        "mean_terminology_penalty": _mean_field("penalty_terminology"),
        "mean_fluency_penalty": _mean_field("penalty_fluency"),
        "mean_style_penalty": _mean_field("penalty_style"),
        "mean_meaning_penalty": _mean_field("penalty_meaning"),
    }


def group_rtt_rows(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(f) for f in fields)].append(r)

    def _sort_key(k: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple("" if x is None else str(x) for x in k)

    out: list[dict[str, Any]] = []
    for key in sorted(groups, key=_sort_key):
        entry: dict[str, Any] = {f: v for f, v in zip(fields, key, strict=True)}
        entry.update(summarize_rtt_rows(groups[key]))
        out.append(entry)
    return out


def _ranking(
    table: list[dict[str, Any]], metric: str, label_fields: list[str],
    *, ascending: bool = True, min_judged: int = 1,
) -> list[dict[str, Any]]:
    rows = [
        r for r in table
        if isinstance(r.get(metric), (int, float)) and isinstance(r.get("judged"), int)
        and r["judged"] >= min_judged
    ]
    rows.sort(key=lambda r: (float(r[metric]), -int(r["judged"]), str(r)))
    out = []
    for i, r in enumerate(rows, 1):
        out.append({
            "rank": i, **{f: r.get(f) for f in label_fields},
            "n": r.get("n"), "judged": r.get("judged"), metric: r.get(metric),
        })
    return out


def build_rtt_type_rankings(summary: dict[str, Any]) -> dict[str, Any]:
    by_type = summary.get("by_rtt_type") or []
    by_type_hops = summary.get("by_rtt_type_x_hops") or []
    by_density = summary.get("by_density_tier") or []
    by_segment_count = summary.get("by_segment_count") or []
    by_type_density = summary.get("by_rtt_type_x_density_tier") or []
    return {
        "note": (
            "Exploratory ranking of pending-audit RTT negative rows by blind LLM-judge proxy metrics "
            "(judge-v1 gpt-6-luna); lower mean penalty / lower meaning-error rate = less degradation. "
            "These are NOT human gold labels and all RTT rows remain pending independent audit."
        ),
        "by_rtt_type_mean_penalty_asc": _ranking(
            by_type, "mean_penalty_total", ["rtt_type"], ascending=True,
        ),
        "by_rtt_type_meaning_error_rate_asc": _ranking(
            by_type, "any_accuracy_terminology_pct", ["rtt_type"], ascending=True,
        ),
        "by_rtt_type_x_hops_mean_penalty_asc": _ranking(
            by_type_hops, "mean_penalty_total", ["rtt_type", "hops"], ascending=True,
        ),
        "by_rtt_type_x_hops_meaning_error_rate_asc": _ranking(
            by_type_hops, "any_accuracy_terminology_pct", ["rtt_type", "hops"], ascending=True,
        ),
        "by_density_tier_mean_penalty_asc": _ranking(
            by_density, "mean_penalty_total", ["density_tier"], ascending=True,
        ),
        "by_density_tier_meaning_error_rate_asc": _ranking(
            by_density, "any_accuracy_terminology_pct", ["density_tier"], ascending=True,
        ),
        "by_segment_count_mean_penalty_asc": _ranking(
            by_segment_count, "mean_penalty_total", ["segment_count"], ascending=True,
        ),
        "by_segment_count_meaning_error_rate_asc": _ranking(
            by_segment_count, "any_accuracy_terminology_pct", ["segment_count"], ascending=True,
        ),
        "by_rtt_type_x_density_tier_mean_penalty_asc": _ranking(
            by_type_density, "mean_penalty_total", ["rtt_type", "density_tier"], ascending=True,
        ),
        "by_rtt_type_x_density_tier_meaning_error_rate_asc": _ranking(
            by_type_density, "any_accuracy_terminology_pct", ["rtt_type", "density_tier"], ascending=True,
        ),
    }


def _usage_from_calls(
    calls: dict[str, dict[str, Any]], unique_inputs: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    usage_total = _zero_usage()
    cost_total = 0.0
    cost_complete = True
    cached_hits = 0
    accepted = 0
    failed = 0
    failures: list[dict[str, Any]] = []
    providers: set[str] = set()
    models: set[str] = set()
    failure_kinds: Counter = Counter()
    for key, call in calls.items():
        u = unique_inputs[key]
        ok = bool(call.get("ok"))
        if ok:
            accepted += 1
            if call.get("cached"):
                cached_hits += 1
        else:
            failed += 1
            failure_kinds[str(call.get("error") or "unknown")[:120]] += 1
            failures.append({
                "request_id": u["request_id"], "judge_key": key, "kind": u["kind"],
                "source_lang": u["source_lang"], "target_lang": u["target_lang"],
                "first_occurrence_id": u["first_occurrence_id"],
                "error": call.get("error"), "attempts": call.get("attempts"),
                "usage": call.get("usage") or _zero_usage(), "cost_usd": call.get("cost_usd"),
                "response_excerpt": call.get("response_excerpt"), "stopped": bool(call.get("stopped")),
            })
        for field in (
            "input_tokens", "cached_input_tokens", "cache_write_tokens",
            "output_tokens", "reasoning_tokens", "total_tokens",
        ):
            usage_total[field] += int((call.get("usage") or {}).get(field, 0) or 0)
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
        "requests": len(calls), "accepted": accepted, "failed": failed,
        "cached_hits": cached_hits, "live_requests": len(calls) - cached_hits,
        "input_tokens": usage_total["input_tokens"],
        "cached_input_tokens": usage_total["cached_input_tokens"],
        "cache_write_tokens": usage_total["cache_write_tokens"],
        "output_tokens": usage_total["output_tokens"],
        "reasoning_tokens": usage_total["reasoning_tokens"],
        "total_tokens": usage_total["total_tokens"],
        "cost_usd": round(cost_total, 8), "cost_complete": cost_complete,
        "providers": sorted(providers), "models": sorted(models),
    }
    return usage_summary, failures, dict(failure_kinds)


def evaluate_rtt_type_dataset(
    dataset_dir: Path,
    backend: Any,
    *,
    model: str | None = None,
    reasoning_effort: str | None = "low",
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    concurrency: int = 6,
    out_dir: Path | None = None,
    max_attempts: int = 2,
    max_cost_usd: float | None = 0.5,
    max_consecutive_failures: int | None = 5,
    cache_dir: Path | str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Judge every generated RTT row with the unchanged blind same-language judge-v1 prompts."""
    dataset_dir = Path(dataset_dir)
    data = load_rtt_dataset(dataset_dir)
    prep = prepare_rtt_type_evaluation(data)
    unique_inputs = prep["unique_inputs"]
    system_prompt = build_judge_system_prompt()
    system_prompt_sha = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    backend_name = str(getattr(backend, "name", type(backend).__name__))
    model_label = model or getattr(backend, "model", None)
    generated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def log(msg: str) -> None:
        if progress:
            progress(msg)

    ledger_path = (Path(out_dir) / "judge_calls.jsonl") if out_dir is not None else None
    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.touch(exist_ok=True)
    log(
        f"[rtt-eval] rows={len(prep['entries'])} unique_inputs={len(unique_inputs)} "
        f"duplicates_collapsed={prep['inputs_meta']['duplicates_collapsed']}"
    )
    calls, budget = run_judge_inputs(
        unique_inputs, backend, system_prompt=system_prompt,
        max_output_tokens=max_output_tokens, concurrency=concurrency,
        ledger_path=ledger_path, max_attempts=max_attempts,
        max_cost_usd=max_cost_usd, max_consecutive_failures=max_consecutive_failures,
        progress=progress,
    )

    result_rows: list[dict[str, Any]] = []
    all_segment_rows: list[dict[str, Any]] = []
    for entry in prep["entries"]:
        row = entry["row"]
        blk = entry["rtt_blk"]
        chain = blk.get("pivot_chain")
        if not isinstance(chain, list):
            chain = [blk.get("pivot")] if blk.get("pivot") else []
        segment_results: list[dict[str, Any]] = []
        for seg_entry in entry["segment_entries"]:
            sub = seg_entry["sub"]
            key = sub["judge_key"]
            call = calls[key]
            assembled = _assemble_sub(sub, call, unique_inputs)
            score = assembled["judge_score"]
            errors = assembled["judge_errors"] if assembled["judged"] else []
            breakdown = _row_breakdown(errors, score) if assembled["judged"] else _row_breakdown([], None)
            raw_seg = seg_entry.get("raw_segment") or {}
            seg_result = {
                "segment_index": int(seg_entry["segment_index"]),
                "source_sentence": seg_entry["source_sentence"],
                "back_translated_sentence": seg_entry["back_translated_sentence"],
                "segment_start": raw_seg.get("segment_start"),
                "segment_end": raw_seg.get("segment_end"),
                "paragraph_index": raw_seg.get("paragraph_index"),
                "attempt": raw_seg.get("attempt"),
                "source_chars": len(seg_entry["source_sentence"]),
                "target_chars": len(seg_entry["back_translated_sentence"]),
                "judge_key": key, "request_id": assembled["request_id"],
                "judged": bool(assembled["judged"]),
                "failure": assembled.get("failure"), "stopped": bool(assembled.get("stopped")),
                "judge_score": score, "judge_errors": errors,
                **breakdown,
                "provenance": assembled["provenance"],
            }
            segment_results.append(seg_result)
            all_segment_rows.append({
                "record_id": str(row.get("record_id")),
                "doc_id": row.get("doc_id"), "anchor_id": row.get("anchor_id"),
                "lang": str(row.get("lang")), "base_tier": row.get("base_tier"),
                "rtt_type": blk.get("rtt_type"), "hops": blk.get("hops"),
                "density_tier": blk.get("density_tier"),
                "selection_plan_id": blk.get("selection_plan_id"),
                "segment_count": len(entry["segment_entries"]),
                **seg_result,
            })
        is_selection = bool(entry.get("is_selection"))
        density_tier = blk.get("density_tier")
        selection_plan_id = blk.get("selection_plan_id")
        seg_count = len(segment_results)
        if not is_selection:
            seg_res = segment_results[0]
            result_rows.append({
                "record_id": str(row.get("record_id")),
                "doc_id": row.get("doc_id"), "anchor_id": row.get("anchor_id"),
                "rtt_type": blk.get("rtt_type"),
                "hops": blk.get("hops"),
                "pivot_chain": chain,
                "pivot": blk.get("pivot") or (chain[0] if chain else None),
                "hop_directions": blk.get("hop_directions"),
                "hop_outputs": blk.get("hop_outputs"),
                "lang": str(row.get("lang")),
                "base_tier": row.get("base_tier"),
                "base_record_id": row.get("base_record_id"),
                "label_status": (row.get("annotations") or {}).get("label_status"),
                "pending_audit": True,
                "source_sentence": blk.get("source_sentence"),
                "back_translated_sentence": blk.get("back_translated_sentence"),
                "judge_key": seg_res["judge_key"], "request_id": seg_res["request_id"],
                "judged": seg_res["judged"],
                "failure": seg_res.get("failure"), "stopped": seg_res["stopped"],
                "judge_score": seg_res["judge_score"], "judge_errors": seg_res["judge_errors"],
                **{k: v for k, v in seg_res.items() if k in (
                    "penalty_total", "error_count", "flagged", "any_major_critical",
                    "any_accuracy_terminology", "major_plus_accuracy_terminology",
                    "fluency_only", "clean", "penalty_accuracy", "penalty_terminology",
                    "penalty_fluency", "penalty_style", "penalty_meaning",
                )},
                "density_tier": density_tier,
                "selection_plan_id": selection_plan_id,
                "target_sentences": blk.get("target_sentences"),
                "segment_count": seg_count,
                "segments": segment_results,
                "provenance": seg_res["provenance"],
            })
            continue
        all_judged = bool(segment_results) and all(s["judged"] for s in segment_results)
        seg_scores = [s["judge_score"] for s in segment_results if s.get("judged") and isinstance(s.get("judge_score"), dict)]
        combined_errors = [e for s in segment_results for e in (s.get("judge_errors") or [])] if all_judged else []
        combined_score: dict[str, Any] | None = None
        if all_judged:
            total_pen = round(sum(float(sc.get("penalty_total", 0.0)) for sc in seg_scores), 4)
            total_err = sum(int(sc.get("error_count", 0)) for sc in seg_scores)
            total_words = sum(int(sc.get("words", 0) or 0) for sc in seg_scores)
            combined_score = {
                "error_count": total_err,
                "penalty_total": total_pen,
                "wmt_mqm_like_score": round(-total_pen, 4),
                "penalty_per_1k_words": round(total_pen / max(total_words, 1) * 1000.0, 3),
                "words": total_words,
            }
        breakdown = _row_breakdown(combined_errors, combined_score) if all_judged else _row_breakdown([], None)
        failure = next((s.get("failure") for s in segment_results if s.get("failure")), None)
        result_rows.append({
            "record_id": str(row.get("record_id")),
            "doc_id": row.get("doc_id"), "anchor_id": row.get("anchor_id"),
            "rtt_type": blk.get("rtt_type"),
            "hops": blk.get("hops"),
            "pivot_chain": chain,
            "pivot": blk.get("pivot") or (chain[0] if chain else None),
            "hop_directions": blk.get("hop_directions"),
            "hop_outputs": blk.get("hop_outputs"),
            "lang": str(row.get("lang")),
            "base_tier": row.get("base_tier"),
            "base_record_id": row.get("base_record_id"),
            "label_status": (row.get("annotations") or {}).get("label_status"),
            "pending_audit": True,
            "source_sentence": blk.get("source_sentence"),
            "back_translated_sentence": blk.get("back_translated_sentence"),
            "judge_key": None, "request_id": None,
            "segment_judge_keys": [s["judge_key"] for s in segment_results],
            "judged": all_judged,
            "failure": failure, "stopped": any(s["stopped"] for s in segment_results),
            "judge_score": combined_score if all_judged else None,
            "judge_errors": combined_errors if all_judged else [],
            **breakdown,
            "density_tier": density_tier,
            "selection_plan_id": selection_plan_id,
            "target_sentences": blk.get("target_sentences"),
            "segment_count": seg_count,
            "segments": segment_results,
            "provenance": None,
        })

    usage_summary, failures, failure_kinds = _usage_from_calls(calls, unique_inputs)
    budget["live_cost_usd"] = round(float(budget.get("live_cost_usd") or 0.0), 8)
    budget["failure_kinds"] = failure_kinds
    cumulative = None
    if ledger_path is not None:
        cumulative = _ledger_summary(_read_ledger(ledger_path))
    overall = summarize_rtt_rows(result_rows)
    by_type = group_rtt_rows(result_rows, ["rtt_type"])
    by_hops = group_rtt_rows(result_rows, ["hops"])
    by_type_hops = group_rtt_rows(result_rows, ["rtt_type", "hops"])
    by_pivot = group_rtt_rows(result_rows, ["pivot"])
    by_lang = group_rtt_rows(result_rows, ["lang"])
    by_base_tier = group_rtt_rows(result_rows, ["base_tier"])
    by_density_tier = group_rtt_rows(result_rows, ["density_tier"])
    by_segment_count = group_rtt_rows(result_rows, ["segment_count"])
    by_type_density_tier = group_rtt_rows(result_rows, ["rtt_type", "density_tier"])
    segments_summary = {
        "segment_occurrences": len(all_segment_rows),
        "overall": summarize_rtt_rows(all_segment_rows),
        "by_rtt_type": group_rtt_rows(all_segment_rows, ["rtt_type"]),
        "by_density_tier": group_rtt_rows(all_segment_rows, ["density_tier"]),
        "by_segment_count": group_rtt_rows(all_segment_rows, ["segment_count"]),
        "by_lang": group_rtt_rows(all_segment_rows, ["lang"]),
    }
    summary: dict[str, Any] = {
        "generated_utc": generated_utc,
        "dataset": dataset_dir.name, "dataset_dir": str(dataset_dir), "dataset_type": "triplets",
        "evaluation_scope": "all_generated_rtt_rows",
        "judge_prompt_version": JUDGE_PROMPT_VERSION, "judge_schema_name": JUDGE_SCHEMA_NAME,
        "judge_system_prompt_sha256": system_prompt_sha,
        "blind": True, "blind_note": prep["inputs_meta"]["blind_note"],
        "backend": backend_name, "model": model_label, "reasoning_effort": reasoning_effort,
        "max_output_tokens": max_output_tokens, "concurrency": concurrency, "max_attempts": max_attempts,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "out_dir": str(out_dir) if out_dir is not None else None,
        "scoring": {
            "weights": SCORING_WEIGHTS,
            "words": "CJK-aware word_count (whitespace tokens; CJK characters counted individually)",
            "score_source": "derived from judge errors by evaluate.score_judge_errors/scoring.score_errors; "
                            "model scores are never trusted",
            "flag_definitions": {
                "flagged": "judge error_count >= 1",
                "any_major_critical": "any judge error severity in {major, critical}",
                "any_accuracy_terminology": "any judge error category in {accuracy, terminology}",
                "major_plus_accuracy_terminology": "any accuracy/terminology error with severity major/critical",
                "fluency_only": "flagged and all judge errors category == fluency",
                "clean": "judge error_count == 0",
                "meaning_error_rate": "share of judged rows with any accuracy/terminology error",
                "ranking_direction": "ascending mean penalty / meaning-error rate = less degradation "
                                     "(exploratory LLM-judge proxy, NOT human gold)",
            },
        },
        "inputs": prep["inputs_meta"],
        "usage": usage_summary, "cumulative_usage": cumulative, "budget": budget,
        "failures": failures,
        "overall": overall,
        "by_rtt_type": by_type,
        "by_hops": by_hops,
        "by_rtt_type_x_hops": by_type_hops,
        "by_pivot": by_pivot,
        "by_lang": by_lang,
        "by_base_tier": by_base_tier,
        "density_tier": {
            "note": "Row-level breakdowns in multi-segment selection mode aggregate penalties/errors over a row's "
                    "distinct-paragraph segments; legacy single-sentence rows are treated as one segment.",
        },
        "by_density_tier": by_density_tier,
        "by_segment_count": by_segment_count,
        "by_rtt_type_x_density_tier": by_type_density_tier,
        "segments": segments_summary,
        "pending_audit_note": (
            "All evaluated RTT rows carry label_status=rtt_generated_pending_audit with errors=[] and "
            "scores=null (no typed MQM gold labels/scores). Judge scores/breakdowns are a blind LLM-judge "
            "proxy (judge-v1) for comparing RTT types, NOT human gold; never report them as gold MQM scores. "
            "Argos composite directions (non-English pairs) relay through installed a->en + en->b packs "
            "and are recorded as deterministic composite model descriptors."
        ),
        "limitations": [
            "Single blind LLM-judge pass (judge-v1, gpt-6-luna) per unique sentence pair; no human audit.",
            "RTT rows remain pending-audit negatives (no typed gold labels/scores); judge proxy metrics are "
            "sampled from the same model family used for other pipeline tiers and should not be read as gold MQM.",
            "Same-language judge input (SOURCE=source sentence, TARGET=back-translated sentence) compares a "
            "short sentence pair; judge calibration may differ from long-document translation judging.",
            "Rows sharing an identical (lang, source_sentence, back_translated_sentence) judge input are "
            "deduplicated and share one judge call; usage/cost is counted once per unique judge input.",
            "Non-English Argos directions are composite translations via English packs (a->en + en->b), not "
            "direct bilingual models; model_versions descriptors record both composite legs.",
            "Honest shortfalls remain where strict ratio/word-length/script filters rejected every eligible "
            "sentence; no thresholds were loosened.",
            "Multi-segment selection rows are judged segment by segment with the same blind judge-v1 prompt; "
            "row-level penalties/errors are sums over segments and flags are any-segment, which ignores "
            "cross-sentence context/discourse effects.",
        ],
    }
    summary["rankings"] = build_rtt_type_rankings(summary)

    if out_dir is not None:
        out_dir = Path(out_dir)
        results_dir = out_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        with (results_dir / "rtt_rows.jsonl").open("w", encoding="utf-8") as fh:
            for r in result_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        usage_doc = {
            "generated_utc": generated_utc, "dataset": dataset_dir.name,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "judge_system_prompt_sha256": system_prompt_sha,
            "backend": backend_name, "model": model_label, "reasoning_effort": reasoning_effort,
            "usage": usage_summary, "cumulative_usage": cumulative, "budget": budget,
            "inputs": prep["inputs_meta"], "failures": failures,
        }
        (out_dir / "usage.json").write_text(
            json.dumps(usage_doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "summary_tables.md").write_text(rtt_type_summary_to_markdown(summary), encoding="utf-8")
        if ledger_path is not None:
            ledger_path.touch(exist_ok=True)
    return summary


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 10000 else f"{v:.2f}"
    return str(v)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def _cell(x: Any) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    out = ["| " + " | ".join(_cell(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_cell(c) for c in r) + " |")
    return "\n".join(out)


RTT_METRIC_COLS: list[tuple[str, str]] = [
    ("n", "n"), ("judged", "judged"), ("failed", "failed"),
    ("mean_penalty_total", "mean_penalty"), ("median_penalty_total", "median_penalty"),
    ("mean_error_count", "mean_errs"), ("flagged_pct", "flagged%"),
    ("any_major_critical_pct", "major+%"),
    ("any_accuracy_terminology_pct", "meaning%"),
    ("major_plus_accuracy_terminology_pct", "major+meaning%"),
    ("fluency_only_pct", "fluency_only%"), ("clean_pct", "clean%"),
    ("mean_accuracy_penalty", "mean_acc_pen"), ("mean_meaning_penalty", "mean_meaning_pen"),
    ("mean_fluency_penalty", "mean_flu_pen"),
]


def _rtt_table(rows: list[dict[str, Any]], key_fields: list[str]) -> str:
    headers = list(key_fields) + [label for _, label in RTT_METRIC_COLS]
    body = [
        [_fmt(r.get(k)) for k in key_fields] + [_fmt(r.get(k)) for k, _ in RTT_METRIC_COLS]
        for r in rows
    ]
    return _md_table(headers, body)


def rtt_type_summary_to_markdown(summary: dict[str, Any]) -> str:
    u = summary["usage"]
    inp = summary["inputs"]
    lines = [
        f"# RTT-type blind MQM-judge evaluation — {summary['dataset']}",
        "",
        f"- Generated: {summary['generated_utc']} · judge prompt `{summary['judge_prompt_version']}` "
        f"(system sha256 `{summary['judge_system_prompt_sha256']}`) · **blind** (language names + SOURCE/TARGET only)",
        f"- Scope: **all generated RTT rows** ({inp['rtt_rows']} rows; SOURCE=source_sentence vs "
        "TARGET=back_translated_sentence; source_lang = target_lang = row lang)",
        f"- Backend: **{summary['backend']}** · model: **{summary['model']}** · reasoning effort "
        f"`{summary['reasoning_effort']}` · max_output_tokens {summary['max_output_tokens']} · concurrency "
        f"{summary['concurrency']} · max_attempts {summary['max_attempts']}",
        "- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor "
        "fluency-punctuation 0.1; words = CJK-aware `word_count`.",
        "- **Pending audit / NOT human gold:** all evaluated RTT rows are `rtt_generated_pending_audit` "
        "with `errors=[]`, `scores=null`; metrics below are an LLM-judge proxy for comparing RTT types, "
        "not typed MQM gold annotations.",
        f"- Multi-segment selection mode: {inp.get('rows_with_segments', 0)} rows with multiple segments "
        f"({inp.get('total_segments', inp['rtt_rows'])} segment judge occurrences; legacy rows = 1 segment); "
        "row-level penalties/errors sum over segments and flags are any-segment.",
        "",
        "## Inputs, dedupe, usage and cost",
        "",
        _md_table(["metric", "value"], [
            ["RTT rows", inp["rtt_rows"]],
            ["total segments", inp.get("total_segments", inp["rtt_rows"])],
            ["rows with segments", inp.get("rows_with_segments", 0)],
            ["unique judge inputs", inp["unique_judge_inputs"]],
            ["duplicates collapsed", inp["duplicates_collapsed"]],
            ["prompt chars total unique", inp["prompt_char_total_unique"]],
            ["prompt chars max unique", inp["prompt_char_max_unique"]],
            ["requests (unique inputs)", u["requests"]],
            ["accepted", u["accepted"]], ["failed", u["failed"]],
            ["cached hits", u["cached_hits"]], ["live requests", u["live_requests"]],
            ["input tokens", u["input_tokens"]], ["cached input tokens", u["cached_input_tokens"]],
            ["cache write tokens", u["cache_write_tokens"]], ["output tokens", u["output_tokens"]],
            ["reasoning tokens", u["reasoning_tokens"]], ["total tokens", u["total_tokens"]],
            ["cost USD", f"{u['cost_usd']:.8f}"], ["cost_complete", u["cost_complete"]],
            ["providers", ", ".join(u["providers"])], ["models", ", ".join(u["models"])],
        ]),
        "",
    ]
    cum = summary.get("cumulative_usage")
    if cum:
        lines.append(
            f"- Cumulative ledger (`judge_calls.jsonl`): {cum.get('billed_calls')} billed calls, "
            f"{cum.get('total_tokens')} tokens, cost USD {float(cum.get('cost_usd') or 0):.8f} "
            f"(cost_complete={cum.get('cost_complete')})."
        )
    b = summary.get("budget") or {}
    if b:
        lines.append(
            f"- Budget guard: live cost USD {b.get('live_cost_usd')} of cap {b.get('max_cost_usd')}; "
            f"stopped={b.get('stopped')}"
            + (f" ({b.get('stopped_reason')})" if b.get("stopped_reason") else "")
            + f"; executed {b.get('executed_keys')} keys, unexecuted {b.get('unexecuted_keys')}."
        )
    lines.append("")
    if summary.get("failures"):
        lines.append(f"**Failures: {len(summary['failures'])}** (see `summary.json`/`usage.json`).")
        lines.append("")
    else:
        lines.append("**Failures:** 0.")
        lines.append("")
    lines.extend([
        "## Overall RTT judge-proxy metrics",
        "",
        _rtt_table([summary["overall"]], []),
        "",
        "## By RTT type",
        "",
        _rtt_table(summary.get("by_rtt_type") or [], ["rtt_type"]),
        "",
        "## By hops",
        "",
        _rtt_table(summary.get("by_hops") or [], ["hops"]),
        "",
        "## By RTT type × hops",
        "",
        _rtt_table(summary.get("by_rtt_type_x_hops") or [], ["rtt_type", "hops"]),
        "",
        "## By pivot",
        "",
        _rtt_table(summary.get("by_pivot") or [], ["pivot"]),
        "",
        "## By language",
        "",
        _rtt_table(summary.get("by_lang") or [], ["lang"]),
        "",
        "## By base tier",
        "",
        _rtt_table(summary.get("by_base_tier") or [], ["base_tier"]),
        "",
        "## By density tier",
        "",
        _rtt_table(summary.get("by_density_tier") or [], ["density_tier"]),
        "",
        "## By segment count",
        "",
        _rtt_table(summary.get("by_segment_count") or [], ["segment_count"]),
        "",
        "## By RTT type × density tier",
        "",
        _rtt_table(summary.get("by_rtt_type_x_density_tier") or [], ["rtt_type", "density_tier"]),
        "",
        "## Segment-level judge summary",
        "",
        _rtt_table([(summary.get("segments") or {}).get("overall") or {}], []),
        "",
        "## Explicit rankings (LLM-judge proxy; pending audit, NOT human gold)",
        "",
    ])
    rk = summary.get("rankings") or {}
    lines.append(f"- {rk.get('note', '')}")
    lines.append("")
    for title, key, labels in (
        ("By RTT type — mean penalty ascending (least degraded first)", "by_rtt_type_mean_penalty_asc", ["rtt_type"]),
        ("By RTT type — meaning-error rate ascending (least meaning damage first)", "by_rtt_type_meaning_error_rate_asc", ["rtt_type"]),
        ("By RTT type × hops — mean penalty ascending", "by_rtt_type_x_hops_mean_penalty_asc", ["rtt_type", "hops"]),
        ("By RTT type × hops — meaning-error rate ascending", "by_rtt_type_x_hops_meaning_error_rate_asc", ["rtt_type", "hops"]),
        ("By density tier — mean penalty ascending", "by_density_tier_mean_penalty_asc", ["density_tier"]),
        ("By density tier — meaning-error rate ascending", "by_density_tier_meaning_error_rate_asc", ["density_tier"]),
        ("By segment count — mean penalty ascending", "by_segment_count_mean_penalty_asc", ["segment_count"]),
        ("By segment count — meaning-error rate ascending", "by_segment_count_meaning_error_rate_asc", ["segment_count"]),
        ("By RTT type × density tier — mean penalty ascending", "by_rtt_type_x_density_tier_mean_penalty_asc", ["rtt_type", "density_tier"]),
        ("By RTT type × density tier — meaning-error rate ascending", "by_rtt_type_x_density_tier_meaning_error_rate_asc", ["rtt_type", "density_tier"]),
    ):
        rows = rk.get(key) or []
        lines.append(f"### {title}")
        lines.append("")
        if rows:
            metric = next((k for k in ("mean_penalty_total", "any_accuracy_terminology_pct") if k in rows[0]), "metric")
            headers = ["rank"] + labels + ["n", "judged", metric]
            lines.append(_md_table(headers, [
                [r.get("rank"), *[r.get(f) for f in labels], r.get("n"), r.get("judged"), _fmt(r.get(metric))]
                for r in rows
            ]))
        else:
            lines.append("(no judged rows)")
        lines.append("")
    lines.append("## Pending audit note and limitations")
    lines.append("")
    lines.append(f"- {summary.get('pending_audit_note', '')}")
    for lim in summary.get("limitations") or []:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .llm import OpenAIJSONBackend, ReplayBackend

    ap = argparse.ArgumentParser(description="Blind same-language MQM-judge evaluation of all RTT negative rows.")
    ap.add_argument("--dataset", required=True, help="triplet dataset folder")
    ap.add_argument("--out-dir", default=None, help="output dir (default: data/evaluations/<dataset>-rtt-types)")
    ap.add_argument("--cache-dir", default=None, help="judge cache dir (default: data/cache/judge)")
    ap.add_argument("--backend", choices=["openai", "replay"], default="openai")
    ap.add_argument("--model", default=None, help="model (default: gpt-6-luna for openai; replay for replay)")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-semantic-retries", type=int, default=2)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--max-cost-usd", type=float, default=0.5)
    ap.add_argument("--max-consecutive-failures", type=int, default=5)
    ap.add_argument("--replay-file", default=None)
    ap.add_argument("--replay-provider", default="replay")
    ap.add_argument("--render-markdown", default=None)
    args = ap.parse_args(argv)
    dataset_dir = Path(args.dataset)
    if not dataset_dir.exists():
        ap.error(f"dataset folder not found: {dataset_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else Path("data/evaluations") / f"{dataset_dir.name}-rtt-types"
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path("data/cache/judge")
    model = args.model or ("replay" if args.backend == "replay" else "gpt-6-luna")
    if args.backend == "openai":
        backend = OpenAIJSONBackend(
            model=model, cache_dir=cache_dir, reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens, max_semantic_retries=args.max_semantic_retries,
            max_retries=4,
        )
    else:
        if not args.replay_file:
            ap.error("--backend replay requires --replay-file")
        backend = ReplayBackend.from_file(
            Path(args.replay_file), model=model, default_provider=args.replay_provider
        )
    max_cost = args.max_cost_usd if args.max_cost_usd is not None and args.max_cost_usd >= 0 else None
    print(
        f"[rtt-eval] dataset={dataset_dir.name} backend={args.backend} model={model} "
        f"effort={args.reasoning_effort} concurrency={args.concurrency} max_cost_usd={max_cost} out_dir={out_dir}",
        flush=True,
    )
    summary = evaluate_rtt_type_dataset(
        dataset_dir, backend, model=model, reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens, concurrency=args.concurrency, out_dir=out_dir,
        max_attempts=args.max_attempts, max_cost_usd=max_cost,
        max_consecutive_failures=args.max_consecutive_failures if args.max_consecutive_failures > 0 else None,
        cache_dir=cache_dir, progress=lambda m: print(m, flush=True),
    )
    if args.render_markdown:
        rp = Path(args.render_markdown)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(rtt_type_summary_to_markdown(summary), encoding="utf-8")
    u = summary["usage"]
    o = summary["overall"]
    print(
        f"[done] rows={o['n']} judged={o['judged']} failed={o['failed']} unique_inputs="
        f"{summary['inputs']['unique_judge_inputs']} requests={u['requests']} accepted={u['accepted']} "
        f"cached_hits={u['cached_hits']} input={u['input_tokens']} output={u['output_tokens']} "
        f"cost_usd={u['cost_usd']:.8f} cost_complete={u['cost_complete']}"
    )
    print(f"[rtt-eval] outputs under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
