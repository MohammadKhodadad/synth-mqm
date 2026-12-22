"""Blind same-language MQM-judge evaluation of perturbation strength tiers.

Samples candidate-level deterministic ``perturbed`` (``negative_family="rule_based"``) and
LLM ``llm_perturbed`` (``negative_family="llm"``) rows stratified by
``(negative_family, perturbation_tier)`` (up to 25 rows per stratum, dataset cap 150 rows) and
judges

* SOURCE = ``base_text``
* TARGET = ``candidate_text``

with the unchanged blind ``judge-v1`` prompts and ``source_lang == target_lang == row.lang``.
Prompts contain only language names + SOURCE/TARGET text (no metadata, record id, family,
perturbation tier/op, label status or gold errors). Judge inputs are deduplicated by
``judge_input_key`` and cached under ``data/cache/judge``; usage/cost is counted once per unique
input and billed live calls are appended to ``judge_calls.jsonl``.

Deterministic ``perturbed`` rows carry construction-gold error labels/scores while LLM
``llm_perturbed`` rows remain pending audit; this evaluator's judge scores are a blind LLM-judge
proxy for comparing perturbation tiers, NOT human gold labels.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .evaluate import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    JUDGE_PROMPT_VERSION,
    JUDGE_SCHEMA_NAME,
    _ledger_summary,
    _read_ledger,
    build_judge_system_prompt,
    build_judge_user_prompt,
    judge_input_key,
    judge_request_id,
)
from .evaluate_rtt_types import (
    SCORING_WEIGHTS,
    _fmt,
    _md_table,
    _row_breakdown,
    _usage_from_calls,
    summarize_rtt_rows,
)
from .evaluate_triplets import _assemble_sub, run_judge_inputs

DEFAULT_PER_STRATUM = 25
DEFAULT_MAX_ROWS = 150
DEFAULT_SAMPLE_SEED = 13
_FAMILY_BY_KIND = {"perturbed": "rule_based", "llm_perturbed": "llm"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_perturbation_dataset(dataset_dir: Path) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    candidates_path = dataset_dir / "candidates.jsonl"
    if not manifest_path.exists() or not candidates_path.exists():
        raise ValueError(
            f"not a triplet dataset folder (manifest.json/candidates.jsonl missing): {dataset_dir}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_type") not in (None, "triplets"):
        raise ValueError(
            f"{dataset_dir}: manifest.dataset_type is {manifest.get('dataset_type')!r}, expected 'triplets'"
        )
    rows = _read_jsonl(candidates_path)
    eval_rows = [
        r for r in rows if r.get("candidate_kind") in _FAMILY_BY_KIND
    ]
    return {"dataset_dir": dataset_dir, "manifest": manifest, "rows": rows, "eval_rows": eval_rows}


def _row_meta(row: dict[str, Any]) -> dict[str, Any]:
    kind = str(row.get("candidate_kind"))
    family = str(row.get("negative_family") or _FAMILY_BY_KIND[kind])
    tier = str(row.get("perturbation_tier") or "untiered")
    ops = row.get("perturbation_ops")
    if not isinstance(ops, list) or not ops:
        pert = row.get("perturbation")
        ops = [str(pert)] if pert else []
    else:
        ops = [str(o) for o in ops]
    op_label = str(row.get("perturbation") or "+".join(ops))
    n_err = row.get("n_injected_errors")
    if not isinstance(n_err, int) or isinstance(n_err, bool):
        n_err = len(ops) if ops else 1
    return {
        "record_id": str(row.get("record_id")),
        "family": family,
        "negative_family": family,
        "perturbation_tier": tier,
        "op": op_label,
        "ops": ops,
        "n_errors": int(n_err),
    }


def select_perturbation_sample(
    rows: list[dict[str, Any]],
    *,
    per_stratum: int = DEFAULT_PER_STRATUM,
    max_rows: int = DEFAULT_MAX_ROWS,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic stratified sample: up to per_stratum per (negative_family,tier), capped at max_rows."""
    stratified: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        meta = _row_meta(row)
        stratified[(meta["family"], meta["perturbation_tier"])].append((idx, row))
    per_stratum_eff = max(1, int(per_stratum))
    queues: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    strata: dict[str, dict[str, Any]] = {}
    for key in sorted(stratified, key=lambda k: (k[0], k[1])):
        items = sorted(stratified[key], key=lambda it: str(it[1].get("record_id")))
        rng = random.Random(f"{seed}:perturbation_tiers:stratum:{key[0]}:{key[1]}")
        rng.shuffle(items)
        take = min(per_stratum_eff, len(items))
        queues[key] = items[:take]
        strata[f"{key[0]}:{key[1]}"] = {
            "family": key[0], "negative_family": key[0], "perturbation_tier": key[1],
            "total": len(items), "selected_pre_cap": take,
        }
    selected: list[tuple[int, dict[str, Any]]] = []
    cap = max(1, int(max_rows))
    pos = {k: 0 for k in queues}
    keys_sorted = sorted(queues)
    while len(selected) < cap:
        progressed = False
        for key in keys_sorted:
            if len(selected) >= cap:
                break
            p = pos[key]
            if p < len(queues[key]):
                selected.append(queues[key][p])
                pos[key] = p + 1
                progressed = True
        if not progressed:
            break
    selected.sort(key=lambda it: it[0])
    chosen_rows = [row for _, row in selected]
    selected_counts: dict[str, int] = defaultdict(int)
    for row in chosen_rows:
        meta = _row_meta(row)
        selected_counts[f"{meta['family']}:{meta['perturbation_tier']}"] += 1
    for key, spec in strata.items():
        spec["selected"] = int(selected_counts.get(key, 0))
    meta_out = {
        "per_stratum": per_stratum_eff,
        "max_rows": cap,
        "sample_seed": int(seed),
        "total_candidate_rows": len(rows),
        "selected_rows": len(chosen_rows),
        "excluded_rows": len(rows) - len(chosen_rows),
        "stratum_count": len(strata),
        "strata": strata,
        "selected_record_ids": [_row_meta(r)["record_id"] for r in chosen_rows],
        "algorithm": (
            "group by (negative_family, perturbation_tier); sort each group by record_id, seeded shuffle "
            "with sample_seed, take up to per_stratum; cap total at max_rows via deterministic "
            "round-robin across sorted strata; emit in dataset order"
        ),
    }
    return chosen_rows, meta_out


def prepare_perturbation_tier_evaluation(
    data: dict[str, Any],
    *,
    per_stratum: int = DEFAULT_PER_STRATUM,
    max_rows: int = DEFAULT_MAX_ROWS,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> dict[str, Any]:
    """Build deduplicated blind judge inputs for the stratified perturbation-tier sample."""
    selected, sampling_meta = select_perturbation_sample(
        data["eval_rows"], per_stratum=per_stratum, max_rows=max_rows, seed=seed,
    )
    entries: list[dict[str, Any]] = []
    unique: dict[str, dict[str, Any]] = {}
    total_occ = 0
    for row in selected:
        meta = _row_meta(row)
        rid = meta["record_id"]
        lang = str(row.get("lang"))
        src = row.get("base_text")
        tgt = row.get("candidate_text")
        if not isinstance(src, str) or not src or not isinstance(tgt, str) or not tgt:
            raise ValueError(f"perturbation row {rid!r} missing base_text/candidate_text")
        key = judge_input_key(lang, lang, src, tgt)
        request_id = judge_request_id(key)
        prompt = build_judge_user_prompt(src, tgt, lang, lang)
        entry = unique.get(key)
        if entry is None:
            entry = {
                "key": key, "request_id": request_id, "user_prompt": prompt,
                "source_lang": lang, "target_lang": lang, "target_text": tgt,
                "source_chars": len(src), "target_chars": len(tgt),
                "kind": "perturbation_tier", "first_occurrence_id": rid,
                "occurrences": 0, "occurrence_ids": [],
            }
            unique[key] = entry
        entry["occurrences"] += 1
        entry["occurrence_ids"].append(rid)
        total_occ += 1
        sub = {
            "kind": "perturbation_tier", "occurrence_id": rid,
            "judge_key": key, "request_id": request_id,
            "source_lang": lang, "target_lang": lang,
        }
        entries.append({
            "row": row, "meta": meta, "sub": sub,
            "family": meta["family"], "negative_family": meta["negative_family"],
            "perturbation_tier": meta["perturbation_tier"],
            "op": meta["op"], "ops": meta["ops"], "n_errors": meta["n_errors"],
        })
    inputs_meta = {
        "candidate_rows_total": len(data["rows"]),
        "eligible_perturbation_rows": len(data["eval_rows"]),
        "selected_rows": len(selected),
        "total_occurrences": total_occ,
        "unique_judge_inputs": len(unique),
        "duplicates_collapsed": total_occ - len(unique),
        "prompt_char_total_unique": sum(len(u["user_prompt"]) for u in unique.values()),
        "prompt_char_max_unique": max((len(u["user_prompt"]) for u in unique.values()), default=0),
        "sampling": sampling_meta,
        "blind": True,
        "blind_note": (
            "same-language judge prompts use build_judge_user_prompt (language names + "
            "SOURCE=base_text / TARGET=candidate_text only); no record id, family, perturbation "
            "tier/op, error count, label status or dataset metadata is passed to the judge."
        ),
    }
    return {
        "entries": entries, "unique_inputs": unique, "inputs_meta": inputs_meta,
        "manifest": data["manifest"], "dataset_dir": data["dataset_dir"],
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = summarize_rtt_rows(rows)
    out["meaning_rows"] = out.get("any_accuracy_terminology")
    out["meaning_pct"] = out.get("any_accuracy_terminology_pct")
    out["meaning_error_rate_pct"] = out.get("any_accuracy_terminology_pct")
    out["major_rows"] = out.get("any_major_critical")
    out["major_pct"] = out.get("any_major_critical_pct")
    out["clean_rows"] = out.get("clean")
    return out


def group_perturbation_rows(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[tuple(r.get(f) for f in fields)].append(r)
    out: list[dict[str, Any]] = []
    for key in sorted(grouped, key=lambda k: tuple("" if x is None else str(x) for x in k)):
        entry = {f: v for f, v in zip(fields, key, strict=True)}
        entry.update(_summarize(grouped[key]))
        out.append(entry)
    return out


def evaluate_perturbation_tier_dataset(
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
    per_stratum: int = DEFAULT_PER_STRATUM,
    max_rows: int = DEFAULT_MAX_ROWS,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
) -> dict[str, Any]:
    """Judge the stratified perturbation-tier candidate sample; write results/summary/usage/tables."""
    dataset_dir = Path(dataset_dir)
    data = load_perturbation_dataset(dataset_dir)
    prep = prepare_perturbation_tier_evaluation(
        data, per_stratum=per_stratum, max_rows=max_rows, seed=sample_seed,
    )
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
        f"[pert-eval] candidate_rows={len(data['eval_rows'])} selected={len(prep['entries'])} "
        f"unique_inputs={len(unique_inputs)} "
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
    for entry in prep["entries"]:
        row = entry["row"]
        meta = entry["meta"]
        sub = entry["sub"]
        key = sub["judge_key"]
        call = calls[key]
        assembled = _assemble_sub(sub, call, unique_inputs)
        score = assembled["judge_score"]
        errors = assembled["judge_errors"] if assembled["judged"] else []
        breakdown = _row_breakdown(errors, score) if assembled["judged"] else _row_breakdown([], None)
        ann = row.get("annotations") if isinstance(row.get("annotations"), dict) else {}
        label_status = ann.get("label_status")
        result_rows.append({
            "record_id": meta["record_id"],
            "doc_id": row.get("doc_id"), "anchor_id": row.get("anchor_id"),
            "topic": row.get("topic"), "lang": str(row.get("lang")),
            "candidate_kind": row.get("candidate_kind"),
            "family": entry["family"],
            "negative_family": entry["negative_family"],
            "perturbation_tier": entry["perturbation_tier"],
            "op": entry["op"], "ops": list(entry["ops"]),
            "n_errors": entry["n_errors"],
            "complexity": row.get("complexity"),
            "base_tier": row.get("base_tier"), "base_record_id": row.get("base_record_id"),
            "label_status": label_status,
            "gold_by_construction": label_status == "gold_by_construction",
            "pending_audit": label_status == "llm_generated_pending_audit",
            "source_lang": str(row.get("lang")), "target_lang": str(row.get("lang")),
            "source_chars": len(str(row.get("base_text") or "")),
            "target_chars": len(str(row.get("candidate_text") or "")),
            "source_text": row.get("base_text"), "target_text": row.get("candidate_text"),
            "judge_key": key, "request_id": assembled["request_id"],
            "judged": bool(assembled["judged"]),
            "failure": assembled.get("failure"), "stopped": bool(assembled.get("stopped")),
            "judge_score": score, "judge_errors": errors,
            **breakdown,
            "provenance": assembled["provenance"],
        })

    usage_summary, failures, failure_kinds = _usage_from_calls(calls, unique_inputs)
    budget["live_cost_usd"] = round(float(budget.get("live_cost_usd") or 0.0), 8)
    budget["failure_kinds"] = failure_kinds
    cumulative = None
    if ledger_path is not None:
        cumulative = _ledger_summary(_read_ledger(ledger_path))
    overall = _summarize(result_rows)
    by_family = group_perturbation_rows(result_rows, ["family"])
    by_tier = group_perturbation_rows(result_rows, ["perturbation_tier"])
    by_family_tier = group_perturbation_rows(result_rows, ["family", "perturbation_tier"])
    by_op = group_perturbation_rows(result_rows, ["op"])
    by_n_errors = group_perturbation_rows(result_rows, ["n_errors"])
    by_lang = group_perturbation_rows(result_rows, ["lang"])
    by_label_status = group_perturbation_rows(result_rows, ["label_status"])
    summary: dict[str, Any] = {
        "generated_utc": generated_utc,
        "dataset": dataset_dir.name, "dataset_dir": str(dataset_dir), "dataset_type": "triplets",
        "evaluation_scope": "stratified_candidate_perturbation_tiers",
        "judge_prompt_version": JUDGE_PROMPT_VERSION, "judge_schema_name": JUDGE_SCHEMA_NAME,
        "judge_system_prompt_sha256": system_prompt_sha,
        "blind": True, "blind_note": prep["inputs_meta"]["blind_note"],
        "backend": backend_name, "model": model_label, "reasoning_effort": reasoning_effort,
        "max_output_tokens": max_output_tokens, "concurrency": concurrency, "max_attempts": max_attempts,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "out_dir": str(out_dir) if out_dir is not None else None,
        "sample_per_stratum": int(per_stratum), "sample_max_rows": int(max_rows),
        "sample_seed": int(sample_seed),
        "scoring": {
            "weights": SCORING_WEIGHTS,
            "words": "CJK-aware word_count (whitespace tokens; CJK characters counted individually)",
            "score_source": "derived from judge errors by evaluate.score_judge_errors/scoring.score_errors; "
                            "model scores are never trusted",
            "flag_definitions": {
                "flagged": "judge error_count >= 1",
                "any_major_critical": "any judge error severity in {major, critical}",
                "major_pct": "share of judged rows with any major/critical judge error",
                "any_accuracy_terminology": "any judge error category in {accuracy, terminology}",
                "meaning_pct": "share of judged rows with any accuracy/terminology (meaning) judge error",
                "meaning_error_rate_pct": "alias of meaning_pct",
                "major_plus_accuracy_terminology": "any accuracy/terminology error with severity major/critical",
                "fluency_only": "flagged and all judge errors category == fluency",
                "clean": "judge error_count == 0",
                "clean_pct": "share of judged rows with clean == true (zero judge errors)",
            },
        },
        "inputs": prep["inputs_meta"],
        "usage": usage_summary, "cumulative_usage": cumulative, "budget": budget,
        "failures": failures,
        "overall": overall,
        "by_family": by_family,
        "by_tier": by_tier,
        "by_family_tier": by_family_tier,
        "by_op": by_op,
        "by_n_errors": by_n_errors,
        "by_lang": by_lang,
        "by_label_status": by_label_status,
        "gold_vs_pending_note": (
            "negative_family='rule_based' corresponds to deterministic candidate_kind='perturbed' rows carrying "
            "gold_by_construction typed MQM error labels/scores; negative_family='llm' corresponds to "
            "llm_perturbed rows carrying label_status=llm_generated_pending_audit (no gold labels). "
            "Judge-v1 scores in this evaluation are a blind LLM-judge proxy for comparing perturbation "
            "tiers, NOT human gold; report gold-only (rule_based) and pending-audit (llm) separately."
        ),
        "limitations": [
            "Single blind LLM-judge pass (judge-v1, gpt-6-luna) per unique (lang, base_text, candidate_text) "
            "pair; no human audit.",
            "Deterministic perturbed (negative_family=rule_based) rows carry gold_by_construction error "
            "labels/scores, while LLM llm_perturbed (negative_family=llm) rows remain pending audit (no gold "
            "labels/scores); judge proxy metrics are NOT gold and must not be reported as gold MQM scores.",
            "Stratified sample is capped at up to 25 rows per (negative_family, perturbation_tier) and 150 rows "
            "total; metrics cover only sampled rows, not a full-census evaluation of all candidate rows.",
            "Same-language judge input compares SOURCE=base_text vs TARGET=candidate_text; judge calibration may "
            "differ from source-target translation judging, and long documents may exceed ideal judge context.",
            "Rows sharing an identical (lang, base_text, candidate_text) judge input are deduplicated and share one "
            "judge call; usage/cost is counted once per unique judge input.",
            "Budget/consecutive-failure guards stop new submissions honestly; unexecuted keys are reported as "
            "failed/stopped in usage/failures/budget.",
        ],
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        results_dir = out_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        with (results_dir / "perturbation_tiers.jsonl").open("w", encoding="utf-8") as fh:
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
        (out_dir / "summary_tables.md").write_text(
            perturbation_tier_summary_to_markdown(summary), encoding="utf-8"
        )
        if ledger_path is not None:
            ledger_path.touch(exist_ok=True)
    return summary


METRIC_COLS: list[tuple[str, str]] = [
    ("n", "n"), ("judged", "judged"), ("failed", "failed"),
    ("mean_penalty_total", "mean_penalty"), ("median_penalty_total", "median_penalty"),
    ("mean_error_count", "mean_errs"), ("flagged_pct", "flagged%"),
    ("meaning_pct", "meaning%"), ("meaning_error_rate_pct", "meaning_error_rate%"),
    ("major_pct", "major+%"), ("major_plus_accuracy_terminology_pct", "major+meaning%"),
    ("fluency_only_pct", "fluency_only%"),
    ("clean", "clean_rows"), ("clean_pct", "clean%"),
    ("mean_accuracy_penalty", "mean_acc_pen"), ("mean_meaning_penalty", "mean_meaning_pen"),
    ("mean_fluency_penalty", "mean_flu_pen"),
]


def _metric_table(rows: list[dict[str, Any]], key_fields: list[str]) -> str:
    headers = list(key_fields) + [label for _, label in METRIC_COLS]
    body = [
        [_fmt(r.get(k)) for k in key_fields] + [_fmt(r.get(k)) for k, _ in METRIC_COLS]
        for r in rows
    ]
    return _md_table(headers, body)


def perturbation_tier_summary_to_markdown(summary: dict[str, Any]) -> str:
    u = summary["usage"]
    inp = summary["inputs"]
    lines = [
        f"# Perturbation-tier blind MQM-judge evaluation - {summary['dataset']}",
        "",
        f"- Generated: {summary['generated_utc']} · judge prompt `{summary['judge_prompt_version']}` "
        f"(system sha256 `{summary['judge_system_prompt_sha256']}`) · **blind** (language names + SOURCE/TARGET only)",
        f"- Scope: stratified candidate sample of deterministic `perturbed` (negative_family=rule_based) and "
        f"LLM `llm_perturbed` (negative_family=llm) rows: "
        f"{inp['selected_rows']}/{inp['eligible_perturbation_rows']} "
        f"eligible rows selected from {inp['candidate_rows_total']} candidates; SOURCE=base_text vs "
        "TARGET=candidate_text; source_lang = target_lang = row lang; up to "
        f"{summary['sample_per_stratum']} rows per (negative_family, perturbation_tier), cap "
        f"{summary['sample_max_rows']} rows, seed {summary['sample_seed']}.",
        f"- Backend: **{summary['backend']}** · model: **{summary['model']}** · reasoning effort "
        f"`{summary['reasoning_effort']}` · max_output_tokens {summary['max_output_tokens']} · concurrency "
        f"{summary['concurrency']} · max_attempts {summary['max_attempts']}",
        "- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor "
        "fluency-punctuation 0.1; words = CJK-aware `word_count`.",
        "- **Gold-vs-pending separation:** negative_family=`rule_based` rows are deterministic `perturbed` "
        "candidates with `gold_by_construction` error labels/scores; negative_family=`llm` rows are "
        "`llm_perturbed` candidates with `llm_generated_pending_audit` (no gold labels/scores). Judge scores "
        "below are a blind LLM-judge proxy for comparing perturbation tiers, **NOT human gold**; never report "
        "pending-audit rows as gold.",
        "",
        "## Inputs, sampling, dedupe, usage and cost",
        "",
        _md_table(["metric", "value"], [
            ["candidate rows total", inp["candidate_rows_total"]],
            ["eligible perturbation rows (perturbed + llm_perturbed)", inp["eligible_perturbation_rows"]],
            ["selected rows", inp["selected_rows"]],
            ["excluded rows", inp["sampling"]["excluded_rows"]],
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
    strata_rows = []
    for key, spec in sorted((inp.get("sampling") or {}).get("strata", {}).items()):
        strata_rows.append([key, spec.get("total"), spec.get("selected_pre_cap"), spec.get("selected")])
    if strata_rows:
        lines.append("### Stratified sample")
        lines.append("")
        lines.append(_md_table(["stratum (negative_family:tier)", "total", "pre-cap selected", "selected"], strata_rows))
        lines.append("")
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
    else:
        lines.append("**Failures:** 0.")
    lines.append("")
    lines.extend([
        "## Overall perturbation-tier judge-proxy metrics",
        "",
        _metric_table([summary["overall"]], []),
        "",
        "## By family (negative_family: rule_based=gold_by_construction deterministic; llm=pending audit)",
        "",
        _metric_table(summary.get("by_family") or [], ["family"]),
        "",
        "## By perturbation tier",
        "",
        _metric_table(summary.get("by_tier") or [], ["perturbation_tier"]),
        "",
        "## By family x perturbation tier",
        "",
        _metric_table(summary.get("by_family_tier") or [], ["family", "perturbation_tier"]),
        "",
        "## By perturbation op",
        "",
        _metric_table(summary.get("by_op") or [], ["op"]),
        "",
        "## By injected error count",
        "",
        _metric_table(summary.get("by_n_errors") or [], ["n_errors"]),
        "",
        "## By language",
        "",
        _metric_table(summary.get("by_lang") or [], ["lang"]),
        "",
        "## By label status (gold vs pending audit)",
        "",
        _metric_table(summary.get("by_label_status") or [], ["label_status"]),
        "",
        "## Gold-vs-pending separation note and limitations",
        "",
        f"- {summary.get('gold_vs_pending_note', '')}",
    ])
    for lim in summary.get("limitations") or []:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .llm import OpenAIJSONBackend, ReplayBackend

    ap = argparse.ArgumentParser(
        description="Blind same-language MQM-judge evaluation of perturbation strength tiers."
    )
    ap.add_argument("--dataset", default="data/datasets/triplets-8lang-5docs-v4", help="triplet dataset folder")
    ap.add_argument("--out-dir", default=None, help="output dir (default: data/evaluations/<dataset>-perturbation-tiers)")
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
    ap.add_argument("--per-stratum", type=int, default=DEFAULT_PER_STRATUM)
    ap.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    ap.add_argument("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    ap.add_argument("--replay-file", default=None)
    ap.add_argument("--replay-provider", default="replay")
    ap.add_argument("--render-markdown", default=None)
    args = ap.parse_args(argv)
    dataset_dir = Path(args.dataset)
    if not dataset_dir.exists():
        ap.error(f"dataset folder not found: {dataset_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else Path("data/evaluations") / f"{dataset_dir.name}-perturbation-tiers"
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
        f"[pert-eval] dataset={dataset_dir.name} backend={args.backend} model={model} "
        f"effort={args.reasoning_effort} concurrency={args.concurrency} max_cost_usd={max_cost} "
        f"per_stratum={args.per_stratum} max_rows={args.max_rows} sample_seed={args.sample_seed} out_dir={out_dir}",
        flush=True,
    )
    summary = evaluate_perturbation_tier_dataset(
        dataset_dir, backend, model=model, reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens, concurrency=args.concurrency, out_dir=out_dir,
        max_attempts=args.max_attempts, max_cost_usd=max_cost,
        max_consecutive_failures=args.max_consecutive_failures if args.max_consecutive_failures > 0 else None,
        cache_dir=cache_dir, progress=lambda m: print(m, flush=True),
        per_stratum=args.per_stratum, max_rows=args.max_rows, sample_seed=args.sample_seed,
    )
    if args.render_markdown:
        rp = Path(args.render_markdown)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(perturbation_tier_summary_to_markdown(summary), encoding="utf-8")
    u = summary["usage"]
    o = summary["overall"]
    print(
        f"[done] rows={o['n']} judged={o['judged']} failed={o['failed']} unique_inputs="
        f"{summary['inputs']['unique_judge_inputs']} requests={u['requests']} accepted={u['accepted']} "
        f"cached_hits={u['cached_hits']} input={u['input_tokens']} output={u['output_tokens']} "
        f"cost_usd={u['cost_usd']:.8f} cost_complete={u['cost_complete']}"
    )
    print(f"[pert-eval] outputs under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
