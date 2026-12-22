"""Blind MQM-judge evaluation for multilingual triplet datasets.

For every triplet in ``triplets.jsonl`` two candidate pairs are judged blind with ``judge-v1``:

* SOURCE = ``source_text`` vs TARGET = ``positive_text`` -> positive judge score;
* SOURCE = ``source_text`` vs TARGET = ``negative_text`` -> negative judge score.

In addition, every non-English document with a ``better`` row is judged directly against the English
anchor article: SOURCE = English anchor text vs TARGET = human translation and vs TARGET = BETTER
translation (human-vs-BETTER quality comparison).

Blindness: prompts are built with ``evaluate.build_judge_user_prompt`` (language names + SOURCE /
TARGET text only); no triplet id, role, tier, op, gold label or record id is ever placed in a prompt.
Scores are derived from returned errors via ``evaluate.score_judge_errors`` /
``scoring.score_errors`` (CJK-aware ``perturb.word_count``). Identical judge inputs
``(source_lang, target_lang, source_text, target_text)`` are deduplicated globally and cached in
``data/cache/judge`` through ``OpenAIJSONBackend``; usage/cost is recorded per unique call, appended
to ``judge_calls.jsonl`` and summarized with ``cost_complete``. Budget / failure guards stop new
submissions if live spend exceeds ``max_cost_usd`` or too many consecutive calls fail; unexecuted
inputs are reported honestly as failures (never silently dropped).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .evaluate import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    JUDGE_PROMPT_VERSION,
    JUDGE_SCHEMA_NAME,
    SEVERITY_ORDER,
    _add_usage,
    _call_judge,
    _ledger_summary,
    _mean,
    _median,
    _read_ledger,
    _zero_usage,
    build_judge_system_prompt,
    build_judge_user_prompt,
    gold_agreement,
    judge_input_key,
    judge_request_id,
    score_judge_errors,
)
from .llm import LLMAuthError, LLMConfigError

SCORING_WEIGHTS = {
    "critical": 25.0, "major": 5.0, "minor": 1.0, "minor_fluency_punctuation": 0.1, "neutral": 0.0,
}

DEFAULT_EVALUATION_CONFIG: dict[str, Any] = {
    "sample_triplets": None,
    "sample_direct_pairs": None,
    "sample_seed": 13,
    "stratify_by": ["source_role", "positive_tier", "negative_complexity", "target_lang"],
}
ALLOWED_EVALUATION_STRATA = (
    "source_role", "positive_tier", "negative_complexity", "source_lang", "target_lang", "negative_op",
    "anchor_id", "direction", "rtt_type", "rtt_hops", "rtt_density_tier", "rtt_segment_count",
    "perturbation_tier",
)


def _norm_sample_value(val: Any, key: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"evaluation.{key} must be null or an integer (null/<=0 means all)")
    return int(val) if int(val) > 0 else None


def _validate_eval_fields(raw: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    if raw is None:
        return dict(defaults)
    if not isinstance(raw, dict):
        raise ValueError("evaluation config must be a JSON object")
    unknown = sorted(set(raw) - set(DEFAULT_EVALUATION_CONFIG))
    if unknown:
        raise ValueError(f"unknown evaluation config key(s): {unknown}; allowed: {sorted(DEFAULT_EVALUATION_CONFIG)}")
    out = dict(defaults)
    if "sample_triplets" in raw:
        out["sample_triplets"] = _norm_sample_value(raw["sample_triplets"], "sample_triplets")
    if "sample_direct_pairs" in raw:
        out["sample_direct_pairs"] = _norm_sample_value(raw["sample_direct_pairs"], "sample_direct_pairs")
    if "sample_seed" in raw:
        seed = raw["sample_seed"]
        if seed is None:
            seed = 13
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("evaluation.sample_seed must be an integer")
        out["sample_seed"] = int(seed)
    if "stratify_by" in raw:
        strata_raw = raw["stratify_by"]
        if not isinstance(strata_raw, list):
            raise ValueError("evaluation.stratify_by must be a list of stratum keys")
        strata = [str(x).strip() for x in strata_raw]
        if len(set(strata)) != len(strata):
            raise ValueError("evaluation.stratify_by contains duplicates")
        bad = [x for x in strata if x not in ALLOWED_EVALUATION_STRATA]
        if bad:
            raise ValueError(f"evaluation.stratify_by unknown key(s) {bad}; allowed: {list(ALLOWED_EVALUATION_STRATA)}")
        out["stratify_by"] = strata
    return out


def normalize_evaluation_config(raw: Any = None, *, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate/normalize an evaluation sampling config (null/<=0 sample sizes become None = all)."""
    base = dict(DEFAULT_EVALUATION_CONFIG if defaults is None else defaults)
    out = _validate_eval_fields(raw, base)
    out["stratify_by"] = list(out["stratify_by"])
    return out


def resolve_evaluation_config(
    manifest: dict[str, Any] | None,
    *,
    config_path: str | Path | None = None,
    sample_triplets: int | None = None,
    sample_direct_pairs: int | None = None,
    sample_seed: int | None = None,
    no_stratify: bool = False,
) -> dict[str, Any]:
    """Resolve evaluation sampling config with precedence:
    defaults < dataset manifest.config.evaluation < --config file's evaluation block < explicit CLI overrides.
    Null/<=0 sample sizes mean "evaluate all"; --no-stratify sets stratify_by=[].
    """
    cfg = dict(DEFAULT_EVALUATION_CONFIG)
    cfg["stratify_by"] = list(cfg["stratify_by"])
    manifest_eval = ((manifest or {}).get("config") or {}).get("evaluation")
    if manifest_eval is not None:
        cfg = _validate_eval_fields(manifest_eval, cfg)
    if config_path is not None:
        p = Path(config_path)
        if not p.exists():
            raise ValueError(f"evaluation config file not found: {p}")
        try:
            raw_cfg = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"cannot read evaluation config {p}: {exc}") from exc
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"evaluation config {p} must contain a JSON object")
        if raw_cfg.get("evaluation") is not None:
            cfg = _validate_eval_fields(raw_cfg["evaluation"], cfg)
    overrides: dict[str, Any] = {}
    if sample_triplets is not None:
        overrides["sample_triplets"] = sample_triplets
    if sample_direct_pairs is not None:
        overrides["sample_direct_pairs"] = sample_direct_pairs
    if sample_seed is not None:
        overrides["sample_seed"] = sample_seed
    if overrides:
        cfg = _validate_eval_fields(overrides, cfg)
    if no_stratify:
        cfg["stratify_by"] = []
    cfg["stratify_by"] = list(cfg["stratify_by"])
    return cfg


def _triplet_negative_complexity(t: dict[str, Any]) -> str:
    cx = t.get("negative_complexity")
    if cx in ("single", "multi", "rtt"):
        return str(cx)
    if isinstance(t.get("rtt_negative"), dict):
        return "rtt"
    ops = t.get("negative_ops")
    if isinstance(ops, list):
        return "multi" if len(ops) > 1 else "single"
    return "multi" if "+" in str(t.get("negative_op") or "") else "single"


def _triplet_negative_error_count(t: dict[str, Any]) -> int | None:
    if _triplet_negative_complexity(t) == "rtt" or isinstance(t.get("rtt_negative"), dict):
        return None
    if isinstance(t.get("n_injected_errors"), int) and not isinstance(t.get("n_injected_errors"), bool):
        return int(t["n_injected_errors"])
    if isinstance(t.get("negative_injected_error_count"), int) and not isinstance(t.get("negative_injected_error_count"), bool):
        return int(t["negative_injected_error_count"])
    ops = t.get("negative_ops")
    if isinstance(ops, list) and ops:
        return len(ops)
    n = t.get("negative_op")
    return len(str(n).split("+")) if n else 1


def _triplet_rtt_metadata(t: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    """Return (rtt_type, hops, pivot_chain, pivot) for RTT triplets, else Nones."""
    rn = t.get("rtt_negative")
    if not isinstance(rn, dict):
        return None, None, None, None
    rtt_type = t.get("rtt_type") if t.get("rtt_type") is not None else rn.get("rtt_type")
    hops = t.get("hops") if t.get("hops") is not None else rn.get("hops")
    chain = t.get("pivot_chain") if t.get("pivot_chain") is not None else rn.get("pivot_chain")
    pivot = rn.get("pivot")
    return rtt_type, hops, chain, pivot


def _triplet_rtt_selection_metadata(t: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Return (density_tier, segment_count, selection_plan_id) for selection RTT triplets."""
    rn = t.get("rtt_negative")
    if not isinstance(rn, dict):
        return None, None, None
    density = t.get("density_tier") if t.get("density_tier") is not None else rn.get("density_tier")
    segment_count = (
        t.get("segment_count") if t.get("segment_count") is not None else rn.get("segment_count")
    )
    plan_id = (
        t.get("selection_plan_id") if t.get("selection_plan_id") is not None
        else rn.get("selection_plan_id")
    )
    return density, segment_count, plan_id


def _triplet_stratum_value(t: dict[str, Any], key: str) -> str:
    if key == "direction":
        return direction_of(str(t.get("source_lang")), str(t.get("target_lang")))
    if key == "negative_complexity":
        return _triplet_negative_complexity(t)
    if key in ("rtt_type", "rtt_hops"):
        rtt_type, hops, _chain, _pivot = _triplet_rtt_metadata(t)
        val = rtt_type if key == "rtt_type" else hops
        return "n/a" if val is None else str(val)
    if key in ("rtt_density_tier", "rtt_segment_count"):
        density, segment_count, _plan_id = _triplet_rtt_selection_metadata(t)
        val = density if key == "rtt_density_tier" else segment_count
        return "n/a" if val is None else str(val)
    val = t.get(key)
    return "n/a" if val is None else str(val)


def _direct_stratum_value(spec: dict[str, Any], key: str) -> str:
    # direct human-vs-BETTER docs are (English anchor source -> non-English target docs)
    if key == "target_lang":
        return str(spec.get("lang"))
    if key == "anchor_id":
        return str(spec.get("anchor_id"))
    if key == "source_lang":
        return "en"
    if key == "direction":
        return "en->non_en"
    if key == "source_role":
        return "direct"
    if key == "positive_tier":
        return "human_vs_better"
    return "n/a"


def select_stratified(
    items: list[Any],
    *,
    sample_n: int | None,
    seed: int,
    strata_keys: list[str],
    getter: Callable[[Any, str], str],
    id_fn: Callable[[Any], str],
    collection: str,
) -> tuple[list[int], dict[str, Any]]:
    """Deterministic stratified subset selection.

    Each item is assigned a stratum label from `strata_keys` (+ `getter`). Strata are visited
    round-robin in an order shuffled with random.Random(f"{seed}:{collection}:strata"); items inside
    each stratum are shuffled with random.Random(f"{seed}:{collection}:stratum:{label}") (sorted by
    id first so selection does not depend on input order). One item is taken from each stratum queue
    per round until `sample_n` items are selected or all queues are exhausted. With no strata keys
    there is one stratum ("all"), i.e. a seeded uniform shuffle. `sample_n` None means select all.
    Returns (sorted dataset indices, metadata with total/selected/excluded/strata/selected_ids).
    """
    items = list(items)
    total = len(items)
    keys = list(strata_keys or [])
    labels: list[str] = []
    by_label: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        vals = [str(getter(item, k)) for k in keys]
        label = " | ".join(f"{k}={v}" for k, v in zip(keys, vals, strict=True)) if keys else "all"
        labels.append(label)
        by_label[label].append(i)
    k_want = total if sample_n is None else max(0, min(int(sample_n), total))
    selected_set: set[int] = set()
    if k_want == total:
        selected_set = set(range(total))
    else:
        labels_sorted = sorted(by_label)
        rng_strata = random.Random(f"{seed}:{collection}:strata")
        rng_strata.shuffle(labels_sorted)
        queues: dict[str, list[int]] = {}
        for label in labels_sorted:
            idxs = sorted(by_label[label], key=lambda i: str(id_fn(items[i])))
            rng_s = random.Random(f"{seed}:{collection}:stratum:{label}")
            rng_s.shuffle(idxs)
            queues[label] = idxs
        pos = {label: 0 for label in labels_sorted}
        while len(selected_set) < k_want:
            progressed = False
            for label in labels_sorted:
                if len(selected_set) >= k_want:
                    break
                p = pos[label]
                if p < len(queues[label]):
                    selected_set.add(queues[label][p])
                    pos[label] = p + 1
                    progressed = True
            if not progressed:
                break
    selected = sorted(selected_set)
    strata_counts = {
        label: {
            "total": len(by_label[label]),
            "selected": sum(1 for i in by_label[label] if i in selected_set),
        }
        for label in sorted(by_label)
    }
    meta: dict[str, Any] = {
        "collection": collection,
        "configured_sample": sample_n,
        "requested": total if sample_n is None else int(sample_n),
        "requested_more_than_total": bool(sample_n is not None and int(sample_n) > total),
        "total": total,
        "selected": len(selected),
        "excluded": total - len(selected),
        "all_selected": len(selected) == total,
        "subset": len(selected) < total,
        "seed": int(seed),
        "stratify_by": keys,
        "stratum_count": len(strata_counts),
        "strata": strata_counts,
        "selected_ids": [str(id_fn(items[i])) for i in selected],
        "algorithm": "seeded within-stratum shuffle + round-robin over seeded-shuffled strata; one stratum "
                     "('all') when stratify_by is empty; selected rows are returned in dataset order",
    }
    return selected, meta


def _result_sampling_block(meta: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "collection": meta["collection"],
        "configured_sample": meta["configured_sample"],
        "sample_seed": cfg["sample_seed"],
        "stratify_by": list(cfg["stratify_by"]),
        "total": meta["total"],
        "selected": meta["selected"],
        "excluded": meta["excluded"],
        "subset": meta["subset"],
    }


# -------------------------------------------------------------------------------------------------
# Dataset loading / judge input construction
# -------------------------------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_triplet_dataset(dataset_dir: Path) -> bool:
    """Auto-detect a triplet dataset via manifest.dataset_type == 'triplets' or triplets.jsonl."""
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
        if manifest.get("dataset_type") == "triplets":
            return True
    return (dataset_dir / "triplets.jsonl").exists()


def load_triplet_dataset(dataset_dir: Path) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    triplets_path = dataset_dir / "triplets.jsonl"
    if not manifest_path.exists() or not triplets_path.exists():
        raise ValueError(
            f"not a triplet dataset folder (manifest.json/triplets.jsonl missing): {dataset_dir}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_type") not in (None, "triplets"):
        raise ValueError(f"{dataset_dir}: manifest.dataset_type is {manifest.get('dataset_type')!r}, expected 'triplets'")
    triplets = _read_jsonl(triplets_path)
    candidates_path = dataset_dir / "candidates.jsonl"
    docs_path = dataset_dir / "documents.jsonl"
    if not candidates_path.exists() or not docs_path.exists():
        raise ValueError(f"{dataset_dir}: candidates.jsonl and documents.jsonl are required")
    rows = {r["record_id"]: r for r in _read_jsonl(candidates_path)}
    docs = {d["doc_id"]: d for d in _read_jsonl(docs_path)}
    anchors_path = dataset_dir / "anchors.jsonl"
    anchors = _read_jsonl(anchors_path) if anchors_path.exists() else []
    return {"dataset_dir": dataset_dir, "manifest": manifest, "triplets": triplets, "candidates": rows,
            "docs": docs, "anchors": anchors}


def direction_of(source_lang: str, target_lang: str) -> str:
    if source_lang == "en" and target_lang != "en":
        return "en->non_en"
    if target_lang == "en" and source_lang != "en":
        return "non_en->en"
    if source_lang != "en" and target_lang != "en":
        return "non_en->non_en"
    return "en->en"


def build_blind_judge_input(
    source_lang: str, target_lang: str, source_text: str, target_text: str, *, kind: str, occurrence_id: str,
) -> dict[str, Any]:
    """One blind judge input (language names + SOURCE/TARGET text only; no dataset metadata)."""
    key = judge_input_key(source_lang, target_lang, source_text, target_text)
    return {
        "kind": kind, "occurrence_id": occurrence_id,
        "judge_key": key, "request_id": judge_request_id(key),
        "source_lang": source_lang, "target_lang": target_lang,
        "source_text": source_text, "target_text": target_text,
        "user_prompt": build_judge_user_prompt(source_text, target_text, source_lang, target_lang),
    }


def prepare_triplet_evaluation(data: dict[str, Any], evaluation_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build blind judge inputs for the (optionally stratified-sampled) triplets + direct pairs, dedupe them, return metadata."""
    manifest = data["manifest"]
    triplets = data["triplets"]
    rows_by_id = data["candidates"]
    docs = data["docs"]
    if evaluation_config is None:
        raw_eval = ((manifest.get("config") or {}).get("evaluation"))
        cfg = normalize_evaluation_config(raw_eval)
    else:
        cfg = normalize_evaluation_config(evaluation_config)

    unique: dict[str, dict[str, Any]] = {}

    def register(sub: dict[str, Any]) -> dict[str, Any]:
        k = sub["judge_key"]
        entry = unique.get(k)
        if entry is None:
            entry = {
                "key": k, "request_id": sub["request_id"], "user_prompt": sub["user_prompt"],
                "source_lang": sub["source_lang"], "target_lang": sub["target_lang"],
                "target_text": sub["target_text"], "source_chars": len(sub["source_text"]),
                "target_chars": len(sub["target_text"]), "kind": sub["kind"],
                "first_occurrence_id": sub["occurrence_id"], "occurrences": 0, "occurrence_ids": [],
            }
            unique[k] = entry
        entry["occurrences"] += 1
        entry["occurrence_ids"].append(sub["occurrence_id"])
        return {kk: sub[kk] for kk in ("kind", "occurrence_id", "judge_key", "request_id", "source_lang", "target_lang")}

    # ---- seeded stratified sampling: triplets ------------------------------------------------
    selected_trip_idx, trip_meta = select_stratified(
        triplets, sample_n=cfg["sample_triplets"], seed=cfg["sample_seed"], strata_keys=cfg["stratify_by"],
        getter=_triplet_stratum_value, id_fn=lambda t: str(t["triplet_id"]), collection="triplets",
    )
    triplet_entries: list[dict[str, Any]] = []
    for idx in selected_trip_idx:
        t = triplets[idx]
        tid = str(t["triplet_id"])
        s, g = str(t["source_lang"]), str(t["target_lang"])
        pos_sub = register(build_blind_judge_input(
            s, g, str(t["source_text"]), str(t["positive_text"]),
            kind="triplet_positive", occurrence_id=f"{tid}|positive",
        ))
        neg_sub = register(build_blind_judge_input(
            s, g, str(t["source_text"]), str(t["negative_text"]),
            kind="triplet_negative", occurrence_id=f"{tid}|negative",
        ))
        triplet_entries.append({"triplet": t, "positive_sub": pos_sub, "negative_sub": neg_sub, "direction": direction_of(s, g)})

    # ---- seeded stratified sampling: direct human-vs-BETTER docs ----------------------------
    langs = list(manifest.get("languages") or sorted({d.get("lang") for d in docs.values()}))
    non_en_langs = [lg for lg in langs if lg != "en"]
    if data.get("anchors"):
        anchor_ids = [str(a["anchor_id"]) for a in data["anchors"]]
    else:
        anchor_ids = list(dict.fromkeys(str(t["anchor_id"]) for t in triplets))
    direct_specs: list[dict[str, Any]] = []
    for aid in anchor_ids:
        en_doc = docs.get(f"{aid}:en")
        if en_doc is None:
            continue
        en_text = str(en_doc.get("text") or "")
        for lang in non_en_langs:
            h = rows_by_id.get(f"{aid}:{lang}:human")
            b = rows_by_id.get(f"{aid}:{lang}:better")
            if h is None or b is None:
                continue
            direct_specs.append({
                "anchor_id": aid, "lang": lang, "topic": h.get("topic") or en_doc.get("topic"),
                "en_text": en_text, "human_record_id": str(h["record_id"]), "better_record_id": str(b["record_id"]),
                "human_text": str(h["candidate_text"]), "better_text": str(b["candidate_text"]),
                "same_text": str(h["candidate_text"]) == str(b["candidate_text"]),
            })
    selected_direct_idx, direct_meta = select_stratified(
        direct_specs, sample_n=cfg["sample_direct_pairs"], seed=cfg["sample_seed"], strata_keys=cfg["stratify_by"],
        getter=_direct_stratum_value, id_fn=lambda spec: f"{spec['anchor_id']}:{spec['lang']}",
        collection="direct_pairs",
    )
    direct_entries: list[dict[str, Any]] = []
    for idx in selected_direct_idx:
        spec = direct_specs[idx]
        aid, lang = spec["anchor_id"], spec["lang"]
        hs = register(build_blind_judge_input(
            "en", lang, spec["en_text"], spec["human_text"], kind="direct_human", occurrence_id=f"{aid}:{lang}|human",
        ))
        bs = register(build_blind_judge_input(
            "en", lang, spec["en_text"], spec["better_text"], kind="direct_better", occurrence_id=f"{aid}:{lang}|better",
        ))
        direct_entries.append({
            "anchor_id": aid, "lang": lang, "topic": spec["topic"],
            "human_record_id": spec["human_record_id"], "better_record_id": spec["better_record_id"],
            "same_text": spec["same_text"], "human_sub": hs, "better_sub": bs,
        })

    triplet_keys = {sub["judge_key"] for e in triplet_entries for sub in (e["positive_sub"], e["negative_sub"])}
    direct_keys = {sub["judge_key"] for e in direct_entries for sub in (e["human_sub"], e["better_sub"])}
    triplet_occ = len(triplet_entries) * 2
    direct_occ = len(direct_entries) * 2
    total_occ = sum(u["occurrences"] for u in unique.values())
    triplet_pos_keys = {e["positive_sub"]["judge_key"] for e in triplet_entries}
    triplet_neg_keys = {e["negative_sub"]["judge_key"] for e in triplet_entries}
    evaluation_sampling = {
        "config": cfg,
        "triplets": trip_meta,
        "direct_pairs": direct_meta,
        "total_triplets_available": trip_meta["total"],
        "selected_triplets": trip_meta["selected"],
        "excluded_triplets": trip_meta["excluded"],
        "total_direct_docs_available": direct_meta["total"],
        "selected_direct_docs": direct_meta["selected"],
        "excluded_direct_docs": direct_meta["excluded"],
        "subset": bool(trip_meta["subset"] or direct_meta["subset"]),
    }
    inputs_meta = {
        "triplets": len(triplet_entries),
        "triplet_positive_occurrences": len(triplet_entries),
        "triplet_negative_occurrences": len(triplet_entries),
        "direct_human_occurrences": len(direct_entries),
        "direct_better_occurrences": len(direct_entries),
        "total_occurrences": total_occ,
        "unique_judge_inputs": len(unique),
        "duplicates_collapsed": total_occ - len(unique),
        "unique_triplet_inputs": len(triplet_keys),
        "unique_triplet_positive_inputs": len(triplet_pos_keys),
        "unique_triplet_negative_inputs": len(triplet_neg_keys),
        "unique_direct_inputs": len(direct_keys),
        "unique_shared_between_triplet_and_direct": len(triplet_keys & direct_keys),
        "triplet_occurrences_collapsed_within": triplet_occ - len(triplet_keys),
        "direct_occurrences_collapsed_within": direct_occ - len(direct_keys),
        "direct_docs": len(direct_entries),
        "direct_identical_text_pairs": sum(1 for e in direct_entries if e["same_text"]),
        "direct_identical_text_collapsed_inputs": sum(1 for e in direct_entries if e["human_sub"]["judge_key"] == e["better_sub"]["judge_key"]),
        "prompt_char_total_unique": sum(len(u["user_prompt"]) for u in unique.values()),
        "prompt_char_max_unique": max((len(u["user_prompt"]) for u in unique.values()), default=0),
        "total_triplets_available": trip_meta["total"],
        "excluded_triplets": trip_meta["excluded"],
        "total_direct_docs_available": direct_meta["total"],
        "excluded_direct_docs": direct_meta["excluded"],
        "evaluation_sampling": evaluation_sampling,
        "blind": True,
        "blind_note": "judge prompts use build_judge_user_prompt (language names + SOURCE/TARGET text only); "
                      "no triplet id, role, tier, op, gold label or record metadata is passed to the judge.",
    }
    return {"triplet_entries": triplet_entries, "direct_entries": direct_entries,
            "unique_inputs": unique, "inputs_meta": inputs_meta,
            "evaluation_sampling": evaluation_sampling}


# -------------------------------------------------------------------------------------------------
# Judge calls (concurrent, budget/failure guarded, ledgered)
# -------------------------------------------------------------------------------------------------


def run_judge_inputs(
    unique_inputs: dict[str, dict[str, Any]],
    backend: Any,
    *,
    system_prompt: str,
    max_output_tokens: int,
    concurrency: int,
    ledger_path: Path | None,
    max_attempts: int = 2,
    max_cost_usd: float | None = 2.0,
    max_consecutive_failures: int | None = 5,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run all unique judge inputs concurrently; never silently drop inputs."""
    keys = list(unique_inputs.keys())
    calls: dict[str, dict[str, Any]] = {}
    budget: dict[str, Any] = {
        "max_cost_usd": float(max_cost_usd) if max_cost_usd is not None else None,
        "max_consecutive_failures": int(max_consecutive_failures) if max_consecutive_failures else None,
        "live_cost_usd": 0.0, "stopped": False, "stopped_reason": None,
        "executed_keys": 0, "unexecuted_keys": 0,
    }
    if not keys:
        return calls, budget
    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
    live_cost = 0.0
    consecutive_failures = 0
    done = 0
    total = len(keys)
    provider_name = str(getattr(backend, "name", type(backend).__name__))
    model_label = getattr(backend, "model", None)

    def _record_ledger(k: str, call: dict[str, Any]) -> None:
        if ledger_path is None or call.get("cached") or call.get("provider") == "replay":
            return
        usage = call.get("usage") or {}
        if not (usage.get("total_tokens", 0) or (call.get("cost_usd") or 0) > 0 or not call["ok"]):
            return
        u = unique_inputs[k]
        entry = {
            "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "request_id": u["request_id"], "judge_key": k, "kind": u["kind"],
            "source_lang": u["source_lang"], "target_lang": u["target_lang"],
            "first_occurrence_id": u["first_occurrence_id"],
            "provider": call.get("provider"), "model": call.get("model") or model_label,
            "status": "accepted" if call["ok"] else "failed", "cached": False,
            "attempts": call.get("attempts"), "usage": usage, "cost_usd": call.get("cost_usd"),
            "error": call.get("error"),
        }
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        running: dict[Any, str] = {}
        idx = 0

        def _submit_next() -> None:
            nonlocal idx
            k = keys[idx]
            idx += 1
            fut = pool.submit(
                _call_judge, backend, unique_inputs[k]["request_id"], system_prompt, unique_inputs[k]["user_prompt"],
                max_output_tokens=max_output_tokens, max_attempts=max_attempts,
            )
            running[fut] = k

        while len(running) < max(1, int(concurrency)) and idx < total and not budget["stopped"]:
            _submit_next()
        while running:
            done_futs, _ = wait(list(running.keys()), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                k = running.pop(fut)
                try:
                    call = fut.result()
                except (LLMConfigError, LLMAuthError):
                    raise
                except Exception as exc:  # noqa: BLE001 - record unexpected failures, do not drop inputs
                    call = {
                        "ok": False, "response": None, "error": f"{type(exc).__name__}: {exc}",
                        "usage": _zero_usage(), "cost_usd": 0.0, "cost_complete": True, "attempts": 0,
                        "cached": False, "provider": provider_name, "model": model_label, "response_excerpt": None,
                    }
                calls[k] = call
                done += 1
                if call["ok"]:
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                if not call.get("cached"):
                    live_cost += float(call.get("cost_usd") or 0.0)
                _record_ledger(k, call)
                if progress and (done % 10 == 0 or done == total):
                    failed_so_far = sum(1 for c in calls.values() if not c["ok"])
                    progress(f"[judge] {done}/{total} unique inputs done (failed={failed_so_far}, live_cost=${live_cost:.5f})")
            if not budget["stopped"]:
                if max_cost_usd is not None and live_cost > float(max_cost_usd):
                    budget["stopped"] = True
                    budget["stopped_reason"] = f"live cost ${live_cost:.8f} exceeded cap ${float(max_cost_usd):.2f}"
                elif max_consecutive_failures and consecutive_failures >= int(max_consecutive_failures):
                    budget["stopped"] = True
                    budget["stopped_reason"] = f"{consecutive_failures} consecutive failed judge calls"
            while not budget["stopped"] and len(running) < max(1, int(concurrency)) and idx < total:
                _submit_next()
        remaining = keys[idx:]
        for k in remaining:
            calls[k] = {
                "ok": False, "response": None,
                "error": f"not executed: {budget['stopped_reason']}",
                "usage": _zero_usage(), "cost_usd": 0.0, "cost_complete": True, "attempts": 0,
                "cached": False, "provider": provider_name, "model": model_label, "response_excerpt": None,
                "stopped": True,
            }
        budget["unexecuted_keys"] = len(remaining)
        budget["executed_keys"] = total - len(remaining)
        budget["live_cost_usd"] = round(live_cost, 8)
    return calls, budget


def _assemble_sub(sub: dict[str, Any], call: dict[str, Any], unique_inputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    u = unique_inputs[sub["judge_key"]]
    out: dict[str, Any] = {
        "judge_key": sub["judge_key"], "request_id": sub["request_id"],
        "judged": bool(call["ok"]), "failure": call.get("error"), "stopped": bool(call.get("stopped")),
        "judge_errors": [], "judge_score": None,
        "provenance": {
            "provider": call.get("provider"), "model": call.get("model"),
            "cached": bool(call.get("cached")), "attempts": int(call.get("attempts") or 0),
            "cost_usd": call.get("cost_usd"), "usage": call.get("usage") or _zero_usage(),
            "note": "provenance of the unique judge call for judge_key; usage/cost counted once globally",
        },
    }
    if call["ok"]:
        resp = call["response"]
        parsed = resp.parsed or {}
        raw_errors = parsed.get("errors") if isinstance(parsed.get("errors"), list) else []
        errors, scores = score_judge_errors(raw_errors, str(u["target_text"]))
        out["judge_errors"] = errors
        out["judge_score"] = scores
    return out


# -------------------------------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------------------------------


def summarize_triplet_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Win/tie/loss + penalty/margin/error metrics over judged triplet rows."""
    n = len(rows)
    judged = [r for r in rows if r.get("judged")]
    nj = len(judged)
    if nj == 0:
        return {
            "n": n, "judged": 0, "failed": n, "positive_wins": 0, "ties": 0, "positive_worse": 0,
            "positive_win_rate_pct": None, "tie_pct": None, "positive_worse_pct": None,
            "mean_positive_penalty_total": None, "median_positive_penalty_total": None,
            "mean_negative_penalty_total": None, "median_negative_penalty_total": None,
            "mean_margin": None, "median_margin": None,
            "mean_positive_error_count": None, "mean_negative_error_count": None,
            "positive_flagged": 0, "positive_flagged_pct": None,
            "negative_flagged": 0, "negative_detection_rate_pct": None,
        }
    pos_pen = [float(r["positive_penalty_total"]) for r in judged]
    neg_pen = [float(r["negative_penalty_total"]) for r in judged]
    margins = [float(r["margin"]) for r in judged]
    wins = sum(1 for r in judged if r["outcome"] == "positive_win")
    ties = sum(1 for r in judged if r["outcome"] == "tie")
    worse = sum(1 for r in judged if r["outcome"] == "positive_worse")
    pos_err = [int(r["positive_error_count"]) for r in judged]
    neg_err = [int(r["negative_error_count"]) for r in judged]
    pos_flagged = sum(1 for c in pos_err if c >= 1)
    neg_flagged = sum(1 for c in neg_err if c >= 1)
    return {
        "n": n, "judged": nj, "failed": n - nj,
        "positive_wins": wins, "ties": ties, "positive_worse": worse,
        "positive_win_rate_pct": round(100.0 * wins / nj, 2),
        "tie_pct": round(100.0 * ties / nj, 2),
        "positive_worse_pct": round(100.0 * worse / nj, 2),
        "mean_positive_penalty_total": _mean(pos_pen),
        "median_positive_penalty_total": _median(pos_pen),
        "mean_negative_penalty_total": _mean(neg_pen),
        "median_negative_penalty_total": _median(neg_pen),
        "mean_margin": _mean(margins),
        "median_margin": _median(margins),
        "mean_positive_error_count": _mean([float(c) for c in pos_err]),
        "mean_negative_error_count": _mean([float(c) for c in neg_err]),
        "positive_flagged": pos_flagged, "positive_flagged_pct": round(100.0 * pos_flagged / nj, 2),
        "negative_flagged": neg_flagged, "negative_detection_rate_pct": round(100.0 * neg_flagged / nj, 2),
    }


def group_triplet_table(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(f) for f in fields)].append(r)
    out: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda k: tuple("" if x is None else str(x) for x in k)):
        entry: dict[str, Any] = {f: v for f, v in zip(fields, key, strict=True)}
        entry.update(summarize_triplet_rows(groups[key]))
        out.append(entry)
    return out


def _role_pair_metrics(pairs: list[tuple[tuple[Any, ...], dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Paired human-source vs better-source comparison over matched triplet combos."""
    empty = {
        "n_pairs": 0, "human_source_win_rate_pct": None, "better_source_win_rate_pct": None,
        "both_win": 0, "human_only_win": 0, "better_only_win": 0, "neither_win": 0,
        "mean_margin_human_source": None, "median_margin_human_source": None,
        "mean_margin_better_source": None, "median_margin_better_source": None,
        "mean_margin_diff_better_minus_human": None, "median_margin_diff_better_minus_human": None,
        "better_margin_higher": 0, "human_margin_higher": 0, "equal_margin": 0,
        "mean_positive_penalty_human_source": None, "mean_positive_penalty_better_source": None,
        "mean_negative_penalty_human_source": None, "mean_negative_penalty_better_source": None,
    }
    if not pairs:
        return empty
    hm = [float(h["margin"]) for _, h, _ in pairs]
    bm = [float(b["margin"]) for _, _, b in pairs]
    hwin = [h["outcome"] == "positive_win" for _, h, _ in pairs]
    bwin = [b["outcome"] == "positive_win" for _, _, b in pairs]
    diffs = [b - h for h, b in zip(hm, bm, strict=True)]
    n = len(pairs)
    out = {
        "n_pairs": n,
        "human_source_win_rate_pct": round(100.0 * sum(hwin) / n, 2),
        "better_source_win_rate_pct": round(100.0 * sum(bwin) / n, 2),
        "both_win": sum(1 for h, b in zip(hwin, bwin, strict=True) if h and b),
        "human_only_win": sum(1 for h, b in zip(hwin, bwin, strict=True) if h and not b),
        "better_only_win": sum(1 for h, b in zip(hwin, bwin, strict=True) if b and not h),
        "neither_win": sum(1 for h, b in zip(hwin, bwin, strict=True) if not h and not b),
        "mean_margin_human_source": _mean(hm), "median_margin_human_source": _median(hm),
        "mean_margin_better_source": _mean(bm), "median_margin_better_source": _median(bm),
        "mean_margin_diff_better_minus_human": _mean(diffs),
        "median_margin_diff_better_minus_human": _median(diffs),
        "better_margin_higher": sum(1 for d in diffs if d > 0),
        "human_margin_higher": sum(1 for d in diffs if d < 0),
        "equal_margin": sum(1 for d in diffs if d == 0),
        "mean_positive_penalty_human_source": _mean([float(h["positive_penalty_total"]) for _, h, _ in pairs]),
        "mean_positive_penalty_better_source": _mean([float(b["positive_penalty_total"]) for _, _, b in pairs]),
        "mean_negative_penalty_human_source": _mean([float(h["negative_penalty_total"]) for _, h, _ in pairs]),
        "mean_negative_penalty_better_source": _mean([float(b["negative_penalty_total"]) for _, _, b in pairs]),
    }
    return out


def source_role_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare triplets sharing anchor, s->t, positive tier and negative record across source_role human vs better."""
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    excluded_anchor = 0
    for r in rows:
        role = r.get("source_role")
        if role == "anchor":
            excluded_anchor += 1
            continue
        if role not in ("human", "better"):
            continue
        key = (r.get("anchor_id"), r.get("source_lang"), r.get("target_lang"),
               r.get("positive_tier"), r.get("negative_record_id"))
        groups[key][role] = r
    pairs: list[tuple[tuple[Any, ...], dict[str, Any], dict[str, Any]]] = []
    unmatched_human = 0
    unmatched_better = 0
    unjudged_groups = 0
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        if "human" in g and "better" in g:
            if g["human"].get("judged") and g["better"].get("judged"):
                pairs.append((key, g["human"], g["better"]))
            else:
                unjudged_groups += 1
        elif "human" in g:
            unmatched_human += 1
        elif "better" in g:
            unmatched_better += 1
    overall = _role_pair_metrics(pairs)
    overall["sign_convention"] = (
        "margin = negative penalty - positive penalty (higher = positive better); diff = better-source margin - "
        "human-source margin (positive = BETTER source yields a larger margin)"
    )
    by_lang: dict[str, Any] = {}
    langs = sorted({str(k[1]) for k, _, _ in pairs})
    for lg in langs:
        lp = [p for p in pairs if p[0][1] == lg]
        by_lang[lg] = _role_pair_metrics(lp)
    return {
        "overall": overall, "by_source_lang": by_lang,
        "excluded_anchor_rows": excluded_anchor,
        "unmatched_human_only_groups": unmatched_human,
        "unmatched_better_only_groups": unmatched_better,
        "unjudged_pair_groups": unjudged_groups,
    }


def summarize_direct_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Direct human-vs-BETTER quality comparison (SOURCE = English anchor, TARGET = human / better)."""
    n = len(rows)
    judged = [r for r in rows if r.get("judged")]
    nj = len(judged)
    if nj == 0:
        return {
            "n": n, "judged": 0, "failed": n,
            "mean_human_penalty_total": None, "median_human_penalty_total": None,
            "mean_better_penalty_total": None, "median_better_penalty_total": None,
            "mean_delta_better_minus_human": None, "median_delta_better_minus_human": None,
            "better_wins": 0, "ties": 0, "better_losses": 0, "human_wins": 0,
            "better_win_rate_pct": None, "tie_pct": None, "better_loss_pct": None,
            "mean_human_error_count": None, "mean_better_error_count": None,
            "human_flagged": 0, "human_flagged_pct": None, "better_flagged": 0, "better_flagged_pct": None,
            "identical_text_pairs": 0, "identical_text_ties": 0,
            "non_identical_pairs": 0, "non_identical_ties": 0,
        }
    hp = [float(r["human_penalty_total"]) for r in judged]
    bp = [float(r["better_penalty_total"]) for r in judged]
    deltas = [float(r["delta_better_minus_human"]) for r in judged]
    wins = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    losses = sum(1 for d in deltas if d > 0)
    ident = [r for r in judged if r.get("same_text")]
    h_err = [int(r["human_error_count"]) for r in judged]
    b_err = [int(r["better_error_count"]) for r in judged]
    h_flag = sum(1 for c in h_err if c >= 1)
    b_flag = sum(1 for c in b_err if c >= 1)
    return {
        "n": n, "judged": nj, "failed": n - nj,
        "mean_human_penalty_total": _mean(hp), "median_human_penalty_total": _median(hp),
        "mean_better_penalty_total": _mean(bp), "median_better_penalty_total": _median(bp),
        "mean_delta_better_minus_human": _mean(deltas), "median_delta_better_minus_human": _median(deltas),
        "better_wins": wins, "ties": ties, "better_losses": losses, "human_wins": losses,
        "better_win_rate_pct": round(100.0 * wins / nj, 2),
        "tie_pct": round(100.0 * ties / nj, 2),
        "better_loss_pct": round(100.0 * losses / nj, 2),
        "mean_human_error_count": _mean([float(c) for c in h_err]),
        "mean_better_error_count": _mean([float(c) for c in b_err]),
        "human_flagged": h_flag, "human_flagged_pct": round(100.0 * h_flag / nj, 2),
        "better_flagged": b_flag, "better_flagged_pct": round(100.0 * b_flag / nj, 2),
        "identical_text_pairs": len(ident),
        "identical_text_ties": sum(1 for r in ident if float(r["delta_better_minus_human"]) == 0),
        "non_identical_pairs": nj - len(ident),
        "non_identical_ties": sum(1 for r in judged if not r.get("same_text") and float(r["delta_better_minus_human"]) == 0),
    }


def _negative_gold_records(trip_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in trip_rows:
        if r.get("label_status") != "gold_by_construction":
            continue
        out.append({
            "record_id": r["triplet_id"],
            "judged": bool(r.get("negative_judged")) and r.get("negative_judge_score") is not None,
            "label_status": "gold_by_construction",
            "gold_scores": r.get("gold_scores"), "gold_penalty_total": r.get("gold_penalty_total"),
            "gold_error_count": r.get("gold_error_count"), "gold_max_severity": r.get("gold_max_severity"),
            "judge_score": r.get("negative_judge_score"), "judge_errors": r.get("negative_judge_errors") or [],
        })
    return out


def triplet_gold_agreement(trip_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Judge vs construction-gold agreement on deterministic perturbed negatives only.

    Pending-audit negatives (LLM: label_status='llm_generated_pending_audit'; RTT:
    label_status='rtt_generated_pending_audit') are never gold_by_construction and are excluded
    from all gold-agreement groupings (their count is reported).
    """
    gold_rows = [r for r in trip_rows if r.get("label_status") == "gold_by_construction"]
    pending_rows = [
        r for r in trip_rows
        if r.get("label_status") in ("llm_generated_pending_audit", "rtt_generated_pending_audit")
    ]
    negs = _negative_gold_records(gold_rows)
    overall = gold_agreement(negs)
    by_op = []
    for op in sorted({str(r.get("negative_op")) for r in gold_rows if r.get("negative_op")}):
        by_op.append({"negative_op": op, **gold_agreement([
            n for n, r in zip(negs, gold_rows, strict=True) if r.get("negative_op") == op
        ])})
    by_lang = []
    for lg in sorted({str(r.get("target_lang")) for r in gold_rows if r.get("target_lang")}):
        by_lang.append({"target_lang": lg, **gold_agreement([
            n for n, r in zip(negs, gold_rows, strict=True) if r.get("target_lang") == lg
        ])})
    by_cx = []
    for cx in sorted({str(r.get("negative_complexity") or "single") for r in gold_rows}):
        by_cx.append({"negative_complexity": cx, **gold_agreement([
            n for n, r in zip(negs, gold_rows, strict=True) if str(r.get("negative_complexity") or "single") == cx
        ])})
    by_ec = []
    for ec in sorted({int(r.get("negative_injected_error_count") or 1) for r in gold_rows}):
        by_ec.append({"negative_injected_error_count": ec, **gold_agreement([
            n for n, r in zip(negs, gold_rows, strict=True) if int(r.get("negative_injected_error_count") or 1) == ec
        ])})
    return {"overall": overall, "by_negative_op": by_op, "by_negative_complexity": by_cx,
            "by_negative_injected_error_count": by_ec, "by_target_lang": by_lang,
            "n_occurrences": len(negs), "n_judged": sum(1 for n in negs if n["judged"]),
            "n_pending_audit_excluded": len(pending_rows),
            "excluded_pending_audit_negatives": len(pending_rows)}


# -------------------------------------------------------------------------------------------------
# Orchestration
# -------------------------------------------------------------------------------------------------


def evaluate_triplet_dataset(
    dataset_dir: Path,
    backend: Any,
    *,
    model: str | None = None,
    reasoning_effort: str | None = "low",
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    concurrency: int = 6,
    out_dir: Path | None = None,
    max_attempts: int = 2,
    max_cost_usd: float | None = 2.0,
    max_consecutive_failures: int | None = 5,
    cache_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
    evaluation_config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    sample_triplets: int | None = None,
    sample_direct_pairs: int | None = None,
    sample_seed: int | None = None,
    no_stratify: bool = False,
) -> dict[str, Any]:
    """Evaluate triplets + direct human-vs-BETTER pairs (or a seeded stratified subset); write artifacts."""
    dataset_dir = Path(dataset_dir)
    generated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    system_prompt = build_judge_system_prompt()
    system_prompt_sha256 = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    backend_name = str(getattr(backend, "name", type(backend).__name__))
    model_label = model or getattr(backend, "model", None)

    def log(msg: str) -> None:
        if progress:
            progress(msg)

    data = load_triplet_dataset(dataset_dir)
    if evaluation_config is not None:
        ecfg = normalize_evaluation_config(evaluation_config)
    else:
        ecfg = resolve_evaluation_config(
            data["manifest"], config_path=config_path, sample_triplets=sample_triplets,
            sample_direct_pairs=sample_direct_pairs, sample_seed=sample_seed, no_stratify=no_stratify,
        )
    prepared = prepare_triplet_evaluation(data, evaluation_config=ecfg)
    unique_inputs = prepared["unique_inputs"]
    inputs_meta = prepared["inputs_meta"]
    evaluation_sampling = prepared["evaluation_sampling"]
    log(f"[sampling] config={json.dumps(evaluation_sampling['config'], ensure_ascii=False)} "
        f"triplets={evaluation_sampling['triplets']['selected']}/{evaluation_sampling['triplets']['total']} "
        f"direct_docs={evaluation_sampling['direct_pairs']['selected']}/{evaluation_sampling['direct_pairs']['total']}")
    log(f"[load] dataset={dataset_dir.name} triplets={len(prepared['triplet_entries'])} direct_docs={len(prepared['direct_entries'])} "
        f"judge_occurrences={inputs_meta['total_occurrences']} unique_inputs={len(unique_inputs)} "
        f"duplicates_collapsed={inputs_meta['duplicates_collapsed']}")

    ledger_path = (Path(out_dir) / "judge_calls.jsonl") if out_dir is not None else None
    calls, budget = run_judge_inputs(
        unique_inputs, backend, system_prompt=system_prompt, max_output_tokens=max_output_tokens,
        concurrency=concurrency, ledger_path=ledger_path, max_attempts=max_attempts,
        max_cost_usd=max_cost_usd, max_consecutive_failures=max_consecutive_failures, progress=progress,
    )

    # ---- assemble per-triplet results ---------------------------------------------------------
    seen_keys: set[str] = set()
    trip_rows: list[dict[str, Any]] = []
    for entry in prepared["triplet_entries"]:
        t = entry["triplet"]
        tid = str(t["triplet_id"])
        pk, nk = entry["positive_sub"]["judge_key"], entry["negative_sub"]["judge_key"]
        pos = _assemble_sub(entry["positive_sub"], calls[pk], unique_inputs)
        neg = _assemble_sub(entry["negative_sub"], calls[nk], unique_inputs)
        pos_reused = pk in seen_keys
        seen_keys.add(pk)
        neg_reused = nk in seen_keys
        seen_keys.add(nk)
        pos_score, neg_score = pos["judge_score"], neg["judge_score"]
        pos_ok, neg_ok = pos["judged"], neg["judged"]
        both = pos_ok and neg_ok
        pos_pen = float(pos_score["penalty_total"]) if pos_ok else None
        neg_pen = float(neg_score["penalty_total"]) if neg_ok else None
        margin = round(neg_pen - pos_pen, 4) if both else None
        if both:
            outcome = "positive_win" if pos_pen < neg_pen else ("tie" if pos_pen == neg_pen else "positive_worse")
        else:
            outcome = None
        if isinstance(t.get("rtt_negative"), dict):
            gscores: dict[str, Any] = {}
            gerrs: list[Any] = []
            gmax = None
            label_status = "rtt_generated_pending_audit"
            negative_kind = "rtt_pending_audit"
        elif isinstance(t.get("llm_negative"), dict):
            gscores = {}
            gerrs = []
            gmax = None
            label_status = "llm_generated_pending_audit"
            negative_kind = "llm_pending_audit"
        else:
            gold = t.get("gold_negative") if isinstance(t.get("gold_negative"), dict) else {}
            gscores = gold.get("scores") if isinstance(gold.get("scores"), dict) else {}
            gerrs = gold.get("errors") if isinstance(gold.get("errors"), list) else []
            gsevs = [str(e.get("severity")) for e in gerrs if isinstance(e, dict) and e.get("severity")]
            gmax = max(gsevs, key=lambda s: SEVERITY_ORDER.get(s, 0)) if gsevs else None
            label_status = "gold_by_construction"
            negative_kind = "deterministic_gold"
        rtt_type_meta, rtt_hops_meta, rtt_chain_meta, rtt_pivot_meta = _triplet_rtt_metadata(t)
        rtt_density_meta, rtt_segment_count_meta, rtt_plan_id_meta = _triplet_rtt_selection_metadata(t)
        trip_rows.append({
            "triplet_id": tid, "anchor_id": t.get("anchor_id"), "topic": t.get("topic"),
            "rtt_type": rtt_type_meta, "rtt_hops": rtt_hops_meta,
            "rtt_pivot_chain": rtt_chain_meta, "rtt_pivot": rtt_pivot_meta,
            "rtt_density_tier": rtt_density_meta, "rtt_segment_count": rtt_segment_count_meta,
            "rtt_selection_plan_id": rtt_plan_id_meta,
            "perturbation_tier": t.get("perturbation_tier"),
            "source_lang": t.get("source_lang"), "target_lang": t.get("target_lang"),
            "source_role": t.get("source_role"), "positive_tier": t.get("positive_tier"),
            "negative_op": t.get("negative_op"), "negative_record_id": t.get("negative_record_id"),
            "negative_group": t.get("negative_group") or (
                "negative_rtt" if isinstance(t.get("rtt_negative"), dict)
                else ("negative_llm" if isinstance(t.get("llm_negative"), dict) else "negative_rule_based")
            ),
            "negative_complexity": _triplet_negative_complexity(t),
            "negative_injected_error_count": _triplet_negative_error_count(t),
            "negative_ops": list(t.get("negative_ops") or ([t["negative_op"]] if t.get("negative_op") else [])),
            "direction": entry["direction"],
            "source_record_id": t.get("source_record_id"), "positive_record_id": t.get("positive_record_id"),
            "source_doc_id": t.get("source_doc_id"), "target_doc_id": t.get("target_doc_id"),
            "judged": both, "positive_judged": pos_ok, "negative_judged": neg_ok,
            "positive_failure": pos["failure"], "negative_failure": neg["failure"],
            "positive_judge_key": pk, "negative_judge_key": nk,
            "positive_request_id": pos["request_id"], "negative_request_id": neg["request_id"],
            "positive_reused_in_run": pos_reused, "negative_reused_in_run": neg_reused,
            "positive_penalty_total": pos_pen, "negative_penalty_total": neg_pen, "margin": margin,
            "positive_wins": bool(both and pos_pen < neg_pen), "tie": bool(both and pos_pen == neg_pen),
            "positive_worse": bool(both and pos_pen > neg_pen), "outcome": outcome,
            "positive_error_count": int(pos_score["error_count"]) if pos_ok else None,
            "negative_error_count": int(neg_score["error_count"]) if neg_ok else None,
            "positive_flagged": bool(pos_score["error_count"] >= 1) if pos_ok else None,
            "negative_flagged": bool(neg_score["error_count"] >= 1) if neg_ok else None,
            "positive_judge_score": pos_score, "negative_judge_score": neg_score,
            "positive_judge_errors": pos["judge_errors"], "negative_judge_errors": neg["judge_errors"],
            "positive_provenance": pos["provenance"], "negative_provenance": neg["provenance"],
            "gold_scores": gscores or None, "gold_penalty_total": float(gscores["penalty_total"]) if "penalty_total" in gscores else None,
            "gold_error_count": int(gscores["error_count"]) if "error_count" in gscores else (len(gerrs) if gerrs else None),
            "gold_max_severity": gmax, "gold_errors": gerrs, "label_status": label_status,
            "negative_kind": negative_kind,
            "evaluation_sampling": _result_sampling_block(evaluation_sampling["triplets"], ecfg),
        })

    # ---- assemble direct human-vs-better results ----------------------------------------------
    direct_rows: list[dict[str, Any]] = []
    for entry in prepared["direct_entries"]:
        hk, bk = entry["human_sub"]["judge_key"], entry["better_sub"]["judge_key"]
        h = _assemble_sub(entry["human_sub"], calls[hk], unique_inputs)
        b = _assemble_sub(entry["better_sub"], calls[bk], unique_inputs)
        both = h["judged"] and b["judged"]
        hs, bs = h["judge_score"], b["judge_score"]
        hp = float(hs["penalty_total"]) if h["judged"] else None
        bp = float(bs["penalty_total"]) if b["judged"] else None
        delta = round(bp - hp, 4) if both else None
        outcome = None if not both else ("better_win" if delta < 0 else ("tie" if delta == 0 else "better_loss"))
        direct_rows.append({
            "anchor_id": entry["anchor_id"], "lang": entry["lang"], "topic": entry["topic"],
            "human_record_id": entry["human_record_id"], "better_record_id": entry["better_record_id"],
            "same_text": bool(entry["same_text"]),
            "judged": both, "human_judged": h["judged"], "better_judged": b["judged"],
            "human_failure": h["failure"], "better_failure": b["failure"],
            "human_judge_key": hk, "better_judge_key": bk,
            "human_request_id": h["request_id"], "better_request_id": b["request_id"],
            "same_judge_key": hk == bk,
            "human_penalty_total": hp, "better_penalty_total": bp, "delta_better_minus_human": delta,
            "better_wins": bool(both and bp < hp), "tie": bool(both and bp == hp), "better_losses": bool(both and bp > hp),
            "outcome": outcome,
            "human_error_count": int(hs["error_count"]) if h["judged"] else None,
            "better_error_count": int(bs["error_count"]) if b["judged"] else None,
            "human_flagged": bool(hs["error_count"] >= 1) if h["judged"] else None,
            "better_flagged": bool(bs["error_count"] >= 1) if b["judged"] else None,
            "human_judge_score": hs, "better_judge_score": bs,
            "human_judge_errors": h["judge_errors"], "better_judge_errors": b["judge_errors"],
            "human_provenance": h["provenance"], "better_provenance": b["provenance"],
            "evaluation_sampling": _result_sampling_block(evaluation_sampling["direct_pairs"], ecfg),
        })

    # ---- usage / failures / ledger ------------------------------------------------------------
    usage_total = _zero_usage()
    cost_total = 0.0
    cost_complete = True
    cached_hits = 0
    accepted = 0
    failed = 0
    failures: list[dict[str, Any]] = []
    providers: set[str] = set()
    models: set[str] = set()
    failure_kinds: Counter[str] = Counter()
    for key, call in calls.items():
        u = unique_inputs[key]
        ok = bool(call["ok"])
        if ok:
            accepted += 1
            if call["cached"]:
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
        "requests": len(calls), "accepted": accepted, "failed": failed, "cached_hits": cached_hits,
        "live_requests": len(calls) - cached_hits,
        "input_tokens": usage_total["input_tokens"], "cached_input_tokens": usage_total["cached_input_tokens"],
        "cache_write_tokens": usage_total["cache_write_tokens"], "output_tokens": usage_total["output_tokens"],
        "reasoning_tokens": usage_total["reasoning_tokens"], "total_tokens": usage_total["total_tokens"],
        "cost_usd": round(cost_total, 8), "cost_complete": cost_complete,
        "providers": sorted(providers), "models": sorted(models),
    }
    if ledger_path is not None:
        ledger_entries = _read_ledger(ledger_path)
        cumulative = _ledger_summary(ledger_entries)
    else:
        cumulative = None
    budget["live_cost_usd"] = round(float(budget.get("live_cost_usd") or 0.0), 8)
    budget["failure_kinds"] = dict(failure_kinds)

    # ---- metric tables ------------------------------------------------------------------------
    judged_rows = [r for r in trip_rows if r["judged"]]
    by_role = group_triplet_table(trip_rows, ["source_role"])
    by_tier = group_triplet_table(trip_rows, ["positive_tier"])
    by_neg_group = group_triplet_table(trip_rows, ["negative_group"])
    by_op = group_triplet_table([r for r in trip_rows if r.get("negative_op")], ["negative_op"])
    by_src = group_triplet_table(trip_rows, ["source_lang"])
    by_tgt = group_triplet_table(trip_rows, ["target_lang"])
    by_dir = group_triplet_table(trip_rows, ["direction"])
    by_role_tier = group_triplet_table(trip_rows, ["source_role", "positive_tier"])
    by_pair = group_triplet_table(trip_rows, ["source_lang", "target_lang"])
    by_anchor = group_triplet_table(trip_rows, ["anchor_id"])
    by_tier_dir = group_triplet_table(trip_rows, ["positive_tier", "direction"])
    by_neg_complexity = group_triplet_table(trip_rows, ["negative_complexity"])
    by_rtt_type = group_triplet_table(
        [r for r in trip_rows if r.get("rtt_type") is not None], ["rtt_type"]
    )
    by_rtt_hops = group_triplet_table(
        [r for r in trip_rows if r.get("rtt_hops") is not None], ["rtt_hops"]
    )
    by_rtt_pivot = group_triplet_table(
        [r for r in trip_rows if r.get("rtt_pivot") is not None], ["rtt_pivot"]
    )
    by_rtt_density_tier = group_triplet_table(
        [r for r in trip_rows if r.get("rtt_density_tier") is not None], ["rtt_density_tier"]
    )
    by_rtt_segment_count = group_triplet_table(
        [r for r in trip_rows if r.get("rtt_segment_count") is not None], ["rtt_segment_count"]
    )
    by_perturbation_tier = group_triplet_table(
        [r for r in trip_rows if r.get("perturbation_tier") is not None], ["perturbation_tier"]
    )
    by_neg_error_count = group_triplet_table(
        [r for r in trip_rows if r.get("negative_injected_error_count") is not None],
        ["negative_injected_error_count"],
    )
    role_cmp = source_role_comparison(trip_rows)

    langs_order = list(dict.fromkeys(str(r["lang"]) for r in direct_rows))
    direct_overall = summarize_direct_rows(direct_rows)
    direct_overall["sign_convention"] = (
        "delta = better penalty - human penalty (negative = BETTER judged better; 0 = tie; positive = human judged better)"
    )
    direct_by_lang = [{"lang": lg, **summarize_direct_rows([r for r in direct_rows if r["lang"] == lg])} for lg in langs_order]
    direct_by_anchor = []
    for aid in dict.fromkeys(str(r["anchor_id"]) for r in direct_rows):
        direct_by_anchor.append({"anchor_id": aid, **summarize_direct_rows([r for r in direct_rows if r["anchor_id"] == aid])})

    gold_neg = triplet_gold_agreement(trip_rows)
    pending_neg_rows = [
        r for r in trip_rows
        if r.get("label_status") in ("llm_generated_pending_audit", "rtt_generated_pending_audit")
    ]
    pending_audit_negatives = {
        "n": len(pending_neg_rows),
        "judged": sum(1 for r in pending_neg_rows if r.get("negative_judged")),
        "pending_audit": True,
        "by_negative_group": dict(Counter(str(r.get("negative_group")) for r in pending_neg_rows)),
        "by_label_status": dict(Counter(str(r.get("label_status")) for r in pending_neg_rows)),
        "note": "Pending-audit negatives (LLM llm_generated_pending_audit and RTT rtt_generated_pending_audit) are "
                "never gold_by_construction and are excluded from construction-gold judge agreement/groupings.",
    }
    pos_judged = [r for r in trip_rows if r["positive_judged"]]
    pos_flagged = sum(1 for r in pos_judged if r["positive_flagged"])
    positive_clean = {
        "n": len(pos_judged), "flagged": pos_flagged,
        "flagged_pct": round(100.0 * pos_flagged / len(pos_judged), 2) if pos_judged else None,
        "by_positive_tier": [
            {"positive_tier": tier,
             "n": len([r for r in pos_judged if r["positive_tier"] == tier]),
             "flagged": len([r for r in pos_judged if r["positive_tier"] == tier and r["positive_flagged"]]),
             "flagged_pct": round(100.0 * len([r for r in pos_judged if r["positive_tier"] == tier and r["positive_flagged"]]) /
                                  max(1, len([r for r in pos_judged if r["positive_tier"] == tier])), 2),
             "mean_penalty_total": _mean([float(r["positive_penalty_total"]) for r in pos_judged if r["positive_tier"] == tier]),
             "mean_error_count": _mean([float(r["positive_error_count"]) for r in pos_judged if r["positive_tier"] == tier])}
            for tier in sorted({str(r["positive_tier"]) for r in pos_judged})
        ],
    }

    n_identical_direct = int(inputs_meta.get("direct_identical_text_pairs") or 0)
    summary: dict[str, Any] = {
        "generated_utc": generated_utc,
        "dataset": dataset_dir.name, "dataset_dir": str(dataset_dir), "dataset_type": "triplets",
        "judge_prompt_version": JUDGE_PROMPT_VERSION, "judge_schema_name": JUDGE_SCHEMA_NAME,
        "judge_system_prompt_sha256": system_prompt_sha256,
        "blind": True,
        "blind_note": inputs_meta["blind_note"],
        "backend": backend_name, "model": model_label, "reasoning_effort": reasoning_effort,
        "max_output_tokens": max_output_tokens, "concurrency": concurrency, "max_attempts": max_attempts,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "out_dir": str(out_dir) if out_dir is not None else None,
        "scoring": {
            "weights": SCORING_WEIGHTS,
            "words": "CJK-aware word_count (whitespace tokens; CJK characters counted individually)",
            "score_source": "derived from judge errors by evaluate.score_judge_errors/scoring.score_errors; model scores are never trusted",
        },
        "inputs": inputs_meta,
        "evaluation_sampling": evaluation_sampling,
        "usage": usage_summary, "cumulative_usage": cumulative, "budget": budget, "failures": failures,
        "triplets": {
            "rows": len(trip_rows), "judged": len(judged_rows), "failed": len(trip_rows) - len(judged_rows),
            "unique_judge_inputs": len({r["positive_judge_key"] for r in trip_rows} | {r["negative_judge_key"] for r in trip_rows}),
            "overall": summarize_triplet_rows(trip_rows),
            "by_source_role": by_role,
            "by_positive_tier": by_tier,
            "by_negative_group": by_neg_group,
            "by_negative_op": by_op,
            "by_negative_complexity": by_neg_complexity,
            "by_rtt_type": by_rtt_type,
            "by_rtt_hops": by_rtt_hops,
            "by_rtt_pivot": by_rtt_pivot,
            "by_rtt_density_tier": by_rtt_density_tier,
            "by_rtt_segment_count": by_rtt_segment_count,
            "by_perturbation_tier": by_perturbation_tier,
            "by_negative_injected_error_count": by_neg_error_count,
            "by_source_lang": by_src,
            "by_target_lang": by_tgt,
            "by_direction": by_dir,
            "by_source_role_x_positive_tier": by_role_tier,
            "by_positive_tier_x_direction": by_tier_dir,
            "by_pair": by_pair,
            "by_anchor": by_anchor,
            "source_role_comparison": role_cmp,
            "human_positive_vs_all": _by_tier_pick(by_tier, "human"),
            "better_positive_vs_all": _by_tier_pick(by_tier, "better"),
            "gold_agreement": gold_neg,
            "pending_audit_negatives": pending_audit_negatives,
            "positive_clean_fpr": positive_clean,
        },
        "human_vs_better": {
            "rows": len(direct_rows), "judged": direct_overall["judged"], "failed": len(direct_rows) - direct_overall["judged"],
            "unique_judge_inputs": len({r["human_judge_key"] for r in direct_rows} | {r["better_judge_key"] for r in direct_rows}),
            "overall": direct_overall,
            "by_lang": direct_by_lang,
            "by_anchor": direct_by_anchor,
            "identical_text_docs": [f"{r['anchor_id']}:{r['lang']}" for r in direct_rows if r.get("same_text")],
        },
        "limitations": [
            "Single judge pass per judge input (no repeated sampling / aggregation); temperature is fixed by reasoning_effort.",
            "The judge model (gpt-6-luna) is the same model family that generated the BETTER translations: self-preference and self-consistency bias are possible.",
            "Whole-document judging on very long articles (up to ~184k chars per prompt): localized errors in long texts can be under-detected; no segment alignment or sentence-level FSP loop.",
            "Human translations are current Wikipedia article revisions (plain-text extracts), not CX raw-MT pairs, and are assumed clean seeds ('clean_seed_assumed'); the MQM judge nevertheless finds real errors in them.",
            "No human audit of judge errors or of BETTER rows; construction-gold negatives are deterministic per-error-count perturbations (single- and multi-error, n distinct ops with non-overlapping mapped spans), not independent human MQM labels. LLM-perturbed (llm_generated_pending_audit) and round-trip-translation (rtt_generated_pending_audit) negatives are pending-audit, never gold_by_construction, and are excluded from construction-gold agreement; RTT negatives have no typed MQM error count.",
            "Evaluation may use a seeded stratified subset (evaluation.sample_triplets / sample_direct_pairs) instead of all triplets/direct docs; metrics cover only sampled rows and are not a full-dataset census (total/selected/excluded counts and selected ids are recorded in evaluation_sampling).",
            "CJK length normalisation counts CJK characters individually via perturb.word_count; penalties are raw additive weighted counts, so length affects per-1k metrics more than raw penalty totals.",
            *([f"{n_identical_direct} accepted BETTER docs claimed 0 edits (identical text to the human translation): their direct human-vs-BETTER judge inputs collapse to one deduplicated call and are ties by construction."]
              if n_identical_direct > 0 else []),
            "Triplet rows are treated as independent samples in aggregate metrics even when they share sources/targets; the paired source_role comparison controls for anchor, language pair, positive tier and negative record.",
            "Per-row provenance and judge keys refer to the unique deduplicated judge call; usage/cost is counted once per unique call.",
        ],
    }

    # ---- write artifacts ---------------------------------------------------------------------
    if out_dir is not None:
        out_dir = Path(out_dir)
        results_dir = out_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        with (results_dir / "triplets.jsonl").open("w", encoding="utf-8") as fh:
            for r in trip_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (results_dir / "direct_human_vs_better.jsonl").open("w", encoding="utf-8") as fh:
            for r in direct_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        usage_doc = {
            "generated_utc": generated_utc, "dataset": dataset_dir.name,
            "judge_prompt_version": JUDGE_PROMPT_VERSION, "judge_system_prompt_sha256": system_prompt_sha256,
            "backend": backend_name, "model": model_label, "reasoning_effort": reasoning_effort,
            "usage": usage_summary, "cumulative_usage": cumulative, "budget": budget,
            "evaluation_sampling": evaluation_sampling,
            "inputs": inputs_meta, "failures": failures,
        }
        (out_dir / "usage.json").write_text(json.dumps(usage_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "summary_tables.md").write_text(triplet_summary_to_markdown(summary), encoding="utf-8")
    return summary


def _by_tier_pick(by_tier: list[dict[str, Any]], tier: str) -> dict[str, Any] | None:
    for row in by_tier:
        if row.get("positive_tier") == tier:
            return row
    return None


# -------------------------------------------------------------------------------------------------
# Joined pair-level export (one row per unique judged (source_lang, target_lang, source, target))
# -------------------------------------------------------------------------------------------------


JUDGED_PAIRS_SCHEMA_VERSION = "1.0"


def _usage_sort_key(usage: dict[str, Any]) -> str:
    return json.dumps(usage, sort_keys=True, ensure_ascii=False)


def build_judged_pairs(dataset_dir: Path, evaluation_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join a triplet dataset with its evaluation results into one row per unique judged pair.

    Every occurrence in the judged result files (triplet positives/negatives and direct
    human-vs-better comparisons) is re-keyed from the dataset texts with ``judge_input_key`` and
    must match its evaluation result's judge key (stale/mismatched evaluations raise
    ``ValueError``). A full evaluation covers all dataset triplets and direct docs; a sampled or
    partial evaluation covers only the selected rows that were judged (for example, the current
    60-triplet / 20-direct-doc sampled run has 160 occurrences, 120 triplet usages + 40 direct
    usages). When ``evaluation_sampling`` is present in the evaluation summary, result triplet ids
    and direct ``(anchor_id, lang)`` pairs must exactly match its ``selected_ids`` (top-level and
    ``inputs`` copies must agree), and unknown/stale result rows or keys are rejected. Occurrences
    sharing a judge key are merged into one row with sorted unique ``source_record_ids`` /
    ``candidate_record_ids`` and a sorted ``usages`` list. Unjudged/failed evaluation rows raise
    (never silently dropped). Rows are sorted by ``judge_key``.
    """
    dataset_dir, evaluation_dir = Path(dataset_dir), Path(evaluation_dir)
    data = load_triplet_dataset(dataset_dir)
    triplets = data["triplets"]
    cand_by_id = data["candidates"]
    docs = data["docs"]
    summary_path = evaluation_dir / "summary.json"
    trip_results_path = evaluation_dir / "results" / "triplets.jsonl"
    direct_results_path = evaluation_dir / "results" / "direct_human_vs_better.jsonl"
    for p in (summary_path, trip_results_path, direct_results_path):
        if not p.exists():
            raise ValueError(f"evaluation artifact missing: {p}")
    eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    prompt_version = str(eval_summary.get("judge_prompt_version") or "")
    if not prompt_version:
        raise ValueError(f"{summary_path}: missing judge_prompt_version")
    trip_results = _read_jsonl(trip_results_path)
    direct_results = _read_jsonl(direct_results_path)
    trip_by_id = {str(r.get("triplet_id")): r for r in trip_results}
    if len(trip_by_id) != len(trip_results):
        raise ValueError("duplicate triplet_id in evaluation results")
    dataset_trip_ids = {str(t["triplet_id"]) for t in triplets}
    expected_direct_ids = {
        f"{d.get('anchor_id')}:{d.get('lang')}" for d in docs.values()
        if d.get("lang") != "en"
        and f"{d.get('anchor_id')}:{d.get('lang')}:human" in cand_by_id
        and f"{d.get('anchor_id')}:{d.get('lang')}:better" in cand_by_id
        and f"{d.get('anchor_id')}:en" in docs
    }
    top_sampling = eval_summary.get("evaluation_sampling")
    inputs_sampling = (eval_summary.get("inputs") or {}).get("evaluation_sampling")
    if isinstance(top_sampling, dict) and isinstance(inputs_sampling, dict) and top_sampling != inputs_sampling:
        raise ValueError(
            "evaluation_sampling metadata mismatch between summary.json top-level and inputs; evaluation summary is inconsistent/stale"
        )
    sampling_meta = top_sampling or inputs_sampling
    trip_selected: set[str] | None = None
    direct_selected: set[str] | None = None
    if isinstance(sampling_meta, dict):
        tm = sampling_meta.get("triplets") or {}
        if isinstance(tm.get("selected_ids"), list):
            trip_selected = {str(x) for x in tm["selected_ids"]}
        dm = sampling_meta.get("direct_pairs") or {}
        if isinstance(dm.get("selected_ids"), list):
            direct_selected = {str(x) for x in dm["selected_ids"]}
    unknown_trip_results = sorted(set(trip_by_id) - dataset_trip_ids)
    if unknown_trip_results:
        raise ValueError(
            f"evaluation results contain unknown triplet_id rows not in dataset (stale results?): {unknown_trip_results[:3]}"
        )
    if trip_selected is not None:
        if set(trip_by_id) != trip_selected:
            missing = sorted(trip_selected - set(trip_by_id))[:3]
            extra = sorted(set(trip_by_id) - trip_selected)[:3]
            raise ValueError(
                f"evaluation triplet results do not match evaluation_sampling selected triplet ids "
                f"(missing={missing}, extra={extra}); evaluation appears stale/incomplete"
            )
    elif set(trip_by_id) != dataset_trip_ids:
        missing = sorted(dataset_trip_ids - set(trip_by_id))[:3]
        extra = sorted(set(trip_by_id) - dataset_trip_ids)[:3]
        raise ValueError(f"evaluation results do not match dataset triplets (missing={missing}, extra={extra})")
    result_direct_ids: set[str] = set()
    for r in direct_results:
        did_pair = f"{r.get('anchor_id')}:{r.get('lang')}"
        if did_pair in result_direct_ids:
            raise ValueError(f"duplicate direct result for {did_pair}")
        result_direct_ids.add(did_pair)
    unknown_direct_results = sorted(result_direct_ids - expected_direct_ids)
    if unknown_direct_results:
        raise ValueError(
            f"evaluation results contain unknown direct docs not in dataset (stale results?): {unknown_direct_results[:3]}"
        )
    if direct_selected is not None:
        if result_direct_ids != direct_selected:
            missing = sorted(direct_selected - result_direct_ids)[:3]
            extra = sorted(result_direct_ids - direct_selected)[:3]
            raise ValueError(
                f"evaluation direct results do not match evaluation_sampling selected direct docs "
                f"(missing={missing}, extra={extra}); evaluation appears stale/incomplete"
            )
    elif result_direct_ids != expected_direct_ids:
        missing = sorted(expected_direct_ids - result_direct_ids)[:3]
        extra = sorted(result_direct_ids - expected_direct_ids)[:3]
        raise ValueError(f"evaluation direct results do not match dataset direct docs (missing={missing}, extra={extra})")

    pairs: dict[str, dict[str, Any]] = {}

    def add_occurrence(
        *, judge_key: str, source_lang: str, target_lang: str, source_text: str, target_text: str,
        source_record_id: str, candidate_record_id: str, usage: dict[str, Any], result_row: dict[str, Any],
        score_field: str, errors_field: str, prov_field: str, request_id_field: str,
    ) -> None:
        srow = cand_by_id.get(source_record_id)
        crow = cand_by_id.get(candidate_record_id)
        if srow is None or crow is None:
            raise ValueError(f"usage {usage}: missing candidate record (source={source_record_id!r}, target={candidate_record_id!r})")
        if str(srow.get("candidate_text")) != source_text or str(srow.get("lang")) != source_lang:
            raise ValueError(f"usage {usage}: dataset source record {source_record_id!r} text/lang does not match")
        if str(crow.get("candidate_text")) != target_text or str(crow.get("lang")) != target_lang:
            raise ValueError(f"usage {usage}: dataset target record {candidate_record_id!r} text/lang does not match")
        expected_key = judge_input_key(source_lang, target_lang, source_text, target_text)
        if expected_key != judge_key:
            raise ValueError(
                f"usage {usage}: evaluation judge key {judge_key!r} does not match dataset texts ({expected_key!r}); "
                "evaluation appears stale relative to the dataset"
            )
        if not result_row.get("judged") or result_row.get(score_field) is None:
            raise ValueError(
                f"usage {usage}: evaluation occurrence was not judged successfully (judge_key {judge_key!r}): "
                f"{result_row.get('failure') or 'no judge_score'}"
            )
        score = result_row[score_field]
        errors = result_row[errors_field]
        prov = result_row[prov_field] or {}
        request_id = result_row[request_id_field]
        entry = pairs.get(judge_key)
        if entry is None:
            entry = {
                "judge_key": judge_key,
                "judge_prompt_version": prompt_version,
                "schema_version": JUDGED_PAIRS_SCHEMA_VERSION,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "source_text": source_text,
                "target_text": target_text,
                "source_record_ids": set(),
                "candidate_record_ids": set(),
                "usages": [],
                "judge_score": score,
                "judge_errors": errors,
                "judge_provenance": {
                    "request_id": request_id,
                    "provider": prov.get("provider"),
                    "model": prov.get("model"),
                    "cached": bool(prov.get("cached")),
                    "attempts": prov.get("attempts"),
                    "cost_usd": prov.get("cost_usd"),
                    "usage": prov.get("usage"),
                },
            }
            pairs[judge_key] = entry
        else:
            if (entry["source_lang"], entry["target_lang"], entry["source_text"], entry["target_text"]) != (
                source_lang, target_lang, source_text, target_text
            ):
                raise ValueError(f"usage {usage}: judge_key collision with differing language/text")
            if entry["judge_score"] != score or entry["judge_errors"] != errors:
                raise ValueError(f"usage {usage}: repeated judge_key {judge_key!r} has inconsistent judge score/errors")
            if entry["judge_provenance"]["request_id"] != request_id:
                raise ValueError(f"usage {usage}: repeated judge_key {judge_key!r} has inconsistent request_id")
        entry["source_record_ids"].add(str(source_record_id))
        entry["candidate_record_ids"].add(str(candidate_record_id))
        entry["usages"].append(usage)

    for t in triplets:
        tid = str(t["triplet_id"])
        if tid not in trip_by_id:
            continue  # sampled-out triplet (not part of the evaluated subset)
        r = trip_by_id[tid]
        s, g = str(t["source_lang"]), str(t["target_lang"])
        src = str(t["source_text"])
        for side, target_field, cand_id_field, score_field, errors_field, prov_field, rid_field in (
            ("positive", "positive_text", "positive_record_id", "positive_judge_score", "positive_judge_errors",
             "positive_provenance", "positive_request_id"),
            ("negative", "negative_text", "negative_record_id", "negative_judge_score", "negative_judge_errors",
             "negative_provenance", "negative_request_id"),
        ):
            add_occurrence(
                judge_key=str(r[f"{side}_judge_key"]), source_lang=s, target_lang=g,
                source_text=src, target_text=str(t[target_field]),
                source_record_id=str(t["source_record_id"]), candidate_record_id=str(t[cand_id_field]),
                usage={"triplet_id": tid, "side": side}, result_row=r,
                score_field=score_field, errors_field=errors_field, prov_field=prov_field, request_id_field=rid_field,
            )

    seen_direct: set[tuple[str, str]] = set()
    for r in direct_results:
        aid, lg = str(r["anchor_id"]), str(r["lang"])
        if (aid, lg) in seen_direct:
            raise ValueError(f"duplicate direct result for {aid}:{lg}")
        seen_direct.add((aid, lg))
        en_doc = docs.get(f"{aid}:en")
        if en_doc is None:
            raise ValueError(f"direct result {aid}:{lg}: missing English anchor document {aid}:en")
        en_text = str(en_doc["text"])
        for tier, score_field, errors_field, prov_field, rid_field, key_field, rec_field in (
            ("human", "human_judge_score", "human_judge_errors", "human_provenance", "human_request_id",
             "human_judge_key", "human_record_id"),
            ("better", "better_judge_score", "better_judge_errors", "better_provenance", "better_request_id",
             "better_judge_key", "better_record_id"),
        ):
            candidate_id = f"{aid}:{lg}:{tier}"
            if str(r.get(rec_field) or "") != candidate_id:
                raise ValueError(f"direct result {aid}:{lg}: {rec_field} {r.get(rec_field)!r} != {candidate_id!r}")
            crow = cand_by_id.get(candidate_id)
            if crow is None:
                raise ValueError(f"direct result {aid}:{lg}: missing candidate record {candidate_id}")
            add_occurrence(
                judge_key=str(r[key_field]), source_lang="en", target_lang=lg,
                source_text=en_text, target_text=str(crow["candidate_text"]),
                source_record_id=f"{aid}:en:human", candidate_record_id=candidate_id,
                usage={"direct_anchor_id": aid, "target_lang": lg, "tier": tier}, result_row=r,
                score_field=score_field, errors_field=errors_field, prov_field=prov_field, request_id_field=rid_field,
            )

    rows: list[dict[str, Any]] = []
    seen_usages: set[str] = set()
    for key in sorted(pairs):
        e = pairs[key]
        usages = sorted(e["usages"], key=_usage_sort_key)
        for u in usages:
            uk = _usage_sort_key(u)
            if uk in seen_usages:
                raise ValueError(f"duplicate usage reference {uk}")
            seen_usages.add(uk)
        rows.append({
            **e,
            "source_record_ids": sorted(e["source_record_ids"]),
            "candidate_record_ids": sorted(e["candidate_record_ids"]),
            "usages": usages,
        })

    evaluated_triplets = len(trip_by_id)
    total_occurrences = 2 * evaluated_triplets + 2 * len(direct_results)
    counted = sum(len(r["usages"]) for r in rows)
    if counted != total_occurrences:
        raise ValueError(f"usage accounting mismatch: {counted} != {total_occurrences}")
    partial = evaluated_triplets < len(triplets) or len(direct_results) < len(expected_direct_ids)
    sampling_summary = None
    if isinstance(sampling_meta, dict):
        sampling_summary = {
            "config": sampling_meta.get("config"),
            "triplets_total": sampling_meta.get("total_triplets_available"),
            "triplets_selected": sampling_meta.get("selected_triplets"),
            "triplets_excluded": sampling_meta.get("excluded_triplets"),
            "direct_docs_total": sampling_meta.get("total_direct_docs_available"),
            "direct_docs_selected": sampling_meta.get("selected_direct_docs"),
            "direct_docs_excluded": sampling_meta.get("excluded_direct_docs"),
            "subset": bool(sampling_meta.get("subset")),
        }
    stats = {
        "dataset": dataset_dir.name, "dataset_dir": str(dataset_dir), "evaluation_dir": str(evaluation_dir),
        "judge_prompt_version": prompt_version,
        "judge_system_prompt_sha256": eval_summary.get("judge_system_prompt_sha256"),
        "triplets": evaluated_triplets, "direct_docs": len(direct_results),
        "dataset_triplets_total": len(triplets), "dataset_direct_docs_total": len(expected_direct_ids),
        "excluded_dataset_triplets": len(triplets) - evaluated_triplets,
        "excluded_dataset_direct_docs": len(expected_direct_ids) - len(direct_results),
        "partial": partial,
        "total_occurrences": total_occurrences,
        "triplet_positive_occurrences": evaluated_triplets, "triplet_negative_occurrences": evaluated_triplets,
        "direct_human_occurrences": len(direct_results), "direct_better_occurrences": len(direct_results),
        "unique_judged_pairs": len(rows),
        "duplicates_collapsed": total_occurrences - len(rows),
        "triplet_usages": sum(1 for r in rows for u in r["usages"] if "triplet_id" in u),
        "direct_usages": sum(1 for r in rows for u in r["usages"] if "direct_anchor_id" in u),
        "multi_usage_pairs": sum(1 for r in rows if len(r["usages"]) > 1),
        "max_usages_per_pair": max((len(r["usages"]) for r in rows), default=0),
        "evaluation_sampling": sampling_summary,
    }
    meta = eval_summary.get("inputs") or {}
    for stat_key, meta_key in (("unique_judged_pairs", "unique_judge_inputs"),
                               ("total_occurrences", "total_occurrences"),
                               ("duplicates_collapsed", "duplicates_collapsed")):
        if meta.get(meta_key) is not None and stats[stat_key] != meta[meta_key]:
            raise ValueError(f"dedupe count mismatch vs evaluation summary.inputs.{meta_key}: {stats[stat_key]} != {meta[meta_key]}")
    return rows, stats


def write_judged_pairs(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Write judged_pairs.jsonl deterministically (sorted by judge_key; LF newlines; atomic replace)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for r in sorted(rows, key=lambda x: str(x["judge_key"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return out_path


# -------------------------------------------------------------------------------------------------
# Markdown rendering
# -------------------------------------------------------------------------------------------------


def _fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |")
    return "\n".join(out)


TRIPLET_COLS = [
    ("n", "n"), ("judged", "judged"), ("positive_wins", "pos_wins"), ("positive_win_rate_pct", "pos_win%"),
    ("ties", "ties"), ("positive_worse", "pos_worse"), ("mean_positive_penalty_total", "mean_pos_pen"),
    ("mean_negative_penalty_total", "mean_neg_pen"), ("mean_margin", "mean_margin"),
    ("median_margin", "median_margin"), ("mean_positive_error_count", "mean_pos_err"),
    ("mean_negative_error_count", "mean_neg_err"), ("positive_flagged_pct", "pos_flagged%"),
    ("negative_detection_rate_pct", "neg_detect%"),
]


def _triplet_table(rows: list[dict[str, Any]], key_fields: list[str], key_headers: list[str]) -> str:
    headers = list(key_headers) + [label for _, label in TRIPLET_COLS]
    body = []
    for r in rows:
        body.append([_fmt(r.get(k)) for k in key_fields] + [_fmt(r.get(k)) for k, _ in TRIPLET_COLS])
    return _md_table(headers, body)


def _role_cmp_row(label_values: list[Any], m: dict[str, Any]) -> list[Any]:
    return [*label_values, m["n_pairs"], _fmt(m["human_source_win_rate_pct"]), _fmt(m["better_source_win_rate_pct"]),
            m["both_win"], m["human_only_win"], m["better_only_win"], m["neither_win"],
            _fmt(m["mean_margin_human_source"]), _fmt(m["mean_margin_better_source"]),
            _fmt(m["mean_margin_diff_better_minus_human"]), _fmt(m["median_margin_diff_better_minus_human"]),
            m["better_margin_higher"], m["human_margin_higher"], m["equal_margin"]]


ROLE_CMP_HEADERS = ["n_pairs", "human_src_win%", "better_src_win%", "both_win", "human_only_win", "better_only_win",
                    "neither_win", "mean_margin_human_src", "mean_margin_better_src", "mean_diff_better-human",
                    "median_diff_better-human", "better_margin_higher", "human_margin_higher", "equal_margin"]


def _direct_table(rows: list[dict[str, Any]], key_fields: list[str], key_headers: list[str]) -> str:
    cols = [
        ("n", "n"), ("judged", "judged"), ("mean_human_penalty_total", "mean_human_pen"),
        ("median_human_penalty_total", "med_human_pen"), ("mean_better_penalty_total", "mean_better_pen"),
        ("median_better_penalty_total", "med_better_pen"), ("mean_delta_better_minus_human", "mean_delta_b-h"),
        ("median_delta_better_minus_human", "med_delta_b-h"), ("better_wins", "better_wins"), ("ties", "ties"),
        ("better_losses", "better_losses"), ("better_win_rate_pct", "better_win%"),
        ("mean_human_error_count", "mean_h_err"), ("mean_better_error_count", "mean_b_err"),
        ("human_flagged_pct", "human_flagged%"), ("better_flagged_pct", "better_flagged%"),
        ("identical_text_pairs", "identical_text"),
    ]
    headers = list(key_headers) + [label for _, label in cols]
    body = [[_fmt(r.get(k)) for k in key_fields] + [_fmt(r.get(k)) for k, _ in cols] for r in rows]
    return _md_table(headers, body)


def _gold_table(rows: list[dict[str, Any]], key_fields: list[str], key_headers: list[str]) -> str:
    cols = [
        ("n_gold_error", "n_gold"), ("n_flagged", "judge_flagged"), ("detection_rate_pct", "detect%"),
        ("spearman_penalty", "spearman_pen"), ("mean_gold_penalty_total", "mean_gold_pen"),
        ("mean_judge_penalty_total", "mean_judge_pen"), ("mean_delta_judge_minus_gold", "mean_delta_j-g"),
        ("mean_judge_error_count", "mean_judge_errs"), ("severity_exact_agreement_pct", "sev_exact%"),
        ("severity_within_one_level_pct", "sev_within1%"),
    ]
    headers = list(key_headers) + [label for _, label in cols]
    body = [[_fmt(r.get(k)) for k in key_fields] + [_fmt(r.get(k)) for k, _ in cols] for r in rows]
    return _md_table(headers, body)


def triplet_summary_to_markdown(summary: dict[str, Any]) -> str:
    u = summary["usage"]
    inp = summary["inputs"]
    tr = summary["triplets"]
    hv = summary["human_vs_better"]
    lines: list[str] = []
    lines.append(f"# Triplet MQM-judge evaluation — {summary['dataset']}")
    lines.append("")
    lines.append(f"- Generated: {summary['generated_utc']} · judge prompt `{summary['judge_prompt_version']}` "
                 f"(system sha256 `{summary['judge_system_prompt_sha256']}`) · **blind** (language names + SOURCE/TARGET only)")
    lines.append(f"- Backend: **{summary['backend']}** · model: **{summary['model']}** · reasoning effort: `{summary['reasoning_effort']}` · "
                 f"max_output_tokens {summary['max_output_tokens']} · concurrency {summary['concurrency']} · max_attempts {summary['max_attempts']}")
    lines.append("- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1; "
                 "words = CJK-aware `word_count`.")
    lines.append("")
    es = summary.get("evaluation_sampling") or {}
    if es:
        escfg = es.get("config") or {}
        et, ed = es.get("triplets") or {}, es.get("direct_pairs") or {}
        lines.append("## Evaluation sampling (seeded stratified subset)")
        lines.append("")
        lines.append(f"- Config: `sample_triplets={escfg.get('sample_triplets')}` · `sample_direct_pairs={escfg.get('sample_direct_pairs')}` · "
                     f"`sample_seed={escfg.get('sample_seed')}` · `stratify_by={escfg.get('stratify_by')}` "
                     "(null/<=0 = all; empty `stratify_by` = seeded uniform shuffle)")
        lines.append(f"- Subset evaluated: **{str(bool(es.get('subset'))).lower()}** · totals/excluded: triplets "
                     f"{et.get('selected')}/{et.get('total')} selected ({et.get('excluded')} excluded), direct docs "
                     f"{ed.get('selected')}/{ed.get('total')} selected ({ed.get('excluded')} excluded).")
        lines.append("")
        lines.append(_md_table(["collection", "total", "selected", "excluded", "strata", "configured_sample"], [
            ["triplets", et.get("total"), et.get("selected"), et.get("excluded"), et.get("stratum_count"), et.get("configured_sample")],
            ["direct human-vs-BETTER docs", ed.get("total"), ed.get("selected"), ed.get("excluded"), ed.get("stratum_count"), ed.get("configured_sample")],
        ]))
        lines.append("")
        lines.append(f"- Selection: {et.get('algorithm', '')}. Full strata counts and selected ids are in `summary.json` → "
                     "`evaluation_sampling` and in `usage.json`; each result row embeds its collection's total/selected/excluded counts.")
        lines.append("")
    lines.append("## Inputs, dedupe, usage and cost")
    lines.append("")
    lines.append(_md_table(["metric", "value"], [
        ["triplet positive occurrences", inp["triplet_positive_occurrences"]],
        ["triplet negative occurrences", inp["triplet_negative_occurrences"]],
        ["direct human-vs-BETTER occurrences", inp["direct_human_occurrences"] + inp["direct_better_occurrences"]],
        ["total judge occurrences", inp["total_occurrences"]],
        ["unique judge inputs", inp["unique_judge_inputs"]],
        ["duplicates collapsed", inp["duplicates_collapsed"]],
        ["unique triplet inputs", inp["unique_triplet_inputs"]],
        ["unique direct inputs", inp["unique_direct_inputs"]],
        ["shared between triplet and direct", inp["unique_shared_between_triplet_and_direct"]],
        ["direct identical-text pairs (0-edit BETTER)", inp["direct_identical_text_pairs"]],
    ]))
    lines.append("")
    lines.append(_md_table(["usage", "value"], [
        ["requests (unique inputs)", u["requests"]], ["accepted", u["accepted"]], ["failed", u["failed"]],
        ["cached hits", u["cached_hits"]], ["live requests", u["live_requests"]],
        ["input tokens", u["input_tokens"]], ["cached input tokens", u["cached_input_tokens"]],
        ["cache write tokens", u["cache_write_tokens"]], ["output tokens", u["output_tokens"]],
        ["reasoning tokens", u["reasoning_tokens"]], ["total tokens", u["total_tokens"]],
        ["cost USD", f"{u['cost_usd']:.8f}"], ["cost_complete", u["cost_complete"]],
        ["providers", ", ".join(u["providers"])], ["models", ", ".join(u["models"])],
    ]))
    cum = summary.get("cumulative_usage")
    if cum:
        lines.append("")
        lines.append(f"- Cumulative ledger (`judge_calls.jsonl`): {cum['billed_calls']} billed calls, {cum['total_tokens']} tokens, "
                     f"cost USD {cum['cost_usd']:.8f} (cost_complete={cum['cost_complete']}).")
    b = summary.get("budget") or {}
    if b:
        lines.append(f"- Budget guard: live cost USD {b.get('live_cost_usd')} of cap {b.get('max_cost_usd')}; stopped={b.get('stopped')}"
                     + (f" ({b.get('stopped_reason')})" if b.get("stopped_reason") else "")
                     + f"; executed {b.get('executed_keys')} keys, unexecuted {b.get('unexecuted_keys')}.")
    if summary["failures"]:
        lines.append("")
        lines.append(f"**Failures: {len(summary['failures'])}** (recorded in `summary.json`/`usage.json`; affected pairs marked `judged=false`):")
        lines.append("")
        lines.append(_md_table(["kind", "source_lang", "target_lang", "first occurrence", "error"], [
            [f.get("kind"), f.get("source_lang"), f.get("target_lang"), f.get("first_occurrence_id"), str(f.get("error"))[:140]]
            for f in summary["failures"][:20]
        ]))
    else:
        lines.append("")
        lines.append("**Failures:** 0.")
    lines.append("")
    lines.append("## Triplet evaluation (SOURCE vs positive / SOURCE vs negative)")
    lines.append("")
    o = tr["overall"]
    lines.append(_md_table(["metric", "value"], [
        ["triplets", tr["rows"]], ["judged", tr["judged"]], ["failed", tr["failed"]],
        ["positive wins", o["positive_wins"]], ["ties", o["ties"]], ["positive worse (negative wins)", o["positive_worse"]],
        ["positive win rate %", o["positive_win_rate_pct"]], ["tie %", o["tie_pct"]], ["positive worse %", o["positive_worse_pct"]],
        ["mean positive penalty", o["mean_positive_penalty_total"]], ["median positive penalty", o["median_positive_penalty_total"]],
        ["mean negative penalty", o["mean_negative_penalty_total"]], ["median negative penalty", o["median_negative_penalty_total"]],
        ["mean margin (negative − positive)", o["mean_margin"]], ["median margin", o["median_margin"]],
        ["mean positive errors", o["mean_positive_error_count"]], ["mean negative errors", o["mean_negative_error_count"]],
        ["positive flagged % (clean FPR)", o["positive_flagged_pct"]], ["negative flagged rate %", o["negative_detection_rate_pct"]],
    ]))
    lines.append("")
    lines.append("### By source role")
    lines.append("")
    lines.append(_triplet_table(tr["by_source_role"], ["source_role"], ["source_role"]))
    lines.append("")
    lines.append("### By positive tier")
    lines.append("")
    lines.append(_triplet_table(tr["by_positive_tier"], ["positive_tier"], ["positive_tier"]))
    lines.append("")
    lines.append("### By source role × positive tier")
    lines.append("")
    lines.append(_triplet_table(tr["by_source_role_x_positive_tier"], ["source_role", "positive_tier"], ["source_role", "positive_tier"]))
    lines.append("")
    lines.append("### By direction")
    lines.append("")
    lines.append(_triplet_table(tr["by_direction"], ["direction"], ["direction"]))
    lines.append("")
    lines.append("### By positive tier × direction")
    lines.append("")
    lines.append(_triplet_table(tr["by_positive_tier_x_direction"], ["positive_tier", "direction"], ["positive_tier", "direction"]))
    lines.append("")
    lines.append("### By negative group (HF subset)")
    lines.append("")
    lines.append(_triplet_table(tr.get("by_negative_group") or [], ["negative_group"], ["negative_group"]))
    lines.append("")
    lines.append("### By negative op")
    lines.append("")
    lines.append(_triplet_table(tr["by_negative_op"], ["negative_op"], ["negative_op"]))
    lines.append("")
    lines.append("### By negative complexity (single vs multi)")
    lines.append("")
    lines.append(_triplet_table(tr.get("by_negative_complexity") or [], ["negative_complexity"], ["negative_complexity"]))
    if tr.get("by_rtt_type") or tr.get("by_rtt_hops") or tr.get("by_rtt_pivot") or tr.get("by_rtt_density_tier") or tr.get("by_rtt_segment_count"):
        lines.append("")
        lines.append("### RTT triplets by RTT type / hops / pivot / density tier / segment count (pending audit; not gold)")
        lines.append("")
        if tr.get("by_rtt_type"):
            lines.append(_triplet_table(tr["by_rtt_type"], ["rtt_type"], ["rtt_type"]))
            lines.append("")
        if tr.get("by_rtt_hops"):
            lines.append(_triplet_table(tr["by_rtt_hops"], ["rtt_hops"], ["rtt_hops"]))
            lines.append("")
        if tr.get("by_rtt_pivot"):
            lines.append(_triplet_table(tr["by_rtt_pivot"], ["rtt_pivot"], ["rtt_pivot"]))
            lines.append("")
        if tr.get("by_rtt_density_tier"):
            lines.append(_triplet_table(tr["by_rtt_density_tier"], ["rtt_density_tier"], ["rtt_density_tier"]))
            lines.append("")
        if tr.get("by_rtt_segment_count"):
            lines.append(_triplet_table(tr["by_rtt_segment_count"], ["rtt_segment_count"], ["rtt_segment_count"]))
            lines.append("")
    if tr.get("by_perturbation_tier"):
        lines.append("")
        lines.append("### Perturbation strength tiers (pending audit / gold negatives by tier)")
        lines.append("")
        lines.append(_triplet_table(tr["by_perturbation_tier"], ["perturbation_tier"], ["perturbation_tier"]))
        lines.append("")
    lines.append("")
    lines.append("### By negative error count (injected errors)")
    lines.append("")
    lines.append("Typed negative error-count breakdown (pending-audit RTT negatives have no typed injected-error count and are excluded here; see the negative-group and negative-complexity tables).")
    lines.append("")
    lines.append(_triplet_table(tr.get("by_negative_injected_error_count") or [], ["negative_injected_error_count"], ["negative_injected_error_count"]))
    lines.append("")
    lines.append("### By source language")
    lines.append("")
    lines.append(_triplet_table(tr["by_source_lang"], ["source_lang"], ["source_lang"]))
    lines.append("")
    lines.append("### By target language")
    lines.append("")
    lines.append(_triplet_table(tr["by_target_lang"], ["target_lang"], ["target_lang"]))
    lines.append("")
    lines.append("### By anchor")
    lines.append("")
    lines.append(_triplet_table(tr["by_anchor"], ["anchor_id"], ["anchor_id"]))
    lines.append("")
    lines.append("## Source-role comparison: human translation vs BETTER as non-English source")
    lines.append("")
    rc = tr["source_role_comparison"]
    lines.append("Matched triplet combos share anchor, ordered pair (s→t), positive tier and negative record; only the SOURCE text differs "
                 "(human translation vs BETTER translation of the same source article). margin = negative penalty − positive penalty; "
                 "diff = better-source margin − human-source margin (positive = BETTER source gives a larger margin).")
    lines.append("")
    hdr = ["scope"] + ROLE_CMP_HEADERS
    body = [["overall"] + _role_cmp_row([], rc["overall"])]
    for lg, m in rc["by_source_lang"].items():
        body.append([f"src={lg}"] + _role_cmp_row([], m))
    lines.append(_md_table(hdr, body))
    lines.append("")
    lines.append(f"- Excluded `anchor` rows (English source): {rc['excluded_anchor_rows']} · unmatched human-only groups: "
                 f"{rc['unmatched_human_only_groups']} · better-only groups: {rc['unmatched_better_only_groups']} · unjudged matched groups: {rc['unjudged_pair_groups']}.")
    lines.append("")
    lines.append("## Direct human vs BETTER translation quality (SOURCE = English anchor)")
    lines.append("")
    lines.append("delta = BETTER penalty − human penalty (negative = BETTER judged better; 0 = tie; positive = human judged better).")
    lines.append("")
    lines.append(_direct_table([hv["overall"]], [], []))
    lines.append("")
    lines.append("### By language")
    lines.append("")
    lines.append(_direct_table(hv["by_lang"], ["lang"], ["lang"]))
    lines.append("")
    lines.append("### By anchor")
    lines.append("")
    lines.append(_direct_table(hv["by_anchor"], ["anchor_id"], ["anchor_id"]))
    lines.append("")
    lines.append("## Judge vs construction gold on perturbed negatives")
    lines.append("")
    g = tr["gold_agreement"]
    pend = tr.get("pending_audit_negatives") or {}
    if pend.get("n") or g.get("n_pending_audit_excluded"):
        pend_groups = json.dumps(pend.get("by_negative_group") or {})
        lines.append(f"- Pending-audit LLM negatives (`llm_generated_pending_audit`) and RTT negatives "
                     f"(`rtt_generated_pending_audit`) are never gold_by_construction and are excluded from "
                     f"construction-gold agreement: {pend.get('n', g.get('n_pending_audit_excluded', 0))} "
                     f"triplets ({pend.get('judged', 0)} judged; by negative group {pend_groups}).")
        lines.append("")
    lines.append(_gold_table([g["overall"]], [], []))
    lines.append("")
    lines.append("### By negative op")
    lines.append("")
    lines.append(_gold_table(g["by_negative_op"], ["negative_op"], ["negative_op"]))
    lines.append("")
    lines.append("### By negative complexity")
    lines.append("")
    lines.append(_gold_table(g.get("by_negative_complexity") or [], ["negative_complexity"], ["negative_complexity"]))
    lines.append("")
    lines.append("### By negative error count")
    lines.append("")
    lines.append(_gold_table(g.get("by_negative_injected_error_count") or [], ["negative_injected_error_count"], ["negative_injected_error_count"]))
    lines.append("")
    lines.append("### By target language")
    lines.append("")
    lines.append(_gold_table(g["by_target_lang"], ["target_lang"], ["target_lang"]))
    lines.append("")
    lines.append("### Positive clean FPR by positive tier")
    lines.append("")
    lines.append(_md_table(["positive_tier", "n", "flagged", "flagged%", "mean_penalty", "mean_errors"], [
        [r["positive_tier"], r["n"], r["flagged"], _fmt(r["flagged_pct"]), _fmt(r["mean_penalty_total"]), _fmt(r["mean_error_count"])]
        for r in tr["positive_clean_fpr"]["by_positive_tier"]
    ]))
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for lim in summary.get("limitations") or []:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines) + "\n"
