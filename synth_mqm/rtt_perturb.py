"""Round-trip-translation (RTT) negative tier backed by local Argos Translate.

The RTT tier selects an eligible base row per document (``base_tier`` selection mirrors the
LLM tier: ``better`` = better when available else human so English uses its human/anchor row;
``human`` = human only; ``both`` = human + better allocated round-robin across the per-document
budget), picks a deterministic unique prose-like target sentence and a deterministic pivot
language, translates ``target sentence -> pivot -> target`` with the local Argos model, applies
deterministic filters/rejections, and emits a pending-audit negative row whose edit is exactly
replayable from ``base_text`` via ``segment_start``/``segment_end`` and
``back_translated_sentence``.

Argos Translate is imported lazily only when the tier is
enabled with a positive count and no translator is injected (tests use a fake translator). No
network calls happen here once the models are installed; translations are cached on disk under
``data/cache/rtt`` keyed by provider/direction/text/installed model versions.
"""

from __future__ import annotations

import difflib
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .anchored import _is_prose_like
from .improve import is_eligible_better_row
from .llm_perturb import levenshtein_ratio
from .perturb import legacy_prose_sentences, word_count

RTT_PROVIDER = "argos"
RTT_SUPPORTED_LANGS = ("en", "fr", "de", "pt", "es", "zh", "ja", "ru")
RTT_LOW_RESOURCE_LANGS = ("hi", "sw", "bn", "id")
RTT_BASE_TIERS = ("better", "human", "both")
RTT_TYPES = ("single_round", "multi_hop", "low_resource")
RTT_ALLOWED_HOPS: dict[str, tuple[int, ...]] = {
    "single_round": (1,),
    "multi_hop": (2, 3, 4),
    "low_resource": (1,),
}
RTT_PROSE_MIN_WORDS = 10
RTT_PROSE_MAX_WORDS = 40
RTT_MAX_ATTEMPTS = 12
RTT_LABEL_STATUS = "rtt_generated_pending_audit"
RTT_SCHEMA_VERSION = "1.0"
DEFAULT_RTT_CONFIG: dict[str, Any] = {
    "enabled": False,
    "count": 0,
    "base_tier": "better",
    "provider": RTT_PROVIDER,
    "pivots": ["en", "fr"],
    "min_levenshtein_ratio": 0.01,
    "max_levenshtein_ratio": 0.35,
    "min_word_length_ratio": 0.6,
    "max_word_length_ratio": 1.7,
    "seed": None,
}
RTT_TYPE_KEYS = {"enabled", "type", "pivots", "count", "hops", "hop_counts"}
RTT_CONFIG_KEYS = set(DEFAULT_RTT_CONFIG) | {"types", "max_attempts_per_row", "selection"}
RTT_SELECTION_KEYS = {
    "distinct_paragraphs", "risk_aware", "min_sentences", "max_sentences", "seed", "density_tiers",
}
RTT_SELECTION_TIER_KEYS = {"fraction", "count"}
# Language-agnostic sentence risk weights (documented in research/16-rtt-multisegment-selection.md).
# score = 2.0*digits + 1.5*proper-noun-like tokens + 0.75*punctuation marks + 1.0*length_score
# where length_score = min(word_count, 40) / 40 (prefers longer prose sentences within the eligible range).
RISK_WEIGHTS = {
    "digit_count": 2.0,
    "proper_noun_count": 1.5,
    "punctuation_count": 0.75,
    "length_score": 1.0,
}
RISK_PUNCTUATION = set(",;()[]\"'\u201c\u201d\u2018\u2019\u00ab\u00bb")
RISK_LENGTH_CAP = 40

# Expected script sanity per supported language (at least one character in range).
_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "en": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "fr": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "de": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "pt": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "es": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "ru": ((0x0400, 0x04FF),),
    "zh": ((0x3400, 0x4DBF), (0x4E00, 0x9FFF)),
    "ja": ((0x3040, 0x309F), (0x30A0, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF)),
}


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate_rtt_pivots(
    raw: Any, *, allowed: tuple[str, ...], field: str, low_resource: bool = False,
) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{field} must be a non-empty list")
    pivots: list[str] = []
    for p in raw:
        if not isinstance(p, str):
            raise ValueError(f"{field} entries must be strings, got {p!r}")
        code = p.strip().lower()
        if code not in allowed:
            if low_resource:
                raise ValueError(
                    f"unknown rtt_perturbation low_resource pivot {p!r}; allowed RTT_LOW_RESOURCE_LANGS: {list(allowed)}"
                )
            raise ValueError(
                f"unknown rtt_perturbation pivot {p!r}; supported: {list(allowed)}"
            )
        pivots.append(code)
    if len(set(pivots)) != len(pivots):
        raise ValueError(f"{field} contains duplicates")
    return pivots


def _validate_rtt_selection(raw: Any, *, config_seed: int) -> dict[str, Any]:
    """Strictly validate/normalize ``rtt_perturbation.selection`` (multi-sentence RTT)."""
    if not isinstance(raw, dict):
        raise ValueError("rtt_perturbation.selection must be a JSON object")
    bad = sorted(set(raw) - RTT_SELECTION_KEYS)
    if bad:
        raise ValueError(f"unknown rtt_perturbation.selection key(s): {bad}")
    dp = raw.get("distinct_paragraphs", True)
    if not isinstance(dp, bool):
        raise ValueError("rtt_perturbation.selection.distinct_paragraphs must be a boolean")
    if dp is not True:
        raise ValueError(
            "rtt_perturbation.selection.distinct_paragraphs=false is not supported; "
            "only distinct_paragraphs=true (one sentence per paragraph) is supported"
        )
    risk_aware = raw.get("risk_aware", True)
    if not isinstance(risk_aware, bool):
        raise ValueError("rtt_perturbation.selection.risk_aware must be a boolean")
    min_s = raw.get("min_sentences", 1)
    if not _is_int(min_s) or int(min_s) < 1:
        raise ValueError("rtt_perturbation.selection.min_sentences must be an integer >= 1")
    max_s = raw.get("max_sentences", 10)
    if not _is_int(max_s) or int(max_s) < 1:
        raise ValueError("rtt_perturbation.selection.max_sentences must be an integer >= 1")
    if int(max_s) < int(min_s):
        raise ValueError(
            f"rtt_perturbation.selection.max_sentences ({max_s}) must be >= min_sentences ({min_s})"
        )
    seed = raw.get("seed")
    if seed is None:
        seed = config_seed
    if not _is_int(seed):
        raise ValueError("rtt_perturbation.selection.seed must be an integer or null")
    tiers_raw = raw.get("density_tiers")
    if not isinstance(tiers_raw, dict) or not tiers_raw:
        raise ValueError("rtt_perturbation.selection.density_tiers must be a non-empty object")
    tiers: dict[str, dict[str, Any]] = {}
    seen_names: set[str] = set()
    for name, tier_raw in tiers_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("rtt_perturbation.selection.density_tiers tier names must be non-empty strings")
        if name in seen_names:
            raise ValueError(f"rtt_perturbation.selection.density_tiers contains duplicate tier name {name!r}")
        seen_names.add(name)
        if not isinstance(tier_raw, dict):
            raise ValueError(f"rtt_perturbation.selection.density_tiers[{name!r}] must be an object")
        bad_t = sorted(set(tier_raw) - RTT_SELECTION_TIER_KEYS)
        if bad_t:
            raise ValueError(f"unknown rtt_perturbation.selection.density_tiers[{name!r}] key(s): {bad_t}")
        missing_t = sorted(RTT_SELECTION_TIER_KEYS - set(tier_raw))
        if missing_t:
            raise ValueError(
                f"rtt_perturbation.selection.density_tiers[{name!r}] missing key(s): {missing_t}"
            )
        frac = tier_raw.get("fraction")
        if not isinstance(frac, (list, tuple)) or len(frac) != 2:
            raise ValueError(
                f"rtt_perturbation.selection.density_tiers[{name!r}].fraction must be a two-number list [lo, hi]"
            )
        lo, hi = frac[0], frac[1]
        if not _is_number(lo) or not _is_number(hi):
            raise ValueError(
                f"rtt_perturbation.selection.density_tiers[{name!r}].fraction entries must be numbers"
            )
        lo_f, hi_f = float(lo), float(hi)
        if not (0.0 <= lo_f <= hi_f <= 1.0):
            raise ValueError(
                f"rtt_perturbation.selection.density_tiers[{name!r}].fraction must satisfy 0 <= lo <= hi <= 1, "
                f"got [{lo_f}, {hi_f}]"
            )
        cnt = tier_raw.get("count")
        if not _is_int(cnt) or int(cnt) < 0:
            raise ValueError(
                f"rtt_perturbation.selection.density_tiers[{name!r}].count must be an integer >= 0"
            )
        tiers[name] = {"fraction": [lo_f, hi_f], "count": int(cnt)}
    if sum(int(t["count"]) for t in tiers.values()) <= 0:
        raise ValueError(
            "rtt_perturbation.selection.density_tiers requires at least one tier with count > 0"
        )
    return {
        "distinct_paragraphs": True,
        "risk_aware": risk_aware,
        "min_sentences": int(min_s),
        "max_sentences": int(max_s),
        "seed": int(seed),
        "density_tiers": tiers,
    }


def _validate_rtt_type_entry(
    name: str, raw: Any, *, selection_plans: int | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"rtt_perturbation.types[{name!r}] must be an object")
    bad = sorted(set(raw) - RTT_TYPE_KEYS)
    if bad:
        raise ValueError(f"unknown rtt_perturbation.types[{name!r}] key(s): {bad}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"rtt_perturbation.types[{name!r}].enabled must be a boolean")
    rtype = raw.get("type")
    if not isinstance(rtype, str) or rtype not in RTT_TYPES:
        raise ValueError(
            f"rtt_perturbation.types[{name!r}].type must be one of {list(RTT_TYPES)}, got {rtype!r}"
        )
    if rtype == "low_resource":
        pivots = _validate_rtt_pivots(
            raw.get("pivots"), allowed=RTT_LOW_RESOURCE_LANGS,
            field=f"rtt_perturbation.types[{name!r}].pivots", low_resource=True,
        )
    else:
        pivots = _validate_rtt_pivots(
            raw.get("pivots"), allowed=RTT_SUPPORTED_LANGS,
            field=f"rtt_perturbation.types[{name!r}].pivots",
        )
    if "hops" in raw and "hop_counts" in raw:
        raise ValueError(
            f"rtt_perturbation.types[{name!r}] cannot specify both 'hops' and alias 'hop_counts'"
        )
    has_count = "count" in raw
    count_val: int | None = None
    if has_count:
        c = raw.get("count")
        if not _is_int(c) or int(c) < 0:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].count must be an integer >= 0"
            )
        count_val = int(c)
    allowed_hops = RTT_ALLOWED_HOPS[rtype]
    has_hops = "hops" in raw or "hop_counts" in raw
    hops_raw = raw.get("hops") if "hops" in raw else raw.get("hop_counts")
    if selection_plans is not None:
        # Selection mode: every enabled type is paired across the P selection plans; count is
        # optional and, when present, must equal P. single_round/low_resource hops stay 1;
        # multi_hop allows an exact per-hop dict summing to P or a hop list (seeded per plan).
        if has_count and count_val != selection_plans:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].count ({count_val}) must equal selection plan count "
                f"P={selection_plans}"
            )
        if not has_hops:
            if rtype == "multi_hop":
                hops_norm = [2, 3, 4]
            else:
                hops_norm = [1]
            return {
                "enabled": enabled, "type": rtype, "pivots": pivots,
                "count": int(selection_plans), "hops": hops_norm,
            }
        if isinstance(hops_raw, dict):
            if not hops_raw:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops object must be non-empty"
                )
            per_hop: dict[str, int] = {}
            for hk, hv in hops_raw.items():
                if not isinstance(hk, str) or not hk.isdigit() or str(int(hk)) != hk:
                    raise ValueError(
                        f"rtt_perturbation.types[{name!r}].hops key {hk!r} must be a canonical positive integer string"
                    )
                h = int(hk)
                if h not in allowed_hops:
                    raise ValueError(
                        f"rtt_perturbation.types[{name!r}].hops hop {h} not allowed for type {rtype!r}; "
                        f"allowed: {list(allowed_hops)}"
                    )
                if not _is_int(hv) or int(hv) < 0:
                    raise ValueError(
                        f"rtt_perturbation.types[{name!r}].hops[{hk!r}] must be an integer >= 0"
                    )
                per_hop[str(h)] = int(hv)
            hops_norm = {str(h): per_hop[str(h)] for h in sorted(int(x) for x in per_hop)}
            total = sum(hops_norm.values())
            if total != selection_plans:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops counts sum ({total}) must equal selection plan "
                    f"count P={selection_plans}"
                )
            return {
                "enabled": enabled, "type": rtype, "pivots": pivots,
                "count": int(selection_plans), "hops": hops_norm,
            }
        if isinstance(hops_raw, list):
            if not hops_raw:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops list must be non-empty"
                )
            seen: set[int] = set()
            hs: list[int] = []
            for h in hops_raw:
                if not _is_int(h) or int(h) not in allowed_hops:
                    raise ValueError(
                        f"rtt_perturbation.types[{name!r}].hops invalid hop {h!r} for type {rtype!r}; "
                        f"allowed: {list(allowed_hops)}"
                    )
                hi = int(h)
                if hi in seen:
                    raise ValueError(
                        f"rtt_perturbation.types[{name!r}].hops contains duplicate hop {hi}"
                    )
                seen.add(hi)
                hs.append(hi)
            return {
                "enabled": enabled, "type": rtype, "pivots": pivots,
                "count": int(selection_plans), "hops": sorted(hs),
            }
        raise ValueError(
            f"rtt_perturbation.types[{name!r}].hops must be a non-empty list of allowed hop "
            f"counts or an object mapping hop -> per-doc count"
        )
    if not has_hops:
        if count_val is None:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}] requires count and/or hops"
            )
        hops_norm: list[int] | dict[str, int] = (
            [2, 3, 4] if rtype == "multi_hop" else [1]
        )
        count_norm = count_val
    elif isinstance(hops_raw, dict):
        if not hops_raw:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].hops object must be non-empty"
            )
        per_hop: dict[str, int] = {}
        for hk, hv in hops_raw.items():
            if not isinstance(hk, str) or not hk.isdigit() or str(int(hk)) != hk:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops key {hk!r} must be a canonical positive integer string"
                )
            h = int(hk)
            if h not in allowed_hops:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops hop {h} not allowed for type {rtype!r}; "
                    f"allowed: {list(allowed_hops)}"
                )
            if not _is_int(hv) or int(hv) < 0:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops[{hk!r}] must be an integer >= 0"
                )
            per_hop[str(h)] = int(hv)
        hops_norm = {str(h): per_hop[str(h)] for h in sorted(int(x) for x in per_hop)}
        total = sum(hops_norm.values())
        if count_val is not None and count_val != total:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].count ({count_val}) != sum of hops counts ({total})"
            )
        count_norm = total if count_val is None else count_val
    elif isinstance(hops_raw, list):
        if not hops_raw:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].hops list must be non-empty"
            )
        seen: set[int] = set()
        hs: list[int] = []
        for h in hops_raw:
            if not _is_int(h) or int(h) not in allowed_hops:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops invalid hop {h!r} for type {rtype!r}; "
                    f"allowed: {list(allowed_hops)}"
                )
            hi = int(h)
            if hi in seen:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops contains duplicate hop {hi}"
                )
            seen.add(hi)
            hs.append(hi)
        if count_val is None:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].hops list requires count"
            )
        hops_norm = sorted(hs)
        count_norm = count_val
    else:
        raise ValueError(
            f"rtt_perturbation.types[{name!r}].hops must be a non-empty list of allowed hop "
            f"counts or an object mapping hop -> per-doc count"
        )
    return {
        "enabled": enabled,
        "type": rtype,
        "pivots": pivots,
        "count": int(count_norm),
        "hops": hops_norm,
    }


def _validate_rtt_types(raw: Any, *, selection_plans: int | None = None) -> dict[str, dict[str, Any]]:
    if isinstance(raw, dict):
        if not raw:
            raise ValueError("rtt_perturbation.types must be a non-empty object")
        items: list[tuple[Any, Any]] = list(raw.items())
    elif isinstance(raw, list):
        if not raw:
            raise ValueError("rtt_perturbation.types must be a non-empty list or object")
        items = []
        seen_names: set[str] = set()
        for idx, ent in enumerate(raw):
            if not isinstance(ent, dict):
                raise ValueError(f"rtt_perturbation.types[{idx}] must be an object")
            name = ent.get("name")
            if name is not None:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"rtt_perturbation.types[{idx}].name must be a non-empty string")
                ent_body = {k: v for k, v in ent.items() if k != "name"}
            else:
                typ = ent.get("type")
                name = typ if isinstance(typ, str) and typ else f"type_{idx}"
                ent_body = dict(ent)
            if name in seen_names:
                raise ValueError(f"rtt_perturbation.types contains duplicate entry name {name!r}")
            seen_names.add(str(name))
            items.append((name, ent_body))
    else:
        raise ValueError("rtt_perturbation.types must be a non-empty object or list")
    out: dict[str, dict[str, Any]] = {}
    for name, ent_raw in items:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"rtt_perturbation.types entry name must be a non-empty string, got {name!r}")
        out[name] = _validate_rtt_type_entry(name, ent_raw, selection_plans=selection_plans)
    return out


def validate_rtt_config(raw: Any, *, config_seed: int) -> dict[str, Any]:
    """Strictly validate/normalize the top-level ``rtt_perturbation`` config block.

    Legacy configs (no ``types``) return the historical normalized shape. Typed configs
    (``types`` object/list) return top-level common fields plus normalized ``types`` entries
    and ``max_attempts_per_row`` (default 12).
    """
    if not isinstance(raw, dict):
        raise ValueError("config.rtt_perturbation must be a JSON object")
    bad = sorted(set(raw) - RTT_CONFIG_KEYS)
    if bad:
        raise ValueError(f"unknown rtt_perturbation config key(s): {bad}")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("rtt_perturbation.enabled must be a boolean")
    selection: dict[str, Any] | None = None
    selection_plans: int | None = None
    if "selection" in raw:
        if "types" not in raw:
            raise ValueError("rtt_perturbation.selection requires rtt_perturbation.types (typed RTT config)")
        selection = _validate_rtt_selection(raw.get("selection"), config_seed=config_seed)
        selection_plans = sum(int(t["count"]) for t in selection["density_tiers"].values())
    typed = "types" in raw
    if typed:
        if "count" in raw or "pivots" in raw:
            raise ValueError(
                "rtt_perturbation.count/pivots cannot be combined with rtt_perturbation.types; "
                "configure per-type quotas/pivots inside types"
            )
        count = None
        pivots = None
    else:
        count = raw.get("count", 0)
        if not _is_int(count) or int(count) < 0:
            raise ValueError("rtt_perturbation.count must be an integer >= 0")
        pivots = _validate_rtt_pivots(
            raw.get("pivots", ["en", "fr"]), allowed=RTT_SUPPORTED_LANGS,
            field="rtt_perturbation.pivots",
        )
    base_tier = raw.get("base_tier", "better")
    if not isinstance(base_tier, str) or base_tier not in RTT_BASE_TIERS:
        raise ValueError(
            "rtt_perturbation.base_tier must be one of 'better', 'human', 'both' "
            f"(default 'better'), got {base_tier!r}"
        )
    provider = raw.get("provider", RTT_PROVIDER)
    if provider != RTT_PROVIDER:
        raise ValueError(f"rtt_perturbation.provider must be {RTT_PROVIDER!r}, got {provider!r}")
    min_lev = raw.get("min_levenshtein_ratio", 0.01)
    max_lev = raw.get("max_levenshtein_ratio", 0.35)
    if not _is_number(min_lev) or not (0.0 <= float(min_lev) <= 1.0):
        raise ValueError("rtt_perturbation.min_levenshtein_ratio must be a number in [0, 1]")
    if not _is_number(max_lev) or not (0.0 <= float(max_lev) <= 1.0):
        raise ValueError("rtt_perturbation.max_levenshtein_ratio must be a number in [0, 1]")
    if float(min_lev) > float(max_lev):
        raise ValueError("rtt_perturbation.min_levenshtein_ratio must be <= max_levenshtein_ratio")
    min_wl = raw.get("min_word_length_ratio", 0.6)
    max_wl = raw.get("max_word_length_ratio", 1.7)
    if not _is_number(min_wl) or float(min_wl) <= 0.0:
        raise ValueError("rtt_perturbation.min_word_length_ratio must be a positive number")
    if not _is_number(max_wl) or float(max_wl) <= 0.0:
        raise ValueError("rtt_perturbation.max_word_length_ratio must be a positive number")
    if float(min_wl) > float(max_wl):
        raise ValueError("rtt_perturbation.min_word_length_ratio must be <= max_word_length_ratio")
    seed = raw.get("seed")
    if seed is None:
        seed = config_seed
    if not _is_int(seed):
        raise ValueError("rtt_perturbation.seed must be an integer or null")
    out: dict[str, Any] = {
        "enabled": enabled,
        "base_tier": base_tier,
        "provider": provider,
    }
    if typed:
        ma = raw.get("max_attempts_per_row", RTT_MAX_ATTEMPTS)
        if not _is_int(ma) or int(ma) < 1:
            raise ValueError("rtt_perturbation.max_attempts_per_row must be an integer >= 1")
        out["types"] = _validate_rtt_types(raw.get("types"), selection_plans=selection_plans)
        out["max_attempts_per_row"] = int(ma)
        if selection is not None:
            out["selection"] = selection
    else:
        out["count"] = int(count)
        out["pivots"] = pivots
        if "max_attempts_per_row" in raw:
            ma = raw.get("max_attempts_per_row")
            if not _is_int(ma) or int(ma) < 1:
                raise ValueError("rtt_perturbation.max_attempts_per_row must be an integer >= 1")
            out["max_attempts_per_row"] = int(ma)
    out.update({
        "min_levenshtein_ratio": float(min_lev),
        "max_levenshtein_ratio": float(max_lev),
        "min_word_length_ratio": float(min_wl),
        "max_word_length_ratio": float(max_wl),
        "seed": int(seed),
    })
    return out


def rtt_type_entries(rcfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Normalized typed entries in config order (empty for legacy configs)."""
    types_cfg = rcfg.get("types")
    if isinstance(types_cfg, dict):
        return [(str(name), dict(entry)) for name, entry in types_cfg.items()]
    return []


def _slot_hops_for_type(
    type_name: str, entry: dict[str, Any], *, rseed: int, doc_id: str,
) -> list[int]:
    hops = entry.get("hops")
    count = int(entry.get("count", 0))
    if isinstance(hops, dict):
        out: list[int] = []
        for h in sorted(hops, key=int):
            out.extend([int(h)] * int(hops[h]))
        return out[:count] if len(out) >= count else out
    allowed = sorted(int(h) for h in (hops or []))
    if not allowed or count <= 0:
        return []
    if len(allowed) == 1:
        return [allowed[0]] * count
    rng = random.Random(f"{rseed}:rtt:hops:{type_name}:{entry.get('type')}:{doc_id}")
    return [int(rng.choice(allowed)) for _ in range(count)]


def selection_plan_defs(rcfg: dict[str, Any], doc_id: str | None = None) -> list[dict[str, Any]]:
    """Expand ``selection.density_tiers`` into ordered per-document plan definitions.

    Plan indices are assigned in tier config order: a tier with ``count=k`` contributes k
    consecutive plans. Total plans P = sum(tier counts). Returns ``[{plan_index, density_tier,
    fraction, selection_plan_id}]`` (empty when selection is absent).
    """
    sel = rcfg.get("selection")
    if not isinstance(sel, dict):
        return []
    out: list[dict[str, Any]] = []
    idx = 0
    for tier_name, tier in (sel.get("density_tiers") or {}).items():
        for _ in range(int(tier["count"])):
            pid = f"{doc_id}:selplan{idx}:{tier_name}" if doc_id is not None else None
            out.append({
                "plan_index": idx,
                "density_tier": str(tier_name),
                "fraction": [float(tier["fraction"][0]), float(tier["fraction"][1])],
                "selection_plan_id": pid,
            })
            idx += 1
    return out


def _selection_hops_for_plan(
    type_name: str, entry: dict[str, Any], *, rseed: int, doc_id: str, plan_index: int,
) -> int:
    hops = entry.get("hops")
    rtype = str(entry.get("type"))
    if rtype != "multi_hop":
        return 1
    if isinstance(hops, dict):
        expanded: list[int] = []
        for h in sorted(hops, key=int):
            expanded.extend([int(h)] * int(hops[h]))
        if 0 <= plan_index < len(expanded):
            return expanded[plan_index]
        raise ValueError(
            f"rtt type {type_name!r} selection hops expansion length {len(expanded)} does not cover plan {plan_index}"
        )
    allowed = sorted(int(h) for h in (hops or []))
    if not allowed:
        return 2
    if len(allowed) == 1:
        return allowed[0]
    rng = random.Random(
        f"{rseed}:rtt:selection:hops:{type_name}:{rtype}:{doc_id}:plan{plan_index}"
    )
    return int(rng.choice(allowed))


def plan_rtt_slots(rcfg: dict[str, Any], doc_id: str) -> list[dict[str, Any]]:
    """Deterministic per-document typed slot plan from normalized typed config.

    Legacy typed configs return slots in config-type order with a global ``slot_index`` and
    per-type slot index. Selection configs return plan-major paired slots: P plans per document,
    one slot per enabled type per plan, all sharing ``plan_index``/``density_tier``. Legacy
    non-typed configs return [].
    """
    slots: list[dict[str, Any]] = []
    slot_index = 0
    rseed = int(rcfg.get("seed", 13))
    if isinstance(rcfg.get("selection"), dict):
        for pdef in selection_plan_defs(rcfg, doc_id):
            plan_idx = int(pdef["plan_index"])
            for type_name, entry in rtt_type_entries(rcfg):
                if not entry.get("enabled", True):
                    continue
                slots.append({
                    "type_name": type_name,
                    "rtt_type": str(entry["type"]),
                    "hops": _selection_hops_for_plan(
                        type_name, entry, rseed=rseed, doc_id=doc_id, plan_index=plan_idx,
                    ),
                    "slot_index": slot_index,
                    "type_slot": plan_idx,
                    "plan_index": plan_idx,
                    "density_tier": str(pdef["density_tier"]),
                })
                slot_index += 1
        return slots
    for type_name, entry in rtt_type_entries(rcfg):
        if not entry.get("enabled", True):
            continue
        count = int(entry.get("count", 0))
        if count <= 0:
            continue
        hs = _slot_hops_for_type(type_name, entry, rseed=rseed, doc_id=doc_id)
        if len(hs) != count:
            raise ValueError(
                f"rtt type {type_name!r} slot hop plan length {len(hs)} != count {count}"
            )
        for local_idx, h in enumerate(hs):
            slots.append({
                "type_name": type_name,
                "rtt_type": str(entry["type"]),
                "hops": int(h),
                "slot_index": slot_index,
                "type_slot": local_idx,
            })
            slot_index += 1
    return slots


def rtt_typed_requested_per_doc(rcfg: dict[str, Any]) -> int:
    if isinstance(rcfg.get("selection"), dict):
        p = sum(int(t["count"]) for t in rcfg["selection"]["density_tiers"].values())
        enabled_types = sum(1 for _n, e in rtt_type_entries(rcfg) if e.get("enabled", True))
        return p * enabled_types
    return sum(
        int(entry.get("count", 0))
        for _name, entry in rtt_type_entries(rcfg)
        if entry.get("enabled", True)
    )


def _span_conflict(s1: int, e1: int, s2: int, e2: int) -> bool:
    return s1 < e2 and s2 < e1


def eligible_rtt_sentences(text: str, excluded_spans: list[tuple[int, int]] | None = None) -> list[Any]:
    """Unique prose-like sentences (10-40 CJK-aware words) not overlapping excluded spans."""
    sents = legacy_prose_sentences(text, min_words=8)
    counts = Counter(s.text for s in sents)
    excluded = list(excluded_spans or [])
    out: list[Any] = []
    for s in sents:
        t = s.text
        if not _is_prose_like(t):
            continue
        if counts[t] != 1 or text.count(t) != 1:
            continue
        wc = word_count(t)
        if not (RTT_PROSE_MIN_WORDS <= wc <= RTT_PROSE_MAX_WORDS):
            continue
        if any(_span_conflict(int(s.start), int(s.end), int(xs), int(xe)) for xs, xe in excluded):
            continue
        out.append(s)
    return out


_PARAGRAPH_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Return paragraph spans on blank-line boundaries (robust to ``\\r\\n``/lone ``\\r``/whitespace lines).

    A paragraph is a maximal run of non-whitespace lines; its span covers from the start of its
    first line to the end of its last non-whitespace line (internal line breaks included, trailing
    blank lines excluded). Empty/whitespace-only paragraphs are skipped.
    """
    spans: list[tuple[int, int]] = []
    if not text:
        return spans
    n = len(text)
    pos = 0
    start: int | None = None
    end: int = 0
    while pos < n:
        m = _PARAGRAPH_LINE_RE.match(text, pos)
        if m is None:
            break
        raw = m.group(0)
        nxt = m.end()
        if nxt <= pos:
            break
        content = raw.rstrip("\r\n")
        if content.strip():
            if start is None:
                start = pos
            end = pos + len(content)
        elif start is not None:
            spans.append((start, end))
            start = None
        pos = nxt
    if start is not None:
        spans.append((start, end))
    return spans


def sentence_paragraph_index(sentence_start: int, spans: list[tuple[int, int]]) -> int | None:
    """Paragraph index containing ``sentence_start`` (``None`` if outside all paragraph spans)."""
    for idx, (ps, pe) in enumerate(spans):
        if ps <= sentence_start < pe:
            return idx
    return None


def eligibility_rtt_candidates(text: str) -> list[dict[str, Any]]:
    """Eligible RTT sentences mapped to paragraph indices (document order)."""
    spans = paragraph_spans(text)
    out: list[dict[str, Any]] = []
    for sent in eligible_rtt_sentences(text):
        pidx = sentence_paragraph_index(int(sent.start), spans)
        if pidx is None:
            continue
        out.append({
            "sentence": sent,
            "source_sentence": str(sent.text),
            "segment_start": int(sent.start),
            "segment_end": int(sent.end),
            "paragraph_index": int(pidx),
        })
    return out


def rtt_risk_features(sentence_text: str) -> dict[str, Any]:
    """Language-agnostic safe sentence risk proxies (see RISK_WEIGHTS)."""
    tokens = sentence_text.split()
    proper = 0
    for tok in tokens[1:]:
        stripped = tok.strip(".,;:()[]\"'\u201c\u201d\u2018\u2019\u00ab\u00bb\u2014\u2013")
        alpha = next((ch for ch in stripped if ch.isalpha()), None)
        if alpha is not None and alpha.isupper():
            proper += 1
    digit_count = sum(1 for ch in sentence_text if ch.isdigit())
    punct_count = sum(1 for ch in sentence_text if ch in RISK_PUNCTUATION)
    wc = int(word_count(sentence_text))
    length_score = round(min(max(wc, 0), RISK_LENGTH_CAP) / RISK_LENGTH_CAP, 4)
    return {
        "digit_count": int(digit_count),
        "proper_noun_count": int(proper),
        "punctuation_count": int(punct_count),
        "word_count": wc,
        "length_score": length_score,
    }


def rtt_risk_score(features: dict[str, Any]) -> float:
    return round(
        RISK_WEIGHTS["digit_count"] * int(features["digit_count"])
        + RISK_WEIGHTS["proper_noun_count"] * int(features["proper_noun_count"])
        + RISK_WEIGHTS["punctuation_count"] * int(features["punctuation_count"])
        + RISK_WEIGHTS["length_score"] * float(features["length_score"]),
        6,
    )


def sample_selection_target(
    rcfg: dict[str, Any], doc_id: str, plan_def: dict[str, Any], n_eligible: int,
    n_paragraphs: int,
) -> int:
    """Deterministic tier target count for one plan.

    Uniform integer in ``[ceil(lo*N), floor(hi*N)]`` inclusive; when the interval is empty
    (``floor(hi*N) < ceil(lo*N)``) we fall back to ``ceil(lo*N)``. The sampled value is then
    clamped to ``[min_sentences, max_sentences]`` and to the available distinct paragraphs
    (``target = min(target, n_paragraphs)``).
    """
    sel = rcfg["selection"]
    plan_index = int(plan_def["plan_index"])
    lo, hi = (float(plan_def["fraction"][0]), float(plan_def["fraction"][1]))
    lower = math.ceil(lo * n_eligible)
    upper = math.floor(hi * n_eligible)
    if upper < lower:
        upper = lower
    rng = random.Random(
        f"{int(sel['seed'])}:rtt:selection:target:{doc_id}:plan{plan_index}"
    )
    sampled = int(rng.randint(lower, upper)) if upper >= lower else int(lower)
    target = max(int(sel["min_sentences"]), min(int(sel["max_sentences"]), sampled))
    target = min(target, int(n_paragraphs))
    return max(0, int(target))


def _canonical_candidate(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_sentence": str(c["source_sentence"]),
        "segment_start": int(c["segment_start"]),
        "segment_end": int(c["segment_end"]),
        "paragraph_index": int(c["paragraph_index"]),
        "selection_rank": int(c["selection_rank"]),
        "risk_score": float(c["risk_score"]),
        "risk_features": dict(c["risk_features"]),
    }


def compute_selection_plan(
    rcfg: dict[str, Any], doc_id: str, plan_def: dict[str, Any], base_text: str,
    *, prior_used_spans: set[tuple[int, int]] | list[tuple[int, int]] | None = None,
    prior_used_paragraphs: set[int] | list[int] | None = None,
) -> dict[str, Any]:
    """Compute shared deterministic selection metadata for one plan on one base text.

    Returns eligible counts, sampled target, initial selected sentences (shared across RTT
    types paired on the plan), the full ranked candidate list (used for per-segment retries),
    and updated prior-use state. Disjoint sentence spans across plans of the same base are
    preferred whenever enough fresh paragraphs exist.
    """
    sel = rcfg["selection"]
    seed = int(sel["seed"])
    risk_aware = bool(sel["risk_aware"])
    plan_index = int(plan_def["plan_index"])
    cands = eligibility_rtt_candidates(base_text)
    n_eligible = len(cands)
    paragraphs = sorted({int(c["paragraph_index"]) for c in cands})
    n_paragraphs = len(paragraphs)
    if n_eligible == 0 or n_paragraphs == 0:
        return {
            "eligible_sentences": 0, "eligible_paragraphs": 0,
            "target_sentences": 0, "target_fraction": 0.0,
            "initial_selected": [], "ranked_candidates": [],
            "used_spans_after": sorted(set(prior_used_spans or [])),
            "used_paragraphs_after": sorted(set(prior_used_paragraphs or [])),
            "skipped_reason": "no_eligible_sentence",
        }
    target = sample_selection_target(rcfg, doc_id, plan_def, n_eligible, n_paragraphs)
    tie_rng = random.Random(f"{seed}:rtt:selection:rank:{doc_id}:plan{plan_index}")
    ranked: list[dict[str, Any]] = []
    for c in cands:
        feats = rtt_risk_features(c["source_sentence"])
        score = rtt_risk_score(feats)
        ranked.append({
            "source_sentence": c["source_sentence"],
            "segment_start": c["segment_start"],
            "segment_end": c["segment_end"],
            "paragraph_index": c["paragraph_index"],
            "risk_score": score,
            "risk_features": feats,
            "tie_break": tie_rng.random(),
        })
    if risk_aware:
        ranked.sort(key=lambda c: (-c["risk_score"], c["tie_break"], c["segment_start"], c["segment_end"]))
    else:
        ranked.sort(key=lambda c: (c["tie_break"], c["segment_start"], c["segment_end"]))
    for i, c in enumerate(ranked):
        c["selection_rank"] = i
    prior_spans = {(int(s), int(e)) for s, e in (prior_used_spans or [])}
    prior_paras = {int(p) for p in (prior_used_paragraphs or [])}
    fresh_paras = set(paragraphs) - prior_paras
    chosen: set[int] = set()
    selected: list[dict[str, Any]] = []

    def _take(candidates_iter: list[dict[str, Any]]) -> None:
        for c in candidates_iter:
            if len(selected) >= target:
                return
            p = int(c["paragraph_index"])
            if p in chosen:
                continue
            selected.append(c)
            chosen.add(p)

    if len(fresh_paras) >= target:
        _take([c for c in ranked if c["paragraph_index"] in fresh_paras])
    else:
        _take([c for c in ranked if c["paragraph_index"] in fresh_paras])
        if len(selected) < target:
            remaining = [c for c in ranked if c["paragraph_index"] not in chosen]
            remaining.sort(key=lambda c: (
                (int(c["segment_start"]), int(c["segment_end"])) in prior_spans,
                int(c["selection_rank"]),
            ))
            _take(remaining)
    selected_sorted = sorted(selected, key=lambda c: (c["segment_start"], c["segment_end"]))
    initial_selected = [_canonical_candidate(c) for c in selected_sorted]
    ranked_canonical = [_canonical_candidate(c) for c in ranked]
    used_spans_after = sorted(prior_spans | {(int(c["segment_start"]), int(c["segment_end"])) for c in selected})
    used_paras_after = sorted(prior_paras | {int(c["paragraph_index"]) for c in selected})
    return {
        "eligible_sentences": n_eligible,
        "eligible_paragraphs": n_paragraphs,
        "target_sentences": int(target),
        "target_fraction": round(int(target) / n_eligible, 6),
        "initial_selected": initial_selected,
        "ranked_candidates": ranked_canonical,
        "used_spans_after": used_spans_after,
        "used_paragraphs_after": used_paras_after,
        "skipped_reason": None,
    }


def compute_document_selection_plans(
    rcfg: dict[str, Any], doc_id: str, base_texts: dict[str, str], base_ids: list[str],
) -> dict[int, dict[str, Any]]:
    """Compute all plans for one document (shared by builder and validator)."""
    defs = selection_plan_defs(rcfg, doc_id)
    if not base_ids:
        return {}
    state: dict[str, tuple[set[tuple[int, int]], set[int]]] = {}
    out: dict[int, dict[str, Any]] = {}
    for pdef in defs:
        pidx = int(pdef["plan_index"])
        bid = str(base_ids[pidx % len(base_ids)])
        prior_spans, prior_paras = state.get(bid, (set(), set()))
        res = compute_selection_plan(
            rcfg, doc_id, pdef, str(base_texts[bid]),
            prior_used_spans=prior_spans, prior_used_paragraphs=prior_paras,
        )
        state[bid] = (
            {(int(s), int(e)) for s, e in res["used_spans_after"]},
            {int(p) for p in res["used_paragraphs_after"]},
        )
        out[pidx] = {"plan_def": pdef, "base_record_id": bid, "plan": res}
    return out


def _language_sanity(text: str, lang: str) -> bool:
    if not text or "\n" in text or "\r" in text:
        return False
    if not any(ch.isalpha() for ch in text):
        return False
    ranges = _SCRIPT_RANGES.get(lang)
    if ranges is not None:
        if not any(lo <= ord(ch) <= hi for ch in text for lo, hi in ranges):
            return False
    return True


def _levenshtein_roundtrip(source_sentence: str, back: str) -> float:
    return round(float(levenshtein_ratio(source_sentence, back)), 6)


def _word_length_roundtrip(source_sentence: str, back: str) -> tuple[int, int, float]:
    in_words = max(1, int(word_count(source_sentence)))
    out_words = max(1, int(word_count(back)))
    return in_words, out_words, round(out_words / in_words, 6)


def _similarity_roundtrip(source_sentence: str, back: str) -> float:
    return round(
        difflib.SequenceMatcher(None, source_sentence, back, autojunk=False).ratio(), 4
    )


class RttProviderError(RuntimeError):
    """Raised when the local RTT provider (Argos Translate) cannot be loaded/used."""


# Each loaded Argos CTranslate2 model reserves ~1 GB of virtual address space on Windows.
# Keeping every installed direction loaded at once (22 direct packs) exhausts the commit limit
# during full typed/multi-hop RTT builds with "bad allocation"; an LRU cap of 8 direct
# package models keeps memory bounded while reloading evicted models lazily on demand.
ARGOS_MAX_LOADED_MODELS = 8


class RttTranslationCache:
    """Disk cache of local RTT translations keyed by provider/direction/text/model versions."""

    def __init__(self, cache_dir: Path | str | None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"rtt-{key}.json"

    @staticmethod
    def key(provider: str, source_lang: str, target_lang: str, text: str,
            model_version: str | None) -> str:
        payload = {
            "provider": provider, "source_lang": source_lang, "target_lang": target_lang,
            "text": text, "model_version": model_version,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> str | None:
        p = self._path(key)
        if p is None or not p.exists():
            return None
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - corrupted cache entry is a miss
            return None
        val = obj.get("translation")
        return val if isinstance(val, str) else None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        p = self._path(key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)


class ArgosTranslator:
    """Lazy local Argos Translate adapter.

    ``argostranslate`` is imported only when this class is instantiated. An explicit package
    directory takes precedence over Argos's process-wide settings.
    """

    provider = RTT_PROVIDER

    def __init__(self, *, packages_dir: Path | str | None = None):
        # Argos 1.9 packages ship legacy Stanza tokenizers that current PyTorch releases refuse to
        # unpickle. Set MiniSBD before importing translate: spaCy mode downloads models on import.
        try:
            from argostranslate import package as argos_package
            from argostranslate import settings

            settings.chunk_type = settings.ChunkType.MINISBD
            settings.model_provider = settings.ModelProvider.OPENNMT
            if packages_dir is not None:
                directory = Path(packages_dir).resolve()
                directory.mkdir(parents=True, exist_ok=True)
                settings.package_dirs = [directory]
            from argostranslate import translate as argos_translate

            argos_translate.get_installed_languages.cache_clear()
            argos_translate.installed_translates.clear()
        except Exception as exc:  # noqa: BLE001
            raise RttProviderError(
                f"Cannot initialize local Argos Translate; run `uv sync --locked`: {exc}"
            ) from exc
        self._package = argos_package
        self._translate = argos_translate
        self._loaded: dict[tuple[str, str], Any] = {}
        self._versions: dict[str, str] | None = None
        self._recent_packages: dict[str, None] = {}
        self.max_loaded_models = ARGOS_MAX_LOADED_MODELS

    def prepare(self, packages: Path, languages: set[str], *, offline: bool) -> None:
        from .argos_models import ensure_packs, ensure_splitter

        ensure_packs(packages, languages, offline=offline)
        self._translate.get_installed_languages()
        # Give MiniSBD absolute filenames instead of language codes so even a later cache
        # deletion cannot trigger a network download inside lazy_detector().
        for tr in self._installed_package_translations().values():
            if tr.pkg.from_code in languages and tr.pkg.to_code in languages:
                splitter = tr.sentencizer
                if not Path(splitter.lang).is_absolute():
                    splitter.lang = str(ensure_splitter(packages.parent / "minisbd", splitter.lang, offline=offline))

    def installed_versions(self) -> dict[str, str]:
        if self._versions is None:
            out: dict[str, str] = {}
            try:
                pkgs = self._package.get_installed_packages()
            except Exception as exc:  # noqa: BLE001
                raise RttProviderError(f"failed to read installed Argos packages: {exc}") from exc
            for p in pkgs:
                src = getattr(p, "from_code", None)
                tgt = getattr(p, "to_code", None)
                if not src or not tgt or src == tgt:
                    continue
                # Ignore sentence-boundary-detection packages (no real from/to language pair).
                if str(getattr(p, "type", "")).lower() in ("sbd", "sentence_boundary_detection"):
                    continue
                out[f"{src}->{tgt}"] = str(getattr(p, "package_version", "") or "")
            self._versions = out
        return dict(self._versions)

    def is_available(self, source_lang: str, target_lang: str) -> bool:
        return self.model_version(source_lang, target_lang) is not None

    def model_version(self, source_lang: str, target_lang: str) -> str | None:
        versions = self.installed_versions()
        direct = versions.get(f"{source_lang}->{target_lang}")
        if direct:
            return direct
        # Argos returns a CompositeTranslation for a non-English pair when a->en and en->b are
        # installed; expose a deterministic non-empty version descriptor containing both legs.
        if source_lang != "en" and target_lang != "en" and source_lang != target_lang:
            va = versions.get(f"{source_lang}->en")
            vb = versions.get(f"en->{target_lang}")
            if va and vb:
                return f"composite:{source_lang}->en@{va}+en->{target_lang}@{vb}"
        return None

    @staticmethod
    def _direct_package_keys(tr: Any) -> list[str]:
        """Return direct package keys (``src-tgt``) needed by a (possibly composite) translation."""
        keys: list[str] = []
        seen: set[int] = set()

        def walk(obj: Any) -> None:
            oid = id(obj)
            if oid in seen:
                return
            seen.add(oid)
            t1 = getattr(obj, "t1", None)
            t2 = getattr(obj, "t2", None)
            if t1 is not None and t2 is not None:
                walk(t1)
                walk(t2)
                return
            underlying = getattr(obj, "underlying", None)
            if underlying is not None:
                walk(underlying)
                return
            pkg = getattr(obj, "pkg", None)
            src = getattr(getattr(obj, "from_lang", None), "code", None)
            tgt = getattr(getattr(obj, "to_lang", None), "code", None)
            if pkg is not None and src and tgt:
                key = f"{src}-{tgt}"
                if key not in keys:
                    keys.append(key)

        walk(tr)
        return keys

    def _installed_package_translations(self) -> dict[str, Any]:
        """Map Argos direct ``package_key`` -> PackageTranslation holding the native translator."""
        out: dict[str, Any] = {}
        for rec in getattr(self._translate, "installed_translates", None) or []:
            pkey = str(getattr(rec, "package_key", "") or "")
            cached = getattr(rec, "cached_translation", None)
            underlying = getattr(cached, "underlying", None)
            if pkey and underlying is not None and hasattr(underlying, "translator"):
                out[pkey] = underlying
        return out

    @staticmethod
    def _release_package_model(pkg_tr: Any) -> None:
        """Drop cached native CTranslate2/ONNX model handles; Argos reloads them lazily."""
        if getattr(pkg_tr, "translator", None) is not None:
            pkg_tr.translator = None
        sentencizer = getattr(pkg_tr, "sentencizer", None)
        if sentencizer is not None and getattr(sentencizer, "detector", None) is not None:
            sentencizer.detector = None

    def _limit_loaded_models(self, tr: Any) -> None:
        """Evict least-recently-used direct package models before loading newer directions."""
        if not hasattr(self, "_recent_packages"):
            self._recent_packages = {}
        max_loaded = max(1, int(getattr(self, "max_loaded_models", ARGOS_MAX_LOADED_MODELS)))
        used = self._direct_package_keys(tr)
        for key in used:
            self._recent_packages.pop(key, None)
            self._recent_packages[key] = None
        models = self._installed_package_translations()
        loaded = {
            key for key, pkg_tr in models.items()
            if getattr(pkg_tr, "translator", None) is not None
        }
        required = set(used)
        for key in list(self._recent_packages):
            if len(loaded | required) <= max_loaded:
                break
            if key in required or key not in loaded:
                continue
            self._release_package_model(models[key])
            loaded.discard(key)
            self._recent_packages.pop(key, None)
        for key in sorted(loaded - required):
            if len(loaded | required) <= max_loaded:
                break
            self._release_package_model(models[key])
            loaded.discard(key)

    def _release_all_models(self) -> None:
        for pkg_tr in self._installed_package_translations().values():
            self._release_package_model(pkg_tr)
        if hasattr(self, "_recent_packages"):
            self._recent_packages.clear()

    def translate(self, source_lang: str, target_lang: str, text: str) -> str:
        key = (source_lang, target_lang)
        tr = self._loaded.get(key)
        if tr is None:
            try:
                tr = self._translate.get_translation_from_codes(source_lang, target_lang)
            except Exception as exc:  # noqa: BLE001
                raise RttProviderError(
                    f"Argos translation {source_lang}->{target_lang} unavailable: {exc}"
                ) from exc
            if tr is None:
                raise RttProviderError(
                    f"Argos translation {source_lang}->{target_lang} is not installed "
                    "(install the language pack first)"
                )
            self._loaded[key] = tr
        self._limit_loaded_models(tr)
        try:
            return str(tr.translate(text))
        except (MemoryError, RuntimeError) as exc:
            msg = str(exc).lower()
            if isinstance(exc, MemoryError) or "bad allocation" in msg:
                # Recover from a transient native allocation failure once by releasing every
                # cached Argos model (the failing direction reloads lazily) and retrying.
                self._release_all_models()
                gc.collect()
                try:
                    self._limit_loaded_models(tr)
                    return str(tr.translate(text))
                except Exception as retry_exc:  # noqa: BLE001
                    raise RttProviderError(
                        f"Argos translation {source_lang}->{target_lang} failed: {retry_exc}"
                    ) from retry_exc
            raise RttProviderError(
                f"Argos translation {source_lang}->{target_lang} failed: {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise RttProviderError(
                f"Argos translation {source_lang}->{target_lang} failed: {exc}"
            ) from exc


def _translate_cached(
    translator: Any,
    cache: RttTranslationCache,
    provider: str,
    source_lang: str,
    target_lang: str,
    text: str,
) -> tuple[str, bool, str]:
    version = translator.model_version(source_lang, target_lang)
    if version is None:
        raise RttProviderError(
            f"Argos translation {source_lang}->{target_lang} is not installed"
        )
    version = str(version)
    key = cache.key(provider, source_lang, target_lang, text, version)
    cached = cache.get(key)
    if cached is not None:
        cache.hits += 1
        return cached, True, version
    cache.misses += 1
    translated = translator.translate(source_lang, target_lang, text)
    cache.put(key, {
        "provider": provider, "source_lang": source_lang, "target_lang": target_lang,
        "text": text, "model_version": version, "translation": translated,
    })
    return translated, False, version


def _direct_translation_available(translator: Any, source_lang: str, target_lang: str) -> bool:
    """Direct installed direction check used by legacy (non-typed) RTT configs."""
    installed = getattr(translator, "installed_versions", None)
    if callable(installed):
        try:
            vers = installed()
        except Exception:  # noqa: BLE001
            return False
        if isinstance(vers, dict):
            return bool(vers.get(f"{source_lang}->{target_lang}"))
    is_avail = getattr(translator, "is_available", None)
    return bool(is_avail(source_lang, target_lang)) if callable(is_avail) else False


def _eligible_rtt_bases(
    base_rows: list[dict[str, Any]], base_tier: str,
) -> list[dict[str, Any]]:
    """Ordered per-document eligible bases: list of {doc fields, bases: [row, ...]}."""
    all_better_candidates = [
        r for r in base_rows
        if r.get("candidate_kind") == "better" or str(r.get("base_tier")) == "better"
    ]
    all_better_ids = {id(r) for r in all_better_candidates}
    human_rows = [
        r for r in base_rows
        if id(r) not in all_better_ids and (r.get("candidate_kind") == "human" or str(r.get("base_tier")) == "human")
    ]
    human_text_by_doc = {
        str(r.get("doc_id")): str(r.get("candidate_text"))
        for r in human_rows if isinstance(r.get("candidate_text"), str)
    }
    better_rows = [
        r for r in all_better_candidates
        if is_eligible_better_row(r, human_text=human_text_by_doc.get(str(r.get("doc_id"))))
    ]
    better_by_doc = {str(r.get("doc_id")): r for r in better_rows}
    docs: list[dict[str, Any]] = []
    for h in human_rows:
        did = str(h.get("doc_id"))
        b = better_by_doc.get(did)
        if base_tier == "human":
            bases = [h]
        elif base_tier == "both":
            bases = [h, b] if b is not None else [h]
        else:
            bases = [b if b is not None else h]
        docs.append({
            "doc_id": did, "anchor_id": h.get("anchor_id"), "lang": h.get("lang"),
            "bases": bases,
        })
    return docs


def build_rtt_rows(
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    *,
    deterministic_neg_rows: list[dict[str, Any]] | None = None,
    llm_neg_rows: list[dict[str, Any]] | None = None,
    translator: Any = None,
    cache_dir: Path | str | None = None,
    argos_packages_dir: Path | str | None = None,
    max_attempts: int | None = None,
    progress: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate pending-audit round-trip-translation negative rows (local Argos).

    Legacy configs (no ``types``) generate exactly the historical single-round rows/schema.
    Typed configs support ``single_round``, ``multi_hop`` and ``low_resource`` entries with
    per-document type/hop quotas, multi-hop pivot chains and composite Argos descriptors.
    """
    rcfg = validate_rtt_config(cfg.get("rtt_perturbation", DEFAULT_RTT_CONFIG), config_seed=seed)
    if isinstance(rcfg.get("selection"), dict):
        return _build_rtt_selection_rows(
            anchors, base_rows, langs, rcfg, seed,
            deterministic_neg_rows=deterministic_neg_rows, llm_neg_rows=llm_neg_rows,
            translator=translator, cache_dir=cache_dir, argos_packages_dir=argos_packages_dir,
            max_attempts=max_attempts, progress=progress,
        )
    typed = "types" in rcfg
    entries = rtt_type_entries(rcfg)
    enabled = bool(rcfg["enabled"])
    if typed:
        count = rtt_typed_requested_per_doc(rcfg)
        active = enabled and count > 0
        pivots: list[str] = []
        for _name, entry in entries:
            for p in entry.get("pivots") or []:
                if p not in pivots:
                    pivots.append(p)
        effective_max_attempts = (
            int(max_attempts) if max_attempts is not None
            else int(rcfg.get("max_attempts_per_row", RTT_MAX_ATTEMPTS))
        )
    else:
        count = int(rcfg["count"])
        active = enabled and count > 0
        pivots = list(rcfg["pivots"])
        effective_max_attempts = (
            int(max_attempts) if max_attempts is not None
            else int(rcfg.get("max_attempts_per_row", RTT_MAX_ATTEMPTS))
        )
    provider = rcfg["provider"]
    base_tier = rcfg["base_tier"]
    rseed = int(rcfg["seed"])
    config_info = dict(rcfg)
    docs_plan = _eligible_rtt_bases(base_rows, base_tier)
    info: dict[str, Any] = {
        "enabled": enabled, "count": count, "base_tier": base_tier, "provider": provider,
        "pivots": pivots, "config": config_info,
        "docs_total": len(docs_plan), "docs_covered": 0,
        "total_requested": (count * len(docs_plan)) if active else 0,
        "total_generated": 0, "total_shortfall": (count * len(docs_plan)) if active else 0,
        "attempts_total": 0, "skip_counts": {}, "by_pivot": {}, "by_lang": {},
        "by_base_tier": {}, "model_versions": {}, "cache": {"hits": 0, "misses": 0},
        "per_doc": {},
        "cost_usd": 0.0, "note": "",
    }
    if typed:
        info.update({
            "max_attempts_per_row": effective_max_attempts,
            "by_type": {}, "by_hops": {}, "by_pivot_chain": {},
            "type_stats": {}, "hop_stats": {},
        })
    if not active:
        if not enabled:
            info["note"] = (
                "rtt_perturbation disabled/zero: 0 RTT rows generated, no local Argos calls."
            )
        else:
            info["note"] = (
                "rtt_perturbation count=0: 0 RTT rows generated, no local Argos calls."
            )
        return [], info

    if translator is None:
        translator = ArgosTranslator(packages_dir=argos_packages_dir)
    cache = RttTranslationCache(cache_dir)
    try:
        model_versions = translator.installed_versions()
    except Exception as exc:  # noqa: BLE001
        raise RttProviderError(f"failed to read RTT provider model versions: {exc}") from exc
    if not isinstance(model_versions, dict):
        model_versions = {}
    info["model_versions"] = {str(k): str(v) for k, v in sorted(model_versions.items())}
    info["cache"] = {"hits": 0, "misses": 0, "dir": str(cache_dir) if cache_dir else None}

    seen_texts_by_base: dict[str, set[str]] = {}
    for b in base_rows:
        seen_texts_by_base[str(b["record_id"])] = {str(b["candidate_text"])}
    for r in [*(deterministic_neg_rows or []), *(llm_neg_rows or [])]:
        bid = str(r.get("base_record_id"))
        if bid in seen_texts_by_base:
            seen_texts_by_base[bid].add(str(r.get("candidate_text")))

    rows_out: list[dict[str, Any]] = []
    used_spans_by_base: dict[str, list[tuple[int, int]]] = {}
    seq_by_base: Counter[str] = Counter()

    for doc_plan in docs_plan:
        aid = str(doc_plan["anchor_id"])
        lang = str(doc_plan["lang"])
        did = str(doc_plan["doc_id"])
        bases = list(doc_plan["bases"])
        if typed:
            slots = plan_rtt_slots(rcfg, did)
            requested_doc = len(slots)
        else:
            slots = [{
                "type_name": "legacy", "rtt_type": None, "hops": 1,
                "slot_index": s, "type_slot": s,
            } for s in range(count)]
            requested_doc = count
        doc_stats: dict[str, Any] = {
            "anchor_id": aid, "lang": lang, "base_record_ids": [str(b["record_id"]) for b in bases],
            "requested": requested_doc, "generated": 0, "shortfall": 0,
            "attempts_total": 0, "skip_counts": {}, "pivot_counts": {},
            "record_ids": [], "eligible_sentence_counts": {}, "pivots_available": {},
        }
        doc_skip: Counter = Counter()
        doc_pivots: Counter = Counter()
        doc_chains: Counter = Counter()
        doc_attempts = 0
        doc_rows: list[dict[str, Any]] = []
        doc_type_detail: dict[str, dict[str, Any]] = {}
        doc_hop_detail: dict[str, dict[str, Any]] = {}
        if typed:
            for slot in slots:
                kt, kh = str(slot["rtt_type"]), str(slot["hops"])
                if kt not in doc_type_detail:
                    doc_type_detail[kt] = {
                        "requested": 0, "generated": 0, "shortfall": 0,
                        "attempts_total": 0, "skip_counts": {},
                    }
                if kh not in doc_hop_detail:
                    doc_hop_detail[kh] = {
                        "requested": 0, "generated": 0, "shortfall": 0,
                        "attempts_total": 0, "skip_counts": {},
                    }
                doc_type_detail[kt]["requested"] += 1
                doc_hop_detail[kh]["requested"] += 1

        def _record_attempt(
            slot: dict[str, Any], _typed: bool = typed,
            _by_type: dict[str, dict[str, Any]] = doc_type_detail,
            _by_hops: dict[str, dict[str, Any]] = doc_hop_detail,
        ) -> None:
            nonlocal doc_attempts
            doc_attempts += 1
            if _typed:
                kt, kh = str(slot["rtt_type"]), str(slot["hops"])
                _by_type[kt]["attempts_total"] += 1
                _by_hops[kh]["attempts_total"] += 1

        def _record_skip(
            slot: dict[str, Any], reason: str, _typed: bool = typed,
            _skip: Counter = doc_skip,
            _by_type: dict[str, dict[str, Any]] = doc_type_detail,
            _by_hops: dict[str, dict[str, Any]] = doc_hop_detail,
        ) -> None:
            _skip[reason] += 1
            if _typed:
                kt, kh = str(slot["rtt_type"]), str(slot["hops"])
                for det in (_by_type[kt], _by_hops[kh]):
                    det["skip_counts"][reason] = int(det["skip_counts"].get(reason, 0)) + 1

        for b in bases:
            doc_stats["eligible_sentence_counts"][str(b["record_id"])] = len(
                eligible_rtt_sentences(str(b["candidate_text"]), used_spans_by_base.get(str(b["record_id"])))
            )
            doc_stats["pivots_available"][str(b["record_id"])] = [
                p for p in pivots
                if p != lang and (
                    _direct_translation_available(translator, lang, p)
                    and _direct_translation_available(translator, p, lang)
                    if not typed else
                    translator.is_available(lang, p) and translator.is_available(p, lang)
                )
            ]

        for slot in slots:
            slot_idx = int(slot["slot_index"])
            base = bases[slot_idx % len(bases)]
            bid = str(base["record_id"])
            base_text = str(base["candidate_text"])
            tier = str(base["base_tier"])
            rtt_type: str | None = None
            hops = 1
            chain: list[str] = []
            hop_dirs: list[str] = []
            if not typed:
                # Historical legacy single-round pivot/sentence/seed behavior (byte-compatible).
                valid_pivots = [
                    p for p in pivots
                    if p != lang and _direct_translation_available(translator, lang, p)
                    and _direct_translation_available(translator, p, lang)
                ]
                if not valid_pivots:
                    doc_attempts += 1
                    doc_skip["no_available_pivot"] += 1
                    continue
                pivot_rng = random.Random(f"{rseed}:rtt:pivot:{bid}:slot{slot_idx}")
                pivot = pivot_rng.choice(sorted(valid_pivots))
                chain = [pivot]
                hops = 1
                hop_dirs = [f"{lang}->{pivot}", f"{pivot}->{lang}"]
                sent_order = eligible_rtt_sentences(base_text, used_spans_by_base.get(bid))
                if not sent_order:
                    doc_attempts += 1
                    doc_skip["no_eligible_sentence"] += 1
                    continue
                rng = random.Random(f"{rseed}:rtt:{bid}:slot{slot_idx}:sentences")
                rng.shuffle(sent_order)
            else:
                rtt_type = str(slot["rtt_type"])
                hops = int(slot["hops"])
                entry = rcfg["types"][str(slot["type_name"])]
                entry_pivots = [str(p) for p in entry["pivots"]]
                if rtt_type in ("single_round", "low_resource"):
                    valid_pivots = [
                        p for p in entry_pivots
                        if p != lang and translator.is_available(lang, p) and translator.is_available(p, lang)
                    ]
                    if not valid_pivots:
                        _record_attempt(slot)
                        _record_skip(slot, "no_available_pivot")
                        continue
                    chain_rng = random.Random(
                        f"{rseed}:rtt:pivot:{slot['type_name']}:{rtt_type}:{bid}:slot{slot_idx}"
                    )
                    pivot = chain_rng.choice(sorted(valid_pivots))
                    chain = [pivot]
                    hop_dirs = [f"{lang}->{pivot}", f"{pivot}->{lang}"]
                else:
                    pool = sorted({p for p in entry_pivots if p != lang})
                    if len(pool) < hops:
                        _record_attempt(slot)
                        _record_skip(slot, "no_available_chain")
                        continue
                    valid_chains: list[tuple[str, ...]] = []
                    for combo in itertools.permutations(pool, hops):
                        seq_langs = [lang, *combo, lang]
                        if all(
                            translator.is_available(seq_langs[k], seq_langs[k + 1])
                            for k in range(len(seq_langs) - 1)
                        ):
                            valid_chains.append(combo)
                    if not valid_chains:
                        _record_attempt(slot)
                        _record_skip(slot, "no_available_chain")
                        continue
                    chain_rng = random.Random(
                        f"{rseed}:rtt:chain:{slot['type_name']}:{rtt_type}:{bid}:"
                        f"slot{slot_idx}:hops{hops}"
                    )
                    chain = list(chain_rng.choice(valid_chains))
                    hop_dirs = (
                        [f"{lang}->{chain[0]}"]
                        + [f"{chain[k]}->{chain[k + 1]}" for k in range(len(chain) - 1)]
                        + [f"{chain[-1]}->{lang}"]
                    )
                sent_order = eligible_rtt_sentences(base_text, used_spans_by_base.get(bid))
                if not sent_order:
                    _record_attempt(slot)
                    _record_skip(slot, "no_eligible_sentence")
                    continue
                sent_rng = random.Random(f"{rseed}:rtt:{rtt_type}:{bid}:slot{slot_idx}:sentences")
                sent_rng.shuffle(sent_order)

            leg_pairs: list[tuple[str, str]] = []
            for dkey in hop_dirs:
                src_l, _, tgt_l = dkey.partition("->")
                leg_pairs.append((src_l, tgt_l))
            accepted_row: dict[str, Any] | None = None
            for attempt_idx, sent in enumerate(sent_order[:max(1, effective_max_attempts)]):
                source_sentence = str(sent.text)
                seg_start, seg_end = int(sent.start), int(sent.end)
                if typed:
                    _record_attempt(slot)
                else:
                    doc_attempts += 1
                reason: str | None = None
                versions: dict[str, str] = {}
                hop_outputs: list[str] = []
                back = ""
                pivot_text = ""
                try:
                    current_piece = source_sentence
                    for leg_idx, (src_l, tgt_l) in enumerate(leg_pairs):
                        out_raw, _leg_hit, leg_ver = _translate_cached(
                            translator, cache, provider, src_l, tgt_l, current_piece
                        )
                        dkey = f"{src_l}->{tgt_l}"
                        versions[dkey] = leg_ver
                        if typed:
                            info["model_versions"].setdefault(dkey, leg_ver)
                        out_piece = str(out_raw).strip()
                        hop_outputs.append(out_piece)
                        if leg_idx < len(leg_pairs) - 1:
                            if not out_piece or "\n" in out_piece or "\r" in out_piece:
                                reason = "invalid_pivot_output"
                                break
                            current_piece = out_piece
                        else:
                            back = out_piece
                            pivot_text = hop_outputs[0]
                except RttProviderError as exc:
                    raise exc
                first_pivot = chain[0]
                if reason is None:
                    if not back or "\n" in back or "\r" in back:
                        reason = "empty_or_multiline_output"
                    elif back == source_sentence:
                        reason = "noop"
                    else:
                        ratio = _levenshtein_roundtrip(source_sentence, back)
                        if not (rcfg["min_levenshtein_ratio"] <= ratio <= rcfg["max_levenshtein_ratio"]):
                            reason = "levenshtein_ratio_out_of_range"
                        else:
                            in_w, out_w, wlr = _word_length_roundtrip(source_sentence, back)
                            if not (rcfg["min_word_length_ratio"] <= wlr <= rcfg["max_word_length_ratio"]):
                                reason = "word_length_ratio_out_of_range"
                            elif not _language_sanity(back, lang):
                                reason = "script_or_length_check_failed"
                            else:
                                candidate_text = base_text[:seg_start] + back + base_text[seg_end:]
                                if candidate_text == base_text or candidate_text in seen_texts_by_base[bid]:
                                    reason = "duplicate_text"
                if reason is not None:
                    if typed:
                        _record_skip(slot, reason)
                    else:
                        doc_skip[reason] += 1
                    continue
                in_words, out_words, wlr = _word_length_roundtrip(source_sentence, back)
                ratio = _levenshtein_roundtrip(source_sentence, back)
                sim = _similarity_roundtrip(source_sentence, back)
                candidate_text = base_text[:seg_start] + back + base_text[seg_end:]
                seq_by_base[bid] += 1
                seq = seq_by_base[bid]
                rid = f"{aid}:{lang}:{tier}:rtt_{seq}_{first_pivot}"
                if not typed:
                    rtt_block = {
                        "source_sentence": source_sentence,
                        "pivot_text": pivot_text,
                        "back_translated_sentence": back,
                        "segment_start": seg_start,
                        "segment_end": seg_end,
                        "pivot": first_pivot,
                        "provider": provider,
                        "models": dict(sorted(versions.items())),
                        "levenshtein_ratio": ratio,
                        "similarity": sim,
                        "word_length_ratio": wlr,
                        "input_words": in_words,
                        "output_words": out_words,
                        "attempt": int(attempt_idx),
                    }
                    prov_block = {
                        "generator": "rtt", "provider": provider,
                        "models": dict(sorted(versions.items())),
                        "pivots": [first_pivot],
                        "base_tier": tier, "base_record_id": bid,
                        "base_text_chars": len(base_text),
                        "base_text_words": word_count(base_text),
                        "seed": rseed,
                        "filters": {
                            "min_levenshtein_ratio": rcfg["min_levenshtein_ratio"],
                            "max_levenshtein_ratio": rcfg["max_levenshtein_ratio"],
                            "min_word_length_ratio": rcfg["min_word_length_ratio"],
                            "max_word_length_ratio": rcfg["max_word_length_ratio"],
                        },
                        "note": (
                            "Local round-trip translation negative; exact segment replay from base_text; pending audit "
                            "(no typed gold error labels)."
                        ),
                    }
                    note_text = (
                        "Round-trip translation negative (local Argos Translate: target sentence -> pivot -> target). "
                        "RTT changes carry no typed MQM error labels or scores; pending independent audit — "
                        "NOT gold_by_construction."
                    )
                else:
                    rtt_block = {
                        "source_sentence": source_sentence,
                        "pivot_text": pivot_text,
                        "back_translated_sentence": back,
                        "segment_start": seg_start,
                        "segment_end": seg_end,
                        "pivot": first_pivot,
                        "rtt_type": rtt_type,
                        "hops": hops,
                        "pivot_chain": list(chain),
                        "hop_directions": list(hop_dirs),
                        "hop_outputs": list(hop_outputs),
                        "provider": provider,
                        "models": dict(sorted(versions.items())),
                        "levenshtein_ratio": ratio,
                        "similarity": sim,
                        "word_length_ratio": wlr,
                        "input_words": in_words,
                        "output_words": out_words,
                        "attempt": int(attempt_idx),
                    }
                    prov_block = {
                        "generator": "rtt", "provider": provider,
                        "rtt_type": rtt_type, "hops": hops,
                        "pivot_chain": list(chain), "pivots": list(chain),
                        "hop_directions": list(hop_dirs),
                        "hop_outputs": list(hop_outputs),
                        "models": dict(sorted(versions.items())),
                        "base_tier": tier, "base_record_id": bid,
                        "base_text_chars": len(base_text),
                        "base_text_words": word_count(base_text),
                        "seed": rseed,
                        "filters": {
                            "min_levenshtein_ratio": rcfg["min_levenshtein_ratio"],
                            "max_levenshtein_ratio": rcfg["max_levenshtein_ratio"],
                            "min_word_length_ratio": rcfg["min_word_length_ratio"],
                            "max_word_length_ratio": rcfg["max_word_length_ratio"],
                        },
                        "note": (
                            "Local round-trip translation negative (typed RTT chain); exact segment replay from "
                            "base_text; pending audit (no typed gold error labels)."
                        ),
                    }
                    note_text = (
                        f"Typed round-trip translation negative (rtt_type={rtt_type}, hops={hops}, pivot_chain="
                        f"{'->'.join(chain)}; local Argos). RTT changes carry no typed MQM error labels or scores; "
                        "pending independent audit — NOT gold_by_construction."
                    )
                row = {
                    **_article_fields_from_base(base),
                    "record_id": rid,
                    "candidate_kind": "rtt_perturbed", "group": "negative_rtt",
                    "negative_family": "rtt",
                    "role": "perturbed", "base_tier": tier,
                    "perturbation": f"rtt_{first_pivot}", "perturbation_ops": [f"rtt_{first_pivot}"],
                    "n_injected_errors": None, "complexity": "rtt",
                    "candidate_text": candidate_text, "base_text": base_text,
                    "base_record_id": bid,
                    "annotations": {
                        "label_status": RTT_LABEL_STATUS,
                        "errors": [],
                        "scores": None,
                        "note": note_text,
                        "rtt": rtt_block,
                    },
                    "provenance": prov_block,
                    "schema_version": RTT_SCHEMA_VERSION,
                }
                accepted_row = row
                seen_texts_by_base[bid].add(candidate_text)
                used_spans_by_base.setdefault(bid, []).append((seg_start, seg_end))
                if typed:
                    kt, kh = str(rtt_type), str(hops)
                    doc_type_detail[kt]["generated"] += 1
                    doc_hop_detail[kh]["generated"] += 1
                    doc_chains["->".join(chain)] += 1
                break
            if accepted_row is None:
                continue
            rows_out.append(accepted_row)
            doc_rows.append(accepted_row)
            doc_pivots[str(chain[0])] += 1

        doc_stats["generated"] = len(doc_rows)
        doc_stats["shortfall"] = max(0, requested_doc - len(doc_rows))
        doc_stats["attempts_total"] = doc_attempts
        doc_stats["skip_counts"] = dict(sorted(doc_skip.items()))
        doc_stats["pivot_counts"] = dict(sorted(doc_pivots.items()))
        doc_stats["record_ids"] = [str(r["record_id"]) for r in doc_rows]
        if typed:
            for dets in (doc_type_detail, doc_hop_detail):
                for det in dets.values():
                    det["shortfall"] = max(0, int(det["requested"]) - int(det["generated"]))
                    det["skip_counts"] = dict(sorted(det["skip_counts"].items()))
            doc_stats["by_type"] = dict(sorted(doc_type_detail.items()))
            doc_stats["by_hops"] = {
                k: doc_hop_detail[k] for k in sorted(doc_hop_detail, key=int)
            }
            doc_stats["pivot_chain_counts"] = dict(sorted(doc_chains.items()))
        info["per_doc"][did] = doc_stats
        if doc_rows:
            info["docs_covered"] += 1

    info["total_generated"] = len(rows_out)
    info["total_requested"] = sum(int(st.get("requested", 0)) for st in info["per_doc"].values())
    info["total_shortfall"] = max(0, info["total_requested"] - info["total_generated"])
    info["attempts_total"] = sum(int(st.get("attempts_total", 0)) for st in info["per_doc"].values())

    by_pivot: Counter = Counter()
    by_lang: Counter = Counter()
    by_tier: Counter = Counter()
    by_type: Counter = Counter()
    by_hops_c: Counter = Counter()
    by_chain_c: Counter = Counter()
    agg_skip: Counter = Counter()
    type_stats: dict[str, dict[str, Any]] = {}
    hop_stats: dict[str, dict[str, Any]] = {}
    for r in rows_out:
        rblk = (r.get("annotations") or {}).get("rtt") or {}
        by_pivot[str(rblk.get("pivot"))] += 1
        by_lang[str(r.get("lang"))] += 1
        by_tier[str(r.get("base_tier"))] += 1
        if typed:
            by_type[str(rblk.get("rtt_type"))] += 1
            by_hops_c[str(rblk.get("hops"))] += 1
            by_chain_c["->".join(str(p) for p in (rblk.get("pivot_chain") or []))] += 1
    for st in info["per_doc"].values():
        agg_skip.update({str(k): int(v) for k, v in (st.get("skip_counts") or {}).items()})
        if typed:
            for k, det in (st.get("by_type") or {}).items():
                agg = type_stats.setdefault(k, {
                    "requested": 0, "generated": 0, "shortfall": 0,
                    "attempts_total": 0, "skip_counts": {},
                })
                for f in ("requested", "generated", "shortfall", "attempts_total"):
                    agg[f] += int(det.get(f, 0))
                for sk, sv in (det.get("skip_counts") or {}).items():
                    agg["skip_counts"][sk] = int(agg["skip_counts"].get(sk, 0)) + int(sv)
            for k, det in (st.get("by_hops") or {}).items():
                agg = hop_stats.setdefault(k, {
                    "requested": 0, "generated": 0, "shortfall": 0,
                    "attempts_total": 0, "skip_counts": {},
                })
                for f in ("requested", "generated", "shortfall", "attempts_total"):
                    agg[f] += int(det.get(f, 0))
                for sk, sv in (det.get("skip_counts") or {}).items():
                    agg["skip_counts"][sk] = int(agg["skip_counts"].get(sk, 0)) + int(sv)
    info["skip_counts"] = dict(sorted(agg_skip.items()))
    info["by_pivot"] = dict(sorted(by_pivot.items()))
    info["by_lang"] = dict(sorted(by_lang.items()))
    info["by_base_tier"] = dict(sorted(by_tier.items()))
    if typed:
        info["by_type"] = dict(sorted(by_type.items()))
        info["by_hops"] = dict(sorted(by_hops_c.items(), key=lambda kv: int(kv[0])))
        info["by_pivot_chain"] = dict(sorted(by_chain_c.items()))
        for dets in (type_stats, hop_stats):
            for det in dets.values():
                det["skip_counts"] = dict(sorted(det["skip_counts"].items()))
        info["type_stats"] = dict(sorted(type_stats.items()))
        info["hop_stats"] = {k: hop_stats[k] for k in sorted(hop_stats, key=int)}
    info["model_versions"] = dict(sorted(info["model_versions"].items()))
    info["cache"] = {
        "hits": int(cache.hits), "misses": int(cache.misses),
        "dir": str(cache_dir) if cache_dir else None,
    }
    if not typed:
        info["note"] = (
            "Local round-trip-translation negatives (provider=argos, no API cost): target sentence -> pivot -> target; "
            "filters enforce single-line non-empty back-translation, non-noop, Levenshtein/word-length bounds, script sanity "
            "and per-base candidate-text uniqueness. Rows are pending audit (rtt_generated_pending_audit) with no typed MQM "
            "errors/scores and are never gold_by_construction."
        )
    else:
        info["note"] = (
            "Typed local round-trip-translation negatives (provider=argos, no API cost): typed configurations may use "
            "single_round, multi_hop (2-4 intermediate distinct pivots; chain lang->p1->...->ph->lang) and low_resource "
            "(single hop through curated low-resource pivots); composite non-English Argos directions relay through "
            "installed a->en + en->b packs and are recorded as deterministic composite model descriptors. Filters enforce "
            "single-line non-empty hop outputs, non-noop back-translation, Levenshtein/word-length bounds, script sanity "
            "and per-base candidate-text uniqueness. Rows are pending audit (rtt_generated_pending_audit) with no typed "
            "MQM errors/scores and are never gold_by_construction."
        )
    return rows_out, info


def _build_rtt_selection_rows(
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    rcfg: dict[str, Any],
    seed: int,
    *,
    deterministic_neg_rows: list[dict[str, Any]] | None = None,
    llm_neg_rows: list[dict[str, Any]] | None = None,
    translator: Any = None,
    cache_dir: Path | str | None = None,
    argos_packages_dir: Path | str | None = None,
    max_attempts: int | None = None,
    progress: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Multi-sentence distinct-paragraph RTT selection generation (pending audit)."""
    del anchors, langs  # doc/language metadata comes from eligible base rows
    sel = rcfg["selection"]
    entries = rtt_type_entries(rcfg)
    enabled_entries = [(name, entry) for name, entry in entries if entry.get("enabled", True)]
    enabled = bool(rcfg["enabled"])
    plan_defs_template = selection_plan_defs(rcfg, None)
    p_count = len(plan_defs_template)
    enabled_rtt_types = [str(entry["type"]) for _name, entry in enabled_entries]
    requested_per_doc = p_count * len(enabled_entries)
    active = enabled and requested_per_doc > 0
    pivots: list[str] = []
    for _name, entry in enabled_entries:
        for p in entry.get("pivots") or []:
            if p not in pivots:
                pivots.append(p)
    effective_max_attempts = (
        int(max_attempts) if max_attempts is not None
        else int(rcfg.get("max_attempts_per_row", RTT_MAX_ATTEMPTS))
    )
    provider = rcfg["provider"]
    base_tier = rcfg["base_tier"]
    rseed = int(rcfg["seed"])
    docs_plan = _eligible_rtt_bases(base_rows, base_tier)
    info: dict[str, Any] = {
        "enabled": enabled, "count": requested_per_doc, "base_tier": base_tier, "provider": provider,
        "pivots": pivots, "config": dict(rcfg),
        "selection": True, "selection_config": dict(sel),
        "plans_per_doc": p_count, "enabled_types": enabled_rtt_types,
        "max_attempts_per_row": effective_max_attempts,
        "docs_total": len(docs_plan), "docs_covered": 0,
        "total_requested": (requested_per_doc * len(docs_plan)) if active else 0,
        "total_generated": 0, "total_shortfall": (requested_per_doc * len(docs_plan)) if active else 0,
        "attempts_total": 0, "skip_counts": {}, "by_pivot": {}, "by_lang": {},
        "by_base_tier": {}, "model_versions": {}, "cache": {"hits": 0, "misses": 0},
        "per_doc": {}, "cost_usd": 0.0, "note": "",
        "by_type": {}, "by_hops": {}, "by_pivot_chain": {},
        "by_density_tier": {}, "by_segment_count": {},
        "type_stats": {}, "hop_stats": {}, "tier_stats": {}, "segment_stats": {},
        "plan_pairing": {},
    }
    if not active:
        info["note"] = (
            "rtt_perturbation disabled/zero: 0 RTT rows generated, no local Argos calls."
            if not enabled else
            "rtt_perturbation count=0: 0 RTT rows generated, no local Argos calls."
        )
        return [], info
    if translator is None:
        translator = ArgosTranslator(packages_dir=argos_packages_dir)
    cache = RttTranslationCache(cache_dir)
    try:
        model_versions = translator.installed_versions()
    except Exception as exc:  # noqa: BLE001
        raise RttProviderError(f"failed to read RTT provider model versions: {exc}") from exc
    if not isinstance(model_versions, dict):
        model_versions = {}
    info["model_versions"] = {str(k): str(v) for k, v in sorted(model_versions.items())}
    info["cache"] = {"hits": 0, "misses": 0, "dir": str(cache_dir) if cache_dir else None}

    seen_texts_by_base: dict[str, set[str]] = {}
    for b in base_rows:
        seen_texts_by_base[str(b["record_id"])] = {str(b["candidate_text"])}
    for r in [*(deterministic_neg_rows or []), *(llm_neg_rows or [])]:
        bid = str(r.get("base_record_id"))
        if bid in seen_texts_by_base:
            seen_texts_by_base[bid].add(str(r.get("candidate_text")))

    rows_out: list[dict[str, Any]] = []
    seq_by_base: Counter[str] = Counter()
    overall_requested = requested_per_doc * len(docs_plan)
    attempts_so_far = 0

    def _pct_rtt(done: int) -> float:
        return round(100.0 * done / overall_requested, 2) if overall_requested else 100.0

    def _new_detail() -> dict[str, Any]:
        return {
            "requested": 0, "generated": 0, "shortfall": 0,
            "attempts_total": 0, "skip_counts": {}, "segments_generated": 0,
        }

    def _bump_skip(det: dict[str, Any], reason: str, n: int) -> None:
        det["skip_counts"][reason] = int(det["skip_counts"].get(reason, 0)) + int(n)

    if progress is not None:
        progress.emit(
            "rtt", "selection_start", docs_total=len(docs_plan),
            requested=overall_requested, plans_per_doc=p_count,
            slots_per_doc=requested_per_doc, enabled_types=enabled_rtt_types,
            max_attempts_per_row=effective_max_attempts,
            cache_hits=int(cache.hits), cache_misses=int(cache.misses),
        )
    for doc_idx, doc_plan in enumerate(docs_plan):
        aid = str(doc_plan["anchor_id"])
        lang = str(doc_plan["lang"])
        did = str(doc_plan["doc_id"])
        bases = list(doc_plan["bases"])
        base_ids = [str(b["record_id"]) for b in bases]
        base_by_id = {str(b["record_id"]): b for b in bases}
        base_texts = {str(b["record_id"]): str(b["candidate_text"]) for b in bases}
        plans_for_doc = compute_document_selection_plans(rcfg, did, base_texts, base_ids)
        slots = plan_rtt_slots(rcfg, did)
        requested_doc = len(slots)
        if progress is not None:
            progress.emit(
                "rtt", "doc_start", doc_index=doc_idx + 1, docs_total=len(docs_plan),
                doc_id=did, lang=lang, requested_doc=requested_doc,
                generated_total=len(rows_out), requested_total=overall_requested,
                percent=_pct_rtt(len(rows_out)),
                cache_hits=int(cache.hits), cache_misses=int(cache.misses),
            )
        doc_stats: dict[str, Any] = {
            "anchor_id": aid, "lang": lang, "base_record_ids": list(base_ids),
            "requested": requested_doc, "generated": 0, "shortfall": 0,
            "attempts_total": 0, "skip_counts": {}, "pivot_counts": {},
            "record_ids": [], "eligible_sentence_counts": {}, "pivots_available": {},
            "segments_generated": 0, "plans_per_doc": p_count,
        }
        doc_skip: Counter = Counter()
        doc_pivots: Counter = Counter()
        doc_chains: Counter = Counter()
        doc_attempts = 0
        doc_segments = 0
        doc_rows: list[dict[str, Any]] = []
        doc_type_detail: dict[str, dict[str, Any]] = {}
        doc_hop_detail: dict[str, dict[str, Any]] = {}
        doc_tier_detail: dict[str, dict[str, Any]] = {}
        doc_seg_detail: dict[str, dict[str, Any]] = {}

        for b in bases:
            bid_b = str(b["record_id"])
            doc_stats["eligible_sentence_counts"][bid_b] = len(
                eligible_rtt_sentences(str(b["candidate_text"]))
            )
            doc_stats["pivots_available"][bid_b] = [
                p for p in pivots
                if p != lang and translator.is_available(lang, p) and translator.is_available(p, lang)
            ]
        for slot in slots:
            pidx = int(slot["plan_index"])
            plan_res = plans_for_doc[pidx]["plan"]
            kt, kh = str(slot["rtt_type"]), str(slot["hops"])
            ktier = str(slot["density_tier"])
            kseg = str(int(plan_res["target_sentences"]))
            for dets, key in (
                (doc_type_detail, kt), (doc_hop_detail, kh),
                (doc_tier_detail, ktier), (doc_seg_detail, kseg),
            ):
                det = dets.setdefault(key, _new_detail())
                det["requested"] += 1

        def _rec_attempt(
            meta: tuple[str, str, str, str], n: int = 1,
            _type: dict[str, dict[str, Any]] = doc_type_detail,
            _hop: dict[str, dict[str, Any]] = doc_hop_detail,
            _tier: dict[str, dict[str, Any]] = doc_tier_detail,
            _seg: dict[str, dict[str, Any]] = doc_seg_detail,
        ) -> None:
            nonlocal doc_attempts
            doc_attempts += int(n)
            kt, kh, ktier, kseg = meta
            for det in (_type[kt], _hop[kh], _tier[ktier], _seg[kseg]):
                det["attempts_total"] += int(n)

        def _rec_skip(
            meta: tuple[str, str, str, str], reason: str, n: int = 1,
            _skip: Counter = doc_skip,
            _type: dict[str, dict[str, Any]] = doc_type_detail,
            _hop: dict[str, dict[str, Any]] = doc_hop_detail,
            _tier: dict[str, dict[str, Any]] = doc_tier_detail,
            _seg: dict[str, dict[str, Any]] = doc_seg_detail,
        ) -> None:
            _skip[reason] += int(n)
            kt, kh, ktier, kseg = meta
            for det in (_type[kt], _hop[kh], _tier[ktier], _seg[kseg]):
                _bump_skip(det, reason, n)

        def _rec_generated(
            meta: tuple[str, str, str, str], seg_count: int,
            _type: dict[str, dict[str, Any]] = doc_type_detail,
            _hop: dict[str, dict[str, Any]] = doc_hop_detail,
            _tier: dict[str, dict[str, Any]] = doc_tier_detail,
            _seg: dict[str, dict[str, Any]] = doc_seg_detail,
        ) -> None:
            nonlocal doc_segments
            doc_segments += int(seg_count)
            kt, kh, ktier, kseg = meta
            for det in (_type[kt], _hop[kh], _tier[ktier], _seg[kseg]):
                det["generated"] += 1
                det["segments_generated"] += int(seg_count)

        document_plan_rows: list[dict[str, Any]] = []
        for slot_idx, slot in enumerate(slots):
            pidx = int(slot["plan_index"])
            plan_info = plans_for_doc[pidx]
            pdef = plan_info["plan_def"]
            plan_res = plan_info["plan"]
            bid = str(plan_info["base_record_id"])
            base = base_by_id[bid]
            base_text = str(base["candidate_text"])
            tier = str(base["base_tier"])
            plan_id = str(pdef["selection_plan_id"])
            density_tier = str(pdef["density_tier"])
            rtt_type = str(slot["rtt_type"])
            hops = int(slot["hops"])
            target = int(plan_res["target_sentences"])
            meta = (rtt_type, str(hops), density_tier, str(target))
            if progress is not None:
                progress.emit(
                    "rtt", "slot_start", doc_id=did, lang=lang,
                    doc_index=doc_idx + 1, docs_total=len(docs_plan),
                    slot_index=slot_idx + 1, slots_in_doc=len(slots),
                    rtt_type=rtt_type, hops=hops, density_tier=density_tier,
                    plan_id=plan_id, target_segments=target,
                    generated_total=len(rows_out), requested_total=overall_requested,
                    percent=_pct_rtt(len(rows_out)),
                    attempts_total=attempts_so_far + doc_attempts,
                    cache_hits=int(cache.hits), cache_misses=int(cache.misses),
                )
            if target <= 0 or plan_res.get("skipped_reason"):
                _rec_attempt(meta)
                _rec_skip(meta, str(plan_res.get("skipped_reason") or "no_eligible_sentence"))
                continue
            entry = rcfg["types"][str(slot["type_name"])]
            entry_pivots = [str(p) for p in entry["pivots"]]
            chain: list[str] = []
            hop_dirs: list[str] = []
            if rtt_type in ("single_round", "low_resource"):
                valid_pivots = [
                    p for p in entry_pivots
                    if p != lang and translator.is_available(lang, p) and translator.is_available(p, lang)
                ]
                if not valid_pivots:
                    _rec_attempt(meta)
                    _rec_skip(meta, "no_available_pivot")
                    continue
                chain_rng = random.Random(
                    f"{rseed}:rtt:pivot:{slot['type_name']}:{rtt_type}:{bid}:plan{pidx}:selection"
                )
                pivot = chain_rng.choice(sorted(valid_pivots))
                chain = [pivot]
                hop_dirs = [f"{lang}->{pivot}", f"{pivot}->{lang}"]
            else:
                pool = sorted({p for p in entry_pivots if p != lang})
                if len(pool) < hops:
                    _rec_attempt(meta)
                    _rec_skip(meta, "no_available_chain")
                    continue
                valid_chains: list[tuple[str, ...]] = []
                for combo in itertools.permutations(pool, hops):
                    seq_langs = [lang, *combo, lang]
                    if all(
                        translator.is_available(seq_langs[k], seq_langs[k + 1])
                        for k in range(len(seq_langs) - 1)
                    ):
                        valid_chains.append(combo)
                if not valid_chains:
                    _rec_attempt(meta)
                    _rec_skip(meta, "no_available_chain")
                    continue
                chain_rng = random.Random(
                    f"{rseed}:rtt:chain:{slot['type_name']}:{rtt_type}:{bid}:plan{pidx}:hops{hops}:selection"
                )
                chain = list(chain_rng.choice(valid_chains))
                hop_dirs = (
                    [f"{lang}->{chain[0]}"]
                    + [f"{chain[k]}->{chain[k + 1]}" for k in range(len(chain) - 1)]
                    + [f"{chain[-1]}->{lang}"]
                )
            leg_pairs: list[tuple[str, str]] = []
            for dkey in hop_dirs:
                src_l, _, tgt_l = dkey.partition("->")
                leg_pairs.append((src_l, tgt_l))
            ranked = list(plan_res["ranked_candidates"])
            ranked_by_span = {
                (int(c["segment_start"]), int(c["segment_end"])): c for c in ranked
            }
            pending: list[dict[str, Any]] = [dict(c) for c in plan_res["initial_selected"]]
            slot_retry = [0] * len(pending)
            accepted: list[dict[str, Any]] = []
            used_paras: set[int] = set()
            failed_spans: set[tuple[int, int]] = set()
            failed_paras: set[int] = set()
            attempts_used = 0
            row_skips: Counter = Counter()
            skipped_attempts: list[dict[str, Any]] = []
            i = 0
            while i < len(pending) and len(accepted) < target:
                cand = pending[i]
                p_idx_c = int(cand["paragraph_index"])
                if p_idx_c in used_paras:
                    i += 1
                    continue
                if attempts_used >= effective_max_attempts:
                    break
                attempts_used += 1
                _rec_attempt(meta)
                source_sentence = str(cand["source_sentence"])
                seg_start, seg_end = int(cand["segment_start"]), int(cand["segment_end"])
                if progress is not None:
                    progress.heartbeat(
                        "rtt", event="progress", phase="attempt",
                        doc_id=did, lang=lang, doc_index=doc_idx + 1, docs_total=len(docs_plan),
                        rtt_type=rtt_type, hops=hops, density_tier=density_tier,
                        plan_id=plan_id, target_segments=target,
                        accepted_segments=len(accepted), slot_attempts=attempts_used, slot_index=slot_idx + 1,
                        generated_total=len(rows_out), requested_total=overall_requested,
                        percent=_pct_rtt(len(rows_out)),
                        attempts_total=attempts_so_far + doc_attempts,
                        cache_hits=int(cache.hits), cache_misses=int(cache.misses),
                    )
                reason: str | None = None
                versions: dict[str, str] = {}
                hop_outputs: list[str] = []
                back = ""
                try:
                    current_piece = source_sentence
                    for leg_idx, (src_l, tgt_l) in enumerate(leg_pairs):
                        out_raw, _leg_hit, leg_ver = _translate_cached(
                            translator, cache, provider, src_l, tgt_l, current_piece
                        )
                        if progress is not None:
                            progress.heartbeat(
                                "rtt", event="progress", phase="translate_leg",
                                doc_id=did, lang=lang, rtt_type=rtt_type, hops=hops,
                                density_tier=density_tier, plan_id=plan_id,
                                leg=f"{src_l}->{tgt_l}", leg_index=leg_idx + 1, legs_total=len(leg_pairs),
                                leg_cache_hit=bool(_leg_hit), slot_attempts=attempts_used,
                                generated_total=len(rows_out), requested_total=overall_requested,
                                percent=_pct_rtt(len(rows_out)),
                                attempts_total=attempts_so_far + doc_attempts,
                                cache_hits=int(cache.hits), cache_misses=int(cache.misses),
                            )
                        dkey = f"{src_l}->{tgt_l}"
                        versions[dkey] = leg_ver
                        info["model_versions"].setdefault(dkey, leg_ver)
                        out_piece = str(out_raw).strip()
                        hop_outputs.append(out_piece)
                        if leg_idx < len(leg_pairs) - 1:
                            if not out_piece or "\n" in out_piece or "\r" in out_piece:
                                reason = "invalid_pivot_output"
                                break
                            current_piece = out_piece
                        else:
                            back = out_piece
                except RttProviderError as exc:
                    if progress is not None:
                        progress.emit(
                            "rtt", "provider_error", message=str(exc),
                            doc_id=did, lang=lang, rtt_type=rtt_type, hops=hops,
                            density_tier=density_tier, plan_id=plan_id,
                            generated_total=len(rows_out), requested_total=overall_requested,
                            percent=_pct_rtt(len(rows_out)),
                            attempts_total=attempts_so_far + doc_attempts,
                            cache_hits=int(cache.hits), cache_misses=int(cache.misses),
                        )
                    raise exc
                if reason is None:
                    if not back or "\n" in back or "\r" in back:
                        reason = "empty_or_multiline_output"
                    elif back == source_sentence:
                        reason = "noop"
                    else:
                        ratio = _levenshtein_roundtrip(source_sentence, back)
                        if not (rcfg["min_levenshtein_ratio"] <= ratio <= rcfg["max_levenshtein_ratio"]):
                            reason = "levenshtein_ratio_out_of_range"
                        else:
                            _in_w, _out_w, wlr = _word_length_roundtrip(source_sentence, back)
                            if not (rcfg["min_word_length_ratio"] <= wlr <= rcfg["max_word_length_ratio"]):
                                reason = "word_length_ratio_out_of_range"
                            elif not _language_sanity(back, lang):
                                reason = "script_or_length_check_failed"
                if reason is not None:
                    _rec_skip(meta, reason)
                    row_skips[reason] += 1
                    skipped_attempts.append({
                        "source_sentence": source_sentence,
                        "paragraph_index": p_idx_c,
                        "selection_rank": int(cand.get("selection_rank", 0)),
                        "reason": reason,
                    })
                    failed_spans.add((seg_start, seg_end))
                    failed_paras.add(p_idx_c)
                    other_reserved = (
                        {int(pending[j]["paragraph_index"]) for j in range(len(pending)) if j != i}
                        | used_paras | failed_paras
                    )
                    replacement: dict[str, Any] | None = None
                    for rc_cand in ranked:
                        span = (int(rc_cand["segment_start"]), int(rc_cand["segment_end"]))
                        rp = int(rc_cand["paragraph_index"])
                        if span in failed_spans or rp in other_reserved or rp in failed_paras:
                            continue
                        replacement = dict(ranked_by_span[span])
                        break
                    if replacement is None:
                        break
                    pending[i] = replacement
                    slot_retry[i] += 1
                    continue
                in_words, out_words, wlr = _word_length_roundtrip(source_sentence, back)
                ratio = _levenshtein_roundtrip(source_sentence, back)
                sim = _similarity_roundtrip(source_sentence, back)
                acc_cand = dict(cand)
                acc_cand.update({
                    "attempt": int(slot_retry[i]),
                    "back_translated_sentence": back,
                    "hop_outputs": list(hop_outputs),
                    "models": dict(sorted(versions.items())),
                    "levenshtein_ratio": ratio,
                    "similarity": sim,
                    "word_length_ratio": wlr,
                    "input_words": in_words,
                    "output_words": out_words,
                })
                accepted.append(acc_cand)
                used_paras.add(p_idx_c)
                i += 1
            if len(accepted) < target:
                # Discard partial row; account each successful segment attempt as an
                # abandoned-shortfall skip so attempts_total - segments_generated == skips.
                if accepted:
                    _rec_skip(meta, "row_abandoned_shortfall", len(accepted))
                if progress is not None:
                    progress.heartbeat(
                        "rtt", event="slot_shortfall",
                        doc_id=did, lang=lang, rtt_type=rtt_type, hops=hops,
                        density_tier=density_tier, plan_id=plan_id,
                        target_segments=target, accepted_segments=len(accepted),
                        slot_attempts=attempts_used,
                        generated_total=len(rows_out), requested_total=overall_requested,
                        percent=_pct_rtt(len(rows_out)),
                        attempts_total=attempts_so_far + doc_attempts,
                        cache_hits=int(cache.hits), cache_misses=int(cache.misses),
                    )
                continue
            accepted_sorted = sorted(
                accepted, key=lambda c: (int(c["segment_start"]), int(c["segment_end"]))
            )
            candidate_text, _segments_preview = _splice_segments(
                base_text,
                [(
                    int(c["segment_start"]), int(c["segment_end"]),
                    str(c["back_translated_sentence"]),
                ) for c in accepted_sorted],
            )
            if candidate_text == base_text or candidate_text in seen_texts_by_base[bid]:
                # Duplicate final candidate text: reject row honestly.
                _rec_attempt(meta)
                _rec_skip(meta, "duplicate_text")
                if accepted_sorted:
                    _rec_skip(meta, "row_abandoned_shortfall", len(accepted_sorted))
                if progress is not None:
                    progress.heartbeat(
                        "rtt", event="slot_shortfall",
                        doc_id=did, lang=lang, rtt_type=rtt_type, hops=hops,
                        density_tier=density_tier, plan_id=plan_id,
                        target_segments=target, accepted_segments=len(accepted_sorted),
                        reason="duplicate_text", slot_attempts=attempts_used,
                        generated_total=len(rows_out), requested_total=overall_requested,
                        percent=_pct_rtt(len(rows_out)),
                        attempts_total=attempts_so_far + doc_attempts,
                        cache_hits=int(cache.hits), cache_misses=int(cache.misses),
                    )
                continue
            models = dict(sorted(accepted_sorted[0]["models"].items()))
            segments: list[dict[str, Any]] = []
            for seg_idx, acc in enumerate(accepted_sorted):
                segments.append({
                    "segment_index": seg_idx,
                    "source_sentence": str(acc["source_sentence"]),
                    "segment_start": int(acc["segment_start"]),
                    "segment_end": int(acc["segment_end"]),
                    "paragraph_index": int(acc["paragraph_index"]),
                    "risk_score": float(acc["risk_score"]),
                    "risk_features": dict(acc["risk_features"]),
                    "attempt": int(acc["attempt"]),
                    "hop_outputs": list(acc["hop_outputs"]),
                    "back_translated_sentence": str(acc["back_translated_sentence"]),
                    "levenshtein_ratio": float(acc["levenshtein_ratio"]),
                    "similarity": float(acc["similarity"]),
                    "word_length_ratio": float(acc["word_length_ratio"]),
                    "input_words": int(acc["input_words"]),
                    "output_words": int(acc["output_words"]),
                })
            first_pivot = chain[0]
            seq_by_base[bid] += 1
            seq = seq_by_base[bid]
            rid = f"{aid}:{lang}:{tier}:rtt_{seq}_{first_pivot}"
            rtt_block = {
                "rtt_type": rtt_type,
                "hops": hops,
                "pivot_chain": list(chain),
                "pivot": first_pivot,
                "hop_directions": list(hop_dirs),
                "provider": provider,
                "models": models,
                "density_tier": density_tier,
                "selection_plan_id": plan_id,
                "plan_index": pidx,
                "target_sentences": target,
                "eligible_sentences": int(plan_res["eligible_sentences"]),
                "eligible_paragraphs": int(plan_res["eligible_paragraphs"]),
                "target_fraction": float(plan_res["target_fraction"]),
                "segment_count": len(segments),
                "segments": segments,
            }
            prov_selection = {
                "distinct_paragraphs": True,
                "risk_aware": bool(sel["risk_aware"]),
                "density_tier": density_tier,
                "selection_plan_id": plan_id,
                "plan_index": pidx,
                "target_sentences": target,
                "segment_count": len(segments),
                "target_fraction": float(plan_res["target_fraction"]),
                "eligible_sentences": int(plan_res["eligible_sentences"]),
                "eligible_paragraphs": int(plan_res["eligible_paragraphs"]),
                "max_attempts_per_row": int(effective_max_attempts),
                "attempts_total": int(attempts_used),
                "skip_counts": dict(sorted(row_skips.items())),
                "initial_selected": [
                    dict(c) for c in plan_res["initial_selected"]
                ],
                "selected_candidates": [
                    _canonical_candidate({
                        "source_sentence": c["source_sentence"],
                        "segment_start": c["segment_start"],
                        "segment_end": c["segment_end"],
                        "paragraph_index": c["paragraph_index"],
                        "selection_rank": c["selection_rank"],
                        "risk_score": c["risk_score"],
                        "risk_features": c["risk_features"],
                    }) for c in accepted_sorted
                ],
                "skipped_attempts": skipped_attempts,
            }
            prov_block = {
                "generator": "rtt", "provider": provider,
                "rtt_type": rtt_type, "hops": hops,
                "pivot_chain": list(chain), "pivots": list(chain),
                "hop_directions": list(hop_dirs),
                "models": models,
                "base_tier": tier, "base_record_id": bid,
                "base_text_chars": len(base_text),
                "base_text_words": word_count(base_text),
                "seed": rseed,
                "selection": prov_selection,
                "filters": {
                    "min_levenshtein_ratio": rcfg["min_levenshtein_ratio"],
                    "max_levenshtein_ratio": rcfg["max_levenshtein_ratio"],
                    "min_word_length_ratio": rcfg["min_word_length_ratio"],
                    "max_word_length_ratio": rcfg["max_word_length_ratio"],
                },
                "note": (
                    "Local multi-sentence distinct-paragraph round-trip translation negative; exact replay of "
                    "all segments from base_text; pending audit (no typed gold error labels)."
                ),
            }
            note_text = (
                f"Multi-sentence round-trip translation negative (rtt_type={rtt_type}, hops={hops}, "
                f"pivot_chain={'->'.join(chain)}, density_tier={density_tier}, segments={len(segments)}; "
                "distinct paragraphs, local Argos). RTT changes carry no typed MQM error labels or scores; "
                "pending independent audit — NOT gold_by_construction."
            )
            row = {
                **_article_fields_from_base(base),
                "record_id": rid,
                "candidate_kind": "rtt_perturbed", "group": "negative_rtt",
                "negative_family": "rtt",
                "role": "perturbed", "base_tier": tier,
                "perturbation": f"rtt_{first_pivot}", "perturbation_ops": [f"rtt_{first_pivot}"],
                "n_injected_errors": None, "complexity": "rtt",
                "candidate_text": candidate_text, "base_text": base_text,
                "base_record_id": bid,
                "annotations": {
                    "label_status": RTT_LABEL_STATUS,
                    "errors": [],
                    "scores": None,
                    "note": note_text,
                    "rtt": rtt_block,
                },
                "provenance": prov_block,
                "schema_version": RTT_SCHEMA_VERSION,
            }
            rows_out.append(row)
            doc_rows.append(row)
            document_plan_rows.append(row)
            seen_texts_by_base[bid].add(candidate_text)
            doc_pivots[str(chain[0])] += 1
            doc_chains["->".join(chain)] += 1
            _rec_generated(meta, len(segments))
            if progress is not None:
                progress.emit(
                    "rtt", "row_generated", doc_id=did, lang=lang,
                    doc_index=doc_idx + 1, docs_total=len(docs_plan),
                    rtt_type=rtt_type, hops=hops, density_tier=density_tier,
                    plan_id=plan_id, segment_count=len(segments), target_segments=target,
                    pivot_chain="->".join(str(p) for p in chain),
                    slot_attempts=attempts_used,
                    generated_total=len(rows_out), requested_total=overall_requested,
                    percent=_pct_rtt(len(rows_out)),
                    attempts_total=attempts_so_far + doc_attempts,
                    cache_hits=int(cache.hits), cache_misses=int(cache.misses),
                )

        doc_stats["generated"] = len(doc_rows)
        doc_stats["shortfall"] = max(0, requested_doc - len(doc_rows))
        doc_stats["attempts_total"] = doc_attempts
        doc_stats["segments_generated"] = doc_segments
        doc_stats["skip_counts"] = dict(sorted(doc_skip.items()))
        doc_stats["pivot_counts"] = dict(sorted(doc_pivots.items()))
        doc_stats["record_ids"] = [str(r["record_id"]) for r in doc_rows]
        for dets in (doc_type_detail, doc_hop_detail, doc_tier_detail, doc_seg_detail):
            for det in dets.values():
                det["shortfall"] = max(0, int(det["requested"]) - int(det["generated"]))
                det["skip_counts"] = dict(sorted(det["skip_counts"].items()))
        doc_stats["by_type"] = dict(sorted(doc_type_detail.items()))
        doc_stats["by_hops"] = {
            k: doc_hop_detail[k] for k in sorted(doc_hop_detail, key=int)
        }
        doc_stats["by_density_tier"] = {
            k: doc_tier_detail[k] for k in sorted(doc_tier_detail)
        }
        doc_stats["by_segment_count"] = {
            k: doc_seg_detail[k] for k in sorted(doc_seg_detail, key=int)
        }
        doc_stats["pivot_chain_counts"] = dict(sorted(doc_chains.items()))
        info["per_doc"][did] = doc_stats
        if doc_rows:
            info["docs_covered"] += 1
        attempts_so_far += doc_attempts
        if progress is not None:
            progress.emit(
                "rtt", "doc_done", doc_index=doc_idx + 1, docs_total=len(docs_plan),
                doc_id=did, lang=lang, generated_doc=len(doc_rows), requested_doc=requested_doc,
                shortfall_doc=max(0, requested_doc - len(doc_rows)),
                attempts_doc=doc_attempts, segments_doc=doc_segments,
                generated_total=len(rows_out),
                shortfall_total=max(0, overall_requested - len(rows_out)),
                requested_total=overall_requested,
                percent=_pct_rtt(len(rows_out)),
                attempts_total=attempts_so_far,
                cache_hits=int(cache.hits), cache_misses=int(cache.misses),
            )

    info["total_generated"] = len(rows_out)
    info["total_requested"] = sum(int(st.get("requested", 0)) for st in info["per_doc"].values())
    info["total_shortfall"] = max(0, info["total_requested"] - info["total_generated"])
    info["attempts_total"] = sum(int(st.get("attempts_total", 0)) for st in info["per_doc"].values())

    by_pivot: Counter = Counter()
    by_lang: Counter = Counter()
    by_tier: Counter = Counter()
    by_type: Counter = Counter()
    by_hops_c: Counter = Counter()
    by_chain_c: Counter = Counter()
    by_density_c: Counter = Counter()
    by_segment_c: Counter = Counter()
    by_type_density_c: Counter = Counter()
    agg_skip: Counter = Counter()
    for r in rows_out:
        rblk = (r.get("annotations") or {}).get("rtt") or {}
        by_pivot[str(rblk.get("pivot"))] += 1
        by_lang[str(r.get("lang"))] += 1
        by_tier[str(r.get("base_tier"))] += 1
        by_type[str(rblk.get("rtt_type"))] += 1
        by_hops_c[str(rblk.get("hops"))] += 1
        by_chain_c["->".join(str(p) for p in (rblk.get("pivot_chain") or []))] += 1
        by_density_c[str(rblk.get("density_tier"))] += 1
        by_segment_c[str(rblk.get("segment_count"))] += 1
        by_type_density_c[f"{rblk.get('rtt_type')}|{rblk.get('density_tier')}"] += 1

    def _agg_doc_field(field: str, key_sort: str = "str") -> dict[str, dict[str, Any]]:
        agg: dict[str, dict[str, Any]] = {}
        for st in info["per_doc"].values():
            for k, det in (st.get(field) or {}).items():
                if not isinstance(det, dict):
                    continue
                ag = agg.setdefault(k, {
                    "requested": 0, "generated": 0, "shortfall": 0,
                    "attempts_total": 0, "skip_counts": {}, "segments_generated": 0,
                })
                for f in ("requested", "generated", "shortfall", "attempts_total", "segments_generated"):
                    if isinstance(det.get(f), int) and not isinstance(det.get(f), bool):
                        ag[f] += int(det[f])
                for sk, sv in (det.get("skip_counts") or {}).items():
                    if isinstance(sv, int) and not isinstance(sv, bool):
                        ag["skip_counts"][str(sk)] = int(ag["skip_counts"].get(str(sk), 0)) + int(sv)
        for k in agg:
            agg[k]["skip_counts"] = dict(sorted(agg[k]["skip_counts"].items()))
        if key_sort == "int":
            return {k: agg[k] for k in sorted(agg, key=lambda x: int(x) if str(x).isdigit() else 0)}
        return {k: agg[k] for k in sorted(agg)}

    for st in info["per_doc"].values():
        agg_skip.update({str(k): int(v) for k, v in (st.get("skip_counts") or {}).items()})
    type_stats = _agg_doc_field("by_type")
    hop_stats = _agg_doc_field("by_hops", "int")
    tier_stats = _agg_doc_field("by_density_tier")
    segment_stats = _agg_doc_field("by_segment_count", "int")
    info["skip_counts"] = dict(sorted(agg_skip.items()))
    info["by_pivot"] = dict(sorted(by_pivot.items()))
    info["by_lang"] = dict(sorted(by_lang.items()))
    info["by_base_tier"] = dict(sorted(by_tier.items()))
    info["by_type"] = dict(sorted(by_type.items()))
    info["by_hops"] = dict(sorted(by_hops_c.items(), key=lambda kv: int(kv[0])))
    info["by_pivot_chain"] = dict(sorted(by_chain_c.items()))
    info["by_density_tier"] = dict(sorted(by_density_c.items()))
    info["by_segment_count"] = {
        k: by_segment_c[k] for k in sorted(by_segment_c, key=lambda x: int(x))
    }
    info["by_type_density_tier"] = dict(sorted(by_type_density_c.items()))
    info["type_stats"] = type_stats
    info["hop_stats"] = hop_stats
    info["tier_stats"] = tier_stats
    info["segment_stats"] = segment_stats

    # Plan pairing / exact-plan coverage stats (every enabled type paired on the same plan).
    expected_type_counter = Counter(enabled_rtt_types)
    plans_total = 0
    plans_complete = 0
    plans_partial = 0
    plans_missing = 0
    rows_per_plan_counts: Counter = Counter()
    type_plan_expected: Counter = Counter()
    type_plan_present: Counter = Counter()
    rows_by_doc_plan: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows_out:
        rblk = (r.get("annotations") or {}).get("rtt") or {}
        key = (str(r.get("doc_id")), str(rblk.get("selection_plan_id")))
        rows_by_doc_plan.setdefault(key, []).append(r)
    for doc_plan in docs_plan:
        did = str(doc_plan["doc_id"])
        pdefs = selection_plan_defs(rcfg, did)
        for pdef in pdefs:
            plans_total += 1
            pid = str(pdef["selection_plan_id"])
            prows = rows_by_doc_plan.get((did, pid), [])
            rows_per_plan_counts[str(len(prows))] += 1
            actual_types = Counter(
                str(((r.get("annotations") or {}).get("rtt") or {}).get("rtt_type"))
                for r in prows
            )
            for t in expected_type_counter:
                type_plan_expected[t] += 1
            for t in actual_types:
                type_plan_present[t] += 1
            if not prows:
                plans_missing += 1
            elif actual_types == expected_type_counter:
                plans_complete += 1
            else:
                plans_partial += 1
    info["plan_pairing"] = {
        "plans_total": plans_total,
        "plans_complete": plans_complete,
        "plans_partial": plans_partial,
        "plans_missing": plans_missing,
        "exact_plan_coverage": round(plans_complete / plans_total, 6) if plans_total else 0.0,
        "enabled_types": list(enabled_rtt_types),
        "by_plan_generated_rows": dict(sorted(rows_per_plan_counts.items(), key=lambda kv: int(kv[0]))),
        "by_type_plan_coverage": {
            t: {
                "plans_total": int(type_plan_expected[t]),
                "plans_with_row": int(type_plan_present[t]),
                "coverage": round(
                    type_plan_present[t] / type_plan_expected[t], 6
                ) if type_plan_expected[t] else 0.0,
            }
            for t in sorted(expected_type_counter)
        },
    }
    info["model_versions"] = dict(sorted(info["model_versions"].items()))
    info["cache"] = {
        "hits": int(cache.hits), "misses": int(cache.misses),
        "dir": str(cache_dir) if cache_dir else None,
    }
    info["note"] = (
        "Multi-sentence distinct-paragraph local round-trip-translation negatives (provider=argos, no API cost): "
        "rtt_perturbation.selection expands density tiers into P paired plans per document; every enabled RTT type "
        "emits up to one row per plan sharing plan index/base/tier/target count/ranked candidates/initial selected "
        "sentences. Each row splices N target sentences from distinct paragraphs through the typed RTT chain; "
        "per-segment retries use the next-best unused distinct-paragraph candidate within max_attempts_per_row "
        "total translation attempts, with honest shortfall. Filters enforce single-line non-empty hop outputs, "
        "non-noop back-translation, Levenshtein/word-length bounds, script sanity and per-base candidate-text "
        "uniqueness. Rows are pending audit (rtt_generated_pending_audit) with no typed MQM errors/scores and are "
        "never gold_by_construction."
    )
    return rows_out, info


def _splice_segments(
    base_text: str, replacements: list[tuple[int, int, str]],
) -> tuple[str, list[dict[str, Any]]]:
    """Apply non-overlapping (start, end, replacement) spans in ascending offset order."""
    ordered = sorted(replacements, key=lambda x: (int(x[0]), int(x[1])))
    parts: list[str] = []
    pos = 0
    applied: list[dict[str, Any]] = []
    for start, end, replacement in ordered:
        if start < pos or start < 0 or end < start or end > len(base_text):
            raise ValueError(f"invalid/overlapping segment span {start}:{end} at pos {pos}")
        parts.append(base_text[pos:start])
        parts.append(replacement)
        applied.append({"start": int(start), "end": int(end), "replacement": replacement})
        pos = end
    parts.append(base_text[pos:])
    return "".join(parts), applied


def _article_fields_from_base(base: dict[str, Any]) -> dict[str, Any]:
    """Article/attribution fields for an RTT row derived from a base candidate row."""
    out: dict[str, Any] = {}
    for key in (
        "anchor_id", "lang", "topic", "doc_id", "title", "url", "revision_id", "timestamp",
    ):
        out[key] = base.get(key)
    return out
