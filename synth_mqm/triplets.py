"""Multilingual all-to-all triplet pipeline (every language can be source or target).

Concept
-------
For each anchor (one English Wikipedia title acquired across all configured languages via the
MediaWiki API; human translations are current Wikipedia article revisions, plain-text extracts):

* Reference candidates per anchor x language:
  - ``human`` (every language): English anchor text (``role="anchor"``, ``label_status="anchor_reference"``)
    or the human Wikipedia translation (``role="human"``, ``label_status="clean_seed_assumed"``);
  - ``better`` (non-English languages only): LLM minimal-edit improvement of the human translation
    against the English anchor article (improve-v2 edit-only contract; ``label_status`` =
    ``agent_claimed_improvement``). English is **never** improved.
* Gold MQM annotations/scores exist **only on perturbed negatives**: positive candidates (``human``
  and ``better``) carry ``annotations.errors: []`` and ``annotations.scores: null`` — they are
  assumed-clean/claimed references with NO constructed gold MQM score (blind evaluation found
  residual language-dependent errors in them). There is no ``gold_positive`` field.
* Deterministic negative pool: for every base row (``human`` for all languages; ``better`` for
  non-English when present) perturbations are generated from the base candidate text; each negative
  carries exact gold MQM errors + scores. In per-error-count mode (``multi_perturbation.counts``)
  n=1 rows are deterministic single-op perturbations and n>=2 rows sequentially compose n distinct
  ops (no repetition) in canonical ``multi_perturbation.ops`` order; each n is configured as
  ``"all"`` (exhaustive unordered op-subset enumeration) or a numeric count N (seeded round-robin
  sample without replacement, honest shortfall/exhausted). Legacy configs without ``counts`` keep
  the historical per-op single pool plus ``count`` legacy-mode multi rows (k in
  ``[min_errors, max_errors]``).
* Triplet sampling: ordered language pairs ``s -> t`` (s != t) are sampled deterministically and
  balanced across anchors (``triplets.pairs_per_anchor`` per anchor). For each pair:
  - source role: ``anchor`` if s == "en"; else configured ``human``/``better`` filtered by availability;
  - positive tier: ``human`` if t == "en"; else configured ``human``/``better`` filtered by availability;
  - ``negatives_per_positive`` distinct valid negatives of the target base tier (same tier as the
    positive) chosen deterministically with a triplet-context seed: up to
    ``multi_negatives_per_positive`` n>=2 multi negatives plus the remainder from the n=1 single
    pool, with recorded fallbacks when one pool is short.
* ``triplets.jsonl`` holds self-contained source_text / positive_text / negative_text plus record
  references, gold negative errors/scores and per-language attribution (URL + revision id).
"""

from __future__ import annotations

import argparse
import copy
import html
import itertools
import json
import math
import random
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from . import __version__, wikipages
from .anchored import _is_prose_like
from .build_progress import BuildProgress, StageCheckpoint, compute_build_key, hash_payload
from .improve import (
    IMPROVE_SCHEMA,
    NO_OP_BETTER_REASON,
    build_improve_system_prompt,
    build_improve_user_prompt,
    build_improved_row,
    is_eligible_better_row,
    validate_improve_payload,
)
from .llm import (
    JSONRequest,
    LLMBudgetExceeded,
    LLMError,
    LLMValidationError,
    load_env,
    run_json_requests,
)
from .llm_perturb import (
    LLM_OPS,
    LLM_V2_OPS,
    PERTURB_PROMPT_VERSION_V1,
    PERTURB_PROMPT_VERSION_V2,
    PERTURB_QC_VERSION,
    PERTURB_SCHEMA,
    PERTURB_V2_SCHEMA,
    PERTURB_VERIFY_PROMPT_VERSION_V2,
    PERTURB_VERIFY_SCHEMA,
    PERTURB_VERIFY_V2_SCHEMA,
    build_perturb_system_prompt,
    build_perturb_user_prompt,
    build_perturb_verify_system_prompt,
    build_perturb_verify_user_prompt,
    is_v2_prompt_version,
    llm_edit_region,
    normalize_prompt_version_id,
    resolve_perturb_prompt_version,
    select_sentence_context,
    validate_llm_perturb_payload,
    validate_perturb_verify_payload,
    verify_prompt_version_for,
)
from .perturb import (
    NE_SWAP_STRICT_POLICY,
    PERTURBATIONS,
    TEXT_STRICT_POLICY,
    apply_perturbation,
    extract_entities,
    prose_sentences,
    sentence_start_ok,
    split_sentences,
    word_count,
)
from .pipeline import (
    IMPROVE_PROMPT_VERSION,
    PRICE_TABLE_DATE,
    SCHEMA_VERSION,
    _finalize_staging,
    _log_call,
    _log_rejected_error,
    _md_table,
    _NoLLMBackend,
    make_backend,
    sha256_file,
    utc_now_iso,
)
from .rtt_perturb import (
    DEFAULT_RTT_CONFIG,
    RTT_LABEL_STATUS,
    _eligible_rtt_bases,
    build_rtt_rows,
    rtt_typed_requested_per_doc,
    validate_rtt_config,
)
from .scoring import make_error, score_errors

REPO_ROOT = Path(__file__).resolve().parents[1]

ANCHOR_LANG = "en"
ALL_LANGUAGES = ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]
SUPPORTED_LANGS = {"en", "fr", "de", "pt", "es", "zh", "ja", "ru", "is", "cs", "da", "sv", "nb", "fi"}
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
DEFAULT_NEGATIVE_OPS = [
    "char_typo", "word_drop", "word_swap", "punct_delete", "sentence_delete", "sentence_duplicate",
    "sentence_truncate", "span_repeat", "num_swap", "case_error", "ne_swap", "parenthetical_delete",
    "unrelated_insert",
]
EXCLUDED_NEGATIVE_OPS = {"untranslated_insert": "source-language-specific across arbitrary language pairs; not supported in the triplet pipeline"}
KIND_ORDER = {"human": 0, "better": 1, "perturbed": 2, "llm_perturbed": 3, "rtt_perturbed": 4}
ALLOWED_EVAL_STRATA = (
    "source_role", "positive_tier", "negative_complexity", "source_lang", "target_lang", "negative_op", "anchor_id",
    "direction", "rtt_type", "rtt_hops", "rtt_density_tier", "rtt_segment_count", "perturbation_tier",
)
DEFAULT_EVAL_STRATA = ["source_role", "positive_tier", "negative_complexity", "target_lang"]
MULTI_VISIT_ATTEMPTS = 8
MULTI_MAX_PASSES = 64
CANDIDATE_LABEL_STATUS = {
    "human_anchor": "anchor_reference",
    "human": "clean_seed_assumed",
    "better": "agent_claimed_improvement",
    "perturbed": "gold_by_construction",
    "llm_perturbed": "llm_generated_pending_audit",
    "rtt_perturbed": "rtt_generated_pending_audit",
}
# Canonical HF subset / candidate groups in stable order. `negative_rtt` is the local
# round-trip-translation negative group (pending audit; no typed gold labels).
CANDIDATE_GROUPS = (
    "positive",
    "better",
    "negative_rule_based",
    "negative_llm",
    "negative_rtt",
)
CANDIDATE_GROUP_BY_KIND = {
    "human": "positive",
    "better": "better",
    "perturbed": "negative_rule_based",
    "llm_perturbed": "negative_llm",
    "rtt_perturbed": "negative_rtt",
}
NEGATIVE_GROUPS = ("negative_rule_based", "negative_llm", "negative_rtt")
NEGATIVE_FAMILY_BY_GROUP = {
    "negative_rule_based": "rule_based",
    "negative_llm": "llm",
    "negative_rtt": "rtt",
}
GROUP_DEFINITIONS: dict[str, dict[str, Any]] = {
    "positive": {
        "candidate_kind": "human", "role": "positive", "negative_family": None,
        "description": "Human Wikipedia translation / English anchor reference (candidate_kind='human'). "
                       "Includes English anchor human rows; every document has exactly 1 positive row.",
    },
    "better": {
        "candidate_kind": "better", "role": "positive", "negative_family": None,
        "description": "LLM minimal-edit BETTER improvements (candidate_kind='better'). Non-English languages only; "
                       "English documents have 0 better rows.",
    },
    "negative_rule_based": {
        "candidate_kinds": ["perturbed"], "negative_family": "rule_based", "role": "negative",
        "label_status": "gold_by_construction", "gold": True,
        "description": "Deterministic rule-based perturbations (candidate_kind='perturbed') with gold_by_construction "
                       "MQM errors/scores.",
    },
    "negative_llm": {
        "candidate_kinds": ["llm_perturbed"], "negative_family": "llm", "role": "negative",
        "label_status": "llm_generated_pending_audit", "gold": False,
        "description": "LLM single/multi perturbations with MetaDocEval-inspired QC and optional verifier "
                       "(candidate_kind='llm_perturbed'); pending audit, never gold_by_construction.",
    },
    "negative_rtt": {
        "candidate_kinds": ["rtt_perturbed"], "negative_family": "rtt", "role": "negative",
        "label_status": "rtt_generated_pending_audit", "gold": False,
        "description": "Local Argos round-trip-translation negatives (target sentence -> pivot -> target; "
                       "candidate_kind='rtt_perturbed'): pending audit, no typed MQM error labels or scores, "
                       "never gold_by_construction.",
    },
}
SUBSET_DIR = "subsets"
DOCUMENT_GROUPS_FILE = "subsets/document_groups.jsonl"


def candidate_group_for_kind(kind: Any) -> str | None:
    return CANDIDATE_GROUP_BY_KIND.get(str(kind)) if kind is not None else None


def negative_family_for_group(group: Any) -> str | None:
    return NEGATIVE_FAMILY_BY_GROUP.get(str(group)) if group is not None else None


def subset_path_for_group(group: str) -> str:
    return f"{SUBSET_DIR}/{group}.jsonl"

DEFAULT_CONFIG: dict[str, Any] = {
    "name": "triplets-dataset",
    "languages": list(ALL_LANGUAGES),
    "seed": 13,
    "acquisition": {
        "source": "wikipedia_pages",
        "titles": [],
        "topics": {},
        "fallback_titles": [],
        "fetch_missing": True,
        "min_interval_sec": 2.0,
        "min_words": 200,
        "max_words": 8000,
        "user_agent": None,
    },
    "multi_perturbation": {
        "enabled": False,
        # Legacy mode (counts absent/None): per-op single pool from triplets.negative_ops plus
        # `count` legacy-mode multi rows with k in [min_errors, max_errors].
        # Counts mode (`counts` object): per-n map n -> "all" | non-negative int.
        "counts": None,
        "count": 0,
        "min_errors": 2,
        "max_errors": 3,
        "ops": list(DEFAULT_NEGATIVE_OPS),
        "seed": None,
    },
    "llm_perturbation": {
        "enabled": False,
        # Counts mode: per-error-count map n -> "all" | non-negative int (same shape as multi_perturbation.counts).
        # Disabled builds may omit counts or use zero counts; enabled=true requires a non-empty counts object.
        "counts": None,
        "ops": list(LLM_OPS.keys()),
        "seed": None,
        "verify": True,
        "base_tier": "better",
    },
    "rtt_perturbation": copy.deepcopy(DEFAULT_RTT_CONFIG),
    "triplets": {
        "source_roles": ["human", "better"],
        "positive_tiers": ["human", "better"],
        "exclude_noop_better": True,
        "pairs_per_anchor": 4,
        "negatives_per_positive": 2,
        # Number of multi-error negatives selected from the n>=2 pool per (pair, source_role, positive_tier) combo
        # (0 = all single negatives; backward compatible).
        "multi_negatives_per_positive": 0,
        # Number of round-trip-translation negatives selected from the RTT pool per combo (0 = none).
        "rtt_negatives_per_positive": 0,
        "negative_ops": list(DEFAULT_NEGATIVE_OPS),
    },
    "evaluation": {
        "sample_triplets": None,  # null / <= 0 = evaluate all triplets
        "sample_direct_pairs": None,  # null / <= 0 = evaluate all direct human-vs-BETTER docs
        "sample_seed": 13,
        "stratify_by": list(DEFAULT_EVAL_STRATA),
    },
    "llm": {
        "backend": "openai",
        "model": "gpt-6-luna",
        "reasoning_effort": "low",
        "concurrency": 4,
        "replay_file": None,
        "replay_provider": "replay",
        "replay_model": "replay",
        "improve_max_output_tokens": 8000,
        "max_semantic_retries": 2,
    },
    "output": {"out_dir": None},
}


# ------------------------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------------------------


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _no_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key in config: {k!r}")
        out[k] = v
    return out


def _is_better_base_row(row: dict[str, Any]) -> bool:
    return (
        str(row.get("base_tier")) == "better"
        or row.get("candidate_kind") in ("better", "agent_improved")
    )


def _eligible_base_rows(base_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Base rows eligible for negatives/triplets: all human rows + eligible BETTER rows only."""
    return [
        b for b in base_rows
        if (not _is_better_base_row(b)) or is_eligible_better_row(b)
    ]


def is_counts_mode(cfg: dict[str, Any]) -> bool:
    """True when the config uses per-error-count generation (`multi_perturbation.counts`)."""
    mcfg = cfg.get("multi_perturbation") if isinstance(cfg, dict) else None
    return isinstance(mcfg, dict) and isinstance(mcfg.get("counts"), dict)


def is_strength_tiers_mode(cfg: dict[str, Any]) -> bool:
    """True when deterministic negatives use `multi_perturbation.strength_tiers`."""
    mcfg = cfg.get("multi_perturbation") if isinstance(cfg, dict) else None
    return isinstance(mcfg, dict) and isinstance(mcfg.get("strength_tiers"), dict)


def is_llm_strength_tiers_mode(cfg: dict[str, Any]) -> bool:
    """True when LLM negatives use `llm_perturbation.strength_tiers`."""
    lcfg = cfg.get("llm_perturbation") if isinstance(cfg, dict) else None
    return isinstance(lcfg, dict) and isinstance(lcfg.get("strength_tiers"), dict)


def allocate_tier_count(count: int, lo: int, hi: int) -> dict[int, int]:
    """Evenly allocate ``count`` rows across n in [lo, hi] (inclusive, ascending).

    k = hi-lo+1, base = count // k, rem = count % k: the first ``rem`` ascending n values get
    ``base + 1`` and the rest get ``base``. Sum equals ``count``.
    """
    k = int(hi) - int(lo) + 1
    base, rem = divmod(int(count), k)
    return {n: int(base + (1 if idx < rem else 0)) for idx, n in enumerate(range(int(lo), int(hi) + 1))}


def strength_tier_targets(strength_tiers: dict[str, dict[str, Any]]) -> dict[str, dict[int, int]]:
    """Per-tier per-n target row counts for a normalized strength_tiers object."""
    out: dict[str, dict[int, int]] = {}
    for name, tier in strength_tiers.items():
        if "errors" in tier:
            lo, hi = int(tier["errors"][0]), int(tier["errors"][1])
        else:
            lo, hi = int(tier["edits"][0]), int(tier["edits"][1])
        out[str(name)] = allocate_tier_count(int(tier["count"]), lo, hi)
    return out


def _validate_strength_tier_name(name: Any, *, prefix: str) -> str:
    if not isinstance(name, str) or not name or name != name.strip() or any(ch.isspace() for ch in name):
        raise ValueError(
            f"{prefix} tier names must be non-empty strings without whitespace, got {name!r}"
        )
    return name


def _validate_disjoint_strength_ranges(ranges: list[tuple[str, int, int]], *, prefix: str) -> None:
    ordered = sorted(ranges, key=lambda r: (r[1], r[2], r[0]))
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        if cur[1] <= prev[2]:
            raise ValueError(
                f"{prefix} strength tier ranges must be pairwise disjoint; tier {cur[0]!r} "
                f"[{cur[1]}, {cur[2]}] overlaps tier {prev[0]!r} [{prev[1]}, {prev[2]}]"
            )


def _error_sentence_indexes(final_text: str, errors: list[dict[str, Any]]) -> list[int | None]:
    """Map each gold error span to the prose sentence index in ``final_text`` (None if unmapped).

    Uses ``split_sentences`` offsets. Non-empty spans must overlap exactly one sentence; zero-length
    point spans (deletion edits) match the sentence containing the point inclusively (preferring
    half-open containment first), robust to CJK/Latin sentence punctuation.
    """
    sentences = split_sentences(final_text)
    out: list[int | None] = []
    for err in errors:
        s, e = int(err.get("span_start", 0)), int(err.get("span_end", 0))
        idx: int | None = None
        if e > s:
            hits = [
                i for i, sent in enumerate(sentences)
                if int(sent.start) < e and s < int(sent.end)
            ]
            if len(hits) == 1:
                idx = hits[0]
        else:
            for i, sent in enumerate(sentences):
                if int(sent.start) <= s < int(sent.end):
                    idx = i
                    break
            if idx is None:
                for i, sent in enumerate(sentences):
                    if int(sent.start) <= s <= int(sent.end):
                        idx = i
                        break
        out.append(idx)
    return out


def errors_in_distinct_sentences(final_text: str, errors: list[dict[str, Any]]) -> bool:
    """True when every error maps to a sentence and all mapped sentence indices are distinct."""
    if not errors:
        return False
    idxs = _error_sentence_indexes(final_text, errors)
    if any(i is None for i in idxs):
        return False
    return len(set(idxs)) == len(idxs)


def load_triplets_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"triplets config not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_json_keys)
    if not isinstance(raw, dict):
        raise ValueError("triplets config must be a JSON object")
    raw_triplets = raw.get("triplets") if isinstance(raw.get("triplets"), dict) else {}
    raw_mcfg = raw.get("multi_perturbation") if isinstance(raw.get("multi_perturbation"), dict) else {}
    cfg = _merge(DEFAULT_CONFIG, raw)
    cfg["_config_path"] = str(p)
    if not cfg.get("name") or not isinstance(cfg.get("name"), str):
        raise ValueError("config.name is required")
    langs = [str(x).strip().lower() for x in (cfg.get("languages") or []) if str(x).strip()]
    langs = list(dict.fromkeys(langs))
    if len(langs) < 2:
        raise ValueError("config.languages must list at least two languages (including 'en')")
    unknown = [x for x in langs if x not in SUPPORTED_LANGS]
    if unknown:
        raise ValueError(f"unsupported language code(s) in config.languages: {unknown}; supported: {sorted(SUPPORTED_LANGS)}")
    if ANCHOR_LANG not in langs:
        raise ValueError("config.languages must include 'en' (English anchor source for BETTER improvements)")
    cfg["languages"] = langs
    seed = cfg.get("seed", 13)
    if not _is_int(seed):
        raise ValueError("config.seed must be an integer")
    cfg["seed"] = int(seed)

    acq = cfg["acquisition"]
    if acq.get("source") not in ("wikipedia_pages", None):
        raise ValueError("acquisition.source must be 'wikipedia_pages'")
    titles = [str(t).strip() for t in (acq.get("titles") or []) if str(t).strip()]
    if not titles:
        raise ValueError("acquisition.titles must list at least one English Wikipedia title")
    if len(set(titles)) != len(titles):
        raise ValueError("acquisition.titles contains duplicate titles")
    acq["titles"] = titles
    acq["topics"] = {str(k): str(v) for k, v in (acq.get("topics") or {}).items()}
    acq["fallback_titles"] = list(dict.fromkeys(str(t).strip() for t in (acq.get("fallback_titles") or []) if str(t).strip()))
    acq["fetch_missing"] = bool(acq.get("fetch_missing", True))
    min_words = acq.get("min_words", 200)
    max_words = acq.get("max_words", 8000)
    if not _is_int(min_words) or int(min_words) < 1:
        raise ValueError("acquisition.min_words must be an integer >= 1")
    if not _is_int(max_words) or int(max_words) <= int(min_words):
        raise ValueError("acquisition.max_words must be an integer > acquisition.min_words")
    acq["min_words"] = int(min_words)
    acq["max_words"] = int(max_words)
    min_interval = acq.get("min_interval_sec", 2.0)
    if min_interval is None:
        min_interval = 2.0
    if isinstance(min_interval, bool) or not isinstance(min_interval, (int, float)) or float(min_interval) < 0:
        raise ValueError("acquisition.min_interval_sec must be a number >= 0")
    acq["min_interval_sec"] = float(min_interval)

    tcfg = cfg["triplets"]
    for key in ("source_roles", "positive_tiers"):
        vals_raw = tcfg.get(key)
        if not isinstance(vals_raw, list) or not vals_raw:
            raise ValueError(f"triplets.{key} must be a non-empty list")
        vals = [str(v).strip().lower() for v in vals_raw]
        if len(set(vals)) != len(vals):
            raise ValueError(f"triplets.{key} contains duplicates")
        bad = [v for v in vals if v not in ("human", "better")]
        if bad:
            raise ValueError(f"triplets.{key}: unknown role/tier {bad}; allowed: ['human', 'better']")
        tcfg[key] = vals
    excl_noop = tcfg.get("exclude_noop_better", True)
    if not isinstance(excl_noop, bool):
        raise ValueError("triplets.exclude_noop_better must be a boolean")
    tcfg["exclude_noop_better"] = excl_noop
    pairs = tcfg.get("pairs_per_anchor")
    total_pairs = len(langs) * (len(langs) - 1)
    if not _is_int(pairs) or int(pairs) < 1:
        raise ValueError("triplets.pairs_per_anchor must be an integer >= 1")
    if int(pairs) > total_pairs:
        raise ValueError(f"triplets.pairs_per_anchor={pairs} exceeds the {total_pairs} ordered language pairs (s != t)")
    tcfg["pairs_per_anchor"] = int(pairs)
    negpp = tcfg.get("negatives_per_positive")
    if not _is_int(negpp) or int(negpp) < 1:
        raise ValueError("triplets.negatives_per_positive must be an integer >= 1")
    tcfg["negatives_per_positive"] = int(negpp)
    ops_raw = tcfg.get("negative_ops")
    if not isinstance(ops_raw, list) or not ops_raw:
        raise ValueError("triplets.negative_ops must be a non-empty list")
    ops = [str(o).strip() for o in ops_raw]
    if len(set(ops)) != len(ops):
        raise ValueError("triplets.negative_ops contains duplicates")
    bad_ops = [o for o in ops if o not in PERTURBATIONS]
    if bad_ops:
        raise ValueError(f"unknown negative_ops: {bad_ops}; known: {sorted(PERTURBATIONS)}")
    excluded = [o for o in ops if o in EXCLUDED_NEGATIVE_OPS]
    if excluded:
        raise ValueError(f"negative_ops must not include {excluded}: {EXCLUDED_NEGATIVE_OPS[excluded[0]]}")
    tcfg["negative_ops"] = ops
    if int(negpp) > len(ops):
        raise ValueError(f"triplets.negatives_per_positive={negpp} cannot exceed len(triplets.negative_ops)={len(ops)}")
    mnegpp = tcfg.get("multi_negatives_per_positive", 0)
    if not _is_int(mnegpp) or int(mnegpp) < 0:
        raise ValueError("triplets.multi_negatives_per_positive must be an integer >= 0")
    if int(mnegpp) > int(negpp):
        raise ValueError(
            f"triplets.multi_negatives_per_positive={mnegpp} cannot exceed negatives_per_positive={negpp}"
        )
    tcfg["multi_negatives_per_positive"] = int(mnegpp)
    rttnegpp = tcfg.get("rtt_negatives_per_positive", 0)
    if not _is_int(rttnegpp) or int(rttnegpp) < 0:
        raise ValueError("triplets.rtt_negatives_per_positive must be an integer >= 0")
    if int(mnegpp) + int(rttnegpp) > int(negpp):
        raise ValueError(
            f"triplets.multi_negatives_per_positive ({mnegpp}) + rtt_negatives_per_positive ({rttnegpp}) "
            f"cannot exceed negatives_per_positive={negpp}"
        )
    tcfg["rtt_negatives_per_positive"] = int(rttnegpp)

    # -- deterministic negatives config (legacy count/min/max OR per-error counts) -------------
    mcfg = cfg["multi_perturbation"]
    if not isinstance(mcfg, dict):
        raise ValueError("config.multi_perturbation must be a JSON object")
    allowed_mkeys = {"enabled", "counts", "strength_tiers", "ops", "seed", "count", "min_errors", "max_errors", "ne_swap_policy", "text_policy"}
    bad_mkeys = sorted(set(mcfg) - allowed_mkeys)
    if bad_mkeys:
        raise ValueError(f"unknown multi_perturbation config key(s): {bad_mkeys}")
    if "ne_swap_policy" in raw_mcfg:
        nsp = mcfg.get("ne_swap_policy")
        if nsp != NE_SWAP_STRICT_POLICY:
            raise ValueError(
                f"multi_perturbation.ne_swap_policy must be {NE_SWAP_STRICT_POLICY!r} (only allowed value), got {nsp!r}"
            )
        mcfg["ne_swap_policy"] = NE_SWAP_STRICT_POLICY
    if "text_policy" in raw_mcfg:
        tsp = mcfg.get("text_policy")
        if tsp != TEXT_STRICT_POLICY:
            raise ValueError(
                f"multi_perturbation.text_policy must be {TEXT_STRICT_POLICY!r} (only allowed value), got {tsp!r}"
            )
        mcfg["text_policy"] = TEXT_STRICT_POLICY
    menabled = mcfg.get("enabled", False)
    if not isinstance(menabled, bool):
        raise ValueError("multi_perturbation.enabled must be a boolean")
    mcfg["enabled"] = menabled
    mops_raw = mcfg.get("ops")
    if not isinstance(mops_raw, list) or not mops_raw:
        raise ValueError("multi_perturbation.ops must be a non-empty list")
    mops = [str(o).strip() for o in mops_raw]
    if len(set(mops)) != len(mops):
        raise ValueError("multi_perturbation.ops contains duplicates")
    bad_mops = [o for o in mops if o not in PERTURBATIONS]
    if bad_mops:
        raise ValueError(f"unknown multi_perturbation.ops: {bad_mops}; known: {sorted(PERTURBATIONS)}")
    excl_mops = [o for o in mops if o in EXCLUDED_NEGATIVE_OPS]
    if excl_mops:
        raise ValueError(
            f"multi_perturbation.ops must not include {excl_mops}: {EXCLUDED_NEGATIVE_OPS[excl_mops[0]]}"
        )
    mcfg["ops"] = mops
    mseed = mcfg.get("seed")
    if mseed is None:
        mseed = cfg["seed"]
    if not _is_int(mseed):
        raise ValueError("multi_perturbation.seed must be an integer")
    mcfg["seed"] = int(mseed)
    raw_has_counts = "counts" in raw_mcfg
    raw_has_mstrength = "strength_tiers" in raw_mcfg
    if raw_has_mstrength:
        conflict = sorted(k for k in ("counts", "count", "min_errors", "max_errors") if k in raw_mcfg)
        if conflict:
            raise ValueError(
                f"multi_perturbation: strength_tiers cannot be combined with counts/legacy key(s) {conflict}; "
                "use either strength_tiers or counts/legacy mode"
            )
        st_raw = mcfg.get("strength_tiers")
        if not isinstance(st_raw, dict) or not st_raw:
            raise ValueError("multi_perturbation.strength_tiers must be a non-empty JSON object")
        st_norm: dict[str, dict[str, Any]] = {}
        tier_ranges: list[tuple[str, int, int]] = []
        for tname, tval in st_raw.items():
            tname = _validate_strength_tier_name(tname, prefix="multi_perturbation")
            if not isinstance(tval, dict):
                raise ValueError(
                    f"multi_perturbation.strength_tiers[{tname!r}] must be a JSON object"
                )
            bad_tkeys = sorted(set(tval) - {"errors", "count", "distinct_sentences"})
            if bad_tkeys:
                raise ValueError(
                    f"unknown multi_perturbation.strength_tiers[{tname!r}] key(s): {bad_tkeys}"
                )
            missing_tkeys = sorted({"errors", "count"} - set(tval))
            if missing_tkeys:
                raise ValueError(
                    f"multi_perturbation.strength_tiers[{tname!r}] missing key(s): {missing_tkeys}"
                )
            errs_raw = tval.get("errors")
            if not isinstance(errs_raw, (list, tuple)) or len(errs_raw) != 2:
                raise ValueError(
                    f"multi_perturbation.strength_tiers[{tname!r}].errors must be a two-integer list [lo, hi]"
                )
            elo, ehi = errs_raw[0], errs_raw[1]
            if not _is_int(elo) or not _is_int(ehi):
                raise ValueError(
                    f"multi_perturbation.strength_tiers[{tname!r}].errors entries must be integers"
                )
            if not (1 <= int(elo) <= int(ehi) <= len(mops)):
                raise ValueError(
                    f"multi_perturbation.strength_tiers[{tname!r}].errors must satisfy "
                    f"1 <= lo <= hi <= len(ops)={len(mops)}, got [{elo}, {ehi}]"
                )
            cnt = tval.get("count")
            if not _is_int(cnt) or int(cnt) < 0:
                raise ValueError(
                    f"multi_perturbation.strength_tiers[{tname!r}].count must be an integer >= 0"
                )
            distinct = tval.get("distinct_sentences", False)
            if not isinstance(distinct, bool):
                raise ValueError(
                    f"multi_perturbation.strength_tiers[{tname!r}].distinct_sentences must be a boolean"
                )
            st_norm[tname] = {
                "errors": [int(elo), int(ehi)],
                "count": int(cnt),
                "distinct_sentences": bool(distinct),
            }
            tier_ranges.append((tname, int(elo), int(ehi)))
        _validate_disjoint_strength_ranges(tier_ranges, prefix="multi_perturbation")
        mcfg.pop("counts", None)
        mcfg.pop("count", None)
        mcfg.pop("min_errors", None)
        mcfg.pop("max_errors", None)
        mcfg["strength_tiers"] = st_norm
        if "negative_ops" not in raw_triplets:
            tcfg["negative_ops"] = list(mops)
        elif tcfg["negative_ops"] != mops:
            raise ValueError(
                "triplets.negative_ops must equal multi_perturbation.ops in strength-tier mode "
                "(unified ops for all n including n=1)"
            )
        if int(negpp) > len(tcfg["negative_ops"]):
            raise ValueError(f"triplets.negatives_per_positive={negpp} cannot exceed len(triplets.negative_ops)={len(tcfg['negative_ops'])}")
    elif raw_has_counts:
        legacy_present = sorted(k for k in ("count", "min_errors", "max_errors") if k in raw_mcfg)
        if legacy_present:
            raise ValueError(
                f"multi_perturbation: counts cannot be combined with legacy key(s) {legacy_present}; "
                "use either per-error counts or legacy count/min_errors/max_errors"
            )
        counts_raw = mcfg.get("counts")
        if not isinstance(counts_raw, dict) or not counts_raw:
            raise ValueError(
                "multi_perturbation.counts must be a non-empty JSON object mapping positive integer strings "
                "('1', '2', ...) to 'all' or non-negative integers"
            )
        counts_norm: dict[str, Any] = {}
        for k, v in counts_raw.items():
            if not isinstance(k, str) or not k.isdigit() or int(k) < 1 or str(int(k)) != k:
                raise ValueError(
                    f"multi_perturbation.counts key {k!r} invalid: keys must be positive integer strings "
                    "('1', '2', ...) without leading zeros"
                )
            n = int(k)
            if n > len(mops):
                raise ValueError(
                    f"multi_perturbation.counts[{k!r}] error count {n} exceeds len(multi_perturbation.ops)={len(mops)}"
                )
            if v == "all":
                val: Any = "all"
            elif _is_int(v) and int(v) >= 0:
                val = int(v)
            else:
                raise ValueError(
                    f"multi_perturbation.counts[{k!r}] must be 'all' or a non-negative integer, got {v!r}"
                )
            counts_norm[str(n)] = val
        mcfg["counts"] = {str(n): counts_norm[str(n)] for n in sorted(int(x) for x in counts_norm)}
        for k in ("count", "min_errors", "max_errors"):
            mcfg.pop(k, None)
        # Counts mode unifies n=1 and n>=2 ops on multi_perturbation.ops.
        if "negative_ops" not in raw_triplets:
            tcfg["negative_ops"] = list(mops)
        elif tcfg["negative_ops"] != mops:
            raise ValueError(
                "triplets.negative_ops must equal multi_perturbation.ops in counts mode "
                "(unified ops for all n including n=1)"
            )
        if int(negpp) > len(tcfg["negative_ops"]):
            raise ValueError(f"triplets.negatives_per_positive={negpp} cannot exceed len(triplets.negative_ops)={len(tcfg['negative_ops'])}")
    else:
        mcfg.pop("counts", None)
        mcount = mcfg.get("count", 0)
        if not _is_int(mcount) or int(mcount) < 0:
            raise ValueError("multi_perturbation.count must be an integer >= 0")
        mcfg["count"] = int(mcount)
        min_err = mcfg.get("min_errors", 2)
        max_err = mcfg.get("max_errors", 3)
        if not _is_int(min_err) or int(min_err) < 2:
            raise ValueError("multi_perturbation.min_errors must be an integer >= 2")
        if not _is_int(max_err) or int(max_err) < int(min_err):
            raise ValueError("multi_perturbation.max_errors must be an integer >= min_errors")
        mcfg["min_errors"] = int(min_err)
        mcfg["max_errors"] = int(max_err)
        if len(mops) < int(max_err):
            raise ValueError(
                f"multi_perturbation.ops has {len(mops)} ops, fewer than max_errors={max_err} "
                "(each multi row needs k distinct ops)"
            )

    # -- LLM perturbation config (optional; disabled by default) -----------------------------
    lcfg_raw = cfg.get("llm_perturbation")
    if not isinstance(lcfg_raw, dict):
        raise ValueError("config.llm_perturbation must be a JSON object")
    allowed_lkeys = {"enabled", "counts", "strength_tiers", "ops", "seed", "verify", "base_tier", "prompt_version"}
    bad_lkeys = sorted(set(lcfg_raw) - allowed_lkeys)
    if bad_lkeys:
        raise ValueError(f"unknown llm_perturbation config key(s): {bad_lkeys}")
    lenabled = lcfg_raw.get("enabled", False)
    if not isinstance(lenabled, bool):
        raise ValueError("llm_perturbation.enabled must be a boolean")
    lverify = lcfg_raw.get("verify", True)
    if not isinstance(lverify, bool):
        raise ValueError("llm_perturbation.verify must be a boolean")
    lbase_tier = lcfg_raw.get("base_tier", "better")
    if not isinstance(lbase_tier, str) or lbase_tier not in ("better", "human", "both"):
        raise ValueError(
            "llm_perturbation.base_tier must be one of 'better', 'human', 'both' "
            f"(default 'better'), got {lbase_tier!r}"
        )
    lops_raw = lcfg_raw.get("ops")
    if not isinstance(lops_raw, list) or not lops_raw:
        raise ValueError("llm_perturbation.ops must be a non-empty list")
    lops: list[str] = []
    for o in lops_raw:
        if not isinstance(o, str):
            raise ValueError(f"llm_perturbation.ops entries must be strings, got {o!r}")
        lops.append(o.strip())
    if len(set(lops)) != len(lops):
        raise ValueError("llm_perturbation.ops contains duplicates")
    bad_lops = [o for o in lops if o not in LLM_OPS]
    if bad_lops:
        raise ValueError(
            f"unknown llm_perturbation.ops: {bad_lops}; known LLM_OPS: {sorted(LLM_OPS)}"
        )
    lprompt_explicit = "prompt_version" in lcfg_raw
    lprompt_id = normalize_prompt_version_id(lcfg_raw.get("prompt_version"))
    if lprompt_id == "v2":
        bad_v2_ops = [o for o in lops if o not in LLM_V2_OPS]
        if bad_v2_ops:
            raise ValueError(
                f"llm_perturbation.prompt_version 'v2' ({PERTURB_PROMPT_VERSION_V2}) supports only the semantic "
                f"ops {list(LLM_V2_OPS)}; got unsupported op(s): {bad_v2_ops}"
            )
    lseed = lcfg_raw.get("seed")
    if lseed is None:
        lseed = cfg["seed"]
    if not _is_int(lseed):
        raise ValueError("llm_perturbation.seed must be an integer or null")
    raw_lcfg = raw.get("llm_perturbation") if isinstance(raw.get("llm_perturbation"), dict) else {}
    if "strength_tiers" in raw_lcfg:
        if "counts" in raw_lcfg:
            raise ValueError(
                "llm_perturbation: strength_tiers cannot be combined with counts; use one mode"
            )
        lst_raw = lcfg_raw.get("strength_tiers")
        if not isinstance(lst_raw, dict) or not lst_raw:
            raise ValueError("llm_perturbation.strength_tiers must be a non-empty JSON object")
        lst_norm: dict[str, dict[str, Any]] = {}
        ltier_ranges: list[tuple[str, int, int]] = []
        for tname, tval in lst_raw.items():
            tname = _validate_strength_tier_name(tname, prefix="llm_perturbation")
            if not isinstance(tval, dict):
                raise ValueError(
                    f"llm_perturbation.strength_tiers[{tname!r}] must be a JSON object"
                )
            bad_tkeys = sorted(set(tval) - {"edits", "count"})
            if bad_tkeys:
                raise ValueError(
                    f"unknown llm_perturbation.strength_tiers[{tname!r}] key(s): {bad_tkeys}"
                )
            missing_tkeys = sorted({"edits", "count"} - set(tval))
            if missing_tkeys:
                raise ValueError(
                    f"llm_perturbation.strength_tiers[{tname!r}] missing key(s): {missing_tkeys}"
                )
            edits_raw = tval.get("edits")
            if not isinstance(edits_raw, (list, tuple)) or len(edits_raw) != 2:
                raise ValueError(
                    f"llm_perturbation.strength_tiers[{tname!r}].edits must be a two-integer list [lo, hi]"
                )
            elo, ehi = edits_raw[0], edits_raw[1]
            if not _is_int(elo) or not _is_int(ehi):
                raise ValueError(
                    f"llm_perturbation.strength_tiers[{tname!r}].edits entries must be integers"
                )
            if not (1 <= int(elo) <= int(ehi) <= len(lops)):
                raise ValueError(
                    f"llm_perturbation.strength_tiers[{tname!r}].edits must satisfy "
                    f"1 <= lo <= hi <= len(ops)={len(lops)}, got [{elo}, {ehi}]"
                )
            cnt = tval.get("count")
            if not _is_int(cnt) or int(cnt) < 0:
                raise ValueError(
                    f"llm_perturbation.strength_tiers[{tname!r}].count must be an integer >= 0"
                )
            lst_norm[tname] = {"edits": [int(elo), int(ehi)], "count": int(cnt)}
            ltier_ranges.append((tname, int(elo), int(ehi)))
        _validate_disjoint_strength_ranges(ltier_ranges, prefix="llm_perturbation")
        lcfg_norm = {
            "enabled": lenabled,
            "strength_tiers": lst_norm,
            "ops": lops,
            "seed": int(lseed),
            "verify": lverify,
            "base_tier": lbase_tier,
        }
        if lprompt_explicit:
            lcfg_norm["prompt_version"] = lprompt_id
        cfg["llm_perturbation"] = lcfg_norm
    else:
        lcounts_raw = lcfg_raw.get("counts")
        lcounts_norm: dict[str, Any] = {}
        if lcounts_raw is None:
            if lenabled:
                raise ValueError(
                    "llm_perturbation.enabled=true requires a non-empty llm_perturbation.counts object "
                    "or llm_perturbation.strength_tiers object "
                    "(counts maps positive integer strings to 'all' or non-negative integers)"
                )
        else:
            if not isinstance(lcounts_raw, dict):
                raise ValueError(
                    "llm_perturbation.counts must be a JSON object mapping positive integer strings "
                    "('1', '2', ...) to 'all' or non-negative integers"
                )
            if lenabled and not lcounts_raw:
                raise ValueError("llm_perturbation.enabled=true requires a non-empty llm_perturbation.counts object")
            for k, v in lcounts_raw.items():
                if not isinstance(k, str) or not k.isdigit() or int(k) < 1 or str(int(k)) != k:
                    raise ValueError(
                        f"llm_perturbation.counts key {k!r} invalid: keys must be positive integer strings "
                        "('1', '2', ...) without leading zeros"
                    )
                n = int(k)
                if n > len(lops):
                    raise ValueError(
                        f"llm_perturbation.counts[{k!r}] error count {n} exceeds len(llm_perturbation.ops)={len(lops)}"
                    )
                if v == "all":
                    val: Any = "all"
                elif _is_int(v) and int(v) >= 0:
                    val = int(v)
                else:
                    raise ValueError(
                        f"llm_perturbation.counts[{k!r}] must be 'all' or a non-negative integer, got {v!r}"
                    )
                lcounts_norm[str(n)] = val
        lcfg_norm = {
            "enabled": lenabled,
            "counts": {str(n): lcounts_norm[str(n)] for n in sorted(int(x) for x in lcounts_norm)},
            "ops": lops,
            "seed": int(lseed),
            "verify": lverify,
            "base_tier": lbase_tier,
        }
        if lprompt_explicit:
            lcfg_norm["prompt_version"] = lprompt_id
        cfg["llm_perturbation"] = lcfg_norm

    # -- round-trip-translation (RTT) config (optional; disabled/zero by default) --------------
    rtt_raw = raw.get("rtt_perturbation", DEFAULT_RTT_CONFIG)
    cfg["rtt_perturbation"] = validate_rtt_config(rtt_raw, config_seed=int(cfg["seed"]))

    # -- evaluation subset sampling -----------------------------------------------------------
    ecfg = cfg["evaluation"]
    if not isinstance(ecfg, dict):
        raise ValueError("config.evaluation must be a JSON object")
    bad_ekeys = sorted(set(ecfg) - {"sample_triplets", "sample_direct_pairs", "sample_seed", "stratify_by"})
    if bad_ekeys:
        raise ValueError(f"unknown evaluation config key(s): {bad_ekeys}")
    for key in ("sample_triplets", "sample_direct_pairs"):
        val = ecfg.get(key)
        if val is None:
            ecfg[key] = None
        elif _is_int(val):
            ecfg[key] = int(val) if int(val) > 0 else None
        else:
            raise ValueError(f"evaluation.{key} must be null or an integer (null/<=0 means all)")
    eseed = ecfg.get("sample_seed", 13)
    if eseed is None:
        eseed = 13
    if not _is_int(eseed):
        raise ValueError("evaluation.sample_seed must be an integer")
    ecfg["sample_seed"] = int(eseed)
    strata_raw = ecfg.get("stratify_by", list(DEFAULT_EVAL_STRATA))
    if not isinstance(strata_raw, list):
        raise ValueError("evaluation.stratify_by must be a list of stratum keys")
    strata = [str(s).strip() for s in strata_raw]
    if len(set(strata)) != len(strata):
        raise ValueError("evaluation.stratify_by contains duplicates")
    bad_strata = [s for s in strata if s not in ALLOWED_EVAL_STRATA]
    if bad_strata:
        raise ValueError(
            f"evaluation.stratify_by unknown key(s) {bad_strata}; allowed: {list(ALLOWED_EVAL_STRATA)}"
        )
    ecfg["stratify_by"] = strata

    llm = cfg["llm"]
    backend = llm.get("backend")
    if backend in ("openai-batch", "batch"):
        raise ValueError("llm.backend 'openai-batch' is not supported by the triplets pipeline: use sync 'openai' or 'replay' (no Batch API)")
    if backend not in (None, "openai", "replay"):
        raise ValueError(f"unknown llm.backend: {backend!r} (expected 'openai' or 'replay')")
    effort = llm.get("reasoning_effort")
    if effort is not None and effort not in REASONING_EFFORTS:
        raise ValueError(f"llm.reasoning_effort must be one of {list(REASONING_EFFORTS)}")
    conv = llm.get("concurrency", 4)
    if not _is_int(conv) or int(conv) < 1:
        raise ValueError("llm.concurrency must be an integer >= 1")
    llm["concurrency"] = int(conv)
    tok = llm.get("improve_max_output_tokens", 8000)
    if not _is_int(tok) or int(tok) < 1:
        raise ValueError("llm.improve_max_output_tokens must be an integer >= 1")
    llm["improve_max_output_tokens"] = int(tok)
    retries = llm.get("max_semantic_retries", 2)
    if not _is_int(retries) or int(retries) < 0:
        raise ValueError("llm.max_semantic_retries must be an integer >= 0")
    llm["max_semantic_retries"] = int(retries)
    return cfg


# ------------------------------------------------------------------------------------------------
# Reference rows (human + better)
# ------------------------------------------------------------------------------------------------


def _article_fields(a: dict[str, Any], lang: str) -> dict[str, Any]:
    d = a["docs"][lang]
    return {
        "anchor_id": a["anchor_id"], "lang": lang, "topic": a["topic"], "doc_id": d["doc_id"],
        "title": d["title"], "url": d["url"], "revision_id": d["revision_id"], "timestamp": d["timestamp"],
    }


def build_human_rows(anchors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One ``human`` candidate row per anchor x language (en = anchor reference; others = human translation)."""
    rows: list[dict[str, Any]] = []
    for a in anchors:
        for lang in a["languages"]:
            doc = a["docs"][lang]
            text = doc["text"]
            is_en = lang == ANCHOR_LANG
            ann = {
                "label_status": "anchor_reference" if is_en else "clean_seed_assumed",
                "errors": [],
                # Positives are assumed-clean/claimed reference texts, never constructed-gold MQM annotations:
                # no gold MQM score is attached to human (or better) positives; only perturbed negatives carry gold.
                "scores": None,
                "note": (
                    "Clean English anchor article; reference text used ONLY as the source for BETTER improvements "
                    "of the other languages (no BETTER tier for English). Assumed-clean reference with NO constructed "
                    "gold MQM score or gold MQM annotation; residual errors may exist (blind MQM-judge evaluation "
                    "found language-dependent background errors in every language)."
                    if is_en else
                    "Human translation = current Wikipedia article revision (plain-text extract). Assumed-clean seed "
                    "and positive candidate for the 'human' tier with NO constructed gold MQM score or gold MQM "
                    "annotation; residual errors may exist (blind MQM-judge evaluation found language-dependent "
                    "background errors in every language)."
                ),
            }
            row = {
                **_article_fields(a, lang),
                "record_id": f"{a['anchor_id']}:{lang}:human",
                "candidate_kind": "human", "group": "positive", "role": "anchor" if is_en else "human", "base_tier": "human",
                "perturbation": None, "candidate_text": text, "base_text": None,
                "annotations": ann,
                "provenance": {
                    "source": "wikipedia_pages", "title": doc["title"], "url": doc["url"],
                    "revision_id": doc["revision_id"], "timestamp": doc["timestamp"],
                    "retrieved_at": doc.get("retrieved_at"),
                    "note": "Current Wikipedia article revision plain-text extract (CC BY-SA 4.0); not a CX raw-MT pair.",
                },
                "schema_version": SCHEMA_VERSION,
            }
            rows.append(row)
    return rows


def _improve_doc(a: dict[str, Any], lang: str) -> dict[str, Any]:
    en_doc = a["docs"][ANCHOR_LANG]
    doc = a["docs"][lang]
    return {
        "doc_id": doc["doc_id"], "source_lang": ANCHOR_LANG, "target_lang": lang,
        "source_text": en_doc["text"], "target_text": doc["text"],
        "meta": {
            "sourceTitle": en_doc["title"], "targetTitle": doc["title"],
            "sourceURL": en_doc["url"], "targetURL": doc["url"], "publishedDate": doc["timestamp"],
        },
        "stats": doc["stats"],
    }


def _run_json_requests(backend: Any, requests: list[JSONRequest], concurrency: int) -> dict[str, Any]:
    """Run JSON requests; concurrent sync calls when concurrency > 1 (never for replay)."""
    if concurrency <= 1 or backend.name == "replay" or not hasattr(backend, "complete_json"):
        return run_json_requests(backend, requests)
    out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futures = {
            pool.submit(
                backend.complete_json, req.request_id, req.system, req.user,
                schema_name=req.schema_name, schema=req.schema, validator=req.validator,
                max_output_tokens=req.max_output_tokens,
            ): req.request_id
            for req in requests
        }
        for fut in as_completed(futures):
            rid = futures[fut]
            try:
                out[rid] = fut.result()
            except LLMValidationError as exc:
                out[rid] = exc
    return out


def _problems_indicate_noop_better(problems: Any) -> bool:
    if isinstance(problems, list):
        return any(
            "no_effective_edits" in str(p) or "no_op_better_rejected" in str(p)
            for p in problems
        )
    return "no_effective_edits" in str(problems) or "no_op_better_rejected" in str(problems)


def run_triplet_improvements(
    backend: Any,
    anchors: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    max_output_tokens: int,
    calls: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    concurrency: int = 1,
) -> list[dict[str, Any]]:
    """BETTER rows for non-English languages only (improved against the English anchor article)."""
    rows: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    requests: list[JSONRequest] = []
    meta_by_rid: dict[str, dict[str, Any]] = {}
    exclude_noop_better = bool(cfg["triplets"].get("exclude_noop_better", True))
    for a in anchors:
        en_doc = a["docs"][ANCHOR_LANG]
        for lang in a["languages"]:
            if lang == ANCHOR_LANG:
                continue  # never create BETTER for English
            doc = a["docs"][lang]
            aid, did = a["anchor_id"], doc["doc_id"]
            imp_doc = _improve_doc(a, lang)
            rid = f"improve:{ANCHOR_LANG}2{lang}:{did}:{IMPROVE_PROMPT_VERSION}"
            target_text = doc["text"]

            def validator(
                payload: dict[str, Any],
                _t: str = target_text,
                _d: str = did,
                _excl: bool = exclude_noop_better,
            ) -> tuple[bool, Any]:
                ok, problems, _ = validate_improve_payload(
                    payload, _t, _d, exclude_noop_better=_excl
                )
                return ok, problems

            requests.append(JSONRequest(
                request_id=rid, system=build_improve_system_prompt(ANCHOR_LANG, lang),
                user=build_improve_user_prompt(imp_doc), schema_name="translation_improvement",
                schema=IMPROVE_SCHEMA, validator=validator, max_output_tokens=max_output_tokens,
            ))
            meta_by_rid[rid] = {"anchor": a, "lang": lang, "doc": doc, "en_doc": en_doc, "improve_doc": imp_doc}
            plans.append({"request_id": rid, "anchor_id": aid, "lang": lang, "doc_id": did})
    print(f"[llm] BETTER requests: {len(requests)} non-English docs (English anchor is never improved); "
          f"backend={backend.name} model={backend.model} concurrency={concurrency}", flush=True)
    results = _run_json_requests(backend, requests, concurrency)
    done = 0
    for plan in plans:
        rid = plan["request_id"]
        meta = meta_by_rid[rid]
        a, lang, doc, en_doc = meta["anchor"], meta["lang"], meta["doc"], meta["en_doc"]
        did = doc["doc_id"]
        res = results.get(rid)
        if isinstance(res, LLMValidationError):
            _log_rejected_error(calls, failures, backend=backend, kind="improve", request_id=rid,
                                doc_id=did, op=None, exc=res)
            failures[-1]["lang"] = lang
            res_problems = getattr(res, "problems", None)
            if _problems_indicate_noop_better(res_problems):
                failures[-1]["reason"] = NO_OP_BETTER_REASON
                failures[-1]["problems"] = res_problems
                failures[-1]["no_op_better"] = True
            print(f"[llm] rejected {did} ({lang}): validation error", flush=True)
            continue
        if res is None:
            raise LLMError(f"no response produced for improve request {rid!r}")
        resp = res
        ok, problems, info = validate_improve_payload(
            resp.parsed, doc["text"], did, exclude_noop_better=exclude_noop_better
        )
        if not ok:
            _log_call(calls, request_id=rid, kind="improve", doc_id=did, op=None, status="rejected", resp=resp, problems=problems)
            failure = {"request_id": rid, "kind": "improve", "doc_id": did, "lang": lang, "status": "rejected",
                       "problems": problems}
            if info.get("rejection_reason") == NO_OP_BETTER_REASON or info.get("no_op_better"):
                failure["reason"] = NO_OP_BETTER_REASON
                failure["no_op_better"] = True
            failures.append(failure)
            print(f"[llm] rejected {did} ({lang}): {problems[:1]}", flush=True)
            continue
        payload = {"doc_id": did, "improved_text": info["improved_text"], "edits": info["edits"]}
        row = build_improved_row(f"{ANCHOR_LANG}2{lang}", meta["improve_doc"], payload, info, provenance={
            "provider": resp.provider, "model": resp.model, "request_id": resp.request_id, "cached": resp.cached,
        })
        row["record_id"] = f"{a['anchor_id']}:{lang}:better"
        row.update(_article_fields(a, lang))
        row.update({
            "candidate_kind": "better", "group": "better", "base_tier": "better", "perturbation": None, "role": "better",
            "base_text": doc["text"], "default_text": doc["text"],
            "source_lang": ANCHOR_LANG, "target_lang": lang, "lang_pair": f"{ANCHOR_LANG}2{lang}",
            "source_title": en_doc["title"], "target_title": doc["title"],
            "source_url": en_doc["url"], "target_url": doc["url"],
            "improve_source": {
                "lang": ANCHOR_LANG, "title": en_doc["title"], "url": en_doc["url"],
                "revision_id": en_doc["revision_id"], "timestamp": en_doc["timestamp"],
            },
        })
        row["provenance"].update({
            "prompt_version": IMPROVE_PROMPT_VERSION, "improve_against": ANCHOR_LANG,
            "note": "Minimal-edit improvement of the human Wikipedia translation generated against the English anchor "
                    "article (improve-v2 edit-only contract). Claimed, not yet verified by an independent judge or human audit.",
        })
        row["annotations"] = {
            "label_status": "agent_claimed_improvement", "errors": [], "scores": None,
            "note": "BETTER tier: claimed minimal-edit improvement over the human Wikipedia translation; edits carry "
                    "rationales, pending independent MQM audit. Positive candidate with NO constructed gold MQM score "
                    "or gold MQM annotation (residual errors may exist).",
        }
        row["schema_version"] = SCHEMA_VERSION
        _log_call(calls, request_id=rid, kind="improve", doc_id=did, op=None, status="accepted", resp=resp)
        rows.append(row)
        done += 1
        print(f"[llm] accepted BETTER {done} ({did}, cached={resp.cached}, edits={info['n_edits']})", flush=True)
    print(f"[llm] BETTER accepted {len(rows)}/{len(requests)} non-English docs", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------
# Deterministic negatives
# ------------------------------------------------------------------------------------------------


def _triplet_error_sentence_ok(base_text: str, op: str, err: dict[str, Any]) -> bool:
    """Like anchored._error_sentence_ok: reject perturbations that land on citations/templates/non-prose."""
    if op == "sentence_delete":
        return _is_prose_like(str(err.get("removed_text") or ""))
    if op == "sentence_duplicate":
        return _is_prose_like(str(err.get("span_text") or ""))
    if op == "sentence_truncate":
        return _is_prose_like(str(err.get("original_span_text") or ""))
    if op == "unrelated_insert":
        return _is_prose_like(str(err.get("span_text") or ""))
    pos = int(err.get("span_start") or 0)
    for s in split_sentences(base_text):
        if s.start <= pos <= s.end:
            return _is_prose_like(s.text)
    return True


def _apply_triplet_prose_op(base_text: str, op: str, seed_key: str, ctx: dict[str, Any], *,
                            attempts: int = 12) -> tuple[dict[str, Any] | None, str]:
    """Apply one deterministic op with derived-seed retries when it lands on a non-prose sentence."""
    for attempt in range(attempts):
        rng = random.Random(seed_key if attempt == 0 else f"{seed_key}:retry{attempt}")
        res = apply_perturbation(base_text, op, rng, dict(ctx))
        if res is None:
            return None, "skipped_unavailable"
        if _triplet_error_sentence_ok(base_text, op, res["error"]):
            return res, "applied"
    return None, "skipped_non_prose"


def _triplet_pools(anchors: list[dict[str, Any]], langs: list[str], seed: int) -> dict[str, dict[str, dict[str, list[str]]]]:
    """Per-language, per-document cross-document sentence/entity pools (CJK-aware variant of build_pools)."""
    pools_by_lang: dict[str, dict[str, dict[str, list[str]]]] = {}
    for lang in langs:
        docs_l = [{"doc_id": a["docs"][lang]["doc_id"], "target_text": a["docs"][lang]["text"]} for a in anchors]
        rng = random.Random(seed)
        sents_by_doc: dict[str, list[str]] = {}
        ents_by_doc: dict[str, list[str]] = {}
        for d in docs_l:
            text = d["target_text"]
            sents: list[str] = []
            for s in prose_sentences(text, min_words=8):
                if 8 <= word_count(s.text) <= 30 and s.text.rstrip()[-1:] in ".!?…。！？" and sentence_start_ok(s.text[0]):
                    sents.append(s.text)
            sents_by_doc[d["doc_id"]] = sents
            ents_by_doc[d["doc_id"]] = extract_entities(text)
        pools: dict[str, dict[str, list[str]]] = {}
        for d in docs_l:
            did = d["doc_id"]
            sents = []
            ents = []
            for other in docs_l:
                if other["doc_id"] == did:
                    continue
                sents.extend(sents_by_doc[other["doc_id"]])
                ents.extend(ents_by_doc[other["doc_id"]])
            rng.shuffle(sents)
            rng.shuffle(ents)
            pools[did] = {"sentence_pool": sents[:3000], "entity_pool": list(dict.fromkeys(ents))[:3000]}
        pools_by_lang[lang] = pools
    return pools_by_lang


def _build_single_negative_row(
    base: dict[str, Any], new_text: str, err: dict[str, Any], op: str, seed_key: str,
) -> dict[str, Any]:
    """Single-error negative row (complexity='single') with gold-by-construction MQM error/score."""
    lang, aid, tier, doc_id = base["lang"], base["anchor_id"], base["base_tier"], base["doc_id"]
    wc = max(1, word_count(new_text))
    spec = PERTURBATIONS[op]
    rid = f"{aid}:{lang}:{tier}:neg_{op}"
    provenance: dict[str, Any] = {
        "generator": "deterministic", "op": op, "seed_key": seed_key, "base_tier": tier,
        "base_record_id": base["record_id"], "research": spec["research"], "note": spec["description"],
        "text_policy": TEXT_STRICT_POLICY,
    }
    if op == "ne_swap":
        provenance["ne_swap_policy"] = NE_SWAP_STRICT_POLICY
    return {
        **_article_fields({"anchor_id": aid, "topic": base["topic"], "docs": {lang: {
            "doc_id": doc_id, "title": base["title"], "url": base["url"],
            "revision_id": base["revision_id"], "timestamp": base["timestamp"],
        }}}, lang),
        "record_id": rid,
        "candidate_kind": "perturbed", "group": "negative_rule_based", "negative_family": "rule_based",
        "role": "perturbed", "base_tier": tier, "perturbation": op,
        "perturbation_ops": [op], "n_injected_errors": 1, "complexity": "single",
        "candidate_text": new_text, "base_text": base["candidate_text"], "base_record_id": base["record_id"],
        "annotations": {
            "label_status": "gold_by_construction", "errors": [err], "scores": score_errors([err], wc),
            "note": f"Deterministic {op} perturbation of {base['record_id']} ({spec['mqm']}, {spec['severity']}); gold by construction.",
        },
        "provenance": provenance,
        "schema_version": SCHEMA_VERSION,
    }


def build_negative_rows(
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    pools_by_lang: dict[str, dict[str, dict[str, list[str]]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic single-error negative pool for every eligible base row (human for all langs; eligible better for non-en)."""
    base_rows = _eligible_base_rows(base_rows)
    neg_ops = list(cfg["triplets"]["negative_ops"])
    if pools_by_lang is None:
        pools_by_lang = _triplet_pools(anchors, langs, seed)
    en_text_by_anchor = {a["anchor_id"]: a["docs"][ANCHOR_LANG]["text"] for a in anchors}
    by_lang: dict[str, dict[str, dict[str, dict[str, int]]]] = {lg: {} for lg in langs}
    pool_sizes: dict[str, dict[str, list[int]]] = {lg: {} for lg in langs}
    skipped: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []

    for base in base_rows:
        lang, aid, tier, doc_id = base["lang"], base["anchor_id"], base["base_tier"], base["doc_id"]
        base_text = base["candidate_text"]
        pool = pools_by_lang[lang][doc_id]
        ctx = {"source_text": en_text_by_anchor[aid], "sentence_pool": pool["sentence_pool"], "entity_pool": pool["entity_pool"]}
        op_stats = by_lang[lang].setdefault(tier, {op: {"applied": 0, "skipped_unavailable": 0, "skipped_non_prose": 0, "skipped_duplicate": 0} for op in neg_ops})
        seen_texts = {base_text}
        n_valid = 0
        for op in neg_ops:
            rid = f"{aid}:{lang}:{tier}:neg_{op}"
            seed_key = f"{seed}:{aid}:{lang}:{tier}:neg:{op}"
            res, why = _apply_triplet_prose_op(base_text, op, seed_key, ctx)
            if res is None:
                op_stats[op][why] = op_stats[op].get(why, 0) + 1
                if len(skipped) < 300:
                    skipped.append({"record_id": rid, "lang": lang, "base_tier": tier, "op": op, "reason": why})
                continue
            new_text, err = res["text"], res["error"]
            s, e = err["span_start"], err["span_end"]
            if not (0 <= s <= e <= len(new_text)) or new_text[s:e] != (err["span_text"] or ""):
                op_stats[op]["skipped_non_prose"] += 1
                if len(skipped) < 300:
                    skipped.append({"record_id": rid, "lang": lang, "base_tier": tier, "op": op, "reason": "span_check_failed"})
                continue
            if new_text in seen_texts:
                op_stats[op]["skipped_duplicate"] += 1
                if len(skipped) < 300:
                    skipped.append({"record_id": rid, "lang": lang, "base_tier": tier, "op": op, "reason": "skipped_duplicate"})
                continue
            seen_texts.add(new_text)
            n_valid += 1
            op_stats[op]["applied"] += 1
            row = _build_single_negative_row(base, new_text, err, op, seed_key)
            neg_rows.append(row)
        pool_sizes[lang].setdefault(tier, []).append(n_valid)

    pool_summary: dict[str, dict[str, dict[str, int]]] = {}
    for lg, tiers in pool_sizes.items():
        pool_summary[lg] = {}
        for tier, sizes in tiers.items():
            ss = sorted(sizes)
            pool_summary[lg][tier] = {"base_rows": len(ss), "min": ss[0], "median": ss[len(ss) // 2], "max": ss[-1], "total": sum(ss)}
    negatives_info = {
        "ops_config": neg_ops,
        "by_lang": by_lang,
        "pool_sizes": pool_summary,
        "skipped_examples": skipped,
        "note": "Deterministic perturbations with gold-by-construction MQM errors; ops that cannot apply to a language/document (e.g. case_error/ne_swap/word_swap on CJK, sentence_truncate) are recorded as skipped and the remaining ops still fill the negative pool.",
    }
    return neg_rows, negatives_info


def spans_conflict(s1: int, e1: int, s2: int, e2: int) -> bool:
    """Overlap rule for gold error spans (also mirrored in scripts/validate_triplets.py).

    Non-empty spans are half-open intervals [s, e): they conflict when they strictly overlap;
    adjacent spans ([s, e) and [e, f)) are allowed. A zero-length span is a point at s and conflicts
    with any span containing it inclusively (s <= p <= e), including the start/end of another span.
    """
    if e1 == s1 and e2 == s2:
        return s1 == s2
    if e1 == s1:
        return s2 <= s1 <= e2
    if e2 == s2:
        return s1 <= s2 <= e1
    return s1 < e2 and s2 < e1


def _compose_multi_perturbation(
    base_text: str,
    ops: list[str],
    rng_seed: str,
    ctx: dict[str, Any],
    *,
    per_op_attempts: int = 8,
) -> tuple[dict[str, Any] | None, str]:
    """Compose k distinct deterministic perturbations sequentially on the same base text.

    Each op is applied to the current text with ``_apply_triplet_prose_op``; previously collected
    gold error spans are mapped old→new through the unchanged prefix/suffix around the op's single
    contiguous changed region (length of the longest common prefix/suffix). If an existing error
    touches the op's changed region (``not (err_end < changed_start or err_start > changed_end)``)
    or the new error conflicts with a mapped old error, the whole combination is rejected
    (``conflict_overlap`` / ``overlap_after_mapping``) and the caller retries with new seeds.
    Returns ({"text", "errors"}, "applied") on success or (None, reason) on failure. Errors are in
    application/gold order (ops order); each error's span is valid in the final text.
    """
    cur = base_text
    errors: list[dict[str, Any]] = []
    for i, op in enumerate(ops):
        res, why = _apply_triplet_prose_op(cur, op, f"{rng_seed}:step{i}:{op}", ctx, attempts=per_op_attempts)
        if res is None:
            return None, why
        new_text, new_err = res["text"], res["error"]
        ns, ne = int(new_err["span_start"]), int(new_err["span_end"])
        if not (0 <= ns <= ne <= len(new_text)) or new_text[ns:ne] != (new_err.get("span_text") or ""):
            return None, "span_check_failed"
        if errors:
            old = cur
            max_k = min(len(old), len(new_text))
            pref = 0
            while pref < max_k and old[pref] == new_text[pref]:
                pref += 1
            suf = 0
            max_suf = min(len(old) - pref, len(new_text) - pref)
            while suf < max_suf and old[len(old) - 1 - suf] == new_text[len(new_text) - 1 - suf]:
                suf += 1
            old_end = len(old) - suf
            delta = len(new_text) - len(old)
            mapped: list[dict[str, Any]] = []
            for e in errors:
                es, ee = int(e["span_start"]), int(e["span_end"])
                # existing error must be strictly outside the closed changed old region [pref, old_end]
                if not (ee < pref or es > old_end):
                    return None, "conflict_overlap"
                if ee < pref:
                    ms, me = es, ee
                else:
                    ms, me = es + delta, ee + delta
                if not (0 <= ms <= me <= len(new_text)):
                    return None, "mapping_out_of_range"
                if new_text[ms:me] != (e.get("span_text") or ""):
                    return None, "mapping_mismatch"
                if spans_conflict(ns, ne, ms, me):
                    return None, "overlap_after_mapping"
                e_new = dict(e)
                e_new["span_start"] = ms
                e_new["span_end"] = me
                mapped.append(e_new)
            errors = [*mapped, dict(new_err)]
        else:
            errors = [dict(new_err)]
        cur = new_text
    if not cur or cur == base_text:
        return None, "no_change"
    ordered = sorted(errors, key=lambda e: (int(e["span_start"]), int(e["span_end"])))
    for a, b in zip(ordered, ordered[1:], strict=False):
        if spans_conflict(int(a["span_start"]), int(a["span_end"]), int(b["span_start"]), int(b["span_end"])):
            return None, "overlap_final"
    for e in ordered:
        s, en = int(e["span_start"]), int(e["span_end"])
        if not (0 <= s <= en <= len(cur)) or cur[s:en] != (e.get("span_text") or ""):
            return None, "final_span_mismatch"
    return {"text": cur, "errors": errors}, "applied"


def build_multi_negative_rows(
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    pools_by_lang: dict[str, dict[str, dict[str, list[str]]]] | None = None,
    existing_single_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Legacy deterministic multi-error negatives: `count` rows spread across all base rows.

    The base rows (human for all 8 languages + better for non-English = 75 in the live config) are
    shuffled with ``random.Random(f"{mseed}:multi_negative_bases")`` and visited round-robin in
    passes: pass 1 gives every base a chance to produce one multi row, pass 2 gives every base a
    second chance, etc.; generation stops when ``count`` rows were produced or a full pass makes no
    progress. For base b, visit v, attempt a the RNG seed is
    ``f"{mseed}:{base_id}:multi:{v}:attempt:{a}"``: it draws ``k = randint(min_errors, max_errors)``
    and ``k`` distinct ops via ``rng.sample(ops, k)``, then ``_compose_multi_perturbation`` tries to
    apply them sequentially with span mapping/rejection of overlapping combinations. Failed attempts
    and reasons are counted; all base/k/op/combo distributions are recorded in the returned info.
    """
    base_rows = _eligible_base_rows(base_rows)
    mcfg = cfg["multi_perturbation"]
    mseed = int(mcfg["seed"])
    enabled = bool(mcfg["enabled"])
    requested = int(mcfg["count"]) if enabled else 0
    ops_pool = list(mcfg["ops"])
    min_e, max_e = int(mcfg["min_errors"]), int(mcfg["max_errors"])
    config_info = {
        "enabled": enabled, "count": int(mcfg["count"]), "min_errors": min_e, "max_errors": max_e,
        "ops": ops_pool, "seed": mseed,
        **({"ne_swap_policy": mcfg["ne_swap_policy"]} if "ne_swap_policy" in mcfg else {}),
        **({"text_policy": mcfg["text_policy"]} if "text_policy" in mcfg else {}),
    }
    base_ids = [str(b["record_id"]) for b in base_rows]
    info: dict[str, Any] = {
        "enabled": enabled, "config": config_info, "requested": requested, "generated": 0, "shortfall": 0,
        "attempts_total": 0, "skip_counts": {}, "k_distribution": {}, "ops_distribution": {},
        "ops_combo_counts": {}, "base_rows_total": len(base_rows), "bases_covered": 0,
        "bases_covered_by_pass": {}, "per_base_counts": {bid: 0 for bid in base_ids},
        "per_base_attempts": {bid: 0 for bid in base_ids}, "passes_completed": 0, "pool_sizes": {},
        "by_lang": {}, "total_attempts": 0,
    }
    if not enabled or requested == 0:
        info["note"] = ("multi_perturbation disabled (enabled=false)" if not enabled else "multi_perturbation.count=0")
        return [], info
    if not base_rows:
        info["note"] = "no base rows available"
        return [], info
    if pools_by_lang is None:
        pools_by_lang = _triplet_pools(anchors, langs, seed)
    en_text_by_anchor = {a["anchor_id"]: a["docs"][ANCHOR_LANG]["text"] for a in anchors}
    seen_texts: dict[tuple[str, str, str], set[str]] = {}
    for b in base_rows:
        key = (str(b["anchor_id"]), str(b["lang"]), str(b["base_tier"]))
        seen_texts.setdefault(key, {str(b["candidate_text"])})
    for r in existing_single_rows or []:
        key = (str(r["anchor_id"]), str(r["lang"]), str(r["base_tier"]))
        if key in seen_texts:
            seen_texts[key].add(str(r["candidate_text"]))

    rng_sched = random.Random(f"{mseed}:multi_negative_bases")
    idx_order = list(range(len(base_rows)))
    rng_sched.shuffle(idx_order)
    seq_by_base: Counter = Counter()
    per_base_counts: Counter = Counter()
    per_base_attempts: Counter = Counter()
    skip_counts: Counter = Counter()
    k_dist: Counter = Counter()
    ops_dist: Counter = Counter()
    combo_counts: Counter = Counter()
    generated_rows: list[dict[str, Any]] = []
    passes = 0
    bases_covered_by_pass: dict[str, int] = {}
    first_covered: set[str] = set()
    attempts_total = 0

    while len(generated_rows) < requested and passes < MULTI_MAX_PASSES:
        pass_no = passes + 1
        progress_this_pass = 0
        visited_this_pass = 0
        for idx in idx_order:
            if len(generated_rows) >= requested:
                break
            visited_this_pass += 1
            base = base_rows[idx]
            aid, lang, tier = str(base["anchor_id"]), str(base["lang"]), str(base["base_tier"])
            bid = str(base["record_id"])
            base_text = str(base["candidate_text"])
            pool = pools_by_lang[lang][base["doc_id"]]
            ctx = {"source_text": en_text_by_anchor[aid], "sentence_pool": pool["sentence_pool"], "entity_pool": pool["entity_pool"]}
            key = (aid, lang, tier)
            found = None
            for attempt in range(MULTI_VISIT_ATTEMPTS):
                rng_seed = f"{mseed}:{aid}:{lang}:{tier}:multi:{pass_no}:attempt:{attempt}"
                rng = random.Random(rng_seed)
                k = rng.randint(min_e, max_e)
                ops_chosen = rng.sample(ops_pool, k)
                res, why = _compose_multi_perturbation(base_text, ops_chosen, rng_seed, ctx)
                attempts_total += 1
                per_base_attempts[bid] += 1
                if res is None:
                    skip_counts[why] += 1
                    continue
                final_text, errs = res["text"], res["errors"]
                if final_text in seen_texts[key]:
                    skip_counts["skipped_duplicate"] += 1
                    continue
                wc = max(1, word_count(final_text))
                scores = score_errors(errs, wc)
                total_weight = float(sum(float(e["weight"]) for e in errs))
                if (
                    len(errs) != k or scores["error_count"] != k
                    or abs(float(scores["penalty_total"]) - total_weight) > 1e-9
                ):
                    skip_counts["score_check_failed"] += 1
                    continue
                found = (k, ops_chosen, final_text, errs, scores, rng_seed, attempt)
                break
            if found is None:
                continue
            k, ops_chosen, final_text, errs, scores, rng_seed, attempt = found
            seen_texts[key].add(final_text)
            seq_by_base[bid] += 1
            rid = f"{aid}:{lang}:{tier}:multi_{seq_by_base[bid]}_{'+'.join(ops_chosen)}"
            op_label = "+".join(ops_chosen)
            provenance_multi: dict[str, Any] = {
                "generator": "deterministic_multi", "ops": list(ops_chosen), "n_injected_errors": k,
                "seed_key": rng_seed, "visit": pass_no, "attempt": attempt, "base_tier": tier,
                "base_record_id": base["record_id"], "text_policy": TEXT_STRICT_POLICY,
                "research": [PERTURBATIONS[o]["research"] for o in ops_chosen],
                "note": "Sequential composition with unchanged-prefix/suffix span mapping; attempts touching a "
                        "previous error span or overlapping were rejected and retried.",
            }
            if "ne_swap" in ops_chosen:
                provenance_multi["ne_swap_policy"] = NE_SWAP_STRICT_POLICY
            row = {
                **_article_fields({"anchor_id": aid, "topic": base["topic"], "docs": {lang: {
                    "doc_id": base["doc_id"], "title": base["title"], "url": base["url"],
                    "revision_id": base["revision_id"], "timestamp": base["timestamp"],
                }}}, lang),
                "record_id": rid,
                "candidate_kind": "perturbed", "group": "negative_rule_based", "negative_family": "rule_based",
                "role": "perturbed", "base_tier": tier, "perturbation": op_label,
                "perturbation_ops": list(ops_chosen), "n_injected_errors": k, "complexity": "multi",
                "candidate_text": final_text, "base_text": base_text, "base_record_id": base["record_id"],
                "annotations": {
                    "label_status": "gold_by_construction", "errors": errs, "scores": scores,
                    "note": f"Deterministic {k}-error multi-perturbation of {base['record_id']} combining k={k} "
                            f"distinct ops ({op_label}); gold errors mapped to final spans with no overlapping spans; "
                            "gold by construction.",
                },
                "provenance": provenance_multi,
                "schema_version": SCHEMA_VERSION,
            }
            generated_rows.append(row)
            progress_this_pass += 1
            per_base_counts[bid] += 1
            k_dist[str(k)] += 1
            ops_dist.update(ops_chosen)
            combo_counts[op_label] += 1
            if bid not in first_covered:
                first_covered.add(bid)
                bases_covered_by_pass[str(pass_no)] = bases_covered_by_pass.get(str(pass_no), 0) + 1
        passes += 1
        if progress_this_pass == 0:
            break

    # per-language/tier multi pool sizes across the bases of that language/tier
    pool_sizes: dict[str, dict[str, dict[str, int]]] = {}
    for lg in langs:
        for tier in ("human", "better"):
            sizes = [int(per_base_counts.get(str(b["record_id"]), 0)) for b in base_rows
                     if str(b["lang"]) == lg and str(b["base_tier"]) == tier]
            if not sizes:
                continue
            ss = sorted(sizes)
            pool_sizes.setdefault(lg, {})[tier] = {
                "base_rows": len(ss), "min": ss[0], "median": ss[len(ss) // 2], "max": ss[-1], "total": sum(ss),
            }
    by_lang: dict[str, dict[str, int]] = {}
    for r in generated_rows:
        by_lang.setdefault(str(r["lang"]), {})[str(r["base_tier"])] = by_lang.setdefault(str(r["lang"]), {}).get(str(r["base_tier"]), 0) + 1
    generated = len(generated_rows)
    info.update({
        "requested": requested, "generated": generated, "shortfall": requested - generated,
        "attempts_total": attempts_total, "total_attempts": attempts_total,
        "skip_counts": dict(sorted(skip_counts.items())),
        "k_distribution": dict(sorted(k_dist.items())),
        "ops_distribution": dict(sorted(ops_dist.items())),
        "ops_combo_counts": dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "base_rows_total": len(base_rows), "bases_covered": len(first_covered),
        "bases_covered_by_pass": bases_covered_by_pass,
        "per_base_counts": {bid: int(per_base_counts.get(bid, 0)) for bid in base_ids},
        "per_base_attempts": {bid: int(per_base_attempts.get(bid, 0)) for bid in base_ids},
        "passes_completed": passes, "pool_sizes": pool_sizes, "by_lang": by_lang,
        "note": "Legacy deterministic multi-error negatives: seeded round-robin visits over shuffled base rows; each "
                "row combines k distinct ops (k in [min_errors, max_errors]) with unchanged-region span mapping and "
                "non-overlapping gold spans; failed/conflicting attempts are counted in skip_counts.",
    })
    return generated_rows, info


# ------------------------------------------------------------------------------------------------
# Per-error-count negatives (counts mode): n=1 single rows, n>=2 multi rows, no repetition
# ------------------------------------------------------------------------------------------------

COUNT_COMBO_ATTEMPTS = 3
_COMBO_NO_RETRY_REASONS = {"skipped_unavailable"}


def _pool_summary_from_counts(
    per_base_counts: Counter[str], base_rows: list[dict[str, Any]], langs: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for lg in langs:
        for tier in ("human", "better"):
            sizes = [
                int(per_base_counts.get(str(b["record_id"]), 0)) for b in base_rows
                if str(b["lang"]) == lg and str(b["base_tier"]) == tier
            ]
            if not sizes:
                continue
            ss = sorted(sizes)
            out.setdefault(lg, {})[tier] = {
                "base_rows": len(ss), "min": ss[0], "median": ss[len(ss) // 2], "max": ss[-1], "total": sum(ss),
            }
    return out


def _attempt_counts_multi_combo(
    *,
    base: dict[str, Any],
    bid: str,
    combo: tuple[str, ...],
    n: int,
    value: Any,
    stats: dict[str, Any],
    skipped_examples: list[dict[str, Any]],
    seen_texts: set[str],
    base_text: str,
    ctx: dict[str, Any],
    seq_by_base: Counter[str],
    mseed: int,
) -> dict[str, Any] | None:
    """Attempt one canonical (base, n-op-subset) combo with bounded deterministic seed retries."""
    aid, lang, tier = str(base["anchor_id"]), str(base["lang"]), str(base["base_tier"])
    stats["combinations_attempted"] += 1
    stats["per_base_combinations_attempted"][bid] += 1
    combo_label = "+".join(combo)
    for attempt in range(COUNT_COMBO_ATTEMPTS):
        rng_seed = f"{mseed}:{aid}:{lang}:{tier}:counts:{n}:{combo_label}:attempt:{attempt}"
        res, why = _compose_multi_perturbation(base_text, list(combo), rng_seed, ctx)
        stats["attempts_total"] += 1
        stats["per_base_attempts"][bid] += 1
        if res is None:
            stats["skip_counts"][why] += 1
            if len(skipped_examples) < 300:
                skipped_examples.append({
                    "base_record_id": bid, "lang": lang, "base_tier": tier, "n_errors": n,
                    "ops": list(combo), "reason": why, "attempt": attempt,
                })
            if why in _COMBO_NO_RETRY_REASONS:
                return None
            continue
        final_text, errs = res["text"], res["errors"]
        if final_text in seen_texts:
            stats["skip_counts"]["skipped_duplicate"] += 1
            if len(skipped_examples) < 300:
                skipped_examples.append({
                    "base_record_id": bid, "lang": lang, "base_tier": tier, "n_errors": n,
                    "ops": list(combo), "reason": "skipped_duplicate", "attempt": attempt,
                })
            continue
        wc = max(1, word_count(final_text))
        scores = score_errors(errs, wc)
        total_weight = float(sum(float(e["weight"]) for e in errs))
        if (
            len(errs) != n or scores["error_count"] != n
            or abs(float(scores["penalty_total"]) - total_weight) > 1e-9
        ):
            stats["skip_counts"]["score_check_failed"] += 1
            continue
        seq_by_base[bid] += 1
        rid = f"{aid}:{lang}:{tier}:multi_{seq_by_base[bid]}_{combo_label}"
        return {
            **_article_fields({"anchor_id": aid, "topic": base["topic"], "docs": {lang: {
                "doc_id": base["doc_id"], "title": base["title"], "url": base["url"],
                "revision_id": base["revision_id"], "timestamp": base["timestamp"],
            }}}, lang),
            "record_id": rid,
            "candidate_kind": "perturbed", "group": "negative_rule_based", "negative_family": "rule_based",
            "role": "perturbed", "base_tier": tier, "perturbation": combo_label,
            "perturbation_ops": list(combo), "n_injected_errors": n, "complexity": "multi",
            "candidate_text": final_text, "base_text": base_text, "base_record_id": base["record_id"],
            "annotations": {
                "label_status": "gold_by_construction", "errors": errs, "scores": scores,
                "note": f"Deterministic {n}-error multi-perturbation of {base['record_id']} combining {n} "
                        f"distinct ops ({combo_label}) in canonical ops order; gold errors mapped to final "
                        "non-overlapping spans; gold by construction.",
            },
            "provenance": {
                "generator": "deterministic_multi", "ops": list(combo), "n_injected_errors": n,
                "seed_key": rng_seed, "attempt": attempt, "base_tier": tier,
                "base_record_id": base["record_id"], "selection": "counts",
                "mode": "all" if value == "all" else "numeric", "text_policy": TEXT_STRICT_POLICY,
                **({"ne_swap_policy": NE_SWAP_STRICT_POLICY} if "ne_swap" in combo else {}),
                "research": [PERTURBATIONS[o]["research"] for o in combo],
                "note": "Sequential composition in canonical ops order with unchanged-prefix/suffix span "
                        "mapping; conflicting/overlapping attempts rejected and retried with bounded "
                        "deterministic seeds; each (base, op-subset) used at most once.",
            },
            "schema_version": SCHEMA_VERSION,
        }
    return None


def build_counts_negative_rows(
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    pools_by_lang: dict[str, dict[str, dict[str, list[str]]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic per-error-count negative generation (`multi_perturbation.counts`).

    For every configured error count n (`counts` key): an n-perturbation uses n **distinct**
    ops (no repetition) from the unified `multi_perturbation.ops` (canonical config order;
    combinations are unordered op subsets, applied in canonical order so order-permutation
    duplicates cannot occur). n=1 rows use the single-error schema (`complexity='single'`,
    `record_id=<anchor>:<lang>:<tier>:neg_<op>`); n>=2 rows use sequential composition with
    span mapping and the multi schema (`complexity='multi'`, `record_id=<anchor>:<lang>:<tier>:multi_<seq>_<op+...>`).

    `"all"` enumerates every op-subset for every base row (all valid unique rows; `shortfall=0`);
    a non-negative integer N generates up to N distinct valid rows, seeded and round-robin over
    shuffled bases without replacement (retrying a conflicting combo with bounded deterministic
    seeds; if fewer valid instances exist it generates all available and records `shortfall` /
    `exhausted`). `N=0` generates nothing for that n. No `(base, op-subset)` is repeated and no
    final candidate text is duplicated per base across all n/single rows.
    """
    mcfg = cfg["multi_perturbation"]
    mseed = int(mcfg["seed"])
    enabled = bool(mcfg["enabled"])
    ops_pool = [str(o) for o in mcfg["ops"]]
    counts_cfg = {str(k): mcfg["counts"][k] for k in sorted(mcfg["counts"], key=lambda x: int(x))}
    base_rows = _eligible_base_rows(base_rows)
    base_ids = [str(b["record_id"]) for b in base_rows]
    config_info = {"enabled": enabled, "counts": copy.deepcopy(counts_cfg), "ops": list(ops_pool), "seed": mseed}
    if "ne_swap_policy" in mcfg:
        config_info["ne_swap_policy"] = mcfg["ne_swap_policy"]
    if "text_policy" in mcfg:
        config_info["text_policy"] = mcfg["text_policy"]

    def _skeleton(n: int, value: Any) -> dict[str, Any]:
        mode = "all" if value == "all" else "numeric"
        combos_per_base = math.comb(len(ops_pool), n) if len(ops_pool) >= n else 0
        return {
            "n": n, "mode": mode, "value": value, "requested": value,
            "generated": 0, "shortfall": 0, "exhausted": False,
            "total_possible_combinations": len(base_rows) * combos_per_base,
            "combinations_per_base": combos_per_base,
            "combinations_attempted": 0, "unattempted_combinations": len(base_rows) * combos_per_base,
            "attempts_total": 0, "skip_counts": {},
            "discarded_unselected": 0, "valid_pool_size": 0,
            "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
            "base_rows_total": len(base_rows), "bases_covered": 0,
            "per_base_counts": {bid: 0 for bid in base_ids},
            "per_base_attempts": {bid: 0 for bid in base_ids},
            "per_base_combinations_attempted": {bid: 0 for bid in base_ids},
            "pool_sizes": {}, "by_lang": {}, "skipped_examples": [],
        }

    def _finalize(n: int, stats: dict[str, Any], n_rows: list[dict[str, Any]], *,
                  shortfall: int | None, exhausted: bool, discarded: int = 0,
                  valid_pool_size: int | None = None, passes: int | None = None) -> None:
        bid_counts: Counter[str] = Counter(str(r["base_record_id"]) for r in n_rows)
        ops_dist: Counter[str] = Counter(o for r in n_rows for o in (r.get("perturbation_ops") or []))
        combo_counts: Counter[str] = Counter("+".join(r.get("perturbation_ops") or []) for r in n_rows)
        k_dist: Counter[str] = Counter(str(r.get("n_injected_errors")) for r in n_rows)
        by_lang: dict[str, dict[str, int]] = {}
        by_lang_keys = sorted({(str(b["lang"]), str(b["base_tier"])) for b in base_rows},
                              key=lambda x: (langs.index(x[0]) if x[0] in langs else 99, x[1]))
        for lg, tier in by_lang_keys:
            by_lang.setdefault(lg, {})[tier] = int(sum(1 for r in n_rows if str(r["lang"]) == lg and str(r["base_tier"]) == tier))
        gen = len(n_rows)
        stats.update({
            "generated": gen,
            "shortfall": (0 if stats["mode"] == "all" else max(0, int(stats["value"]) - gen)) if shortfall is None else int(shortfall),
            "exhausted": bool(exhausted),
            "discarded_unselected": int(discarded),
            "valid_pool_size": int(valid_pool_size if valid_pool_size is not None else gen + discarded),
            "unattempted_combinations": max(0, int(stats["total_possible_combinations"]) - int(stats["combinations_attempted"])),
            "skip_counts": dict(sorted(stats["skip_counts"].items())) if isinstance(stats["skip_counts"], Counter) else stats["skip_counts"],
            "k_distribution": dict(sorted(k_dist.items())),
            "ops_distribution": dict(sorted(ops_dist.items())),
            "ops_combo_counts": dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "bases_covered": sum(1 for v in bid_counts.values() if v > 0),
            "per_base_counts": {bid: int(bid_counts.get(bid, 0)) for bid in base_ids},
            "pool_sizes": _pool_summary_from_counts(bid_counts, base_rows, langs),
            "by_lang": by_lang,
        })
        if passes is not None:
            stats["passes_completed"] = passes
        stats["note"] = (
            f"n={n} ({stats['mode']}={stats['value']}): {gen} generated / {stats['shortfall']} shortfall; "
            f"{stats['attempts_total']} attempts, {stats['combinations_attempted']} combinations attempted of "
            f"{stats['total_possible_combinations']}; no duplicate (base, op-subset) or per-base candidate text."
        )

    per_n: dict[str, dict[str, Any]] = {}
    rows_out: list[dict[str, Any]] = []
    if not enabled:
        for k in counts_cfg:
            st = _skeleton(int(k), counts_cfg[k])
            st["disabled"] = True
            st["note"] = f"n={k} not generated: multi_perturbation.enabled=false in counts mode."
            per_n[k] = st
        info = {
            "mode": "counts", "ops_config": list(ops_pool), "counts_config": copy.deepcopy(counts_cfg),
            "per_n": per_n,
            "multi_perturbation": {
                "enabled": False, "mode": "counts", "config": config_info, "counts": copy.deepcopy(counts_cfg),
                "per_n": per_n, "total_generated": 0, "total_generated_single": 0, "total_generated_multi": 0,
                "base_rows_total": len(base_rows),
                "note": "multi_perturbation.enabled=false: counts-mode negative generation disabled (no perturbed rows).",
            },
            "note": "multi_perturbation.enabled=false: counts-mode negative generation disabled (no perturbed rows).",
        }
        return [], info
    if not base_rows:
        for k in counts_cfg:
            st = _skeleton(int(k), counts_cfg[k])
            st["exhausted"] = True
            st["shortfall"] = 0 if st["mode"] == "all" else int(st["value"])
            st["note"] = f"n={k}: no base rows available."
            per_n[k] = st
        info = {
            "mode": "counts", "ops_config": list(ops_pool), "counts_config": copy.deepcopy(counts_cfg),
            "per_n": per_n,
            "multi_perturbation": {
                "enabled": enabled, "mode": "counts", "config": config_info, "counts": copy.deepcopy(counts_cfg),
                "per_n": per_n, "total_generated": 0, "total_generated_single": 0, "total_generated_multi": 0,
                "base_rows_total": 0, "note": "no base rows available",
            },
            "note": "no base rows available",
        }
        return [], info

    if pools_by_lang is None:
        pools_by_lang = _triplet_pools(anchors, langs, seed)
    en_text_by_anchor = {a["anchor_id"]: a["docs"][ANCHOR_LANG]["text"] for a in anchors}
    base_text_by_id = {str(b["record_id"]): str(b["candidate_text"]) for b in base_rows}
    base_ctx_by_id: dict[str, dict[str, Any]] = {}
    for b in base_rows:
        bid = str(b["record_id"])
        pool = pools_by_lang[str(b["lang"])][b["doc_id"]]
        base_ctx_by_id[bid] = {
            "source_text": en_text_by_anchor[str(b["anchor_id"])],
            "sentence_pool": pool["sentence_pool"], "entity_pool": pool["entity_pool"],
        }
    seen_texts_by_base: dict[str, set[str]] = {bid: {base_text_by_id[bid]} for bid in base_ids}
    seq_by_base: Counter[str] = Counter()

    for k in counts_cfg:
        n = int(k)
        value = counts_cfg[k]
        stats = _skeleton(n, value)
        stats["skip_counts"] = Counter()
        skipped_examples: list[dict[str, Any]] = stats["skipped_examples"]
        pass_log: dict[str, Any] = {}

        # Numeric zero: no generation / no attempt for this n.
        if stats["mode"] == "numeric" and int(value) == 0:
            _finalize(n, stats, [], shortfall=0, exhausted=False, discarded=0, valid_pool_size=0)
            per_n[k] = stats
            continue

        if n == 1:
            # Build the complete valid single-op pool per base (canonical ops order), then either
            # emit all (`all`) or round-robin sample N distinct rows (`numeric`).
            pool_by_base: dict[str, list[dict[str, Any]]] = {}
            for base in base_rows:
                bid = str(base["record_id"])
                aid, lang, tier = str(base["anchor_id"]), str(base["lang"]), str(base["base_tier"])
                base_text = base_text_by_id[bid]
                ctx = base_ctx_by_id[bid]
                seen_local = set(seen_texts_by_base[bid])
                base_pool: list[dict[str, Any]] = []
                for op in ops_pool:
                    stats["combinations_attempted"] += 1
                    stats["per_base_combinations_attempted"][bid] += 1
                    stats["attempts_total"] += 1
                    stats["per_base_attempts"][bid] += 1
                    seed_key = f"{mseed}:{aid}:{lang}:{tier}:neg:{op}"
                    res, why = _apply_triplet_prose_op(base_text, op, seed_key, ctx)
                    if res is None:
                        stats["skip_counts"][why] += 1
                        if len(skipped_examples) < 300:
                            skipped_examples.append({
                                "base_record_id": bid, "lang": lang, "base_tier": tier, "n_errors": 1,
                                "ops": [op], "reason": why,
                            })
                        continue
                    new_text, err = res["text"], res["error"]
                    s0, e0 = err["span_start"], err["span_end"]
                    if not (0 <= s0 <= e0 <= len(new_text)) or new_text[s0:e0] != (err["span_text"] or ""):
                        stats["skip_counts"]["span_check_failed"] += 1
                        if len(skipped_examples) < 300:
                            skipped_examples.append({
                                "base_record_id": bid, "lang": lang, "base_tier": tier, "n_errors": 1,
                                "ops": [op], "reason": "span_check_failed",
                            })
                        continue
                    if new_text in seen_local:
                        stats["skip_counts"]["skipped_duplicate"] += 1
                        if len(skipped_examples) < 300:
                            skipped_examples.append({
                                "base_record_id": bid, "lang": lang, "base_tier": tier, "n_errors": 1,
                                "ops": [op], "reason": "skipped_duplicate",
                            })
                        continue
                    seen_local.add(new_text)
                    base_pool.append(_build_single_negative_row(base, new_text, err, op, seed_key))
                pool_by_base[bid] = base_pool
            total_valid = sum(len(v) for v in pool_by_base.values())
            if stats["mode"] == "all":
                selected_rows = [r for bid in base_ids for r in pool_by_base[bid]]
                shortfall, exhausted, discarded = 0, True, 0
            else:
                want = int(value)
                rng_bases = random.Random(f"{mseed}:counts:1:bases")
                idx_order = list(range(len(base_rows)))
                rng_bases.shuffle(idx_order)
                queues: dict[int, list[dict[str, Any]]] = {}
                for idx in idx_order:
                    bid = str(base_rows[idx]["record_id"])
                    q = list(pool_by_base[bid])
                    random.Random(f"{mseed}:counts:1:base:{bid}:instances").shuffle(q)
                    queues[idx] = q
                ptr = {idx: 0 for idx in idx_order}
                selected_rows = []
                passes = 0
                while len(selected_rows) < want:
                    progress = False
                    passes += 1
                    for idx in idx_order:
                        if len(selected_rows) >= want:
                            break
                        if ptr[idx] < len(queues[idx]):
                            selected_rows.append(queues[idx][ptr[idx]])
                            ptr[idx] += 1
                            progress = True
                    if not progress:
                        break
                pass_log["selection_passes"] = passes
                shortfall = max(0, want - len(selected_rows))
                exhausted = bool(shortfall > 0 or len(selected_rows) >= total_valid)
                discarded = total_valid - len(selected_rows)
            for r in selected_rows:
                rows_out.append(r)
                seen_texts_by_base[str(r["base_record_id"])].add(str(r["candidate_text"]))
            _finalize(n, stats, selected_rows, shortfall=shortfall, exhausted=exhausted,
                      discarded=discarded, valid_pool_size=total_valid,
                      passes=pass_log.get("selection_passes"))
            per_n[k] = stats
            continue

        # n >= 2: canonical unordered op subsets, applied in configured ops order.
        all_combos = list(itertools.combinations(ops_pool, n))
        n_rows: list[dict[str, Any]] = []

        if stats["mode"] == "all":
            for base in base_rows:
                bid = str(base["record_id"])
                for combo in all_combos:
                    row = _attempt_counts_multi_combo(
                        base=base, bid=bid, combo=combo, n=n, value=value, stats=stats,
                        skipped_examples=skipped_examples, seen_texts=seen_texts_by_base[bid],
                        base_text=base_text_by_id[bid], ctx=base_ctx_by_id[bid],
                        seq_by_base=seq_by_base, mseed=mseed,
                    )
                    if row is not None:
                        n_rows.append(row)
                        rows_out.append(row)
                        seen_texts_by_base[bid].add(str(row["candidate_text"]))
            _finalize(n, stats, n_rows, shortfall=0, exhausted=True, discarded=0, valid_pool_size=len(n_rows))
            per_n[k] = stats
            continue

        want = int(value)
        rng_bases = random.Random(f"{mseed}:counts:{n}:bases")
        idx_order = list(range(len(base_rows)))
        rng_bases.shuffle(idx_order)
        queues_combo: dict[int, list[tuple[str, ...]]] = {}
        for idx in idx_order:
            bid = str(base_rows[idx]["record_id"])
            q = list(all_combos)
            random.Random(f"{mseed}:counts:{n}:base:{bid}:combos").shuffle(q)
            queues_combo[idx] = q
        ptrc = {idx: 0 for idx in idx_order}
        passes = 0
        while len(n_rows) < want:
            active = any(ptrc[idx] < len(queues_combo[idx]) for idx in idx_order)
            if not active:
                break
            passes += 1
            progress = False
            for idx in idx_order:
                if len(n_rows) >= want:
                    break
                if ptrc[idx] >= len(queues_combo[idx]):
                    continue
                base = base_rows[idx]
                bid = str(base["record_id"])
                while ptrc[idx] < len(queues_combo[idx]):
                    combo = queues_combo[idx][ptrc[idx]]
                    ptrc[idx] += 1
                    row = _attempt_counts_multi_combo(
                        base=base, bid=bid, combo=combo, n=n, value=value, stats=stats,
                        skipped_examples=skipped_examples, seen_texts=seen_texts_by_base[bid],
                        base_text=base_text_by_id[bid], ctx=base_ctx_by_id[bid],
                        seq_by_base=seq_by_base, mseed=mseed,
                    )
                    if row is not None:
                        n_rows.append(row)
                        rows_out.append(row)
                        seen_texts_by_base[bid].add(str(row["candidate_text"]))
                        progress = True
                        break
            if not progress:
                break
        shortfall = max(0, want - len(n_rows))
        exhausted = bool(shortfall > 0 or stats["combinations_attempted"] >= stats["total_possible_combinations"])
        _finalize(n, stats, n_rows, shortfall=shortfall, exhausted=exhausted, discarded=0,
                  valid_pool_size=len(n_rows), passes=passes)
        per_n[k] = stats

    multi_counts: Counter[str] = Counter(
        str(r["base_record_id"]) for r in rows_out if r.get("complexity") == "multi"
    )
    info = {
        "mode": "counts",
        "ops_config": list(ops_pool),
        "counts_config": copy.deepcopy(counts_cfg),
        "per_n": per_n,
        "multi_pool_sizes": _pool_summary_from_counts(multi_counts, base_rows, langs),
        "multi_perturbation": {
            "enabled": enabled,
            "mode": "counts",
            "config": config_info,
            "counts": copy.deepcopy(counts_cfg),
            "per_n": per_n,
            "total_generated": len(rows_out),
            "total_generated_single": sum(1 for r in rows_out if r.get("complexity") == "single"),
            "total_generated_multi": sum(1 for r in rows_out if r.get("complexity") == "multi"),
            "base_rows_total": len(base_rows),
            "note": "Per-error-count deterministic negatives: unified multi_perturbation.ops, n distinct ops per "
                    "row (no repetition) in canonical ops order, unordered op-subset combinations; counts[n] is "
                    "'all' (exhaustive op-subset enumeration) or N (seeded round-robin sample without replacement, "
                    "honest shortfall/exhausted); at most one row per (base, op-subset) and no duplicate candidate "
                    "text per base across all n; n=1 uses single-row schema, n>=2 uses sequential composition "
                    "with mapped non-overlapping gold spans.",
        },
        "note": "Counts-mode negatives: unified ops, per-error-count generation without repetition, "
                "stats in multi_perturbation.per_n (aliased at negatives.per_n).",
    }
    return rows_out, info


# ------------------------------------------------------------------------------------------------
# Strength-tier deterministic negatives (dataset-wide tier counts, even per-n allocation)
# ------------------------------------------------------------------------------------------------


def _vertical_header_text(base: dict[str, Any], lang: str) -> dict[str, Any]:
    return _article_fields({"anchor_id": str(base["anchor_id"]), "topic": base["topic"], "docs": {lang: {
        "doc_id": base["doc_id"], "title": base["title"], "url": base["url"],
        "revision_id": base["revision_id"], "timestamp": base["timestamp"],
    }}}, lang)


def _build_strength_multi_row(
    base: dict[str, Any], combo: tuple[str, ...], n: int, final_text: str,
    errors: list[dict[str, Any]], scores: dict[str, Any], rng_seed: str, attempt: int,
    *, tier_name: str, errors_range: list[int], distinct_sentences: bool, seq: int,
) -> dict[str, Any]:
    aid, lang, tier = str(base["anchor_id"]), str(base["lang"]), str(base["base_tier"])
    combo_label = "+".join(combo)
    rid = f"{aid}:{lang}:{tier}:multi_{seq}_{combo_label}"
    note = (
        f"Deterministic {n}-error multi-perturbation of {base['record_id']} combining {n} distinct ops "
        f"({combo_label}) in canonical ops order (strength tier {tier_name!r}, errors [{errors_range[0]}, "
        f"{errors_range[1]}]"
        + (", distinct_sentences=true" if distinct_sentences else "")
        + "); gold errors mapped to final non-overlapping spans; gold by construction."
    )
    return {
        **_vertical_header_text(base, lang),
        "record_id": rid,
        "candidate_kind": "perturbed", "group": "negative_rule_based", "negative_family": "rule_based",
        "role": "perturbed", "base_tier": tier, "perturbation": combo_label,
        "perturbation_ops": list(combo), "n_injected_errors": n, "complexity": "multi",
        "perturbation_tier": tier_name,
        "candidate_text": final_text, "base_text": str(base["candidate_text"]),
        "base_record_id": base["record_id"],
        "annotations": {
            "label_status": "gold_by_construction", "errors": errors, "scores": scores, "note": note,
        },
        "provenance": {
            "generator": "deterministic_multi", "ops": list(combo), "n_injected_errors": n,
            "seed_key": rng_seed, "attempt": int(attempt), "base_tier": tier,
            "base_record_id": base["record_id"], "selection": "strength_tiers",
            "perturbation_tier": tier_name, "tier_errors_range": list(errors_range),
            "distinct_sentences": bool(distinct_sentences), "text_policy": TEXT_STRICT_POLICY,
            **({"ne_swap_policy": NE_SWAP_STRICT_POLICY} if "ne_swap" in combo else {}),
            "research": [PERTURBATIONS[o]["research"] for o in combo],
            "note": "Strength-tier sequential composition in canonical ops order with unchanged-prefix/suffix "
                    "span mapping; conflicting/overlapping attempts rejected and retried with bounded "
                    "deterministic seeds; each (base, op-subset) used at most once globally and candidate "
                    "texts are unique per base; distinct_sentences tiers require each error to map to a "
                    "different sentence in the final candidate.",
        },
        "schema_version": SCHEMA_VERSION,
    }


def _augment_strength_single_row(
    row: dict[str, Any], *, tier_name: str, errors_range: list[int], distinct_sentences: bool,
) -> dict[str, Any]:
    out = copy.deepcopy(row)
    out["perturbation_tier"] = tier_name
    prov = out.setdefault("provenance", {})
    prov["selection"] = "strength_tiers"
    prov["perturbation_tier"] = tier_name
    prov["tier_errors_range"] = list(errors_range)
    prov["distinct_sentences"] = bool(distinct_sentences)
    ann = out.setdefault("annotations", {})
    ann["note"] = str(ann.get("note") or "") + f" (strength tier {tier_name!r}, errors {list(errors_range)})."
    return out


def _empty_by_lang_counts(base_rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Zero-count by_lang shape for all existing (lang, base_tier) pairs in ``base_rows``."""
    out: dict[str, dict[str, int]] = {}
    for b in base_rows:
        out.setdefault(str(b["lang"]), {})
        out[str(b["lang"])][str(b["base_tier"])] = 0
    return out


def _empty_strength_n_stats(
    n: int, target: int, *, tier_name: str, errors_range: list[int], distinct_sentences: bool,
    base_rows: list[dict[str, Any]], base_ids: list[str], langs: list[str], ops_count: int,
    disabled: bool = False, no_bases: bool = False,
) -> dict[str, Any]:
    combos_per_base = math.comb(ops_count, n) if ops_count >= n else 0
    total_possible = len(base_rows) * combos_per_base
    exhausted = bool(no_bases and target > 0)
    shortfall = int(target) if no_bases else 0
    return {
        "tier": tier_name, "n": int(n), "errors_range": list(errors_range),
        "distinct_sentences": bool(distinct_sentences), "mode": "numeric", "value": int(target),
        "requested": int(target), "generated": 0, "shortfall": shortfall, "exhausted": exhausted,
        "disabled": bool(disabled),
        "total_possible_combinations": int(total_possible),
        "combinations_per_base": int(combos_per_base),
        "combinations_attempted": 0, "unattempted_combinations": int(total_possible),
        "attempts_total": 0, "skip_counts": {}, "discarded_unselected": 0, "valid_pool_size": 0,
        "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
        "base_rows_total": len(base_rows), "bases_covered": 0,
        "per_base_counts": {bid: 0 for bid in base_ids},
        "per_base_attempts": {bid: 0 for bid in base_ids},
        "per_base_combinations_attempted": {bid: 0 for bid in base_ids},
        "pool_sizes": _pool_summary_from_counts(Counter(), base_rows, langs),
        "by_lang": _empty_by_lang_counts(base_rows), "skipped_examples": [],
        "note": (
            f"n={n} ({tier_name}): not generated: disabled/no base rows."
            if disabled or no_bases else f"n={n} ({tier_name}): requested 0."
        ),
    }


def build_strength_tier_negative_rows(
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    pools_by_lang: dict[str, dict[str, dict[str, list[str]]]] | None = None,
    *,
    progress: BuildProgress | None = None,
    checkpoint: StageCheckpoint | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic strength-tier negative generation (dataset-wide counts, even per-n split).

    Each tier ``{errors:[lo,hi], count:N, distinct_sentences:bool}`` allocates its dataset-wide
    target N across n in [lo,hi] evenly (first remainder values ascending get +1). Rows are
    generated with the existing deterministic single (n=1) and sequential multi (n>=2) machinery,
    seeded round-robin over shuffled bases and op-subsets without replacement; no (base, op-subset)
    or per-base candidate text repeats globally across tiers/n. Distinct-sentences tiers reject
    candidates whose error spans do not map to distinct final-candidate sentences.
    """
    mcfg = cfg["multi_perturbation"]
    mseed = int(mcfg["seed"])
    enabled = bool(mcfg["enabled"])
    ops_pool = [str(o) for o in mcfg["ops"]]
    st_cfg: dict[str, dict[str, Any]] = {
        str(name): {
            "errors": [int(t["errors"][0]), int(t["errors"][1])],
            "count": int(t["count"]),
            "distinct_sentences": bool(t.get("distinct_sentences", False)),
        }
        for name, t in mcfg["strength_tiers"].items()
    }
    targets = strength_tier_targets(st_cfg)
    base_rows = _eligible_base_rows(base_rows)
    base_ids = [str(b["record_id"]) for b in base_rows]
    config_info = {
        "enabled": enabled, "strength_tiers": copy.deepcopy(st_cfg), "ops": list(ops_pool), "seed": mseed,
        **({"ne_swap_policy": mcfg["ne_swap_policy"]} if "ne_swap_policy" in mcfg else {}),
        **({"text_policy": mcfg["text_policy"]} if "text_policy" in mcfg else {}),
    }
    rows_out: list[dict[str, Any]] = []
    per_tier: dict[str, dict[str, Any]] = {}
    per_n_flat: dict[str, dict[str, Any]] = {}
    seq_by_base: Counter = Counter()

    def _make_empty_tier(tname: str, disabled: bool, no_bases: bool) -> dict[str, Any]:
        t = st_cfg[tname]
        by_n = {
            str(n): _empty_strength_n_stats(
                n, targets[tname][n], tier_name=tname, errors_range=t["errors"],
                distinct_sentences=t["distinct_sentences"], base_rows=base_rows,
                base_ids=base_ids, langs=langs, ops_count=len(ops_pool),
                disabled=disabled, no_bases=no_bases,
            )
            for n in sorted(targets[tname])
        }
        requested = int(t["count"])
        shortfall = requested if (no_bases and enabled) else 0
        return {
            "tier": tname, "errors_range": list(t["errors"]), "count": int(t["count"]),
            "distinct_sentences": bool(t["distinct_sentences"]),
            "requested": requested, "generated": 0, "shortfall": shortfall,
            "exhausted": bool(no_bases and enabled), "disabled": bool(disabled),
            "requested_by_n": {str(n): int(v) for n, v in sorted(targets[tname].items())},
            "generated_by_n": {str(n): 0 for n in sorted(targets[tname])},
            "shortfall_by_n": {
                str(n): (int(v) if (no_bases and enabled) else 0) for n, v in sorted(targets[tname].items())
            },
            "attempts_total": 0, "skip_counts": {}, "k_distribution": {},
            "ops_distribution": {}, "ops_combo_counts": {},
            "base_rows_total": len(base_rows), "bases_covered": 0,
            "per_base_counts": {bid: 0 for bid in base_ids},
            "per_base_attempts": {bid: 0 for bid in base_ids},
            "pool_sizes": _pool_summary_from_counts(Counter(), base_rows, langs),
            "by_lang": _empty_by_lang_counts(base_rows), "by_n": by_n,
            "note": f"strength tier {tname!r}: disabled/no base rows.",
        }

    if not enabled:
        for tname in st_cfg:
            per_tier[tname] = _make_empty_tier(tname, True, False)
            per_n_flat.update({n: st for n, st in per_tier[tname]["by_n"].items()})
        info = {
            "mode": "strength_tiers", "ops_config": list(ops_pool),
            "strength_tiers_config": copy.deepcopy(st_cfg), "per_tier": per_tier,
            "per_n": per_n_flat,
            "multi_pool_sizes": _pool_summary_from_counts(Counter(), base_rows, langs),
            "multi_perturbation": {
                "enabled": False, "mode": "strength_tiers", "config": config_info,
                "strength_tiers_config": copy.deepcopy(st_cfg),
                "strength_tiers": copy.deepcopy(st_cfg), "per_tier": per_tier, "per_n": per_n_flat,
                "total_requested": sum(int(t["count"]) for t in st_cfg.values()),
                "total_generated": 0,
                "total_generated_single": 0, "total_generated_multi": 0,
                "total_shortfall": 0, "base_rows_total": len(base_rows), "attempts_total": 0,
                "skip_counts": {},
                "note": "multi_perturbation.enabled=false: strength-tier negative generation disabled.",
            },
            "note": "multi_perturbation.enabled=false: strength-tier negative generation disabled.",
        }
        return [], info
    if not base_rows:
        for tname in st_cfg:
            per_tier[tname] = _make_empty_tier(tname, False, True)
            per_n_flat.update({n: st for n, st in per_tier[tname]["by_n"].items()})
        info = {
            "mode": "strength_tiers", "ops_config": list(ops_pool),
            "strength_tiers_config": copy.deepcopy(st_cfg), "per_tier": per_tier,
            "per_n": per_n_flat,
            "multi_pool_sizes": _pool_summary_from_counts(Counter(), base_rows, langs),
            "multi_perturbation": {
                "enabled": True, "mode": "strength_tiers", "config": config_info,
                "strength_tiers_config": copy.deepcopy(st_cfg),
                "strength_tiers": copy.deepcopy(st_cfg), "per_tier": per_tier, "per_n": per_n_flat,
                "total_requested": sum(int(t["count"]) for t in st_cfg.values()),
                "total_generated": 0,
                "total_generated_single": 0, "total_generated_multi": 0,
                "total_shortfall": sum(int(t["count"]) for t in st_cfg.values()),
                "base_rows_total": 0, "attempts_total": 0, "skip_counts": {},
                "note": "no base rows available.",
            },
            "note": "no base rows available",
        }
        return [], info

    if pools_by_lang is None:
        pools_by_lang = _triplet_pools(anchors, langs, seed)
    en_text_by_anchor = {a["anchor_id"]: a["docs"][ANCHOR_LANG]["text"] for a in anchors}
    base_text_by_id = {str(b["record_id"]): str(b["candidate_text"]) for b in base_rows}
    base_ctx_by_id: dict[str, dict[str, Any]] = {}
    for b in base_rows:
        bid = str(b["record_id"])
        pool = pools_by_lang[str(b["lang"])][b["doc_id"]]
        base_ctx_by_id[bid] = {
            "source_text": en_text_by_anchor[str(b["anchor_id"])],
            "sentence_pool": pool["sentence_pool"], "entity_pool": pool["entity_pool"],
        }
    seen_texts_by_base: dict[str, set[str]] = {bid: {base_text_by_id[bid]} for bid in base_ids}
    skip_total_all: Counter = Counter()
    attempts_all = 0
    grand_requested = sum(int(t["count"]) for t in st_cfg.values())

    def _pct(done: int) -> float:
        return round(100.0 * done / grand_requested, 2) if grand_requested else 100.0

    def _finalize_n(
        n: int, stats: dict[str, Any], n_rows: list[dict[str, Any]], *,
        shortfall: int, exhausted: bool, discarded: int, valid_pool_size: int,
        passes: int | None = None,
    ) -> None:
        bid_counts: Counter = Counter(str(r["base_record_id"]) for r in n_rows)
        ops_dist: Counter = Counter(o for r in n_rows for o in (r.get("perturbation_ops") or []))
        combo_counts: Counter = Counter("+".join(r.get("perturbation_ops") or []) for r in n_rows)
        k_dist: Counter = Counter(str(r.get("n_injected_errors")) for r in n_rows)
        by_lang: dict[str, dict[str, int]] = {}
        by_keys = sorted({(str(b["lang"]), str(b["base_tier"])) for b in base_rows},
                         key=lambda x: (langs.index(x[0]) if x[0] in langs else 99, x[1]))
        for lg, tier in by_keys:
            by_lang.setdefault(lg, {})[tier] = int(
                sum(1 for r in n_rows if str(r["lang"]) == lg and str(r["base_tier"]) == tier)
            )
        stats.update({
            "generated": len(n_rows),
            "shortfall": int(shortfall),
            "exhausted": bool(exhausted),
            "discarded_unselected": int(discarded),
            "valid_pool_size": int(valid_pool_size),
            "unattempted_combinations": max(
                0, int(stats["total_possible_combinations"]) - int(stats["combinations_attempted"])
            ),
            "skip_counts": dict(sorted(stats["skip_counts"].items())),
            "k_distribution": dict(sorted(k_dist.items())),
            "ops_distribution": dict(sorted(ops_dist.items())),
            "ops_combo_counts": dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "bases_covered": sum(1 for v in bid_counts.values() if v > 0),
            "per_base_counts": {bid: int(bid_counts.get(bid, 0)) for bid in base_ids},
            "pool_sizes": _pool_summary_from_counts(bid_counts, base_rows, langs),
            "by_lang": by_lang,
        })
        if passes is not None:
            stats["passes_completed"] = int(passes)
        stats["note"] = (
            f"n={n} ({stats['tier']}): {stats['generated']}/{stats['requested']} rows "
            f"(shortfall {stats['shortfall']}, exhausted={stats['exhausted']}); "
            f"{stats['attempts_total']} attempts, {stats['combinations_attempted']} combinations attempted "
            f"of {stats['total_possible_combinations']}."
        )

    for tname in st_cfg:
        tier_cfg = st_cfg[tname]
        errors_range = list(tier_cfg["errors"])
        lo, hi = int(errors_range[0]), int(errors_range[1])
        distinct_sentences = bool(tier_cfg["distinct_sentences"])
        by_n: dict[str, dict[str, Any]] = {}
        tier_rows: list[dict[str, Any]] = []
        if progress is not None:
            progress.emit(
                "deterministic", "tier_start", tier=tname,
                tier_requested=int(tier_cfg["count"]),
                target_by_n={str(k): int(v) for k, v in sorted(targets[tname].items())},
                generated_total=len(rows_out), requested_total=grand_requested,
                percent=_pct(len(rows_out)),
            )
        for n in range(lo, hi + 1):
            target = int(targets[tname][n])
            n_key = str(n)
            if target == 0:
                st0 = _empty_strength_n_stats(
                    n, 0, tier_name=tname, errors_range=errors_range,
                    distinct_sentences=distinct_sentences, base_rows=base_rows, base_ids=base_ids,
                    langs=langs, ops_count=len(ops_pool),
                )
                st0["note"] = f"n={n} ({tname}): requested 0 rows; no attempts."
                by_n[n_key] = st0
                continue
            unit = f"{tname}-n{n}"
            if checkpoint is not None:
                saved = checkpoint.load_unit(unit)
                if saved is not None and isinstance(saved.get("rows"), list) and isinstance(saved.get("stats"), dict):
                    done_rows = copy.deepcopy(saved["rows"])
                    for r in done_rows:
                        rows_out.append(r)
                        tier_rows.append(r)
                        seen_texts_by_base[str(r["base_record_id"])].add(str(r["candidate_text"]))
                        if n >= 2:
                            seq_by_base[str(r["base_record_id"])] += 1
                    by_n[n_key] = saved["stats"]
                    if progress is not None:
                        progress.emit(
                            "deterministic", "checkpoint_hit", tier=tname, n=n, unit=unit,
                            rows=len(done_rows), generated_total=len(rows_out),
                            requested_total=grand_requested, percent=_pct(len(rows_out)),
                        )
                    continue
            if progress is not None:
                progress.emit(
                    "deterministic", "n_start", tier=tname, n=n, unit=unit, target=target,
                    generated_total=len(rows_out), requested_total=grand_requested,
                    percent=_pct(len(rows_out)),
                )
            combos_per_base = math.comb(len(ops_pool), n) if len(ops_pool) >= n else 0
            stats: dict[str, Any] = {
                "tier": tname, "n": n, "errors_range": list(errors_range),
                "distinct_sentences": distinct_sentences, "mode": "numeric", "value": target,
                "requested": target, "generated": 0, "shortfall": 0, "exhausted": False,
                "total_possible_combinations": len(base_rows) * combos_per_base,
                "combinations_per_base": combos_per_base,
                "combinations_attempted": 0,
                "unattempted_combinations": len(base_rows) * combos_per_base,
                "attempts_total": 0, "skip_counts": Counter(),
                "discarded_unselected": 0, "valid_pool_size": 0,
                "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
                "base_rows_total": len(base_rows), "bases_covered": 0,
                "per_base_counts": {bid: 0 for bid in base_ids},
                "per_base_attempts": {bid: 0 for bid in base_ids},
                "per_base_combinations_attempted": {bid: 0 for bid in base_ids},
                "pool_sizes": {}, "by_lang": {}, "skipped_examples": [],
            }
            skipped_examples: list[dict[str, Any]] = stats["skipped_examples"]
            if n == 1:
                pool_by_base: dict[str, list[dict[str, Any]]] = {}
                for base_idx, base in enumerate(base_rows):
                    bid = str(base["record_id"])
                    aid, lang, tier = str(base["anchor_id"]), str(base["lang"]), str(base["base_tier"])
                    base_text = base_text_by_id[bid]
                    ctx = base_ctx_by_id[bid]
                    seen_local = set(seen_texts_by_base[bid])
                    base_pool: list[dict[str, Any]] = []
                    for op in ops_pool:
                        if progress is not None:
                            progress.heartbeat(
                                "deterministic", event="progress", phase="single_pool",
                                tier=tname, n=n, target=target, generated_total=len(rows_out),
                                requested_total=grand_requested, percent=_pct(len(rows_out)),
                                attempts=stats["attempts_total"], base_index=base_idx,
                                base_total=len(base_rows), op=op, pool_valid=len(base_pool),
                            )
                        stats["combinations_attempted"] += 1
                        stats["per_base_combinations_attempted"][bid] += 1
                        stats["attempts_total"] += 1
                        stats["per_base_attempts"][bid] += 1
                        seed_key = f"{mseed}:{aid}:{lang}:{tier}:strength:{tname}:neg:{op}"
                        res, why = _apply_triplet_prose_op(base_text, op, seed_key, ctx)
                        if res is None:
                            stats["skip_counts"][why] += 1
                            if len(skipped_examples) < 300:
                                skipped_examples.append({
                                    "tier": tname, "base_record_id": bid, "lang": lang,
                                    "base_tier": tier, "n_errors": 1, "ops": [op], "reason": why,
                                })
                            continue
                        new_text, err = res["text"], res["error"]
                        s0, e0 = err["span_start"], err["span_end"]
                        if not (0 <= s0 <= e0 <= len(new_text)) or new_text[s0:e0] != (err["span_text"] or ""):
                            stats["skip_counts"]["span_check_failed"] += 1
                            if len(skipped_examples) < 300:
                                skipped_examples.append({
                                    "tier": tname, "base_record_id": bid, "lang": lang,
                                    "base_tier": tier, "n_errors": 1, "ops": [op],
                                    "reason": "span_check_failed",
                                })
                            continue
                        if new_text in seen_local:
                            stats["skip_counts"]["skipped_duplicate"] += 1
                            if len(skipped_examples) < 300:
                                skipped_examples.append({
                                    "tier": tname, "base_record_id": bid, "lang": lang,
                                    "base_tier": tier, "n_errors": 1, "ops": [op],
                                    "reason": "skipped_duplicate",
                                })
                            continue
                        if distinct_sentences and not errors_in_distinct_sentences(new_text, [err]):
                            stats["skip_counts"]["not_distinct_sentences"] += 1
                            if len(skipped_examples) < 300:
                                skipped_examples.append({
                                    "tier": tname, "base_record_id": bid, "lang": lang,
                                    "base_tier": tier, "n_errors": 1, "ops": [op],
                                    "reason": "not_distinct_sentences",
                                })
                            continue
                        seen_local.add(new_text)
                        row = _augment_strength_single_row(
                            _build_single_negative_row(base, new_text, err, op, seed_key),
                            tier_name=tname, errors_range=errors_range,
                            distinct_sentences=distinct_sentences,
                        )
                        base_pool.append(row)
                    pool_by_base[bid] = base_pool
                total_valid = sum(len(v) for v in pool_by_base.values())
                rng_bases = random.Random(f"{mseed}:strength:{tname}:1:bases")
                idx_order = list(range(len(base_rows)))
                rng_bases.shuffle(idx_order)
                queues: dict[int, list[dict[str, Any]]] = {}
                for idx in idx_order:
                    bid = str(base_rows[idx]["record_id"])
                    q = list(pool_by_base[bid])
                    random.Random(f"{mseed}:strength:{tname}:1:base:{bid}:instances").shuffle(q)
                    queues[idx] = q
                ptr = {idx: 0 for idx in idx_order}
                selected_rows: list[dict[str, Any]] = []
                passes = 0
                while len(selected_rows) < target:
                    made_progress = False
                    passes += 1
                    for idx in idx_order:
                        if len(selected_rows) >= target:
                            break
                        if ptr[idx] < len(queues[idx]):
                            selected_rows.append(queues[idx][ptr[idx]])
                            ptr[idx] += 1
                            made_progress = True
                    if not made_progress:
                        break
                shortfall = max(0, target - len(selected_rows))
                exhausted = bool(shortfall > 0 or len(selected_rows) >= total_valid)
                discarded = total_valid - len(selected_rows)
                for r in selected_rows:
                    rows_out.append(r)
                    tier_rows.append(r)
                    seen_texts_by_base[str(r["base_record_id"])].add(str(r["candidate_text"]))
                _finalize_n(
                    n, stats, selected_rows, shortfall=shortfall, exhausted=exhausted,
                    discarded=discarded, valid_pool_size=total_valid, passes=passes,
                )
                by_n[n_key] = stats
                if checkpoint is not None:
                    checkpoint.save_unit(unit, {
                        "rows_count": len(selected_rows), "rows": selected_rows, "stats": stats,
                    })
                if progress is not None:
                    progress.emit(
                        "deterministic", "n_done", tier=tname, n=n, unit=unit,
                        generated=len(selected_rows), requested=target, shortfall=shortfall,
                        attempts=stats["attempts_total"], generated_total=len(rows_out),
                        requested_total=grand_requested, percent=_pct(len(rows_out)),
                        checkpointed=checkpoint is not None,
                    )
                continue

            all_combos = list(itertools.combinations(ops_pool, n))
            n_rows: list[dict[str, Any]] = []
            rng_bases = random.Random(f"{mseed}:strength:{tname}:{n}:bases")
            idx_order = list(range(len(base_rows)))
            rng_bases.shuffle(idx_order)
            queues_combo: dict[int, list[tuple[str, ...]]] = {}
            for idx in idx_order:
                bid = str(base_rows[idx]["record_id"])
                q = list(all_combos)
                random.Random(f"{mseed}:strength:{tname}:{n}:base:{bid}:combos").shuffle(q)
                queues_combo[idx] = q
            ptrc = {idx: 0 for idx in idx_order}
            passes = 0
            while len(n_rows) < target:
                active = any(ptrc[idx] < len(queues_combo[idx]) for idx in idx_order)
                if not active:
                    break
                passes += 1
                made_progress = False
                for idx in idx_order:
                    if len(n_rows) >= target:
                        break
                    if ptrc[idx] >= len(queues_combo[idx]):
                        continue
                    base = base_rows[idx]
                    bid = str(base["record_id"])
                    aid, lang, tier = str(base["anchor_id"]), str(base["lang"]), str(base["base_tier"])
                    base_text = base_text_by_id[bid]
                    ctx = base_ctx_by_id[bid]
                    while ptrc[idx] < len(queues_combo[idx]):
                        combo = queues_combo[idx][ptrc[idx]]
                        ptrc[idx] += 1
                        combo_label = "+".join(combo)
                        stats["combinations_attempted"] += 1
                        stats["per_base_combinations_attempted"][bid] += 1
                        row: dict[str, Any] | None = None
                        for attempt in range(COUNT_COMBO_ATTEMPTS):
                            rng_seed = (
                                f"{mseed}:{aid}:{lang}:{tier}:strength:{tname}:{n}:{combo_label}:"
                                f"attempt:{attempt}"
                            )
                            res, why = _compose_multi_perturbation(base_text, list(combo), rng_seed, ctx)
                            stats["attempts_total"] += 1
                            stats["per_base_attempts"][bid] += 1
                            if progress is not None:
                                progress.heartbeat(
                                    "deterministic", event="progress", phase="multi",
                                    tier=tname, n=n, target=target, generated_total=len(rows_out),
                                    requested_total=grand_requested, percent=_pct(len(rows_out)),
                                    attempts=stats["attempts_total"], tier_generated=len(n_rows),
                                    base=bid, combo=combo_label, attempt=attempt,
                                    base_index=idx, base_total=len(base_rows),
                                )
                            if res is None:
                                stats["skip_counts"][why] += 1
                                if len(skipped_examples) < 300:
                                    skipped_examples.append({
                                        "tier": tname, "base_record_id": bid, "lang": lang,
                                        "base_tier": tier, "n_errors": n, "ops": list(combo),
                                        "reason": why, "attempt": attempt,
                                    })
                                if why in _COMBO_NO_RETRY_REASONS:
                                    break
                                continue
                            final_text, errs = res["text"], res["errors"]
                            if final_text in seen_texts_by_base[bid]:
                                stats["skip_counts"]["skipped_duplicate"] += 1
                                if len(skipped_examples) < 300:
                                    skipped_examples.append({
                                        "tier": tname, "base_record_id": bid, "lang": lang,
                                        "base_tier": tier, "n_errors": n, "ops": list(combo),
                                        "reason": "skipped_duplicate", "attempt": attempt,
                                    })
                                continue
                            if distinct_sentences and not errors_in_distinct_sentences(final_text, errs):
                                stats["skip_counts"]["not_distinct_sentences"] += 1
                                if len(skipped_examples) < 300:
                                    skipped_examples.append({
                                        "tier": tname, "base_record_id": bid, "lang": lang,
                                        "base_tier": tier, "n_errors": n, "ops": list(combo),
                                        "reason": "not_distinct_sentences", "attempt": attempt,
                                    })
                                continue
                            wc = max(1, word_count(final_text))
                            scores = score_errors(errs, wc)
                            total_weight = float(sum(float(e["weight"]) for e in errs))
                            if (
                                len(errs) != n or scores["error_count"] != n
                                or abs(float(scores["penalty_total"]) - total_weight) > 1e-9
                            ):
                                stats["skip_counts"]["score_check_failed"] += 1
                                continue
                            seq_by_base[bid] += 1
                            seq = seq_by_base[bid]
                            row = _build_strength_multi_row(
                                base, combo, n, final_text, errs, scores, rng_seed, attempt,
                                tier_name=tname, errors_range=errors_range,
                                distinct_sentences=distinct_sentences, seq=seq,
                            )
                            break
                        if row is not None:
                            n_rows.append(row)
                            rows_out.append(row)
                            tier_rows.append(row)
                            seen_texts_by_base[bid].add(str(row["candidate_text"]))
                            made_progress = True
                            break
                    if made_progress:
                        continue
                if not made_progress:
                    break
            shortfall = max(0, target - len(n_rows))
            exhausted = bool(
                shortfall > 0
                or stats["combinations_attempted"] >= stats["total_possible_combinations"]
            )
            _finalize_n(
                n, stats, n_rows, shortfall=shortfall, exhausted=exhausted,
                discarded=0, valid_pool_size=len(n_rows), passes=passes,
            )
            by_n[n_key] = stats
            if checkpoint is not None:
                checkpoint.save_unit(unit, {
                    "rows_count": len(n_rows), "rows": n_rows, "stats": stats,
                })
            if progress is not None:
                progress.emit(
                    "deterministic", "n_done", tier=tname, n=n, unit=unit,
                    generated=len(n_rows), requested=target, shortfall=shortfall,
                    attempts=stats["attempts_total"], generated_total=len(rows_out),
                    requested_total=grand_requested, percent=_pct(len(rows_out)),
                    checkpointed=checkpoint is not None,
                )

        # Tier-level aggregate stats.
        tier_bid = Counter(str(r["base_record_id"]) for r in tier_rows)
        tier_ops = Counter(o for r in tier_rows for o in (r.get("perturbation_ops") or []))
        tier_combo = Counter("+".join(r.get("perturbation_ops") or []) for r in tier_rows)
        tier_k = Counter(str(r.get("n_injected_errors")) for r in tier_rows)
        tier_skip: Counter = Counter()
        for st in by_n.values():
            tier_skip.update({str(k): int(v) for k, v in (st.get("skip_counts") or {}).items()})
        tier_by_lang: dict[str, dict[str, int]] = {}
        for lg, tier in sorted({(str(b["lang"]), str(b["base_tier"])) for b in base_rows},
                               key=lambda x: (langs.index(x[0]) if x[0] in langs else 99, x[1])):
            tier_by_lang.setdefault(lg, {})[tier] = int(
                sum(1 for r in tier_rows if str(r["lang"]) == lg and str(r["base_tier"]) == tier)
            )
        requested = sum(int(v) for v in targets[tname].values())
        generated = len(tier_rows)
        shortfall = max(0, requested - generated)
        tier_stat = {
            "tier": tname, "errors_range": list(errors_range), "count": int(tier_cfg["count"]),
            "distinct_sentences": distinct_sentences,
            "requested": int(requested), "generated": int(generated), "shortfall": int(shortfall),
            "exhausted": bool(any(bool(st.get("exhausted")) for st in by_n.values())),
            "requested_by_n": {str(n): int(v) for n, v in sorted(targets[tname].items())},
            "generated_by_n": {str(n): int(by_n[str(n)]["generated"]) for n in sorted(targets[tname])},
            "shortfall_by_n": {str(n): int(by_n[str(n)]["shortfall"]) for n in sorted(targets[tname])},
            "attempts_total": int(sum(int(st.get("attempts_total", 0)) for st in by_n.values())),
            "skip_counts": dict(sorted(tier_skip.items())),
            "k_distribution": dict(sorted(tier_k.items())),
            "ops_distribution": dict(sorted(tier_ops.items())),
            "ops_combo_counts": dict(sorted(tier_combo.items(), key=lambda kv: (-kv[1], kv[0]))),
            "base_rows_total": len(base_rows), "bases_covered": sum(1 for v in tier_bid.values() if v > 0),
            "per_base_counts": {bid: int(tier_bid.get(bid, 0)) for bid in base_ids},
            "per_base_attempts": {
                bid: int(sum(int((by_n[str(n)].get("per_base_attempts") or {}).get(bid, 0))
                             for n in sorted(targets[tname])))
                for bid in base_ids
            },
            "pool_sizes": _pool_summary_from_counts(tier_bid, base_rows, langs),
            "by_lang": tier_by_lang,
            "by_n": by_n,
            "note": (
                f"Strength tier {tname!r}: errors {errors_range}, dataset-wide count {tier_cfg['count']} "
                f"evenly allocated across n ({targets[tname]}); distinct_sentences={distinct_sentences}; "
                f"{generated}/{requested} rows, shortfall {shortfall}; rows carry perturbation_tier and "
                "provenance selection='strength_tiers'."
            ),
        }
        per_tier[tname] = tier_stat
        for n_key, st in by_n.items():
            per_n_flat[n_key] = st
        attempts_all += int(tier_stat["attempts_total"])
        skip_total_all.update(tier_skip)
        if progress is not None:
            progress.emit(
                "deterministic", "tier_done", tier=tname,
                generated=int(tier_stat["generated"]), requested=int(tier_stat["requested"]),
                shortfall=int(tier_stat["shortfall"]), attempts=int(tier_stat["attempts_total"]),
                generated_total=len(rows_out), requested_total=grand_requested,
                percent=_pct(len(rows_out)),
            )

    total_requested = sum(int(t["count"]) for t in st_cfg.values())
    total_generated = len(rows_out)
    total_shortfall = sum(int(t["shortfall"]) for t in per_tier.values())
    total_skip: Counter = Counter()
    for st in per_tier.values():
        total_skip.update({str(k): int(v) for k, v in (st.get("skip_counts") or {}).items()})
    info = {
        "mode": "strength_tiers",
        "ops_config": list(ops_pool),
        "strength_tiers_config": copy.deepcopy(st_cfg),
        "per_tier": per_tier,
        "per_n": per_n_flat,
        "total_requested": int(total_requested),
        "total_generated": int(total_generated),
        "total_generated_single": sum(1 for r in rows_out if r.get("complexity") == "single"),
        "total_generated_multi": sum(1 for r in rows_out if r.get("complexity") == "multi"),
        "total_shortfall": int(total_shortfall),
        "attempts_total": int(sum(int(st["attempts_total"]) for st in per_tier.values())),
        "skip_counts": dict(sorted(total_skip.items())),
        "base_rows_total": len(base_rows),
        "multi_pool_sizes": _pool_summary_from_counts(
            Counter(str(r["base_record_id"]) for r in rows_out if r.get("complexity") == "multi"),
            base_rows, langs,
        ),
        "multi_perturbation": {
            "enabled": enabled, "mode": "strength_tiers", "config": config_info,
            "strength_tiers_config": copy.deepcopy(st_cfg),
            "strength_tiers": copy.deepcopy(st_cfg), "per_tier": per_tier, "per_n": per_n_flat,
            "total_requested": int(total_requested), "total_generated": int(total_generated),
            "total_generated_single": sum(1 for r in rows_out if r.get("complexity") == "single"),
            "total_generated_multi": sum(1 for r in rows_out if r.get("complexity") == "multi"),
            "total_shortfall": int(total_shortfall),
            "base_rows_total": len(base_rows),
            "attempts_total": int(sum(int(st["attempts_total"]) for st in per_tier.values())),
            "skip_counts": dict(sorted(total_skip.items())),
            "note": "Strength-tier deterministic negatives: each tier targets a dataset-wide row count "
                    "allocated evenly across n in [lo,hi] (ascending remainder rule); n=1 uses single-row "
                    "schema, n>=2 sequential deterministic composition in canonical ops order with mapped "
                    "non-overlapping gold spans; distinct_sentences tiers reject candidates where any two "
                    "gold errors map to the same final-candidate sentence (skip reason not_distinct_sentences); "
                    "no duplicate (base, op-subset) or per-base candidate text globally across tiers/n; "
                    "honest shortfall/exhausted; rows carry perturbation_tier and provenance.selection="
                    "'strength_tiers'.",
        },
        "note": "Strength-tier negatives: stats in multi_perturbation.per_tier and per_n.",
    }
    return rows_out, info


# ------------------------------------------------------------------------------------------------
# LLM perturbations (single + multi; counts mode): replayable edits, pending-audit labels
# ------------------------------------------------------------------------------------------------

LLM_PERTURB_SENTENCE_ATTEMPTS = 8
_LLM_PROSE_MIN_WORDS = 10
_LLM_PROSE_MAX_WORDS = 40


def llm_perturb_request_id(
    base_record_id: str, n: int, combo_label: str, step: int, op: str, attempt: int,
    prompt_version: str = PERTURB_PROMPT_VERSION_V1,
) -> str:
    """Unique deterministic request id encoding base/n/combo/step/op/sentence-attempt/prompt version."""
    return (
        f"perturb:llm:{base_record_id}:n{n}:{combo_label}:step{step}:{op}:attempt{attempt}:"
        f"{prompt_version}"
    )


def _llm_eligible_sentences(
    text: str, excluded_spans: list[tuple[int, int]] | None = None,
) -> list[Any]:
    """Unique prose-like sentences (10-40 CJK-aware words) not overlapping excluded spans."""
    sents = prose_sentences(text, min_words=8)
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
        if not (_LLM_PROSE_MIN_WORDS <= wc <= _LLM_PROSE_MAX_WORDS):
            continue
        if any(spans_conflict(int(s.start), int(s.end), int(xs), int(xe)) for xs, xe in excluded):
            continue
        out.append(s)
    return out


def _llm_sentence_order(
    text: str, seed_key: str, excluded_spans: list[tuple[int, int]] | None = None,
) -> list[Any]:
    """Deterministic seeded ordering of eligible sentence attempts for one step."""
    sents = _llm_eligible_sentences(text, excluded_spans)
    rng = random.Random(seed_key)
    rng.shuffle(sents)
    return sents


def _llm_prompt_versions_from_cfg(lcfg: dict[str, Any]) -> tuple[str, str, str]:
    """Resolve (perturb prompt version, verify prompt version, normalized config id) for a config."""
    pv_raw = lcfg.get("prompt_version", "v1")
    pv_id = normalize_prompt_version_id(pv_raw)
    pv = resolve_perturb_prompt_version(pv_id)
    if is_v2_prompt_version(pv):
        bad = [str(o) for o in (lcfg.get("ops") or []) if o not in LLM_V2_OPS]
        if bad:
            raise ValueError(
                f"prompt version {PERTURB_PROMPT_VERSION_V2!r} supports only the semantic ops "
                f"{list(LLM_V2_OPS)}; got unsupported op(s): {bad}"
            )
    return pv, verify_prompt_version_for(pv), pv_id


def _llm_edit_error(
    op: str, orig_sentence: str, edited_sentence: str, edit_start: int, payload_note: str,
    *, severity_score: int | None = None, semantic_effect: str | None = None,
) -> tuple[dict[str, Any], int, int, int, int, str, str]:
    """Build the requested-label LLM MQM error for one validated single edit (clean removed/orig fields)."""
    spec = LLM_OPS[op]
    o_s, o_e, e_s, e_e = llm_edit_region(orig_sentence, edited_sentence)
    span_text = edited_sentence[e_s:e_e]
    orig_mid = orig_sentence[o_s:o_e]
    removed = orig_mid if (not span_text and orig_mid) else None
    original_span_text = orig_mid if (span_text and orig_mid) else None
    note = spec["description"]
    if severity_score is not None:
        note += f" | severity {int(severity_score)}/5"
    if semantic_effect:
        note += f" | effect: {str(semantic_effect)[:200]}"
    if payload_note:
        note += f" | model note: {str(payload_note)[:200]}"
    err = make_error(
        spec["category"], spec["subcategory"], spec["severity"],
        edit_start + e_s, edit_start + e_e, span_text,
        perturbation=f"llm_{op}",
        original_span_text=original_span_text,
        removed_text=removed,
        note=note,
        source_inspiration=f"LLM perturber · {spec['research']}",
    )
    return err, o_s, o_e, e_s, e_e, orig_mid, span_text


def _llm_job_context(
    base: dict[str, Any], n: int, combo: tuple[str, ...], step: int, attempt: int,
) -> dict[str, Any]:
    return {
        "base_record_id": str(base["record_id"]), "lang": str(base["lang"]),
        "base_tier": str(base["base_tier"]), "n_errors": n, "ops": list(combo),
        "step": step, "sentence_attempt": attempt,
    }


def _run_llm_perturb_job(
    backend: Any, *, base: dict[str, Any], combo: tuple[str, ...], n: int, lseed: int,
    system_prompt: str, verify_system_prompt: str, verify: bool, max_output_tokens: int,
    prompt_version: str = PERTURB_PROMPT_VERSION_V1,
) -> dict[str, Any]:
    """Run one (base, op-subset) LLM perturbation job with bounded deterministic sentence attempts.

    Mirrors the replay validator contract: once a sentence is edited its interval (tracked in current-text
    coordinates and shifted by each splice delta) is excluded, so later steps cannot re-edit any part of an
    already-edited sentence and previous error spans map through unchanged prefixes/suffixes.
    When `verify` is true, each candidate passing deterministic QC is sent to an independent verifier call
    (`<gen_rid>:verify`); invalid/failed verification retries the next sentence attempt.
    Returns a local result: calls/failures are collected locally (deterministic aggregation later);
    accepted calls from failed/retried attempts are disclosed as orphaned accepted calls per kind.
    """
    lang = str(base["lang"])
    bid = str(base["record_id"])
    doc_id = str(base["doc_id"])
    base_text = str(base["candidate_text"])
    combo_label = "+".join(combo)
    local_calls: list[dict[str, Any]] = []
    local_failures: list[dict[str, Any]] = []
    attempt_outcomes: Counter = Counter()
    current_text = base_text
    errors: list[dict[str, Any]] = []
    edits: list[dict[str, Any]] = []
    edited_regions: list[tuple[int, int]] = []
    accepted_rids: list[str] = []
    n_attempts = 0
    n_verify_attempts = 0
    is_v2 = is_v2_prompt_version(prompt_version)
    verify_prompt_version = verify_prompt_version_for(prompt_version)
    gen_schema = PERTURB_V2_SCHEMA if is_v2 else PERTURB_SCHEMA
    gen_schema_name = "single_error_perturbation_v2" if is_v2 else "single_error_perturbation"
    ver_schema = PERTURB_VERIFY_V2_SCHEMA if verify_prompt_version == PERTURB_VERIFY_PROMPT_VERSION_V2 else PERTURB_VERIFY_SCHEMA
    ver_schema_name = "single_error_verification_v2" if verify_prompt_version == PERTURB_VERIFY_PROMPT_VERSION_V2 else "single_error_verification"

    def _fail(reason: str, *, budget_exhausted: bool = False, budget_reason: str | None = None) -> dict[str, Any]:
        out = {"ok": False, "reason": reason, "calls": local_calls, "failures": local_failures,
               "attempts": n_attempts, "verify_attempts": n_verify_attempts,
               "attempt_outcomes": dict(attempt_outcomes), "accepted_rids": accepted_rids}
        if budget_exhausted:
            out["budget_exhausted"] = True
            out["budget_reason"] = str(budget_reason or reason)[:300]
        return out

    for step, op in enumerate(combo):
        excluded = [(int(e["span_start"]), int(e["span_end"])) for e in errors] + list(edited_regions)
        seed_key = f"{lseed}:{bid}:n{n}:{combo_label}:step{step}"
        order = _llm_sentence_order(current_text, seed_key, excluded)
        if not order:
            return _fail("skipped_no_sentence")
        max_attempts = min(LLM_PERTURB_SENTENCE_ATTEMPTS, len(order))
        last_reason = "skipped"
        step_done = False
        for attempt in range(max_attempts):
            sentence = order[attempt]
            orig_sentence = str(sentence.text)
            os_start, os_end = int(sentence.start), int(sentence.end)
            if current_text.count(orig_sentence) != 1 or current_text[os_start:os_end] != orig_sentence:
                last_reason = "sentence_not_unique"
                continue
            rid = llm_perturb_request_id(bid, n, combo_label, step, op, attempt, prompt_version=prompt_version)
            context = select_sentence_context(current_text, orig_sentence)
            user = build_perturb_user_prompt(op, orig_sentence, lang, context=context, prompt_version=prompt_version)

            def validator(payload: dict[str, Any], _op: str = op, _sent: str = orig_sentence) -> tuple[bool, Any]:
                ok, problems, _ = validate_llm_perturb_payload(_op, _sent, payload, prompt_version=prompt_version)
                return ok, problems

            n_attempts += 1
            try:
                resp = backend.complete_json(
                    rid, system_prompt, user, schema_name=gen_schema_name,
                    schema=gen_schema, validator=validator, max_output_tokens=max_output_tokens,
                )
            except LLMBudgetExceeded as exc:
                n_attempts -= 1  # no call was made; keep attempts_total == logged generation calls
                return _fail("budget_exceeded", budget_exhausted=True, budget_reason=str(exc))
            except LLMValidationError as exc:
                n_fail = len(local_failures)
                _log_rejected_error(
                    local_calls, local_failures, backend=backend, kind="llm_perturb", request_id=rid,
                    doc_id=doc_id, op=op, exc=exc,
                )
                _augment_llm_failure(local_failures[n_fail], base, n, combo, step, attempt, lang=lang)
                attempt_outcomes["rejected"] += 1
                last_reason = "rejected"
                continue
            payload = resp.parsed if isinstance(resp.parsed, dict) else {}
            if payload.get("skip") is True:
                _log_call(local_calls, request_id=rid, kind="llm_perturb", doc_id=doc_id, op=op,
                          status="skipped", resp=resp)
                local_failures.append({
                    "request_id": rid, "kind": "llm_perturb", "doc_id": doc_id, "op": op, "lang": lang,
                    "status": "skipped", "reason": str(payload.get("reason") or "")[:300],
                    "target_sentence": orig_sentence,
                    **_llm_job_context(base, n, combo, step, attempt),
                })
                attempt_outcomes["skipped"] += 1
                last_reason = "skipped"
                continue
            ok, problems, info = validate_llm_perturb_payload(
                op, orig_sentence, payload, prompt_version=prompt_version,
            )
            if not ok:
                _log_call(local_calls, request_id=rid, kind="llm_perturb", doc_id=doc_id, op=op,
                          status="rejected", resp=resp, problems=problems)
                local_failures.append({
                    "request_id": rid, "kind": "llm_perturb", "doc_id": doc_id, "op": op, "lang": lang,
                    "status": "rejected", "problems": problems,
                    **_llm_job_context(base, n, combo, step, attempt),
                })
                attempt_outcomes["rejected"] += 1
                last_reason = "rejected"
                continue
            edited_sent = str(info["edited_sentence"])
            # Compose: splice the edited sentence; map previous errors/edited regions through unchanged prefix/suffix.
            delta = len(edited_sent) - (os_end - os_start)
            new_text = current_text[:os_start] + edited_sent + current_text[os_end:]
            mapped_errors: list[dict[str, Any]] = []
            map_problem: str | None = None
            for e in errors:
                es, ee = int(e["span_start"]), int(e["span_end"])
                if ee <= os_start:
                    ms, me = es, ee
                elif es >= os_end:
                    ms, me = es + delta, ee + delta
                else:
                    map_problem = "conflict_overlap"
                    break
                if not (0 <= ms <= me <= len(new_text)) or new_text[ms:me] != (e.get("span_text") or ""):
                    map_problem = "mapping_mismatch"
                    break
                enew = dict(e)
                enew["span_start"], enew["span_end"] = ms, me
                mapped_errors.append(enew)
            new_regions: list[tuple[int, int]] = []
            if map_problem is None:
                for rs, re_ in edited_regions:
                    if re_ <= os_start:
                        new_regions.append((rs, re_))
                    elif rs >= os_end:
                        new_regions.append((rs + delta, re_ + delta))
                    else:
                        map_problem = "conflict_overlap"
                        break
            new_err: dict[str, Any] | None = None
            if map_problem is None:
                payload_note = info.get("note") or ""
                new_err, _o_s, _o_e, e_s, e_e, _orig_mid, span_text = _llm_edit_error(
                    op, orig_sentence, edited_sent, os_start, str(payload_note),
                    severity_score=(info.get("severity_score") if is_v2 else None),
                    semantic_effect=(info.get("semantic_effect") if is_v2 else None),
                )
                ns, ne = int(new_err["span_start"]), int(new_err["span_end"])
                if not (0 <= ns <= ne <= len(new_text)) or new_text[ns:ne] != span_text:
                    map_problem = "span_check_failed"
                elif any(spans_conflict(ns, ne, int(e["span_start"]), int(e["span_end"])) for e in mapped_errors):
                    map_problem = "overlap_after_mapping"
                elif any(spans_conflict(ns, ne, rs, re_) for rs, re_ in new_regions):
                    map_problem = "overlap_with_previous_sentence"
            if map_problem is not None:
                _log_call(local_calls, request_id=rid, kind="llm_perturb", doc_id=doc_id, op=op,
                          status="rejected", resp=resp, error=map_problem)
                local_failures.append({
                    "request_id": rid, "kind": "llm_perturb", "doc_id": doc_id, "op": op, "lang": lang,
                    "status": "rejected", "error": map_problem,
                    **_llm_job_context(base, n, combo, step, attempt),
                })
                attempt_outcomes[map_problem] += 1
                last_reason = map_problem
                continue
            # Accepted generation call (deterministic QC passed); a verifier (if enabled) decides acceptance.
            _log_call(local_calls, request_id=rid, kind="llm_perturb", doc_id=doc_id, op=op,
                      status="accepted", resp=resp)
            qc_rec = {
                "similarity": info.get("similarity"),
                "levenshtein_ratio": info.get("levenshtein_ratio"),
                "threshold": info.get("max_levenshtein_ratio"),
                "checks": info.get("qc_checks"),
            }
            verifier_rec: dict[str, Any] | None = None
            if verify:
                verify_rid = f"{rid}:verify"
                verify_user = build_perturb_verify_user_prompt(
                    op, orig_sentence, edited_sent, lang, context=context,
                    prompt_version=verify_prompt_version,
                )

                def verify_validator(payload: dict[str, Any], _op: str = op) -> tuple[bool, Any]:
                    ok_v, problems_v, _ = validate_perturb_verify_payload(
                        payload, prompt_version=verify_prompt_version, op=_op,
                    )
                    return ok_v, problems_v

                n_verify_attempts += 1
                try:
                    vresp = backend.complete_json(
                        verify_rid, verify_system_prompt, verify_user,
                        schema_name=ver_schema_name, schema=ver_schema,
                        validator=verify_validator, max_output_tokens=max_output_tokens,
                    )
                except LLMBudgetExceeded as exc:
                    n_verify_attempts -= 1  # no call was made; keep verify_attempts == logged verify calls
                    return _fail("budget_exceeded", budget_exhausted=True, budget_reason=str(exc))
                except LLMValidationError as exc:
                    n_fail = len(local_failures)
                    _log_rejected_error(
                        local_calls, local_failures, backend=backend, kind="llm_perturb_verify",
                        request_id=verify_rid, doc_id=doc_id, op=op, exc=exc,
                    )
                    _augment_llm_failure(
                        local_failures[n_fail], base, n, combo, step, attempt, lang=lang,
                    )
                    local_failures[n_fail]["verification"] = True
                    attempt_outcomes["verifier_rejected"] += 1
                    last_reason = "verifier_rejected"
                    continue
                vpayload = vresp.parsed if isinstance(vresp.parsed, dict) else {}
                vok, vproblems, vinfo = validate_perturb_verify_payload(
                    vpayload, prompt_version=verify_prompt_version, op=op,
                )
                if not vok:
                    _log_call(local_calls, request_id=verify_rid, kind="llm_perturb_verify",
                              doc_id=doc_id, op=op, status="rejected", resp=vresp, problems=vproblems)
                    local_failures.append({
                        "request_id": verify_rid, "kind": "llm_perturb_verify", "doc_id": doc_id,
                        "op": op, "lang": lang, "status": "rejected", "verification": True,
                        "problems": vproblems, **_llm_job_context(base, n, combo, step, attempt),
                    })
                    attempt_outcomes["verifier_rejected"] += 1
                    last_reason = "verifier_rejected"
                    continue
                if vinfo.get("valid") is False:
                    reason_v = str(vinfo.get("reason") or "")
                    _log_call(local_calls, request_id=verify_rid, kind="llm_perturb_verify",
                              doc_id=doc_id, op=op, status="rejected", resp=vresp,
                              error=f"verifier_invalid: {reason_v}"[:600])
                    local_failures.append({
                        "request_id": verify_rid, "kind": "llm_perturb_verify", "doc_id": doc_id,
                        "op": op, "lang": lang, "status": "rejected", "verification": True,
                        "valid": False, "reason": reason_v[:500], "error": "verifier_invalid",
                        **_llm_job_context(base, n, combo, step, attempt),
                    })
                    attempt_outcomes["verifier_rejected"] += 1
                    last_reason = "verifier_rejected"
                    continue
                _log_call(local_calls, request_id=verify_rid, kind="llm_perturb_verify",
                          doc_id=doc_id, op=op, status="accepted", resp=vresp)
                verifier_rec = {
                    "provider": vresp.provider, "model": vresp.model,
                    "request_id": vresp.request_id, "cached": vresp.cached,
                    "valid": True, "reason": str(vinfo.get("reason") or "")[:500],
                }
                if verify_prompt_version == PERTURB_VERIFY_PROMPT_VERSION_V2:
                    verifier_rec.update({
                        "type_ok": bool(vinfo.get("type_ok")),
                        "severity_ok": bool(vinfo.get("severity_ok")),
                        "naturalness_ok": bool(vinfo.get("naturalness_ok")),
                        "severity_score": int(vinfo.get("severity_score")),
                    })
            accepted_rids.append(str(resp.request_id))
            attempt_outcomes["accepted"] += 1
            edit_rec = {
                "op": op, "perturbation": f"llm_{op}",
                "original_sentence": orig_sentence, "edited_sentence": edited_sent,
                "note": str(info.get("note") or "")[:500],
                "similarity": info.get("similarity"),
                "orig_start": os_start, "orig_end": os_end,
                "provenance": {
                    "provider": resp.provider, "model": resp.model,
                    "request_id": resp.request_id, "cached": resp.cached,
                },
                "qc": qc_rec,
                "verifier": verifier_rec,
            }
            if is_v2:
                edit_rec["severity_score"] = int(info.get("severity_score"))
                edit_rec["semantic_effect"] = str(info.get("semantic_effect") or "")[:500]
            edits.append(edit_rec)
            errors = [*mapped_errors, new_err]
            edited_regions = [*new_regions, (os_start, os_start + len(edited_sent))]
            current_text = new_text
            step_done = True
            break
        if not step_done:
            return _fail(last_reason)

    # Final invariants before building the row (duplicate candidate text is checked by the caller).
    if len(edits) != n or len(errors) != n:
        return _fail("final_validation_failed")
    if not current_text or current_text == base_text:
        return _fail("no_change")
    for e in errors:
        s0, e0 = int(e["span_start"]), int(e["span_end"])
        if not (0 <= s0 <= e0 <= len(current_text)) or current_text[s0:e0] != (e.get("span_text") or ""):
            return _fail("final_span_mismatch")
    ordered = sorted(errors, key=lambda e: (int(e["span_start"]), int(e["span_end"])))
    for a, b in zip(ordered, ordered[1:], strict=False):
        if spans_conflict(int(a["span_start"]), int(a["span_end"]), int(b["span_start"]), int(b["span_end"])):
            return _fail("overlap_final")
    wc = max(1, word_count(current_text))
    scores = score_errors(errors, wc)
    total_weight = float(sum(float(e["weight"]) for e in errors))
    if scores["error_count"] != n or abs(float(scores["penalty_total"]) - total_weight) > 1e-9:
        return _fail("score_check_failed")
    return {
        "ok": True, "calls": local_calls, "failures": local_failures,
        "attempts": n_attempts, "verify_attempts": n_verify_attempts,
        "attempt_outcomes": dict(attempt_outcomes),
        "accepted_rids": accepted_rids,
        "result": {"base": base, "combo": tuple(combo), "n": n, "final_text": current_text,
                   "errors": errors, "edits": edits, "scores": scores},
    }


def _augment_llm_failure(
    failure: dict[str, Any], base: dict[str, Any], n: int, combo: tuple[str, ...], step: int, attempt: int,
    *, lang: str | None = None,
) -> None:
    failure.update({
        "lang": lang or str(base["lang"]),
        "base_record_id": str(base["record_id"]), "base_tier": str(base["base_tier"]),
        "n_errors": n, "ops": list(combo), "step": step, "sentence_attempt": attempt,
    })


def _build_llm_negative_row(
    base: dict[str, Any], n: int, combo: tuple[str, ...], value: Any,
    final_text: str, errors: list[dict[str, Any]], edits: list[dict[str, Any]],
    scores: dict[str, Any], lseed: int, seq: int, *, verify: bool,
    perturbation_tier: str | None = None, selection: str = "counts",
    prompt_version: str = PERTURB_PROMPT_VERSION_V1,
    verify_prompt_version: str | None = None,
) -> dict[str, Any]:
    aid, lang, tier = str(base["anchor_id"]), str(base["lang"]), str(base["base_tier"])
    pv = str(prompt_version or PERTURB_PROMPT_VERSION_V1)
    vpv = (str(verify_prompt_version) if verify_prompt_version else verify_prompt_version_for(pv)) if verify else None
    doc_id = str(base["doc_id"])
    raw_ops = list(combo)
    full_ops = [f"llm_{o}" for o in raw_ops]
    perturbation = full_ops[0] if n == 1 else "+".join(full_ops)
    if n == 1:
        rid = f"{aid}:{lang}:{tier}:{full_ops[0]}"
        complexity = "single"
    else:
        rid = f"{aid}:{lang}:{tier}:llm_multi_{seq}_{perturbation}"
        complexity = "multi"
    mode = "all" if value == "all" else "numeric"
    quality_control = {
        "qc_version": PERTURB_QC_VERSION,
        "verified": bool(verify),
        "verify": bool(verify),
        "ops": raw_ops,
        "thresholds": {o: float(LLM_OPS[o]["max_levenshtein_ratio"]) for o in raw_ops},
        "edit_shapes": {o: str(LLM_OPS[o].get("edit_shape") or "any") for o in raw_ops},
        "prompt_version": pv,
        "verify_prompt_version": vpv,
    }
    row = {
        **_article_fields({"anchor_id": aid, "topic": base["topic"], "docs": {lang: {
            "doc_id": doc_id, "title": base["title"], "url": base["url"],
            "revision_id": base["revision_id"], "timestamp": base["timestamp"],
        }}}, lang),
        "record_id": rid,
        "candidate_kind": "llm_perturbed", "group": "negative_llm", "negative_family": "llm",
        "role": "perturbed", "base_tier": tier,
        "perturbation": perturbation, "perturbation_ops": full_ops,
        "n_injected_errors": n, "complexity": complexity,
        "candidate_text": final_text, "base_text": str(base["candidate_text"]),
        "base_record_id": str(base["record_id"]),
        "annotations": {
            "label_status": "llm_generated_pending_audit",
            "errors": errors,
            "scores": scores,
            "note": f"LLM-generated {n}-error perturbation of {base['record_id']} combining {n} distinct LLM "
                    f"ops ({'+'.join(raw_ops)}) sequentially; requested LLM_OPS labels and exact spans are "
                    "mechanically verified and replayable from edits, but whether the model truly introduced the "
                    "requested error types is pending independent audit — NOT gold by construction.",
            "llm": {
                "prompt_version": pv,
                "verify_prompt_version": vpv,
                "n_edits": len(edits),
                "ops": raw_ops,
                "edits": edits,
                "quality_control": quality_control,
            },
        },
        "provenance": {
            "generator": "llm" if n == 1 else "llm_multi",
            "ops": raw_ops,
            "perturbation_ops": full_ops,
            "n_injected_errors": n,
            "seed": lseed,
            "base_tier": tier,
            "base_record_id": str(base["record_id"]),
            "base_text_chars": len(str(base["candidate_text"])),
            "base_text_words": word_count(str(base["candidate_text"])),
            "prompt_version": pv,
            "qc_version": PERTURB_QC_VERSION,
            "verified": bool(verify),
            "verify_prompt_version": vpv,
            "selection": selection,
            "mode": mode,
            "research": [LLM_OPS[o]["research"] for o in raw_ops],
            "note": "Sequential LLM single-edit composition in canonical ops order on eligible base rows "
                    "(selected by llm_perturbation.base_tier, including English human/anchor rows); "
                    "each step's sentence is unique/prose-like, context window passed to prompts, deterministic "
                    "MetaDocEval-inspired QC (Levenshtein ratio threshold + op-shape/word-count checks) enforced, "
                    "optional independent verifier checked before acceptance, existing error spans and previously "
                    "edited sentences excluded; previous spans mapped through the unchanged prefix/suffix; skipped "
                    "or rejected sentence attempts bounded and deterministic per (base, op-subset).",
        },
        "schema_version": SCHEMA_VERSION,
    }
    if perturbation_tier is not None:
        row["perturbation_tier"] = perturbation_tier
        row["provenance"]["perturbation_tier"] = perturbation_tier
        row["annotations"]["note"] = (
            str(row["annotations"]["note"])
            + f" Strength tier {perturbation_tier!r} (selection='strength_tiers')."
        )
    return row


def build_llm_perturb_rows(
    backend: Any,
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    *,
    deterministic_neg_rows: list[dict[str, Any]] | None = None,
    calls: list[dict[str, Any]] | None = None,
    failures: list[dict[str, Any]] | None = None,
    concurrency: int = 1,
    no_llm: bool = False,
    max_output_tokens: int = 1024,
    progress: BuildProgress | None = None,
    checkpoint: StageCheckpoint | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """LLM single+multi-error negatives in per-error-count (counts) mode.

    Eligible bases follow `llm_perturbation.base_tier` (default `"better"`: one base per document —
    the better row when available, else the human row; English uses human since there is no English
    better row; `"human"` uses only human rows; `"both"` uses human and better rows). For each n in
    `llm_perturbation.counts`:
    n distinct ops from `llm_perturbation.ops` in canonical configured order (unordered op-subset
    combinations), at most one row per (base, op-subset), no duplicate candidate_text per base across
    base/deterministic/LLM rows. `"all"` attempts every (base, op-subset) once; numeric N samples
    distinct combinations seeded round-robin over shuffled bases/combos without replacement and stops
    at N accepted rows (honest shortfall/exhausted); N=0 generates none; enabled=false or no_llm generates
    no rows/calls. Generation calls are logged with kind="llm_perturb"; when verify=true, each
    candidate edit passing deterministic QC also triggers an independent verifier call logged with
    kind="llm_perturb_verify" at `<gen_rid>:verify` before acceptance. Accepted calls of either kind
    from rejected attempts or failed later multi steps are kept and disclosed as orphaned accepted
    calls per kind, and generation/verification call stats are tracked separately.
    """
    if isinstance((cfg.get("llm_perturbation") or {}).get("strength_tiers"), dict):
        return build_llm_strength_tier_rows(
            backend, anchors, _eligible_base_rows(base_rows), langs, cfg, seed,
            deterministic_neg_rows=deterministic_neg_rows, calls=calls, failures=failures,
            concurrency=concurrency, no_llm=no_llm, max_output_tokens=max_output_tokens,
            progress=progress, checkpoint=checkpoint,
        )
    base_rows = _eligible_base_rows(base_rows)
    calls = calls if calls is not None else []
    failures = failures if failures is not None else []
    lcfg = cfg["llm_perturbation"]
    lseed = int(lcfg["seed"])
    enabled = bool(lcfg["enabled"])
    verify = bool(lcfg.get("verify", True))
    base_tier = str(lcfg.get("base_tier", "better"))
    prompt_version, verify_prompt_version, prompt_version_id = _llm_prompt_versions_from_cfg(lcfg)
    if base_tier not in ("better", "human", "both"):
        raise ValueError(
            f"llm_perturbation.base_tier must be one of 'better', 'human', 'both', got {base_tier!r}"
        )
    ops_pool = [str(o) for o in lcfg["ops"]]
    counts_cfg = {str(k): lcfg["counts"][k] for k in sorted(lcfg["counts"], key=lambda x: int(x))}
    config_info = {
        "enabled": enabled, "counts": copy.deepcopy(counts_cfg), "ops": list(ops_pool), "seed": lseed,
        "verify": verify, "base_tier": base_tier,
    }
    if "prompt_version" in lcfg:
        config_info["prompt_version"] = prompt_version_id
    # Base-row eligibility by configured base_tier. English is now eligible for LLM perturbations
    # (there is no English BETTER row, so English always uses its human/anchor base row):
    #  - "better" (default): one base per document — better when available, else human fallback
    #    (non-English docs use better; English docs and docs missing better use human);
    #  - "human": only human base rows (all 8 languages);
    #  - "both": both human and better base rows.
    human_bases = [b for b in base_rows if str(b.get("base_tier", "human")) == "human"]
    better_by_doc = {
        str(b["doc_id"]): b for b in base_rows if str(b.get("base_tier")) == "better"
    }
    if base_tier == "human":
        eligible_bases = list(human_bases)
    elif base_tier == "both":
        eligible_bases = [b for b in base_rows if str(b.get("base_tier", "human")) in ("human", "better")]
    else:
        eligible_bases = [better_by_doc.get(str(h["doc_id"]), h) for h in human_bases]
    base_ids = [str(b["record_id"]) for b in eligible_bases]
    any_enabled = enabled and not no_llm

    def _skeleton(n: int, value: Any) -> dict[str, Any]:
        mode = "all" if value == "all" else "numeric"
        combos_per_base = math.comb(len(ops_pool), n) if len(ops_pool) >= n else 0
        return {
            "n": n, "mode": mode, "value": value, "requested": value,
            "generated": 0, "shortfall": 0, "exhausted": False,
            "total_possible_combinations": len(eligible_bases) * combos_per_base,
            "combinations_per_base": combos_per_base,
            "combinations_attempted": 0,
            "unattempted_combinations": len(eligible_bases) * combos_per_base,
            "attempts_total": 0,
            "skip_counts": {},
            "sentence_attempt_outcomes": {},
            "discarded_unselected": 0,
            "valid_pool_size": 0,
            "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
            "base_rows_total": len(eligible_bases), "bases_covered": 0,
            "per_base_counts": {bid: 0 for bid in base_ids},
            "per_base_attempts": {bid: 0 for bid in base_ids},
            "per_base_combinations_attempted": {bid: 0 for bid in base_ids},
            "pool_sizes": {}, "by_lang": {},
            "llm_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
            "verify_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
            "verify_attempts_total": 0,
            "orphaned_accepted_calls": 0,
            "verify_orphaned_accepted_calls": 0,
            "skipped_examples": [],
        }

    def _finalize_n(
        n: int, stats: dict[str, Any], n_rows: list[dict[str, Any]], base_rows_n: list[dict[str, Any]],
        skip_counts: Counter, sentence_outcomes: Counter, llm_calls: Counter,
        verify_calls: Counter, verify_attempts_total: int,
        *, shortfall: int, exhausted: bool, passes: int | None = None,
    ) -> None:
        bid_counts: Counter[str] = Counter(str(r["base_record_id"]) for r in n_rows)
        ops_dist: Counter[str] = Counter(o for r in n_rows for o in (r.get("provenance") or {}).get("ops", []))
        combo_counts: Counter[str] = Counter(
            "+".join((r.get("provenance") or {}).get("ops", [])) for r in n_rows
        )
        k_dist: Counter[str] = Counter(str(r.get("n_injected_errors")) for r in n_rows)
        by_lang_keys = sorted({(str(b["lang"]), str(b["base_tier"])) for b in base_rows_n},
                              key=lambda x: (langs.index(x[0]) if x[0] in langs else 99, x[1]))
        by_lang: dict[str, dict[str, int]] = {}
        for lg, tier in by_lang_keys:
            by_lang.setdefault(lg, {})[tier] = int(
                sum(1 for r in n_rows if str(r["lang"]) == lg and str(r["base_tier"]) == tier)
            )
        gen = len(n_rows)
        stats.update({
            "generated": gen,
            "shortfall": int(shortfall),
            "exhausted": bool(exhausted),
            "unattempted_combinations": max(
                0, int(stats["total_possible_combinations"]) - int(stats["combinations_attempted"])
            ),
            "skip_counts": dict(sorted(skip_counts.items())),
            "sentence_attempt_outcomes": dict(sorted(sentence_outcomes.items())),
            "valid_pool_size": gen,
            "k_distribution": dict(sorted(k_dist.items())),
            "ops_distribution": dict(sorted(ops_dist.items())),
            "ops_combo_counts": dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "bases_covered": sum(1 for v in bid_counts.values() if v > 0),
            "per_base_counts": {bid: int(bid_counts.get(bid, 0)) for bid in base_ids},
            "pool_sizes": _pool_summary_from_counts(bid_counts, base_rows_n, langs),
            "by_lang": by_lang,
            "llm_calls": {
                "requests": int(llm_calls.get("requests", 0)),
                "accepted": int(llm_calls.get("accepted", 0)),
                "skipped": int(llm_calls.get("skipped", 0)),
                "rejected": int(llm_calls.get("rejected", 0)),
            },
            "verify_calls": {
                "requests": int(verify_calls.get("requests", 0)),
                "accepted": int(verify_calls.get("accepted", 0)),
                "skipped": int(verify_calls.get("skipped", 0)),
                "rejected": int(verify_calls.get("rejected", 0)),
            },
            "verify_attempts_total": int(verify_attempts_total),
            "orphaned_accepted_calls": max(
                0, int(llm_calls.get("accepted", 0)) - sum(int(r.get("n_injected_errors", 0)) for r in n_rows)
            ),
            "verify_orphaned_accepted_calls": max(
                0, int(verify_calls.get("accepted", 0)) - sum(int(r.get("n_injected_errors", 0)) for r in n_rows)
            ),
        })
        if passes is not None:
            stats["passes_completed"] = passes
        stats["note"] = (
            f"n={n} ({stats['mode']}={stats['value']}): {gen} generated / {stats['shortfall']} shortfall, "
            f"{stats['combinations_attempted']} of {stats['total_possible_combinations']} combinations attempted, "
            f"{stats['attempts_total']} generation attempts, {stats['verify_attempts_total']} verifier attempts; "
            "pending-audit LLM labels (not gold)."
        )

    per_n: dict[str, dict[str, Any]] = {}
    rows_out: list[dict[str, Any]] = []
    if not any_enabled:
        reason = (
            "llm_perturbation disabled (--no-llm)" if no_llm and enabled else
            "llm_perturbation disabled (enabled=false)" if not enabled else
            "llm_perturbation disabled (--no-llm)"
        )
        for k in counts_cfg:
            st = _skeleton(int(k), counts_cfg[k])
            st["disabled"] = True
            st["no_llm"] = bool(no_llm)
            st["note"] = f"n={k} not generated: {reason}."
            per_n[k] = st
        info = _llm_info(config_info, enabled, no_llm, counts_cfg, ops_pool, lseed, per_n, [],
                         eligible_bases, calls, failures)
        info["note"] = f"{reason}: no LLM perturbed rows and no llm_perturb calls."
        return [], info

    if not eligible_bases:
        for k in counts_cfg:
            st = _skeleton(int(k), counts_cfg[k])
            st["exhausted"] = True
            st["shortfall"] = 0 if st["mode"] == "all" else int(st["value"])
            st["note"] = f"n={k}: no eligible base rows available for base_tier={base_tier!r}."
            per_n[k] = st
        info = _llm_info(config_info, enabled, no_llm, counts_cfg, ops_pool, lseed, per_n, [],
                         eligible_bases, calls, failures)
        info["note"] = f"no eligible base rows available for base_tier={base_tier!r}"
        return [], info

    seen_texts_by_base: dict[str, set[str]] = {
        str(b["record_id"]): {str(b["candidate_text"])} for b in eligible_bases
    }
    for r in deterministic_neg_rows or []:
        bid = str(r.get("base_record_id"))
        if bid in seen_texts_by_base:
            seen_texts_by_base[bid].add(str(r.get("candidate_text")))
    llm_seq_by_base: Counter[str] = Counter()
    system_prompts = {
        lg: build_perturb_system_prompt(ANCHOR_LANG, lg, prompt_version=prompt_version)
        for lg in {str(b["lang"]) for b in eligible_bases}
    }
    verify_system_prompt = build_perturb_verify_system_prompt(prompt_version=verify_prompt_version)
    eff_concurrency = max(1, int(concurrency or 1))
    run_parallel = backend is not None and getattr(backend, "name", None) != "replay" and eff_concurrency > 1

    for k in counts_cfg:
        n = int(k)
        value = counts_cfg[k]
        stats = _skeleton(n, value)
        skip_counts: Counter = Counter()
        sentence_outcomes: Counter = Counter()
        llm_calls: Counter = Counter()
        verify_calls_n: Counter = Counter()
        verify_attempts_n = 0
        skipped_examples: list[dict[str, Any]] = stats["skipped_examples"]
        n_rows: list[dict[str, Any]] = []
        if stats["mode"] == "numeric" and int(value) == 0:
            _finalize_n(n, stats, [], eligible_bases, skip_counts, sentence_outcomes, llm_calls,
                        verify_calls_n, verify_attempts_n, shortfall=0, exhausted=False)
            per_n[k] = stats
            continue
        all_combos = list(itertools.combinations(ops_pool, n))
        schedule: list[tuple[int, tuple[str, ...], int]] = []
        if stats["mode"] == "all":
            for idx in range(len(eligible_bases)):
                for combo in all_combos:
                    schedule.append((idx, tuple(combo), 1))
        else:
            rng_bases = random.Random(f"{lseed}:llm_counts:{n}:bases")
            idx_order = list(range(len(eligible_bases)))
            rng_bases.shuffle(idx_order)
            queues: dict[int, list[tuple[str, ...]]] = {}
            for idx in idx_order:
                bid = str(eligible_bases[idx]["record_id"])
                q = list(all_combos)
                random.Random(f"{lseed}:llm_counts:{n}:base:{bid}:combos").shuffle(q)
                queues[idx] = q
            ptrs = {idx: 0 for idx in idx_order}
            pass_no = 0
            while True:
                progressed = False
                pass_no += 1
                for idx in idx_order:
                    if ptrs[idx] < len(queues[idx]):
                        schedule.append((idx, queues[idx][ptrs[idx]], pass_no))
                        ptrs[idx] += 1
                        progressed = True
                if not progressed:
                    break
        want = None if stats["mode"] == "all" else int(value)
        pos = 0
        last_pass = 0
        while pos < len(schedule):
            if want is not None and len(n_rows) >= want:
                break
            remaining = len(schedule) - pos if want is None else (want - len(n_rows))
            size = min(eff_concurrency if run_parallel else 1, remaining)
            chunk = schedule[pos:pos + size]
            pos += size
            jobs = []
            for idx, combo, pass_no in chunk:
                base = eligible_bases[idx]
                jobs.append((idx, combo, pass_no, base))
            if run_parallel and len(jobs) > 1:
                with ThreadPoolExecutor(max_workers=min(eff_concurrency, len(jobs))) as pool:
                    futs = [
                        pool.submit(
                            _run_llm_perturb_job, backend, base=base, combo=combo, n=n, lseed=lseed,
                            system_prompt=system_prompts[str(base["lang"])],
                            verify_system_prompt=verify_system_prompt, verify=verify,
                            max_output_tokens=max_output_tokens, prompt_version=prompt_version,
                        )
                        for _idx, combo, _pn, base in jobs
                    ]
                    results = [f.result() for f in futs]
            else:
                results = [
                    _run_llm_perturb_job(
                        backend, base=base, combo=combo, n=n, lseed=lseed,
                        system_prompt=system_prompts[str(base["lang"])],
                        verify_system_prompt=verify_system_prompt, verify=verify,
                        max_output_tokens=max_output_tokens, prompt_version=prompt_version,
                    )
                    for _idx, combo, _pn, base in jobs
                ]
            for (_idx, combo, pass_no, base), job_res in zip(jobs, results, strict=True):
                bid = str(base["record_id"])
                lang, tier = str(base["lang"]), str(base["base_tier"])
                last_pass = max(last_pass, int(pass_no))
                stats["combinations_attempted"] += 1
                stats["per_base_combinations_attempted"][bid] += 1
                stats["attempts_total"] += int(job_res.get("attempts", 0))
                stats["per_base_attempts"][bid] += int(job_res.get("attempts", 0))
                verify_attempts_n += int(job_res.get("verify_attempts", 0))
                calls.extend(job_res.get("calls") or [])
                failures.extend(job_res.get("failures") or [])
                for c in job_res.get("calls") or []:
                    kind_c = str(c.get("kind") or "")
                    st = str(c.get("status"))
                    if kind_c == "llm_perturb":
                        llm_calls["requests"] += 1
                        if st in ("accepted", "skipped", "rejected"):
                            llm_calls[st] += 1
                    elif kind_c == "llm_perturb_verify":
                        verify_calls_n["requests"] += 1
                        if st in ("accepted", "skipped", "rejected"):
                            verify_calls_n[st] += 1
                for outcome, cnt in (job_res.get("attempt_outcomes") or {}).items():
                    sentence_outcomes[str(outcome)] += int(cnt)
                if not job_res.get("ok"):
                    why = str(job_res.get("reason") or "failed")
                    skip_counts[why] += 1
                    if len(skipped_examples) < 300:
                        skipped_examples.append({
                            "base_record_id": bid, "lang": lang, "base_tier": tier, "n_errors": n,
                            "ops": list(combo), "reason": why,
                        })
                    continue
                res = job_res["result"]
                final_text = str(res["final_text"])
                if final_text in seen_texts_by_base[bid]:
                    skip_counts["skipped_duplicate"] += 1
                    if len(skipped_examples) < 300:
                        skipped_examples.append({
                            "base_record_id": bid, "lang": lang, "base_tier": tier, "n_errors": n,
                            "ops": list(combo), "reason": "skipped_duplicate",
                        })
                    continue
                seq = 0
                if n >= 2:
                    llm_seq_by_base[bid] += 1
                    seq = llm_seq_by_base[bid]
                row = _build_llm_negative_row(
                    base, n, combo, value, final_text, res["errors"], res["edits"], res["scores"], lseed, seq,
                    verify=verify, prompt_version=prompt_version, verify_prompt_version=verify_prompt_version,
                )
                seen_texts_by_base[bid].add(final_text)
                n_rows.append(row)
                rows_out.append(row)
        gen = len(n_rows)
        if stats["mode"] == "all":
            shortfall, exhausted = 0, True
        else:
            want_v = int(value)
            shortfall = max(0, want_v - gen)
            exhausted = bool(shortfall > 0 or stats["combinations_attempted"] >= stats["total_possible_combinations"])
        _finalize_n(n, stats, n_rows, eligible_bases, skip_counts, sentence_outcomes, llm_calls,
                    verify_calls_n, verify_attempts_n, shortfall=shortfall, exhausted=exhausted,
                    passes=last_pass if stats["mode"] == "numeric" else None)
        per_n[k] = stats

    info = _llm_info(config_info, enabled, no_llm, counts_cfg, ops_pool, lseed, per_n, rows_out,
                     eligible_bases, calls, failures)
    return rows_out, info


def build_llm_strength_tier_rows(
    backend: Any,
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    *,
    deterministic_neg_rows: list[dict[str, Any]] | None = None,
    calls: list[dict[str, Any]] | None = None,
    failures: list[dict[str, Any]] | None = None,
    concurrency: int = 1,
    no_llm: bool = False,
    max_output_tokens: int = 1024,
    progress: BuildProgress | None = None,
    checkpoint: StageCheckpoint | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """LLM strength-tier negatives: dataset-wide tier counts allocated evenly across edit ranges.

    Reuses the unchanged per-n job machinery (`_run_llm_perturb_job`) and pending-audit row schema;
    rows carry top-level `perturbation_tier` and provenance selection='strength_tiers'.
    """
    base_rows = _eligible_base_rows(base_rows)
    calls = calls if calls is not None else []
    failures = failures if failures is not None else []
    lcfg = cfg["llm_perturbation"]
    lseed = int(lcfg["seed"])
    enabled = bool(lcfg["enabled"])
    verify = bool(lcfg.get("verify", True))
    base_tier = str(lcfg.get("base_tier", "better"))
    prompt_version, verify_prompt_version, prompt_version_id = _llm_prompt_versions_from_cfg(lcfg)
    if base_tier not in ("better", "human", "both"):
        raise ValueError(
            f"llm_perturbation.base_tier must be one of 'better', 'human', 'both', got {base_tier!r}"
        )
    ops_pool = [str(o) for o in lcfg["ops"]]
    st_cfg: dict[str, dict[str, Any]] = {
        str(name): {
            "edits": [int(t["edits"][0]), int(t["edits"][1])], "count": int(t["count"]),
        }
        for name, t in lcfg["strength_tiers"].items()
    }
    targets = strength_tier_targets({k: {"edits": v["edits"], "count": v["count"]} for k, v in st_cfg.items()})
    config_info = {
        "enabled": enabled, "strength_tiers": copy.deepcopy(st_cfg), "ops": list(ops_pool),
        "seed": lseed, "verify": verify, "base_tier": base_tier,
    }
    if "prompt_version" in lcfg:
        config_info["prompt_version"] = prompt_version_id
    human_bases = [b for b in base_rows if str(b.get("base_tier", "human")) == "human"]
    better_by_doc = {str(b["doc_id"]): b for b in base_rows if str(b.get("base_tier")) == "better"}
    if base_tier == "human":
        eligible_bases = list(human_bases)
    elif base_tier == "both":
        eligible_bases = [b for b in base_rows if str(b.get("base_tier", "human")) in ("human", "better")]
    else:
        eligible_bases = [better_by_doc.get(str(h["doc_id"]), h) for h in human_bases]
    base_ids = [str(b["record_id"]) for b in eligible_bases]
    any_enabled = enabled and not no_llm

    def _empty_n(
        n: int, target: int, tname: str, edits_range: list[int], *,
        disabled: bool = False, no_bases: bool = False,
    ) -> dict[str, Any]:
        combos_per_base = math.comb(len(ops_pool), n) if len(ops_pool) >= n else 0
        total_possible = len(eligible_bases) * combos_per_base
        return {
            "tier": tname, "n": int(n), "edits_range": list(edits_range),
            "mode": "numeric", "value": int(target), "requested": int(target),
            "generated": 0, "shortfall": int(target) if no_bases else 0,
            "exhausted": bool(no_bases), "disabled": bool(disabled), "no_llm": bool(no_llm),
            "total_possible_combinations": int(total_possible),
            "combinations_per_base": int(combos_per_base),
            "combinations_attempted": 0, "unattempted_combinations": int(total_possible),
            "attempts_total": 0, "skip_counts": {}, "sentence_attempt_outcomes": {},
            "discarded_unselected": 0, "valid_pool_size": 0,
            "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
            "base_rows_total": len(eligible_bases), "bases_covered": 0,
            "per_base_counts": {bid: 0 for bid in base_ids},
            "per_base_attempts": {bid: 0 for bid in base_ids},
            "per_base_combinations_attempted": {bid: 0 for bid in base_ids},
            "pool_sizes": _pool_summary_from_counts(Counter(), eligible_bases, langs),
            "by_lang": _empty_by_lang_counts(eligible_bases),
            "llm_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
            "verify_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
            "verify_attempts_total": 0,
            "orphaned_accepted_calls": 0, "verify_orphaned_accepted_calls": 0,
            "skipped_examples": [],
            "note": f"n={n} ({tname}): disabled/no eligible base rows" if disabled or no_bases
                    else f"n={n} ({tname}): requested 0.",
        }

    def _make_empty_tier(tname: str, disabled: bool, no_bases: bool) -> dict[str, Any]:
        t = st_cfg[tname]
        by_n = {
            str(n): _empty_n(
                n, targets[tname][n], tname, t["edits"], disabled=disabled, no_bases=no_bases,
            )
            for n in sorted(targets[tname])
        }
        requested = int(t["count"])
        zeros_calls = {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0}
        return {
            "tier": tname, "edits_range": list(t["edits"]), "count": int(t["count"]),
            "requested": requested, "generated": 0,
            "shortfall": requested if (no_bases and enabled) else 0,
            "exhausted": bool(no_bases and enabled), "disabled": bool(disabled),
            "requested_by_n": {str(n): int(v) for n, v in sorted(targets[tname].items())},
            "generated_by_n": {str(n): 0 for n in sorted(targets[tname])},
            "shortfall_by_n": {
                str(n): (int(v) if (no_bases and enabled) else 0)
                for n, v in sorted(targets[tname].items())
            },
            "attempts_total": 0, "verify_attempts_total": 0, "skip_counts": {},
            "sentence_attempt_outcomes": {},
            "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
            "base_rows_total": len(eligible_bases), "bases_covered": 0,
            "per_base_counts": {bid: 0 for bid in base_ids},
            "per_base_attempts": {bid: 0 for bid in base_ids},
            "pool_sizes": _pool_summary_from_counts(Counter(), eligible_bases, langs),
            "by_lang": _empty_by_lang_counts(eligible_bases),
            "llm_calls": dict(zeros_calls),
            "verify_calls": dict(zeros_calls),
            "orphaned_accepted_calls": 0, "orphaned_request_ids": [],
            "verify_orphaned_accepted_calls": 0, "verify_orphaned_request_ids": [],
            "call_summary": {
                **zeros_calls,
                "accepted_row_edits": 0,
                "orphaned_accepted_calls": 0,
                "orphaned_request_ids": [],
                "generation": {
                    **zeros_calls,
                    "accepted_row_edits": 0,
                    "orphaned_accepted_calls": 0,
                    "orphaned_request_ids": [],
                },
                "verification": {
                    **zeros_calls,
                    "accepted_row_verifications": 0,
                    "orphaned_accepted_calls": 0,
                    "orphaned_request_ids": [],
                },
            },
            "failure_records": 0,
            "by_n": by_n,
        }

    if not any_enabled:
        reason = (
            "llm_perturbation disabled (--no-llm)" if no_llm and enabled else
            "llm_perturbation disabled (enabled=false)" if not enabled else
            "llm_perturbation disabled (--no-llm)"
        )
        per_tier: dict[str, dict[str, Any]] = {}
        per_n_flat: dict[str, dict[str, Any]] = {}
        for tname in st_cfg:
            per_tier[tname] = _make_empty_tier(tname, True, False)
            per_n_flat.update(per_tier[tname]["by_n"])
            for st in per_tier[tname]["by_n"].values():
                st["note"] = f"n={st['n']} ({tname}) not generated: {reason}."
        info = _llm_info(
            config_info, enabled, no_llm, {}, ops_pool, lseed, per_n_flat, [], eligible_bases,
            calls, failures, strength_tiers_cfg=st_cfg, per_tier=per_tier,
        )
        info["note"] = f"{reason}: no LLM perturbed rows and no llm_perturb calls."
        return [], info
    if not eligible_bases:
        per_tier = {}
        per_n_flat = {}
        for tname in st_cfg:
            per_tier[tname] = _make_empty_tier(tname, False, True)
            per_n_flat.update(per_tier[tname]["by_n"])
        info = _llm_info(
            config_info, enabled, no_llm, {}, ops_pool, lseed, per_n_flat, [], eligible_bases,
            calls, failures, strength_tiers_cfg=st_cfg, per_tier=per_tier,
        )
        info["note"] = f"no eligible base rows available for base_tier={base_tier!r}"
        return [], info

    seen_texts_by_base: dict[str, set[str]] = {
        str(b["record_id"]): {str(b["candidate_text"])} for b in eligible_bases
    }
    for r in deterministic_neg_rows or []:
        bid = str(r.get("base_record_id"))
        if bid in seen_texts_by_base:
            seen_texts_by_base[bid].add(str(r.get("candidate_text")))
    llm_seq_by_base: Counter = Counter()
    system_prompts = {
        lg: build_perturb_system_prompt(ANCHOR_LANG, lg, prompt_version=prompt_version)
        for lg in {str(b["lang"]) for b in eligible_bases}
    }
    verify_system_prompt = build_perturb_verify_system_prompt(prompt_version=verify_prompt_version)
    eff_concurrency = max(1, int(concurrency or 1))
    run_parallel = backend is not None and getattr(backend, "name", None) != "replay" and eff_concurrency > 1
    rows_out: list[dict[str, Any]] = []
    per_tier = {}
    per_n_flat = {}
    grand_requested = sum(int(t["count"]) for t in st_cfg.values())
    budget_stopped = False
    budget_stop_reason: str | None = None

    def _pct(done: int) -> float:
        return round(100.0 * done / grand_requested, 2) if grand_requested else 100.0

    def _finalize_n(
        n: int, stats: dict[str, Any], n_rows: list[dict[str, Any]], skip_counts: Counter,
        sentence_outcomes: Counter, llm_calls: Counter, verify_calls_n: Counter,
        verify_attempts_n: int, *, shortfall: int, exhausted: bool, passes: int | None = None,
    ) -> None:
        bid_counts: Counter = Counter(str(r["base_record_id"]) for r in n_rows)
        ops_dist: Counter = Counter(o for r in n_rows for o in (r.get("provenance") or {}).get("ops", []))
        combo_counts: Counter = Counter("+".join((r.get("provenance") or {}).get("ops", [])) for r in n_rows)
        k_dist: Counter = Counter(str(r.get("n_injected_errors")) for r in n_rows)
        by_lang_keys = sorted({(str(b["lang"]), str(b["base_tier"])) for b in eligible_bases},
                              key=lambda x: (langs.index(x[0]) if x[0] in langs else 99, x[1]))
        by_lang: dict[str, dict[str, int]] = {}
        for lg, tier in by_lang_keys:
            by_lang.setdefault(lg, {})[tier] = int(
                sum(1 for r in n_rows if str(r["lang"]) == lg and str(r["base_tier"]) == tier)
            )
        stats.update({
            "generated": len(n_rows),
            "shortfall": int(shortfall),
            "exhausted": bool(exhausted),
            "unattempted_combinations": max(
                0, int(stats["total_possible_combinations"]) - int(stats["combinations_attempted"])
            ),
            "skip_counts": dict(sorted(skip_counts.items())),
            "sentence_attempt_outcomes": dict(sorted(sentence_outcomes.items())),
            "valid_pool_size": len(n_rows),
            "k_distribution": dict(sorted(k_dist.items())),
            "ops_distribution": dict(sorted(ops_dist.items())),
            "ops_combo_counts": dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "bases_covered": sum(1 for v in bid_counts.values() if v > 0),
            "per_base_counts": {bid: int(bid_counts.get(bid, 0)) for bid in base_ids},
            "pool_sizes": _pool_summary_from_counts(bid_counts, eligible_bases, langs),
            "by_lang": by_lang,
            "llm_calls": {k: int(llm_calls.get(k, 0)) for k in ("requests", "accepted", "skipped", "rejected")},
            "verify_calls": {k: int(verify_calls_n.get(k, 0)) for k in ("requests", "accepted", "skipped", "rejected")},
            "verify_attempts_total": int(verify_attempts_n),
            "orphaned_accepted_calls": max(
                0, int(llm_calls.get("accepted", 0)) - sum(int(r.get("n_injected_errors", 0)) for r in n_rows)
            ),
            "verify_orphaned_accepted_calls": max(
                0, int(verify_calls_n.get("accepted", 0))
                - sum(int(r.get("n_injected_errors", 0)) for r in n_rows)
            ),
        })
        if passes is not None:
            stats["passes_completed"] = int(passes)
        stats["note"] = (
            f"n={n} ({stats['tier']}): {stats['generated']}/{stats['requested']} rows "
            f"(shortfall {stats['shortfall']}, exhausted={stats['exhausted']}); "
            f"{stats['attempts_total']} generation attempts, {stats['verify_attempts_total']} verifier attempts; "
            "pending-audit LLM labels (not gold)."
        )

    for tname in st_cfg:
        tier_cfg = st_cfg[tname]
        edits_range = list(tier_cfg["edits"])
        lo, hi = int(edits_range[0]), int(edits_range[1])
        by_n: dict[str, dict[str, Any]] = {}
        tier_rows: list[dict[str, Any]] = []
        tier_calls_start = len(calls)
        tier_failures_start = len(failures)
        if progress is not None:
            progress.emit(
                "llm_strength", "tier_start", tier=tname,
                tier_requested=int(tier_cfg["count"]),
                target_by_n={str(k): int(v) for k, v in sorted(targets[tname].items())},
                generated_total=len(rows_out), requested_total=grand_requested,
                percent=_pct(len(rows_out)), calls=len(calls),
            )
        for n in range(lo, hi + 1):
            target = int(targets[tname][n])
            n_key = str(n)
            if target == 0:
                st0 = _empty_n(n, 0, tname, edits_range)
                st0["note"] = f"n={n} ({tname}): requested 0 rows; no attempts/calls."
                by_n[n_key] = st0
                continue
            if budget_stopped:
                combos_per_base = math.comb(len(ops_pool), n) if len(ops_pool) >= n else 0
                stats = {
                    "tier": tname, "n": n, "edits_range": list(edits_range),
                    "mode": "numeric", "value": target, "requested": target,
                    "generated": 0, "shortfall": target, "exhausted": True,
                    "total_possible_combinations": len(eligible_bases) * combos_per_base,
                    "combinations_per_base": combos_per_base,
                    "combinations_attempted": 0,
                    "unattempted_combinations": len(eligible_bases) * combos_per_base,
                    "attempts_total": 0, "skip_counts": Counter(), "sentence_attempt_outcomes": {},
                    "discarded_unselected": 0, "valid_pool_size": 0,
                    "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
                    "base_rows_total": len(eligible_bases), "bases_covered": 0,
                    "per_base_counts": {bid: 0 for bid in base_ids},
                    "per_base_attempts": {bid: 0 for bid in base_ids},
                    "per_base_combinations_attempted": {bid: 0 for bid in base_ids},
                    "pool_sizes": {}, "by_lang": {},
                    "llm_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
                    "verify_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
                    "verify_attempts_total": 0,
                    "orphaned_accepted_calls": 0, "verify_orphaned_accepted_calls": 0,
                    "skipped_examples": [], "budget_stopped": True,
                }
                _finalize_n(
                    n, stats, [], Counter(), Counter(), Counter(), Counter(), 0,
                    shortfall=target, exhausted=True, passes=None,
                )
                stats["note"] += (
                    " Stopped before this unit: generation+verifier budget cap reached "
                    f"({budget_stop_reason})."
                )
                by_n[n_key] = stats
                continue
            unit = f"{tname}-n{n}"
            if checkpoint is not None:
                saved = checkpoint.load_unit(unit)
                if (
                    saved is not None and isinstance(saved.get("rows"), list)
                    and isinstance(saved.get("stats"), dict)
                ):
                    done_rows = copy.deepcopy(saved["rows"])
                    for r in done_rows:
                        rows_out.append(r)
                        tier_rows.append(r)
                        seen_texts_by_base[str(r["base_record_id"])].add(str(r["candidate_text"]))
                        if n >= 2:
                            llm_seq_by_base[str(r["base_record_id"])] += 1
                    calls.extend(copy.deepcopy(saved.get("calls") or []))
                    failures.extend(copy.deepcopy(saved.get("failures") or []))
                    by_n[n_key] = saved["stats"]
                    if progress is not None:
                        progress.emit(
                            "llm_strength", "checkpoint_hit", tier=tname, n=n, unit=unit,
                            rows=len(done_rows), generated_total=len(rows_out),
                            requested_total=grand_requested, percent=_pct(len(rows_out)),
                            calls=len(calls),
                        )
                    continue
            if progress is not None:
                progress.emit(
                    "llm_strength", "n_start", tier=tname, n=n, unit=unit, target=target,
                    generated_total=len(rows_out), requested_total=grand_requested,
                    percent=_pct(len(rows_out)), calls=len(calls),
                )
            unit_calls_start = len(calls)
            unit_failures_start = len(failures)
            combos_per_base = math.comb(len(ops_pool), n) if len(ops_pool) >= n else 0
            stats: dict[str, Any] = {
                "tier": tname, "n": n, "edits_range": list(edits_range),
                "mode": "numeric", "value": target, "requested": target,
                "generated": 0, "shortfall": 0, "exhausted": False,
                "total_possible_combinations": len(eligible_bases) * combos_per_base,
                "combinations_per_base": combos_per_base,
                "combinations_attempted": 0,
                "unattempted_combinations": len(eligible_bases) * combos_per_base,
                "attempts_total": 0, "skip_counts": Counter(), "sentence_attempt_outcomes": {},
                "discarded_unselected": 0, "valid_pool_size": 0,
                "k_distribution": {}, "ops_distribution": {}, "ops_combo_counts": {},
                "base_rows_total": len(eligible_bases), "bases_covered": 0,
                "per_base_counts": {bid: 0 for bid in base_ids},
                "per_base_attempts": {bid: 0 for bid in base_ids},
                "per_base_combinations_attempted": {bid: 0 for bid in base_ids},
                "pool_sizes": {}, "by_lang": {},
                "llm_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
                "verify_calls": {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0},
                "verify_attempts_total": 0,
                "orphaned_accepted_calls": 0, "verify_orphaned_accepted_calls": 0,
                "skipped_examples": [],
            }
            skip_counts: Counter = Counter()
            sentence_outcomes: Counter = Counter()
            llm_calls: Counter = Counter()
            verify_calls_n: Counter = Counter()
            verify_attempts_n = 0
            n_rows: list[dict[str, Any]] = []
            skipped_examples: list[dict[str, Any]] = stats["skipped_examples"]
            all_combos = list(itertools.combinations(ops_pool, n))
            rng_bases = random.Random(f"{lseed}:llm_strength:{tname}:{n}:bases")
            idx_order = list(range(len(eligible_bases)))
            rng_bases.shuffle(idx_order)
            queues: dict[int, list[tuple[str, ...]]] = {}
            for idx in idx_order:
                bid = str(eligible_bases[idx]["record_id"])
                q = list(all_combos)
                random.Random(f"{lseed}:llm_strength:{tname}:{n}:base:{bid}:combos").shuffle(q)
                queues[idx] = q
            ptrs = {idx: 0 for idx in idx_order}
            schedule: list[tuple[int, tuple[str, ...], int]] = []
            pass_no = 0
            while True:
                progressed = False
                pass_no += 1
                for idx in idx_order:
                    if ptrs[idx] < len(queues[idx]):
                        schedule.append((idx, queues[idx][ptrs[idx]], pass_no))
                        ptrs[idx] += 1
                        progressed = True
                if not progressed:
                    break
            pos = 0
            last_pass = 0
            want = target
            unit_budget_stopped = False
            while pos < len(schedule):
                if len(n_rows) >= want:
                    break
                remaining = want - len(n_rows)
                size = min(eff_concurrency if run_parallel else 1, remaining)
                chunk = schedule[pos:pos + size]
                pos += size
                jobs = [(idx, combo, pno, eligible_bases[idx]) for idx, combo, pno in chunk]
                if run_parallel and len(jobs) > 1:
                    with ThreadPoolExecutor(max_workers=min(eff_concurrency, len(jobs))) as pool:
                        futs = [
                            pool.submit(
                                _run_llm_perturb_job, backend, base=base, combo=combo, n=n, lseed=lseed,
                                system_prompt=system_prompts[str(base["lang"])],
                                verify_system_prompt=verify_system_prompt, verify=verify,
                                max_output_tokens=max_output_tokens, prompt_version=prompt_version,
                            )
                            for _idx, combo, _pn, base in jobs
                        ]
                        results = [f.result() for f in futs]
                else:
                    results = [
                        _run_llm_perturb_job(
                            backend, base=base, combo=combo, n=n, lseed=lseed,
                            system_prompt=system_prompts[str(base["lang"])],
                            verify_system_prompt=verify_system_prompt, verify=verify,
                            max_output_tokens=max_output_tokens, prompt_version=prompt_version,
                        )
                        for _idx, combo, _pn, base in jobs
                    ]
                for (_idx, combo, pno, base), job_res in zip(jobs, results, strict=True):
                    bid = str(base["record_id"])
                    lang, tier = str(base["lang"]), str(base["base_tier"])
                    last_pass = max(last_pass, int(pno))
                    stats["combinations_attempted"] += 1
                    stats["per_base_combinations_attempted"][bid] += 1
                    stats["attempts_total"] += int(job_res.get("attempts", 0))
                    stats["per_base_attempts"][bid] += int(job_res.get("attempts", 0))
                    verify_attempts_n += int(job_res.get("verify_attempts", 0))
                    calls.extend(job_res.get("calls") or [])
                    failures.extend(job_res.get("failures") or [])
                    for c in job_res.get("calls") or []:
                        kind_c = str(c.get("kind") or "")
                        st = str(c.get("status"))
                        if kind_c == "llm_perturb":
                            llm_calls["requests"] += 1
                            if st in ("accepted", "skipped", "rejected"):
                                llm_calls[st] += 1
                        elif kind_c == "llm_perturb_verify":
                            verify_calls_n["requests"] += 1
                            if st in ("accepted", "skipped", "rejected"):
                                verify_calls_n[st] += 1
                    for outcome, cnt in (job_res.get("attempt_outcomes") or {}).items():
                        sentence_outcomes[str(outcome)] += int(cnt)
                    if progress is not None:
                        progress.heartbeat(
                            "llm_strength", event="progress", tier=tname, n=n, target=target,
                            generated_total=len(rows_out), requested_total=grand_requested,
                            percent=_pct(len(rows_out)), calls=len(calls),
                            attempts=stats["attempts_total"], tier_generated=len(n_rows),
                            base=bid, combo="+".join(str(c) for c in combo),
                            calls_accepted=llm_calls.get("accepted", 0),
                            verify_calls=verify_calls_n.get("requests", 0),
                        )
                    if not job_res.get("ok"):
                        why = str(job_res.get("reason") or "failed")
                        skip_counts[why] += 1
                        if len(skipped_examples) < 300:
                            skipped_examples.append({
                                "tier": tname, "base_record_id": bid, "lang": lang,
                                "base_tier": tier, "n_errors": n, "ops": list(combo), "reason": why,
                            })
                        continue
                    res = job_res["result"]
                    final_text = str(res["final_text"])
                    if final_text in seen_texts_by_base[bid]:
                        skip_counts["skipped_duplicate"] += 1
                        if len(skipped_examples) < 300:
                            skipped_examples.append({
                                "tier": tname, "base_record_id": bid, "lang": lang,
                                "base_tier": tier, "n_errors": n, "ops": list(combo),
                                "reason": "skipped_duplicate",
                            })
                        continue
                    seq = 0
                    if n >= 2:
                        llm_seq_by_base[bid] += 1
                        seq = llm_seq_by_base[bid]
                    row = _build_llm_negative_row(
                        base, n, combo, target, final_text, res["errors"], res["edits"], res["scores"],
                        lseed, seq, verify=verify, perturbation_tier=tname, selection="strength_tiers",
                        prompt_version=prompt_version, verify_prompt_version=verify_prompt_version,
                    )
                    seen_texts_by_base[bid].add(final_text)
                    n_rows.append(row)
                    rows_out.append(row)
                    tier_rows.append(row)
                if any(bool(jr.get("budget_exhausted")) for jr in results):
                    budget_stopped = True
                    unit_budget_stopped = True
                    budget_stop_reason = next(
                        (str(jr.get("budget_reason") or "") for jr in results if jr.get("budget_exhausted")), ""
                    ) or "generation+verifier budget cap reached"
                    if progress is not None:
                        progress.emit(
                            "llm_strength", "budget_stop", tier=tname, n=n,
                            reason=budget_stop_reason, generated=len(n_rows), target=target,
                            generated_total=len(rows_out), requested_total=grand_requested,
                            percent=_pct(len(rows_out)), calls=len(calls),
                        )
                    break
            shortfall = max(0, want - len(n_rows))
            exhausted = bool(
                shortfall > 0
                or stats["combinations_attempted"] >= stats["total_possible_combinations"]
            )
            _finalize_n(
                n, stats, n_rows, skip_counts, sentence_outcomes, llm_calls, verify_calls_n,
                verify_attempts_n, shortfall=shortfall, exhausted=exhausted,
                passes=last_pass if want > 0 else None,
            )
            if unit_budget_stopped:
                stats["budget_stopped"] = True
                stats["note"] += (
                    f" Stopped early mid-unit: generation+verifier budget cap reached ({budget_stop_reason})."
                )
            by_n[n_key] = stats
            if checkpoint is not None and not (unit_budget_stopped and shortfall > 0):
                checkpoint.save_unit(unit, {
                    "rows_count": len(n_rows), "rows": n_rows, "stats": stats,
                    "calls": calls[unit_calls_start:],
                    "failures": failures[unit_failures_start:],
                })
            if progress is not None:
                progress.emit(
                    "llm_strength", "n_done", tier=tname, n=n, unit=unit,
                    generated=len(n_rows), requested=target, shortfall=shortfall,
                    attempts=stats["attempts_total"],
                    calls=stats["llm_calls"].get("requests", 0),
                    calls_accepted=stats["llm_calls"].get("accepted", 0),
                    verify_calls=stats["verify_calls"].get("requests", 0),
                    generated_total=len(rows_out), requested_total=grand_requested,
                    percent=_pct(len(rows_out)), checkpointed=checkpoint is not None,
                )

        tier_calls = calls[tier_calls_start:]
        tier_failures = failures[tier_failures_start:]
        gen_calls = [c for c in tier_calls if c.get("kind") == "llm_perturb"]
        ver_calls = [c for c in tier_calls if c.get("kind") == "llm_perturb_verify"]

        def _status(items: list[dict[str, Any]]) -> dict[str, int]:
            return {
                "requests": len(items),
                "accepted": sum(1 for c in items if c.get("status") == "accepted"),
                "skipped": sum(1 for c in items if c.get("status") == "skipped"),
                "rejected": sum(1 for c in items if c.get("status") == "rejected"),
            }

        tier_gen = _status(gen_calls)
        tier_ver = _status(ver_calls)
        accepted_rids = [str(c.get("request_id")) for c in gen_calls if c.get("status") == "accepted"]
        accepted_ver_rids = [str(c.get("request_id")) for c in ver_calls if c.get("status") == "accepted"]
        row_edit_rids = {
            str((ed.get("provenance") or {}).get("request_id"))
            for r in tier_rows for ed in (((r.get("annotations") or {}).get("llm") or {}).get("edits") or [])
        }
        row_ver_rids = {
            str((ed.get("verifier") or {}).get("request_id"))
            for r in tier_rows for ed in (((r.get("annotations") or {}).get("llm") or {}).get("edits") or [])
            if isinstance(ed.get("verifier"), dict)
        }
        tier_orphan_rids = [rid for rid in accepted_rids if rid not in row_edit_rids]
        tier_ver_orphan_rids = [rid for rid in accepted_ver_rids if rid not in row_ver_rids]
        tier_bid = Counter(str(r["base_record_id"]) for r in tier_rows)
        tier_ops = Counter(o for r in tier_rows for o in (r.get("provenance") or {}).get("ops", []))
        tier_combo = Counter(
            "+".join((r.get("provenance") or {}).get("ops", [])) for r in tier_rows
        )
        tier_k = Counter(str(r.get("n_injected_errors")) for r in tier_rows)
        tier_skip: Counter = Counter()
        tier_sout: Counter = Counter()
        for st_n in by_n.values():
            tier_skip.update({str(k): int(v) for k, v in (st_n.get("skip_counts") or {}).items()})
            tier_sout.update({str(k): int(v) for k, v in (st_n.get("sentence_attempt_outcomes") or {}).items()})
        requested = sum(int(v) for v in targets[tname].values())
        generated = len(tier_rows)
        shortfall = max(0, requested - generated)
        tier_by_lang: dict[str, dict[str, int]] = {}
        for lg, tier in sorted({(str(b["lang"]), str(b["base_tier"])) for b in eligible_bases},
                               key=lambda x: (langs.index(x[0]) if x[0] in langs else 99, x[1])):
            tier_by_lang.setdefault(lg, {})[tier] = int(
                sum(1 for r in tier_rows if str(r["lang"]) == lg and str(r["base_tier"]) == tier)
            )
        tier_stat = {
            "tier": tname, "edits_range": list(edits_range), "count": int(tier_cfg["count"]),
            "requested": int(requested), "generated": int(generated), "shortfall": int(shortfall),
            "exhausted": bool(any(bool(st_n.get("exhausted")) for st_n in by_n.values())),
            "requested_by_n": {str(n): int(v) for n, v in sorted(targets[tname].items())},
            "generated_by_n": {str(n): int(by_n[str(n)]["generated"]) for n in sorted(targets[tname])},
            "shortfall_by_n": {str(n): int(by_n[str(n)]["shortfall"]) for n in sorted(targets[tname])},
            "attempts_total": int(sum(int(st_n.get("attempts_total", 0)) for st_n in by_n.values())),
            "verify_attempts_total": int(sum(int(st_n.get("verify_attempts_total", 0)) for st_n in by_n.values())),
            "skip_counts": dict(sorted(tier_skip.items())),
            "sentence_attempt_outcomes": dict(sorted(tier_sout.items())),
            "k_distribution": dict(sorted(tier_k.items())),
            "ops_distribution": dict(sorted(tier_ops.items())),
            "ops_combo_counts": dict(sorted(tier_combo.items(), key=lambda kv: (-kv[1], kv[0]))),
            "base_rows_total": len(eligible_bases), "bases_covered": sum(1 for v in tier_bid.values() if v > 0),
            "per_base_counts": {bid: int(tier_bid.get(bid, 0)) for bid in base_ids},
            "per_base_attempts": {
                bid: int(sum(int((by_n[str(n)].get("per_base_attempts") or {}).get(bid, 0))
                             for n in sorted(targets[tname])))
                for bid in base_ids
            },
            "pool_sizes": _pool_summary_from_counts(tier_bid, eligible_bases, langs),
            "by_lang": tier_by_lang,
            "llm_calls": tier_gen,
            "verify_calls": tier_ver,
            "orphaned_accepted_calls": len(tier_orphan_rids),
            "orphaned_request_ids": tier_orphan_rids,
            "verify_orphaned_accepted_calls": len(tier_ver_orphan_rids),
            "verify_orphaned_request_ids": tier_ver_orphan_rids,
            "call_summary": {
                **tier_gen,
                "accepted_row_edits": len(row_edit_rids),
                "orphaned_accepted_calls": len(tier_orphan_rids),
                "orphaned_request_ids": tier_orphan_rids,
                "generation": {
                    **tier_gen, "accepted_row_edits": len(row_edit_rids),
                    "orphaned_accepted_calls": len(tier_orphan_rids),
                    "orphaned_request_ids": tier_orphan_rids,
                },
                "verification": {
                    **tier_ver, "accepted_row_verifications": len(row_ver_rids),
                    "orphaned_accepted_calls": len(tier_ver_orphan_rids),
                    "orphaned_request_ids": tier_ver_orphan_rids,
                },
            },
            "failure_records": len(tier_failures),
            "by_n": by_n,
            "note": (
                f"LLM strength tier {tname!r}: edits {edits_range}, dataset-wide count "
                f"{tier_cfg['count']} evenly allocated across n ({targets[tname]}); "
                f"{generated}/{requested} rows, shortfall {shortfall}; pending-audit labels (not gold)."
            ),
        }
        per_tier[tname] = tier_stat
        per_n_flat.update(by_n)
        if progress is not None:
            progress.emit(
                "llm_strength", "tier_done", tier=tname,
                generated=int(tier_stat["generated"]), requested=int(tier_stat["requested"]),
                shortfall=int(tier_stat["shortfall"]), attempts=int(tier_stat["attempts_total"]),
                calls=int(tier_stat["llm_calls"].get("requests", 0)),
                calls_accepted=int(tier_stat["llm_calls"].get("accepted", 0)),
                verify_calls=int(tier_stat["verify_calls"].get("requests", 0)),
                orphaned_accepted_calls=int(tier_stat.get("orphaned_accepted_calls", 0)),
                generated_total=len(rows_out), requested_total=grand_requested,
                percent=_pct(len(rows_out)),
            )

    info = _llm_info(
        config_info, enabled, no_llm, {}, ops_pool, lseed, per_n_flat, rows_out, eligible_bases,
        calls, failures, strength_tiers_cfg=st_cfg, per_tier=per_tier,
    )
    if budget_stopped:
        info["budget_stopped"] = True
        info["budget_stop_reason"] = budget_stop_reason
    info["note"] = (
        "LLM strength-tier negatives: tier counts are dataset-wide and evenly allocated across the "
        "tier's edit range; existing per-n generation/verification/replay machinery is reused; rows "
        "carry perturbation_tier and provenance.selection='strength_tiers'; pending-audit labels are "
        "never gold."
    )
    return rows_out, info


def _llm_info(
    config_info: dict[str, Any], enabled: bool, no_llm: bool, counts_cfg: dict[str, Any],
    ops_pool: list[str], lseed: int, per_n: dict[str, Any], rows_out: list[dict[str, Any]],
    eligible_bases: list[dict[str, Any]], calls: list[dict[str, Any]], failures: list[dict[str, Any]],
    *, strength_tiers_cfg: dict[str, Any] | None = None,
    per_tier: dict[str, Any] | None = None,
) -> dict[str, Any]:
    verify = bool(config_info.get("verify", False))
    llm_calls = [c for c in calls if c.get("kind") == "llm_perturb"]
    verify_calls = [c for c in calls if c.get("kind") == "llm_perturb_verify"]

    def _status_counts(items: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "requests": len(items),
            "accepted": sum(1 for c in items if c.get("status") == "accepted"),
            "skipped": sum(1 for c in items if c.get("status") == "skipped"),
            "rejected": sum(1 for c in items if c.get("status") == "rejected"),
        }

    gen_counts = _status_counts(llm_calls)
    verify_counts = _status_counts(verify_calls)
    accepted_rids = [str(c.get("request_id")) for c in llm_calls if c.get("status") == "accepted"]
    accepted_verify_rids = [str(c.get("request_id")) for c in verify_calls if c.get("status") == "accepted"]
    row_edit_rids = {
        str((ed.get("provenance") or {}).get("request_id"))
        for r in rows_out for ed in ((r.get("annotations") or {}).get("llm") or {}).get("edits", [])
    }
    row_verify_rids = {
        str((ed.get("verifier") or {}).get("request_id"))
        for r in rows_out for ed in ((r.get("annotations") or {}).get("llm") or {}).get("edits", [])
        if isinstance(ed.get("verifier"), dict)
    }
    orphan_rids = [rid for rid in accepted_rids if rid not in row_edit_rids]
    verify_orphan_rids = [rid for rid in accepted_verify_rids if rid not in row_verify_rids]
    generation_summary = {
        **gen_counts,
        "accepted_row_edits": len(row_edit_rids),
        "orphaned_accepted_calls": len(orphan_rids),
        "orphaned_request_ids": orphan_rids,
    }
    verification_summary = {
        **verify_counts,
        "accepted_row_verifications": len(row_verify_rids),
        "orphaned_accepted_calls": len(verify_orphan_rids),
        "orphaned_request_ids": verify_orphan_rids,
    }
    call_summary = {
        # Flat generation fields kept for backward compatibility with earlier manifest readers.
        **gen_counts,
        "accepted_row_edits": len(row_edit_rids),
        "orphaned_accepted_calls": len(orphan_rids),
        "orphaned_request_ids": orphan_rids,
        "generation": generation_summary,
        "verification": verification_summary,
    }
    out = {
        "enabled": enabled,
        "no_llm": bool(no_llm),
        "verify": verify,
        "base_tier": str(config_info.get("base_tier", "better")),
        "mode": "counts",
        "config": config_info,
        "counts": copy.deepcopy(counts_cfg),
        "ops": list(ops_pool),
        "seed": lseed,
        "per_n": per_n,
        "total_generated": len(rows_out),
        "total_generated_single": sum(1 for r in rows_out if r.get("complexity") == "single"),
        "total_generated_multi": sum(1 for r in rows_out if r.get("complexity") == "multi"),
        "base_rows_total": len(eligible_bases),
        "orphaned_accepted_calls": len(orphan_rids),
        "orphaned_request_ids": orphan_rids,
        "verify_orphaned_accepted_calls": len(verify_orphan_rids),
        "verify_orphaned_request_ids": verify_orphan_rids,
        "call_summary": call_summary,
        "note": "LLM single/multi perturbations in counts mode: eligible base rows follow "
                "llm_perturbation.base_tier ('better' = better when available else human, including English "
                "human/anchor rows; 'human' = human only; 'both' = human and better), n distinct LLM ops "
                "in canonical configured order (unordered op-subset combinations), n=1 single-edit schema and "
                "n>=2 sequential single-edit composition with mapped non-overlapping spans and replayable edits; "
                "MetaDocEval-inspired deterministic QC (per-op character Levenshtein threshold + edit-shape checks) "
                "and optional independent second-pass verifier (`verify`); label_status=llm_generated_pending_audit "
                "(requested LLM_OPS labels, NOT gold by construction). "
                "'all' attempts every (base, op-subset) once (A * C(len(ops), n) combinations, which can be "
                "enormous and costs one or more generation/verifier calls per step); numeric N samples distinct valid "
                "combinations seeded round-robin without replacement and stops at N accepted rows (honest "
                "shortfall/exhausted); 0 generates none; enabled=false or --no-llm generates no rows/calls. Accepted "
                "generation/verifier calls from rejected attempts or failed multi rows remain billed and are "
                "disclosed as orphaned accepted calls for both kinds.",
    }
    if strength_tiers_cfg is not None:
        out.pop("counts", None)
        out["mode"] = "strength_tiers"
        out["strength_tiers_config"] = copy.deepcopy(strength_tiers_cfg)
        out["strength_tiers"] = copy.deepcopy(strength_tiers_cfg)
        out["per_tier"] = per_tier or {}
        _pt_vals = [v for v in (per_tier or {}).values() if isinstance(v, dict)]
        out["total_requested"] = int(sum(int(v.get("requested", 0) or 0) for v in _pt_vals))
        out["total_shortfall"] = int(sum(int(v.get("shortfall", 0) or 0) for v in _pt_vals))
        out["attempts_total"] = int(sum(int(v.get("attempts_total", 0) or 0) for v in _pt_vals))
        out["verify_attempts_total"] = int(sum(int(v.get("verify_attempts_total", 0) or 0) for v in _pt_vals))
        out["note"] = (
            "LLM single/multi perturbations in strength_tiers mode: each tier {edits:[lo,hi], count:N} "
            "allocates its dataset-wide target count evenly across n in [lo,hi] (first remainder values "
            "ascending get +1); eligible base rows follow llm_perturbation.base_tier ('better' = better when "
            "available else human, including English human/anchor rows; 'human' = human only; 'both' = human "
            "and better). Each row with n edits runs the existing sequential single-edit generation/QC/optional "
            "verifier machinery (n=1 single-edit schema; n>=2 multi schema; edits already land in distinct "
            "sentences by construction via excluded edited-region logic); pending-audit llm_generated_pending_audit "
            "labels, never gold; no duplicate (base, op-subset) or candidate_text per base across tiers/n; "
            "honest shortfall/exhausted; rows carry perturbation_tier and provenance.selection='strength_tiers'."
        )
    return out


# ------------------------------------------------------------------------------------------------
# Pair sampling + triplets
# ------------------------------------------------------------------------------------------------


def all_ordered_pairs(langs: list[str]) -> list[tuple[str, str]]:
    return [(s, t) for s in langs for t in langs if s != t]


def sample_pairs(anchors: list[dict[str, Any]], langs: list[str], pairs_per_anchor: int, seed: int) -> list[dict[str, str]]:
    """Deterministic, balanced ordered-pair sampling (s != t) across anchors.

    Greedy: within an anchor prefer sources/targets not yet used in that anchor; globally prefer the
    pair that keeps per-language source and target usage counts balanced; ties are broken by a seeded
    shuffled pair priority and then by language order.
    """
    pairs = all_ordered_pairs(langs)
    rng = random.Random(f"{seed}:triplet_pair_sampling")
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    priority = {p: i for i, p in enumerate(shuffled)}
    remaining = set(pairs)
    src_counts: Counter = Counter()
    tgt_counts: Counter = Counter()
    pair_used: Counter = Counter()
    out: list[dict[str, str]] = []
    for a in anchors:
        aid = a["anchor_id"]
        a_src: set[str] = set()
        a_tgt: set[str] = set()
        chosen: list[tuple[str, str]] = []
        for _ in range(int(pairs_per_anchor)):
            pool = [p for p in pairs if p in remaining]
            if not pool:
                pool = pairs
            best = min(pool, key=lambda p: (
                0 if p[0] not in a_src else 1,
                0 if p[1] not in a_tgt else 1,
                src_counts[p[0]] + tgt_counts[p[1]],
                max(src_counts[p[0]], tgt_counts[p[1]]),
                abs(src_counts[p[0]] - tgt_counts[p[1]]),
                pair_used[p],
                priority[p],
            ))
            remaining.discard(best)
            chosen.append(best)
            a_src.add(best[0])
            a_tgt.add(best[1])
            src_counts[best[0]] += 1
            tgt_counts[best[1]] += 1
            pair_used[best] += 1
        for s, t in chosen:
            out.append({"anchor_id": aid, "source_lang": s, "target_lang": t})
    return out


def triplet_id_for(anchor_id: str, source_lang: str, target_lang: str, source_role: str, positive_tier: str,
                   negative_suffix: str) -> str:
    """Deterministic triplet id from anchor, s, t, source_role, positive_tier and the negative record suffix.

    ``negative_suffix`` is the last ``:``-separated component of the negative record id: ``neg_<op>`` for a
    single-error negative (same as the historical id format) or ``multi_<seq>_<op+op>`` for a multi-error one.
    """
    return f"{anchor_id}:{source_lang}>{target_lang}:{source_role}>{positive_tier}:{negative_suffix}"


def build_triplets(
    anchors: list[dict[str, Any]],
    langs: list[str],
    sampled_pairs: list[dict[str, str]],
    human_by_id: dict[str, dict[str, Any]],
    better_by_id: dict[str, dict[str, Any]],
    neg_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Emit triplets for the sampled pairs and return (triplets, pairs_meta, skipped_combos)."""
    trip_cfg = cfg["triplets"]
    negpp = int(trip_cfg["negatives_per_positive"])
    multi_negpp = int(trip_cfg.get("multi_negatives_per_positive", 0))
    rtt_negpp = int(trip_cfg.get("rtt_negatives_per_positive", 0))
    anchor_by_id = {a["anchor_id"]: a for a in anchors}
    better_by_id = {
        rid: row for rid, row in better_by_id.items() if is_eligible_better_row(row)
    }
    doc_index = {(a["anchor_id"], lg): a["docs"][lg] for a in anchors for lg in langs}
    neg_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in neg_rows:
        neg_by_key.setdefault((r["anchor_id"], r["lang"], r["base_tier"]), []).append(r)
    triplets: list[dict[str, Any]] = []
    pairs_meta: list[dict[str, Any]] = []
    skipped_combos: list[dict[str, Any]] = []
    for sp in sampled_pairs:
        aid, s, t = sp["anchor_id"], sp["source_lang"], sp["target_lang"]
        if s == t:
            raise ValueError(f"invalid sampled pair with s == t: {s!r}")
        a = anchor_by_id[aid]
        if s == ANCHOR_LANG:
            src_roles = ["anchor"]
            role_to_row = {"anchor": human_by_id[f"{aid}:{ANCHOR_LANG}:human"]}
        else:
            src_roles = [r for r in trip_cfg["source_roles"] if r == "human" or f"{aid}:{s}:better" in better_by_id]
            role_to_row = {
                r: (human_by_id[f"{aid}:{s}:human"] if r == "human" else better_by_id[f"{aid}:{s}:better"])
                for r in src_roles
            }
        if t == ANCHOR_LANG:
            pos_tiers = ["human"]
        else:
            pos_tiers = [tier for tier in trip_cfg["positive_tiers"] if tier == "human" or f"{aid}:{t}:better" in better_by_id]
        pos_row_for = {
            tier: (human_by_id[f"{aid}:{t}:human"] if tier == "human" else better_by_id[f"{aid}:{t}:better"])
            for tier in pos_tiers
        }
        combos_meta: list[dict[str, Any]] = []
        pair_n = 0
        for role in src_roles:
            src_row = role_to_row[role]
            for tier in pos_tiers:
                pos_row = pos_row_for[tier]
                combo_key = {"anchor_id": aid, "source_lang": s, "target_lang": t, "source_role": role, "positive_tier": tier}
                pool = sorted(neg_by_key.get((aid, t, tier), []), key=lambda r: r["record_id"])
                multi_pool = [r for r in pool if r.get("complexity") == "multi"]
                rtt_pool = [r for r in pool if r.get("complexity") == "rtt"]
                single_pool = [r for r in pool if r.get("complexity", "single") == "single"]
                quota_multi = min(multi_negpp, negpp)
                quota_rtt = min(rtt_negpp, max(0, negpp - quota_multi))
                quota_single = negpp - quota_multi - quota_rtt
                rng = random.Random(f"{seed}:triplet:{aid}:{s}:{t}:{role}:{tier}")
                # deterministic seeded shuffles of each pool (empty/no-quota shuffles consume no RNG,
                # so the rtt=0 multi+single path is byte-identical to the historical behavior)
                multi_shuffled = list(multi_pool)
                rng.shuffle(multi_shuffled)
                single_shuffled = list(single_pool)
                rng.shuffle(single_shuffled)
                rtt_shuffled = list(rtt_pool)
                if rtt_negpp > 0:
                    rng.shuffle(rtt_shuffled)
                else:
                    rtt_shuffled = []
                quotas = {"multi": quota_multi, "single": quota_single, "rtt": quota_rtt}
                shuffled_by = {"multi": multi_shuffled, "single": single_shuffled, "rtt": rtt_shuffled}
                selected_by: dict[str, list[dict[str, Any]]] = {
                    "multi": list(multi_shuffled[:quota_multi]),
                    "single": list(single_shuffled[:quota_single]),
                    "rtt": list(rtt_shuffled[:quota_rtt]),
                }
                consumed = {k: len(selected_by[k]) for k in ("multi", "single", "rtt")}
                fallback_counts = {
                    f"fallback_{donor}_for_{target}": 0
                    for target in ("multi", "single", "rtt")
                    for donor in ("single", "multi", "rtt") if donor != target
                }
                donor_priority = {
                    "multi": ["single", "rtt"],
                    "single": ["multi", "rtt"],
                    "rtt": ["single", "multi"],
                }
                # Generalized quota fill: fill each pool's deficit deterministically from the
                # other pools' remaining shuffled rows (single/multi fill each other first, then rtt).
                for target_pool in ("multi", "single", "rtt"):
                    deficit = quotas[target_pool] - len(selected_by[target_pool])
                    if deficit <= 0:
                        continue
                    for donor in donor_priority[target_pool]:
                        if deficit <= 0:
                            break
                        avail = len(shuffled_by[donor]) - consumed[donor]
                        if avail <= 0:
                            continue
                        take = min(deficit, avail)
                        selected_by[donor].extend(
                            shuffled_by[donor][consumed[donor]:consumed[donor] + take]
                        )
                        consumed[donor] += take
                        deficit -= take
                        fallback_counts[f"fallback_{donor}_for_{target_pool}"] += take
                chosen = [*selected_by["multi"], *selected_by["single"], *selected_by["rtt"]]
                quota_meta = {"multi": quota_multi, "single": quota_single, "rtt": quota_rtt}
                available_meta = {
                    "multi": len(multi_pool), "single": len(single_pool), "rtt": len(rtt_pool),
                }
                selected_meta = {k: len(selected_by[k]) for k in ("multi", "single", "rtt")}
                if len(chosen) < negpp:
                    skipped_combos.append({**combo_key, "reason": "insufficient_negative_pool", "available": len(pool), "required": negpp})
                    combos_meta.append({
                        **combo_key, "source_record_id": src_row["record_id"], "positive_record_id": pos_row["record_id"],
                        "negative_record_ids": [], "negative_complexities": [], "negative_error_counts": [],
                        "n_triplets": 0, "skipped": True,
                        "quota": quota_meta,
                        "available": available_meta,
                        "selected": {"multi": 0, "single": 0, "rtt": 0},
                        **fallback_counts,
                    })
                    continue
                for neg in chosen:
                    sdoc = doc_index[(aid, s)]
                    tdoc = doc_index[(aid, t)]
                    neg_scores = neg["annotations"].get("scores")
                    neg_suffix = neg["record_id"].rsplit(":", 1)[-1]
                    neg_kind = neg.get("candidate_kind")
                    neg_is_llm = neg_kind == "llm_perturbed"
                    neg_is_rtt = neg_kind == "rtt_perturbed"
                    triplet_row = {
                        "triplet_id": triplet_id_for(aid, s, t, role, tier, neg_suffix),
                        "anchor_id": aid, "topic": a["topic"],
                        "source_lang": s, "target_lang": t,
                        "source_role": role, "positive_tier": tier,
                        "source_record_id": src_row["record_id"],
                        "positive_record_id": pos_row["record_id"],
                        "negative_record_id": neg["record_id"],
                        "negative_op": neg["perturbation"],
                        "negative_ops": list(neg.get("perturbation_ops") or [neg["perturbation"]]),
                        "negative_complexity": neg.get("complexity", "single"),
                        "negative_group": neg.get("group") or candidate_group_for_kind(neg_kind),
                        "negative_injected_error_count": (
                            None if neg_is_rtt else int(neg.get("n_injected_errors", 1))
                        ),
                        "source_text": src_row["candidate_text"],
                        "positive_text": pos_row["candidate_text"],
                        "negative_text": neg["candidate_text"],
                        "source_doc_id": sdoc["doc_id"], "target_doc_id": tdoc["doc_id"],
                        "source_title": sdoc["title"], "target_title": tdoc["title"],
                        "source_url": sdoc["url"], "target_url": tdoc["url"],
                        "source_revision_id": sdoc["revision_id"], "target_revision_id": tdoc["revision_id"],
                        "schema_version": SCHEMA_VERSION,
                    }
                    neg_tier = neg.get("perturbation_tier")
                    if neg_is_llm:
                        llm_payload = {
                            "label_status": "llm_generated_pending_audit",
                            "pending_audit": True,
                            "errors": neg["annotations"]["errors"],
                            "scores": neg_scores,
                            "penalty_total": neg_scores["penalty_total"],
                            "error_count": neg_scores["error_count"],
                            "note": "LLM-generated negative (requested LLM_OPS labels mechanically validated, pending "
                                    "independent audit); NOT gold_by_construction. No gold_negative field.",
                        }
                        if neg_tier is not None:
                            llm_payload["perturbation_tier"] = neg_tier
                            triplet_row["perturbation_tier"] = neg_tier
                        triplet_row["llm_negative"] = llm_payload
                    elif neg_is_rtt:
                        rtt_blk_t = neg["annotations"].get("rtt") or {}
                        rtt_neg_payload = {
                            "label_status": RTT_LABEL_STATUS,
                            "errors": neg["annotations"]["errors"],
                            "scores": neg_scores,
                            "pivot": rtt_blk_t.get("pivot"),
                        }
                        if "rtt_type" in rtt_blk_t:
                            rtt_neg_payload.update({
                                "rtt_type": rtt_blk_t.get("rtt_type"),
                                "hops": rtt_blk_t.get("hops"),
                                "pivot_chain": list(rtt_blk_t.get("pivot_chain") or []),
                            })
                            triplet_row["rtt_type"] = rtt_blk_t.get("rtt_type")
                            triplet_row["hops"] = rtt_blk_t.get("hops")
                            triplet_row["pivot_chain"] = list(rtt_blk_t.get("pivot_chain") or [])
                        if "selection_plan_id" in rtt_blk_t or "segments" in rtt_blk_t:
                            rtt_neg_payload.update({
                                "density_tier": rtt_blk_t.get("density_tier"),
                                "selection_plan_id": rtt_blk_t.get("selection_plan_id"),
                                "segment_count": rtt_blk_t.get("segment_count"),
                            })
                            triplet_row["density_tier"] = rtt_blk_t.get("density_tier")
                            triplet_row["selection_plan_id"] = rtt_blk_t.get("selection_plan_id")
                            triplet_row["segment_count"] = rtt_blk_t.get("segment_count")
                        triplet_row["rtt_negative"] = rtt_neg_payload
                    else:
                        gold_payload = {
                            "penalty_total": neg_scores["penalty_total"],
                            "error_count": neg_scores["error_count"],
                            "errors": neg["annotations"]["errors"],
                            "scores": neg_scores,
                        }
                        if neg_tier is not None:
                            gold_payload["perturbation_tier"] = neg_tier
                            triplet_row["perturbation_tier"] = neg_tier
                        triplet_row["gold_negative"] = gold_payload
                    triplets.append(triplet_row)
                    pair_n += 1
                combos_meta.append({
                    **combo_key, "source_record_id": src_row["record_id"], "positive_record_id": pos_row["record_id"],
                    "negative_record_ids": [r["record_id"] for r in chosen],
                    "negative_complexities": [r.get("complexity", "single") for r in chosen],
                    "negative_error_counts": [r.get("n_injected_errors") for r in chosen],
                    "n_triplets": len(chosen),
                    "quota": quota_meta,
                    "available": available_meta,
                    "selected": selected_meta,
                    **fallback_counts,
                })
        pairs_meta.append({**sp, "source_roles": src_roles, "positive_tiers": pos_tiers, "combos": combos_meta, "n_triplets": pair_n})
    return triplets, pairs_meta, skipped_combos


def build_sampling_manifest(
    anchors: list[dict[str, Any]],
    langs: list[str],
    pairs_meta: list[dict[str, Any]],
    skipped_combos: list[dict[str, Any]],
    triplets: list[dict[str, Any]],
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    tcfg = cfg["triplets"]
    total_possible = len(langs) * (len(langs) - 1)
    src_counts = Counter(p["source_lang"] for p in pairs_meta)
    tgt_counts = Counter(p["target_lang"] for p in pairs_meta)
    fallbacks = Counter()
    for p in pairs_meta:
        for c in p["combos"]:
            fallbacks["single_filling_multi_quota"] += int(c.get("fallback_single_for_multi", 0))
            fallbacks["multi_filling_single_quota"] += int(c.get("fallback_multi_for_single", 0))
            fallbacks["rtt_filling_multi_quota"] += int(c.get("fallback_rtt_for_multi", 0))
            fallbacks["rtt_filling_single_quota"] += int(c.get("fallback_rtt_for_single", 0))
            fallbacks["single_filling_rtt_quota"] += int(c.get("fallback_single_for_rtt", 0))
            fallbacks["multi_filling_rtt_quota"] += int(c.get("fallback_multi_for_rtt", 0))
    typed_rtt_cfg = isinstance((cfg.get("rtt_perturbation") or {}).get("types"), dict)
    rtt_selection_cfg = isinstance((cfg.get("rtt_perturbation") or {}).get("selection"), dict)
    strength_cfg_active = is_strength_tiers_mode(cfg) or is_llm_strength_tiers_mode(cfg)
    pert_tier_counts = Counter(
        str(t.get("perturbation_tier")) for t in triplets if t.get("perturbation_tier") is not None
    )
    rtt_trip_type_counts = Counter(
        str(t.get("rtt_type")) for t in triplets if t.get("rtt_type") is not None
    )
    rtt_trip_hop_raw = Counter(
        str(t.get("hops")) for t in triplets if t.get("hops") is not None
    )
    rtt_trip_hop_counts = {
        k: rtt_trip_hop_raw[k] for k in sorted(rtt_trip_hop_raw, key=lambda x: int(x) if x.isdigit() else 0)
    }
    rtt_trip_density_counts = Counter(
        str(t.get("density_tier")) for t in triplets if t.get("density_tier") is not None
    )
    rtt_trip_seg_raw = Counter(
        str(t.get("segment_count")) for t in triplets if t.get("segment_count") is not None
    )
    rtt_trip_segment_counts = {
        k: rtt_trip_seg_raw[k] for k in sorted(rtt_trip_seg_raw, key=lambda x: int(x) if x.isdigit() else 0)
    }
    return {
        "seed": seed,
        "rule": "For each anchor, ordered pairs (s,t), s!=t, are sampled greedily: prefer source/target not yet used in "
                "that anchor, then globally balanced source/target counts, with a seeded shuffled tie-break "
                "(random.Random(f'{seed}:triplet_pair_sampling')). Per pair: source roles = ['anchor'] if s=='en' else "
                "configured source_roles filtered by availability; positive tiers = ['human'] if t=='en' else configured "
                "positive_tiers filtered by availability. Per (pair, source_role, positive_tier) combo, negatives of the "
                "target base tier (= positive tier) are split into single-, multi-error and RTT pools sorted by record_id "
                "and shuffled with random.Random(f'{seed}:triplet:{anchor}:{s}:{t}:{role}:{tier}'): up to "
                "multi_negatives_per_positive multi negatives, rtt_negatives_per_positive RTT negatives and the remainder "
                "single negatives are chosen first; if a pool is short the remaining pools fill the gap deterministically "
                "(recorded per combo and in quota_fallbacks); a combo is skipped only if the combined pools have fewer "
                "than negatives_per_positive rows.",
        "total_possible_pairs": total_possible,
        "pairs_per_anchor": int(tcfg["pairs_per_anchor"]),
        "negatives_per_positive": int(tcfg["negatives_per_positive"]),
        "multi_negatives_per_positive": int(tcfg.get("multi_negatives_per_positive", 0)),
        "rtt_negatives_per_positive": int(tcfg.get("rtt_negatives_per_positive", 0)),
        "source_roles_config": list(tcfg["source_roles"]),
        "positive_tiers_config": list(tcfg["positive_tiers"]),
        "negative_ops_config": list(tcfg["negative_ops"]),
        "multi_negative_ops_config": list(cfg["multi_perturbation"]["ops"]),
        "pairs": pairs_meta,
        "n_pairs_sampled": len(pairs_meta),
        "source_pair_counts": {lg: int(src_counts.get(lg, 0)) for lg in langs},
        "target_pair_counts": {lg: int(tgt_counts.get(lg, 0)) for lg in langs},
        "quota_fallbacks": {
            "single_filling_multi_quota": fallbacks.get("single_filling_multi_quota", 0),
            "multi_filling_single_quota": fallbacks.get("multi_filling_single_quota", 0),
            "rtt_filling_multi_quota": fallbacks.get("rtt_filling_multi_quota", 0),
            "rtt_filling_single_quota": fallbacks.get("rtt_filling_single_quota", 0),
            "single_filling_rtt_quota": fallbacks.get("single_filling_rtt_quota", 0),
            "multi_filling_rtt_quota": fallbacks.get("multi_filling_rtt_quota", 0),
        },
        "skipped_combos": skipped_combos,
        "counts": {
            "n_triplets": len(triplets),
            "by_source_role": dict(Counter(t["source_role"] for t in triplets)),
            "by_positive_tier": dict(Counter(t["positive_tier"] for t in triplets)),
            "by_negative_op": dict(Counter(t["negative_op"] for t in triplets)),
            "by_negative_complexity": dict(Counter(t.get("negative_complexity", "single") for t in triplets)),
            "by_negative_kind": dict(Counter(
                "llm_pending_audit" if isinstance(t.get("llm_negative"), dict)
                else ("rtt_pending_audit" if isinstance(t.get("rtt_negative"), dict) else "deterministic_gold")
                for t in triplets
            )),
            "llm_negative_triplets": sum(1 for t in triplets if isinstance(t.get("llm_negative"), dict)),
            "rtt_negative_triplets": sum(1 for t in triplets if isinstance(t.get("rtt_negative"), dict)),
            **({
                "by_rtt_type": dict(sorted(rtt_trip_type_counts.items())),
                "by_rtt_hops": rtt_trip_hop_counts,
            } if typed_rtt_cfg else {}),
            **({
                "by_rtt_density_tier": dict(sorted(rtt_trip_density_counts.items())),
                "by_rtt_segment_count": rtt_trip_segment_counts,
            } if rtt_selection_cfg else {}),
            **({
                "by_perturbation_tier": dict(sorted(pert_tier_counts.items())),
            } if strength_cfg_active else {}),
            "by_negative_error_count": {
                str(k): v for k, v in sorted(Counter(
                    t.get("negative_injected_error_count") for t in triplets
                    if isinstance(t.get("negative_injected_error_count"), int)
                    and not isinstance(t.get("negative_injected_error_count"), bool)
                ).items())
            },
            "by_source_lang": dict(Counter(t["source_lang"] for t in triplets)),
            "by_target_lang": dict(Counter(t["target_lang"] for t in triplets)),
            "by_pair": {f"{s}->{t}": n for (s, t), n in sorted(Counter((x["source_lang"], x["target_lang"]) for x in triplets).items())},
            "by_anchor": dict(Counter(t["anchor_id"] for t in triplets)),
            "by_direction": dict(Counter(
                "en->non_en" if x["source_lang"] == ANCHOR_LANG else ("non_en->en" if x["target_lang"] == ANCHOR_LANG else "non_en->non_en")
                for x in triplets
            )),
            "by_role_tier": {f"{r}|{tier}": n for (r, tier), n in sorted(Counter((x["source_role"], x["positive_tier"]) for x in triplets).items())},
        },
    }


def order_triplets_for_output(
    triplets: list[dict[str, Any]],
    pairs_meta: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Deterministic output order: anchor/pair sampling order, then role/tier config order, then neg order."""
    pair_order = {(p["anchor_id"], p["source_lang"], p["target_lang"]): i for i, p in enumerate(pairs_meta)}
    role_order = {"anchor": 0, **{r: i + 1 for i, r in enumerate(cfg["triplets"]["source_roles"])}}
    tier_order = {tier: i for i, tier in enumerate(cfg["triplets"]["positive_tiers"])}
    op_order = {op: i for i, op in enumerate(cfg["triplets"]["negative_ops"])}
    neg_rank: dict[str, int] = {}
    for p in pairs_meta:
        for c in p["combos"]:
            for i, nid in enumerate(c["negative_record_ids"]):
                neg_rank[nid] = i
    return sorted(triplets, key=lambda x: (
        pair_order.get((x["anchor_id"], x["source_lang"], x["target_lang"]), 9999),
        role_order.get(x["source_role"], 99),
        tier_order.get(x["positive_tier"], 99),
        neg_rank.get(x["negative_record_id"], 99),
        op_order.get(x["negative_op"], 99),
        x["triplet_id"],
    ))


# ------------------------------------------------------------------------------------------------
# Build orchestration
# ------------------------------------------------------------------------------------------------


def _make_backend_from_config(cfg: dict[str, Any], data_dir: Path, repo_root: Path, overrides: dict[str, Any] | None = None):
    llm_cfg = cfg["llm"]
    ov = overrides or {}
    backend_kind = str(ov.get("backend") or llm_cfg.get("backend") or "openai")
    if backend_kind in ("openai-batch", "batch"):
        raise ValueError("Batch API is not supported by the triplets pipeline (use sync 'openai' or 'replay')")
    ns = argparse.Namespace(
        backend=backend_kind,
        model=ov.get("model") or llm_cfg.get("model") or "gpt-6-luna",
        reasoning_effort=ov.get("reasoning_effort") or llm_cfg.get("reasoning_effort") or "low",
        replay_file=ov.get("replay_file") or llm_cfg.get("replay_file"),
        replay_provider=ov.get("replay_provider") or llm_cfg.get("replay_provider") or "replay",
        replay_model=ov.get("replay_model") or llm_cfg.get("replay_model") or "replay",
        perturb_max_output_tokens=1024,
        max_semantic_retries=(int(ov["max_semantic_retries"]) if ov.get("max_semantic_retries") is not None
                              else int(llm_cfg.get("max_semantic_retries", 2))),
        batch_poll_interval=10.0,
        batch_timeout=86400.0,
        batch_resume=None,
    )
    return make_backend(ns, data_dir / "cache" / "llm", repo_root)


def build_triplets_dataset(config_path: str | Path, *, overrides: dict[str, Any] | None = None) -> Path:
    t_start = time.time()
    overrides = overrides or {}
    repo_root = REPO_ROOT
    load_env(repo_root)
    cfg = load_triplets_config(config_path)
    if overrides.get("seed") is not None:
        cfg["seed"] = int(overrides["seed"])
    if overrides.get("titles"):
        cfg["acquisition"]["titles"] = [t.strip() for t in str(overrides["titles"]).split(",") if t.strip()]
        # an explicit --titles override disables automatic fallback substitution
        cfg["acquisition"]["fallback_titles"] = []
    if overrides.get("fetch_missing"):
        cfg["acquisition"]["fetch_missing"] = True
    if overrides.get("no_llm"):
        cfg["llm"]["no_llm"] = True
    data_dir = Path(overrides.get("data_dir") or (REPO_ROOT / "data"))
    seed = int(cfg["seed"])
    langs = list(cfg["languages"])
    name = cfg["name"]
    out_dir = (Path(overrides["out_dir"]) if overrides.get("out_dir") else
               (Path(cfg["output"]["out_dir"]) if (cfg.get("output") or {}).get("out_dir") else
                data_dir / "datasets" / name))
    no_llm = bool(overrides.get("no_llm")) or bool(cfg["llm"].get("no_llm"))
    concurrency = int(overrides.get("concurrency") or cfg["llm"].get("concurrency") or 4)
    if overrides.get("backend") in ("openai-batch", "batch"):
        raise ValueError("Batch API is not supported by the triplets pipeline (use sync 'openai' or 'replay')")

    progress_path = (
        Path(overrides["progress_path"]) if overrides.get("progress_path")
        else data_dir / "cache" / "v4_build_progress.jsonl"
    )
    progress = BuildProgress(
        progress_path, echo=True,
        tick_interval=float(overrides.get("progress_tick_seconds") or 10.0),
    )
    backend_kind_eff = str(overrides.get("backend") or cfg["llm"].get("backend") or "openai")
    model_eff = str(overrides.get("model") or cfg["llm"].get("model") or "gpt-6-luna")
    effort_eff = str(overrides.get("reasoning_effort") or cfg["llm"].get("reasoning_effort") or "low")
    build_key = compute_build_key(
        cfg, seed, backend=backend_kind_eff, model=model_eff,
        reasoning_effort=effort_eff, no_llm=no_llm,
    )
    ckpt_root = (
        Path(overrides["checkpoint_dir"]) if overrides.get("checkpoint_dir")
        else data_dir / "cache" / "v4_build"
    )
    ckpt_enabled = not bool(overrides.get("no_checkpoint"))
    progress.emit(
        "build", "start", message=f"{name}: languages={langs} seed={seed}",
        config=str(config_path), out_dir=str(out_dir), build_key=build_key,
        checkpoint_dir=str(ckpt_root / build_key), checkpoints_enabled=ckpt_enabled,
        backend=backend_kind_eff, model=model_eff, reasoning_effort=effort_eff,
        no_llm=no_llm, concurrency=concurrency,
    )
    print(f"[triplets] {name}: languages={langs} seed={seed} config={config_path}", flush=True)
    print(f"[progress] file={progress_path} build_key={build_key} checkpoint_dir={ckpt_root / build_key}", flush=True)
    # -- 1. acquisition ------------------------------------------------------------------------
    progress.emit("acquisition", "start", config=str(config_path))
    acq_res = wikipages.acquire_wikipedia_pages(cfg, data_dir, refresh=bool(overrides.get("refresh_pages")), quiet=False)
    anchors = acq_res["anchors"]
    print(f"[acquisition] selected {len(anchors)} anchors: " + ", ".join(f"{a['anchor_id']} ({a['topic']})" for a in anchors), flush=True)
    progress.emit("acquisition", "done", anchors=len(anchors), anchor_ids=[str(a["anchor_id"]) for a in anchors])

    # -- 2. reference candidates ---------------------------------------------------------------
    human_rows = build_human_rows(anchors)
    human_by_id = {r["record_id"]: r for r in human_rows}
    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    better_rows: list[dict[str, Any]] = []
    backend: Any
    if no_llm:
        backend = _NoLLMBackend()
        print("[llm] --no-llm set: skipping BETTER tier (no better rows; triplets use human positives/negatives only)", flush=True)
        progress.emit("better", "skipped", message="--no-llm set: skipping BETTER tier")
    else:
        backend = _make_backend_from_config(cfg, data_dir, repo_root, overrides)
        print(f"[llm] backend={backend.name} model={backend.model}" + (f" source={getattr(backend, 'source', None)}" if backend.name == "replay" else ""), flush=True)
        progress.emit("better", "start", docs=sum(1 for a in anchors for lg in langs if lg != ANCHOR_LANG),
                      backend=backend.name, model=backend.model)
        better_rows = run_triplet_improvements(
            backend, anchors, cfg,
            max_output_tokens=int(overrides.get("improve_max_output_tokens") or cfg["llm"].get("improve_max_output_tokens") or 8000),
            calls=calls, failures=failures, concurrency=concurrency,
        )
        accepted_better = sum(1 for r in better_rows if is_eligible_better_row(r))
        progress.emit("better", "done", accepted=accepted_better, rows=len(better_rows),
                      requests=len(calls), failures=len(failures))
    better_by_id = {r["record_id"]: r for r in better_rows if is_eligible_better_row(r)}

    # -- 3. deterministic negatives (legacy single+multi OR per-error counts) --------------------
    base_rows = _eligible_base_rows([*human_rows, *better_rows])
    base_deps = hash_payload(base_rows)
    det_ckpt = StageCheckpoint(
        ckpt_root, build_key, "deterministic", deps_hash=base_deps,
        progress=progress, enabled=ckpt_enabled,
    )
    pools_by_lang = _triplet_pools(anchors, langs, seed)
    if is_counts_mode(cfg):
        progress.emit("deterministic", "stage_start", mode="counts", base_rows=len(base_rows))
        neg_rows, negatives_info = build_counts_negative_rows(
            anchors, base_rows, langs, cfg, seed, pools_by_lang=pools_by_lang,
        )
        single_neg_rows = [r for r in neg_rows if r.get("complexity") == "single"]
        multi_neg_rows = [r for r in neg_rows if r.get("complexity") == "multi"]
        per_n = (negatives_info.get("multi_perturbation") or {}).get("per_n") or {}
        per_n_summary = ", ".join(
            f"n={n}: {st.get('generated')}/{st.get('value')} (shortfall {st.get('shortfall')}, exhausted={st.get('exhausted')})"
            for n, st in sorted(per_n.items(), key=lambda kv: int(kv[0]))
        )
        print(f"[negatives] {len(neg_rows)} perturbed rows = {len(single_neg_rows)} single + {len(multi_neg_rows)} multi "
              f"(base rows={len(base_rows)}; counts mode: {per_n_summary}; "
              f"ops={len(cfg['multi_perturbation']['ops'])})", flush=True)
    elif is_strength_tiers_mode(cfg):
        det_tiers = cfg["multi_perturbation"]["strength_tiers"]
        progress.emit(
            "deterministic", "stage_start", mode="strength_tiers", base_rows=len(base_rows),
            requested=sum(int(t["count"]) for t in det_tiers.values()),
            tiers={str(k): int(v["count"]) for k, v in det_tiers.items()},
            checkpoint_dir=str(det_ckpt.directory) if det_ckpt.directory else None,
            checkpointed=bool(det_ckpt.enabled),
        )
        neg_rows, negatives_info = build_strength_tier_negative_rows(
            anchors, base_rows, langs, cfg, seed, pools_by_lang=pools_by_lang,
            progress=progress, checkpoint=det_ckpt,
        )
        progress.emit(
            "deterministic", "stage_done", mode="strength_tiers",
            rows=len(neg_rows), requested=int(negatives_info.get("total_requested", 0)),
            shortfall=int(negatives_info.get("total_shortfall", 0)),
            attempts=int(negatives_info.get("attempts_total", 0)),
        )
        single_neg_rows = [r for r in neg_rows if r.get("complexity") == "single"]
        multi_neg_rows = [r for r in neg_rows if r.get("complexity") == "multi"]
        per_tier = negatives_info.get("per_tier") or {}
        tier_summary = ", ".join(
            f"{name}: {st.get('generated')}/{st.get('requested')} "
            f"(shortfall {st.get('shortfall')}, exhausted={st.get('exhausted')})"
            for name, st in sorted(per_tier.items())
        )
        print(f"[negatives] {len(neg_rows)} perturbed rows = {len(single_neg_rows)} single + {len(multi_neg_rows)} multi "
              f"(base rows={len(base_rows)}; strength_tiers: {tier_summary}; "
              f"ops={len(cfg['multi_perturbation']['ops'])})", flush=True)
    else:
        progress.emit("deterministic", "stage_start", mode="legacy", base_rows=len(base_rows))
        single_neg_rows, negatives_info = build_negative_rows(anchors, base_rows, langs, cfg, seed, pools_by_lang=pools_by_lang)
        multi_neg_rows, multi_info = build_multi_negative_rows(
            anchors, base_rows, langs, cfg, seed, pools_by_lang=pools_by_lang, existing_single_rows=single_neg_rows,
        )
        negatives_info["multi_perturbation"] = multi_info
        negatives_info["multi_pool_sizes"] = multi_info.get("pool_sizes", {})
        negatives_info["note"] = (
            "Deterministic perturbations with gold-by-construction MQM errors. Single-error negatives: every configured op "
            "per base row (ops that cannot apply are skipped and recorded in by_lang). Legacy multi-error negatives: seeded "
            "round-robin over base rows, k distinct ops per row (k in [min_errors, max_errors]) with unchanged-region span "
            "mapping and non-overlapping gold spans; requested/generated/shortfall/skips/distributions are in "
            "multi_perturbation. Positives (human/better) carry no gold MQM scores."
        )
        neg_rows = [*single_neg_rows, *multi_neg_rows]
        pool_min = min((v["min"] for lg in negatives_info["pool_sizes"].values() for v in lg.values()), default=0)
        print(f"[negatives] {len(neg_rows)} perturbed rows = {len(single_neg_rows)} single + {len(multi_neg_rows)} multi "
              f"(requested multi={multi_info.get('requested')}, shortfall={multi_info.get('shortfall')}; base rows={len(base_rows)}; "
              f"min single pool per base={pool_min}; ops={len(cfg['triplets']['negative_ops'])})", flush=True)
        progress.emit("deterministic", "stage_done", mode="legacy", rows=len(neg_rows))

    if "ne_swap_policy" in cfg["multi_perturbation"]:
        negatives_info["ne_swap_policy"] = cfg["multi_perturbation"]["ne_swap_policy"]
    if "text_policy" in cfg["multi_perturbation"]:
        negatives_info["text_policy"] = cfg["multi_perturbation"]["text_policy"]

    # -- 3b. LLM perturbations (optional counts mode; single + multi) ---------------------------
    det_neg_rows = list(neg_rows)
    llm_ckpt = StageCheckpoint(
        ckpt_root, build_key, "llm_strength",
        deps_hash=hash_payload({"base_rows": base_rows, "deterministic_rows": det_neg_rows}),
        progress=progress, enabled=ckpt_enabled,
    )
    llm_stage_active = bool(cfg["llm_perturbation"]["enabled"]) and not no_llm
    if llm_stage_active:
        progress.emit(
            "llm_strength", "stage_start", mode="strength_tiers" if is_llm_strength_tiers_mode(cfg) else "counts",
            base_rows=len(base_rows), deterministic_rows=len(det_neg_rows),
            checkpoint_dir=str(llm_ckpt.directory) if llm_ckpt.directory else None,
            checkpointed=bool(llm_ckpt.enabled),
        )
    llm_neg_rows, llm_info = build_llm_perturb_rows(
        None if no_llm else backend, anchors, base_rows, langs, cfg, seed,
        deterministic_neg_rows=neg_rows, calls=calls, failures=failures,
        concurrency=concurrency, no_llm=no_llm, max_output_tokens=1024,
        progress=progress, checkpoint=llm_ckpt,
    )
    if llm_stage_active:
        progress.emit(
            "llm_strength", "stage_done", rows=len(llm_neg_rows),
            single=int(llm_info.get("total_generated_single", 0)),
            multi=int(llm_info.get("total_generated_multi", 0)),
            orphaned_accepted_calls=int(llm_info.get("orphaned_accepted_calls", 0)),
            requests=len(calls), failures=len(failures),
        )
    negatives_info["llm_perturbation"] = llm_info
    if llm_neg_rows:
        neg_rows = [*neg_rows, *llm_neg_rows]
    if not cfg["llm_perturbation"]["enabled"]:
        print("[negatives] llm_perturbation disabled (enabled=false): 0 LLM perturbed rows, 0 llm_perturb calls", flush=True)
    elif no_llm:
        print("[negatives] llm_perturbation skipped (--no-llm): 0 LLM perturbed rows, 0 llm_perturb calls", flush=True)
    else:
        per_n_llm = llm_info.get("per_n") or {}
        llm_summary = ", ".join(
            f"n={n}: {st.get('generated')}/{st.get('value')} (shortfall {st.get('shortfall')}, exhausted={st.get('exhausted')})"
            for n, st in sorted(per_n_llm.items(), key=lambda kv: int(kv[0]))
        )
        print(f"[negatives] {len(llm_neg_rows)} LLM perturbed rows (pending audit) = "
              f"{llm_info.get('total_generated_single')} single + {llm_info.get('total_generated_multi')} multi "
              f"(base_tier={llm_info.get('base_tier')}, eligible_bases={llm_info.get('base_rows_total')}, "
              f"ops={len(cfg['llm_perturbation']['ops'])}; {llm_summary}; "
              f"orphaned accepted calls={llm_info.get('orphaned_accepted_calls')})", flush=True)

    # -- 3c. Round-trip-translation negatives (local Argos; NOT disabled by --no-llm) ---------
    rtt_started = time.time()
    rtt_cfg_norm = cfg["rtt_perturbation"]
    rtt_requested_hint: int | None = None
    if isinstance(rtt_cfg_norm.get("selection"), dict):
        rtt_requested_hint = rtt_typed_requested_per_doc(rtt_cfg_norm) * len(
            _eligible_rtt_bases(base_rows, str(rtt_cfg_norm.get("base_tier", "better")))
        )
    progress.emit(
        "rtt", "stage_start",
        requested=rtt_requested_hint,
        enabled=bool(cfg["rtt_perturbation"]["enabled"]),
        cache_dir=str(data_dir / "cache" / "rtt"),
    )
    rtt_neg_rows, rtt_info = build_rtt_rows(
        anchors, base_rows, langs, cfg, seed,
        deterministic_neg_rows=det_neg_rows, llm_neg_rows=llm_neg_rows,
        cache_dir=data_dir / "cache" / "rtt",
        argos_packages_dir=data_dir / "cache" / "argos" / "packages",
        progress=progress,
    )
    progress.emit(
        "rtt", "stage_done", rows=len(rtt_neg_rows),
        requested=int(rtt_info.get("total_requested", 0)),
        shortfall=int(rtt_info.get("total_shortfall", 0)),
        attempts=int(rtt_info.get("attempts_total", 0)),
        cache_hits=int((rtt_info.get("cache") or {}).get("hits", 0)),
        cache_misses=int((rtt_info.get("cache") or {}).get("misses", 0)),
        elapsed_sec=round(time.time() - rtt_started, 1),
    )
    negatives_info["rtt_perturbation"] = rtt_info
    if rtt_neg_rows:
        neg_rows = [*neg_rows, *rtt_neg_rows]
    if not cfg["rtt_perturbation"]["enabled"]:
        print("[negatives] rtt_perturbation disabled (enabled=false): 0 RTT rows", flush=True)
    elif int(rtt_info.get("total_requested", 0)) == 0:
        print("[negatives] rtt_perturbation count=0: 0 RTT rows", flush=True)
    else:
        rtt_cache = rtt_info.get("cache") or {}
        rtt_typed_extra = ""
        if "types" in cfg["rtt_perturbation"]:
            rtt_typed_extra = (
                f", by_type={rtt_info.get('by_type')}, by_hops={rtt_info.get('by_hops')}, "
                f"max_attempts_per_row={rtt_info.get('max_attempts_per_row')}"
            )
        if isinstance(cfg["rtt_perturbation"].get("selection"), dict):
            rtt_typed_extra += (
                f", plans_per_doc={rtt_info.get('plans_per_doc')}, "
                f"by_density_tier={rtt_info.get('by_density_tier')}, "
                f"by_segment_count={rtt_info.get('by_segment_count')}"
            )
        print(
            f"[negatives] {len(rtt_neg_rows)} RTT perturbed rows (pending audit) = "
            f"{rtt_info.get('total_generated')}/{rtt_info.get('total_requested')} requested "
            f"(shortfall {rtt_info.get('total_shortfall')}, base_tier={rtt_info.get('base_tier')}, "
            f"attempts={rtt_info.get('attempts_total')}, "
            f"cache hits/misses={rtt_cache.get('hits')}/{rtt_cache.get('misses')}, "
            f"models={len(rtt_info.get('model_versions') or {})}{rtt_typed_extra})",
            flush=True,
        )

    # -- 4. sample pairs + triplets ------------------------------------------------------------
    progress.emit("sampling", "start", base_rows=len(base_rows), negative_rows=len(neg_rows))
    sampled_pairs = sample_pairs(anchors, langs, int(cfg["triplets"]["pairs_per_anchor"]), seed)
    triplets, pairs_meta, skipped_combos = build_triplets(
        anchors, langs, sampled_pairs, human_by_id, better_by_id, neg_rows, cfg, seed,
    )
    triplets = order_triplets_for_output(triplets, pairs_meta, cfg)
    sampling_info = build_sampling_manifest(anchors, langs, pairs_meta, skipped_combos, triplets, cfg, seed)
    print(f"[sampling] {len(sampled_pairs)} pairs sampled -> {len(triplets)} triplets (skipped combos={len(skipped_combos)})", flush=True)
    progress.emit("sampling", "done", sampled_pairs=len(sampled_pairs), triplets=len(triplets),
                  skipped_combos=len(skipped_combos))

    # -- 5. order candidates -------------------------------------------------------------------
    lang_order = {lg: i for i, lg in enumerate(langs)}
    anchor_order = {a["anchor_id"]: i for i, a in enumerate(anchors)}
    op_order = {op: i for i, op in enumerate(cfg["triplets"]["negative_ops"])}
    tier_order = {"human": 0, "better": 1}
    complexity_order = {"single": 0, "multi": 1, "rtt": 2}

    def cand_sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            anchor_order.get(r.get("anchor_id"), 9999),
            lang_order.get(r.get("lang"), 99),
            KIND_ORDER.get(r.get("candidate_kind"), 99),
            tier_order.get(r.get("base_tier"), 9)
            if r.get("candidate_kind") in ("perturbed", "llm_perturbed", "rtt_perturbed") else 0,
            complexity_order.get(r.get("complexity"), 0),
            op_order.get(r.get("perturbation"), 99),
            str(r.get("record_id") or ""),
        )

    all_rows = sorted([*human_rows, *better_rows, *neg_rows], key=cand_sort_key)

    # -- 6. write outputs (staged, atomic) -----------------------------------------------------
    progress.emit("write", "start", rows=len(all_rows), triplets=len(triplets), out_dir=str(out_dir))
    final_out_dir = out_dir
    final_out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{final_out_dir.name}.staging-", dir=str(final_out_dir.parent)))
    try:
        usage, manifest = _write_triplet_outputs(
            stage, final_out_dir, cfg=cfg, cfg_path=str(config_path), anchors=anchors, acq_res=acq_res,
            human_rows=human_rows, better_rows=better_rows, neg_rows=neg_rows, rows=all_rows,
            triplets=triplets, sampling_info=sampling_info, negatives_info=negatives_info,
            calls=calls, failures=failures, backend=backend, seed=seed, data_dir=data_dir, no_llm=no_llm,
            overrides=overrides, concurrency=concurrency, t_start=t_start,
        )
        _finalize_staging(stage, final_out_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    print(f"[done] {final_out_dir} | anchors={len(anchors)} docs={len(anchors) * len(langs)} rows={len(all_rows)} "
          f"triplets={len(triplets)} | backend={backend.name} | cost_usd={usage['summary']['cost_usd']} | elapsed={time.time() - t_start:.1f}s", flush=True)
    progress.emit(
        "build", "done", out_dir=str(final_out_dir), anchors=len(anchors),
        docs=len(anchors) * len(langs), rows=len(all_rows), triplets=len(triplets),
        backend=backend.name, cost_usd=usage["summary"]["cost_usd"],
        elapsed_sec=round(time.time() - t_start, 1),
    )
    progress.close()
    return final_out_dir


def _usage_summary(calls: list[dict[str, Any]], failures: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind_u: dict[str, dict[str, Any]] = {}

    def _kd(kind: str) -> dict[str, Any]:
        return by_kind_u.setdefault(kind, {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0, "input_tokens": 0,
                                           "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0,
                                           "reasoning_tokens": 0, "total_tokens": 0, "cost_usd": 0.0})

    unpriced_calls = 0
    for c in calls:
        kd = _kd(c.get("kind") or "?")
        kd["requests"] += 1
        st = c.get("status")
        if st == "accepted":
            kd["accepted"] += 1
        elif st == "skipped":
            kd["skipped"] += 1
        elif st == "rejected":
            kd["rejected"] += 1
        u = c.get("usage") or {}
        for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
            kd[key] += int(u.get(key, 0) or 0)
        if c.get("cost_usd") is None and any(int(u.get(k, 0) or 0) for k in ("input_tokens", "output_tokens", "total_tokens")):
            unpriced_calls += 1
        kd["cost_usd"] = round(kd["cost_usd"] + float(c.get("cost_usd") or 0.0), 8)
    for f in failures:
        if f.get("request_id") is None:
            kd = _kd(f.get("kind") or "?")
            kd["requests"] += 1
            kd["skipped"] += 1
    return {
        "requests": sum(v["requests"] for v in by_kind_u.values()),
        "accepted": sum(v["accepted"] for v in by_kind_u.values()),
        "skipped": sum(v["skipped"] for v in by_kind_u.values()),
        "rejected": sum(v["rejected"] for v in by_kind_u.values()),
        "cached_hits": sum(1 for c in calls if c.get("cached")),
        "input_tokens": sum(int((c.get("usage") or {}).get("input_tokens", 0) or 0) for c in calls),
        "cached_input_tokens": sum(int((c.get("usage") or {}).get("cached_input_tokens", 0) or 0) for c in calls),
        "cache_write_tokens": sum(int((c.get("usage") or {}).get("cache_write_tokens", 0) or 0) for c in calls),
        "output_tokens": sum(int((c.get("usage") or {}).get("output_tokens", 0) or 0) for c in calls),
        "reasoning_tokens": sum(int((c.get("usage") or {}).get("reasoning_tokens", 0) or 0) for c in calls),
        "total_tokens": sum(int((c.get("usage") or {}).get("total_tokens", 0) or 0) for c in calls),
        "cost_usd": round(sum(float(c.get("cost_usd") or 0.0) for c in calls), 8),
        "cost_complete": unpriced_calls == 0,
        "unpriced_calls": unpriced_calls,
        "batch_requests": sum(1 for c in calls if c.get("batch")),
        "by_kind": by_kind_u,
    }


def _anchor_public(a: dict[str, Any]) -> dict[str, Any]:
    docs_public = {}
    for lang in a["languages"]:
        d = a["docs"][lang]
        docs_public[lang] = {
            "doc_id": d["doc_id"], "title": d["title"], "url": d["url"],
            "revision_id": d["revision_id"], "timestamp": d["timestamp"],
            "word_count": d["stats"]["words"], "chars": d["stats"]["chars"],
            "is_anchor_lang": d["is_anchor_lang"],
        }
    return {
        "anchor_id": a["anchor_id"], "anchor_lang": ANCHOR_LANG, "source_title": a["source_title"],
        "topic": a["topic"], "languages": list(a["languages"]),
        "missing_languages": list(a.get("missing_languages") or []), "docs": docs_public,
    }


def _document_public(a: dict[str, Any], lang: str) -> dict[str, Any]:
    d = a["docs"][lang]
    return {
        "doc_id": d["doc_id"], "anchor_id": a["anchor_id"], "lang": lang, "source_title": a["source_title"],
        "topic": a["topic"], "title": d["title"], "url": d["url"], "revision_id": d["revision_id"],
        "timestamp": d["timestamp"], "retrieved_at": d.get("retrieved_at"), "pageid": d.get("pageid"),
        "text": d["text"], "stats": dict(d["stats"]), "is_anchor_lang": bool(d["is_anchor_lang"]),
        "schema_version": SCHEMA_VERSION,
    }


def _triplets_reproduce_args(cfg: dict[str, Any], cfg_path: str, overrides: dict[str, Any], *, backend_kind: str,
                             replay: bool) -> str:
    parts = [f'--config "{cfg_path}"']
    if overrides.get("out_dir"):
        parts.append(f'--out-dir "{overrides["out_dir"]}"')
    if overrides.get("data_dir"):
        parts.append(f'--data-dir "{overrides["data_dir"]}"')
    if overrides.get("no_llm"):
        parts.append("--no-llm")
    if overrides.get("seed") is not None and int(overrides["seed"]) != int(cfg.get("seed", 13)):
        parts.append(f"--seed {overrides['seed']}")
    if overrides.get("titles"):
        parts.append(f'--titles "{overrides["titles"]}"')
    if overrides.get("fetch_missing"):
        parts.append("--fetch-missing")
    if overrides.get("refresh_pages"):
        parts.append("--refresh-pages")
    if replay:
        rf = overrides.get("replay_file") or cfg["llm"].get("replay_file")
        if rf:
            parts.append(f'--backend replay --replay-file "{rf}" --replay-provider {overrides.get("replay_provider") or cfg["llm"].get("replay_provider") or "replay"} '
                         f'--replay-model {overrides.get("replay_model") or cfg["llm"].get("replay_model") or "replay"}')
        else:
            parts.append("--backend replay --replay-file <fixture.jsonl>")
    else:
        b = backend_kind or "openai"
        model = overrides.get("model") or cfg["llm"].get("model") or "gpt-6-luna"
        effort = overrides.get("reasoning_effort") or cfg["llm"].get("reasoning_effort") or "low"
        parts.append(f"--backend {b} --model {model} --reasoning-effort {effort}")
    return " ".join(parts)


def _write_triplet_outputs(
    out_dir: Path, final_out_dir: Path, *, cfg: dict[str, Any], cfg_path: str,
    anchors: list[dict[str, Any]], acq_res: dict[str, Any],
    human_rows: list[dict[str, Any]], better_rows: list[dict[str, Any]], neg_rows: list[dict[str, Any]],
    rows: list[dict[str, Any]], triplets: list[dict[str, Any]], sampling_info: dict[str, Any],
    negatives_info: dict[str, Any], calls: list[dict[str, Any]], failures: list[dict[str, Any]],
    backend: Any, seed: int, data_dir: Path, no_llm: bool, overrides: dict[str, Any], concurrency: int,
    t_start: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    langs = list(cfg["languages"])
    docs_out = [_document_public(a, lg) for a in anchors for lg in langs]
    anchors_public = [_anchor_public(a) for a in anchors]

    # ---- canonical candidate groups / per-document group counts / subsets --------------------
    doc_group_ids: dict[str, dict[str, list[str]]] = {
        str(d["doc_id"]): {g: [] for g in CANDIDATE_GROUPS} for d in docs_out
    }
    group_counts = {g: 0 for g in CANDIDATE_GROUPS}
    for r in rows:
        g = r.get("group") or candidate_group_for_kind(r.get("candidate_kind"))
        if g not in CANDIDATE_GROUPS:
            continue
        group_counts[g] += 1
        did = str(r.get("doc_id"))
        if did in doc_group_ids:
            doc_group_ids[did][g].append(str(r.get("record_id")))
    for d in docs_out:
        ids = doc_group_ids[str(d["doc_id"])]
        d["group_counts"] = {g: len(ids[g]) for g in CANDIDATE_GROUPS}
    per_doc_counts = {
        g: [int(d["group_counts"].get(g, 0)) for d in docs_out] for g in CANDIDATE_GROUPS
    }

    def _count_stats(vals: list[int]) -> dict[str, Any]:
        ss = sorted(int(v) for v in vals)
        if not ss:
            return {"min": 0, "median": 0, "max": 0, "total": 0, "mean": 0.0, "docs": 0}
        return {
            "min": ss[0], "median": ss[len(ss) // 2], "max": ss[-1], "total": sum(ss),
            "mean": round(sum(ss) / len(ss), 4), "docs": len(ss),
        }

    (out_dir / SUBSET_DIR).mkdir(parents=True, exist_ok=True)

    def _write_jsonl(fname: str, items: list[dict[str, Any]]) -> None:
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    subset_files_written: dict[str, str] = {}
    for g in CANDIDATE_GROUPS:
        g_rows = [r for r in rows if r.get("group") == g]
        if g_rows:
            rel = subset_path_for_group(g)
            _write_jsonl(rel, g_rows)
            subset_files_written[g] = rel
    doc_groups_rows: list[dict[str, Any]] = []
    for d in docs_out:
        ids = doc_group_ids[str(d["doc_id"])]
        rec = dict(d)
        rec["group_counts"] = {g: len(ids[g]) for g in CANDIDATE_GROUPS}
        rec["group_record_ids"] = {g: list(ids[g]) for g in CANDIDATE_GROUPS}
        doc_groups_rows.append(rec)
    _write_jsonl(DOCUMENT_GROUPS_FILE, doc_groups_rows)

    _write_jsonl("documents.jsonl", docs_out)
    _write_jsonl("anchors.jsonl", anchors_public)
    _write_jsonl("candidates.jsonl", rows)
    _write_jsonl("triplets.jsonl", triplets)

    summary_usage = _usage_summary(calls, failures)
    usage = {"summary": summary_usage, "calls": calls, "failures": failures}
    (out_dir / "usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_jsonl("failures.jsonl", failures)

    # manifest blocks
    pages_block = []
    for a in anchors:
        lang_info = {}
        for lg in langs:
            d = a["docs"][lg]
            lang_info[lg] = {
                "doc_id": d["doc_id"], "title": d["title"], "url": d["url"], "revision_id": d["revision_id"],
                "timestamp": d["timestamp"], "retrieved_at": d.get("retrieved_at"), "pageid": d.get("pageid"),
                "words": d["stats"]["words"], "chars": d["stats"]["chars"],
            }
        pages_block.append({"anchor_id": a["anchor_id"], "source_title": a["source_title"], "topic": a["topic"], "languages": lang_info})
    retrieved = sorted({d["retrieved_at"] for a in anchors for d in a["docs"].values() if d.get("retrieved_at")})
    revision_timestamps = sorted({str(d["timestamp"]) for a in anchors for d in a["docs"].values() if d.get("timestamp")})
    fetched_at = acq_res.get("fetched_at") or utc_now_iso()
    acquisition_block = {
        "source": "wikipedia_pages",
        "requested_titles": acq_res.get("requested_titles") or [],
        "selected_titles": acq_res.get("selected_titles") or [a["source_title"] for a in anchors],
        "titles": [a["source_title"] for a in anchors],
        "topics": acq_res.get("topics") or {},
        "fallback_titles": list(cfg["acquisition"].get("fallback_titles") or []),
        "substitutions": acq_res.get("substitutions") or [],
        "rejected": acq_res.get("rejected") or [],
        "pages": pages_block,
        "revisions": {a["anchor_id"]: {lg: a["docs"][lg]["revision_id"] for lg in langs} for a in anchors},
        "revision_timestamps": {"min": revision_timestamps[0] if revision_timestamps else None,
                                "max": revision_timestamps[-1] if revision_timestamps else None},
        "retrieved_at": {"min": retrieved[0] if retrieved else None, "max": retrieved[-1] if retrieved else None},
        "fetched_at": fetched_at,
        "snapshot": fetched_at[:10],
        "raw_cache_dir": acq_res.get("raw_dir"),
        "fetch_stats": acq_res.get("stats") or {},
        "min_words": cfg["acquisition"]["min_words"],
        "max_words": cfg["acquisition"]["max_words"],
        "min_interval_sec": cfg["acquisition"]["min_interval_sec"],
        "human_translation_source": "Current Wikipedia article revisions fetched via the MediaWiki API "
                                    "(prop=langlinks on en.wikipedia.org; prop=extracts|revisions&explaintext=1 on each "
                                    "language wiki), plain-text extracts. These are human Wikipedia translations, NOT CX "
                                    "raw-MT/post-edited pairs.",
        "endpoint": wikipages.API_TEMPLATE,
        "license": "CC BY-SA 4.0",
    }

    by_kind = dict(Counter(r.get("candidate_kind") for r in rows))
    by_status = dict(Counter((r.get("annotations") or {}).get("label_status", "?") for r in rows))
    by_lang = dict(Counter(r.get("lang") for r in rows))
    by_anchor = dict(Counter(r.get("anchor_id") for r in rows))
    pert_rows_all = [r for r in rows if r.get("candidate_kind") == "perturbed"]
    llm_rows_all = [r for r in rows if r.get("candidate_kind") == "llm_perturbed"]
    rtt_rows_all = [r for r in rows if r.get("candidate_kind") == "rtt_perturbed"]
    neg_rows_all = [*pert_rows_all, *llm_rows_all, *rtt_rows_all]
    by_base_tier = dict(Counter(r.get("base_tier") for r in pert_rows_all))
    by_base_tier_llm = dict(Counter(r.get("base_tier") for r in llm_rows_all))
    by_base_tier_rtt = dict(Counter(r.get("base_tier") for r in rtt_rows_all))
    rtt_typed_cfg = "types" in (cfg.get("rtt_perturbation") or {})
    rtt_selection_cfg = isinstance((cfg.get("rtt_perturbation") or {}).get("selection"), dict)
    rule_strength_cfg = is_strength_tiers_mode(cfg)
    llm_strength_cfg = is_llm_strength_tiers_mode(cfg)
    by_rule_strength_tier = {
        str(k): v for k, v in sorted(Counter(
            str(r.get("perturbation_tier")) for r in pert_rows_all if r.get("perturbation_tier") is not None
        ).items())
    }
    by_llm_strength_tier = {
        str(k): v for k, v in sorted(Counter(
            str(r.get("perturbation_tier")) for r in llm_rows_all if r.get("perturbation_tier") is not None
        ).items())
    }
    by_perturbation_tier = {
        str(k): v for k, v in sorted(Counter(
            str(r.get("perturbation_tier")) for r in neg_rows_all if r.get("perturbation_tier") is not None
        ).items())
    }
    by_rtt_type = {
        str(k): v for k, v in sorted(Counter(
            str(((r.get("annotations") or {}).get("rtt") or {}).get("rtt_type"))
            for r in rtt_rows_all
            if "rtt_type" in ((r.get("annotations") or {}).get("rtt") or {})
        ).items())
    } if rtt_typed_cfg else {}
    by_rtt_hops = {
        str(k): v for k, v in sorted(Counter(
            str(((r.get("annotations") or {}).get("rtt") or {}).get("hops"))
            for r in rtt_rows_all
            if "hops" in ((r.get("annotations") or {}).get("rtt") or {})
        ).items(), key=lambda kv: int(kv[0]))
    } if rtt_typed_cfg else {}
    by_rtt_density_tier = {
        str(k): v for k, v in sorted(Counter(
            str(((r.get("annotations") or {}).get("rtt") or {}).get("density_tier"))
            for r in rtt_rows_all
            if "density_tier" in ((r.get("annotations") or {}).get("rtt") or {})
        ).items())
    } if rtt_selection_cfg else {}
    by_rtt_segment_count = {
        str(k): v for k, v in sorted(Counter(
            str(((r.get("annotations") or {}).get("rtt") or {}).get("segment_count"))
            for r in rtt_rows_all
            if "segment_count" in ((r.get("annotations") or {}).get("rtt") or {})
        ).items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0)
    } if rtt_selection_cfg else {}
    by_base_tier_neg = dict(Counter(r.get("base_tier") for r in neg_rows_all))
    by_perturbation = dict(Counter(r.get("perturbation") for r in neg_rows_all))
    by_complexity = dict(Counter(r.get("complexity", "single") for r in neg_rows_all))
    by_error_count = {
        str(k): v for k, v in sorted(Counter(
            int(r["n_injected_errors"]) for r in neg_rows_all
            if isinstance(r.get("n_injected_errors"), int) and not isinstance(r.get("n_injected_errors"), bool)
        ).items())
    }
    trip_complexity = dict(Counter(t.get("negative_complexity", "single") for t in triplets))
    trip_neg_error_count = {
        str(k): v for k, v in sorted(Counter(
            int(t["negative_injected_error_count"]) for t in triplets
            if isinstance(t.get("negative_injected_error_count"), int)
            and not isinstance(t.get("negative_injected_error_count"), bool)
        ).items())
    }
    trip_neg_kind = dict(Counter(
        "llm_pending_audit" if isinstance(t.get("llm_negative"), dict)
        else ("rtt_pending_audit" if isinstance(t.get("rtt_negative"), dict) else "deterministic_gold")
        for t in triplets
    ))
    trip_neg_group = dict(Counter(t.get("negative_group") for t in triplets))
    by_negative_family = dict(Counter(r.get("negative_family") for r in rows if r.get("negative_family")))
    groups_block = {
        "order": list(CANDIDATE_GROUPS),
        "definitions": copy.deepcopy(GROUP_DEFINITIONS),
        "counts": {g: int(group_counts.get(g, 0)) for g in CANDIDATE_GROUPS},
        "docs_with_items": {g: sum(1 for c in per_doc_counts[g] if c > 0) for g in CANDIDATE_GROUPS},
        "per_doc_count_stats": {g: _count_stats(per_doc_counts[g]) for g in CANDIDATE_GROUPS},
        "subset_files": dict(subset_files_written),
        "document_groups_file": DOCUMENT_GROUPS_FILE,
        "empty_groups": [g for g in CANDIDATE_GROUPS if int(group_counts.get(g, 0)) == 0],
        "note": "Each non-empty group is a Hugging Face subset file (subsets/<group>.jsonl) and an exact "
                "deterministic-order partition of candidates.jsonl. subsets/document_groups.jsonl has one row per "
                "document with group_counts and group_record_ids. better excludes English (0 rows per English doc); "
                "English documents can have negative_llm and negative_rtt items from perturbations of their "
                "human/anchor base rows. negative_rtt is the local Argos round-trip-translation negative group "
                "(pending audit; no typed gold labels).",
    }
    llm_triplet_count = sum(1 for t in triplets if isinstance(t.get("llm_negative"), dict))
    rtt_triplet_count = sum(1 for t in triplets if isinstance(t.get("rtt_negative"), dict))
    llm_perturb_calls = [c for c in calls if c.get("kind") == "llm_perturb"]
    llm_perturb_verify_calls = [c for c in calls if c.get("kind") == "llm_perturb_verify"]
    llm_block_info = negatives_info.get("llm_perturbation") or {}
    llm_orphan_count = int(llm_block_info.get("orphaned_accepted_calls", 0) or 0)
    llm_verify_orphan_count = int(llm_block_info.get("verify_orphaned_accepted_calls", 0) or 0)
    trip_src = dict(Counter(t["source_lang"] for t in triplets))
    trip_tgt = dict(Counter(t["target_lang"] for t in triplets))
    trip_role = dict(Counter(t["source_role"] for t in triplets))
    trip_tier = dict(Counter(t["positive_tier"] for t in triplets))
    trip_op = dict(Counter(t["negative_op"] for t in triplets))
    trip_pair = {f"{s}->{t}": n for (s, t), n in sorted(Counter((x["source_lang"], x["target_lang"]) for x in triplets).items())}
    trip_dir = dict(Counter(
        "en->non_en" if x["source_lang"] == ANCHOR_LANG else ("non_en->en" if x["target_lang"] == ANCHOR_LANG else "non_en->non_en")
        for x in triplets
    ))
    expected_better = sum(1 for a in anchors for lg in langs if lg != ANCHOR_LANG)
    better_accepted_by_lang = dict(Counter(r["lang"] for r in better_rows))
    better_rejected = [f for f in failures if f.get("kind") == "improve" and f.get("status") == "rejected"]
    better_rejected_by_lang = dict(Counter(f.get("lang") or str(f.get("doc_id") or "").rsplit(":", 1)[-1] for f in better_rejected))
    better_noop_rejected = [
        f for f in better_rejected
        if f.get("reason") == NO_OP_BETTER_REASON
        or f.get("no_op_better") is True
        or _problems_indicate_noop_better(f.get("problems"))
    ]
    better_noop_rejected_by_lang = dict(Counter(
        f.get("lang") or str(f.get("doc_id") or "").rsplit(":", 1)[-1]
        for f in better_noop_rejected
    ))
    exclude_noop_better_policy = bool(cfg["triplets"].get("exclude_noop_better", True))

    backend_name = backend.name if backend is not None else "none"
    provider_labels = sorted({str(c.get("provider") or "") for c in calls if c.get("provider")})
    model_labels = sorted({str(c.get("model") or "") for c in calls if c.get("model")})
    replay_source = getattr(backend, "source", None) if backend is not None and backend.name == "replay" else None
    llm_cfg = cfg["llm"]
    llm_block = {
        "backend": backend_name, "model": backend.model if backend is not None else "none",
        "provider": provider_labels[0] if len(provider_labels) == 1 else (provider_labels or None),
        "models_in_rows": model_labels, "replay_source": replay_source, "price_table_date": PRICE_TABLE_DATE,
        "requests": summary_usage["requests"], "accepted": summary_usage["accepted"], "skipped": summary_usage["skipped"],
        "rejected": summary_usage["rejected"], "cached_hits": summary_usage["cached_hits"],
        "input_tokens": summary_usage["input_tokens"], "cached_input_tokens": summary_usage["cached_input_tokens"],
        "cache_write_tokens": summary_usage["cache_write_tokens"], "output_tokens": summary_usage["output_tokens"],
        "reasoning_tokens": summary_usage["reasoning_tokens"], "total_tokens": summary_usage["total_tokens"],
        "cost_usd": summary_usage["cost_usd"], "cost_complete": summary_usage["cost_complete"],
        "unpriced_calls": summary_usage["unpriced_calls"], "batch": False, "batch_ids": [],
        "batch_requests": summary_usage["batch_requests"],
        "cost_basis": "standard sync Chat Completions (no Batch API; cache writes 1.25x input)",
        "anchor_improvement_only": True, "no_better_for_anchor_lang": True,
        "expected_better_docs": expected_better,
        "stages": ["improve"]
        + (["llm_perturb"] if cfg["llm_perturbation"]["enabled"] and not no_llm else [])
        + (["llm_perturb_verify"] if (
            cfg["llm_perturbation"]["enabled"] and not no_llm and cfg["llm_perturbation"].get("verify", True)
        ) else []),
        "llm_perturb_requests": len(llm_perturb_calls),
        "llm_perturb_orphaned_accepted_calls": llm_orphan_count,
        "llm_perturb_verify_requests": len(llm_perturb_verify_calls),
        "llm_perturb_verify_orphaned_accepted_calls": llm_verify_orphan_count,
    }
    config_block = {
        "backend": backend_name, "model": backend.model if backend is not None else "none",
        "reasoning_effort": (overrides.get("reasoning_effort") or llm_cfg.get("reasoning_effort")) if backend_name == "openai" else None,
        "no_llm": bool(no_llm), "concurrency": concurrency,
        "source_roles": list(cfg["triplets"]["source_roles"]), "positive_tiers": list(cfg["triplets"]["positive_tiers"]),
        "exclude_noop_better": exclude_noop_better_policy,
        "pairs_per_anchor": int(cfg["triplets"]["pairs_per_anchor"]),
        "negatives_per_positive": int(cfg["triplets"]["negatives_per_positive"]),
        "multi_negatives_per_positive": int(cfg["triplets"].get("multi_negatives_per_positive", 0)),
        "rtt_negatives_per_positive": int(cfg["triplets"].get("rtt_negatives_per_positive", 0)),
        "negative_ops": list(cfg["triplets"]["negative_ops"]),
        "multi_perturbation": copy.deepcopy(cfg["multi_perturbation"]),
        "llm_perturbation": copy.deepcopy(cfg["llm_perturbation"]),
        "rtt_perturbation": copy.deepcopy(cfg["rtt_perturbation"]),
        "evaluation": copy.deepcopy(cfg["evaluation"]),
        "languages": langs, "anchor_lang": ANCHOR_LANG, "source_lang": ANCHOR_LANG,
        "anchor_role": "anchor", "no_better_for_en": True,
        "seed": seed, "data_dir": str(data_dir), "out_dir": str(final_out_dir),
        "replay_file": str(overrides.get("replay_file") or llm_cfg.get("replay_file")) if (overrides.get("replay_file") or llm_cfg.get("replay_file")) else None,
        "replay_provider": overrides.get("replay_provider") or llm_cfg.get("replay_provider"),
        "replay_model": overrides.get("replay_model") or llm_cfg.get("replay_model"),
        "improve_max_output_tokens": int(overrides.get("improve_max_output_tokens") or llm_cfg.get("improve_max_output_tokens") or 8000),
        "max_semantic_retries": int(overrides["max_semantic_retries"]) if overrides.get("max_semantic_retries") is not None else int(llm_cfg.get("max_semantic_retries", 2)),
        "batch": False,
    }
    llm_pv_id = normalize_prompt_version_id((cfg.get("llm_perturbation") or {}).get("prompt_version"))
    manifest_perturb_pv = resolve_perturb_prompt_version(llm_pv_id)
    manifest_verify_pv = verify_prompt_version_for(manifest_perturb_pv)
    manifest: dict[str, Any] = {
        "name": cfg["name"], "dataset_type": "triplets",
        "pipeline_version": __version__, "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now_iso(), "elapsed_sec": round(time.time() - t_start, 2),
        "languages": langs, "anchor_lang": ANCHOR_LANG, "source_lang": ANCHOR_LANG,
        "anchor_language_note": "English is never a BETTER candidate: English rows are the clean anchor reference "
                                "(role='anchor'); BETTER improvements are generated against the English anchor for non-English "
                                "languages only. Every language can be a triplet source or target (all-to-all ordered pairs, s!=t).",
        "seed": seed, "config_path": cfg_path,
        "config": config_block,
        "acquisition": acquisition_block,
        "anchors": anchors_public,
        "docs": [
            {"doc_id": d["doc_id"], "anchor_id": d["anchor_id"], "lang": d["lang"], "title": d["title"],
             "url": d["url"], "revision_id": d["revision_id"], "timestamp": d["timestamp"],
             "words": d["stats"]["words"], "chars": d["stats"]["chars"], "is_anchor_lang": d["is_anchor_lang"],
             "group_counts": copy.deepcopy(d.get("group_counts") or {})}
            for d in docs_out
        ],
        "sampling": sampling_info,
        "negatives": negatives_info,
        "groups": groups_block,
        "better": {
            "expected": expected_better, "accepted": len(better_rows), "rejected": len(better_rejected),
            "accepted_by_lang": better_accepted_by_lang, "rejected_by_lang": better_rejected_by_lang,
            "exclude_noop_better": exclude_noop_better_policy,
            "no_op_rejected": len(better_noop_rejected),
            "no_op_rejected_by_lang": better_noop_rejected_by_lang,
            "no_llm": bool(no_llm), "no_better_for_en": True,
            "note": "BETTER rows exist only for non-English languages; rejected docs are listed in failures.jsonl and "
                    "simply have no better row (triplets needing a better source/positive for that doc/lang are omitted). "
                    "With triplets.exclude_noop_better=true (default), zero-effective-edit BETTER responses are rejected "
                    "with reason no_op_better_rejected (no_effective_edits), no better row is emitted, and human rows "
                    "remain available as source/positive/negative-base fallback; eligible BETTER rows carry "
                    "no_op_better=false and no-op rows are excluded from all pools/references.",
        },
        "prompt_versions": {
            "improve": IMPROVE_PROMPT_VERSION, "perturb": manifest_perturb_pv,
            "perturb_verify": manifest_verify_pv, "judge": None,
            "note": "judge prompt (judge-v1) is not part of this dataset build; blind MQM evaluation is Phase 2. "
                    "perturb is the single-edit LLM perturbation prompt/schema version used for LLM negative rows; "
                    "perturb_verify is the independent second-pass verifier prompt/schema version (optional via "
                    "llm_perturbation.verify).",
        },
        "llm": llm_block,
        "label_trust": {
            "anchor_reference": "English anchor article (assumed-clean reference; role 'anchor'; never a BETTER "
                                "candidate; no constructed gold MQM score or annotation)",
            "clean_seed_assumed": "human Wikipedia article revision (human translation); assumed-clean seed/positive "
                                  "for the 'human' tier with NO constructed gold MQM score or gold MQM annotation "
                                  "(residual errors may exist; blind evaluation found background errors in every "
                                  "language)",
            "agent_claimed_improvement": "BETTER minimal-edit improvement over the human translation against the English "
                                         "anchor (non-English only); claimed, pending independent audit; positive "
                                         "candidate with NO constructed gold MQM score or annotation",
            "gold_by_construction": "deterministic per-error-count perturbations (1..n injected errors; negatives only); "
                                    "error type/severity/span/score fixed by construction — the only rows carrying "
                                    "constructed gold MQM annotations/scores",
            "llm_generated_pending_audit": "LLM-generated single/multi perturbations (eligible base rows per "
                                           "llm_perturbation.base_tier, including English human/anchor rows; negatives "
                                           "only): requested LLM_OPS type/severity/weight labels with deterministic "
                                           "MetaDocEval-inspired QC (per-op character Levenshtein-ratio threshold, "
                                           "single-edit/op-shape/word-count checks) and optional independent second-pass "
                                           "verifier (`llm_perturbation.verify`), mechanically verified replayable "
                                           "spans/edits and computed scores, but whether the model truly introduced the "
                                           "requested errors is still pending independent audit — NOT gold_by_construction "
                                           "and never to be reported as gold",
            "rtt_generated_pending_audit": "Local Argos round-trip-translation negatives (target sentence -> pivot -> "
                                           "target; eligible base rows per rtt_perturbation.base_tier, including English "
                                           "human/anchor rows; negatives only): exact deterministic segment replay from "
                                           "base_text with recorded pivot text, model versions and Levenshtein/word-length "
                                           "filters, but NO typed MQM error labels or scores (errors=[], scores=null); "
                                           "pending independent audit — NOT gold_by_construction and never to be reported "
                                           "as gold",
        },
        "license": "CC BY-SA 4.0 (Wikipedia article revisions across 8 language wikis; attribution via per-record URLs and revision ids)",
        "counts": {
            "total_anchors": len(anchors), "total_documents": len(docs_out),
            "total_candidates": len(rows), "total_triplets": len(triplets),
            "by_candidate_kind": by_kind, "by_label_status": by_status,
            "by_lang": by_lang, "by_anchor": by_anchor,
            "by_group": {g: int(group_counts.get(g, 0)) for g in CANDIDATE_GROUPS},
            "by_negative_family": by_negative_family,
            "by_triplet_negative_group": trip_neg_group,
            "perturbed_total": len(pert_rows_all),
            "llm_perturbed_total": len(llm_rows_all),
            "rtt_perturbed_total": len(rtt_rows_all),
            "negatives_total": len(neg_rows_all),
            "by_base_tier_perturbed": by_base_tier,
            "by_base_tier_llm_perturbed": by_base_tier_llm,
            "by_base_tier_rtt_perturbed": by_base_tier_rtt,
            "by_base_tier_negatives": by_base_tier_neg,
            **({"by_rtt_type": by_rtt_type, "by_rtt_hops": by_rtt_hops} if rtt_typed_cfg else {}),
            **({
                "by_density_tier": by_rtt_density_tier,
                "by_segment_count": by_rtt_segment_count,
            } if rtt_selection_cfg else {}),
            **({
                "by_rule_strength_tier": by_rule_strength_tier,
                "by_llm_strength_tier": by_llm_strength_tier,
                "by_perturbation_tier": by_perturbation_tier,
            } if (rule_strength_cfg or llm_strength_cfg) else {}),
            "by_perturbation": by_perturbation,
            "by_complexity": by_complexity, "by_error_count": by_error_count,
            "by_triplet_source_lang": trip_src, "by_triplet_target_lang": trip_tgt,
            "by_source_role": trip_role, "by_positive_tier": trip_tier,
            "by_negative_op": trip_op, "by_pair": trip_pair, "by_direction": trip_dir,
            "by_triplet_negative_complexity": trip_complexity,
            "by_triplet_negative_error_count": trip_neg_error_count,
            "by_triplet_negative_kind": trip_neg_kind,
            "llm_negative_triplets": llm_triplet_count,
            "rtt_negative_triplets": rtt_triplet_count,
            "better_accepted_by_lang": better_accepted_by_lang,
        },
    }
    manifest["reproduce_args"] = _triplets_reproduce_args(cfg, cfg_path, overrides, backend_kind=backend_name, replay=False)
    manifest["reproduce_args_replay"] = _triplets_reproduce_args(cfg, cfg_path, overrides, backend_kind="replay", replay=True)
    files_info = {}
    file_order = [
        "documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl",
        *[subset_files_written[g] for g in CANDIDATE_GROUPS if g in subset_files_written],
        DOCUMENT_GROUPS_FILE,
    ]
    for fname in file_order:
        p = out_dir / fname
        files_info[fname] = {"rows": sum(1 for _ in p.open(encoding="utf-8")), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest["files"] = files_info
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "LICENSE-DATA.md").write_text(
        "# Data license and attribution\n\n"
        "The documents, candidates and triplets in this dataset are derived from Wikipedia articles in eight language "
        "editions (en, fr, de, pt, es, zh, ja, ru), licensed under **Creative Commons Attribution-ShareAlike 4.0 "
        "International (CC BY-SA 4.0)** (https://creativecommons.org/licenses/by-sa/4.0/).\n\n"
        "Attribution: Wikipedia contributors; per-language article titles, URLs and revision IDs are recorded in "
        "`anchors.jsonl`, `documents.jsonl`, `manifest.json` and on every triplet (`source_url`, `source_revision_id`, "
        "`target_url`, `target_revision_id`). Human translations are the current Wikipedia article revisions at "
        "acquisition time (plain-text extracts via the MediaWiki API), not CX raw-MT pairs. Changes: non-English human "
        "translations were minimally edited by an LLM (BETTER tier) and all candidate texts were deterministically "
        "perturbed (negative candidates) by this pipeline."
        + (" Negative candidates also include LLM-perturbed rows (label_status=llm_generated_pending_audit: "
           "mechanically verified replayable edits/spans with requested LLM error labels, pending audit, not gold; "
           "base rows selected by llm_perturbation.base_tier, including English human/anchor rows)."
           if llm_rows_all else "")
        + (" Negative candidates also include local Argos round-trip-translation rows "
           "(candidate_kind=rtt_perturbed, label_status=rtt_generated_pending_audit: exact replayable target->pivot->target "
           "segment replacements with no typed MQM error labels/scores, pending audit, not gold; base rows selected by "
           "rtt_perturbation.base_tier, including English human/anchor rows)."
           if rtt_rows_all else "")
        + "\n\n"
        "Any redistribution of the text (including `reader.html` excerpts) must preserve attribution and the CC BY-SA 4.0 license.\n",
        encoding="utf-8",
    )
    _write_triplet_report(out_dir, manifest, anchors_public, rows, triplets, usage, failures)
    render_triplets_reader(out_dir)
    return usage, manifest


# ------------------------------------------------------------------------------------------------
# REPORT.md
# ------------------------------------------------------------------------------------------------


def _write_triplet_report(out_dir: Path, manifest: dict[str, Any], anchors_public: list[dict[str, Any]],
                          rows: list[dict[str, Any]], triplets: list[dict[str, Any]], usage: dict[str, Any],
                          failures: list[dict[str, Any]]) -> None:
    acq = manifest["acquisition"]
    llm = manifest["llm"]
    samp = manifest["sampling"]
    negs = manifest["negatives"]
    lines: list[str] = []
    lines.append(f"# Triplet dataset report — {manifest['name']}")
    lines.append("")
    lines.append(f"- Created: {manifest['created_utc']} · pipeline v{manifest['pipeline_version']} · schema v{manifest['schema_version']} · seed {manifest['seed']}")
    lines.append(f"- **Languages:** {', '.join(f'`{lg}`' for lg in manifest['languages'])} — every language can be a triplet source or target (ordered pairs `s→t`, `s≠t`)")
    lines.append(f"- **English anchor:** `{manifest['anchor_lang']}` — English is the clean anchor reference (`role='anchor'`, `label_status='anchor_reference'`) and is used **only** to generate BETTER translations for the other languages. There is **no BETTER row for English**, and English only appears as source role `anchor` and positive tier `human`.")
    lines.append(f"- **Non-English source roles:** `human` or `better` (configured: {', '.join(manifest['config']['source_roles'])}); **positive tiers:** `human` or `better` (configured: {', '.join(manifest['config']['positive_tiers'])}), filtered by availability per doc/language.")
    lines.append(f"- **Anchors:** {manifest['counts']['total_anchors']} · **documents:** {manifest['counts']['total_documents']} (anchor × language) · **candidate rows:** {manifest['counts']['total_candidates']} · **triplets:** {manifest['counts']['total_triplets']}")
    _groups_rep = manifest.get("groups") or {}
    if _groups_rep:
        _gcounts = _groups_rep.get("counts") or {}
        _gdocs = _groups_rep.get("docs_with_items") or {}
        _gfiles = _groups_rep.get("subset_files") or {}
        lines.append(
            "- **Candidate groups / HF subsets (stable order):** "
            + "; ".join(
                f"`{g}` {_gcounts.get(g, 0)} rows ({_gdocs.get(g, 0)} docs)"
                + (f" → `{_gfiles[g]}`" if g in _gfiles else " (empty; no subset file)")
                for g in (_groups_rep.get("order") or [])
            )
            + ". Each non-empty group is a HF subset and exact partition of `candidates.jsonl`; "
            "`subsets/document_groups.jsonl` gives per-document metadata, `group_counts`, and `group_record_ids`. "
            "English documents have 0 `better` items (`better` is non-English only); English documents can have "
            "`negative_llm` items (LLM perturbations of their human/anchor base row) and `negative_rtt` items "
            "(local Argos round-trip-translation negatives, pending audit, no typed gold labels)."
        )
        lines.append("")
        lines.append(_md_table(
            ["group", "rows", "docs with items", "subset file", "per-doc min/median/max"],
            [[g, _gcounts.get(g, 0), _gdocs.get(g, 0), _gfiles.get(g, "—"),
              f"{(_groups_rep.get('per_doc_count_stats', {}).get(g, {}).get('min', 0))}/"
              f"{(_groups_rep.get('per_doc_count_stats', {}).get(g, {}).get('median', 0))}/"
              f"{(_groups_rep.get('per_doc_count_stats', {}).get(g, {}).get('max', 0))}"]
             for g in (_groups_rep.get("order") or [])],
        ))
        lines.append("")
    _llm_neg_info = negs.get("llm_perturbation") or {}
    _llm_neg_total = int(_llm_neg_info.get("total_generated", 0) or 0)
    _rtt_neg_info = negs.get("rtt_perturbation") or {}
    _rtt_neg_total = int(_rtt_neg_info.get("total_generated", 0) or 0)
    _llm_pending_sentence = (
        f" LLM-perturbed negatives ({_llm_neg_total} rows, label_status `llm_generated_pending_audit`) are **NOT gold**: "
        "their requested LLM error types/spans are mechanically verified and replayable, but error type fidelity is "
        "pending independent audit. Triplets referencing LLM negatives carry `llm_negative` with the pending label and "
        "have **no `gold_negative`** field."
        if _llm_neg_total else
        " LLM-perturbed negatives are disabled/zero in this build; if enabled they are labelled "
        "`llm_generated_pending_audit` (pending audit, NOT gold) and triplets referencing them carry `llm_negative` "
        "instead of `gold_negative`."
    )
    _rtt_pending_sentence = (
        f" Round-trip-translation negatives ({_rtt_neg_total} rows, candidate_kind `rtt_perturbed`, label_status "
        "`rtt_generated_pending_audit`) are **NOT gold**: they have exact replayable target->pivot->target segment "
        "replacements and deterministic ratio/word-length filters, but NO typed MQM error labels or scores "
        "(`errors=[]`, `scores=null`); triplets referencing them carry `rtt_negative` and have **no `gold_negative`** "
        "and **no `llm_negative`**."
        if _rtt_neg_total else
        " Round-trip-translation negatives are disabled/zero in this build; if enabled they are labelled "
        "`rtt_generated_pending_audit` (pending audit, NOT gold) with no typed error labels/scores."
    )
    if negs.get("mode") == "counts":
        _mneg_top = negs.get("multi_perturbation") or {}
        _pn_top = _mneg_top.get("per_n") or {}
        _counts_bits = ", ".join(
            f"n={n}: {st.get('generated')} rows ({st.get('mode')}={st.get('value')})"
            for n, st in sorted(_pn_top.items(), key=lambda kv: int(kv[0]))
            if isinstance(st, dict)
        )
        lines.append(
            "- **Gold MQM annotations/scores exist ONLY on perturbed negatives** — deterministic single-error (n=1 all "
            "valid single-op perturbations) and multi-error (n>=2, n distinct ops composed with non-overlapping mapped spans; "
            f"counts mode per-error-count config: {_counts_bits}) rows in `candidates.jsonl`, and `triplets.jsonl` `gold_negative`. "
            "Positive candidates (`human`/`better`, including the English anchor) carry `annotations.errors: []` and "
            "`annotations.scores: null`: they are assumed-clean/claimed reference texts, **not** gold MQM annotations "
            "(blind evaluation found residual background errors in every language). There is no `gold_positive` field."
            + _llm_pending_sentence + _rtt_pending_sentence
        )
    elif negs.get("mode") == "strength_tiers":
        _mneg_top = negs.get("multi_perturbation") or {}
        _pt_top = _mneg_top.get("per_tier") or {}
        _tier_bits = ", ".join(
            f"{name}: n in {st.get('errors_range')} count {st.get('count')} -> {st.get('generated')}/{st.get('requested')} "
            f"(shortfall {st.get('shortfall')}, distinct_sentences={st.get('distinct_sentences')})"
            for name, st in _pt_top.items() if isinstance(st, dict)
        )
        lines.append(
            "- **Gold MQM annotations/scores exist ONLY on perturbed negatives** — deterministic strength-tier negatives "
            "(`multi_perturbation.strength_tiers`; n=1 single-row schema and n>=2 sequential multi-error composition with "
            "mapped non-overlapping gold spans; tiers with `distinct_sentences=true` reject candidates whose errors do not "
            f"map to distinct final-candidate sentences; {_tier_bits}) rows in `candidates.jsonl` carry top-level "
            "`perturbation_tier` and `provenance.selection='strength_tiers'`, and `triplets.jsonl` `gold_negative` carries the "
            "tier conditionally. Positive candidates (`human`/`better`, including the English anchor) carry `annotations.errors: []` "
            "and `annotations.scores: null`: they are assumed-clean/claimed reference texts, **not** gold MQM annotations. "
            "There is no `gold_positive` field." + _llm_pending_sentence + _rtt_pending_sentence
        )
    else:
        lines.append(
            "- **Gold MQM annotations/scores exist ONLY on perturbed negatives** — deterministic single-error (deterministic ops) "
            "and multi-error (legacy count/range mode: k distinct ops in [min_errors, max_errors], non-overlapping mapped spans) "
            "rows in `candidates.jsonl`, and `triplets.jsonl` `gold_negative`. Positive candidates (`human`/`better`, including the "
            "English anchor) carry `annotations.errors: []` and `annotations.scores: null`: they are assumed-clean/claimed reference "
            "texts, **not** gold MQM annotations (blind evaluation found residual background errors in every language). There is no "
            "`gold_positive` field."
            + _llm_pending_sentence + _rtt_pending_sentence
        )
    lines.append(f"- License: {manifest['license']} — see `LICENSE-DATA.md` and per-record URLs/revision ids.")
    lines.append("")
    lines.append("## Data source: current Wikipedia article revisions (not CX)")
    lines.append("")
    lines.append("Human translations are the **current Wikipedia article revisions** fetched via the public MediaWiki API at build time: "
                 "`action=query&prop=langlinks&lllimit=500&redirects=1` on `en.wikipedia.org` resolves per-language titles, then "
                 "`action=query&prop=extracts|revisions&explaintext=1&exsectionformat=plain&rvprop=ids|timestamp&redirects=1` on each "
                 "`https://<lang>.wikipedia.org/w/api.php`. Extracts are plain text (sections/headings flattened, no wikitext templates). "
                 "These are human Wikipedia translations, **not** Wikimedia CX raw-MT/post-edited pairs. Requests are polite "
                 f"(min interval {acq['min_interval_sec']} s, exponential backoff with Retry-After on HTTP 429) and cached raw under "
                 f"`{acq['raw_cache_dir']}` (reused on rerun).")
    lines.append("")
    lines.append(f"- Requested titles: {', '.join(acq['requested_titles'])}; selected: {', '.join(acq['titles'])}")
    if acq.get("substitutions"):
        lines.append(f"- Substitutions: {json.dumps(acq['substitutions'], ensure_ascii=False)}")
    else:
        lines.append("- Substitutions: none (all requested titles validated in all languages).")
    if acq.get("rejected"):
        lines.append(f"- Rejected candidates: {json.dumps(acq['rejected'], ensure_ascii=False)}")
    lines.append(f"- Acquisition snapshot date: {acq['snapshot']} · revision timestamps {acq['revision_timestamps']['min']} … {acq['revision_timestamps']['max']} · retrieved_at {acq['retrieved_at']['min']} … {acq['retrieved_at']['max']}")
    lines.append(f"- Fetch stats: {json.dumps(acq['fetch_stats'])}")
    lines.append("- Word counts: `words` = whitespace tokens, with CJK characters (zh/ja) counted individually since Chinese/Japanese are written without word spaces; used for document stats and MQM length normalisation (`score_errors`).")
    lines.append("")
    lines.append("## LLM backend (read this first)")
    lines.append("")
    if manifest["config"]["no_llm"]:
        lines.append("- **No LLM backend used (`--no-llm`)**: no BETTER rows were generated; triplets use human positives and human-base negatives only.")
    elif manifest["config"]["backend"] == "replay":
        lines.append(f"- **Replay** (`--backend replay`, source `{llm.get('replay_source')}`): recorded/offline responses, NOT live API calls (cost $0). Provider label: `{llm.get('provider')}` · model label: `{llm.get('model')}`.")
    else:
        lines.append(f"- Backend: **{manifest['config']['backend']}** (synchronous Chat Completions, concurrency {manifest['config']['concurrency']}, **no Batch API**) · model: **{llm.get('model')}** · provider: **{llm.get('provider')}** · reasoning effort: `{manifest['config']['reasoning_effort']}`")
        lines.append(f"- Price table {llm.get('price_table_date')}: `gpt-6-luna` $0.10 in / $0.50 out per 1M tokens, cached input $0.01, cache writes 1.25x input, reasoning tokens billed as output. Cost basis: {llm.get('cost_basis')}.")
    lines.append(f"- Improve prompt/schema: `{manifest['prompt_versions']['improve']}` (edit-only contract; target = human Wikipedia translation, source = English anchor article) · judge: not run in this build (Phase 2).")
    lines.append(f"- Requests logged: {usage['summary'].get('requests', 0)} · accepted: {usage['summary'].get('accepted', 0)} · rejected: {usage['summary'].get('rejected', 0)} · cached hits: {usage['summary'].get('cached_hits', 0)}")
    lines.append(f"- Tokens: input {usage['summary'].get('input_tokens', 0)} (cached {usage['summary'].get('cached_input_tokens', 0)}, cache-write {usage['summary'].get('cache_write_tokens', 0)}) · output {usage['summary'].get('output_tokens', 0)} (reasoning {usage['summary'].get('reasoning_tokens', 0)}) · total {usage['summary'].get('total_tokens', 0)} · **cost USD: {usage['summary'].get('cost_usd', 0.0)}** (cost_complete={usage['summary'].get('cost_complete')})")
    lines.append("")
    b = manifest["better"]
    lines.append(f"**BETTER acceptance:** {b['accepted']}/{b['expected']} non-English docs accepted; rejected: {b['rejected']} ({json.dumps(b['rejected_by_lang'], ensure_ascii=False)}); accepted by language: {json.dumps(b['accepted_by_lang'], ensure_ascii=False)}. No BETTER row exists for English.")
    if b.get("exclude_noop_better"):
        lines.append(
            f"- **No-op BETTER exclusion (`triplets.exclude_noop_better=true`):** zero-effective-edit BETTER "
            "responses (`edits` empty/all-noop or `improved_text == TARGET`) are rejected with reason "
            f"`no_op_better_rejected` (`no_effective_edits`); no-op rejected requests: {b.get('no_op_rejected', 0)} "
            f"({json.dumps(b.get('no_op_rejected_by_lang') or {}, ensure_ascii=False)}). No better row is emitted for "
            "these requests; triplets, deterministic/LLM/RTT bases and pools fall back to the human row. Valid "
            "BETTER rows carry `no_op_better: false`; ineligible/no-op better rows are excluded from positives, "
            "sources, negative bases and triplet references."
        )
    if failures:
        lines.append("")
        lines.append("### Failures / rejected docs")
        lines.append("")
        lines.append(_md_table(["kind", "doc_id", "lang", "status", "detail"], [
            [f.get("kind"), f.get("doc_id"), f.get("lang"), f.get("status"), str(f.get("error") or f.get("reason") or f.get("problems") or "")[:160]]
            for f in failures[:20]
        ]))
    lines.append("")
    lines.append("## Anchors")
    lines.append("")
    lines.append(_md_table(["anchor_id", "topic", "English title", "languages"], [
        [a["anchor_id"], a["topic"], a["source_title"], ", ".join(a["languages"])] for a in anchors_public
    ]))
    lines.append("")
    lines.append("## Documents per anchor × language (Wikipedia revisions)")
    lines.append("")
    drows = []
    for a in anchors_public:
        for lg in manifest["languages"]:
            d = a["docs"][lg]
            drows.append([a["anchor_id"], lg, d["doc_id"], d["title"], d["revision_id"], d["timestamp"], d["word_count"], d["chars"]])
    lines.append(_md_table(["anchor_id", "lang", "doc_id", "article title", "revid", "rev timestamp", "words", "chars"], drows))
    lines.append("")
    lines.append("### Acquisition validation thresholds and substitutions")
    lines.append("")
    lines.append(f"Each candidate title was validated in all languages before anchor selection: non-empty plain-text extract, no "
                 f"disambiguation/list markers, revision id + timestamp + URL, and word_count within "
                 f"[{acq['min_words']}, {acq['max_words']}] (words = whitespace tokens with CJK characters counted individually). "
                 "A title failing validation in any language is replaced by the next configured fallback title (recorded in "
                 "`acquisition.substitutions` and `acquisition.rejected`). Short stub cells and long articles inside these bounds "
                 "are kept as-is; see the documents table above for per-cell sizes.")
    lines.append("")
    lines.append("## Negative pool yield (deterministic perturbations)")
    lines.append("")
    _ne_swap_policy_rep = (manifest.get("config", {}).get("multi_perturbation") or {}).get("ne_swap_policy")
    if _ne_swap_policy_rep:
        lines.append(
            f"- **Strict `ne_swap` policy (`{_ne_swap_policy_rep}`):** deterministic `ne_swap` swaps only strict, "
            "comparable proper-name entities (capitalised proper-name shape/acronyms with internal particles only, "
            "no CJK or mixed scripts, <=4 tokens and <=45 chars, no shared normalized token, comparable shape/"
            "length/script). Rows whose `perturbation_ops` include `ne_swap` carry "
            f"`provenance.ne_swap_policy='{_ne_swap_policy_rep}'`; candidates with no valid strict comparable pair "
            "are skipped and recorded in `by_lang`/skip stats. This is a deterministic heuristic proper-name filter, "
            "not a full NER; validator enforces the same strict rules on policy-marked rows, while legacy datasets "
            "without policy/marker remain accepted as historical legacy."
        )
        lines.append("")
    _text_policy_rep = (manifest.get("config", {}).get("multi_perturbation") or {}).get("text_policy")
    if _text_policy_rep:
        lines.append(
            f"- **Strict deterministic text policy (`{_text_policy_rep}`):** new deterministic rows carry "
            f"`provenance.text_policy='{_text_policy_rep}'`; sentence units use ordinal/date-aware splitting, "
            "quote-balanced prose eligibility, and citation/URL/DOI/ISBN/archive-footer/book-title/quote-fragment "
            "skip checks; `word_drop`/`char_typo` skip CJK tokens, `parenthetical_delete` accepts only substantive "
            "3+ content-unit non-date/citation/non-Latin-gloss parentheticals with clean punctuation, and "
            "`unrelated_insert` only inserts strict complete prose sentences from a filtered pool. Heuristic "
            "filter, not a linguistic parser; legacy datasets without policy/marker remain accepted."
        )
        lines.append("")
    lines.append("Each base row (`human` for all 8 languages; `better` for non-English where present) is perturbed with the configured ops. "
                 "Ops that cannot apply (e.g. `case_error`/`ne_swap`/`word_swap` on zh/ja, `sentence_truncate` without Latin clause starters) "
                 "or land on non-prose/citation sentences are skipped; the remaining ops fill the pool. Gold MQM errors/scores are by "
                 "construction on perturbed negatives only (single- and multi-error); positives (`human`/`better`) carry no gold MQM "
                 "annotations or scores.")
    lines.append("")
    mneg = negs.get("multi_perturbation") or {}
    mcfg = mneg.get("config") or {}
    if negs.get("mode") == "counts":
        per_n = mneg.get("per_n") or {}
        lines.append("### Per-error-count negatives (`multi_perturbation.counts`)")
        lines.append("")
        lines.append("Counts mode uses unified `multi_perturbation.ops`; each n-perturbation applies n **distinct** ops "
                     "(no repetition) in canonical configured ops order (unordered op-subset combinations, so no "
                     "order-permutation duplicates). `all` exhaustively enumerates every n-op subset for every base row; "
                     "a numeric N samples up to N distinct valid rows seeded and round-robin over shuffled bases without "
                     "replacement (bounded deterministic retries for conflicts; honest shortfall/exhausted if fewer valid "
                     "rows exist); `0` generates none for that n. At most one row per (base, op-subset) and no duplicate "
                     "final candidate text per base across all n/single rows. n=1 rows use the single-error schema; n>=2 "
                     "rows use sequential composition with unchanged-prefix/suffix span mapping and non-overlapping gold "
                     "spans. Gold MQM annotations/scores exist only on negatives; positives carry no gold scores.")
        lines.append("")
        lines.append(_md_table(
            ["n", "mode/value", "requested", "generated", "shortfall", "exhausted", "total possible combos",
             "combos attempted", "attempts", "skips (reasons)", "bases covered", "ops distribution"],
            [[n, f"{st.get('mode')}={st.get('value')}", st.get("requested"), st.get("generated"),
              st.get("shortfall"), st.get("exhausted"), st.get("total_possible_combinations"),
              st.get("combinations_attempted"), st.get("attempts_total"),
              json.dumps(st.get("skip_counts") or {}), st.get("bases_covered"),
              json.dumps(st.get("ops_distribution") or {})]
             for n, st in sorted(per_n.items(), key=lambda kv: int(kv[0]))],
        ))
        lines.append("")
        lines.append("### Multi-error negatives (per-error-count config)")
        lines.append("")
        lines.append(f"- Enabled: `{mcfg.get('enabled')}` · counts: `{json.dumps(mneg.get('counts') or mcfg.get('counts') or {}, ensure_ascii=False)}` · "
                     f"total generated: `{mneg.get('total_generated')}` (single `{mneg.get('total_generated_single')}`, multi `{mneg.get('total_generated_multi')}`)")
        lines.append(f"- Config: `{json.dumps(mcfg, ensure_ascii=False)}`")
        lines.append("- Per-n pool sizes, per-base counts/attempts, skip reasons and ordered op-subset combo counts are recorded in `manifest.json` → `negatives.multi_perturbation.per_n` (aliased at `negatives.per_n`).")
        lines.append("")
    elif negs.get("mode") == "strength_tiers":
        per_tier = mneg.get("per_tier") or {}
        lines.append("### Strength-tier deterministic negatives (`multi_perturbation.strength_tiers`)")
        lines.append("")
        lines.append(
            "Strength-tier mode replaces `counts`: each tier `{errors:[lo,hi], count:N, distinct_sentences:bool}` allocates "
            "its dataset-wide target `N` evenly across n in `[lo, hi]` (`k=hi-lo+1`, `base=N//k`, `rem=N%k`; the first `rem` "
            "ascending n get `base+1`, others `base`). Rows use the same deterministic single/multi generation as counts mode "
            "(n=1 single schema; n>=2 sequential canonical-op composition with mapped non-overlapping gold spans), seeded "
            "round-robin over shuffled bases and op-subsets without replacement; no duplicate `(base, op-subset)` or per-base "
            "candidate text across tiers/n. Tiers with `distinct_sentences=true` require every injected error span to lie in "
            "a different final-candidate prose sentence (`not_distinct_sentences` skip + bounded retries); failures are "
            "recorded honestly in `skip_counts`. Rows carry top-level `perturbation_tier` and "
            "`provenance.selection='strength_tiers'`; triplets copy `perturbation_tier` into the row and `gold_negative`."
        )
        lines.append("")
        lines.append(_md_table(
            ["tier", "errors", "count", "distinct_sentences", "requested_by_n", "generated_by_n", "generated", "shortfall",
             "exhausted", "attempts", "skips (reasons)", "ops distribution"],
            [[name, json.dumps(st.get("errors_range")), st.get("count"), st.get("distinct_sentences"),
              json.dumps(st.get("requested_by_n") or {}), json.dumps(st.get("generated_by_n") or {}),
              st.get("generated"), st.get("shortfall"), st.get("exhausted"), st.get("attempts_total"),
              json.dumps(st.get("skip_counts") or {}), json.dumps(st.get("ops_distribution") or {})]
             for name, st in sorted(per_tier.items())],
        ))
        lines.append("")
        lines.append("### Multi-error negatives (strength-tier config)")
        lines.append("")
        lines.append(f"- Enabled: `{mcfg.get('enabled')}` · strength_tiers: `{json.dumps(mneg.get('strength_tiers') or mcfg.get('strength_tiers') or {}, ensure_ascii=False)}` · "
                     f"total generated: `{mneg.get('total_generated')}` (single `{mneg.get('total_generated_single')}`, multi `{mneg.get('total_generated_multi')}`)")
        lines.append(f"- Config: `{json.dumps(mcfg, ensure_ascii=False)}`")
        lines.append("- Per-tier/per-n pool sizes, per-base counts/attempts, skip reasons and ordered op-subset combo counts are recorded in `manifest.json` → `negatives.multi_perturbation.per_tier` / `per_n` (aliased at `negatives.per_tier` / `per_n`).")
        lines.append("")
    else:
        lines.append("### Single-error negative pool")
        lines.append("")
        op_header = ["lang", "base_tier", "base_rows", "pool min/median/max"] + [f"`{op}`" for op in negs["ops_config"]]
        op_rows = []
        for lg in manifest["languages"]:
            for tier in ("human", "better"):
                if tier not in negs.get("by_lang", {}).get(lg, {}):
                    continue
                ps = negs["pool_sizes"].get(lg, {}).get(tier, {})
                st = negs["by_lang"][lg][tier]
                op_rows.append([lg, tier, ps.get("base_rows"), f"{ps.get('min')}/{ps.get('median')}/{ps.get('max')}"] + [st.get(op, {}).get("applied", 0) for op in negs["ops_config"]])
        lines.append(_md_table(op_header, op_rows))
        lines.append("")
        lines.append("Skipped counts by op (unavailable / non-prose / duplicate) are recorded in `manifest.json` → `negatives.by_lang` and example skips in `negatives.skipped_examples`.")
        lines.append("")
        lines.append("### Multi-error negatives (legacy count/range mode)")
        lines.append("")
        lines.append("Multi-error negatives are composed on a single base row by applying `k` distinct ops sequentially "
                     "(`k` in `[min_errors, max_errors]`), mapping earlier gold error spans through the unchanged prefix/suffix "
                     "around each edit (`spans_conflict`/threshold checks reject overlapping or touching spans) and rejecting any "
                     "attempt whose existing error touches the changed region. `count` rows are distributed across base rows by "
                     "seeded round-robin over a shuffled base list; single-error rows are retained as controls.")
        lines.append("")
        lines.append(_md_table(["metric", "value"], [
            ["enabled", mcfg.get("enabled")], ["requested", mneg.get("requested")], ["generated", mneg.get("generated")],
            ["shortfall", mneg.get("shortfall")], ["attempts", mneg.get("attempts_total")],
            ["base rows", mneg.get("base_rows_total")], ["bases covered", mneg.get("bases_covered")],
            ["k distribution", json.dumps(mneg.get("k_distribution") or {})],
            ["ops distribution", json.dumps(mneg.get("ops_distribution") or {})],
            ["skip reasons", json.dumps(mneg.get("skip_counts") or {})],
            ["config", json.dumps(mcfg, ensure_ascii=False)],
        ]))
        lines.append("")
    lines.append("## LLM perturbation negatives (pending audit, NOT gold)")
    lines.append("")
    _llm_cfg_rep = _llm_neg_info.get("config") or (manifest.get("config") or {}).get("llm_perturbation") or {}
    _llm_per_n = _llm_neg_info.get("per_n") or {}
    lines.append("LLM perturbation negatives are an optional counts-mode tier for base rows selected by "
                 "`llm_perturbation.base_tier` (`better` = better row when available else human, so English uses its "
                 "human/anchor row; `human` = human rows only; `both` = human and better rows; all eight languages "
                 "including English are eligible): for each configured error count n, n distinct "
                 "LLM ops from the configured ops list are applied in canonical order (unordered op-subset combinations; at most "
                 "one row per (base, op-subset); no duplicate candidate text per base across base/deterministic/LLM rows). n=1 "
                 "uses the single-edit prompt/schema (`perturb-v1`, with a deterministic target-language context window); "
                 "n>=2 composes n sequential single edits on the same base text with unchanged-prefix/suffix span mapping "
                 "and conflict/overlap rejection. Deterministic MetaDocEval-inspired QC enforces per-op character "
                 "Levenshtein-ratio thresholds (default 0.20; tense/aspect/tense_consistency/interrogative 0.30; "
                 "plausible_insert/mask_infill 0.35; omit_subject/omit_ne 0.25), single-edit/no-op/bracket/length rules "
                 "and op-shape/word-count constraints; when `llm_perturbation.verify` is true, each candidate must also "
                 "pass an independent second-pass verifier LLM call (`llm_perturb_verify`, prompt `perturb-verify-v1`). "
                 "Every row has `candidate_kind=\"llm_perturbed\"`, `label_status=\"llm_generated_pending_audit\"`, "
                 "requested LLM_OPS category/severity/weights, replayable `annotations.llm.edits` "
                 "(orig_start/orig_end/original_sentence/edited_sentence/provenance/qc/verifier), "
                 "`annotations.llm.quality_control`, and computed scores for the claimed errors — **these labels are "
                 "pending audit, NEVER gold_by_construction**. `all` attempts every (base, op-subset) once "
                 "(A × C(len(ops), n) combinations and generation/verifier calls, which can be enormous/costly); a "
                 "numeric N samples distinct valid combos seeded round-robin without replacement and stops at N accepted "
                 "rows with honest shortfall/exhausted; 0 generates none; enabled=false or `--no-llm` generates no "
                 "rows/calls. Accepted generation/verifier calls from rejected attempts or a failed multi row's earlier "
                 "steps remain billed and are disclosed as orphaned accepted calls for both kinds. Triplets referencing "
                 "LLM rows carry `llm_negative` (pending label, matching row annotations) and **no `gold_negative`**; "
                 "deterministic negatives remain the only gold rows.")
    lines.append("")
    lines.append(f"- Enabled: `{_llm_cfg_rep.get('enabled')}` · base_tier: `{_llm_cfg_rep.get('base_tier')}` · "
                 f"verify: `{_llm_cfg_rep.get('verify')}` · "
                 f"no_llm build: `{_llm_neg_info.get('no_llm')}` · "
                 f"counts: `{json.dumps(_llm_cfg_rep.get('counts') or {}, ensure_ascii=False)}` · "
                 f"ops ({len(_llm_cfg_rep.get('ops') or [])}): `{json.dumps(_llm_cfg_rep.get('ops') or [], ensure_ascii=False)}` · "
                 f"total generated: `{_llm_neg_info.get('total_generated', 0)}` "
                 f"(single `{_llm_neg_info.get('total_generated_single', 0)}`, multi `{_llm_neg_info.get('total_generated_multi', 0)}`) · "
                 f"orphaned accepted calls: generation `{_llm_neg_info.get('orphaned_accepted_calls', 0)}`, "
                 f"verification `{_llm_neg_info.get('verify_orphaned_accepted_calls', 0)}`")
    if _llm_neg_info.get("mode") == "strength_tiers":
        _lstr = _llm_neg_info.get("strength_tiers_config") or _llm_cfg_rep.get("strength_tiers") or {}
        _lpt = _llm_neg_info.get("per_tier") or {}
        lines.append("")
        lines.append("### LLM strength-tier negatives (`llm_perturbation.strength_tiers`)")
        lines.append("")
        lines.append(
            "Strength-tier LLM mode replaces `counts`: each tier `{edits:[lo,hi], count:N}` allocates its dataset-wide "
            "target N evenly across n in [lo,hi] (first remainder values ascending get +1); each row with n edits calls "
            "the unchanged per-n generation/QC/optional-verifier machinery (n=1 single-edit schema, n>=2 sequential "
            "multi-edit composition; each edit already lands in a distinct sentence by construction via excluded "
            "edited-region logic). Rows carry `perturbation_tier` and `provenance.selection='strength_tiers'`; labels "
            "remain `llm_generated_pending_audit` (pending audit, NOT gold); triplets copy `perturbation_tier` into the "
            "row and `llm_negative`."
        )
        lines.append("")
        lines.append(f"- Strength tiers config: `{json.dumps(_lstr, ensure_ascii=False)}`")
        lines.append("")
        lines.append(_md_table(
            ["tier", "edits", "count", "requested_by_n", "generated_by_n", "generated", "shortfall", "exhausted",
             "attempts", "verify_attempts", "llm_calls acc/skip/rej", "verify_calls acc/skip/rej",
             "orphaned gen/verify", "skips (reasons)"],
            [[name, json.dumps(st.get("edits_range")), st.get("count"),
              json.dumps(st.get("requested_by_n") or {}), json.dumps(st.get("generated_by_n") or {}),
              st.get("generated"), st.get("shortfall"), st.get("exhausted"), st.get("attempts_total"),
              st.get("verify_attempts_total"),
              f"{(st.get('llm_calls') or {}).get('accepted', 0)}/{(st.get('llm_calls') or {}).get('skipped', 0)}/"
              f"{(st.get('llm_calls') or {}).get('rejected', 0)}",
              f"{(st.get('verify_calls') or {}).get('accepted', 0)}/{(st.get('verify_calls') or {}).get('skipped', 0)}/"
              f"{(st.get('verify_calls') or {}).get('rejected', 0)}",
              f"{st.get('orphaned_accepted_calls', 0)}/{st.get('verify_orphaned_accepted_calls', 0)}",
              json.dumps(st.get("skip_counts") or {})]
             for name, st in sorted(_lpt.items())],
        ))
        lines.append("")
    if _llm_per_n:
        lines.append("")
        lines.append(_md_table(
            ["n", "mode/value", "requested", "generated", "shortfall", "exhausted", "total combos", "combos attempted",
             "generation attempts", "gen calls acc/skip/rej", "verifier attempts", "verify calls acc/skip/rej",
             "orphaned gen/verify", "skips (reasons)", "bases covered", "ops distribution"],
            [[n, f"{st.get('mode')}={st.get('value')}", st.get("requested"), st.get("generated"), st.get("shortfall"),
              st.get("exhausted"), st.get("total_possible_combinations"), st.get("combinations_attempted"),
              st.get("attempts_total"),
              f"{((st.get('llm_calls') or {}).get('accepted', 0))}/{(st.get('llm_calls') or {}).get('skipped', 0)}/"
              f"{(st.get('llm_calls') or {}).get('rejected', 0)}",
              st.get("verify_attempts_total", 0),
              f"{((st.get('verify_calls') or {}).get('accepted', 0))}/{(st.get('verify_calls') or {}).get('skipped', 0)}/"
              f"{(st.get('verify_calls') or {}).get('rejected', 0)}",
              f"{st.get('orphaned_accepted_calls', 0)}/{st.get('verify_orphaned_accepted_calls', 0)}",
              json.dumps(st.get("skip_counts") or {}), st.get("bases_covered"),
              json.dumps(st.get("ops_distribution") or {})]
             for n, st in sorted(_llm_per_n.items(), key=lambda kv: int(kv[0]))],
        ))
        lines.append("")
    lines.append("- Pending-audit warning: all `llm_perturbed` candidate rows and `llm_negative` triplet payloads are "
                 "**pending independent audit, not gold**; deterministic QC + optional verifier do not make labels gold; "
                 "do not merge them into gold MQM statistics without stratification. Per-n details (per-base counts/"
                 "attempts, skip reasons, combo distributions, generation/verification call summaries, orphans) are in "
                 "`manifest.json` → `negatives.llm_perturbation`.")
    lines.append("")
    lines.append("## Round-trip-translation (RTT) negatives (pending audit, NOT gold)")
    lines.append("")
    _rtt_cfg_rep = _rtt_neg_info.get("config") or (manifest.get("config") or {}).get("rtt_perturbation") or {}
    _rtt_per_doc = _rtt_neg_info.get("per_doc") or {}
    _rtt_typed = isinstance(_rtt_cfg_rep.get("types"), dict)
    _rtt_selection = isinstance(_rtt_cfg_rep.get("selection"), dict)
    _rtt_typed_sentence = (
        " Configured `rtt_perturbation.types` entries support `single_round` (one pivot), `multi_hop` "
        "(hops = 2-4 intermediate distinct pivots; chain lang->p1->...->ph->lang; h+1 translation legs) and "
        "`low_resource` (single hop through curated low-resource Argos pivots; non-English pairs relay through "
        "installed a->en + en->b packs and record deterministic composite model descriptors). Each row's "
        "`annotations.rtt` records `rtt_type`, `hops`, `pivot_chain`, `hop_directions`, `hop_outputs` and per-hop "
        "`models`; triplets copy `rtt_type`/`hops`/`pivot_chain` into row-level fields and `rtt_negative`."
        if _rtt_typed else ""
    )
    if _rtt_selection:
        _rtt_typed_sentence += (
            " Multi-sentence selection mode (`rtt_perturbation.selection`) expands density tiers into P paired plans "
            "per document: each enabled RTT type emits up to one row per plan sharing `selection_plan_id`, base, "
            "`density_tier`, `target_sentences`, ranked candidates and initial selected sentences. Each row translates "
            "`segment_count` sentences from distinct paragraphs independently, splices them in ascending base offsets, "
            "and records per-segment risk metadata (`paragraph_index`, `risk_score`, `risk_features`, `attempt`, "
            "`hop_outputs`) in `annotations.rtt.segments`; triplets copy `density_tier`/`selection_plan_id`/"
            "`segment_count` into row fields and `rtt_negative`."
        )
    lines.append("Round-trip-translation negatives are generated with the local Argos Translate provider (no API cost; "
                 "NOT disabled by `--no-llm`): for each target document, eligible base rows follow `rtt_perturbation.base_tier` "
                 "(`better` = better row when available else human, so English uses its human/anchor row; `human` = human rows "
                 "only; `both` = human and better rows with the per-document budget allocated round-robin). Up to `count` rows "
                 "per document are generated: a deterministic unique prose-like sentence (10-40 words) is translated "
                 "target->pivot->target through a deterministic pivot that differs from the target language, filtered for "
                 "single-line non-empty output, non-noop back-translation, configured Levenshtein/word-length bounds, script "
                 "sanity and per-base candidate-text uniqueness. Every row has `candidate_kind=\"rtt_perturbed\"`, "
                 "`group=\"negative_rtt\"`, `negative_family=\"rtt\"`, `complexity=\"rtt\"`, `perturbation=\"rtt_<pivot>\"`, "
                 "`n_injected_errors=null`, `annotations.label_status=\"rtt_generated_pending_audit\"`, `annotations.errors=[]`, "
                 "`annotations.scores=null`, and `annotations.rtt` with source sentence, pivot text, back-translated sentence, "
                 "segment offsets, pivot/provider/models, ratios and attempt/cache info. Labels are pending audit, never gold. "
                 "Triplets referencing RTT rows carry `rtt_negative` (pending label, no typed errors/scores) and no `gold_negative` "
                 "or `llm_negative`." + _rtt_typed_sentence)
    lines.append("")
    if _rtt_typed:
        lines.append(
            f"- Enabled: `{_rtt_cfg_rep.get('enabled')}` · provider: `{_rtt_cfg_rep.get('provider')}` · "
            f"base_tier: `{_rtt_cfg_rep.get('base_tier')}` · max_attempts_per_row: `{_rtt_cfg_rep.get('max_attempts_per_row')}` · "
            f"types: `{json.dumps(_rtt_cfg_rep.get('types') or {}, ensure_ascii=False)}` · "
            f"generated: `{_rtt_neg_info.get('total_generated', 0)}` / requested `{_rtt_neg_info.get('total_requested', 0)}` "
            f"(shortfall `{_rtt_neg_info.get('total_shortfall', 0)}`) · docs covered: `{_rtt_neg_info.get('docs_covered', 0)}`/"
            f"`{_rtt_neg_info.get('docs_total', 0)}` · attempts: `{_rtt_neg_info.get('attempts_total', 0)}` · "
            f"cache hits/misses: `{( _rtt_neg_info.get('cache') or {}).get('hits', 0)}`/"
            f"`{( _rtt_neg_info.get('cache') or {}).get('misses', 0)}` · skips: `{json.dumps(_rtt_neg_info.get('skip_counts') or {})}`"
        )
    else:
        lines.append(f"- Enabled: `{_rtt_cfg_rep.get('enabled')}` · provider: `{_rtt_cfg_rep.get('provider')}` · "
                     f"base_tier: `{_rtt_cfg_rep.get('base_tier')}` · count/doc: `{_rtt_cfg_rep.get('count')}` · "
                     f"pivots: `{json.dumps(_rtt_cfg_rep.get('pivots') or [], ensure_ascii=False)}` · "
                     f"generated: `{_rtt_neg_info.get('total_generated', 0)}` / requested `{_rtt_neg_info.get('total_requested', 0)}` "
                     f"(shortfall `{_rtt_neg_info.get('total_shortfall', 0)}`) · docs covered: `{_rtt_neg_info.get('docs_covered', 0)}`/"
                     f"`{_rtt_neg_info.get('docs_total', 0)}` · attempts: `{_rtt_neg_info.get('attempts_total', 0)}` · "
                     f"cache hits/misses: `{( _rtt_neg_info.get('cache') or {}).get('hits', 0)}`/"
                     f"`{( _rtt_neg_info.get('cache') or {}).get('misses', 0)}` · skips: `{json.dumps(_rtt_neg_info.get('skip_counts') or {})}`")
    lines.append(f"- Model versions ({len(_rtt_neg_info.get('model_versions') or {})} direction(s)): "
                 f"`{json.dumps(_rtt_neg_info.get('model_versions') or {}, ensure_ascii=False)}` · by pivot: "
                 f"`{json.dumps(_rtt_neg_info.get('by_pivot') or {})}` · by base tier: `{json.dumps(_rtt_neg_info.get('by_base_tier') or {})}`")
    if _rtt_typed:
        lines.append(
            f"- Typed RTT breakdown: by type `{json.dumps(_rtt_neg_info.get('by_type') or {})}` · by hops "
            f"`{json.dumps(_rtt_neg_info.get('by_hops') or {})}` · by pivot chain `{json.dumps(_rtt_neg_info.get('by_pivot_chain') or {})}` · "
            f"by lang `{json.dumps(_rtt_neg_info.get('by_lang') or {})}` · type stats `{json.dumps(_rtt_neg_info.get('type_stats') or {})}` · "
            f"hop stats `{json.dumps(_rtt_neg_info.get('hop_stats') or {})}`"
        )
    if _rtt_selection:
        lines.append(
            f"- Selection (multi-sentence distinct paragraphs): plans/doc `{_rtt_neg_info.get('plans_per_doc')}` · "
            f"selection config `{json.dumps(_rtt_neg_info.get('selection_config') or _rtt_cfg_rep.get('selection') or {}, ensure_ascii=False)}` · "
            f"by density tier `{json.dumps(_rtt_neg_info.get('by_density_tier') or {})}` · by segment count "
            f"`{json.dumps(_rtt_neg_info.get('by_segment_count') or {})}` · by type×tier "
            f"`{json.dumps(_rtt_neg_info.get('by_type_density_tier') or {})}` · tier stats "
            f"`{json.dumps(_rtt_neg_info.get('tier_stats') or {})}` · segment stats "
            f"`{json.dumps(_rtt_neg_info.get('segment_stats') or {})}` · plan pairing "
            f"`{json.dumps(_rtt_neg_info.get('plan_pairing') or {})}`"
        )
    if _rtt_per_doc:
        lines.append("")
        if _rtt_typed:
            lines.append(_md_table(
                ["doc_id", "lang", "requested", "generated", "shortfall", "attempts", "skip reasons",
                 "pivots", "pivot chains", "by type", "by hops",
                 *(["by density tier", "by segment count"] if _rtt_selection else []),
                 "record ids"],
                [[did, st.get("lang"), st.get("requested"), st.get("generated"), st.get("shortfall"), st.get("attempts_total"),
                  json.dumps(st.get("skip_counts") or {}), json.dumps(st.get("pivot_counts") or {}),
                  json.dumps(st.get("pivot_chain_counts") or {}), json.dumps(st.get("by_type") or {}),
                  json.dumps(st.get("by_hops") or {}),
                  *([json.dumps(st.get("by_density_tier") or {}),
                     json.dumps(st.get("by_segment_count") or {})] if _rtt_selection else []),
                  ", ".join(st.get("record_ids") or [])]
                 for did, st in sorted(_rtt_per_doc.items())],
            ))
        else:
            lines.append(_md_table(
                ["doc_id", "lang", "requested", "generated", "shortfall", "attempts", "skip reasons", "pivots", "record ids"],
                [[did, st.get("lang"), st.get("requested"), st.get("generated"), st.get("shortfall"), st.get("attempts_total"),
                  json.dumps(st.get("skip_counts") or {}), json.dumps(st.get("pivot_counts") or {}), ", ".join(st.get("record_ids") or [])]
                 for did, st in sorted(_rtt_per_doc.items())],
            ))
        lines.append("")
    lines.append("- Pending-audit warning: all `rtt_perturbed` rows and `rtt_negative` triplet payloads are **pending "
                 "independent audit, not gold**, with no typed MQM error labels or scores; never merge them into gold MQM "
                 "statistics without stratification. Per-document stats/attempt skip reasons/model versions are in "
                 "`manifest.json` → `negatives.rtt_perturbation`.")
    lines.append("")
    lines.append("## Sampled language pairs (balanced, deterministic)")
    lines.append("")
    lines.append(f"- Total possible ordered pairs (`s≠t`): {samp['total_possible_pairs']} · sampled pairs: {samp['n_pairs_sampled']} ({samp['pairs_per_anchor']} per anchor) · seed {samp['seed']}")
    lines.append(f"- Source-language pair counts: {json.dumps(samp['source_pair_counts'])} · target-language pair counts: {json.dumps(samp['target_pair_counts'])}")
    lines.append("")
    lines.append(_md_table(["anchor_id", "s→t", "source roles", "positive tiers", "triplets"], [
        [p["anchor_id"], f"{p['source_lang']}→{p['target_lang']}", ", ".join(p["source_roles"]), ", ".join(p["positive_tiers"]), p["n_triplets"]]
        for p in samp["pairs"]
    ]))
    lines.append("")
    if samp.get("skipped_combos"):
        lines.append(f"- Skipped combos (insufficient negative pool or unavailable): {json.dumps(samp['skipped_combos'], ensure_ascii=False)}")
        lines.append("")
    lines.append("## Candidate counts")
    lines.append("")
    lines.append(_md_table(["candidate_kind", "rows"], [[k, v] for k, v in sorted(manifest["counts"]["by_candidate_kind"].items())]))
    lines.append("")
    lines.append(_md_table(["perturbed complexity", "rows"], [[k, v] for k, v in sorted(manifest["counts"].get("by_complexity", {}).items())]))
    lines.append("")
    lines.append(_md_table(["injected errors per perturbed row", "rows"], [[k, v] for k, v in sorted(manifest["counts"].get("by_error_count", {}).items())]))
    lines.append("")
    lines.append(_md_table(["label_status", "rows"], [[k, v] for k, v in sorted(manifest["counts"]["by_label_status"].items())]))
    lines.append("")
    lines.append(_md_table(["lang", "candidate rows"], [[k, v] for k, v in sorted(manifest["counts"]["by_lang"].items())]))
    lines.append("")
    lines.append("## Triplet counts")
    lines.append("")
    lines.append(_md_table(["source_role", "triplets"], [[k, v] for k, v in sorted(manifest["counts"]["by_source_role"].items())]))
    lines.append("")
    lines.append(_md_table(["positive_tier", "triplets"], [[k, v] for k, v in sorted(manifest["counts"]["by_positive_tier"].items())]))
    lines.append("")
    lines.append(_md_table(["negative complexity", "triplets"], [[k, v] for k, v in sorted(manifest["counts"].get("by_triplet_negative_complexity", {}).items())]))
    lines.append("")
    lines.append(_md_table(["negative errors", "triplets"], [[k, v] for k, v in sorted(manifest["counts"].get("by_triplet_negative_error_count", {}).items())]))
    lines.append("")
    _scounts_rep = samp.get("counts") or {}
    if _scounts_rep.get("by_rtt_type") or _scounts_rep.get("by_rtt_hops"):
        lines.append(_md_table(["RTT type (triplets)", "triplets"], [
            [k, v] for k, v in sorted((_scounts_rep.get("by_rtt_type") or {}).items())
        ]))
        lines.append("")
        lines.append(_md_table(["RTT hops (triplets)", "triplets"], [
            [k, v] for k, v in sorted((_scounts_rep.get("by_rtt_hops") or {}).items(), key=lambda kv: int(kv[0]))
        ]))
        lines.append("")
    lines.append(f"- Negative quota: `negatives_per_positive={samp.get('negatives_per_positive', 0)}` · `multi_negatives_per_positive={samp.get('multi_negatives_per_positive', 0)}` · `rtt_negatives_per_positive={samp.get('rtt_negatives_per_positive', 0)}` · quota fallbacks: {json.dumps(samp.get('quota_fallbacks', {}))}")
    _tk = manifest['counts'].get('by_triplet_negative_kind') or {}
    lines.append(f"- Triplet negative kind: deterministic gold `{_tk.get('deterministic_gold', 0)}` · "
                 f"LLM pending-audit `{_tk.get('llm_pending_audit', 0)}` · RTT pending-audit `{_tk.get('rtt_pending_audit', 0)}` "
                 "(LLM-negative triplets have `llm_negative`; RTT-negative triplets have `rtt_negative`; neither has "
                 "`gold_negative` and neither is gold)")
    lines.append("")
    lines.append(_md_table(["negative_op", "triplets"], [[k, v] for k, v in sorted(manifest["counts"]["by_negative_op"].items(), key=lambda kv: (-kv[1], kv[0]))]))
    lines.append("")
    lines.append(_md_table(["source→target", "triplets"], [[k, v] for k, v in sorted(manifest["counts"]["by_pair"].items())]))
    lines.append("")
    lines.append(_md_table(["direction", "triplets"], [[k, v] for k, v in sorted(manifest["counts"]["by_direction"].items())]))
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append(_md_table(["file", "rows", "bytes", "sha256"], [
        [f, info["rows"], info["bytes"], info["sha256"]] for f, info in manifest["files"].items()
    ]))
    lines.append("")
    lines.append("## Label trust levels")
    lines.append("")
    lines.append(_md_table(["label_status", "meaning"], [[k, v] for k, v in manifest["label_trust"].items()]))
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("uv sync --locked")
    lines.append("uv run pytest -q")
    lines.append(f"uv run synth-mqm build-triplets {manifest.get('reproduce_args', '')}")
    lines.append(f"uv run synth-mqm build-triplets {manifest.get('reproduce_args_replay', '')}")
    lines.append(f"uv run python scripts\\validate_triplets.py \"{manifest['config']['out_dir']}\"")
    lines.append(f"uv run python scripts\\export_dataset.py \"{manifest['config']['out_dir']}\"")
    lines.append("```")
    lines.append("")
    lines.append("See `manifest.json` for config/sampling/negatives/counts/hashes/usage, `triplets.jsonl` for the sampled triplets, `candidates.jsonl` for the full candidate pool, `anchors.jsonl`/`documents.jsonl` for attribution, and `reader.html` for a browsable overview.")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------
# reader.html
# ------------------------------------------------------------------------------------------------


def _excerpt(text: str, limit: int = 1100) -> str:
    t = str(text or "")
    return t if len(t) <= limit else t[:limit].rstrip() + " …"


def _marked_negative(row: dict[str, Any]) -> str:
    """Escaped negative text excerpt with all error spans highlighted (deterministic gold or LLM pending-audit)."""
    text = str(row.get("negative_text") or "")
    gold = row.get("gold_negative") if isinstance(row.get("gold_negative"), dict) else {}
    llm = row.get("llm_negative") if isinstance(row.get("llm_negative"), dict) else {}
    errs = [e for e in (gold.get("errors") or llm.get("errors") or []) if isinstance(e, dict)]
    spans: list[tuple[int, int, dict[str, Any]]] = []
    for e in errs:
        s, en = int(e.get("span_start") or 0), int(e.get("span_end") or 0)
        if 0 <= s <= en <= len(text):
            spans.append((s, en, e))
    if not spans:
        return html.escape(_excerpt(text))
    spans.sort(key=lambda x: (x[0], x[1]))
    first_s = spans[0][0]
    last_e = max(en for _, en, _ in spans)
    start_ctx = max(0, first_s - 360)
    end_ctx = min(len(text), max(last_e + 360 if last_e - first_s <= 1000 else first_s + 1100, start_ctx + 1100))
    res = []
    if start_ctx > 0:
        res.append("… ")
    cursor = start_ctx
    for s, en, e in spans:
        if s < start_ctx or en > end_ctx or s < cursor:
            continue
        res.append(html.escape(text[cursor:s]))
        if en > s:
            res.append("<mark>" + html.escape(text[s:en]) + "</mark>")
        else:
            removed = e.get("removed_text") or ""
            res.append("<mark class=\"del\">⟦removed: " + html.escape(str(removed)) + "⟧</mark>")
        cursor = en
    res.append(html.escape(text[cursor:end_ctx]))
    if end_ctx < len(text):
        res.append(" …")
    return "".join(res)


def render_triplets_reader(out_dir: Path) -> Path:
    """Simple self-contained HTML reader: provenance, roles, triplet counts and sampled triplets."""
    from .reader import CSS, esc

    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    triplets = [json.loads(line) for line in (out_dir / "triplets.jsonl").open(encoding="utf-8")]
    anchors = [json.loads(line) for line in (out_dir / "anchors.jsonl").open(encoding="utf-8")]
    rows = [json.loads(line) for line in (out_dir / "candidates.jsonl").open(encoding="utf-8")]
    counts = manifest["counts"]
    llm = manifest["llm"]
    acq = manifest["acquisition"]
    parts: list[str] = []
    extra_css = ".doc .body .meta { font-size:12.5px; color:#6b7280; margin:10px 0 12px; }"
    parts.append("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    parts.append(f"<title>synth-mqm triplets reader — {esc(manifest['name'])}</title><style>{CSS}{extra_css}</style></head><body>")
    parts.append("<header class='top'>")
    parts.append(f"<h1>synth-mqm triplets reader — {esc(manifest['name'])}</h1>")
    parts.append(f"<p>Multilingual all-to-all triplets · languages {esc(', '.join(manifest['languages']))} · English anchor only for BETTER improvements (no BETTER for English) · CC BY-SA 4.0 · created {esc(manifest['created_utc'])}</p>")
    backend = manifest["config"]["backend"]
    provider = llm.get("provider")
    if isinstance(provider, list):
        provider = ", ".join(str(x) for x in provider)
    parts.append(f"<p>BETTER backend: <b>{esc(backend)}</b> · model {esc(llm.get('model'))} · provider {esc(provider or 'n/a')} · "
                 f"requests {llm.get('requests', 0)} (accepted {llm.get('accepted', 0)}, rejected {llm.get('rejected', 0)}, cached {llm.get('cached_hits', 0)}) · "
                 f"cost USD {llm.get('cost_usd', 0.0)} · improve prompt {esc(manifest['prompt_versions']['improve'])} · "
                 f"perturb prompt {esc(manifest['prompt_versions'].get('perturb') or 'n/a')} · "
                 f"LLM-perturb orphaned accepted calls: generation {llm.get('llm_perturb_orphaned_accepted_calls', 0)}, "
                 f"verification {llm.get('llm_perturb_verify_orphaned_accepted_calls', 0)} · "
                 f"perturb verify prompt {esc(manifest['prompt_versions'].get('perturb_verify') or 'n/a')} · "
                 "judge not run (Phase 2)</p>")
    subs = acq.get("substitutions") or []
    parts.append(f"<p>Human translations = current Wikipedia article revisions (plain-text extracts via MediaWiki API, snapshot {esc(acq.get('snapshot'))}); "
                 f"titles: {esc(', '.join(manifest['acquisition']['titles']))}"
                 + (f" · substitutions: {esc(json.dumps(subs, ensure_ascii=False))}" if subs else "") + "</p>")
    parts.append("</header><div class='wrap'>")
    parts.append("<div class='stats'>")
    complexity_counts = counts.get("by_complexity") or {}
    for label, val in (("anchors", counts["total_anchors"]), ("documents", counts["total_documents"]),
                       ("candidate rows", counts["total_candidates"]), ("triplets", counts["total_triplets"]),
                       ("sampled pairs", manifest["sampling"]["n_pairs_sampled"]),
                       ("single negatives", complexity_counts.get("single", 0)),
                       ("multi negatives", complexity_counts.get("multi", 0)),
                       ("LLM negatives (pending audit)", counts.get("llm_perturbed_total", 0)),
                       ("RTT negatives (pending audit)", counts.get("rtt_perturbed_total", 0))):
        parts.append(f"<div class='stat'><div class='v'>{val}</div><div class='l'>{esc(label)}</div></div>")
    parts.append("</div>")
    neg_obj = manifest.get("negatives") or {}
    _ne_swap_policy_rd = ((manifest.get("config") or {}).get("multi_perturbation") or {}).get("ne_swap_policy")
    if _ne_swap_policy_rd:
        parts.append(
            "<p class='note'><b>Strict <code>ne_swap</code> policy "
            f"<code>{esc(_ne_swap_policy_rd)}</code>:</b> deterministic <code>ne_swap</code> only swaps strict, "
            "comparable proper-name entities (proper-name shape/acronyms with internal particles, no CJK/mixed "
            "scripts, &lt;=4 tokens / &lt;=45 chars, no shared normalized token, comparable shape/length/script); "
            "rows containing <code>ne_swap</code> carry <code>provenance.ne_swap_policy</code>; candidates without "
            "a valid pair are skipped. Deterministic heuristic proper-name filter, not a full NER; legacy datasets "
            "without policy/marker remain accepted.</p>"
        )
    _text_policy_rd = ((manifest.get("config") or {}).get("multi_perturbation") or {}).get("text_policy")
    if _text_policy_rd:
        parts.append(
            "<p class='note'><b>Strict deterministic text policy "
            f"<code>{esc(_text_policy_rd)}</code>:</b> new deterministic rows carry "
            "<code>provenance.text_policy</code>; ordinal/date-aware sentence splitting, quote-balanced prose "
            "eligibility, citation/reference/URL/DOI/ISBN/archive-footer/book-title skip checks, CJK token skips "
            "for <code>word_drop</code>/<code>char_typo</code>, substantive-only clean <code>parenthetical_delete</code>, "
            "and strict-prose <code>unrelated_insert</code> pool. Heuristic, not a full parser; legacy datasets "
            "without policy/marker remain accepted.</p>"
        )
    _noop_better_rd = (manifest.get("config") or {}).get("exclude_noop_better")
    _better_rd = manifest.get("better") or {}
    if _noop_better_rd is True:
        parts.append(
            "<p class='note'><b>No-op BETTER exclusion "
            "(<code>triplets.exclude_noop_better=true</code>):</b> zero-effective-edit BETTER responses "
            "(<code>edits</code> empty/all-noop or <code>improved_text == TARGET</code>) are rejected with reason "
            "<code>no_op_better_rejected</code> (<code>no_effective_edits</code>); no better row is emitted and "
            "source/positive/negative-base selection falls back to the human row. Valid BETTER rows carry "
            f"<code>no_op_better=false</code>; no-op rejected requests: {_better_rd.get('no_op_rejected', 0)} "
            f"({esc(json.dumps(_better_rd.get('no_op_rejected_by_lang') or {}, ensure_ascii=False))}). Legacy "
            "datasets without the policy key remain accepted.</p>"
        )
    groups_rd = manifest.get("groups") or {}
    if groups_rd:
        gc_rd = groups_rd.get("counts") or {}
        gd_rd = groups_rd.get("docs_with_items") or {}
        gf_rd = groups_rd.get("subset_files") or {}
        parts.append("<h3 class='sec-title'>Candidate groups / HF subsets (stable order)</h3>")
        parts.append("<p class='note'>Each non-empty group is a Hugging Face subset and an exact deterministic-order "
                     "partition of <code>candidates.jsonl</code>; <code>subsets/document_groups.jsonl</code> records "
                     "per-document metadata, <code>group_counts</code> and <code>group_record_ids</code>. English "
                     "documents have 0 <code>better</code> items (<code>better</code> is non-English only) but can have "
                     "<code>negative_llm</code> items from LLM perturbations of their human/anchor base row and "
                     "<code>negative_rtt</code> items from local Argos round-trip-translation negatives (pending audit, "
                     "no typed gold labels). "
                     "Per-document count stats (min/median/max): "
                     + esc(", ".join(
                         f"{g}={ (groups_rd.get('per_doc_count_stats') or {}).get(g, {}).get('min', 0) }/"
                         f"{(groups_rd.get('per_doc_count_stats') or {}).get(g, {}).get('median', 0)}/"
                         f"{(groups_rd.get('per_doc_count_stats') or {}).get(g, {}).get('max', 0)}"
                         for g in (groups_rd.get("order") or [])
                     ))
                     + ".</p>")
        parts.append("<table class='edits'><tr><th>group</th><th>rows</th><th>docs with items</th><th>subset file</th></tr>")
        for g in (groups_rd.get("order") or []):
            parts.append(f"<tr><td><code>{esc(g)}</code></td><td>{gc_rd.get(g, 0)}</td>"
                         f"<td>{gd_rd.get(g, 0)}</td><td><code>{esc(gf_rd.get(g, '—'))}</code></td></tr>")
        parts.append("</table>")
    counts_mode = neg_obj.get("mode") == "counts"
    if counts_mode:
        per_n_r = ((neg_obj.get("multi_perturbation") or {}).get("per_n") or {})
        parts.append("<h3 class='sec-title'>Per-error-count negatives (counts mode; no op repetition)</h3>")
        parts.append("<p class='note'>Counts mode: n-perturbation = n distinct ops in canonical order (unordered op subsets); "
                     "no <code>(base, op-subset)</code> repeat and no duplicate candidate text per base across all n. "
                     "<code>all</code> enumerates every op subset per base; numeric N samples distinct valid rows seeded round-robin "
                     "without replacement; shortfall/exhausted are recorded honestly. Per-n details (per-base pool sizes, attempts, "
                     "skip reasons, ordered combo counts) are in <code>manifest.json</code> → <code>negatives.multi_perturbation.per_n</code>.</p>")
        parts.append("<table class='edits'><tr><th>n</th><th>mode/value</th><th>requested</th><th>generated</th><th>shortfall</th>"
                     "<th>exhausted</th><th>total combos</th><th>combos attempted</th><th>attempts</th><th>bases covered</th><th>skip reasons</th></tr>")
        for n_key, st in sorted(per_n_r.items(), key=lambda kv: int(kv[0])):
            parts.append(f"<tr><td>{esc(n_key)}</td><td>{esc(st.get('mode'))}={esc(st.get('value'))}</td>"
                         f"<td>{esc(st.get('requested'))}</td><td>{st.get('generated')}</td><td>{st.get('shortfall')}</td>"
                         f"<td>{esc(st.get('exhausted'))}</td><td>{st.get('total_possible_combinations')}</td>"
                         f"<td>{st.get('combinations_attempted')}</td><td>{st.get('attempts_total')}</td>"
                         f"<td>{st.get('bases_covered')}</td><td>{esc(json.dumps(st.get('skip_counts') or {}, ensure_ascii=False))}</td></tr>")
        parts.append("</table>")
    elif neg_obj.get("mode") == "strength_tiers":
        mneg_sr = neg_obj.get("multi_perturbation") or {}
        ptier_sr = mneg_sr.get("per_tier") or {}
        parts.append("<h3 class='sec-title'>Strength-tier deterministic negatives (multi_perturbation.strength_tiers)</h3>")
        parts.append("<p class='note'>Strength-tier mode: each tier allocates its dataset-wide count evenly across n in "
                     "[lo,hi] (first remainder values ascending get +1). n=1 uses the single-error schema; n&gt;=2 composes "
                     "canonical op subsets sequentially with mapped non-overlapping gold spans; tiers with "
                     "<code>distinct_sentences=true</code> reject candidates whose errors do not map to distinct final-candidate "
                     "sentences (<code>not_distinct_sentences</code> skip + bounded retries). Rows carry "
                     "<code>perturbation_tier</code> and <code>provenance.selection='strength_tiers'</code>; triplets copy "
                     "<code>perturbation_tier</code> into the row and <code>gold_negative</code>. Per-tier/per-n stats in "
                     "<code>manifest.json</code> &rarr; <code>negatives.multi_perturbation.per_tier</code>/<code>per_n</code>.</p>")
        parts.append("<table class='edits'><tr><th>tier</th><th>errors</th><th>count</th><th>distinct_sentences</th>"
                     "<th>requested_by_n</th><th>generated_by_n</th><th>generated</th><th>shortfall</th><th>exhausted</th>"
                     "<th>attempts</th><th>skip reasons</th></tr>")
        for tname, st in sorted(ptier_sr.items()):
            parts.append(f"<tr><td>{esc(tname)}</td><td>{esc(json.dumps(st.get('errors_range')))}</td>"
                         f"<td>{st.get('count')}</td><td>{esc(st.get('distinct_sentences'))}</td>"
                         f"<td>{esc(json.dumps(st.get('requested_by_n') or {}))}</td>"
                         f"<td>{esc(json.dumps(st.get('generated_by_n') or {}))}</td>"
                         f"<td>{st.get('generated')}</td><td>{st.get('shortfall')}</td><td>{esc(st.get('exhausted'))}</td>"
                         f"<td>{st.get('attempts_total')}</td>"
                         f"<td>{esc(json.dumps(st.get('skip_counts') or {}, ensure_ascii=False))}</td></tr>")
        parts.append("</table>")
    llm_neg_r = neg_obj.get("llm_perturbation") or {}
    llm_per_n = llm_neg_r.get("per_n") or {}
    parts.append("<h3 class='sec-title'>LLM perturbation negatives (pending audit, NOT gold)</h3>")
    parts.append("<p class='note'><b>Pending audit:</b> LLM-perturbed negatives are labelled "
                 "<code>llm_generated_pending_audit</code> (base rows per <code>llm_perturbation.base_tier</code>: "
                 "<code>better</code> chooses the better row when available else human, so English uses its human row; "
                 "<code>human</code> only human; <code>both</code> both human and better; n distinct LLM ops in canonical order; "
                 "n=1 single edit, n&gt;=2 sequential composition with mapped spans). Deterministic MetaDocEval-inspired QC "
                 "(per-op character Levenshtein-ratio thresholds, edit-shape/word-count checks) and optional independent "
                 "second-pass verifier calls (<code>llm_perturb_verify</code>) are recorded per edit; requested LLM error "
                 "types/spans/scores are mechanically verified and replayable from <code>annotations.llm.edits</code>, but "
                 "they are <b>not gold_by_construction</b>. Triplets referencing these rows carry <code>llm_negative</code> "
                 "(pending label) and no <code>gold_negative</code>. <code>all</code> can be enormous (combinations × "
                 "generation/verifier calls); numeric N samples distinct combos seeded round-robin without replacement "
                 "(honest shortfall/exhausted). "
                 f"Enabled: <code>{esc(llm_neg_r.get('enabled'))}</code> · base_tier: <code>{esc(llm_neg_r.get('base_tier', (manifest.get('config') or {}).get('llm_perturbation', {}).get('base_tier')))}</code> · verify: <code>{esc(llm_neg_r.get('verify', (manifest.get('config') or {}).get('llm_perturbation', {}).get('verify')))}</code> · "
                 f"generated: {llm_neg_r.get('total_generated', 0)} "
                 f"(single {llm_neg_r.get('total_generated_single', 0)}, multi {llm_neg_r.get('total_generated_multi', 0)}) · "
                 f"orphaned accepted calls: generation {llm_neg_r.get('orphaned_accepted_calls', 0)}, "
                 f"verification {llm_neg_r.get('verify_orphaned_accepted_calls', 0)}.</p>")
    if llm_per_n:
        parts.append("<table class='edits'><tr><th>n</th><th>mode/value</th><th>requested</th><th>generated</th><th>shortfall</th>"
                     "<th>exhausted</th><th>total combos</th><th>combos attempted</th><th>generation attempts</th>"
                     "<th>gen acc/skip/rej</th><th>verifier attempts</th><th>verify acc/skip/rej</th>"
                     "<th>orphaned gen/verify</th><th>bases covered</th><th>skip reasons</th></tr>")
        for n_key, st in sorted(llm_per_n.items(), key=lambda kv: int(kv[0])):
            lc = st.get("llm_calls") or {}
            vc = st.get("verify_calls") or {}
            parts.append(f"<tr><td>{esc(n_key)}</td><td>{esc(st.get('mode'))}={esc(st.get('value'))}</td>"
                         f"<td>{esc(st.get('requested'))}</td><td>{st.get('generated', 0)}</td><td>{st.get('shortfall', 0)}</td>"
                         f"<td>{esc(st.get('exhausted'))}</td><td>{st.get('total_possible_combinations', 0)}</td>"
                         f"<td>{st.get('combinations_attempted', 0)}</td><td>{st.get('attempts_total', 0)}</td>"
                         f"<td>{lc.get('accepted', 0)}/{lc.get('skipped', 0)}/{lc.get('rejected', 0)}</td>"
                         f"<td>{st.get('verify_attempts_total', 0)}</td>"
                         f"<td>{vc.get('accepted', 0)}/{vc.get('skipped', 0)}/{vc.get('rejected', 0)}</td>"
                         f"<td>{st.get('orphaned_accepted_calls', 0)}/{st.get('verify_orphaned_accepted_calls', 0)}</td>"
                         f"<td>{st.get('bases_covered', 0)}</td>"
                         f"<td>{esc(json.dumps(st.get('skip_counts') or {}, ensure_ascii=False))}</td></tr>")
        parts.append("</table>")
    if llm_neg_r.get("mode") == "strength_tiers":
        lstr_r = llm_neg_r.get("strength_tiers_config") or {}
        lpt_r = llm_neg_r.get("per_tier") or {}
        parts.append("<h3 class='sec-title'>LLM strength-tier negatives (llm_perturbation.strength_tiers; pending audit, NOT gold)</h3>")
        parts.append(f"<p class='note'>Strength tiers config: <code>{esc(json.dumps(lstr_r, ensure_ascii=False))}</code>. "
                     "Tier counts are dataset-wide and evenly allocated across edit ranges; each row reuses the existing "
                     "per-n generation/QC/verifier machinery, carries <code>perturbation_tier</code> and "
                     "<code>provenance.selection='strength_tiers'</code>, and triplets copy <code>perturbation_tier</code> "
                     "into the row and <code>llm_negative</code>; labels stay <code>llm_generated_pending_audit</code>.</p>")
        parts.append("<table class='edits'><tr><th>tier</th><th>edits</th><th>count</th><th>requested_by_n</th>"
                     "<th>generated_by_n</th><th>generated</th><th>shortfall</th><th>exhausted</th><th>attempts</th>"
                     "<th>verify_attempts</th><th>llm_calls acc/skip/rej</th><th>orphaned gen/verify</th>"
                     "<th>skip reasons</th></tr>")
        for tname, st in sorted(lpt_r.items()):
            lc = st.get("llm_calls") or {}
            vc = st.get("verify_calls") or {}
            parts.append(f"<tr><td>{esc(tname)}</td><td>{esc(json.dumps(st.get('edits_range')))}</td>"
                         f"<td>{st.get('count')}</td><td>{esc(json.dumps(st.get('requested_by_n') or {}))}</td>"
                         f"<td>{esc(json.dumps(st.get('generated_by_n') or {}))}</td>"
                         f"<td>{st.get('generated')}</td><td>{st.get('shortfall')}</td><td>{esc(st.get('exhausted'))}</td>"
                         f"<td>{st.get('attempts_total')}</td><td>{st.get('verify_attempts_total')}</td>"
                         f"<td>{lc.get('accepted', 0)}/{lc.get('skipped', 0)}/{lc.get('rejected', 0)}</td>"
                         f"<td>{st.get('orphaned_accepted_calls', 0)}/{st.get('verify_orphaned_accepted_calls', 0)}</td>"
                         f"<td>{esc(json.dumps(st.get('skip_counts') or {}, ensure_ascii=False))}</td></tr>")
        parts.append("</table>")
    rtt_neg_r = neg_obj.get("rtt_perturbation") or {}
    rtt_per_doc = rtt_neg_r.get("per_doc") or {}
    rtt_typed_reader = isinstance((rtt_neg_r.get("config") or {}).get("types"), dict)
    rtt_selection_reader = isinstance((rtt_neg_r.get("config") or {}).get("selection"), dict)
    parts.append("<h3 class='sec-title'>Round-trip-translation (RTT) negatives (pending audit, NOT gold)</h3>")
    rtt_typed_html = (
        " Typed entries (<code>rtt_perturbation.types</code>): <code>single_round</code> (1 pivot), "
        "<code>multi_hop</code> (2-4 intermediate distinct pivots; chain lang→p1→…→ph→lang), and "
        "<code>low_resource</code> (1 hop through curated low-resource Argos pivots; non-English pairs relay via "
        "installed a→en + en→b packs with deterministic composite model descriptors). Rows store "
        "<code>rtt_type</code>, <code>hops</code>, <code>pivot_chain</code>, <code>hop_directions</code>, "
        "<code>hop_outputs</code>, and per-hop <code>models</code>; triplets copy <code>rtt_type</code>/"
        "<code>hops</code>/<code>pivot_chain</code> into <code>rtt_negative</code>."
        if rtt_typed_reader else ""
    )
    if rtt_selection_reader:
        rtt_typed_html += (
            " Multi-sentence selection (<code>rtt_perturbation.selection</code>): density tiers expand into P paired "
            "plans per document; every enabled type emits up to one row per plan sharing <code>selection_plan_id</code>, "
            "<code>density_tier</code>, <code>target_sentences</code> and initial selection. Rows store "
            "<code>segment_count</code> and <code>annotations.rtt.segments</code> (distinct paragraphs, risk metadata, "
            "per-segment <code>attempt</code>/<code>hop_outputs</code>); triplets copy <code>density_tier</code>/"
            "<code>selection_plan_id</code>/<code>segment_count</code> into <code>rtt_negative</code>."
        )
    parts.append("<p class='note'><b>Pending audit:</b> local Argos round-trip-translation negatives "
                 "(<code>candidate_kind=rtt_perturbed</code>, <code>group=negative_rtt</code>, "
                 "<code>label_status=rtt_generated_pending_audit</code>) translate a deterministic prose sentence "
                 "target → pivot → target with exact replayable segment offsets in <code>base_text</code>, ratio/"
                 "word-length filters, script sanity and per-base uniqueness. They carry <b>no typed MQM error labels or "
                 "scores</b> (<code>errors=[]</code>, <code>scores=null</code>) and are <b>not gold_by_construction</b>. "
                 "Triplets referencing them carry <code>rtt_negative</code> (pending label) and no <code>gold_negative</code>. "
                 + rtt_typed_html + " "
                 f"Enabled: <code>{esc(rtt_neg_r.get('enabled'))}</code> · provider: <code>{esc(rtt_neg_r.get('provider'))}</code> · "
                 f"base_tier: <code>{esc(rtt_neg_r.get('base_tier'))}</code> · count/doc: <code>{esc(rtt_neg_r.get('count'))}</code> · "
                 f"pivots: <code>{esc(json.dumps(rtt_neg_r.get('pivots') or [], ensure_ascii=False))}</code> · "
                 f"generated: {rtt_neg_r.get('total_generated', 0)}/{rtt_neg_r.get('total_requested', 0)} "
                 f"(shortfall {rtt_neg_r.get('total_shortfall', 0)}) · docs covered: {rtt_neg_r.get('docs_covered', 0)}/"
                 f"{rtt_neg_r.get('docs_total', 0)} · attempts: {rtt_neg_r.get('attempts_total', 0)} · "
                 f"cache hits/misses: {(rtt_neg_r.get('cache') or {}).get('hits', 0)}/{(rtt_neg_r.get('cache') or {}).get('misses', 0)} · "
                 f"model versions: <code>{esc(json.dumps(rtt_neg_r.get('model_versions') or {}, ensure_ascii=False))}</code>.</p>")
    if rtt_typed_reader:
        parts.append(
            "<p class='note'>Typed RTT breakdown: by type <code>"
            f"{esc(json.dumps(rtt_neg_r.get('by_type') or {}, ensure_ascii=False))}</code> · by hops <code>"
            f"{esc(json.dumps(rtt_neg_r.get('by_hops') or {}, ensure_ascii=False))}</code> · by pivot chain <code>"
            f"{esc(json.dumps(rtt_neg_r.get('by_pivot_chain') or {}, ensure_ascii=False))}</code> · type stats <code>"
            f"{esc(json.dumps(rtt_neg_r.get('type_stats') or {}, ensure_ascii=False))}</code> · hop stats <code>"
            f"{esc(json.dumps(rtt_neg_r.get('hop_stats') or {}, ensure_ascii=False))}</code>.</p>"
        )
    if rtt_selection_reader:
        parts.append(
            "<p class='note'>Selection RTT breakdown: plans/doc <code>"
            f"{esc(rtt_neg_r.get('plans_per_doc'))}</code> · by density tier <code>"
            f"{esc(json.dumps(rtt_neg_r.get('by_density_tier') or {}, ensure_ascii=False))}</code> · by segment count <code>"
            f"{esc(json.dumps(rtt_neg_r.get('by_segment_count') or {}, ensure_ascii=False))}</code> · tier stats <code>"
            f"{esc(json.dumps(rtt_neg_r.get('tier_stats') or {}, ensure_ascii=False))}</code> · segment stats <code>"
            f"{esc(json.dumps(rtt_neg_r.get('segment_stats') or {}, ensure_ascii=False))}</code> · plan pairing <code>"
            f"{esc(json.dumps(rtt_neg_r.get('plan_pairing') or {}, ensure_ascii=False))}</code>.</p>"
        )
    if rtt_per_doc:
        if rtt_typed_reader:
            parts.append("<table class='edits'><tr><th>doc_id</th><th>lang</th><th>requested</th><th>generated</th>"
                         "<th>shortfall</th><th>attempts</th><th>skip reasons</th><th>pivots</th><th>pivot chains</th>"
                         "<th>by type</th><th>by hops</th>"
                         + ("<th>by density tier</th><th>by segment count</th>" if rtt_selection_reader else "")
                         + "<th>record ids</th></tr>")
        else:
            parts.append("<table class='edits'><tr><th>doc_id</th><th>lang</th><th>requested</th><th>generated</th>"
                         "<th>shortfall</th><th>attempts</th><th>skip reasons</th><th>pivots</th><th>record ids</th></tr>")
        for did, st in sorted(rtt_per_doc.items()):
            base_cells = (
                f"<tr><td><code>{esc(did)}</code></td><td>{esc(st.get('lang'))}</td>"
                f"<td>{st.get('requested', 0)}</td><td>{st.get('generated', 0)}</td>"
                f"<td>{st.get('shortfall', 0)}</td><td>{st.get('attempts_total', 0)}</td>"
                f"<td>{esc(json.dumps(st.get('skip_counts') or {}, ensure_ascii=False))}</td>"
                f"<td>{esc(json.dumps(st.get('pivot_counts') or {}, ensure_ascii=False))}</td>"
            )
            if rtt_typed_reader:
                base_cells += (
                    f"<td>{esc(json.dumps(st.get('pivot_chain_counts') or {}, ensure_ascii=False))}</td>"
                    f"<td>{esc(json.dumps(st.get('by_type') or {}, ensure_ascii=False))}</td>"
                    f"<td>{esc(json.dumps(st.get('by_hops') or {}, ensure_ascii=False))}</td>"
                )
            if rtt_selection_reader:
                base_cells += (
                    f"<td>{esc(json.dumps(st.get('by_density_tier') or {}, ensure_ascii=False))}</td>"
                    f"<td>{esc(json.dumps(st.get('by_segment_count') or {}, ensure_ascii=False))}</td>"
                )
            parts.append(base_cells + f"<td>{esc(', '.join(st.get('record_ids') or []))}</td></tr>")
        parts.append("</table>")
    parts.append("<div class='note'><b>Roles.</b> Source role <code>anchor</code> = English anchor article (only when source lang is en). "
                 "Non-English sources are <code>human</code> (Wikipedia translation) or <code>better</code> (LLM minimal-edit improvement against the English anchor). "
                 "Positive tier is the target candidate type (<code>human</code> or <code>better</code>; en target only <code>human</code>). "
                 "Positives (<code>human</code>/<code>better</code>) are assumed-clean/claimed texts with no constructed gold MQM score "
                 "(residual errors may exist). Gold MQM annotations/scores exist only on negatives: deterministic perturbations of the "
                 "same base tier, single-error and multi-error (n distinct ops in canonical order, non-overlapping gold spans; "
                 "counts mode enumerates/samples per injected-error count), gold errors/scores by construction. "
                 "LLM-perturbed negatives (<code>llm_perturbed</code> / <code>llm_negative</code>) are pending audit and are NOT gold. "
                 "Round-trip-translation negatives (<code>rtt_perturbed</code> / <code>rtt_negative</code>) are pending audit, "
                 "have no typed MQM errors/scores, and are NOT gold. English never has a BETTER candidate.</div>")
    # counts tables
    parts.append("<h3 class='sec-title'>Counts by pair (source→target)</h3>")
    langs = manifest["languages"]
    parts.append("<table class='edits'><tr><th>s→t</th>" + "".join(f"<th>{esc(lg)}</th>" for lg in langs) + "<th>total</th></tr>")
    pair_counts = counts.get("by_pair") or {}
    for s in langs:
        row_cells = []
        tot = 0
        for t in langs:
            n = pair_counts.get(f"{s}->{t}", 0) if s != t else None
            if n:
                tot += n
            row_cells.append(f"<td>{'' if n is None else (n if n else '·')}</td>")
        parts.append(f"<tr><th>{esc(s)}</th>{''.join(row_cells)}<td><b>{tot}</b></td></tr>")
    parts.append("</table>")
    parts.append("<h3 class='sec-title'>Counts by source role / positive tier / negative op</h3>")
    parts.append("<table class='edits'><tr><th>source_role</th><th>triplets</th><th>positive_tier</th><th>triplets</th><th>negative_op</th><th>triplets</th></tr>")
    sr = sorted(counts["by_source_role"].items())
    pt = sorted(counts["by_positive_tier"].items())
    op = sorted(counts["by_negative_op"].items(), key=lambda kv: (-kv[1], kv[0]))
    for i in range(max(len(sr), len(pt), len(op))):
        cells = []
        for arr in (sr, pt, op):
            cells.extend([esc(arr[i][0]), arr[i][1]] if i < len(arr) else ["", ""])
        parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    parts.append("</table>")
    parts.append("<h3 class='sec-title'>Anchors &amp; sampled pairs</h3>")
    parts.append("<table class='edits'><tr><th>anchor_id</th><th>topic</th><th>English title</th><th>languages (title · revid · words)</th></tr>")
    for a in anchors:
        lang_bits = []
        for lg in langs:
            d = a["docs"][lg]
            lang_bits.append(f"<a href='{esc(d['url'])}' target='_blank' rel='noopener'>{esc(lg)}: {esc(d['title'])}</a> · rev {esc(d['revision_id'])} · {d['word_count']}w")
        parts.append(f"<tr><td><code>{esc(a['anchor_id'])}</code></td><td>{esc(a['topic'])}</td><td>{esc(a['source_title'])}</td><td>{'<br>'.join(lang_bits)}</td></tr>")
    parts.append("</table>")
    parts.append("<table class='edits'><tr><th>anchor_id</th><th>s→t</th><th>source roles</th><th>positive tiers</th><th>triplets</th></tr>")
    for p in manifest["sampling"]["pairs"]:
        parts.append(f"<tr><td><code>{esc(p['anchor_id'])}</code></td><td>{esc(p['source_lang'])}→{esc(p['target_lang'])}</td>"
                     f"<td>{esc(', '.join(p['source_roles']))}</td><td>{esc(', '.join(p['positive_tiers']))}</td><td>{p['n_triplets']}</td></tr>")
    parts.append("</table>")
    # triplets
    parts.append(f"<h3 class='sec-title'>Sampled triplets ({len(triplets)}) — excerpts; full texts in triplets.jsonl / candidates.jsonl</h3>")
    by_anchor: dict[str, list[dict[str, Any]]] = {}
    for t in triplets:
        by_anchor.setdefault(t["anchor_id"], []).append(t)
    for aid, items in by_anchor.items():
        parts.append(f"<h3 class='sec-title'>{esc(aid)} — {len(items)} triplets</h3>")
        for t in items:
            llm_neg = t.get("llm_negative") if isinstance(t.get("llm_negative"), dict) else None
            rtt_neg = t.get("rtt_negative") if isinstance(t.get("rtt_negative"), dict) else None
            if llm_neg is not None:
                errs_src = [e for e in (llm_neg.get("errors") or []) if isinstance(e, dict)]
                scores_src = llm_neg.get("scores") or {}
                label_badge = "<span class='badge pe'>negative: LLM pending audit (NOT gold)</span>"
                weight_prefix = "pending-audit penalty"
            elif rtt_neg is not None:
                errs_src = []
                scores_src = {}
                label_badge = "<span class='badge pe'>negative: RTT pending audit (NOT gold)</span>"
                weight_prefix = "RTT pivot"
            else:
                errs_src = [e for e in ((t.get("gold_negative") or {}).get("errors") or []) if isinstance(e, dict)]
                scores_src = (t.get("gold_negative") or {}).get("scores") or {}
                label_badge = "<span class='badge'>negative: deterministic gold</span>"
                weight_prefix = "gold penalty"
            e = errs_src[0] if errs_src else {}
            gold = scores_src
            if rtt_neg is not None:
                if "rtt_type" in rtt_neg or "pivot_chain" in rtt_neg:
                    weight_txt = (
                        f"RTT {esc(rtt_neg.get('rtt_type'))} hops={esc(rtt_neg.get('hops'))} "
                        f"chain={'→'.join(str(p) for p in (rtt_neg.get('pivot_chain') or []))} · "
                        "pending audit (no typed MQM errors/scores)"
                    )
                else:
                    weight_txt = f"RTT pivot {esc(rtt_neg.get('pivot'))} · pending audit (no typed MQM errors/scores)"
                meta_txt = (f"negative row <code>{esc(t['negative_record_id'])}</code> · RTT pending-audit negative "
                            f"(no typed error span/weight) · ")
            else:
                weight_txt = f"{weight_prefix} {gold.get('penalty_total')} · {esc(e.get('type'))} · {esc(e.get('severity'))}"
                meta_txt = (f"negative row <code>{esc(t['negative_record_id'])}</code> · error span "
                            f"{e.get('span_start')}:{e.get('span_end')} · weight {e.get('weight')} · ")
            parts.append("<details class='doc'><summary><span class='arrow'>▸</span>"
                         f"<code>{esc(t['triplet_id'])}</code> "
                         f"<span class='badge'>{esc(t['source_lang'])}→{esc(t['target_lang'])}</span>"
                         f"<span class='badge eng'>source: {esc(t['source_role'])}</span>"
                         f"<span class='badge pe'>positive: {esc(t['positive_tier'])}</span>"
                         f"<span class='badge'>{esc(t['negative_op'])}</span>"
                         f"{label_badge}"
                         f"<span class='weight'>{weight_txt}</span>"
                         "</summary><div class='body'>")
            parts.append(f"<div class='meta'>{meta_txt}"
                         f"source rev {esc(t['source_revision_id'])} · target rev {esc(t['target_revision_id'])} · "
                         f"<a href='{esc(t['source_url'])}' target='_blank' rel='noopener'>source article</a> · <a href='{esc(t['target_url'])}' target='_blank' rel='noopener'>target article</a></div>")
            parts.append("<div class='tri'>")
            parts.append(f"<div class='col src'><div class='col-h'>source ({esc(t['source_lang'])}, {esc(t['source_role'])})</div><div class='txt'>{html.escape(_excerpt(t['source_text']))}</div></div>")
            parts.append(f"<div class='col pe'><div class='col-h'>positive ({esc(t['target_lang'])}, {esc(t['positive_tier'])})</div><div class='txt'>{html.escape(_excerpt(t['positive_text']))}</div></div>")
            parts.append(f"<div class='col mt'><div class='col-h'>negative ({esc(t['target_lang'])}, {esc(t['negative_op'])})</div><div class='txt'>{_marked_negative(t)}</div></div>")
            parts.append("</div></details>")
    rows_note = Counter(r.get("candidate_kind") for r in rows)
    parts.append("<footer>Candidate pool: " + esc(", ".join(f"{k}={v}" for k, v in sorted(rows_note.items()))) +
                 ". Full candidate and triplet texts are in candidates.jsonl / triplets.jsonl; attribution (URLs, revision ids) in documents.jsonl, anchors.jsonl and manifest.json. CC BY-SA 4.0.</footer>")
    parts.append("</div></body></html>")
    path = out_dir / "reader.html"
    path.write_text("".join(parts), encoding="utf-8")
    return path
