"""Validate integrity of a generated synth-mqm triplet dataset folder.

Usage: python scripts/validate_triplets.py data/datasets/<name> [--env-file .env]

Checks:
- required files present; manifest dataset_type == "triplets"
- manifest hashes / rows / bytes for all jsonl files (documents, anchors, candidates, triplets)
- unique ids; languages allowed; en anchor rules
- anchors/documents consistency; human row + document per anchor x language
- human rows: en = anchor_reference / role anchor; non-en = clean_seed_assumed / role human;
  NO gold MQM annotations/scores (errors == [], scores is None)
- better rows: non-English only; edit replay reproduces candidate_text; no-op edits absent;
  validation flags true; provenance prompt_version matches; NO gold MQM scores (errors == [], scores is None)
- perturbed rows: single-error (complexity='single', perturbation_ops=[op]) and multi-error
  (complexity='multi', k distinct ops, sequential composition) rows; in counts mode
  (multi_perturbation.counts) n=1 uses the single schema and n>=2 multi with canonical
  ops-list order and no repeated ops; legacy mode allows 2..max_errors; base row exists and
  matches base_text; per-error span/type/severity/weight/removed/original semantics; op-specific
  replay checks for single rows; non-overlapping gold spans (adjacent non-empty spans allowed); gold
  error_count == n_injected_errors == len(errors), penalty sum == sum weights; scores recomputed from
  errors match; base_tier matches base row; record_id/perturbation/perturbation_ops consistency; in
  counts mode no duplicate (base, op-subset), no duplicate candidate text per base, and per-n
  manifest stats/invariants (mode/value/requested/generated/shortfall/exhausted/attempts/skips/
  distributions/coverage) match actual rows
- triplets: s != t; refs exist; texts match referenced rows; role/tier rules (en only anchor/human;
  no better for en); negative base_tier == positive tier; op/perturbation_ops/complexity match;
  `gold_negative` present and matches the negative row (errors/scores/penalty/count); NO
  `gold_positive` field anywhere; attribution URLs/revision ids match documents; unique triplet_id
- sampling counts / pairs / combo quota+selected+fallbacks / negatives match manifest; multi
  perturbation stats in manifest match actual multi rows
- usage/failures/manifest consistency; prompt versions; batch == false
- secret scan with current OPENAI_API_KEY (never printed)
Returns exit code 0 when everything passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.llm import load_env  # noqa: E402
from synth_mqm.perturb import PERTURBATIONS, word_count  # noqa: E402
from synth_mqm.scoring import error_weight, score_errors  # noqa: E402

# Load .env (if present) so the secret-leak scan below can see OPENAI_API_KEY.
load_env(REPO_ROOT)

REQUIRED_FILES = (
    "manifest.json", "documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl",
    "usage.json", "failures.jsonl", "REPORT.md", "LICENSE-DATA.md", "reader.html",
)
JSONL_FILES = ("documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl")
SOURCE_ROLES = {"human", "better"}
POSITIVE_TIERS = {"human", "better"}
DELETION_OPS = {"punct_delete", "sentence_delete", "word_drop", "parenthetical_delete"}
REPLACEMENT_REPLAY_OPS = {"num_swap", "ne_swap", "word_swap", "char_typo", "punct_add", "case_error", "span_repeat"}
ADDITION_OPS = {"sentence_duplicate", "unrelated_insert"}
TRUNCATE_OPS = {"sentence_truncate"}
ALLOWED_EVAL_STRATA = (
    "source_role", "positive_tier", "negative_complexity", "source_lang", "target_lang", "negative_op",
    "anchor_id", "direction",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _bad_url(u: Any) -> bool:
    return not isinstance(u, str) or not u.startswith(("http://", "https://")) or any(ch.isspace() for ch in u)


def _contains_key(obj: Any, target: str) -> bool:
    """True if a dict key named `target` appears anywhere in a JSON-like object."""
    if isinstance(obj, dict):
        return target in obj or any(_contains_key(v, target) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_key(v, target) for v in obj)
    return False


def _spans_conflict(s1: int, e1: int, s2: int, e2: int) -> bool:
    """Same overlap rule as synth_mqm.triplets.spans_conflict: non-empty half-open spans may be adjacent,
    a zero-length span is a point that conflicts with any span containing it inclusively."""
    if e1 == s1 and e2 == s2:
        return s1 == s2
    if e1 == s1:
        return s2 <= s1 <= e2
    if e2 == s2:
        return s1 <= s2 <= e1
    return s1 < e2 and s2 < e1


def _check_error_semantics(rid: str, op: str, base: str, cand: str, err: dict[str, Any], *, multi: bool) -> list[str]:
    """Per-error structure + type/severity/weight/removed/original semantics for one gold error."""
    problems: list[str] = []
    if not isinstance(err, dict):
        return [f"{rid}: gold error is not an object"]
    eop = err.get("perturbation")
    if op not in PERTURBATIONS:
        return [f"{rid}: gold error perturbation {eop!r} unknown"]
    if eop != op:
        problems.append(f"{rid}: error.perturbation {eop!r} != expected op {op!r}")
    mqm = PERTURBATIONS[op]["mqm"]
    category, _, subcategory = mqm.partition("/")
    severity = PERTURBATIONS[op]["severity"]
    if err.get("category") != category or err.get("subcategory") != subcategory:
        problems.append(f"{rid}: error category/subcategory {err.get('category')!r}/{err.get('subcategory')!r} != {mqm!r}")
    if err.get("type") != f"{err.get('category')}/{err.get('subcategory')}":
        problems.append(f"{rid}: error type mismatch")
    if err.get("severity") != severity:
        problems.append(f"{rid}: error severity {err.get('severity')!r} != {severity!r} for {op}")
    w = error_weight(str(err.get("category", "")), str(err.get("subcategory", "")), str(err.get("severity", "")))
    if abs(float(err.get("weight", -1)) - float(w)) > 1e-9:
        problems.append(f"{rid}: error weight {err.get('weight')} != computed {w}")
    s, e = err.get("span_start"), err.get("span_end")
    if not (isinstance(s, int) and isinstance(e, int) and 0 <= s <= e <= len(cand)):
        return problems + [f"{rid}: bad span offsets {s}:{e} for len {len(cand)}"]
    span_text = err.get("span_text")
    if not isinstance(span_text, str) or cand[s:e] != span_text:
        problems.append(f"{rid}: span text mismatch at {s}:{e}")
    orig = err.get("original_span_text")
    removed = err.get("removed_text")
    if orig is not None and not isinstance(orig, str):
        problems.append(f"{rid}: original_span_text must be a string or null")
        orig = None
    if removed is not None and not isinstance(removed, str):
        problems.append(f"{rid}: removed_text must be a string or null")
        removed = None
    # span shape: deletion at a point (s == e, empty span) vs replacement/insertion (s < e, non-empty span)
    if e == s:
        if span_text != "":
            problems.append(f"{rid}: zero-length span must have empty span_text")
        if not removed:
            problems.append(f"{rid}: deletion span requires non-empty removed_text")
        if op not in TRUNCATE_OPS and orig not in (None, ""):
            problems.append(f"{rid}: deletion op {op} must not carry original_span_text")
    else:
        if not span_text:
            problems.append(f"{rid}: non-empty span must have non-empty span_text")
        if removed not in (None, ""):
            problems.append(f"{rid}: replacement/insertion op {op} must not carry removed_text")
        if op == "punct_delete":
            problems.append(f"{rid}: punct_delete must be a zero-length deletion span")
        if op not in ADDITION_OPS and orig in (None, ""):
            problems.append(f"{rid}: replacement op {op} requires non-empty original_span_text")
    if op in ADDITION_OPS and orig not in (None, ""):
        problems.append(f"{rid}: addition op {op} must not carry original_span_text")
    if op == "punct_delete":
        if e != s or removed not in (".", "。"):
            problems.append(f"{rid}: punct_delete semantics invalid")
    elif op == "word_swap":
        if e == s or not orig or cand[s:e] == orig:
            problems.append(f"{rid}: word_swap semantics invalid")
    elif op in ("num_swap", "ne_swap", "char_typo", "punct_add", "case_error"):
        if e == s or not orig or cand[s:e] == orig:
            problems.append(f"{rid}: {op} replacement semantics invalid")
    elif op == "span_repeat":
        if e == s or not orig or not span_text.startswith(orig) or len(span_text) <= len(orig):
            problems.append(f"{rid}: span_repeat semantics invalid")
    elif op == "sentence_truncate":
        if e != s or not orig or not removed or removed not in orig:
            problems.append(f"{rid}: sentence_truncate semantics invalid")
    elif op in ("word_drop", "parenthetical_delete", "sentence_delete"):
        if e != s or not removed:
            problems.append(f"{rid}: {op} deletion semantics invalid")
        elif op == "parenthetical_delete" and not removed.lstrip().startswith("("):
            problems.append(f"{rid}: parenthetical_delete removed_text not a parenthetical")
    # Every perturbing op changed some text; for single rows the exact base->cand replay is checked
    # separately; for multi rows verify each error's removed/original text is grounded in base_text
    # and that candidate differs from base.
    if cand == base:
        problems.append(f"{rid}: perturbation did not change the text")
    if op in ("sentence_duplicate", "unrelated_insert") and not span_text:
        problems.append(f"{rid}: {op} inserted span is empty")
    # For single-error rows the op was applied directly to base_text, so removed/original/inserted text
    # must be grounded there (exact base->cand replay is also checked separately). For multi-error rows
    # the op was applied to an intermediate composed text, so only final-candidate span semantics apply.
    if not multi:
        if op in ("punct_delete", "word_drop", "parenthetical_delete", "sentence_delete"):
            if removed and removed not in base:
                problems.append(f"{rid}: {op} removed_text not found in base_text")
        elif op in TRUNCATE_OPS:
            if orig and orig not in base:
                problems.append(f"{rid}: sentence_truncate original_span_text not found in base_text")
        elif op in REPLACEMENT_REPLAY_OPS:
            if orig and orig not in base:
                problems.append(f"{rid}: {op} original_span_text not found in base_text")
        elif op in ("sentence_duplicate", "unrelated_insert"):
            if op == "sentence_duplicate" and span_text not in base:
                problems.append(f"{rid}: {op} inserted span not grounded in base_text")
    return problems


def _check_no_overlap(rid: str, errors: list[dict[str, Any]]) -> list[str]:
    """Gold spans must not overlap (sorted by start/end; adjacent non-empty spans allowed)."""
    problems: list[str] = []
    spans = []
    for e in errors:
        s, en = e.get("span_start"), e.get("span_end")
        if isinstance(s, int) and isinstance(en, int):
            spans.append((s, en))
    spans.sort()
    for a, b in zip(spans, spans[1:], strict=False):
        if _spans_conflict(a[0], a[1], b[0], b[1]):
            problems.append(f"{rid}: overlapping gold error spans {a} and {b}")
            break
    return problems


def _check_perturbation_replay(op: str, base: str, cand: str, s: int, e: int, err: dict[str, Any]) -> list[str]:
    """Op-specific structural checks that candidate_text is a single valid perturbation of base_text."""
    problems: list[str] = []
    span = err.get("span_text") or ""
    orig = err.get("original_span_text")
    removed = err.get("removed_text")
    if not (0 <= s <= e <= len(cand)) or cand[s:e] != span:
        return [f"span text mismatch at {s}:{e}"]
    if cand == base:
        problems.append("perturbation did not change the text")
    if orig is not None and orig != "":
        if op == "sentence_truncate":
            if base.count(orig) != 1:
                problems.append("sentence_truncate original_span_text not unique in base_text")
            else:
                b0 = base.find(orig)
                if cand[:b0] != base[:b0] or cand[s:] != base[b0 + len(orig):]:
                    problems.append("sentence_truncate does not preserve base prefix/suffix around the original sentence")
                if not (removed and removed in orig):
                    problems.append("sentence_truncate removed_text not part of original sentence")
                if s <= b0 or not cand[b0:s].rstrip().endswith("."):
                    problems.append("sentence_truncate kept prefix malformed")
        else:
            if s + len(orig) > len(base) or base[s:s + len(orig)] != orig:
                problems.append(f"original_span_text not found in base_text at span_start ({op})")
    if op in REPLACEMENT_REPLAY_OPS and orig is not None:
        tail = base[s + len(orig):]
        if cand[e:] != tail:
            problems.append(f"{op} does not preserve base suffix after replacement")
        if cand[:s] != base[:s]:
            problems.append(f"{op} does not preserve base prefix before replacement")
    elif op in DELETION_OPS:
        if not removed:
            problems.append(f"{op} deletion without removed_text")
        elif removed not in base:
            problems.append(f"{op} removed_text not found in base_text")
        if cand[:s] != base[:s]:
            problems.append(f"{op} does not preserve base prefix before deletion point")
        if not base[s:].endswith(cand[s:]):
            problems.append(f"{op} candidate suffix is not a suffix of base_text from span_start")
        if op == "punct_delete":
            if base[s:s + len(str(removed))] != removed:
                problems.append("punct_delete removed_text does not start at span_start")
        else:
            if removed and not base[s:].lstrip().startswith(str(removed)):
                problems.append(f"{op} removed_text does not start at the deletion point")
    elif op == "sentence_duplicate":
        if not span or cand[s - 1:s] != " " or cand[e:] != base[s - 1:] or cand[:s - 1] != base[:s - 1]:
            problems.append("sentence_duplicate is not an insertion of the duplicated sentence after its original")
    elif op == "unrelated_insert":
        if s > 0:
            if cand[:s - 1] != base[:s - 1] or cand[s - 1:s] != " ":
                problems.append("unrelated_insert prefix does not match base_text")
            if base[s - 1:] != cand[e:]:
                problems.append("unrelated_insert does not preserve base suffix after inserted sentence")
        elif not base.startswith(cand[e:]):
            problems.append("unrelated_insert does not preserve base suffix after inserted sentence")
    return problems


def _check_scores(rid: str, row: dict[str, Any], text: str, errors: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    sc = (row.get("annotations") or {}).get("scores")
    if not isinstance(sc, dict):
        return [f"{rid}: annotations.scores missing"]
    if sc.get("error_count") != len(errors):
        problems.append(f"{rid}: scores.error_count != len(errors)")
    if sc.get("words") != max(1, word_count(text)):
        problems.append(f"{rid}: scores.words != word_count(candidate_text)")
    expected = score_errors(errors, max(1, word_count(text)))
    if sc != expected:
        problems.append(f"{rid}: annotations.scores do not match recomputed score_errors(errors, words)")
    return problems


def _counts_pool_sizes(
    base_rows: list[dict[str, Any]], languages: list[str], per_base_counts: Counter[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for lg in languages:
        for tier in ("human", "better"):
            sizes = [
                int(per_base_counts.get(str(b.get("record_id")), 0)) for b in base_rows
                if str(b.get("lang")) == lg and str(b.get("base_tier")) == tier
            ]
            if not sizes:
                continue
            ss = sorted(sizes)
            out.setdefault(lg, {})[tier] = {
                "base_rows": len(ss), "min": ss[0], "median": ss[len(ss) // 2], "max": ss[-1], "total": sum(ss),
            }
    return out


def validate(dataset_dir: Path) -> list[str]:
    errors: list[str] = []
    dataset_dir = Path(dataset_dir)
    if not (dataset_dir / "manifest.json").exists():
        return ["manifest.json missing"]
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_type") != "triplets":
        errors.append(f"manifest.dataset_type is {manifest.get('dataset_type')!r}, expected 'triplets'")

    for fname in REQUIRED_FILES:
        if not (dataset_dir / fname).exists():
            errors.append(f"missing output file: {fname}")
    for fname in JSONL_FILES:
        if not (dataset_dir / fname).exists():
            return errors + [f"missing required jsonl file: {fname}"]

    docs = _read_jsonl(dataset_dir / "documents.jsonl")
    anchors = _read_jsonl(dataset_dir / "anchors.jsonl")
    rows = _read_jsonl(dataset_dir / "candidates.jsonl")
    triplets = _read_jsonl(dataset_dir / "triplets.jsonl")
    usage = json.loads((dataset_dir / "usage.json").read_text(encoding="utf-8"))
    failures_file = _read_jsonl(dataset_dir / "failures.jsonl") if (dataset_dir / "failures.jsonl").exists() else None

    languages = manifest.get("languages") or []
    if not languages or "en" not in languages:
        errors.append("manifest.languages must be a non-empty list including 'en'")
    if len(set(languages)) != len(languages):
        errors.append("manifest.languages contains duplicates")
    if manifest.get("anchor_lang") != "en" or manifest.get("source_lang") != "en":
        errors.append("manifest anchor_lang/source_lang must both be 'en'")
    lang_set = set(languages)
    cfg = manifest.get("config") or {}
    if cfg.get("languages") != languages:
        errors.append("manifest config.languages != manifest.languages")
    if cfg.get("anchor_lang") != "en" or cfg.get("source_lang") != "en":
        errors.append("manifest config anchor_lang/source_lang must be 'en'")
    if cfg.get("no_better_for_en") is not True:
        errors.append("manifest config.no_better_for_en must be true")
    if cfg.get("batch") is not False:
        errors.append("manifest config.batch must be false (sync only)")
    src_roles_cfg = cfg.get("source_roles") or []
    pos_tiers_cfg = cfg.get("positive_tiers") or []
    neg_ops_cfg = cfg.get("negative_ops") or []
    if not src_roles_cfg or any(r not in SOURCE_ROLES for r in src_roles_cfg):
        errors.append(f"manifest config.source_roles invalid: {src_roles_cfg!r}")
    if not pos_tiers_cfg or any(t not in POSITIVE_TIERS for t in pos_tiers_cfg):
        errors.append(f"manifest config.positive_tiers invalid: {pos_tiers_cfg!r}")
    for op in neg_ops_cfg:
        if op not in PERTURBATIONS:
            errors.append(f"manifest config.negative_ops unknown op {op!r}")
        if op == "untranslated_insert":
            errors.append("manifest config.negative_ops must not contain untranslated_insert")
    negpp = int(cfg.get("negatives_per_positive") or 0)
    if negpp < 1:
        errors.append("manifest config.negatives_per_positive must be >= 1")
    mnegpp = cfg.get("multi_negatives_per_positive", 0)
    if not isinstance(mnegpp, int) or isinstance(mnegpp, bool) or mnegpp < 0:
        errors.append(f"manifest config.multi_negatives_per_positive invalid: {mnegpp!r}")
        mnegpp = 0
    if mnegpp > negpp:
        errors.append(f"manifest config.multi_negatives_per_positive={mnegpp} exceeds negatives_per_positive={negpp}")
    mcfg = cfg.get("multi_perturbation") or {}
    if not isinstance(mcfg, dict):
        errors.append("manifest config.multi_perturbation must be an object")
        mcfg = {}
    if "enabled" in mcfg and not isinstance(mcfg.get("enabled"), bool):
        errors.append("manifest config.multi_perturbation.enabled must be boolean")
    mops_cfg = mcfg.get("ops") or []
    if not isinstance(mops_cfg, list) or not mops_cfg:
        errors.append("manifest config.multi_perturbation.ops must be a non-empty list")
        mops_cfg = []
    if len(set(mops_cfg)) != len(mops_cfg):
        errors.append("manifest config.multi_perturbation.ops contains duplicates")
    for op in mops_cfg:
        if op not in PERTURBATIONS:
            errors.append(f"manifest config.multi_perturbation.ops unknown op {op!r}")
        if op == "untranslated_insert":
            errors.append("manifest config.multi_perturbation.ops must not contain untranslated_insert")
    if mcfg.get("seed") is not None and (not isinstance(mcfg.get("seed"), int) or isinstance(mcfg.get("seed"), bool)):
        errors.append("manifest config.multi_perturbation.seed must be an integer")
    counts_mode = isinstance(mcfg.get("counts"), dict)
    counts_valid: dict[str, Any] | None = None
    mcount = 0
    mmin, mmax = 2, 3
    if counts_mode:
        bad_ckey = sorted(set(mcfg) - {"enabled", "counts", "ops", "seed"})
        if bad_ckey:
            errors.append(f"manifest config.multi_perturbation counts mode has unexpected key(s): {bad_ckey}")
        if list(neg_ops_cfg) != list(mops_cfg):
            errors.append("manifest config.triplets.negative_ops must equal multi_perturbation.ops in counts mode")
        craw = mcfg.get("counts") or {}
        if not craw:
            errors.append("manifest config.multi_perturbation.counts must be a non-empty object")
        counts_valid = {}
        for ck, cv in craw.items():
            if not isinstance(ck, str) or not ck.isdigit() or int(ck) < 1 or str(int(ck)) != ck:
                errors.append(f"manifest config.multi_perturbation.counts key {ck!r} invalid")
                continue
            if int(ck) > len(mops_cfg):
                errors.append(f"manifest config.multi_perturbation.counts key {ck!r} exceeds len(ops)={len(mops_cfg)}")
                continue
            if cv == "all":
                counts_valid[str(int(ck))] = "all"
            elif isinstance(cv, int) and not isinstance(cv, bool) and cv >= 0:
                counts_valid[str(int(ck))] = int(cv)
            else:
                errors.append(f"manifest config.multi_perturbation.counts[{ck!r}] value invalid: {cv!r}")
        mmin, mmax = 2, max(2, len(mops_cfg))
    else:
        if mcfg.get("counts") is not None:
            errors.append("manifest config.multi_perturbation.counts must be an object or null")
        bad_mkeys = sorted(set(mcfg) - {"enabled", "count", "min_errors", "max_errors", "ops", "seed", "counts"})
        if bad_mkeys:
            errors.append(f"manifest config.multi_perturbation has unknown key(s): {bad_mkeys}")
        mcount = mcfg.get("count", 0)
        if not isinstance(mcount, int) or isinstance(mcount, bool) or mcount < 0:
            errors.append(f"manifest config.multi_perturbation.count invalid: {mcount!r}")
            mcount = 0
        mmin = mcfg.get("min_errors", 2)
        mmax = mcfg.get("max_errors", 3)
        if not isinstance(mmin, int) or isinstance(mmin, bool) or mmin < 2:
            errors.append(f"manifest config.multi_perturbation.min_errors invalid: {mmin!r}")
            mmin = 2
        if not isinstance(mmax, int) or isinstance(mmax, bool) or mmax < mmin:
            errors.append(f"manifest config.multi_perturbation.max_errors invalid: {mmax!r}")
            mmax = max(mmin, 2)
        if len(mops_cfg) < mmax:
            errors.append(f"manifest config.multi_perturbation.ops has {len(mops_cfg)} ops < max_errors={mmax}")
    ecfg = cfg.get("evaluation")
    if ecfg is not None:
        if not isinstance(ecfg, dict):
            errors.append("manifest config.evaluation must be an object")
        else:
            for key in ("sample_triplets", "sample_direct_pairs"):
                val = ecfg.get(key)
                if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 1):
                    errors.append(f"manifest config.evaluation.{key} must be null or an integer >= 1")
            if "sample_seed" in ecfg and (not isinstance(ecfg.get("sample_seed"), int) or isinstance(ecfg.get("sample_seed"), bool)):
                errors.append("manifest config.evaluation.sample_seed must be an integer")
            strata = ecfg.get("stratify_by", [])
            if not isinstance(strata, list) or len(set(strata)) != len(strata):
                errors.append("manifest config.evaluation.stratify_by must be a list without duplicates")
            else:
                for sk in strata:
                    if sk not in ALLOWED_EVAL_STRATA:
                        errors.append(f"manifest config.evaluation.stratify_by unknown key {sk!r}")
    if not (isinstance(triplets, list) and isinstance(rows, list) and isinstance(docs, list) and isinstance(anchors, list)):
        return errors + ["top-level JSONL structure invalid"]

    # Positives (human/better) never carry constructed gold MQM scores: the field `gold_positive`
    # must not exist anywhere (triplets only have `gold_negative`; negatives are the only gold rows).
    for name, obj in (("manifest.json", manifest), ("documents.jsonl", docs), ("anchors.jsonl", anchors),
                      ("candidates.jsonl", rows), ("triplets.jsonl", triplets)):
        if _contains_key(obj, "gold_positive"):
            errors.append(f"{name}: forbidden field 'gold_positive' present (positives have no gold MQM score)")

    # ---- manifest file hashes / rows / bytes -------------------------------------------------
    files_info = manifest.get("files") or {}
    for fname in JSONL_FILES:
        p = dataset_dir / fname
        info = files_info.get(fname) or {}
        if not info:
            errors.append(f"manifest.files missing entry for {fname}")
            continue
        if info.get("sha256") != hashlib.sha256(p.read_bytes()).hexdigest():
            errors.append(f"manifest sha256 mismatch for {fname}")
        n_rows = sum(1 for _ in p.open(encoding="utf-8"))
        if info.get("rows") != n_rows:
            errors.append(f"manifest rows mismatch for {fname}")
        if info.get("bytes") != p.stat().st_size:
            errors.append(f"manifest bytes mismatch for {fname}")
    for extra in sorted(dataset_dir.glob("*.jsonl")):
        if extra.name not in JSONL_FILES and extra.name != "failures.jsonl":
            errors.append(f"unexpected jsonl file not covered by manifest.files: {extra.name}")

    # ---- anchors / documents -----------------------------------------------------------------
    anchor_by_id: dict[str, dict[str, Any]] = {}
    for a in anchors:
        aid = a.get("anchor_id")
        if not aid:
            errors.append("anchor without anchor_id")
            continue
        if aid in anchor_by_id:
            errors.append(f"duplicate anchor_id {aid!r} in anchors.jsonl")
        anchor_by_id[str(aid)] = a
        if a.get("anchor_lang") != "en":
            errors.append(f"anchor {aid}: anchor_lang must be 'en'")
        if a.get("languages") != languages:
            errors.append(f"anchor {aid}: languages {a.get('languages')!r} != manifest languages")
        if not isinstance(a.get("topic"), str) or not a.get("topic"):
            errors.append(f"anchor {aid}: topic missing")
        docs_a = a.get("docs") or {}
        if sorted(docs_a.keys()) != sorted(languages):
            errors.append(f"anchor {aid}: anchors.jsonl docs languages mismatch")
        for lg, d in docs_a.items():
            for key in ("doc_id", "title", "url", "revision_id", "timestamp", "word_count"):
                if d.get(key) in (None, ""):
                    errors.append(f"anchor {aid} lang {lg}: missing {key}")
            if _bad_url(d.get("url")):
                errors.append(f"anchor {aid} lang {lg}: malformed url {d.get('url')!r}")

    doc_by_id: dict[str, dict[str, Any]] = {}
    for d in docs:
        did = d.get("doc_id")
        if not did:
            errors.append("document without doc_id")
            continue
        if did in doc_by_id:
            errors.append(f"duplicate doc_id {did!r} in documents.jsonl")
        doc_by_id[str(did)] = d
        aid, lg = d.get("anchor_id"), d.get("lang")
        if aid not in anchor_by_id:
            errors.append(f"doc {did}: unknown anchor_id {aid!r}")
            continue
        if lg not in lang_set:
            errors.append(f"doc {did}: language {lg!r} not in manifest languages")
        if did != f"{aid}:{lg}":
            errors.append(f"doc {did}: doc_id must equal '<anchor_id>:<lang>'")
        if d.get("topic") != anchor_by_id[aid].get("topic"):
            errors.append(f"doc {did}: topic mismatch with anchor")
        if d.get("is_anchor_lang") is not (lg == "en"):
            errors.append(f"doc {did}: is_anchor_lang must be true iff lang == 'en'")
        text = d.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"doc {did}: empty text")
            continue
        stats = d.get("stats") or {}
        if stats.get("words") != word_count(text) or stats.get("chars") != len(text):
            errors.append(f"doc {did}: stats mismatch (words/chars)")
        if _bad_url(d.get("url")):
            errors.append(f"doc {did}: malformed url {d.get('url')!r}")
        for key in ("title", "revision_id", "timestamp"):
            if d.get(key) in (None, ""):
                errors.append(f"doc {did}: missing {key}")
        ad = (anchor_by_id[aid].get("docs") or {}).get(lg) or {}
        if ad and (ad.get("doc_id") != did or ad.get("url") != d.get("url")
                   or str(ad.get("revision_id")) != str(d.get("revision_id"))
                   or ad.get("title") != d.get("title") or ad.get("timestamp") != d.get("timestamp")
                   or ad.get("word_count") != stats.get("words")):
            errors.append(f"doc {did}: anchors.jsonl entry differs from documents.jsonl")
    for aid in anchor_by_id:
        for lg in languages:
            if f"{aid}:{lg}" not in doc_by_id:
                errors.append(f"missing document {aid}:{lg} (anchor x language)")

    # ---- candidate rows ----------------------------------------------------------------------
    row_by_id: dict[str, dict[str, Any]] = {}
    expected_human = {(aid, lg) for aid in anchor_by_id for lg in languages}
    seen_human: set[tuple[str, str]] = set()
    for i, r in enumerate(rows):
        rid = r.get("record_id", f"row[{i}]")
        if rid in row_by_id:
            errors.append(f"duplicate record_id: {rid!r}")
        row_by_id[str(rid)] = r
        aid, lg, kind = r.get("anchor_id"), r.get("lang"), r.get("candidate_kind")
        if aid not in anchor_by_id:
            errors.append(f"{rid}: unknown anchor_id {aid!r}")
            continue
        if lg not in lang_set:
            errors.append(f"{rid}: unknown lang {lg!r}")
            continue
        if r.get("topic") != anchor_by_id[aid].get("topic"):
            errors.append(f"{rid}: topic mismatch with anchor")
        doc = doc_by_id.get(r.get("doc_id"))
        if doc is None:
            errors.append(f"{rid}: unknown doc_id {r.get('doc_id')!r}")
        elif doc.get("anchor_id") != aid or doc.get("lang") != lg:
            errors.append(f"{rid}: doc_id does not belong to anchor/lang")
        text = r.get("candidate_text")
        if not isinstance(text, str):
            errors.append(f"{rid}: candidate_text missing")
            continue
        ann = r.get("annotations")
        if not isinstance(ann, dict):
            errors.append(f"{rid}: annotations missing")
            continue
        status = ann.get("label_status")
        errs = ann.get("errors")
        if not isinstance(errs, list):
            errors.append(f"{rid}: annotations.errors is not a list")
            continue
        for key in ("title", "url", "revision_id", "timestamp"):
            if r.get(key) in (None, ""):
                errors.append(f"{rid}: missing article field {key}")
        if doc is not None:
            for key in ("title", "url", "timestamp"):
                if r.get(key) != doc.get(key):
                    errors.append(f"{rid}: article {key} differs from document")
            if str(r.get("revision_id")) != str(doc.get("revision_id")):
                errors.append(f"{rid}: revision_id differs from document")

        if kind == "human":
            expected_rid = f"{aid}:{lg}:human"
            if rid != expected_rid:
                errors.append(f"{rid}: human record_id must be {expected_rid!r}")
            seen_human.add((aid, lg))
            if r.get("base_tier") != "human":
                errors.append(f"{rid}: human base_tier must be 'human'")
            if r.get("perturbation") is not None:
                errors.append(f"{rid}: human row perturbation must be null")
            if lg == "en":
                if r.get("role") != "anchor" or status != "anchor_reference":
                    errors.append(f"{rid}: English human row must have role='anchor' and label_status='anchor_reference'")
            else:
                if r.get("role") != "human" or status != "clean_seed_assumed":
                    errors.append(f"{rid}: non-English human row must have role='human' and label_status='clean_seed_assumed'")
            if errs:
                errors.append(f"{rid}: human row must have annotations.errors == [] (no error annotations)")
            if ann.get("scores") is not None:
                errors.append(f"{rid}: human row must have annotations.scores == None (positives have no gold MQM score)")
            if doc is not None and text != doc.get("text"):
                errors.append(f"{rid}: human candidate_text differs from document text")
        elif kind == "better":
            if lg == "en":
                errors.append(f"{rid}: BETTER row must NOT exist for English (en anchor is never improved)")
                continue
            expected_rid = f"{aid}:{lg}:better"
            if rid != expected_rid:
                errors.append(f"{rid}: better record_id must be {expected_rid!r}")
            if r.get("role") != "better" or r.get("base_tier") != "better":
                errors.append(f"{rid}: better row must have role='better' and base_tier='better'")
            if r.get("perturbation") is not None:
                errors.append(f"{rid}: better row perturbation must be null")
            if status != "agent_claimed_improvement":
                errors.append(f"{rid}: better row label_status must be 'agent_claimed_improvement'")
            if errs:
                errors.append(f"{rid}: better row must have no error list entries")
            if ann.get("scores") is not None:
                errors.append(f"{rid}: better row must have annotations.scores == None (positives have no gold MQM score)")
            human = row_by_id.get(f"{aid}:{lg}:human")
            if human is None:
                errors.append(f"{rid}: better row without human base row")
            elif human.get("candidate_text") != text and r.get("default_text") != human.get("candidate_text"):
                errors.append(f"{rid}: better default_text does not equal human translation")
            if r.get("base_text") is not None and human is not None and r.get("base_text") != human.get("candidate_text"):
                errors.append(f"{rid}: better base_text does not equal human translation")
            v = r.get("validation") or {}
            if v.get("reconstructs_improved_text") is not True:
                errors.append(f"{rid}: BETTER validation.reconstructs_improved_text is not true")
            if v.get("problems"):
                errors.append(f"{rid}: BETTER validation has problems: {v.get('problems')}")
            if v.get("same_paragraph_breaks") is not True:
                errors.append(f"{rid}: BETTER validation.same_paragraph_breaks is not true")
            edits = r.get("edits")
            if not isinstance(edits, list):
                errors.append(f"{rid}: BETTER edits missing")
                edits = []
            work = r.get("default_text")
            if not isinstance(work, str):
                errors.append(f"{rid}: BETTER default_text missing")
            else:
                if v.get("n_edits") != len(edits):
                    errors.append(f"{rid}: BETTER validation.n_edits != len(edits)")
                for e in edits:
                    if not isinstance(e, dict):
                        errors.append(f"{rid}: BETTER edit is not an object")
                        break
                    if e.get("original") == e.get("improved"):
                        errors.append(f"{rid}: surviving no-op edit in BETTER edits")
                        break
                    if work.count(str(e.get("original"))) != 1:
                        errors.append(f"{rid}: edit original not unique during replay")
                        break
                    work = work.replace(str(e.get("original")), str(e.get("improved")), 1)
                else:
                    if work != text:
                        errors.append(f"{rid}: applying BETTER edits does not reproduce candidate_text")
            prov = r.get("provenance") or {}
            if not prov.get("request_id") or not (prov.get("provider") or prov.get("improver")):
                errors.append(f"{rid}: BETTER provenance missing request_id/provider")
            pv_improve = str((manifest.get("prompt_versions") or {}).get("improve") or "")
            prid = str(prov.get("request_id") or "")
            expected_prid = f"improve:en2{lg}:{aid}:{lg}:{pv_improve}"
            if pv_improve and prid != expected_prid:
                errors.append(f"{rid}: BETTER provenance request_id {prid!r} != expected {expected_prid!r}")
            if prov.get("prompt_version") != pv_improve:
                errors.append(f"{rid}: BETTER provenance prompt_version mismatch")
        elif kind == "perturbed":
            tier = r.get("base_tier")
            op = r.get("perturbation")
            if tier not in ("human", "better"):
                errors.append(f"{rid}: perturbed base_tier invalid: {tier!r}")
                continue
            if lg == "en" and tier == "better":
                errors.append(f"{rid}: better-base negative row must NOT exist for English")
            if status != "gold_by_construction":
                errors.append(f"{rid}: perturbed label_status must be 'gold_by_construction'")
            # ---- single/multi schema field consistency ---------------------------------------
            ops_field = r.get("perturbation_ops")
            n_inj = r.get("n_injected_errors")
            complexity = r.get("complexity")
            if complexity not in ("single", "multi"):
                errors.append(f"{rid}: perturbed complexity must be 'single' or 'multi', got {complexity!r}")
                continue
            if not isinstance(ops_field, list) or not ops_field or any(not isinstance(o, str) or o not in PERTURBATIONS for o in ops_field):
                errors.append(f"{rid}: perturbed perturbation_ops invalid: {ops_field!r}")
                continue
            if len(set(ops_field)) != len(ops_field):
                errors.append(f"{rid}: perturbation_ops contains duplicates: {ops_field!r}")
            if "untranslated_insert" in ops_field:
                errors.append(f"{rid}: untranslated_insert is not allowed in the triplet negative pool")
                continue
            k = len(ops_field)
            if not isinstance(n_inj, int) or isinstance(n_inj, bool) or n_inj != k:
                errors.append(f"{rid}: n_injected_errors {n_inj!r} != len(perturbation_ops) {k}")
            if complexity == "single":
                if k != 1 or ops_field[0] != op:
                    errors.append(f"{rid}: single row requires perturbation_ops == [perturbation]")
                if op not in PERTURBATIONS:
                    errors.append(f"{rid}: unknown perturbation op {op!r}")
                    continue
                if op not in neg_ops_cfg:
                    errors.append(f"{rid}: op {op!r} not in configured negative_ops")
                if counts_mode and counts_valid is not None:
                    if "1" not in counts_valid:
                        errors.append(f"{rid}: single row present but multi_perturbation.counts has no '1' entry")
                    elif counts_valid["1"] != "all" and int(counts_valid["1"]) == 0:
                        errors.append(f"{rid}: single row present but multi_perturbation.counts['1'] == 0")
                expected_rid = f"{aid}:{lg}:{tier}:neg_{op}"
                if rid != expected_rid:
                    errors.append(f"{rid}: perturbed record_id must be {expected_rid!r}")
                if len(errs) != 1:
                    errors.append(f"{rid}: single row expected exactly 1 gold error, got {len(errs)}")
                    continue
            else:
                if op != "+".join(ops_field):
                    errors.append(f"{rid}: multi perturbation {op!r} must equal '+'.join(perturbation_ops) {('+'.join(ops_field))!r}")
                if counts_mode:
                    if k < 2:
                        errors.append(f"{rid}: multi row must have at least 2 injected errors, got {k}")
                    if counts_valid is not None:
                        ckey = str(k)
                        if ckey not in counts_valid:
                            errors.append(f"{rid}: multi row error count {k} is not configured in multi_perturbation.counts")
                        elif counts_valid[ckey] != "all" and int(counts_valid[ckey]) == 0:
                            errors.append(f"{rid}: multi row error count {k} present but multi_perturbation.counts[{ckey!r}] == 0")
                    if mops_cfg:
                        bad_ops = [o for o in ops_field if o not in mops_cfg]
                        if bad_ops:
                            errors.append(f"{rid}: multi perturbation_ops not in configured multi_perturbation.ops: {bad_ops}")
                        else:
                            idxs = [mops_cfg.index(o) for o in ops_field]
                            if idxs != sorted(idxs):
                                errors.append(f"{rid}: perturbation_ops are not in canonical multi_perturbation.ops order")
                else:
                    if k < max(2, mmin) or k > max(mmax, 2):
                        errors.append(f"{rid}: multi row has {k} injected errors, outside configured [{max(2, mmin)}, {mmax}]")
                    if mops_cfg:
                        bad_ops = [o for o in ops_field if o not in mops_cfg]
                        if bad_ops:
                            errors.append(f"{rid}: multi perturbation_ops not in configured multi_perturbation.ops: {bad_ops}")
                prefix = f"{aid}:{lg}:{tier}:multi_"
                if not str(rid).startswith(prefix):
                    errors.append(f"{rid}: multi perturbed record_id must start with {prefix!r}")
                else:
                    suffix = str(rid)[len(prefix):]
                    seq, _, rest = suffix.partition("_")
                    if not seq.isdigit() or int(seq) < 1 or rest != "+".join(ops_field):
                        errors.append(f"{rid}: multi record_id suffix must be 'multi_<seq>_<ops>' with ops {('+'.join(ops_field))!r}")
                if len(errs) != k:
                    errors.append(f"{rid}: multi row expected {k} gold errors (len(perturbation_ops)), got {len(errs)}")
                    continue
                # gold errors are in application/gold order (one per op in perturbation_ops)
                if [e.get("perturbation") if isinstance(e, dict) else None for e in errs] != ops_field:
                    errors.append(f"{rid}: multi gold error perturbations do not match perturbation_ops order/list")
            # ---- base row ---------------------------------------------------------------------
            base_rid = r.get("base_record_id")
            base_row = row_by_id.get(str(base_rid))
            base_text = r.get("base_text")
            if base_row is None:
                errors.append(f"{rid}: base_record_id {base_rid!r} not found")
            else:
                if base_row.get("candidate_kind") != tier or base_row.get("lang") != lg or base_row.get("anchor_id") != aid:
                    errors.append(f"{rid}: base row {base_rid!r} kind/lang/anchor does not match base_tier {tier!r}")
                if base_row.get("candidate_text") != base_text:
                    errors.append(f"{rid}: base_text != base row candidate_text")
                if base_rid != f"{aid}:{lg}:{tier}":
                    errors.append(f"{rid}: base_record_id must be {aid}:{lg}:{tier}")
            if not isinstance(base_text, str) or not base_text:
                errors.append(f"{rid}: base_text missing")
                base_text = ""
            # ---- per-error semantics + replay/non-overlap ------------------------------------
            for perr in errs:
                if not isinstance(perr, dict):
                    errors.append(f"{rid}: gold error is not an object")
                    continue
                eop = perr.get("perturbation")
                if eop not in ops_field:
                    errors.append(f"{rid}: gold error perturbation {eop!r} not in perturbation_ops {ops_field!r}")
                    continue
                errors.extend(_check_error_semantics(rid, str(eop), base_text, text, perr, multi=(complexity == "multi")))
            if complexity == "single" and len(errs) == 1 and isinstance(errs[0], dict):
                e = errs[0]
                s, en = e.get("span_start"), e.get("span_end")
                if isinstance(s, int) and isinstance(en, int) and 0 <= s <= en <= len(text) and base_text:
                    for prob in _check_perturbation_replay(str(op), base_text, text, s, en, e):
                        errors.append(f"{rid}: {prob}")
            if complexity == "multi":
                errors.extend(_check_no_overlap(rid, [e for e in errs if isinstance(e, dict)]))
            # ---- score consistency -----------------------------------------------------------
            try:
                wt_sum = float(sum(float(e.get("weight", 0)) for e in errs if isinstance(e, dict)))
                sc_obj = (ann.get("scores") or {}) if isinstance(ann.get("scores"), dict) else {}
                if abs(float(sc_obj.get("penalty_total", -1)) - wt_sum) > 1e-9:
                    errors.append(f"{rid}: scores.penalty_total {sc_obj.get('penalty_total')} != sum weights {wt_sum}")
                if sc_obj.get("error_count") != len(errs):
                    errors.append(f"{rid}: scores.error_count {sc_obj.get('error_count')} != len(errors) {len(errs)}")
            except (TypeError, ValueError):
                errors.append(f"{rid}: cannot verify score penalty sum")
            errors.extend(_check_scores(rid, r, text, errs))
        else:
            errors.append(f"{rid}: unknown candidate_kind {kind!r}")

    for aid, lg in sorted(expected_human):
        if (aid, lg) not in seen_human:
            errors.append(f"missing human candidate row for {aid}:{lg}")
    if counts_mode:
        seen_base_subsets: dict[tuple[str, tuple[str, ...]], str] = {}
        seen_base_texts: dict[str, dict[str, str]] = {}
        for r in rows:
            if r.get("candidate_kind") != "perturbed":
                continue
            rid = str(r.get("record_id"))
            base_rid = str(r.get("base_record_id"))
            ops_list = [str(o) for o in (r.get("perturbation_ops") or [])]
            subset_key = (base_rid, tuple(sorted(ops_list)))
            prev_rid = seen_base_subsets.get(subset_key)
            if prev_rid is not None:
                errors.append(
                    f"{rid}: duplicate (base, op-subset) combination with {prev_rid} for base {base_rid!r}: {subset_key[1]!r}"
                )
            else:
                seen_base_subsets[subset_key] = rid
            text = r.get("candidate_text")
            if isinstance(text, str):
                base_texts = seen_base_texts.setdefault(base_rid, {})
                if text in base_texts:
                    errors.append(
                        f"{rid}: duplicate candidate_text for base {base_rid!r} (also {base_texts[text]})"
                    )
                else:
                    base_texts[text] = rid
                brow = row_by_id.get(base_rid)
                if brow is not None and text == brow.get("candidate_text"):
                    errors.append(f"{rid}: perturbed candidate_text is identical to base row {base_rid!r}")
    # ---- triplets ----------------------------------------------------------------------------
    seen_tid: set[str] = set()
    anchor_by_triplet: dict[str, str] = {}
    for i, t in enumerate(triplets):
        tid = t.get("triplet_id", f"triplet[{i}]")
        if tid in seen_tid:
            errors.append(f"duplicate triplet_id: {tid!r}")
        seen_tid.add(str(tid))
        aid = t.get("anchor_id")
        if aid not in anchor_by_id:
            errors.append(f"{tid}: unknown anchor_id {aid!r}")
            continue
        anchor_by_triplet[str(tid)] = str(aid)
        s, g = t.get("source_lang"), t.get("target_lang")
        if s not in lang_set or g not in lang_set:
            errors.append(f"{tid}: source/target lang not in manifest languages")
            continue
        if s == g:
            errors.append(f"{tid}: source_lang == target_lang ({s!r}); s != t required")
        if t.get("topic") != anchor_by_id[aid].get("topic"):
            errors.append(f"{tid}: topic mismatch with anchor")
        role, tier, op = t.get("source_role"), t.get("positive_tier"), t.get("negative_op")
        src_row = row_by_id.get(str(t.get("source_record_id")))
        pos_row = row_by_id.get(str(t.get("positive_record_id")))
        neg_row = row_by_id.get(str(t.get("negative_record_id")))
        if src_row is None:
            errors.append(f"{tid}: source_record_id {t.get('source_record_id')!r} not found")
        if pos_row is None:
            errors.append(f"{tid}: positive_record_id {t.get('positive_record_id')!r} not found")
        if neg_row is None:
            errors.append(f"{tid}: negative_record_id {t.get('negative_record_id')!r} not found")
        # source role rules
        if s == "en":
            if role != "anchor":
                errors.append(f"{tid}: English source must use source_role 'anchor', got {role!r}")
            if src_row is not None:
                if src_row.get("candidate_kind") != "human" or src_row.get("role") != "anchor" or src_row.get("lang") != "en":
                    errors.append(f"{tid}: anchor source row must be the English human/anchor row")
        else:
            if role not in src_roles_cfg or role not in SOURCE_ROLES:
                errors.append(f"{tid}: source_role {role!r} not allowed for non-English source (config {src_roles_cfg!r})")
            if role == "anchor":
                errors.append(f"{tid}: non-English source must not use source_role 'anchor'")
            if src_row is not None:
                if src_row.get("candidate_kind") != role or src_row.get("role") != role:
                    errors.append(f"{tid}: source row kind/role does not match source_role {role!r}")
                if src_row.get("lang") != s or src_row.get("anchor_id") != aid:
                    errors.append(f"{tid}: source row lang/anchor mismatch")
                if src_row.get("record_id") != f"{aid}:{s}:{role}":
                    errors.append(f"{tid}: source_record_id must be {aid}:{s}:{role}")
        # positive tier rules
        if g == "en":
            if tier != "human":
                errors.append(f"{tid}: English target must use positive_tier 'human', got {tier!r}")
        elif tier not in pos_tiers_cfg or tier not in POSITIVE_TIERS:
            errors.append(f"{tid}: positive_tier {tier!r} not allowed (config {pos_tiers_cfg!r})")
        if pos_row is not None:
            if pos_row.get("candidate_kind") != tier or pos_row.get("lang") != g or pos_row.get("anchor_id") != aid:
                errors.append(f"{tid}: positive row kind/lang/anchor does not match positive_tier {tier!r}")
            if pos_row.get("record_id") != f"{aid}:{g}:{tier}":
                errors.append(f"{tid}: positive_record_id must be {aid}:{g}:{tier}")
        if g == "en" and ((pos_row or {}).get("candidate_kind") == "better"):
            errors.append(f"{tid}: English target positive must never be a better row")
        # text consistency with referenced rows
        for key, row_obj, text_key in (("source", src_row, "source_text"), ("positive", pos_row, "positive_text"), ("negative", neg_row, "negative_text")):
            if row_obj is not None and t.get(text_key) != row_obj.get("candidate_text"):
                errors.append(f"{tid}: {text_key} does not match {key} row candidate_text")
        # negative rules + gold
        if neg_row is not None:
            if neg_row.get("candidate_kind") != "perturbed":
                errors.append(f"{tid}: negative row is not a perturbed candidate")
            if neg_row.get("base_tier") != tier:
                errors.append(f"{tid}: negative base_tier {neg_row.get('base_tier')!r} != positive_tier {tier!r}")
            if neg_row.get("perturbation") != op:
                errors.append(f"{tid}: negative_op {op!r} != negative row perturbation {neg_row.get('perturbation')!r}")
            if neg_row.get("lang") != g or neg_row.get("anchor_id") != aid:
                errors.append(f"{tid}: negative row lang/anchor mismatch")
            neg_ops = neg_row.get("perturbation_ops")
            neg_complexity = neg_row.get("complexity")
            if t.get("negative_ops") != neg_ops:
                errors.append(f"{tid}: triplet negative_ops != negative row perturbation_ops")
            if t.get("negative_complexity") != neg_complexity:
                errors.append(f"{tid}: triplet negative_complexity != negative row complexity")
            if neg_complexity not in ("single", "multi"):
                errors.append(f"{tid}: negative row complexity invalid: {neg_complexity!r}")
            elif neg_complexity == "single":
                expected_neg_id = f"{aid}:{g}:{tier}:neg_{op}"
                if neg_row.get("record_id") != expected_neg_id:
                    errors.append(f"{tid}: negative_record_id does not match pattern <anchor>:<target>:<tier>:neg_<op>")
            else:
                nrid = str(neg_row.get("record_id") or "")
                prefix = f"{aid}:{g}:{tier}:multi_"
                exp_ops = "+".join(neg_ops) if isinstance(neg_ops, list) else ""
                if not nrid.startswith(prefix):
                    errors.append(f"{tid}: multi negative_record_id must start with {prefix!r}")
                else:
                    seq, _, rest = nrid[len(prefix):].partition("_")
                    if not seq.isdigit() or int(seq) < 1 or rest != exp_ops:
                        errors.append(f"{tid}: multi negative_record_id suffix must be 'multi_<seq>_<ops>' with ops {exp_ops!r}")
                if not isinstance(neg_ops, list) or len(neg_ops) != (neg_row.get("n_injected_errors")):
                    errors.append(f"{tid}: multi negative_ops/n_injected_errors mismatch on negative row")
            # triplet_id suffix must identify the chosen negative row suffix
            neg_suffix = str(neg_row.get("record_id") or "").rsplit(":", 1)[-1]
            if str(tid) != f"{aid}:{s}>{g}:{role}>{tier}:{neg_suffix}":
                errors.append(f"{tid}: triplet_id must equal <anchor>:<s>>{g}:<role>><tier>:<negative_suffix> ({neg_suffix!r})")
            gold = t.get("gold_negative")
            nann = neg_row.get("annotations") or {}
            if not isinstance(gold, dict) or not gold:
                errors.append(f"{tid}: triplet missing gold_negative (gold MQM annotations/scores live on negatives only)")
                gold = {}
            if "gold_positive" in t:
                errors.append(f"{tid}: triplet must not contain gold_positive (positives have no gold MQM score)")
            if gold.get("errors") != nann.get("errors"):
                errors.append(f"{tid}: gold_negative.errors != negative row annotations.errors")
            if gold.get("scores") != nann.get("scores"):
                errors.append(f"{tid}: gold_negative.scores != negative row annotations.scores")
            if (gold.get("scores") or {}).get("penalty_total") != gold.get("penalty_total"):
                errors.append(f"{tid}: gold_negative.penalty_total mismatch")
            if gold.get("error_count") != len(gold.get("errors") or []):
                errors.append(f"{tid}: gold_negative.error_count mismatch")
            if gold.get("error_count") != neg_row.get("n_injected_errors") or gold.get("error_count") != len(neg_ops or []):
                errors.append(f"{tid}: gold_negative.error_count != negative row n_injected_errors/len(negative_ops)")
            gold_errors = gold.get("errors") or []
            if gold_errors and isinstance(gold_errors, list):
                errors.extend(_check_no_overlap(tid, [e for e in gold_errors if isinstance(e, dict)]))
                for ge in gold_errors:
                    if not isinstance(ge, dict):
                        continue
                    gs, gen = ge.get("span_start"), ge.get("span_end")
                    if not (isinstance(gs, int) and isinstance(gen, int) and 0 <= gs <= gen <= len(str(t.get("negative_text") or ""))):
                        errors.append(f"{tid}: gold_negative bad span offsets {gs}:{gen}")
                    elif str(t.get("negative_text") or "")[gs:gen] != (ge.get("span_text") or ""):
                        errors.append(f"{tid}: gold_negative span text mismatch at {gs}:{gen}")
        # attribution
        sdoc, tdoc = doc_by_id.get(f"{aid}:{s}"), doc_by_id.get(f"{aid}:{g}")
        if t.get("source_doc_id") != f"{aid}:{s}" or t.get("target_doc_id") != f"{aid}:{g}":
            errors.append(f"{tid}: source_doc_id/target_doc_id mismatch")
        if sdoc is not None:
            if t.get("source_url") != sdoc.get("url") or str(t.get("source_revision_id")) != str(sdoc.get("revision_id")):
                errors.append(f"{tid}: source_url/source_revision_id do not match source document")
            if t.get("source_title") != sdoc.get("title"):
                errors.append(f"{tid}: source_title does not match source document")
        if tdoc is not None:
            if t.get("target_url") != tdoc.get("url") or str(t.get("target_revision_id")) != str(tdoc.get("revision_id")):
                errors.append(f"{tid}: target_url/target_revision_id do not match target document")
            if t.get("target_title") != tdoc.get("title"):
                errors.append(f"{tid}: target_title does not match target document")
        if _bad_url(t.get("source_url")) or _bad_url(t.get("target_url")):
            errors.append(f"{tid}: malformed attribution url")

    # ---- sampling vs manifest ----------------------------------------------------------------
    samp = manifest.get("sampling") or {}
    pairs = samp.get("pairs") or []
    if samp.get("n_pairs_sampled") != len(pairs):
        errors.append("manifest sampling.n_pairs_sampled != len(pairs)")
    expected_pairs_n = len(anchor_by_id) * int(cfg.get("pairs_per_anchor") or 0)
    if len(pairs) != expected_pairs_n:
        errors.append(f"sampled pairs {len(pairs)} != anchors*pairs_per_anchor {expected_pairs_n}")
    for p in pairs:
        if p.get("anchor_id") not in anchor_by_id:
            errors.append(f"sampling pair references unknown anchor {p.get('anchor_id')!r}")
        if p.get("source_lang") not in lang_set or p.get("target_lang") not in lang_set:
            errors.append(f"sampling pair has invalid language: {p.get('source_lang')!r}->{p.get('target_lang')!r}")
        if p.get("source_lang") == p.get("target_lang"):
            errors.append(f"sampling pair with s == t: {p.get('anchor_id')} {p.get('source_lang')}")
    across: Counter = Counter((p.get("anchor_id"), p.get("source_lang"), p.get("target_lang")) for p in pairs)
    dup_pairs = [k for k, v in across.items() if v > 1]
    if dup_pairs:
        errors.append(f"sampling pairs repeated within an anchor: {dup_pairs[:3]}")
    # each triplet must belong to a sampled pair; per-pair / per-combo counts match
    trip_by_pair: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for t in triplets:
        trip_by_pair.setdefault((t.get("anchor_id"), t.get("source_lang"), t.get("target_lang")), []).append(t)
    expected_pair_keys = {(p.get("anchor_id"), p.get("source_lang"), p.get("target_lang")) for p in pairs}
    for key in trip_by_pair:
        if key not in expected_pair_keys:
            errors.append(f"triplet for unsampled pair {key}")
    for p in pairs:
        key = (p.get("anchor_id"), p.get("source_lang"), p.get("target_lang"))
        tlist = trip_by_pair.get(key, [])
        if p.get("n_triplets") != len(tlist):
            errors.append(f"sampling pair {key}: n_triplets {p.get('n_triplets')} != actual {len(tlist)}")
        combos = p.get("combos") or []
        for c in combos:
            c_trips = [t for t in tlist if t.get("source_role") == c.get("source_role") and t.get("positive_tier") == c.get("positive_tier")]
            neg_ids = c.get("negative_record_ids") or []
            if c.get("source_role") not in (p.get("source_roles") or []):
                errors.append(f"sampling pair {key}: combo source_role {c.get('source_role')!r} not in pair source_roles")
            if c.get("positive_tier") not in (p.get("positive_tiers") or []):
                errors.append(f"sampling pair {key}: combo positive_tier {c.get('positive_tier')!r} not in pair positive_tiers")
            if c.get("skipped"):
                if neg_ids or c_trips:
                    errors.append(f"sampling pair {key}: skipped combo has triplets/negatives")
                if c.get("n_triplets") not in (0, None):
                    errors.append(f"sampling pair {key}: skipped combo has nonzero n_triplets")
                continue
            if len(neg_ids) != negpp or len(set(neg_ids)) != len(neg_ids):
                errors.append(f"sampling pair {key} combo {c.get('source_role')}/{c.get('positive_tier')}: negatives count {len(neg_ids)} != {negpp} or duplicates")
            if c.get("n_triplets") != len(c_trips):
                errors.append(f"sampling pair {key} combo {c.get('source_role')}/{c.get('positive_tier')}: n_triplets mismatch")
            if sorted(t.get("negative_record_id") for t in c_trips) != sorted(neg_ids):
                errors.append(f"sampling pair {key} combo {c.get('source_role')}/{c.get('positive_tier')}: triplet negative ids != combo negative_record_ids")
            # quota / selected / available / fallback consistency
            quota = c.get("quota")
            selected = c.get("selected")
            available = c.get("available")
            if not isinstance(quota, dict) or not isinstance(selected, dict) or not isinstance(available, dict):
                errors.append(f"sampling pair {key} combo {c.get('source_role')}/{c.get('positive_tier')}: missing quota/selected/available metadata")
            else:
                try:
                    qm, qs = int(quota.get("multi")), int(quota.get("single"))
                    sm, ss = int(selected.get("multi")), int(selected.get("single"))
                    am, asg = int(available.get("multi")), int(available.get("single"))
                    if qm < 0 or qs < 0 or qm + qs != negpp:
                        errors.append(f"sampling pair {key} combo: quota multi+single {qm}+{qs} != negatives_per_positive {negpp}")
                    if sm + ss != negpp or sm < 0 or ss < 0:
                        errors.append(f"sampling pair {key} combo: selected multi+single {sm}+{ss} != {negpp}")
                    if qm != min(mnegpp, negpp):
                        errors.append(f"sampling pair {key} combo: quota.multi {qm} != min(multi_negatives_per_positive={mnegpp}, negpp)")
                    if am < sm or asg < ss:
                        errors.append(f"sampling pair {key} combo: selected exceeds available pool sizes")
                    # expected selection: fill quota from each pool, then fall back to the other pool
                    exp_m = min(qm, am) + max(0, min(qs - asg, am - min(qm, am)))
                    exp_s = min(qs, asg) + max(0, min(qm - am, asg - min(qs, asg)))
                    exp_s = negpp - exp_m
                    if sm != exp_m or ss != exp_s:
                        errors.append(f"sampling pair {key} combo: selected {sm}/{ss} != quota-fill expectation {exp_m}/{exp_s} from available {am}/{asg}")
                    fb_s = max(0, qm - am)
                    fb_m = max(0, qs - asg)
                    if c.get("fallback_single_for_multi") != fb_s or c.get("fallback_multi_for_single") != fb_m:
                        errors.append(f"sampling pair {key} combo: fallback metadata mismatch")
                except (TypeError, ValueError):
                    errors.append(f"sampling pair {key} combo: invalid quota/selected/available values")
            neg_rows_c = [row_by_id.get(str(nid)) for nid in neg_ids]
            neg_rows_c = [nr for nr in neg_rows_c if nr is not None]
            actual_complexities = [str(nr.get("complexity", "single")) for nr in neg_rows_c]
            actual_err_counts = [nr.get("n_injected_errors") for nr in neg_rows_c]
            if c.get("negative_complexities") != actual_complexities:
                errors.append(f"sampling pair {key} combo: negative_complexities != chosen negatives")
            if c.get("negative_error_counts") != actual_err_counts:
                errors.append(f"sampling pair {key} combo: negative_error_counts != chosen negatives")
            for t in c_trips:
                if t.get("negative_op") == "untranslated_insert":
                    errors.append(f"triplet {t.get('triplet_id')}: untranslated_insert not allowed")
                t_cx = t.get("negative_complexity")
                if t_cx == "multi":
                    t_neg_ops = t.get("negative_ops") or []
                    op_bad = (not t_neg_ops or any(o not in mops_cfg for o in t_neg_ops)
                              or t.get("negative_op") != "+".join(str(o) for o in t_neg_ops))
                else:
                    op_bad = t.get("negative_op") not in neg_ops_cfg
                if t.get("positive_tier") != c.get("positive_tier") or op_bad:
                    errors.append(f"triplet {t.get('triplet_id')}: tier/op mismatch with combo/config")
            if len(c_trips) != len(neg_ids):
                errors.append(f"sampling pair {key} combo: number of triplets != number of chosen negatives")
    # en rules at pair level: en source => only anchor, en target => only human
    for p in pairs:
        if p.get("source_lang") == "en" and p.get("source_roles") != ["anchor"]:
            errors.append(f"sampling pair {p.get('anchor_id')} en source roles must be ['anchor']")
        if p.get("target_lang") == "en" and p.get("positive_tiers") != ["human"]:
            errors.append(f"sampling pair {p.get('anchor_id')} en target tiers must be ['human']")
        for r in p.get("source_roles") or []:
            if r not in ("anchor",) and r not in src_roles_cfg:
                errors.append(f"sampling pair {p.get('anchor_id')}: source role {r!r} not allowed")
        for tier in p.get("positive_tiers") or []:
            if tier not in ("human",) and tier not in pos_tiers_cfg:
                errors.append(f"sampling pair {p.get('anchor_id')}: positive tier {tier!r} not allowed")

    # sampling counts vs actual triplets
    scounts = samp.get("counts") or {}
    actual_counts = {
        "n_triplets": len(triplets),
        "by_source_role": dict(Counter(t.get("source_role") for t in triplets)),
        "by_positive_tier": dict(Counter(t.get("positive_tier") for t in triplets)),
        "by_negative_op": dict(Counter(t.get("negative_op") for t in triplets)),
        "by_source_lang": dict(Counter(t.get("source_lang") for t in triplets)),
        "by_target_lang": dict(Counter(t.get("target_lang") for t in triplets)),
        "by_pair": {f"{s}->{g}": n for (s, g), n in sorted(Counter((t.get("source_lang"), t.get("target_lang")) for t in triplets).items())},
        "by_anchor": dict(Counter(t.get("anchor_id") for t in triplets)),
        "by_direction": dict(Counter(
            "en->non_en" if t.get("source_lang") == "en" else ("non_en->en" if t.get("target_lang") == "en" else "non_en->non_en")
            for t in triplets)),
        "by_role_tier": {f"{r}|{tier}": n for (r, tier), n in sorted(Counter((t.get("source_role"), t.get("positive_tier")) for t in triplets).items())},
        "by_negative_complexity": dict(Counter(t.get("negative_complexity") for t in triplets)),
        "by_negative_error_count": {
            str(k): v for k, v in sorted(Counter(len(t.get("negative_ops") or [t.get("negative_op")]) for t in triplets).items())
        },
    }
    for key, val in actual_counts.items():
        if scounts.get(key) != val:
            errors.append(f"manifest sampling.counts.{key} != actual triplets")
    if samp.get("multi_negatives_per_positive") != mnegpp:
        errors.append("manifest sampling.multi_negatives_per_positive != config.multi_negatives_per_positive")
    combos_all = [c for p in pairs for c in (p.get("combos") or [])]
    exp_fallbacks = {
        "single_filling_multi_quota": sum(int(c.get("fallback_single_for_multi") or 0) for c in combos_all),
        "multi_filling_single_quota": sum(int(c.get("fallback_multi_for_single") or 0) for c in combos_all),
    }
    if samp.get("quota_fallbacks") != exp_fallbacks:
        errors.append(f"manifest sampling.quota_fallbacks != sum of combo fallbacks ({exp_fallbacks})")
    if samp.get("source_pair_counts") != {lg: sum(1 for p in pairs if p.get("source_lang") == lg) for lg in languages}:
        errors.append("manifest sampling.source_pair_counts mismatch")
    if samp.get("target_pair_counts") != {lg: sum(1 for p in pairs if p.get("target_lang") == lg) for lg in languages}:
        errors.append("manifest sampling.target_pair_counts mismatch")

    # ---- manifest counts ---------------------------------------------------------------------
    counts = manifest.get("counts") or {}
    actual_c = {
        "total_anchors": len(anchors), "total_documents": len(docs),
        "total_candidates": len(rows), "total_triplets": len(triplets),
        "by_candidate_kind": dict(Counter(r.get("candidate_kind") for r in rows)),
        "by_label_status": dict(Counter((r.get("annotations") or {}).get("label_status") for r in rows)),
        "by_lang": dict(Counter(r.get("lang") for r in rows)),
        "by_anchor": dict(Counter(r.get("anchor_id") for r in rows)),
        "perturbed_total": sum(1 for r in rows if r.get("candidate_kind") == "perturbed"),
        "by_base_tier_perturbed": dict(Counter(r.get("base_tier") for r in rows if r.get("candidate_kind") == "perturbed")),
        "by_perturbation": dict(Counter(r.get("perturbation") for r in rows if r.get("candidate_kind") == "perturbed")),
        "by_complexity": dict(Counter(r.get("complexity") for r in rows if r.get("candidate_kind") == "perturbed")),
        "by_error_count": {
            str(k): v for k, v in sorted(Counter(int(r.get("n_injected_errors", 0)) for r in rows if r.get("candidate_kind") == "perturbed").items())
        },
        "by_triplet_source_lang": actual_counts["by_source_lang"],
        "by_triplet_target_lang": actual_counts["by_target_lang"],
        "by_source_role": actual_counts["by_source_role"],
        "by_positive_tier": actual_counts["by_positive_tier"],
        "by_negative_op": actual_counts["by_negative_op"],
        "by_pair": actual_counts["by_pair"],
        "by_direction": actual_counts["by_direction"],
        "by_triplet_negative_complexity": actual_counts["by_negative_complexity"],
        "by_triplet_negative_error_count": actual_counts["by_negative_error_count"],
    }
    for key, val in actual_c.items():
        if counts.get(key) != val:
            errors.append(f"manifest counts.{key} != actual")

    # ---- manifest negatives block ------------------------------------------------------------
    negs = manifest.get("negatives") or {}
    if negs.get("ops_config") != neg_ops_cfg:
        errors.append("manifest negatives.ops_config != config.negative_ops")
    if counts_mode:
        mneg = negs.get("multi_perturbation")
        base_rows_all = [r for r in rows if r.get("candidate_kind") in ("human", "better")]
        base_ids_all = [str(r.get("record_id")) for r in base_rows_all]
        pert_rows = [r for r in rows if r.get("candidate_kind") == "perturbed"]
        exp_enabled = bool(mcfg.get("enabled", False))
        if not isinstance(mneg, dict):
            errors.append("manifest negatives.multi_perturbation missing")
        else:
            if mneg.get("config") != mcfg:
                errors.append("manifest negatives.multi_perturbation.config != manifest config.multi_perturbation")
            if mneg.get("mode") != "counts":
                errors.append("manifest negatives.multi_perturbation.mode must be 'counts' in counts mode")
            if mneg.get("enabled") != exp_enabled:
                errors.append("manifest negatives.multi_perturbation.enabled != config.multi_perturbation.enabled")
            exp_counts = mcfg.get("counts")
            if negs.get("mode") != "counts":
                errors.append("manifest negatives.mode must be 'counts' in counts mode")
            if mneg.get("counts") != exp_counts:
                errors.append("manifest negatives.multi_perturbation.counts != config.multi_perturbation.counts")
            if negs.get("counts_config") != exp_counts:
                errors.append("manifest negatives.counts_config != config.multi_perturbation.counts")
            per_n = mneg.get("per_n")
            if not isinstance(per_n, dict):
                errors.append("manifest negatives.multi_perturbation.per_n missing")
                per_n = {}
            elif counts_valid is not None and set(per_n) != set(counts_valid):
                errors.append("manifest negatives.multi_perturbation.per_n keys != config counts keys")
            if negs.get("per_n") != per_n:
                errors.append("manifest negatives.per_n != multi_perturbation.per_n")
            # Summary mirrors must equal sums derived from per_n and actual perturbed rows.
            sum_gen = 0
            sum_gen_single = 0
            sum_gen_multi = 0
            for n_key, st in per_n.items():
                if not isinstance(st, dict):
                    continue
                g = st.get("generated")
                if not isinstance(g, int) or isinstance(g, bool):
                    continue
                sum_gen += g
                if str(n_key) == "1":
                    sum_gen_single += g
                elif str(n_key).isdigit() and int(n_key) >= 2:
                    sum_gen_multi += g
            actual_single_rows = sum(1 for r in pert_rows if r.get("n_injected_errors") == 1)
            actual_multi_rows = sum(
                1 for r in pert_rows
                if isinstance(r.get("n_injected_errors"), int) and not isinstance(r.get("n_injected_errors"), bool)
                and r.get("n_injected_errors") >= 2
            )
            if mneg.get("total_generated") != sum_gen:
                errors.append("manifest negatives.multi_perturbation.total_generated != sum(per_n.generated)")
            if mneg.get("total_generated") != len(pert_rows):
                errors.append("manifest negatives.multi_perturbation.total_generated != actual perturbed rows")
            if mneg.get("total_generated_single") != sum_gen_single:
                errors.append("manifest negatives.multi_perturbation.total_generated_single != sum(per_n[n=1].generated)")
            if mneg.get("total_generated_single") != actual_single_rows:
                errors.append("manifest negatives.multi_perturbation.total_generated_single != actual single rows")
            if mneg.get("total_generated_multi") != sum_gen_multi:
                errors.append("manifest negatives.multi_perturbation.total_generated_multi != sum(per_n[n>=2].generated)")
            if mneg.get("total_generated_multi") != actual_multi_rows:
                errors.append("manifest negatives.multi_perturbation.total_generated_multi != actual multi rows")
            if mneg.get("base_rows_total") != len(base_rows_all):
                errors.append("manifest negatives.multi_perturbation.base_rows_total != base rows count")
            if not exp_enabled:
                if pert_rows:
                    errors.append("counts mode enabled=false must have no perturbed rows")
                for n_key, st in per_n.items():
                    if isinstance(st, dict) and st.get("generated") != 0:
                        errors.append(f"counts per_n[{n_key}] generated must be 0 when enabled=false")
            elif counts_valid is not None:
                for n_key in sorted(counts_valid, key=int):
                    n = int(n_key)
                    exp_val = counts_valid[n_key]
                    st = per_n.get(n_key)
                    if not isinstance(st, dict):
                        errors.append(f"manifest negatives.multi_perturbation.per_n[{n_key!r}] missing")
                        continue
                    exp_mode = "all" if exp_val == "all" else "numeric"
                    if st.get("n") != n:
                        errors.append(f"per_n[{n_key}].n mismatch")
                    if st.get("mode") != exp_mode:
                        errors.append(f"per_n[{n_key}].mode {st.get('mode')!r} != {exp_mode!r}")
                    if st.get("value") != exp_val or st.get("requested") != exp_val:
                        errors.append(f"per_n[{n_key}] value/requested != config value {exp_val!r}")
                    n_rows = [r for r in pert_rows if r.get("n_injected_errors") == n]
                    gen = len(n_rows)
                    if st.get("generated") != gen:
                        errors.append(f"per_n[{n_key}].generated {st.get('generated')} != actual {gen} rows")
                    if exp_mode == "all":
                        if st.get("shortfall") != 0:
                            errors.append(f"per_n[{n_key}].shortfall must be 0 in all mode")
                        if st.get("exhausted") is not True:
                            errors.append(f"per_n[{n_key}].exhausted must be true in all mode")
                    else:
                        want = int(exp_val)
                        if gen > want:
                            errors.append(f"per_n[{n_key}] generated {gen} exceeds requested {want}")
                        exp_short = max(0, want - gen)
                        if st.get("shortfall") != exp_short:
                            errors.append(f"per_n[{n_key}].shortfall {st.get('shortfall')} != {exp_short}")
                        if exp_short > 0 and st.get("exhausted") is not True:
                            errors.append(f"per_n[{n_key}].exhausted must be true when shortfall > 0")
                    total_possible = len(base_rows_all) * math.comb(len(mops_cfg), n) if len(mops_cfg) >= n else 0
                    if st.get("total_possible_combinations") != total_possible:
                        errors.append(f"per_n[{n_key}].total_possible_combinations != {total_possible}")
                    if st.get("combinations_per_base") != (math.comb(len(mops_cfg), n) if len(mops_cfg) >= n else 0):
                        errors.append(f"per_n[{n_key}].combinations_per_base mismatch")
                    attempts = st.get("attempts_total")
                    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < gen:
                        errors.append(f"per_n[{n_key}].attempts_total invalid (< generated)")
                        attempts = gen
                    skips = st.get("skip_counts")
                    if not isinstance(skips, dict) or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in skips.values()):
                        errors.append(f"per_n[{n_key}].skip_counts invalid")
                        skips = {}
                    discarded = st.get("discarded_unselected", 0)
                    if not isinstance(discarded, int) or isinstance(discarded, bool) or discarded < 0:
                        errors.append(f"per_n[{n_key}].discarded_unselected invalid")
                        discarded = 0
                    vpool = st.get("valid_pool_size")
                    if vpool != gen + discarded:
                        errors.append(f"per_n[{n_key}].valid_pool_size != generated + discarded_unselected")
                    if attempts != gen + discarded + sum(int(v) for v in skips.values()):
                        errors.append(f"per_n[{n_key}]: attempts_total != generated + discarded_unselected + sum(skip_counts)")
                    catt = st.get("combinations_attempted")
                    if not isinstance(catt, int) or isinstance(catt, bool) or catt < 0 or catt > total_possible:
                        errors.append(f"per_n[{n_key}].combinations_attempted invalid")
                        catt = 0
                    if st.get("unattempted_combinations") != total_possible - catt:
                        errors.append(f"per_n[{n_key}].unattempted_combinations mismatch")
                    if exp_mode == "all" and (catt != total_possible or discarded != 0):
                        errors.append(f"per_n[{n_key}] all mode must attempt every combination and discard 0")
                    k_dist = Counter(str(int(r.get("n_injected_errors", 0))) for r in n_rows)
                    if st.get("k_distribution") != dict(sorted(k_dist.items())):
                        errors.append(f"per_n[{n_key}].k_distribution != actual rows")
                    ops_dist = Counter(o for r in n_rows for o in (r.get("perturbation_ops") or []))
                    if st.get("ops_distribution") != dict(sorted(ops_dist.items())):
                        errors.append(f"per_n[{n_key}].ops_distribution != actual rows")
                    combos_cnt = Counter("+".join(r.get("perturbation_ops") or []) for r in n_rows)
                    if st.get("ops_combo_counts") != dict(sorted(combos_cnt.items(), key=lambda kv: (-kv[1], kv[0]))):
                        errors.append(f"per_n[{n_key}].ops_combo_counts != actual rows")
                    if st.get("base_rows_total") != len(base_rows_all):
                        errors.append(f"per_n[{n_key}].base_rows_total mismatch")
                    pbc = st.get("per_base_counts") or {}
                    pba = st.get("per_base_attempts") or {}
                    pbca = st.get("per_base_combinations_attempted") or {}
                    bc_actual = Counter(str(r.get("base_record_id")) for r in n_rows)
                    if any(int(pbc.get(bid, 0)) != int(bc_actual.get(bid, 0)) for bid in base_ids_all):
                        errors.append(f"per_n[{n_key}].per_base_counts != actual rows")
                    if sum(int(v) for v in pbc.values()) != gen:
                        errors.append(f"per_n[{n_key}].per_base_counts sum != generated")
                    if st.get("bases_covered") != sum(1 for v in bc_actual.values() if v > 0):
                        errors.append(f"per_n[{n_key}].bases_covered != bases with rows")
                    if sum(int(v) for v in pba.values()) != attempts:
                        errors.append(f"per_n[{n_key}].per_base_attempts sum != attempts_total")
                    if sum(int(v) for v in pbca.values()) != catt:
                        errors.append(f"per_n[{n_key}].per_base_combinations_attempted sum != combinations_attempted")
                    exp_pool = _counts_pool_sizes(base_rows_all, languages, Counter(bc_actual))
                    if st.get("pool_sizes") != exp_pool:
                        errors.append(f"per_n[{n_key}].pool_sizes != actual rows")
                    exp_by_lang: dict[str, dict[str, int]] = {}
                    for r in base_rows_all:
                        exp_by_lang.setdefault(str(r.get("lang")), {}).setdefault(str(r.get("base_tier")), 0)
                    for r in n_rows:
                        exp_by_lang[str(r.get("lang"))][str(r.get("base_tier"))] += 1
                    if st.get("by_lang") != exp_by_lang:
                        errors.append(f"per_n[{n_key}].by_lang != actual rows")
    else:
        actual_pert = Counter(
            (r.get("lang"), r.get("base_tier"), r.get("perturbation"))
            for r in rows if r.get("candidate_kind") == "perturbed" and r.get("complexity", "single") == "single"
        )
        byl = negs.get("by_lang") or {}
        for (lg, tier, op), n in actual_pert.items():
            if (byl.get(lg) or {}).get(tier, {}).get(op, {}).get("applied") != n:
                errors.append(f"manifest negatives.by_lang[{lg}][{tier}][{op}].applied != {n}")
        for lg, tiers in byl.items():
            for tier, ops in tiers.items():
                for op, st in ops.items():
                    n = actual_pert.get((lg, tier, op), 0)
                    if st.get("applied") != n:
                        errors.append(f"manifest negatives.by_lang[{lg}][{tier}][{op}].applied {st.get('applied')} != {n}")
        # ---- multi perturbation block (legacy) ------------------------------------------------
        mneg = negs.get("multi_perturbation")
        if not isinstance(mneg, dict):
            errors.append("manifest negatives.multi_perturbation missing")
        else:
            if mneg.get("config") != mcfg:
                errors.append("manifest negatives.multi_perturbation.config != manifest config.multi_perturbation")
            exp_enabled = bool(mcfg.get("enabled", False))
            exp_requested = mcount if exp_enabled else 0
            multi_rows = [r for r in rows if r.get("candidate_kind") == "perturbed" and r.get("complexity") == "multi"]
            if mneg.get("enabled") != exp_enabled:
                errors.append("manifest negatives.multi_perturbation.enabled != config.multi_perturbation.enabled")
            if mneg.get("requested") != exp_requested:
                errors.append(f"manifest negatives.multi_perturbation.requested {mneg.get('requested')} != {exp_requested}")
            if mneg.get("generated") != len(multi_rows):
                errors.append(f"manifest negatives.multi_perturbation.generated {mneg.get('generated')} != {len(multi_rows)} multi rows")
            if mneg.get("shortfall") != exp_requested - len(multi_rows):
                errors.append("manifest negatives.multi_perturbation.shortfall != requested - generated")
            if exp_enabled and len(multi_rows) != exp_requested:
                errors.append(f"multi_perturbation enabled with count={exp_requested} but generated {len(multi_rows)} multi rows")
            if negs.get("multi_pool_sizes") != (mneg.get("pool_sizes") or {}):
                errors.append("manifest negatives.multi_pool_sizes != multi_perturbation.pool_sizes")
            # row-derived distributions
            k_dist = Counter()
            ops_dist = Counter()
            combo_counts = Counter()
            per_base = Counter()
            byl_multi: dict[str, dict[str, int]] = {}
            for mr in multi_rows:
                mops = mr.get("perturbation_ops") or []
                k_dist[str(len(mops))] += 1
                ops_dist.update(mops)
                combo_counts["+".join(mops)] += 1
                per_base[str(mr.get("base_record_id"))] += 1
                byl_multi.setdefault(str(mr.get("lang")), {})[str(mr.get("base_tier"))] = (
                    byl_multi.setdefault(str(mr.get("lang")), {}).get(str(mr.get("base_tier")), 0) + 1
                )
            if mneg.get("k_distribution") != dict(sorted(k_dist.items())):
                errors.append("manifest negatives.multi_perturbation.k_distribution != actual multi rows")
            if mneg.get("ops_distribution") != dict(sorted(ops_dist.items())):
                errors.append("manifest negatives.multi_perturbation.ops_distribution != actual multi rows")
            if mneg.get("ops_combo_counts") != dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))):
                errors.append("manifest negatives.multi_perturbation.ops_combo_counts != actual multi rows")
            if mneg.get("by_lang") != byl_multi:
                errors.append("manifest negatives.multi_perturbation.by_lang != actual multi rows")
            pbc = mneg.get("per_base_counts") or {}
            if any(int(pbc.get(str(b.get("record_id")), 0)) != int(per_base.get(str(b.get("record_id")), 0))
                   for b in rows if b.get("candidate_kind") in ("human", "better")):
                errors.append("manifest negatives.multi_perturbation.per_base_counts != actual multi rows")
            if sum(int(v) for v in per_base.values()) != len(multi_rows):
                errors.append("internal: multi per-base count sum mismatch")
            if mneg.get("bases_covered") != len(per_base):
                errors.append("manifest negatives.multi_perturbation.bases_covered != bases with multi rows")
            if not isinstance(mneg.get("attempts_total"), int) or int(mneg.get("attempts_total", -1)) < len(multi_rows):
                errors.append("manifest negatives.multi_perturbation.attempts_total invalid (< generated)")
            if sum(int(v) for v in (mneg.get("skip_counts") or {}).values()) != int(mneg.get("attempts_total", 0)) - len(multi_rows):
                errors.append("manifest negatives.multi_perturbation skip counts + generated != attempts_total")
            pba = mneg.get("per_base_attempts") or {}
            if sum(int(v) for v in pba.values()) != int(mneg.get("attempts_total", -1)):
                errors.append("manifest negatives.multi_perturbation.per_base_attempts sum != attempts_total")

    # ---- better block ------------------------------------------------------------------------
    better_rows = [r for r in rows if r.get("candidate_kind") == "better"]
    better = manifest.get("better") or {}
    expected_better = len(anchor_by_id) * len([lg for lg in languages if lg != "en"])
    if better.get("expected") != expected_better:
        errors.append(f"manifest better.expected {better.get('expected')} != {expected_better}")
    if better.get("accepted") != len(better_rows):
        errors.append(f"manifest better.accepted {better.get('accepted')} != {len(better_rows)} better rows")
    if better.get("accepted_by_lang") != dict(Counter(r.get("lang") for r in better_rows)):
        errors.append("manifest better.accepted_by_lang mismatch")
    if better.get("no_better_for_en") is not True:
        errors.append("manifest better.no_better_for_en must be true")

    # ---- usage / failures / llm consistency --------------------------------------------------
    calls = usage.get("calls") or []
    summ = usage.get("summary") or {}
    if summ.get("accepted") != sum(1 for c in calls if c.get("status") == "accepted"):
        errors.append("usage summary.accepted != accepted calls")
    if summ.get("requests") != len(calls):
        errors.append("usage summary.requests != len(calls)")
    if failures_file is None or failures_file != usage.get("failures", []):
        errors.append("failures.jsonl != usage.json failures")
    acc_improve = [c for c in calls if c.get("kind") == "improve" and c.get("status") == "accepted"]
    rej_improve = [c for c in calls if c.get("kind") == "improve" and c.get("status") == "rejected"]
    if len(acc_improve) != len(better_rows):
        errors.append(f"usage accepted improve calls {len(acc_improve)} != better rows {len(better_rows)}")
    if len(acc_improve) + len(rej_improve) != len(calls):
        errors.append("usage contains non-improve calls (triplet pipeline only has improve LLM calls)")
    accepted_rids = {str(c.get("request_id")) for c in acc_improve}
    row_rids = {str((r.get("provenance") or {}).get("request_id")) for r in better_rows}
    if accepted_rids != row_rids:
        errors.append("accepted improve call request_ids != better row provenance.request_ids")
    rej_fail_rids = {str(f.get("request_id")) for f in (usage.get("failures") or []) if f.get("status") == "rejected"}
    rej_call_rids = {str(c.get("request_id")) for c in rej_improve}
    if rej_call_rids != rej_fail_rids:
        errors.append("rejected improve calls != rejected failures request_ids")
    pv = manifest.get("prompt_versions") or {}
    pv_improve = str(pv.get("improve") or "")
    if not pv_improve:
        errors.append("manifest prompt_versions.improve missing")
    if pv.get("judge") is not None:
        errors.append("manifest prompt_versions.judge should be null (MQM judge not run in Phase 1)")
    for c in calls:
        rid = str(c.get("request_id") or "")
        if c.get("kind") == "improve" and pv_improve and not rid.endswith(":" + pv_improve):
            errors.append(f"usage call {rid!r}: improve prompt version mismatch (expected {pv_improve!r})")
        if c.get("batch"):
            errors.append(f"usage call {rid!r}: batch provenance not allowed (sync only, no Batch API)")
    if summ.get("batch_requests") != 0:
        errors.append("usage summary.batch_requests must be 0")
    llm_logged = manifest.get("llm") or {}
    if llm_logged.get("batch") is not False or llm_logged.get("batch_ids"):
        errors.append("manifest llm.batch must be false with no batch_ids (sync only)")
    for key in ("requests", "accepted", "rejected", "skipped", "input_tokens", "output_tokens", "reasoning_tokens",
                "total_tokens", "cached_hits", "cost_usd", "cost_complete"):
        if llm_logged.get(key) != summ.get(key):
            errors.append(f"manifest llm.{key} != usage summary.{key}")
    if llm_logged.get("backend") != cfg.get("backend"):
        errors.append("manifest llm.backend != config.backend")
    if cfg.get("no_llm") and (calls or better_rows):
        errors.append("no_llm build must have no LLM calls and no better rows")
    if not cfg.get("no_llm"):
        for c in calls:
            if c.get("status") == "accepted" and not (c.get("provider") and c.get("model")):
                errors.append(f"usage accepted call {c.get('request_id')!r} missing provider/model")
            if c.get("status") == "accepted" and c.get("cached") is False and c.get("cost_usd") is None:
                errors.append(f"usage accepted uncached call {c.get('request_id')!r} missing cost_usd")
            if c.get("status") == "accepted" and c.get("cached") is True and (c.get("cost_usd") or 0) != 0:
                errors.append(f"usage cached call {c.get('request_id')!r} has nonzero cost")

    # ---- acquisition / manifest basics -------------------------------------------------------
    acq = manifest.get("acquisition") or {}
    if acq.get("source") != "wikipedia_pages":
        errors.append("manifest acquisition.source must be 'wikipedia_pages'")
    if (acq.get("titles") or []) != [a.get("source_title") for a in anchors]:
        errors.append("manifest acquisition.titles != anchors source titles")
    pages = acq.get("pages") or []
    if len(pages) != len(anchors):
        errors.append("manifest acquisition.pages count != anchors count")
    for pg in pages:
        aid = pg.get("anchor_id")
        if aid not in anchor_by_id:
            errors.append(f"manifest acquisition.pages unknown anchor {aid!r}")
            continue
        for lg in languages:
            pi = (pg.get("languages") or {}).get(lg)
            doc = doc_by_id.get(f"{aid}:{lg}") or {}
            if not pi:
                errors.append(f"manifest acquisition.pages[{aid}] missing language {lg}")
                continue
            if pi.get("url") != doc.get("url") or str(pi.get("revision_id")) != str(doc.get("revision_id")):
                errors.append(f"manifest acquisition.pages[{aid}][{lg}] url/revision mismatch with documents.jsonl")
            for key in ("title", "timestamp"):
                if pi.get(key) in (None, "") or pi.get(key) != doc.get(key):
                    errors.append(f"manifest acquisition.pages[{aid}][{lg}] {key} mismatch")
    if manifest.get("schema_version") is None or manifest.get("pipeline_version") is None:
        errors.append("manifest schema_version/pipeline_version missing")
    if manifest.get("name") is None or manifest.get("created_utc") is None:
        errors.append("manifest name/created_utc missing")

    # ---- secret leak check (only if a key is present in the environment) ---------------------
    key = os.environ.get("OPENAI_API_KEY")
    if key and len(key) >= 12:
        key_bytes = key.encode("utf-8")
        for p in dataset_dir.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".csv", ".html", ".txt"):
                try:
                    if key_bytes in p.read_bytes():
                        errors.append(f"API key value found in output file {p.name}")
                except Exception:
                    pass
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a synth-mqm triplet dataset folder")
    ap.add_argument("dataset_dir")
    ap.add_argument("--env-file", default=None, help="optional .env file to load for the secret-leak scan (never printed)")
    args = ap.parse_args(argv)
    if args.env_file:
        try:
            from dotenv import load_dotenv

            load_dotenv(args.env_file, override=False)
        except Exception as exc:  # noqa: BLE001
            print(f"error: could not load env file: {type(exc).__name__}", file=sys.stderr)
            return 2
    d = Path(args.dataset_dir)
    if not (d / "manifest.json").exists():
        print(f"error: not a dataset folder: {d}", file=sys.stderr)
        return 2
    errs = validate(d)
    if errs:
        print(f"FAILED ({len(errs)} issues):")
        for e in errs[:50]:
            print("  -", e)
        return 1
    docs = sum(1 for _ in (d / "documents.jsonl").open(encoding="utf-8"))
    rows = sum(1 for _ in (d / "candidates.jsonl").open(encoding="utf-8"))
    trips = sum(1 for _ in (d / "triplets.jsonl").open(encoding="utf-8"))
    print(f"OK: {d} — {docs} documents, {rows} candidates, {trips} triplets; all integrity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
