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
- LLM-perturbed rows: eligible English and non-English base rows per config
  `llm_perturbation.base_tier` ("better" default = better row per doc when available else human, so
  English uses its human/anchor row; "human" = human rows only; "both" = human and better); base_tier
  matches the selected base row; pending-audit labels only; full edit replay/QC/verifier checks
- candidate groups / HF subsets (grouped schema): every candidate has canonical `group` (and negatives
  `negative_family`), triplets have matching `negative_group`, documents carry `group_counts`,
  `subsets/<group>.jsonl` are exact deterministic-order partitions of `candidates.jsonl` with hashes/
  rows/bytes in `manifest.files`, `subsets/document_groups.jsonl` matches documents/rows; canonical
  groups: positive, better, negative_rule_based, negative_llm, negative_rtt (English docs have 0
  `better` but can have `negative_llm`/`negative_rtt`); pre-group datasets remain valid
- round-trip-translation (RTT) rows: strict `rtt_perturbation` config (base_tier better/human/both,
  pivots, ratio bounds, count), eligible base selection, pending-audit label, no typed errors/scores,
  exact structural replay from base_text (segment/source/pivot/back-translated sentence), ratio and
  word-length recomputation/filter bounds, unique per-base candidate text, record-id pattern
- triplets: s != t; refs exist; texts match referenced rows; role/tier rules (en only anchor/human;
  no better for en); negative base_tier == positive tier; negative_group matches negative row
  (grouped schema); op/perturbation_ops/complexity match; deterministic `gold_negative`, LLM
  `llm_negative`, or RTT `rtt_negative` (RTT has no typed error count and no gold/llm payload);
  NO `gold_positive` field anywhere; attribution URLs/revision ids match documents; unique triplet_id
- sampling counts / pairs / combo quota+selected+fallbacks (multi/single/RTT) / negatives match
  manifest; multi perturbation stats in manifest match actual multi rows; RTT per-doc stats match rows
- usage/failures/manifest consistency; prompt versions; batch == false
- secret scan with current OPENAI_API_KEY (never printed)
Returns exit code 0 when everything passes.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import itertools
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.anchored import _is_prose_like  # noqa: E402
from synth_mqm.improve import is_eligible_better_row  # noqa: E402
from synth_mqm.llm import load_env  # noqa: E402
from synth_mqm.llm_perturb import (  # noqa: E402
    LLM_OPS,
    LLM_V2_OPS,
    PERTURB_PROMPT_VERSION_V1,
    PERTURB_PROMPT_VERSION_V2,
    PERTURB_QC_VERSION,
    PERTURB_VERIFY_PROMPT_VERSION,
    PERTURB_VERIFY_PROMPT_VERSION_V2,
    is_v2_prompt_version,
    llm_edit_region,
    min_severity_score_for_op,
    validate_llm_perturb_payload,
    validate_perturb_verify_payload,
    verify_prompt_version_for,
)
from synth_mqm.llm_perturb import levenshtein_ratio as llm_levenshtein_ratio  # noqa: E402
from synth_mqm.perturb import (  # noqa: E402
    NE_SWAP_STRICT_NOTE,
    PERTURBATIONS,
    TEXT_STRICT_POLICY,
    has_balanced_quotes,
    has_cjk,
    is_strict_named_entity,
    is_strict_parenthetical,
    is_strict_prose_sentence,
    split_sentences,
    strict_ne_swap_problems,
    word_count,
)
from synth_mqm.rtt_perturb import (  # noqa: E402
    RTT_ALLOWED_HOPS,
    RTT_TYPES,
    _eligible_rtt_bases,
    _language_sanity,
    compute_document_selection_plans,
    paragraph_spans,
    plan_rtt_slots,
    rtt_risk_features,
    rtt_risk_score,
    selection_plan_defs,
    sentence_paragraph_index,
    validate_rtt_config,
)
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
NO_OP_BETTER_REJECTION_REASON = "no_op_better_rejected"
# Character-weighted tokenization for fast long-document similarity (CJK characters individually).
_SIM_TOKEN_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]|[^\W\d_]+|\d+|\s+|[^\w\s]|.",
    re.UNICODE,
)


def _problems_indicate_noop_better(problems: object) -> bool:
    if isinstance(problems, list):
        return any(
            "no_effective_edits" in str(p) or "no_op_better_rejected" in str(p)
            for p in problems
        )
    return "no_effective_edits" in str(problems) or "no_op_better_rejected" in str(problems)
DELETION_OPS = {"punct_delete", "sentence_delete", "word_drop", "parenthetical_delete"}
REPLACEMENT_REPLAY_OPS = {"num_swap", "ne_swap", "word_swap", "char_typo", "punct_add", "case_error", "span_repeat"}
ADDITION_OPS = {"sentence_duplicate", "unrelated_insert"}
TRUNCATE_OPS = {"sentence_truncate"}
ALLOWED_EVAL_STRATA = (
    "source_role", "positive_tier", "negative_complexity", "source_lang", "target_lang", "negative_op",
    "anchor_id", "direction", "rtt_type", "rtt_hops", "rtt_density_tier", "rtt_segment_count",
    "perturbation_tier",
)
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
NEGATIVE_FAMILY_BY_GROUP = {
    "negative_rule_based": "rule_based",
    "negative_llm": "llm",
    "negative_rtt": "rtt",
}
RTT_SUPPORTED_LANGS = ("en", "fr", "de", "pt", "es", "zh", "ja", "ru")
RTT_BASE_TIERS = ("better", "human", "both")
RTT_CONFIG_KEYS = {
    "enabled", "count", "base_tier", "provider", "pivots", "min_levenshtein_ratio",
    "max_levenshtein_ratio", "min_word_length_ratio", "max_word_length_ratio", "seed",
    "types", "max_attempts_per_row", "selection",
}
RTT_SELECTION_RTT_KEYS = {
    "rtt_type", "hops", "pivot_chain", "pivot", "hop_directions", "provider", "models",
    "density_tier", "selection_plan_id", "plan_index", "target_sentences", "eligible_sentences",
    "eligible_paragraphs", "target_fraction", "segment_count", "segments",
}
RTT_SEGMENT_KEYS = {
    "segment_index", "source_sentence", "segment_start", "segment_end", "paragraph_index",
    "risk_score", "risk_features", "attempt", "hop_outputs", "back_translated_sentence",
    "levenshtein_ratio", "similarity", "word_length_ratio", "input_words", "output_words",
}
RTT_SELECTION_PROV_KEYS = {
    "distinct_paragraphs", "risk_aware", "density_tier", "selection_plan_id", "plan_index",
    "target_sentences", "segment_count", "target_fraction", "eligible_sentences",
    "eligible_paragraphs", "max_attempts_per_row", "attempts_total", "skip_counts",
    "initial_selected", "selected_candidates", "skipped_attempts",
}
DOCUMENT_GROUPS_FILE = "subsets/document_groups.jsonl"


def _group_count_stats(vals: list[int]) -> dict[str, Any]:
    ss = sorted(int(v) for v in vals)
    if not ss:
        return {"min": 0, "median": 0, "max": 0, "total": 0, "mean": 0.0, "docs": 0}
    return {
        "min": ss[0], "median": ss[len(ss) // 2], "max": ss[-1], "total": sum(ss),
        "mean": round(sum(ss) / len(ss), 4), "docs": len(ss),
    }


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


def _check_ne_swap_strict(rid: str, err: dict[str, Any], cand: str) -> list[str]:
    """Strict_v1 deterministic ne_swap checks: proper-name pair, comparable shape, CJK, note/type."""
    problems: list[str] = []
    if err.get("perturbation") != "ne_swap":
        return problems
    orig = err.get("original_span_text")
    repl = err.get("span_text")
    for label, val in (("original_span_text", orig), ("replacement span_text", repl)):
        if not isinstance(val, str) or not val:
            problems.append(f"{rid}: strict ne_swap {label} missing/non-string")
        elif not is_strict_named_entity(val):
            problems.append(f"{rid}: strict ne_swap {label} {val!r} is not a strict proper-name entity")
    if isinstance(orig, str) and isinstance(repl, str) and orig and repl:
        for prob in strict_ne_swap_problems(orig, repl):
            problems.append(f"{rid}: strict ne_swap pair rejected: {prob}")
    s, e = err.get("span_start"), err.get("span_end")
    valid_offsets = (
        isinstance(s, int) and not isinstance(s, bool) and isinstance(e, int)
        and not isinstance(e, bool) and 0 <= s <= e <= len(cand)
    )
    if valid_offsets:
        if cand[s:e] != repl:
            problems.append(f"{rid}: strict ne_swap replacement candidate slice != span_text")
        for sent in split_sentences(cand):
            overlaps = (
                (e > s and s < sent.end and sent.start < e)
                or (e == s and sent.start <= s <= sent.end)
            )
            if overlaps and has_cjk(sent.text):
                problems.append(f"{rid}: strict ne_swap target sentence contains CJK")
                break
    if err.get("note") != NE_SWAP_STRICT_NOTE:
        problems.append(
            f"{rid}: strict ne_swap note {err.get('note')!r} != {NE_SWAP_STRICT_NOTE!r}"
        )
    if err.get("type") != "accuracy/mistranslation" or err.get("severity") != "major":
        problems.append(f"{rid}: strict ne_swap type/severity must be accuracy/mistranslation major")
    return problems


def _check_text_policy_strict(
    rid: str, base: str, cand: str, errs: list[dict[str, Any]], ops_field: list[str],
) -> list[str]:
    """Strict_v1 deterministic text-policy checks for affected ops (CJK units, parentheticals, sentences).

    For multi-row edits, each strict error's declared removed/original/inserted text is grounded
    against the actual base_text -> candidate_text diff, so metadata-only tampering is rejected
    even when the final candidate span slice itself is unchanged/self-consistent.
    """
    problems: list[str] = []
    base_s = base if isinstance(base, str) else ""
    cand_s = cand if isinstance(cand, str) else ""

    def _diff_changed(a: str, b: str) -> tuple[list[str], list[str]]:
        a_changed: list[str] = []
        b_changed: list[str] = []
        if a == b:
            return a_changed, b_changed
        # Exact token-level diff: words/digits/whitespace/punctuation (CJK characters
        # individually) after trimming the common token prefix/suffix. Full-document
        # char-level SequenceMatcher is quadratic on large wiki articles, and
        # autojunk=True on tokens makes popular tokens junk so changed blocks balloon and
        # include unchanged words (wrongly grounding tampered strict_v1 metadata). For
        # long spans, content-defined chunking (CDC) aligns identical token runs and only
        # the small changed blocks are diffed exactly with autojunk=False.
        ta = _SIM_TOKEN_RE.findall(a)
        tb = _SIM_TOKEN_RE.findall(b)
        nat, nbt = len(ta), len(tb)
        nn = min(nat, nbt)
        tp = 0
        while tp < nn and ta[tp] == tb[tp]:
            tp += 1
        ts = 0
        while ts < nn - tp and ta[nat - 1 - ts] == tb[nbt - 1 - ts]:
            ts += 1
        mat = ta[tp:nat - ts]
        mbt = tb[tp:nbt - ts]

        exact_token_limit = 1_500_000
        cdc_window = 4
        cdc_mask = 127
        cdc_base = 1_000_003
        cdc_mod = (1 << 64) - 1
        cdc_power = pow(cdc_base, cdc_window, 1 << 64)
        # Token-string -> integer mapping shared by both sides so CDC boundaries depend
        # only on local token content (and are identical for identical token runs).
        token_ids: dict[str, int] = {}

        def _chunk_bounds(tokens: list[str]) -> list[tuple[int, int]]:
            n = len(tokens)
            if n == 0:
                return []
            if n <= cdc_window:
                return [(0, n)]
            ids: list[int] = []
            for tok in tokens:
                idx = token_ids.get(tok)
                if idx is None:
                    idx = len(token_ids) + 1
                    token_ids[tok] = idx
                ids.append(idx)
            bounds: list[tuple[int, int]] = []
            start = 0
            h = 0
            for i, x in enumerate(ids):
                h = (h * cdc_base + x) & cdc_mod
                if i >= cdc_window:
                    h = (h - ids[i - cdc_window] * cdc_power) & cdc_mod
                    if ((h ^ (h >> 29) ^ (h >> 17)) & cdc_mask) == 0:
                        bounds.append((start, i + 1))
                        start = i + 1
            if start < n:
                bounds.append((start, n))
            return bounds

        def _emit_exact(ma: list[str], mb: list[str]) -> None:
            if not ma and not mb:
                return
            if not ma:
                b_changed.append("".join(mb))
                return
            if not mb:
                a_changed.append("".join(ma))
                return
            sm = difflib.SequenceMatcher(None, ma, mb, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    continue
                if i2 > i1:
                    a_changed.append("".join(ma[i1:i2]))
                if j2 > j1:
                    b_changed.append("".join(mb[j1:j2]))

        def _refine(ma: list[str], mb: list[str], depth: int) -> None:
            if not ma and not mb:
                return
            if not ma or not mb:
                _emit_exact(ma, mb)
                return
            if len(ma) * len(mb) <= exact_token_limit or depth >= 4:
                _emit_exact(ma, mb)
                return
            ba = _chunk_bounds(ma)
            bb = _chunk_bounds(mb)
            if len(ba) <= 1 and len(bb) <= 1:
                # No content-defined boundary to align on; never loop, diff exactly.
                _emit_exact(ma, mb)
                return
            ca = [tuple(ma[s:e]) for s, e in ba]
            cb = [tuple(mb[s:e]) for s, e in bb]
            csm = difflib.SequenceMatcher(None, ca, cb, autojunk=False)
            ops = csm.get_opcodes()
            if not any(tag == "equal" for tag, *_ in ops):
                # Chunk alignment found no identical chunk (e.g. dense independent edits):
                # fall back to the exact token diff for this block.
                _emit_exact(ma, mb)
                return
            for tag, i1, i2, j1, j2 in ops:
                if tag == "equal":
                    continue
                ais = ba[i1][0] if i1 < len(ba) else len(ma)
                aie = ba[i2 - 1][1] if i2 > i1 else ais
                bjs = bb[j1][0] if j1 < len(bb) else len(mb)
                bje = bb[j2 - 1][1] if j2 > j1 else bjs
                _refine(ma[ais:aie], mb[bjs:bje], depth + 1)

        _refine(mat, mbt, 0)
        return a_changed, b_changed

    base_changed, cand_changed = _diff_changed(base_s, cand_s)
    # Deletion ops may run after sentence_duplicate; deleting a phrase from the original copy
    # leaves the phrase in the duplicated copy, hiding the change from base->candidate counts and
    # diffs. Reverse the duplicate insertion using its same-row gold span to get a normalization
    # candidate for grounding deletions (and char_typo originals).
    norm_cand_s: str | None = None
    norm_base_changed: list[str] = []
    norm_cand_changed: list[str] = []
    dup_err = next(
        (
            e for e in errs
            if isinstance(e, dict) and e.get("perturbation") == "sentence_duplicate"
        ),
        None,
    )
    if dup_err is not None:
        ds, de = dup_err.get("span_start"), dup_err.get("span_end")
        dspan = dup_err.get("span_text")
        if (
            isinstance(ds, int) and not isinstance(ds, bool)
            and isinstance(de, int) and not isinstance(de, bool)
            and isinstance(dspan, str) and dspan
            and 0 <= ds < de <= len(cand_s) and cand_s[ds:de] == dspan
        ):
            remove_start = ds - 1 if ds > 0 and cand_s[ds - 1] == " " else ds
            normalized = cand_s[:remove_start] + cand_s[de:]
            if normalized != cand_s:
                norm_cand_s = normalized
                norm_base_changed, norm_cand_changed = _diff_changed(base_s, norm_cand_s)

    def _in_segments(txt: str, segs: list[str]) -> bool:
        if not txt:
            return False
        stripped = txt.strip()
        return any(txt in seg or (stripped and stripped in seg) for seg in segs)

    def _ground_removed(text: Any) -> str | None:
        if not isinstance(text, str) or not text:
            return "missing/non-string"
        stripped = text.strip() or text
        if text not in base_s and stripped not in base_s:
            return "not found in base_text"
        targets = [(cand_s, base_changed, cand_changed)]
        if norm_cand_s is not None:
            targets.append((norm_cand_s, norm_base_changed, norm_cand_changed))
        changed = any(
            _in_segments(text, bc) or base_s.count(stripped) > tc.count(stripped)
            for tc, bc, _ in targets
        )
        if not changed:
            return "not consistent with base_text -> candidate_text change"
        return None

    def _ground_original(text: Any) -> str | None:
        if not isinstance(text, str) or not text:
            return "missing/non-string"
        if text not in base_s:
            return "not found in base_text"
        targets = [(cand_s, base_changed, cand_changed)]
        if norm_cand_s is not None:
            targets.append((norm_cand_s, norm_base_changed, norm_cand_changed))
        changed = any(
            _in_segments(text, bc) or base_s.count(text) > tc.count(text)
            for tc, bc, _ in targets
        )
        if not changed:
            return "not consistent with base_text -> candidate_text change"
        return None

    def _sim(a: str, b: str) -> float:
        if a == b:
            return 1.0
        la, lb = len(a), len(b)
        if min(la, lb) < 4000:
            return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        # Fast near-identity ratio for long documents: match character-weighted tokens
        # (letters/numbers/whitespace/punctuation, CJK chars individually) after trimming the
        # common token prefix/suffix; avoids quadratic full-document SequenceMatcher cost.
        ta = _SIM_TOKEN_RE.findall(a)
        tb = _SIM_TOKEN_RE.findall(b)
        n = min(len(ta), len(tb))
        p = 0
        while p < n and ta[p] == tb[p]:
            p += 1
        s = 0
        while s < n - p and ta[len(ta) - 1 - s] == tb[len(tb) - 1 - s]:
            s += 1
        ma = ta[p:len(ta) - s]
        mb = tb[p:len(tb) - s]
        if not ma and not mb:
            return 1.0
        sm = difflib.SequenceMatcher(None, ma, mb, autojunk=True)
        pref = [0]
        for tok in ma:
            pref.append(pref[-1] + len(tok))
        matched = sum(len(tok) for tok in ta[:p]) + sum(len(tok) for tok in ta[len(ta) - s:])
        for block in sm.get_matching_blocks():
            matched += pref[block.a + block.size] - pref[block.a]
        return 2.0 * matched / (la + lb)

    def _ground_duplicate(text: Any, s: Any, e: Any) -> str | None:
        if not isinstance(text, str) or not text:
            return "missing/non-string"
        if text != text.strip():
            return "span_text includes surrounding whitespace (not a trimmed sentence unit)"
        if not (
            isinstance(s, int) and not isinstance(s, bool)
            and isinstance(e, int) and not isinstance(e, bool)
            and 0 <= s < e <= len(cand_s)
        ):
            return "bad span offsets"
        if cand_s[s:e] != text:
            return "candidate slice != span_text"
        # Removing the declared inserted sentence must make the candidate measurably closer to
        # base_text (an actual insertion/duplication), not delete ordinary base prose.
        without = [cand_s[:s] + cand_s[e:]]
        if s > 0 and cand_s[s - 1] == " ":
            without.append(cand_s[: s - 1] + cand_s[e:])
        if e < len(cand_s) and cand_s[e] == " ":
            without.append(cand_s[:s] + cand_s[e + 1:])
        if max(_sim(base_s, w) for w in without) > _sim(base_s, cand_s):
            # If two exact copies exist, the generator inserts the duplicate after the original; an
            # error pointing at the first exact copy is repointed metadata, not the inserted span.
            first_copy = cand_s.find(text)
            if first_copy == s and cand_s.find(text, s + len(text)) != -1:
                return "points to the original occurrence, not the inserted duplicate"
            return None
        # Custom op orders can run sentence_delete after sentence_duplicate so the original copy is
        # deleted and only the inserted copy remains (candidate is base with one occurrence of the
        # sentence removed, plus the duplicate copy). Ground the duplicate against that same-row
        # sentence_delete declaration by removing the declared copy and comparing to base with the
        # declared deleted sentence removed. When no other errors exist, require exact equality so
        # coordinated retargeting to a different base sentence cannot pass.
        sentence_deletes = [
            e for e in errs
            if isinstance(e, dict)
            and e.get("perturbation") == "sentence_delete"
            and e.get("removed_text") == text
        ]
        if sentence_deletes:
            has_other_errors = any(
                isinstance(e, dict)
                and e.get("perturbation") not in ("sentence_duplicate", "sentence_delete")
                for e in errs
            )
            search_at = 0
            while True:
                p = base_s.find(text, search_at)
                if p < 0:
                    break
                base_without = base_s[:p].rstrip() + base_s[p + len(text):]
                if not has_other_errors:
                    if any(v == base_without for v in without):
                        return None
                elif max(_sim(base_without, v) for v in without) >= 0.85:
                    return None
                search_at = p + 1
            return "not consistent with sentence_delete removing the original copy in base_text"
        return "not consistent with an inserted/duplicated occurrence in base_text -> candidate_text"

    def _reconstruct_truncated_state(
        trunc_pos: int, expected: str, errs_all: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        """Undo strict errors applied after sentence_truncate and match the expected sentence.

        The candidate text is inverted in final-coordinate descending span order. Replacement and
        insertion ops have exact inverse text; word_drop/parenthetical_delete/sentence_delete gold
        spans can consume surrounding whitespace that is absent from removed_text, so exact
        whitespace-inclusive restoration variants are tried and accepted only when the reconstructed
        pre-later truncated sentence (ending at the mapped truncation point) matches expected.
        This avoids relying on split_sentences, which can merge lowercase continuations/abbrevs.
        """
        trunc_i = op_positions.get("sentence_truncate", 10**6)
        later: list[dict[str, Any]] = []
        for e in errs_all:
            if not isinstance(e, dict):
                continue
            i = op_positions.get(str(e.get("perturbation")))
            if i is None or i <= trunc_i:
                continue
            es, ee = e.get("span_start"), e.get("span_end")
            if not (
                isinstance(es, int) and not isinstance(es, bool)
                and isinstance(ee, int) and not isinstance(ee, bool)
                and 0 <= es <= ee <= len(cand_s)
            ):
                continue
            later.append(e)
        later.sort(
            key=lambda x: (int(x["span_start"]), int(x["span_end"])),
            reverse=True,
        )
        deletion_indices: list[int] = []
        option_lists: list[list[str]] = []
        for idx, e in enumerate(later):
            eop = str(e.get("perturbation"))
            if eop not in ("word_drop", "parenthetical_delete", "sentence_delete", "punct_delete"):
                continue
            rem = e.get("removed_text")
            rem_s = rem if isinstance(rem, str) else ""
            if eop == "parenthetical_delete":
                opts = [" " * k + rem_s for k in range(0, 5)] + ["\t" + rem_s, rem_s + " "]
            elif eop == "word_drop":
                opts = [rem_s, " " + rem_s, rem_s + " ", "\t" + rem_s, rem_s + "\t"]
            elif eop == "sentence_delete":
                opts = [rem_s, " " + rem_s, rem_s + " "]
            else:
                opts = [rem_s]
            deletion_indices.append(idx)
            option_lists.append(list(dict.fromkeys(opts)))
        combos = itertools.product(*option_lists) if option_lists else [()]
        failure_got = ""
        for combo in combos:
            choice_map = dict(zip(deletion_indices, combo, strict=False))
            work = cand_s
            pos = trunc_pos
            ok = True
            for idx, e in enumerate(later):
                eop = str(e.get("perturbation"))
                es, ee = int(e["span_start"]), int(e["span_end"])
                if eop in ("sentence_duplicate", "unrelated_insert"):
                    span = e.get("span_text")
                    if not isinstance(span, str) or work[es:ee] != span:
                        ok = False
                        break
                    # Generator inserts one prefix space before the inserted/duplicated sentence;
                    # the gold span covers the sentence only.
                    remove_start = es - 1 if es > 0 and work[es - 1] == " " else es
                    delta = -(ee - remove_start)
                    work = work[:remove_start] + work[ee:]
                elif eop in ("word_drop", "parenthetical_delete", "sentence_delete", "punct_delete"):
                    if es != ee:
                        ok = False
                        break
                    ins = choice_map[idx]
                    delta = len(ins)
                    work = work[:es] + ins + work[es:]
                else:
                    span = e.get("span_text")
                    orig_rep = e.get("original_span_text")
                    if not isinstance(orig_rep, str) or not isinstance(span, str) or work[es:ee] != span:
                        ok = False
                        break
                    delta = len(orig_rep) - (ee - es)
                    work = work[:es] + orig_rep + work[ee:]
                if ee < pos:
                    pos += delta
            if not ok:
                continue
            start = pos - len(expected)
            if start < 0 or work[start:pos] != expected:
                failure_got = work[max(0, pos - len(expected)):pos]
                continue
            if start > 0 and not work[start - 1].isspace():
                failure_got = work[start:pos]
                continue
            if pos < len(work) and not work[pos].isspace():
                failure_got = work[start:pos]
                continue
            return True, ""
        return False, failure_got

    op_positions = {str(op): i for i, op in enumerate(ops_field or [])}
    for err in errs:
        if not isinstance(err, dict):
            continue
        op = err.get("perturbation")
        note = str(err.get("note") or "")
        if op == "word_drop":
            rem = err.get("removed_text")
            if not isinstance(rem, str) or not rem:
                problems.append(f"{rid}: strict word_drop removed_text missing/non-string")
            else:
                if has_cjk(rem):
                    problems.append(f"{rid}: strict word_drop removed CJK phrase/token {rem!r} (must skip CJK units)")
                if any(ch.isspace() for ch in rem) or not rem.isalpha():
                    problems.append(f"{rid}: strict word_drop removed span is not one content word: {rem!r}")
                ground = _ground_removed(rem)
                if ground:
                    problems.append(f"{rid}: strict word_drop removed_text {rem!r} {ground}")
            if note != "single content word deleted":
                problems.append(f"{rid}: strict word_drop note {note!r} != 'single content word deleted'")
        elif op == "char_typo":
            orig = err.get("original_span_text")
            span = err.get("span_text")
            if not isinstance(orig, str) or not isinstance(span, str):
                problems.append(f"{rid}: strict char_typo original/span missing/non-string")
            else:
                if has_cjk(orig) or has_cjk(span):
                    problems.append(f"{rid}: strict char_typo targets CJK text {orig!r} -> {span!r}")
                if len(orig) < 6 or not orig.isalpha() or not span.isalpha():
                    problems.append(f"{rid}: strict char_typo is not a word-internal alphabetic edit")
                # Generator only edits interior indices 1..len-2 (never first/last boundary).
                deletion_ok = len(span) == len(orig) - 1 and any(
                    span == orig[:i] + orig[i + 1:] for i in range(1, len(orig) - 1)
                )
                transpose_ok = len(span) == len(orig) and any(
                    span == orig[:i] + orig[i + 1] + orig[i] + orig[i + 2:]
                    for i in range(1, len(orig) - 1)
                )
                if not (deletion_ok or transpose_ok):
                    problems.append(
                        f"{rid}: strict char_typo span is not an interior single-char deletion/transposition"
                    )
                expected_note = (
                    "single-character deletion inside a word (misspelling)" if deletion_ok
                    else "single-character transposition inside a word (misspelling)"
                )
                if note != expected_note:
                    problems.append(f"{rid}: strict char_typo note {note!r} != {expected_note!r}")
                if deletion_ok or transpose_ok:
                    g_orig = _ground_original(orig)
                    if g_orig:
                        problems.append(f"{rid}: strict char_typo original {orig!r} {g_orig}")
                    # The replacement span must still be the final candidate slice (existing
                    # _check_error_semantics); downstream edits may modify the copy/slice, so no
                    # separate cand_changed containment check is required for inserted spans.
        elif op == "parenthetical_delete":
            rem = err.get("removed_text")
            if not isinstance(rem, str) or not (rem.startswith("(") and rem.endswith(")")):
                problems.append(f"{rid}: strict parenthetical_delete removed_text not a parenthetical: {rem!r}")
            else:
                inner = rem[1:-1]
                s_ctx = err.get("span_start")
                target_sent = cand_s
                if isinstance(s_ctx, int) and not isinstance(s_ctx, bool):
                    for sent in split_sentences(cand_s):
                        if sent.start <= s_ctx <= sent.end:
                            target_sent = sent.text
                            break
                if not is_strict_parenthetical(inner, doc_has_cjk=has_cjk(target_sent)):
                    problems.append(
                        f"{rid}: strict parenthetical_delete removed low-impact/non-substantive/gloss parenthetical {rem!r}"
                    )
                ground = _ground_removed(rem)
                if ground:
                    problems.append(f"{rid}: strict parenthetical_delete removed_text {rem!r} {ground}")
            if note != "parenthetical phrase omitted":
                problems.append(f"{rid}: strict parenthetical_delete note {note!r} != 'parenthetical phrase omitted'")
            s = err.get("span_start")
            if isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= len(cand_s):
                around = cand_s[max(0, s - 3):min(len(cand_s), s + 3)]
                if re.search(
                    r",[ \t]*[.!?;:,]|[,;:][ \t]*[,.]|[ \t]{2,}|\(\s*\)|\[\s*\]|[ \t][.,;:!?]|,[ \t]*,",
                    around,
                ):
                    problems.append(f"{rid}: strict parenthetical_delete leaves punctuation/spacing residue")
        elif op == "unrelated_insert":
            inserted = err.get("span_text")
            if not isinstance(inserted, str) or not is_strict_prose_sentence(inserted, min_words=4):
                problems.append(
                    f"{rid}: strict unrelated_insert inserted span is not a strict complete prose sentence: "
                    f"{str(inserted)[:80]!r}"
                )
            elif inserted in base_s:
                problems.append(
                    f"{rid}: strict unrelated_insert span_text already occurs in base_text "
                    f"(not a new inserted sentence): {inserted[:80]!r}"
                )
            if note != "unrelated sentence from another document inserted (detached hallucination)":
                problems.append(f"{rid}: strict unrelated_insert note mismatch")
        elif op in ("sentence_delete", "sentence_duplicate"):
            txt = err.get("removed_text") if op == "sentence_delete" else err.get("span_text")
            if not isinstance(txt, str) or not is_strict_prose_sentence(txt, min_words=8):
                problems.append(
                    f"{rid}: strict {op} unit is not a strict complete prose sentence: {str(txt)[:100]!r}"
                )
            elif op == "sentence_delete":
                ground = _ground_removed(txt)
                if ground:
                    problems.append(f"{rid}: strict {op} text {txt[:100]!r} {ground}")
            elif op == "sentence_duplicate":
                ground = _ground_duplicate(txt, err.get("span_start"), err.get("span_end"))
                if ground:
                    problems.append(f"{rid}: strict {op} span_text {txt[:100]!r} {ground}")
            expected_note = "whole sentence omitted" if op == "sentence_delete" else "sentence duplicated"
            if note != expected_note:
                problems.append(f"{rid}: strict {op} note {note!r} != {expected_note!r}")
            if has_balanced_quotes(base_s) and not has_balanced_quotes(cand_s):
                problems.append(f"{rid}: strict {op} leaves unbalanced quotes in candidate")
        elif op == "sentence_truncate":
            orig = err.get("original_span_text")
            orig_ok = isinstance(orig, str) and is_strict_prose_sentence(orig, min_words=14)
            if not orig_ok:
                problems.append(
                    f"{rid}: strict sentence_truncate original_span_text is not a strict complete prose sentence: "
                    f"{str(orig)[:100]!r}"
                )
            removed = err.get("removed_text")
            if not note.startswith("final clause removed at a punctuation boundary"):
                problems.append(f"{rid}: strict sentence_truncate note mismatch: {note!r}")
            if not isinstance(removed, str) or not removed:
                problems.append(f"{rid}: strict sentence_truncate removed_text missing/non-string")
            elif orig_ok and isinstance(orig, str):
                if not orig.endswith(removed):
                    problems.append(
                        f"{rid}: strict sentence_truncate removed_text {removed[:100]!r} is not the final "
                        "clause/suffix of original_span_text"
                    )
                else:
                    kept = re.sub(r"[ \t,;:—–-]+$", "", orig[: len(orig) - len(removed)])
                    expected = kept + "."
                    # Ground the original sentence: either an exact base sentence, or (when an
                    # earlier composed op edited its kept prefix) a base sentence ending in the
                    # same removed suffix with a matching kept prefix.
                    def _norm_words(v: str) -> str:
                        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", v.casefold())).strip()

                    base_grounded = orig in base_s
                    if not base_grounded:
                        # Punctuation deletions before truncate can merge base sentences (e.g. the
                        # escaped period between two sentences), so the normalized full original
                        # sentence (kept prefix + removed suffix) may be a substring of normalized
                        # base_text. Requiring the full original (not only the kept prefix) blocks
                        # appending an arbitrary fabricated suffix to a real kept prefix.
                        orig_norm = _norm_words(orig)
                        base_norm = _norm_words(base_s)
                        if orig_norm and orig_norm in base_norm:
                            base_grounded = True
                    if not base_grounded:
                        # Earlier composed ops may edit the kept prefix; require a base sentence
                        # ending in the same removed suffix with a related kept prefix.
                        for bs in split_sentences(base_s):
                            bt = bs.text
                            if not bt.endswith(removed):
                                continue
                            bt_kept = re.sub(r"[ \t,;:—–-]+$", "", bt[: len(bt) - len(removed)])
                            if _sim(bt_kept, kept) >= 0.5:
                                base_grounded = True
                                break
                    if not base_grounded:
                        problems.append(
                            f"{rid}: strict sentence_truncate original_span_text/removed_text not grounded in "
                            f"base_text change: {orig[:100]!r}"
                        )
                    if not is_strict_prose_sentence(expected, min_words=4):
                        problems.append(
                            f"{rid}: strict sentence_truncate candidate sentence is a fragment/junk/quote "
                            f"fragment: {expected[:100]!r}"
                        )
                    s = err.get("span_start")
                    if not (
                        isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= len(cand_s)
                    ):
                        problems.append(
                            f"{rid}: strict sentence_truncate span does not end a candidate sentence"
                        )
                    else:
                        matched, got = _reconstruct_truncated_state(int(s), expected, errs)
                        if not matched:
                            problems.append(
                                f"{rid}: strict sentence_truncate original_span_text/removed_text not grounded "
                                f"in the truncated candidate sentence (expected {expected[:100]!r}, got "
                                f"{got[:100]!r})"
                            )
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


def _allocate_strength_count(count: int, lo: int, hi: int) -> dict[int, int]:
    k = int(hi) - int(lo) + 1
    base, rem = divmod(int(count), k)
    return {n: int(base + (1 if idx < rem else 0)) for idx, n in enumerate(range(int(lo), int(hi) + 1))}


def _strength_targets(tiers: dict[str, dict[str, Any]], *, key: str) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    for name, tier in tiers.items():
        lo, hi = int(tier[key][0]), int(tier[key][1])
        out[str(name)] = _allocate_strength_count(int(tier["count"]), lo, hi)
    return out


def _validate_strength_tier_name_v(name: Any, *, prefix: str, errors: list[str]) -> str | None:
    if not isinstance(name, str) or not name or name != name.strip() or any(ch.isspace() for ch in name):
        errors.append(f"manifest {prefix} strength_tiers tier name invalid: {name!r}")
        return None
    return name


def _validate_strength_ranges_v(
    ranges: list[tuple[str, int, int]], *, prefix: str, errors: list[str],
) -> None:
    ordered = sorted(ranges, key=lambda r: (r[1], r[2], r[0]))
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        if cur[1] <= prev[2]:
            errors.append(
                f"manifest {prefix} strength_tiers ranges must be pairwise disjoint; tier {cur[0]!r} "
                f"[{cur[1]}, {cur[2]}] overlaps tier {prev[0]!r} [{prev[1]}, {prev[2]}]"
            )


def _error_sentence_indexes_v(final_text: str, errors: list[dict[str, Any]]) -> list[int | None]:
    sentences = split_sentences(final_text)
    out: list[int | None] = []
    for err in errors:
        s, e = int(err.get("span_start", 0)), int(err.get("span_end", 0))
        idx: int | None = None
        if e > s:
            hits = [i for i, sent in enumerate(sentences) if int(sent.start) < e and s < int(sent.end)]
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


def _errors_distinct_sentences_v(final_text: str, errors: list[dict[str, Any]]) -> bool:
    if not errors:
        return False
    idxs = _error_sentence_indexes_v(final_text, errors)
    if any(i is None for i in idxs):
        return False
    return len(set(idxs)) == len(idxs)


def _check_llm_error_semantics(rid: str, raw_op: str, cand: str, err: dict[str, Any]) -> list[str]:
    """Requested-label LLM MQM error: type/severity/weight + span shape/removed/original fields."""
    problems: list[str] = []
    if raw_op not in LLM_OPS:
        return [f"{rid}: LLM error perturbation {raw_op!r} unknown in LLM_OPS"]
    spec = LLM_OPS[raw_op]
    if not isinstance(err, dict):
        return [f"{rid}: LLM error is not an object"]
    expected_pert = f"llm_{raw_op}"
    if err.get("perturbation") != expected_pert:
        problems.append(f"{rid}: LLM error.perturbation {err.get('perturbation')!r} != {expected_pert!r}")
    if (err.get("category") != spec["category"] or err.get("subcategory") != spec["subcategory"]):
        problems.append(
            f"{rid}: LLM error category/subcategory {err.get('category')!r}/{err.get('subcategory')!r} != "
            f"{spec['category']!r}/{spec['subcategory']!r}"
        )
    if err.get("type") != f"{spec['category']}/{spec['subcategory']}":
        problems.append(f"{rid}: LLM error type mismatch")
    if err.get("severity") != spec["severity"]:
        problems.append(f"{rid}: LLM error severity {err.get('severity')!r} != requested {spec['severity']!r} for {raw_op}")
    w = error_weight(str(spec["category"]), str(spec["subcategory"]), str(spec["severity"]))
    if abs(float(err.get("weight", -1)) - float(w)) > 1e-9:
        problems.append(f"{rid}: LLM error weight {err.get('weight')} != computed {w}")
    s, e = err.get("span_start"), err.get("span_end")
    if not (isinstance(s, int) and isinstance(e, int) and 0 <= s <= e <= len(cand)):
        return problems + [f"{rid}: LLM error bad span offsets {s}:{e} for len {len(cand)}"]
    span_text = err.get("span_text")
    if not isinstance(span_text, str) or cand[s:e] != span_text:
        problems.append(f"{rid}: LLM error span text mismatch at {s}:{e}")
    orig = err.get("original_span_text")
    removed = err.get("removed_text")
    if orig is not None and not isinstance(orig, str):
        problems.append(f"{rid}: LLM error original_span_text must be a string or null")
        orig = None
    if removed is not None and not isinstance(removed, str):
        problems.append(f"{rid}: LLM error removed_text must be a string or null")
        removed = None
    if e == s:
        if span_text != "":
            problems.append(f"{rid}: LLM deletion span must have empty span_text")
        if not removed:
            problems.append(f"{rid}: LLM deletion span requires non-empty removed_text")
        if orig not in (None, ""):
            problems.append(f"{rid}: LLM deletion span must not carry original_span_text")
    else:
        if not span_text:
            problems.append(f"{rid}: LLM non-empty span must have non-empty span_text")
        if removed not in (None, ""):
            problems.append(f"{rid}: LLM replacement/insertion must not carry removed_text")
        if orig not in (None, "") and span_text == orig:
            problems.append(f"{rid}: LLM replacement original_span_text equals span_text")
    return problems


def _check_llm_row_replay(
    rid: str, base_text: str, cand_text: str, row: dict[str, Any], errors: list[Any],
    raw_ops: list[str], pv_perturb: str,
    *, llm_verify: bool = False, verify_explicit: bool = False, pv_perturb_verify: str = "",
) -> list[str]:
    """Independently replay annotations.llm.edits from base_text and verify edits/errors/candidate.

    Mirrors the generator contract: each step's original sentence must be unique and must not overlap
    previous error spans or previously edited sentence intervals (tracked in current-text coordinates and
    shifted by the splice delta on each edit); any re-edit inside an already-edited sentence is rejected.
    Also validates MetaDocEval-inspired QC metadata (`edits[i].qc`, `annotations.llm.quality_control`) and
    verifier provenance/validity (`edits[i].verifier`) when configured.
    """
    problems: list[str] = []
    ann = row.get("annotations") or {}
    llm = ann.get("llm")
    if not isinstance(llm, dict):
        return [f"{rid}: annotations.llm missing"]
    if not pv_perturb or llm.get("prompt_version") != pv_perturb:
        problems.append(f"{rid}: annotations.llm.prompt_version {llm.get('prompt_version')!r} != {pv_perturb!r}")
    is_v2 = is_v2_prompt_version(pv_perturb)
    edits = llm.get("edits")
    if not isinstance(edits, list):
        return problems + [f"{rid}: annotations.llm.edits missing"]
    if llm.get("n_edits") != len(edits):
        problems.append(f"{rid}: annotations.llm.n_edits != len(edits)")
    if len(edits) != len(raw_ops):
        problems.append(f"{rid}: annotations.llm.edits length {len(edits)} != n_injected_errors {len(raw_ops)}")
    if len(edits) != len(errors):
        problems.append(f"{rid}: annotations.llm.edits length {len(edits)} != errors length {len(errors)}")
    current = base_text
    expected_errs: list[dict[str, Any]] = []
    edited_intervals: list[tuple[int, int]] = []
    for i, edit in enumerate(edits):
        raw_op = raw_ops[i] if i < len(raw_ops) else None
        if not isinstance(edit, dict):
            problems.append(f"{rid}: LLM edit[{i}] is not an object")
            break
        if raw_op is None:
            continue
        if edit.get("op") != raw_op:
            problems.append(f"{rid}: LLM edit[{i}].op {edit.get('op')!r} != {raw_op!r}")
        full = f"llm_{raw_op}"
        if edit.get("perturbation") != full:
            problems.append(f"{rid}: LLM edit[{i}].perturbation {edit.get('perturbation')!r} != {full!r}")
        orig_sent, edited_sent = edit.get("original_sentence"), edit.get("edited_sentence")
        if not isinstance(orig_sent, str) or not isinstance(edited_sent, str):
            problems.append(f"{rid}: LLM edit[{i}] original_sentence/edited_sentence missing")
            break
        s, e = edit.get("orig_start"), edit.get("orig_end")
        if not (isinstance(s, int) and not isinstance(s, bool) and isinstance(e, int) and not isinstance(e, bool)
                and 0 <= s < e <= len(current)):
            problems.append(f"{rid}: LLM edit[{i}] bad orig_start/orig_end {s}:{e} for len {len(current)}")
            break
        if current[s:e] != orig_sent:
            problems.append(f"{rid}: LLM edit[{i}] original_sentence does not match current text at {s}:{e}")
            break
        overlap_iv = next(
            ((is_, ie_) for is_, ie_ in edited_intervals if _spans_conflict(s, e, is_, ie_)), None
        )
        if overlap_iv is not None:
            problems.append(
                f"{rid}: LLM edit[{i}] original sentence {s}:{e} overlaps previously edited sentence "
                f"interval {overlap_iv[0]}:{overlap_iv[1]}"
            )
            break
        if current.count(orig_sent) != 1:
            problems.append(f"{rid}: LLM edit[{i}] original_sentence is not unique in current text")
        payload = {
            "edited_sentence": edited_sent,
            "note": edit.get("note") if isinstance(edit.get("note"), str) else None,
            "skip": False, "reason": None,
        }
        if is_v2:
            payload["severity_score"] = edit.get("severity_score")
            payload["semantic_effect"] = edit.get("semantic_effect")
        qc_edit = edit.get("qc")
        verifier_edit = edit.get("verifier")
        # Legacy prior-task rows (config `verify` key absent) may omit the new QC/verifier metadata.
        # Explicit `verify: false` still requires all QC fields/metadata but forbids verifier fields/calls.
        legacy_no_qc = (not verify_explicit) and qc_edit is None and verifier_edit is None
        ok, probs, info = validate_llm_perturb_payload(
            raw_op, orig_sent, payload, enforce_qc=not legacy_no_qc, prompt_version=pv_perturb or PERTURB_PROMPT_VERSION_V1,
        )
        if not ok:
            problems.append(f"{rid}: LLM edit[{i}] is not a valid single-edit payload: {probs}")
            break
        if info.get("edited_sentence") != edited_sent:
            problems.append(f"{rid}: LLM edit[{i}] edited_sentence is not normalized/stripped")
        if edit.get("similarity") != info.get("similarity"):
            problems.append(f"{rid}: LLM edit[{i}].similarity {edit.get('similarity')!r} != {info.get('similarity')!r}")
        if is_v2:
            if edit.get("severity_score") != info.get("severity_score"):
                problems.append(
                    f"{rid}: LLM edit[{i}].severity_score {edit.get('severity_score')!r} != "
                    f"recomputed {info.get('severity_score')!r}"
                )
            if edit.get("semantic_effect") != info.get("semantic_effect"):
                problems.append(f"{rid}: LLM edit[{i}].semantic_effect != recomputed/normalized value")
            err_note = str((errors[i] or {}).get("note") or "") if i < len(errors) and isinstance(errors[i], dict) else ""
            sev_note = f"severity {info.get('severity_score')}/5"
            if sev_note not in err_note or "| effect:" not in err_note:
                problems.append(
                    f"{rid}: LLM error[{i}].note missing v2 severity/effect evidence ({sev_note!r} / '| effect:')"
                )
        if qc_edit is not None or verify_explicit:
            if not isinstance(qc_edit, dict):
                problems.append(f"{rid}: LLM edit[{i}].qc missing/invalid")
            else:
                exp_qc_keys = {"similarity", "levenshtein_ratio", "threshold", "checks"}
                if set(qc_edit) != exp_qc_keys:
                    problems.append(
                        f"{rid}: LLM edit[{i}].qc keys {sorted(qc_edit)} != expected {sorted(exp_qc_keys)}"
                    )
                exp_qc = {
                    "similarity": info.get("similarity"),
                    "levenshtein_ratio": info.get("levenshtein_ratio"),
                    "threshold": info.get("max_levenshtein_ratio"),
                    "checks": info.get("qc_checks"),
                }
                for qk, qv in exp_qc.items():
                    if qk not in qc_edit:
                        problems.append(f"{rid}: LLM edit[{i}].qc.{qk} missing")
                    elif qc_edit.get(qk) != qv:
                        problems.append(f"{rid}: LLM edit[{i}].qc.{qk} != recomputed QC")
                exp_threshold = float(LLM_OPS[raw_op]["max_levenshtein_ratio"])
                if isinstance(qc_edit.get("threshold"), (int, float)) and abs(
                    float(qc_edit["threshold"]) - exp_threshold
                ) > 1e-12:
                    problems.append(f"{rid}: LLM edit[{i}].qc.threshold != LLM_OPS[{raw_op!r}] threshold")
        if llm_verify:
            if not isinstance(verifier_edit, dict):
                problems.append(f"{rid}: LLM edit[{i}].verifier missing when verify=true")
            else:
                exp_vkeys = {"provider", "model", "request_id", "cached", "valid", "reason"}
                if is_v2:
                    exp_vkeys |= {"type_ok", "severity_ok", "naturalness_ok", "severity_score"}
                if set(verifier_edit) != exp_vkeys:
                    problems.append(
                        f"{rid}: LLM edit[{i}].verifier keys {sorted(verifier_edit)} != expected {sorted(exp_vkeys)}"
                    )
                for vk in ("provider", "model", "request_id", "cached", "valid", "reason"):
                    if vk not in verifier_edit:
                        problems.append(f"{rid}: LLM edit[{i}].verifier.{vk} missing")
                if verifier_edit.get("valid") is not True:
                    problems.append(f"{rid}: LLM edit[{i}].verifier.valid must be True for an accepted edit")
                if not str(verifier_edit.get("provider") or "") or not str(verifier_edit.get("model") or ""):
                    problems.append(f"{rid}: LLM edit[{i}].verifier provider/model missing")
                if not isinstance(verifier_edit.get("cached"), bool):
                    problems.append(f"{rid}: LLM edit[{i}].verifier.cached must be boolean")
                if not isinstance(verifier_edit.get("reason"), str):
                    problems.append(f"{rid}: LLM edit[{i}].verifier.reason must be a string")
                if is_v2:
                    if not str(verifier_edit.get("reason") or "").strip():
                        problems.append(
                            f"{rid}: LLM edit[{i}].verifier.reason must be non-empty for v2 (valid=true)"
                        )
                    for fk in ("type_ok", "severity_ok", "naturalness_ok", "severity_score"):
                        if fk not in verifier_edit:
                            problems.append(f"{rid}: LLM edit[{i}].verifier.{fk} missing")
                    vok_chk, vprobs_chk, _ = validate_perturb_verify_payload(
                        {
                            "valid": verifier_edit.get("valid"),
                            "reason": verifier_edit.get("reason"),
                            "type_ok": verifier_edit.get("type_ok"),
                            "severity_ok": verifier_edit.get("severity_ok"),
                            "naturalness_ok": verifier_edit.get("naturalness_ok"),
                            "severity_score": verifier_edit.get("severity_score"),
                        },
                        prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2, op=raw_op,
                    )
                    if not vok_chk:
                        problems.append(f"{rid}: LLM edit[{i}].verifier failed v2 checks: {vprobs_chk}")
                    vs = verifier_edit.get("severity_score")
                    if not isinstance(vs, int) or isinstance(vs, bool) or vs < min_severity_score_for_op(raw_op):
                        problems.append(
                            f"{rid}: LLM edit[{i}].verifier.severity_score must be >= "
                            f"{min_severity_score_for_op(raw_op)} for {raw_op}"
                        )
                gen_rid_exp = str((edit.get("provenance") or {}).get("request_id") or "")
                if verifier_edit.get("request_id") != f"{gen_rid_exp}:verify":
                    problems.append(
                        f"{rid}: LLM edit[{i}].verifier.request_id must equal <generation_rid>:verify"
                    )
        elif verifier_edit is not None:
            problems.append(
                f"{rid}: LLM edit[{i}].verifier must be null when llm_perturbation.verify is false "
                "(or the verify key is absent for legacy rows)"
            )
        prov = edit.get("provenance")
        if not isinstance(prov, dict) or not all(k in prov for k in ("provider", "model", "request_id", "cached")):
            problems.append(f"{rid}: LLM edit[{i}] provenance missing required keys")
        elif not str(prov.get("request_id") or ""):
            problems.append(f"{rid}: LLM edit[{i}] provenance.request_id missing")
        o_s, o_e, e_s, e_e = llm_edit_region(orig_sent, edited_sent)
        orig_mid, edit_mid = orig_sent[o_s:o_e], edited_sent[e_s:e_e]
        ns, ne = s + e_s, s + e_e
        delta = len(edited_sent) - len(orig_sent)
        mapped_iv: list[tuple[int, int]] = []
        map_ok = True
        for is_, ie_ in edited_intervals:
            if ie_ <= s:
                mapped_iv.append((is_, ie_))
            elif is_ >= e:
                mapped_iv.append((is_ + delta, ie_ + delta))
            else:
                problems.append(
                    f"{rid}: LLM edit[{i}] original sentence {s}:{e} overlaps previously edited sentence "
                    f"interval {is_}:{ie_}"
                )
                map_ok = False
                break
        if not map_ok:
            break
        mapped: list[dict[str, Any]] = []
        map_ok = True
        for pe in expected_errs:
            ps, pe_end = int(pe["span_start"]), int(pe["span_end"])
            if pe_end <= s:
                ms, me = ps, pe_end
            elif ps >= e:
                ms, me = ps + delta, pe_end + delta
            else:
                problems.append(f"{rid}: LLM edit[{i}] overlaps a previous error span")
                map_ok = False
                break
            mapped.append({**pe, "span_start": ms, "span_end": me})
        if not map_ok:
            break
        new_len = len(current) + delta
        if not (0 <= ns <= ne <= new_len):
            problems.append(f"{rid}: LLM edit[{i}] new error span {ns}:{ne} out of range for {new_len}")
            break
        if any(_spans_conflict(ns, ne, int(pe["span_start"]), int(pe["span_end"])) for pe in mapped):
            problems.append(f"{rid}: LLM edit[{i}] new error span overlaps a previous error span")
        expected_errs = [
            *mapped,
            {
                "span_start": ns, "span_end": ne, "span_text": edit_mid,
                "original_span_text": orig_mid if (edit_mid and orig_mid) else None,
                "removed_text": orig_mid if (not edit_mid and orig_mid) else None,
                "raw_op": raw_op,
            },
        ]
        edited_intervals = [*mapped_iv, (s, s + len(edited_sent))]
        current = current[:s] + edited_sent + current[e:]
    if current != cand_text:
        problems.append(f"{rid}: replaying annotations.llm.edits does not reproduce candidate_text")
    if len(expected_errs) == len(errors):
        for i, (exp, err) in enumerate(zip(expected_errs, errors, strict=True)):
            if not isinstance(err, dict):
                continue
            if (err.get("span_start"), err.get("span_end"), err.get("span_text")) != (
                exp["span_start"], exp["span_end"], exp["span_text"]
            ):
                problems.append(f"{rid}: LLM error[{i}] span does not match replayed edit region")
            if err.get("perturbation") != f"llm_{exp['raw_op']}":
                problems.append(f"{rid}: LLM error[{i}].perturbation does not match edit op")
            if (err.get("original_span_text") or None) != exp["original_span_text"]:
                problems.append(f"{rid}: LLM error[{i}].original_span_text does not match replayed edit")
            if (err.get("removed_text") or None) != exp["removed_text"]:
                problems.append(f"{rid}: LLM error[{i}].removed_text does not match replayed edit")
    # MetaDocEval-inspired quality-control summary + verifier prompt version.
    qc_summary = llm.get("quality_control")
    if qc_summary is not None or verify_explicit:
        if not isinstance(qc_summary, dict):
            problems.append(f"{rid}: annotations.llm.quality_control missing/invalid")
        else:
            exp_qc_summary_keys = {
                "qc_version", "verified", "verify", "ops", "thresholds", "edit_shapes",
                "prompt_version", "verify_prompt_version",
            }
            if set(qc_summary) != exp_qc_summary_keys:
                problems.append(
                    f"{rid}: quality_control keys {sorted(qc_summary)} != expected {sorted(exp_qc_summary_keys)}"
                )
            if qc_summary.get("qc_version") != PERTURB_QC_VERSION:
                problems.append(
                    f"{rid}: quality_control.qc_version {qc_summary.get('qc_version')!r} != {PERTURB_QC_VERSION!r}"
                )
            if qc_summary.get("verified") != llm_verify:
                problems.append(f"{rid}: quality_control.verified != config verify ({llm_verify})")
            if qc_summary.get("verify") != llm_verify:
                problems.append(f"{rid}: quality_control.verify != config verify ({llm_verify})")
            if qc_summary.get("ops") != raw_ops:
                problems.append(f"{rid}: quality_control.ops != perturbation raw ops")
            exp_thresholds = {o: float(LLM_OPS[o]["max_levenshtein_ratio"]) for o in raw_ops}
            if qc_summary.get("thresholds") != exp_thresholds:
                problems.append(f"{rid}: quality_control.thresholds != per-op LLM_OPS thresholds")
            exp_shapes = {o: str(LLM_OPS[o].get("edit_shape") or "any") for o in raw_ops}
            if qc_summary.get("edit_shapes") != exp_shapes:
                problems.append(f"{rid}: quality_control.edit_shapes != per-op LLM_OPS edit shapes")
            exp_pv = pv_perturb or PERTURB_PROMPT_VERSION_V1
            if qc_summary.get("prompt_version") != exp_pv:
                problems.append(
                    f"{rid}: quality_control.prompt_version {qc_summary.get('prompt_version')!r} != {exp_pv!r}"
                )
            exp_pv_verify = (
                pv_perturb_verify or verify_prompt_version_for(exp_pv)
            ) if llm_verify else None
            if qc_summary.get("verify_prompt_version") != exp_pv_verify:
                problems.append(f"{rid}: quality_control.verify_prompt_version mismatch")
            if llm.get("verify_prompt_version") != exp_pv_verify:
                problems.append(f"{rid}: annotations.llm.verify_prompt_version mismatch")
    return problems


def _check_rtt_selection_row(
    rid: str, r: dict[str, Any], rtt_blk: dict[str, Any], base_text: str, *,
    lang: str, base_rid: Any, rtt_selection_cfg: dict[str, Any],
    rtt_types_cfg: dict[str, dict[str, Any]], rtt_max_attempts: int,
    rtt_min_lev: float, rtt_max_lev: float, rtt_min_wl: float, rtt_max_wl: float,
    exp_plan: dict[str, Any] | None, errors: list[str],
) -> None:
    """Strict validation of one multi-segment selection RTT row (appends errors)."""
    aid = r.get("anchor_id")
    tier = r.get("base_tier")
    missing = sorted(RTT_SELECTION_RTT_KEYS - set(rtt_blk))
    extra = sorted(set(rtt_blk) - RTT_SELECTION_RTT_KEYS)
    if missing:
        errors.append(f"{rid}: RTT selection annotations.rtt missing key(s): {missing}")
    if extra:
        errors.append(f"{rid}: RTT selection annotations.rtt unexpected key(s): {extra}")
    rtt_type_v = rtt_blk.get("rtt_type")
    hops_v = rtt_blk.get("hops")
    if not isinstance(rtt_type_v, str) or rtt_type_v not in RTT_TYPES:
        errors.append(f"{rid}: RTT rtt_type {rtt_type_v!r} invalid (allowed: {list(RTT_TYPES)})")
        typed_entries = []
    else:
        typed_entries = [
            e for e in rtt_types_cfg.values()
            if isinstance(e, dict) and e.get("type") == rtt_type_v and e.get("enabled", True)
        ]
        if not typed_entries:
            errors.append(f"{rid}: RTT rtt_type {rtt_type_v!r} has no configured typed entry")
    allowed_typed_pivots: list[str] = []
    for e in typed_entries:
        for p in e.get("pivots") or []:
            if p not in allowed_typed_pivots:
                allowed_typed_pivots.append(p)
    allowed_hops = RTT_ALLOWED_HOPS.get(str(rtt_type_v), ())
    hops_ok = isinstance(hops_v, int) and not isinstance(hops_v, bool) and hops_v in allowed_hops
    if not hops_ok:
        errors.append(
            f"{rid}: RTT hops {hops_v!r} invalid for rtt_type {rtt_type_v!r}; allowed: {list(allowed_hops)}"
        )
    pivot_chain_v = rtt_blk.get("pivot_chain")
    if not isinstance(pivot_chain_v, list):
        errors.append(f"{rid}: RTT pivot_chain must be a list")
        pivot_chain_v = []
    if hops_ok and len(pivot_chain_v) != int(hops_v):
        errors.append(f"{rid}: RTT pivot_chain length {len(pivot_chain_v)} != hops {hops_v}")
    chain_ok = True
    for p in pivot_chain_v:
        if not isinstance(p, str) or not p:
            errors.append(f"{rid}: RTT pivot_chain entry {p!r} invalid")
            chain_ok = False
        elif p == lang:
            errors.append(f"{rid}: RTT pivot_chain contains target language {lang!r}")
            chain_ok = False
        elif p not in allowed_typed_pivots:
            errors.append(
                f"{rid}: RTT pivot_chain pivot {p!r} not in configured pivots for {rtt_type_v!r}: "
                f"{allowed_typed_pivots}"
            )
            chain_ok = False
    if len(set(p for p in pivot_chain_v if isinstance(p, str))) != len(pivot_chain_v):
        errors.append(f"{rid}: RTT pivot_chain pivots must be distinct")
        chain_ok = False
    exp_dirs: list[str] | None = None
    pivot = rtt_blk.get("pivot")
    if chain_ok and pivot_chain_v:
        if pivot != pivot_chain_v[0]:
            errors.append(f"{rid}: RTT pivot {pivot!r} != pivot_chain[0] {pivot_chain_v[0]!r}")
        exp_dirs = (
            [f"{lang}->{pivot_chain_v[0]}"]
            + [f"{pivot_chain_v[k]}->{pivot_chain_v[k + 1]}" for k in range(len(pivot_chain_v) - 1)]
            + [f"{pivot_chain_v[-1]}->{lang}"]
        )
        if rtt_blk.get("hop_directions") != exp_dirs:
            errors.append(
                f"{rid}: RTT hop_directions {rtt_blk.get('hop_directions')!r} != expected {exp_dirs!r}"
            )
    if rtt_blk.get("provider") != "argos":
        errors.append(f"{rid}: RTT provider must be 'argos'")
    rtt_models = rtt_blk.get("models")
    if not isinstance(rtt_models, dict):
        errors.append(f"{rid}: RTT models must be an object")
        rtt_models = {}
    elif exp_dirs is not None:
        if set(rtt_models) != set(exp_dirs):
            errors.append(f"{rid}: RTT models keys {sorted(rtt_models)} != hop_directions {sorted(exp_dirs)}")
        for dkey in exp_dirs:
            if not isinstance(rtt_models.get(dkey), str) or not rtt_models.get(dkey):
                errors.append(f"{rid}: RTT models missing version for {dkey!r}")

    density_tier = rtt_blk.get("density_tier")
    plan_idx = rtt_blk.get("plan_index")
    sel_pid = rtt_blk.get("selection_plan_id")
    target_v = rtt_blk.get("target_sentences")
    elig_s_v = rtt_blk.get("eligible_sentences")
    elig_p_v = rtt_blk.get("eligible_paragraphs")
    target_frac_v = rtt_blk.get("target_fraction")
    seg_count_v = rtt_blk.get("segment_count")
    segments_v = rtt_blk.get("segments")
    for fname, val in (
        ("target_sentences", target_v), ("eligible_sentences", elig_s_v),
        ("eligible_paragraphs", elig_p_v), ("segment_count", seg_count_v),
        ("plan_index", plan_idx),
    ):
        if not isinstance(val, int) or isinstance(val, bool) or val < (0 if fname == "plan_index" else 1):
            errors.append(f"{rid}: RTT selection {fname} invalid: {val!r}")
    if not isinstance(target_frac_v, (int, float)) or isinstance(target_frac_v, bool):
        errors.append(f"{rid}: RTT selection target_fraction invalid: {target_frac_v!r}")
    if not isinstance(density_tier, str) or not density_tier:
        errors.append(f"{rid}: RTT selection density_tier invalid: {density_tier!r}")
    if not isinstance(sel_pid, str) or not sel_pid:
        errors.append(f"{rid}: RTT selection selection_plan_id invalid: {sel_pid!r}")
    ranked_map: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    ranked_by_src: dict[tuple[str, int, int], dict[str, Any]] = {}
    initial_expected: list[dict[str, Any]] = []
    if not isinstance(exp_plan, dict):
        errors.append(
            f"{rid}: RTT selection row has no expected plan for ({r.get('doc_id')!r}, plan_index={plan_idx!r})"
        )
    else:
        pdef = exp_plan["plan_def"]
        pres = exp_plan["plan"]
        exp_bid = str(exp_plan["base_record_id"])
        if isinstance(plan_idx, int) and not isinstance(plan_idx, bool) and plan_idx != int(pdef["plan_index"]):
            errors.append(f"{rid}: RTT selection plan_index {plan_idx} != expected {pdef['plan_index']}")
        if density_tier != pdef["density_tier"]:
            errors.append(
                f"{rid}: RTT selection density_tier {density_tier!r} != planned {pdef['density_tier']!r}"
            )
        if sel_pid != pdef["selection_plan_id"]:
            errors.append(
                f"{rid}: RTT selection plan id {sel_pid!r} != expected {pdef['selection_plan_id']!r}"
            )
        if str(base_rid) != exp_bid:
            errors.append(
                f"{rid}: RTT selection base_record_id {base_rid!r} != plan base {exp_bid!r} "
                "(types must be paired on the same plan base)"
            )
        if pres.get("skipped_reason") or int(pres.get("target_sentences", 0)) <= 0:
            errors.append(f"{rid}: RTT selection row exists for skipped/empty plan {plan_idx}")
        for fname, got, exp in (
            ("target_sentences", target_v, pres.get("target_sentences")),
            ("eligible_sentences", elig_s_v, pres.get("eligible_sentences")),
            ("eligible_paragraphs", elig_p_v, pres.get("eligible_paragraphs")),
            ("target_fraction", target_frac_v, pres.get("target_fraction")),
        ):
            if got != exp:
                errors.append(f"{rid}: RTT selection {fname} {got!r} != plan-computed {exp!r}")
        initial_expected = list(pres.get("initial_selected") or [])
        for c in pres.get("ranked_candidates") or []:
            key = (
                str(c["source_sentence"]), int(c["segment_start"]),
                int(c["segment_end"]), int(c["paragraph_index"]),
            )
            ranked_map[key] = c
            ranked_by_src[(str(c["source_sentence"]), int(c["paragraph_index"]), int(c["selection_rank"]))] = c

    segments = segments_v if isinstance(segments_v, list) else []
    if not isinstance(segments_v, list) or not segments_v:
        errors.append(f"{rid}: RTT selection segments must be a non-empty list")
    if isinstance(seg_count_v, int) and not isinstance(seg_count_v, bool):
        if seg_count_v != len(segments):
            errors.append(f"{rid}: RTT selection segment_count {seg_count_v} != len(segments) {len(segments)}")
        if isinstance(target_v, int) and not isinstance(target_v, bool) and seg_count_v != target_v:
            errors.append(
                f"{rid}: RTT selection segment_count {seg_count_v} != target_sentences {target_v} "
                "(rows must reach the full distinct-paragraph target)"
            )
    spans = paragraph_spans(base_text)
    seen_paras: set[int] = set()
    prev_end = -1
    splice_ok = True
    splice_items: list[tuple[int, int, str]] = []
    selected_canonical: list[dict[str, Any]] = []
    all_seg_canonical_ok = True
    for seg_i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            errors.append(f"{rid}: RTT selection segment[{seg_i}] must be an object")
            splice_ok = False
            all_seg_canonical_ok = False
            continue
        if set(seg) != RTT_SEGMENT_KEYS:
            missing_s = sorted(RTT_SEGMENT_KEYS - set(seg))
            extra_s = sorted(set(seg) - RTT_SEGMENT_KEYS)
            if missing_s:
                errors.append(f"{rid}: RTT selection segment[{seg_i}] missing key(s): {missing_s}")
            if extra_s:
                errors.append(f"{rid}: RTT selection segment[{seg_i}] unexpected key(s): {extra_s}")
        if seg.get("segment_index") != seg_i:
            errors.append(f"{rid}: RTT selection segment[{seg_i}].segment_index {seg.get('segment_index')!r} != {seg_i}")
        src = seg.get("source_sentence")
        back = seg.get("back_translated_sentence")
        if not isinstance(src, str) or not src or "\n" in src or "\r" in src:
            errors.append(f"{rid}: RTT selection segment[{seg_i}].source_sentence missing/invalid")
            src = ""
            splice_ok = False
            all_seg_canonical_ok = False
        if not isinstance(back, str) or not back or "\n" in back or "\r" in back:
            errors.append(f"{rid}: RTT selection segment[{seg_i}].back_translated_sentence missing/invalid")
            back = ""
            splice_ok = False
        ss, se = seg.get("segment_start"), seg.get("segment_end")
        span_ok = (
            isinstance(ss, int) and not isinstance(ss, bool)
            and isinstance(se, int) and not isinstance(se, bool)
            and 0 <= ss < se <= len(base_text)
        )
        if not span_ok:
            errors.append(
                f"{rid}: RTT selection segment[{seg_i}] bad offsets {ss}:{se} for base_text len {len(base_text)}"
            )
            splice_ok = False
            all_seg_canonical_ok = False
        else:
            if ss < prev_end:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}] offsets {ss}:{se} not sorted/non-overlapping (prev end {prev_end})"
                )
                splice_ok = False
            prev_end = max(prev_end, se)
            if base_text[ss:se] != src:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}] base_text[segment_start:segment_end] != source_sentence"
                )
                splice_ok = False
        para = seg.get("paragraph_index")
        if not isinstance(para, int) or isinstance(para, bool) or para < 0:
            errors.append(f"{rid}: RTT selection segment[{seg_i}].paragraph_index invalid: {para!r}")
            para = None
            all_seg_canonical_ok = False
        elif para in seen_paras:
            errors.append(f"{rid}: RTT selection duplicate paragraph_index {para} (segments must be distinct paragraphs)")
        else:
            seen_paras.add(para)
        if para is not None and span_ok:
            mapped_p = sentence_paragraph_index(ss, spans)
            if mapped_p != para:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}].paragraph_index {para} != mapped paragraph {mapped_p}"
                )
        if src:
            exp_feats = rtt_risk_features(src)
            exp_score = rtt_risk_score(exp_feats)
            if seg.get("risk_features") != exp_feats:
                errors.append(f"{rid}: RTT selection segment[{seg_i}].risk_features != recomputed")
            if seg.get("risk_score") != exp_score:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}].risk_score {seg.get('risk_score')!r} != recomputed {exp_score}"
                )
            if src == back:
                errors.append(f"{rid}: RTT selection segment[{seg_i}] back_translated_sentence must differ from source (no-op)")
            if base_text.count(src) != 1:
                errors.append(f"{rid}: RTT selection segment[{seg_i}] source_sentence is not unique in base_text")
            if not _is_prose_like(src):
                errors.append(f"{rid}: RTT selection segment[{seg_i}] source_sentence is not prose-like")
            wc_src = word_count(src)
            if not (10 <= wc_src <= 40):
                errors.append(f"{rid}: RTT selection segment[{seg_i}] source word count {wc_src} not in [10, 40]")
        att_v = seg.get("attempt")
        if not isinstance(att_v, int) or isinstance(att_v, bool) or att_v < 0:
            errors.append(f"{rid}: RTT selection segment[{seg_i}].attempt must be a non-negative integer")
        elif att_v >= rtt_max_attempts:
            errors.append(
                f"{rid}: RTT selection segment[{seg_i}].attempt {att_v} >= max_attempts_per_row {rtt_max_attempts}"
            )
        if back and src:
            if not any(ch.isalpha() for ch in back):
                errors.append(f"{rid}: RTT selection segment[{seg_i}].back_translated_sentence has no letters")
            if not _language_sanity(back, lang):
                errors.append(f"{rid}: RTT selection segment[{seg_i}].back_translated_sentence fails script/length sanity")
            ratio_exp = round(float(llm_levenshtein_ratio(src, back)), 6)
            if seg.get("levenshtein_ratio") != ratio_exp:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}].levenshtein_ratio {seg.get('levenshtein_ratio')!r} "
                    f"!= recomputed {ratio_exp}"
                )
            if not (rtt_min_lev <= ratio_exp <= rtt_max_lev):
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}] levenshtein_ratio {ratio_exp} outside "
                    f"configured [{rtt_min_lev}, {rtt_max_lev}]"
                )
            sim_exp = round(difflib.SequenceMatcher(None, src, back, autojunk=False).ratio(), 4)
            if seg.get("similarity") != sim_exp:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}].similarity {seg.get('similarity')!r} != recomputed {sim_exp}"
                )
            in_w_exp = max(1, int(word_count(src)))
            out_w_exp = max(1, int(word_count(back)))
            wlr_exp = round(out_w_exp / in_w_exp, 6)
            if seg.get("input_words") != in_w_exp or seg.get("output_words") != out_w_exp:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}].input_words/output_words != recomputed {in_w_exp}/{out_w_exp}"
                )
            if seg.get("word_length_ratio") != wlr_exp:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}].word_length_ratio {seg.get('word_length_ratio')!r} "
                    f"!= recomputed {wlr_exp}"
                )
            if not (rtt_min_wl <= wlr_exp <= rtt_max_wl):
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}] word_length_ratio {wlr_exp} outside "
                    f"configured [{rtt_min_wl}, {rtt_max_wl}]"
                )
        hop_outputs = seg.get("hop_outputs")
        if hops_ok:
            exp_len_h = int(hops_v) + 1
            if not isinstance(hop_outputs, list) or len(hop_outputs) != exp_len_h:
                errors.append(
                    f"{rid}: RTT selection segment[{seg_i}].hop_outputs must be a list of length {exp_len_h}"
                )
            else:
                if any(not isinstance(x, str) or not x or "\n" in x or "\r" in x for x in hop_outputs):
                    errors.append(
                        f"{rid}: RTT selection segment[{seg_i}].hop_outputs entries must be non-empty single-line strings"
                    )
                elif back and hop_outputs[-1] != back:
                    errors.append(
                        f"{rid}: RTT selection segment[{seg_i}].back_translated_sentence != hop_outputs[-1]"
                    )
        if span_ok and back:
            splice_items.append((int(ss), int(se), back))
        if all_seg_canonical_ok and span_ok and para is not None and src:
            key = (src, int(ss), int(se), int(para))
            if ranked_map:
                rc_cand = ranked_map.get(key)
                if rc_cand is None:
                    errors.append(
                        f"{rid}: RTT selection segment[{seg_i}] source/offsets/paragraph not in plan ranked candidates"
                    )
                    all_seg_canonical_ok = False
                else:
                    selected_canonical.append({
                        "source_sentence": src,
                        "segment_start": int(ss),
                        "segment_end": int(se),
                        "paragraph_index": int(para),
                        "selection_rank": int(rc_cand["selection_rank"]),
                        "risk_score": float(rc_cand["risk_score"]),
                        "risk_features": dict(rc_cand["risk_features"]),
                    })
            else:
                all_seg_canonical_ok = False
        else:
            all_seg_canonical_ok = False
    if splice_ok and splice_items:
        parts: list[str] = []
        pos = 0
        try:
            for ss, se, rep in sorted(splice_items):
                if ss < pos:
                    raise ValueError("overlap")
                parts.append(base_text[pos:ss])
                parts.append(rep)
                pos = se
            parts.append(base_text[pos:])
            exp_cand = "".join(parts)
            if r.get("candidate_text") != exp_cand:
                errors.append(
                    f"{rid}: RTT selection candidate_text != base_text with all segments spliced in ascending offset order"
                )
        except ValueError:
            errors.append(f"{rid}: RTT selection segments overlap/invalid for candidate replay")
    else:
        if segments_v:
            errors.append(f"{rid}: RTT selection cannot replay candidate_text (invalid segment offsets/text)")
    exp_pert = f"rtt_{pivot}" if isinstance(pivot, str) else None
    if r.get("perturbation") != exp_pert:
        errors.append(f"{rid}: rtt_perturbed perturbation {r.get('perturbation')!r} != {exp_pert!r}")
    if r.get("perturbation_ops") != [exp_pert]:
        errors.append(f"{rid}: rtt_perturbed perturbation_ops must be [{exp_pert!r}]")
    if isinstance(pivot, str) and tier:
        prefix = f"{aid}:{lang}:{tier}:rtt_"
        nrid = str(rid)
        if not nrid.startswith(prefix):
            errors.append(f"{rid}: rtt_perturbed record_id must start with {prefix!r}")
        else:
            seq, _, rest = nrid[len(prefix):].partition("_")
            if not seq.isdigit() or int(seq) < 1 or rest != pivot:
                errors.append(f"{rid}: rtt_perturbed record_id suffix must be 'rtt_<seq>_<pivot>' with pivot {pivot!r}")
    prov_rtt = r.get("provenance") or {}
    if not isinstance(prov_rtt, dict):
        errors.append(f"{rid}: RTT provenance must be an object")
        prov_rtt = {}
    if prov_rtt.get("generator") != "rtt" or prov_rtt.get("provider") != "argos":
        errors.append(f"{rid}: RTT provenance generator/provider must be 'rtt'/'argos'")
    if prov_rtt.get("base_record_id") != base_rid:
        errors.append(f"{rid}: RTT provenance.base_record_id mismatch")
    if prov_rtt.get("models") != rtt_models:
        errors.append(f"{rid}: RTT provenance.models != annotations.rtt.models")
    for field, exp_val in (
        ("rtt_type", rtt_type_v), ("hops", hops_v), ("pivot_chain", pivot_chain_v),
        ("pivots", pivot_chain_v), ("hop_directions", rtt_blk.get("hop_directions")),
    ):
        if prov_rtt.get(field) != exp_val:
            errors.append(f"{rid}: RTT provenance.{field} != annotations.rtt.{field}")
    prov_sel = prov_rtt.get("selection")
    if not isinstance(prov_sel, dict):
        errors.append(f"{rid}: RTT provenance.selection missing/invalid")
        return
    missing_ps = sorted(RTT_SELECTION_PROV_KEYS - set(prov_sel))
    extra_ps = sorted(set(prov_sel) - RTT_SELECTION_PROV_KEYS)
    if missing_ps:
        errors.append(f"{rid}: RTT provenance.selection missing key(s): {missing_ps}")
    if extra_ps:
        errors.append(f"{rid}: RTT provenance.selection unexpected key(s): {extra_ps}")
    exp_prov_sel = {
        "distinct_paragraphs": True,
        "risk_aware": bool(rtt_selection_cfg.get("risk_aware")),
        "density_tier": density_tier,
        "selection_plan_id": sel_pid,
        "plan_index": plan_idx,
        "target_sentences": target_v,
        "segment_count": seg_count_v,
        "target_fraction": target_frac_v,
        "eligible_sentences": elig_s_v,
        "eligible_paragraphs": elig_p_v,
        "max_attempts_per_row": rtt_max_attempts,
    }
    for field, exp_val in exp_prov_sel.items():
        if prov_sel.get(field) != exp_val:
            errors.append(
                f"{rid}: RTT provenance.selection.{field} {prov_sel.get(field)!r} != {exp_val!r}"
            )
    if prov_sel.get("initial_selected") != initial_expected:
        errors.append(f"{rid}: RTT provenance.selection.initial_selected != plan initial selection")
    if all_seg_canonical_ok and seg_count_v == len(segments):
        if prov_sel.get("selected_candidates") != selected_canonical:
            errors.append(
                f"{rid}: RTT provenance.selection.selected_candidates != segments' ranked candidates"
            )
    skipped = prov_sel.get("skipped_attempts")
    if not isinstance(skipped, list):
        errors.append(f"{rid}: RTT provenance.selection.skipped_attempts must be a list")
        skipped = []
    skip_counter: Counter = Counter()
    for k_i, sk in enumerate(skipped):
        if not isinstance(sk, dict):
            errors.append(f"{rid}: RTT provenance.selection.skipped_attempts[{k_i}] must be an object")
            continue
        if set(sk) != {"source_sentence", "paragraph_index", "selection_rank", "reason"}:
            errors.append(f"{rid}: RTT provenance.selection.skipped_attempts[{k_i}] keys invalid")
            continue
        reason_s = sk.get("reason")
        if not isinstance(reason_s, str) or not reason_s:
            errors.append(f"{rid}: RTT provenance.selection.skipped_attempts[{k_i}].reason invalid")
        else:
            skip_counter[reason_s] += 1
        sk_src = sk.get("source_sentence")
        sk_para = sk.get("paragraph_index")
        sk_rank = sk.get("selection_rank")
        if not isinstance(sk_src, str) or not sk_src or not isinstance(sk_para, int) or isinstance(sk_para, bool):
            errors.append(f"{rid}: RTT provenance.selection.skipped_attempts[{k_i}] source/paragraph invalid")
        elif ranked_by_src:
            if (sk_src, int(sk_para), int(sk_rank) if isinstance(sk_rank, int) and not isinstance(sk_rank, bool) else -1) not in ranked_by_src:
                errors.append(
                    f"{rid}: RTT provenance.selection.skipped_attempts[{k_i}] candidate not in plan ranked candidates"
                )
    exp_skip_dict = dict(sorted(skip_counter.items()))
    if prov_sel.get("skip_counts") != exp_skip_dict:
        errors.append(
            f"{rid}: RTT provenance.selection.skip_counts {prov_sel.get('skip_counts')!r} != {exp_skip_dict!r}"
        )
    att_total = prov_sel.get("attempts_total")
    if not isinstance(att_total, int) or isinstance(att_total, bool):
        errors.append(f"{rid}: RTT provenance.selection.attempts_total must be an integer")
    else:
        if isinstance(seg_count_v, int) and not isinstance(seg_count_v, bool):
            if att_total != seg_count_v + len(skipped):
                errors.append(
                    f"{rid}: RTT provenance.selection.attempts_total {att_total} != segment_count "
                    f"{seg_count_v} + failed attempts {len(skipped)}"
                )
        if att_total > rtt_max_attempts:
            errors.append(
                f"{rid}: RTT provenance.selection.attempts_total {att_total} exceeds max_attempts_per_row {rtt_max_attempts}"
            )
        if sum(int(v) for v in skip_counter.values()) != len(skipped):
            errors.append(f"{rid}: RTT selection skipped_attempts count mismatch")


def validate(dataset_dir: Path) -> list[str]:
    errors: list[str] = []
    dataset_dir = Path(dataset_dir)
    if not (dataset_dir / "manifest.json").exists():
        return ["manifest.json missing"]
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_type") != "triplets":
        errors.append(f"manifest.dataset_type is {manifest.get('dataset_type')!r}, expected 'triplets'")
    grouped_schema = "groups" in manifest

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
    noop_policy_configured = "exclude_noop_better" in cfg
    if noop_policy_configured and not isinstance(cfg.get("exclude_noop_better"), bool):
        errors.append(
            f"manifest config.exclude_noop_better invalid: {cfg.get('exclude_noop_better')!r} (must be boolean)"
        )
    noop_policy_true = noop_policy_configured and cfg.get("exclude_noop_better") is True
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
    if int(mnegpp) > int(negpp):
        errors.append(f"manifest config.multi_negatives_per_positive={mnegpp} exceeds negatives_per_positive={negpp}")
    rttnegpp_cfg = cfg.get("rtt_negatives_per_positive", 0)
    if not isinstance(rttnegpp_cfg, int) or isinstance(rttnegpp_cfg, bool) or rttnegpp_cfg < 0:
        errors.append(f"manifest config.rtt_negatives_per_positive invalid: {rttnegpp_cfg!r}")
        rttnegpp_cfg = 0
    elif mnegpp + rttnegpp_cfg > negpp:
        errors.append(
            f"manifest config.multi_negatives_per_positive ({mnegpp}) + rtt_negatives_per_positive "
            f"({rttnegpp_cfg}) exceeds negatives_per_positive={negpp}"
        )
    mcfg = cfg.get("multi_perturbation") or {}
    if not isinstance(mcfg, dict):
        errors.append("manifest config.multi_perturbation must be an object")
        mcfg = {}
    ne_swap_policy_configured = "ne_swap_policy" in mcfg
    if ne_swap_policy_configured and mcfg.get("ne_swap_policy") != "strict_v1":
        errors.append(
            f"manifest config.multi_perturbation.ne_swap_policy invalid: {mcfg.get('ne_swap_policy')!r} "
            "(only 'strict_v1' allowed)"
        )
    text_policy_configured = "text_policy" in mcfg
    if text_policy_configured and mcfg.get("text_policy") != TEXT_STRICT_POLICY:
        errors.append(
            f"manifest config.multi_perturbation.text_policy invalid: {mcfg.get('text_policy')!r} "
            "(only 'strict_v1' allowed)"
        )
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
    m_strength_mode = "strength_tiers" in mcfg
    m_strength_cfg: dict[str, dict[str, Any]] | None = None
    counts_mode = isinstance(mcfg.get("counts"), dict) and not m_strength_mode
    counts_valid: dict[str, Any] | None = None
    mcount = 0
    mmin, mmax = 2, 3
    if m_strength_mode:
        bad_mskeys = sorted(set(mcfg) - {"enabled", "strength_tiers", "ops", "seed", "ne_swap_policy", "text_policy"})
        if bad_mskeys:
            errors.append(f"manifest config.multi_perturbation strength_tiers mode has unexpected key(s): {bad_mskeys}")
        if list(neg_ops_cfg) != list(mops_cfg):
            errors.append(
                "manifest config.triplets.negative_ops must equal multi_perturbation.ops in strength-tier mode"
            )
        st_raw = mcfg.get("strength_tiers")
        if not isinstance(st_raw, dict) or not st_raw:
            errors.append("manifest config.multi_perturbation.strength_tiers must be a non-empty object")
        else:
            m_strength_cfg = {}
            st_ranges: list[tuple[str, int, int]] = []
            for tname_raw, tval in st_raw.items():
                tname = _validate_strength_tier_name_v(tname_raw, prefix="config.multi_perturbation", errors=errors)
                if tname is None:
                    continue
                if not isinstance(tval, dict):
                    errors.append(f"manifest config.multi_perturbation.strength_tiers[{tname!r}] must be an object")
                    continue
                bad_tk = sorted(set(tval) - {"errors", "count", "distinct_sentences"})
                if bad_tk:
                    errors.append(
                        f"manifest config.multi_perturbation.strength_tiers[{tname!r}] has unknown key(s): {bad_tk}"
                    )
                if "errors" not in tval or "count" not in tval:
                    errors.append(
                        f"manifest config.multi_perturbation.strength_tiers[{tname!r}] requires errors and count"
                    )
                    continue
                er = tval.get("errors")
                if not isinstance(er, list) or len(er) != 2 or any(
                    not isinstance(x, int) or isinstance(x, bool) for x in er
                ):
                    errors.append(
                        f"manifest config.multi_perturbation.strength_tiers[{tname!r}].errors must be two integers"
                    )
                    continue
                elo, ehi = int(er[0]), int(er[1])
                if not (1 <= elo <= ehi <= len(mops_cfg)):
                    errors.append(
                        f"manifest config.multi_perturbation.strength_tiers[{tname!r}].errors must satisfy "
                        f"1 <= lo <= hi <= len(ops)={len(mops_cfg)}, got {er!r}"
                    )
                    continue
                cnt = tval.get("count")
                if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 0:
                    errors.append(
                        f"manifest config.multi_perturbation.strength_tiers[{tname!r}].count must be an integer >= 0"
                    )
                    continue
                ds = tval.get("distinct_sentences", False)
                if not isinstance(ds, bool):
                    errors.append(
                        f"manifest config.multi_perturbation.strength_tiers[{tname!r}].distinct_sentences must be boolean"
                    )
                    continue
                m_strength_cfg[tname] = {
                    "errors": [elo, ehi], "count": int(cnt), "distinct_sentences": bool(ds),
                }
                st_ranges.append((tname, elo, ehi))
            _validate_strength_ranges_v(st_ranges, prefix="config.multi_perturbation", errors=errors)
            if m_strength_cfg != st_raw:
                if isinstance(st_raw, dict) and not bad_mskeys and st_ranges:
                    errors.append("manifest config.multi_perturbation.strength_tiers is not canonical normalized form")
    elif counts_mode:
        bad_ckey = sorted(set(mcfg) - {"enabled", "counts", "ops", "seed", "ne_swap_policy", "text_policy"})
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
        bad_mkeys = sorted(set(mcfg) - {"enabled", "count", "min_errors", "max_errors", "ops", "seed", "counts", "ne_swap_policy", "text_policy"})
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
    # ---- LLM perturbation config (new schema; optional for backward compatibility) --------------
    new_llm_schema = "llm_perturbation" in cfg
    lcfg = cfg.get("llm_perturbation")
    llm_enabled = False
    llm_verify = False
    llm_verify_explicit = False
    llm_ops_cfg: list[str] = list(LLM_OPS.keys())
    llm_counts_valid: dict[str, Any] | None = None
    llm_strength_mode = False
    llm_strength_cfg: dict[str, dict[str, Any]] | None = None
    llm_base_tier = "better"
    llm_base_tier_explicit = False
    llm_prompt_version_id = "v1"
    if lcfg is not None:
        if not isinstance(lcfg, dict):
            errors.append("manifest config.llm_perturbation must be an object")
            lcfg = {}
        else:
            bad_lkeys = sorted(
                set(lcfg) - {"enabled", "counts", "strength_tiers", "ops", "seed", "verify", "base_tier",
                             "prompt_version"}
            )
            if bad_lkeys:
                errors.append(f"manifest config.llm_perturbation has unknown key(s): {bad_lkeys}")
            if "prompt_version" in lcfg:
                pv_raw = lcfg.get("prompt_version")
                if pv_raw not in ("v1", "v2"):
                    errors.append(
                        f"manifest config.llm_perturbation.prompt_version invalid: {pv_raw!r} "
                        "(allowed: 'v1', 'v2')"
                    )
                else:
                    llm_prompt_version_id = str(pv_raw)
            llm_base_tier_explicit = "base_tier" in lcfg
            if llm_base_tier_explicit:
                bt_raw = lcfg.get("base_tier")
                if bt_raw not in ("better", "human", "both"):
                    errors.append(
                        f"manifest config.llm_perturbation.base_tier invalid: {bt_raw!r} "
                        "(allowed: 'better', 'human', 'both')"
                    )
                else:
                    llm_base_tier = str(bt_raw)
            elif grouped_schema:
                errors.append(
                    "manifest config.llm_perturbation.base_tier missing "
                    "(allowed: 'better', 'human', 'both')"
                )
            if not isinstance(lcfg.get("enabled"), bool):
                errors.append("manifest config.llm_perturbation.enabled must be boolean")
            llm_enabled = bool(lcfg.get("enabled")) if isinstance(lcfg.get("enabled"), bool) else False
            llm_verify_explicit = "verify" in lcfg
            if llm_verify_explicit:
                if not isinstance(lcfg.get("verify"), bool):
                    errors.append("manifest config.llm_perturbation.verify must be boolean")
                else:
                    llm_verify = bool(lcfg.get("verify"))
            else:
                llm_verify = False
            lops_raw = lcfg.get("ops")
            if not isinstance(lops_raw, list) or not lops_raw:
                errors.append("manifest config.llm_perturbation.ops must be a non-empty list")
            else:
                if any(not isinstance(o, str) for o in lops_raw):
                    errors.append("manifest config.llm_perturbation.ops entries must be strings")
                else:
                    llm_ops_cfg = [str(o) for o in lops_raw]
                    if len(set(llm_ops_cfg)) != len(llm_ops_cfg):
                        errors.append("manifest config.llm_perturbation.ops contains duplicates")
                    for op in llm_ops_cfg:
                        if op not in LLM_OPS:
                            errors.append(f"manifest config.llm_perturbation.ops unknown LLM op {op!r}")
                    if llm_prompt_version_id == "v2":
                        bad_v2 = [op for op in llm_ops_cfg if op not in LLM_V2_OPS]
                        if bad_v2:
                            errors.append(
                                "manifest config.llm_perturbation.ops uses prompt_version 'v2' "
                                f"({PERTURB_PROMPT_VERSION_V2}) with unsupported op(s): {bad_v2}; "
                                f"allowed: {list(LLM_V2_OPS)}"
                            )
            if lcfg.get("seed") is not None and (
                not isinstance(lcfg.get("seed"), int) or isinstance(lcfg.get("seed"), bool)
            ):
                errors.append("manifest config.llm_perturbation.seed must be an integer or null")
            llm_strength_mode = "strength_tiers" in lcfg
            if llm_strength_mode:
                if "counts" in lcfg:
                    errors.append("manifest config.llm_perturbation strength_tiers cannot be combined with counts")
                lst_raw = lcfg.get("strength_tiers")
                if not isinstance(lst_raw, dict) or not lst_raw:
                    errors.append("manifest config.llm_perturbation.strength_tiers must be a non-empty object")
                else:
                    llm_strength_cfg = {}
                    lst_ranges: list[tuple[str, int, int]] = []
                    for tname_raw, tval in lst_raw.items():
                        tname = _validate_strength_tier_name_v(tname_raw, prefix="config.llm_perturbation", errors=errors)
                        if tname is None:
                            continue
                        if not isinstance(tval, dict):
                            errors.append(f"manifest config.llm_perturbation.strength_tiers[{tname!r}] must be an object")
                            continue
                        bad_tk = sorted(set(tval) - {"edits", "count"})
                        if bad_tk:
                            errors.append(
                                f"manifest config.llm_perturbation.strength_tiers[{tname!r}] has unknown key(s): {bad_tk}"
                            )
                        if "edits" not in tval or "count" not in tval:
                            errors.append(
                                f"manifest config.llm_perturbation.strength_tiers[{tname!r}] requires edits and count"
                            )
                            continue
                        er = tval.get("edits")
                        if not isinstance(er, list) or len(er) != 2 or any(
                            not isinstance(x, int) or isinstance(x, bool) for x in er
                        ):
                            errors.append(
                                f"manifest config.llm_perturbation.strength_tiers[{tname!r}].edits must be two integers"
                            )
                            continue
                        elo, ehi = int(er[0]), int(er[1])
                        if not (1 <= elo <= ehi <= len(llm_ops_cfg)):
                            errors.append(
                                f"manifest config.llm_perturbation.strength_tiers[{tname!r}].edits must satisfy "
                                f"1 <= lo <= hi <= len(ops)={len(llm_ops_cfg)}, got {er!r}"
                            )
                            continue
                        cnt = tval.get("count")
                        if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 0:
                            errors.append(
                                f"manifest config.llm_perturbation.strength_tiers[{tname!r}].count must be an integer >= 0"
                            )
                            continue
                        llm_strength_cfg[tname] = {"edits": [elo, ehi], "count": int(cnt)}
                        lst_ranges.append((tname, elo, ehi))
                    _validate_strength_ranges_v(lst_ranges, prefix="config.llm_perturbation", errors=errors)
                    if llm_strength_cfg != lst_raw and lst_ranges:
                        errors.append("manifest config.llm_perturbation.strength_tiers is not canonical normalized form")
            else:
                lcraw = lcfg.get("counts")
                if lcraw is None:
                    if llm_enabled:
                        errors.append("manifest config.llm_perturbation.enabled=true requires non-empty counts or strength_tiers")
                elif not isinstance(lcraw, dict):
                    errors.append("manifest config.llm_perturbation.counts must be an object")
                else:
                    if llm_enabled and not lcraw:
                        errors.append("manifest config.llm_perturbation.enabled=true requires non-empty counts or strength_tiers")
                    llm_counts_valid = {}
                    for lck, lcv in lcraw.items():
                        if not isinstance(lck, str) or not lck.isdigit() or int(lck) < 1 or str(int(lck)) != lck:
                            errors.append(f"manifest config.llm_perturbation.counts key {lck!r} invalid")
                            continue
                        if int(lck) > len(llm_ops_cfg):
                            errors.append(
                                f"manifest config.llm_perturbation.counts key {lck!r} exceeds len(ops)={len(llm_ops_cfg)}"
                            )
                            continue
                        if lcv == "all":
                            llm_counts_valid[str(int(lck))] = "all"
                        elif isinstance(lcv, int) and not isinstance(lcv, bool) and lcv >= 0:
                            llm_counts_valid[str(int(lck))] = int(lcv)
                        else:
                            errors.append(f"manifest config.llm_perturbation.counts[{lck!r}] value invalid: {lcv!r}")
    elif new_llm_schema:
        errors.append("manifest config.llm_perturbation must be an object")
    # Pre-group legacy datasets built before `base_tier` existed used all non-English human+better rows.
    llm_legacy_eligibility = (
        lcfg is not None and not llm_base_tier_explicit and not grouped_schema
    )
    # ---- RTT perturbation config (optional for older datasets: absent = disabled/zero) ------
    rtt_cfg_present = "rtt_perturbation" in cfg
    rcfg = cfg.get("rtt_perturbation")
    rtt_enabled = False
    rtt_count = 0
    rtt_base_tier = "better"
    rtt_pivots: list[str] = ["en", "fr"]
    rtt_min_lev = 0.01
    rtt_max_lev = 0.35
    rtt_min_wl = 0.6
    rtt_max_wl = 1.7
    rtt_typed_cfg = False
    rtt_types_cfg: dict[str, dict[str, Any]] = {}
    rtt_max_attempts = 12
    rtt_selection_cfg: dict[str, Any] | None = None
    rtt_norm_cfg: dict[str, Any] | None = None
    if rtt_cfg_present:
        if not isinstance(rcfg, dict):
            errors.append("manifest config.rtt_perturbation must be an object")
            rcfg = {}
        elif "types" in rcfg or "selection" in rcfg:
            rtt_typed_cfg = True
            norm_rtt_ok = False
            try:
                norm_rtt = validate_rtt_config(rcfg, config_seed=int(manifest.get("seed", 13) or 13))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"manifest config.rtt_perturbation invalid: {exc}")
                norm_rtt = rcfg if isinstance(rcfg, dict) else {}
            else:
                norm_rtt_ok = True
                if norm_rtt != rcfg:
                    errors.append(
                        "manifest config.rtt_perturbation is not canonical normalized typed config"
                    )
            rtt_norm_cfg = norm_rtt if (norm_rtt_ok and isinstance(norm_rtt, dict)) else None
            if norm_rtt_ok and isinstance(norm_rtt.get("selection"), dict):
                rtt_selection_cfg = dict(norm_rtt["selection"])
            rtt_enabled = norm_rtt.get("enabled") is True
            rtt_base_tier = str(norm_rtt.get("base_tier", "better"))
            rtt_types_cfg = (
                dict(norm_rtt.get("types") or {}) if isinstance(norm_rtt.get("types"), dict) else {}
            )
            rtt_count = sum(
                int(e.get("count", 0)) for e in rtt_types_cfg.values()
                if isinstance(e, dict) and e.get("enabled", True)
            )
            rtt_pivots = []
            for e in rtt_types_cfg.values():
                if not isinstance(e, dict):
                    continue
                for p in e.get("pivots") or []:
                    if isinstance(p, str) and p not in rtt_pivots:
                        rtt_pivots.append(p)
            rtt_max_attempts = int(norm_rtt.get("max_attempts_per_row", 12))
            rtt_min_lev = float(norm_rtt.get("min_levenshtein_ratio", 0.01))
            rtt_max_lev = float(norm_rtt.get("max_levenshtein_ratio", 0.35))
            rtt_min_wl = float(norm_rtt.get("min_word_length_ratio", 0.6))
            rtt_max_wl = float(norm_rtt.get("max_word_length_ratio", 1.7))
        else:
            bad_rkeys = sorted(set(rcfg) - RTT_CONFIG_KEYS)
            if bad_rkeys:
                errors.append(f"manifest config.rtt_perturbation has unknown key(s): {bad_rkeys}")
            if not isinstance(rcfg.get("enabled"), bool):
                errors.append("manifest config.rtt_perturbation.enabled must be boolean")
            rtt_enabled = rcfg.get("enabled") is True
            rc = rcfg.get("count")
            if not isinstance(rc, int) or isinstance(rc, bool) or rc < 0:
                errors.append(f"manifest config.rtt_perturbation.count invalid: {rc!r}")
                rtt_count = 0
            else:
                rtt_count = rc
            rbt = rcfg.get("base_tier")
            if rbt not in RTT_BASE_TIERS:
                errors.append(
                    f"manifest config.rtt_perturbation.base_tier invalid: {rbt!r} (allowed: 'better', 'human', 'both')"
                )
            else:
                rtt_base_tier = str(rbt)
            if rcfg.get("provider") != "argos":
                errors.append(f"manifest config.rtt_perturbation.provider must be 'argos', got {rcfg.get('provider')!r}")
            rp_raw = rcfg.get("pivots")
            if not isinstance(rp_raw, list) or not rp_raw:
                errors.append("manifest config.rtt_perturbation.pivots must be a non-empty list")
            else:
                rp = []
                rp_ok = True
                for p in rp_raw:
                    if not isinstance(p, str) or p not in RTT_SUPPORTED_LANGS:
                        errors.append(f"manifest config.rtt_perturbation.pivots invalid entry {p!r}")
                        rp_ok = False
                    else:
                        rp.append(p)
                if rp_ok and len(set(rp)) != len(rp):
                    errors.append("manifest config.rtt_perturbation.pivots contains duplicates")
                if rp_ok:
                    rtt_pivots = rp

            def _rtt_num(key: str, default: float) -> float:
                val = rcfg.get(key, default)
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    errors.append(f"manifest config.rtt_perturbation.{key} must be a number")
                    return float(default)
                return float(val)

            rtt_min_lev = _rtt_num("min_levenshtein_ratio", 0.01)
            rtt_max_lev = _rtt_num("max_levenshtein_ratio", 0.35)
            if not (0.0 <= rtt_min_lev <= 1.0) or not (0.0 <= rtt_max_lev <= 1.0):
                errors.append("manifest config.rtt_perturbation Levenshtein ratios must be in [0, 1]")
            if rtt_min_lev > rtt_max_lev:
                errors.append("manifest config.rtt_perturbation min_levenshtein_ratio must be <= max_levenshtein_ratio")
            rtt_min_wl = _rtt_num("min_word_length_ratio", 0.6)
            rtt_max_wl = _rtt_num("max_word_length_ratio", 1.7)
            if rtt_min_wl <= 0.0 or rtt_max_wl <= 0.0:
                errors.append("manifest config.rtt_perturbation word-length ratios must be positive")
            if rtt_min_wl > rtt_max_wl:
                errors.append("manifest config.rtt_perturbation min_word_length_ratio must be <= max_word_length_ratio")
            rs = rcfg.get("seed")
            if rs is not None and (not isinstance(rs, int) or isinstance(rs, bool)):
                errors.append("manifest config.rtt_perturbation.seed must be an integer or null")
            if "max_attempts_per_row" in rcfg:
                rma = rcfg.get("max_attempts_per_row")
                if not isinstance(rma, int) or isinstance(rma, bool) or rma < 1:
                    errors.append("manifest config.rtt_perturbation.max_attempts_per_row must be an integer >= 1")
                else:
                    rtt_max_attempts = int(rma)
    pv_cfg = manifest.get("prompt_versions") or {}
    pv_perturb = str(pv_cfg.get("perturb") or "")
    pv_perturb_verify = str(pv_cfg.get("perturb_verify") or "")
    expected_pv_perturb = (
        PERTURB_PROMPT_VERSION_V2 if llm_prompt_version_id == "v2" else PERTURB_PROMPT_VERSION_V1
    )
    expected_pv_perturb_verify = (
        PERTURB_VERIFY_PROMPT_VERSION_V2 if expected_pv_perturb == PERTURB_PROMPT_VERSION_V2
        else PERTURB_VERIFY_PROMPT_VERSION
    )
    allowed_pv_perturb = (PERTURB_PROMPT_VERSION_V1, PERTURB_PROMPT_VERSION_V2)
    if new_llm_schema:
        if pv_perturb != expected_pv_perturb:
            errors.append(
                f"manifest prompt_versions.perturb {pv_perturb!r} != {expected_pv_perturb!r} "
                f"(config.llm_perturbation.prompt_version={llm_prompt_version_id!r})"
            )
    elif pv_perturb and pv_perturb not in allowed_pv_perturb:
        errors.append(
            f"manifest prompt_versions.perturb {pv_perturb!r} not in allowed {sorted(allowed_pv_perturb)}"
        )
    if llm_verify_explicit:
        if pv_perturb_verify != expected_pv_perturb_verify:
            errors.append(
                f"manifest prompt_versions.perturb_verify {pv_perturb_verify!r} != "
                f"{expected_pv_perturb_verify!r}"
            )
    elif pv_perturb_verify and pv_perturb_verify != verify_prompt_version_for(pv_perturb or expected_pv_perturb):
        errors.append(
            f"manifest prompt_versions.perturb_verify {pv_perturb_verify!r} != "
            f"{verify_prompt_version_for(pv_perturb or expected_pv_perturb)!r}"
        )
    if pv_perturb == PERTURB_PROMPT_VERSION_V2 and pv_perturb_verify not in (
        "", PERTURB_VERIFY_PROMPT_VERSION_V2
    ):
        errors.append(
            "manifest prompt_versions: perturb-v2-severe requires perturb_verify='perturb-verify-v2'"
        )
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
    for fname, info in sorted(files_info.items()):
        if fname in JSONL_FILES:
            continue
        p = dataset_dir / fname
        if not p.exists():
            errors.append(f"manifest.files entry {fname!r} file missing")
            continue
        if info.get("sha256") != hashlib.sha256(p.read_bytes()).hexdigest():
            errors.append(f"manifest sha256 mismatch for {fname}")
        n_rows = sum(1 for _ in p.open(encoding="utf-8"))
        if info.get("rows") != n_rows:
            errors.append(f"manifest rows mismatch for {fname}")
        if info.get("bytes") != p.stat().st_size:
            errors.append(f"manifest bytes mismatch for {fname}")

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
    _better_rows_raw_v = [r for r in rows if r.get("candidate_kind") == "better"]
    _human_rows_raw_v = [r for r in rows if r.get("candidate_kind") == "human"]
    _human_text_by_doc_v = {
        str(r.get("doc_id")): r.get("candidate_text")
        for r in _human_rows_raw_v if isinstance(r.get("candidate_text"), str)
    }
    noop_marker_present = any("no_op_better" in r for r in _better_rows_raw_v)
    noop_policy_dataset = noop_policy_true or noop_marker_present
    _ineligible_better_ids: set[str] = set()
    if noop_policy_dataset:
        for r in _better_rows_raw_v:
            rid_b = str(r.get("record_id"))
            if not is_eligible_better_row(
                r, human_text=_human_text_by_doc_v.get(str(r.get("doc_id")))
            ):
                _ineligible_better_ids.add(rid_b)
    # Eligible LLM base rows per config (`llm_perturbation.base_tier`; legacy = non-English human+better).
    _human_rows_llm = [r for r in rows if r.get("candidate_kind") == "human"]
    _better_rows_llm = [
        r for r in rows
        if r.get("candidate_kind") == "better"
        and (not noop_policy_dataset or str(r.get("record_id")) not in _ineligible_better_ids)
    ]
    _better_by_doc_llm = {str(r.get("doc_id")): r for r in _better_rows_llm}
    if llm_legacy_eligibility:
        eligible_bases_llm = [
            r for r in rows if r.get("candidate_kind") in ("human", "better") and r.get("lang") != "en"
        ]
    elif llm_base_tier == "human":
        eligible_bases_llm = list(_human_rows_llm)
    elif llm_base_tier == "both":
        eligible_bases_llm = [*_human_rows_llm, *_better_rows_llm]
    else:
        eligible_bases_llm = [_better_by_doc_llm.get(str(h.get("doc_id")), h) for h in _human_rows_llm]
    llm_base_ids = [str(r.get("record_id")) for r in eligible_bases_llm]
    # A document can have multiple eligible bases (base_tier="both": human + better), so keep all
    # allowed base rows per document rather than collapsing to one.
    expected_llm_bases_by_doc: dict[str, list[dict[str, Any]]] = {}
    for _b in eligible_bases_llm:
        expected_llm_bases_by_doc.setdefault(str(_b.get("doc_id")), []).append(_b)
    expected_llm_base_ids_by_doc = {
        did: {str(b.get("record_id")) for b in bases}
        for did, bases in expected_llm_bases_by_doc.items()
    }
    # Eligible RTT base rows per rtt_perturbation.base_tier (better/human/both; all languages incl. English).
    _better_by_doc_rtt = {str(r.get("doc_id")): r for r in _better_rows_llm}
    if rtt_base_tier == "human":
        eligible_bases_rtt = list(_human_rows_llm)
    elif rtt_base_tier == "both":
        eligible_bases_rtt = [*_human_rows_llm, *_better_rows_llm]
    else:
        eligible_bases_rtt = [
            _better_by_doc_rtt.get(str(h.get("doc_id")), h) for h in _human_rows_llm
        ]
    expected_rtt_bases_by_doc: dict[str, list[dict[str, Any]]] = {}
    for _b in eligible_bases_rtt:
        expected_rtt_bases_by_doc.setdefault(str(_b.get("doc_id")), []).append(_b)
    expected_rtt_base_ids_by_doc = {
        did: {str(b.get("record_id")) for b in bases}
        for did, bases in expected_rtt_bases_by_doc.items()
    }
    rtt_plan_cfg = rtt_norm_cfg if isinstance(rtt_norm_cfg, dict) else rcfg
    expected_selection_plans: dict[tuple[str, int], dict[str, Any]] = {}
    if rtt_selection_cfg is not None and isinstance(rtt_plan_cfg, dict):
        base_rows_for_sel = [
            r for r in rows
            if r.get("candidate_kind") == "human"
            or (
                r.get("candidate_kind") == "better"
                and (not noop_policy_dataset or str(r.get("record_id")) not in _ineligible_better_ids)
            )
        ]
        for _dp in _eligible_rtt_bases(base_rows_for_sel, rtt_base_tier):
            _did_s = str(_dp["doc_id"])
            _bases_s = list(_dp["bases"])
            _bids_s = [str(b.get("record_id")) for b in _bases_s]
            _btexts_s = {str(b.get("record_id")): str(b.get("candidate_text")) for b in _bases_s}
            try:
                _plans_s = compute_document_selection_plans(
                    rtt_plan_cfg, _did_s, _btexts_s, _bids_s,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"manifest config.rtt_perturbation.selection invalid for doc {_did_s}: {exc}")
                continue
            for _pidx, _pobj in _plans_s.items():
                expected_selection_plans[(_did_s, int(_pidx))] = _pobj
    for i, r in enumerate(rows):
        rid = r.get("record_id", f"row[{i}]")
        if rid in row_by_id:
            errors.append(f"duplicate record_id: {rid!r}")
        row_by_id[str(rid)] = r
        aid, lg, kind = r.get("anchor_id"), r.get("lang"), r.get("candidate_kind")
        prov_marker = r.get("provenance")
        if isinstance(prov_marker, dict) and "ne_swap_policy" in prov_marker and kind != "perturbed":
            errors.append(
                f"{rid}: provenance.ne_swap_policy marker is only allowed on deterministic ne_swap rows"
            )
        if isinstance(prov_marker, dict) and "text_policy" in prov_marker and kind != "perturbed":
            errors.append(
                f"{rid}: provenance.text_policy marker is only allowed on deterministic rows"
            )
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
        if grouped_schema or "group" in r or "negative_family" in r:
            expected_group = CANDIDATE_GROUP_BY_KIND.get(str(kind))
            if expected_group is None:
                errors.append(f"{rid}: candidate_kind {kind!r} has no canonical group mapping")
            else:
                if r.get("group") != expected_group:
                    errors.append(
                        f"{rid}: group {r.get('group')!r} != expected {expected_group!r} for candidate_kind {kind!r}"
                    )
                if expected_group in NEGATIVE_FAMILY_BY_GROUP:
                    exp_family = NEGATIVE_FAMILY_BY_GROUP[expected_group]
                    if r.get("negative_family") != exp_family:
                        errors.append(
                            f"{rid}: negative_family {r.get('negative_family')!r} != expected {exp_family!r} "
                            f"for group {expected_group!r}"
                        )
                elif r.get("negative_family") is not None:
                    errors.append(f"{rid}: positive row must not carry negative_family {r.get('negative_family')!r}")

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
            if "no_op_better" in r and not isinstance(r.get("no_op_better"), bool):
                errors.append(
                    f"{rid}: better row no_op_better must be boolean, got {r.get('no_op_better')!r}"
                )
            if noop_policy_dataset:
                if "no_op_better" not in r:
                    errors.append(
                        f"{rid}: better row missing boolean no_op_better marker "
                        "(no-op BETTER exclusion policy active)"
                    )
                if str(rid) in _ineligible_better_ids:
                    errors.append(
                        f"{rid}: ineligible/no-op better row "
                        "(no_op_better=true, empty/no-op edits, n_edits==0, or candidate_text == human/"
                        "default/base text; no-op BETTER exclusion policy)"
                    )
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
            row_strength_tier = r.get("perturbation_tier")
            row_tier_def: dict[str, Any] | None = None
            if complexity not in ("single", "multi"):
                errors.append(f"{rid}: perturbed complexity must be 'single' or 'multi', got {complexity!r}")
                continue
            if m_strength_mode:
                if not isinstance(row_strength_tier, str) or row_strength_tier not in (m_strength_cfg or {}):
                    errors.append(
                        f"{rid}: perturbed row missing/invalid perturbation_tier {row_strength_tier!r} "
                        f"(allowed: {sorted((m_strength_cfg or {}).keys())})"
                    )
                else:
                    row_tier_def = (m_strength_cfg or {}).get(row_strength_tier)
            elif row_strength_tier is not None:
                errors.append(
                    f"{rid}: perturbed row carries perturbation_tier {row_strength_tier!r} but "
                    "multi_perturbation.strength_tiers is not configured"
                )
            if not isinstance(ops_field, list) or not ops_field or any(not isinstance(o, str) or o not in PERTURBATIONS for o in ops_field):
                errors.append(f"{rid}: perturbed perturbation_ops invalid: {ops_field!r}")
                continue
            if len(set(ops_field)) != len(ops_field):
                errors.append(f"{rid}: perturbation_ops contains duplicates: {ops_field!r}")
            if "untranslated_insert" in ops_field:
                errors.append(f"{rid}: untranslated_insert is not allowed in the triplet negative pool")
                continue
            row_prov_raw = r.get("provenance")
            if row_prov_raw is not None and not isinstance(row_prov_raw, dict):
                errors.append(f"{rid}: perturbed provenance must be an object")
                row_prov = {}
            else:
                row_prov = row_prov_raw if isinstance(row_prov_raw, dict) else {}
            row_marker = row_prov.get("ne_swap_policy")
            row_has_ne = "ne_swap" in ops_field
            if "ne_swap_policy" in row_prov and row_marker != "strict_v1":
                errors.append(
                    f"{rid}: perturbed provenance.ne_swap_policy invalid: {row_marker!r} "
                    "(only 'strict_v1' allowed)"
                )
            if row_marker is not None and not row_has_ne:
                errors.append(
                    f"{rid}: perturbed provenance.ne_swap_policy marker present on row without ne_swap "
                    f"(ops={ops_field!r})"
                )
            if ne_swap_policy_configured and row_has_ne and row_marker != "strict_v1":
                errors.append(
                    f"{rid}: row contains ne_swap but provenance.ne_swap_policy != 'strict_v1' "
                    "(required by config multi_perturbation.ne_swap_policy)"
                )
            strict_ne_row = row_has_ne and (ne_swap_policy_configured or row_marker == "strict_v1")
            row_text_marker = row_prov.get("text_policy")
            if "text_policy" in row_prov and row_text_marker != TEXT_STRICT_POLICY:
                errors.append(
                    f"{rid}: perturbed provenance.text_policy invalid: {row_text_marker!r} "
                    "(only 'strict_v1' allowed)"
                )
            if text_policy_configured and row_text_marker != TEXT_STRICT_POLICY:
                errors.append(
                    f"{rid}: deterministic row missing provenance.text_policy='strict_v1' "
                    "(required by config multi_perturbation.text_policy)"
                )
            strict_text_row = bool(
                text_policy_configured or row_text_marker == TEXT_STRICT_POLICY
            )
            k = len(ops_field)
            if not isinstance(n_inj, int) or isinstance(n_inj, bool) or n_inj != k:
                errors.append(f"{rid}: n_injected_errors {n_inj!r} != len(perturbation_ops) {k}")
            if row_tier_def is not None and isinstance(row_strength_tier, str):
                tlo, thi = int(row_tier_def["errors"][0]), int(row_tier_def["errors"][1])
                if not (tlo <= k <= thi):
                    errors.append(
                        f"{rid}: perturbed row n={k} outside strength tier {row_strength_tier!r} "
                        f"errors range [{tlo}, {thi}]"
                    )
                ttargets = _allocate_strength_count(int(row_tier_def["count"]), tlo, thi)
                if ttargets.get(k, 0) == 0:
                    errors.append(
                        f"{rid}: perturbed row n={k} for strength tier {row_strength_tier!r} has requested 0 "
                        "rows in the deterministic allocation"
                    )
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
                if counts_mode or m_strength_mode:
                    if k < 2:
                        errors.append(f"{rid}: multi row must have at least 2 injected errors, got {k}")
                    if counts_mode and counts_valid is not None:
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
            if str(base_rid) in _ineligible_better_ids:
                errors.append(f"{rid}: perturbed negative row references ineligible/no-op better base {base_rid!r}")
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
                if strict_ne_row and eop == "ne_swap":
                    errors.extend(_check_ne_swap_strict(rid, perr, text))
            if strict_text_row:
                errors.extend(_check_text_policy_strict(rid, base_text, text, errs, ops_field))
            if complexity == "single" and len(errs) == 1 and isinstance(errs[0], dict):
                e = errs[0]
                s, en = e.get("span_start"), e.get("span_end")
                if isinstance(s, int) and isinstance(en, int) and 0 <= s <= en <= len(text) and base_text:
                    for prob in _check_perturbation_replay(str(op), base_text, text, s, en, e):
                        errors.append(f"{rid}: {prob}")
            if complexity == "multi":
                errors.extend(_check_no_overlap(rid, [e for e in errs if isinstance(e, dict)]))
            if m_strength_mode:
                prov_det = r.get("provenance") or {}
                if not isinstance(prov_det, dict):
                    errors.append(f"{rid}: perturbed provenance must be an object")
                    prov_det = {}
                if prov_det.get("selection") != "strength_tiers":
                    errors.append(
                        f"{rid}: strength-tier row provenance.selection {prov_det.get('selection')!r} "
                        "must be 'strength_tiers'"
                    )
                if prov_det.get("perturbation_tier") != row_strength_tier:
                    errors.append(
                        f"{rid}: provenance.perturbation_tier {prov_det.get('perturbation_tier')!r} "
                        f"!= row perturbation_tier {row_strength_tier!r}"
                    )
                if row_tier_def is not None:
                    if prov_det.get("tier_errors_range") != list(row_tier_def["errors"]):
                        errors.append(
                            f"{rid}: provenance.tier_errors_range {prov_det.get('tier_errors_range')!r} "
                            f"!= tier errors {row_tier_def['errors']!r}"
                        )
                    if prov_det.get("distinct_sentences") != bool(row_tier_def["distinct_sentences"]):
                        errors.append(
                            f"{rid}: provenance.distinct_sentences {prov_det.get('distinct_sentences')!r} "
                            f"!= tier {row_tier_def['distinct_sentences']!r}"
                        )
                    if row_tier_def["distinct_sentences"] and not _errors_distinct_sentences_v(
                        text, [e for e in errs if isinstance(e, dict)]
                    ):
                        errors.append(
                            f"{rid}: strength tier {row_strength_tier!r} distinct_sentences=true violation: "
                            "gold errors do not map to distinct final-candidate sentences"
                        )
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
        elif kind == "llm_perturbed":
            tier = r.get("base_tier")
            op_label = r.get("perturbation")
            if not new_llm_schema:
                errors.append(f"{rid}: llm_perturbed row present but manifest config has no llm_perturbation block")
            if tier not in ("human", "better"):
                errors.append(f"{rid}: llm_perturbed base_tier invalid: {tier!r}")
                continue
            if lg == "en" and tier == "better":
                errors.append(f"{rid}: better-base LLM negative row must NOT exist for English")
            if not llm_legacy_eligibility:
                _doc_id_llm = str(r.get("doc_id"))
                _allowed_llm = expected_llm_bases_by_doc.get(_doc_id_llm)
                if not _allowed_llm:
                    errors.append(
                        f"{rid}: llm_perturbed row has no eligible base under "
                        f"llm_perturbation.base_tier={llm_base_tier!r}"
                    )
                else:
                    _allowed_ids = expected_llm_base_ids_by_doc.get(_doc_id_llm, set())
                    _allowed_tiers = {str(b.get("base_tier")) for b in _allowed_llm}
                    if r.get("base_record_id") not in _allowed_ids or tier not in _allowed_tiers:
                        _allowed_desc = sorted(
                            f"{b.get('base_tier')}/{b.get('record_id')}" for b in _allowed_llm
                        )
                        errors.append(
                            f"{rid}: llm_perturbed base_tier {tier!r}/base {r.get('base_record_id')!r} ineligible under "
                            f"llm_perturbation.base_tier={llm_base_tier!r}; allowed for doc {_doc_id_llm}: "
                            f"{_allowed_desc}"
                        )
            if cfg.get("no_llm"):
                errors.append(f"{rid}: llm_perturbed row present in a --no-llm build")
            if not llm_enabled:
                errors.append(f"{rid}: llm_perturbed row present but llm_perturbation.enabled is false")
            if status != "llm_generated_pending_audit":
                errors.append(f"{rid}: llm_perturbed label_status must be 'llm_generated_pending_audit', got {status!r}")
            if r.get("role") != "perturbed":
                errors.append(f"{rid}: llm_perturbed role must be 'perturbed'")
            ops_field = r.get("perturbation_ops")
            n_inj = r.get("n_injected_errors")
            complexity = r.get("complexity")
            row_llm_tier = r.get("perturbation_tier")
            llm_tier_def: dict[str, Any] | None = None
            if llm_strength_mode:
                if not isinstance(row_llm_tier, str) or row_llm_tier not in (llm_strength_cfg or {}):
                    errors.append(
                        f"{rid}: llm_perturbed row missing/invalid perturbation_tier {row_llm_tier!r} "
                        f"(allowed: {sorted((llm_strength_cfg or {}).keys())})"
                    )
                else:
                    llm_tier_def = (llm_strength_cfg or {}).get(row_llm_tier)
            elif row_llm_tier is not None:
                errors.append(
                    f"{rid}: llm_perturbed row carries perturbation_tier {row_llm_tier!r} but "
                    "llm_perturbation.strength_tiers is not configured"
                )
            raw_ops: list[str] = []
            if not isinstance(ops_field, list) or not ops_field:
                errors.append(f"{rid}: llm_perturbed perturbation_ops invalid: {ops_field!r}")
                continue
            ops_ok = True
            for o in ops_field:
                if not isinstance(o, str) or not o.startswith("llm_") or o[4:] not in LLM_OPS:
                    errors.append(f"{rid}: llm_perturbed perturbation_ops has invalid full op id {o!r}")
                    ops_ok = False
                else:
                    raw_ops.append(o[4:])
            if not ops_ok:
                continue
            if len(set(ops_field)) != len(ops_field) or len(set(raw_ops)) != len(raw_ops):
                errors.append(f"{rid}: llm_perturbed perturbation_ops contains duplicates/op repetition: {ops_field!r}")
                continue
            k = len(raw_ops)
            if not isinstance(n_inj, int) or isinstance(n_inj, bool) or n_inj != k:
                errors.append(f"{rid}: llm_perturbed n_injected_errors {n_inj!r} != len(perturbation_ops) {k}")
            exp_complexity = "single" if k == 1 else "multi"
            if complexity != exp_complexity:
                errors.append(f"{rid}: llm_perturbed complexity must be {exp_complexity!r} for {k} ops, got {complexity!r}")
            if llm_ops_cfg:
                bad_ops = [o for o in raw_ops if o not in llm_ops_cfg]
                if bad_ops:
                    errors.append(f"{rid}: llm_perturbed ops not in configured llm_perturbation.ops: {bad_ops}")
                else:
                    idxs = [llm_ops_cfg.index(o) for o in raw_ops]
                    if idxs != sorted(idxs) or len(set(idxs)) != len(idxs):
                        errors.append(f"{rid}: llm_perturbed perturbation_ops are not in canonical llm_perturbation.ops order")
            if llm_counts_valid is not None:
                ckey = str(k)
                if ckey not in llm_counts_valid:
                    errors.append(f"{rid}: llm_perturbed error count {k} is not configured in llm_perturbation.counts")
                elif llm_counts_valid[ckey] != "all" and int(llm_counts_valid[ckey]) == 0:
                    errors.append(f"{rid}: llm_perturbed error count {k} present but llm_perturbation.counts[{ckey!r}] == 0")
            if llm_tier_def is not None and isinstance(row_llm_tier, str):
                tlo, thi = int(llm_tier_def["edits"][0]), int(llm_tier_def["edits"][1])
                if not (tlo <= k <= thi):
                    errors.append(
                        f"{rid}: llm_perturbed row n={k} outside strength tier {row_llm_tier!r} "
                        f"edits range [{tlo}, {thi}]"
                    )
                ttargets = _allocate_strength_count(int(llm_tier_def["count"]), tlo, thi)
                if ttargets.get(k, 0) == 0:
                    errors.append(
                        f"{rid}: llm_perturbed row n={k} for strength tier {row_llm_tier!r} has requested 0 "
                        "rows in the deterministic allocation"
                    )
            if k == 1:
                if op_label != ops_field[0]:
                    errors.append(f"{rid}: single llm_perturbed perturbation must equal perturbation_ops[0]")
                expected_rid = f"{aid}:{lg}:{tier}:{ops_field[0]}"
                if rid != expected_rid:
                    errors.append(f"{rid}: single llm_perturbed record_id must be {expected_rid!r}")
            else:
                if op_label != "+".join(ops_field):
                    errors.append(f"{rid}: multi llm_perturbed perturbation must equal '+'.join(perturbation_ops)")
                prefix = f"{aid}:{lg}:{tier}:llm_multi_"
                if not str(rid).startswith(prefix):
                    errors.append(f"{rid}: multi llm_perturbed record_id must start with {prefix!r}")
                else:
                    suffix = str(rid)[len(prefix):]
                    seq, _, rest = suffix.partition("_")
                    if not seq.isdigit() or int(seq) < 1 or rest != "+".join(ops_field):
                        errors.append(
                            f"{rid}: multi llm_perturbed record_id suffix must be 'llm_multi_<seq>_<ops>' with ops "
                            f"{('+'.join(ops_field))!r}"
                        )
            # base row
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
            if str(base_rid) in _ineligible_better_ids:
                errors.append(f"{rid}: llm_perturbed negative row references ineligible/no-op better base {base_rid!r}")
            if not isinstance(base_text, str) or not base_text:
                errors.append(f"{rid}: base_text missing")
                base_text = ""
            # errors: requested LLM labels, exact spans, non-overlap, scores
            if len(errs) != k:
                errors.append(f"{rid}: llm_perturbed row expected {k} errors (len(perturbation_ops)), got {len(errs)}")
            err_perts = [e.get("perturbation") if isinstance(e, dict) else None for e in errs]
            if err_perts != ops_field:
                errors.append(f"{rid}: llm_perturbed error perturbations do not match perturbation_ops order/list")
            for i, perr in enumerate(errs):
                if not isinstance(perr, dict):
                    errors.append(f"{rid}: LLM error is not an object")
                    continue
                raw_op = raw_ops[i] if i < len(raw_ops) else (str(perr.get("perturbation") or "")[4:])
                errors.extend(_check_llm_error_semantics(rid, raw_op, text, perr))
            errors.extend(_check_no_overlap(rid, [e for e in errs if isinstance(e, dict)]))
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
            for prob in _check_llm_row_replay(
                rid, base_text, text, r, errs, raw_ops, pv_perturb,
                llm_verify=llm_verify, verify_explicit=llm_verify_explicit,
                pv_perturb_verify=pv_perturb_verify,
            ):
                errors.append(prob if prob.startswith(rid) else f"{rid}: {prob}")
            if llm_strength_mode:
                prov_llm = r.get("provenance") or {}
                if not isinstance(prov_llm, dict):
                    errors.append(f"{rid}: llm_perturbed provenance must be an object")
                    prov_llm = {}
                if prov_llm.get("selection") != "strength_tiers":
                    errors.append(
                        f"{rid}: strength-tier llm_perturbed provenance.selection "
                        f"{prov_llm.get('selection')!r} must be 'strength_tiers'"
                    )
                if prov_llm.get("perturbation_tier") != row_llm_tier:
                    errors.append(
                        f"{rid}: llm_perturbed provenance.perturbation_tier "
                        f"{prov_llm.get('perturbation_tier')!r} != row perturbation_tier {row_llm_tier!r}"
                    )
        elif kind == "rtt_perturbed":
            if not rtt_cfg_present:
                errors.append(f"{rid}: rtt_perturbed row present but manifest config has no rtt_perturbation block")
            if not rtt_enabled:
                errors.append(f"{rid}: rtt_perturbed row present but rtt_perturbation.enabled is false")
            if status != "rtt_generated_pending_audit":
                errors.append(f"{rid}: rtt_perturbed label_status must be 'rtt_generated_pending_audit', got {status!r}")
            if r.get("role") != "perturbed":
                errors.append(f"{rid}: rtt_perturbed role must be 'perturbed'")
            if errs:
                errors.append(f"{rid}: rtt_perturbed annotations.errors must be [] (no typed MQM gold errors)")
            if ann.get("scores") is not None:
                errors.append(f"{rid}: rtt_perturbed annotations.scores must be null (no typed MQM gold scores)")
            for forbidden in ("gold_negative", "gold_positive", "gold_scores"):
                if forbidden in r or forbidden in ann:
                    errors.append(f"{rid}: rtt_perturbed row must not contain {forbidden}")
            if r.get("group") is not None and r.get("group") != "negative_rtt":
                errors.append(f"{rid}: rtt_perturbed group must be 'negative_rtt'")
            if r.get("negative_family") is not None and r.get("negative_family") != "rtt":
                errors.append(f"{rid}: rtt_perturbed negative_family must be 'rtt'")
            tier = r.get("base_tier")
            if tier not in ("human", "better"):
                errors.append(f"{rid}: rtt_perturbed base_tier invalid: {tier!r}")
                continue
            if lg == "en" and tier == "better":
                errors.append(f"{rid}: better-base RTT negative row must NOT exist for English")
            _doc_id_rtt = str(r.get("doc_id"))
            _allowed_rtt = expected_rtt_bases_by_doc.get(_doc_id_rtt)
            if not _allowed_rtt:
                errors.append(
                    f"{rid}: rtt_perturbed row has no eligible base under rtt_perturbation.base_tier={rtt_base_tier!r}"
                )
            else:
                _allowed_rtt_ids = expected_rtt_base_ids_by_doc.get(_doc_id_rtt, set())
                _allowed_rtt_tiers = {str(b.get("base_tier")) for b in _allowed_rtt}
                if r.get("base_record_id") not in _allowed_rtt_ids or tier not in _allowed_rtt_tiers:
                    _allowed_rtt_desc = sorted(
                        f"{b.get('base_tier')}/{b.get('record_id')}" for b in _allowed_rtt
                    )
                    errors.append(
                        f"{rid}: rtt_perturbed base_tier {tier!r}/base {r.get('base_record_id')!r} ineligible under "
                        f"rtt_perturbation.base_tier={rtt_base_tier!r}; allowed for doc {_doc_id_rtt}: "
                        f"{_allowed_rtt_desc}"
                    )
            if r.get("complexity") != "rtt":
                errors.append(f"{rid}: rtt_perturbed complexity must be 'rtt', got {r.get('complexity')!r}")
            if r.get("n_injected_errors") is not None:
                errors.append(f"{rid}: rtt_perturbed n_injected_errors must be null (no typed error count)")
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
            if str(base_rid) in _ineligible_better_ids:
                errors.append(f"{rid}: rtt_perturbed negative row references ineligible/no-op better base {base_rid!r}")
            if not isinstance(base_text, str) or not base_text:
                errors.append(f"{rid}: base_text missing")
                base_text = ""
            rtt_blk = ann.get("rtt")
            if not isinstance(rtt_blk, dict):
                errors.append(f"{rid}: rtt_perturbed annotations.rtt missing/invalid")
                rtt_blk = {}
            if rtt_selection_cfg is not None:
                _check_rtt_selection_row(
                    rid, r, rtt_blk, base_text,
                    lang=str(lg), base_rid=base_rid, rtt_selection_cfg=rtt_selection_cfg,
                    rtt_types_cfg=rtt_types_cfg, rtt_max_attempts=rtt_max_attempts,
                    rtt_min_lev=rtt_min_lev, rtt_max_lev=rtt_max_lev,
                    rtt_min_wl=rtt_min_wl, rtt_max_wl=rtt_max_wl,
                    exp_plan=expected_selection_plans.get(
                        (str(r.get("doc_id")), int(rtt_blk.get("plan_index")))
                        if isinstance(rtt_blk.get("plan_index"), int)
                        and not isinstance(rtt_blk.get("plan_index"), bool) else (str(r.get("doc_id")), -1),
                    ),
                    errors=errors,
                )
                continue
            if any(k in rtt_blk for k in ("segments", "selection_plan_id", "density_tier")):
                errors.append(
                    f"{rid}: RTT selection metadata present but manifest config has no rtt_perturbation.selection"
                )
            src_sent = rtt_blk.get("source_sentence")
            pivot_text = rtt_blk.get("pivot_text")
            back = rtt_blk.get("back_translated_sentence")
            pivot = rtt_blk.get("pivot")
            seg_s, seg_e = rtt_blk.get("segment_start"), rtt_blk.get("segment_end")
            rtt_type_v = rtt_blk.get("rtt_type")
            rtt_hops_v = rtt_blk.get("hops")
            pivot_chain_v = rtt_blk.get("pivot_chain")
            hop_dirs_v = rtt_blk.get("hop_directions")
            hop_outputs_v = rtt_blk.get("hop_outputs")
            row_typed = any(
                k in rtt_blk for k in ("rtt_type", "hops", "pivot_chain", "hop_directions", "hop_outputs")
            )
            if rtt_typed_cfg and not row_typed:
                errors.append(
                    f"{rid}: typed RTT config requires row metadata rtt_type/hops/pivot_chain/hop_directions/hop_outputs"
                )
            if not isinstance(src_sent, str) or not src_sent or "\n" in src_sent or "\r" in src_sent:
                errors.append(f"{rid}: RTT source_sentence missing/invalid")
                src_sent = ""
            if not isinstance(pivot_text, str) or not pivot_text or "\n" in pivot_text or "\r" in pivot_text:
                errors.append(f"{rid}: RTT pivot_text missing/invalid")
            if not isinstance(back, str) or not back or "\n" in back or "\r" in back:
                errors.append(f"{rid}: RTT back_translated_sentence missing/invalid")
                back = ""
            exp_dirs: list[str] | None = None
            if row_typed:
                if not isinstance(rtt_type_v, str) or rtt_type_v not in RTT_TYPES:
                    errors.append(f"{rid}: RTT rtt_type {rtt_type_v!r} invalid (allowed: {list(RTT_TYPES)})")
                    typed_entries = []
                else:
                    typed_entries = [
                        e for e in rtt_types_cfg.values()
                        if isinstance(e, dict) and e.get("type") == rtt_type_v and e.get("enabled", True)
                    ]
                    if not typed_entries:
                        errors.append(f"{rid}: RTT rtt_type {rtt_type_v!r} has no configured typed entry")
                allowed_typed_pivots: list[str] = []
                for e in typed_entries:
                    for p in e.get("pivots") or []:
                        if p not in allowed_typed_pivots:
                            allowed_typed_pivots.append(p)
                allowed_hops = RTT_ALLOWED_HOPS.get(str(rtt_type_v), ())
                hops_ok = isinstance(rtt_hops_v, int) and not isinstance(rtt_hops_v, bool) and rtt_hops_v in allowed_hops
                if not hops_ok:
                    errors.append(
                        f"{rid}: RTT hops {rtt_hops_v!r} invalid for rtt_type {rtt_type_v!r}; allowed: {list(allowed_hops)}"
                    )
                if not isinstance(pivot_chain_v, list):
                    errors.append(f"{rid}: RTT pivot_chain must be a list")
                    pivot_chain_v = []
                if hops_ok and len(pivot_chain_v) != int(rtt_hops_v):
                    errors.append(
                        f"{rid}: RTT pivot_chain length {len(pivot_chain_v)} != hops {rtt_hops_v}"
                    )
                chain_ok = True
                for p in pivot_chain_v:
                    if not isinstance(p, str) or not p:
                        errors.append(f"{rid}: RTT pivot_chain entry {p!r} invalid")
                        chain_ok = False
                    elif p == lg:
                        errors.append(f"{rid}: RTT pivot_chain contains target language {lg!r}")
                        chain_ok = False
                    elif p not in allowed_typed_pivots:
                        errors.append(
                            f"{rid}: RTT pivot_chain pivot {p!r} not in configured pivots for {rtt_type_v!r}: "
                            f"{allowed_typed_pivots}"
                        )
                        chain_ok = False
                if len(set(p for p in pivot_chain_v if isinstance(p, str))) != len(pivot_chain_v):
                    errors.append(f"{rid}: RTT pivot_chain pivots must be distinct")
                    chain_ok = False
                if chain_ok and pivot_chain_v:
                    if pivot != pivot_chain_v[0]:
                        errors.append(
                            f"{rid}: RTT pivot {pivot!r} != pivot_chain[0] {pivot_chain_v[0]!r}"
                        )
                    exp_dirs = (
                        [f"{lg}->{pivot_chain_v[0]}"]
                        + [f"{pivot_chain_v[k]}->{pivot_chain_v[k + 1]}" for k in range(len(pivot_chain_v) - 1)]
                        + [f"{pivot_chain_v[-1]}->{lg}"]
                    )
                    if hop_dirs_v != exp_dirs:
                        errors.append(
                            f"{rid}: RTT hop_directions {hop_dirs_v!r} != expected {exp_dirs!r}"
                        )
                    if not isinstance(hop_outputs_v, list) or len(hop_outputs_v) != len(exp_dirs):
                        errors.append(
                            f"{rid}: RTT hop_outputs must be a list of length {len(exp_dirs)}"
                        )
                    else:
                        if any(
                            not isinstance(x, str) or not x or "\n" in x or "\r" in x
                            for x in hop_outputs_v
                        ):
                            errors.append(f"{rid}: RTT hop_outputs entries must be non-empty single-line strings")
                        else:
                            if hop_outputs_v[0] != pivot_text:
                                errors.append(f"{rid}: RTT pivot_text != hop_outputs[0]")
                            if hop_outputs_v[-1] != back:
                                errors.append(f"{rid}: RTT back_translated_sentence != hop_outputs[-1]")
                # Extended metadata is rejected on legacy (non-typed) configs.
                if not rtt_typed_cfg:
                    errors.append(f"{rid}: RTT row carries typed metadata but config has no rtt_perturbation.types")
            else:
                if not isinstance(pivot, str) or pivot not in rtt_pivots or pivot == lg:
                    errors.append(f"{rid}: RTT pivot {pivot!r} invalid or not in configured rtt_perturbation.pivots")
            if rtt_blk.get("provider") != "argos":
                errors.append(f"{rid}: RTT provider must be 'argos'")
            rtt_models = rtt_blk.get("models")
            if not isinstance(rtt_models, dict):
                errors.append(f"{rid}: RTT models must be an object")
            elif row_typed:
                if exp_dirs is not None:
                    if set(rtt_models) != set(exp_dirs):
                        errors.append(
                            f"{rid}: RTT models keys {sorted(rtt_models)} != hop_directions {sorted(exp_dirs)}"
                        )
                    for dir_key in exp_dirs:
                        if not isinstance(rtt_models.get(dir_key), str) or not rtt_models.get(dir_key):
                            errors.append(f"{rid}: RTT models missing version for {dir_key!r}")
            elif isinstance(pivot, str) and pivot:
                for dir_key in (f"{lg}->{pivot}", f"{pivot}->{lg}"):
                    if not isinstance(rtt_models.get(dir_key), str) or not rtt_models.get(dir_key):
                        errors.append(f"{rid}: RTT models missing version for {dir_key!r}")
            exp_pert = f"rtt_{pivot}" if isinstance(pivot, str) else None
            if r.get("perturbation") != exp_pert:
                errors.append(f"{rid}: rtt_perturbed perturbation {r.get('perturbation')!r} != {exp_pert!r}")
            if r.get("perturbation_ops") != [exp_pert]:
                errors.append(f"{rid}: rtt_perturbed perturbation_ops must be [{exp_pert!r}]")
            nrid = str(rid)
            if isinstance(pivot, str) and tier and lang_set:
                prefix = f"{aid}:{lg}:{tier}:rtt_"
                if not nrid.startswith(prefix):
                    errors.append(f"{rid}: rtt_perturbed record_id must start with {prefix!r}")
                else:
                    seq, _, rest = nrid[len(prefix):].partition("_")
                    if not seq.isdigit() or int(seq) < 1 or rest != pivot:
                        errors.append(f"{rid}: rtt_perturbed record_id suffix must be 'rtt_<seq>_<pivot>' with pivot {pivot!r}")
            if not (isinstance(seg_s, int) and not isinstance(seg_s, bool)
                    and isinstance(seg_e, int) and not isinstance(seg_e, bool)
                    and 0 <= seg_s < seg_e <= len(base_text)):
                errors.append(f"{rid}: RTT bad segment_start/segment_end {seg_s}:{seg_e} for base_text len {len(base_text)}")
            else:
                if base_text[seg_s:seg_e] != src_sent:
                    errors.append(f"{rid}: base_text[segment_start:segment_end] != source_sentence")
                exp_cand = base_text[:seg_s] + back + base_text[seg_e:]
                if text != exp_cand:
                    errors.append(
                        f"{rid}: candidate_text != base_text[:segment_start] + back_translated_sentence + base_text[segment_end:]"
                    )
            if src_sent:
                if src_sent == back:
                    errors.append(f"{rid}: RTT back_translated_sentence must differ from source_sentence (no-op)")
                if base_text.count(src_sent) != 1:
                    errors.append(f"{rid}: RTT source_sentence is not unique in base_text")
                if not _is_prose_like(src_sent):
                    errors.append(f"{rid}: RTT source_sentence is not prose-like")
                wc_src = word_count(src_sent)
                if not (10 <= wc_src <= 40):
                    errors.append(f"{rid}: RTT source_sentence word count {wc_src} not in [10, 40]")
                if not any(ch.isalpha() for ch in back):
                    errors.append(f"{rid}: RTT back_translated_sentence has no letters")
                ratio_exp = round(float(llm_levenshtein_ratio(src_sent, back)), 6)
                if rtt_blk.get("levenshtein_ratio") != ratio_exp:
                    errors.append(f"{rid}: RTT levenshtein_ratio {rtt_blk.get('levenshtein_ratio')!r} != recomputed {ratio_exp}")
                if not (rtt_min_lev <= ratio_exp <= rtt_max_lev):
                    errors.append(
                        f"{rid}: RTT levenshtein_ratio {ratio_exp} outside configured [{rtt_min_lev}, {rtt_max_lev}]"
                    )
                sim_exp = round(difflib.SequenceMatcher(None, src_sent, back, autojunk=False).ratio(), 4)
                if rtt_blk.get("similarity") != sim_exp:
                    errors.append(f"{rid}: RTT similarity {rtt_blk.get('similarity')!r} != recomputed {sim_exp}")
                in_w_exp = max(1, int(word_count(src_sent)))
                out_w_exp = max(1, int(word_count(back)))
                wlr_exp = round(out_w_exp / in_w_exp, 6)
                if rtt_blk.get("input_words") != in_w_exp or rtt_blk.get("output_words") != out_w_exp:
                    errors.append(f"{rid}: RTT input_words/output_words != recomputed {in_w_exp}/{out_w_exp}")
                if rtt_blk.get("word_length_ratio") != wlr_exp:
                    errors.append(f"{rid}: RTT word_length_ratio {rtt_blk.get('word_length_ratio')!r} != recomputed {wlr_exp}")
                if not (rtt_min_wl <= wlr_exp <= rtt_max_wl):
                    errors.append(
                        f"{rid}: RTT word_length_ratio {wlr_exp} outside configured [{rtt_min_wl}, {rtt_max_wl}]"
                    )
                if not isinstance(rtt_blk.get("attempt"), int) or isinstance(rtt_blk.get("attempt"), bool) or rtt_blk.get("attempt") < 0:
                    errors.append(f"{rid}: RTT attempt must be a non-negative integer")
                prov_rtt = r.get("provenance") or {}
                if prov_rtt.get("generator") != "rtt" or prov_rtt.get("provider") != "argos":
                    errors.append(f"{rid}: RTT provenance generator/provider must be 'rtt'/'argos'")
                if prov_rtt.get("base_record_id") != base_rid:
                    errors.append(f"{rid}: RTT provenance.base_record_id mismatch")
                if prov_rtt.get("models") != rtt_models:
                    errors.append(f"{rid}: RTT provenance.models != annotations.rtt.models")
                if row_typed:
                    for field, exp_val in (
                        ("rtt_type", rtt_type_v), ("hops", rtt_hops_v),
                        ("pivot_chain", pivot_chain_v), ("pivots", pivot_chain_v),
                        ("hop_directions", hop_dirs_v), ("hop_outputs", hop_outputs_v),
                    ):
                        if prov_rtt.get(field) != exp_val:
                            errors.append(
                                f"{rid}: RTT provenance.{field} != annotations.rtt.{field}"
                            )
        else:
            errors.append(f"{rid}: unknown candidate_kind {kind!r}")

    for aid, lg in sorted(expected_human):
        if (aid, lg) not in seen_human:
            errors.append(f"missing human candidate row for {aid}:{lg}")
    # Cross-kind per-base candidate_text uniqueness + op-subset uniqueness (all negative rows).
    seen_base_subsets: dict[tuple[str, tuple[str, ...]], str] = {}
    seen_base_texts: dict[str, dict[str, str]] = {}
    for r in rows:
        kind_r = r.get("candidate_kind")
        if kind_r not in ("perturbed", "llm_perturbed", "rtt_perturbed"):
            continue
        rid = str(r.get("record_id"))
        base_rid = str(r.get("base_record_id"))
        ops_list = [str(o) for o in (r.get("perturbation_ops") or [])]
        if kind_r == "perturbed" and counts_mode:
            subset_key = (base_rid, tuple(sorted(ops_list)))
            prev_rid = seen_base_subsets.get(subset_key)
            if prev_rid is not None:
                errors.append(
                    f"{rid}: duplicate (base, op-subset) combination with {prev_rid} for base {base_rid!r}: {subset_key[1]!r}"
                )
            else:
                seen_base_subsets[subset_key] = rid
        elif kind_r == "llm_perturbed":
            subset_key = (base_rid, tuple(ops_list))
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
    # ---- group fields, per-document group counts, subsets and document_groups ---------------
    has_group_fields = (
        grouped_schema
        or any("group" in r or "negative_family" in r for r in rows)
        or any("negative_group" in t for t in triplets)
        or any("group_counts" in d for d in docs)
    )
    if has_group_fields and not grouped_schema:
        errors.append("manifest.groups missing for grouped candidate/triplet/document schema")
    expected_doc_group_ids: dict[str, dict[str, list[str]]] = {
        str(d.get("doc_id")): {g: [] for g in CANDIDATE_GROUPS} for d in docs
    }
    actual_group_counts = {g: 0 for g in CANDIDATE_GROUPS}
    for r in rows:
        g = r.get("group")
        if g not in CANDIDATE_GROUPS:
            continue
        actual_group_counts[g] += 1
        did = str(r.get("doc_id"))
        if did in expected_doc_group_ids:
            expected_doc_group_ids[did][g].append(str(r.get("record_id")))
    if grouped_schema:
        for d in docs:
            did = str(d.get("doc_id"))
            gc = d.get("group_counts")
            if not isinstance(gc, dict):
                errors.append(f"documents.jsonl doc {did}: group_counts missing/invalid")
                continue
            if set(gc) != set(CANDIDATE_GROUPS):
                errors.append(
                    f"documents.jsonl doc {did}: group_counts keys {sorted(gc)} != canonical {list(CANDIDATE_GROUPS)}"
                )
            exp_gc = {g: len(expected_doc_group_ids.get(did, {}).get(g, [])) for g in CANDIDATE_GROUPS}
            for g in CANDIDATE_GROUPS:
                if gc.get(g) != exp_gc[g]:
                    errors.append(
                        f"documents.jsonl doc {did}: group_counts[{g!r}] {gc.get(g)!r} != actual {exp_gc[g]}"
                    )
            if d.get("lang") == "en" and gc.get("better") != 0:
                errors.append(f"documents.jsonl doc {did}: English doc must have group_counts.better == 0")
        # manifest.groups block
        groups_block = manifest.get("groups")
        if not isinstance(groups_block, dict):
            errors.append("manifest.groups must be an object")
            groups_block = {}
        if groups_block.get("order") != list(CANDIDATE_GROUPS):
            errors.append(f"manifest.groups.order {groups_block.get('order')!r} != {list(CANDIDATE_GROUPS)!r}")
        defs = groups_block.get("definitions")
        if not isinstance(defs, dict) or set(defs) != set(CANDIDATE_GROUPS):
            errors.append("manifest.groups.definitions must define exactly the five canonical groups")
            defs = defs if isinstance(defs, dict) else {}
        else:
            if defs.get("positive", {}).get("candidate_kind") != "human":
                errors.append("manifest.groups.definitions.positive must map candidate_kind 'human'")
            if defs.get("better", {}).get("candidate_kind") != "better":
                errors.append("manifest.groups.definitions.better must map candidate_kind 'better'")
            if "perturbed" not in (defs.get("negative_rule_based", {}).get("candidate_kinds") or []) \
                    or defs.get("negative_rule_based", {}).get("negative_family") != "rule_based":
                errors.append("manifest.groups.definitions.negative_rule_based mapping invalid")
            if "llm_perturbed" not in (defs.get("negative_llm", {}).get("candidate_kinds") or []) \
                    or defs.get("negative_llm", {}).get("negative_family") != "llm":
                errors.append("manifest.groups.definitions.negative_llm mapping invalid")
            nrt = defs.get("negative_rtt") or {}
            if "rtt_perturbed" not in (nrt.get("candidate_kinds") or []) \
                    or nrt.get("negative_family") != "rtt":
                errors.append("manifest.groups.definitions.negative_rtt mapping invalid")
        if groups_block.get("counts") != actual_group_counts:
            errors.append(
                f"manifest.groups.counts {groups_block.get('counts')!r} != actual {actual_group_counts!r}"
            )
        exp_docs_with = {
            g: sum(1 for d in docs if len(expected_doc_group_ids.get(str(d.get("doc_id")), {}).get(g, [])) > 0)
            for g in CANDIDATE_GROUPS
        }
        if groups_block.get("docs_with_items") != exp_docs_with:
            errors.append(
                f"manifest.groups.docs_with_items {groups_block.get('docs_with_items')!r} != actual {exp_docs_with!r}"
            )
        exp_stats = {
            g: _group_count_stats([
                len(expected_doc_group_ids.get(str(d.get("doc_id")), {}).get(g, [])) for d in docs
            ]) for g in CANDIDATE_GROUPS
        }
        if groups_block.get("per_doc_count_stats") != exp_stats:
            errors.append("manifest.groups.per_doc_count_stats != actual per-document group counts")
        exp_subset_files = {
            g: f"subsets/{g}.jsonl" for g in CANDIDATE_GROUPS if actual_group_counts[g] > 0
        }
        if groups_block.get("subset_files") != exp_subset_files:
            errors.append(
                f"manifest.groups.subset_files {groups_block.get('subset_files')!r} != expected {exp_subset_files!r}"
            )
        if groups_block.get("document_groups_file") != DOCUMENT_GROUPS_FILE:
            errors.append(f"manifest.groups.document_groups_file must be {DOCUMENT_GROUPS_FILE!r}")
        exp_empty = [g for g in CANDIDATE_GROUPS if actual_group_counts[g] == 0]
        if "empty_groups" in groups_block and groups_block.get("empty_groups") != exp_empty:
            errors.append("manifest.groups.empty_groups != actual empty groups")
        if "reserved_empty_groups" in groups_block and groups_block.get("reserved_empty_groups") != exp_empty:
            errors.append("manifest.groups.reserved_empty_groups != actual empty groups")
        # manifest.files must cover every written subset + document_groups.jsonl
        expected_rel_files = set(exp_subset_files.values()) | {DOCUMENT_GROUPS_FILE}
        missing_file_entries = sorted(expected_rel_files - set(files_info))
        for rel in missing_file_entries:
            errors.append(f"manifest.files missing entry for {rel}")
        for g, rel in exp_subset_files.items():
            p = dataset_dir / rel
            if not p.exists():
                errors.append(f"missing group subset file: {rel}")
                continue
            try:
                subset_rows = _read_jsonl(p)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"invalid group subset JSONL {rel}: {type(exc).__name__}")
                continue
            exp_rows = [r for r in rows if r.get("group") == g]
            if subset_rows != exp_rows:
                errors.append(
                    f"group subset {rel} is not an exact deterministic-order partition of candidates.jsonl group {g!r}"
                )
        subsets_dir = dataset_dir / "subsets"
        actual_subset_jsons = (
            {p.relative_to(dataset_dir).as_posix() for p in subsets_dir.glob("*.jsonl")}
            if subsets_dir.exists() else set()
        )
        for extra in sorted(actual_subset_jsons - expected_rel_files):
            errors.append(f"unexpected group subset jsonl file not covered by manifest.groups: {extra}")
        dg_path = dataset_dir / DOCUMENT_GROUPS_FILE
        if not dg_path.exists():
            errors.append(f"missing document groups file: {DOCUMENT_GROUPS_FILE}")
        else:
            try:
                dg_rows = _read_jsonl(dg_path)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"invalid document groups JSONL {DOCUMENT_GROUPS_FILE}: {type(exc).__name__}")
                dg_rows = []
            if len(dg_rows) != len(docs):
                errors.append(
                    f"document_groups.jsonl rows {len(dg_rows)} != documents.jsonl rows {len(docs)}"
                )
            doc_meta_keys = (
                "doc_id", "anchor_id", "lang", "source_title", "topic", "title", "url", "revision_id",
                "timestamp", "retrieved_at", "pageid", "text", "stats", "is_anchor_lang", "schema_version",
            )
            allowed_dg_keys = set(doc_meta_keys) | {"group_counts", "group_record_ids"}
            for idx, dg in enumerate(dg_rows):
                doc = docs[idx] if idx < len(docs) else {}
                did = str(dg.get("doc_id"))
                extras_dg_keys = set(dg) - allowed_dg_keys
                if extras_dg_keys:
                    errors.append(
                        f"document_groups.jsonl row {idx} ({did}): unexpected key(s): {sorted(extras_dg_keys)}"
                    )
                if did != str(doc.get("doc_id")):
                    errors.append(f"document_groups.jsonl row {idx}: doc_id {did!r} != documents.jsonl order")
                    continue
                for mk in doc_meta_keys:
                    if dg.get(mk) != doc.get(mk):
                        errors.append(f"document_groups.jsonl doc {did}: metadata {mk} differs from documents.jsonl")
                if dg.get("group_counts") != doc.get("group_counts"):
                    errors.append(f"document_groups.jsonl doc {did}: group_counts != documents.jsonl group_counts")
                exp_ids = {g: list(expected_doc_group_ids.get(did, {}).get(g, [])) for g in CANDIDATE_GROUPS}
                if dg.get("group_record_ids") != exp_ids:
                    errors.append(f"document_groups.jsonl doc {did}: group_record_ids != actual candidate rows")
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
        if noop_policy_dataset:
            if src_row is not None and str(t.get("source_record_id")) in _ineligible_better_ids:
                errors.append(
                    f"{tid}: source_record_id {t.get('source_record_id')!r} references ineligible/no-op better row"
                )
            if pos_row is not None and str(t.get("positive_record_id")) in _ineligible_better_ids:
                errors.append(
                    f"{tid}: positive_record_id {t.get('positive_record_id')!r} references ineligible/no-op better row"
                )
            if neg_row is not None and str(neg_row.get("base_record_id")) in _ineligible_better_ids:
                errors.append(
                    f"{tid}: negative base {neg_row.get('base_record_id')!r} references ineligible/no-op better row"
                )
            for _label_t, _row_t in (("source", src_row), ("positive", pos_row)):
                if _row_t is None or _row_t.get("candidate_kind") != "better":
                    continue
                _human_t = row_by_id.get(f"{aid}:{_row_t.get('lang')}:human")
                if _human_t is not None and _row_t.get("candidate_text") == _human_t.get("candidate_text"):
                    errors.append(
                        f"{tid}: better {_label_t} row candidate_text == human text (ineligible/no-op better)"
                    )
        # text consistency with referenced rows
        for key, row_obj, text_key in (("source", src_row, "source_text"), ("positive", pos_row, "positive_text"), ("negative", neg_row, "negative_text")):
            if row_obj is not None and t.get(text_key) != row_obj.get("candidate_text"):
                errors.append(f"{tid}: {text_key} does not match {key} row candidate_text")
        # negative rules + gold / pending-audit LLM negatives
        if neg_row is not None:
            neg_kind = neg_row.get("candidate_kind")
            if neg_kind not in ("perturbed", "llm_perturbed", "rtt_perturbed"):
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
            if neg_kind == "rtt_perturbed":
                if "negative_injected_error_count" not in t or t.get("negative_injected_error_count") is not None:
                    errors.append(f"{tid}: RTT negative triplet negative_injected_error_count must be null")
            elif "negative_injected_error_count" in t:
                if t.get("negative_injected_error_count") != neg_row.get("n_injected_errors") or t.get("negative_injected_error_count") != len(neg_ops or []):
                    errors.append(f"{tid}: triplet negative_injected_error_count != negative row n_injected_errors/len(negative_ops)")
            elif neg_kind == "llm_perturbed":
                errors.append(f"{tid}: LLM negative triplet missing negative_injected_error_count")
            allowed_cx = ("rtt",) if neg_kind == "rtt_perturbed" else ("single", "multi")
            if neg_complexity not in allowed_cx:
                errors.append(f"{tid}: negative row complexity invalid: {neg_complexity!r}")
            elif neg_kind == "perturbed":
                if neg_complexity == "single":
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
            elif neg_kind == "llm_perturbed":
                nrid = str(neg_row.get("record_id") or "")
                if neg_complexity == "single":
                    expected_neg_id = f"{aid}:{g}:{tier}:{neg_ops[0] if isinstance(neg_ops, list) and neg_ops else ''}"
                    if neg_row.get("record_id") != expected_neg_id:
                        errors.append(f"{tid}: LLM single negative_record_id must be {expected_neg_id!r}")
                else:
                    prefix = f"{aid}:{g}:{tier}:llm_multi_"
                    exp_ops = "+".join(neg_ops) if isinstance(neg_ops, list) else ""
                    if not nrid.startswith(prefix):
                        errors.append(f"{tid}: LLM multi negative_record_id must start with {prefix!r}")
                    else:
                        seq, _, rest = nrid[len(prefix):].partition("_")
                        if not seq.isdigit() or int(seq) < 1 or rest != exp_ops:
                            errors.append(
                                f"{tid}: LLM multi negative_record_id suffix must be 'llm_multi_<seq>_<ops>' with ops {exp_ops!r}"
                            )
                if not isinstance(neg_ops, list) or len(neg_ops) != (neg_row.get("n_injected_errors")):
                    errors.append(f"{tid}: LLM negative_ops/n_injected_errors mismatch on negative row")
            elif neg_kind == "rtt_perturbed":
                nrid = str(neg_row.get("record_id") or "")
                rtt_neg_row_blk = (neg_row.get("annotations") or {}).get("rtt") or {}
                exp_pivot = str(rtt_neg_row_blk.get("pivot") or "")
                prefix = f"{aid}:{g}:{tier}:rtt_"
                if not nrid.startswith(prefix):
                    errors.append(f"{tid}: RTT negative_record_id must start with {prefix!r}")
                else:
                    seq, _, rest = nrid[len(prefix):].partition("_")
                    if not seq.isdigit() or int(seq) < 1 or rest != exp_pivot:
                        errors.append(
                            f"{tid}: RTT negative_record_id suffix must be 'rtt_<seq>_<pivot>' with pivot {exp_pivot!r}"
                        )
                if neg_ops != [f"rtt_{exp_pivot}"] or op != f"rtt_{exp_pivot}":
                    errors.append(f"{tid}: RTT negative_op/negative_ops must be ['rtt_{exp_pivot}']")
            # triplet_id suffix must identify the chosen negative row suffix
            if grouped_schema or "negative_group" in t:
                expected_neg_group = neg_row.get("group") or CANDIDATE_GROUP_BY_KIND.get(str(neg_kind))
                if t.get("negative_group") != expected_neg_group:
                    errors.append(
                        f"{tid}: negative_group {t.get('negative_group')!r} != negative row group "
                        f"{expected_neg_group!r}"
                    )
            neg_suffix = str(neg_row.get("record_id") or "").rsplit(":", 1)[-1]
            if str(tid) != f"{aid}:{s}>{g}:{role}>{tier}:{neg_suffix}":
                errors.append(f"{tid}: triplet_id must equal <anchor>:<s>>{g}:<role>><tier>:<negative_suffix> ({neg_suffix!r})")
            nann = neg_row.get("annotations") or {}
            neg_strength_tier = neg_row.get("perturbation_tier")
            if neg_strength_tier is not None:
                if t.get("perturbation_tier") != neg_strength_tier:
                    errors.append(
                        f"{tid}: triplet perturbation_tier {t.get('perturbation_tier')!r} != negative row "
                        f"perturbation_tier {neg_strength_tier!r}"
                    )
            elif "perturbation_tier" in t:
                errors.append(
                    f"{tid}: triplet carries perturbation_tier but negative row has no perturbation_tier"
                )
            if "gold_positive" in t:
                errors.append(f"{tid}: triplet must not contain gold_positive (positives have no gold MQM score)")
            if neg_kind == "llm_perturbed":
                if "gold_negative" in t:
                    errors.append(f"{tid}: LLM negative triplet must not contain gold_negative (pending audit, not gold)")
                llm_neg = t.get("llm_negative")
                if not isinstance(llm_neg, dict) or not llm_neg:
                    errors.append(f"{tid}: LLM negative triplet missing llm_negative payload")
                    llm_neg = {}
                if llm_neg.get("label_status") != "llm_generated_pending_audit":
                    errors.append(f"{tid}: llm_negative.label_status must be 'llm_generated_pending_audit'")
                if neg_strength_tier is not None:
                    if llm_neg.get("perturbation_tier") != neg_strength_tier:
                        errors.append(
                            f"{tid}: llm_negative.perturbation_tier {llm_neg.get('perturbation_tier')!r} "
                            f"!= negative row perturbation_tier {neg_strength_tier!r}"
                        )
                elif "perturbation_tier" in llm_neg:
                    errors.append(
                        f"{tid}: llm_negative carries perturbation_tier but negative row has no perturbation_tier"
                    )
                if llm_neg.get("errors") != nann.get("errors"):
                    errors.append(f"{tid}: llm_negative.errors != negative row annotations.errors")
                if llm_neg.get("scores") != nann.get("scores"):
                    errors.append(f"{tid}: llm_negative.scores != negative row annotations.scores")
                if (llm_neg.get("scores") or {}).get("penalty_total") != llm_neg.get("penalty_total"):
                    errors.append(f"{tid}: llm_negative.penalty_total mismatch")
                if llm_neg.get("error_count") != len(llm_neg.get("errors") or []):
                    errors.append(f"{tid}: llm_negative.error_count mismatch")
                if llm_neg.get("error_count") != neg_row.get("n_injected_errors") or llm_neg.get("error_count") != len(neg_ops or []):
                    errors.append(f"{tid}: llm_negative.error_count != negative row n_injected_errors/len(negative_ops)")
                llm_neg_errors = llm_neg.get("errors") or []
                if llm_neg_errors and isinstance(llm_neg_errors, list):
                    errors.extend(_check_no_overlap(tid, [e for e in llm_neg_errors if isinstance(e, dict)]))
                    for ge in llm_neg_errors:
                        if not isinstance(ge, dict):
                            continue
                        gs, gen = ge.get("span_start"), ge.get("span_end")
                        if not (isinstance(gs, int) and isinstance(gen, int) and 0 <= gs <= gen <= len(str(t.get("negative_text") or ""))):
                            errors.append(f"{tid}: llm_negative bad span offsets {gs}:{gen}")
                        elif str(t.get("negative_text") or "")[gs:gen] != (ge.get("span_text") or ""):
                            errors.append(f"{tid}: llm_negative span text mismatch at {gs}:{gen}")
            elif neg_kind == "rtt_perturbed":
                if "gold_negative" in t:
                    errors.append(f"{tid}: RTT negative triplet must not contain gold_negative (pending audit, not gold)")
                if "llm_negative" in t:
                    errors.append(f"{tid}: RTT negative triplet must not contain llm_negative")
                rtt_neg = t.get("rtt_negative")
                if not isinstance(rtt_neg, dict) or not rtt_neg:
                    errors.append(f"{tid}: RTT negative triplet missing rtt_negative payload")
                    rtt_neg = {}
                if rtt_neg.get("label_status") != "rtt_generated_pending_audit":
                    errors.append(f"{tid}: rtt_negative.label_status must be 'rtt_generated_pending_audit'")
                if rtt_neg.get("errors") != [] or rtt_neg.get("errors") != nann.get("errors"):
                    errors.append(f"{tid}: rtt_negative.errors must be [] and match negative row annotations.errors")
                if rtt_neg.get("scores") is not None or nann.get("scores") is not None:
                    errors.append(f"{tid}: rtt_negative.scores must be null (no typed MQM gold scores)")
                exp_pivot = str((nann.get("rtt") or {}).get("pivot") or "")
                rtt_row_blk = nann.get("rtt") or {}
                row_is_typed_rtt = "rtt_type" in rtt_row_blk
                if rtt_neg.get("pivot") != exp_pivot:
                    errors.append(f"{tid}: rtt_negative.pivot {rtt_neg.get('pivot')!r} != negative row RTT pivot {exp_pivot!r}")
                row_is_selection_rtt = "selection_plan_id" in rtt_row_blk or "segments" in rtt_row_blk
                exp_rtt_keys = {"label_status", "errors", "scores", "pivot"}
                if row_is_typed_rtt:
                    exp_rtt_keys |= {"rtt_type", "hops", "pivot_chain"}
                    rtt_trip_fields = ("rtt_type", "hops", "pivot_chain")
                    if row_is_selection_rtt:
                        exp_rtt_keys |= {"density_tier", "selection_plan_id", "segment_count"}
                        rtt_trip_fields = (
                            "rtt_type", "hops", "pivot_chain",
                            "density_tier", "selection_plan_id", "segment_count",
                        )
                    for field in rtt_trip_fields:
                        exp_val = rtt_row_blk.get(field)
                        if rtt_neg.get(field) != exp_val:
                            errors.append(
                                f"{tid}: rtt_negative.{field} {rtt_neg.get(field)!r} != negative row annotations.rtt.{field} {exp_val!r}"
                            )
                        t_field = field
                        if t.get(t_field) != exp_val:
                            errors.append(
                                f"{tid}: triplet row-level {t_field} {t.get(t_field)!r} != negative row annotations.rtt.{field} {exp_val!r}"
                            )
                else:
                    if any(f in t for f in ("rtt_type", "hops", "pivot_chain")):
                        errors.append(
                            f"{tid}: legacy RTT triplet must not carry rtt_type/hops/pivot_chain row fields"
                        )
                if not row_is_selection_rtt and any(
                    f in t for f in ("density_tier", "selection_plan_id", "segment_count")
                ):
                    errors.append(
                        f"{tid}: non-selection RTT triplet must not carry density_tier/selection_plan_id/segment_count row fields"
                    )
                if set(rtt_neg) != exp_rtt_keys:
                    errors.append(
                        f"{tid}: rtt_negative keys {sorted(rtt_neg)} != {sorted(exp_rtt_keys)}"
                    )
            else:
                if "llm_negative" in t:
                    errors.append(f"{tid}: deterministic-gold triplet must not contain llm_negative")
                if "rtt_negative" in t:
                    errors.append(f"{tid}: deterministic-gold triplet must not contain rtt_negative")
                gold = t.get("gold_negative")
                if not isinstance(gold, dict) or not gold:
                    errors.append(f"{tid}: triplet missing gold_negative (gold MQM annotations/scores live on negatives only)")
                    gold = {}
                if neg_strength_tier is not None:
                    if gold.get("perturbation_tier") != neg_strength_tier:
                        errors.append(
                            f"{tid}: gold_negative.perturbation_tier {gold.get('perturbation_tier')!r} "
                            f"!= negative row perturbation_tier {neg_strength_tier!r}"
                        )
                elif "perturbation_tier" in gold:
                    errors.append(
                        f"{tid}: gold_negative carries perturbation_tier but negative row has no perturbation_tier"
                    )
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
                    new_quota_schema = "rtt" in quota
                    qm, qs = int(quota.get("multi")), int(quota.get("single"))
                    sm, ss = int(selected.get("multi")), int(selected.get("single"))
                    am, asg = int(available.get("multi")), int(available.get("single"))
                    if new_quota_schema:
                        qr = int(quota.get("rtt"))
                        sr = int(selected.get("rtt"))
                        ar = int(available.get("rtt"))
                        if qm < 0 or qs < 0 or qr < 0 or qm + qs + qr != negpp:
                            errors.append(
                                f"sampling pair {key} combo: quota multi+single+rtt {qm}+{qs}+{qr} != negatives_per_positive {negpp}"
                            )
                        if sm + ss + sr != negpp or sm < 0 or ss < 0 or sr < 0:
                            errors.append(f"sampling pair {key} combo: selected multi+single+rtt {sm}+{ss}+{sr} != {negpp}")
                        if qm != min(mnegpp, negpp):
                            errors.append(f"sampling pair {key} combo: quota.multi {qm} != min(multi_negatives_per_positive={mnegpp}, negpp)")
                        if qr != min(rttnegpp_cfg, max(0, negpp - qm)):
                            errors.append(
                                f"sampling pair {key} combo: quota.rtt {qr} != min(rtt_negatives_per_positive={rttnegpp_cfg}, "
                                f"negpp-quota.multi)"
                            )
                        if am < sm or asg < ss or ar < sr:
                            errors.append(f"sampling pair {key} combo: selected exceeds available pool sizes")
                        quotas_d = {"multi": qm, "single": qs, "rtt": qr}
                        avail_d = {"multi": am, "single": asg, "rtt": ar}
                        exp_sel = {k: min(quotas_d[k], avail_d[k]) for k in ("multi", "single", "rtt")}
                        consumed = dict(exp_sel)
                        remaining = {k: avail_d[k] - consumed[k] for k in ("multi", "single", "rtt")}
                        donor_priority = {
                            "multi": ["single", "rtt"],
                            "single": ["multi", "rtt"],
                            "rtt": ["single", "multi"],
                        }
                        exp_fb = {f"fallback_{d}_for_{t}": 0 for t in ("multi", "single", "rtt") for d in ("single", "multi", "rtt") if d != t}
                        for target_pool in ("multi", "single", "rtt"):
                            deficit = quotas_d[target_pool] - exp_sel[target_pool]
                            if deficit <= 0:
                                continue
                            for donor in donor_priority[target_pool]:
                                if deficit <= 0:
                                    break
                                take = min(deficit, remaining[donor])
                                if take > 0:
                                    exp_sel[donor] += take
                                    consumed[donor] += take
                                    remaining[donor] -= take
                                    deficit -= take
                                    exp_fb[f"fallback_{donor}_for_{target_pool}"] += take
                        if (sm, ss, sr) != (exp_sel["multi"], exp_sel["single"], exp_sel["rtt"]):
                            errors.append(
                                f"sampling pair {key} combo: selected {sm}/{ss}/{sr} != quota-fill expectation "
                                f"{exp_sel['multi']}/{exp_sel['single']}/{exp_sel['rtt']} from available {am}/{asg}/{ar}"
                            )
                        for fk, fv in exp_fb.items():
                            if c.get(fk) != fv:
                                errors.append(f"sampling pair {key} combo: fallback metadata mismatch for {fk}")
                    else:
                        if qm < 0 or qs < 0 or qm + qs != negpp:
                            errors.append(f"sampling pair {key} combo: quota multi+single {qm}+{qs} != negatives_per_positive {negpp}")
                        if sm + ss != negpp or sm < 0 or ss < 0:
                            errors.append(f"sampling pair {key} combo: selected multi+single {sm}+{ss} != {negpp}")
                        if qm != min(mnegpp, negpp):
                            errors.append(f"sampling pair {key} combo: quota.multi {qm} != min(multi_negatives_per_positive={mnegpp}, negpp)")
                        if am < sm or asg < ss:
                            errors.append(f"sampling pair {key} combo: selected exceeds available pool sizes")
                        # Legacy two-pool quota fill (backward-compatible with old quota metadata lacking rtt).
                        exp_m = min(qm, am) + max(0, min(qs - asg, am - min(qm, am)))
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
            llm_full_ops = [f"llm_{o}" for o in llm_ops_cfg]
            for t in c_trips:
                if t.get("negative_op") == "untranslated_insert":
                    errors.append(f"triplet {t.get('triplet_id')}: untranslated_insert not allowed")
                t_cx = t.get("negative_complexity")
                nrow_t = row_by_id.get(str(t.get("negative_record_id"))) or {}
                is_llm_t = nrow_t.get("candidate_kind") == "llm_perturbed"
                is_rtt_t = nrow_t.get("candidate_kind") == "rtt_perturbed"
                t_neg_ops = t.get("negative_ops") or []
                if is_rtt_t:
                    rtt_blk_t = (nrow_t.get("annotations") or {}).get("rtt") or {}
                    exp_rtt_op = f"rtt_{rtt_blk_t.get('pivot')}"
                    op_bad = (
                        t_cx != "rtt" or t.get("negative_op") != exp_rtt_op or t_neg_ops != [exp_rtt_op]
                        or t.get("negative_injected_error_count") is not None
                    )
                    kind_bad = (
                        "rtt_negative" not in t or "gold_negative" in t or "llm_negative" in t
                    )
                elif t_cx == "multi":
                    allowed_ops = llm_full_ops if is_llm_t else mops_cfg
                    op_bad = (not t_neg_ops or any(o not in allowed_ops for o in t_neg_ops)
                              or t.get("negative_op") != "+".join(str(o) for o in t_neg_ops))
                    kind_bad = (
                        ("llm_negative" not in t or "gold_negative" in t or "rtt_negative" in t) if is_llm_t
                        else ("gold_negative" not in t or "llm_negative" in t or "rtt_negative" in t)
                    )
                else:
                    allowed_ops = llm_full_ops if is_llm_t else neg_ops_cfg
                    op_bad = t.get("negative_op") not in allowed_ops
                    if is_llm_t and t_neg_ops != [t.get("negative_op")]:
                        op_bad = True
                    kind_bad = (
                        ("llm_negative" not in t or "gold_negative" in t or "rtt_negative" in t) if is_llm_t
                        else ("gold_negative" not in t or "llm_negative" in t or "rtt_negative" in t)
                    )
                if t.get("positive_tier") != c.get("positive_tier") or op_bad or kind_bad:
                    errors.append(f"triplet {t.get('triplet_id')}: tier/op/negative-kind mismatch with combo/config")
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
        "by_negative_kind": dict(Counter(
            "llm_pending_audit" if isinstance(t.get("llm_negative"), dict)
            else ("rtt_pending_audit" if isinstance(t.get("rtt_negative"), dict) else "deterministic_gold")
            for t in triplets
        )),
        "llm_negative_triplets": sum(1 for t in triplets if isinstance(t.get("llm_negative"), dict)),
        "rtt_negative_triplets": sum(1 for t in triplets if isinstance(t.get("rtt_negative"), dict)),
        "by_rtt_type": dict(sorted(Counter(
            str(t.get("rtt_type")) for t in triplets if t.get("rtt_type") is not None
        ).items())),
        "by_rtt_hops": {
            k: v for k, v in sorted(Counter(
                str(t.get("hops")) for t in triplets if t.get("hops") is not None
            ).items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0)
        },
        "by_rtt_density_tier": dict(sorted(Counter(
            str(t.get("density_tier")) for t in triplets if t.get("density_tier") is not None
        ).items())),
        "by_rtt_segment_count": {
            k: v for k, v in sorted(Counter(
                str(t.get("segment_count")) for t in triplets if t.get("segment_count") is not None
            ).items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0)
        },
        "by_perturbation_tier": dict(sorted(Counter(
            str(t.get("perturbation_tier")) for t in triplets if t.get("perturbation_tier") is not None
        ).items())),
        "by_negative_error_count": {
            str(k): v for k, v in sorted(Counter(
                int(t["negative_injected_error_count"]) for t in triplets
                if isinstance(t.get("negative_injected_error_count"), int)
                and not isinstance(t.get("negative_injected_error_count"), bool)
            ).items())
        },
    }
    required_count_keys = [
        k for k in actual_counts
        if not k.startswith((
            "by_negative_kind", "llm_negative_triplets", "rtt_negative_triplets",
            "by_rtt_type", "by_rtt_hops", "by_rtt_density_tier", "by_rtt_segment_count",
            "by_perturbation_tier",
        ))
    ]
    for key in required_count_keys:
        if scounts.get(key) != actual_counts[key]:
            errors.append(f"manifest sampling.counts.{key} != actual triplets")
    for key in ("by_negative_kind", "llm_negative_triplets"):
        if key in scounts or new_llm_schema:
            if scounts.get(key) != actual_counts[key]:
                errors.append(f"manifest sampling.counts.{key} != actual triplets")
    if "rtt_negative_triplets" in scounts or rtt_cfg_present:
        if scounts.get("rtt_negative_triplets") != actual_counts["rtt_negative_triplets"]:
            errors.append("manifest sampling.counts.rtt_negative_triplets != actual triplets")
    if rtt_typed_cfg or "by_rtt_type" in scounts or "by_rtt_hops" in scounts:
        for key in ("by_rtt_type", "by_rtt_hops"):
            if scounts.get(key) != actual_counts[key]:
                errors.append(f"manifest sampling.counts.{key} != actual triplets")
    if rtt_selection_cfg is not None or "by_rtt_density_tier" in scounts or "by_rtt_segment_count" in scounts:
        for key in ("by_rtt_density_tier", "by_rtt_segment_count"):
            if scounts.get(key) != actual_counts[key]:
                errors.append(f"manifest sampling.counts.{key} != actual triplets")
    if m_strength_mode or llm_strength_mode or "by_perturbation_tier" in scounts:
        if scounts.get("by_perturbation_tier") != actual_counts["by_perturbation_tier"]:
            errors.append("manifest sampling.counts.by_perturbation_tier != actual triplets")
    if samp.get("multi_negatives_per_positive") != mnegpp:
        errors.append("manifest sampling.multi_negatives_per_positive != config.multi_negatives_per_positive")
    if "rtt_negatives_per_positive" in samp or rtt_cfg_present:
        if samp.get("rtt_negatives_per_positive") != rttnegpp_cfg:
            errors.append("manifest sampling.rtt_negatives_per_positive != config.rtt_negatives_per_positive")
    combos_all = [c for p in pairs for c in (p.get("combos") or [])]
    new_fallback_schema = bool(combos_all and any("rtt" in (c.get("quota") or {}) for c in combos_all))
    exp_fallbacks = {
        "single_filling_multi_quota": sum(int(c.get("fallback_single_for_multi") or 0) for c in combos_all),
        "multi_filling_single_quota": sum(int(c.get("fallback_multi_for_single") or 0) for c in combos_all),
    }
    if new_fallback_schema:
        exp_fallbacks.update({
            "rtt_filling_multi_quota": sum(int(c.get("fallback_rtt_for_multi") or 0) for c in combos_all),
            "rtt_filling_single_quota": sum(int(c.get("fallback_rtt_for_single") or 0) for c in combos_all),
            "single_filling_rtt_quota": sum(int(c.get("fallback_single_for_rtt") or 0) for c in combos_all),
            "multi_filling_rtt_quota": sum(int(c.get("fallback_multi_for_rtt") or 0) for c in combos_all),
        })
    if samp.get("quota_fallbacks") != exp_fallbacks:
        errors.append(f"manifest sampling.quota_fallbacks != sum of combo fallbacks ({exp_fallbacks})")
    if samp.get("source_pair_counts") != {lg: sum(1 for p in pairs if p.get("source_lang") == lg) for lg in languages}:
        errors.append("manifest sampling.source_pair_counts mismatch")
    if samp.get("target_pair_counts") != {lg: sum(1 for p in pairs if p.get("target_lang") == lg) for lg in languages}:
        errors.append("manifest sampling.target_pair_counts mismatch")

    # ---- manifest counts ---------------------------------------------------------------------
    counts = manifest.get("counts") or {}
    pert_rows_c = [r for r in rows if r.get("candidate_kind") == "perturbed"]
    llm_rows_c = [r for r in rows if r.get("candidate_kind") == "llm_perturbed"]
    rtt_rows_c = [r for r in rows if r.get("candidate_kind") == "rtt_perturbed"]
    neg_rows_c = [*pert_rows_c, *llm_rows_c, *rtt_rows_c]
    actual_c = {
        "total_anchors": len(anchors), "total_documents": len(docs),
        "total_candidates": len(rows), "total_triplets": len(triplets),
        "by_candidate_kind": dict(Counter(r.get("candidate_kind") for r in rows)),
        "by_label_status": dict(Counter((r.get("annotations") or {}).get("label_status") for r in rows)),
        "by_lang": dict(Counter(r.get("lang") for r in rows)),
        "by_anchor": dict(Counter(r.get("anchor_id") for r in rows)),
        "perturbed_total": len(pert_rows_c),
        "by_base_tier_perturbed": dict(Counter(r.get("base_tier") for r in pert_rows_c)),
        "by_perturbation": dict(Counter(r.get("perturbation") for r in neg_rows_c)),
        "by_complexity": dict(Counter(r.get("complexity") for r in neg_rows_c)),
        "by_error_count": {
            str(k): v for k, v in sorted(Counter(
                int(r["n_injected_errors"]) for r in neg_rows_c
                if isinstance(r.get("n_injected_errors"), int) and not isinstance(r.get("n_injected_errors"), bool)
            ).items())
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
    rtt_type_counts: Counter = Counter()
    rtt_hop_counts: Counter = Counter()
    rtt_density_counts: Counter = Counter()
    rtt_segment_counts: Counter = Counter()
    for r in rtt_rows_c:
        rblk_c = (r.get("annotations") or {}).get("rtt") or {}
        if "rtt_type" in rblk_c:
            rtt_type_counts[str(rblk_c.get("rtt_type"))] += 1
        if "hops" in rblk_c:
            rtt_hop_counts[str(rblk_c.get("hops"))] += 1
        if "density_tier" in rblk_c:
            rtt_density_counts[str(rblk_c.get("density_tier"))] += 1
        if "segment_count" in rblk_c:
            rtt_segment_counts[str(rblk_c.get("segment_count"))] += 1
    rule_strength_counts = Counter(
        str(r.get("perturbation_tier")) for r in pert_rows_c if r.get("perturbation_tier") is not None
    )
    llm_strength_counts = Counter(
        str(r.get("perturbation_tier")) for r in llm_rows_c if r.get("perturbation_tier") is not None
    )
    all_strength_counts = Counter(
        str(r.get("perturbation_tier")) for r in neg_rows_c if r.get("perturbation_tier") is not None
    )
    new_c = {
        "llm_perturbed_total": len(llm_rows_c),
        "negatives_total": len(neg_rows_c),
        "by_base_tier_llm_perturbed": dict(Counter(r.get("base_tier") for r in llm_rows_c)),
        "by_base_tier_negatives": dict(Counter(r.get("base_tier") for r in neg_rows_c)),
        "by_triplet_negative_kind": actual_counts["by_negative_kind"],
        "llm_negative_triplets": actual_counts["llm_negative_triplets"],
        "rtt_perturbed_total": len(rtt_rows_c),
        "by_base_tier_rtt_perturbed": dict(Counter(r.get("base_tier") for r in rtt_rows_c)),
        "rtt_negative_triplets": actual_counts["rtt_negative_triplets"],
        "by_rtt_type": dict(sorted(rtt_type_counts.items())),
        "by_rtt_hops": {k: rtt_hop_counts[k] for k in sorted(rtt_hop_counts, key=int)},
        "by_density_tier": dict(sorted(rtt_density_counts.items())),
        "by_segment_count": {
            k: rtt_segment_counts[k]
            for k in sorted(rtt_segment_counts, key=lambda x: int(x) if str(x).isdigit() else 0)
        },
        "by_rule_strength_tier": dict(sorted(rule_strength_counts.items())),
        "by_llm_strength_tier": dict(sorted(llm_strength_counts.items())),
        "by_perturbation_tier": dict(sorted(all_strength_counts.items())),
        "by_group": dict(actual_group_counts),
        "by_triplet_negative_group": dict(Counter(t.get("negative_group") for t in triplets)),
        "by_negative_family": dict(Counter(r.get("negative_family") for r in rows if r.get("negative_family"))),
    }
    for key, val in actual_c.items():
        if counts.get(key) != val:
            errors.append(f"manifest counts.{key} != actual")
    group_count_keys = {"by_group", "by_triplet_negative_group", "by_negative_family"}
    rtt_count_keys = {"rtt_perturbed_total", "by_base_tier_rtt_perturbed", "rtt_negative_triplets"}
    rtt_typed_count_keys = {"by_rtt_type", "by_rtt_hops"}
    rtt_selection_count_keys = {"by_density_tier", "by_segment_count"}
    strength_count_keys = {"by_rule_strength_tier", "by_llm_strength_tier", "by_perturbation_tier"}
    for key, val in new_c.items():
        if key in group_count_keys:
            # Group count keys exist only in grouped datasets; pre-group LLM datasets must still validate.
            required = grouped_schema or key in counts
        elif key in strength_count_keys:
            required = key in counts or m_strength_mode or llm_strength_mode
        elif key in rtt_selection_count_keys:
            required = key in counts or rtt_selection_cfg is not None
        elif key in rtt_typed_count_keys:
            required = key in counts or rtt_typed_cfg
        elif key in rtt_count_keys:
            required = key in counts or rtt_cfg_present
        else:
            required = key in counts or new_llm_schema
        if required and counts.get(key) != val:
            errors.append(f"manifest counts.{key} != actual")

    # ---- manifest negatives block ------------------------------------------------------------
    negs = manifest.get("negatives") or {}
    if ne_swap_policy_configured:
        if negs.get("ne_swap_policy") != mcfg.get("ne_swap_policy"):
            errors.append(
                "manifest negatives.ne_swap_policy != config.multi_perturbation.ne_swap_policy"
            )
    elif "ne_swap_policy" in negs:
        errors.append(
            "manifest negatives.ne_swap_policy present but config.multi_perturbation.ne_swap_policy absent"
        )
    if text_policy_configured:
        if negs.get("text_policy") != mcfg.get("text_policy"):
            errors.append(
                "manifest negatives.text_policy != config.multi_perturbation.text_policy"
            )
    elif "text_policy" in negs:
        errors.append(
            "manifest negatives.text_policy present but config.multi_perturbation.text_policy absent"
        )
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
    elif m_strength_mode:
        mneg = negs.get("multi_perturbation")
        base_rows_all = [r for r in rows if r.get("candidate_kind") in ("human", "better")]
        pert_rows = [r for r in rows if r.get("candidate_kind") == "perturbed"]
        exp_enabled = bool(mcfg.get("enabled", False))
        if not isinstance(mneg, dict):
            errors.append("manifest negatives.multi_perturbation missing")
        else:
            st_cfg_v = m_strength_cfg or {}
            if mneg.get("config") != mcfg:
                errors.append("manifest negatives.multi_perturbation.config != manifest config.multi_perturbation")
            if mneg.get("mode") != "strength_tiers":
                errors.append("manifest negatives.multi_perturbation.mode must be 'strength_tiers'")
            if negs.get("mode") != "strength_tiers":
                errors.append("manifest negatives.mode must be 'strength_tiers' in strength-tier mode")
            if negs.get("strength_tiers_config") != mcfg.get("strength_tiers"):
                errors.append("manifest negatives.strength_tiers_config != config.multi_perturbation.strength_tiers")
            if mneg.get("enabled") != exp_enabled:
                errors.append("manifest negatives.multi_perturbation.enabled != config.multi_perturbation.enabled")
            if mneg.get("strength_tiers") != mcfg.get("strength_tiers"):
                errors.append("manifest negatives.multi_perturbation.strength_tiers != config.multi_perturbation.strength_tiers")
            if mneg.get("strength_tiers_config") != mcfg.get("strength_tiers"):
                errors.append(
                    "manifest negatives.multi_perturbation.strength_tiers_config != config.multi_perturbation.strength_tiers"
                )
            if mneg.get("base_rows_total") != len(base_rows_all):
                errors.append("manifest negatives.multi_perturbation.base_rows_total != base rows count")
            if mneg.get("total_generated") != len(pert_rows):
                errors.append("manifest negatives.multi_perturbation.total_generated != actual perturbed rows")
            exp_single = sum(1 for r in pert_rows if r.get("complexity") == "single")
            exp_multi = sum(1 for r in pert_rows if r.get("complexity") == "multi")
            if mneg.get("total_generated_single") != exp_single:
                errors.append("manifest negatives.multi_perturbation.total_generated_single != actual single rows")
            if mneg.get("total_generated_multi") != exp_multi:
                errors.append("manifest negatives.multi_perturbation.total_generated_multi != actual multi rows")
            per_tier = mneg.get("per_tier")
            if not isinstance(per_tier, dict):
                errors.append("manifest negatives.multi_perturbation.per_tier missing")
                per_tier = {}
            elif st_cfg_v and set(per_tier) != set(st_cfg_v):
                errors.append(
                    f"manifest negatives.multi_perturbation.per_tier keys {sorted(per_tier)} != {sorted(st_cfg_v)}"
                )
            if negs.get("per_tier") != per_tier:
                errors.append("manifest negatives.per_tier != multi_perturbation.per_tier")
            per_n_flat = mneg.get("per_n")
            if not isinstance(per_n_flat, dict):
                errors.append("manifest negatives.multi_perturbation.per_n missing")
                per_n_flat = {}
            if negs.get("per_n") != per_n_flat:
                errors.append("manifest negatives.per_n != multi_perturbation.per_n")
            targets = _strength_targets(st_cfg_v, key="errors") if st_cfg_v else {}
            expected_flat: dict[str, dict[str, Any]] = {}
            tot_attempts = 0
            tot_shortfall = 0
            for tname, tcfg_v in st_cfg_v.items():
                tst = per_tier.get(tname)
                if not isinstance(tst, dict):
                    errors.append(f"multi_perturbation.per_tier[{tname!r}] missing/invalid")
                    continue
                tlo, thi = int(tcfg_v["errors"][0]), int(tcfg_v["errors"][1])
                t_targets = targets[tname]
                if tst.get("tier") != tname:
                    errors.append(f"per_tier[{tname!r}].tier mismatch")
                if tst.get("errors_range") != [tlo, thi]:
                    errors.append(f"per_tier[{tname!r}].errors_range != config errors [{tlo}, {thi}]")
                if tst.get("count") != tcfg_v["count"]:
                    errors.append(f"per_tier[{tname!r}].count != config count")
                if tst.get("distinct_sentences") != bool(tcfg_v["distinct_sentences"]):
                    errors.append(f"per_tier[{tname!r}].distinct_sentences != config")
                if tst.get("requested") != int(tcfg_v["count"]):
                    errors.append(f"per_tier[{tname!r}].requested != config count")
                exp_req_n = {str(n): int(v) for n, v in sorted(t_targets.items())}
                if tst.get("requested_by_n") != exp_req_n:
                    errors.append(f"per_tier[{tname!r}].requested_by_n != even allocation of count")
                tier_rows = [r for r in pert_rows if r.get("perturbation_tier") == tname]
                gen_by_n = Counter(str(r.get("n_injected_errors")) for r in tier_rows)
                exp_gen_n = {str(n): int(gen_by_n.get(str(n), 0)) for n in sorted(t_targets)}
                if tst.get("generated_by_n") != exp_gen_n:
                    errors.append(f"per_tier[{tname!r}].generated_by_n != actual rows")
                if tst.get("generated") != len(tier_rows):
                    errors.append(f"per_tier[{tname!r}].generated {tst.get('generated')} != actual {len(tier_rows)}")
                exp_short_n = {
                    str(n): (0 if not exp_enabled else max(0, int(v) - int(gen_by_n.get(str(n), 0))))
                    for n, v in sorted(t_targets.items())
                }
                if tst.get("shortfall_by_n") != exp_short_n:
                    errors.append(f"per_tier[{tname!r}].shortfall_by_n != requested_by_n - generated_by_n")
                exp_tshort = sum(exp_short_n.values())
                if tst.get("shortfall") != exp_tshort:
                    errors.append(f"per_tier[{tname!r}].shortfall {tst.get('shortfall')} != {exp_tshort}")
                tot_shortfall += exp_tshort
                by_n = tst.get("by_n")
                if not isinstance(by_n, dict):
                    errors.append(f"per_tier[{tname!r}].by_n missing")
                    by_n = {}
                elif set(by_n) != set(exp_req_n):
                    errors.append(f"per_tier[{tname!r}].by_n keys != tier n range")
                t_skip_agg: Counter = Counter()
                t_attempts = 0
                for n, target in sorted(t_targets.items()):
                    nk = str(n)
                    st = by_n.get(nk)
                    if not isinstance(st, dict):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}] missing")
                        continue
                    expected_flat[nk] = st
                    if st.get("tier") != tname or st.get("n") != n:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}] tier/n mismatch")
                    if st.get("errors_range") != [tlo, thi]:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].errors_range mismatch")
                    if st.get("distinct_sentences") != bool(tcfg_v["distinct_sentences"]):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].distinct_sentences mismatch")
                    if st.get("requested") != int(target) or st.get("value") != int(target):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}] requested/value != target {target}")
                    n_rows = [r for r in tier_rows if r.get("n_injected_errors") == n]
                    gen = len(n_rows)
                    if st.get("generated") != gen:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].generated {st.get('generated')} != {gen}")
                    exp_short_n1 = 0 if (not exp_enabled or n_rows == [] and target == 0) else max(0, int(target) - gen)
                    if not exp_enabled:
                        exp_short_n1 = 0
                    elif target == 0:
                        exp_short_n1 = 0
                    else:
                        # enabled with base rows: shortfall = target - generated (including no-base exhausted)
                        exp_short_n1 = max(0, int(target) - gen)
                    if st.get("shortfall") != exp_short_n1:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].shortfall {st.get('shortfall')} != {exp_short_n1}")
                    if int(target) == 0:
                        if gen != 0 or st.get("attempts_total") != 0 or st.get("combinations_attempted") != 0:
                            errors.append(f"per_tier[{tname!r}].by_n[{nk!r}] requested 0 must have no rows/attempts")
                    total_possible = len(base_rows_all) * (math.comb(len(mops_cfg), n) if len(mops_cfg) >= n else 0)
                    if st.get("total_possible_combinations") != total_possible:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].total_possible_combinations != {total_possible}")
                    if st.get("combinations_per_base") != (math.comb(len(mops_cfg), n) if len(mops_cfg) >= n else 0):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].combinations_per_base mismatch")
                    catt = st.get("combinations_attempted")
                    if not isinstance(catt, int) or isinstance(catt, bool) or catt < 0 or catt > total_possible:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].combinations_attempted invalid")
                        catt = 0
                    if st.get("unattempted_combinations") != total_possible - catt:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].unattempted_combinations mismatch")
                    att = st.get("attempts_total")
                    if not isinstance(att, int) or isinstance(att, bool) or att < 0:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].attempts_total invalid")
                        att = 0
                    t_attempts += att
                    skips = st.get("skip_counts")
                    if not isinstance(skips, dict) or any(
                        not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in skips.values()
                    ):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].skip_counts invalid")
                        skips = {}
                    t_skip_agg.update({str(k): int(v) for k, v in skips.items()})
                    discarded = st.get("discarded_unselected", 0)
                    if not isinstance(discarded, int) or isinstance(discarded, bool) or discarded < 0:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].discarded_unselected invalid")
                        discarded = 0
                    vpool = st.get("valid_pool_size")
                    if vpool != gen + discarded:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].valid_pool_size != generated + discarded")
                    if att != gen + discarded + sum(int(v) for v in skips.values()):
                        errors.append(
                            f"per_tier[{tname!r}].by_n[{nk!r}]: attempts_total != generated + discarded + skips"
                        )
                    if exp_short_n1 > 0 and st.get("exhausted") is not True:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].exhausted must be true when shortfall > 0")
                    if not exp_enabled and st.get("exhausted") is True and gen == 0 and target > 0:
                        if not base_rows_all:
                            pass
                        else:
                            errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].exhausted must be false when disabled")
                    k_dist = Counter(str(r.get("n_injected_errors")) for r in n_rows)
                    if st.get("k_distribution") != dict(sorted(k_dist.items())):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].k_distribution != actual rows")
                    ops_dist = Counter(o for r in n_rows for o in (r.get("perturbation_ops") or []))
                    if st.get("ops_distribution") != dict(sorted(ops_dist.items())):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].ops_distribution != actual rows")
                    combos_cnt = Counter("+".join(r.get("perturbation_ops") or []) for r in n_rows)
                    if st.get("ops_combo_counts") != dict(sorted(combos_cnt.items(), key=lambda kv: (-kv[1], kv[0]))):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].ops_combo_counts != actual rows")
                    pbc = st.get("per_base_counts") or {}
                    pba = st.get("per_base_attempts") or {}
                    pbca = st.get("per_base_combinations_attempted") or {}
                    bc_actual = Counter(str(r.get("base_record_id")) for r in n_rows)
                    base_ids_all = [str(b.get("record_id")) for b in base_rows_all]
                    if any(int(pbc.get(bid, 0)) != int(bc_actual.get(bid, 0)) for bid in base_ids_all):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].per_base_counts != actual rows")
                    if sum(int(v) for v in pbc.values()) != gen:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].per_base_counts sum != generated")
                    if st.get("bases_covered") != sum(1 for v in bc_actual.values() if v > 0):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].bases_covered != bases with rows")
                    if sum(int(v) for v in pba.values()) != att:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].per_base_attempts sum != attempts_total")
                    if sum(int(v) for v in pbca.values()) != catt:
                        errors.append(
                            f"per_tier[{tname!r}].by_n[{nk!r}].per_base_combinations_attempted sum != combinations_attempted"
                        )
                    if st.get("pool_sizes") != _counts_pool_sizes(base_rows_all, languages, Counter(bc_actual)):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].pool_sizes != actual rows")
                    exp_by_lang_n: dict[str, dict[str, int]] = {}
                    for r in base_rows_all:
                        exp_by_lang_n.setdefault(str(r.get("lang")), {}).setdefault(str(r.get("base_tier")), 0)
                    for r in n_rows:
                        exp_by_lang_n[str(r.get("lang"))][str(r.get("base_tier"))] += 1
                    if st.get("by_lang") != exp_by_lang_n:
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].by_lang != actual rows")
                    if not isinstance(st.get("exhausted"), bool):
                        errors.append(f"per_tier[{tname!r}].by_n[{nk!r}].exhausted must be boolean")
                    else:
                        if not exp_enabled or int(target) == 0:
                            exp_ex_n = False
                        elif not base_rows_all:
                            exp_ex_n = True
                        elif n == 1:
                            vpool_i = vpool if isinstance(vpool, int) and not isinstance(vpool, bool) else gen + discarded
                            exp_ex_n = bool(exp_short_n1 > 0 or gen >= vpool_i)
                        else:
                            exp_ex_n = bool(exp_short_n1 > 0 or catt >= total_possible)
                        if bool(st.get("exhausted")) != exp_ex_n:
                            errors.append(
                                f"per_tier[{tname!r}].by_n[{nk!r}].exhausted {st.get('exhausted')} != expected {exp_ex_n}"
                            )
                exp_tier_ex = any(
                    bool((by_n.get(nk) or {}).get("exhausted")) for nk in exp_req_n
                )
                if bool(tst.get("exhausted")) != exp_tier_ex:
                    errors.append(
                        f"per_tier[{tname!r}].exhausted {tst.get('exhausted')} != any(by_n.exhausted) {exp_tier_ex}"
                    )
                if tst.get("attempts_total") != t_attempts:
                    errors.append(f"per_tier[{tname!r}].attempts_total != sum(by_n.attempts_total)")
                tot_attempts += t_attempts
                if tst.get("skip_counts") != dict(sorted(t_skip_agg.items())):
                    errors.append(f"per_tier[{tname!r}].skip_counts != sum(by_n.skip_counts)")
                k_dist_t = Counter(str(r.get("n_injected_errors")) for r in tier_rows)
                if tst.get("k_distribution") != dict(sorted(k_dist_t.items())):
                    errors.append(f"per_tier[{tname!r}].k_distribution != actual rows")
                ops_dist_t = Counter(o for r in tier_rows for o in (r.get("perturbation_ops") or []))
                if tst.get("ops_distribution") != dict(sorted(ops_dist_t.items())):
                    errors.append(f"per_tier[{tname!r}].ops_distribution != actual rows")
                combos_t = Counter("+".join(r.get("perturbation_ops") or []) for r in tier_rows)
                if tst.get("ops_combo_counts") != dict(sorted(combos_t.items(), key=lambda kv: (-kv[1], kv[0]))):
                    errors.append(f"per_tier[{tname!r}].ops_combo_counts != actual rows")
                tbc = Counter(str(r.get("base_record_id")) for r in tier_rows)
                base_ids_all = [str(b.get("record_id")) for b in base_rows_all]
                if any(int((tst.get("per_base_counts") or {}).get(bid, 0)) != int(tbc.get(bid, 0)) for bid in base_ids_all):
                    errors.append(f"per_tier[{tname!r}].per_base_counts != actual rows")
                if tst.get("bases_covered") != sum(1 for v in tbc.values() if v > 0):
                    errors.append(f"per_tier[{tname!r}].bases_covered != bases with rows")
                exp_pba_t = {
                    bid: int(sum(int((by_n.get(str(n), {}).get("per_base_attempts") or {}).get(bid, 0))
                                 for n in t_targets))
                    for bid in base_ids_all
                }
                if tst.get("per_base_attempts") != exp_pba_t:
                    errors.append(f"per_tier[{tname!r}].per_base_attempts != sum(by_n.per_base_attempts)")
                if tst.get("pool_sizes") != _counts_pool_sizes(base_rows_all, languages, Counter(tbc)):
                    errors.append(f"per_tier[{tname!r}].pool_sizes != actual rows")
                exp_byl_t: dict[str, dict[str, int]] = {}
                for r in base_rows_all:
                    exp_byl_t.setdefault(str(r.get("lang")), {}).setdefault(str(r.get("base_tier")), 0)
                for r in tier_rows:
                    exp_byl_t[str(r.get("lang"))][str(r.get("base_tier"))] += 1
                if tst.get("by_lang") != exp_byl_t:
                    errors.append(f"per_tier[{tname!r}].by_lang != actual rows")
                if exp_enabled and not base_rows_all:
                    if tst.get("exhausted") is not True:
                        errors.append(f"per_tier[{tname!r}].exhausted must be true with no base rows")
                elif not exp_enabled and tst.get("exhausted") is not False:
                    errors.append(f"per_tier[{tname!r}].exhausted must be false when disabled")
            if per_n_flat != expected_flat:
                errors.append("manifest negatives.multi_perturbation.per_n != flattened per_tier.by_n")
            exp_mpool = _counts_pool_sizes(
                base_rows_all, languages,
                Counter(str(r.get("base_record_id")) for r in pert_rows if r.get("complexity") == "multi"),
            )
            if negs.get("multi_pool_sizes") != exp_mpool:
                errors.append("manifest negatives.multi_pool_sizes != actual multi rows")
            if mneg.get("total_shortfall") != tot_shortfall:
                errors.append("manifest negatives.multi_perturbation.total_shortfall != sum(per_tier.shortfall)")
            if mneg.get("total_requested") != sum(int(t.get("count", 0)) for t in st_cfg_v.values()):
                errors.append("manifest negatives.multi_perturbation.total_requested != sum(tier counts)")
            if mneg.get("attempts_total") != tot_attempts:
                errors.append("manifest negatives.multi_perturbation.attempts_total != sum(per_tier.attempts_total)")
            agg_skip_all: Counter = Counter()
            for tst in per_tier.values():
                if isinstance(tst, dict):
                    agg_skip_all.update({str(k): int(v) for k, v in (tst.get("skip_counts") or {}).items()})
            if mneg.get("skip_counts") != dict(sorted(agg_skip_all.items())):
                errors.append("manifest negatives.multi_perturbation.skip_counts != sum(per_tier.skip_counts)")
            if not exp_enabled and pert_rows:
                errors.append("strength-tier mode enabled=false must have no perturbed rows")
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

    # ---- LLM perturbation negatives block (new schema; absent on legacy datasets) ------------
    lneg = negs.get("llm_perturbation")
    llm_rows_all = [r for r in rows if r.get("candidate_kind") == "llm_perturbed"]
    if new_llm_schema and not isinstance(lneg, dict):
        errors.append("manifest negatives.llm_perturbation missing")
    if isinstance(lneg, dict) and llm_strength_mode:
        lcfg_v = lcfg if isinstance(lcfg, dict) else {}
        lops_cfg = lcfg_v.get("ops") if isinstance(lcfg_v.get("ops"), list) else llm_ops_cfg
        st_lcfg = llm_strength_cfg or {}
        if lneg.get("config") != lcfg_v:
            errors.append("manifest negatives.llm_perturbation.config != manifest config.llm_perturbation")
        if lneg.get("mode") != "strength_tiers":
            errors.append("manifest negatives.llm_perturbation.mode must be 'strength_tiers'")
        if lneg.get("enabled") != llm_enabled:
            errors.append("manifest negatives.llm_perturbation.enabled != config.llm_perturbation.enabled")
        if lneg.get("no_llm") != bool(cfg.get("no_llm")):
            errors.append("manifest negatives.llm_perturbation.no_llm != config.no_llm")
        if lneg.get("strength_tiers_config") != lcfg_v.get("strength_tiers"):
            errors.append("manifest negatives.llm_perturbation.strength_tiers_config != config strength_tiers")
        if lneg.get("strength_tiers") != lcfg_v.get("strength_tiers"):
            errors.append("manifest negatives.llm_perturbation.strength_tiers != config strength_tiers")
        if lneg.get("ops") != lops_cfg:
            errors.append("manifest negatives.llm_perturbation.ops != config.llm_perturbation.ops")
        if lneg.get("seed") != lcfg_v.get("seed"):
            errors.append("manifest negatives.llm_perturbation.seed != config.llm_perturbation.seed")
        if llm_verify_explicit and lneg.get("verify") != llm_verify:
            errors.append("manifest negatives.llm_perturbation.verify != config.llm_perturbation.verify")
        if grouped_schema or llm_base_tier_explicit or "base_tier" in lneg:
            if lneg.get("base_tier") != llm_base_tier:
                errors.append(
                    f"manifest negatives.llm_perturbation.base_tier {lneg.get('base_tier')!r} != "
                    f"effective config base_tier {llm_base_tier!r}"
                )
        eligible_ids_llm = [str(b.get("record_id")) for b in eligible_bases_llm]
        if lneg.get("base_rows_total") != len(eligible_bases_llm):
            errors.append(
                f"manifest negatives.llm_perturbation.base_rows_total != eligible base rows "
                f"(base_tier={llm_base_tier!r}, expected {len(eligible_bases_llm)})"
            )
        llm_active = llm_enabled and not bool(cfg.get("no_llm"))
        actual_single_llm = sum(1 for r in llm_rows_all if r.get("complexity") == "single")
        actual_multi_llm = sum(1 for r in llm_rows_all if r.get("complexity") == "multi")
        if lneg.get("total_generated") != len(llm_rows_all):
            errors.append("manifest negatives.llm_perturbation.total_generated != actual LLM rows")
        if lneg.get("total_generated_single") != actual_single_llm:
            errors.append("manifest negatives.llm_perturbation.total_generated_single != actual single LLM rows")
        if lneg.get("total_generated_multi") != actual_multi_llm:
            errors.append("manifest negatives.llm_perturbation.total_generated_multi != actual multi LLM rows")
        lper_tier = lneg.get("per_tier")
        if not isinstance(lper_tier, dict):
            errors.append("manifest negatives.llm_perturbation.per_tier missing")
            lper_tier = {}
        elif st_lcfg and set(lper_tier) != set(st_lcfg):
            errors.append(
                f"manifest negatives.llm_perturbation.per_tier keys {sorted(lper_tier)} != {sorted(st_lcfg)}"
            )
        lper_n_flat = lneg.get("per_n")
        if not isinstance(lper_n_flat, dict):
            errors.append("manifest negatives.llm_perturbation.per_n missing")
            lper_n_flat = {}
        ltargets = _strength_targets(st_lcfg, key="edits") if st_lcfg else {}
        expected_lflat: dict[str, dict[str, Any]] = {}
        usage_calls_v = usage.get("calls") or []
        usage_failures_v = failures_file if failures_file is not None else (usage.get("failures") or [])

        def _call_n_v(rid_v: Any) -> int | None:
            m_n = re.search(r":n(\d+):", str(rid_v or ""))
            return int(m_n.group(1)) if m_n else None

        def _call_counts_v(items_v: list[dict[str, Any]]) -> dict[str, int]:
            return {
                "requests": len(items_v),
                "accepted": sum(1 for c in items_v if c.get("status") == "accepted"),
                "skipped": sum(1 for c in items_v if c.get("status") == "skipped"),
                "rejected": sum(1 for c in items_v if c.get("status") == "rejected"),
            }

        tot_l_req = 0
        tot_l_short = 0
        tot_l_att = 0
        tot_l_vatt = 0
        for tname, tcfg_v in st_lcfg.items():
            tst = lper_tier.get(tname)
            if not isinstance(tst, dict):
                errors.append(f"llm_perturbation.per_tier[{tname!r}] missing/invalid")
                continue
            tlo, thi = int(tcfg_v["edits"][0]), int(tcfg_v["edits"][1])
            t_targets = ltargets[tname]
            if tst.get("tier") != tname:
                errors.append(f"llm per_tier[{tname!r}].tier mismatch")
            if tst.get("edits_range") != [tlo, thi]:
                errors.append(f"llm per_tier[{tname!r}].edits_range != config edits [{tlo}, {thi}]")
            if tst.get("count") != tcfg_v["count"]:
                errors.append(f"llm per_tier[{tname!r}].count != config count")
            if tst.get("requested") != int(tcfg_v["count"]):
                errors.append(f"llm per_tier[{tname!r}].requested != config count")
            exp_req_n = {str(n): int(v) for n, v in sorted(t_targets.items())}
            if tst.get("requested_by_n") != exp_req_n:
                errors.append(f"llm per_tier[{tname!r}].requested_by_n != even allocation of count")
            tier_rows = [r for r in llm_rows_all if r.get("perturbation_tier") == tname]
            gen_by_n = Counter(str(r.get("n_injected_errors")) for r in tier_rows)
            exp_gen_n = {str(n): int(gen_by_n.get(str(n), 0)) for n in sorted(t_targets)}
            if tst.get("generated_by_n") != exp_gen_n:
                errors.append(f"llm per_tier[{tname!r}].generated_by_n != actual rows")
            if tst.get("generated") != len(tier_rows):
                errors.append(f"llm per_tier[{tname!r}].generated != actual {len(tier_rows)}")
            exp_short_n = {
                str(n): (max(0, int(v) - int(gen_by_n.get(str(n), 0))) if llm_active else 0)
                for n, v in sorted(t_targets.items())
            }
            if tst.get("shortfall_by_n") != exp_short_n:
                errors.append(f"llm per_tier[{tname!r}].shortfall_by_n != requested_by_n - generated_by_n")
            if tst.get("shortfall") != sum(exp_short_n.values()):
                errors.append(f"llm per_tier[{tname!r}].shortfall mismatch")
            by_n = tst.get("by_n")
            if not isinstance(by_n, dict):
                errors.append(f"llm per_tier[{tname!r}].by_n missing")
                by_n = {}
            elif set(by_n) != set(exp_req_n):
                errors.append(f"llm per_tier[{tname!r}].by_n keys != tier edit range")
            t_att = 0
            t_vatt = 0
            t_skip: Counter = Counter()
            t_gen_calls = Counter()
            t_ver_calls = Counter()
            for n, target in sorted(t_targets.items()):
                nk = str(n)
                st = by_n.get(nk)
                if not isinstance(st, dict):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}] missing")
                    continue
                expected_lflat[nk] = st
                if st.get("tier") != tname or st.get("n") != n:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}] tier/n mismatch")
                if st.get("edits_range") != [tlo, thi]:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].edits_range mismatch")
                if st.get("requested") != int(target) or st.get("value") != int(target):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}] requested/value != target {target}")
                n_rows = [r for r in tier_rows if r.get("n_injected_errors") == n]
                gen = len(n_rows)
                if st.get("generated") != gen:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].generated != actual {gen}")
                exp_short_n1 = (max(0, int(target) - gen) if (llm_active and int(target) > 0) else 0)
                if st.get("shortfall") != exp_short_n1:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].shortfall != {exp_short_n1}")
                if not llm_active:
                    if gen != 0 or st.get("attempts_total") != 0 or st.get("combinations_attempted") != 0:
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}] must have no rows/attempts when disabled")
                    if st.get("disabled") is not True:
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].disabled must be true when disabled")
                total_possible = len(eligible_bases_llm) * (math.comb(len(lops_cfg), n) if len(lops_cfg) >= n else 0)
                if st.get("total_possible_combinations") != total_possible:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].total_possible_combinations mismatch")
                if st.get("combinations_per_base") != (math.comb(len(lops_cfg), n) if len(lops_cfg) >= n else 0):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].combinations_per_base mismatch")
                catt = st.get("combinations_attempted")
                if not isinstance(catt, int) or isinstance(catt, bool) or catt < gen or catt > total_possible:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].combinations_attempted invalid")
                    catt = gen
                if st.get("unattempted_combinations") != total_possible - catt:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].unattempted_combinations mismatch")
                if llm_active and int(target) == 0 and (
                    gen != 0 or catt != 0 or st.get("attempts_total") != 0
                ):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}] requested 0 must generate/attempt nothing")
                att = st.get("attempts_total")
                if not isinstance(att, int) or isinstance(att, bool) or att < 0:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].attempts_total invalid")
                    att = 0
                t_att += att
                skips = st.get("skip_counts")
                if not isinstance(skips, dict) or any(
                    not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in skips.values()
                ):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].skip_counts invalid")
                    skips = {}
                t_skip.update({str(k): int(v) for k, v in skips.items()})
                if sum(int(v) for v in skips.values()) != catt - gen:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}] skip_counts sum != combinations_attempted - generated")
                lcalls = st.get("llm_calls")
                if not isinstance(lcalls, dict):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].llm_calls missing")
                    lcalls = {}
                else:
                    for ck in ("requests", "accepted", "skipped", "rejected"):
                        if not isinstance(lcalls.get(ck), int) or isinstance(lcalls.get(ck), bool) or lcalls.get(ck, -1) < 0:
                            errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].llm_calls.{ck} invalid")
                    if lcalls.get("requests") != att:
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].llm_calls.requests != attempts_total")
                    if sum(int(lcalls.get(ck, 0) or 0) for ck in ("accepted", "skipped", "rejected")) != lcalls.get("requests"):
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].llm_calls statuses sum != requests")
                    t_gen_calls.update({ck: int(lcalls.get(ck, 0) or 0) for ck in ("requests", "accepted", "skipped", "rejected")})
                if isinstance(lcalls, dict) and isinstance(lcalls.get("accepted"), int):
                    if st.get("orphaned_accepted_calls") != max(0, int(lcalls["accepted"]) - n * gen):
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].orphaned_accepted_calls mismatch")
                vcalls = st.get("verify_calls")
                if not isinstance(vcalls, dict):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].verify_calls missing")
                    vcalls = {}
                else:
                    for ck in ("requests", "accepted", "skipped", "rejected"):
                        if not isinstance(vcalls.get(ck), int) or isinstance(vcalls.get(ck), bool) or vcalls.get(ck, -1) < 0:
                            errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].verify_calls.{ck} invalid")
                    if sum(int(vcalls.get(ck, 0) or 0) for ck in ("accepted", "skipped", "rejected")) != vcalls.get("requests"):
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].verify_calls statuses sum != requests")
                    t_ver_calls.update({ck: int(vcalls.get(ck, 0) or 0) for ck in ("requests", "accepted", "skipped", "rejected")})
                vatt = st.get("verify_attempts_total")
                if not isinstance(vatt, int) or isinstance(vatt, bool) or vatt < 0:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].verify_attempts_total invalid")
                    vatt = 0
                elif isinstance(vcalls, dict) and vatt != vcalls.get("requests"):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].verify_attempts_total != verify_calls.requests")
                t_vatt += vatt
                if not llm_verify and isinstance(vcalls, dict) and vcalls.get("requests") != 0:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].verify_calls must be zero when verify=false")
                if isinstance(vcalls, dict) and isinstance(vcalls.get("accepted"), int):
                    exp_v_orph = max(0, int(vcalls["accepted"]) - n * gen) if llm_verify else 0
                    if st.get("verify_orphaned_accepted_calls") != exp_v_orph:
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].verify_orphaned_accepted_calls mismatch")
                souts = st.get("sentence_attempt_outcomes")
                if isinstance(souts, dict):
                    if sum(int(v) for v in souts.values()) != att:
                        errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].sentence_attempt_outcomes sum != attempts_total")
                else:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].sentence_attempt_outcomes missing")
                if st.get("base_rows_total") != len(eligible_bases_llm):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].base_rows_total mismatch")
                pbc = st.get("per_base_counts") or {}
                pba = st.get("per_base_attempts") or {}
                pbca = st.get("per_base_combinations_attempted") or {}
                bc_actual = Counter(str(r.get("base_record_id")) for r in n_rows)
                ineligible_llm_bases = sorted(
                    str(bid) for bid in set(pbc) | set(pba) | set(pbca) if str(bid) not in set(eligible_ids_llm)
                )
                if ineligible_llm_bases:
                    errors.append(
                        f"llm per_tier[{tname!r}].by_n[{nk!r}] has entries for ineligible base(s): {ineligible_llm_bases[:5]}"
                    )
                if any(int(pbc.get(bid, 0)) != int(bc_actual.get(bid, 0)) for bid in eligible_ids_llm):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].per_base_counts != actual rows")
                if sum(int(v) for v in pbc.values()) != gen:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].per_base_counts sum != generated")
                if st.get("bases_covered") != sum(1 for v in bc_actual.values() if v > 0):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].bases_covered != bases with rows")
                if sum(int(v) for v in pba.values()) != att:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].per_base_attempts sum != attempts_total")
                if sum(int(v) for v in pbca.values()) != catt:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].per_base_combinations_attempted sum != combinations_attempted")
                k_dist = Counter(str(r.get("n_injected_errors")) for r in n_rows)
                if st.get("k_distribution") != dict(sorted(k_dist.items())):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].k_distribution != actual rows")
                ops_dist = Counter(
                    o[4:] for r in n_rows for o in (r.get("perturbation_ops") or []) if str(o).startswith("llm_")
                )
                if st.get("ops_distribution") != dict(sorted(ops_dist.items())):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].ops_distribution != actual rows")
                combo_cnt = Counter(
                    "+".join(str(o)[4:] for o in (r.get("perturbation_ops") or [])) for r in n_rows
                )
                if st.get("ops_combo_counts") != dict(sorted(combo_cnt.items(), key=lambda kv: (-kv[1], kv[0]))):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].ops_combo_counts != actual rows")
                if st.get("pool_sizes") != _counts_pool_sizes(eligible_bases_llm, languages, Counter(bc_actual)):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].pool_sizes != actual rows")
                exp_byl_n: dict[str, dict[str, int]] = {}
                for r in eligible_bases_llm:
                    exp_byl_n.setdefault(str(r.get("lang")), {}).setdefault(str(r.get("base_tier")), 0)
                for r in n_rows:
                    exp_byl_n.setdefault(str(r.get("lang")), {}).setdefault(str(r.get("base_tier")), 0)
                    exp_byl_n[str(r.get("lang"))][str(r.get("base_tier"))] += 1
                if st.get("by_lang") != exp_byl_n:
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].by_lang != actual rows")
                if not isinstance(st.get("exhausted"), bool):
                    errors.append(f"llm per_tier[{tname!r}].by_n[{nk!r}].exhausted must be boolean")
                else:
                    if not llm_active or int(target) == 0:
                        exp_ex_l = False
                    elif not eligible_bases_llm:
                        exp_ex_l = True
                    else:
                        exp_ex_l = bool(exp_short_n1 > 0 or catt >= total_possible)
                    if bool(st.get("exhausted")) != exp_ex_l:
                        errors.append(
                            f"llm per_tier[{tname!r}].by_n[{nk!r}].exhausted {st.get('exhausted')} != expected {exp_ex_l}"
                        )
            exp_tier_ex_l = any(bool((by_n.get(nk) or {}).get("exhausted")) for nk in exp_req_n)
            if bool(tst.get("exhausted")) != exp_tier_ex_l:
                errors.append(
                    f"llm per_tier[{tname!r}].exhausted {tst.get('exhausted')} != any(by_n.exhausted) {exp_tier_ex_l}"
                )
            tot_l_req += int(tcfg_v["count"])
            tot_l_short += sum(exp_short_n.values())
            tot_l_att += t_att
            tot_l_vatt += t_vatt
            agg_sout_t: Counter = Counter()
            for st_n in by_n.values():
                if isinstance(st_n, dict) and isinstance(st_n.get("sentence_attempt_outcomes"), dict):
                    agg_sout_t.update({
                        str(ok): int(ov) for ok, ov in st_n["sentence_attempt_outcomes"].items()
                    })
            if tst.get("sentence_attempt_outcomes") != dict(sorted(agg_sout_t.items())):
                errors.append(
                    f"llm per_tier[{tname!r}].sentence_attempt_outcomes != sum(by_n.sentence_attempt_outcomes)"
                )
            range_ns = set(range(tlo, thi + 1))
            tier_calls_u = [
                c for c in usage_calls_v
                if c.get("kind") in ("llm_perturb", "llm_perturb_verify")
                and _call_n_v(c.get("request_id")) in range_ns
            ]
            tier_gen_u = [c for c in tier_calls_u if c.get("kind") == "llm_perturb"]
            tier_ver_u = [c for c in tier_calls_u if c.get("kind") == "llm_perturb_verify"]
            exp_gen_calls_v = _call_counts_v(tier_gen_u)
            exp_ver_calls_v = _call_counts_v(tier_ver_u)
            if tst.get("llm_calls") != exp_gen_calls_v:
                errors.append(f"llm per_tier[{tname!r}].llm_calls != actual usage calls")
            if tst.get("verify_calls") != exp_ver_calls_v:
                errors.append(f"llm per_tier[{tname!r}].verify_calls != actual usage calls")
            tier_edit_rids_v = {
                str((ed.get("provenance") or {}).get("request_id"))
                for r in tier_rows
                for ed in (((r.get("annotations") or {}).get("llm") or {}).get("edits") or [])
                if isinstance(ed, dict)
            }
            tier_ver_rids_v = {
                str((ed.get("verifier") or {}).get("request_id"))
                for r in tier_rows
                for ed in (((r.get("annotations") or {}).get("llm") or {}).get("edits") or [])
                if isinstance(ed, dict) and isinstance(ed.get("verifier"), dict)
            }
            accepted_gen_ids_v = [
                str(c.get("request_id")) for c in tier_gen_u if c.get("status") == "accepted"
            ]
            accepted_ver_ids_v = [
                str(c.get("request_id")) for c in tier_ver_u if c.get("status") == "accepted"
            ]
            exp_orphan_ids_v = [rid for rid in accepted_gen_ids_v if rid not in tier_edit_rids_v]
            exp_ver_orphan_ids_v = [rid for rid in accepted_ver_ids_v if rid not in tier_ver_rids_v]
            if tst.get("orphaned_request_ids") != exp_orphan_ids_v:
                errors.append(
                    f"llm per_tier[{tname!r}].orphaned_request_ids != actual accepted orphan calls"
                )
            if tst.get("verify_orphaned_request_ids") != exp_ver_orphan_ids_v:
                errors.append(
                    f"llm per_tier[{tname!r}].verify_orphaned_request_ids != actual accepted orphan verify calls"
                )
            if tst.get("orphaned_accepted_calls") != len(exp_orphan_ids_v):
                errors.append(
                    f"llm per_tier[{tname!r}].orphaned_accepted_calls {tst.get('orphaned_accepted_calls')!r} "
                    f"!= actual {len(exp_orphan_ids_v)}"
                )
            if tst.get("verify_orphaned_accepted_calls") != len(exp_ver_orphan_ids_v):
                errors.append(
                    f"llm per_tier[{tname!r}].verify_orphaned_accepted_calls "
                    f"{tst.get('verify_orphaned_accepted_calls')!r} != actual {len(exp_ver_orphan_ids_v)}"
                )
            exp_tier_cs_v = {
                **exp_gen_calls_v,
                "accepted_row_edits": len(tier_edit_rids_v),
                "orphaned_accepted_calls": len(exp_orphan_ids_v),
                "orphaned_request_ids": exp_orphan_ids_v,
                "generation": {
                    **exp_gen_calls_v,
                    "accepted_row_edits": len(tier_edit_rids_v),
                    "orphaned_accepted_calls": len(exp_orphan_ids_v),
                    "orphaned_request_ids": exp_orphan_ids_v,
                },
                "verification": {
                    **exp_ver_calls_v,
                    "accepted_row_verifications": len(tier_ver_rids_v),
                    "orphaned_accepted_calls": len(exp_ver_orphan_ids_v),
                    "orphaned_request_ids": exp_ver_orphan_ids_v,
                },
            }
            if tst.get("call_summary") != exp_tier_cs_v:
                errors.append(
                    f"llm per_tier[{tname!r}].call_summary != recomputed actual calls/edits"
                )
            exp_fail_v = sum(
                1 for f in usage_failures_v
                if f.get("kind") in ("llm_perturb", "llm_perturb_verify")
                and f.get("n_errors") in range_ns
            )
            if tst.get("failure_records") != exp_fail_v:
                errors.append(
                    f"llm per_tier[{tname!r}].failure_records {tst.get('failure_records')!r} != actual {exp_fail_v}"
                )
            if tst.get("attempts_total") != t_att:
                errors.append(f"llm per_tier[{tname!r}].attempts_total != sum(by_n.attempts_total)")
            if tst.get("verify_attempts_total") != t_vatt:
                errors.append(f"llm per_tier[{tname!r}].verify_attempts_total != sum(by_n.verify_attempts_total)")
            if tst.get("skip_counts") != dict(sorted(t_skip.items())):
                errors.append(f"llm per_tier[{tname!r}].skip_counts != sum(by_n.skip_counts)")
            if tst.get("llm_calls") != {
                ck: int(t_gen_calls.get(ck, 0)) for ck in ("requests", "accepted", "skipped", "rejected")
            }:
                errors.append(f"llm per_tier[{tname!r}].llm_calls != sum(by_n.llm_calls)")
            if tst.get("verify_calls") != {
                ck: int(t_ver_calls.get(ck, 0)) for ck in ("requests", "accepted", "skipped", "rejected")
            }:
                errors.append(f"llm per_tier[{tname!r}].verify_calls != sum(by_n.verify_calls)")
            if tst.get("orphaned_accepted_calls") != sum(
                int((by_n.get(nk) or {}).get("orphaned_accepted_calls", 0)) for nk in by_n
            ):
                errors.append(f"llm per_tier[{tname!r}].orphaned_accepted_calls != sum(by_n)")
            if tst.get("verify_orphaned_accepted_calls") != sum(
                int((by_n.get(nk) or {}).get("verify_orphaned_accepted_calls", 0)) for nk in by_n
            ):
                errors.append(f"llm per_tier[{tname!r}].verify_orphaned_accepted_calls != sum(by_n)")
            tbc = Counter(str(r.get("base_record_id")) for r in tier_rows)
            if any(int((tst.get("per_base_counts") or {}).get(bid, 0)) != int(tbc.get(bid, 0))
                   for bid in eligible_ids_llm):
                errors.append(f"llm per_tier[{tname!r}].per_base_counts != actual rows")
            if tst.get("bases_covered") != sum(1 for v in tbc.values() if v > 0):
                errors.append(f"llm per_tier[{tname!r}].bases_covered != bases with rows")
            exp_pba_t = {
                bid: int(sum(int((by_n.get(str(n), {}).get("per_base_attempts") or {}).get(bid, 0))
                             for n in t_targets))
                for bid in eligible_ids_llm
            }
            if tst.get("per_base_attempts") != exp_pba_t:
                errors.append(f"llm per_tier[{tname!r}].per_base_attempts != sum(by_n)")
            if tst.get("pool_sizes") != _counts_pool_sizes(eligible_bases_llm, languages, Counter(tbc)):
                errors.append(f"llm per_tier[{tname!r}].pool_sizes != actual rows")
            exp_byl_t: dict[str, dict[str, int]] = {}
            for r in eligible_bases_llm:
                exp_byl_t.setdefault(str(r.get("lang")), {}).setdefault(str(r.get("base_tier")), 0)
            for r in tier_rows:
                exp_byl_t[str(r.get("lang"))][str(r.get("base_tier"))] += 1
            if tst.get("by_lang") != exp_byl_t:
                errors.append(f"llm per_tier[{tname!r}].by_lang != actual rows")
            k_dist_t = Counter(str(r.get("n_injected_errors")) for r in tier_rows)
            if tst.get("k_distribution") != dict(sorted(k_dist_t.items())):
                errors.append(f"llm per_tier[{tname!r}].k_distribution != actual rows")
            ops_dist_t = Counter(
                o[4:] for r in tier_rows for o in (r.get("perturbation_ops") or []) if str(o).startswith("llm_")
            )
            if tst.get("ops_distribution") != dict(sorted(ops_dist_t.items())):
                errors.append(f"llm per_tier[{tname!r}].ops_distribution != actual rows")
            combos_t = Counter(
                "+".join(str(o)[4:] for o in (r.get("perturbation_ops") or [])) for r in tier_rows
            )
            if tst.get("ops_combo_counts") != dict(sorted(combos_t.items(), key=lambda kv: (-kv[1], kv[0]))):
                errors.append(f"llm per_tier[{tname!r}].ops_combo_counts != actual rows")
        if lper_n_flat != expected_lflat:
            errors.append("manifest negatives.llm_perturbation.per_n != flattened per_tier.by_n")
        for field_l, exp_l in (
            ("total_requested", tot_l_req), ("total_shortfall", tot_l_short),
            ("attempts_total", tot_l_att), ("verify_attempts_total", tot_l_vatt),
        ):
            if lneg.get(field_l) != exp_l:
                errors.append(
                    f"manifest negatives.llm_perturbation.{field_l} {lneg.get(field_l)!r} != {exp_l}"
                )
        if not isinstance(lneg.get("call_summary"), dict):
            errors.append("manifest negatives.llm_perturbation.call_summary missing")
        else:
            cs_v = lneg["call_summary"]
            for ck in ("requests", "accepted", "skipped", "rejected", "accepted_row_edits",
                       "orphaned_accepted_calls", "orphaned_request_ids"):
                if ck not in cs_v:
                    errors.append(f"manifest negatives.llm_perturbation.call_summary.{ck} missing")
        # call_summary structure checks shared with counts branch below
    if isinstance(lneg, dict) and not llm_strength_mode:
        lcfg_v = lcfg if isinstance(lcfg, dict) else {}
        lcounts_cfg = lcfg_v.get("counts") if isinstance(lcfg_v.get("counts"), dict) else {}
        lops_cfg = lcfg_v.get("ops") if isinstance(lcfg_v.get("ops"), list) else llm_ops_cfg
        if lneg.get("config") != lcfg_v:
            errors.append("manifest negatives.llm_perturbation.config != manifest config.llm_perturbation")
        if lneg.get("mode") != "counts":
            errors.append("manifest negatives.llm_perturbation.mode must be 'counts'")
        if lneg.get("enabled") != llm_enabled:
            errors.append("manifest negatives.llm_perturbation.enabled != config.llm_perturbation.enabled")
        if lneg.get("no_llm") != bool(cfg.get("no_llm")):
            errors.append("manifest negatives.llm_perturbation.no_llm != config.no_llm")
        if lneg.get("counts") != lcounts_cfg:
            errors.append("manifest negatives.llm_perturbation.counts != config.llm_perturbation.counts")
        if lneg.get("ops") != lops_cfg:
            errors.append("manifest negatives.llm_perturbation.ops != config.llm_perturbation.ops")
        if lneg.get("seed") != lcfg_v.get("seed"):
            errors.append("manifest negatives.llm_perturbation.seed != config.llm_perturbation.seed")
        if llm_verify_explicit and lneg.get("verify") != llm_verify:
            errors.append("manifest negatives.llm_perturbation.verify != config.llm_perturbation.verify")
        if grouped_schema or llm_base_tier_explicit or "base_tier" in lneg:
            if lneg.get("base_tier") != llm_base_tier:
                errors.append(
                    f"manifest negatives.llm_perturbation.base_tier {lneg.get('base_tier')!r} != "
                    f"effective config base_tier {llm_base_tier!r}"
                )
        if lneg.get("base_rows_total") != len(eligible_bases_llm):
            errors.append(
                f"manifest negatives.llm_perturbation.base_rows_total != eligible base rows "
                f"(base_tier={llm_base_tier!r}, expected {len(eligible_bases_llm)})"
            )
        lper_n = lneg.get("per_n")
        if not isinstance(lper_n, dict):
            errors.append("manifest negatives.llm_perturbation.per_n missing")
            lper_n = {}
        elif llm_counts_valid is not None and set(lper_n) != set(llm_counts_valid):
            errors.append("manifest negatives.llm_perturbation.per_n keys != config counts keys")
        llm_active = llm_enabled and not bool(cfg.get("no_llm"))
        actual_single_llm = sum(1 for r in llm_rows_all if r.get("complexity") == "single")
        actual_multi_llm = sum(1 for r in llm_rows_all if r.get("complexity") == "multi")
        if lneg.get("total_generated") != len(llm_rows_all):
            errors.append("manifest negatives.llm_perturbation.total_generated != actual LLM rows")
        if lneg.get("total_generated_single") != actual_single_llm:
            errors.append("manifest negatives.llm_perturbation.total_generated_single != actual single LLM rows")
        if lneg.get("total_generated_multi") != actual_multi_llm:
            errors.append("manifest negatives.llm_perturbation.total_generated_multi != actual multi LLM rows")
        if not llm_active:
            if llm_rows_all:
                errors.append(
                    "manifest negatives.llm_perturbation: no LLM rows allowed when llm_perturbation disabled or --no-llm"
                )
            for n_key, st in lper_n.items():
                if isinstance(st, dict):
                    if st.get("generated") != 0:
                        errors.append(f"llm per_n[{n_key}].generated must be 0 when disabled/no_llm")
                    if st.get("attempts_total") != 0 or st.get("combinations_attempted") != 0:
                        errors.append(f"llm per_n[{n_key}] must have no attempts/combinations when disabled/no_llm")
                    if st.get("disabled") is not True:
                        errors.append(f"llm per_n[{n_key}].disabled must be true when disabled/no_llm")
        else:
            for n_key in sorted(lper_n, key=lambda x: int(x) if str(x).isdigit() else 999):
                st = lper_n[n_key]
                if not isinstance(st, dict):
                    errors.append(f"llm per_n[{n_key}] is not an object")
                    continue
                try:
                    n = int(n_key)
                except (TypeError, ValueError):
                    errors.append(f"llm per_n key {n_key!r} invalid")
                    continue
                exp_val = lcounts_cfg.get(str(n), lcounts_cfg.get(n))
                exp_mode = "all" if exp_val == "all" else "numeric"
                if st.get("n") != n:
                    errors.append(f"llm per_n[{n_key}].n mismatch")
                if st.get("mode") != exp_mode:
                    errors.append(f"llm per_n[{n_key}].mode {st.get('mode')!r} != {exp_mode!r}")
                if st.get("value") != exp_val or st.get("requested") != exp_val:
                    errors.append(f"llm per_n[{n_key}] value/requested != config value {exp_val!r}")
                n_rows = [r for r in llm_rows_all if r.get("n_injected_errors") == n]
                gen = len(n_rows)
                if st.get("generated") != gen:
                    errors.append(f"llm per_n[{n_key}].generated {st.get('generated')} != actual {gen} rows")
                combos_per_base = math.comb(len(lops_cfg), n) if n <= len(lops_cfg) else 0
                total_possible = len(eligible_bases_llm) * combos_per_base
                if st.get("combinations_per_base") != combos_per_base:
                    errors.append(f"llm per_n[{n_key}].combinations_per_base mismatch")
                if st.get("total_possible_combinations") != total_possible:
                    errors.append(f"llm per_n[{n_key}].total_possible_combinations != {total_possible}")
                if exp_mode == "all":
                    if st.get("shortfall") != 0:
                        errors.append(f"llm per_n[{n_key}].shortfall must be 0 in all mode")
                    if st.get("exhausted") is not True:
                        errors.append(f"llm per_n[{n_key}].exhausted must be true in all mode")
                    if st.get("combinations_attempted") != total_possible:
                        errors.append(f"llm per_n[{n_key}] all mode must attempt every combination once")
                    if st.get("unattempted_combinations") != 0:
                        errors.append(f"llm per_n[{n_key}] all mode must have 0 unattempted combinations")
                elif exp_val is not None:
                    want = int(exp_val)
                    if gen > want:
                        errors.append(f"llm per_n[{n_key}] generated {gen} exceeds requested {want}")
                    exp_short = max(0, want - gen)
                    if st.get("shortfall") != exp_short:
                        errors.append(f"llm per_n[{n_key}].shortfall {st.get('shortfall')} != {exp_short}")
                    catt0 = st.get("combinations_attempted")
                    if not isinstance(catt0, int) or isinstance(catt0, bool) or catt0 < 0 or catt0 > total_possible:
                        errors.append(f"llm per_n[{n_key}].combinations_attempted invalid")
                        catt0 = 0
                    if st.get("unattempted_combinations") != total_possible - catt0:
                        errors.append(f"llm per_n[{n_key}].unattempted_combinations mismatch")
                    exp_exhausted = bool(exp_short > 0 or catt0 >= total_possible)
                    if bool(st.get("exhausted")) != exp_exhausted:
                        errors.append(f"llm per_n[{n_key}].exhausted {st.get('exhausted')} != {exp_exhausted}")
                    if want == 0 and (gen != 0 or catt0 != 0 or st.get("attempts_total") != 0):
                        errors.append(f"llm per_n[{n_key}] requested 0 must generate/attempt nothing")
                catt = st.get("combinations_attempted")
                if not isinstance(catt, int) or isinstance(catt, bool) or catt < gen or catt > total_possible:
                    errors.append(f"llm per_n[{n_key}].combinations_attempted invalid (< generated or > possible)")
                    catt = gen
                attempts = st.get("attempts_total")
                if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 0:
                    errors.append(f"llm per_n[{n_key}].attempts_total invalid")
                    attempts = 0
                if st.get("base_rows_total") != len(eligible_bases_llm):
                    errors.append(
                        f"llm per_n[{n_key}].base_rows_total {st.get('base_rows_total')!r} != eligible base rows "
                        f"{len(eligible_bases_llm)}"
                    )
                pbc = st.get("per_base_counts") or {}
                pba = st.get("per_base_attempts") or {}
                pbca = st.get("per_base_combinations_attempted") or {}
                bc_actual = Counter(str(r.get("base_record_id")) for r in n_rows)
                ineligible_llm_bases = sorted(
                    str(bid) for bid in set(pbc) | set(pba) | set(pbca) if str(bid) not in set(llm_base_ids)
                )
                if ineligible_llm_bases:
                    errors.append(
                        f"llm per_n[{n_key}] has entries for ineligible base(s) under "
                        f"base_tier={llm_base_tier!r}: {ineligible_llm_bases[:5]}"
                    )
                if any(int(pbc.get(bid, 0)) != int(bc_actual.get(bid, 0)) for bid in llm_base_ids):
                    errors.append(f"llm per_n[{n_key}].per_base_counts != actual rows")
                if sum(int(v) for v in pbc.values()) != gen:
                    errors.append(f"llm per_n[{n_key}].per_base_counts sum != generated")
                if st.get("bases_covered") != sum(1 for v in bc_actual.values() if v > 0):
                    errors.append(f"llm per_n[{n_key}].bases_covered != bases with rows")
                if sum(int(v) for v in pba.values()) != attempts:
                    errors.append(f"llm per_n[{n_key}].per_base_attempts sum != attempts_total")
                if sum(int(v) for v in pbca.values()) != catt:
                    errors.append(f"llm per_n[{n_key}].per_base_combinations_attempted sum != combinations_attempted")
                skips = st.get("skip_counts")
                if not isinstance(skips, dict) or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in skips.values()):
                    errors.append(f"llm per_n[{n_key}].skip_counts invalid")
                    skips = {}
                if sum(int(v) for v in skips.values()) != catt - gen:
                    errors.append(f"llm per_n[{n_key}] skip_counts sum != combinations_attempted - generated")
                lcalls = st.get("llm_calls")
                if not isinstance(lcalls, dict):
                    errors.append(f"llm per_n[{n_key}].llm_calls missing")
                    lcalls = {}
                else:
                    for ck in ("requests", "accepted", "skipped", "rejected"):
                        if not isinstance(lcalls.get(ck), int) or isinstance(lcalls.get(ck), bool) or lcalls.get(ck, -1) < 0:
                            errors.append(f"llm per_n[{n_key}].llm_calls.{ck} invalid")
                    if lcalls.get("requests") != attempts:
                        errors.append(f"llm per_n[{n_key}].llm_calls.requests != attempts_total")
                    if sum(int(lcalls.get(ck, 0) or 0) for ck in ("accepted", "skipped", "rejected")) != lcalls.get("requests"):
                        errors.append(f"llm per_n[{n_key}].llm_calls statuses sum != requests")
                souts = st.get("sentence_attempt_outcomes")
                if isinstance(souts, dict):
                    if sum(int(v) for v in souts.values()) != attempts:
                        errors.append(f"llm per_n[{n_key}].sentence_attempt_outcomes sum != attempts_total")
                else:
                    errors.append(f"llm per_n[{n_key}].sentence_attempt_outcomes missing")
                if isinstance(lcalls, dict) and isinstance(lcalls.get("accepted"), int):
                    exp_orph = max(0, int(lcalls.get("accepted", 0)) - n * gen)
                    if st.get("orphaned_accepted_calls") != exp_orph:
                        errors.append(f"llm per_n[{n_key}].orphaned_accepted_calls != accepted calls - row edits")
                if llm_verify_explicit:
                    vcalls = st.get("verify_calls")
                    if not isinstance(vcalls, dict):
                        errors.append(f"llm per_n[{n_key}].verify_calls missing")
                        vcalls = {}
                    else:
                        for ck in ("requests", "accepted", "skipped", "rejected"):
                            if not isinstance(vcalls.get(ck), int) or isinstance(vcalls.get(ck), bool) or vcalls.get(ck, -1) < 0:
                                errors.append(f"llm per_n[{n_key}].verify_calls.{ck} invalid")
                        if sum(int(vcalls.get(ck, 0) or 0) for ck in ("accepted", "skipped", "rejected")) != vcalls.get("requests"):
                            errors.append(f"llm per_n[{n_key}].verify_calls statuses sum != requests")
                    vatt = st.get("verify_attempts_total")
                    if not isinstance(vatt, int) or isinstance(vatt, bool) or vatt < 0:
                        errors.append(f"llm per_n[{n_key}].verify_attempts_total invalid")
                    elif isinstance(vcalls, dict) and vatt != vcalls.get("requests"):
                        errors.append(f"llm per_n[{n_key}].verify_attempts_total != verify_calls.requests")
                    if not llm_verify and isinstance(vcalls, dict) and vcalls.get("requests") != 0:
                        errors.append(f"llm per_n[{n_key}].verify_calls must be zero when verify=false")
                    if isinstance(vcalls, dict) and isinstance(vcalls.get("accepted"), int):
                        exp_v_orph = max(0, int(vcalls.get("accepted", 0)) - n * gen) if llm_verify else 0
                        if st.get("verify_orphaned_accepted_calls") != exp_v_orph:
                            errors.append(
                                f"llm per_n[{n_key}].verify_orphaned_accepted_calls != accepted verifier calls - row verifications"
                            )
                k_dist = Counter(str(int(r.get("n_injected_errors", 0))) for r in n_rows)
                if st.get("k_distribution") != dict(sorted(k_dist.items())):
                    errors.append(f"llm per_n[{n_key}].k_distribution != actual rows")
                ops_dist = Counter(
                    o[4:] for r in n_rows for o in (r.get("perturbation_ops") or []) if str(o).startswith("llm_")
                )
                if st.get("ops_distribution") != dict(sorted(ops_dist.items())):
                    errors.append(f"llm per_n[{n_key}].ops_distribution != actual rows")
                combo_cnt = Counter(
                    "+".join(str(o)[4:] for o in (r.get("perturbation_ops") or [])) for r in n_rows
                )
                if st.get("ops_combo_counts") != dict(sorted(combo_cnt.items(), key=lambda kv: (-kv[1], kv[0]))):
                    errors.append(f"llm per_n[{n_key}].ops_combo_counts != actual rows")
                exp_pool = _counts_pool_sizes(eligible_bases_llm, languages, Counter(bc_actual))
                if st.get("pool_sizes") != exp_pool:
                    errors.append(f"llm per_n[{n_key}].pool_sizes != actual rows")
                exp_by_lang: dict[str, dict[str, int]] = {}
                for r in eligible_bases_llm:
                    exp_by_lang.setdefault(str(r.get("lang")), {}).setdefault(str(r.get("base_tier")), 0)
                for r in n_rows:
                    _lg_r, _tier_r = str(r.get("lang")), str(r.get("base_tier"))
                    exp_by_lang.setdefault(_lg_r, {}).setdefault(_tier_r, 0)
                    exp_by_lang[_lg_r][_tier_r] += 1
                if st.get("by_lang") != exp_by_lang:
                    errors.append(f"llm per_n[{n_key}].by_lang != actual rows")
            # rows whose n is not configured in per_n
            for r in llm_rows_all:
                nk = str(r.get("n_injected_errors"))
                if nk not in lper_n:
                    errors.append(f"{r.get('record_id')}: LLM row error count {nk} missing from llm_perturbation.per_n")
        cs = lneg.get("call_summary")
        if not isinstance(cs, dict):
            errors.append("manifest negatives.llm_perturbation.call_summary missing")
        else:
            row_edit_count = sum(
                len(((r.get("annotations") or {}).get("llm") or {}).get("edits") or []) for r in llm_rows_all
            )
            if cs.get("accepted_row_edits") != row_edit_count:
                errors.append("manifest negatives.llm_perturbation.call_summary.accepted_row_edits != row edits")
            if cs.get("orphaned_accepted_calls") != lneg.get("orphaned_accepted_calls"):
                errors.append("manifest negatives.llm_perturbation orphan count mismatch with call_summary")
            if cs.get("orphaned_request_ids") != lneg.get("orphaned_request_ids"):
                errors.append("manifest negatives.llm_perturbation orphan request_ids mismatch with call_summary")
            if llm_verify_explicit:
                gen_sum = cs.get("generation")
                if not isinstance(gen_sum, dict):
                    errors.append("manifest negatives.llm_perturbation.call_summary.generation missing")
                else:
                    for ck in ("requests", "accepted", "skipped", "rejected", "accepted_row_edits",
                               "orphaned_accepted_calls", "orphaned_request_ids"):
                        if gen_sum.get(ck) != cs.get(ck):
                            errors.append(
                                f"manifest negatives.llm_perturbation.call_summary.generation.{ck} != flat summary"
                            )
                ver_sum = cs.get("verification")
                if not isinstance(ver_sum, dict):
                    errors.append("manifest negatives.llm_perturbation.call_summary.verification missing")
                else:
                    for ck in ("requests", "accepted", "skipped", "rejected"):
                        if not isinstance(ver_sum.get(ck), int) or isinstance(ver_sum.get(ck), bool) or ver_sum.get(ck, -1) < 0:
                            errors.append(
                                f"manifest negatives.llm_perturbation.call_summary.verification.{ck} invalid"
                            )
                    if sum(int(ver_sum.get(ck, 0) or 0) for ck in ("accepted", "skipped", "rejected")) != ver_sum.get("requests"):
                        errors.append(
                            "manifest negatives.llm_perturbation.call_summary.verification statuses sum != requests"
                        )
                    if ver_sum.get("orphaned_accepted_calls") != lneg.get("verify_orphaned_accepted_calls"):
                        errors.append(
                            "manifest negatives.llm_perturbation verification orphan count mismatch with call_summary"
                        )
                    if ver_sum.get("orphaned_request_ids") != lneg.get("verify_orphaned_request_ids"):
                        errors.append(
                            "manifest negatives.llm_perturbation verification orphan request_ids mismatch with call_summary"
                        )
                    row_ver_count = sum(
                        1 for r in llm_rows_all
                        for ed in (((r.get("annotations") or {}).get("llm") or {}).get("edits") or [])
                        if isinstance(ed, dict) and isinstance(ed.get("verifier"), dict)
                    )
                    if ver_sum.get("accepted_row_verifications") != row_ver_count:
                        errors.append(
                            "manifest negatives.llm_perturbation.call_summary.verification.accepted_row_verifications != row verifications"
                        )
    # ---- RTT perturbation negatives block ----------------------------------------------------
    rtt_neg_info = negs.get("rtt_perturbation")
    if rtt_cfg_present and not isinstance(rtt_neg_info, dict):
        errors.append("manifest negatives.rtt_perturbation missing")
    if isinstance(rtt_neg_info, dict):
        if rtt_cfg_present:
            if rtt_neg_info.get("config") != rcfg:
                errors.append("manifest negatives.rtt_perturbation.config != manifest config.rtt_perturbation")
            if rtt_neg_info.get("enabled") != rtt_enabled:
                errors.append("manifest negatives.rtt_perturbation.enabled != config.rtt_perturbation.enabled")
            if rtt_neg_info.get("count") != rtt_count:
                errors.append("manifest negatives.rtt_perturbation.count != config.rtt_perturbation.count")
            if rtt_neg_info.get("base_tier") != rtt_base_tier:
                errors.append("manifest negatives.rtt_perturbation.base_tier != config.rtt_perturbation.base_tier")
            if rtt_neg_info.get("provider") != "argos":
                errors.append("manifest negatives.rtt_perturbation.provider must be 'argos'")
            if rtt_neg_info.get("pivots") != rtt_pivots:
                errors.append("manifest negatives.rtt_perturbation.pivots != config.rtt_perturbation.pivots")
            if rtt_typed_cfg and rtt_neg_info.get("max_attempts_per_row") != rtt_max_attempts:
                errors.append(
                    f"manifest negatives.rtt_perturbation.max_attempts_per_row {rtt_neg_info.get('max_attempts_per_row')!r} "
                    f"!= config {rtt_max_attempts}"
                )
        active_rtt = rtt_enabled and rtt_count > 0
        if rtt_neg_info.get("total_generated") != len(rtt_rows_c):
            errors.append("manifest negatives.rtt_perturbation.total_generated != actual RTT rows")
        exp_total_requested = rtt_count * len(docs) if active_rtt else 0
        if rtt_neg_info.get("total_requested") != exp_total_requested:
            errors.append(
                f"manifest negatives.rtt_perturbation.total_requested {rtt_neg_info.get('total_requested')!r} "
                f"!= {exp_total_requested}"
            )
        if rtt_neg_info.get("total_shortfall") != max(0, exp_total_requested - len(rtt_rows_c)):
            errors.append("manifest negatives.rtt_perturbation.total_shortfall != requested - generated")
        if rtt_neg_info.get("docs_total") != len(docs):
            errors.append("manifest negatives.rtt_perturbation.docs_total != document count")
        if rtt_neg_info.get("docs_covered") != len({str(r.get("doc_id")) for r in rtt_rows_c}):
            errors.append("manifest negatives.rtt_perturbation.docs_covered != docs with RTT rows")
        exp_by_pivot = dict(sorted(Counter(str(r.get("perturbation", ""))[4:] for r in rtt_rows_c).items()))
        exp_by_lang = dict(sorted(Counter(str(r.get("lang")) for r in rtt_rows_c).items()))
        exp_by_tier = dict(sorted(Counter(str(r.get("base_tier")) for r in rtt_rows_c).items()))
        if rtt_neg_info.get("by_pivot") != exp_by_pivot:
            errors.append("manifest negatives.rtt_perturbation.by_pivot != actual RTT rows")
        if rtt_neg_info.get("by_lang") != exp_by_lang:
            errors.append("manifest negatives.rtt_perturbation.by_lang != actual RTT rows")
        if rtt_neg_info.get("by_base_tier") != exp_by_tier:
            errors.append("manifest negatives.rtt_perturbation.by_base_tier != actual RTT rows")
        if rtt_typed_cfg:
            exp_by_type_c: Counter = Counter()
            exp_by_hops_c: Counter = Counter()
            exp_by_chain_c: Counter = Counter()
            for r in rtt_rows_c:
                rblk_m = (r.get("annotations") or {}).get("rtt") or {}
                if "rtt_type" in rblk_m:
                    exp_by_type_c[str(rblk_m.get("rtt_type"))] += 1
                    exp_by_chain_c["->".join(str(p) for p in (rblk_m.get("pivot_chain") or []))] += 1
                if "hops" in rblk_m:
                    exp_by_hops_c[str(rblk_m.get("hops"))] += 1
            if rtt_neg_info.get("by_type") != dict(sorted(exp_by_type_c.items())):
                errors.append("manifest negatives.rtt_perturbation.by_type != actual RTT rows")
            exp_hops_map = {k: exp_by_hops_c[k] for k in sorted(exp_by_hops_c, key=int)}
            if rtt_neg_info.get("by_hops") != exp_hops_map:
                errors.append("manifest negatives.rtt_perturbation.by_hops != actual RTT rows")
            if rtt_neg_info.get("by_pivot_chain") != dict(sorted(exp_by_chain_c.items())):
                errors.append("manifest negatives.rtt_perturbation.by_pivot_chain != actual RTT rows")
        mv = rtt_neg_info.get("model_versions")
        if not isinstance(mv, dict):
            errors.append("manifest negatives.rtt_perturbation.model_versions must be an object")
            mv = {}
        for r in rtt_rows_c:
            rmodels = ((r.get("annotations") or {}).get("rtt") or {}).get("models") or {}
            for dkey, dver in rmodels.items():
                if mv.get(dkey) != dver:
                    errors.append(
                        f"{r.get('record_id')}: RTT model version for {dkey!r} {dver!r} != manifest model_versions {mv.get(dkey)!r}"
                    )
        if rtt_typed_cfg:
            for dkey, dver in mv.items():
                if isinstance(dver, str) and dver.startswith("composite:") and isinstance(dkey, str) and "->" in dkey:
                    a_l, _, b_l = dkey.partition("->")
                    va = mv.get(f"{a_l}->en")
                    vb = mv.get(f"en->{b_l}")
                    exp_comp = f"composite:{a_l}->en@{va}+en->{b_l}@{vb}"
                    if dver != exp_comp:
                        errors.append(
                            f"manifest negatives.rtt_perturbation.model_versions[{dkey!r}] composite descriptor "
                            f"{dver!r} != deterministic {exp_comp!r}"
                        )
        cache_info = rtt_neg_info.get("cache")
        if not isinstance(cache_info, dict) or any(
            not isinstance(cache_info.get(k), int) or isinstance(cache_info.get(k), bool) or cache_info.get(k) < 0
            for k in ("hits", "misses")
        ):
            errors.append("manifest negatives.rtt_perturbation.cache hits/misses invalid")
        rtt_per_doc = rtt_neg_info.get("per_doc")
        rtt_selection_active = rtt_selection_cfg is not None
        if rtt_selection_active and active_rtt:
            _p_total_cfg = sum(int(t["count"]) for t in rtt_selection_cfg["density_tiers"].values())
            _enabled_entries = [
                e for e in rtt_types_cfg.values()
                if isinstance(e, dict) and e.get("enabled", True)
            ]
            _enabled_types_cfg = [str(e.get("type")) for e in _enabled_entries]
            if rtt_neg_info.get("selection") is not True:
                errors.append("manifest negatives.rtt_perturbation.selection must be true")
            if rtt_neg_info.get("selection_config") != rtt_selection_cfg:
                errors.append("manifest negatives.rtt_perturbation.selection_config != config.rtt_perturbation.selection")
            if rtt_neg_info.get("plans_per_doc") != _p_total_cfg:
                errors.append(
                    f"manifest negatives.rtt_perturbation.plans_per_doc {rtt_neg_info.get('plans_per_doc')!r} "
                    f"!= {_p_total_cfg}"
                )
            if rtt_neg_info.get("enabled_types") != _enabled_types_cfg:
                errors.append("manifest negatives.rtt_perturbation.enabled_types mismatch")
        if active_rtt:
            if not isinstance(rtt_per_doc, dict):
                errors.append("manifest negatives.rtt_perturbation.per_doc missing")
                rtt_per_doc = {}
            if set(rtt_per_doc) != set(doc_by_id):
                errors.append("manifest negatives.rtt_perturbation.per_doc keys != documents")
            agg_attempts_check = 0
            agg_skips_check: Counter = Counter()
            for did, _d in doc_by_id.items():
                st = rtt_per_doc.get(did)
                if not isinstance(st, dict):
                    errors.append(f"rtt per_doc[{did}]: missing/invalid stats object")
                    continue
                rows_doc = [r for r in rtt_rows_c if str(r.get("doc_id")) == did]
                plan_doc = []
                if rtt_typed_cfg:
                    try:
                        plan_doc = plan_rtt_slots(rtt_plan_cfg, did)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"rtt per_doc[{did}]: cannot compute slot plan: {exc}")
                req = len(plan_doc) if rtt_typed_cfg else rtt_count
                gen = len(rows_doc)
                segments_gen_doc = (
                    sum(
                        int(((r.get("annotations") or {}).get("rtt") or {}).get("segment_count") or 0)
                        for r in rows_doc
                    ) if rtt_selection_active else gen
                )
                if st.get("requested") != req:
                    errors.append(f"rtt per_doc[{did}].requested {st.get('requested')!r} != {req}")
                if st.get("generated") != gen:
                    errors.append(f"rtt per_doc[{did}].generated {st.get('generated')!r} != actual {gen}")
                if st.get("shortfall") != max(0, req - gen):
                    errors.append(f"rtt per_doc[{did}].shortfall != requested - generated")
                if st.get("shortfall") != req - gen:
                    errors.append(f"rtt per_doc[{did}].shortfall negative/invalid")
                att = st.get("attempts_total")
                if not isinstance(att, int) or isinstance(att, bool) or att < segments_gen_doc:
                    errors.append(
                        f"rtt per_doc[{did}].attempts_total invalid (< generated segments)"
                        if rtt_selection_active else
                        f"rtt per_doc[{did}].attempts_total invalid (< generated)"
                    )
                    att = segments_gen_doc
                skips = st.get("skip_counts")
                if not isinstance(skips, dict) or any(
                    not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in skips.values()
                ):
                    errors.append(f"rtt per_doc[{did}].skip_counts invalid")
                    skips = {}
                exp_doc_skip_sum = att - segments_gen_doc
                if sum(int(v) for v in skips.values()) != exp_doc_skip_sum:
                    errors.append(
                        f"rtt per_doc[{did}]: sum(skip_counts) != attempts_total - generated"
                        if not rtt_selection_active else
                        f"rtt per_doc[{did}]: sum(skip_counts) != attempts_total - generated_segments"
                    )
                if sorted(st.get("record_ids") or []) != sorted(str(r.get("record_id")) for r in rows_doc):
                    errors.append(f"rtt per_doc[{did}].record_ids != actual RTT rows")
                if not isinstance(st.get("base_record_ids"), list) or not st.get("base_record_ids"):
                    errors.append(f"rtt per_doc[{did}].base_record_ids missing")
                if rtt_selection_active:
                    if st.get("segments_generated") != segments_gen_doc:
                        errors.append(
                            f"rtt per_doc[{did}].segments_generated {st.get('segments_generated')!r} "
                            f"!= actual {segments_gen_doc}"
                        )
                if rtt_typed_cfg:
                    exp_by_type_d: dict[str, dict[str, int]] = {}
                    exp_by_hops_d: dict[str, dict[str, int]] = {}
                    exp_by_tier_d: dict[str, dict[str, int]] = {}
                    exp_by_seg_d: dict[str, dict[str, int]] = {}
                    def _new_exp() -> dict[str, int]:
                        d = {"requested": 0, "generated": 0}
                        if rtt_selection_active:
                            d["segments_generated"] = 0
                        return d
                    for slot in plan_doc:
                        kt, kh = str(slot["rtt_type"]), str(slot["hops"])
                        exp_by_type_d.setdefault(kt, _new_exp())["requested"] += 1
                        exp_by_hops_d.setdefault(kh, _new_exp())["requested"] += 1
                        if rtt_selection_active:
                            ktier = str(slot["density_tier"])
                            pidx_s = int(slot["plan_index"])
                            pres_s = (expected_selection_plans.get((did, pidx_s)) or {}).get("plan") or {}
                            kseg = str(int(pres_s.get("target_sentences", 0)))
                            exp_by_tier_d.setdefault(ktier, _new_exp())["requested"] += 1
                            exp_by_seg_d.setdefault(kseg, _new_exp())["requested"] += 1
                    exp_pivot_counts_d: Counter = Counter()
                    exp_chain_counts_d: Counter = Counter()
                    for r in rows_doc:
                        rb = (r.get("annotations") or {}).get("rtt") or {}
                        kt, kh = str(rb.get("rtt_type")), str(rb.get("hops"))
                        seg_cnt_row = int(rb.get("segment_count") or 0) if rtt_selection_active else 0
                        if kt in exp_by_type_d:
                            exp_by_type_d[kt]["generated"] += 1
                            if rtt_selection_active:
                                exp_by_type_d[kt]["segments_generated"] += seg_cnt_row
                        else:
                            errors.append(f"rtt per_doc[{did}]: row {r.get('record_id')} has unexpected rtt_type {kt!r}")
                        if kh in exp_by_hops_d:
                            exp_by_hops_d[kh]["generated"] += 1
                            if rtt_selection_active:
                                exp_by_hops_d[kh]["segments_generated"] += seg_cnt_row
                        else:
                            errors.append(f"rtt per_doc[{did}]: row {r.get('record_id')} has unexpected hops {kh!r}")
                        if rtt_selection_active:
                            ktier_r = str(rb.get("density_tier"))
                            kseg_r = str(rb.get("segment_count"))
                            if ktier_r in exp_by_tier_d:
                                exp_by_tier_d[ktier_r]["generated"] += 1
                                exp_by_tier_d[ktier_r]["segments_generated"] += seg_cnt_row
                            else:
                                errors.append(
                                    f"rtt per_doc[{did}]: row {r.get('record_id')} has unexpected density_tier {ktier_r!r}"
                                )
                            if kseg_r in exp_by_seg_d:
                                exp_by_seg_d[kseg_r]["generated"] += 1
                                exp_by_seg_d[kseg_r]["segments_generated"] += seg_cnt_row
                            else:
                                errors.append(
                                    f"rtt per_doc[{did}]: row {r.get('record_id')} has unexpected segment_count {kseg_r!r}"
                                )
                        exp_pivot_counts_d[str(rb.get("pivot"))] += 1
                        exp_chain_counts_d["->".join(str(p) for p in (rb.get("pivot_chain") or []))] += 1
                    if st.get("pivot_counts") != dict(sorted(exp_pivot_counts_d.items())):
                        errors.append(f"rtt per_doc[{did}].pivot_counts != actual RTT rows")
                    if st.get("pivot_chain_counts") != dict(sorted(exp_chain_counts_d.items())):
                        errors.append(f"rtt per_doc[{did}].pivot_chain_counts != actual RTT rows")

                    def _check_detail_map(
                        field: str, exp_map: dict[str, dict[str, int]], actual: Any,
                        _did: str = did,
                    ) -> None:
                        if not isinstance(actual, dict):
                            errors.append(f"rtt per_doc[{_did}].{field} missing/invalid")
                            return
                        if set(actual) != set(exp_map):
                            errors.append(
                                f"rtt per_doc[{_did}].{field} keys {sorted(actual)} != expected {sorted(exp_map)}"
                            )
                        for k, exp in exp_map.items():
                            det = actual.get(k)
                            if not isinstance(det, dict):
                                errors.append(f"rtt per_doc[{_did}].{field}[{k}] missing/invalid")
                                continue
                            exp_short = max(0, exp["requested"] - exp["generated"])
                            exp_segs = exp["segments_generated"] if rtt_selection_active else exp["generated"]
                            if det.get("requested") != exp["requested"]:
                                errors.append(
                                    f"rtt per_doc[{_did}].{field}[{k}].requested {det.get('requested')!r} != {exp['requested']}"
                                )
                            if det.get("generated") != exp["generated"]:
                                errors.append(
                                    f"rtt per_doc[{_did}].{field}[{k}].generated {det.get('generated')!r} != {exp['generated']}"
                                )
                            if det.get("shortfall") != exp_short:
                                errors.append(
                                    f"rtt per_doc[{_did}].{field}[{k}].shortfall {det.get('shortfall')!r} != {exp_short}"
                                )
                            if rtt_selection_active and det.get("segments_generated") != exp_segs:
                                errors.append(
                                    f"rtt per_doc[{_did}].{field}[{k}].segments_generated "
                                    f"{det.get('segments_generated')!r} != {exp_segs}"
                                )
                            datt = det.get("attempts_total")
                            if not isinstance(datt, int) or isinstance(datt, bool) or datt < exp_segs:
                                errors.append(
                                    f"rtt per_doc[{_did}].{field}[{k}].attempts_total invalid"
                                )
                                datt = exp_segs
                            dsk = det.get("skip_counts")
                            if not isinstance(dsk, dict) or any(
                                not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in dsk.values()
                            ):
                                errors.append(f"rtt per_doc[{_did}].{field}[{k}].skip_counts invalid")
                                dsk = {}
                            if sum(int(v) for v in dsk.values()) != datt - exp_segs:
                                errors.append(
                                    f"rtt per_doc[{_did}].{field}[{k}]: sum(skip_counts) != attempts_total - generated"
                                    if not rtt_selection_active else
                                    f"rtt per_doc[{_did}].{field}[{k}]: sum(skip_counts) != attempts_total - generated_segments"
                                )

                    _check_detail_map("by_type", exp_by_type_d, st.get("by_type"))
                    _check_detail_map("by_hops", exp_by_hops_d, st.get("by_hops"))
                    detail_fields = ["by_type", "by_hops"]
                    if rtt_selection_active:
                        _check_detail_map("by_density_tier", exp_by_tier_d, st.get("by_density_tier"))
                        _check_detail_map("by_segment_count", exp_by_seg_d, st.get("by_segment_count"))
                        detail_fields += ["by_density_tier", "by_segment_count"]
                    for detail_field in detail_fields:
                        det_map = st.get(detail_field)
                        if isinstance(det_map, dict):
                            att_sum = sum(
                                int(d.get("attempts_total", 0))
                                for d in det_map.values() if isinstance(d, dict)
                                and isinstance(d.get("attempts_total"), int)
                                and not isinstance(d.get("attempts_total"), bool)
                            )
                            if att_sum != att:
                                errors.append(
                                    f"rtt per_doc[{did}].{detail_field} attempts_total sum {att_sum} != attempts_total {att}"
                                )
                agg_attempts_check += att
                agg_skips_check.update({str(k): int(v) for k, v in skips.items()})
            if rtt_neg_info.get("attempts_total") != agg_attempts_check:
                errors.append("manifest negatives.rtt_perturbation.attempts_total != sum(per_doc.attempts_total)")
            if rtt_neg_info.get("skip_counts") != dict(sorted(agg_skips_check.items())):
                errors.append("manifest negatives.rtt_perturbation.skip_counts != sum(per_doc.skip_counts)")
            if rtt_typed_cfg:
                def _agg_detail(doc_field: str) -> dict[str, dict[str, Any]]:
                    out_agg: dict[str, dict[str, Any]] = {}
                    for _did_a, st_a in rtt_per_doc.items():
                        if not isinstance(st_a, dict):
                            continue
                        for k, det in (st_a.get(doc_field) or {}).items():
                            if not isinstance(det, dict):
                                continue
                            ag = out_agg.setdefault(k, {
                                "requested": 0, "generated": 0, "shortfall": 0,
                                "attempts_total": 0, "skip_counts": {},
                                **({"segments_generated": 0} if rtt_selection_active else {}),
                            })
                            agg_fields = ("requested", "generated", "shortfall", "attempts_total")
                            if rtt_selection_active:
                                agg_fields += ("segments_generated",)
                            for f in agg_fields:
                                if isinstance(det.get(f), int) and not isinstance(det.get(f), bool):
                                    ag[f] += int(det[f])
                            for sk, sv in (det.get("skip_counts") or {}).items():
                                if isinstance(sv, int) and not isinstance(sv, bool):
                                    ag["skip_counts"][str(sk)] = int(ag["skip_counts"].get(str(sk), 0)) + int(sv)
                    for k in out_agg:
                        out_agg[k]["skip_counts"] = dict(sorted(out_agg[k]["skip_counts"].items()))
                    return {k: out_agg[k] for k in sorted(out_agg)}

                exp_type_stats = _agg_detail("by_type")
                exp_hop_stats_raw = _agg_detail("by_hops")
                exp_hop_stats = {
                    k: exp_hop_stats_raw[k]
                    for k in sorted(exp_hop_stats_raw, key=lambda x: int(x) if str(x).isdigit() else 0)
                }
                if rtt_neg_info.get("type_stats") != exp_type_stats:
                    errors.append("manifest negatives.rtt_perturbation.type_stats != sum(per_doc.by_type)")
                if rtt_neg_info.get("hop_stats") != exp_hop_stats:
                    errors.append("manifest negatives.rtt_perturbation.hop_stats != sum(per_doc.by_hops)")
                if rtt_selection_active:
                    exp_tier_stats = _agg_detail("by_density_tier")
                    exp_seg_stats_raw = _agg_detail("by_segment_count")
                    exp_seg_stats = {
                        k: exp_seg_stats_raw[k]
                        for k in sorted(exp_seg_stats_raw, key=lambda x: int(x) if str(x).isdigit() else 0)
                    }
                    if rtt_neg_info.get("tier_stats") != exp_tier_stats:
                        errors.append("manifest negatives.rtt_perturbation.tier_stats != sum(per_doc.by_density_tier)")
                    if rtt_neg_info.get("segment_stats") != exp_seg_stats:
                        errors.append("manifest negatives.rtt_perturbation.segment_stats != sum(per_doc.by_segment_count)")
                    exp_dens_c: Counter = Counter()
                    exp_segc_c: Counter = Counter()
                    exp_td_c: Counter = Counter()
                    for r in rtt_rows_c:
                        rblk_m = (r.get("annotations") or {}).get("rtt") or {}
                        exp_dens_c[str(rblk_m.get("density_tier"))] += 1
                        exp_segc_c[str(rblk_m.get("segment_count"))] += 1
                        exp_td_c[f"{rblk_m.get('rtt_type')}|{rblk_m.get('density_tier')}"] += 1
                    if rtt_neg_info.get("by_density_tier") != dict(sorted(exp_dens_c.items())):
                        errors.append("manifest negatives.rtt_perturbation.by_density_tier != actual RTT rows")
                    exp_segc_map = {k: exp_segc_c[k] for k in sorted(exp_segc_c, key=lambda x: int(x))}
                    if rtt_neg_info.get("by_segment_count") != exp_segc_map:
                        errors.append("manifest negatives.rtt_perturbation.by_segment_count != actual RTT rows")
                    if rtt_neg_info.get("by_type_density_tier") != dict(sorted(exp_td_c.items())):
                        errors.append("manifest negatives.rtt_perturbation.by_type_density_tier != actual RTT rows")
                    # Plan pairing / exact-plan coverage recomputation.
                    exp_enabled_types = [
                        str(e.get("type")) for e in rtt_types_cfg.values()
                        if isinstance(e, dict) and e.get("enabled", True)
                    ]
                    exp_type_counter = Counter(exp_enabled_types)
                    pp = rtt_neg_info.get("plan_pairing")
                    if not isinstance(pp, dict):
                        errors.append("manifest negatives.rtt_perturbation.plan_pairing missing/invalid")
                    else:
                        rows_by_dp: dict[tuple[str, str], list[dict[str, Any]]] = {}
                        for r in rtt_rows_c:
                            rblk_m = (r.get("annotations") or {}).get("rtt") or {}
                            rows_by_dp.setdefault(
                                (str(r.get("doc_id")), str(rblk_m.get("selection_plan_id"))), []
                            ).append(r)
                        p_tot = p_comp = p_part = p_miss = 0
                        plan_row_counts: Counter = Counter()
                        t_plan_exp: Counter = Counter()
                        t_plan_pres: Counter = Counter()
                        for did_k in doc_by_id:
                            pdefs_k = selection_plan_defs(rtt_plan_cfg, did_k)
                            for pdef_k in pdefs_k:
                                p_tot += 1
                                pid_k = str(pdef_k["selection_plan_id"])
                                prows_k = rows_by_dp.get((did_k, pid_k), [])
                                plan_row_counts[str(len(prows_k))] += 1
                                act_types_k = Counter(
                                    str(((r.get("annotations") or {}).get("rtt") or {}).get("rtt_type"))
                                    for r in prows_k
                                )
                                for t_k in exp_type_counter:
                                    t_plan_exp[t_k] += 1
                                for t_k in act_types_k:
                                    t_plan_pres[t_k] += 1
                                if not prows_k:
                                    p_miss += 1
                                elif act_types_k == exp_type_counter:
                                    p_comp += 1
                                else:
                                    p_part += 1
                        exp_pp = {
                            "plans_total": p_tot,
                            "plans_complete": p_comp,
                            "plans_partial": p_part,
                            "plans_missing": p_miss,
                            "exact_plan_coverage": round(p_comp / p_tot, 6) if p_tot else 0.0,
                            "enabled_types": exp_enabled_types,
                            "by_plan_generated_rows": dict(
                                sorted(plan_row_counts.items(), key=lambda kv: int(kv[0]))
                            ),
                            "by_type_plan_coverage": {
                                t_k: {
                                    "plans_total": int(t_plan_exp[t_k]),
                                    "plans_with_row": int(t_plan_pres[t_k]),
                                    "coverage": round(t_plan_pres[t_k] / t_plan_exp[t_k], 6)
                                    if t_plan_exp[t_k] else 0.0,
                                }
                                for t_k in sorted(exp_type_counter)
                            },
                        }
                        if pp != exp_pp:
                            errors.append(
                                f"manifest negatives.rtt_perturbation.plan_pairing != recomputed {exp_pp!r}"
                            )
                        if rtt_neg_info.get("by_type_density_tier") != dict(sorted(exp_td_c.items())):
                            errors.append("manifest negatives.rtt_perturbation.by_type_density_tier != actual RTT rows")
        else:
            if rtt_rows_c:
                errors.append("RTT rows present but rtt_perturbation disabled/count=0")
            if rtt_neg_info.get("per_doc") not in (None, {}):
                errors.append("rtt per_doc must be empty when disabled/count=0")
    if rtt_cfg_present:
        lt = manifest.get("label_trust") or {}
        if "rtt_generated_pending_audit" not in lt:
            errors.append("manifest label_trust missing rtt_generated_pending_audit")
        else:
            lt_txt = str(lt.get("rtt_generated_pending_audit") or "").lower()
            if "pending" not in lt_txt or "not gold" not in lt_txt:
                errors.append("manifest label_trust.rtt_generated_pending_audit must state pending audit and NOT gold")
    if new_llm_schema:
        lt = manifest.get("label_trust") or {}
        if "llm_generated_pending_audit" not in lt:
            errors.append("manifest label_trust missing llm_generated_pending_audit")
        else:
            lt_txt = str(lt.get("llm_generated_pending_audit") or "").lower()
            if "pending" not in lt_txt or "not gold" not in lt_txt:
                errors.append("manifest label_trust.llm_generated_pending_audit must state pending audit and NOT gold")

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
    if noop_policy_configured:
        if "exclude_noop_better" not in better:
            errors.append(
                "manifest better.exclude_noop_better missing "
                "(required when config.exclude_noop_better is present)"
            )
        elif better.get("exclude_noop_better") != cfg.get("exclude_noop_better"):
            errors.append(
                f"manifest better.exclude_noop_better {better.get('exclude_noop_better')!r} != "
                f"config.exclude_noop_better {cfg.get('exclude_noop_better')!r}"
            )
        if not isinstance(better.get("no_op_rejected"), int) or isinstance(
            better.get("no_op_rejected"), bool
        ) or better.get("no_op_rejected") < 0:
            errors.append(
                f"manifest better.no_op_rejected invalid/missing: {better.get('no_op_rejected')!r}"
            )
        if not isinstance(better.get("no_op_rejected_by_lang"), dict):
            errors.append(
                f"manifest better.no_op_rejected_by_lang invalid/missing: "
                f"{better.get('no_op_rejected_by_lang')!r}"
            )
    else:
        if "exclude_noop_better" in better:
            errors.append(
                "manifest better.exclude_noop_better present but config.exclude_noop_better absent"
            )
        if "no_op_rejected" in better or "no_op_rejected_by_lang" in better:
            errors.append(
                "manifest better no-op exclusion counts present but config.exclude_noop_better absent"
            )
    if noop_policy_configured:
        _usage_fail = usage.get("failures") or []
        _noop_fail = [
            f for f in _usage_fail
            if f.get("kind") == "improve" and f.get("status") == "rejected"
            and (
                f.get("reason") == NO_OP_BETTER_REJECTION_REASON
                or f.get("no_op_better") is True
                or _problems_indicate_noop_better(f.get("problems"))
            )
        ]
        if better.get("no_op_rejected") != len(_noop_fail):
            errors.append(
                f"manifest better.no_op_rejected {better.get('no_op_rejected')!r} != "
                f"actual no-op rejected improve failures {len(_noop_fail)}"
            )
        _noop_by_lang = dict(Counter(
            f.get("lang") or str(f.get("doc_id") or "").rsplit(":", 1)[-1] for f in _noop_fail
        ))
        if better.get("no_op_rejected_by_lang") != _noop_by_lang:
            errors.append(
                f"manifest better.no_op_rejected_by_lang {better.get('no_op_rejected_by_lang')!r} != "
                f"actual {_noop_by_lang!r}"
            )
    if noop_policy_true:
        _report_p = dataset_dir / "REPORT.md"
        _reader_p = dataset_dir / "reader.html"
        if _report_p.exists():
            _rt = _report_p.read_text(encoding="utf-8")
            if "triplets.exclude_noop_better=true" not in _rt or "no_op_better_rejected" not in _rt:
                errors.append(
                    "REPORT.md missing no-op BETTER exclusion policy note "
                    "(triplets.exclude_noop_better=true / no_op_better_rejected)"
                )
        if _reader_p.exists():
            _rr = _reader_p.read_text(encoding="utf-8")
            if "triplets.exclude_noop_better=true" not in _rr or "no_op_better_rejected" not in _rr:
                errors.append(
                    "reader.html missing no-op BETTER exclusion policy note "
                    "(triplets.exclude_noop_better=true / no_op_better_rejected)"
                )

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
    improve_calls_u = [c for c in calls if c.get("kind") == "improve"]
    llm_calls_u = [c for c in calls if c.get("kind") == "llm_perturb"]
    verify_calls_u = [c for c in calls if c.get("kind") == "llm_perturb_verify"]
    if len(acc_improve) != len(better_rows):
        errors.append(f"usage accepted improve calls {len(acc_improve)} != better rows {len(better_rows)}")
    for c in calls:
        if c.get("kind") not in ("improve", "llm_perturb", "llm_perturb_verify"):
            errors.append(
                "usage contains non-improve calls outside allowed kinds "
                f"(improve/llm_perturb/llm_perturb_verify): kind={c.get('kind')!r}"
            )
    if len(acc_improve) + len(rej_improve) != len(improve_calls_u):
        errors.append("usage improve calls must be accepted or rejected only")
    seen_call_rids: set[str] = set()
    for c in calls:
        cr = str(c.get("request_id") or "")
        if cr in seen_call_rids:
            errors.append(f"usage duplicate call request_id {cr!r}")
        seen_call_rids.add(cr)
    accepted_rids = {str(c.get("request_id")) for c in acc_improve}
    row_rids = {str((r.get("provenance") or {}).get("request_id")) for r in better_rows}
    if accepted_rids != row_rids:
        errors.append("accepted improve call request_ids != better row provenance.request_ids")
    rej_fail_rids = {str(f.get("request_id")) for f in (usage.get("failures") or [])
                     if f.get("status") == "rejected" and f.get("kind") == "improve"}
    rej_call_rids = {str(c.get("request_id")) for c in rej_improve}
    if rej_call_rids != rej_fail_rids:
        errors.append("rejected improve calls != rejected failures request_ids")
    if not llm_enabled and llm_calls_u:
        errors.append("usage has llm_perturb calls but manifest config.llm_perturbation.enabled is false")
    if verify_calls_u and not (llm_enabled and llm_verify):
        errors.append("usage has llm_perturb_verify calls but config verify is false/absent or llm_perturbation disabled")
    pv = manifest.get("prompt_versions") or {}
    pv_improve = str(pv.get("improve") or "")
    if not pv_improve:
        errors.append("manifest prompt_versions.improve missing")
    if pv.get("judge") is not None:
        errors.append("manifest prompt_versions.judge should be null (MQM judge not run in Phase 1)")
    # ---- llm_perturb / llm_perturb_verify calls, failures, edits, QC/verifier & orphan accounting ----
    for c in llm_calls_u:
        rid = str(c.get("request_id") or "")
        if c.get("status") not in ("accepted", "skipped", "rejected"):
            errors.append(f"llm_perturb call {rid!r}: invalid status {c.get('status')!r}")
        if not rid.startswith("perturb:llm:"):
            errors.append(f"llm_perturb call {rid!r}: request_id must start with 'perturb:llm:'")
        if pv_perturb and not rid.endswith(":" + pv_perturb):
            errors.append(f"usage call {rid!r}: llm_perturb prompt version mismatch (expected {pv_perturb!r})")
    usage_failures_all = usage.get("failures") or []
    llm_fail = [f for f in usage_failures_all if f.get("kind") == "llm_perturb"]
    verify_fail = [f for f in usage_failures_all if f.get("kind") == "llm_perturb_verify"]
    call_by_rid: dict[str, dict[str, Any]] = {}
    for c in llm_calls_u:
        call_by_rid[str(c.get("request_id"))] = c
    for c in verify_calls_u:
        rid = str(c.get("request_id") or "")
        if c.get("status") not in ("accepted", "skipped", "rejected"):
            errors.append(f"llm_perturb_verify call {rid!r}: invalid status {c.get('status')!r}")
        if not rid.startswith("perturb:llm:") or not rid.endswith(":verify"):
            errors.append(f"llm_perturb_verify call {rid!r}: request_id must be 'perturb:llm:...:verify'")
            continue
        base_rid = rid[:-len(":verify")]
        if pv_perturb and not base_rid.endswith(":" + pv_perturb):
            errors.append(
                f"usage call {rid!r}: llm_perturb_verify generation request id/prompt version mismatch"
            )
        base_call = call_by_rid.get(base_rid)
        if base_call is None:
            errors.append(f"llm_perturb_verify call {rid!r}: base generation call {base_rid!r} not found")
        else:
            if base_call.get("op") != c.get("op"):
                errors.append(f"llm_perturb_verify call {rid!r}: op != base generation call op")
            if base_call.get("status") != "accepted":
                errors.append(f"llm_perturb_verify call {rid!r}: base generation call is not accepted")
    verify_call_by_rid: dict[str, dict[str, Any]] = {}
    for c in verify_calls_u:
        verify_call_by_rid[str(c.get("request_id"))] = c

    def _validate_failure_pairs(
        kind_label: str, call_items: list[dict[str, Any]], fail_items: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        c_by = {str(c.get("request_id")): c for c in call_items}
        f_by: dict[str, dict[str, Any]] = {}
        for f in fail_items:
            fr = str(f.get("request_id") or "")
            if not fr:
                errors.append(f"{kind_label} failure without request_id (no-call sentence skips must be manifest-only)")
                continue
            if not f.get("op"):
                errors.append(f"{kind_label} failure {fr!r} missing op")
            if f.get("status") not in ("skipped", "rejected"):
                errors.append(f"{kind_label} failure {fr!r} invalid status {f.get('status')!r}")
            if fr in f_by:
                errors.append(f"{kind_label} failure duplicate request_id {fr!r}")
            f_by[fr] = f
            c = c_by.get(fr)
            if c is None:
                errors.append(f"{kind_label} failure request_id {fr!r} not found in usage calls")
            else:
                if c.get("status") != f.get("status"):
                    errors.append(f"{kind_label} failure {fr!r}: status != call status")
                if f.get("op") and c.get("op") != f.get("op"):
                    errors.append(f"{kind_label} failure {fr!r}: op != call op")
        for c in call_items:
            cr = str(c.get("request_id"))
            if c.get("status") in ("skipped", "rejected"):
                f = f_by.get(cr)
                if f is None:
                    errors.append(f"{kind_label} {c.get('status')} call {cr!r} missing from failures")
                elif f.get("op") != c.get("op"):
                    errors.append(f"{kind_label} call {cr!r}: failure op != call op")
        return f_by

    _validate_failure_pairs("llm_perturb", llm_calls_u, llm_fail)
    _validate_failure_pairs("llm_perturb_verify", verify_calls_u, verify_fail)
    edit_rids_llm: list[str] = []
    verify_edit_rids_llm: list[str] = []
    for r in llm_rows_all:
        llm_det = ((r.get("annotations") or {}).get("llm") or {})
        for j, ed in enumerate(llm_det.get("edits") or []):
            if isinstance(ed, dict):
                prov = ed.get("provenance") if isinstance(ed.get("provenance"), dict) else {}
                gen_rid = str(prov.get("request_id") or "")
                edit_rids_llm.append(gen_rid)
                gen_call = call_by_rid.get(gen_rid)
                if gen_call is not None and gen_call.get("status") == "accepted":
                    for pk in ("provider", "model", "cached"):
                        if prov.get(pk) != gen_call.get(pk):
                            errors.append(
                                f"{r.get('record_id')}: LLM edit[{j}] provenance.{pk} {prov.get(pk)!r} "
                                f"!= accepted llm_perturb call {gen_call.get(pk)!r} ({gen_rid})"
                            )
                    if str(prov.get("request_id") or "") != str(gen_call.get("request_id") or ""):
                        errors.append(
                            f"{r.get('record_id')}: LLM edit[{j}] provenance.request_id != accepted llm_perturb call"
                        )
                ver = ed.get("verifier")
                if isinstance(ver, dict):
                    ver_rid = str(ver.get("request_id") or "")
                    verify_edit_rids_llm.append(ver_rid)
                    if llm_verify and ver_rid != f"{gen_rid}:verify":
                        errors.append(
                            f"{r.get('record_id')}: LLM edit verifier.request_id {ver_rid!r} != <gen_rid>:verify"
                        )
                    vcall = verify_call_by_rid.get(ver_rid)
                    if llm_verify and vcall is not None and vcall.get("status") == "accepted":
                        for vk in ("provider", "model", "cached"):
                            if ver.get(vk) != vcall.get(vk):
                                errors.append(
                                    f"{r.get('record_id')}: LLM edit[{j}] verifier.{vk} {ver.get(vk)!r} "
                                    f"!= accepted llm_perturb_verify call {vcall.get(vk)!r} ({ver_rid})"
                                )
                        if str(ver.get("request_id") or "") != str(vcall.get("request_id") or ""):
                            errors.append(
                                f"{r.get('record_id')}: LLM edit[{j}] verifier.request_id != accepted "
                                "llm_perturb_verify call"
                            )
    if len(edit_rids_llm) != len(set(edit_rids_llm)):
        errors.append("llm_perturbed rows have duplicate edit provenance request_ids")
    if len(verify_edit_rids_llm) != len(set(verify_edit_rids_llm)):
        errors.append("llm_perturbed rows have duplicate edit verifier request_ids")
    accepted_llm_ids = [str(c.get("request_id")) for c in llm_calls_u if c.get("status") == "accepted"]
    accepted_llm_set = set(accepted_llm_ids)
    for erid in edit_rids_llm:
        if not erid or erid not in accepted_llm_set:
            errors.append(f"LLM edit request_id {erid!r} does not correspond to an accepted llm_perturb call")
    accepted_verify_ids = [str(c.get("request_id")) for c in verify_calls_u if c.get("status") == "accepted"]
    accepted_verify_set = set(accepted_verify_ids)
    if llm_verify:
        for vrid in verify_edit_rids_llm:
            if not vrid or vrid not in accepted_verify_set:
                errors.append(
                    f"LLM edit verifier request_id {vrid!r} does not correspond to an accepted llm_perturb_verify call"
                )
        if len(verify_edit_rids_llm) != len(edit_rids_llm):
            errors.append("LLM edits verifier count != edit count when verify=true")
    elif verify_edit_rids_llm:
        errors.append("LLM edits have verifier provenance while config verify is false/absent")
    edit_set_llm = set(edit_rids_llm)
    orphan_ids = [rid for rid in accepted_llm_ids if rid not in edit_set_llm]
    verify_edit_set_llm = set(verify_edit_rids_llm)
    verify_orphan_ids = [rid for rid in accepted_verify_ids if rid not in verify_edit_set_llm]
    if isinstance(lneg, dict):
        if lneg.get("orphaned_accepted_calls") != len(orphan_ids):
            errors.append(
                f"manifest negatives.llm_perturbation.orphaned_accepted_calls {lneg.get('orphaned_accepted_calls')} "
                f"!= actual {len(orphan_ids)}"
            )
        if lneg.get("orphaned_request_ids") != orphan_ids:
            errors.append("manifest negatives.llm_perturbation.orphaned_request_ids != actual accepted orphan calls")
        if llm_verify_explicit:
            if lneg.get("verify_orphaned_accepted_calls") != len(verify_orphan_ids):
                errors.append(
                    "manifest negatives.llm_perturbation.verify_orphaned_accepted_calls "
                    f"{lneg.get('verify_orphaned_accepted_calls')} != actual {len(verify_orphan_ids)}"
                )
            if lneg.get("verify_orphaned_request_ids") != verify_orphan_ids:
                errors.append(
                    "manifest negatives.llm_perturbation.verify_orphaned_request_ids != actual accepted orphan verify calls"
                )
        cs = lneg.get("call_summary")
        if isinstance(cs, dict):
            exp_cs = {
                "requests": len(llm_calls_u),
                "accepted": sum(1 for c in llm_calls_u if c.get("status") == "accepted"),
                "skipped": sum(1 for c in llm_calls_u if c.get("status") == "skipped"),
                "rejected": sum(1 for c in llm_calls_u if c.get("status") == "rejected"),
                "accepted_row_edits": len(edit_rids_llm),
                "orphaned_accepted_calls": len(orphan_ids),
                "orphaned_request_ids": orphan_ids,
            }
            for ck, cv in exp_cs.items():
                if cs.get(ck) != cv:
                    errors.append(f"manifest negatives.llm_perturbation.call_summary.{ck} != actual")
            if llm_verify_explicit:
                gen_sum = cs.get("generation")
                if isinstance(gen_sum, dict):
                    for ck, cv in exp_cs.items():
                        if gen_sum.get(ck) != cv:
                            errors.append(
                                f"manifest negatives.llm_perturbation.call_summary.generation.{ck} != actual"
                            )
                ver_sum = cs.get("verification")
                exp_vs = {
                    "requests": len(verify_calls_u),
                    "accepted": sum(1 for c in verify_calls_u if c.get("status") == "accepted"),
                    "skipped": sum(1 for c in verify_calls_u if c.get("status") == "skipped"),
                    "rejected": sum(1 for c in verify_calls_u if c.get("status") == "rejected"),
                    "accepted_row_verifications": len(verify_edit_rids_llm),
                    "orphaned_accepted_calls": len(verify_orphan_ids),
                    "orphaned_request_ids": verify_orphan_ids,
                }
                if isinstance(ver_sum, dict):
                    for vk, vv in exp_vs.items():
                        if ver_sum.get(vk) != vv:
                            errors.append(
                                f"manifest negatives.llm_perturbation.call_summary.verification.{vk} != actual"
                            )
        lper_n_u = lneg.get("per_n") if isinstance(lneg.get("per_n"), dict) else {}
        for n_key, st in lper_n_u.items():
            if not isinstance(st, dict):
                continue
            tag = f":n{n_key}:"
            c_n = [c for c in llm_calls_u if tag in str(c.get("request_id") or "")]
            lc = st.get("llm_calls") or {}
            exp_lc = {
                "requests": len(c_n),
                "accepted": sum(1 for c in c_n if c.get("status") == "accepted"),
                "skipped": sum(1 for c in c_n if c.get("status") == "skipped"),
                "rejected": sum(1 for c in c_n if c.get("status") == "rejected"),
            }
            for ck, cv in exp_lc.items():
                if lc.get(ck) != cv:
                    errors.append(f"llm per_n[{n_key}].llm_calls.{ck} != actual usage calls")
            if llm_verify_explicit:
                cv_n = [c for c in verify_calls_u if tag in str(c.get("request_id") or "")]
                vc = st.get("verify_calls") or {}
                exp_vc = {
                    "requests": len(cv_n),
                    "accepted": sum(1 for c in cv_n if c.get("status") == "accepted"),
                    "skipped": sum(1 for c in cv_n if c.get("status") == "skipped"),
                    "rejected": sum(1 for c in cv_n if c.get("status") == "rejected"),
                }
                for ck, cv in exp_vc.items():
                    if vc.get(ck) != cv:
                        errors.append(f"llm per_n[{n_key}].verify_calls.{ck} != actual usage calls")
                if st.get("verify_attempts_total") != len(cv_n):
                    errors.append(f"llm per_n[{n_key}].verify_attempts_total != actual verify calls")
            try:
                n_int = int(n_key)
                rows_n = [r for r in llm_rows_all if r.get("n_injected_errors") == n_int]
                exp_orph_n = max(0, exp_lc["accepted"] - n_int * len(rows_n))
                if st.get("orphaned_accepted_calls") != exp_orph_n:
                    errors.append(f"llm per_n[{n_key}].orphaned_accepted_calls != actual accepted calls - edits")
                if llm_verify_explicit:
                    cv_n2 = [c for c in verify_calls_u if tag in str(c.get("request_id") or "")]
                    acc_v = sum(1 for c in cv_n2 if c.get("status") == "accepted")
                    exp_v_orph_n = max(0, acc_v - n_int * len(rows_n)) if llm_verify else 0
                    if st.get("verify_orphaned_accepted_calls") != exp_v_orph_n:
                        errors.append(
                            f"llm per_n[{n_key}].verify_orphaned_accepted_calls != actual accepted verify calls - edits"
                        )
            except (TypeError, ValueError):
                pass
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
    if new_llm_schema:
        if llm_logged.get("llm_perturb_orphaned_accepted_calls") != len(orphan_ids):
            errors.append("manifest llm.llm_perturb_orphaned_accepted_calls != actual accepted orphan calls")
        if llm_logged.get("llm_perturb_requests") != len(llm_calls_u):
            errors.append("manifest llm.llm_perturb_requests != actual llm_perturb calls")
        if llm_verify_explicit:
            if llm_logged.get("llm_perturb_verify_orphaned_accepted_calls") != len(verify_orphan_ids):
                errors.append(
                    "manifest llm.llm_perturb_verify_orphaned_accepted_calls != actual accepted orphan verify calls"
                )
            if llm_logged.get("llm_perturb_verify_requests") != len(verify_calls_u):
                errors.append("manifest llm.llm_perturb_verify_requests != actual llm_perturb_verify calls")
        active_llm = llm_enabled and not cfg.get("no_llm")
        exp_stages = ["improve"]
        if active_llm:
            exp_stages.append("llm_perturb")
        if active_llm and llm_verify:
            exp_stages.append("llm_perturb_verify")
        if "stages" in llm_logged and llm_logged.get("stages") != exp_stages:
            errors.append(f"manifest llm.stages != {exp_stages!r}")
    if cfg.get("no_llm") and (calls or better_rows):
        errors.append("no_llm build must have no LLM calls and no better rows")
    if cfg.get("no_llm") and llm_rows_all:
        errors.append("no_llm build must have no llm_perturbed rows")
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
