"""Offline validation of the orchestrated human-only triplet dataset."""

from __future__ import annotations

import difflib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from . import cx_training
from .llm_perturb import normalize_prompt_version_id, resolve_perturb_prompt_version
from .perturb import word_count
from .pilot_contract import RUNNER_NAME, RUNNER_SCHEMA_VERSION, STAGE_ORDER, _count_lines, _is_int, _sha256_file
from .rtt_perturb import (
    RTT_ALLOWED_HOPS,
    RTT_TYPES,
    _eligible_rtt_bases,
    _language_sanity,
    compute_document_selection_plans,
    rtt_typed_requested_per_doc,
)
from .triplets import (
    ANCHOR_LANG,
    CANDIDATE_GROUP_BY_KIND,
    CANDIDATE_GROUPS,
    DOCUMENT_GROUPS_FILE,
    SUBSET_DIR,
    _llm_prompt_versions_from_cfg,
    sample_pairs,
)

_REQUIRED_OUTPUT_FILES = (
    "documents.jsonl",
    "anchors.jsonl",
    "candidates.jsonl",
    "triplets.jsonl",
    "manifest.json",
    "usage.json",
    "failures.jsonl",
    "LICENSE-DATA.md",
    "REPORT.md",
    "reader.html",
    "eval_plan.json",
    DOCUMENT_GROUPS_FILE,
)


def _validate_rtt_nonselection_row(
    rid: str, r: dict[str, Any], rtt_blk: dict[str, Any], base_text: str, *, lang: str,
    base_rid: Any, rcfg: dict[str, Any], sv: Any, errors: list[str],
) -> None:
    """Typed (non-selection) or legacy single-segment RTT row checks (ported from stock validator)."""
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
    rtt_types_cfg = rcfg.get("types") if isinstance(rcfg.get("types"), dict) else {}
    rtt_typed_cfg = isinstance(rcfg.get("types"), dict)
    rtt_pivots = [str(p) for p in (rcfg.get("pivots") or [])]
    tier = r.get("base_tier")
    aid = r.get("anchor_id")
    row_typed = any(
        k in rtt_blk for k in ("rtt_type", "hops", "pivot_chain", "hop_directions", "hop_outputs")
    )
    if rtt_typed_cfg and not row_typed:
        errors.append(f"{rid}: typed RTT config requires row metadata rtt_type/hops/pivot_chain/hop_directions/hop_outputs")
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
                    allowed_typed_pivots.append(str(p))
        allowed_hops = RTT_ALLOWED_HOPS.get(str(rtt_type_v), ())
        hops_ok = isinstance(rtt_hops_v, int) and not isinstance(rtt_hops_v, bool) and rtt_hops_v in allowed_hops
        if not hops_ok:
            errors.append(f"{rid}: RTT hops {rtt_hops_v!r} invalid for rtt_type {rtt_type_v!r}; allowed: {list(allowed_hops)}")
        if not isinstance(pivot_chain_v, list):
            errors.append(f"{rid}: RTT pivot_chain must be a list")
            pivot_chain_v = []
        if hops_ok and len(pivot_chain_v) != int(rtt_hops_v):
            errors.append(f"{rid}: RTT pivot_chain length {len(pivot_chain_v)} != hops {rtt_hops_v}")
        chain_ok = True
        for p in pivot_chain_v:
            if not isinstance(p, str) or not p:
                errors.append(f"{rid}: RTT pivot_chain entry {p!r} invalid")
                chain_ok = False
            elif p == lang:
                errors.append(f"{rid}: RTT pivot_chain contains target language {lang!r}")
                chain_ok = False
            elif p not in allowed_typed_pivots:
                errors.append(f"{rid}: RTT pivot_chain pivot {p!r} not in configured pivots for {rtt_type_v!r}: {allowed_typed_pivots}")
                chain_ok = False
        if len(set(p for p in pivot_chain_v if isinstance(p, str))) != len(pivot_chain_v):
            errors.append(f"{rid}: RTT pivot_chain pivots must be distinct")
            chain_ok = False
        if chain_ok and pivot_chain_v:
            if pivot != pivot_chain_v[0]:
                errors.append(f"{rid}: RTT pivot {pivot!r} != pivot_chain[0] {pivot_chain_v[0]!r}")
            exp_dirs = (
                [f"{lang}->{pivot_chain_v[0]}"]
                + [f"{pivot_chain_v[k]}->{pivot_chain_v[k + 1]}" for k in range(len(pivot_chain_v) - 1)]
                + [f"{pivot_chain_v[-1]}->{lang}"]
            )
            if hop_dirs_v != exp_dirs:
                errors.append(f"{rid}: RTT hop_directions {hop_dirs_v!r} != expected {exp_dirs!r}")
            if not isinstance(hop_outputs_v, list) or len(hop_outputs_v) != len(exp_dirs):
                errors.append(f"{rid}: RTT hop_outputs must be a list of length {len(exp_dirs)}")
            else:
                if any(not isinstance(x, str) or not x or "\n" in x or "\r" in x for x in hop_outputs_v):
                    errors.append(f"{rid}: RTT hop_outputs entries must be non-empty single-line strings")
                else:
                    if hop_outputs_v[0] != pivot_text:
                        errors.append(f"{rid}: RTT pivot_text != hop_outputs[0]")
                    if hop_outputs_v[-1] != back:
                        errors.append(f"{rid}: RTT back_translated_sentence != hop_outputs[-1]")
        if not rtt_typed_cfg:
            errors.append(f"{rid}: RTT row carries typed metadata but config has no rtt_perturbation.types")
    else:
        if not isinstance(pivot, str) or pivot not in rtt_pivots or pivot == lang:
            errors.append(f"{rid}: RTT pivot {pivot!r} invalid or not in configured rtt_perturbation.pivots")
    if rtt_blk.get("provider") != "argos":
        errors.append(f"{rid}: RTT provider must be 'argos'")
    rtt_models = rtt_blk.get("models")
    if not isinstance(rtt_models, dict):
        errors.append(f"{rid}: RTT models must be an object")
        rtt_models = {}
    elif row_typed:
        if exp_dirs is not None:
            if set(rtt_models) != set(exp_dirs):
                errors.append(f"{rid}: RTT models keys {sorted(rtt_models)} != hop_directions {sorted(exp_dirs)}")
            for dir_key in exp_dirs:
                if not isinstance(rtt_models.get(dir_key), str) or not rtt_models.get(dir_key):
                    errors.append(f"{rid}: RTT models missing version for {dir_key!r}")
    elif isinstance(pivot, str) and pivot:
        for dir_key in (f"{lang}->{pivot}", f"{pivot}->{lang}"):
            if not isinstance(rtt_models.get(dir_key), str) or not rtt_models.get(dir_key):
                errors.append(f"{rid}: RTT models missing version for {dir_key!r}")
    exp_pert = f"rtt_{pivot}" if isinstance(pivot, str) else None
    if r.get("perturbation") != exp_pert:
        errors.append(f"{rid}: rtt_perturbed perturbation {r.get('perturbation')!r} != {exp_pert!r}")
    if r.get("perturbation_ops") != [exp_pert]:
        errors.append(f"{rid}: rtt_perturbed perturbation_ops must be [{exp_pert!r}]")
    nrid = str(rid)
    if isinstance(pivot, str) and tier and lang:
        prefix = f"{aid}:{lang}:{tier}:rtt_"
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
        if r.get("candidate_text") != exp_cand:
            errors.append(f"{rid}: candidate_text != base_text[:segment_start] + back_translated_sentence + base_text[segment_end:]")
    if src_sent:
        if src_sent == back:
            errors.append(f"{rid}: RTT back_translated_sentence must differ from source_sentence (no-op)")
        if base_text.count(src_sent) != 1:
            errors.append(f"{rid}: RTT source_sentence is not unique in base_text")
        if not sv._is_prose_like(src_sent):
            errors.append(f"{rid}: RTT source_sentence is not prose-like")
        wc_src = sv.word_count(src_sent)
        if not (10 <= wc_src <= 40):
            errors.append(f"{rid}: RTT source_sentence word count {wc_src} not in [10, 40]")
        if not any(ch.isalpha() for ch in back):
            errors.append(f"{rid}: RTT back_translated_sentence has no letters")
        if not _language_sanity(back, lang):
            errors.append(f"{rid}: RTT back_translated_sentence fails script/length sanity")
        rtt_min_lev = float(rcfg.get("min_levenshtein_ratio", 0.01))
        rtt_max_lev = float(rcfg.get("max_levenshtein_ratio", 0.35))
        rtt_min_wl = float(rcfg.get("min_word_length_ratio", 0.6))
        rtt_max_wl = float(rcfg.get("max_word_length_ratio", 1.7))
        ratio_exp = round(float(sv.llm_levenshtein_ratio(src_sent, back)), 6)
        if rtt_blk.get("levenshtein_ratio") != ratio_exp:
            errors.append(f"{rid}: RTT levenshtein_ratio {rtt_blk.get('levenshtein_ratio')!r} != recomputed {ratio_exp}")
        if not (rtt_min_lev <= ratio_exp <= rtt_max_lev):
            errors.append(f"{rid}: RTT levenshtein_ratio {ratio_exp} outside configured [{rtt_min_lev}, {rtt_max_lev}]")
        sim_exp = round(difflib.SequenceMatcher(None, src_sent, back, autojunk=False).ratio(), 4)
        if rtt_blk.get("similarity") != sim_exp:
            errors.append(f"{rid}: RTT similarity {rtt_blk.get('similarity')!r} != recomputed {sim_exp}")
        in_w_exp = max(1, int(sv.word_count(src_sent)))
        out_w_exp = max(1, int(sv.word_count(back)))
        wlr_exp = round(out_w_exp / in_w_exp, 6)
        if rtt_blk.get("input_words") != in_w_exp or rtt_blk.get("output_words") != out_w_exp:
            errors.append(f"{rid}: RTT input_words/output_words != recomputed {in_w_exp}/{out_w_exp}")
        if rtt_blk.get("word_length_ratio") != wlr_exp:
            errors.append(f"{rid}: RTT word_length_ratio {rtt_blk.get('word_length_ratio')!r} != recomputed {wlr_exp}")
        if not (rtt_min_wl <= wlr_exp <= rtt_max_wl):
            errors.append(f"{rid}: RTT word_length_ratio {wlr_exp} outside configured [{rtt_min_wl}, {rtt_max_wl}]")
        if not isinstance(rtt_blk.get("attempt"), int) or isinstance(rtt_blk.get("attempt"), bool) or rtt_blk.get("attempt") < 0:
            errors.append(f"{rid}: RTT attempt must be a non-negative integer")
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
        if row_typed:
            for field, exp_val in (
                ("rtt_type", rtt_type_v), ("hops", rtt_hops_v), ("pivot_chain", pivot_chain_v),
                ("pivots", pivot_chain_v), ("hop_directions", hop_dirs_v), ("hop_outputs", hop_outputs_v),
            ):
                if prov_rtt.get(field) != exp_val:
                    errors.append(f"{rid}: RTT provenance.{field} != annotations.rtt.{field}")


def validate_pilot_output(dataset_dir: str | Path) -> list[str]:
    """Offline pilot-specific validator for orchestrated human-only datasets.

    Checks the standard artifact layout (documents/anchors/candidates/triplets/subsets/document_groups,
    usage/failures/LICENSE/REPORT/reader/eval_plan/manifest), manifest file hashes/rows/bytes,
    human-only invariants (no BETTER rows/triplets/improve calls), negative labels/prefixes, group
    subset partition consistency, triplet quotas/negative references and stage-status presence.
    Partial stages (budget/time-cap) are allowed with recorded shortfalls.
    """
    errors: list[str] = []
    d = Path(dataset_dir)
    if not (d / "manifest.json").exists():
        return [f"manifest.json missing in {d}"]
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"manifest.json unreadable: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest.json is not an object"]
    for fname in _REQUIRED_OUTPUT_FILES:
        if not (d / fname).exists():
            errors.append(f"missing required file: {fname}")
    for fname in ("documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl", "usage.json"):
        if not (d / fname).exists():
            return errors
    if manifest.get("dataset_type") != "triplets":
        errors.append(f"manifest.dataset_type is {manifest.get('dataset_type')!r}, expected 'triplets'")
    runner = manifest.get("runner")
    runner = runner if isinstance(runner, dict) else {}
    pilot = manifest.get("pilot") or {}
    cfgm = manifest.get("config") or {}
    if runner.get("name") != RUNNER_NAME:
        errors.append(f"manifest.runner.name must be {RUNNER_NAME!r}")
    if not _is_int(runner.get("schema_version")) or runner["schema_version"] != RUNNER_SCHEMA_VERSION:
        errors.append(f"manifest.runner.schema_version must be {RUNNER_SCHEMA_VERSION} for strict CX validation")
    if not pilot.get("run_id") or not pilot.get("signature"):
        errors.append("manifest.pilot.run_id/signature missing")
    langs = manifest.get("languages") or []
    if not langs or ANCHOR_LANG not in langs or len(set(langs)) != len(langs):
        errors.append("manifest.languages must be a non-empty unique list including 'en'")
    if cfgm.get("languages") != langs:
        errors.append("manifest config.languages != manifest.languages")
    if cfgm.get("no_better_for_en") is not True or cfgm.get("batch") is not False:
        errors.append("manifest config.no_better_for_en must be true and config.batch false")
    if cfgm.get("source_roles") != ["human"] or cfgm.get("positive_tiers") != ["human"]:
        errors.append(
            f"human-only invariant violated: source_roles={cfgm.get('source_roles')!r}, "
            f"positive_tiers={cfgm.get('positive_tiers')!r}"
        )
    better = manifest.get("better") or {}
    if not (better.get("skipped") is True and better.get("accepted") == 0 and better.get("rows") == 0
            and better.get("expected") == 0 and better.get("subset_written") is False):
        errors.append(f"manifest.better must record skipped human-only BETTER with zero rows: {better!r}")
    pv = manifest.get("prompt_versions") or {}
    if pv.get("improve") is not None:
        errors.append("manifest.prompt_versions.improve must be null (BETTER skipped)")
    llm_block = manifest.get("llm") or {}
    if llm_block.get("no_improve_stage") is not True:
        errors.append("manifest.llm.no_improve_stage must be true")
    if llm_block.get("backend") == "openai-batch" or llm_block.get("batch") is not False:
        errors.append("manifest.llm batch must be false")
    if pilot.get("status") not in ("complete", "partial"):
        errors.append(f"manifest.pilot.status invalid: {pilot.get('status')!r}")
    stages = pilot.get("stages") or []
    stage_names = {s.get("stage") for s in stages if isinstance(s, dict)}
    for required_stage in STAGE_ORDER:
        if required_stage not in stage_names:
            errors.append(f"manifest.pilot.stages missing stage {required_stage!r}")
    for st in stages:
        if not isinstance(st, dict):
            errors.append("manifest.pilot.stages entry is not an object")
            continue
        if st.get("status") not in ("done", "reused", "skipped", "partial", "partial_budget_stop", "partial_time_cap"):
            errors.append(f"stage {st.get('stage')!r} has unexpected status {st.get('status')!r}")

    def _read_jsonl(p: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    errors.append(f"{p.name} line {lineno} is not an object")
                    break
                out.append(obj)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"cannot parse {p.name}: {exc}")
        return out

    docs = _read_jsonl(d / "documents.jsonl")
    anchors = _read_jsonl(d / "anchors.jsonl")
    rows = _read_jsonl(d / "candidates.jsonl")
    acq = manifest.get("acquisition")
    acq = acq if isinstance(acq, dict) else {}
    if acq.get("source") != cx_training.SOURCE or acq.get("alignment") != cx_training.ALIGNMENT:
        errors.append("manifest acquisition must specify the strict Wikimedia CX alignment")
    if acq.get("selection_mode") not in ("inventory", "explicit_plan"):
        errors.append("manifest acquisition.selection_mode invalid")
    errors.extend(cx_training.coverage_errors(anchors, docs, langs, acq.get("min_target_languages"), acq.get("cx_inputs")))
    errors.extend(cx_training.evidence_errors(docs, langs, acq.get("min_sections")))
    try:
        if acq.get("coverage") != cx_training.coverage_stats(docs, langs):
            errors.append("manifest acquisition.coverage differs from actual documents")
        if acq.get("pages") != cx_training.page_claims(anchors, docs):
            errors.append("manifest acquisition.pages differs from anchor/document claims")
    except (KeyError, TypeError, AttributeError):
        errors.append("cannot compute CX coverage and page claims from malformed rows")
    if (acq.get("titles") != [a.get("source_title") for a in anchors]
            or acq.get("topics") != {a.get("anchor_id"): a.get("topic") for a in anchors}
            or acq.get("fallback_titles") != []):
        errors.append("manifest acquisition title/topic/no-fallback claims differ from anchors")
    lo, hi = acq.get("min_words"), acq.get("max_words")
    length_bounds_valid = _is_int(lo) and _is_int(hi) and cx_training.MIN_LONG_WORDS <= lo <= hi
    if not length_bounds_valid:
        errors.append("manifest acquisition.min_words/max_words are invalid CX length bounds")
    base_info = acq.get("base_corpus")
    base_info = base_info if isinstance(base_info, dict) else {}
    target = base_info.get("target_anchors")
    if not _is_int(target) or target < 1 or target != len(anchors):
        errors.append("manifest acquisition.base_corpus.target_anchors must match the positive anchor count")
    quotas = base_info.get("topic_quotas")
    observed = Counter(a["topic"] for a in anchors if isinstance(a.get("topic"), str) and a["topic"].strip())
    if (not isinstance(quotas, dict) or not quotas
            or any(not topic.strip() or not _is_int(n) or n < 0 for topic, n in quotas.items())
            or sum(observed.values()) != len(anchors)
            or {topic: n for topic, n in quotas.items() if n} != dict(observed)):
        errors.append("manifest acquisition.base_corpus.topic_quotas must match the observed anchor counts by topic")
    if acq.get("selection_mode") == "inventory" and set(observed) != {"CX inventory"}:
        errors.append("inventory mode must not claim inferred topics")
    triplets = _read_jsonl(d / "triplets.jsonl")
    try:
        usage = json.loads((d / "usage.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"usage.json unreadable: {exc}")
        usage = {}
    failures_file = _read_jsonl(d / "failures.jsonl") if (d / "failures.jsonl").exists() else []

    # Manifest file entries cover all files (except manifest) and match hashes/bytes/rows.
    files_info = manifest.get("files")
    if not isinstance(files_info, dict) or not files_info:
        errors.append("manifest.files missing/empty")
        files_info = {}
    actual_files = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - {"manifest.json"}
    listed = set(files_info)
    for rel in sorted(listed - actual_files):
        errors.append(f"manifest.files entry {rel!r} has no file")
    for rel in sorted(actual_files - listed):
        errors.append(f"manifest.files missing entry for {rel}")
    for rel, entry in sorted(files_info.items()):
        p = d / rel
        if not p.is_file() or not isinstance(entry, dict):
            continue
        if entry.get("bytes") != p.stat().st_size:
            errors.append(f"manifest bytes mismatch for {rel}")
        if entry.get("sha256") != _sha256_file(p):
            errors.append(f"manifest sha256 mismatch for {rel}")
        if rel.endswith(".jsonl"):
            if entry.get("rows") != _count_lines(p):
                errors.append(f"manifest rows mismatch for {rel}")
    for rel in ("documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl", "usage.json", "failures.jsonl"):
        if rel not in files_info:
            errors.append(f"manifest.files missing entry for required file {rel}")

    # Anchors / docs coverage.
    anchor_by_id: dict[str, dict[str, Any]] = {}
    for a in anchors:
        aid = str(a.get("anchor_id"))
        if aid in anchor_by_id:
            errors.append(f"duplicate anchor_id {aid!r}")
        anchor_by_id[aid] = a
    doc_by_id: dict[str, dict[str, Any]] = {}
    for doc in docs:
        did = str(doc.get("doc_id"))
        if did in doc_by_id:
            errors.append(f"duplicate doc_id {did!r}")
        doc_by_id[did] = doc
        aid, lg = doc.get("anchor_id"), doc.get("lang")
        if did != f"{aid}:{lg}":
            errors.append(f"doc_id {did!r} != anchor_id:lang")
        if aid not in anchor_by_id:
            errors.append(f"doc {did}: unknown anchor_id")
            continue
        a = anchor_by_id[aid]
        ad = (a["docs"].get(lg) or {}) if isinstance(a.get("docs"), dict) else {}
        if not ad or ad.get("doc_id") != did or ad.get("url") != doc.get("url") or ad.get("title") != doc.get("title") \
                or ad.get("revision_id") != doc.get("revision_id") or ad.get("timestamp") != doc.get("timestamp") \
                or ad.get("word_count") != (doc.get("stats") or {}).get("words") \
                or ad.get("chars") != (doc.get("stats") or {}).get("chars") \
                or ad.get("is_anchor_lang") is not (lg == ANCHOR_LANG) or doc.get("is_anchor_lang") is not (lg == ANCHOR_LANG) \
                or doc.get("topic") != a.get("topic") or doc.get("source_title") != a.get("source_title"):
            errors.append(f"doc {did}: anchor entry differs from documents.jsonl")
        gc = doc.get("group_counts")
        if not isinstance(gc, dict) or set(gc) != set(CANDIDATE_GROUPS):
            errors.append(f"doc {did}: group_counts missing/invalid")
        elif gc.get("better") != 0:
            errors.append(f"doc {did}: better group count must be 0")
        text = doc.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"doc {did}: empty text")
        else:
            words = word_count(text)
            if (doc.get("stats") or {}).get("words") != words or (doc.get("stats") or {}).get("chars") != len(text):
                errors.append(f"doc {did}: stats do not match document text")
            if length_bounds_valid and not lo <= words <= hi:
                errors.append(f"doc {did}: word count outside CX acquisition bounds")
    for aid, a in anchor_by_id.items():
        ad = a.get("docs")
        if not isinstance(ad, dict) or ad.keys() != {lg for lg in langs if f"{aid}:{lg}" in doc_by_id}:
            errors.append(f"{aid}: anchor document map differs from present languages")

    # Candidate rows: human-only, labels, prefixes, groups.
    row_by_id: dict[str, dict[str, Any]] = {}
    human_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    expected_human = {(str(doc["anchor_id"]), str(doc["lang"])) for doc in docs}
    seen_human: set[tuple[str, str]] = set()
    llm_pv_cfg = (cfgm.get("llm_perturbation") or {}).get("prompt_version")
    llm_pv_expected = resolve_perturb_prompt_version(normalize_prompt_version_id(llm_pv_cfg))
    rtt_cfg = cfgm.get("rtt_perturbation") or {}
    rtt_allowed_types = {
        str(e.get("type")) for e in (rtt_cfg.get("types") or {}).values()
        if isinstance(e, dict) and e.get("enabled", True)
    } if isinstance(rtt_cfg.get("types"), dict) else set()
    for i, r in enumerate(rows):
        rid = str(r.get("record_id") or f"row[{i}]")
        if rid in row_by_id:
            errors.append(f"duplicate record_id {rid!r}")
        row_by_id[rid] = r
        aid, lg, kind = r.get("anchor_id"), r.get("lang"), r.get("candidate_kind")
        if aid not in anchor_by_id:
            errors.append(f"{rid}: unknown anchor_id")
            continue
        if lg not in langs:
            errors.append(f"{rid}: unknown lang {lg!r}")
            continue
        if r.get("topic") != anchor_by_id[aid].get("topic"):
            errors.append(f"{rid}: topic mismatch")
        doc = doc_by_id.get(str(r.get("doc_id")))
        if doc is None or doc.get("anchor_id") != aid or doc.get("lang") != lg:
            errors.append(f"{rid}: doc_id does not match anchor/lang")
        elif any(r.get(key) != doc.get(key) for key in ("title", "url", "revision_id", "timestamp")):
            errors.append(f"{rid}: candidate attribution differs from document")
        ann = r.get("annotations")
        if not isinstance(ann, dict):
            errors.append(f"{rid}: annotations missing")
            continue
        status = ann.get("label_status")
        errs = ann.get("errors")
        scores = ann.get("scores")
        if kind == "better":
            errors.append(f"{rid}: candidate_kind 'better' is forbidden in human-only output")
            continue
        if kind not in ("human", "perturbed", "llm_perturbed", "rtt_perturbed"):
            errors.append(f"{rid}: unexpected candidate_kind {kind!r}")
            continue
        expected_group = CANDIDATE_GROUP_BY_KIND[kind]
        if r.get("group") != expected_group:
            errors.append(f"{rid}: group {r.get('group')!r} != {expected_group!r}")
        if kind == "human":
            prov = r.get("provenance")
            if not isinstance(prov, dict) or prov.get("source") != cx_training.SOURCE or doc is None or prov.get("cx") != doc.get("cx"):
                errors.append(f"{rid}: CX candidate provenance differs from document")
            key = (str(aid), str(lg))
            if key in seen_human:
                errors.append(f"{rid}: duplicate human row for {key}")
            seen_human.add(key)
            human_by_key[key] = r
            if rid != f"{aid}:{lg}:human":
                errors.append(f"{rid}: human record_id must be '{aid}:{lg}:human'")
            if r.get("base_tier") != "human" or r.get("role") not in ("anchor", "human"):
                errors.append(f"{rid}: human row base_tier/role invalid")
            exp_status = "anchor_reference" if lg == ANCHOR_LANG else "clean_seed_assumed"
            if status != exp_status:
                errors.append(f"{rid}: human label_status {status!r} != {exp_status!r}")
            if errs != [] or scores is not None:
                errors.append(f"{rid}: human positive must have errors=[] and scores=null")
            if r.get("negative_family") is not None:
                errors.append(f"{rid}: positive row must not carry negative_family")
        elif kind == "perturbed":
            if r.get("negative_family") != "rule_based":
                errors.append(f"{rid}: deterministic negative_family must be 'rule_based'")
            if status != "gold_by_construction":
                errors.append(f"{rid}: perturbed label_status must be 'gold_by_construction'")
            if not isinstance(errs, list) or not errs or not isinstance(scores, dict):
                errors.append(f"{rid}: perturbed row must carry gold errors/scores")
            suffix = rid.rsplit(":", 1)[-1]
            if not (suffix.startswith("neg_") or suffix.startswith("multi_") or ":neg_" in rid or ":multi_" in rid):
                errors.append(f"{rid}: deterministic record_id prefix/suffix invalid")
            if r.get("base_tier") != "human":
                errors.append(f"{rid}: deterministic negative base_tier must be human")
            if not isinstance(r.get("n_injected_errors"), int) or isinstance(r.get("n_injected_errors"), bool):
                errors.append(f"{rid}: n_injected_errors must be int")
        elif kind == "llm_perturbed":
            if r.get("negative_family") != "llm":
                errors.append(f"{rid}: LLM negative_family must be 'llm'")
            if status != "llm_generated_pending_audit":
                errors.append(f"{rid}: llm_perturbed label_status must be 'llm_generated_pending_audit'")
            if not str(r.get("perturbation") or "").startswith("llm_"):
                errors.append(f"{rid}: LLM perturbation prefix must be 'llm_'")
            if ":llm_" not in rid:
                errors.append(f"{rid}: LLM record_id must contain ':llm_'")
            if r.get("base_tier") != "human":
                errors.append(f"{rid}: LLM negative base_tier must be human")
            if not isinstance(r.get("n_injected_errors"), int) or isinstance(r.get("n_injected_errors"), bool) or r["n_injected_errors"] < 1:
                errors.append(f"{rid}: LLM n_injected_errors invalid")
            ann_llm = ann.get("llm")
            if not isinstance(ann_llm, dict):
                errors.append(f"{rid}: LLM annotations.llm missing")
            else:
                if ann_llm.get("prompt_version") != llm_pv_expected:
                    errors.append(
                        f"{rid}: LLM prompt_version {ann_llm.get('prompt_version')!r} != config {llm_pv_expected!r}"
                    )
            for forbidden in ("gold_negative", "gold_positive"):
                if forbidden in r:
                    errors.append(f"{rid}: forbidden field {forbidden!r} on LLM negative")
        elif kind == "rtt_perturbed":
            if r.get("negative_family") != "rtt":
                errors.append(f"{rid}: RTT negative_family must be 'rtt'")
            if status != "rtt_generated_pending_audit":
                errors.append(f"{rid}: rtt_perturbed label_status must be 'rtt_generated_pending_audit'")
            if not str(r.get("perturbation") or "").startswith("rtt_"):
                errors.append(f"{rid}: RTT perturbation prefix must be 'rtt_'")
            if ":rtt_" not in rid:
                errors.append(f"{rid}: RTT record_id must contain ':rtt_'")
            if r.get("complexity") != "rtt" or r.get("n_injected_errors") is not None:
                errors.append(f"{rid}: RTT complexity must be 'rtt' and n_injected_errors null")
            if errs != [] or scores is not None:
                errors.append(f"{rid}: RTT row must have errors=[] and scores=null")
            if r.get("base_tier") != "human":
                errors.append(f"{rid}: RTT negative base_tier must be human")
            rblk = ann.get("rtt")
            if not isinstance(rblk, dict):
                errors.append(f"{rid}: RTT annotations.rtt missing")
            elif rtt_allowed_types and str(rblk.get("rtt_type")) not in rtt_allowed_types:
                errors.append(f"{rid}: RTT type {rblk.get('rtt_type')!r} not enabled in config {sorted(rtt_allowed_types)}")
            for forbidden in ("gold_negative", "gold_positive", "llm_negative"):
                if forbidden in r:
                    errors.append(f"{rid}: forbidden field {forbidden!r} on RTT negative")
    for key in expected_human - seen_human:
        errors.append(f"missing human positive row for {key}")
    extra_human = seen_human - expected_human
    if extra_human:
        errors.append(f"human rows for unknown doc keys: {sorted(extra_human)[:5]}")

    # ---- Strong per-row semantic / replay validation (reusing stock triplet validator helpers) ----
    # Keep .env loading lazy, as in the standalone stock validator.
    from . import validate_triplets as sv

    mcfg = cfgm.get("multi_perturbation") or {}
    lcfg_m = cfgm.get("llm_perturbation") or {}
    rcfg_m = cfgm.get("rtt_perturbation") or {}
    m_strength_cfg = mcfg.get("strength_tiers") if isinstance(mcfg.get("strength_tiers"), dict) else {}
    l_strength_cfg = lcfg_m.get("strength_tiers") if isinstance(lcfg_m.get("strength_tiers"), dict) else {}
    llm_pv_expected, llm_verify_pv_expected, _llm_pv_id = _llm_prompt_versions_from_cfg(lcfg_m)
    llm_verify_cfg = bool(lcfg_m.get("verify", True))
    llm_verify_explicit = "verify" in lcfg_m
    rtt_selection_expected_plans: dict[tuple[str, int], dict[str, Any]] = {}
    if isinstance(rcfg_m.get("selection"), dict):
        human_rows_all = [r for r in rows if r.get("candidate_kind") == "human"]
        try:
            for _dp in _eligible_rtt_bases(human_rows_all, str(rcfg_m.get("base_tier", "better"))):
                _did = str(_dp["doc_id"])
                _bases_dp = list(_dp["bases"])
                _bids = [str(b.get("record_id")) for b in _bases_dp]
                _btexts = {str(b.get("record_id")): str(b.get("candidate_text")) for b in _bases_dp}
                _plans = compute_document_selection_plans(rcfg_m, _did, _btexts, _bids)
                for _pidx, _pobj in _plans.items():
                    rtt_selection_expected_plans[(_did, int(_pidx))] = _pobj
        except Exception as exc:  # noqa: BLE001
            errors.append(f"manifest config.rtt_perturbation.selection invalid: {type(exc).__name__}: {exc}")

    def _stock_checks(rid_v: str, fn: Any) -> None:
        try:
            probs = fn()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{rid_v}: malformed payload during semantic validation ({type(exc).__name__}: {exc})")
            return
        for prob in probs or []:
            errors.append(prob if str(prob).startswith(rid_v) else f"{rid_v}: {prob}")

    for i, r in enumerate(rows):
        rid = str(r.get("record_id") or f"row[{i}]")
        kind = r.get("candidate_kind")
        cand_text = r.get("candidate_text")
        if not isinstance(cand_text, str) or not cand_text.strip():
            errors.append(f"{rid}: candidate_text must be a non-empty string")
            cand_text = cand_text if isinstance(cand_text, str) else ""
        aid, lg = r.get("anchor_id"), r.get("lang")
        if kind == "human":
            doc = doc_by_id.get(str(r.get("doc_id")))
            if doc is not None and r.get("candidate_text") != doc.get("text"):
                errors.append(f"{rid}: human candidate_text differs from documents.jsonl text")
            continue
        if kind not in ("perturbed", "llm_perturbed", "rtt_perturbed"):
            continue
        base_rid = r.get("base_record_id")
        base_row = row_by_id.get(str(base_rid))
        base_text = r.get("base_text")
        if base_row is None:
            errors.append(f"{rid}: base_record_id {base_rid!r} not found")
        else:
            if base_row.get("candidate_kind") != "human":
                errors.append(f"{rid}: base row must be the human row in human-only output")
            if base_row.get("lang") != lg or base_row.get("anchor_id") != aid:
                errors.append(f"{rid}: base row lang/anchor mismatch")
            if base_row.get("candidate_text") != base_text:
                errors.append(f"{rid}: base_text != base row candidate_text")
        if str(base_rid) != f"{aid}:{lg}:human":
            errors.append(f"{rid}: base_record_id must be {aid}:{lg}:human")
        if not isinstance(base_text, str) or not base_text:
            errors.append(f"{rid}: base_text missing/empty")
            base_text = base_text if isinstance(base_text, str) else ""
        if base_text and cand_text == base_text:
            errors.append(f"{rid}: negative candidate_text is identical to base_text (no-op)")
        ann = r.get("annotations") if isinstance(r.get("annotations"), dict) else {}
        errs = ann.get("errors")
        if not isinstance(errs, list):
            errors.append(f"{rid}: annotations.errors must be a list")
            errs = []

        if kind == "perturbed":
            ops_field = r.get("perturbation_ops")
            complexity = r.get("complexity")
            if not isinstance(ops_field, list) or not ops_field or any(
                not isinstance(o, str) or o not in sv.PERTURBATIONS for o in ops_field
            ):
                errors.append(f"{rid}: perturbed perturbation_ops invalid: {ops_field!r}")
                ops_field = []
            else:
                ops_field = list(ops_field)
            if len(set(ops_field)) != len(ops_field):
                errors.append(f"{rid}: perturbed perturbation_ops contains duplicates")
            mops_cfg = mcfg.get("ops") if isinstance(mcfg.get("ops"), list) else []
            if mops_cfg:
                bad_ops = [o for o in ops_field if o not in mops_cfg]
                if bad_ops:
                    errors.append(f"{rid}: perturbed ops not in configured multi_perturbation.ops: {bad_ops}")
                else:
                    idxs = [mops_cfg.index(o) for o in ops_field]
                    if idxs != sorted(idxs):
                        errors.append(f"{rid}: perturbed perturbation_ops are not in canonical multi_perturbation.ops order")
            if "untranslated_insert" in ops_field:
                errors.append(f"{rid}: untranslated_insert is not allowed in the triplet negative pool")
            k = len(ops_field)
            n_inj = r.get("n_injected_errors")
            if not _is_int(n_inj) or n_inj != k:
                errors.append(f"{rid}: perturbed n_injected_errors {n_inj!r} != len(perturbation_ops) {k}")
            if complexity not in ("single", "multi"):
                errors.append(f"{rid}: perturbed complexity must be 'single' or 'multi', got {complexity!r}")
            row_tier = r.get("perturbation_tier")
            tier_def = m_strength_cfg.get(row_tier) if isinstance(row_tier, str) else None
            if m_strength_cfg:
                if not isinstance(row_tier, str) or not isinstance(tier_def, dict):
                    errors.append(f"{rid}: perturbed row missing/invalid perturbation_tier {row_tier!r}")
                    tier_def = None
            elif row_tier is not None:
                errors.append(f"{rid}: perturbed row carries perturbation_tier but strength_tiers is not configured")
            if isinstance(tier_def, dict):
                tlo, thi = int(tier_def["errors"][0]), int(tier_def["errors"][1])
                if not (tlo <= k <= thi):
                    errors.append(f"{rid}: perturbed row n={k} outside strength tier {row_tier!r} errors range [{tlo}, {thi}]")
            if complexity == "single":
                if k != 1:
                    errors.append(f"{rid}: single perturbed row requires exactly one op, got {ops_field!r}")
                if ops_field and r.get("perturbation") != ops_field[0]:
                    errors.append(f"{rid}: single perturbed perturbation must equal perturbation_ops[0]")
                exp_rid = f"{aid}:{lg}:human:neg_{ops_field[0]}" if ops_field else ""
                if rid != exp_rid:
                    errors.append(f"{rid}: single perturbed record_id must be {exp_rid!r}")
            elif complexity == "multi":
                if k < 2:
                    errors.append(f"{rid}: multi perturbed row requires >=2 ops, got {ops_field!r}")
                if ops_field and r.get("perturbation") != "+".join(ops_field):
                    errors.append(f"{rid}: multi perturbed perturbation must equal '+'.join(perturbation_ops)")
                prefix = f"{aid}:{lg}:human:multi_"
                if ops_field and not rid.startswith(prefix):
                    errors.append(f"{rid}: multi perturbed record_id must start with {prefix!r}")
                elif ops_field:
                    seq, _, rest = rid[len(prefix):].partition("_")
                    if not seq.isdigit() or int(seq) < 1 or rest != "+".join(ops_field):
                        errors.append(f"{rid}: multi perturbed record_id suffix must be 'multi_<seq>_<ops>'")
            prov = r.get("provenance")
            if not isinstance(prov, dict):
                errors.append(f"{rid}: perturbed provenance must be an object")
                prov = {}
            exp_gen = "deterministic" if complexity == "single" else "deterministic_multi"
            if prov.get("generator") != exp_gen:
                errors.append(f"{rid}: perturbed provenance.generator {prov.get('generator')!r} != {exp_gen!r}")
            if prov.get("base_record_id") != base_rid or prov.get("base_tier") != "human":
                errors.append(f"{rid}: perturbed provenance base_record_id/base_tier mismatch")
            if complexity == "multi" and prov.get("ops") != ops_field:
                errors.append(f"{rid}: perturbed provenance.ops != perturbation_ops")
            if complexity == "single" and ops_field and prov.get("op") != ops_field[0]:
                errors.append(f"{rid}: perturbed provenance.op != perturbation op")
            if m_strength_cfg and isinstance(tier_def, dict):
                if prov.get("selection") != "strength_tiers":
                    errors.append(f"{rid}: perturbed provenance.selection must be 'strength_tiers'")
                if prov.get("perturbation_tier") != row_tier:
                    errors.append(f"{rid}: perturbed provenance.perturbation_tier mismatch")
                if prov.get("tier_errors_range") != list(tier_def["errors"]):
                    errors.append(f"{rid}: perturbed provenance.tier_errors_range mismatch")
                if prov.get("distinct_sentences") != bool(tier_def.get("distinct_sentences", False)):
                    errors.append(f"{rid}: perturbed provenance.distinct_sentences mismatch")
            if prov.get("text_policy") != sv.TEXT_STRICT_POLICY:
                errors.append(f"{rid}: perturbed provenance.text_policy must be {sv.TEXT_STRICT_POLICY!r}")
            if "ne_swap" in ops_field and prov.get("ne_swap_policy") != "strict_v1":
                errors.append(f"{rid}: perturbed provenance.ne_swap_policy must be 'strict_v1' when ne_swap present")
            if len(errs) != k:
                errors.append(f"{rid}: perturbed row expected {k} gold errors (len(perturbation_ops)), got {len(errs)}")
            if [e.get("perturbation") if isinstance(e, dict) else None for e in errs] != ops_field:
                errors.append(f"{rid}: perturbed gold errors perturbations do not match perturbation_ops order/list")
            for perr in errs:
                if not isinstance(perr, dict):
                    errors.append(f"{rid}: perturbed gold error is not an object")
                    continue
                eop = perr.get("perturbation")
                if eop not in ops_field:
                    errors.append(f"{rid}: perturbed error perturbation {eop!r} not in perturbation_ops")
                    continue
                _stock_checks(rid, lambda _e=perr, _op=str(eop), _rid=rid, _base=base_text, _cand=cand_text,
                              _multi=(complexity == "multi"): sv._check_error_semantics(
                    _rid, _op, _base, _cand, _e, multi=_multi
                ))
                if eop == "ne_swap":
                    _stock_checks(rid, lambda _e=perr, _rid=rid, _cand=cand_text:
                                  sv._check_ne_swap_strict(_rid, _e, _cand))
                if not isinstance(perr.get("note"), str) or not str(perr.get("note")).strip():
                    errors.append(f"{rid}: perturbed gold error note missing/empty")
            _stock_checks(rid, lambda _rid=rid, _base=base_text, _cand=cand_text, _errs=errs, _ops=ops_field:
                          sv._check_text_policy_strict(_rid, _base, _cand, _errs, _ops))
            if complexity == "single" and len(errs) == 1 and isinstance(errs[0], dict) and ops_field:
                e = errs[0]
                s_off, e_off = e.get("span_start"), e.get("span_end")
                if _is_int(s_off) and _is_int(e_off) and 0 <= s_off <= e_off <= len(cand_text):
                    _stock_checks(rid, lambda _ops=ops_field, _base=base_text, _cand=cand_text,
                                  _s=int(s_off), _e_off=int(e_off), _err=e: sv._check_perturbation_replay(
                        _ops[0], _base, _cand, _s, _e_off, _err
                    ))
            if complexity == "multi":
                _stock_checks(rid, lambda _rid=rid, _errs=errs:
                              sv._check_no_overlap(_rid, [e for e in _errs if isinstance(e, dict)]))
            if isinstance(tier_def, dict) and bool(tier_def.get("distinct_sentences", False)):
                try:
                    if not sv._errors_distinct_sentences_v(cand_text, [e for e in errs if isinstance(e, dict)]):
                        errors.append(f"{rid}: strength tier {row_tier!r} distinct_sentences=true violation")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rid}: distinct_sentences check failed ({type(exc).__name__}: {exc})")
            _stock_checks(rid, lambda _rid=rid, _r=r, _cand=cand_text, _errs=errs:
                          sv._check_scores(_rid, _r, _cand, _errs))

        elif kind == "llm_perturbed":
            ops_full = r.get("perturbation_ops")
            raw_ops: list[str] = []
            if not isinstance(ops_full, list) or not ops_full:
                errors.append(f"{rid}: llm_perturbed perturbation_ops invalid: {ops_full!r}")
                ops_full = []
            else:
                for o in ops_full:
                    if not isinstance(o, str) or not o.startswith("llm_") or o[4:] not in sv.LLM_OPS:
                        errors.append(f"{rid}: llm_perturbed perturbation_ops has invalid full op id {o!r}")
                    else:
                        raw_ops.append(o[4:])
                ops_full = [str(o) for o in ops_full]
            if len(set(ops_full)) != len(ops_full):
                errors.append(f"{rid}: llm_perturbed perturbation_ops contains duplicates")
            k = len(raw_ops)
            lops_cfg = lcfg_m.get("ops") if isinstance(lcfg_m.get("ops"), list) else []
            if lops_cfg:
                bad_ops = [o for o in raw_ops if o not in lops_cfg]
                if bad_ops:
                    errors.append(f"{rid}: llm_perturbed ops not in configured llm_perturbation.ops: {bad_ops}")
                else:
                    idxs = [lops_cfg.index(o) for o in raw_ops]
                    if len(set(idxs)) != len(idxs) or idxs != sorted(idxs):
                        errors.append(f"{rid}: llm_perturbed perturbation_ops are not in canonical configured ops order")
            n_inj = r.get("n_injected_errors")
            if not _is_int(n_inj) or n_inj != k:
                errors.append(f"{rid}: llm_perturbed n_injected_errors {n_inj!r} != len(perturbation_ops) {k}")
            exp_complexity = "single" if k == 1 else "multi"
            if r.get("complexity") != exp_complexity:
                errors.append(f"{rid}: llm_perturbed complexity must be {exp_complexity!r}, got {r.get('complexity')!r}")
            row_tier = r.get("perturbation_tier")
            tier_def = l_strength_cfg.get(row_tier) if isinstance(row_tier, str) else None
            if l_strength_cfg:
                if not isinstance(row_tier, str) or not isinstance(tier_def, dict):
                    errors.append(f"{rid}: llm_perturbed row missing/invalid perturbation_tier {row_tier!r}")
                    tier_def = None
            elif row_tier is not None:
                errors.append(f"{rid}: llm_perturbed row carries perturbation_tier but strength_tiers is not configured")
            if isinstance(tier_def, dict):
                elo, ehi = int(tier_def["edits"][0]), int(tier_def["edits"][1])
                if not (elo <= k <= ehi):
                    errors.append(f"{rid}: llm_perturbed row n={k} outside strength tier {row_tier!r} edits range [{elo}, {ehi}]")
            if k == 1 and ops_full:
                if r.get("perturbation") != ops_full[0]:
                    errors.append(f"{rid}: single llm_perturbed perturbation must equal perturbation_ops[0]")
                exp_rid = f"{aid}:{lg}:human:{ops_full[0]}"
                if rid != exp_rid:
                    errors.append(f"{rid}: single llm_perturbed record_id must be {exp_rid!r}")
            elif k >= 2 and ops_full:
                if r.get("perturbation") != "+".join(ops_full):
                    errors.append(f"{rid}: multi llm_perturbed perturbation must equal '+'.join(perturbation_ops)")
                prefix = f"{aid}:{lg}:human:llm_multi_"
                if not rid.startswith(prefix):
                    errors.append(f"{rid}: multi llm_perturbed record_id must start with {prefix!r}")
                else:
                    seq, _, rest = rid[len(prefix):].partition("_")
                    if not seq.isdigit() or int(seq) < 1 or rest != "+".join(ops_full):
                        errors.append(f"{rid}: multi llm_perturbed record_id suffix must be 'llm_multi_<seq>_<ops>'")
            prov = r.get("provenance")
            if not isinstance(prov, dict):
                errors.append(f"{rid}: llm_perturbed provenance must be an object")
                prov = {}
            exp_gen = "llm" if k == 1 else "llm_multi"
            if prov.get("generator") != exp_gen:
                errors.append(f"{rid}: llm_perturbed provenance.generator {prov.get('generator')!r} != {exp_gen!r}")
            if prov.get("base_record_id") != base_rid or prov.get("base_tier") != "human":
                errors.append(f"{rid}: llm_perturbed provenance base_record_id/base_tier mismatch")
            if prov.get("ops") != raw_ops or prov.get("perturbation_ops") != ops_full:
                errors.append(f"{rid}: llm_perturbed provenance ops mismatch")
            if prov.get("n_injected_errors") != k:
                errors.append(f"{rid}: llm_perturbed provenance.n_injected_errors mismatch")
            if prov.get("prompt_version") != llm_pv_expected:
                errors.append(f"{rid}: llm_perturbed provenance.prompt_version mismatch")
            if prov.get("verified") != llm_verify_cfg:
                errors.append(f"{rid}: llm_perturbed provenance.verified mismatch")
            if l_strength_cfg:
                if prov.get("selection") != "strength_tiers":
                    errors.append(f"{rid}: llm_perturbed provenance.selection must be 'strength_tiers'")
                if prov.get("perturbation_tier") != row_tier:
                    errors.append(f"{rid}: llm_perturbed provenance.perturbation_tier mismatch")
            llm_blk = ann.get("llm")
            if not isinstance(llm_blk, dict):
                errors.append(f"{rid}: llm_perturbed annotations.llm missing")
                llm_blk = {}
            if len(errs) != k:
                errors.append(f"{rid}: llm_perturbed row expected {k} errors (len(perturbation_ops)), got {len(errs)}")
            if [e.get("perturbation") if isinstance(e, dict) else None for e in errs] != ops_full:
                errors.append(f"{rid}: llm_perturbed error perturbations do not match perturbation_ops order/list")
            for idx_e, perr in enumerate(errs):
                if not isinstance(perr, dict):
                    errors.append(f"{rid}: llm_perturbed error is not an object")
                    continue
                raw_op_i = raw_ops[idx_e] if idx_e < len(raw_ops) else str(perr.get("perturbation") or "")[4:]
                _stock_checks(rid, lambda _e=perr, _op=raw_op_i, _rid=rid, _cand=cand_text:
                              sv._check_llm_error_semantics(_rid, _op, _cand, _e))
                if not isinstance(perr.get("note"), str) or not str(perr.get("note")).strip():
                    errors.append(f"{rid}: llm_perturbed error note missing/empty")
            _stock_checks(rid, lambda _rid=rid, _errs=errs:
                          sv._check_no_overlap(_rid, [e for e in _errs if isinstance(e, dict)]))
            _stock_checks(rid, lambda _rid=rid, _r=r, _cand=cand_text, _errs=errs:
                          sv._check_scores(_rid, _r, _cand, _errs))
            _stock_checks(rid, lambda _rid=rid, _base=base_text, _cand=cand_text, _r=r, _errs=errs,
                          _raw=raw_ops, _pv=llm_pv_expected, _v=llm_verify_cfg, _ve=llm_verify_explicit,
                          _vpv=llm_verify_pv_expected: sv._check_llm_row_replay(
                _rid, _base, _cand, _r, _errs, _raw, _pv,
                llm_verify=_v, verify_explicit=_ve, pv_perturb_verify=_vpv,
            ))
            qc_blk = llm_blk.get("quality_control")
            if not isinstance(qc_blk, dict):
                errors.append(f"{rid}: llm_perturbed annotations.llm.quality_control missing")
            else:
                if qc_blk.get("verified") != llm_verify_cfg or qc_blk.get("verify") != llm_verify_cfg:
                    errors.append(f"{rid}: quality_control verified/verify mismatch config")
                if qc_blk.get("ops") != raw_ops:
                    errors.append(f"{rid}: quality_control.ops mismatch")
                if qc_blk.get("prompt_version") != llm_pv_expected:
                    errors.append(f"{rid}: quality_control.prompt_version mismatch")
                exp_vpv = llm_verify_pv_expected if llm_verify_cfg else None
                if qc_blk.get("verify_prompt_version") != exp_vpv:
                    errors.append(f"{rid}: quality_control.verify_prompt_version mismatch")

        elif kind == "rtt_perturbed":
            rtt_blk = ann.get("rtt")
            if not isinstance(rtt_blk, dict):
                errors.append(f"{rid}: rtt_perturbed annotations.rtt missing")
                rtt_blk = {}
            if isinstance(rcfg_m.get("selection"), dict):
                sel_cfg = rcfg_m.get("selection") or {}
                try:
                    max_att = int(rcfg_m.get("max_attempts_per_row", 12))
                    min_lev = float(rcfg_m.get("min_levenshtein_ratio", 0.01))
                    max_lev = float(rcfg_m.get("max_levenshtein_ratio", 0.35))
                    min_wl = float(rcfg_m.get("min_word_length_ratio", 0.6))
                    max_wl = float(rcfg_m.get("max_word_length_ratio", 1.7))
                except (TypeError, ValueError):
                    max_att, min_lev, max_lev, min_wl, max_wl = 12, 0.01, 0.35, 0.6, 1.7
                    errors.append(f"{rid}: invalid RTT numeric config in manifest")
                plan_idx_v = rtt_blk.get("plan_index")
                exp_plan = rtt_selection_expected_plans.get(
                    (str(r.get("doc_id")), int(plan_idx_v))
                    if _is_int(plan_idx_v) else (str(r.get("doc_id")), -1)
                )
                try:
                    sv._check_rtt_selection_row(
                        rid, r, rtt_blk, base_text, lang=str(lg), base_rid=base_rid,
                        rtt_selection_cfg=sel_cfg,
                        rtt_types_cfg=rcfg_m.get("types") if isinstance(rcfg_m.get("types"), dict) else {},
                        rtt_max_attempts=max_att, rtt_min_lev=min_lev, rtt_max_lev=max_lev,
                        rtt_min_wl=min_wl, rtt_max_wl=max_wl, exp_plan=exp_plan, errors=errors,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rid}: RTT selection validation failed ({type(exc).__name__}: {exc})")
            else:
                try:
                    _validate_rtt_nonselection_row(
                        rid, r, rtt_blk, base_text, lang=str(lg), base_rid=base_rid,
                        rcfg=rcfg_m, sv=sv, errors=errors,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rid}: RTT validation failed ({type(exc).__name__}: {exc})")

    # Subsets / groups consistency.
    groups_block = manifest.get("groups") or {}
    if groups_block.get("order") != list(CANDIDATE_GROUPS):
        errors.append("manifest.groups.order mismatch")
    defs = groups_block.get("definitions") or {}
    if set(defs) != set(CANDIDATE_GROUPS):
        errors.append("manifest.groups.definitions must define canonical groups")
    actual_counts = {g: 0 for g in CANDIDATE_GROUPS}
    exp_doc_group_ids: dict[str, dict[str, list[str]]] = {
        str(doc["doc_id"]): {g: [] for g in CANDIDATE_GROUPS} for doc in docs
    }
    for r in rows:
        g = r.get("group")
        if g not in actual_counts:
            continue
        actual_counts[g] += 1
        exp_doc_group_ids.setdefault(str(r.get("doc_id")), {k: [] for k in CANDIDATE_GROUPS})[g].append(str(r.get("record_id")))
    if groups_block.get("counts") != actual_counts:
        errors.append(f"manifest.groups.counts {groups_block.get('counts')!r} != actual {actual_counts!r}")
    if actual_counts["better"] != 0:
        errors.append("better group must be empty")
    exp_subset_files = {g: f"{SUBSET_DIR}/{g}.jsonl" for g in CANDIDATE_GROUPS if actual_counts[g] > 0}
    if groups_block.get("subset_files") != exp_subset_files:
        errors.append(f"manifest.groups.subset_files {groups_block.get('subset_files')!r} != {exp_subset_files!r}")
    if "better" in exp_subset_files:
        errors.append("better subset file must not exist")
    actual_subset_files = {
        p.relative_to(d).as_posix() for p in (d / SUBSET_DIR).glob("*.jsonl")
    } if (d / SUBSET_DIR).exists() else set()
    exp_all_subsets = set(exp_subset_files.values()) | {DOCUMENT_GROUPS_FILE}
    for rel in sorted(actual_subset_files - exp_all_subsets):
        errors.append(f"unexpected subset file {rel}")
    for g, rel in exp_subset_files.items():
        p = d / rel
        if not p.exists():
            errors.append(f"missing subset file {rel}")
            continue
        sub_rows = _read_jsonl(p)
        exp_rows = [r for r in rows if r.get("group") == g]
        if sub_rows != exp_rows:
            errors.append(f"subset {rel} is not an exact deterministic-order partition of candidates group {g!r}")
    dg_rows = _read_jsonl(d / DOCUMENT_GROUPS_FILE) if (d / DOCUMENT_GROUPS_FILE).exists() else []
    if len(dg_rows) != len(docs):
        errors.append(f"document_groups rows {len(dg_rows)} != documents {len(docs)}")
    dg_by_id = {str(x.get("doc_id")): x for x in dg_rows}
    for doc in docs:
        did = str(doc["doc_id"])
        dg = dg_by_id.get(did)
        if dg is None:
            errors.append(f"document_groups missing {did}")
            continue
        exp_gc = {g: len(exp_doc_group_ids.get(did, {}).get(g, [])) for g in CANDIDATE_GROUPS}
        if dg.get("group_counts") != exp_gc:
            errors.append(f"document_groups[{did}] group_counts mismatch")
        if dg.get("group_record_ids") != {g: exp_doc_group_ids.get(did, {}).get(g, []) for g in CANDIDATE_GROUPS}:
            errors.append(f"document_groups[{did}] group_record_ids mismatch")
        if doc.get("group_counts") != exp_gc:
            errors.append(f"documents[{did}] group_counts mismatch")
    exp_docs_with = {g: sum(1 for did in exp_doc_group_ids if exp_doc_group_ids[did][g]) for g in CANDIDATE_GROUPS}
    if groups_block.get("docs_with_items") != exp_docs_with:
        errors.append("manifest.groups.docs_with_items mismatch")

    # Sampling + triplets quotas/references.
    negpp = int(cfgm.get("negatives_per_positive") or 0)
    mnegpp = int(cfgm.get("multi_negatives_per_positive") or 0)
    rttnegpp = int(cfgm.get("rtt_negatives_per_positive") or 0)
    samp = manifest.get("sampling") or {}
    pairs = samp.get("pairs") or []
    if not isinstance(pairs, list) or any(not isinstance(p, dict) for p in pairs):
        errors.append("sampling.pairs must be a list of objects")
        pairs = []
    if samp.get("n_pairs_sampled") != len(pairs):
        errors.append("sampling.n_pairs_sampled != len(pairs)")
    actual_language_sets: dict[str, set[str]] = {}
    for doc in docs:
        actual_language_sets.setdefault(doc["anchor_id"], set()).add(doc["lang"])
    sampling_anchors = [
        {"anchor_id": aid, "languages": [lg for lg in langs if lg in actual_language_sets.get(aid, ())]}
        for aid in anchor_by_id
    ]
    pair_fields = ("anchor_id", "source_lang", "target_lang")
    pair_limit, seed = cfgm.get("pairs_per_anchor"), cfgm.get("seed")
    if not _is_int(pair_limit) or not 1 <= pair_limit <= len(langs) * (len(langs) - 1) or not _is_int(seed):
        errors.append("invalid CX sampling configuration")
    else:
        expected = sample_pairs(sampling_anchors, langs, pair_limit, seed)
        available_count = sum(len(a["languages"]) * (len(a["languages"]) - 1) for a in sampling_anchors)
        src_counts = Counter(p["source_lang"] for p in expected)
        tgt_counts = Counter(p["target_lang"] for p in expected)
        if ([{k: p.get(k) for k in pair_fields} for p in pairs] != expected
                or samp.get("total_available_anchor_pairs") != available_count
                or samp.get("total_possible_pairs") != len(langs) * (len(langs) - 1)
                or samp.get("source_pair_counts") != {lg: src_counts[lg] for lg in langs}
                or samp.get("target_pair_counts") != {lg: tgt_counts[lg] for lg in langs}
                or samp.get("pairs_per_anchor") != pair_limit or samp.get("seed") != seed):
            errors.append("sampling claims differ from deterministic sampling of present languages")
    triplet_by_id: dict[str, dict[str, Any]] = {}
    trip_by_pair: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for t in triplets:
        tid = str(t.get("triplet_id"))
        if tid in triplet_by_id:
            errors.append(f"duplicate triplet_id {tid!r}")
        triplet_by_id[tid] = t
        trip_by_pair.setdefault((str(t.get("anchor_id")), str(t.get("source_lang")), str(t.get("target_lang"))), []).append(t)
        s_lang, t_lang = t.get("source_lang"), t.get("target_lang")
        s_role, p_tier = t.get("source_role"), t.get("positive_tier")
        if s_lang not in langs or t_lang not in langs or s_lang == t_lang:
            errors.append(f"triplet {tid}: invalid language pair {s_lang!r}->{t_lang!r}")
        if s_role not in ("anchor", "human"):
            errors.append(f"triplet {tid}: source_role must be anchor/human (human-only), got {s_role!r}")
        if p_tier != "human":
            errors.append(f"triplet {tid}: positive_tier must be 'human', got {p_tier!r}")
        if s_lang == ANCHOR_LANG and s_role != "anchor":
            errors.append(f"triplet {tid}: English source_role must be 'anchor'")
        if s_role == "human" and s_lang == ANCHOR_LANG:
            errors.append(f"triplet {tid}: English source must use anchor role")
        aid_t = str(t.get("anchor_id"))
        anchor_obj = anchor_by_id.get(aid_t)
        if anchor_obj is None:
            errors.append(f"triplet {tid}: unknown anchor_id {aid_t!r}")
        else:
            if t.get("topic") != anchor_obj.get("topic"):
                errors.append(f"triplet {tid}: topic mismatch with anchor")
        src_doc = doc_by_id.get(f"{aid_t}:{s_lang}")
        tgt_doc = doc_by_id.get(f"{aid_t}:{t_lang}")
        if src_doc is None or tgt_doc is None:
            errors.append(f"triplet {tid}: missing source/target document")
        else:
            for prefix_t, doc_t in (("source", src_doc), ("target", tgt_doc)):
                if t.get(f"{prefix_t}_doc_id") != str(doc_t.get("doc_id")):
                    errors.append(f"triplet {tid}: {prefix_t}_doc_id mismatch")
                if t.get(f"{prefix_t}_title") != doc_t.get("title"):
                    errors.append(f"triplet {tid}: {prefix_t}_title mismatch")
                if t.get(f"{prefix_t}_url") != doc_t.get("url"):
                    errors.append(f"triplet {tid}: {prefix_t}_url mismatch")
                if str(t.get(f"{prefix_t}_revision_id")) != str(doc_t.get("revision_id")):
                    errors.append(f"triplet {tid}: {prefix_t}_revision_id mismatch")
        src_row = row_by_id.get(str(t.get("source_record_id")))
        pos_row = row_by_id.get(str(t.get("positive_record_id")))
        neg_row = row_by_id.get(str(t.get("negative_record_id")))
        if src_row is None or src_row.get("candidate_kind") != "human" or src_row.get("lang") != s_lang:
            errors.append(f"triplet {tid}: source_record_id is not a human row in source lang")
        else:
            if src_row.get("anchor_id") != aid_t or src_row.get("doc_id") != f"{aid_t}:{s_lang}":
                errors.append(f"triplet {tid}: source row anchor/doc mismatch")
            if t.get("source_text") != src_row.get("candidate_text"):
                errors.append(f"triplet {tid}: source_text != source row candidate_text")
            if t.get("source_record_id") != f"{aid_t}:{s_lang}:human":
                errors.append(f"triplet {tid}: source_record_id must be {aid_t}:{s_lang}:human")
        if pos_row is None or pos_row.get("candidate_kind") != "human" or pos_row.get("lang") != t_lang:
            errors.append(f"triplet {tid}: positive_record_id is not a human row in target lang")
        else:
            if pos_row.get("anchor_id") != aid_t or pos_row.get("doc_id") != f"{aid_t}:{t_lang}":
                errors.append(f"triplet {tid}: positive row anchor/doc mismatch")
            if t.get("positive_text") != pos_row.get("candidate_text"):
                errors.append(f"triplet {tid}: positive_text != positive row candidate_text")
            if t.get("positive_record_id") != f"{aid_t}:{t_lang}:human":
                errors.append(f"triplet {tid}: positive_record_id must be {aid_t}:{t_lang}:human")
        if neg_row is None:
            errors.append(f"triplet {tid}: negative_record_id unknown")
            continue
        if neg_row.get("candidate_kind") not in ("perturbed", "llm_perturbed", "rtt_perturbed"):
            errors.append(f"triplet {tid}: negative is not a negative candidate row")
        if neg_row.get("anchor_id") != aid_t:
            errors.append(f"triplet {tid}: negative anchor_id mismatch")
        if neg_row.get("lang") != t_lang or neg_row.get("base_tier") != p_tier:
            errors.append(f"triplet {tid}: negative lang/base_tier mismatch")
        if neg_row.get("doc_id") != f"{aid_t}:{t_lang}":
            errors.append(f"triplet {tid}: negative doc_id mismatch")
        if t.get("negative_text") != neg_row.get("candidate_text"):
            errors.append(f"triplet {tid}: negative_text != negative row candidate_text")
        if t.get("negative_group") != neg_row.get("group"):
            errors.append(f"triplet {tid}: negative_group mismatch")
        if t.get("negative_op") != neg_row.get("perturbation"):
            errors.append(f"triplet {tid}: negative_op != negative row perturbation")
        if t.get("negative_ops") != neg_row.get("perturbation_ops"):
            errors.append(f"triplet {tid}: negative_ops != negative row perturbation_ops")
        if t.get("negative_complexity") != neg_row.get("complexity"):
            errors.append(f"triplet {tid}: negative_complexity != negative row complexity")
        neg_suffix = str(neg_row.get("record_id") or "").rsplit(":", 1)[-1]
        exp_tid = f"{aid_t}:{s_lang}>{t_lang}:{s_role}>{p_tier}:{neg_suffix}"
        if tid != exp_tid:
            errors.append(f"triplet {tid}: triplet_id must be {exp_tid!r}")
        nann_t = neg_row.get("annotations") or {}
        neg_kind_t = neg_row.get("candidate_kind")
        if neg_kind_t == "rtt_perturbed":
            if "negative_injected_error_count" not in t or t.get("negative_injected_error_count") is not None:
                errors.append(f"triplet {tid}: RTT triplet negative_injected_error_count must be null")
        elif "negative_injected_error_count" in t:
            if (t.get("negative_injected_error_count") != neg_row.get("n_injected_errors")
                    or t.get("negative_injected_error_count") != len(neg_row.get("perturbation_ops") or [])):
                errors.append(f"triplet {tid}: negative_injected_error_count != negative row n_injected_errors/len(negative_ops)")
        if neg_row.get("perturbation_tier") is not None:
            if t.get("perturbation_tier") != neg_row.get("perturbation_tier"):
                errors.append(f"triplet {tid}: perturbation_tier != negative row perturbation_tier")
        elif "perturbation_tier" in t:
            errors.append(f"triplet {tid}: carries perturbation_tier but negative row has none")
        if "gold_positive" in t:
            errors.append(f"triplet {tid}: must not contain gold_positive")
        if neg_kind_t == "llm_perturbed":
            if "gold_negative" in t:
                errors.append(f"triplet {tid}: LLM negative triplet must not carry gold_negative")
            ln = t.get("llm_negative")
            if not isinstance(ln, dict) or not ln:
                errors.append(f"triplet {tid}: LLM negative triplet missing llm_negative payload")
                ln = {}
            if ln.get("label_status") != "llm_generated_pending_audit":
                errors.append(f"triplet {tid}: llm_negative.label_status must be 'llm_generated_pending_audit'")
            if ln.get("errors") != nann_t.get("errors"):
                errors.append(f"triplet {tid}: llm_negative.errors != negative row annotations.errors")
            if ln.get("scores") != nann_t.get("scores"):
                errors.append(f"triplet {tid}: llm_negative.scores != negative row annotations.scores")
            if ln.get("error_count") != len(ln.get("errors") or []) or ln.get("error_count") != neg_row.get("n_injected_errors"):
                errors.append(f"triplet {tid}: llm_negative.error_count mismatch")
            if isinstance(ln.get("scores"), dict) and ln.get("penalty_total") != ln["scores"].get("penalty_total"):
                errors.append(f"triplet {tid}: llm_negative.penalty_total mismatch")
            if neg_row.get("perturbation_tier") is not None and ln.get("perturbation_tier") != neg_row.get("perturbation_tier"):
                errors.append(f"triplet {tid}: llm_negative.perturbation_tier mismatch")
        elif neg_kind_t == "rtt_perturbed":
            if not isinstance(t.get("rtt_negative"), dict):
                errors.append(f"triplet {tid}: RTT negative triplet missing rtt_negative payload")
            for forbidden in ("gold_negative", "llm_negative"):
                if forbidden in t:
                    errors.append(f"triplet {tid}: RTT negative triplet must not carry {forbidden}")
            rn = t.get("rtt_negative") if isinstance(t.get("rtt_negative"), dict) else {}
            rtt_row_blk = nann_t.get("rtt") or {}
            if rn.get("label_status") != "rtt_generated_pending_audit":
                errors.append(f"triplet {tid}: rtt_negative.label_status must be 'rtt_generated_pending_audit'")
            if rn.get("errors") != nann_t.get("errors") or rn.get("errors") != []:
                errors.append(f"triplet {tid}: rtt_negative.errors must match [] on RTT row")
            if rn.get("scores") != nann_t.get("scores") or rn.get("scores") is not None:
                errors.append(f"triplet {tid}: rtt_negative.scores must be null")
            if rn.get("pivot") != rtt_row_blk.get("pivot"):
                errors.append(f"triplet {tid}: rtt_negative.pivot mismatch")
            if "rtt_type" in rtt_row_blk:
                if (rn.get("rtt_type") != rtt_row_blk.get("rtt_type")
                        or rn.get("hops") != rtt_row_blk.get("hops")
                        or rn.get("pivot_chain") != list(rtt_row_blk.get("pivot_chain") or [])):
                    errors.append(f"triplet {tid}: rtt_negative typed metadata mismatch")
                if (t.get("rtt_type") != rtt_row_blk.get("rtt_type")
                        or t.get("hops") != rtt_row_blk.get("hops")
                        or t.get("pivot_chain") != list(rtt_row_blk.get("pivot_chain") or [])):
                    errors.append(f"triplet {tid}: triplet typed RTT metadata mismatch")
            if "selection_plan_id" in rtt_row_blk or "segments" in rtt_row_blk:
                for f_r in ("density_tier", "selection_plan_id", "segment_count"):
                    if rn.get(f_r) != rtt_row_blk.get(f_r):
                        errors.append(f"triplet {tid}: rtt_negative.{f_r} mismatch")
                    if t.get(f_r) != rtt_row_blk.get(f_r):
                        errors.append(f"triplet {tid}: triplet {f_r} mismatch")
            exp_rtt_op = f"rtt_{rtt_row_blk.get('pivot')}"
            if t.get("negative_op") != exp_rtt_op or t.get("negative_ops") != [exp_rtt_op]:
                errors.append(f"triplet {tid}: RTT negative_op/negative_ops must be ['{exp_rtt_op}']")
        else:
            gn = t.get("gold_negative")
            if not isinstance(gn, dict):
                errors.append(f"triplet {tid}: deterministic negative triplet missing gold_negative")
                gn = {}
            if gn.get("errors") != nann_t.get("errors"):
                errors.append(f"triplet {tid}: gold_negative errors differ from negative row")
            if gn.get("scores") != nann_t.get("scores"):
                errors.append(f"triplet {tid}: gold_negative scores differ from negative row")
            if gn.get("error_count") != len(gn.get("errors") or []) or gn.get("error_count") != neg_row.get("n_injected_errors"):
                errors.append(f"triplet {tid}: gold_negative.error_count mismatch")
            if isinstance(gn.get("scores"), dict) and gn.get("penalty_total") != gn["scores"].get("penalty_total"):
                errors.append(f"triplet {tid}: gold_negative.penalty_total mismatch")
            if neg_row.get("perturbation_tier") is not None and gn.get("perturbation_tier") != neg_row.get("perturbation_tier"):
                errors.append(f"triplet {tid}: gold_negative.perturbation_tier mismatch")
            for forbidden in ("llm_negative", "rtt_negative"):
                if forbidden in t:
                    errors.append(f"triplet {tid}: deterministic negative triplet must not carry {forbidden}")
    # Per-pair combo quotas.
    if set(trip_by_pair) - {tuple(p.get(k) for k in pair_fields) for p in pairs}:
        errors.append("triplets reference unsampled pairs")
    for p in pairs:
        aid, s_lang, t_lang = str(p.get("anchor_id")), p.get("source_lang"), p.get("target_lang")
        ptrips = trip_by_pair.get((aid, str(s_lang), str(t_lang)), [])
        if len(ptrips) != int(p.get("n_triplets", -1) or 0):
            errors.append(f"sampling pair {aid} {s_lang}->{t_lang}: n_triplets mismatch")
        for c in p.get("combos") or []:
            if c.get("skipped"):
                if c.get("negative_record_ids") or c.get("n_triplets") not in (0, None):
                    errors.append(f"sampling skipped combo {aid} {s_lang}->{t_lang}: has triplets/negatives")
                continue
            neg_ids = list(c.get("negative_record_ids") or [])
            role, tier = c.get("source_role"), c.get("positive_tier")
            if role not in ("anchor", "human") or tier != "human":
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: non-human-only role/tier {role!r}/{tier!r}")
            if len(neg_ids) != negpp or len(set(neg_ids)) != len(neg_ids):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: negatives count {len(neg_ids)} != {negpp} or duplicates")
            combo_trips = [
                t for t in ptrips
                if t.get("source_role") == role and t.get("positive_tier") == tier
            ]
            if len(combo_trips) != len(neg_ids):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: triplet count != negatives count")
            if sorted(str(t.get("negative_record_id")) for t in combo_trips) != sorted(str(x) for x in neg_ids):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: triplet negative ids != combo negative ids")
            sel = c.get("selected") or {}
            if int(sel.get("multi", 0)) + int(sel.get("single", 0)) + int(sel.get("rtt", 0)) != negpp:
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: selected quotas do not sum to {negpp}")
            quota = c.get("quota") or {}
            if int(quota.get("multi", 0)) != min(mnegpp, negpp):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: multi quota mismatch")
            if int(quota.get("rtt", 0)) != min(rttnegpp, max(0, negpp - min(mnegpp, negpp))):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: rtt quota mismatch")
            # Target negative pool kind sanity: selected multi/rtt entries must be those kinds.
            sel_ids = list(sel.get("multi_record_ids") or []) if isinstance(sel, dict) else []
            if "quota" in c and isinstance(quota, dict):
                avail = c.get("available") or {}
                for pool_key in ("multi", "single", "rtt"):
                    if int(quota.get(pool_key, 0)) > int(avail.get(pool_key, 0)) and not (
                        sum(int(c.get(f"fallback_{donor}_for_{pool_key}", 0)) for donor in ("single", "multi", "rtt") if donor != pool_key)
                    ):
                        errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: quota {pool_key} > available without fallback record")
            del sel_ids
    # Manifest counts consistency.
    counts = manifest.get("counts") or {}
    if counts.get("total_anchors") != len(anchors):
        errors.append("manifest.counts.total_anchors mismatch")
    if counts.get("total_documents") != len(docs):
        errors.append("manifest.counts.total_documents mismatch")
    if counts.get("total_candidates") != len(rows):
        errors.append("manifest.counts.total_candidates mismatch")
    if counts.get("total_triplets") != len(triplets):
        errors.append("manifest.counts.total_triplets mismatch")
    if counts.get("by_candidate_kind") != dict(Counter(r.get("candidate_kind") for r in rows)):
        errors.append("manifest.counts.by_candidate_kind mismatch")
    if counts.get("by_group") != actual_counts:
        errors.append("manifest.counts.by_group mismatch")
    for cfield, ckind in (
        ("perturbed_total", "perturbed"),
        ("llm_perturbed_total", "llm_perturbed"),
        ("rtt_perturbed_total", "rtt_perturbed"),
    ):
        if counts.get(cfield) != sum(1 for r in rows if r.get("candidate_kind") == ckind):
            errors.append(f"manifest.counts.{cfield} mismatch")
    if counts.get("negatives_total") != sum(
        1 for r in rows if r.get("candidate_kind") in ("perturbed", "llm_perturbed", "rtt_perturbed")
    ):
        errors.append("manifest.counts.negatives_total mismatch")
    if counts.get("by_triplet_negative_group") != dict(Counter(t.get("negative_group") for t in triplets)):
        errors.append("manifest.counts.by_triplet_negative_group mismatch")
    if "better" in (counts.get("by_candidate_kind") or {}):
        errors.append("manifest.counts.by_candidate_kind must not include better rows")
    # Negatives stage blocks present + no improve calls in usage.
    negs = manifest.get("negatives") or {}
    for key in ("multi_perturbation", "llm_perturbation", "rtt_perturbation"):
        if not isinstance(negs.get(key), dict):
            errors.append(f"manifest.negatives.{key} missing/invalid")
    calls = usage.get("calls") if isinstance(usage, dict) else []
    if not isinstance(calls, list):
        errors.append("usage.calls must be a list")
        calls = []
    for c in calls:
        if c.get("kind") == "improve":
            errors.append(f"usage.calls contains forbidden improve/BETTER call {c.get('request_id')!r}")
    if isinstance(usage, dict) and isinstance(usage.get("failures"), list):
        if len(failures_file) != len(usage["failures"]):
            errors.append("failures.jsonl rows != usage.failures")
    def _alloc_range(lo: int, hi: int, count: int) -> dict[str, int]:
        ns = list(range(int(lo), int(hi) + 1))
        if not ns:
            return {}
        base, rem = divmod(int(count), len(ns))
        return {str(n): base + (1 if idx < rem else 0) for idx, n in enumerate(ns)}

    det_rows_actual = [r for r in rows if r.get("candidate_kind") == "perturbed"]
    llm_rows_actual = [r for r in rows if r.get("candidate_kind") == "llm_perturbed"]
    rtt_rows_actual = [r for r in rows if r.get("candidate_kind") == "rtt_perturbed"]
    det_info = negs.get("multi_perturbation") if isinstance(negs.get("multi_perturbation"), dict) else {}
    llm_info = negs.get("llm_perturbation") if isinstance(negs.get("llm_perturbation"), dict) else {}
    rtt_info = negs.get("rtt_perturbation") if isinstance(negs.get("rtt_perturbation"), dict) else {}
    mcfg_c = cfgm.get("multi_perturbation") if isinstance(cfgm.get("multi_perturbation"), dict) else {}
    lcfg_c = cfgm.get("llm_perturbation") if isinstance(cfgm.get("llm_perturbation"), dict) else {}
    rcfg_c = cfgm.get("rtt_perturbation") if isinstance(cfgm.get("rtt_perturbation"), dict) else {}
    m_strength_c = mcfg_c.get("strength_tiers") if isinstance(mcfg_c.get("strength_tiers"), dict) else {}
    l_strength_c = lcfg_c.get("strength_tiers") if isinstance(lcfg_c.get("strength_tiers"), dict) else {}
    stages_info = manifest.get("stages") if isinstance(manifest.get("stages"), dict) else {}
    det_enabled_c = bool(mcfg_c.get("enabled"))
    det_expected_req = (
        sum(int(t.get("count", 0) or 0) for t in m_strength_c.values() if isinstance(t, dict))
        if det_enabled_c else 0
    )
    det_expected_gen = len(det_rows_actual)
    det_expected_short = max(0, det_expected_req - det_expected_gen)
    if det_info.get("mode") != "strength_tiers":
        errors.append(f"negatives.multi_perturbation.mode must be 'strength_tiers', got {det_info.get('mode')!r}")
    if det_info.get("ops_config") != list(mcfg_c.get("ops") or []):
        errors.append("negatives.multi_perturbation.ops_config != config multi_perturbation.ops")
    if det_info.get("strength_tiers_config") != m_strength_c:
        errors.append("negatives.multi_perturbation.strength_tiers_config != config strength_tiers")
    det_nested = det_info.get("multi_perturbation") if isinstance(det_info.get("multi_perturbation"), dict) else {}
    if bool(det_nested.get("enabled")) != det_enabled_c:
        errors.append("negatives.multi_perturbation.multi_perturbation.enabled != config multi_perturbation.enabled")
    if negs.get("mode") != "strength_tiers":
        errors.append(f"negatives.mode must be 'strength_tiers', got {negs.get('mode')!r}")
    if negs.get("ops_config") != list(cfgm.get("negative_ops") or []):
        errors.append("negatives.ops_config != manifest config negative_ops")
    if int(det_info.get("total_requested", -1)) != det_expected_req:
        errors.append(
            f"negatives.multi_perturbation.total_requested {det_info.get('total_requested')!r} != expected {det_expected_req}"
        )
    if int(det_info.get("total_generated", -1)) != det_expected_gen:
        errors.append(
            f"negatives.multi_perturbation.total_generated {det_info.get('total_generated')!r} != rows {det_expected_gen}"
        )
    if int(det_info.get("total_shortfall", -1)) != det_expected_short:
        errors.append(
            f"negatives.multi_perturbation.total_shortfall {det_info.get('total_shortfall')!r} != expected {det_expected_short}"
        )
    det_per_tier = det_info.get("per_tier") if isinstance(det_info.get("per_tier"), dict) else {}
    if set(det_per_tier) != set(m_strength_c):
        errors.append(f"negatives.multi_perturbation.per_tier keys {sorted(det_per_tier)} != config {sorted(m_strength_c)}")
    det_tier_rows = Counter(str(r.get("perturbation_tier")) for r in det_rows_actual)
    det_tier_n_rows = Counter((str(r.get("perturbation_tier")), int(r.get("n_injected_errors") or 0)) for r in det_rows_actual)
    det_single_expected = sum(1 for r in det_rows_actual if r.get("complexity") == "single")
    if int(det_info.get("total_generated_single", -1)) != det_single_expected:
        errors.append("negatives.multi_perturbation.total_generated_single mismatch")
    if int(det_info.get("total_generated_multi", -1)) != det_expected_gen - det_single_expected:
        errors.append("negatives.multi_perturbation.total_generated_multi mismatch")
    for tname, tdef in m_strength_c.items():
        if not isinstance(tdef, dict):
            continue
        st = det_per_tier.get(tname)
        if not isinstance(st, dict):
            errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}] missing/invalid")
            continue
        erange = [int(tdef.get("errors", [0, 0])[0]), int(tdef.get("errors", [0, 0])[1])]
        treq = int(tdef.get("count", 0) or 0) if det_enabled_c else 0
        tgen = int(det_tier_rows.get(tname, 0))
        tshort = max(0, treq - tgen)
        if st.get("errors_range") != erange or int(st.get("count", -1)) != int(tdef.get("count", -1)):
            errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}] config metadata mismatch")
        if bool(st.get("distinct_sentences")) != bool(tdef.get("distinct_sentences", False)):
            errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}].distinct_sentences mismatch")
        if int(st.get("requested", -1)) != treq or int(st.get("generated", -1)) != tgen \
                or int(st.get("shortfall", -1)) != tshort:
            errors.append(
                f"negatives.multi_perturbation.per_tier[{tname!r}] counts requested/generated/shortfall "
                f"{st.get('requested')}/{st.get('generated')}/{st.get('shortfall')} != {treq}/{tgen}/{tshort}"
            )
        targets = _alloc_range(erange[0], erange[1], int(tdef.get("count", 0) or 0)) if det_enabled_c else {
            str(n): 0 for n in range(erange[0], erange[1] + 1)
        }
        actual_by_n = {str(n): int(det_tier_n_rows.get((tname, n), 0)) for n in range(erange[0], erange[1] + 1)}
        exp_by_n_short = {str(n): max(0, targets[str(int(n))] - actual_by_n[str(int(n))])
                          for n in range(erange[0], erange[1] + 1)}
        if st.get("requested_by_n") != targets:
            errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}].requested_by_n mismatch")
        if st.get("generated_by_n") != actual_by_n:
            errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}].generated_by_n mismatch")
        if st.get("shortfall_by_n") != exp_by_n_short:
            errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}].shortfall_by_n mismatch")
        st_by_n = st.get("by_n") if isinstance(st.get("by_n"), dict) else {}
        if set(st_by_n) != set(actual_by_n):
            errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}].by_n keys mismatch")
        for nkey, nst in st_by_n.items():
            if not isinstance(nst, dict):
                continue
            if int(nst.get("requested", -1)) != targets.get(nkey) or int(nst.get("generated", -1)) != actual_by_n.get(nkey) \
                    or int(nst.get("shortfall", -1)) != exp_by_n_short.get(str(nkey)):
                errors.append(f"negatives.multi_perturbation.per_tier[{tname!r}].by_n[{nkey!r}] counts mismatch")
    stages_det = stages_info.get("deterministic") if isinstance(stages_info.get("deterministic"), dict) else {}
    if (stages_det.get("enabled") != det_enabled_c or stages_det.get("requested") != det_expected_req
            or stages_det.get("generated") != det_expected_gen or stages_det.get("shortfall") != det_expected_short):
        errors.append("manifest.stages.deterministic counts/enabled mismatch actual rows/config")

    llm_enabled_eff = bool(llm_info.get("enabled"))
    llm_no_llm_c = bool(cfgm.get("no_llm"))
    if bool(llm_info.get("no_llm")) != llm_no_llm_c:
        errors.append("negatives.llm_perturbation.no_llm != manifest.config.no_llm")
    if llm_no_llm_c and llm_enabled_eff:
        errors.append("negatives.llm_perturbation.enabled must be false for --no-llm build")
    if llm_no_llm_c and bool(llm_info.get("configured_enabled")) is False and bool(lcfg_c.get("enabled")):
        errors.append("negatives.llm_perturbation.config metadata inconsistent")
    expected_llm_req = (
        sum(int(t.get("count", 0) or 0) for t in l_strength_c.values() if isinstance(t, dict))
        if llm_enabled_eff else 0
    )
    expected_llm_gen = len(llm_rows_actual)
    expected_llm_short = max(0, expected_llm_req - expected_llm_gen) if llm_enabled_eff else 0
    if not llm_enabled_eff and llm_rows_actual:
        errors.append("LLM stage marked inactive/disabled but llm_perturbed rows exist")
    if int(llm_info.get("total_requested", -1)) != expected_llm_req:
        errors.append(
            f"negatives.llm_perturbation.total_requested {llm_info.get('total_requested')!r} != expected {expected_llm_req}"
        )
    if int(llm_info.get("total_generated", -1)) != expected_llm_gen:
        errors.append(
            f"negatives.llm_perturbation.total_generated {llm_info.get('total_generated')!r} != rows {expected_llm_gen}"
        )
    if int(llm_info.get("total_shortfall", -1)) != expected_llm_short:
        errors.append(
            f"negatives.llm_perturbation.total_shortfall {llm_info.get('total_shortfall')!r} != expected {expected_llm_short}"
        )
    llm_per_tier = llm_info.get("per_tier") if isinstance(llm_info.get("per_tier"), dict) else {}
    if llm_enabled_eff:
        if set(llm_per_tier) != set(l_strength_c):
            errors.append(f"negatives.llm_perturbation.per_tier keys {sorted(llm_per_tier)} != config {sorted(l_strength_c)}")
        llm_tier_rows = Counter(str(r.get("perturbation_tier")) for r in llm_rows_actual)
        llm_tier_n_rows = Counter((str(r.get("perturbation_tier")), int(r.get("n_injected_errors") or 0)) for r in llm_rows_actual)
        llm_single_expected = sum(1 for r in llm_rows_actual if r.get("complexity") == "single")
        if int(llm_info.get("total_generated_single", -1)) != llm_single_expected:
            errors.append("negatives.llm_perturbation.total_generated_single mismatch")
        if int(llm_info.get("total_generated_multi", -1)) != expected_llm_gen - llm_single_expected:
            errors.append("negatives.llm_perturbation.total_generated_multi mismatch")
        exp_llm_tier_cfg = {
            str(k): {"edits": [int(v.get("edits", [0, 0])[0]), int(v.get("edits", [0, 0])[1])],
                     "count": int(v.get("count", 0) or 0)}
            for k, v in l_strength_c.items() if isinstance(v, dict)
        }
        if llm_info.get("strength_tiers_config") != exp_llm_tier_cfg:
            errors.append("negatives.llm_perturbation.strength_tiers_config mismatch")
        if llm_info.get("verify") != bool(lcfg_c.get("verify", True)):
            errors.append("negatives.llm_perturbation.verify mismatch config")
        if llm_info.get("base_tier") != str(lcfg_c.get("base_tier", "better")):
            errors.append("negatives.llm_perturbation.base_tier mismatch config")
        for tname, tdef in l_strength_c.items():
            if not isinstance(tdef, dict):
                continue
            st = llm_per_tier.get(tname)
            if not isinstance(st, dict):
                errors.append(f"negatives.llm_perturbation.per_tier[{tname!r}] missing/invalid")
                continue
            elo, ehi = int(tdef.get("edits", [0, 0])[0]), int(tdef.get("edits", [0, 0])[1])
            treq = int(tdef.get("count", 0) or 0)
            tgen = int(llm_tier_rows.get(tname, 0))
            tshort = max(0, treq - tgen)
            if st.get("edits_range") != [elo, ehi] or int(st.get("count", -1)) != treq:
                errors.append(f"negatives.llm_perturbation.per_tier[{tname!r}] config metadata mismatch")
            if int(st.get("requested", -1)) != treq or int(st.get("generated", -1)) != tgen \
                    or int(st.get("shortfall", -1)) != tshort:
                errors.append(
                    f"negatives.llm_perturbation.per_tier[{tname!r}] counts {st.get('requested')}/"
                    f"{st.get('generated')}/{st.get('shortfall')} != {treq}/{tgen}/{tshort}"
                )
            targets = _alloc_range(elo, ehi, treq)
            actual_by_n = {str(n): int(llm_tier_n_rows.get((tname, n), 0)) for n in range(elo, ehi + 1)}
            exp_by_n_short = {str(n): max(0, targets[str(int(n))] - actual_by_n[str(int(n))])
                              for n in range(elo, ehi + 1)}
            if st.get("requested_by_n") != targets:
                errors.append(f"negatives.llm_perturbation.per_tier[{tname!r}].requested_by_n mismatch")
            if st.get("generated_by_n") != actual_by_n:
                errors.append(f"negatives.llm_perturbation.per_tier[{tname!r}].generated_by_n mismatch")
            if st.get("shortfall_by_n") != exp_by_n_short:
                errors.append(f"negatives.llm_perturbation.per_tier[{tname!r}].shortfall_by_n mismatch")
    elif llm_per_tier:
        for tname, st in llm_per_tier.items():
            if not isinstance(st, dict):
                continue
            if any(int(st.get(k, 0) or 0) != 0 for k in ("requested", "generated", "shortfall")):
                errors.append(f"negatives.llm_perturbation.per_tier[{tname!r}] non-zero while stage skipped")
    stages_llm = stages_info.get("llm") if isinstance(stages_info.get("llm"), dict) else {}
    exp_budget_stopped = bool((llm_info.get("budget_stopped")) or False)
    if (stages_llm.get("enabled") != llm_enabled_eff or stages_llm.get("no_llm") != llm_no_llm_c
            or stages_llm.get("requested") != expected_llm_req or stages_llm.get("generated") != expected_llm_gen
            or stages_llm.get("shortfall") != expected_llm_short
            or bool(stages_llm.get("budget_stopped")) != exp_budget_stopped):
        errors.append("manifest.stages.llm metadata mismatch actual rows/config")
    exp_llm_stages_block = (
        (["llm_perturb"] if llm_enabled_eff else [])
        + (["llm_perturb_verify"] if (llm_enabled_eff and bool(lcfg_c.get("verify", True))) else [])
    )
    if (manifest.get("llm") or {}).get("stages") != exp_llm_stages_block:
        errors.append(
            f"manifest.llm.stages {(manifest.get('llm') or {}).get('stages')!r} != expected {exp_llm_stages_block!r}"
        )
    pilot_stages_map = {
        s.get("stage"): s for s in (pilot.get("stages") or []) if isinstance(s, dict)
    }
    if llm_enabled_eff:
        pass
    elif (pilot_stages_map.get("llm") or {}).get("status") != "skipped":
        errors.append("manifest.pilot.stages llm must be skipped when LLM stage inactive")

    rtt_enabled_eff = bool(rtt_info.get("enabled"))
    try:
        rtt_per_doc_req = (
            int(rtt_typed_requested_per_doc(rcfg_c)) if isinstance(rcfg_c.get("types"), dict)
            else int(rcfg_c.get("count", 0) or 0)
        )
    except Exception as exc:  # noqa: BLE001
        rtt_per_doc_req = 0
        errors.append(f"manifest config.rtt_perturbation invalid: {type(exc).__name__}: {exc}")
    expected_rtt_active = bool(rcfg_c.get("enabled")) and rtt_per_doc_req > 0 and len(docs) > 0
    if rtt_enabled_eff != expected_rtt_active:
        errors.append(
            f"negatives.rtt_perturbation.enabled {rtt_enabled_eff} != expected active {expected_rtt_active}"
        )
    expected_rtt_req = rtt_per_doc_req * len(docs) if expected_rtt_active else 0
    expected_rtt_gen = len(rtt_rows_actual) if expected_rtt_active else 0
    expected_rtt_short = max(0, expected_rtt_req - expected_rtt_gen) if expected_rtt_active else 0
    actual_rtt_covered = len({str(r.get("doc_id")) for r in rtt_rows_actual})
    if not expected_rtt_active and rtt_rows_actual:
        errors.append("RTT stage inactive/disabled but rtt_perturbed rows exist")
    for field, exp_val in (
        ("total_requested", expected_rtt_req), ("total_generated", expected_rtt_gen),
        ("total_shortfall", expected_rtt_short), ("docs_total", len(docs)),
        ("docs_covered", actual_rtt_covered),
    ):
        if int(rtt_info.get(field, -1)) != int(exp_val):
            errors.append(f"negatives.rtt_perturbation.{field} {rtt_info.get(field)!r} != expected {exp_val}")
    if rtt_info.get("time_cap_reached") and expected_rtt_active:
        # partial cap stop must record docs skipped and consistent shortfall
        if int(rtt_info.get("docs_skipped_time_cap", 0)) <= 0:
            errors.append("negatives.rtt_perturbation.time_cap_reached true but docs_skipped_time_cap <= 0")
    rtt_rows_by_type = dict(Counter(
        str(((r.get("annotations") or {}).get("rtt") or {}).get("rtt_type"))
        for r in rtt_rows_actual if isinstance((r.get("annotations") or {}).get("rtt"), dict)
        and "rtt_type" in ((r.get("annotations") or {}).get("rtt") or {})
    ))
    rtt_rows_by_hops = dict(Counter(
        str(((r.get("annotations") or {}).get("rtt") or {}).get("hops"))
        for r in rtt_rows_actual if isinstance((r.get("annotations") or {}).get("rtt"), dict)
        and "hops" in ((r.get("annotations") or {}).get("rtt") or {})
    ))
    rtt_rows_by_density = dict(Counter(
        str(((r.get("annotations") or {}).get("rtt") or {}).get("density_tier"))
        for r in rtt_rows_actual if isinstance((r.get("annotations") or {}).get("rtt"), dict)
        and "density_tier" in ((r.get("annotations") or {}).get("rtt") or {})
    ))
    rtt_rows_by_segments = dict(Counter(
        str(((r.get("annotations") or {}).get("rtt") or {}).get("segment_count"))
        for r in rtt_rows_actual if isinstance((r.get("annotations") or {}).get("rtt"), dict)
        and "segment_count" in ((r.get("annotations") or {}).get("rtt") or {})
    ))
    if isinstance(rtt_info.get("by_type"), dict) and rtt_rows_by_type \
            and rtt_info.get("by_type") != dict(sorted(rtt_rows_by_type.items())):
        errors.append("negatives.rtt_perturbation.by_type mismatch actual rows")
    if isinstance(rtt_info.get("by_hops"), dict) and rtt_rows_by_hops \
            and rtt_info.get("by_hops") != dict(sorted(rtt_rows_by_hops.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0)):
        errors.append("negatives.rtt_perturbation.by_hops mismatch actual rows")
    if isinstance(rtt_info.get("by_density_tier"), dict) and rtt_rows_by_density \
            and rtt_info.get("by_density_tier") != dict(sorted(rtt_rows_by_density.items())):
        errors.append("negatives.rtt_perturbation.by_density_tier mismatch actual rows")
    if isinstance(rtt_info.get("by_segment_count"), dict) and rtt_rows_by_segments:
        exp_seg = {k: rtt_rows_by_segments[k] for k in sorted(
            rtt_rows_by_segments, key=lambda x: int(x) if str(x).isdigit() else 0
        )}
        if rtt_info.get("by_segment_count") != exp_seg:
            errors.append("negatives.rtt_perturbation.by_segment_count mismatch actual rows")
    per_doc_rtt = rtt_info.get("per_doc") if isinstance(rtt_info.get("per_doc"), dict) else {}
    if expected_rtt_active:
        actual_by_doc = Counter(str(r.get("doc_id")) for r in rtt_rows_actual)
        if set(per_doc_rtt) - {str(d.get("doc_id")) for d in docs}:
            errors.append("negatives.rtt_perturbation.per_doc has unknown doc ids")
        sum_per_doc_gen = 0
        for did_r, st_r in per_doc_rtt.items():
            if not isinstance(st_r, dict):
                errors.append(f"negatives.rtt_perturbation.per_doc[{did_r!r}] invalid")
                continue
            g_r = int(st_r.get("generated", -1) or 0)
            sum_per_doc_gen += max(0, g_r)
            if g_r != int(actual_by_doc.get(str(did_r), 0)):
                errors.append(f"negatives.rtt_perturbation.per_doc[{did_r!r}].generated != actual rows")
            if int(st_r.get("requested", rtt_per_doc_req)) != rtt_per_doc_req:
                errors.append(f"negatives.rtt_perturbation.per_doc[{did_r!r}].requested != {rtt_per_doc_req}")
            if "shortfall" in st_r and int(st_r.get("shortfall", -1)) != max(0, rtt_per_doc_req - g_r):
                errors.append(f"negatives.rtt_perturbation.per_doc[{did_r!r}].shortfall mismatch")
        if sum_per_doc_gen != expected_rtt_gen:
            errors.append("negatives.rtt_perturbation.per_doc generated sum != total_generated")
        skipped_r = int(rtt_info.get("docs_skipped_time_cap", 0) or 0)
        if len(per_doc_rtt) + skipped_r != len(docs):
            errors.append("negatives.rtt_perturbation per_doc docs + skipped != docs_total")
        proc_r = int(rtt_info.get("docs_processed_this_run", 0) or 0)
        resumed_r = int(rtt_info.get("docs_resumed_from_checkpoint", 0) or 0)
        if proc_r + resumed_r != len(per_doc_rtt):
            errors.append("negatives.rtt_perturbation docs_processed+resumed != per_doc count")
    rtt_cap_block = (pilot.get("rtt_time_cap") or {}) if isinstance(pilot, dict) else {}
    if isinstance(rtt_cap_block, dict) and rtt_cap_block:
        if int(rtt_cap_block.get("docs_total", -1)) != len(docs) or int(rtt_cap_block.get("docs_covered", -1)) != actual_rtt_covered:
            errors.append("manifest.pilot.rtt_time_cap docs_total/docs_covered mismatch actual RTT rows")
        if int(rtt_cap_block.get("docs_skipped_time_cap", -1)) != int(rtt_info.get("docs_skipped_time_cap", 0) or 0):
            errors.append("manifest.pilot.rtt_time_cap docs_skipped_time_cap mismatch")
        if bool(rtt_cap_block.get("time_cap_reached")) != bool(rtt_info.get("time_cap_reached")):
            errors.append("manifest.pilot.rtt_time_cap time_cap_reached mismatch")
        if rtt_info.get("wall_time_cap_sec") is not None and rtt_cap_block.get("cap_sec") != rtt_info.get("wall_time_cap_sec"):
            errors.append("manifest.pilot.rtt_time_cap cap_sec mismatch")
    stages_rtt = stages_info.get("rtt") if isinstance(stages_info.get("rtt"), dict) else {}
    if (stages_rtt.get("enabled") != rtt_enabled_eff or stages_rtt.get("requested") != expected_rtt_req
            or stages_rtt.get("generated") != expected_rtt_gen or stages_rtt.get("shortfall") != expected_rtt_short
            or bool(stages_rtt.get("time_cap_reached")) != bool(rtt_info.get("time_cap_reached"))):
        errors.append("manifest.stages.rtt metadata mismatch actual rows/config")
    if len(triplets) and isinstance(usage, dict):
        pass
    # No BETTER word in report/license claims? At least ensure they exist and mention skipped.
    for fname in ("REPORT.md", "LICENSE-DATA.md"):
        p = d / fname
        if p.exists() and "BETTER" not in p.read_text(encoding="utf-8"):
            errors.append(f"{fname} does not document the skipped BETTER stage")
    # Secret scan (never log the key).
    env_key = os.environ.get("OPENAI_API_KEY")
    if env_key and len(env_key) >= 12:
        kb = env_key.encode("utf-8")
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".html", ".txt"):
                try:
                    if kb in p.read_bytes():
                        errors.append(f"API key value found in output file {p.name}")
                except Exception:  # noqa: BLE001
                    pass
    return errors
