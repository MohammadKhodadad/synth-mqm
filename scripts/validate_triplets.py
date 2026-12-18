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
- perturbed rows: base row exists and matches base_text; exact gold span; op-specific replay checks;
  non-empty gold errors + scores recomputed from errors match; base_tier matches base row
- triplets: s != t; refs exist; texts match referenced rows; role/tier rules (en only anchor/human;
  no better for en); negative base_tier == positive tier; op matches; `gold_negative` present and
  matches the negative row; NO `gold_positive` field anywhere; attribution URLs/revision ids match
  documents; unique triplet_id
- sampling counts / pairs / negatives match manifest
- usage/failures/manifest consistency; prompt versions; batch == false
- secret scan with current OPENAI_API_KEY (never printed)
Returns exit code 0 when everything passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
            if op not in PERTURBATIONS:
                errors.append(f"{rid}: unknown perturbation op {op!r}")
                continue
            if op == "untranslated_insert":
                errors.append(f"{rid}: untranslated_insert is not allowed in the triplet negative pool")
                continue
            if lg == "en" and tier == "better":
                errors.append(f"{rid}: better-base negative row must NOT exist for English")
            expected_rid = f"{aid}:{lg}:{tier}:neg_{op}"
            if rid != expected_rid:
                errors.append(f"{rid}: perturbed record_id must be {expected_rid!r}")
            if status != "gold_by_construction":
                errors.append(f"{rid}: perturbed label_status must be 'gold_by_construction'")
            if op not in neg_ops_cfg:
                errors.append(f"{rid}: op {op!r} not in configured negative_ops")
            if len(errs) != 1:
                errors.append(f"{rid}: expected exactly 1 gold error, got {len(errs)}")
                continue
            e = errs[0]
            w = error_weight(e.get("category", ""), e.get("subcategory", ""), e.get("severity", ""))
            if abs(float(e.get("weight", -1)) - float(w)) > 1e-9:
                errors.append(f"{rid}: error weight {e.get('weight')} != computed {w}")
            if e.get("type") != f"{e.get('category')}/{e.get('subcategory')}":
                errors.append(f"{rid}: error type mismatch")
            if e.get("perturbation") != op:
                errors.append(f"{rid}: error.perturbation != row.perturbation")
            s, en = e.get("span_start"), e.get("span_end")
            if not (isinstance(s, int) and isinstance(en, int) and 0 <= s <= en <= len(text)):
                errors.append(f"{rid}: bad span offsets {s}:{en} for len {len(text)}")
                continue
            if text[s:en] != (e.get("span_text") or ""):
                errors.append(f"{rid}: span text mismatch at {s}:{en}")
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
            else:
                for prob in _check_perturbation_replay(op, base_text, text, s, en, e):
                    errors.append(f"{rid}: {prob}")
            errors.extend(_check_scores(rid, r, text, errs))
        else:
            errors.append(f"{rid}: unknown candidate_kind {kind!r}")

    for aid, lg in sorted(expected_human):
        if (aid, lg) not in seen_human:
            errors.append(f"missing human candidate row for {aid}:{lg}")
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
            if neg_row.get("record_id") != f"{aid}:{g}:{tier}:neg_{op}":
                errors.append(f"{tid}: negative_record_id does not match pattern <anchor>:<target>:<tier>:neg_<op>")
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
                continue
            if len(neg_ids) != negpp or len(set(neg_ids)) != len(neg_ids):
                errors.append(f"sampling pair {key} combo {c.get('source_role')}/{c.get('positive_tier')}: negatives count {len(neg_ids)} != {negpp} or duplicates")
            if c.get("n_triplets") != len(c_trips):
                errors.append(f"sampling pair {key} combo {c.get('source_role')}/{c.get('positive_tier')}: n_triplets mismatch")
            if sorted(t.get("negative_record_id") for t in c_trips) != sorted(neg_ids):
                errors.append(f"sampling pair {key} combo {c.get('source_role')}/{c.get('positive_tier')}: triplet negative ids != combo negative_record_ids")
            for t in c_trips:
                if t.get("negative_op") == "untranslated_insert":
                    errors.append(f"triplet {t.get('triplet_id')}: untranslated_insert not allowed")
                if t.get("positive_tier") != c.get("positive_tier") or t.get("negative_op") not in neg_ops_cfg:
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
    }
    for key, val in actual_counts.items():
        if scounts.get(key) != val:
            errors.append(f"manifest sampling.counts.{key} != actual triplets")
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
        "by_base_tier_perturbed": dict(Counter(r.get("base_tier") for r in rows if r.get("candidate_kind") == "perturbed")),
        "by_perturbation": dict(Counter(r.get("perturbation") for r in rows if r.get("candidate_kind") == "perturbed")),
        "by_triplet_source_lang": actual_counts["by_source_lang"],
        "by_triplet_target_lang": actual_counts["by_target_lang"],
        "by_source_role": actual_counts["by_source_role"],
        "by_positive_tier": actual_counts["by_positive_tier"],
        "by_negative_op": actual_counts["by_negative_op"],
        "by_pair": actual_counts["by_pair"],
        "by_direction": actual_counts["by_direction"],
    }
    for key, val in actual_c.items():
        if counts.get(key) != val:
            errors.append(f"manifest counts.{key} != actual")

    # ---- manifest negatives block ------------------------------------------------------------
    negs = manifest.get("negatives") or {}
    if negs.get("ops_config") != neg_ops_cfg:
        errors.append("manifest negatives.ops_config != config.negative_ops")
    actual_pert = Counter((r.get("lang"), r.get("base_tier"), r.get("perturbation")) for r in rows if r.get("candidate_kind") == "perturbed")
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
