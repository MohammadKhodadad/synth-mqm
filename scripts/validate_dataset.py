"""Validate integrity of a generated synth-mqm dataset folder.

Usage: python scripts/validate_dataset.py data/datasets/<name>

Checks:
- manifest file hashes / counts vs actual files
- every candidate references a document, topic matches, known kind/label status
- error span invariants (span_text matches candidate_text slice; weight consistent with category/severity)
- LLM-perturbed rows: single error, span check, provenance present, every accepted row has a logged call
- BETTER rows: validation flags true; applying edits to default_text reproduces candidate_text
- usage summary consistency (accepted counts match rows; skips logged)
- no API key (if present in env) leaked into dataset outputs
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
from synth_mqm.scoring import error_weight  # noqa: E402

# Load .env (if present) so the secret-leak scan below can actually see OPENAI_API_KEY.
load_env(REPO_ROOT)

KNOWN_KINDS = {"cx_pe", "cx_mt", "agent_improved", "perturbed", "llm_perturbed", "doc_stress",
               "anchor_clean", "anchor_perturbed", "anchor_doc_stress"}
KNOWN_STATUS = {"gold_by_construction", "clean_seed_assumed", "agent_claimed_improvement",
                "llm_generated_pending_audit", "unlabeled_proxy_only", "anchor_reference"}


def validate(dataset_dir: Path) -> list[str]:
    errors: list[str] = []
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_type") == "triplets":
        # Triplet datasets have their own schema/checks; delegate to the dedicated validator.
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from validate_triplets import validate as validate_triplets

        return validate_triplets(dataset_dir)
    docs = [json.loads(line) for line in (dataset_dir / "documents.jsonl").open(encoding="utf-8")]
    rows = [json.loads(line) for line in (dataset_dir / "candidates.jsonl").open(encoding="utf-8")]
    usage = json.loads((dataset_dir / "usage.json").read_text(encoding="utf-8"))

    doc_by_id = {d["doc_id"]: d for d in docs}
    if len(doc_by_id) != len(docs):
        errors.append("duplicate doc_id in documents.jsonl")

    def _bad_url(u: Any) -> bool:
        return not isinstance(u, str) or not u.startswith(("http://", "https://")) or any(ch.isspace() for ch in u)

    for d in docs:
        meta = d.get("meta") or {}
        for key in ("sourceURL", "targetURL"):
            if _bad_url(meta.get(key)):
                errors.append(f"doc {d.get('doc_id')}: malformed {key} {meta.get(key)!r}")

    # manifest file hashes (documents, candidates and plans when present)
    for fname in sorted(set(manifest.get("files") or {}) | {"documents.jsonl", "candidates.jsonl"}):
        p = dataset_dir / fname
        if not p.exists():
            errors.append(f"manifest lists missing file {fname}")
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        info = (manifest.get("files") or {}).get(fname) or {}
        if info.get("sha256") != h:
            errors.append(f"manifest sha256 mismatch for {fname}")
        if info.get("rows") != sum(1 for _ in p.open(encoding="utf-8")):
            errors.append(f"manifest rows mismatch for {fname}")
    if manifest.get("counts", {}).get("total_candidates") != len(rows):
        errors.append("manifest total_candidates != len(candidates)")
    if manifest.get("counts", {}).get("by_kind") != dict(Counter(r.get("candidate_kind") for r in rows)):
        errors.append("manifest by_kind counts mismatch")
    if manifest.get("counts", {}).get("by_label_status") != dict(Counter((r.get("annotations") or {}).get("label_status") for r in rows)):
        errors.append("manifest by_label_status counts mismatch")
    if manifest.get("counts", {}).get("by_topic") != dict(Counter(r.get("topic") for r in rows)):
        errors.append("manifest by_topic counts mismatch")

    seen_record_ids: set[str] = set()
    for i, r in enumerate(rows):
        rid = r.get("record_id", f"row[{i}]")
        if rid in seen_record_ids:
            errors.append(f"duplicate record_id: {rid!r}")
        seen_record_ids.add(str(rid))
        doc = doc_by_id.get(r.get("doc_id"))
        if doc is None:
            errors.append(f"{rid}: unknown doc_id {r.get('doc_id')!r}")
            continue
        if r.get("topic") != doc.get("topic"):
            errors.append(f"{rid}: topic mismatch ({r.get('topic')!r} vs doc {doc.get('topic')!r})")
        kind = r.get("candidate_kind")
        if kind not in KNOWN_KINDS:
            errors.append(f"{rid}: unknown candidate_kind {kind!r}")
        ann = r.get("annotations")
        if not isinstance(ann, dict):
            errors.append(f"{rid}: missing annotations")
            continue
        status = ann.get("label_status")
        if status not in KNOWN_STATUS:
            errors.append(f"{rid}: unknown label_status {status!r}")
        errs = ann.get("errors")
        if not isinstance(errs, list):
            errors.append(f"{rid}: annotations.errors is not a list")
            continue

        expected_status = {
            "cx_pe": "clean_seed_assumed", "cx_mt": "unlabeled_proxy_only", "agent_improved": "agent_claimed_improvement",
            "perturbed": "gold_by_construction", "llm_perturbed": "llm_generated_pending_audit", "doc_stress": "gold_by_construction",
            "anchor_clean": "anchor_reference", "anchor_perturbed": "gold_by_construction", "anchor_doc_stress": "gold_by_construction",
        }.get(kind)
        if expected_status and status != expected_status:
            errors.append(f"{rid}: status {status!r} != expected {expected_status!r}")

        text = r.get("candidate_text")
        if not isinstance(text, str):
            errors.append(f"{rid}: candidate_text missing")
            continue
        for key in ("source_url", "target_url"):
            if key in r and _bad_url(r.get(key)):
                errors.append(f"{rid}: malformed {key} {r.get(key)!r}")

        if kind in ("perturbed", "llm_perturbed", "doc_stress", "anchor_perturbed", "anchor_doc_stress"):
            if len(errs) != 1:
                errors.append(f"{rid}: expected exactly 1 error, got {len(errs)}")
                continue
            e = errs[0]
            w = error_weight(e.get("category", ""), e.get("subcategory", ""), e.get("severity", ""))
            if abs(float(e.get("weight", -1)) - float(w)) > 1e-9:
                errors.append(f"{rid}: error weight {e.get('weight')} != computed {w}")
            if e.get("type") != f"{e.get('category')}/{e.get('subcategory')}":
                errors.append(f"{rid}: error type mismatch")
            s, en = e.get("span_start"), e.get("span_end")
            if not (isinstance(s, int) and isinstance(en, int) and 0 <= s <= en <= len(text)):
                errors.append(f"{rid}: bad span offsets {s}:{en} for len {len(text)}")
            else:
                if text[s:en] != (e.get("span_text") or ""):
                    errors.append(f"{rid}: span text mismatch at {s}:{en}")
            if kind == "llm_perturbed":
                llm = ann.get("llm") or {}
                prov = llm.get("provenance") or {}
                if not prov.get("provider") or not prov.get("request_id"):
                    errors.append(f"{rid}: LLM provenance missing")
                if e.get("perturbation") != r.get("perturbation"):
                    errors.append(f"{rid}: perturbation mismatch")
                edited_sent = llm.get("edited_sentence")
                orig_sent = llm.get("original_sentence")
                if not edited_sent or not orig_sent:
                    errors.append(f"{rid}: original/edited sentence missing")
                else:
                    if doc.get("target_text", "").count(orig_sent) != 1:
                        errors.append(f"{rid}: original_sentence not found exactly once in target_text")
                    if edited_sent == orig_sent:
                        errors.append(f"{rid}: edited_sentence equals original_sentence")
                    if text.count(edited_sent) != 1:
                        errors.append(f"{rid}: edited_sentence not found exactly once in candidate_text")
                if not e.get("span_text") and not (e.get("removed_text") or ""):
                    errors.append(f"{rid}: empty span without removed_text")
                if not e.get("span_text") and not (e.get("original_span_text") or ""):
                    errors.append(f"{rid}: deletion span without original_span_text")
                # spans of changed words must cover a real token, not a sub-word letter
                st = e.get("span_text") or ""
                if st and not any(ch.isalnum() for ch in st) and (e.get("original_span_text") or ""):
                    ot = e.get("original_span_text") or ""
                    if any(ch.isalnum() for ch in ot) and len(st) == 1 and len(ot) == 1:
                        errors.append(f"{rid}: single-character intra-word span {ot!r}->{st!r}")
            sc = ann.get("scores") or {}
            if abs(float(sc.get("penalty_total", -1)) - float(w)) > 1e-6:
                errors.append(f"{rid}: scores.penalty_total mismatch")
            if e.get("doc_level") and (s != 0 or en != 0):
                errors.append(f"{rid}: doc_level error should have empty span at 0")
        elif kind == "agent_improved":
            v = r.get("validation") or {}
            if not v.get("reconstructs_improved_text"):
                errors.append(f"{rid}: BETTER validation.reconstructs_improved_text is not true")
            if v.get("problems"):
                errors.append(f"{rid}: BETTER validation has problems: {v.get('problems')}")
            work = r.get("default_text", "")
            for e in r.get("edits") or []:
                if work.count(e["original"]) != 1:
                    errors.append(f"{rid}: edit original not unique during replay")
                    break
                work = work.replace(e["original"], e["improved"], 1)
            else:
                if work != text:
                    errors.append(f"{rid}: applying BETTER edits does not reproduce candidate_text")
            if not (r.get("provenance") or {}).get("request_id"):
                errors.append(f"{rid}: BETTER provenance missing request_id")
        elif kind in ("cx_pe", "cx_mt", "anchor_clean"):
            if errs:
                errors.append(f"{rid}: {kind} must have no error list entries")

    # usage consistency with rows
    by_kind = Counter(r.get("candidate_kind") for r in rows)
    summ = usage.get("summary", {})
    if summ.get("accepted") != sum(1 for c in usage.get("calls", []) if c.get("status") == "accepted"):
        errors.append("usage summary accepted != accepted calls")
    calls = usage.get("calls", [])
    acc_improve = sum(1 for c in calls if c.get("kind") == "improve" and c.get("status") == "accepted")
    acc_pert = sum(1 for c in calls if c.get("kind") == "llm_perturb" and c.get("status") == "accepted")
    if acc_improve != by_kind.get("agent_improved", 0):
        errors.append(f"usage accepted improve {acc_improve} != agent_improved rows {by_kind.get('agent_improved', 0)}")
    if acc_pert != by_kind.get("llm_perturbed", 0):
        errors.append(f"usage accepted llm_perturb {acc_pert} != llm_perturbed rows {by_kind.get('llm_perturbed', 0)}")
    llm_logged = manifest.get("llm") or {}
    if llm_logged.get("requests") != summ.get("requests"):
        errors.append("manifest llm.requests != usage summary requests")
    if llm_logged.get("cost_usd") != summ.get("cost_usd"):
        errors.append("manifest llm.cost_usd != usage summary cost_usd")
    if llm_logged.get("backend") != manifest.get("config", {}).get("backend"):
        errors.append("manifest llm.backend != config.backend")

    # failures.jsonl must equal usage.failures
    try:
        failures_file = [json.loads(line) for line in (dataset_dir / "failures.jsonl").open(encoding="utf-8") if line.strip()]
    except Exception as exc:
        failures_file = None
        errors.append(f"failures.jsonl unreadable: {exc}")
    if failures_file is not None and failures_file != usage.get("failures", []):
        errors.append("failures.jsonl != usage.json failures")

    # BETTER rows must not contain surviving no-op edits
    for r in rows:
        if r.get("candidate_kind") == "agent_improved":
            for e in r.get("edits") or []:
                if e.get("original") == e.get("improved"):
                    errors.append(f"{r.get('record_id')}: surviving no-op edit in BETTER edits")

    # prompt versions vs request ids (calls and row provenance)
    pv = manifest.get("prompt_versions") or {}
    for c in calls:
        rid = str(c.get("request_id") or "")
        if c.get("kind") == "improve" and pv.get("improve") and not rid.endswith(":" + str(pv["improve"])):
            errors.append(f"usage call {rid!r}: improve prompt version mismatch (expected {pv.get('improve')!r})")
        if c.get("kind") == "llm_perturb" and pv.get("perturb") and not rid.endswith(":" + str(pv["perturb"])):
            errors.append(f"usage call {rid!r}: perturb prompt version mismatch (expected {pv.get('perturb')!r})")
    for r in rows:
        rid = r.get("record_id")
        if r.get("candidate_kind") == "agent_improved":
            prid = str((r.get("provenance") or {}).get("request_id") or "")
            if pv.get("improve") and not prid.endswith(":" + str(pv["improve"])):
                errors.append(f"{rid}: BETTER provenance request_id {prid!r} != prompt version {pv.get('improve')!r}")
        if r.get("candidate_kind") == "llm_perturbed":
            ld = (((r.get("annotations") or {}).get("llm") or {}).get("provenance") or {}).get("request_id")
            prid = str(ld or "")
            if pv.get("perturb") and not prid.endswith(":" + str(pv["perturb"])):
                errors.append(f"{rid}: LLM provenance request_id {prid!r} != prompt version {pv.get('perturb')!r}")

    # Batch provenance (only for openai-batch builds; replay/openai calls are not batched)
    if llm_logged.get("backend") == "openai-batch":
        batch_ids = set(llm_logged.get("batch_ids") or [])
        batches = llm_logged.get("batches") or []
        if not llm_logged.get("batch"):
            errors.append("manifest llm.batch should be true for openai-batch builds")
        for b in batches:
            if b.get("status") != "completed":
                errors.append(f"manifest batch {b.get('batch_id')}: status {b.get('status')!r} is not completed")
            if b.get("batch_id") not in batch_ids:
                errors.append(f"manifest batch {b.get('batch_id')} missing from llm.batch_ids")
        for c in calls:
            if c.get("cached"):
                continue
            if not c.get("batch") or not c.get("batch_id"):
                errors.append(f"usage call {c.get('request_id')}: missing batch/batch_id provenance")
            elif c.get("batch_id") not in batch_ids:
                errors.append(f"usage call {c.get('request_id')}: batch_id {c.get('batch_id')} not in manifest batch_ids")
        if summ.get("batch_requests") != sum(1 for c in calls if c.get("batch")):
            errors.append("usage summary batch_requests != calls with batch=true")

    # anchored-dataset specific checks
    if manifest.get("dataset_type") == "anchored":
        anchor_lang = manifest.get("anchor_lang")
        languages = manifest.get("languages") or []
        anchors_meta = manifest.get("anchors") or []
        anchor_by_id = {a.get("anchor_id"): a for a in anchors_meta}
        if not anchor_lang or not languages or not anchors_meta:
            errors.append("anchored manifest missing anchor_lang/languages/anchors")
        if not (dataset_dir / "anchors.jsonl").exists():
            errors.append("missing output file: anchors.jsonl")
        if not (dataset_dir / "plans.jsonl").exists():
            errors.append("missing output file: plans.jsonl")
        plans_by_id: dict[str, dict[str, Any]] = {}
        if (dataset_dir / "plans.jsonl").exists():
            for line in (dataset_dir / "plans.jsonl").open(encoding="utf-8"):
                if line.strip():
                    p = json.loads(line)
                    if p.get("plan_id"):
                        if str(p["plan_id"]) in plans_by_id:
                            errors.append(f"duplicate plan_id {p['plan_id']!r} in plans.jsonl")
                        plans_by_id[str(p["plan_id"])] = p
        for r in rows:
            rid = r.get("record_id")
            aid = r.get("anchor_id")
            lang = r.get("lang")
            if aid not in anchor_by_id:
                errors.append(f"{rid}: unknown anchor_id {aid!r}")
                continue
            if lang not in [anchor_lang, *languages]:
                errors.append(f"{rid}: unknown lang {lang!r}")
            if r.get("topic") != anchor_by_id[aid].get("topic"):
                errors.append(f"{rid}: topic {r.get('topic')!r} != anchor topic {anchor_by_id[aid].get('topic')!r}")
            kind = r.get("candidate_kind")
            anchor_kinds = {"anchor_clean", "anchor_perturbed", "anchor_doc_stress"}
            if lang == anchor_lang and kind not in anchor_kinds:
                errors.append(f"{rid}: {kind} row must not exist for the anchor language {anchor_lang!r} (only {sorted(anchor_kinds)} allowed)")
            if lang != anchor_lang and kind in anchor_kinds:
                errors.append(f"{rid}: {kind} row must be in anchor language {anchor_lang!r}, got {lang!r}")
            pid = r.get("plan_id")
            if pid:
                plan = plans_by_id.get(str(pid))
                if plan is None:
                    errors.append(f"{rid}: plan_id {pid!r} not found in plans.jsonl")
                elif plan.get("anchor_id") != aid:
                    errors.append(f"{rid}: plan {pid!r} belongs to anchor {plan.get('anchor_id')!r}, not {aid!r}")
                elif kind in ("perturbed", "anchor_perturbed") and plan.get("op") != r.get("perturbation"):
                    errors.append(f"{rid}: perturbed op {r.get('perturbation')!r} != plan op {plan.get('op')!r}")
            if kind in ("perturbed", "anchor_perturbed") and r.get("anchor_scope") == "anchored" and not pid:
                errors.append(f"{rid}: anchor_scope=anchored without plan_id")
            if kind in ("agent_improved", "llm_perturbed") and lang == anchor_lang:
                errors.append(f"{rid}: LLM tier rows are forbidden for the anchor language")
        # plan <-> row consistency and plan statuses
        rows_by_plan: dict[str, set[str]] = {}
        for r in rows:
            if r.get("plan_id"):
                rows_by_plan.setdefault(str(r["plan_id"]), set()).add(str(r.get("lang")))
        anchored_ops = {"num_swap", "ne_swap", "sentence_delete", "sentence_duplicate", "sentence_truncate",
                        "untranslated_insert"}
        allowed_langs = {anchor_lang, *languages}
        for pid2, plan in plans_by_id.items():
            if plan.get("anchor_id") not in anchor_by_id:
                errors.append(f"plan {pid2!r}: unknown anchor_id {plan.get('anchor_id')!r}")
            pop = plan.get("op")
            if pop not in anchored_ops:
                errors.append(f"plan {pid2!r}: unknown anchored op {pop!r}")
            if plan.get("anchor_lang") != anchor_lang:
                errors.append(f"plan {pid2!r}: anchor_lang {plan.get('anchor_lang')!r} != {anchor_lang!r}")
            langs_meta = plan.get("languages") or {}
            if isinstance(langs_meta, dict):
                for lg2 in langs_meta:
                    if lg2 not in allowed_langs:
                        errors.append(f"plan {pid2!r}: unknown language {lg2!r}")
                anchor_status = None
                target_statuses = []
                for lg2, info in langs_meta.items():
                    status = info.get("status") if isinstance(info, dict) else info
                    has_row = lg2 in rows_by_plan.get(pid2, set())
                    if isinstance(status, str) and status in ("applied", "applied_fallback") and not has_row:
                        errors.append(f"plan {pid2!r}: language {lg2!r} status {status!r} but no row references the plan")
                    if isinstance(status, str) and status.startswith(("skipped", "fallback_local")) and has_row:
                        errors.append(f"plan {pid2!r}: language {lg2!r} status {status!r} but a row references the plan")
                    if lg2 == anchor_lang:
                        anchor_status = status
                    else:
                        target_statuses.append(status)
                # shared plan contract: English anchors every non-insert plan; untranslated_insert is target-only
                if pop in anchored_ops - {"untranslated_insert"}:
                    if anchor_status != "applied":
                        errors.append(f"plan {pid2!r}: op {pop!r} must be applied on anchor language {anchor_lang!r}, got {anchor_status!r}")
                elif pop == "untranslated_insert":
                    if anchor_status != "skipped_anchor_lang":
                        errors.append(f"plan {pid2!r}: untranslated_insert must be skipped on anchor language {anchor_lang!r}, got {anchor_status!r}")
                    if anchor_lang in rows_by_plan.get(pid2, set()):
                        errors.append(f"plan {pid2!r}: untranslated_insert must not have an {anchor_lang!r} row")
                    if not any(isinstance(s, str) and s in ("applied", "applied_fallback") for s in target_statuses):
                        errors.append(f"plan {pid2!r}: untranslated_insert has no applied target language")
        for pid2 in rows_by_plan:
            if pid2 not in plans_by_id:
                errors.append(f"rows reference unknown plan_id {pid2!r}")
        if "anchor_plans" in manifest and manifest.get("anchor_plans") != list(plans_by_id.values()):
            errors.append("manifest anchor_plans != plans.jsonl content")
        # batch provenance etc. handled generically below; manifest llm checks use rows above ids
    # required files
    for fname in ("manifest.json", "documents.jsonl", "candidates.jsonl", "usage.json", "failures.jsonl",
                  "audit_sheet.csv", "REPORT.md", "LICENSE-DATA.md", "reader.html"):
        if not (dataset_dir / fname).exists():
            errors.append(f"missing output file: {fname}")

    # secret leak check (only if a key is present in the environment)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir")
    args = ap.parse_args()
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
    rows = sum(1 for _ in (d / "candidates.jsonl").open(encoding="utf-8"))
    docs = sum(1 for _ in (d / "documents.jsonl").open(encoding="utf-8"))
    if (d / "triplets.jsonl").exists():
        trips = sum(1 for _ in (d / "triplets.jsonl").open(encoding="utf-8"))
        print(f"OK: {d} — {docs} documents, {rows} candidates, {trips} triplets; all integrity checks passed.")
        return 0
    print(f"OK: {d} — {docs} documents, {rows} candidates; all integrity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
