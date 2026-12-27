"""Build the private candidate pool from every expanded Base source and score only native MultiEURLEX training pairs with MQM."""

import argparse
import json
import os
import signal
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from . import pairwise_final_pool as pool
from . import pairwise_mqm as mqm
from . import pairwise_mqm_judge as judge
from .pairwise_final_base import PoolPairs, rtt_order
from .pairwise_final_budget import allocate
from .pairwise_final_bundles import ORIGIN, check_bundle_edit, long_bundle_policy
from .pairwise_final_cleaning import cleaning_policy
from .pairwise_final_leakage import LEAKAGE_POLICY
from .pairwise_final_pipeline import append_base, approve_base, cleaning_plan, export_hf, require_current_leakage_policy
from .pairwise_final_selection import select
from .pairwise_final_triplets import build_synthetic
from .pairwise_negatives import (
    DIGEST,
    INTERNAL,
    LANGUAGES,
    Checkpoint,
    Jsonl,
    StageError,
    _canonical_text,
    _check_edits,
    _matches_jsonl,
    _prepare_out,
    encode,
    fingerprint,
)
from .pairwise_rtt import file_digest

STAGE = "pairwise-final-v1"
CAP = 5_000_000_000
QUOTAS = {"short": 100, "medium": 200, "long": 300}


def _valid_pins(pins):
    return (isinstance(pins, dict) and pins.keys() == {"manifest_sha256", "rows_sha256", "rows", "bytes"}
            and all(isinstance(pins[key], str) and DIGEST.fullmatch(pins[key]) for key in ("manifest_sha256", "rows_sha256"))
            and all(type(pins[key]) is int and pins[key] > 0 for key in ("rows", "bytes")))


def read_config(path):
    config = json.loads(path.read_bytes())
    if (config.keys() != {"stage", "source", "lanes", "quotas", "seed", "global_work_cap",
                          "tier_work_caps", "max_pair_utf8_bytes", "judge_cap_nanousd", "pool", "pipeline"}
            or config["stage"] != STAGE
            or config["source"] != "multi_eurlex"
            or config["quotas"] != QUOTAS or config["lanes"] != list(LANGUAGES)
            or config["global_work_cap"] != 6 or config["judge_cap_nanousd"] != CAP
            or type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32
            or type(config["max_pair_utf8_bytes"]) is not int or not 1 <= config["max_pair_utf8_bytes"] <= 120_000):
        raise StageError("config must not set inline Base pins and must retain approved quotas, lanes, context and hard caps")
    if config["tier_work_caps"] != [
        {"short": 6, "medium": 1, "long": 1},
        {"short": 6, "medium": 1, "long": 2},
        {"short": 6, "medium": 2, "long": 2},
    ]:
        raise StageError("work cap progression differs from the approved policy")
    pool_policy = pool.PoolPolicy(seed=config["seed"], **config["pool"])
    if (not {"sentence_delete", "sentence_duplicate"} <= dict(pool_policy.rule_slots).keys()
            or not pool_policy.strengths or not pool_policy.rtt_budget_seconds):
        raise StageError("final pool must include its baseline rules and bounded local RTT")
    pipeline = config["pipeline"]
    long_bundle_policy(pipeline.get("long_bundle_policy"))
    cleaning_policy(pipeline.get("base_cleaning"))
    if (pipeline.keys() != {"original_base", "paths", "source_imports", "holdout_inventory", "hf_export",
                            "long_bundle_policy", "base_cleaning"}
            or not _valid_pins(pipeline["original_base"])
            or pipeline["paths"].keys() != {"original_manifest", "expanded_base_dir", "out_dir", "argos_packages_dir",
                                           "reservation_state_dir", "hf_staging_dir"}
            or not all(isinstance(value, str) and value.strip() for value in pipeline["paths"].values())
            or pipeline["source_imports"].keys() != {"global_voices", "wikimedia_cx"}
            or not {"multi_eurlex_dev_test", "opus100_test", "wmt24pp_all"} <= set(pipeline["holdout_inventory"]["required_scopes"])
            or pipeline["hf_export"].keys() != {"synthetic", "mqm"}
            or any(settings.keys() != ({"repo_id", "format", "visibility", "publish"}
                                       | ({"rights_receipt_file"} if kind == "mqm" else set()))
                   or settings["format"] != "jsonl" or settings["visibility"] != "private" or settings["publish"] is not False
                   for kind, settings in pipeline["hf_export"].items())
            or not isinstance(pipeline["hf_export"]["mqm"]["rights_receipt_file"], str)
            or not pipeline["hf_export"]["mqm"]["rights_receipt_file"].strip()):
        raise StageError("invalid single-run import, artifact path or private HF staging settings")
    return config, pool_policy


def _identity(config, selection):
    names = ("pairwise_final.py", "pairwise_final_base.py", "pairwise_final_selection.py", "pairwise_final_budget.py", "pairwise_final_pool.py",
             "pairwise_final_pipeline.py", "pairwise_final_triplets.py", "pairwise_final_leakage.py",
             "pairwise_final_bundles.py", "pairwise_final_cleaning.py", "pairwise_assemble.py",
             "pairwise_global_voices.py", "global_voices.py", "pairwise_wikimedia.py",
             "pairwise_mqm.py", "pairwise_mqm_authority.py", "pairwise_mqm_cohort.py", "pairwise_mqm_judge.py", "pairwise_negatives.py",
             "pairwise_rtt.py", "evaluate.py", "perturb.py")
    code = {name: file_digest(Path(__file__).with_name(name)) for name in names}
    return {"code_sha256": code, "config_sha256": fingerprint(config), "selection_sha256": fingerprint(selection)}


def _saved(path, confirmed=None):
    if path.is_symlink() or not path.is_file():
        raise StageError(f"missing or nonregular {path.name}; restore the original run directory")
    data = path.read_bytes()
    if confirmed is not None and sha256(data).hexdigest() != confirmed:
        raise StageError(f"confirmation hash does not match {path.name}")
    return json.loads(data)


def _artifact(directory, reference, prefix, *, check_contents=True):
    sha = reference["sha256"]
    if (not isinstance(sha, str) or not DIGEST.fullmatch(sha)
            or reference["file"] != f"{prefix}-{sha}.jsonl"):
        raise StageError(f"private {prefix} artifact differs from its receipt")
    path = directory / reference["file"]
    if path.is_symlink() or not path.is_file() or (check_contents and not _matches_jsonl(path, reference)):
        raise StageError(f"private {prefix} artifact differs from its receipt")
    return path


def _pool_groups(directory, manifest, pairs):
    if (manifest["release_status"] != INTERNAL or manifest["paid_calls"] != 0
            or not 0 <= manifest["rtt"]["charged_ns"] <= manifest["rtt"]["cap_ns"] <= 20 * 3600 * 10**9):
        raise StageError("local pool cohort, privacy or spending receipt is invalid")
    reference = manifest["artifacts"]["grouped"]
    path = _artifact(directory, reference, "pool", check_contents=False)
    groups = []
    sources = Counter()
    digest, fixed_digest, size, count, generated = sha256(), sha256(), 0, 0, 0
    with path.open("rb") as src:
        for line, fixed in zip(src, pairs, strict=True):
            digest.update(line)
            size += len(line)
            count += 1
            fixed_digest.update((encode(fixed) + "\n").encode("utf-8"))
            row = json.loads(line)
            negatives, slots = row.pop("negatives"), row.pop("slot_results")
            if row != fixed:
                raise StageError("pool contains a different source, target or provenance from the pinned Base")
            sources[fixed["source_kind"]] += 1
            generated += len(negatives)
            if fixed["origin"] == ORIGIN:
                for negative in negatives:
                    check_bundle_edit(fixed, negative)
            if fixed["pair_id"] not in pairs.judge_ids:
                continue
            target = fixed["positive_side"]["text"]
            existing = {_canonical_text(target), _canonical_text(fixed["source_side"]["text"])}
            candidates = [{
                "candidate_id": fingerprint([STAGE, fixed["pair_id"], "unchanged_target"]),
                "role": "unchanged_target", "text": target,
            }]
            for negative in negatives:
                expected = fingerprint([pool.STAGE, fixed["pair_id"], negative["slot"], negative["text"]])
                text_key = _canonical_text(negative["text"])
                if (not text_key or text_key in existing or negative["negative_id"] != expected
                        or negative["language"] != fixed["positive_side"]["language"]
                        or negative["label_status"] != "pending_audit" or negative["preference_eligible"] is not False):
                    raise StageError("pool contains an invalid or duplicate candidate")
                _check_edits(target, negative)
                existing.add(text_key)
                evidence = {k: negative[k] for k in ("edits", "rule_evidence", "rtt", "slot", "family", "strength")
                            if k in negative}
                candidates.append({"candidate_id": expected, "role": "synthetic_candidate",
                                   "method": negative["method"], "text": negative["text"],
                                   "generation_evidence": evidence})
            if [c["candidate_id"] for c in candidates[1:]] != [
                slot["negative_id"] for slot in slots if slot["status"] == "generated"
            ]:
                raise StageError("generated candidate coverage differs from pool slot receipts")
            groups.append(fixed | {"orientation": mqm.ORIENTATION, "candidates": candidates})
    if ((digest.hexdigest(), size, count) != (reference["sha256"], reference["bytes"], reference["rows"])
            or count != len(pairs) or count != manifest["counts"]["pairs"]
            or generated != manifest["counts"]["candidates"]
            or manifest["cohort_sha256"] != fixed_digest.hexdigest()):
        raise StageError("full Base pool differs from its pair, candidate or hash receipts")
    return groups, dict(sources)


def _plan(selection, generation, base, identity, population, ledger_binding, *, preview=False, authority_binding=None):
    groups, source_counts = population
    requests, links, budget = allocate(groups, CAP, selection["seed"])
    blockers = []
    if not selection["complete"]:
        blockers.append("selection_shortfall")
    if not all(sum(tier["lanes"][lane]["pairs"] for tier in selection["selected_census"].values())
               for lane in selection["lanes"]):
        blockers.append("missing_comparison_lane")
    if not budget["mandatory_coverage_priceable"]:
        blockers.append("missing_mandatory_priceable_coverage")
    elif not budget["mandatory_coverage_fits_cap"]:
        blockers.append("minimum_mandatory_set_exceeds_cap")
    if generation is None or generation["status"] == "interrupted":
        blockers.append("candidate_pool_unfinished")
    elif not preview and generation["rtt"]["backend"] is None:
        blockers.append("local_rtt_not_provisioned")
    minimum = budget["minimum_candidate_reserve_nanousd"]
    kind = "rules-preview" if preview else "plan" if authority_binding else "offline-plan"
    plan = {
        "stage": STAGE, "schema_version": 1, "release_status": INTERNAL, "kind": kind,
        "base": base, "identity": identity, "selection": selection, "generation": generation,
        "pool_pairs_by_source": source_counts,
        "pool_manifest_sha256": _json_sha(generation),
        "ledger_binding": ledger_binding,
        "reservation_authority": authority_binding,
        "judge": judge.policy_receipt(), "budget": budget | {"cap_nanousd": CAP, "cap_usd": judge.usd(CAP),
                                               "minimum_candidate_usd": None if minimum is None else judge.usd(minimum)},
        "required_full_run_candidate_judgments": 2 * sum(selection["quotas"].values()),
        "unique_requests": [{"request_sha256": key, **estimate} for key, (_, estimate, _) in requests.items()],
        "candidate_assignment_sha256": fingerprint(sorted((list(k), v) for k, v in links.items())),
        "live_blockers": blockers,
    }
    return plan, requests, links


def _json_sha(value):
    return sha256((encode(value) + "\n").encode("utf-8")).hexdigest()


def _write_artifact(out, prefix, rows):
    part = out / f".{prefix}.{uuid4().hex}.part"
    try:
        with ExitStack() as stack:
            writer = Jsonl(stack, part)
            for row in rows:
                writer.write(row)
            return writer.publish(out, prefix)
    finally:
        part.unlink(missing_ok=True)


def _outputs(groups, links, results):
    training, outcomes = [], []
    for group in groups:
        reports, scored = [], []
        for entry in group["candidates"]:
            key = links.get((group["pair_id"], entry["candidate_id"]))
            annotation = (mqm._annotation(key, results) if key else
                          {"status": "unscored", "reason": "outside_supervised_subset"})
            reports.append({"candidate_id": entry["candidate_id"], "role": entry["role"], "planned": key is not None,
                            "judge_request_sha256": key, "annotation": annotation})
            if annotation["status"] == "scored":
                scored.append(dict(entry))
        complete = len(scored) >= 2 and scored[0]["role"] == "unchanged_target"
        outcomes.append({"pair_id": group["pair_id"], "complete_training_group": complete, "candidates": reports})
        if complete:
            training.append(mqm._training_row(group | {"candidates": scored}, links, results))
    return training, outcomes


def _summaries(outcomes):
    all_status, planned_status, complete = Counter(), Counter(), 0
    for row in outcomes:
        complete += row["complete_training_group"]
        for candidate in row["candidates"]:
            status = candidate["annotation"]["status"]
            all_status[status] += 1
            if candidate["planned"]:
                planned_status[status] += 1
    return complete, dict(all_status), dict(planned_status)


def _triplets(groups, plan_sha):
    for group in groups:
        clean, *negatives = group["candidates"]
        if clean["text"] != group["positive_side"]["text"]:
            raise StageError("training positive differs from the exact unchanged Base target")
        for negative, comparison in zip(negatives, group["comparisons"], strict=True):
            yield {k: group[k] for k in ("pair_id", "pair", "tier", "split", "work_fingerprint", "source_kind",
                                         "provenance", "orientation", "score_denominator", "label_status")} | {
                "triplet_id": fingerprint([STAGE, group["pair_id"], clean["candidate_id"], negative["candidate_id"]]),
                "source": group["source_side"], "positive": clean, "negative": negative,
                "target_language": group["positive_side"]["language"], "original_target_role": group["positive_side"]["role"],
                "plan_sha256": plan_sha,
                "preference": comparison["preference"], "relation": comparison["relation"],
            }


def _manifest(training, triplets, outcomes, links, results, plan, plan_sha, requests, artifacts):
    complete, statuses, planned = _summaries(outcomes)
    reserved = sum(requests[key][1]["reserve_nanousd"] for key in results)
    usage = sum(((result or {}).get("usage") or {}).get("token_price_estimate_nanousd", requests[key][1]["reserve_nanousd"])
                for key, result in results.items())
    scoring_complete = complete == len(outcomes) and planned.get("scored", 0) == len(links)
    triplet_pair_ids = {row["pair_id"] for row in triplets}
    triplet_complete = len(triplet_pair_ids) == len(outcomes)
    status = "complete" if scoring_complete and triplet_complete else "incomplete"
    return {
        "stage": STAGE, "schema_version": 1, "release_status": INTERNAL, "label_status": mqm.LABEL,
        "status": status, "plan_sha256": plan_sha, "base": plan["base"], "selection": plan["selection"],
        "generation": plan["generation"], "judge": plan["judge"], "budget": plan["budget"],
        "pool_pairs_by_source": plan["pool_pairs_by_source"],
        "ledger_binding": plan["ledger_binding"], "pool_manifest_sha256": plan["pool_manifest_sha256"],
        "reservation_authority": plan["reservation_authority"],
        "artifacts": artifacts,
        "score_denominator": "fixed_english_source_words",
        "complete_training_groups": complete, "candidate_statuses": statuses, "planned_candidate_statuses": planned,
        "scoring_status": "complete" if scoring_complete else "incomplete",
        "triplet_status": "complete" if triplet_complete else "incomplete",
        "scored_triplets": len(triplets), "groups_with_scored_triplets": len(triplet_pair_ids),
        "preference_labeled_triplets": sum(row["preference"] is not None for row in triplets),
        "pairs_without_scored_triplets": [row["pair_id"] for row in outcomes if row["pair_id"] not in triplet_pair_ids],
        "comparison_outcomes": dict(Counter(c["relation"] for row in training for c in row["comparisons"])),
        "possibly_paid_attempts": len(results), "reserved_upper_nanousd": reserved,
        "cap_nanousd": CAP, "reserved_upper_usd": judge.usd(reserved),
        "usage_based_estimate_or_reserve_usd": None if planned.get("guard_violation") else judge.usd(usage),
        "cost_basis": ("provider_guard_violation_reconcile_billing" if planned.get("guard_violation")
                       else "not_an_invoice; unknown_usage_or_cache_split_counted_conservatively"),
    }


def _publish(out, groups, links, results, plan, plan_sha, requests):
    training, outcomes = _outputs(groups, links, results)
    triplets = list(_triplets(training, plan_sha))
    artifacts = {"pool": plan["generation"]["artifacts"]["grouped"],
                 "training": _write_artifact(out, "training", training),
                 "triplets": _write_artifact(out, "triplets", triplets),
                 "outcomes": _write_artifact(out, "outcomes", outcomes)}
    manifest = _manifest(training, triplets, outcomes, links, results, plan, plan_sha, requests, artifacts)
    mqm._write_json(out, "manifest.json", manifest)
    return manifest


def _load_groups(out, saved, pairs):
    if _saved(out / "pool" / "manifest.json", saved["pool_manifest_sha256"]) != saved["generation"]:
        raise StageError("local pool manifest differs from the sealed plan")
    return _pool_groups(out / "pool", saved["generation"], pairs)


def _synthetic_run(mode, out, full_pairs, identity, pipeline, confirm_synthetic):
    existing = None if mode == "build" else _saved(out / "synthetic-manifest.json")
    for filename in ("offline-plan.json", "preview.json"):
        path = out / filename
        if path.is_file() and (existing is None or file_digest(path) == existing["offline_plan_sha256"]):
            break
    else:
        raise StageError("build or restore the exact offline pool plan before deriving synthetic triplets")
    saved = _saved(path)
    generation = saved["generation"]
    if saved["identity"] != identity or generation["status"] == "interrupted":
        raise StageError("synthetic triplets require a complete pool bound to this Base and configuration")
    pool_dir = out / "pool"
    if pool_dir.is_symlink():
        raise StageError("pool path must not be a symbolic link")
    _pool_groups(pool_dir, generation, full_pairs)
    ref = generation["artifacts"]["grouped"]
    receipt = build_synthetic(out, _artifact(pool_dir, ref, "pool", check_contents=False),
                              ref, file_digest(path), existing=existing)
    if mode == "build":
        return receipt
    artifact = _artifact(out, receipt["artifact"], "synthetic-triplets")
    if mode == "verify-synthetic":
        return receipt
    destination = Path(pipeline["paths"]["hf_staging_dir"]) / "synthetic-rules"
    _check_staging(destination, full_pairs.path, Path(pipeline["paths"]["reservation_state_dir"]))
    return export_hf(out, destination, receipt, pipeline["hf_export"]["synthetic"], artifact,
                     synthetic_approval=confirm_synthetic)


def _check_staging(destination, base_path, state_dir):
    root = destination.resolve()
    if any(root.is_relative_to(path) or path.is_relative_to(root)
           for path in (base_path.resolve().parent, state_dir.resolve())):
        raise StageError("HF staging must be separate from the pinned Base and reservation authority")


def run(config_path, base_path, out, mode, *, packages=None, preview_sha=None, offline_sha=None, plan_sha=None,
        state_dir=None, base_sha=None, synthetic_sha=None, mqm_rights_sha=None, should_stop=lambda: False):
    synthetic_modes = {"build", "verify-synthetic", "export-synthetic"}
    if mode not in {"cleaning-plan", "append", "verify-base", "select", "plan", "seal", "submit", "verify", "export"} | synthetic_modes:
        raise StageError("unknown final-stage mode")
    config, pool_policy = read_config(config_path)
    pipeline = config["pipeline"]
    expanded = Path(pipeline["paths"]["expanded_base_dir"])
    if mode == "cleaning-plan":
        if base_path.resolve() != Path(pipeline["paths"]["original_manifest"]).resolve():
            raise StageError("cleaning-plan requires the pinned original Base from this configuration")
        private_workspaces = [Path(pipeline["paths"][name]).resolve() for name in
                              ("expanded_base_dir", "out_dir", "hf_staging_dir", "reservation_state_dir", "argos_packages_dir")]
        if any(out.resolve().is_relative_to(path) or path.is_relative_to(out.resolve()) for path in private_workspaces):
            raise StageError("cleaning-plan requires a separate diagnostic output directory")
        return cleaning_plan(base_path, out, pipeline)
    if mode == "append":
        if (base_path.resolve() != Path(pipeline["paths"]["original_manifest"]).resolve()
                or out.resolve() != expanded.resolve()):
            raise StageError("append requires the original and expanded Base paths from this configuration")
        return append_base(base_path, out, pipeline)
    if base_path.is_symlink() or base_path.resolve() != (expanded / "manifest.json").resolve():
        raise StageError("only the configured expanded Base can be approved or used downstream")
    if out.resolve().is_relative_to(base_path.resolve().parent) or out.is_symlink():
        raise StageError("use a private, separate output directory outside the pinned Base")
    if mode in {"seal", "submit", "verify", "export"} and not out.is_dir():
        raise StageError("use the original private plan directory")
    if mode in {"seal", "submit", "verify", "export"} and state_dir is None:
        raise StageError("paid plans require an explicitly provisioned reservation state directory")
    if state_dir is not None and state_dir.resolve().is_relative_to(base_path.resolve().parent):
        raise StageError("reservation authority must not be kept in the pinned Base directory")
    approval_path = out / "base-approval.json"
    if mode == "verify-base":
        if base_sha is None:
            raise StageError("verify-base requires an explicit reviewed manifest SHA-256")
        evidence = approve_base(base_path, base_sha, pipeline)
        _prepare_out(out)
        receipt = evidence | {"config_sha256": fingerprint(config), "leakage_policy": LEAKAGE_POLICY}
        if approval_path.exists() or approval_path.is_symlink():
            if _saved(approval_path) != receipt:
                raise StageError("existing Base approval is different; use a fresh private run directory")
            return receipt
        mqm._write_json(out, "base-approval.json", receipt)
        return receipt
    approval = _saved(approval_path)
    require_current_leakage_policy(approval)
    if approval.get("config_sha256") != fingerprint(config) or not _valid_pins(approval.get("base")):
        raise StageError("expanded Base approval does not match this complete configuration")
    evidence = approve_base(base_path, approval["base"]["manifest_sha256"], pipeline, verify_rows=False)
    if approval != evidence | {"config_sha256": fingerprint(config), "leakage_policy": LEAKAGE_POLICY}:
        raise StageError("expanded Base does not match the approved output pins and cleaning receipts")
    pins = evidence["base"]
    config = config | {"base": pins}
    pairs, selection = select(base_path, config)
    full_pairs = PoolPairs(base_path, config["base"], pairs)
    _prepare_out(out)
    identity = _identity(config, selection)
    if mode == "select":
        receipt = {"base": config["base"], "identity": identity, "selection": selection}
        mqm._write_json(out, "selection.json", receipt)
        return receipt
    if mode in synthetic_modes:
        return _synthetic_run(mode, out, full_pairs, identity, pipeline, synthetic_sha)
    checkpoint_path, plan_path, offline_path = out / "mqm-checkpoint.sqlite", out / "plan.json", out / "offline-plan.json"
    if checkpoint_path.is_symlink() or (
        (mode in {"seal", "submit", "verify", "export"} or plan_path.exists() or (out / "preview.json").exists())
        and not checkpoint_path.is_file()
    ):
        raise StageError("restore the original checkpoint to avoid duplicating a paid request")
    pool_dir = out / "pool"
    if pool_dir.is_symlink():
        raise StageError("pool path must not be a symbolic link")
    if mode in {"verify", "export"}:
        manifest = _verify(out, full_pairs, selection, config["base"], identity, state_dir)
        if mode == "verify":
            return manifest
        destination = Path(pipeline["paths"]["hf_staging_dir"]) / "mqm-scored"
        _check_staging(destination, base_path, state_dir)
        return export_hf(out, destination, manifest, pipeline["hf_export"]["mqm"],
                         _artifact(out, manifest["artifacts"]["triplets"], "triplets"),
                         mqm_rights_approval=mqm_rights_sha)
    with closing(mqm._open_checkpoint(out, create=mode == "plan")) as db:
        Checkpoint(db, fingerprint([STAGE, config["base"], identity]))
        binding = mqm._bind_ledger(db, out, require_existing=mode != "plan" or (out / "preview.json").exists())
        if mode == "submit":
            if not plan_sha or not DIGEST.fullmatch(plan_sha):
                raise StageError("submit requires --confirm-plan-sha256 from the approved plan")
            saved = _saved(plan_path, plan_sha)
            population = _load_groups(out, saved, full_pairs)
            with mqm._open_reservation_authority(state_dir, out, binding) as authority:
                plan, requests, links = _plan(selection, saved["generation"], config["base"], identity, population, binding,
                                              authority_binding=authority.binding)
                if plan != saved:
                    raise StageError("saved plan differs from reconstructed cohort, bounds, authority or assignments")
                if plan["live_blockers"]:
                    raise StageError("live preflight blocked: " + ", ".join(plan["live_blockers"]))
                mqm._prepare_ledger(db, plan_sha, require_prepared=True, authority=authority)
                with judge.StandardResponses(os.environ.get("OPENAI_API_KEY")) as transport:
                    results = mqm._judge_all(db, plan_sha, requests, transport.submit, require_prepared=True,
                                             cap_nanousd=CAP, authority=authority)
            return _publish(out, population[0], links, results, plan, plan_sha, requests)
        if plan_path.exists() or plan_path.is_symlink():
            raise StageError("run already has a sealed plan; use the original plan and preserve its checkpoint")
        if mode == "seal":
            if not offline_sha or not DIGEST.fullmatch(offline_sha):
                raise StageError("seal requires --confirm-offline-plan-sha256 from the reviewed offline plan")
            offline = _saved(offline_path, offline_sha)
            population = _load_groups(out, offline, full_pairs)
            reconstructed, _, _ = _plan(selection, offline["generation"], config["base"], identity, population, binding)
            if offline != reconstructed or offline["live_blockers"]:
                raise StageError("offline plan differs from the reconstructed plan or has unresolved blockers")
            preview_hash = file_digest(out / "preview.json")
            first_seal = db.execute("SELECT id FROM paid_plan").fetchall() == [(preview_hash,)]
            with mqm._open_reservation_authority(state_dir, out, binding, create=first_seal) as authority:
                plan, _, _ = _plan(selection, offline["generation"], config["base"], identity, population, binding,
                                   authority_binding=authority.binding)
                mqm._prepare_ledger(db, _json_sha(plan), allow_replan=True, authority=authority)
                mqm._write_json(out, "plan.json", plan)
            return plan
        if offline_path.exists() or offline_path.is_symlink():
            raise StageError("run already has an offline plan; review it before sealing and preserve its checkpoints")
        preview_path = out / "preview.json"
        if packages:
            if not preview_sha or not DIGEST.fullmatch(preview_sha):
                raise StageError("local RTT expansion requires approval of --confirm-preview-sha256")
            if not packages.is_dir():
                raise StageError("provision the local Argos packages directory before expansion")
            preview = _saved(preview_path, preview_sha)
            preview_generation = preview["generation"]
            if (preview["identity"] != identity or preview["kind"] != "rules-preview"
                    or preview_generation is None or preview_generation["status"] not in {"complete", "complete_with_shortfalls"}
                    or preview_generation["rtt"]["backend"] is not None
                    or preview_generation["rtt"]["charged_ns"] != 0):
                raise StageError("local RTT expansion requires the completed rules-only preview")
            pool_checkpoint = pool_dir / "checkpoint.sqlite"
            if pool_checkpoint.is_symlink() or not pool_checkpoint.is_file():
                raise StageError("restore the original candidate-pool checkpoint to preserve cumulative RTT time")
            preview_population = _pool_groups(pool_dir, preview["generation"], full_pairs)
            rebuilt, _, _ = _plan(selection, preview["generation"], config["base"], identity, preview_population, binding,
                                  preview=True)
            if rebuilt != preview:
                raise StageError("rules preview differs from reconstructed cohort or costs")
            del preview_population
        elif preview_path.exists() or preview_path.is_symlink():
            preview = _saved(preview_path)
            if preview["identity"] != identity or preview["ledger_binding"] != binding:
                raise StageError("saved preview belongs to a different cohort, configuration or executable")
            return preview

        with rtt_order(full_pairs, config["seed"], out) as schedule:
            generation = pool.build_pool(full_pairs, pool_dir, policy=pool_policy, packages=packages,
                                         should_stop=should_stop, rtt_pairs=schedule)
        population = _pool_groups(pool_dir, generation, full_pairs)
        plan, _, _ = _plan(selection, generation, config["base"], identity, population, binding, preview=packages is None)
        if generation and generation["status"] == "interrupted":
            mqm._write_json(out, "interrupted-plan.json", plan)
        elif packages:
            mqm._write_json(out, "offline-plan.json", plan)
        else:
            mqm._prepare_ledger(db, _json_sha(plan))
            mqm._write_json(out, "preview.json", plan)
        return plan


def _verify(out, pairs, selection, base, identity, state_dir):
    saved = _saved(out / "plan.json")
    manifest = _saved(out / "manifest.json")
    population = _load_groups(out, saved, pairs)
    plan_sha = file_digest(out / "plan.json")
    training_path = _artifact(out, manifest["artifacts"]["training"], "training")
    triplet_path = _artifact(out, manifest["artifacts"]["triplets"], "triplets")
    outcomes_path = _artifact(out, manifest["artifacts"]["outcomes"], "outcomes")
    uri = (out / "mqm-checkpoint.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
        db.execute("BEGIN")
        binding = mqm._bind_ledger(db, out, require_existing=True)
        with mqm._open_reservation_authority(state_dir, out, binding) as authority:
            plan, requests, links = _plan(selection, saved["generation"], base, identity, population, binding,
                                          authority_binding=authority.binding)
            if (saved != plan or plan["live_blockers"] or manifest["plan_sha256"] != plan_sha
                    or manifest["artifacts"]["pool"] != plan["generation"]["artifacts"]["grouped"]):
                raise StageError("published manifest disagrees with its approved plan")
            results = mqm._start_ledger(db, plan_sha, requests, require_prepared=True, authority=authority)
        reserved = sum(requests[key][1]["reserve_nanousd"] for key in results)
        if db.execute("SELECT attempts, reserved FROM paid_binding").fetchall() != [(len(results), reserved)]:
            raise StageError("published results differ from paid checkpoint reservations")
    training, outcomes = _outputs(population[0], links, results)
    triplets = list(_triplets(training, plan_sha))
    for path, expected in ((training_path, training), (triplet_path, triplets), (outcomes_path, outcomes)):
        with path.open("rb") as src:
            if any(json.loads(line) != row for line, row in zip(src, expected, strict=True)):
                raise StageError("published output differs from planned candidate and score schema")
    if manifest != _manifest(training, triplets, outcomes, links, results, plan, plan_sha, requests, manifest["artifacts"]):
        raise StageError("published manifest differs from verified outcomes and reservations")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cleaning-plan", "append", "verify-base", "select", "plan", "build", "verify-synthetic",
                                         "export-synthetic", "seal", "submit", "verify", "export"))
    parser.add_argument("--config", type=Path, required=True, help="single pipeline config; reviewed evidence files are inputs")
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--argos-packages-dir", type=Path)
    parser.add_argument("--confirm-base-sha256")
    parser.add_argument("--confirm-preview-sha256")
    parser.add_argument("--confirm-offline-plan-sha256")
    parser.add_argument("--confirm-synthetic-sha256")
    parser.add_argument("--confirm-mqm-rights-sha256", help="reviewed scored-export rights receipt SHA-256")
    parser.add_argument("--confirm-plan-sha256")
    parser.add_argument("--reservation-state-dir", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "cleaning-plan" and args.out_dir is None:
        parser.error("cleaning-plan requires --out-dir for the private diagnostic report")
    if (args.mode != "plan" and (args.argos_packages_dir or args.confirm_preview_sha256)
            or args.argos_packages_dir and not args.confirm_preview_sha256
            or (args.mode == "verify-base") != bool(args.confirm_base_sha256)
            or (args.mode == "export-synthetic") != bool(args.confirm_synthetic_sha256)
            or (args.mode == "seal") != bool(args.confirm_offline_plan_sha256)
            or (args.mode == "submit") != bool(args.confirm_plan_sha256)
            or (args.mode == "export") != bool(args.confirm_mqm_rights_sha256)
            or args.reservation_state_dir and args.mode not in {"seal", "submit", "verify", "export"}):
        parser.error("RTT planning, sealing and submission require their corresponding explicit confirmation and state")
    stopped = False

    def graceful_stop(*_):
        nonlocal stopped
        stopped = True

    umask = os.umask(0o077)
    previous = {}
    try:
        config, _ = read_config(args.config)
        paths = {k: Path(v) for k, v in config["pipeline"]["paths"].items()}
        append = args.mode == "append"
        original = append or args.mode == "cleaning-plan"
        base = args.base_manifest or (paths["original_manifest"] if original else paths["expanded_base_dir"] / "manifest.json")
        out = args.out_dir or paths["expanded_base_dir" if append else "out_dir"]
        packages = (args.argos_packages_dir or paths["argos_packages_dir"]) if args.confirm_preview_sha256 else None
        state = (args.reservation_state_dir or paths["reservation_state_dir"]
                 if args.mode in {"seal", "submit", "verify", "export"} else None)
        if args.mode == "plan":
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, graceful_stop)
        result = run(args.config, base, out, args.mode, packages=packages, base_sha=args.confirm_base_sha256,
                     preview_sha=args.confirm_preview_sha256, offline_sha=args.confirm_offline_plan_sha256,
                     plan_sha=args.confirm_plan_sha256, state_dir=state, synthetic_sha=args.confirm_synthetic_sha256,
                     mqm_rights_sha=args.confirm_mqm_rights_sha256,
                     should_stop=lambda: stopped)
        if args.mode == "cleaning-plan":
            print(encode({"report_sha256": file_digest(out / "cleaning-plan.json"), "promotable": False,
                          "verified_external_holdouts": result["cleaning"]["verified_external_holdouts"],
                          "counts": result["cleaning"]["counts"]}))
            return 0
        if args.mode == "append":
            print(encode({"manifest_sha256": file_digest(out / "manifest.json"), "rows_by_source": result["rows_by_source"]}))
            return 0
        if args.mode == "verify-base":
            print(encode(result))
            return 0
        if args.mode in {"build", "verify-synthetic", "export-synthetic", "export"}:
            print(encode(result))
            return 0
        if args.mode in {"plan", "seal"}:
            interrupted = result["generation"] and result["generation"]["status"] == "interrupted"
            name = "interrupted-plan.json" if interrupted else {
                "rules-preview": "preview.json", "offline-plan": "offline-plan.json", "plan": "plan.json",
            }[result["kind"]]
            print(encode({"file": name, "sha256": file_digest(out / name),
                          "pool_pairs_by_source": result["pool_pairs_by_source"], "mqm_source": result["selection"]["source"],
                          "required_candidate_judgments": result["required_full_run_candidate_judgments"],
                          "budget": result["budget"], "live_blockers": result["live_blockers"]}))
            return 130 if interrupted else 2 if result["live_blockers"] and result["kind"] == "rules-preview" else 0
        if args.mode == "select":
            print(encode({"complete": result["selection"]["complete"],
                          "mqm_source": result["selection"]["source"],
                          "selection_sha256": file_digest(out / "selection.json")}))
            return 0 if result["selection"]["complete"] else 2
        print(encode({"status": result["status"], "manifest_sha256": file_digest(out / "manifest.json")}))
        return 0 if result["status"] == "complete" else 2
    except StageError as exc:
        print(encode({"status": "aborted", "reason": str(exc)}))
        return 1
    except KeyboardInterrupt:
        print(encode({"status": "interrupted", "reason": "resume_same_output_and_plan"}))
        return 130
    except Exception as exc:  # noqa: BLE001 — never print provider exception content or private text.
        print(encode({"status": "aborted", "reason": type(exc).__name__}))
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.umask(umask)


if __name__ == "__main__":
    raise SystemExit(main())
