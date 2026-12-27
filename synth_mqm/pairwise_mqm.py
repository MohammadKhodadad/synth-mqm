"""Select exact Base cohorts, plan blind pairwise MQM, and explicitly opt in to live judging."""

import argparse
import json
import os
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from . import pairwise_mqm_cohort as cohort
from . import pairwise_mqm_judge as judge
from .pairwise_mqm_authority import open_reservation_authority as _open_reservation_authority
from .pairwise_negatives import (
    INTERNAL,
    LANGUAGES,
    RULES,
    Checkpoint,
    Jsonl,
    StageError,
    _policy_digest,
    _prepare_out,
    _private_open,
    _sync_directory,
    _variants,
    encode,
    fingerprint,
    read_policy,
)
from .pairwise_rtt import LocalRtt, file_digest

STAGE = "pairwise-mqm-v1"
ORIENTATION = "english_comparison_query_not_original_direction"
LABEL = "machine_mqm_not_human_gold"
CHECKPOINT_FILE = "mqm-checkpoint.sqlite"
LEDGER_TABLES = {"paid_plan", "judgments"}
BINDING_TABLE = "paid_binding"


def _write_json(directory, name, data):
    part = directory / f".{name}.{uuid4().hex}.part"
    try:
        with _private_open(part) as dest:
            dest.write((encode(data) + "\n").encode("utf-8"))
            dest.flush()
            os.fsync(dest.fileno())
        part.replace(directory / name)
        _sync_directory(directory)
    finally:
        part.unlink(missing_ok=True)


def _open_checkpoint(out, *, create=True):
    path = out / CHECKPOINT_FILE
    if path.is_symlink():
        raise StageError("checkpoint path must not be a symbolic link")
    if not path.exists():
        if not create:
            raise StageError("saved plan has no checkpoint; restore it before continuing to avoid duplicate charges")
        try:
            _private_open(path).close()
            _sync_directory(out)
        except FileExistsError:
            pass
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise StageError("checkpoint must be private (mode 0600)")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0)


def _physical_binding(out):
    root = out.resolve(strict=True)
    location = root.stat()
    path = root / CHECKPOINT_FILE
    if path.is_symlink() or not path.is_file():
        raise StageError("missing or symbolic-link paid checkpoint")
    checkpoint = path.stat()
    if not location.st_ino or not checkpoint.st_ino:
        raise StageError("filesystem does not expose stable checkpoint identity")
    return {
        "location_sha256": fingerprint([os.path.normcase(str(root)), location.st_dev, location.st_ino]),
        "checkpoint_sha256": fingerprint([checkpoint.st_dev, checkpoint.st_ino]),
    }


def _tables(db):
    return {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _durable_writes(db):
    if (db.execute("PRAGMA locking_mode").fetchone() != ("exclusive",)
            or db.execute("PRAGMA journal_mode").fetchone() != ("delete",)):
        raise StageError("paid checkpoint requires exclusive locking and a rollback journal")
    db.execute("PRAGMA synchronous=EXTRA")


def _bind_ledger(db, out, *, require_existing=False):
    """Bind a ledger UUID to one canonical output directory and physical checkpoint."""
    expected = _physical_binding(out)
    tables = _tables(db)
    if BINDING_TABLE not in tables:
        if require_existing or tables & LEDGER_TABLES:
            raise StageError("missing durable paid ledger identity")
        _durable_writes(db)
        db.execute("CREATE TABLE paid_binding (id TEXT PRIMARY KEY, location TEXT NOT NULL, physical TEXT NOT NULL, "
                   "attempts INTEGER NOT NULL CHECK(attempts >= 0), reserved INTEGER NOT NULL CHECK(reserved >= 0))")
        db.execute("INSERT INTO paid_binding VALUES (?, ?, ?, 0, 0)",
                   (uuid4().hex, expected["location_sha256"], expected["checkpoint_sha256"]))
        db.commit()
        _sync_directory(out)
    elif require_existing and not LEDGER_TABLES <= tables:
        raise StageError("missing prepared paid checkpoint tables")
    rows = db.execute("SELECT id, location, physical FROM paid_binding").fetchall()
    if (len(rows) != 1 or not isinstance(rows[0][0], str) or not rows[0][0]
            or rows[0][1:] != (expected["location_sha256"], expected["checkpoint_sha256"])):
        raise StageError("paid ledger identity or output location differs from the original")
    return {"id": rows[0][0], **expected}


def _groups(selected, policy, lanes, backend, checkpoint):
    counters = {lang: Counter() for lang in (*lanes, "run")}
    groups = []
    for pair in selected:
        negatives = _variants(pair, policy, backend, checkpoint, counters)
        candidates = [{
            "candidate_id": fingerprint([STAGE, pair["pair_id"], "unchanged_target"]),
            "role": "unchanged_target", "text": pair["positive_side"]["text"],
        }]
        for negative in negatives:
            evidence = {key: negative[key] for key in ("edits", "rule_evidence", "rtt") if key in negative}
            candidates.append({
                "candidate_id": negative["negative_id"], "role": "synthetic_candidate",
                "method": negative["method"], "text": negative["text"], "generation_evidence": evidence,
            })
        groups.append(pair | {"orientation": ORIENTATION, "candidates": candidates})
    by_lane = {lang: dict(counters[lang]) for lang in lanes}
    no_negatives = [group["pair_id"] for group in groups if len(group["candidates"]) == 1]
    usable = sum(len(group["candidates"]) - 1 for group in groups)
    failures = sum(c["argos_rtt.backend_error"] + c["argos_rtt.unsupported"] for lang, c in counters.items()
                   if lang != "run")
    return groups, {"deterministic_ops": policy["deterministic"]["ops"], "rtt_policy": policy["rtt"],
                    "rtt_backend": backend.identity, "llm_generation": False,
                    "usable_negatives": usable, "variant_shortfall": len(groups) * (len(RULES) + 1) - usable,
                    "rtt_provider_failures": failures, "pairs_without_negative": no_negatives,
                    "variant_outcomes_by_lane": by_lane}


def _generation_requests(groups):
    requests, links = {}, {}
    for group in groups:
        source, target = group["source_side"], group["positive_side"]
        for candidate in group["candidates"]:
            request = judge.Request(source["language"], target["language"], source["text"], candidate["text"])
            key = request.key
            requests[key] = (request, request.estimate(), group["length"]["count"])
            links[group["pair_id"], candidate["candidate_id"]] = key
    return dict(sorted(requests.items())), links


def _plan(selection, generation, base, identity, requests, links):
    estimates = [{"request_sha256": key, **estimate} for key, (_, estimate, _) in requests.items()]
    over = sum(item["reserve_nanousd"] is None for item in estimates)
    total = None if over else sum(item["reserve_nanousd"] for item in estimates)
    reasons = []
    if not selection["complete"]:
        reasons.append("selection_shortfall")
    if selection.get("quotas") != cohort.PILOT_QUOTAS:
        reasons.append("not_exact_pilot_quotas")
    if generation["pairs_without_negative"]:
        reasons.append("selected_pair_without_usable_negative")
    if generation["rtt_provider_failures"]:
        reasons.append("local_rtt_provider_failure")
    if over:
        reasons.append("input_upper_bound_reaches_pricing_threshold")
    if total is not None and total > judge.CAP_NANOUSD:
        reasons.append("whole_set_exceeds_budget")
    if (base["manifest_sha256"] != cohort.APPROVED_BASE_MANIFEST
            or selection["source"] != "multi_eurlex" or not set(selection["lanes"]) <= set(LANGUAGES)):
        reasons.append("not_approved_for_live_disclosure")
    return {
        "stage": STAGE, "schema_version": 1, "release_status": INTERNAL, "base": base,
        "generation_identity": identity, "selection": selection, "generation": generation,
        "judge": judge.policy_receipt(),
        "candidate_judgments": len(links), "unique_requests": estimates,
        "reserved_upper_nanousd": total, "reserved_upper_usd": None if total is None else judge.usd(total),
        "cap_nanousd": judge.CAP_NANOUSD, "cap_usd": judge.usd(judge.CAP_NANOUSD),
        "budget_ok": total is not None and total <= judge.CAP_NANOUSD, "live_blockers": reasons,
    }


def _prepare_ledger(db, plan_id, *, allow_replan=False, require_prepared=False, authority=None):
    if require_prepared:
        if not LEDGER_TABLES <= _tables(db) or db.execute("SELECT id FROM paid_plan").fetchall() != [(plan_id,)]:
            raise StageError("paid checkpoint does not contain the approved prepared plan")
        if authority is not None:
            authority.prepare(plan_id, require_prepared=True)
        return
    bound = BINDING_TABLE in _tables(db)
    if bound:
        _durable_writes(db)
    db.execute("CREATE TABLE IF NOT EXISTS paid_plan (id TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE IF NOT EXISTS judgments (key TEXT PRIMARY KEY, reserve INTEGER NOT NULL, "
               "result TEXT, digest TEXT)")
    existing = db.execute("SELECT id FROM paid_plan").fetchall()
    if existing and existing != [(plan_id,)]:
        empty = db.execute("SELECT COUNT(*) FROM judgments").fetchone() == (0,)
        if bound:
            empty &= db.execute("SELECT attempts, reserved FROM paid_binding").fetchall() == [(0, 0)]
        if not (allow_replan and len(existing) == 1 and empty):
            raise StageError("paid checkpoint belongs to a different request plan; do not discard it")
        db.execute("UPDATE paid_plan SET id=?", (plan_id,))
    if not existing:
        if db.execute("SELECT COUNT(*) FROM judgments").fetchone() != (0,):
            raise StageError("paid reservations have no prepared plan")
        db.execute("INSERT INTO paid_plan VALUES (?)", (plan_id,))
    if authority is not None:
        authority.prepare(plan_id, allow_replan=allow_replan)
    db.commit()


def _start_ledger(db, plan_id, requests, *, require_prepared=False, authority=None):
    _prepare_ledger(db, plan_id, require_prepared=require_prepared, authority=authority)
    rows, mirrored = {}, {}
    for key, reserve, payload, digest in db.execute("SELECT key, reserve, result, digest FROM judgments"):
        if key not in requests or requests[key][1]["reserve_nanousd"] != reserve:
            raise StageError("invalid paid checkpoint reservation")
        result = json.loads(payload) if payload is not None else None
        if ((result is None and (payload is not None or digest is not None))
                or (result is not None and digest != fingerprint([plan_id, key, reserve, result]))):
            raise StageError("invalid paid checkpoint judgment")
        rows[key] = result
        mirrored[key] = (reserve, "pending" if result is None else result["status"], digest)
    if BINDING_TABLE in _tables(db) and db.execute("SELECT attempts, reserved FROM paid_binding").fetchall() != [
        (len(mirrored), sum(reserve for reserve, _, _ in mirrored.values())),
    ]:
        raise StageError("paid checkpoint reservation totals do not match its durable ledger identity")
    if authority is not None and authority.snapshot(plan_id) != mirrored:
        raise StageError("reservation authority and local checkpoint disagree on reservations or outcomes; "
                         "stop and reconcile without resubmitting")
    db.commit()
    return rows


def _judge_all(db, plan_id, requests, submit, *, require_prepared=False, cap_nanousd=None, authority=None):
    bound = BINDING_TABLE in _tables(db)
    if not bound:
        raise StageError("missing durable paid ledger identity")
    if not require_prepared or authority is None:
        raise StageError("paid judging requires a prepared external reservation authority")
    if type(cap_nanousd) is not int or cap_nanousd <= 0:
        raise StageError("paid judging requires an explicit positive cap in nanodollars")
    _durable_writes(db)
    reserves = {key: item[1]["reserve_nanousd"] for key, item in requests.items()}
    if (any(type(value) is not int or value <= 0 for value in reserves.values())
            or sum(reserves.values()) > cap_nanousd):
        raise StageError("the full prepared request set exceeds the paid spending cap")
    results = _start_ledger(db, plan_id, requests, require_prepared=require_prepared, authority=authority)
    reserved = sum(reserves[key] for key in results)
    # A process killed before recording a definitive outcome leaves an authoritative pending reservation.
    blocked = not authority.can_submit(plan_id)
    for key, (request, estimate, source_words) in requests.items():
        if key in results or blocked:
            continue
        reserve = reserves[key]
        if reserved + reserve > cap_nanousd:
            raise StageError("cumulative worst-case reservations would exceed the paid spending cap")
        authority.reserve(plan_id, key, reserve, cap_nanousd)
        db.execute("INSERT INTO judgments (key, reserve) VALUES (?, ?)", (key, reserve))
        db.execute("UPDATE paid_binding SET attempts=attempts+1, reserved=reserved+?", (reserve,))
        db.commit()
        reserved += reserve
        try:
            raw = submit(request.body())
        except Exception:  # noqa: BLE001 — outcome may be billed; never log provider data or retry.
            result = {"status": "ambiguous", "reason": "submission_outcome_unknown"}
        else:
            result = judge.parse_response(raw, request, estimate, source_words)
        digest = fingerprint([plan_id, key, reserve, result])
        authority.record_outcome(plan_id, key, result["status"], digest)
        db.execute("UPDATE judgments SET result=?, digest=? WHERE key=?",
                   (encode(result), digest, key))
        db.commit()
        results[key] = result
        blocked = not authority.can_submit(plan_id)
    return results


def _annotation(key, results):
    if key not in results:
        return {"status": "unscored", "reason": "not_submitted"}
    if results[key] is None:
        return {"status": "ambiguous", "reason": "interrupted_reserved_submission"}
    return results[key]


def _candidate_spans(edits):
    delta = 0
    for edit in edits:
        start = edit["start"] + delta
        end = start + len(edit["replacement"])
        if end > start:
            yield [start, end]
        delta += len(edit["replacement"]) - (edit["end"] - edit["start"])


def _calibrate(clean, candidate, annotation):
    """Check association with synthetic edits, not independent error correctness."""
    if clean["status"] != "scored" or annotation["status"] != "scored":
        return {"status": "unavailable_unscored"}
    method = candidate["method"]
    if method == "sentence_delete":
        typ = "accuracy/omission"
        return {"status": "synthetic_association_only", "signal": "grounded_omission_count_delta_not_localized",
                "count_delta": sum(e["type"] == typ for e in annotation["errors"])
                - sum(e["type"] == typ for e in clean["errors"])}
    spans = list(_candidate_spans(candidate["generation_evidence"]["edits"]))
    typ = "accuracy/addition" if method == "sentence_duplicate" else None
    hits = sum((typ is None or error["type"] == typ)
               and any(judge._overlap(error["target_span"], span) for span in spans)
               for error in annotation["errors"])
    return {"status": "synthetic_association_only", "signal": "candidate_error_overlap_with_edit",
            "overlapping_error_count": hits}


def _training_row(group, links, results):
    candidates = []
    for candidate in group["candidates"]:
        key = links[group["pair_id"], candidate["candidate_id"]]
        annotation = _annotation(key, results)
        candidates.append(candidate | {
            "annotation": annotation, "judge_request_sha256": key,
            "label_status": LABEL if annotation["status"] == "scored" else "unscored_not_for_training",
        })
    positives = [c for c in candidates if c["role"] == "unchanged_target"]
    negatives = [c for c in candidates if c["role"] != "unchanged_target"]
    clean = positives[0] if len(positives) == 1 else None
    ready = clean is not None and bool(negatives) and all(c["annotation"]["status"] == "scored" for c in candidates)
    ca = clean["annotation"] if clean is not None else {"status": "unscored"}
    comparisons = []
    for candidate in negatives:
        other = candidate["annotation"]
        result = {"candidate_id": candidate["candidate_id"], "relation": "unscored", "preference": None,
                  "calibration": _calibrate(ca, candidate, other)}
        if ca["status"] == other["status"] == "scored":
            better, worse = ca["scores"]["penalty_total"], other["scores"]["penalty_total"]
            if better < worse:
                result["relation"] = "unchanged_lower_penalty"
                if ready:
                    result["preference"] = {"chosen": clean["candidate_id"], "rejected": candidate["candidate_id"]}
            else:
                result["relation"] = "tie" if better == worse else "reversal"
        comparisons.append(result)
    return group | {"candidates": candidates, "comparisons": comparisons, "training_ready": ready,
                    "group_status": "complete" if ready else "incomplete",
                    "label_status": LABEL if ready else "incomplete_not_for_training",
                    "score_denominator": "fixed_english_source_words",
                    "comparison_policy": "prefer_unchanged_only_when_strictly_lower_penalty"}


def _publish(out, groups, links, results, plan, plan_id, requests):
    scores, comparisons, group_statuses = Counter(), Counter(), Counter()
    part = out / f".groups.{uuid4().hex}.part"
    try:
        with ExitStack() as stack:
            writer = Jsonl(stack, part)
            for group in groups:
                row = _training_row(group, links, results)
                writer.write(row)
                group_statuses[row["group_status"]] += 1
                scores.update(c["annotation"]["status"] for c in row["candidates"])
                comparisons.update(c["relation"] for c in row["comparisons"])
            artifact = writer.publish(out, "groups")
        reserved = sum(requests[key][1]["reserve_nanousd"] for key in results)
        usage_bound = sum((result or {}).get("usage", {}).get("token_price_estimate_nanousd", 0)
                          if (result or {}).get("usage") else requests[key][1]["reserve_nanousd"]
                          for key, result in results.items())
        manifest = {
            "stage": STAGE, "schema_version": 2, "status": "incomplete" if group_statuses["incomplete"] else "complete",
            "release_status": INTERNAL, "label_status": LABEL, "artifact": artifact, "plan_sha256": plan_id,
            "base": plan["base"], "selection": plan["selection"], "generation": plan["generation"],
            "judge": plan["judge"], "ledger_binding": plan["ledger_binding"],
            "reservation_authority": plan["reservation_authority"],
            "score_denominator": "fixed_english_source_words",
            "candidate_statuses": dict(scores), "comparison_outcomes": dict(comparisons),
            "group_statuses": dict(group_statuses), "training_ready_groups": group_statuses["complete"],
            "possibly_paid_attempts": len(results), "cap_usd": plan["cap_usd"],
            "reserved_usd": judge.usd(reserved),
            "usage_based_estimate_or_reserve_usd": None if scores["guard_violation"] else judge.usd(usage_bound),
            "cost_basis": ("provider_guard_violation_reconcile_billing" if scores["guard_violation"]
                           else "not_an_invoice; unknown_usage_or_cache_split_counted_conservatively"),
        }
        _write_json(out, "manifest.json", manifest)
        return manifest
    finally:
        part.unlink(missing_ok=True)


def build(config, base_path, out, *, source="multi_eurlex", lanes=None, quotas=None, seed=None, pair_ids=(),
          packages=None, mode="dry-run", plan_sha256=None, backend=None, submit=None, reservation_state_dir=None):
    if mode not in {"selection-only", "dry-run", "live"} or (mode == "live") != (plan_sha256 is not None):
        raise StageError("live judging requires explicit approval of a saved dry-run plan SHA-256")
    if out.resolve().is_relative_to(base_path.resolve().parent):
        raise StageError("output directory must be outside the approved Base directory")
    policy = read_policy(config)
    lanes = policy["pilot"]["lanes"] if lanes is None else list(lanes)
    quotas = cohort.PILOT_QUOTAS if quotas is None else quotas
    if mode == "live" and quotas != cohort.PILOT_QUOTAS:
        raise StageError("live judging requires exactly 5 short, 10 medium and 15 long pilot pairs")
    seed = policy["pilot"]["seed"] if seed is None else seed
    selected, selection = cohort.select(base_path, policy, source, lanes, quotas, seed, pair_ids)
    _prepare_out(out)
    if mode == "selection-only":
        _write_json(out, "selection.json", {"base": policy["base"], "selection": selection})
        return selection
    if reservation_state_dir is None:
        raise StageError("dry planning and paid judging require a separately provisioned reservation state directory")
    state = reservation_state_dir.resolve()
    base_directory = base_path.resolve().parent
    if state.is_relative_to(base_directory) or base_directory.is_relative_to(state):
        raise StageError("reservation state directory must be separate from the Base directory")
    if mode == "live" and (policy["base"]["manifest_sha256"] != cohort.APPROVED_BASE_MANIFEST
                           or source != "multi_eurlex" or not set(lanes) <= set(LANGUAGES)
                           or not selection["complete"]):
        raise StageError("live input must be an exact cohort from the approved public MultiEURLEX Base")
    saved = out / "plan.json"
    if saved.is_symlink():
        raise StageError("saved plan path must not be a symbolic link")
    has_plan = saved.is_file()
    if mode == "live" and not has_plan:
        raise StageError("live judging requires the original dry-run output directory and plan")
    policy["pilot"]["seed"] = seed
    backend = backend if backend is not None else LocalRtt(packages, lanes)
    code = {name: file_digest(Path(__file__).with_name(name)) for name in (
        "pairwise_mqm.py", "pairwise_mqm_authority.py", "pairwise_mqm_cohort.py", "pairwise_mqm_judge.py", "evaluate.py",
    )}
    identity = fingerprint([STAGE, _policy_digest(policy), code, backend.identity, selection])
    with closing(_open_checkpoint(out, create=not has_plan and mode == "dry-run")) as db, ExitStack() as stack:
        # Validate existing authorization before generation can initialize an empty/replaced database.
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc):
                raise StageError("paid checkpoint is locked by another run") from None
            raise
        saved_bytes = saved.read_bytes() if has_plan else None
        authority = None
        already_prepared = ("paid_plan" in _tables(db)
                            and db.execute("SELECT 1 FROM paid_plan LIMIT 1").fetchone() is not None)
        if saved_bytes is not None:
            saved_id = sha256(saved_bytes).hexdigest()
            if mode == "live" and saved_id != plan_sha256:
                raise StageError("saved plan SHA-256 differs from approval")
            stored = _bind_ledger(db, out, require_existing=True)
            receipt = json.loads(saved_bytes)
            if receipt.get("ledger_binding") != stored:
                raise StageError("saved plan does not match its original paid ledger identity")
            authority = stack.enter_context(_open_reservation_authority(reservation_state_dir, out, stored))
            if receipt.get("reservation_authority") != authority.binding:
                raise StageError("saved plan does not match its original reservation authority")
            _prepare_ledger(db, saved_id, require_prepared=True, authority=authority)
        db.commit()
        checkpoint = Checkpoint(db, identity)
        binding = _bind_ledger(db, out, require_existing=has_plan or mode == "live")
        if authority is None:
            authority = stack.enter_context(_open_reservation_authority(
                reservation_state_dir, out, binding, create=mode == "dry-run" and not already_prepared,
            ))
        groups, generation = _groups(selected, policy, lanes, backend, checkpoint)
        requests, links = _generation_requests(groups)
        plan = _plan(selection, generation, policy["base"], identity, requests, links)
        # The plan pins every request and its candidate/group association without embedding text.
        plan["candidate_assignment_sha256"] = fingerprint(sorted((list(k), v) for k, v in links.items()))
        plan["ledger_binding"] = binding
        plan["reservation_authority"] = authority.binding
        plan["schema_version"] = 3
        expected = (encode(plan) + "\n").encode("utf-8")
        if mode == "dry-run":
            _prepare_ledger(db, sha256(expected).hexdigest(), allow_replan=True, authority=authority)
            _start_ledger(db, sha256(expected).hexdigest(), requests, require_prepared=True, authority=authority)
            _write_json(out, "plan.json", plan)
            return plan
        if saved_bytes != expected:
            raise StageError("saved plan SHA-256 or exact reconstructed request plan differs")
        if plan["live_blockers"]:
            raise StageError("live preflight blocked: " + ", ".join(plan["live_blockers"]))
        guard = {"require_prepared": True, "cap_nanousd": judge.CAP_NANOUSD, "authority": authority}
        if submit is None:
            with judge.StandardResponses(os.environ.get("OPENAI_API_KEY")) as transport:
                results = _judge_all(db, plan_sha256, requests, transport.submit, **guard)
        else:
            results = _judge_all(db, plan_sha256, requests, submit, **guard)
        return _publish(out, groups, links, results, plan, plan_sha256, requests)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source", default="multi_eurlex")
    parser.add_argument("--lanes", nargs="+")
    parser.add_argument("--quotas", type=int, nargs=3, metavar=("SHORT", "MEDIUM", "LONG"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--pair-id", action="append", default=[])
    parser.add_argument("--argos-packages-dir", type=Path)
    parser.add_argument("--reservation-state-dir", type=Path,
                        help="Separately provisioned private host state, outside the artifact and Base trees")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select-only", action="store_true")
    mode.add_argument("--live-plan-sha256")
    args = parser.parse_args(argv)
    previous_umask = os.umask(0o077)
    try:
        chosen = "selection-only" if args.select_only else "live" if args.live_plan_sha256 else "dry-run"
        result = build(args.config, args.base_manifest, args.out_dir, source=args.source, lanes=args.lanes,
                       quotas=dict(zip(cohort.TIERS, args.quotas, strict=True)) if args.quotas else None,
                       seed=args.seed, pair_ids=args.pair_id, packages=args.argos_packages_dir,
                       mode=chosen, plan_sha256=args.live_plan_sha256, reservation_state_dir=args.reservation_state_dir)
        if chosen == "dry-run":
            print(encode({"plan_sha256": file_digest(args.out_dir / "plan.json"), "live_blockers": result["live_blockers"],
                          "unique_requests": len(result["unique_requests"]), "upper_usd": result["reserved_upper_usd"]}))
            return 2 if result["live_blockers"] else 0
        if chosen == "live":
            print(encode({"status": result["status"], "manifest_sha256": file_digest(args.out_dir / "manifest.json")}))
            return 2 if result["status"] != "complete" else 0
        print(encode({"complete": result["complete"], "shortfalls": result["shortfall_by_tier"]}))
        return 0 if result["complete"] else 2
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
        os.umask(previous_umask)


if __name__ == "__main__":
    raise SystemExit(main())
