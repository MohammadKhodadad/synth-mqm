import hashlib
import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from synth_mqm import pairwise_mqm as stage
from synth_mqm import pairwise_mqm_cohort as cohort
from synth_mqm import pairwise_mqm_judge as judge
from synth_mqm.pairwise_negatives import EVIDENCE, INTERNAL, StageError, encode, fingerprint
from synth_mqm.pairwise_rtt import file_digest

CONFIG = Path("configs/pairwise/pairwise-v1.json")
TEXT = (
    "The regional authority shall publish each decision within a period of fourteen working days. "
    "The responsible committee shall record each decision in the official register for later inspection. "
    "This regulation shall enter into force following its publication in the official journal. "
    "The competent national service shall retain all applications for seven years after receipt."
)


class ToyRtt:
    identity = {"provider": "test-only"}

    def status(self, lang):
        return "ready"

    def translate(self, source, target, text):
        return "Pivot phrase: " + text if target == "en" else (
            text.removeprefix("Pivot phrase: ").replace(" shall ", " must ")
        )


def row(tier, work, lang="de", *, source="multi_eurlex", target=TEXT, **changes):
    query = f"Comparison text with exact formatting.\n\nPublic article {work}.\t"
    query += (" contextual information" * {"short": 2, "medium": 260, "long": 520}[tier]) + "  "
    repo, revision, path = cohort.PUBLIC_SNAPSHOT
    item = {
        "source": source, "pair": f"en-{lang}", "tier": tier, "split": "train",
        "origin": "full_document" if tier == "long" else "excerpt", "merged": False, "alignment_evidence": EVIDENCE,
        "length": {"side": "en", "unit": "english_words", "count": len(query.split())},
        "sides": [{"language": lang, "role": "official_version", "text": target},
                  {"language": "en", "role": "official_version", "text": query}],
        "provenance": {"repo": repo, "revision": revision, "path": path,
                       "raw_location": {"member": "train.jsonl"},
                       "work_fingerprint": fingerprint((source, work)),
                       "source_detail": {"coordinate": "raw_line", "celex_id": work},
                       "constituents": [{"key": 0 if tier == "long" else 1}]},
    } | changes
    item["id"] = fingerprint(([source, item["pair"]], sorted((s["language"], s["text"]) for s in item["sides"])))
    return item


def prepare(tmp_path, monkeypatch, rows):
    (tmp_path / "reservation-state").mkdir(mode=0o700)
    base = tmp_path / "base"
    base.mkdir()
    payload = "".join(encode(item) + "\n" for item in rows).encode()
    digest = hashlib.sha256(payload).hexdigest()
    pairs = base / f"pairs-{digest}.jsonl"
    pairs.write_bytes(payload)
    manifest = base / "manifest.json"
    output = {"file": pairs.name, "sha256": digest, "rows": len(rows), "bytes": len(payload)}
    manifest.write_bytes(encode({
        "stage": "clean_merge", "schema_version": 2, "release_status": INTERNAL, "output": output,
    }).encode())
    config = json.loads(CONFIG.read_bytes())
    config["pairwise_negatives"]["base"] = {key: output[key] for key in ("rows", "bytes")}
    config["pairwise_negatives"]["base"].update(manifest_sha256=file_digest(manifest), rows_sha256=digest)
    config_path = tmp_path / "config.json"
    config_path.write_text(encode(config), encoding="utf-8")
    monkeypatch.setattr(cohort, "APPROVED_BASE_MANIFEST", file_digest(manifest))
    return config_path, manifest, tmp_path / "out"


def build(config, base, out, **options):
    options.setdefault("reservation_state_dir", config.parent / "reservation-state")
    return stage.build(config, base, out, **options)


def pilot_rows():
    return [row(tier, f"{tier}-{index}", ("de", "es", "fr", "pt")[index % 4])
            for tier, quota in cohort.PILOT_QUOTAS.items() for index in range(quota)]


def response(errors=(), **changes):
    return {
        "model": judge.MODEL, "service_tier": "default", "status": "completed", "incomplete_details": None,
        "usage": {"input_tokens": 1000, "output_tokens": 200, "input_tokens_details": {"cached_tokens": 50}},
        "output": [{"type": "message", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": encode({"errors": list(errors)})}]}],
    } | changes


def error(typ, target="", occurrence=0, source="", source_occurrence=0, severity="major"):
    return {"type": typ, "severity": severity, "span_text": target, "target_occurrence": occurrence,
            "source_span_text": source, "source_occurrence": source_occurrence, "note": "Specific discrepancy."}


def read_groups(out, manifest):
    meta = manifest["artifact"]
    path = out / meta["file"]
    assert file_digest(path) == meta["sha256"] and path.stat().st_size == meta["bytes"]
    groups = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(groups) == meta["rows"]
    return groups


def test_exact_pilot_total_work_disjoint_and_role_blind(tmp_path, monkeypatch):
    rows = pilot_rows()
    rows += [row("short", "medium-0"), row("short", "tiny", target="Un."), row("short", "wrong", source="par3")]
    config, base, out = prepare(tmp_path, monkeypatch, rows)
    plan = build(config, base, out, backend=ToyRtt())
    assert plan["live_blockers"] == []
    assert plan["selection"]["selected_by_tier"] == {"short": 5, "medium": 10, "long": 15}
    selected = plan["selection"]["selected"]
    assert len({item["work_fingerprint"] for item in selected}) == 30
    assert all(item["origin"] == "excerpt" for item in selected if item["tier"] != "long")
    assert plan == build(config, base, out, backend=ToyRtt())
    expected = {item["sides"][1]["text"]: item for item in rows}
    calls = []

    def submit(body):
        assert body.keys() == judge.Request("en", "de", "", "").body().keys()
        assert body["instructions"] == judge.SYSTEM
        assert len(body["input"]) == 1 and len(body["input"][0]["content"]) == 2
        src, tgt = (part["text"] for part in body["input"][0]["content"])
        exact_source = src.removeprefix("Comparison source (en):\n")
        assert exact_source in expected
        item = expected[exact_source]
        lang = item["sides"][0]["language"]
        text = tgt.removeprefix(f"Candidate ({lang}):\n")
        assert tgt == f"Candidate ({lang}):\n{text}" and item["id"] not in encode(body)
        assert all(word not in encode(body) for word in ("celex_id", "work_fingerprint", "sentence_delete", "argos_rtt"))
        calls.append((exact_source, text))
        if text == TEXT or " must " in text:
            return response()
        duplicated = next((sentence for sentence in (p.rstrip(".") + "." for p in TEXT.split(". "))
                           if text.count(sentence) == 2), None)
        if duplicated:
            return response([error("accuracy/addition", duplicated, 2)])
        if len(text) < len(TEXT):
            return response([error("accuracy/omission", source="Public article", source_occurrence=1)])
        return response()

    plan_sha = file_digest(out / "plan.json")
    manifest = build(config, base, out, backend=ToyRtt(), mode="live", plan_sha256=plan_sha, submit=submit)
    assert manifest["status"] == "complete"
    assert manifest["training_ready_groups"] == 30
    assert len(calls) == plan["candidate_judgments"] == len(set(calls))
    assert sum(candidate == TEXT for _, candidate in calls) == 30
    assert manifest["comparison_outcomes"] == {"unchanged_lower_penalty": 60, "tie": 30}
    by_id = {item["id"]: item for item in rows}
    for group in read_groups(out, manifest):
        assert group["training_ready"] and group["group_status"] == "complete"
        assert group["source_side"] == by_id[group["pair_id"]]["sides"][1]
        assert group["candidates"][0]["text"] == TEXT
        assert {c["annotation"]["scores"]["words"] for c in group["candidates"]} == {group["length"]["count"]}
        assert all(c["label_status"] == stage.LABEL for c in group["candidates"])
        assert all(c["calibration"]["status"] == "synthetic_association_only" for c in group["comparisons"])


def test_rule_feasible_quota_and_exact_id_no_replacement(tmp_path, monkeypatch):
    tiny, viable = row("short", "tiny", target="Un."), row("short", "viable")
    config, base, out = prepare(tmp_path, monkeypatch, [tiny, viable, row("long", "other")])
    quotas = {"short": 1, "medium": 0, "long": 0}
    only = build(config, base, out, quotas=quotas, mode="selection-only")
    assert only["selected"][0]["pair_id"] == viable["id"]
    assert not (out / "mqm-checkpoint.sqlite").exists()
    shortfall = build(config, base, out, quotas=quotas | {"short": 2}, mode="selection-only")
    assert shortfall["shortfall_by_tier"]["short"] == 1 and not shortfall["complete"]
    assert shortfall["rule_screen"]["short"]["no_usable_rule"] == 1
    plan = build(config, base, out, quotas=quotas, pair_ids=[tiny["id"]], backend=ToyRtt())
    assert plan["selection"]["selected"][0]["pair_id"] == tiny["id"]
    assert plan["live_blockers"] == ["not_exact_pilot_quotas", "selected_pair_without_usable_negative"]
    assert plan["generation"]["pairs_without_negative"] == [tiny["id"]]


def test_matching_reassigns_occupied_work_if_needed(monkeypatch):
    monkeypatch.setattr(cohort, "_any_rule", lambda *_: True)
    monkeypatch.setattr(cohort, "fingerprint", lambda fields: fields[1])
    eligible = {
        "short": [{"work_fingerprint": w, "pair_id": f"s-{w}"} for w in "ab"],
        "medium": [{"work_fingerprint": w, "pair_id": f"m-{w}"} for w in "ac"],
        "long": [{"work_fingerprint": w, "pair_id": f"l-{w}"} for w in "ac"],
    }
    selected, _ = cohort._match(eligible, dict.fromkeys(cohort.TIERS, 1), seed=8)
    assert [item["work_fingerprint"] for item in selected] == ["b", "c", "a"]


def test_full_budget_and_scope_rejection_no_submission(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    monkeypatch.setattr(judge, "CAP_NANOUSD", 5_000_000)
    plan = build(config, base, out, backend=ToyRtt())
    assert all(r["reserve_nanousd"] < judge.CAP_NANOUSD for r in plan["unique_requests"])
    assert not plan["budget_ok"] and "whole_set_exceeds_budget" in plan["live_blockers"]
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": file_digest(out / "plan.json"),
            "submit": lambda _: pytest.fail("must reject before submission")}
    with pytest.raises(StageError, match="whole_set_exceeds_budget"):
        build(config, base, out, **live)
    monkeypatch.setattr(cohort, "APPROVED_BASE_MANIFEST", "0" * 64)
    with pytest.raises(StageError, match="approved public MultiEURLEX"):
        build(config, base, out, **live)
    assert judge.Request("en", "de", "é" * 150_000, "target").estimate()["reserve_nanousd"] is None


def test_custom_offline_quota_is_not_live_authorization(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, [row("short", "x")])
    quotas = {"short": 1, "medium": 0, "long": 0}
    plan = build(config, base, out, quotas=quotas, backend=ToyRtt())
    assert plan["selection"]["complete"]
    assert plan["live_blockers"] == ["not_exact_pilot_quotas"]
    with pytest.raises(StageError, match="exactly 5 short, 10 medium and 15 long"):
        build(config, base, out, quotas=quotas, backend=ToyRtt(), mode="live",
              plan_sha256=file_digest(out / "plan.json"), submit=lambda _: pytest.fail("must not submit"))


def test_dry_plan_sha_bound_to_one_ledger_and_output(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    plan = build(config, base, out, backend=ToyRtt())
    sha = file_digest(out / "plan.json")
    with closing(sqlite3.connect(out / stage.CHECKPOINT_FILE)) as db:
        assert db.execute("SELECT id FROM paid_plan").fetchall() == [(sha,)]
        assert db.execute("SELECT key FROM judgments").fetchall() == []
        assert stage._bind_ledger(db, out, require_existing=True) == plan["ledger_binding"]
    other = tmp_path / "other"
    alternate = build(config, base, other, backend=ToyRtt())
    assert alternate["unique_requests"] == plan["unique_requests"]
    assert alternate["ledger_binding"] != plan["ledger_binding"]
    assert file_digest(other / "plan.json") != sha
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": sha,
            "submit": lambda _: pytest.fail("must not submit")}
    with pytest.raises(StageError, match="SHA-256 differs"):
        build(config, base, other, **live)
    with pytest.raises(StageError, match="output location"):
        build(config, base, copy, **live)


@pytest.mark.parametrize("damage", ["empty", "clone", "missing_table", "missing_uuid", "wrong_plan"])
def test_replaced_or_incomplete_paid_checkpoint_rejected(tmp_path, monkeypatch, damage):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    build(config, base, out, backend=ToyRtt())
    path = out / stage.CHECKPOINT_FILE
    if damage in {"empty", "clone"}:
        replacement = out / "replacement.db"
        if damage == "empty":
            replacement.touch(mode=0o600)
        else:
            shutil.copy2(path, replacement)
        replacement.replace(path)
    else:
        with closing(sqlite3.connect(path)) as db, db:
            if damage == "missing_table":
                db.execute("DROP TABLE judgments")
            elif damage == "missing_uuid":
                db.execute("DROP TABLE paid_binding")
            else:
                db.execute("DELETE FROM paid_plan")
    with pytest.raises(StageError, match="missing|differs|prepared plan"):
        build(config, base, out, backend=ToyRtt(), mode="live", plan_sha256=file_digest(out / "plan.json"),
              submit=lambda _: pytest.fail("must not submit"))


def test_parallel_live_rejects_second_process_before_submission(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    build(config, base, out, backend=ToyRtt())
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": file_digest(out / "plan.json")}
    entered, release = Event(), Event()

    def submit(_):
        entered.set()
        release.wait(timeout=15)
        raise KeyboardInterrupt

    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(build, config, base, out, submit=submit, **live)
        try:
            assert entered.wait(timeout=15)
            with pytest.raises(StageError, match="locked by another run"):
                build(config, base, out, submit=lambda _: pytest.fail("must not submit"), **live)
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt):
            first.result(timeout=15)
    with closing(sqlite3.connect(out / stage.CHECKPOINT_FILE)) as db:
        assert db.execute("SELECT COUNT(*) FROM judgments").fetchone() == (1,)


@pytest.mark.parametrize("restored", ["local", "authority"])
def test_same_inode_restore_cannot_reauthorize_paid_request(tmp_path, monkeypatch, restored):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    plan = build(config, base, out, backend=ToyRtt())
    plan_sha = file_digest(out / "plan.json")
    local = out / stage.CHECKPOINT_FILE
    auth, = (tmp_path / "reservation-state").glob("*.sqlite")
    restored_path = local if restored == "local" else auth
    inode, before = restored_path.stat().st_ino, restored_path.read_bytes()
    calls = []

    def submit(body):
        calls.append(fingerprint(body))
        raise KeyboardInterrupt

    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": plan_sha}
    with pytest.raises(KeyboardInterrupt):
        build(config, base, out, submit=submit, **live)
    with closing(sqlite3.connect(auth)) as db:
        assert db.execute("SELECT request_sha, amount FROM reservations").fetchall() == [
            (calls[0], plan["unique_requests"][0]["reserve_nanousd"]),
        ]
    assert TEXT.encode() not in auth.read_bytes()
    restored_path.write_bytes(before)
    assert restored_path.stat().st_ino == inode and file_digest(out / "plan.json") == plan_sha
    with pytest.raises(StageError, match="authority and local checkpoint disagree"):
        build(config, base, out, submit=lambda _: pytest.fail("must not resubmit"), **live)


@pytest.mark.parametrize("change", [
    {"service_tier": "priority"},
    {"model": "unexpected-model"},
    {"usage": {"input_tokens": 1000, "output_tokens": judge.MAX_OUTPUT + 1}},
])
@pytest.mark.parametrize("restored", ["local", "authority"])
def test_same_inode_rollback_to_pending_cannot_clear_provider_halt(tmp_path, monkeypatch, change, restored):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    build(config, base, out, backend=ToyRtt())
    auth, = (tmp_path / "reservation-state").glob("*.sqlite")
    path = (out / stage.CHECKPOINT_FILE) if restored == "local" else auth
    identity = path.stat().st_ino
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": file_digest(out / "plan.json")}
    snapshots = []

    def submit(_):
        snapshots.append(path.read_bytes())
        return response(**change)

    result = build(config, base, out, submit=submit, **live)
    assert len(snapshots) == 1 and result["candidate_statuses"]["guard_violation"] == 1
    assert build(config, base, out, submit=lambda _: pytest.fail("durable halt"), **live) == result
    with closing(sqlite3.connect(auth)) as db:
        status, digest = db.execute("SELECT status, outcome_sha FROM reservations").fetchone()
        assert status == "guard_violation" and len(digest) == 64
    path.write_bytes(snapshots[0])
    assert path.stat().st_ino == identity and file_digest(out / "plan.json") == live["plan_sha256"]
    with pytest.raises(StageError, match="authority and local checkpoint disagree on reservations or outcomes"):
        build(config, base, out, submit=lambda _: pytest.fail("must not send another paid request"), **live)


@pytest.mark.parametrize("damage", ["missing", "empty_replacement", "backup_replacement"])
def test_authority_must_not_be_recreated_or_replaced(tmp_path, monkeypatch, damage):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    build(config, base, out, backend=ToyRtt())
    auth, = (tmp_path / "reservation-state").glob("*.sqlite")
    if damage == "missing":
        auth.unlink()
    else:
        replacement = auth.with_name("replacement.sqlite")
        if damage == "empty_replacement":
            replacement.touch(mode=0o600)
        else:
            shutil.copy2(auth, replacement)
        replacement.replace(auth)
    for options in ({}, {"mode": "live", "plan_sha256": file_digest(out / "plan.json")}):
        with pytest.raises(StageError, match="reservation authority"):
            build(config, base, out, backend=ToyRtt(), submit=lambda _: pytest.fail("must not submit"), **options)
    if damage == "missing":
        assert not auth.exists()


def test_authority_commit_precedes_local_mirror_and_network(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    build(config, base, out, backend=ToyRtt())
    with closing(sqlite3.connect(out / stage.CHECKPOINT_FILE)) as db, db:
        db.execute("CREATE TRIGGER broken_mirror BEFORE INSERT ON judgments "
                   "BEGIN SELECT RAISE(ABORT, 'mirror unavailable'); END")
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": file_digest(out / "plan.json"),
            "submit": lambda _: pytest.fail("must not submit before both commits")}
    with pytest.raises(sqlite3.IntegrityError, match="mirror unavailable"):
        build(config, base, out, **live)
    auth, = (tmp_path / "reservation-state").glob("*.sqlite")
    with closing(sqlite3.connect(auth)) as db:
        assert db.execute("SELECT COUNT(*) FROM reservations").fetchone() == (1,)
    with closing(sqlite3.connect(out / stage.CHECKPOINT_FILE)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM judgments").fetchone() == (0,)
        db.execute("DROP TRIGGER broken_mirror")
    with pytest.raises(StageError, match="authority and local checkpoint disagree"):
        build(config, base, out, **live)


def test_outcome_commit_precedes_local_result_and_mismatch_blocks_resume(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    build(config, base, out, backend=ToyRtt())
    path = out / stage.CHECKPOINT_FILE
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TRIGGER broken_outcome_mirror BEFORE UPDATE OF result ON judgments "
                   "BEGIN SELECT RAISE(ABORT, 'outcome mirror unavailable'); END")
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": file_digest(out / "plan.json")}
    calls = []

    def submit(body):
        calls.append(fingerprint(body))
        return response()

    with pytest.raises(sqlite3.IntegrityError, match="outcome mirror unavailable"):
        build(config, base, out, submit=submit, **live)
    auth, = (tmp_path / "reservation-state").glob("*.sqlite")
    with closing(sqlite3.connect(auth)) as db:
        assert db.execute("SELECT request_sha, status FROM reservations").fetchall() == [(calls[0], "scored")]
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT key, result FROM judgments").fetchall() == [(calls[0], None)]
        db.execute("DROP TRIGGER broken_outcome_mirror")
    with pytest.raises(StageError, match="authority and local checkpoint disagree on reservations or outcomes"):
        build(config, base, out, submit=lambda _: pytest.fail("must not resubmit"), **live)


def test_external_authority_serializes_reservations_at_exact_cap(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    plan = build(config, base, out, backend=ToyRtt())
    plan_sha = file_digest(out / "plan.json")
    first, second = plan["unique_requests"][:2]
    cap = first["reserve_nanousd"]
    key = first["request_sha256"]
    state = tmp_path / "reservation-state"
    with stage._open_reservation_authority(state, out, plan["ledger_binding"]) as authority:
        authority.reserve(plan_sha, key, cap, cap)
        with pytest.raises(StageError, match="already reserved"):
            authority.reserve(plan_sha, key, cap, cap)
        with pytest.raises(StageError, match="halted by an unresolved"):
            authority.reserve(plan_sha, second["request_sha256"], second["reserve_nanousd"], cap)
        authority.record_outcome(plan_sha, key, "scored", fingerprint({"test": "outcome"}))
        with pytest.raises(StageError, match="exceed the paid spending cap"):
            authority.reserve(plan_sha, second["request_sha256"], second["reserve_nanousd"], cap)
    with stage._open_reservation_authority(state, out, plan["ledger_binding"]) as authority:
        assert authority.reservations(plan_sha) == {key: cap}


@pytest.mark.parametrize("stop", ["interrupted", "timeout", "no_usage", "nonterminal"])
def test_unresolved_reservation_halts_all_future_submissions(tmp_path, monkeypatch, stop):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    plan = build(config, base, out, backend=ToyRtt())
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": file_digest(out / "plan.json")}
    calls = []

    def submit(body):
        calls.append(fingerprint(body))
        if stop == "interrupted":
            raise KeyboardInterrupt
        if stop == "timeout":
            raise TimeoutError("private provider error")
        if stop == "no_usage":
            return response(usage=None)
        return response(status="in_progress")

    if stop == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            build(config, base, out, submit=submit, **live)
    else:
        build(config, base, out, submit=submit, **live)
    auth, = (tmp_path / "reservation-state").glob("*.sqlite")
    amount = plan["unique_requests"][0]["reserve_nanousd"]
    with closing(sqlite3.connect(auth)) as db:
        assert db.execute("SELECT request_sha, amount, status FROM reservations").fetchall() == [
            (calls[0], amount, "pending" if stop == "interrupted" else "ambiguous"),
        ]
    final = build(config, base, out, submit=lambda _: pytest.fail("unresolved halt must survive restart"), **live)
    assert final["candidate_statuses"] == {"ambiguous": 1, "unscored": plan["candidate_judgments"] - 1}
    assert final["status"] == "incomplete"
    assert final["group_statuses"] == {"incomplete": 30} and final["training_ready_groups"] == 0
    for group in read_groups(out, final):
        assert group["group_status"] == "incomplete" and not group["training_ready"]
        assert group["label_status"] == "incomplete_not_for_training"
        assert all(comp["preference"] is None for comp in group["comparisons"])
    assert final["reserved_usd"] == judge.usd(amount) and len(calls) == 1
    with closing(sqlite3.connect(out / stage.CHECKPOINT_FILE)) as db:
        assert db.execute("SELECT attempts, reserved FROM paid_binding").fetchall() == [(1, amount)]


def test_ordinary_resume_continues_only_after_both_outcome_commits(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    plan = build(config, base, out, backend=ToyRtt())
    live = {"backend": ToyRtt(), "mode": "live", "plan_sha256": file_digest(out / "plan.json")}
    calls = []

    def submit(body):
        calls.append(fingerprint(body))
        # A proven Standard terminal response can be unscored and still not block the budget ledger.
        return response(status="incomplete") if len(calls) == 1 else response()

    with stage._open_reservation_authority(tmp_path / "reservation-state", out, plan["ledger_binding"]) as authority:
        authority_type = type(authority)
    reserve = authority_type.reserve

    def stop_before_next_reservation(authority, *args):
        if calls:
            raise KeyboardInterrupt
        return reserve(authority, *args)

    with monkeypatch.context() as patch:
        patch.setattr(authority_type, "reserve", stop_before_next_reservation)
        with pytest.raises(KeyboardInterrupt):
            build(config, base, out, submit=submit, **live)
    with closing(sqlite3.connect(out / stage.CHECKPOINT_FILE)) as local:
        mirror = local.execute("SELECT digest FROM judgments WHERE key=?", (calls[0],)).fetchone()[0]
    with stage._open_reservation_authority(tmp_path / "reservation-state", out, plan["ledger_binding"]) as authority:
        assert authority.snapshot(live["plan_sha256"])[calls[0]][1:] == ("incomplete", mirror)
    final = build(config, base, out, submit=submit, **live)
    assert final["candidate_statuses"] == {"incomplete": 1, "scored": plan["candidate_judgments"] - 1}
    assert final["reserved_usd"] == plan["reserved_upper_usd"]
    assert len(calls) == len(set(calls)) == plan["candidate_judgments"]
    assert build(config, base, out, submit=lambda _: pytest.fail("do not resubmit"), **live) == final
    with closing(sqlite3.connect(out / stage.CHECKPOINT_FILE)) as db, db:
        db.execute("DELETE FROM judgments WHERE key=?", (calls[0],))
    with pytest.raises(StageError, match="reservation totals"):
        build(config, base, out, submit=lambda _: pytest.fail("must not submit"), **live)
    (out / "mqm-checkpoint.sqlite").unlink()
    with pytest.raises(StageError, match="restore it"):
        build(config, base, out, backend=ToyRtt())


def test_grounding_and_invalid_provider_responses_never_score_zero():
    req = judge.Request("en", "de", "The competent body shall publish.", "Amt Amt")
    bound = req.estimate()
    assert bound["reserve_nanousd"] == bound["input_tokens_upper"] * 125 + bound["output_tokens_upper"] * 500
    valid = error("accuracy/addition", "Amt", 2)
    score = judge.parse_response(response([valid]), req, bound, 5)
    assert score["errors"][0]["target_span"] == [4, 7]
    assert score["scores"]["penalty_total"] == 5 and score["scores"]["penalty_per_1k_words"] == 1000
    assert score["usage"]["cost_basis"] == "observed_token_upper_bound"
    for errors in ([valid | {"target_occurrence": 3}], [valid | {"target_occurrence": True}],
                   [valid, valid | {"note": "Different words."}], [error("accuracy/omission")],
                   [error("accuracy/mistranslation", "Amt", 1)],
                   [error("accuracy/omission", source="body would", source_occurrence=1)]):
        actual = judge.parse_response(response(errors), req, bound, 5)
        assert actual["status"] == "invalid" and "scores" not in actual
    omission = error("accuracy/omission", source="shall publish", source_occurrence=1)
    assert judge.parse_response(response([omission]), req, bound, 5)["errors"][0]["source_span"] == [19, 32]
    for raw, status in [(response(status="incomplete"), "incomplete"), (response(status="failed"), "failed"),
                        (response(service_tier="priority"), "guard_violation"),
                        (response(usage={"input_tokens": 10**6, "output_tokens": 0}), "guard_violation")]:
        actual = judge.parse_response(raw, req, bound, 5)
        assert actual["status"] == status and "scores" not in actual
    raw = response()
    raw["output"][0]["content"][0]["text"] = '{"errors":[],"errors":[]}'
    assert judge.parse_response(raw, req, bound, 5)["status"] == "invalid"
    raw["output"][0]["content"] = [{"type": "refusal", "refusal": "Unable to comply."}]
    refuse = judge.parse_response(raw, req, bound, 5)
    assert refuse["status"] == "refused" and "scores" not in refuse


def test_reversal_is_retained_without_preference(tmp_path, monkeypatch):
    config, base, out = prepare(tmp_path, monkeypatch, pilot_rows())
    build(config, base, out, backend=ToyRtt())

    def submit(body):
        candidate = body["input"][0]["content"][1]["text"].split("\n", 1)[1]
        return response([error("fluency/grammar", "regional authority", 1)]) if candidate == TEXT else response()

    manifest = build(config, base, out, backend=ToyRtt(), mode="live", submit=submit,
                     plan_sha256=file_digest(out / "plan.json"))
    assert manifest["comparison_outcomes"] == {"reversal": 90}
    for group in read_groups(out, manifest):
        assert all(c["relation"] == "reversal" and c["preference"] is None for c in group["comparisons"])


def test_training_row_does_not_promote_scored_negatives_if_positive_missing():
    groups = {"pair_id": "pair", "candidates": [
        {"candidate_id": "a", "role": "synthetic_candidate", "method": "num_swap"},
        {"candidate_id": "b", "role": "synthetic_candidate", "method": "num_swap"},
    ]}
    links = {("pair", key): key for key in ("a", "b")}
    results = {"a": {"status": "scored", "scores": {"penalty_total": 0}},
               "b": {"status": "scored", "scores": {"penalty_total": 5}}}
    record = stage._training_row(groups, links, results)
    assert record["group_status"] == "incomplete" and not record["training_ready"]
    assert len(record["comparisons"]) == 2 and all(c["preference"] is None for c in record["comparisons"])


def test_offline_source_lanes_and_verified_rows(tmp_path, monkeypatch):
    offline = row("short", "page", "ja", source="dochplt")
    config, base, out = prepare(tmp_path, monkeypatch, [offline, row("short", "act")])
    options = {"quotas": {"short": 1, "medium": 0, "long": 0}, "lanes": ["ja"], "source": "dochplt"}
    selection = build(config, base, out, mode="selection-only", **options)
    assert [pair["pair_id"] for pair in selection["selected"]] == [offline["id"]]
    plan = build(config, base, out, backend=ToyRtt(), **options)
    assert plan["live_blockers"] == ["not_exact_pilot_quotas", "not_approved_for_live_disclosure"]
    pairs, = base.parent.glob("pairs-*.jsonl")
    pairs.write_bytes(pairs.read_bytes().replace(b"exact formatting", b"other formatting", 1))
    with pytest.raises(StageError, match="fixed sides|pinned SHA-256"):
        build(config, base, out, mode="selection-only", **options)


def test_transport_is_official_one_shot_and_no_store(monkeypatch):
    import requests

    connections = []
    adapters = []

    class FakeSession:
        trust_env = True
        headers = {}

        def mount(self, prefix, adapter):
            adapters.append((prefix, adapter.max_retries.total))

        def post(self, url, *, data, timeout, allow_redirects):
            connections.append((url, json.loads(data), timeout, allow_redirects, self.trust_env))
            return self

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        status_code = 429

    monkeypatch.setattr(requests, "Session", FakeSession)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("HTTPS_PROXY", "https://example.invalid")
    body = judge.Request("en", "de", "one", "two").body()
    with judge.StandardResponses("invented-test-key") as transport, pytest.raises(StageError, match="non-success"):
        transport.submit(body)
    assert adapters == [("https://", 0)]
    assert connections == [(judge.ENDPOINT, body, (15, 240), False, False)]
    assert body["store"] is False and body["service_tier"] == "default" and body["truncation"] == "disabled"
