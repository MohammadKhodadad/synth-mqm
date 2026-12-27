import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unicodedata import decimal

import pytest

from synth_mqm import pairwise_final_pool as pool
from synth_mqm import pairwise_rtt
from synth_mqm.pairwise_final_base import normalize
from synth_mqm.pairwise_final_bundles import SEPARATOR, check_bundle_edit, short_pairs
from synth_mqm.pairwise_final_triplets import _rows as synthetic_rows
from synth_mqm.pairwise_negatives import StageError, _canonical_text, _check_edits
from synth_mqm.pairwise_rtt import file_digest

TEXT = (
    "The regional authority shall publish each decision within 14 working days, "
    "because national agencies must then verify the resulting documentation.\n"
    "The responsible committee shall record each decision in the official register for later inspection. "
    "This regulation shall enter into force following its publication in the official journal. "
    "The competent national service shall retain all applications for seven years after receipt. "
    "The secretariat shall immediately notify the supervisory officers of every significant change. "
    "The governing assembly shall review the procedural requirements every autumn before the elections. "
    "The appointed inspector shall produce a written statement after interviewing the relevant witnesses. "
    "The administrative office shall independently evaluate the documentation submitted with the initial application."
)


def _pair(pair_id, text=TEXT, source="Private fixed source — preserve trailing space. "):
    return {
        "pair_id": pair_id, "pair": "en-fr", "split": "train", "tier": "short", "work_fingerprint": pair_id,
        "source_side": {"language": "en", "text": source},
        "positive_side": {"language": "fr", "text": text},
        "provenance": {"source_detail": {"field": "unchanged"}},
    }


def _rows(out, manifest):
    artifact = manifest["artifacts"]["grouped"]
    path = out / artifact["file"]
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows) == artifact["rows"]
    assert path.stat().st_size == artifact["bytes"]
    assert file_digest(path) == artifact["sha256"]
    return rows


class _Clock:
    now = 0

    def __call__(self):
        return self.now


class _ToyArgos:
    identity = {"provider": "test-only", "pivot": "en", "identity": "v1"}

    def __init__(self, clock):
        self.clock = clock
        self.calls = []

    def status(self, lang):
        assert lang == "fr"
        return "ready"

    def translate(self, source, target, text):
        assert (source, target) in {("fr", "en"), ("en", "fr")}
        self.calls.append((source, target))
        self.clock.now += pool.NSEC // 4
        if target == "en":
            return "Pivot phrase: " + text
        return text.removeprefix("Pivot phrase: ").replace(" shall ", " will unconditionally ")


def test_rules_replay_and_preserve_frozen_groups(tmp_path, capsys):
    pairs = [_pair("first"), _pair("short", "Few eligible words.")]
    policy = pool.PoolPolicy(seed=107)
    manifest = pool.build_pool(pairs, tmp_path, policy=policy)
    assert manifest["status"] == "complete_with_shortfalls"
    groups = _rows(tmp_path, manifest)
    assert 10 <= len(groups[0]["negatives"]) <= 12
    assert not groups[1]["negatives"]
    assert manifest["counts"]["pairs_without_candidates"] == 1
    assert manifest["counts"]["by_method"]["argos_rtt:light"]["reason:missing_offline_backend"] == 2
    assert manifest["counts"]["by_method"]["sentence_truncate"]["generated"] == 1
    for fixed, group in zip(pairs, groups, strict=True):
        assert {key: group[key] for key in fixed} == fixed
        base = fixed["positive_side"]["text"]
        seen = {_canonical_text(base), _canonical_text(fixed["source_side"]["text"])}
        for negative in group["negatives"]:
            assert negative["text"] and _canonical_text(negative["text"]) not in seen
            seen.add(_canonical_text(negative["text"]))
            assert negative["label_status"] == "pending_audit" and not negative["preference_eligible"]
            _check_edits(base, negative)
            edit, = negative["edits"]
            evidence = negative["rule_evidence"]
            assert max(edit["end"] - edit["start"], len(edit["replacement"])) < len(base) // 2
            assert negative["text"][evidence["span_start"]:evidence["span_end"]] == evidence["span_text"]
    baseline = pool.baseline_rule_candidates(pairs[0], policy.seed)
    assert len(baseline) == 2 and groups[0]["negatives"][:2] == baseline
    assert pool.build_pool(pairs, tmp_path, policy=policy)["artifacts"] == manifest["artifacts"]
    assert "Private fixed source" not in capsys.readouterr().out


def test_bundle_rules_and_rtt_replay_in_one_passage_with_exact_eval_alignment(tmp_path):
    with short_pairs(tmp_path, max_per_source=2000) as candidates:
        for i in range(3):
            candidates.add({
                "id": f"pair-{i}", "pair": "en-fr", "source": "scielo", "split": "train",
                "tier": "short", "origin": "excerpt", "merged": False, "alignment_evidence": "fixture",
                "length": {"side": "en", "unit": "english_words", "count": 400},
                "provenance": {"work_fingerprint": None},
                "sides": [{"language": "en", "role": "released_side", "text": f"Unique{i}" + " word" * 399},
                          {"language": "fr", "role": "released_side", "text": f"Acte {i}. " + TEXT}],
            })
        pair = normalize(next(candidates.bundles()))
    clock = _Clock()
    backend = _ToyArgos(clock)
    policy = pool.PoolPolicy(seed=107, rtt_budget_seconds=30, rtt_lease_seconds=10)
    manifest = pool.build_pool([pair], tmp_path, policy=policy, backend=backend, clock=clock)
    group, = _rows(tmp_path, manifest)
    assert {"roundtrip", "omission", "repetition"} <= {n["family"] for n in group["negatives"]}
    fixed = pair["positive_side"]["text"]
    for negative in group["negatives"]:
        member, = [m for m in pair["provenance"]["members"] if m["id"] == negative["bundle_member_id"]]
        start, end = member["output_char_spans"][1]
        assert all(start <= edit["start"] <= edit["end"] <= end for edit in negative["edits"])
        assert negative["text"].startswith(fixed[:start]) and negative["text"].endswith(fixed[end:])
        assert negative["text"].count(SEPARATOR) == 2
        _check_edits(fixed, negative)
    triplets = list(synthetic_rows(tmp_path / manifest["artifacts"]["grouped"]["file"]))
    assert triplets and all(row["positive"]["text"] == fixed and row["source"] == pair["source_side"]
                            and row["rights_status"] == "unverified_for_export" for row in triplets)
    for triplet in triplets:
        negative = triplet["negative"]
        evidence = negative["rule_evidence"]
        assert negative["text"][evidence["span_start"]:evidence["span_end"]] == evidence["span_text"]
    rtt = next(n for n in group["negatives"] if n["family"] == "roundtrip")
    first, second, _ = pair["provenance"]["members"]
    stop, next_start = first["output_char_spans"][1][1], second["output_char_spans"][1][0]
    tampered = rtt | {"bundle_member_id": first["id"], "text": fixed[:stop] + fixed[next_start:],
                      "edits": [{"start": stop, "end": next_start, "replacement": ""}]}
    with pytest.raises(StageError, match="cross a member boundary"):
        check_bundle_edit(pair, tampered)
    assert pool.build_pool([pair], tmp_path, policy=policy, backend=backend, clock=clock) == manifest


def test_source_dedup_and_checkpoint_rejects_changed_frozen_input(tmp_path):
    pair = _pair("first")
    baseline = pool.baseline_rule_candidates(pair, 107)[0]
    pair["source_side"]["text"] = f"  {baseline['text'].upper().replace(' ', '  ')} "
    policy = pool.PoolPolicy(seed=107, rule_slots=(("sentence_delete", 1),), rule_attempts=1, strengths=())
    result = pool.build_pool([pair], tmp_path, policy=policy)
    group, = _rows(tmp_path, result)
    assert group["negatives"] == []
    receipt, = group["slot_results"]
    assert receipt["attempt_reasons"] == {"empty_unchanged_or_duplicate": 1}
    with pytest.raises(StageError, match="stale checkpoint"):
        pool.build_pool([pair | {"tier": "medium"}], tmp_path, policy=policy)
    with pytest.raises(StageError, match="stale checkpoint"):
        pool.build_pool([pair], tmp_path, policy=replace(policy, seed=108))


def test_rtt_preview_resume_strengths_refund_and_asset_pin(tmp_path):
    pairs = [_pair("first")]
    policy = pool.PoolPolicy(rtt_budget_seconds=30, rtt_lease_seconds=10)
    preview = pool.build_pool(pairs, tmp_path, policy=policy)
    assert len(_rows(tmp_path, preview)[0]["negatives"]) >= 10
    clock = _Clock()
    backend = _ToyArgos(clock)
    full = pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock)
    group, = _rows(tmp_path, full)
    rtt = [row for row in group["negatives"] if row["family"] == "roundtrip"]
    assert [row["strength"] for row in rtt] == ["light", "medium", "heavy"]
    assert [len(row["edits"]) for row in rtt] == [2, 3, 5]
    for row in rtt:
        _check_edits(TEXT, row)
    assert full["rtt"]["charged_ns"] == clock.now == 5 * pool.NSEC
    assert len(backend.calls) == 20
    assert pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock) == full
    assert len(backend.calls) == 20
    backend.identity = backend.identity | {"identity": "different"}
    with pytest.raises(StageError, match="pinned RTT runtime or assets changed"):
        pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock)


def test_crash_spends_reserved_time_and_cap_cannot_reset(tmp_path):
    class Crash(BaseException):
        pass

    class CrashingArgos(_ToyArgos):
        def translate(self, source, target, text):
            raise Crash

    pairs = [_pair("first"), _pair("second")]
    policy = pool.PoolPolicy(rtt_budget_seconds=3, rtt_lease_seconds=2)
    clock = _Clock()
    with pytest.raises(Crash):
        pool.build_pool(pairs, tmp_path, policy=policy, backend=CrashingArgos(clock), clock=clock)
    assert not (tmp_path / "manifest.json").exists()
    backend = _ToyArgos(clock)
    resumed = pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock)
    assert resumed["rtt"]["charged_ns"] == resumed["rtt"]["cap_ns"] == 3 * pool.NSEC
    assert resumed["rtt"]["interrupted_leases"] == 1
    groups = _rows(tmp_path, resumed)
    assert all(len(g["negatives"]) >= 10 for g in groups)
    receipts = [s for g in groups for s in g["slot_results"] if s["method"].startswith("argos_rtt:")]
    assert receipts[0]["reason"] == "rtt_variant_timeout"
    assert all(s["reason"] == "budget_exhausted" for s in receipts[1:])
    assert pool.build_pool(pairs, tmp_path, policy=policy) == resumed
    assert len(backend.calls) == 4
    (tmp_path / "checkpoint.sqlite").unlink()
    with pytest.raises(StageError, match="missing its budget checkpoint"):
        pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock)


def test_crash_consumes_the_last_slot_attempt_without_a_candidate(tmp_path):
    class Crash(BaseException):
        pass

    class CrashingArgos(_ToyArgos):
        def translate(self, source, target, text):
            raise Crash

    policy = pool.PoolPolicy(strengths=("light",), rtt_budget_seconds=10, rtt_lease_seconds=2, rtt_max_attempts=1)
    pairs = [_pair("first")]
    clock = _Clock()
    with pytest.raises(Crash):
        pool.build_pool(pairs, tmp_path, policy=policy, backend=CrashingArgos(clock), clock=clock)
    with closing(sqlite3.connect(tmp_path / "checkpoint.sqlite")) as db:
        assert db.execute("SELECT charged_ns, reserved_ns FROM rtt_budget").fetchone() == (2 * pool.NSEC,) * 2
        payload, = db.execute("SELECT payload FROM variants WHERE slot='argos_rtt:light'").fetchone()
        assert json.loads(payload) == {"attempts": 1, "reason": "rtt_attempt_interrupted", "status": "no_candidate"}
    backend = _ToyArgos(clock)
    result = pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock)
    assert backend.calls == []
    assert result["rtt"]["charged_ns"] == 2 * pool.NSEC < result["rtt"]["cap_ns"]
    assert result["rtt"]["interrupted_leases"] == 1
    group, = _rows(tmp_path, result)
    slot = group["slot_results"][-1]
    assert (slot["status"], slot["reason"], slot["attempts"]) == (
        "no_candidate", "rtt_attempts_exhausted_after_interruption", 1,
    )
    assert not any(row["family"] == "roundtrip" for row in group["negatives"])
    assert pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock) == result


def test_graceful_interruption_publishes_pending_and_resumes(tmp_path):
    pairs = [_pair("first")]
    policy = pool.PoolPolicy(strengths=("light",), rtt_budget_seconds=10)
    clock = _Clock()
    backend = _ToyArgos(clock)
    partial = pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock,
                              should_stop=lambda: bool(backend.calls))
    assert partial["status"] == "interrupted"
    assert partial["rtt"]["charged_ns"] == pool.NSEC // 4
    assert partial["rtt"]["interrupted_leases"] == 1
    group, = _rows(tmp_path, partial)
    assert group["slot_results"][-1] == {
        "slot": "argos_rtt:light", "method": "argos_rtt:light", "reason": "rtt_attempt_interrupted",
        "status": "pending", "attempts": 1,
    }
    resumed = pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock)
    assert resumed["rtt"]["charged_ns"] == 5 * pool.NSEC // 4
    assert _rows(tmp_path, resumed)[0]["slot_results"][-1]["status"] == "generated"


def test_rtt_budget_prioritizes_light_coverage_over_heavy(tmp_path):
    pairs = [_pair("first"), _pair("second")]
    policy = pool.PoolPolicy(rtt_budget_seconds=3)
    clock = _Clock()
    manifest = pool.build_pool(pairs, tmp_path, policy=policy, backend=_ToyArgos(clock), clock=clock)
    groups = _rows(tmp_path, manifest)
    for group in groups:
        assert [n["strength"] for n in group["negatives"] if n["family"] == "roundtrip"] == ["light"]
    assert [g["slot_results"][-2]["reason"] for g in groups] == ["rtt_variant_timeout", "budget_exhausted"]
    assert all(g["slot_results"][-1]["reason"] == "budget_exhausted" for g in groups)


def test_streamed_bilingual_pairs_keep_splits_and_record_unsupported_lanes(tmp_path):
    def oriented(source, target, split):
        pair = _pair(f"{source}-{target}")
        pair["source_side"]["language"] = source
        pair["positive_side"]["language"] = target
        return pair | {"pair": f"{target}-{source}", "split": split, "work_fingerprint": None}

    pairs = [
        oriented("es", "fr", "train"), oriented("de", "en", "test"),
        oriented("ar", "uk", "validation"), oriented("pt", "de", "train"),
    ]

    class FrozenRows:
        def __len__(self):
            return len(pairs)

        def __iter__(self):
            yield from pairs

    class PartlyInstalled(_ToyArgos):
        def status(self, lang):
            assert lang in {"fr", "de"}
            return "ready" if lang == "fr" else "missing_direct_pack"

    policy = pool.PoolPolicy(rule_slots=(("sentence_duplicate", 1),), strengths=("light",))
    clock = _Clock()
    backend = PartlyInstalled(clock)
    manifest = pool.build_pool(FrozenRows(), tmp_path, policy=policy, backend=backend, clock=clock)
    groups = _rows(tmp_path, manifest)
    assert [g["slot_results"][-1].get("reason") for g in groups] == [
        None, "english_target_cannot_relay", "no_pinned_splitter", "missing_direct_pack",
    ]
    for fixed, group in zip(pairs, groups, strict=True):
        assert {key: group[key] for key in fixed} == fixed
        assert group["slot_results"][0]["status"] == "generated"
    assert manifest["counts"]["by_lane"]["en-de"]["rtt:unsupported"] == 1
    assert manifest["rtt"]["charged_ns"] == pool.NSEC
    assert len(backend.calls) == 4


@pytest.mark.parametrize(("space", "mark"), [("\u202f", ";"), ("\u00a0", ":"), ("\u2009", ":")])
def test_french_truncation_replays_unicode_spacing(tmp_path, space, mark):
    text = (
        f"Le comité administratif examine toutes les demandes envoyées après la dernière réunion{space}{mark} "
        "car les autorités publiques doivent conserver les documents pendant plusieurs années."
    )
    policy = pool.PoolPolicy(rule_slots=(("sentence_truncate", 1),), strengths=())
    result = pool.build_pool([_pair("first", text)], tmp_path, policy=policy)
    group, = _rows(tmp_path, result)
    candidate, = group["negatives"]
    assert candidate["text"] == text.split(space)[0] + "."
    edit, = candidate["edits"]
    assert text[edit["start"]:edit["end"]].startswith(space + mark)
    _check_edits(text, candidate)


def test_numeric_rule_changes_decimal_value_not_digit_script():
    text = "The local agency shall keep ٤ recorded reports for the relevant authority."
    assert pool._render_rule(text, "num_swap", 13)["reason"] == "no_decimal_value_change"
    result = pool._render_rule(text, "num_swap", 0)
    edit, = result["edits"]
    digit = result["rule_evidence"]["span_text"]
    assert edit["replacement"] == digit and decimal(digit) != 4
    assert ord(digit) - decimal(digit) == ord("٠")
    _check_edits(text, result)


def test_changed_stream_row_cannot_write_stale_slots(tmp_path):
    pair = _pair("first")

    class DriftingRows:
        passes = 0

        def __len__(self):
            return 1

        def __iter__(self):
            self.passes += 1
            yield pair if self.passes == 1 else pair | {"positive_side": {"language": "fr", "text": "Changed."}}

    with pytest.raises(StageError, match="frozen cohort changed"):
        pool.build_pool(DriftingRows(), tmp_path)
    with closing(sqlite3.connect(tmp_path / "checkpoint.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM variants").fetchone() == (0,)
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("startup", ["ready", "timeout", "crash"])
def test_startup_reserves_before_spawn_and_honors_remaining_time(tmp_path, monkeypatch, startup):
    class Crash(BaseException):
        pass

    clock = _Clock()
    path = tmp_path / "budget.sqlite"
    policy = pool.PoolPolicy(rtt_budget_seconds=2)
    waits = []
    killed = []
    with closing(sqlite3.connect(path)) as db:
        budget = pool._RttBudget(db, policy)
        prior = budget.reserve()
        charged = 3 * pool.NSEC // 2
        budget.settle(prior, charged)
        db.commit()

        class Connection:
            def close(self):
                pass

            def poll(self, wait):
                waits.append(wait)
                clock.now += int(wait * pool.NSEC) // (2 if startup == "ready" else 1)
                return startup == "ready"

            def recv(self):
                return {"lanes": {}}

        class Process:
            pid = None

            def __init__(self, *, target, args, daemon):
                assert target is pool._translation_worker and daemon
                assert args[-1] == pool.NSEC // 2

            def start(self):
                assert not db.in_transaction
                assert db.execute("SELECT charged_ns, reserved_ns FROM rtt_budget").fetchone() == (
                    2 * pool.NSEC, pool.NSEC // 2,
                )
                self.pid = 1
                if startup == "crash":
                    raise Crash

            def is_alive(self):
                return True

            def kill(self):
                killed.append(self.pid)

            def join(self):
                pass

        ctx = SimpleNamespace(Pipe=lambda: (Connection(), Connection()), Process=Process)
        monkeypatch.setattr(pool.mp, "get_context", lambda method: ctx)

        def invoke():
            return pool._start_rtt(tmp_path, ["fr"], budget, clock, lambda: False)

        if startup == "crash":
            with pytest.raises(Crash):
                invoke()
        else:
            worker, failure = invoke()
            assert waits == [0.5]
            if startup == "ready":
                assert failure is None and killed == []
                worker.close()
            else:
                assert worker is None and failure == "rtt_preflight_timeout"
        assert killed == [1]
    with closing(sqlite3.connect(path)) as db:
        resumed = pool._RttBudget(db, policy)
        assert resumed.charged == (7 * pool.NSEC // 4 if startup == "ready" else 2 * pool.NSEC)
        assert resumed.interrupted == (startup != "ready")


@pytest.mark.parametrize("recover", [True, False])
def test_transient_rtt_error_can_resume_but_has_a_durable_retry_limit(tmp_path, recover):
    class Failing(_ToyArgos):
        def translate(self, source, target, text):
            self.clock.now += pool.NSEC // 4
            raise RuntimeError("private provider details")

    pairs = [_pair("first")]
    policy = pool.PoolPolicy(strengths=("light",), rtt_budget_seconds=10)
    clock = _Clock()
    failed = pool.build_pool(pairs, tmp_path, policy=policy, backend=Failing(clock), clock=clock)
    group, = _rows(tmp_path, failed)
    pending = group["slot_results"][-1]
    assert failed["status"] == "interrupted" and failed["rtt"]["charged_ns"] == pool.NSEC // 4
    assert (pending["status"], pending["reason"], pending["attempts"]) == (
        "pending", "rtt_translation_retry_pending", 1,
    )
    backend = _ToyArgos(clock) if recover else Failing(clock)
    resumed = pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock)
    group, = _rows(tmp_path, resumed)
    receipt = group["slot_results"][-1]
    assert receipt["attempts"] == 2
    if recover:
        assert receipt["status"] == "generated"
    else:
        assert receipt["reason"] == "rtt_translation_retries_exhausted"
    assert resumed["rtt"]["charged_ns"] == clock.now
    assert pool.build_pool(pairs, tmp_path, policy=policy, backend=backend, clock=clock) == resumed


def test_chinese_argos_alias_requires_exact_simplified_splitter(tmp_path, monkeypatch):
    packages = tmp_path / "packs"
    for source, target in (("zh", "en"), ("en", "zh")):
        pack = packages / f"{source}-{target}"
        pack.mkdir(parents=True)
        (pack / "metadata.json").write_text(json.dumps({"from_code": source, "to_code": target}), encoding="utf-8")
    splitters = {}
    for lang in ("zh-hans", "en"):
        path = tmp_path / f"{lang}.onnx"
        path.write_bytes(lang.encode())
        splitters[lang] = path
    monkeypatch.setattr(pairwise_rtt, "MINISBD", {key: file_digest(path) for key, path in splitters.items()})
    monkeypatch.setattr(pairwise_rtt, "version", lambda name: "fixture")
    calls = []

    class Argos:
        selected_splitter = "zh-hans"

        def __init__(self, *, packages_dir):
            assert packages_dir == packages

        def installed_versions(self):
            return {"zh->en": "1", "en->zh": "1"}

        def prepare(self, directory, languages, *, offline):
            assert (directory, languages, offline) == (packages, {"en", "zh"}, True)

        def _installed_package_translations(self):
            return {key: SimpleNamespace(sentencizer=SimpleNamespace(lang=str(splitters[lang])))
                    for key, lang in (("zh-en", self.selected_splitter), ("en-zh", "en"))}

        def translate(self, source, target, text):
            calls.append((source, target))
            if target == "en":
                return "Pivot phrase: " + text
            return text.removeprefix("Pivot phrase: ").replace(" shall ", " must ") + " 汉"

    monkeypatch.setattr(pairwise_rtt, "ArgosTranslator", Argos)
    ready = pairwise_rtt.LocalRtt(packages, ("zh",))
    assert ready.status("zh") == "ready"
    pairs = [_pair(lang) for lang in ("zh-Hans", "zh-Hant", "zh")]
    for pair in pairs:
        pair["positive_side"]["language"] = pair["pair_id"]
        pair["pair"] = f"en-{pair['pair_id']}"
    out = tmp_path / "pool"
    manifest = pool.build_pool(pairs, out, backend=ready, policy=pool.PoolPolicy(strengths=("light",)))
    simplified, traditional, ambiguous = _rows(out, manifest)
    assert simplified["negatives"][-1]["strength"] == "light"
    assert simplified["negatives"][-1]["language"] == "zh-Hans"
    assert traditional["slot_results"][-1]["reason"] == "no_pinned_splitter"
    assert ambiguous["slot_results"][-1]["status"] == "unsupported"
    assert ambiguous["slot_results"][-1]["reason"] == "ambiguous_chinese_script"
    assert calls == [("zh", "en"), ("en", "zh")] * 2
    Argos.selected_splitter = "en"
    assert pairwise_rtt.LocalRtt(packages, ("zh",)).status("zh") == "invalid_pack_or_splitter"


def test_rtt_order_prioritizes_sources_without_reordering_publication(tmp_path):
    legal = _pair("first") | {"source_kind": "multi_eurlex"}
    wikipedia = _pair("second") | {"source_kind": "wikimedia"}
    pairs = [legal, wikipedia]
    rtt_pairs = [wikipedia, legal]
    policy = pool.PoolPolicy(strengths=("light",), rtt_budget_seconds=2)
    clock = _Clock()
    backend = _ToyArgos(clock)
    preview = pool.build_pool(pairs, tmp_path, policy=policy, rtt_pairs=rtt_pairs)
    manifest = pool.build_pool(pairs, tmp_path, policy=policy, rtt_pairs=rtt_pairs, backend=backend, clock=clock)
    assert preview["rtt"]["schedule_sha256"] == manifest["rtt"]["schedule_sha256"]
    assert preview["cohort_sha256"] == manifest["cohort_sha256"]
    first, second = _rows(tmp_path, manifest)
    assert first["pair_id"] == "first" and second["pair_id"] == "second"
    assert first["slot_results"][-1]["reason"] == "rtt_variant_timeout"
    assert second["slot_results"][-1]["status"] == "generated"
    assert manifest["counts"]["by_source"]["wikimedia"]["rtt:generated"] == 1
    with pytest.raises(StageError, match="stale checkpoint"):
        pool.build_pool(pairs, tmp_path, policy=policy)
    for invalid in ([wikipedia], [wikipedia, wikipedia], [wikipedia, legal | {"split": "test"}]):
        with pytest.raises(StageError, match="each frozen pair exactly once"):
            pool.build_pool(pairs, tmp_path, policy=policy, rtt_pairs=invalid)
