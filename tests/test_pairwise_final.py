import json
import shutil
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
from test_pairwise_global_voices import article, group, review, rows
from test_pairwise_global_voices import cache_factory as cache_factory
from test_pairwise_mqm import TEXT, error, prepare, response, row
from test_pairwise_pipeline import parquet_payload, pinned
from test_pairwise_wikimedia import AGGREGATE, _inputs, _proof, _section

from synth_mqm import pairwise_final as final
from synth_mqm import pairwise_final_pipeline as pipeline
from synth_mqm.pairwise_assemble import file_candidates, topical_record
from synth_mqm.pairwise_final_base import normalize, rtt_order
from synth_mqm.pairwise_final_budget import allocate
from synth_mqm.pairwise_final_bundles import ORIGIN, SEPARATOR, short_pairs
from synth_mqm.pairwise_final_leakage import leakage_graph
from synth_mqm.pairwise_final_selection import match
from synth_mqm.pairwise_negatives import StageError, encode, fingerprint
from synth_mqm.pairwise_pipeline import PROFILE_DEFAULTS
from synth_mqm.pairwise_rtt import file_digest

CONFIG = Path("configs/pairwise/pairwise-final-v1.json")


def _pin_holdouts(config, path, mixed=None):
    policy = config["pipeline"]["holdout_inventory"]
    entries = [{"scope": scope, "work_keys": [f"{i:064x}"]} for i, scope in enumerate(policy["required_scopes"])]
    if mixed:
        entries[0].update(mixed)
    path.write_bytes("".join(encode(entry) + "\n" for entry in entries).encode("utf-8"))
    policy.update(file=str(path), sha256=file_digest(path))


def _mock_imports(monkeypatch, gv, wiki):
    gv_digest = sha256((encode(gv) + "\n").encode()).hexdigest()
    monkeypatch.setattr(pipeline, "_global_voices", lambda *_: (
        (item for item in (gv,)), lambda: {"complete": True, "full_scan": True, "content_pins_verified": True,
                                           "emitted_rows": 1, "emitted_sha256": gv_digest,
                                           "pairs": {"en-fr": {"fully_scanned": True}}}
    ))
    monkeypatch.setattr(pipeline, "_wikimedia", lambda *_: (
        (item for item in (wiki,)), lambda: {"complete": True, "counts": {"candidate_short_native": 1}}
    ))
    return gv_digest


def _approve(config, base, out):
    final.run(config, base, out, "verify-base", base_sha=file_digest(base))


def _rights_receipt(path, manifest, pairs):
    credit = {"license": "Fixture-only permission", "license_url": "https://example.invalid/license",
              "source_url": "https://example.invalid/legal-act", "attribution": "Fixture publisher"}
    receipt = {"stage": "pairwise-final-mqm-export-rights-v1", "plan_sha256": manifest["plan_sha256"],
               "triplets_sha256": manifest["artifacts"]["triplets"]["sha256"],
               "pairs": dict.fromkeys(pairs, credit)}
    path.write_bytes(encode(receipt).encode())
    return receipt


def _par3_rows(path):
    records = [{"book": f"Fixture {i}", "para_id": i, "source_lang": "fr", "target_lang": "en",
                "source": f"Étude {i} du village. Une réunion a suivi.", "human_translations": [
                    f"Report {i} describes the flood that struck the village during the month of April. {TEXT}"
                ]} for i in (1, 2)]
    ref = pinned(path, "par3", "data/train-00000-of-00001.parquet", parquet_payload(records), ("fr",))
    return [item for item, _ in file_candidates(ref, path, PROFILE_DEFAULTS, {})]


def _bundle_short(work, count=400, **kwargs):
    item = row("short", work, **kwargs)
    item["sides"][1]["text"] = work + " word" * (count - 1)
    item["length"]["count"] = count
    item["id"] = fingerprint(([item["source"], item["pair"]],
                              sorted((s["language"], s["text"]) for s in item["sides"])))
    return item


@pytest.mark.parametrize("settings", [
    None, {}, {"max_per_source": -1}, {"max_per_source": 2001}, {"max_per_source": True},
    {"max_per_source": "2000"}, {"max_per_source": 1.0}, {"max_per_source": 1, "ignored": True},
])
def test_config_rejects_invalid_long_bundle_cap(tmp_path, settings):
    config = json.loads(CONFIG.read_bytes())
    config["pipeline"]["long_bundle_policy"] = settings
    config_path = tmp_path / "final.json"
    config_path.write_bytes(encode(config).encode())
    with pytest.raises(StageError, match=r"max_per_source in 0\.\.2000"):
        final.read_config(config_path)


def test_long_bundles_cap_order_and_nonreuse(tmp_path):
    inputs = [_bundle_short(f"de{i}") for i in range(3)] + [_bundle_short(f"fr{i}", lang="fr") for i in range(9)]
    inputs += [_bundle_short(f"other{i}", source="scielo") for i in range(6)]

    def assemble(items):
        with short_pairs(tmp_path, max_per_source=2) as candidates:
            for item in items:
                candidates.add(item)
            return list(candidates.bundles())

    bundles = assemble(inputs)
    assert assemble(reversed(inputs)) == bundles
    assert Counter(item["source"] for item in bundles) == {"multi_eurlex": 2, "scielo": 2}
    assert {item["pair"] for item in bundles if item["source"] == "multi_eurlex"} == {"en-de", "en-fr"}
    members = [m["id"] for bundle in bundles for m in bundle["provenance"]["members"]]
    assert len(members) == len(set(members)) == 12
    assert all([m["id"] for m in bundle["provenance"]["members"]] ==
               sorted(m["id"] for m in bundle["provenance"]["members"]) for bundle in bundles)
    assert not list(tmp_path.iterdir())


def test_bundle_grouping_uses_roles_direction_split_and_verified_units(tmp_path):
    approved = [_bundle_short("one", 400), _bundle_short("two", 400), _bundle_short("three", 200)]
    wrong_role = _bundle_short("differentrole", 499)
    wrong_role["sides"][1]["role"] = "original_source"
    invalid_length = _bundle_short("unverified", 499)
    invalid_length["length"]["count"] = 498
    gv = [_bundle_short(f"forward{i}", 400, source="global_voices") for i in range(2)]
    gv += [_bundle_short(f"backward{i}", 400, source="global_voices") for i in range(2)]
    for i, item in enumerate(gv):
        roles = ["human_translation", "source_publication"]
        for side, role in zip(item["sides"], roles if i < 2 else reversed(roles), strict=True):
            side["role"] = role
    with short_pairs(tmp_path, max_per_source=2000) as candidates:
        for item in [*approved, wrong_role, invalid_length, _bundle_short("heldout", 499, split="test"), *gv]:
            candidates.add(item)
        bundle, = candidates.bundles()
    assert bundle["length"] == {"side": "en", "unit": "english_words", "count": 1000}
    assert bundle["tier"] == "long" and bundle["origin"] == ORIGIN and bundle["split"] == "train"
    original = {item["id"]: item for item in approved}
    for member in bundle["provenance"]["members"]:
        item = original.pop(member["id"])
        assert member["provenance"] == item["provenance"]
        assert [s["language"] for s in member["input_sides"]] == ["de", "en"]
        for side, (start, end) in zip(bundle["sides"], member["output_char_spans"], strict=True):
            assert side["text"][start:end] == next(s["text"] for s in item["sides"] if s["language"] == side["language"])
    assert not original
    assert [s["text"].count(SEPARATOR) for s in bundle["sides"]] == [2, 2]


def test_long_bundles_use_script_tagged_cjk_measurement(tmp_path):
    with short_pairs(tmp_path, max_per_source=2000) as candidates:
        for i, n in enumerate((499, 499, 2)):
            item = _bundle_short(f"story{i}", source="global_voices", lang="ja")
            item.update(pair="ja-zh-hans", sides=[
                {"language": "ja", "role": "human_translation", "text": "日" * n + " ASCII" * 600},
                {"language": "zh-hans", "role": "source_publication", "text": "中文"},
            ], length={"side": "ja", "unit": "cjk_units", "count": n})
            candidates.add(item)
        bundle, = candidates.bundles()
    assert bundle["length"] == {"side": "ja", "unit": "cjk_units", "count": 1000}
    assert [side["language"] for side in bundle["sides"]] == ["zh-hans", "ja"]


@pytest.mark.parametrize("crossing", ["member_work", "whole_bilingual_content"])
def test_append_bundles_keeps_native_long_and_requires_holdout_clearance(tmp_path, monkeypatch, crossing):
    original = [*(_bundle_short(f"short{i}") for i in range(3)), row("long", "native-long")]
    original_path, base, out = prepare(tmp_path, monkeypatch, original)
    cfg = json.loads(CONFIG.read_bytes())
    expanded = tmp_path / "expanded"
    cfg["pipeline"]["original_base"] = json.loads(original_path.read_bytes())["pairwise_negatives"]["base"]
    cfg["pipeline"]["paths"].update(original_manifest=str(base), out_dir=str(out), expanded_base_dir=str(expanded))
    cfg_path = tmp_path / "final.json"
    holdouts = tmp_path / "holdouts.jsonl"
    _pin_holdouts(cfg, holdouts)
    cfg_path.write_bytes(encode(cfg).encode())
    gv = row("short", "story", "fr", source="global_voices")
    wiki = row("short", "article", "es", source="wikimedia_cx")
    gv["sides"][0]["role"], gv["sides"][1]["role"] = "human_translation", "source_publication"
    wiki["sides"][0]["role"], wiki["sides"][1]["role"] = "published_target", "original_source"
    _mock_imports(monkeypatch, gv, wiki)
    receipt = final.run(cfg_path, base, expanded, "append")
    published = [json.loads(line) for line in (expanded / receipt["output"]["file"]).read_bytes().splitlines()]
    assert published[:-1] == [*original, gv, wiki]
    bundle = published[-1]
    assert bundle["origin"] == ORIGIN
    assert receipt["long_bundles"]["rows_by_source"] == {"multi_eurlex": 1}
    _approve(cfg_path, expanded / "manifest.json", out)
    selected = final.run(cfg_path, expanded / "manifest.json", out, "select")["selection"]
    assert original[-1]["id"] in {pair["pair_id"] for pair in selected["selected"]}
    assert bundle["id"] not in {pair["pair_id"] for pair in selected["selected"]}

    blocked = tmp_path / "blocked"
    cfg["pipeline"]["paths"]["expanded_base_dir"] = str(blocked)
    identity = ({"work_keys": [original[0]["provenance"]["work_fingerprint"]]} if crossing == "member_work"
                else {"sides": bundle["sides"]})
    _pin_holdouts(cfg, holdouts, identity)
    cfg_path.write_bytes(encode(cfg).encode())
    with pytest.raises(StageError, match="overlap reviewed holdouts"):
        final.run(cfg_path, base, blocked, "append")
    assert not (blocked / "manifest.json").exists()
    rejection = json.loads((blocked / "append-blocked.json").read_bytes())
    assert bundle["id"] in rejection["holdouts"]["appended_suspect_pair_ids_sample"]


def test_configured_bundle_cap_and_zero_bind_the_append_and_approval(tmp_path, monkeypatch):
    original = [_bundle_short(f"short{lane}{i}", lang=lane) for lane in ("de", "fr") for i in range(3)]
    original_config, base, out = prepare(tmp_path, monkeypatch, original)
    config = json.loads(CONFIG.read_bytes())
    settings = config["pipeline"]
    settings["original_base"] = json.loads(original_config.read_bytes())["pairwise_negatives"]["base"]
    _pin_holdouts(config, tmp_path / "holdouts.jsonl")
    gv = row("short", "story", "fr", source="global_voices")
    wiki = row("short", "article", "es", source="wikimedia_cx")
    gv["sides"][0]["role"], gv["sides"][1]["role"] = "human_translation", "source_publication"
    wiki["sides"][0]["role"], wiki["sides"][1]["role"] = "published_target", "original_source"
    _mock_imports(monkeypatch, gv, wiki)
    config_path = tmp_path / "final.json"
    receipts = {}
    for cap in (0, 1, 2):
        expanded = tmp_path / f"expanded-{cap}"
        settings["paths"].update(original_manifest=str(base), out_dir=str(out), expanded_base_dir=str(expanded))
        settings["long_bundle_policy"]["max_per_source"] = cap
        config_path.write_bytes(encode(config).encode())
        receipt = final.run(config_path, base, expanded, "append")
        assert receipt["long_bundles"]["policy"]["max_per_source"] == cap
        assert receipt["long_bundles"]["rows_by_source"] == ({"multi_eurlex": cap} if cap else {})
        published = [json.loads(line) for line in (expanded / receipt["output"]["file"]).read_bytes().splitlines()]
        assert published[:len(original) + 2] == [*original, gv, wiki]
        assert len(published) == len(original) + 2 + cap
        manifest = expanded / "manifest.json"
        pipeline.approve_base(manifest, file_digest(manifest), settings)
        other_cap = {"long_bundle_policy": {"max_per_source": (cap + 1) % 3}}
        with pytest.raises(StageError, match="exact import configuration"):
            pipeline.approve_base(manifest, file_digest(manifest), settings | other_cap)
        receipts[cap] = receipt["append_policy_sha256"]
    assert len(set(receipts.values())) == 3


@pytest.mark.parametrize("crossing", ["nested_work", "nested_detail_alias", "member_content"])
def test_leakage_detects_assembled_bundle_member_crossings(tmp_path, crossing):
    members = _par3_rows(tmp_path)
    member = members[1]
    if crossing == "member_content":
        evidence = {"sides": [side | {"text": f"  {side['text'].upper()}\n"} for side in reversed(member["sides"])]}
    else:
        alias = member["provenance"]["work_fingerprint"]
        if crossing == "nested_detail_alias":
            alias = "d" * 64
            member["provenance"]["source_detail"]["work_keys"] = [alias]
        evidence = {"work_keys": [alias]}
    bundle = topical_record(members, [None, 0.95])
    config = json.loads(CONFIG.read_bytes())
    _pin_holdouts(config, tmp_path / "external.jsonl", evidence)
    with leakage_graph(tmp_path) as graph:
        graph.add(bundle)
        graph.add_inventory(config["pipeline"]["holdout_inventory"])
        report = graph.report()
    assert report["original_train_suspect_pair_ids_sample"] == [bundle["id"]]


def test_cap_six_preserves_shared_work_for_scarce_short_tier():
    pairs = []
    for tier, size in (("short", 19), ("medium", 205), ("long", 293)):
        for work in range(size):
            for use in range(6 if tier == "short" else 2):
                pairs.append({
                    "pair_id": f"{tier}-{work}-{use}", "tier": tier,
                    "work_fingerprint": str(work), "positive_side": {"language": ("de", "es", "fr", "pt")[use % 4]},
                })
    # The 19 shared works leave exactly 14 slots for medium after filling short.
    quotes = {p["pair_id"]: 1 for p in pairs}
    caps = {"short": 6, "medium": 1, "long": 2}
    full = match(pairs, quotes, final.QUOTAS, caps, 6, ("de", "es", "fr", "pt"), 13, diversity=True)
    assert Counter(p["tier"] for p in full) == final.QUOTAS
    assert max(Counter(p["work_fingerprint"] for p in full).values()) <= 6
    assert max(Counter((p["tier"], p["work_fingerprint"]) for p in full if p["tier"] != "short").values()) <= 2
    assert len({p["work_fingerprint"] for p in full if p["tier"] == "medium"}) == 200
    assert full == match(reversed(pairs), quotes, final.QUOTAS, caps, 6, ("de", "es", "fr", "pt"), 13, diversity=True)
    short = match(pairs, quotes, final.QUOTAS, caps, 5, ("de", "es", "fr", "pt"), 13, diversity=True)
    assert sum(p["tier"] == "short" for p in short) <= 95


def test_minimum_coverage_and_optional_diversity_precede_no_paid_blocker():
    groups = []
    for i, lane in enumerate(("de", "es", "fr", "pt")):
        candidates = [{"candidate_id": f"{i}:clean", "role": "unchanged_target", "text": "Long unchanged version."}]
        candidates.extend({"candidate_id": f"{i}:{method}", "role": "synthetic_candidate", "method": method, "text": text}
                          for method, text in (("sentence_delete", "Short."), ("sentence_duplicate", "Long repetition. " * 3),
                                               ("argos_rtt:light", "A different translation.")))
        groups.append({"pair_id": str(i), "tier": ("short", "medium", "long")[i % 3],
                       "source_side": {"language": "en", "text": f"Source {i}."},
                       "positive_side": {"language": lane}, "length": {"count": 2}, "candidates": candidates})
    _, _, generous = allocate(groups, final.CAP, 13)
    minimum = generous["minimum_candidate_reserve_nanousd"]
    requests, links, quote = allocate(groups, minimum, 13)
    assert quote["selected_candidate_judgments"] == quote["selected_unique_requests"] == 8
    assert all(sum(pair == str(i) for pair, _ in links) == 2 for i in range(4))
    assert set(links) == {(str(i), f"{i}:{role}") for i in range(4) for role in ("clean", "sentence_delete")}
    assert (requests, links, quote) == allocate(reversed(groups), minimum, 13)
    _, _, enough_for_rtt = allocate(groups, minimum + 2_900_000, 13)
    assert any(item["method"] == "argos_rtt:light" for item in enough_for_rtt["negative_judgments"])
    requests, links, blocked = allocate(groups, minimum - 1, 13)
    assert not requests and not links and not blocked["mandatory_coverage_fits_cap"]
    assert blocked["minimum_candidate_reserve_nanousd"] == minimum


def test_rtt_schedule_covers_appended_sources_and_lanes_first(tmp_path):
    class Pairs(list):
        judge_ids = {"legal-5"}

    pairs = Pairs({"pair_id": f"{source}-{i}", "source_kind": source, "pair": f"en-{('de', 'fr')[i % 2]}"}
                  for source, count in (("legal", 10), ("global_voices", 4), ("wikimedia_cx", 4))
                  for i in range(count))
    with rtt_order(pairs, 13, tmp_path) as schedule:
        ordered = list(schedule)
        assert ordered == list(schedule)
    assert len(ordered) == len(pairs)
    assert {row["source_kind"] for row in ordered[:3]} == {"legal", "global_voices", "wikimedia_cx"}
    legal = [row for row in ordered if row["source_kind"] == "legal"]
    assert {row["pair"] for row in legal[:2]} == {"en-de", "en-fr"}
    assert "legal-5" in {row["pair_id"] for row in legal[:2]}


@pytest.mark.parametrize("invalid_first", [False, True])
def test_exact_plan_confirmation_attempts_and_private_manifests(tmp_path, monkeypatch, invalid_first):
    rows = [row("short", "a", "de"), row("short", "b", "es"), row("medium", "c", "fr"),
            row("long", "d", "pt"), row("short", "held-out", "pt", split="test")]
    nonlegal = row("short", "other", source="global_voices", pair="fr-ja", sides=[
        {"language": "ja", "role": "human_translation", "text": "Global Voices Japanese fixture."},
        {"language": "fr", "role": "source_publication", "text": "Nonlegal French fixture."},
    ])
    nonlegal["provenance"]["work_fingerprint"] = None
    nonlegal["provenance"]["source_detail"] = {"translation_url": "https://example.invalid/translation"}
    wikipedia = row("short", "other", source="wikimedia_cx", pair="en-zh-hant", sides=[
        {"language": "zh-hant", "role": "published_target", "text": TEXT},
        {"language": "en", "role": "original_source", "text": "Wikimedia source fixture."},
    ])
    wikipedia["provenance"]["source_detail"] = {side: {
        "license": "CC-BY-SA-4.0", "history_url": f"https://example.invalid/{side}", "evidence_sha256": "1" * 64,
    } for side in ("original_source", "published_target")}
    wikipedia["provenance"]["source_detail"]["private_review_context"] = "should not appear in staging"
    for off_cohort in (nonlegal, wikipedia):
        off_cohort["id"] = fingerprint(([off_cohort["source"], off_cohort["pair"]],
                                        sorted((s["language"], s["text"]) for s in off_cohort["sides"])))
    _mock_imports(monkeypatch, nonlegal, wikipedia)
    pinned_config, original, out = prepare(tmp_path, monkeypatch, rows)
    pins = json.loads(pinned_config.read_bytes())["pairwise_negatives"]["base"]
    config = json.loads(CONFIG.read_bytes())
    quotas = {"short": 2, "medium": 1, "long": 1}
    config["quotas"] = quotas
    expanded = tmp_path / "expanded"
    config["pipeline"]["original_base"] = pins
    config["pipeline"]["paths"].update(original_manifest=str(original), expanded_base_dir=str(expanded),
                                       hf_staging_dir=str(tmp_path / "hf-staging"))
    _pin_holdouts(config, tmp_path / "holdouts.jsonl")
    rights_path = tmp_path / "mqm-rights.json"
    config["pipeline"]["hf_export"]["mqm"]["rights_receipt_file"] = str(rights_path)
    config_path = tmp_path / "final.json"
    config_path.write_bytes(encode(config).encode())
    monkeypatch.setattr(final, "QUOTAS", quotas)
    wrong_config = tmp_path / "wrong_base.json"
    wrong_config.write_bytes(encode(config | {"base": pins}).encode())
    base = expanded / "manifest.json"
    with pytest.raises(StageError, match="must not set inline Base pins"):
        final.run(wrong_config, original, out, "select")
    final.run(config_path, original, expanded, "append")
    _approve(config_path, base, out)
    rows.extend((nonlegal, wikipedia))
    preview = final.run(config_path, base, out, "plan")
    assert preview["live_blockers"] == []
    assert len(preview["selection"]["selected"]) == 4
    assert preview["required_full_run_candidate_judgments"] == 8
    assert preview["generation"]["rtt"]["charged_ns"] == 0
    assert preview["generation"]["counts"]["pairs"] == len(rows)
    assert preview["pool_pairs_by_source"] == {"multi_eurlex": 5, "global_voices": 1, "wikimedia_cx": 1}
    assert not (out / "plan.json").exists()

    actual_build = final.pool.build_pool

    class OfflineRtt:
        identity = {"provider": "offline_fixture"}

        def status(self, lang):
            return "unsupported" if lang in {"ja", "zh-hant"} else "ready"

        def translate(self, source, target, text):
            return text

    def offline_build(*args, **kwargs):
        if kwargs.pop("packages", None) is not None:
            kwargs["backend"] = OfflineRtt()
        return actual_build(*args, **kwargs)

    monkeypatch.setattr(final.pool, "build_pool", offline_build)
    if not invalid_first:
        with monkeypatch.context() as limits:
            limits.setattr(final, "CAP", 1)
            blocked_config = tmp_path / "budget-blocked.json"
            blocked_config.write_bytes(encode(config | {"judge_cap_nanousd": 1}).encode())
            blocked_out = tmp_path / "budget-blocked"
            _approve(blocked_config, base, blocked_out)
            blocked = final.run(blocked_config, base, blocked_out, "plan")
            assert blocked["live_blockers"] == ["minimum_mandatory_set_exceeds_cap"] and not blocked["unique_requests"]
            expanded_local = final.run(blocked_config, base, blocked_out, "plan", packages=tmp_path,
                                       preview_sha=file_digest(blocked_out / "preview.json"))
            assert expanded_local["live_blockers"] == blocked["live_blockers"]
            assert expanded_local["generation"]["rtt"]["backend"] == OfflineRtt.identity
            assert expanded_local["generation"]["paid_calls"] == 0
    with pytest.raises(StageError, match="confirmation hash"):
        final.run(config_path, base, out, "plan", packages=tmp_path, preview_sha="0" * 64)
    plan = final.run(config_path, base, out, "plan", packages=tmp_path, preview_sha=file_digest(out / "preview.json"))
    assert plan["live_blockers"] == []
    assert plan["kind"] == "offline-plan" and plan["reservation_authority"] is None
    assert not (out / "plan.json").exists()
    assert plan["generation"]["paid_calls"] == 0
    pool_path = out / "pool" / plan["generation"]["artifacts"]["grouped"]["file"]
    pool_rows = {item["pair_id"]: item for item in map(json.loads, pool_path.read_bytes().splitlines())}
    assert pool_rows.keys() == {item["id"] for item in rows}
    other = pool_rows[nonlegal["id"]]
    assert [other[side] for side in ("source_side", "positive_side")] == nonlegal["sides"][::-1]
    assert other["provenance"] == nonlegal["provenance"]
    assert not other["negatives"]
    assert {slot["status"] for slot in other["slot_results"] if slot["method"].startswith("argos_rtt")} == {"unsupported"}
    assert pool_rows[wikipedia["id"]]["source_side"] == wikipedia["sides"][1]
    synthetic = final.run(config_path, base, out, "build")
    assert final.run(config_path, base, out, "verify-synthetic") == synthetic
    with pytest.raises(StageError, match="exact private triplet hash"):
        final.run(config_path, base, out, "export-synthetic", synthetic_sha="9" * 64)
    staging = final.run(config_path, base, out, "export-synthetic", synthetic_sha=synthetic["artifact"]["sha256"])
    assert staging["dataset"] == "synthetic-rules" and staging["omitted_unverified_rights"] > 0
    destination = tmp_path / "hf-staging" / "synthetic-rules" / staging["training"]["file"]
    for entry in map(json.loads, destination.read_bytes().splitlines()):
        assert entry["source"] == wikipedia["sides"][1]
        assert entry["positive"]["text"] == TEXT and entry["split"] == "train"
        assert entry["negative"]["method"] in final.pool.FAMILIES
        assert entry["negative"]["annotation"]["status"] == "unscored" and entry["preference"] is None
        assert "provenance" not in entry and "private_review_context" not in encode(entry)
    calls = []

    class OfflineJudge:
        def __init__(self, _):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def submit(self, body):
            calls.append(body)
            # Invalidate the first unchanged target (positive reservations precede negatives).
            if invalid_first and len(calls) == 1:
                return response(output=[])
            source, target = (entry["text"] for entry in body["input"][0]["content"])
            unchanged = target.endswith(TEXT)
            judged_worse = ("Public article b." in source and not unchanged) or ("Public article d." in source and unchanged)
            errors = [error("accuracy/omission", source="Public article", source_occurrence=1)] if judged_worse else ()
            return response(errors)

    monkeypatch.setattr(final.judge, "StandardResponses", OfflineJudge)
    state = tmp_path / "reservation-authority"
    state.mkdir(mode=0o700)
    offline_sha = file_digest(out / "offline-plan.json")
    with pytest.raises(StageError, match="confirmation hash"):
        final.run(config_path, base, out, "seal", state_dir=state, offline_sha="0" * 64)
    plan = final.run(config_path, base, out, "seal", state_dir=state, offline_sha=offline_sha)
    assert plan["reservation_authority"] is not None
    with pytest.raises(StageError, match="confirmation hash"):
        final.run(config_path, base, out, "submit", state_dir=state, plan_sha=offline_sha)
    assert not calls
    plan_sha = file_digest(out / "plan.json")
    copied = tmp_path / "copied"
    shutil.copytree(out, copied)
    with pytest.raises(StageError, match="paid ledger identity or output location"):
        final.run(config_path, base, copied, "submit", state_dir=state, plan_sha=plan_sha)
    checkpoint = out / "mqm-checkpoint.sqlite"
    original = checkpoint.rename(out / "original.sqlite")
    shutil.copyfile(original, checkpoint)
    with pytest.raises(StageError, match="paid ledger identity or output location"):
        final.run(config_path, base, out, "submit", state_dir=state, plan_sha=plan_sha)
    checkpoint.unlink()
    original.rename(checkpoint)
    before_paid = checkpoint.read_bytes()
    assert not calls
    manifest = final.run(config_path, base, out, "submit", state_dir=state, plan_sha=plan_sha)
    assert manifest["status"] == ("incomplete" if invalid_first else "complete")
    assert manifest["complete_training_groups"] == manifest["artifacts"]["training"]["rows"] == 4 - invalid_first
    assert manifest["planned_candidate_statuses"].get("invalid", 0) == invalid_first
    triples_path = out / manifest["artifacts"]["triplets"]["file"]
    triples = [json.loads(line) for line in triples_path.read_bytes().splitlines()]
    assert triples and {"tie", "reversal", "unchanged_lower_penalty"} >= {t["relation"] for t in triples}
    assert {"tie", "reversal"} & {t["relation"] for t in triples}
    assert all(bool(t["preference"]) == (t["relation"] == "unchanged_lower_penalty") for t in triples)
    assert all(t["source"]["text"] == pool_rows[t["pair_id"]]["source_side"]["text"]
               and t["positive"]["text"] == TEXT and t["positive"]["candidate_id"] != t["negative"]["candidate_id"]
               and any(c["negative_id"] == t["negative"]["candidate_id"] and c["text"] == t["negative"]["text"]
                       for c in pool_rows[t["pair_id"]]["negatives"])
               for t in triples)
    assert manifest["artifacts"]["outcomes"]["rows"] == 4
    assert manifest["possibly_paid_attempts"] == len(calls) == plan["budget"]["selected_unique_requests"]
    assert all(not any(secret in encode(body) for secret in ("Nonlegal", "Global Voices", "Wikimedia", "held-out"))
               for body in calls)
    assert manifest == final.run(config_path, base, out, "submit", state_dir=state, plan_sha=plan_sha)
    assert len(calls) == manifest["possibly_paid_attempts"]
    assert manifest == final.run(config_path, base, out, "verify", state_dir=state)
    if invalid_first:
        with pytest.raises(StageError, match="complete verified build"):
            final.run(config_path, base, out, "export", state_dir=state)
    else:
        with pytest.raises(StageError, match="explicit digest-bound export rights receipt"):
            final.run(config_path, base, out, "export", state_dir=state)
        rights = _rights_receipt(rights_path, manifest, {item["pair_id"] for item in triples})
        judged_stage = final.run(config_path, base, out, "export", state_dir=state, mqm_rights_sha=file_digest(rights_path))
        assert judged_stage["dataset"] == "mqm-scored"
        assert judged_stage["source_artifact_sha256"] == manifest["artifacts"]["triplets"]["sha256"]
        assert judged_stage["rights_receipt_sha256"] == file_digest(rights_path)
        staged_path = tmp_path / "hf-staging" / "mqm-scored" / judged_stage["training"]["file"]
        assert all(entry["attribution"] == rights["pairs"][entry["pair_id"]] and "provenance" not in entry
                   for entry in map(json.loads, staged_path.read_bytes().splitlines()))
        assert {t["relation"] for t in triples} == {"tie", "reversal", "unchanged_lower_penalty"}
    after_paid = checkpoint.read_bytes()
    checkpoint.write_bytes(before_paid)
    with pytest.raises(StageError, match="authorit|diverg"):
        final.run(config_path, base, out, "submit", state_dir=state, plan_sha=plan_sha)
    assert len(calls) == manifest["possibly_paid_attempts"]
    checkpoint.write_bytes(after_paid)
    path = out / manifest["artifacts"]["training"]["file"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(StageError, match="training artifact"):
        final.run(config_path, base, out, "verify", state_dir=state)


def test_one_config_appends_and_explicitly_approves_expanded_base(tmp_path, monkeypatch):
    original = [row("short", "original", "de")]
    pinned_config, base, out = prepare(tmp_path, monkeypatch, original)
    pins = json.loads(pinned_config.read_bytes())["pairwise_negatives"]["base"]
    cfg = json.loads(CONFIG.read_bytes())
    expanded = tmp_path / "expanded"
    cfg["pipeline"]["original_base"] = pins
    cfg["pipeline"]["paths"].update(original_manifest=str(base), out_dir=str(out), expanded_base_dir=str(expanded))
    _pin_holdouts(cfg, tmp_path / "external-allow.jsonl")
    cfg_path = tmp_path / "config-final.json"
    cfg_path.write_bytes(encode(cfg).encode("utf-8"))
    gv = row("short", "new-story", "fr", source="global_voices")
    wiki = row("short", "new-article", "es", source="wikimedia_cx")
    gv["sides"][0]["role"], gv["sides"][1]["role"] = "human_translation", "source_publication"
    wiki["sides"][0]["role"], wiki["sides"][1]["role"] = "published_target", "original_source"
    gv["provenance"]["source_detail"]["work_keys"] = ["d" * 64, "e" * 64]
    wiki["provenance"]["source_detail"]["work_keys"] = ["e" * 64]
    gv_digest = sha256((encode(gv) + "\n").encode("utf-8")).hexdigest()
    monkeypatch.setattr(pipeline, "_global_voices", lambda *_: (
        (item for item in (gv,)), lambda: {"complete": True, "full_scan": True, "content_pins_verified": True,
                                           "emitted_rows": 1, "emitted_sha256": gv_digest,
                                           "pairs": {"en-fr": {"fully_scanned": True}}}
    ))
    monkeypatch.setattr(pipeline, "_wikimedia", lambda *_: (
        (item for item in (wiki,)), lambda: {"complete": True, "counts": {"candidate_short_native": 1}}
    ))
    assert final.main(["append", "--config", str(cfg_path)]) == 0
    manifest_path = expanded / "manifest.json"
    for mode in ("select", "plan", "build"):
        with pytest.raises(StageError, match="missing or nonregular base-approval"):
            final.run(cfg_path, manifest_path, out, mode)
    manifest = json.loads(manifest_path.read_bytes())
    artifact = expanded / manifest["output"]["file"]
    assert [json.loads(line) for line in artifact.read_bytes().splitlines()] == [*original, gv, wiki]
    assert final.main(["append", "--config", str(cfg_path)]) == 0
    assert final.main(["verify-base", "--config", str(cfg_path), "--confirm-base-sha256", "0" * 64]) == 1
    assert final.main(["verify-base", "--config", str(cfg_path),
                       "--confirm-base-sha256", file_digest(manifest_path)]) == 0
    assert json.loads((out / "base-approval.json").read_bytes())["base"]["rows"] == 3
    with pytest.raises(StageError, match="only the configured expanded Base"):
        final.run(cfg_path, base, out, "select")
    changed = tmp_path / "changed.json"
    changed.write_bytes(encode(cfg | {"seed": 14}).encode())
    with pytest.raises(StageError, match="does not match this complete configuration"):
        final.run(changed, manifest_path, out, "select")
    assert final.main(["select", "--config", str(cfg_path)]) == 2  # Correctly reports a shortfall.
    selection = json.loads((out / "selection.json").read_bytes())["selection"]
    assert [item["pair_id"] for item in selection["selected"]] == [original[0]["id"]]
    approval_path = out / "base-approval.json"
    current_approval = json.loads(approval_path.read_bytes())
    old_manifest = {key: value for key, value in manifest.items() if key != "leakage_policy"}
    old_manifest["append_policy_sha256"] = fingerprint({
        key: cfg["pipeline"][key] for key in ("original_base", "source_imports", "holdout_inventory")
    })
    old_bytes = encode(old_manifest).encode()
    manifest_path.write_bytes(old_bytes)
    old_approval = {
        "base": current_approval["base"] | {"manifest_sha256": file_digest(manifest_path)},
        "config_sha256": current_approval["config_sha256"],
    }
    approval_path.write_bytes(encode(old_approval).encode())
    for mode, base_arg, run_out in (("append", base, expanded), ("verify-base", manifest_path, out)):
        with pytest.raises(StageError, match="obsolete leakage policy.*fresh"):
            final.run(cfg_path, base_arg, run_out, mode, base_sha=file_digest(manifest_path))
    assert manifest_path.read_bytes() == old_bytes
    assert json.loads(approval_path.read_bytes()) == old_approval
    with pytest.raises(StageError, match="obsolete leakage policy.*fresh"):
        final.run(cfg_path, manifest_path, out, "select")
    # A receipt with the new shape cannot make an old manifest current.
    approval_path.write_bytes(encode(current_approval | old_approval).encode())
    with pytest.raises(StageError, match="obsolete leakage policy.*fresh"):
        final.run(cfg_path, manifest_path, out, "select")
    rebuilt = tmp_path / "expanded-rebuilt"
    cfg["pipeline"]["paths"]["expanded_base_dir"] = str(rebuilt)
    cfg_path.write_bytes(encode(cfg).encode())
    rebuilt.mkdir()
    orphan = rebuilt / artifact.name
    orphan.write_bytes(artifact.read_bytes())
    with pytest.raises(StageError, match="fresh, empty directory"):
        final.run(cfg_path, base, rebuilt, "append")
    assert orphan.read_bytes() == artifact.read_bytes()
    orphan.unlink()
    final.run(cfg_path, base, rebuilt, "append")
    rebuilt_manifest = rebuilt / "manifest.json"
    with pytest.raises(StageError, match="fresh private run directory"):
        _approve(cfg_path, rebuilt_manifest, out)
    fresh_out = tmp_path / "fresh-run"
    _approve(cfg_path, rebuilt_manifest, fresh_out)
    _approve(cfg_path, rebuilt_manifest, fresh_out)
    rebuilt_selection = final.run(cfg_path, rebuilt_manifest, fresh_out, "select")["selection"]
    assert [item["pair_id"] for item in rebuilt_selection["selected"]] == [original[0]["id"]]
    assert manifest_path.read_bytes() == old_bytes
    blocked = tmp_path / "blocked-by-holdouts"
    cfg["pipeline"]["paths"]["expanded_base_dir"] = str(blocked)
    _pin_holdouts(cfg, tmp_path / "external-block.jsonl", {"sides": [
        side | {"text": "  " + side["text"].upper() + "\n"} for side in reversed(gv["sides"])
    ]})
    cfg_path.write_bytes(encode(cfg).encode("utf-8"))
    assert final.main(["append", "--config", str(cfg_path)]) == 1
    rejection = json.loads((blocked / "append-blocked.json").read_bytes())["holdouts"]
    assert rejection["appended_holdout_suspect_count"] == 2
    assert set(rejection["appended_suspect_pair_ids_sample"]) == {gv["id"], wiki["id"]}
    assert rejection["original_train_holdout_suspect_count"] == 0
    assert not (blocked / "manifest.json").exists()
    truncated = tmp_path / "truncated-discovery"
    cfg["pipeline"]["paths"]["expanded_base_dir"] = str(truncated)
    _pin_holdouts(cfg, tmp_path / "external-complete.jsonl")
    cfg_path.write_bytes(encode(cfg).encode("utf-8"))
    monkeypatch.setattr(pipeline, "_global_voices", lambda *_: (
        (item for item in (gv,)), lambda: {"complete": True, "full_scan": False, "content_pins_verified": True,
                                           "emitted_rows": 1, "emitted_sha256": gv_digest,
                                           "pairs": {"en-fr": {"group_cap_truncated": True}}}
    ))
    assert final.main(["append", "--config", str(cfg_path)]) == 1
    assert not (truncated / "manifest.json").exists()


def test_private_hf_staging_contains_only_verified_training(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    pair_id = "2" * 64
    data = (encode({"relation": "tie", "preference": None, "split": "train", "pair_id": pair_id,
                    "source_kind": "multi_eurlex", "provenance": {"private": "internal review note"},
                    **{role: {"annotation": {"status": "scored"}} for role in ("positive", "negative")}})
            + "\n").encode("utf-8")
    training = out / "training.jsonl"
    training.write_bytes(data)
    manifest = {"stage": final.STAGE, "status": "complete", "plan_sha256": "1" * 64,
                "artifacts": {"triplets": {"rows": 1, "bytes": len(data), "sha256": sha256(data).hexdigest()}}}
    cfg = json.loads(CONFIG.read_bytes())["pipeline"]["hf_export"]["mqm"]
    rights_path = tmp_path / "rights.json"
    cfg["rights_receipt_file"] = str(rights_path)
    staged = tmp_path / "staged"
    _rights_receipt(rights_path, manifest | {"plan_sha256": "9" * 64}, {pair_id})
    with pytest.raises(StageError, match="bind this exact scored triplet artifact and plan"):
        pipeline.export_hf(out, staged, manifest, cfg, training, mqm_rights_approval=file_digest(rights_path))
    _rights_receipt(rights_path, manifest | {"artifacts": {"triplets": {"sha256": "9" * 64}}}, {pair_id})
    with pytest.raises(StageError, match="bind this exact scored triplet artifact and plan"):
        pipeline.export_hf(out, staged, manifest, cfg, training, mqm_rights_approval=file_digest(rights_path))
    _rights_receipt(rights_path, manifest, {"3" * 64})
    with pytest.raises(StageError, match="do not cover every exported pair"):
        pipeline.export_hf(out, staged, manifest, cfg, training, mqm_rights_approval=file_digest(rights_path))
    rights = _rights_receipt(rights_path, manifest, {pair_id})
    with pytest.raises(StageError, match="differs from its SHA-256"):
        pipeline.export_hf(out, staged, manifest, cfg, training, mqm_rights_approval="0" * 64)
    receipt = pipeline.export_hf(out, staged, manifest, cfg, training, mqm_rights_approval=file_digest(rights_path))
    assert not receipt["published"] and receipt["training"]["rows"] == 1
    assert {p.name for p in staged.iterdir()} == {"README.md", "manifest.json", receipt["training"]["file"]}
    assert receipt["training"]["sha256"] == file_digest(staged / receipt["training"]["file"])
    assert receipt["training"]["file"] in (staged / "README.md").read_text(encoding="utf-8")
    staged_row = json.loads((staged / receipt["training"]["file"]).read_bytes())
    assert staged_row["attribution"] == rights["pairs"][pair_id]
    assert "provenance" not in staged_row and "rights_receipt_file" not in receipt["settings"]


@pytest.mark.parametrize("unaffordable", [False, True])
def test_actual_source_adapters_append_approve_and_preserve_bilingual_triplets(
    tmp_path, monkeypatch, cache_factory, capsys, unaffordable,
):
    pairs = ("zhs-zht", "de-en")
    simplified = ["简体实验记录中的河流经过村庄并补充了数字 148 和 256。", "新的研究检查了相邻桥梁和沿岸森林的调查结果。"]
    traditional = ["繁體實驗記錄中的河流經過村莊並補充了數字 148 和 256。", "新的研究檢查了相鄰橋梁和沿岸森林的調查結果。"]
    german_original = "Der Bericht nennt geprüfte Beobachtungen am Fluss. Die zuständige Verwaltung prüft die Ergebnisse."
    cache, gv_pins = cache_factory(
        {"zhs": {"s": article("zhs", "simplified", simplified)}, "zht": {"t": article("zht", "traditional", traditional)},
         "de": {"d": article("de", "german", [german_original])}, "en": {"e": article("en", "english", [TEXT])}},
        {"zhs-zht": [group("zhs-zht", "s", "t", "1;1", "2;2")], "de-en": [group("de-en", "d", "e", "1;1")]},
    )
    candidates, _ = rows(cache, pairs, include_staged=True)
    reviews = {
        candidate["provenance"]["source_detail"]["review_key"]: replace(
            review(candidate, source_lang="de" if candidate["pair"] == "en-de" else "zh-Hant"),
            work_url=f"https://globalvoices.org/reviewed-{position}/",
        ) for position, candidate in enumerate(candidates)
    }
    gv_review = tmp_path / "gv-review.json"
    gv_review.write_bytes(encode({"inputs": gv_pins, "reviews": {key: asdict(rv) for key, rv in reviews.items()}}).encode("utf-8"))

    dump_dir = tmp_path / "dumps"
    dump_dir.mkdir()
    fr = "La première étude compte 128 relevés dans les environs du village. Le comité confirme les mesures."
    de = "Die erste Studie zählt 128 Messungen in der Umgebung des Dorfes. Der Ausschuss bestätigt die Ergebnisse."
    lane = ("fr", "de")
    proof = _proof(1, [fr], [de], lane)
    for side in ("source", "target"):
        proof[side]["shadow_blocks"] = []
    inventory, dump_pins, evidence, evidence_sha = _inputs(
        dump_dir, {AGGREGATE: [_section(1, "0", fr, de, lane=lane)]}, [proof],
    )
    index = dump_dir / "index.html"
    index.write_text("\n".join(f'<a href="{name}">{name}</a> 25-Dec-2026 15:37 {size}'
                               for name, size in inventory.sizes.items()), encoding="utf-8", newline="\n")
    wm_review = tmp_path / "cx-review.json"
    wm_review.write_bytes(encode({"release": inventory.release, "index_sha256": inventory.sha256,
                                  "dumps": {pin.name: pin.sha256 for _, pin in dump_pins},
                                  "evidence_sha256": evidence_sha}).encode("utf-8"))
    par3, *_ = _par3_rows(tmp_path)
    pinned_config, base, out = prepare(tmp_path, monkeypatch, [row("short", "original", "de"), par3])
    pins = json.loads(pinned_config.read_bytes())["pairwise_negatives"]["base"]
    cfg = json.loads(CONFIG.read_bytes())
    if unaffordable:
        monkeypatch.setattr(final, "CAP", 1)
        cfg["judge_cap_nanousd"] = 1
    expanded = tmp_path / "expanded-real"
    cfg["pipeline"]["original_base"] = pins
    _pin_holdouts(cfg, tmp_path / "external-holdouts.jsonl")
    cfg["pipeline"]["paths"].update(original_manifest=str(base), out_dir=str(out), expanded_base_dir=str(expanded),
                                    hf_staging_dir=str(tmp_path / "private-staging"))
    cfg["pipeline"]["source_imports"] = {
        "global_voices": {"cache_dir": str(cache), "review_file": str(gv_review), "review_sha256": file_digest(gv_review),
                          "pairs": list(pairs), "max_groups_per_pair": None},
        "wikimedia_cx": {"dump_dir": str(dump_dir), "index_file": str(index), "evidence_file": str(evidence),
                         "inventory_pins_file": str(wm_review), "inventory_pins_sha256": file_digest(wm_review)},
    }
    cfg_path = tmp_path / "real-run.json"
    cfg_path.write_bytes(encode(cfg).encode("utf-8"))

    def cli(mode, *args):
        return final.main([mode, "--config", str(cfg_path), *args])

    assert cli("append") == 0
    manifest_path = expanded / "manifest.json"
    receipt = json.loads(manifest_path.read_bytes())
    assert receipt["rows_by_source"] == {"multi_eurlex": 1, "par3": 1, "global_voices": 2, "wikimedia_cx": 1}
    base_rows = [json.loads(line) for line in (expanded / receipt["output"]["file"]).read_bytes().splitlines()]
    directed = next(row for row in base_rows if row["source"] == "global_voices")
    with pytest.raises(StageError, match="malformed or mixed"):
        normalize(directed | {"sides": [side | {"role": "source_publication"} for side in directed["sides"]]})
    assert receipt["source_imports"]["wikimedia_cx"]["receipt"]["inputs"]["evidence_sha256"] == evidence_sha
    assert cli("verify-base", "--confirm-base-sha256", file_digest(manifest_path)) == 0
    capsys.readouterr()
    assert cli("plan") == 2  # Deliberate MQM quota insufficiency must not block offline rule triplets.
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["pool_pairs_by_source"] == receipt["rows_by_source"]
    assert summary["mqm_source"] == "multi_eurlex"
    assert "selection_shortfall" in summary["live_blockers"]
    assert ("minimum_mandatory_set_exceeds_cap" in summary["live_blockers"]) == unaffordable
    calls = []

    class OfflineRtt:
        identity = {"provider": "offline_fixture"}

        def status(self, _):
            return "ready"

        def translate(self, source, target, text):
            calls.append((source, target))
            return text

    actual_build = final.pool.build_pool

    def offline_build(*args, **kwargs):
        kwargs.pop("packages", None)
        return actual_build(*args, **kwargs, backend=OfflineRtt())

    def no_paid(*args):
        pytest.fail(f"blocked run opened paid transport with {len(args)} argument(s)")

    monkeypatch.setattr(final.pool, "build_pool", offline_build)
    monkeypatch.setattr(final.judge, "StandardResponses", no_paid)
    with pytest.raises(StageError, match="confirmation hash"):
        final.run(cfg_path, manifest_path, out, "plan", packages=tmp_path, preview_sha="0" * 64)
    preview_path = out / "preview.json"
    exact_preview = preview_path.read_bytes()
    interrupted = json.loads(exact_preview)
    interrupted["generation"]["status"] = "interrupted"
    preview_path.write_bytes(encode(interrupted).encode())
    with pytest.raises(StageError, match="completed rules-only preview"):
        final.run(cfg_path, manifest_path, out, "plan", packages=tmp_path, preview_sha=file_digest(preview_path))
    preview_path.write_bytes(exact_preview)
    assert not calls
    # A correct approval of the full rules-only preview is enough for local RTT, not for sealing.
    assert cli("plan", "--argos-packages-dir", str(tmp_path), "--confirm-preview-sha256", file_digest(preview_path)) == 0
    plan = json.loads((out / "offline-plan.json").read_bytes())
    assert calls and plan["generation"]["paid_calls"] == 0
    assert plan["live_blockers"] == summary["live_blockers"]
    with pytest.raises(StageError, match="unresolved blockers"):
        final.run(cfg_path, manifest_path, out, "seal", state_dir=tmp_path / "reservation-state",
                  offline_sha=file_digest(out / "offline-plan.json"))
    assert not (out / "plan.json").exists()
    with pytest.raises(StageError, match="missing or nonregular plan.json"):
        final.run(cfg_path, manifest_path, out, "submit", state_dir=tmp_path / "reservation-state",
                  plan_sha=file_digest(out / "offline-plan.json"))
    assert cli("build") == cli("verify-synthetic") == 0
    synthetic = json.loads((out / "synthetic-manifest.json").read_bytes())
    assert cli("export-synthetic", "--confirm-synthetic-sha256", synthetic["artifact"]["sha256"]) == 0
    data = [json.loads(line) for line in (out / synthetic["artifact"]["file"]).read_bytes().splitlines()]
    for pair, expected in (("zh-Hans-zh-Hant", (" ".join(traditional), " ".join(simplified))),
                           ("en-de", (german_original, TEXT)), ("fr-de", (fr, de))):
        subset = [t for t in data if t["source_kind"] != "multi_eurlex" and t["pair"] == pair]
        assert subset
        assert all((t["source"]["text"], t["positive"]["text"]) == expected and t["split"] == "train"
                   and t["preference"] is None and t["negative"]["text"] != expected[1] for t in subset)
    gv = next(t for t in data if t["pair"] == "zh-Hans-zh-Hant")
    gv_detail = gv["provenance"]["source_detail"]
    rv = reviews[gv_detail["review_key"]]
    assert (gv["source"]["language"], gv["positive"]["language"]) == ("zh-Hant", "zh-Hans")
    assert (gv["source"]["role"], gv["positive"]["role"]) == ("source_publication", "human_translation")
    assert gv_detail["rights_evidence_sha256"] == sha256(rv.rights_evidence.encode()).hexdigest()
    wiki = next(t for t in data if t["source_kind"] == "wikimedia_cx")
    assert (wiki["pair"], wiki["source"]["role"], wiki["positive"]["role"]) == ("fr-de", "original_source", "published_target")
    assert wiki["provenance"]["source_detail"]["published_target"]["revision_id"] == "101"
    literary = [t for t in data if t["source_kind"] == "par3"]
    assert literary and all(t["source"] == par3["sides"][0] and t["positive"]["text"] == par3["sides"][1]["text"]
                            and t["positive"]["role"] == "human_english_alternative" for t in literary)
    staged_dir = tmp_path / "private-staging" / "synthetic-rules"
    staged_receipt = json.loads((staged_dir / "manifest.json").read_bytes())
    staged = [json.loads(line) for line in (staged_dir / staged_receipt["training"]["file"]).read_bytes().splitlines()]
    assert {row["source_kind"] for row in staged} == {"global_voices", "wikimedia_cx"}
    assert all("provenance" not in row and rv.rights_evidence not in encode(row) for row in staged)
    staged_wiki = next(row for row in staged if row["source_kind"] == "wikimedia_cx")
    assert set(staged_wiki["attribution"]["section_corroboration"][0]) == {"method", "evidence_sha256"}
