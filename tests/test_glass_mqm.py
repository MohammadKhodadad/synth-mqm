import json

import pytest

from synth_mqm import pairwise_mqm_judge as judge
from synth_mqm import pairwise_token_base as base
from synth_mqm.glass_mqm import plan_mqm
from synth_mqm.pairwise_mqm_cohort import PUBLIC_SNAPSHOT
from synth_mqm.pairwise_negatives import EVIDENCE, StageError, fingerprint


def config(tiers, methods):
    return {"mqm": {
        "enabled": True, "blind": True, "split": "train", "source": "multi_eurlex",
        "lanes": ["de", "es", "fr", "pt"], "allow_bundles": False,
        "quotas": tiers, "candidate_quotas": methods, "score_original": True,
        "max_cost_usd": 5, "require_approval": True,
    }}


def row(work, count=512, lang="de", *, excerpt=False):
    repo, revision, path = PUBLIC_SNAPSHOT
    provenance = {
        "repo": repo, "revision": revision, "path": path, "raw_location": {"member": "train.jsonl"},
        "source_detail": {"coordinate": "raw_line", "celex_id": work},
        "work_fingerprint": fingerprint(("multi_eurlex", work)), "constituents": [{"key": int(excerpt)}],
    }
    sides = [{"language": "en", "role": "official_version", "text": f"Official act {work}."},
             {"language": lang, "role": "official_version", "text": "Official target."}]
    return base._record("multi_eurlex", sides, "excerpt" if excerpt else "full_document", EVIDENCE,
                        provenance, False, (20, count))


def variant(text, method="rule_sparse"):
    return {"method": method, "text": text, "status": "ok"}


def test_plan_uses_cheapest_global_assignment_and_blind_paired_estimates():
    cfg = config({"short": 1, "medium": 1}, {"rule_sparse": 1, "rtt_multi_hop": 1})
    a, b = row("A", excerpt=True), row("B", 513, "es")
    groups = [(a, [variant("a"), variant("aa", "rtt_multi_hop")]),
              (b, [variant("bbb"), variant("b" * 200, "rtt_multi_hop")]),
              (row("C"), [variant("c" * 100, "rtt_multi_hop")])]
    plan = plan_mqm(iter(groups), cfg)
    assert plan == plan_mqm(reversed(groups), cfg)
    assert not plan["blocked"]
    assert {o["pair_id"]: o["method"] for o in plan["assignments"]} == {a["id"]: "rtt_multi_hop", b["id"]: "rule_sparse"}
    expected = sum(judge.Request("en", r["sides"][1]["language"], r["sides"][0]["text"], t).estimate()["reserve_nanousd"]
                   for r, text in [(a, "aa"), (b, "bbb")] for t in ["Official target.", text])
    assert plan["budget"]["reserve_nanousd"] == expected
    assert plan["budget"]["requests"] == 4
    assert "Official" not in json.dumps(plan)
    cfg["mqm"]["max_cost_usd"] = judge.usd(expected)
    assert not plan_mqm(groups, cfg)["blocked"]
    cfg["mqm"]["max_cost_usd"] = judge.usd(expected - 1)
    blocked = plan_mqm(groups, cfg)
    assert blocked["blocked"] and blocked["budget"]["over_budget"]
    cfg["mqm"]["max_cost_usd"] = 6
    with pytest.raises(StageError, match="budget"):
        plan_mqm(groups, cfg)


def test_one_choice_per_pair_and_unusable_candidates_leave_shortfalls():
    cfg = config({"long": 2}, {"rule_sparse": 1, "rule_medium": 1})
    plan = plan_mqm([
        (row("A", 2049, "pt"), [variant("a"), variant("bb", "rule_medium")]),
        (row("B", 8192, "fr"), [variant("Official target."), variant("é" * 150_000),
                                {"method": "rule_medium", "status": "no_candidate"}]),
    ], cfg)
    assert plan["blocked"] and len(plan["assignments"]) == 1
    assert plan["shortfalls"] == {"tiers": {"long": 1}, "methods": {"rule_medium": 1}}
    assert plan["candidate_exclusions"] == {"empty_or_unchanged": 1, "candidate_input_limit": 1, "no_candidate": 1}


def test_default_full_quota_does_not_bypass_five_dollar_cap():
    cfg = config({"short": 100, "medium": 200, "long": 300}, {
        "rule_sparse": 100, "rule_medium": 120, "rule_heavy": 140,
        "rtt_multi_hop": 120, "rtt_low_resource": 120,
    })
    methods = (m for m, n in cfg["mqm"]["candidate_quotas"].items() for _ in range(n))
    groups = ((row(str(i), count), [variant("changed" * 7000 if count == 8192 else "changed", method)])
              for i, (count, method) in enumerate(zip([512] * 100 + [2048] * 200 + [8192] * 300, methods, strict=True)))
    plan = plan_mqm(groups, cfg)
    assert plan["shortfalls"] == {"tiers": {}, "methods": {}}
    assert plan["budget"]["requests"] == 1200
    assert plan["blocked"] and plan["budget"]["reserve_nanousd"] > 5_000_000_000


def test_only_native_screened_legal_train_pairs():
    cfg = config({"long": 1}, {"rule_sparse": 1})
    native = row("A", 2049)
    rows = [native | {"split": "validation"}, native | {"split": "test"}, native | {"source": "par3"},
            native | {"origin": base.BUNDLE}, native | {"merged": True}, row("B", 2049, excerpt=True),
            row("C", 2049, "it"), native | {"alignment_evidence": "unverified"},
            native | {"provenance": native["provenance"] | {"revision": "unverified"}},
            native | {"sides": native["sides"][::-1]}]
    plan = plan_mqm(((r, [variant("changed")]) for r in rows), cfg)
    assert plan["blocked"] and not plan["assignments"]
    assert sum(plan["exclusions"].values()) == len(rows)


def test_rejects_word_length_stale_tier_and_duplicate_pairs():
    cfg = config({"short": 1}, {"rule_sparse": 1})
    native = row("A")
    for invalid in [native | {"length": {"unit": "english_words", "count": 1}}, native | {"tier": "medium"}]:
        with pytest.raises(StageError, match="token"):
            plan_mqm([(invalid, [variant("changed")])], cfg)
    with pytest.raises(StageError, match="duplicate"):
        plan_mqm([(native, [variant("changed")])] * 2, cfg)
