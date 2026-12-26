"""Offline tests for flexible perturbation strength tiers (rule-based + LLM; no network/API)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_perturbation_triplets import (  # noqa: E402
    LLM_TEST_OPS,
    _FakeLLMBackend,
    _llm_unit_fixture,
    _write_llm_replay_fixture,
)
from test_triplets import (  # noqa: E402
    LANGS,
    TEXTS,
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
)

from synth_mqm import evaluate_triplets, triplets  # noqa: E402
from synth_mqm.perturb import split_sentences  # noqa: E402
from synth_mqm.scoring import error_weight  # noqa: E402

LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"
DTEST_OPS = ["punct_delete", "sentence_delete", "sentence_duplicate", "num_swap"]
LLM_TEST_OPS_4 = list(LLM_TEST_OPS)


def _base_cfg(**extra):
    cfg = {
        "name": "toy-strength",
        "languages": list(LANGS),
        "seed": 13,
        "acquisition": {
            "source": "wikipedia_pages",
            "titles": ["Test Article"],
            "topics": {"Test Article": "t"},
            "fallback_titles": [],
            "fetch_missing": True,
            "min_interval_sec": 0.0,
            "min_words": 8,
            "max_words": 500,
        },
        "triplets": {
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "negatives_per_positive": 2,
            "negative_ops": list(DTEST_OPS),
        },
    }
    cfg.update(extra)
    return cfg


def _load_cfg(tmp_path, cfg, name="cfg.json"):
    p = tmp_path / name
    p.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return triplets.load_triplets_config(p)


def _mini_base_fixture():
    langs = ["en", "fr", "de"]
    anchors = []
    base_rows = []
    for title, aid in (("Test Article", "en:test-article"), ("Second Article", "en:second-article")):
        docs = {}
        for lg in langs:
            docs[lg] = {"doc_id": f"{aid}:{lg}", "text": TEXTS[title][lg], "title": title,
                        "url": f"https://{lg}.wikipedia.org/wiki/{title}", "revision_id": 1,
                        "timestamp": "2026-12-16T12:00:00Z"}
        anchors.append({"anchor_id": aid, "topic": "t", "docs": docs})
        for lg in langs:
            base_rows.append({
                "record_id": f"{aid}:{lg}:human", "anchor_id": aid, "lang": lg, "base_tier": "human",
                "doc_id": f"{aid}:{lg}", "topic": "t", "title": title,
                "url": f"https://{lg}.wikipedia.org/wiki/{title}", "revision_id": 1,
                "timestamp": "2026-12-16T12:00:00Z", "candidate_text": TEXTS[title][lg],
            })
    return anchors, base_rows, langs


# ------------------------------------------------------------------------------------------------
# Config validation + allocation
# ------------------------------------------------------------------------------------------------


def test_strength_tiers_config_validation_multi_edges_and_legacy_unchanged(tmp_path):
    raw = _base_cfg()
    raw["multi_perturbation"] = {
        "enabled": True,
        "strength_tiers": {
            "sparse": {"errors": [1, 2], "count": 5},
            "medium": {"errors": [3, 3], "count": 2, "distinct_sentences": True},
        },
        "ops": list(DTEST_OPS), "seed": 7,
    }
    raw["triplets"]["negative_ops"] = list(DTEST_OPS)
    cfg = _load_cfg(tmp_path, raw)
    mp = cfg["multi_perturbation"]
    assert mp == {
        "enabled": True,
        "strength_tiers": {
            "sparse": {"errors": [1, 2], "count": 5, "distinct_sentences": False},
            "medium": {"errors": [3, 3], "count": 2, "distinct_sentences": True},
        },
        "ops": list(DTEST_OPS), "seed": 7,
    }
    assert "counts" not in mp and "count" not in mp
    assert cfg["triplets"]["negative_ops"] == DTEST_OPS
    assert triplets.is_strength_tiers_mode(cfg) is True
    assert triplets.is_counts_mode(cfg) is False
    assert triplets.strength_tier_targets(mp["strength_tiers"]) == {
        "sparse": {1: 3, 2: 2}, "medium": {3: 2},
    }
    # Omitted negative_ops derives from multi ops in strength mode.
    raw2 = copy.deepcopy(raw)
    raw2["triplets"].pop("negative_ops")
    assert _load_cfg(tmp_path, raw2, "c2.json")["triplets"]["negative_ops"] == DTEST_OPS

    # Allocation rule exact (ascending remainder rule).
    assert triplets.allocate_tier_count(1, 1, 2) == {1: 1, 2: 0}
    assert triplets.allocate_tier_count(10, 1, 3) == {1: 4, 2: 3, 3: 3}
    assert triplets.allocate_tier_count(40, 3, 5) == {3: 14, 4: 13, 5: 13}
    assert sum(triplets.allocate_tier_count(0, 1, 5).values()) == 0
    # All-zero tiers valid.
    z = copy.deepcopy(raw2)
    z["multi_perturbation"]["strength_tiers"]["sparse"]["count"] = 0
    z["multi_perturbation"]["strength_tiers"]["medium"]["count"] = 0
    zc = _load_cfg(tmp_path, z, "zero.json")
    assert sum(t["count"] for t in zc["multi_perturbation"]["strength_tiers"].values()) == 0

    # Legacy/counts configs unchanged and mutually exclusive.
    legacy = _load_cfg(tmp_path, _base_cfg(multi_perturbation={
        "enabled": True, "count": 4, "min_errors": 2, "max_errors": 3,
        "ops": list(DTEST_OPS), "seed": 13,
    }), "legacy.json")
    assert legacy["multi_perturbation"]["count"] == 4 and "strength_tiers" not in legacy["multi_perturbation"]
    counts = _load_cfg(tmp_path, _base_cfg(multi_perturbation={
        "enabled": True, "counts": {"1": 2, "2": 1}, "ops": list(DTEST_OPS), "seed": 13,
    }, triplets={"negative_ops": list(DTEST_OPS), "negatives_per_positive": 2, "source_roles": ["human", "better"], "positive_tiers": ["human", "better"], "pairs_per_anchor": 4}), "counts.json")
    assert triplets.is_counts_mode(counts) is True and not triplets.is_strength_tiers_mode(counts)

    def _bad_mut(mutate, match):
        b = copy.deepcopy(raw)
        b["triplets"]["negative_ops"] = list(DTEST_OPS)
        mutate(b)
        with pytest.raises(ValueError, match=match):
            _load_cfg(tmp_path, b, "bad.json")

    _bad_mut(lambda b: b["multi_perturbation"].update({"counts": {"1": 1}}), "cannot be combined with counts/legacy")
    _bad_mut(lambda b: b["multi_perturbation"].update({"count": 1}), "cannot be combined with counts/legacy")
    _bad_mut(lambda b: b["multi_perturbation"].update({"min_errors": 2}), "cannot be combined with counts/legacy")
    _bad_mut(lambda b: b["multi_perturbation"].update({"max_errors": 3}), "cannot be combined with counts/legacy")
    _bad_mut(lambda b: b["multi_perturbation"].update({"strength_tiers": {}}), "strength_tiers must be a non-empty")
    _bad_mut(lambda b: b["multi_perturbation"].update({"strength_tiers": []}), "strength_tiers must be a non-empty")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"": {"errors": [1, 1], "count": 1}}), "tier names must be non-empty")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({" light": {"errors": [1, 1], "count": 1}}), "tier names must be non-empty")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"light tier": {"errors": [1, 1], "count": 1}}), "tier names must be non-empty")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": []}), r"strength_tiers\['x'\] must be a JSON object")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 1]}}), "missing key")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 1], "count": 1, "bogus": 1}}), "unknown multi_perturbation.strength_tiers")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [0, 1], "count": 1}}), "1 <= lo <= hi <= len\\(ops\\)")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [2, 1], "count": 1}}), "1 <= lo <= hi <= len\\(ops\\)")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 9], "count": 1}}), "1 <= lo <= hi <= len\\(ops\\)")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1], "count": 1}}), "two-integer list")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 2, 3], "count": 1}}), "two-integer list")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1.0, 2], "count": 1}}), "entries must be integers")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [True, 2], "count": 1}}), "entries must be integers")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 2], "count": None}}), "count must be an integer >= 0")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 2], "count": "all"}}), "count must be an integer >= 0")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 2], "count": -1}}), "count must be an integer >= 0")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 2], "count": True}}), "count must be an integer >= 0")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 2], "count": 1.0}}), "count must be an integer >= 0")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"x": {"errors": [1, 2], "count": 1, "distinct_sentences": "yes"}}), "distinct_sentences must be a boolean")
    _bad_mut(lambda b: b["multi_perturbation"]["strength_tiers"].update({"overlap": {"errors": [2, 4], "count": 1}}), "pairwise disjoint")
    _bad_mut(lambda b: b["triplets"].update({"negative_ops": ["punct_delete", "sentence_delete"]}), "negative_ops must equal multi_perturbation.ops in strength-tier mode")
    # Duplicate JSON keys rejected at parse time.
    dup = tmp_path / "dup-strength.json"
    dup.write_text('{"name":"x","languages":["en","fr"],"seed":13,"acquisition":{"titles":["A"]},'
                   '"multi_perturbation":{"enabled":true,"ops":["char_typo"],"seed":13,'
                   '"strength_tiers":{"a":{"errors":[1,1],"count":1},"a":{"errors":[2,2],"count":1}}}}',
                   encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        triplets.load_triplets_config(dup)


def test_strength_tiers_config_validation_llm_edges_and_legacy_unchanged(tmp_path):
    base = _base_cfg()
    raw = copy.deepcopy(base)
    raw["llm_perturbation"] = {
        "enabled": True,
        "strength_tiers": {
            "sparse": {"edits": [1, 2], "count": 7},
            "medium": {"edits": [3, 4], "count": 2},
        },
        "ops": list(LLM_TEST_OPS_4), "seed": 13, "verify": True, "base_tier": "better",
    }
    cfg = _load_cfg(tmp_path, raw, "llm-strength.json")
    lp = cfg["llm_perturbation"]
    assert lp == {
        "enabled": True,
        "strength_tiers": {
            "sparse": {"edits": [1, 2], "count": 7},
            "medium": {"edits": [3, 4], "count": 2},
        },
        "ops": list(LLM_TEST_OPS_4), "seed": 13, "verify": True, "base_tier": "better",
    }
    assert "counts" not in lp
    assert triplets.is_llm_strength_tiers_mode(cfg) is True
    # Existing counts and disabled configs unchanged.
    old = _load_cfg(tmp_path, _base_cfg(llm_perturbation={
        "enabled": True, "counts": {"1": 2, "2": 1}, "ops": list(LLM_TEST_OPS_4), "seed": 13,
        "verify": True, "base_tier": "better",
    }), "llm-counts.json")
    assert old["llm_perturbation"]["counts"] == {"1": 2, "2": 1}
    assert not triplets.is_llm_strength_tiers_mode(old)
    off = _load_cfg(tmp_path, _base_cfg(llm_perturbation={
        "enabled": False, "ops": list(LLM_TEST_OPS_4), "seed": 13, "verify": True, "base_tier": "better",
    }), "llm-off.json")
    assert off["llm_perturbation"]["counts"] == {}
    assert not triplets.is_llm_strength_tiers_mode(off)

    def _bad(mutate, match):
        b = copy.deepcopy(raw)
        mutate(b)
        with pytest.raises(ValueError, match=match):
            _load_cfg(tmp_path, b, "bad-llm.json")

    _bad(lambda b: b["llm_perturbation"].update({"counts": {"1": 1}}), "cannot be combined with counts")
    _bad(lambda b: b["llm_perturbation"].update({"strength_tiers": {}}), "strength_tiers must be a non-empty")
    _bad(lambda b: b["llm_perturbation"].update({"strength_tiers": []}), "strength_tiers must be a non-empty")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"": {"edits": [1, 1], "count": 1}}), "tier names must be non-empty")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"bad name": {"edits": [1, 1], "count": 1}}), "tier names must be non-empty")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": []}), r"strength_tiers\['x'\] must be a JSON object")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1, 1]}}), "missing key")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1, 1], "count": 1, "distinct_sentences": True}}), "unknown llm_perturbation.strength_tiers")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [0, 1], "count": 1}}), "1 <= lo <= hi <= len\\(ops\\)")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [2, 1], "count": 1}}), "1 <= lo <= hi <= len\\(ops\\)")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1, 9], "count": 1}}), "1 <= lo <= hi <= len\\(ops\\)")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1], "count": 1}}), "two-integer list")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1.0, 2], "count": 1}}), "entries must be integers")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [True, 2], "count": 1}}), "entries must be integers")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1, 2], "count": -1}}), "count must be an integer >= 0")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1, 2], "count": "all"}}), "count must be an integer >= 0")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1, 2], "count": 1.0}}), "count must be an integer >= 0")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"x": {"edits": [1, 2], "count": False}}), "count must be an integer >= 0")
    _bad(lambda b: b["llm_perturbation"]["strength_tiers"].update({"overlap": {"edits": [2, 3], "count": 1}}), "pairwise disjoint")
    # zero counts allowed including all-zero.
    z = copy.deepcopy(raw)
    for t in z["llm_perturbation"]["strength_tiers"].values():
        t["count"] = 0
    zc = _load_cfg(tmp_path, z, "llm-zero.json")
    assert sum(t["count"] for t in zc["llm_perturbation"]["strength_tiers"].values()) == 0


def test_v3_config_strength_tiers_and_v1_v2_snapshots(tmp_path):
    v3_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json").read_text(encoding="utf-8"))
    v2_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang.json").read_text(encoding="utf-8"))
    v1_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v1.json").read_text(encoding="utf-8"))
    assert v3_raw["name"] == "triplets-8lang-5docs-v3"
    assert v3_raw["multi_perturbation"]["strength_tiers"] == {
        "sparse": {"errors": [1, 2], "count": 1000},
        "medium": {"errors": [3, 5], "count": 600, "distinct_sentences": True},
        "heavy": {"errors": [6, 8], "count": 300, "distinct_sentences": True},
    }
    assert "counts" not in v3_raw["multi_perturbation"]
    assert v3_raw["llm_perturbation"]["strength_tiers"] == {
        "sparse": {"edits": [1, 2], "count": 80},
        "medium": {"edits": [3, 5], "count": 40},
        "heavy": {"edits": [6, 8], "count": 20},
    }
    assert "counts" not in v3_raw["llm_perturbation"]
    # Other kernels equal v2 (except explicit v3 policy keys); RTT v3 selection config remains as before.
    for key in ("languages", "seed", "acquisition", "multi_perturbation", "triplets", "llm", "output"):
        if key == "multi_perturbation":
            continue
        if key == "triplets":
            assert v3_raw["triplets"]["exclude_noop_better"] is True
            v3_trip = {k: v for k, v in v3_raw["triplets"].items() if k != "exclude_noop_better"}
            assert v3_trip == v2_raw["triplets"], key
        else:
            assert v3_raw[key] == v2_raw[key], key
    assert v3_raw["multi_perturbation"]["ops"] == v2_raw["multi_perturbation"]["ops"]
    assert v3_raw["multi_perturbation"]["enabled"] == v2_raw["multi_perturbation"]["enabled"]
    assert v3_raw["llm_perturbation"]["ops"] == v2_raw["llm_perturbation"]["ops"]
    assert v3_raw["llm_perturbation"]["verify"] is True and v3_raw["llm_perturbation"]["base_tier"] == "better"
    assert v3_raw["rtt_perturbation"]["selection"]["density_tiers"] == {
        "light": {"fraction": [0.02, 0.05], "count": 1},
        "medium": {"fraction": [0.05, 0.1], "count": 2},
        "heavy": {"fraction": [0.1, 0.2], "count": 1},
    }
    assert v3_raw["rtt_perturbation"]["types"]["single"]["count"] == 4
    # v2 and v1 unchanged.
    assert v2_raw["name"] == "triplets-8lang-5docs-v2"
    assert v2_raw["multi_perturbation"]["counts"] == {"1": "all", "2": 1000, "3": 500, "4": 250}
    assert v2_raw["llm_perturbation"]["counts"] == {"1": 140, "2": 70}
    assert "strength_tiers" not in v2_raw["multi_perturbation"] and "strength_tiers" not in v2_raw["llm_perturbation"]
    assert v1_raw["name"] == "triplets-8lang-5docs-v1"
    assert "strength_tiers" not in v1_raw.get("multi_perturbation", {})
    # v3 loads and validates with exact disjoint ranges/targets.
    cfg3 = _load_cfg(tmp_path, v3_raw, "v3.json")
    assert triplets.is_strength_tiers_mode(cfg3) and triplets.is_llm_strength_tiers_mode(cfg3)
    assert triplets.strength_tier_targets(cfg3["multi_perturbation"]["strength_tiers"]) == {
        "sparse": {1: 500, 2: 500},
        "medium": {3: 200, 4: 200, 5: 200},
        "heavy": {6: 100, 7: 100, 8: 100},
    }
    assert triplets.strength_tier_targets(cfg3["llm_perturbation"]["strength_tiers"]) == {
        "sparse": {1: 40, 2: 40},
        "medium": {3: 14, 4: 13, 5: 13},
        "heavy": {6: 7, 7: 7, 8: 6},
    }


# ------------------------------------------------------------------------------------------------
# Distinct-sentence helper / deterministic generation
# ------------------------------------------------------------------------------------------------


def test_errors_in_distinct_sentences_latin_cjk_zero_length():
    text = "First sentence has a number here today. Second sentence has another number here today. Third sentence closes it."
    sents = split_sentences(text)
    assert len(sents) == 3
    def _err(span_start, span_end, span_text):
        return {"span_start": span_start, "span_end": span_end, "span_text": span_text}
    # One error in each of two distinct sentences -> true.
    e1 = _err(sents[0].start, sents[0].start + 5, text[sents[0].start:sents[0].start + 5])
    e2 = _err(sents[1].start, sents[1].start + 6, text[sents[1].start:sents[1].start + 6])
    assert triplets.errors_in_distinct_sentences(text, [e1, e2]) is True
    # Two errors in same sentence -> false.
    e3 = _err(sents[0].start + 6, sents[0].start + 12, text[sents[0].start + 6:sents[0].start + 12])
    assert triplets.errors_in_distinct_sentences(text, [e1, e3]) is False
    # Zero-length deletion points in distinct sentences -> true; same -> false.
    z1 = _err(sents[0].start + 3, sents[0].start + 3, "")
    z2 = _err(sents[1].start + 4, sents[1].start + 4, "")
    z3 = _err(sents[0].start + 7, sents[0].start + 7, "")
    assert triplets.errors_in_distinct_sentences(text, [z1, z2]) is True
    assert triplets.errors_in_distinct_sentences(text, [z1, z3]) is False
    # CJK sentence splitting.
    cjk = "边际成本是总成本随产量增加一个单位而发生的变化。1998年，牛津委员会发布了一份关于生产成本的详细报告。经济学家经常使用这个概念。"
    cs = split_sentences(cjk)
    assert len(cs) >= 2
    c1 = _err(cs[0].start + 1, cs[0].start + 3, cjk[cs[0].start + 1:cs[0].start + 3])
    c2 = _err(cs[1].start + 1, cs[1].start + 3, cjk[cs[1].start + 1:cs[1].start + 3])
    assert triplets.errors_in_distinct_sentences(cjk, [c1, c2]) is True
    assert triplets.errors_in_distinct_sentences(cjk, [c1, _err(cs[0].start + 5, cs[0].start + 6, cjk[cs[0].start + 5:cs[0].start + 6])]) is False


def test_deterministic_strength_generation_tiers_distinct_sentences_and_stats():
    anchors, base_rows, langs = _mini_base_fixture()
    ops = list(DTEST_OPS)
    raw_mcfg = {
        "enabled": True,
        "strength_tiers": {
            "sparse": {"errors": [1, 2], "count": 11},
            "medium": {"errors": [3, 3], "count": 5, "distinct_sentences": True},
        },
        "ops": ops, "seed": 13,
    }
    cfg = {"multi_perturbation": raw_mcfg}
    rows, info = triplets.build_strength_tier_negative_rows(anchors, base_rows, langs, cfg, 13)
    rows2, info2 = triplets.build_strength_tier_negative_rows(anchors, base_rows, langs, cfg, 13)
    assert rows == rows2 and info == info2
    assert info["mode"] == "strength_tiers"
    assert info["multi_perturbation"]["mode"] == "strength_tiers"
    assert info["strength_tiers_config"]["sparse"]["errors"] == [1, 2]
    assert info["per_n"] is info["multi_perturbation"]["per_n"]
    assert info["per_tier"] is info["multi_perturbation"]["per_tier"]
    # Allocation: 11 across 1..2 => 6/5; 5 across n=3 => 5.
    sp = info["per_tier"]["sparse"]
    assert sp["requested_by_n"] == {"1": 6, "2": 5}
    assert sp["requested"] == 11 and sp["generated"] == len([r for r in rows if r["perturbation_tier"] == "sparse"])
    med = info["per_tier"]["medium"]
    assert med["requested_by_n"] == {"3": 5} and med["distinct_sentences"] is True
    assert med["requested"] == 5 and med["generated"] == len([r for r in rows if r["perturbation_tier"] == "medium"])
    assert med["generated"] <= 5 and med["shortfall"] == 5 - med["generated"]
    # distinct_sentences filter active: medium skips include not_distinct_sentences and every accepted row passes.
    assert "not_distinct_sentences" in (med["skip_counts"] or {})
    for r in rows:
        tier = r["perturbation_tier"]
        tinfo = info["per_tier"][tier]
        assert r["annotations"]["label_status"] == "gold_by_construction"
        assert r["candidate_kind"] == "perturbed"
        assert r["provenance"]["selection"] == "strength_tiers"
        assert r["provenance"]["perturbation_tier"] == tier
        assert r["provenance"]["tier_errors_range"] == tinfo["errors_range"]
        assert r["provenance"]["distinct_sentences"] == tinfo["distinct_sentences"]
        k = r["n_injected_errors"]
        assert tinfo["errors_range"][0] <= k <= tinfo["errors_range"][1]
        assert r["complexity"] == ("single" if k == 1 else "multi")
        assert len(r["perturbation_ops"]) == len(r["annotations"]["errors"]) == k
        assert r["perturbation_ops"] == sorted(r["perturbation_ops"], key=ops.index)
        assert r["perturbation"] == ("+".join(r["perturbation_ops"]) if k >= 2 else r["perturbation_ops"][0])
        errs = r["annotations"]["errors"]
        for e in errs:
            assert e["weight"] == error_weight(e["category"], e["subcategory"], e["severity"])
            s0, e0 = e["span_start"], e["span_end"]
            assert 0 <= s0 <= e0 <= len(r["candidate_text"])
            assert r["candidate_text"][s0:e0] == e["span_text"]
        assert abs(r["annotations"]["scores"]["penalty_total"] - sum(e["weight"] for e in errs)) < 1e-9
        if tinfo["distinct_sentences"]:
            assert triplets.errors_in_distinct_sentences(r["candidate_text"], errs)
    # Global uniqueness: record ids, (base, op-subset), candidate text per base.
    assert len({r["record_id"] for r in rows}) == len(rows)
    subsets = set()
    texts_by_base: dict[str, set[str]] = {}
    for r in rows:
        key = (r["base_record_id"], tuple(r["perturbation_ops"]))
        assert key not in subsets
        subsets.add(key)
        texts = texts_by_base.setdefault(r["base_record_id"], set())
        assert r["candidate_text"] not in texts
        texts.add(r["candidate_text"])
    # Per-n stats exact and consistent with rows; skip counts include distinct filter rejections.
    for tname, tinfo in info["per_tier"].items():
        trows = [r for r in rows if r["perturbation_tier"] == tname]
        assert tinfo["generated"] == len(trows)
        assert sum(tinfo["generated_by_n"].values()) == len(trows)
        assert sum(int(v) for v in tinfo["per_base_counts"].values()) == len(trows)
        assert sum(tinfo["per_base_attempts"].values()) == tinfo["attempts_total"]
        assert tinfo["attempts_total"] == sum(st["attempts_total"] for st in tinfo["by_n"].values())
        for n_key, st in tinfo["by_n"].items():
            nrows = [r for r in trows if str(r["n_injected_errors"]) == n_key]
            assert st["generated"] == len(nrows)
            assert st["requested"] == tinfo["requested_by_n"][n_key]
            assert st["shortfall"] == max(0, st["requested"] - st["generated"])
            assert st["attempts_total"] == st["generated"] + st["discarded_unselected"] + sum(st["skip_counts"].values())
            assert sum(st["per_base_attempts"].values()) == st["attempts_total"]
            assert sum(st["per_base_counts"].values()) == st["generated"]
            assert sum(st["per_base_combinations_attempted"].values()) == st["combinations_attempted"]
            assert st["total_possible_combinations"] == len(base_rows) * math.comb(len(ops), int(n_key))
            assert st["k_distribution"] == ({n_key: st["generated"]} if st["generated"] else {})
    assert sum(info["multi_perturbation"]["attempts_total"] for _ in [0]) == sum(
        st["attempts_total"] for st in info["per_tier"].values()
    )
    # All-zero enabled tiers: valid empty info/manifest shape.
    zcfg_m = copy.deepcopy(raw_mcfg)
    zcfg_m["strength_tiers"]["sparse"]["count"] = 0
    zcfg_m["strength_tiers"]["medium"]["count"] = 0
    zrows, zinfo = triplets.build_strength_tier_negative_rows(anchors, base_rows, langs, {"multi_perturbation": zcfg_m}, 13)
    assert zrows == [] and zinfo["multi_perturbation"]["total_generated"] == 0
    assert all(st["attempts_total"] == 0 and st["generated_by_n"] == {"1": 0, "2": 0} if name == "sparse"
               else st["generated_by_n"] == {"3": 0} for name, st in zinfo["per_tier"].items())
    # Disabled strength mode: no rows/no attempts.
    dcfg_m = copy.deepcopy(raw_mcfg)
    dcfg_m["enabled"] = False
    drows, dinfo = triplets.build_strength_tier_negative_rows(anchors, base_rows, langs, {"multi_perturbation": dcfg_m}, 13)
    assert drows == [] and dinfo["multi_perturbation"]["enabled"] is False
    assert all(st["generated"] == 0 and st["attempts_total"] == 0 for st in dinfo["per_tier"].values())
    # Shortfall/exhausted: too many requested rows exhaust valid pool honestly.
    big = copy.deepcopy(raw_mcfg)
    big["strength_tiers"]["medium"]["count"] = 999
    brows, binfo = triplets.build_strength_tier_negative_rows(anchors, base_rows, langs, {"multi_perturbation": big}, 13)
    bmed = binfo["per_tier"]["medium"]
    assert bmed["generated"] < 999 and bmed["shortfall"] == 999 - bmed["generated"] and bmed["exhausted"] is True
    assert all(triplets.errors_in_distinct_sentences(r["candidate_text"], r["annotations"]["errors"])
               for r in brows if r["perturbation_tier"] == "medium")


# ------------------------------------------------------------------------------------------------
# LLM strength generation (offline fake backend)
# ------------------------------------------------------------------------------------------------


def test_llm_strength_generation_offline_fake_backend_alloc_and_stats():
    anchors, base_rows, langs = _llm_unit_fixture()
    raw_lcfg = {
        "enabled": True,
        "strength_tiers": {
            "sparse": {"edits": [1, 2], "count": 4},
            "medium": {"edits": [3, 4], "count": 2},
        },
        "ops": list(LLM_TEST_OPS_4), "seed": 13, "verify": True, "base_tier": "better",
    }
    cfg = {"llm_perturbation": raw_lcfg}
    calls: list[dict] = []
    failures: list[dict] = []
    rows, info = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs, cfg, 13, calls=calls, failures=failures,
    )
    rows2, info2 = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs, cfg, 13,
    )
    assert rows == rows2 and info == info2
    assert info["mode"] == "strength_tiers" and "counts" not in info
    assert info["strength_tiers_config"] == {k: {"edits": v["edits"], "count": v["count"]} for k, v in raw_lcfg["strength_tiers"].items()}
    assert info["per_tier"]["sparse"]["requested_by_n"] == {"1": 2, "2": 2}
    assert info["per_tier"]["medium"]["requested_by_n"] == {"3": 1, "4": 1}
    assert info["per_tier"]["medium"]["generated_by_n"] == {"3": 1, "4": 1}
    assert info["per_n"] == {**info["per_tier"]["sparse"]["by_n"], **info["per_tier"]["medium"]["by_n"]}
    assert len(rows) == sum(st["generated"] for st in info["per_tier"].values())
    for r in rows:
        assert r["candidate_kind"] == "llm_perturbed"
        assert r["annotations"]["label_status"] == "llm_generated_pending_audit"
        assert "gold_by_construction" not in json.dumps(r)
        assert r["provenance"]["selection"] == "strength_tiers"
        tier = r["perturbation_tier"]
        assert r["provenance"]["perturbation_tier"] == tier
        k = r["n_injected_errors"]
        assert info["per_tier"][tier]["edits_range"][0] <= k <= info["per_tier"][tier]["edits_range"][1]
        assert len(r["annotations"]["llm"]["edits"]) == k == len(r["annotations"]["errors"])
        assert r["complexity"] == ("single" if k == 1 else "multi")
        assert len({e["provenance"]["request_id"] for e in r["annotations"]["llm"]["edits"]}) == k
        # edits land in distinct sentences by construction (non-overlapping spans each inside one sentence).
        idxs = triplets._error_sentence_indexes(r["candidate_text"], r["annotations"]["errors"])
        assert all(i is not None for i in idxs) and len(set(idxs)) == len(idxs)
    # Calls/verify stats consistent per tier/per n and top call summary.
    total_gen_calls = sum(st["llm_calls"]["requests"] for st in info["per_tier"].values())
    total_ver_calls = sum(st["verify_calls"]["requests"] for st in info["per_tier"].values())
    assert info["call_summary"]["requests"] == total_gen_calls
    assert len([c for c in calls if c.get("kind") == "llm_perturb"]) == total_gen_calls
    assert len([c for c in calls if c.get("kind") == "llm_perturb_verify"]) == total_ver_calls
    assert sum(st["attempts_total"] for st in info["per_tier"].values()) == sum(
        st["attempts_total"] for st in info["per_n"].values()
    )
    for tname, tst in info["per_tier"].items():
        trows = [r for r in rows if r["perturbation_tier"] == tname]
        assert tst["generated"] == len(trows)
        assert tst["shortfall"] == sum(tst["shortfall_by_n"].values())
        assert tst["llm_calls"]["requests"] == sum(st["llm_calls"]["requests"] for st in tst["by_n"].values())
        assert tst["orphaned_accepted_calls"] == sum(st["orphaned_accepted_calls"] for st in tst["by_n"].values())
        assert sum(tst["per_base_counts"].values()) == len(trows)
        assert sum(tst["per_base_attempts"].values()) == tst["attempts_total"]
        for n_key, st in tst["by_n"].items():
            assert st["generated"] == len([r for r in trows if str(r["n_injected_errors"]) == n_key])
            assert st["llm_calls"]["requests"] == st["attempts_total"]
            assert st["verify_calls"]["requests"] == st["verify_attempts_total"]
            assert st["shortfall"] == max(0, st["requested"] - st["generated"])
            assert sum(st["skip_counts"].values()) == st["combinations_attempted"] - st["generated"]
    # Disabled / no_llm / all-zero / no eligible / shortfall.
    off = {"llm_perturbation": dict(raw_lcfg, enabled=False)}
    orows, oinfo = triplets.build_llm_perturb_rows(_FakeLLMBackend(), anchors, base_rows, langs, off, 13)
    assert orows == [] and oinfo["mode"] == "strength_tiers"
    assert all(st["disabled"] is True and st["generated"] == 0 for st in oinfo["per_n"].values())
    nrows, ninfo = triplets.build_llm_perturb_rows(_FakeLLMBackend(), anchors, base_rows, langs, cfg, 13, no_llm=True)
    assert nrows == [] and all(st["generated"] == 0 for st in ninfo["per_n"].values())
    zl = {"llm_perturbation": dict(raw_lcfg, strength_tiers={"sparse": {"edits": [1, 2], "count": 0}})}
    zrows, zinfo = triplets.build_llm_perturb_rows(_FakeLLMBackend(), anchors, base_rows, langs, zl, 13)
    assert zrows == [] and zinfo["per_n"]["1"]["requested"] == 0 and zinfo["per_n"]["1"]["generated"] == 0
    big = {"llm_perturbation": dict(raw_lcfg, strength_tiers={"heavy": {"edits": [3, 4], "count": 99}})}
    brows, binfo = triplets.build_llm_perturb_rows(_FakeLLMBackend(), anchors, base_rows, langs, big, 13)
    bh = binfo["per_tier"]["heavy"]
    assert bh["generated"] < 99 and bh["shortfall"] == 99 - bh["generated"] and bh["exhausted"] is True


# ------------------------------------------------------------------------------------------------
# E2E / validator / evaluator metadata / hash-resynced tamper
# ------------------------------------------------------------------------------------------------


def _resync_file_hashes(d: Path) -> None:
    """Recompute manifest.files rows/bytes/sha256 after a test edits JSONL files (for tamper tests)."""
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for fname, info in (manifest.get("files") or {}).items():
        p = d / fname
        if not p.exists():
            continue
        raw = p.read_bytes()
        info["bytes"] = len(raw)
        info["sha256"] = hashlib.sha256(raw).hexdigest()
        info["rows"] = sum(1 for line in raw.decode("utf-8").splitlines() if line.strip())
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _resync(d: Path, *, also_subsets: bool = True) -> None:
    if also_subsets:
        rows = _jsonl(d / "candidates.jsonl")
        for g in ("positive", "better", "negative_rule_based", "negative_llm", "negative_rtt"):
            gout = [r for r in rows if r.get("group") == g]
            p = d / "subsets" / f"{g}.jsonl"
            if gout:
                _write_jsonl(p, gout)
        dg_rows = _jsonl(d / "subsets" / "document_groups.jsonl")
        ids_by_doc_g: dict[tuple[str, str], list[str]] = {}
        for r in rows:
            g = r.get("group")
            if g:
                ids_by_doc_g.setdefault((str(r.get("doc_id")), str(g)), []).append(str(r.get("record_id")))
        for dg in dg_rows:
            did = str(dg.get("doc_id"))
            dg["group_counts"] = {g: len(ids_by_doc_g.get((did, g), [])) for g in (
                "positive", "better", "negative_rule_based", "negative_llm", "negative_rtt"
            )}
            dg["group_record_ids"] = {
                g: list(ids_by_doc_g.get((did, g), [])) for g in (
                    "positive", "better", "negative_rule_based", "negative_llm", "negative_rtt"
                )
            }
        _write_jsonl(d / "subsets" / "document_groups.jsonl", dg_rows)
    _resync_file_hashes(d)


def _strength_e2e_patch():
    return {
        "multi_perturbation": {
            "enabled": True,
            "strength_tiers": {
                "sparse": {"errors": [1, 2], "count": 4},
                "medium": {"errors": [3, 3], "count": 2, "distinct_sentences": True},
            },
            "ops": list(DTEST_OPS), "seed": 13,
        },
        "llm_perturbation": {
            "enabled": True,
            "strength_tiers": {
                "sparse": {"edits": [1, 2], "count": 4},
                "medium": {"edits": [3, 3], "count": 2},
            },
            "ops": list(LLM_TEST_OPS_4), "seed": 13, "verify": True, "base_tier": "better",
        },
        "triplets": {
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "negatives_per_positive": 3,
            "multi_negatives_per_positive": 0, "negative_ops": list(DTEST_OPS),
        },
    }


def _zero_mode_patch(det_tiers, *, det_enabled=True, llm_tiers=None, llm_enabled=True):
    return {
        "multi_perturbation": {
            "enabled": det_enabled, "strength_tiers": det_tiers,
            "ops": list(DTEST_OPS), "seed": 13,
        },
        "llm_perturbation": {
            "enabled": llm_enabled,
            "strength_tiers": llm_tiers if llm_tiers is not None else {
                "sparse": {"edits": [1, 2], "count": 0},
                "medium": {"edits": [3, 3], "count": 0},
            },
            "ops": list(LLM_TEST_OPS_4), "seed": 13, "verify": True, "base_tier": "better",
        },
        "triplets": {
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "negatives_per_positive": 3,
            "multi_negatives_per_positive": 0, "negative_ops": list(DTEST_OPS),
        },
    }


def test_strength_zero_allocation_disabled_and_no_llm_datasets_validate(tmp_path, monkeypatch):
    validator = _load_validator()
    llm_fixture = _write_llm_replay_fixture(
        tmp_path, anchors_n=1, ops=LLM_TEST_OPS_4, counts={"1": "all", "2": "all"}, verify=True,
    )
    zero_tiers = {"sparse": {"errors": [1, 2], "count": 0},
                  "medium": {"errors": [3, 3], "count": 0, "distinct_sentences": True}}

    # (a) enabled all-zero deterministic + LLM tiers: valid empty info/manifest and zero rows.
    out_zero = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=llm_fixture, build_dir="out_zero",
        patch=_zero_mode_patch(zero_tiers),
    )
    errs = validator.validate(out_zero)
    assert errs == [], errs[:20]
    m_zero = json.loads((out_zero / "manifest.json").read_text(encoding="utf-8"))
    rows_zero = _jsonl(out_zero / "candidates.jsonl")
    assert not [r for r in rows_zero if r["candidate_kind"] == "perturbed"]
    assert not [r for r in rows_zero if r["candidate_kind"] == "llm_perturbed"]
    assert m_zero["negatives"]["multi_perturbation"]["total_generated"] == 0
    assert m_zero["negatives"]["llm_perturbation"]["total_generated"] == 0
    for tname in ("sparse", "medium"):
        for st in m_zero["negatives"]["multi_perturbation"]["per_tier"][tname]["by_n"].values():
            assert st["generated"] == 0 and st["pool_sizes"] and st["by_lang"]
        for st in m_zero["negatives"]["llm_perturbation"]["per_tier"][tname]["by_n"].values():
            assert st["generated"] == 0 and st["pool_sizes"] and st["by_lang"]

    # (b) non-divisible tier count => zero allocation for n=2 (deterministic + LLM).
    one_tiers = {"sparse": {"errors": [1, 2], "count": 1}}
    llm_one = {"sparse": {"edits": [1, 2], "count": 1}}
    out_one = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=llm_fixture, build_dir="out_one",
        patch=_zero_mode_patch(one_tiers, llm_tiers=llm_one),
    )
    errs = validator.validate(out_one)
    assert errs == [], errs[:20]
    m_one = json.loads((out_one / "manifest.json").read_text(encoding="utf-8"))
    d_one = m_one["negatives"]["multi_perturbation"]["per_tier"]["sparse"]
    l_one = m_one["negatives"]["llm_perturbation"]["per_tier"]["sparse"]
    assert d_one["requested_by_n"] == {"1": 1, "2": 0}
    assert l_one["requested_by_n"] == {"1": 1, "2": 0}
    assert d_one["generated_by_n"].get("1", 0) == 1 and d_one["generated_by_n"].get("2", 0) == 0
    assert l_one["generated_by_n"].get("1", 0) == 1 and l_one["generated_by_n"].get("2", 0) == 0
    for st in (d_one["by_n"]["2"], l_one["by_n"]["2"]):
        assert st["generated"] == 0 and st["attempts_total"] == 0
        assert st["pool_sizes"] and st["by_lang"]

    # (c) enabled deterministic + llm_perturbation.enabled=false (strength tiers configured).
    out_off = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=llm_fixture, build_dir="out_llm_off",
        patch=_zero_mode_patch(
            {"sparse": {"errors": [1, 2], "count": 2}}, llm_enabled=False,
            llm_tiers={"sparse": {"edits": [1, 2], "count": 2}},
        ),
    )
    errs = validator.validate(out_off)
    assert errs == [], errs[:20]
    m_off = json.loads((out_off / "manifest.json").read_text(encoding="utf-8"))
    l_off = m_off["negatives"]["llm_perturbation"]
    assert l_off["mode"] == "strength_tiers" and l_off["total_generated"] == 0
    assert all(st["disabled"] is True for st in l_off["per_n"].values())
    rows_off = _jsonl(out_off / "candidates.jsonl")
    assert not [r for r in rows_off if r["candidate_kind"] == "llm_perturbed"]

    # (d) --no-llm=True with enabled strength tiers: no LLM rows/calls, valid manifest/stats.
    out_nollm = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=None, no_llm=True, build_dir="out_strength_nollm",
        patch=_zero_mode_patch(
            {"sparse": {"errors": [1, 2], "count": 2}},
            llm_tiers={"sparse": {"edits": [1, 2], "count": 1}},
        ),
    )
    errs = validator.validate(out_nollm)
    assert errs == [], errs[:20]
    m_nl = json.loads((out_nollm / "manifest.json").read_text(encoding="utf-8"))
    usage_nl = json.loads((out_nollm / "usage.json").read_text(encoding="utf-8"))
    assert not [c for c in (usage_nl.get("calls") or []) if c.get("kind") in ("llm_perturb", "llm_perturb_verify")]
    rows_nl = _jsonl(out_nollm / "candidates.jsonl")
    assert not [r for r in rows_nl if r["candidate_kind"] == "llm_perturbed"]
    l_nl = m_nl["negatives"]["llm_perturbation"]
    assert l_nl["no_llm"] is True and l_nl["total_generated"] == 0
    assert all(st["disabled"] is True for st in l_nl["per_n"].values())
    assert any(r["candidate_kind"] == "perturbed" for r in rows_nl)

    # (e) deterministic strength disabled (enabled=false): valid empty stats, no rows.
    out_det_off = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=llm_fixture, build_dir="out_det_off",
        patch=_zero_mode_patch(
            {"sparse": {"errors": [1, 2], "count": 2}}, det_enabled=False,
            llm_tiers={"sparse": {"edits": [1, 2], "count": 0}}, llm_enabled=False,
        ),
    )
    errs = validator.validate(out_det_off)
    assert errs == [], errs[:20]
    m_doff = json.loads((out_det_off / "manifest.json").read_text(encoding="utf-8"))
    assert m_doff["negatives"]["multi_perturbation"]["enabled"] is False
    assert m_doff["negatives"]["multi_perturbation"]["total_generated"] == 0
    assert all(st["generated"] == 0 and st["attempts_total"] == 0
               for st in m_doff["negatives"]["multi_perturbation"]["per_n"].values())


def test_strength_manifest_only_tamper_fields_rejected(tmp_path, monkeypatch):
    validator = _load_validator()
    fixture = _write_llm_replay_fixture(
        tmp_path, anchors_n=1, ops=LLM_TEST_OPS_4, counts={"1": "all", "2": "all", "3": "all"}, verify=True,
    )
    out = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_manifest_tamper",
        patch=_strength_e2e_patch(),
    )
    assert validator.validate(out) == []

    def _mut_manifest(name, mutate, match):
        d = tmp_path / name
        shutil.copytree(out, d)
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        mutate(m)
        (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        errs = validator.validate(d)
        assert any(match in e for e in errs), (name, match, errs[:12])

    def _mneg(m):
        return m["negatives"]["multi_perturbation"]

    def _lneg(m):
        return m["negatives"]["llm_perturbation"]

    # Deterministic strength manifest-only fields.
    _mut_manifest("tamper_det_top_cfg", lambda m: m["negatives"]["strength_tiers_config"]["sparse"].update({"count": 999}),
                  "negatives.strength_tiers_config")
    _mut_manifest("tamper_det_nested_cfg",
                  lambda m: _mneg(m)["strength_tiers_config"]["sparse"].update({"count": 999}),
                  "strength_tiers_config")
    _mut_manifest("tamper_det_mpool", lambda m: m["negatives"]["multi_pool_sizes"]["fr"]["human"].update({"total": 999}),
                  "multi_pool_sizes")
    _mut_manifest("tamper_det_tier_exhausted",
                  lambda m: _mneg(m)["per_tier"]["sparse"].update({"exhausted": True}),
                  "exhausted")
    _mut_manifest("tamper_det_n_exhausted",
                  lambda m: _mneg(m)["per_tier"]["sparse"]["by_n"]["1"].update({"exhausted": True}),
                  "exhausted")

    # LLM strength manifest-only fields (previously accepted by validator).
    _mut_manifest("tamper_llm_cs_edits",
                  lambda m: _lneg(m)["per_tier"]["sparse"]["call_summary"].update(
                      {"accepted_row_edits": _lneg(m)["per_tier"]["sparse"]["call_summary"]["accepted_row_edits"] + 1}),
                  "call_summary")
    _mut_manifest("tamper_llm_cs_orphan",
                  lambda m: _lneg(m)["per_tier"]["sparse"]["call_summary"].update(
                      {"orphaned_accepted_calls": _lneg(m)["per_tier"]["sparse"]["call_summary"]["orphaned_accepted_calls"] + 1}),
                  "call_summary")
    _mut_manifest("tamper_llm_tier_orphan_ids",
                  lambda m: _lneg(m)["per_tier"]["sparse"]["orphaned_request_ids"].append("fake:orphan"),
                  "orphaned_request_ids")
    _mut_manifest("tamper_llm_failure_records",
                  lambda m: _lneg(m)["per_tier"]["sparse"].update(
                      {"failure_records": _lneg(m)["per_tier"]["sparse"]["failure_records"] + 1}),
                  "failure_records")
    _mut_manifest("tamper_llm_tier_exhausted",
                  lambda m: _lneg(m)["per_tier"]["sparse"].update(
                      {"exhausted": not _lneg(m)["per_tier"]["sparse"]["exhausted"]}),
                  "exhausted")
    _mut_manifest("tamper_llm_sentence_outcomes",
                  lambda m: _lneg(m)["per_tier"]["sparse"]["sentence_attempt_outcomes"].update({"bogus": 1}),
                  "sentence_attempt_outcomes")
    _mut_manifest("tamper_llm_total_requested",
                  lambda m: _lneg(m).update({"total_requested": _lneg(m)["total_requested"] + 1}),
                  "total_requested")
    _mut_manifest("tamper_llm_total_shortfall",
                  lambda m: _lneg(m).update({"total_shortfall": _lneg(m)["total_shortfall"] + 1}),
                  "total_shortfall")
    _mut_manifest("tamper_llm_attempts",
                  lambda m: _lneg(m).update({"attempts_total": _lneg(m)["attempts_total"] + 1}),
                  "attempts_total")
    _mut_manifest("tamper_llm_verify_attempts",
                  lambda m: _lneg(m).update({"verify_attempts_total": _lneg(m)["verify_attempts_total"] + 1}),
                  "verify_attempts_total")
    _mut_manifest("tamper_llm_tier_calls",
                  lambda m: _lneg(m)["per_tier"]["sparse"]["llm_calls"].update(
                      {"requests": _lneg(m)["per_tier"]["sparse"]["llm_calls"]["requests"] + 1}),
                  "llm_calls")


def test_strength_tiers_e2e_triplets_manifest_report_reader_validator_and_tamper(tmp_path, monkeypatch):
    fixture = _write_llm_replay_fixture(
        tmp_path, anchors_n=1, ops=LLM_TEST_OPS_4, counts={"1": "all", "2": "all", "3": "all"}, verify=True,
    )
    out = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_strength", patch=_strength_e2e_patch(),
    )
    validator = _load_validator()
    errs = validator.validate(out)
    assert errs == [], errs[:20]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    det_rows = [r for r in rows if r["candidate_kind"] == "perturbed"]
    llm_rows = [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    assert det_rows and llm_rows
    assert all(r.get("perturbation_tier") in ("sparse", "medium") for r in det_rows + llm_rows)
    assert all(r["provenance"]["selection"] == "strength_tiers" for r in det_rows + llm_rows)
    mneg = manifest["negatives"]["multi_perturbation"]
    assert manifest["negatives"]["mode"] == "strength_tiers"
    assert mneg["mode"] == "strength_tiers" and mneg["total_generated"] == len(det_rows)
    assert mneg["total_generated_single"] == sum(1 for r in det_rows if r["complexity"] == "single")
    assert mneg["total_generated_multi"] == sum(1 for r in det_rows if r["complexity"] == "multi")
    assert set(mneg["per_tier"]) == {"sparse", "medium"}
    assert mneg["per_tier"]["sparse"]["requested_by_n"] == {"1": 2, "2": 2}
    assert mneg["per_tier"]["medium"]["requested_by_n"] == {"3": 2}
    lneg = manifest["negatives"]["llm_perturbation"]
    assert lneg["mode"] == "strength_tiers" and lneg["total_generated"] == len(llm_rows)
    assert lneg["per_tier"]["sparse"]["requested_by_n"] == {"1": 2, "2": 2}
    assert lneg["per_tier"]["medium"]["requested_by_n"] == {"3": 2}
    assert lneg["strength_tiers_config"] == manifest["config"]["llm_perturbation"]["strength_tiers"]
    # Counts keys.
    assert manifest["counts"]["by_rule_strength_tier"] == dict(sorted(Counter(
        r["perturbation_tier"] for r in det_rows
    ).items()))
    assert manifest["counts"]["by_llm_strength_tier"] == dict(sorted(Counter(
        r["perturbation_tier"] for r in llm_rows
    ).items()))
    assert manifest["counts"]["by_perturbation_tier"] == dict(sorted(Counter(
        r["perturbation_tier"] for r in det_rows + llm_rows
    ).items()))
    # Triplets carry tier row field + payload conditionally.
    row_by_id = {r["record_id"]: r for r in rows}
    tr_det = [t for t in trips if isinstance(t.get("gold_negative"), dict)]
    tr_llm = [t for t in trips if isinstance(t.get("llm_negative"), dict)]
    assert tr_det or tr_llm
    for t in tr_det:
        neg = row_by_id[t["negative_record_id"]]
        if neg.get("perturbation_tier") is not None:
            assert t["perturbation_tier"] == neg["perturbation_tier"] == t["gold_negative"]["perturbation_tier"]
    for t in tr_llm:
        neg = row_by_id[t["negative_record_id"]]
        assert t["perturbation_tier"] == neg["perturbation_tier"] == t["llm_negative"]["perturbation_tier"]
    # Non-tier negatives/triplets (e.g. RTT/legacy) do not carry perturbation_tier.
    for t in trips:
        neg = row_by_id[t["negative_record_id"]]
        if neg.get("perturbation_tier") is None:
            assert "perturbation_tier" not in t
            for pk in ("gold_negative", "llm_negative"):
                if isinstance(t.get(pk), dict):
                    assert "perturbation_tier" not in t[pk]
    assert manifest["sampling"]["counts"]["by_perturbation_tier"] == dict(sorted(Counter(
        t["perturbation_tier"] for t in trips if t.get("perturbation_tier") is not None
    ).items()))
    # Report / reader strength sections.
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    for token in ("strength_tiers", "Strength-tier", "distinct_sentences", "not_distinct_sentences",
                  "perturbation_tier", "per_tier", "llm_perturbation.strength_tiers"):
        assert token in report, token
        assert token in html_text, token
    # Evaluator metadata/stratum support.
    cfg_eval = evaluate_triplets.normalize_evaluation_config({"stratify_by": ["perturbation_tier"]})
    assert cfg_eval["stratify_by"] == ["perturbation_tier"]
    assert evaluate_triplets._triplet_stratum_value({"perturbation_tier": "medium"}, "perturbation_tier") == "medium"
    assert evaluate_triplets._triplet_stratum_value({}, "perturbation_tier") == "n/a"

    def _copy(name):
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    # Tamper 1: tier config range overlap / bad count in manifest (hash-resynced manifest not a file hash issue).
    d = _copy("tamper_overlap_cfg")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["config"]["multi_perturbation"]["strength_tiers"]["medium"]["errors"] = [2, 3]
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    errs_v = validator.validate(d)
    assert any("pairwise disjoint" in e for e in errs_v), errs_v[:10]

    # Tamper 2: row perturbation_tier invalid/removed / n outside range (hash-resynced).
    d = _copy("tamper_row_tier")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "perturbed")
    rr["perturbation_tier"] = "bogus"
    _write_jsonl(d / "candidates.jsonl", rws)
    _resync(d)
    errs_v = validator.validate(d)
    assert any("perturbation_tier" in e and "bogus" in e for e in errs_v), errs_v[:10]

    d = _copy("tamper_row_range")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "perturbed" and r["perturbation_tier"] == "medium")
    rr["n_injected_errors"] = 4
    rr["perturbation_ops"] = ["punct_delete", "sentence_delete", "sentence_duplicate", "num_swap"]
    rr["perturbation"] = "+".join(rr["perturbation_ops"])
    rr["complexity"] = "multi"
    _write_jsonl(d / "candidates.jsonl", rws)
    _resync(d)
    errs_v = validator.validate(d)
    assert any("outside strength tier" in e for e in errs_v), errs_v[:12]

    # Tamper 3: distinct_sentences violation on a medium row (replace spans with two errors in same sentence).
    d = _copy("tamper_distinct")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "perturbed" and r["perturbation_tier"] == "medium")
    errs_list = rr["annotations"]["errors"]
    # make second error span identical to first (same sentence) while keeping schema valid-ish
    errs_list[1]["span_start"] = errs_list[0]["span_start"]
    errs_list[1]["span_end"] = errs_list[0]["span_end"]
    errs_list[1]["span_text"] = errs_list[0]["span_text"]
    _write_jsonl(d / "candidates.jsonl", rws)
    _resync(d)
    errs_v = validator.validate(d)
    assert any("distinct_sentences" in e for e in errs_v), errs_v[:12]

    # Tamper 4: triplet tier mismatch / payload missing (hash-resynced).
    d = _copy("tamper_triplet_tier")
    trs = _jsonl(d / "triplets.jsonl")
    tgt = next(t for t in trs if isinstance(t.get("llm_negative"), dict) and t.get("perturbation_tier"))
    tgt["perturbation_tier"] = "wrong"
    _write_jsonl(d / "triplets.jsonl", trs)
    _resync(d)
    errs_v = validator.validate(d)
    assert any("triplet perturbation_tier" in e for e in errs_v), errs_v[:12]

    d = _copy("tamper_triplet_payload_tier")
    trs = _jsonl(d / "triplets.jsonl")
    tgt = next(t for t in trs if isinstance(t.get("llm_negative"), dict) and t.get("perturbation_tier"))
    tgt["llm_negative"]["perturbation_tier"] = "wrong"
    _write_jsonl(d / "triplets.jsonl", trs)
    _resync(d)
    errs_v = validator.validate(d)
    assert any("llm_negative.perturbation_tier" in e for e in errs_v), errs_v[:12]

    # Tamper 5: manifest stats (per_tier/allocation/totals/counts/sampling).
    d = _copy("tamper_stats")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["negatives"]["multi_perturbation"]["per_tier"]["sparse"]["requested_by_n"]["1"] = 999
    m["negatives"]["multi_perturbation"]["per_tier"]["sparse"]["attempts_total"] = 999
    m["negatives"]["multi_perturbation"]["total_generated"] = 999
    m["counts"]["by_rule_strength_tier"] = {"wrong": 999}
    m["sampling"]["counts"]["by_perturbation_tier"] = {"wrong": 999}
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    errs_v = validator.validate(d)
    assert any("requested_by_n" in e for e in errs_v), errs_v[:15]
    assert any("attempts_total" in e for e in errs_v), errs_v[:15]
    assert any("total_generated" in e for e in errs_v), errs_v[:15]
    assert any("counts.by_rule_strength_tier" in e for e in errs_v), errs_v[:15]
    assert any("by_perturbation_tier" in e for e in errs_v), errs_v[:15]

    d = _copy("tamper_llm_stats")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["negatives"]["llm_perturbation"]["per_tier"]["sparse"]["requested_by_n"]["1"] = 999
    m["negatives"]["llm_perturbation"]["per_tier"]["sparse"]["llm_calls"]["requests"] = 999
    m["negatives"]["llm_perturbation"]["total_generated"] = 999
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    errs_v = validator.validate(d)
    assert any("requested_by_n" in e for e in errs_v), errs_v[:15]
    assert any("llm_calls" in e for e in errs_v), errs_v[:15]
    assert any("total_generated" in e for e in errs_v), errs_v[:15]

    # Tamper 6: row removes provenance selection / llm provenance tier.
    d = _copy("tamper_prov")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "llm_perturbed")
    rr["provenance"]["selection"] = "counts"
    rr["provenance"]["perturbation_tier"] = "wrong"
    _write_jsonl(d / "candidates.jsonl", rws)
    _resync(d)
    errs_v = validator.validate(d)
    assert any("provenance.selection" in e for e in errs_v), errs_v[:15]
    assert any("provenance.perturbation_tier" in e for e in errs_v), errs_v[:15]


def test_build_triplets_copies_perturbation_tier_conditionally_gold_and_llm():
    langs = ["en", "fr"]
    aid = "en:a1"
    docs = {lg: {"doc_id": f"{aid}:{lg}", "title": f"{lg}-title", "url": f"https://{lg}.wikipedia.org/wiki/{aid}",
                 "revision_id": 1, "timestamp": "2026-01-01T00:00:00Z"} for lg in langs}
    anchors = [{"anchor_id": aid, "topic": "t", "docs": docs}]
    human_by_id = {f"{aid}:en:human": {"record_id": f"{aid}:en:human", "candidate_text": "EN"},
                   f"{aid}:fr:human": {"record_id": f"{aid}:fr:human", "candidate_text": "HFR"}}
    better_by_id = {}
    pairs = [{"anchor_id": aid, "source_lang": "en", "target_lang": "fr"}]

    def _gold(tier, suffix, include_tier=True):
        err = {"perturbation": "punct_delete", "category": "fluency", "subcategory": "punctuation",
               "type": "fluency/punctuation", "severity": "minor", "weight": 0.1,
               "span_start": 0, "span_end": 0, "span_text": "", "removed_text": ","}
        row = {
            "record_id": f"{aid}:fr:human:{suffix}", "anchor_id": aid, "lang": "fr", "base_tier": "human",
            "candidate_kind": "perturbed", "group": "negative_rule_based", "negative_family": "rule_based",
            "perturbation": "punct_delete", "perturbation_ops": ["punct_delete"], "n_injected_errors": 1,
            "complexity": "single", "candidate_text": "TXT", "base_text": "HFR",
            "base_record_id": f"{aid}:fr:human",
            "annotations": {"label_status": "gold_by_construction", "errors": [err],
                            "scores": {"penalty_total": 0.1, "error_count": 1}},
        }
        if include_tier:
            row["perturbation_tier"] = tier
        return row

    def _llm(tier, suffix, include_tier=True):
        err = {"perturbation": "llm_negation", "category": "accuracy", "subcategory": "mistranslation",
               "type": "accuracy/mistranslation", "severity": "major", "weight": 5.0,
               "span_start": 0, "span_end": 2, "span_text": "NO"}
        row = {
            "record_id": f"{aid}:fr:human:{suffix}", "anchor_id": aid, "lang": "fr", "base_tier": "human",
            "candidate_kind": "llm_perturbed", "group": "negative_llm", "negative_family": "llm",
            "perturbation": "llm_negation", "perturbation_ops": ["llm_negation"], "n_injected_errors": 1,
            "complexity": "single", "candidate_text": "TXT", "base_text": "HFR",
            "base_record_id": f"{aid}:fr:human",
            "annotations": {"label_status": "llm_generated_pending_audit", "errors": [err],
                            "scores": {"penalty_total": 5.0, "error_count": 1}, "llm": {"edits": []}},
        }
        if include_tier:
            row["perturbation_tier"] = tier
        return row

    cfg = {"triplets": {"source_roles": ["human"], "positive_tiers": ["human"],
                        "pairs_per_anchor": 1, "negatives_per_positive": 1,
                        "multi_negatives_per_positive": 0, "rtt_negatives_per_positive": 0,
                        "negative_ops": ["punct_delete"]}}
    for maker, payload_key, tier in ((_gold, "gold_negative", "medium"), (_llm, "llm_negative", "sparse")):
        neg = maker(tier, "neg_x", True)
        trips, _, _ = triplets.build_triplets(anchors, langs, pairs, human_by_id, better_by_id, [neg], cfg, 13)
        assert len(trips) == 1
        t = trips[0]
        assert t["perturbation_tier"] == tier
        assert t[payload_key]["perturbation_tier"] == tier
        # Legacy negative without tier -> no tier fields in triplet/payload.
        neg_legacy = maker(tier, "neg_legacy", False)
        trips_l, _, _ = triplets.build_triplets(anchors, langs, pairs, human_by_id, better_by_id, [neg_legacy], cfg, 13)
        assert len(trips_l) == 1
        tl = trips_l[0]
        assert "perturbation_tier" not in tl
        assert "perturbation_tier" not in tl[payload_key]


def test_evaluate_triplets_perturbation_tier_breakdown_stratum(tmp_path):
    from test_triplet_eval import _make_tiny_dataset, _replay_backend

    from synth_mqm.evaluate_triplets import evaluate_triplet_dataset, normalize_evaluation_config

    cfg = normalize_evaluation_config({"stratify_by": ["perturbation_tier"]})
    assert cfg["stratify_by"] == ["perturbation_tier"]
    d = _make_tiny_dataset(tmp_path)
    trips = _jsonl(d / "triplets.jsonl")
    t1 = next(t for t in trips if t["triplet_id"] == "t1")
    t1["perturbation_tier"] = "medium"
    if isinstance(t1.get("gold_negative"), dict):
        t1["gold_negative"]["perturbation_tier"] = "medium"
    _write_jsonl(d / "triplets.jsonl", trips)
    rows = _jsonl(d / "candidates.jsonl")
    nrow = next(r for r in rows if r["record_id"] == t1["negative_record_id"])
    nrow["perturbation_tier"] = "medium"
    _write_jsonl(d / "candidates.jsonl", rows)
    out = tmp_path / "eval_strength"
    summary = evaluate_triplet_dataset(
        d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out,
        evaluation_config={"sample_triplets": None, "sample_direct_pairs": None,
                           "sample_seed": 13, "stratify_by": ["perturbation_tier"]},
    )
    tr = summary["triplets"]
    assert tr["by_perturbation_tier"] and tr["by_perturbation_tier"][0]["perturbation_tier"] == "medium"
    assert tr["by_perturbation_tier"][0]["n"] == 1
    result_rows = _jsonl(out / "results" / "triplets.jsonl")
    r1 = next(r for r in result_rows if r["triplet_id"] == "t1")
    assert r1["perturbation_tier"] == "medium"
    strata = summary["evaluation_sampling"]["triplets"]["strata"]
    assert any("perturbation_tier=medium" in k for k in strata), list(strata)[:10]
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "Perturbation strength tiers" in md and "medium" in md
