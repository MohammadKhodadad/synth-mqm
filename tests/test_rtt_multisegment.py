"""Offline tests for multi-sentence distinct-paragraph RTT selection (density tiers)."""

from __future__ import annotations

import copy
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_perturbation_triplets import _llm_unit_fixture  # noqa: E402
from test_rtt_perturbation import FakeRttTranslator  # noqa: E402
from test_triplet_eval import _err, _make_tiny_dataset, _replay_backend  # noqa: E402
from test_triplets import (  # noqa: E402
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
    _write_replay_fixture,
)

from synth_mqm import evaluate_rtt_types, rtt_perturb  # noqa: E402
from synth_mqm.llm import ReplayBackend  # noqa: E402
from synth_mqm.llm_perturb import levenshtein_ratio  # noqa: E402
from synth_mqm.perturb import word_count  # noqa: E402


def _selection_cfg(**overrides):
    cfg = {
        "enabled": True, "base_tier": "better", "provider": "argos",
        "selection": {
            "distinct_paragraphs": True, "risk_aware": True,
            "min_sentences": 1, "max_sentences": 10,
            "density_tiers": {
                "light": {"fraction": [0.05, 0.10], "count": 1},
                "medium": {"fraction": [0.15, 0.25], "count": 1},
            },
            "seed": 13,
        },
        "types": {
            "single": {"enabled": True, "type": "single_round", "pivots": ["en", "fr"]},
            "multi_hop": {
                "enabled": True, "type": "multi_hop", "hops": [2, 3],
                "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"],
            },
            "low_resource": {
                "enabled": True, "type": "low_resource", "hops": [1],
                "pivots": ["hi", "sw", "bn", "id"],
            },
        },
        "max_attempts_per_row": 24,
        "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
        "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7,
        "seed": 13,
    }
    cfg.update(overrides)
    return cfg


def _para_text(tag: str, n_paragraphs: int = 6) -> str:
    paras = []
    for i in range(n_paragraphs):
        if i == 0:
            s1 = f"In 1998 the Oxford committee published report number {i + 1} about production costs in the older factory."
            s2 = f"Researchers from Vienna carefully described several detailed measurements during the public lecture for group {i + 1}."
        elif i == 1:
            s1 = f"Simple sentence without digits describes a careful experiment with measured values and clear notes for section {i + 1}."
            s2 = f"Another ordinary sentence explains the basic idea of the topic with enough words for testing here {i + 1}."
        else:
            s1 = f"Sentence {i + 1} for {tag} describes a careful experiment with several measured values, notes, and clear results."
            s2 = f"Additional sentence {i + 1} for {tag} explains the method (with examples) and summarizes the main findings clearly."
        paras.append(s1 + " " + s2)
    return "\n\n".join(paras)


def _para_bases(n_paragraphs: int = 6):
    anchors, base_rows, langs = _llm_unit_fixture()
    for b in base_rows:
        b["candidate_text"] = _para_text(b["record_id"], n_paragraphs=n_paragraphs)
        b["candidate_kind"] = b["base_tier"]
        b["role"] = b["base_tier"]
    return anchors, base_rows, langs


def _base_replay_assert(row, base_rows, rcfg):
    base = next(b for b in base_rows if b["record_id"] == row["base_record_id"])
    assert row["base_text"] == base["candidate_text"]
    assert row["candidate_kind"] == "rtt_perturbed" and row["group"] == "negative_rtt"
    assert row["negative_family"] == "rtt" and row["complexity"] == "rtt"
    assert row["n_injected_errors"] is None
    ann = row["annotations"]
    assert ann["label_status"] == "rtt_generated_pending_audit"
    assert ann["errors"] == [] and ann["scores"] is None
    assert "gold_negative" not in row and "gold_positive" not in row
    blk = ann["rtt"]
    assert blk["target_sentences"] == blk["segment_count"] == len(blk["segments"])
    assert blk["provider"] == "argos"
    segs = blk["segments"]
    assert [s["segment_index"] for s in segs] == list(range(len(segs)))
    assert len({s["paragraph_index"] for s in segs}) == len(segs)
    prev_end = -1
    parts = []
    pos = 0
    for s in segs:
        ss, se = s["segment_start"], s["segment_end"]
        assert prev_end <= ss < se <= len(row["base_text"])
        prev_end = se
        assert row["base_text"][ss:se] == s["source_sentence"]
        assert s["back_translated_sentence"] != s["source_sentence"]
        ratio = round(float(levenshtein_ratio(s["source_sentence"], s["back_translated_sentence"])), 6)
        assert s["levenshtein_ratio"] == ratio
        assert rcfg["min_levenshtein_ratio"] <= ratio <= rcfg["max_levenshtein_ratio"]
        in_w = max(1, int(word_count(s["source_sentence"])))
        out_w = max(1, int(word_count(s["back_translated_sentence"])))
        assert s["input_words"] == in_w and s["output_words"] == out_w
        wlr = round(out_w / in_w, 6)
        assert s["word_length_ratio"] == wlr
        assert rcfg["min_word_length_ratio"] <= wlr <= rcfg["max_word_length_ratio"]
        assert len(s["hop_outputs"]) == blk["hops"] + 1
        assert s["hop_outputs"][-1] == s["back_translated_sentence"]
        assert s["risk_features"] == rtt_perturb.rtt_risk_features(s["source_sentence"])
        assert s["risk_score"] == rtt_perturb.rtt_risk_score(s["risk_features"])
        assert isinstance(s["attempt"], int) and 0 <= s["attempt"] < rcfg["max_attempts_per_row"]
        parts.append(row["base_text"][pos:ss])
        parts.append(s["back_translated_sentence"])
        pos = se
    parts.append(row["base_text"][pos:])
    assert "".join(parts) == row["candidate_text"]
    prov = row["provenance"]
    assert prov["generator"] == "rtt" and prov["provider"] == "argos"
    assert prov["rtt_type"] == blk["rtt_type"] and prov["hops"] == blk["hops"]
    assert prov["pivot_chain"] == blk["pivot_chain"] and prov["pivots"] == blk["pivot_chain"]
    assert prov["models"] == blk["models"] and prov["base_record_id"] == row["base_record_id"]
    ps = prov["selection"]
    assert ps["selection_plan_id"] == blk["selection_plan_id"]
    assert ps["density_tier"] == blk["density_tier"]
    assert ps["distinct_paragraphs"] is True and ps["risk_aware"] == rcfg["selection"]["risk_aware"]
    assert ps["attempts_total"] == len(segs) + len(ps["skipped_attempts"])
    assert ps["attempts_total"] <= rcfg["max_attempts_per_row"]
    assert sum(ps["skip_counts"].values()) == len(ps["skipped_attempts"])


# ------------------------------------------------------------------------------------------------
# Config validation
# ------------------------------------------------------------------------------------------------


def test_selection_config_validation_edges_and_legacy_unchanged():
    raw = _selection_cfg()
    norm = rtt_perturb.validate_rtt_config(raw, config_seed=13)
    sel = norm["selection"]
    assert sel["distinct_paragraphs"] is True and sel["risk_aware"] is True
    assert sel["min_sentences"] == 1 and sel["max_sentences"] == 10 and sel["seed"] == 13
    assert list(sel["density_tiers"]) == ["light", "medium"]
    assert norm["types"]["single"]["count"] == 2
    assert norm["types"]["multi_hop"]["count"] == 2 and norm["types"]["multi_hop"]["hops"] == [2, 3]
    assert norm["types"]["low_resource"]["count"] == 2
    assert rtt_perturb.rtt_typed_requested_per_doc(norm) == 6
    slots = rtt_perturb.plan_rtt_slots(norm, "en:doc:fr")
    assert len(slots) == 6
    assert [s["plan_index"] for s in slots] == [0, 0, 0, 1, 1, 1]
    assert [s["density_tier"] for s in slots] == ["light"] * 3 + ["medium"] * 3

    # Defaults for selection omitted fields.
    minimal = copy.deepcopy(raw)
    minimal["selection"] = {"density_tiers": {"only": {"fraction": [0, 1], "count": 1}}}
    for t in minimal["types"].values():
        t.pop("count", None)
        t.pop("hops", None)
    nmin = rtt_perturb.validate_rtt_config(minimal, config_seed=13)
    assert nmin["selection"] == {
        "distinct_paragraphs": True, "risk_aware": True, "min_sentences": 1,
        "max_sentences": 10, "seed": 13,
        "density_tiers": {"only": {"fraction": [0.0, 1.0], "count": 1}},
    }
    assert nmin["types"]["single"]["count"] == 1
    assert nmin["types"]["multi_hop"]["hops"] == [2, 3, 4]

    # Exact multi_hop hop dict sums to P; list is seeded per plan.
    d = copy.deepcopy(raw)
    d["selection"]["density_tiers"]["medium"]["count"] = 2  # P=3
    d["types"]["single"]["count"] = 3
    d["types"]["low_resource"]["count"] = 3
    d["types"]["multi_hop"].pop("count", None)
    d["types"]["multi_hop"]["hops"] = {"2": 1, "3": 1, "4": 1}
    nd = rtt_perturb.validate_rtt_config(d, config_seed=13)
    assert nd["types"]["multi_hop"]["count"] == 3
    slots_d = rtt_perturb.plan_rtt_slots(nd, "en:doc:fr")
    mh_hops = [s["hops"] for s in slots_d if s["rtt_type"] == "multi_hop"]
    assert mh_hops == [2, 3, 4]

    # Legacy config untouched (no selection key).
    legacy = {
        "enabled": True, "count": 2, "base_tier": "better", "provider": "argos",
        "pivots": ["en", "fr"], "seed": 13,
    }
    nleg = rtt_perturb.validate_rtt_config(legacy, config_seed=13)
    assert nleg == {
        "enabled": True, "base_tier": "better", "provider": "argos", "count": 2,
        "pivots": ["en", "fr"], "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
        "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7, "seed": 13,
    }
    assert "selection" not in nleg

    def _bad(mutate, match):
        blk = copy.deepcopy(raw)
        mutate(blk)
        with pytest.raises(ValueError, match=match):
            rtt_perturb.validate_rtt_config(blk, config_seed=13)

    _bad(lambda b: b["selection"].update({"distinct_paragraphs": False}), "distinct_paragraphs=false")
    _bad(lambda b: b["selection"].update({"distinct_paragraphs": 1}), "distinct_paragraphs must be a boolean")
    _bad(lambda b: b["selection"].update({"risk_aware": "yes"}), "risk_aware must be a boolean")
    _bad(lambda b: b["selection"].update({"min_sentences": 0}), "min_sentences must be an integer >= 1")
    _bad(lambda b: b["selection"].update({"min_sentences": True}), "min_sentences must be an integer >= 1")
    _bad(lambda b: b["selection"].update({"max_sentences": 0}), "max_sentences must be an integer >= 1")
    _bad(lambda b: b["selection"].update({"min_sentences": 3, "max_sentences": 2}), "max_sentences .* >= min_sentences")
    _bad(lambda b: b["selection"].update({"max_sentences": True}), "max_sentences must be an integer >= 1")
    _bad(lambda b: b["selection"].update({"seed": "13"}), "selection.seed must be an integer or null")
    _bad(lambda b: b["selection"].update({"unknown": 1}), "unknown rtt_perturbation.selection key")
    _bad(lambda b: b["selection"].update({"density_tiers": {}}), "density_tiers must be a non-empty object")
    _bad(lambda b: b["selection"].update({"density_tiers": []}), "density_tiers must be a non-empty object")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"count": -1}), "count must be an integer >= 0")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"count": True}), "count must be an integer >= 0")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"count": 1.0}), "count must be an integer >= 0")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"fraction": [0.1]}), "fraction must be a two-number list")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"fraction": [0.2, 0.1]}), "0 <= lo <= hi <= 1")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"fraction": [-0.1, 0.1]}), "0 <= lo <= hi <= 1")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"fraction": [0.1, 1.1]}), "0 <= lo <= hi <= 1")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"fraction": [True, 0.5]}), "fraction entries must be numbers")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"fraction": [0.1, "0.2"]}), "fraction entries must be numbers")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"extra": 1}), "unknown rtt_perturbation.selection.density_tiers")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].pop("count"), "missing key")
    _bad(lambda b: b["selection"]["density_tiers"]["light"].update({"count": 0}) or b["selection"]["density_tiers"]["medium"].update({"count": 0}), "at least one tier with count > 0")
    _bad(lambda b: b["types"]["single"].update({"count": 3}), "must equal selection plan count P=2")
    _bad(lambda b: b["types"]["low_resource"].update({"count": 1}), "must equal selection plan count P=2")
    _bad(lambda b: b["types"]["multi_hop"].update({"hops": {"2": 1}}), "hops counts sum .* must equal selection plan count P=2")
    _bad(lambda b: b["types"]["multi_hop"].update({"hops": [1]}), "invalid hop")
    _bad(lambda b: b["selection"].update({"density_tiers": {"light": {"fraction": [0.1, 0.2], "count": 1}, "": {"fraction": [0, 1], "count": 1}}}), "tier names must be non-empty")
    # selection requires typed config.
    b = copy.deepcopy(raw)
    b.pop("types")
    b["count"] = 2
    b["pivots"] = ["en"]
    with pytest.raises(ValueError, match="selection requires rtt_perturbation.types"):
        rtt_perturb.validate_rtt_config(b, config_seed=13)
    # Selection present but malformed type.
    b = copy.deepcopy(raw)
    b["selection"] = "bogus"
    with pytest.raises(ValueError, match="selection must be a JSON object"):
        rtt_perturb.validate_rtt_config(b, config_seed=13)


# ------------------------------------------------------------------------------------------------
# Paragraphs / target sampling / risk selection
# ------------------------------------------------------------------------------------------------


def test_paragraph_spans_offsets_crlf_and_mapping():
    text = "First line one.\r\ncontinues here.\r\n\r\n  \r\nSecond para line one.\nSecond para line two.\r\n\r\nThird para."
    spans = rtt_perturb.paragraph_spans(text)
    assert len(spans) == 3
    assert text[spans[0][0]:spans[0][1]] == "First line one.\r\ncontinues here."
    assert text[spans[1][0]:spans[1][1]] == "Second para line one.\nSecond para line two."
    assert text[spans[2][0]:spans[2][1]] == "Third para."
    assert rtt_perturb.sentence_paragraph_index(spans[0][0], spans) == 0
    assert rtt_perturb.sentence_paragraph_index(spans[1][0] + 3, spans) == 1
    assert rtt_perturb.sentence_paragraph_index(spans[2][0], spans) == 2
    assert rtt_perturb.sentence_paragraph_index(len(text), spans) is None
    # Leading/trailing blank lines and lone CR.
    t2 = "\n\nAlpha paragraph.\r\rBeta paragraph.\n\n"
    sp2 = rtt_perturb.paragraph_spans(t2)
    assert [t2[s:e] for s, e in sp2] == ["Alpha paragraph.", "Beta paragraph."]
    assert rtt_perturb.paragraph_spans("") == []
    assert rtt_perturb.paragraph_spans("  \n\n \r\n") == []
    # Eligible candidates map to paragraph indices and offsets.
    bases = _para_bases(4)
    base_text = bases[1][0]["candidate_text"]
    cands = rtt_perturb.eligibility_rtt_candidates(base_text)
    assert cands and len({c["paragraph_index"] for c in cands}) == 4
    for c in cands:
        assert base_text[c["segment_start"]:c["segment_end"]] == c["source_sentence"]
        spans_b = rtt_perturb.paragraph_spans(base_text)
        assert rtt_perturb.sentence_paragraph_index(c["segment_start"], spans_b) == c["paragraph_index"]


def test_target_sampling_bounds_empty_interval_and_clamping():
    raw = _selection_cfg()
    raw["selection"]["density_tiers"] = {
        "light": {"fraction": [0.2, 0.4], "count": 1},
        "empty": {"fraction": [0.02, 0.03], "count": 1},
        "high": {"fraction": [0.9, 1.0], "count": 1},
    }
    rcfg = rtt_perturb.validate_rtt_config(raw, config_seed=13)
    defs = rtt_perturb.selection_plan_defs(rcfg, "doc")
    for n in (1, 5, 10, 37):
        for pdef in defs:
            lo, hi = pdef["fraction"]
            target = rtt_perturb.sample_selection_target(rcfg, "doc", pdef, n, n_paragraphs=100)
            import math
            lower, upper = math.ceil(lo * n), math.floor(hi * n)
            if upper < lower:
                upper = lower
            rng = random.Random(f"13:rtt:selection:target:doc:plan{pdef['plan_index']}")
            val = rng.randint(lower, upper)
            exp = min(10, max(1, val))
            assert target == exp
    # Interval gives 2..4 for N=10.
    t = rtt_perturb.sample_selection_target(rcfg, "doc", defs[0], 10, n_paragraphs=100)
    assert 2 <= t <= 4
    # Clamp to max_sentences then available paragraphs.
    rmax = copy.deepcopy(raw)
    rmax["selection"]["max_sentences"] = 2
    rmax["selection"]["min_sentences"] = 1
    rmax["selection"]["density_tiers"] = {"h": {"fraction": [0.5, 1.0], "count": 1}}
    rmax_cfg = rtt_perturb.validate_rtt_config(rmax, config_seed=13)
    pdef = rtt_perturb.selection_plan_defs(rmax_cfg, "doc")[0]
    assert rtt_perturb.sample_selection_target(rmax_cfg, "doc", pdef, 20, n_paragraphs=100) == 2
    assert rtt_perturb.sample_selection_target(rmax_cfg, "doc", pdef, 20, n_paragraphs=1) == 1
    # min_sentences clamp when incoming interval yields 0.
    rmin = copy.deepcopy(raw)
    rmin["selection"]["density_tiers"] = {"l": {"fraction": [0.0, 0.01], "count": 1}}
    rmin["selection"]["min_sentences"] = 2
    rmin["selection"]["max_sentences"] = 5
    rmin_cfg = rtt_perturb.validate_rtt_config(rmin, config_seed=13)
    pdef_min = rtt_perturb.selection_plan_defs(rmin_cfg, "doc")[0]
    assert rtt_perturb.sample_selection_target(rmin_cfg, "doc", pdef_min, 5, n_paragraphs=10) == 2
    assert rtt_perturb.sample_selection_target(rmin_cfg, "doc", pdef_min, 5, n_paragraphs=1) == 1
    # Empty interval fallback ceil(lo*N) documented.
    empty_cfg = copy.deepcopy(raw)
    empty_cfg["selection"]["density_tiers"] = {"e": {"fraction": [0.02, 0.03], "count": 1}}
    empty_cfg["selection"]["min_sentences"] = 1
    empty_cfg["selection"]["max_sentences"] = 10
    ecfg = rtt_perturb.validate_rtt_config(empty_cfg, config_seed=13)
    epdef = rtt_perturb.selection_plan_defs(ecfg, "doc")[0]
    assert rtt_perturb.sample_selection_target(ecfg, "doc", epdef, 10, n_paragraphs=10) == 1
    # Deterministic across calls.
    assert rtt_perturb.sample_selection_target(ecfg, "doc", epdef, 10, n_paragraphs=10) == 1


def test_risk_features_preference_determinism_risk_off_and_distinct_paragraphs():
    assert "In 1998 the Oxford committee (" in "In 1998 the Oxford committee ("
    f_digit = rtt_perturb.rtt_risk_features(
        "In 1998 the Oxford committee published a detailed report about production costs."
    )
    f_plain = rtt_perturb.rtt_risk_features(
        "A simple sentence explains the basic idea of the topic with enough words for testing."
    )
    assert f_digit["digit_count"] >= 1 and f_digit["proper_noun_count"] >= 1
    assert f_plain["digit_count"] == 0 and f_plain["proper_noun_count"] == 0
    assert rtt_perturb.rtt_risk_score(f_digit) > rtt_perturb.rtt_risk_score(f_plain)
    # Punctuation feature.
    f_punct = rtt_perturb.rtt_risk_features('A sentence, with (parentheses) and "quotes" here.')
    assert f_punct["punctuation_count"] >= 5
    assert set(f_digit) == {"digit_count", "proper_noun_count", "punctuation_count", "word_count", "length_score"}

    anchors, base_rows, langs = _para_bases(6)
    raw = _selection_cfg()
    raw["selection"]["density_tiers"] = {"one": {"fraction": [0.0, 1.0], "count": 1}}
    raw["selection"]["min_sentences"] = 3
    raw["selection"]["max_sentences"] = 3
    rcfg = rtt_perturb.validate_rtt_config(raw, config_seed=13)
    base_text = base_rows[0]["candidate_text"]
    pdef = rtt_perturb.selection_plan_defs(rcfg, "doc")[0]
    plan_risk = rtt_perturb.compute_selection_plan(rcfg, "doc", pdef, base_text)
    assert plan_risk["target_sentences"] == 3
    assert len(plan_risk["initial_selected"]) == 3
    assert len({c["paragraph_index"] for c in plan_risk["initial_selected"]}) == 3
    # Highest-risk sentence (paragraph 0, digits/Oxford/Vienna, comma) must be selected.
    para0 = [c for c in plan_risk["initial_selected"] if c["paragraph_index"] == 0]
    assert len(para0) == 1
    assert "1998" in para0[0]["source_sentence"] or "Oxford" in para0[0]["source_sentence"]
    # Every eligible paragraph still represented by ranked candidates; initial selection sorted by offset.
    assert len(plan_risk["ranked_candidates"]) == plan_risk["eligible_sentences"]
    starts = [c["segment_start"] for c in plan_risk["initial_selected"]]
    assert starts == sorted(starts)
    # Deterministic.
    assert rtt_perturb.compute_selection_plan(rcfg, "doc", pdef, base_text) == plan_risk
    # risk_aware false uses seeded random order (deterministic but different selection set/order).
    raw_off = copy.deepcopy(raw)
    raw_off["selection"]["risk_aware"] = False
    rcfg_off = rtt_perturb.validate_rtt_config(raw_off, config_seed=13)
    plan_rand = rtt_perturb.compute_selection_plan(rcfg_off, "doc", pdef, base_text)
    assert plan_rand["target_sentences"] == 3
    assert plan_rand == rtt_perturb.compute_selection_plan(rcfg_off, "doc", pdef, base_text)
    assert plan_rand["ranked_candidates"] != plan_risk["ranked_candidates"]
    # Different seed changes random order/ties.
    raw_seed = copy.deepcopy(raw_off)
    raw_seed["selection"]["seed"] = 99
    rcfg_seed = rtt_perturb.validate_rtt_config(raw_seed, config_seed=13)
    plan_seed = rtt_perturb.compute_selection_plan(rcfg_seed, "doc", pdef, base_text)
    assert plan_seed["ranked_candidates"] != plan_rand["ranked_candidates"]
    # Risk-aware tie-break is seeded.
    raw_risk_seed = copy.deepcopy(raw)
    raw_risk_seed["selection"]["seed"] = 99
    plan_risk_seed = rtt_perturb.compute_selection_plan(
        rtt_perturb.validate_rtt_config(raw_risk_seed, config_seed=13), "doc", pdef, base_text
    )
    assert plan_risk_seed["initial_selected"] != plan_risk["initial_selected"] or plan_risk_seed["ranked_candidates"] != plan_risk["ranked_candidates"]


def test_selection_disjoint_spans_preference_across_plans():
    anchors, base_rows, langs = _para_bases(6)
    raw = _selection_cfg()
    raw["selection"]["density_tiers"] = {"p": {"fraction": [0.0, 1.0], "count": 2}}
    raw["selection"]["min_sentences"] = 2
    raw["selection"]["max_sentences"] = 2
    rcfg = rtt_perturb.validate_rtt_config(raw, config_seed=13)
    base_text = base_rows[0]["candidate_text"]
    plans = rtt_perturb.compute_document_selection_plans(
        rcfg, "en:test-article:en", {base_rows[0]["record_id"]: base_text}, [base_rows[0]["record_id"]],
    )
    p0 = plans[0]["plan"]
    p1 = plans[1]["plan"]
    spans0 = {(c["segment_start"], c["segment_end"]) for c in p0["initial_selected"]}
    spans1 = {(c["segment_start"], c["segment_end"]) for c in p1["initial_selected"]}
    paras0 = {c["paragraph_index"] for c in p0["initial_selected"]}
    paras1 = {c["paragraph_index"] for c in p1["initial_selected"]}
    assert spans0.isdisjoint(spans1) and paras0.isdisjoint(paras1)
    # When paragraphs are insufficient, later plans reuse but still pick distinct paragraphs within plan.
    raw2 = copy.deepcopy(raw)
    raw2["selection"]["density_tiers"] = {"p": {"fraction": [0.0, 1.0], "count": 5}}
    raw2["selection"]["min_sentences"] = 3
    raw2["selection"]["max_sentences"] = 3
    rcfg2 = rtt_perturb.validate_rtt_config(raw2, config_seed=13)
    plans2 = rtt_perturb.compute_document_selection_plans(
        rcfg2, "en:test-article:en", {base_rows[0]["record_id"]: base_text}, [base_rows[0]["record_id"]],
    )
    for p in plans2.values():
        sel = p["plan"]["initial_selected"]
        assert len(sel) == 3 and len({c["paragraph_index"] for c in sel}) == 3


# ------------------------------------------------------------------------------------------------
# Generation / replay / filters / pairing
# ------------------------------------------------------------------------------------------------


def test_multisegment_generation_replay_pairing_and_stats(tmp_path):
    anchors, base_rows, langs = _para_bases(6)
    raw = _selection_cfg()
    raw["selection"]["density_tiers"] = {
        "light": {"fraction": [0.05, 0.10], "count": 1},
        "heavy": {"fraction": [0.20, 0.30], "count": 1},
    }
    cfg = {"rtt_perturbation": raw}
    rcfg = rtt_perturb.validate_rtt_config(raw, config_seed=13)
    fake = FakeRttTranslator(include_low_resource=True)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13, translator=fake, cache_dir=tmp_path / "cache",
    )
    assert rows and info["total_requested"] == 2 * 3 * 3  # P=2 plans * 3 types * 3 docs
    assert info["selection"] is True and info["plans_per_doc"] == 2
    assert info["total_generated"] == len(rows)
    assert info["by_type"]
    assert sum(info["by_density_tier"].values()) == len(rows)
    assert sum(info["by_segment_count"].values()) == len(rows)
    assert info["plan_pairing"]["plans_total"] == 2 * 3
    for r in rows:
        _base_replay_assert(r, base_rows, rcfg)
        assert r["annotations"]["rtt"]["target_sentences"] >= 1
        if "better" in r["base_record_id"] or r["base_tier"] == "better":
            pass
    # Multi-segment rows exist (target > 1).
    multi_rows = [r for r in rows if r["annotations"]["rtt"]["segment_count"] > 1]
    assert multi_rows, "expected multi-sentence rows for 6-paragraph documents"
    # Pairing: for each (doc, plan_id), all emitted rows share base/tier/target/initial selection.
    by_plan = {}
    for r in rows:
        blk = r["annotations"]["rtt"]
        ps = r["provenance"]["selection"]
        by_plan.setdefault((r["doc_id"], blk["selection_plan_id"]), []).append(r)
    for _key, prows in by_plan.items():
        first_blk = prows[0]["annotations"]["rtt"]
        first_sel = prows[0]["provenance"]["selection"]
        assert len({r["annotations"]["rtt"]["rtt_type"] for r in prows}) == len(prows)
        for r in prows:
            b = r["annotations"]["rtt"]
            ps = r["provenance"]["selection"]
            assert r["base_record_id"] == prows[0]["base_record_id"]
            assert r["base_tier"] == prows[0]["base_tier"]
            assert b["density_tier"] == first_blk["density_tier"]
            assert b["target_sentences"] == first_blk["target_sentences"]
            assert b["eligible_sentences"] == first_blk["eligible_sentences"]
            assert b["eligible_paragraphs"] == first_blk["eligible_paragraphs"]
            assert b["target_fraction"] == first_blk["target_fraction"]
            assert ps["initial_selected"] == first_sel["initial_selected"]
    # Stats per-doc invariants.
    for did, st in info["per_doc"].items():
        segs_gen = sum(r["annotations"]["rtt"]["segment_count"] for r in rows if r["doc_id"] == did)
        assert st["segments_generated"] == segs_gen
        assert sum(st["skip_counts"].values()) == st["attempts_total"] - segs_gen
        assert st["attempts_total"] == sum(d["attempts_total"] for d in st["by_type"].values())
        assert st["attempts_total"] == sum(d["attempts_total"] for d in st["by_density_tier"].values())
        assert st["attempts_total"] == sum(d["attempts_total"] for d in st["by_segment_count"].values())
        assert st["requested"] == 6 and st["generated"] + st["shortfall"] == st["requested"]
    # Deterministic rerun with cache: identical rows, zero translator calls.
    fake2 = FakeRttTranslator(include_low_resource=True)
    rows2, info2 = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13, translator=fake2, cache_dir=tmp_path / "cache",
    )
    assert rows2 == rows and fake2.calls == []
    assert info2["cache"]["misses"] == 0


def test_multisegment_filters_retry_replacement_and_shortfall(tmp_path):
    anchors, base_rows, langs = _para_bases(6)
    raw = _selection_cfg()
    raw["selection"]["density_tiers"] = {"only": {"fraction": [0.0, 1.0], "count": 1}}
    raw["selection"]["min_sentences"] = 2
    raw["selection"]["max_sentences"] = 2
    raw["max_attempts_per_row"] = 24
    raw["types"] = {
        "single": {"enabled": True, "type": "single_round", "pivots": ["en"]},
    }
    cfg = {"rtt_perturbation": raw}
    rcfg = rtt_perturb.validate_rtt_config(raw, config_seed=13)
    # Make the highest-risk sentence (paragraph 0 sentence containing 1998) fail via noop, forcing retry.
    def _fail_one_para0(src_l, tgt_l, text):
        if "1998" in text:
            return text  # noop through both legs -> back == source
        return text + " xx"
    fake = FakeRttTranslator(pairs=[(lg, "en") for lg in ("en", "fr", "de")] + [("en", lg) for lg in ("en", "fr", "de")], handler=_fail_one_para0)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13, translator=fake, cache_dir=tmp_path / "cache_retry",
    )
    assert rows
    for r in rows:
        _base_replay_assert(r, base_rows, rcfg)
    # At least one row needed a replacement (segment attempt >= 1 or skipped_attempts nonempty).
    retried = [r for r in rows if r["provenance"]["selection"]["skipped_attempts"]]
    assert retried, "expected retry/replacement rows"
    for r in retried:
        ps = r["provenance"]["selection"]
        assert any(sk["reason"] == "noop" for sk in ps["skipped_attempts"])
        assert ps["skip_counts"].get("noop", 0) >= 1
        assert r["annotations"]["rtt"]["segment_count"] == 2
        assert len({s["paragraph_index"] for s in r["annotations"]["rtt"]["segments"]}) == 2
    # All attempts fail (noop everywhere) -> honest shortfall, no rows.
    fake_noop = FakeRttTranslator(
        pairs=[(lg, "en") for lg in ("en", "fr", "de")] + [("en", lg) for lg in ("en", "fr", "de")],
        handler=lambda a, b, t: t,
    )
    rows_n, info_n = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13, translator=fake_noop, cache_dir=tmp_path / "cache_noop",
    )
    assert rows_n == []
    assert info_n["total_generated"] == 0 and info_n["total_shortfall"] == info_n["total_requested"]
    assert info_n["skip_counts"].get("noop", 0) > 0
    for st in info_n["per_doc"].values():
        assert sum(st["skip_counts"].values()) == st["attempts_total"]
    # Attempt budget = 1 -> each row can make only one translation attempt (target 2 impossible).
    raw_b1 = copy.deepcopy(raw)
    raw_b1["max_attempts_per_row"] = 1
    rows_b1, info_b1 = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, {"rtt_perturbation": raw_b1}, 13,
        translator=FakeRttTranslator(include_low_resource=True), cache_dir=tmp_path / "cache_b1",
    )
    assert rows_b1 == [] and info_b1["total_shortfall"] == info_b1["total_requested"]
    assert all(st["attempts_total"] == 1 for st in info_b1["per_doc"].values() if st["requested"])
    # Duplicate candidate text against existing row -> skipped/rejected honestly; attempts invariant holds.
    okay_rows, _ = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13,
        translator=FakeRttTranslator(pairs=[(lg, "en") for lg in ("en", "fr", "de")] + [("en", lg) for lg in ("en", "fr", "de")]),
        cache_dir=tmp_path / "cache_dup",
    )
    assert okay_rows
    dup = okay_rows[0]
    rows_dup, info_dup = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13,
        deterministic_neg_rows=[{"base_record_id": dup["base_record_id"], "candidate_text": dup["candidate_text"]}],
        translator=FakeRttTranslator(pairs=[(lg, "en") for lg in ("en", "fr", "de")] + [("en", lg) for lg in ("en", "fr", "de")]),
        cache_dir=tmp_path / "cache_dup",
    )
    assert all(r["candidate_text"] != dup["candidate_text"] for r in rows_dup)
    assert info_dup["skip_counts"].get("duplicate_text", 0) >= 1 or info_dup["skip_counts"].get("row_abandoned_shortfall", 0) >= 1
    for st in info_dup["per_doc"].values():
        assert sum(st["skip_counts"].values()) == st["attempts_total"] - st["segments_generated"]


def test_selection_composite_argos_chains_and_paired_plans(tmp_path):
    anchors, base_rows, langs = _para_bases(5)
    raw = _selection_cfg()
    raw["selection"]["density_tiers"] = {"light": {"fraction": [0.05, 0.1], "count": 1}}
    raw["selection"]["min_sentences"] = 2
    raw["selection"]["max_sentences"] = 2
    raw["types"] = {
        "mh": {"enabled": True, "type": "multi_hop", "hops": [3], "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]},
        "single": {"enabled": True, "type": "single_round", "pivots": ["en", "fr"]},
    }
    fake = FakeRttTranslator(include_low_resource=True)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, {"rtt_perturbation": raw}, 13,
        translator=fake, cache_dir=tmp_path / "cache_comp",
    )
    assert rows and info["plans_per_doc"] == 1
    for r in rows:
        blk = r["annotations"]["rtt"]
        assert blk["rtt_type"] in ("multi_hop", "single_round")
        if blk["rtt_type"] == "multi_hop":
            assert blk["hops"] == 3 and len(blk["pivot_chain"]) == 3
        else:
            assert blk["hops"] == 1
        assert len(blk["hop_directions"]) == blk["hops"] + 1
        assert set(blk["models"]) == set(blk["hop_directions"])
        for seg in blk["segments"]:
            assert len(seg["hop_outputs"]) == blk["hops"] + 1
    comp_vals = [v for r in rows for v in r["annotations"]["rtt"]["models"].values() if v.startswith("composite:")]
    assert comp_vals and all(v.startswith("composite:") for v in comp_vals)
    # Paired rows share plan id, and both types present per plan where not shortfall.
    plans = Counter((r["doc_id"], r["annotations"]["rtt"]["selection_plan_id"]) for r in rows)
    assert plans and all(c >= 1 for c in plans.values())


# ------------------------------------------------------------------------------------------------
# E2E triplets / validator / manifest / report / reader
# ------------------------------------------------------------------------------------------------


def _selection_e2e_patch():
    raw = _selection_cfg()
    raw["selection"]["density_tiers"] = {
        "light": {"fraction": [0.05, 0.10], "count": 1},
        "heavy": {"fraction": [0.20, 0.30], "count": 1},
    }
    raw["selection"]["min_sentences"] = 2
    raw["selection"]["max_sentences"] = 2
    raw["types"] = {
        "single": {"enabled": True, "type": "single_round", "count": 2, "pivots": ["en", "fr"]},
        "multi_hop": {"enabled": True, "type": "multi_hop", "hops": [2], "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]},
    }
    return {
        "rtt_perturbation": raw,
        "triplets": {
            "negatives_per_positive": 3, "multi_negatives_per_positive": 1,
            "rtt_negatives_per_positive": 1,
        },
    }


def test_selection_e2e_triplets_manifest_report_reader_validator_and_tamper(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=1)
    # Give toy texts multiple paragraphs so multi-sentence selection targets > 1.
    import test_triplets as tt
    para_orig = {}
    for title, per_lang in tt.TEXTS.items():
        for lg, txt in per_lang.items():
            para_orig[(title, lg)] = txt
            sents = [s.strip() for s in txt.split(". ") if s.strip()]
            if len(sents) >= 2:
                half = len(sents) // 2
                p1 = ". ".join(sents[:half]) + "."
                p2 = ". ".join(sents[half:])
                if not p2.rstrip().endswith("."):
                    p2 = p2.rstrip() + "."
                tt.TEXTS[title][lg] = p1 + "\n\n" + p2
    monkeypatch.setattr(
        rtt_perturb, "ArgosTranslator",
        lambda packages_dir=None: FakeRttTranslator(include_low_resource=True),
    )
    try:
        out = _build_toy(
            tmp_path, monkeypatch, anchors_n=1, fixture=fixture,
            build_dir="out_rtt_sel", patch=_selection_e2e_patch(),
        )
    finally:
        for (title, lg), txt in para_orig.items():
            tt.TEXTS[title][lg] = txt
    validator = _load_validator()
    errs = validator.validate(out)
    assert errs == [], errs[:15]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    rtt_rows = [r for r in rows if r["candidate_kind"] == "rtt_perturbed"]
    assert rtt_rows
    assert all("segments" in r["annotations"]["rtt"] for r in rtt_rows)
    assert all(r["annotations"]["rtt"]["target_sentences"] >= 1 for r in rtt_rows)
    ri = manifest["negatives"]["rtt_perturbation"]
    assert ri["selection"] is True and ri["plans_per_doc"] == 2
    assert ri["selection_config"] == manifest["config"]["rtt_perturbation"]["selection"]
    assert ri["by_density_tier"] == dict(sorted(Counter(
        r["annotations"]["rtt"]["density_tier"] for r in rtt_rows
    ).items()))
    assert ri["by_segment_count"] == {
        k: v for k, v in sorted(Counter(
            str(r["annotations"]["rtt"]["segment_count"]) for r in rtt_rows
        ).items(), key=lambda kv: int(kv[0]))
    }
    assert manifest["counts"]["by_density_tier"] == ri["by_density_tier"]
    assert manifest["counts"]["by_segment_count"] == ri["by_segment_count"]
    assert ri["tier_stats"] and ri["segment_stats"] and ri["plan_pairing"]["plans_total"] == 2 * 8
    assert ri["attempts_total"] == sum(st["attempts_total"] for st in ri["per_doc"].values())
    for did, st in ri["per_doc"].items():
        segs_gen = sum(r["annotations"]["rtt"]["segment_count"] for r in rtt_rows if r["doc_id"] == did)
        assert st["segments_generated"] == segs_gen
        assert sum(st["skip_counts"].values()) == st["attempts_total"] - segs_gen
    # Triplets: selection RTT triplets carry extra row-level + payload keys.
    rtt_trips = [t for t in trips if isinstance(t.get("rtt_negative"), dict)]
    assert rtt_trips
    row_by_id = {r["record_id"]: r for r in rtt_rows}
    for t in rtt_trips:
        blk = row_by_id[t["negative_record_id"]]["annotations"]["rtt"]
        assert t["rtt_type"] == blk["rtt_type"] == t["rtt_negative"]["rtt_type"]
        assert t["hops"] == blk["hops"] == t["rtt_negative"]["hops"]
        assert t["pivot_chain"] == blk["pivot_chain"] == t["rtt_negative"]["pivot_chain"]
        assert t["density_tier"] == blk["density_tier"] == t["rtt_negative"]["density_tier"]
        assert t["selection_plan_id"] == blk["selection_plan_id"] == t["rtt_negative"]["selection_plan_id"]
        assert t["segment_count"] == blk["segment_count"] == t["rtt_negative"]["segment_count"]
        assert set(t["rtt_negative"]) == {
            "label_status", "errors", "scores", "pivot", "rtt_type", "hops", "pivot_chain",
            "density_tier", "selection_plan_id", "segment_count",
        }
        assert "gold_negative" not in t and "llm_negative" not in t
    for t in trips:
        if not isinstance(t.get("rtt_negative"), dict):
            assert "rtt_type" not in t and "density_tier" not in t and "segment_count" not in t
    assert manifest["sampling"]["counts"]["by_rtt_density_tier"] == dict(sorted(Counter(
        t["density_tier"] for t in rtt_trips
    ).items()))
    assert manifest["sampling"]["counts"]["by_rtt_segment_count"] == {
        k: v for k, v in sorted(Counter(str(t["segment_count"]) for t in rtt_trips).items(), key=lambda kv: int(kv[0]))
    }
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    for token in ("density_tier", "selection_plan_id", "segment_count", "by density tier", "plan pairing"):
        assert token in report, token
        assert token in html_text, token
    assert any(r["annotations"]["rtt"]["segment_count"] >= 2 for r in rtt_rows)

    def _copy(name):
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    # Tamper 1: bad segment offset / candidate replay.
    d = _copy("sel_bad_offset")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    rr["annotations"]["rtt"]["segments"][0]["segment_start"] += 1
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("RTT selection segment" in e for e in errs), errs[:10]

    d = _copy("sel_bad_replay")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    rr["candidate_text"] = rr["candidate_text"] + " TAMPER"
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("candidate_text != base_text with all segments spliced" in e for e in errs), errs[:10]

    # Tamper 2: overlapping segment offsets (shift second segment to overlap if present, else duplicate).
    multi = next((r for r in rtt_rows if r["annotations"]["rtt"]["segment_count"] >= 2), None)
    if multi is not None:
        d = _copy("sel_overlap")
        rws = _jsonl(d / "candidates.jsonl")
        rr = next(r for r in rws if r["record_id"] == multi["record_id"])
        s0, s1 = rr["annotations"]["rtt"]["segments"][0], rr["annotations"]["rtt"]["segments"][1]
        s1["segment_start"] = s0["segment_start"]
        s1["segment_end"] = s0["segment_end"]
        s1["source_sentence"] = s0["source_sentence"]
        _write_jsonl(d / "candidates.jsonl", rws)
        errs = validator.validate(d)
        assert any("not sorted/non-overlapping" in e or "duplicate paragraph_index" in e for e in errs), errs[:10]

    # Tamper 3: duplicate paragraph_index across segments.
    if multi is not None:
        d = _copy("sel_dup_para")
        rws = _jsonl(d / "candidates.jsonl")
        rr = next(r for r in rws if r["record_id"] == multi["record_id"])
        rr["annotations"]["rtt"]["segments"][1]["paragraph_index"] = rr["annotations"]["rtt"]["segments"][0]["paragraph_index"]
        _write_jsonl(d / "candidates.jsonl", rws)
        errs = validator.validate(d)
        assert any("duplicate paragraph_index" in e for e in errs), errs[:10]

    # Tamper 4: bad density tier / target / risk metadata / attempt.
    d = _copy("sel_bad_tier")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    rr["annotations"]["rtt"]["density_tier"] = "bogus"
    rr["annotations"]["rtt"]["target_sentences"] = 999
    rr["annotations"]["rtt"]["segments"][0]["risk_score"] = 999.0
    rr["annotations"]["rtt"]["segments"][0]["attempt"] = 999
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("density_tier" in e for e in errs), errs[:10]
    assert any("target_sentences" in e for e in errs), errs[:10]
    assert any("risk_score" in e for e in errs), errs[:10]
    assert any("attempt" in e for e in errs), errs[:10]

    # Tamper 5: paired plan base mismatch (row base swapped to another eligible base under base_tier both).
    d = _copy("sel_pair_base")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed" and r["lang"] == "fr" and r["base_tier"] == "better")
    # point at human base row but keep base_text mismatch too; either way plan base check trips
    rr["base_record_id"] = rr["base_record_id"].replace(":better", ":human")
    rr["base_tier"] = "human"
    rr["provenance"]["base_record_id"] = rr["base_record_id"]
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("plan base" in e for e in errs), errs[:10]

    # Tamper: selection_plan_id / paired plan metadata mismatch.
    d = _copy("sel_plan_id")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    rr["annotations"]["rtt"]["selection_plan_id"] = "wrong:selplan9:none"
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("plan id" in e for e in errs), errs[:10]

    # Tamper: provenance initial/selected candidates and attempts accounting.
    d = _copy("sel_prov_tamper")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    ps = rr["provenance"]["selection"]
    ps["initial_selected"] = []
    ps["selected_candidates"] = []
    ps["attempts_total"] = 1
    ps["skip_counts"] = {"noop": 5}
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("initial_selected" in e for e in errs), errs[:10]
    assert any("selected_candidates" in e for e in errs), errs[:10]
    assert any("attempts_total" in e for e in errs), errs[:10]

    # Tamper 6: manifest stats tamper (tier stats, by_density_tier, plan pairing, counts).
    d = _copy("sel_manifest_stats")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["negatives"]["rtt_perturbation"]["by_density_tier"] = {"wrong": 999}
    m["negatives"]["rtt_perturbation"]["tier_stats"]["light"]["generated"] = 999
    m["negatives"]["rtt_perturbation"]["plan_pairing"]["plans_complete"] = 999
    m["negatives"]["rtt_perturbation"]["selection_config"]["risk_aware"] = False
    m["counts"]["by_density_tier"] = {"wrong": 999}
    m["counts"]["by_segment_count"] = {"999": 1}
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("by_density_tier" in e for e in errs), errs[:15]
    assert any("tier_stats" in e or "tier_stats[light]" in e or "by_density_tier" in e for e in errs)
    assert any("plan_pairing" in e for e in errs), errs[:15]
    assert any("counts.by_density_tier" in e for e in errs), errs[:15]
    assert any("counts.by_segment_count" in e for e in errs), errs[:15]

    # Tamper 7: per-doc attempts/skip invariant tamper and segment count stats tamper.
    d = _copy("sel_per_doc_stats")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    did0 = next(iter(m["negatives"]["rtt_perturbation"]["per_doc"]))
    st0 = m["negatives"]["rtt_perturbation"]["per_doc"][did0]
    st0["attempts_total"] = 1
    st0["by_segment_count"] = {"999": {"requested": 1, "generated": 1, "shortfall": 0,
                                       "attempts_total": 1, "skip_counts": {}, "segments_generated": 1}}
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("attempts_total" in e for e in errs), errs[:15]
    assert any("by_segment_count" in e for e in errs), errs[:15]

    # Tamper 8: triplet metadata tamper (missing selection keys / mismatch / extra on non-selection).
    d = _copy("sel_trip_meta")
    trs = _jsonl(d / "triplets.jsonl")
    rt = next(t for t in trs if isinstance(t.get("rtt_negative"), dict))
    rt["rtt_negative"].pop("density_tier")
    rt["segment_count"] = 999
    _write_jsonl(d / "triplets.jsonl", trs)
    errs = validator.validate(d)
    assert any("rtt_negative keys" in e for e in errs), errs[:10]
    assert any("triplet row-level segment_count" in e for e in errs), errs[:10]

    d = _copy("sel_trip_row_field")
    trs = _jsonl(d / "triplets.jsonl")
    rt = next(t for t in trs if isinstance(t.get("rtt_negative"), dict))
    rt["density_tier"] = "heavy" if rt["density_tier"] != "heavy" else "light"
    _write_jsonl(d / "triplets.jsonl", trs)
    errs = validator.validate(d)
    assert any("triplet row-level density_tier" in e for e in errs), errs[:10]

    # Tamper 9: config selection tamper rejected by validator config normalization.
    d = _copy("sel_bad_config")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["config"]["rtt_perturbation"]["selection"]["distinct_paragraphs"] = False
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("rtt_perturbation" in e for e in errs), errs[:10]


def test_v3_config_and_v1_v2_snapshots_unchanged():
    from synth_mqm import triplets

    repo = Path(__file__).resolve().parents[1]
    v3 = triplets.load_triplets_config(repo / "configs" / "triplets-8lang-5docs-v3.json")
    assert v3["name"] == "triplets-8lang-5docs-v3"
    rcfg = v3["rtt_perturbation"]
    assert rcfg["selection"] == {
        "distinct_paragraphs": True, "risk_aware": True,
        "min_sentences": 1, "max_sentences": 10, "seed": 13,
        "density_tiers": {
            "light": {"fraction": [0.02, 0.05], "count": 1},
            "medium": {"fraction": [0.05, 0.1], "count": 2},
            "heavy": {"fraction": [0.1, 0.2], "count": 1},
        },
    }
    assert rcfg["types"]["single"]["count"] == 4
    assert rcfg["types"]["multi_hop"]["hops"] == [3, 4]
    assert rcfg["types"]["low_resource"]["count"] == 4
    assert rcfg["types"]["low_resource"]["pivots"] == ["hi", "sw", "bn", "id"]
    assert rcfg["max_attempts_per_row"] == 24
    assert rtt_perturb.rtt_typed_requested_per_doc(rcfg) == 4 * 3
    # Same non-RTT kernels as v2.
    v2 = json.loads((repo / "configs" / "triplets-8lang.json").read_text(encoding="utf-8"))
    v3_raw = json.loads((repo / "configs" / "triplets-8lang-5docs-v3.json").read_text(encoding="utf-8"))
    assert v2["name"] == "triplets-8lang-5docs-v2"
    assert "selection" not in v2["rtt_perturbation"]
    for key in ("languages", "seed", "acquisition", "triplets", "evaluation", "llm", "output"):
        if key == "triplets":
            assert v3_raw["triplets"]["exclude_noop_better"] is True
            v3_trip = {k: v for k, v in v3_raw["triplets"].items() if k != "exclude_noop_better"}
            assert v3_trip == v2["triplets"], key
        else:
            assert v3_raw[key] == v2[key], key
    # v3 strength-tier blocks replace v2 counts (perturbation-strength-tiers task).
    assert "strength_tiers" in v3_raw["multi_perturbation"] and "counts" not in v3_raw["multi_perturbation"]
    assert "strength_tiers" in v3_raw["llm_perturbation"] and "counts" not in v3_raw["llm_perturbation"]
    assert v3_raw["multi_perturbation"]["ops"] == v2["multi_perturbation"]["ops"]
    assert v3_raw["llm_perturbation"]["ops"] == v2["llm_perturbation"]["ops"]
    v1 = json.loads((repo / "configs" / "triplets-8lang-5docs-v1.json").read_text(encoding="utf-8"))
    assert v1["name"] == "triplets-8lang-5docs-v1"
    assert "types" not in v1["rtt_perturbation"] and "selection" not in v1["rtt_perturbation"]
    assert v1["rtt_perturbation"]["count"] == 2 and v1["rtt_perturbation"]["pivots"] == ["en", "fr"]
    # Legacy v2 config still normalizes to the same typed shape without selection.
    norm_v2 = rtt_perturb.validate_rtt_config(v2["rtt_perturbation"], config_seed=13)
    assert "selection" not in norm_v2
    assert norm_v2["types"]["single"]["count"] == 2
    assert norm_v2["types"]["multi_hop"]["hops"] == {"2": 1, "3": 1, "4": 1}


def test_evaluate_triplets_rtt_selection_metadata_breakdowns_and_strata(tmp_path):
    from synth_mqm.evaluate_triplets import (
        _triplet_stratum_value,
        evaluate_triplet_dataset,
        normalize_evaluation_config,
    )

    cfg = normalize_evaluation_config({"stratify_by": ["rtt_density_tier", "rtt_segment_count"]})
    assert cfg["stratify_by"] == ["rtt_density_tier", "rtt_segment_count"]
    assert _triplet_stratum_value({
        "rtt_negative": {"rtt_type": "multi_hop", "hops": 2, "density_tier": "medium", "segment_count": 3},
    }, "rtt_density_tier") == "medium"
    assert _triplet_stratum_value({
        "density_tier": "heavy", "segment_count": 2, "rtt_negative": {"rtt_type": "single_round"},
    }, "rtt_segment_count") == "2"
    assert _triplet_stratum_value({"rtt_negative": {"pivot": "en"}}, "rtt_density_tier") == "n/a"

    d = _make_tiny_dataset(tmp_path)
    def _read(name):
        return _jsonl(d / name)
    def _write(name, rows_):
        _write_jsonl(d / name, rows_)
    trips = _read("triplets.jsonl")
    rows = _read("candidates.jsonl")
    t1 = next(t for t in trips if t["triplet_id"] == "t1")
    t1.pop("gold_negative", None)
    t1.update({
        "negative_group": "negative_rtt", "negative_complexity": "rtt",
        "negative_ops": ["rtt_en"], "negative_op": "rtt_en",
        "negative_injected_error_count": None,
        "rtt_type": "multi_hop", "hops": 2, "pivot_chain": ["en", "fr"],
        "density_tier": "medium", "selection_plan_id": "plan1", "segment_count": 3,
        "rtt_negative": {
            "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None, "pivot": "en",
            "rtt_type": "multi_hop", "hops": 2, "pivot_chain": ["en", "fr"],
            "density_tier": "medium", "selection_plan_id": "plan1", "segment_count": 3,
        },
    })
    nrow = next(r for r in rows if r["record_id"] == t1["negative_record_id"])
    nrow.update({
        "candidate_kind": "rtt_perturbed", "group": "negative_rtt", "negative_family": "rtt",
        "complexity": "rtt", "n_injected_errors": None,
        "perturbation": "rtt_en", "perturbation_ops": ["rtt_en"],
    })
    nrow["annotations"] = {
        "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None,
        "rtt": {
            "pivot": "en", "rtt_type": "multi_hop", "hops": 2, "pivot_chain": ["en", "fr"],
            "density_tier": "medium", "selection_plan_id": "plan1", "segment_count": 3,
            "segments": [{"segment_index": i, "source_sentence": f"s{i}", "back_translated_sentence": f"b{i}"} for i in range(3)],
        },
    }
    _write("triplets.jsonl", trips)
    _write("candidates.jsonl", rows)
    out = tmp_path / "eval_rtt_sel_trip"
    summary = evaluate_triplet_dataset(
        d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out,
        evaluation_config={
            "sample_triplets": None, "sample_direct_pairs": None,
            "sample_seed": 13, "stratify_by": ["rtt_density_tier", "rtt_segment_count"],
        },
    )
    tr = summary["triplets"]
    assert len(tr["by_rtt_density_tier"]) == 1 and tr["by_rtt_density_tier"][0]["rtt_density_tier"] == "medium"
    assert tr["by_rtt_density_tier"][0]["n"] == 1
    assert len(tr["by_rtt_segment_count"]) == 1 and tr["by_rtt_segment_count"][0]["rtt_segment_count"] == 3
    trip_rows = _jsonl(out / "results" / "triplets.jsonl")
    t1r = next(r for r in trip_rows if r["triplet_id"] == "t1")
    assert t1r["rtt_density_tier"] == "medium" and t1r["rtt_segment_count"] == 3
    assert t1r["rtt_selection_plan_id"] == "plan1"
    strata = summary["evaluation_sampling"]["triplets"]["strata"]
    assert any("rtt_density_tier=medium" in k and "rtt_segment_count=3" in k for k in strata), list(strata)[:10]
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "density tier" in md and "segment count" in md and "medium" in md


# ------------------------------------------------------------------------------------------------
# Evaluator multi-segment replay
# ------------------------------------------------------------------------------------------------


def test_evaluate_rtt_types_multisegment_replay_aggregate_breakdowns(tmp_path):
    d = tmp_path / "tiny-rtt-selection"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({
        "name": "tiny-rtt-selection", "dataset_type": "triplets", "languages": ["en", "fr", "de"],
    }), encoding="utf-8")
    FR_S1, FR_B1 = "Le chat dort sur le tapis rouge.", "Le chat dort sur le tapis rouge xx."
    FR_S2, FR_B2 = "Un autre chat regarde la fenetre ouverte.", "Un autre chat regarde la fenetre ouverte yy."
    FR_S3, FR_B3 = "La maison reste calme pendant la nuit.", "La maison reste calme pendant la nuit zz."
    # Legacy single-sentence row (no segments) plus one multi-segment selection row with 2 segments.
    legacy = {
        "record_id": "a1:fr:better:rtt_1_en", "anchor_id": "en:a1", "lang": "fr", "doc_id": "en:a1:fr",
        "candidate_kind": "rtt_perturbed", "group": "negative_rtt", "negative_family": "rtt",
        "base_tier": "better", "complexity": "rtt", "n_injected_errors": None,
        "candidate_text": "candidate", "base_text": "base",
        "annotations": {
            "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None,
            "rtt": {
                "source_sentence": FR_S3, "back_translated_sentence": FR_B3, "pivot_text": "p",
                "segment_start": 0, "segment_end": 1, "pivot": "en", "rtt_type": "single_round",
                "hops": 1, "pivot_chain": ["en"], "hop_directions": [], "hop_outputs": ["p", "q"],
                "provider": "argos", "models": {},
            },
        },
    }
    segs = [
        {"segment_index": 0, "source_sentence": FR_S1, "segment_start": 0, "segment_end": 5,
         "paragraph_index": 0, "risk_score": 1.0, "risk_features": {}, "attempt": 0,
         "hop_outputs": ["p1", FR_B1], "back_translated_sentence": FR_B1},
        {"segment_index": 1, "source_sentence": FR_S2, "segment_start": 10, "segment_end": 15,
         "paragraph_index": 1, "risk_score": 0.5, "risk_features": {}, "attempt": 0,
         "hop_outputs": ["p2", FR_B2], "back_translated_sentence": FR_B2},
    ]
    multi = {
        "record_id": "a1:fr:better:rtt_2_en", "anchor_id": "en:a1", "lang": "fr", "doc_id": "en:a1:fr",
        "candidate_kind": "rtt_perturbed", "group": "negative_rtt", "negative_family": "rtt",
        "base_tier": "better", "complexity": "rtt", "n_injected_errors": None,
        "candidate_text": "candidate2", "base_text": "base2",
        "annotations": {
            "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None,
            "rtt": {
                "rtt_type": "multi_hop", "hops": 2, "pivot_chain": ["en", "de"],
                "pivot": "en", "hop_directions": ["fr->en", "en->de", "de->fr"],
                "provider": "argos", "models": {}, "density_tier": "medium",
                "selection_plan_id": "en:a1:fr:selplan1:medium", "plan_index": 1,
                "target_sentences": 2, "eligible_sentences": 10, "eligible_paragraphs": 6,
                "target_fraction": 0.2, "segment_count": 2, "segments": segs,
            },
        },
    }
    _write_jsonl(d / "candidates.jsonl", [legacy, multi])
    prep = evaluate_rtt_types.prepare_rtt_type_evaluation(evaluate_rtt_types.load_rtt_dataset(d))
    assert prep["inputs_meta"]["rtt_rows"] == 2
    assert prep["inputs_meta"]["total_segments"] == 3
    assert prep["inputs_meta"]["rows_with_segments"] == 1
    assert prep["inputs_meta"]["legacy_rows"] == 1
    assert prep["inputs_meta"]["total_occurrences"] == 3
    assert prep["inputs_meta"]["unique_judge_inputs"] == 3
    for u in prep["unique_inputs"].values():
        for forbidden in ("rtt_type", "density_tier", "selection_plan_id", "multi_hop", "medium", "rtt_2"):
            assert forbidden not in u["user_prompt"]
    replay_path = tmp_path / "rtt-ms-replay.jsonl"
    entries = []
    for src, back, errs in (
        (FR_S1, FR_B1, [_err("major", "accuracy/omission")]),
        (FR_S2, FR_B2, [_err("minor", "fluency/grammar")]),
        (FR_S3, FR_B3, []),
    ):
        key = __import__("synth_mqm.evaluate", fromlist=["judge_input_key"]).judge_input_key("fr", "fr", src, back)
        entries.append({
            "request_id": __import__("synth_mqm.evaluate", fromlist=["judge_request_id"]).judge_request_id(key),
            "response": {"errors": errs},
        })
    replay_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    backend = ReplayBackend.from_file(replay_path, model="replay-test", default_provider="replay")
    out = tmp_path / "eval-rtt-selection"
    summary = evaluate_rtt_types.evaluate_rtt_type_dataset(
        d, backend, model="replay-test", concurrency=2, out_dir=out, max_attempts=1,
    )
    assert summary["blind"] is True and summary["inputs"]["total_segments"] == 3
    u = summary["usage"]
    assert u["requests"] == 3 and u["accepted"] == 3 and u["failed"] == 0 and u["cost_usd"] == 0.0
    # Legacy row penalty 0; multi row penalty 5 + 1 = 6.
    ov = summary["overall"]
    assert ov["n"] == 2 and ov["judged"] == 2
    assert ov["mean_penalty_total"] == 3.0
    assert ov["flagged"] == 1 and ov["flagged_pct"] == 50.0
    res_rows = _jsonl(out / "results" / "rtt_rows.jsonl")
    legacy_r = next(r for r in res_rows if r["record_id"] == legacy["record_id"])
    multi_r = next(r for r in res_rows if r["record_id"] == multi["record_id"])
    assert legacy_r["segment_count"] == 1 and legacy_r["density_tier"] is None
    assert legacy_r["judge_score"]["penalty_total"] == 0.0 and legacy_r["judged"] is True
    assert len(legacy_r["segments"]) == 1 and legacy_r["provenance"] is not None
    assert multi_r["density_tier"] == "medium" and multi_r["segment_count"] == 2
    assert multi_r["judge_score"]["penalty_total"] == 6.0
    assert multi_r["judge_score"]["error_count"] == 2
    assert multi_r["any_accuracy_terminology"] is True and multi_r["any_major_critical"] is True
    assert multi_r["penalty_total"] == 6.0 and multi_r["flagged"] is True
    assert len(multi_r["segments"]) == 2
    assert [s["segment_index"] for s in multi_r["segments"]] == [0, 1]
    assert multi_r["segments"][0]["paragraph_index"] == 0 and multi_r["segments"][1]["paragraph_index"] == 1
    assert multi_r["segments"][0]["judge_score"]["penalty_total"] == 5.0
    assert multi_r["segments"][1]["judge_score"]["penalty_total"] == 1.0
    by_density = {r["density_tier"]: r for r in summary["by_density_tier"]}
    assert by_density["medium"]["n"] == 1 and by_density["medium"]["mean_penalty_total"] == 6.0
    assert by_density[None]["n"] == 1 and by_density[None]["mean_penalty_total"] == 0.0
    by_seg = {r["segment_count"]: r for r in summary["by_segment_count"]}
    assert by_seg[1]["n"] == 1 and by_seg[2]["n"] == 1 and by_seg[2]["mean_penalty_total"] == 6.0
    by_td = {(r["rtt_type"], r["density_tier"]): r for r in summary["by_rtt_type_x_density_tier"]}
    assert ("multi_hop", "medium") in by_td and ("single_round", None) in by_td
    assert summary["segments"]["segment_occurrences"] == 3
    assert summary["segments"]["overall"]["n"] == 3 and summary["segments"]["overall"]["judged"] == 3
    assert summary["segments"]["overall"]["mean_penalty_total"] == 2.0
    rk = summary["rankings"]
    assert "by_density_tier_mean_penalty_asc" in rk
    assert "by_segment_count_mean_penalty_asc" in rk
    assert "by_rtt_type_x_density_tier_mean_penalty_asc" in rk
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    for token in ("By density tier", "By segment count", "By RTT type × density tier",
                  "Segment-level judge summary", "By density tier — mean penalty ascending",
                  "By segment count — mean penalty ascending", "pending audit"):
        assert token in md, token
