"""Offline tests for the round-trip-translation (RTT) negative tier (fake translator; no network)."""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_perturbation_triplets import _llm_unit_fixture  # noqa: E402
from test_triplet_eval import _err, _make_tiny_dataset, _replay_backend  # noqa: E402
from test_triplets import (  # noqa: E402
    LANGS,
    TEXTS,
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
    _write_replay_fixture,
)

from synth_mqm import (  # noqa: E402
    evaluate,
    evaluate_rtt_types,
    rtt_perturb,
    triplets,
)
from synth_mqm.evaluate_triplets import (  # noqa: E402
    _triplet_stratum_value,
    build_judged_pairs,
    evaluate_triplet_dataset,
)
from synth_mqm.llm import ReplayBackend  # noqa: E402
from synth_mqm.llm_perturb import levenshtein_ratio  # noqa: E402
from synth_mqm.perturb import word_count  # noqa: E402


class FakeRttTranslator:
    """Deterministic local translator fake.

    Default translation appends a small deterministic token proportional to the input length
    on each direction, so target->pivot->target yields a bounded non-noop edit that passes the
    configured RTT filters for any supported target script.
    """

    provider = "argos"

    def __init__(self, *, pairs=None, handler=None, version_suffix="v1", include_low_resource=False):
        if pairs is None:
            pairs = []
            for lg in LANGS:
                if lg == "en":
                    continue
                pairs.extend([(lg, "en"), ("en", lg)])
            if include_low_resource:
                for lg in rtt_perturb.RTT_LOW_RESOURCE_LANGS:
                    pairs.extend([(lg, "en"), ("en", lg)])
        self.versions = {f"{s}->{t}": f"fake-{s}-{t}-{version_suffix}" for s, t in pairs}
        self.handler = handler
        self.calls: list[tuple[str, str, str]] = []

    def installed_versions(self):
        return dict(self.versions)

    def is_available(self, src, tgt):
        return self.model_version(src, tgt) is not None

    def model_version(self, src, tgt):
        direct = self.versions.get(f"{src}->{tgt}")
        if direct:
            return direct
        if src != "en" and tgt != "en" and src != tgt:
            va = self.versions.get(f"{src}->en")
            vb = self.versions.get(f"en->{tgt}")
            if va and vb:
                return f"composite:{src}->en@{va}+en->{tgt}@{vb}"
        return None

    def translate(self, src, tgt, text):
        self.calls.append((src, tgt, text))
        if self.handler is not None:
            return self.handler(src, tgt, text)
        n = max(1, len(text) // 40)
        return text + " " + "x" * n


def _rtt_cfg(*, enabled=True, count=1, base_tier="better", pivots=None, seed=13, **ratios):
    cfg = {
        "enabled": enabled, "count": count, "base_tier": base_tier, "provider": "argos",
        "pivots": list(pivots if pivots is not None else ["en", "fr"]),
        "min_levenshtein_ratio": ratios.get("min_levenshtein_ratio", 0.01),
        "max_levenshtein_ratio": ratios.get("max_levenshtein_ratio", 0.35),
        "min_word_length_ratio": ratios.get("min_word_length_ratio", 0.6),
        "max_word_length_ratio": ratios.get("max_word_length_ratio", 1.7),
        "seed": seed,
    }
    return {"rtt_perturbation": cfg}


def _assert_rtt_row_replays(row, base_rows, *, cfg):
    base = next(b for b in base_rows if b["record_id"] == row["base_record_id"])
    assert row["candidate_kind"] == "rtt_perturbed"
    assert row["group"] == "negative_rtt" and row["negative_family"] == "rtt"
    assert row["role"] == "perturbed"
    assert row["complexity"] == "rtt"
    assert row["n_injected_errors"] is None
    assert row["base_text"] == base["candidate_text"]
    assert row["base_record_id"] in {base["record_id"]}
    rcfg = cfg["rtt_perturbation"]
    ann = row["annotations"]
    assert ann["label_status"] == "rtt_generated_pending_audit"
    assert ann["errors"] == [] and ann["scores"] is None
    assert "pending" in ann["note"].lower() and "audit" in ann["note"].lower()
    assert "not gold" in ann["note"].lower()
    assert "gold_negative" not in row and "gold_positive" not in row and "llm_negative" not in row
    blk = ann["rtt"]
    for key in (
        "source_sentence", "pivot_text", "back_translated_sentence", "segment_start", "segment_end",
        "pivot", "provider", "models", "levenshtein_ratio", "similarity", "word_length_ratio",
        "input_words", "output_words", "attempt",
    ):
        assert key in blk, key
    src = blk["source_sentence"]
    back = blk["back_translated_sentence"]
    s, e = blk["segment_start"], blk["segment_end"]
    base_text = row["base_text"]
    assert base_text[s:e] == src
    raw_candidate = base_text[:s] + back + base_text[e:]
    assert raw_candidate == row["candidate_text"]
    assert back != src and "\n" not in back and "\r" not in back and back.strip() == back
    assert base_text.count(src) == 1
    assert blk["attempt"] >= 0
    pivot = blk["pivot"]
    assert pivot in rcfg["pivots"] and pivot != row["lang"]
    exp_ratio = round(float(levenshtein_ratio(src, back)), 6)
    assert blk["levenshtein_ratio"] == exp_ratio
    assert rcfg["min_levenshtein_ratio"] <= exp_ratio <= rcfg["max_levenshtein_ratio"]
    in_w = max(1, int(word_count(src)))
    out_w = max(1, int(word_count(back)))
    assert blk["input_words"] == in_w and blk["output_words"] == out_w
    exp_wlr = round(out_w / in_w, 6)
    assert blk["word_length_ratio"] == exp_wlr
    assert rcfg["min_word_length_ratio"] <= exp_wlr <= rcfg["max_word_length_ratio"]
    assert blk["provider"] == "argos"
    assert set(blk["models"]) == {f"{row['lang']}->{pivot}", f"{pivot}->{row['lang']}"}
    exp_pert = f"rtt_{pivot}"
    assert row["perturbation"] == exp_pert and row["perturbation_ops"] == [exp_pert]
    assert row["record_id"].startswith(f"{row['anchor_id']}:{row['lang']}:{row['base_tier']}:rtt_")
    seq, _, rest = row["record_id"].split(":rtt_", 1)[1].partition("_")
    assert seq.isdigit() and int(seq) >= 1 and rest == pivot
    prov = row["provenance"]
    assert prov["generator"] == "rtt" and prov["provider"] == "argos"
    assert prov["base_record_id"] == row["base_record_id"]
    assert prov["models"] == blk["models"]
    assert prov["pivots"] == [pivot]
    assert prov["seed"] == rcfg["seed"]
    assert prov["filters"] == {
        "min_levenshtein_ratio": rcfg["min_levenshtein_ratio"],
        "max_levenshtein_ratio": rcfg["max_levenshtein_ratio"],
        "min_word_length_ratio": rcfg["min_word_length_ratio"],
        "max_word_length_ratio": rcfg["max_word_length_ratio"],
    }


def test_rtt_base_tier_modes_english_replay_schema_and_cache(tmp_path, monkeypatch):
    anchors, base_rows, langs = _llm_unit_fixture()
    cache_dir = tmp_path / "cache_rtt"

    # Disabled / count=0: no rows, no translator instantiation, no calls.
    def _boom(*a, **k):
        raise AssertionError("ArgosTranslator must not be instantiated when disabled/count=0")

    monkeypatch.setattr(rtt_perturb, "ArgosTranslator", _boom)
    for cfg in (_rtt_cfg(enabled=False, count=2), _rtt_cfg(enabled=True, count=0)):
        rows, info = rtt_perturb.build_rtt_rows(anchors, base_rows, langs, cfg, 13, cache_dir=cache_dir)
        assert rows == []
        assert info["total_generated"] == 0 and info["total_requested"] == 0
        assert info["per_doc"] == {}
        assert info["attempts_total"] == 0

    # base_tier="better": one base per doc (fr better; de fallback human; en human); English uses fr pivot.
    fake_b = FakeRttTranslator()
    cfg_b = _rtt_cfg(base_tier="better", count=1)
    rows_b, info_b = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg_b, 13, translator=fake_b, cache_dir=cache_dir,
    )
    assert {r["base_record_id"] for r in rows_b} == {
        "en:test-article:en:human", "en:test-article:fr:better", "en:test-article:de:human",
    }
    by_lang_b = {r["lang"]: r for r in rows_b}
    assert by_lang_b["en"]["base_tier"] == "human"
    assert by_lang_b["en"]["annotations"]["rtt"]["pivot"] == "fr"
    assert by_lang_b["en"]["perturbation"] == "rtt_fr"
    assert by_lang_b["en"]["record_id"] == "en:test-article:en:human:rtt_1_fr"
    assert by_lang_b["fr"]["base_tier"] == "better"
    assert by_lang_b["fr"]["annotations"]["rtt"]["pivot"] == "en"
    assert by_lang_b["de"]["base_tier"] == "human"
    assert by_lang_b["de"]["annotations"]["rtt"]["pivot"] == "en"
    for r in rows_b:
        _assert_rtt_row_replays(r, base_rows, cfg=cfg_b)
        assert r["doc_id"] == f"en:test-article:{r['lang']}"
    assert info_b["base_tier"] == "better" and info_b["total_generated"] == 3
    assert info_b["total_requested"] == 3 and info_b["total_shortfall"] == 0
    assert info_b["docs_covered"] == 3 and info_b["cache"]["misses"] == 6 and info_b["cache"]["hits"] == 0
    for did, st in info_b["per_doc"].items():
        assert st["requested"] == 1 and st["generated"] == 1 and st["shortfall"] == 0
        assert st["attempts_total"] >= 1
        assert sum(st["skip_counts"].values()) == st["attempts_total"] - st["generated"]
        assert st["record_ids"] == [next(r["record_id"] for r in rows_b if r["doc_id"] == did)]
    # Model versions recorded per direction in info and row block.
    assert info_b["model_versions"]["en->fr"] == "fake-en-fr-v1"
    assert set(by_lang_b["en"]["annotations"]["rtt"]["models"]) == {"en->fr", "fr->en"}

    # Cache rerun: fresh translator makes zero calls, identical rows, cache hits recorded in stats only.
    fake_cached = FakeRttTranslator()
    rows_b2, info_b2 = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg_b, 13, translator=fake_cached, cache_dir=cache_dir,
    )
    assert rows_b2 == rows_b
    assert fake_cached.calls == []
    assert info_b2["cache"]["hits"] == 6 and info_b2["cache"]["misses"] == 0

    # base_tier="human": only human bases (all three languages, incl. English); fr better excluded.
    fake_h = FakeRttTranslator()
    cfg_h = _rtt_cfg(base_tier="human", count=1)
    rows_h, info_h = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg_h, 13, translator=fake_h, cache_dir=tmp_path / "cache_h",
    )
    assert {r["base_record_id"] for r in rows_h} == {
        "en:test-article:en:human", "en:test-article:fr:human", "en:test-article:de:human",
    }
    assert all(r["base_tier"] == "human" for r in rows_h)
    for r in rows_h:
        _assert_rtt_row_replays(r, base_rows, cfg=cfg_h)
    assert info_h["total_generated"] == 3

    # base_tier="both": count per document allocated across human + better bases (fr gets both).
    fake_bo = FakeRttTranslator()
    cfg_bo = _rtt_cfg(base_tier="both", count=2)
    rows_bo, info_bo = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg_bo, 13, translator=fake_bo, cache_dir=tmp_path / "cache_both",
    )
    assert len(rows_bo) == 6  # 3 docs x count 2
    assert info_bo["total_generated"] == 6 and info_bo["total_requested"] == 6
    assert {r["base_record_id"] for r in rows_bo if r["lang"] == "fr"} == {
        "en:test-article:fr:human", "en:test-article:fr:better",
    }
    assert {r["base_record_id"] for r in rows_bo if r["lang"] == "en"} == {"en:test-article:en:human"}
    assert {r["record_id"] for r in rows_bo if r["lang"] == "en"} == {
        "en:test-article:en:human:rtt_1_fr", "en:test-article:en:human:rtt_2_fr",
    }
    for r in rows_bo:
        _assert_rtt_row_replays(r, base_rows, cfg=cfg_bo)
    for st in info_bo["per_doc"].values():
        assert st["requested"] == 2 and st["generated"] == 2 and st["shortfall"] == 0

    # Deterministic rerun (fresh cache) produces identical rows.
    fake_bo2 = FakeRttTranslator()
    rows_bo2, _ = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg_bo, 13, translator=fake_bo2, cache_dir=tmp_path / "cache_both2",
    )
    assert rows_bo2 == rows_bo


def test_rtt_filters_retries_shortfall_duplicates_pivots(tmp_path):
    anchors, base_rows, langs = _llm_unit_fixture()
    fr_base = [b for b in base_rows if b["record_id"] == "en:test-article:fr:human"]
    assert fr_base

    # No-op rejection (back == source) for every attempt.
    fake_noop = FakeRttTranslator(handler=lambda src, tgt, text: text)
    cfg = _rtt_cfg(base_tier="better", count=2)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, fr_base, langs, cfg, 13, translator=fake_noop, cache_dir=tmp_path / "c_noop",
    )
    assert rows == []
    assert info["total_generated"] == 0 and info["total_requested"] == 2 and info["total_shortfall"] == 2
    st = info["per_doc"]["en:test-article:fr"]
    assert st["requested"] == 2 and st["generated"] == 0 and st["shortfall"] == 2
    assert st["attempts_total"] >= 2
    assert st["skip_counts"].get("noop", 0) == st["attempts_total"]
    assert sum(st["skip_counts"].values()) == st["attempts_total"] - st["generated"]

    # Levenshtein ratio out of range (back "zzz" => high ratio > 0.35).
    fake_ratio = FakeRttTranslator(handler=lambda src, tgt, text: "zzz" if tgt == "fr" else text)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, fr_base, langs, cfg, 13, translator=fake_ratio, cache_dir=tmp_path / "c_ratio",
    )
    assert rows == [] and info["total_shortfall"] == 2
    assert info["skip_counts"].get("levenshtein_ratio_out_of_range", 0) == info["attempts_total"]

    # Word-length ratio out of range (tight word-ratio bounds; fake default increases ratio slightly).
    cfg_wl = _rtt_cfg(base_tier="better", count=1, min_word_length_ratio=1.5, max_word_length_ratio=1.6)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, fr_base, langs, cfg_wl, 13, translator=FakeRttTranslator(), cache_dir=tmp_path / "c_wl",
    )
    assert rows == [] and info["total_shortfall"] == 1
    assert info["skip_counts"].get("word_length_ratio_out_of_range", 0) == info["attempts_total"]

    # Script/language sanity failure: numeric-only back text passes loose ratio bounds but has no letters.
    cfg_script = _rtt_cfg(
        base_tier="better", count=1, min_levenshtein_ratio=0.0, max_levenshtein_ratio=1.0,
        min_word_length_ratio=0.01, max_word_length_ratio=100.0,
    )
    fake_script = FakeRttTranslator(handler=lambda src, tgt, text: "12345 67890" if tgt == "fr" else text)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, fr_base, langs, cfg_script, 13, translator=fake_script, cache_dir=tmp_path / "c_script",
    )
    assert rows == []
    assert info["skip_counts"].get("script_or_length_check_failed", 0) == info["attempts_total"]

    # Duplicate candidate text against an existing deterministic/LLM row -> first attempt skipped, next accepted.
    bid = fr_base[0]["record_id"]
    base_text = fr_base[0]["candidate_text"]
    sents = rtt_perturb.eligible_rtt_sentences(base_text)
    rng = random.Random(f"13:rtt:{bid}:slot0:sentences")
    rng.shuffle(sents)
    first = sents[0]
    fake_probe = FakeRttTranslator()
    pivot_text = fake_probe.translate("fr", "en", first.text)
    back = fake_probe.translate("en", "fr", pivot_text)
    dup_text = base_text[:first.start] + back + base_text[first.end:]
    fake_dup = FakeRttTranslator()
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, fr_base, langs, _rtt_cfg(base_tier="better", count=1), 13,
        deterministic_neg_rows=[{"base_record_id": bid, "candidate_text": dup_text}],
        translator=fake_dup, cache_dir=tmp_path / "c_dup",
    )
    assert len(rows) == 1 and rows[0]["candidate_text"] != dup_text
    st = info["per_doc"]["en:test-article:fr"]
    assert st["generated"] == 1 and st["shortfall"] == 0 and st["skip_counts"].get("duplicate_text", 0) >= 1
    assert sum(st["skip_counts"].values()) == st["attempts_total"] - st["generated"]
    _assert_rtt_row_replays(rows[0], fr_base, cfg=_rtt_cfg(base_tier="better", count=1))

    # No available pivot (translator has no pairs): honest shortfall, one failed attempt per slot.
    fake_none = FakeRttTranslator(pairs=[])
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, fr_base, langs, cfg, 13, translator=fake_none, cache_dir=tmp_path / "c_none",
    )
    assert rows == [] and info["total_shortfall"] == 2 and info["attempts_total"] == 2
    st = info["per_doc"]["en:test-article:fr"]
    assert st["skip_counts"] == {"no_available_pivot": 2} and st["attempts_total"] == 2

    # Per-doc shortfall: de doc always no-op, en/fr succeed; aggregate stats stay consistent.
    def _fail_de(src, tgt, text):
        if src == "de" or tgt == "de":
            return text
        n = max(1, len(text) // 40)
        return text + " " + "x" * n

    fake_mix = FakeRttTranslator(handler=_fail_de)
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, _rtt_cfg(base_tier="better", count=2), 13,
        translator=fake_mix, cache_dir=tmp_path / "c_mix",
    )
    assert info["total_requested"] == 6 and info["total_generated"] == 4 and info["total_shortfall"] == 2
    assert info["docs_covered"] == 2
    assert info["per_doc"]["en:test-article:de"]["generated"] == 0
    assert info["per_doc"]["en:test-article:de"]["shortfall"] == 2
    assert info["per_doc"]["en:test-article:en"]["generated"] == 2
    assert info["per_doc"]["en:test-article:fr"]["generated"] == 2
    assert info["skip_counts"].get("noop", 0) > 0
    assert info["attempts_total"] == sum(st["attempts_total"] for st in info["per_doc"].values())
    exp_skip = Counter()
    for st in info["per_doc"].values():
        exp_skip.update(st["skip_counts"])
    assert info["skip_counts"] == dict(sorted(exp_skip.items()))

    # Pivot selection: excludes target language and requires installed target<->pivot pairs;
    # with multiple valid pivots it is deterministic across runs.
    texts = TEXTS["Test Article"]
    de_base = [{
        "record_id": "en:test-article:de:human", "anchor_id": "en:test-article", "lang": "de",
        "base_tier": "human", "doc_id": "en:test-article:de", "topic": "t", "title": "Test Article",
        "url": "https://de.wikipedia.org/wiki/Test_Article", "revision_id": 1,
        "timestamp": "2026-12-16T12:00:00Z", "candidate_text": texts["de"],
    }]
    pairs_multi = [
        ("de", "en"), ("en", "de"), ("de", "fr"), ("fr", "de"),
        ("en", "fr"), ("fr", "en"),
    ]
    def _run_pivot():
        return rtt_perturb.build_rtt_rows(
            anchors, de_base, ["en", "fr", "de"], _rtt_cfg(base_tier="human", count=1, pivots=["en", "fr"]),
            13, translator=FakeRttTranslator(pairs=pairs_multi), cache_dir=tmp_path / f"c_piv_{random.random()}",
        )
    rows1, _ = _run_pivot()
    rows2, _ = _run_pivot()
    assert rows1 and rows2 and rows1[0]["annotations"]["rtt"]["pivot"] == rows2[0]["annotations"]["rtt"]["pivot"]
    assert rows1[0]["annotations"]["rtt"]["pivot"] in {"en", "fr"}
    assert rows1[0]["annotations"]["rtt"]["pivot"] != "de"
    assert rows1[0]["perturbation"] == f"rtt_{rows1[0]['annotations']['rtt']['pivot']}"


def _neg_row(aid, lang, tier, suffix, complexity, ops):
    op = "+".join(ops) if complexity == "multi" else ops[0]
    k = len(ops)
    errs = [{"perturbation": o, "category": "fluency", "subcategory": "spelling",
             "type": "fluency/spelling", "severity": "minor", "weight": 1.0, "span_start": i,
             "span_end": i, "span_text": "", "original_span_text": None, "removed_text": "x",
             "note": "t"} for i, o in enumerate(ops)]
    return {
        "record_id": f"{aid}:{lang}:{tier}:{suffix}", "anchor_id": aid, "lang": lang,
        "base_tier": tier, "candidate_kind": "perturbed", "group": "negative_rule_based",
        "negative_family": "rule_based", "perturbation": op, "perturbation_ops": list(ops),
        "n_injected_errors": k, "complexity": complexity,
        "candidate_text": f"text-{suffix}-{aid}-{lang}-{tier}",
        "annotations": {"errors": errs, "scores": {"penalty_total": float(k), "error_count": k, "words": 3}},
    }


def _neg_rtt_row(aid, lang, tier, suffix, pivot="en"):
    return {
        "record_id": f"{aid}:{lang}:{tier}:{suffix}", "anchor_id": aid, "lang": lang,
        "base_tier": tier, "candidate_kind": "rtt_perturbed", "group": "negative_rtt",
        "negative_family": "rtt", "perturbation": f"rtt_{pivot}", "perturbation_ops": [f"rtt_{pivot}"],
        "n_injected_errors": None, "complexity": "rtt",
        "candidate_text": f"rtt-text-{suffix}-{aid}-{lang}-{tier}",
        "annotations": {"label_status": "rtt_generated_pending_audit", "errors": [], "scores": None,
                        "rtt": {"pivot": pivot}},
    }


def test_triplet_rtt_quota_fallbacks_and_rtt_triplet_payloads():
    langs = ["en", "fr", "de"]

    def _doc(aid, lg):
        return {"doc_id": f"{aid}:{lg}", "title": f"{lg}-title", "url": f"https://{lg}.wikipedia.org/wiki/{aid}",
                "revision_id": 1, "timestamp": "2026-01-01T00:00:00Z"}

    anchors = [{"anchor_id": "a1", "topic": "t", "docs": {lg: _doc("a1", lg) for lg in langs}}]

    def _row(rid, text):
        return {"record_id": rid, "candidate_text": text}

    human_by_id = {
        "a1:en:human": _row("a1:en:human", "EN"),
        "a1:fr:human": _row("a1:fr:human", "HFR"),
        "a1:de:human": _row("a1:de:human", "HDE"),
    }
    better_by_id = {
        "a1:fr:better": _row("a1:fr:better", "BFR"),
        "a1:de:better": _row("a1:de:better", "BDE"),
    }
    negs = []
    # fr/human: multi + single + rtt -> quota 1/1/1, no fallbacks
    for i, ops in enumerate([["char_typo", "word_drop"], ["punct_add", "num_swap"]], 1):
        negs.append(_neg_row("a1", "fr", "human", f"multi_{i}_{'+'.join(ops)}", "multi", ops))
    for op in ("char_typo", "word_drop"):
        negs.append(_neg_row("a1", "fr", "human", f"neg_{op}", "single", [op]))
    negs.append(_neg_rtt_row("a1", "fr", "human", "rtt_1_en", "en"))
    # fr/better: multi + single only (no rtt) -> single fills rtt quota
    for i, ops in enumerate([["char_typo", "word_drop"], ["punct_add", "num_swap"]], 1):
        negs.append(_neg_row("a1", "fr", "better", f"multi_{i}_{'+'.join(ops)}", "multi", ops))
    for op in ("char_typo", "word_drop"):
        negs.append(_neg_row("a1", "fr", "better", f"neg_{op}", "single", [op]))
    # de/human: single + rtt only -> single fills multi quota, rtt keeps rtt quota
    for op in ("char_typo", "word_drop", "num_swap"):
        negs.append(_neg_row("a1", "de", "human", f"neg_{op}", "single", [op]))
    negs.append(_neg_rtt_row("a1", "de", "human", "rtt_1_en", "en"))
    # de/better: only rtt rows (3) -> rtt fills multi and single quotas
    for i in range(1, 4):
        negs.append(_neg_rtt_row("a1", "de", "better", f"rtt_{i}_en", "en"))
    cfg = {"triplets": {
        "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
        "pairs_per_anchor": 4, "negatives_per_positive": 3,
        "multi_negatives_per_positive": 1, "rtt_negatives_per_positive": 1,
        "negative_ops": ["char_typo", "word_drop", "num_swap", "punct_add"],
    }}
    pairs = [{"anchor_id": "a1", "source_lang": "en", "target_lang": "fr"},
             {"anchor_id": "a1", "source_lang": "en", "target_lang": "de"}]
    trips, pairs_meta, skipped = triplets.build_triplets(
        anchors, langs, pairs, human_by_id, better_by_id, negs, cfg, 13,
    )
    assert skipped == []
    trips2, pairs_meta2, _ = triplets.build_triplets(
        anchors, langs, pairs, human_by_id, better_by_id, negs, cfg, 13,
    )
    assert trips == trips2 and pairs_meta == pairs_meta2

    def _combo(target, tier):
        p = next(pm for pm in pairs_meta if pm["target_lang"] == target)
        return next(c for c in p["combos"] if c["positive_tier"] == tier)

    # 1) all three quotas filled on fr/human
    c = _combo("fr", "human")
    assert c["quota"] == {"multi": 1, "single": 1, "rtt": 1}
    assert c["available"] == {"multi": 2, "single": 2, "rtt": 1}
    assert c["selected"] == {"multi": 1, "single": 1, "rtt": 1}
    assert all(c[k] == 0 for k in ("fallback_single_for_multi", "fallback_multi_for_single",
                                   "fallback_rtt_for_multi", "fallback_rtt_for_single",
                                   "fallback_single_for_rtt", "fallback_multi_for_rtt"))
    # 2) fr/better has no rtt pool -> single fills rtt quota
    c = _combo("fr", "better")
    assert c["quota"] == {"multi": 1, "single": 1, "rtt": 1}
    assert c["available"] == {"multi": 2, "single": 2, "rtt": 0}
    assert c["selected"] == {"multi": 1, "single": 2, "rtt": 0}
    assert c["fallback_single_for_rtt"] == 1 and c["fallback_rtt_for_multi"] == 0
    # 3) de/human has no multi pool -> single fills multi quota; rtt fills rtt quota
    c = _combo("de", "human")
    assert c["available"] == {"multi": 0, "single": 3, "rtt": 1}
    assert c["selected"] == {"multi": 0, "single": 2, "rtt": 1}
    assert c["fallback_single_for_multi"] == 1
    # 4) de/better has only rtt rows -> rtt fills multi and single quotas
    c = _combo("de", "better")
    assert c["available"] == {"multi": 0, "single": 0, "rtt": 3}
    assert c["selected"] == {"multi": 0, "single": 0, "rtt": 3}
    assert c["fallback_rtt_for_multi"] == 1 and c["fallback_rtt_for_single"] == 1
    assert len(c["negative_record_ids"]) == 3

    # Triplet payload branches: RTT triplets have rtt_negative only; deterministic keep gold_negative only.
    rtt_trips = [t for t in trips if isinstance(t.get("rtt_negative"), dict)]
    gold_trips = [t for t in trips if isinstance(t.get("gold_negative"), dict)]
    llm_trips = [t for t in trips if isinstance(t.get("llm_negative"), dict)]
    assert rtt_trips and gold_trips and not llm_trips
    assert len(rtt_trips) == 1 + 1 + 3  # fr/human 1, de/human 1, de/better 3
    assert len(gold_trips) == 3 + 3 + 1  # fr/human 2, fr/better 3, de/human 1
    assert all("gold_negative" not in t and "llm_negative" not in t for t in rtt_trips)
    assert all("rtt_negative" not in t and "llm_negative" not in t for t in gold_trips)
    for t in rtt_trips:
        assert t["negative_group"] == "negative_rtt"
        assert t["negative_complexity"] == "rtt"
        assert t["negative_injected_error_count"] is None
        assert t["negative_ops"] == ["rtt_en"] and t["negative_op"] == "rtt_en"
        assert set(t["rtt_negative"]) == {"label_status", "errors", "scores", "pivot"}
        assert t["rtt_negative"]["label_status"] == "rtt_generated_pending_audit"
        assert t["rtt_negative"]["errors"] == [] and t["rtt_negative"]["scores"] is None
        assert t["rtt_negative"]["pivot"] == "en"
        assert t["triplet_id"].endswith(":rtt_1_en") or ":rtt_" in t["triplet_id"]
    de_better_trips = [t for t in rtt_trips if t["target_lang"] == "de" and t["positive_tier"] == "better"]
    assert len(de_better_trips) == 3
    assert sorted(t["triplet_id"].rsplit(":", 1)[-1] for t in de_better_trips) == [
        "rtt_1_en", "rtt_2_en", "rtt_3_en",
    ]


def test_eval_rtt_pending_audit_strata_null_error_count_and_judged_pairs(tmp_path):
    d = _make_tiny_dataset(tmp_path)

    def _read(name):
        return [json.loads(line) for line in (d / name).open(encoding="utf-8") if line.strip()]

    def _write(name, rows):
        with (d / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    trips = _read("triplets.jsonl")
    t1 = next(t for t in trips if t["triplet_id"] == "t1")
    t1.pop("gold_negative", None)
    t1["negative_group"] = "negative_rtt"
    t1["negative_complexity"] = "rtt"
    t1["negative_ops"] = ["rtt_fr"]
    t1["negative_op"] = "rtt_fr"
    t1["negative_injected_error_count"] = None
    t1["rtt_negative"] = {
        "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None, "pivot": "fr",
    }
    rows = _read("candidates.jsonl")
    nrow = next(r for r in rows if r["record_id"] == t1["negative_record_id"])
    nrow["candidate_kind"] = "rtt_perturbed"
    nrow["group"] = "negative_rtt"
    nrow["negative_family"] = "rtt"
    nrow["complexity"] = "rtt"
    nrow["n_injected_errors"] = None
    nrow["perturbation"] = "rtt_fr"
    nrow["perturbation_ops"] = ["rtt_fr"]
    nrow["annotations"] = {
        "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None,
        "rtt": {"pivot": "fr"},
    }
    _write("triplets.jsonl", trips)
    _write("candidates.jsonl", rows)

    out = tmp_path / "eval_rtt"
    summary = evaluate_triplet_dataset(d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out)
    trip_rows = [json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8")]
    by_tid = {r["triplet_id"]: r for r in trip_rows}
    t1r = by_tid["t1"]
    assert t1r["label_status"] == "rtt_generated_pending_audit"
    assert t1r["negative_kind"] == "rtt_pending_audit"
    assert t1r["negative_group"] == "negative_rtt"
    assert t1r["negative_complexity"] == "rtt"
    assert t1r["negative_injected_error_count"] is None
    assert t1r["gold_scores"] is None and t1r["gold_errors"] == []
    assert t1r["gold_penalty_total"] is None and t1r["gold_error_count"] is None
    assert by_tid["t1b"]["label_status"] == "gold_by_construction"
    tr = summary["triplets"]
    assert tr["rows"] == 8 and tr["judged"] == 8
    pend = tr["pending_audit_negatives"]
    assert pend["n"] == 1 and pend["judged"] == 1
    assert pend["by_negative_group"] == {"negative_rtt": 1}
    assert pend["by_label_status"] == {"rtt_generated_pending_audit": 1}
    g = tr["gold_agreement"]
    assert g["n_occurrences"] == 7 and g["n_judged"] == 7
    assert g["n_pending_audit_excluded"] == 1 and g["excluded_pending_audit_negatives"] == 1
    assert sum(r["n_gold_error"] for r in g["by_negative_injected_error_count"]) == 7
    by_group = {r["negative_group"]: r for r in tr["by_negative_group"]}
    assert set(by_group) == {"negative_rtt", "negative_rule_based"}
    assert (by_group["negative_rtt"]["n"], by_group["negative_rule_based"]["n"]) == (1, 7)
    by_cx = {r["negative_complexity"]: r["n"] for r in tr["by_negative_complexity"]}
    assert by_cx.get("rtt") == 1
    # Null error-count RTT row excluded from typed injected-error-count breakdown.
    by_ec = {r["negative_injected_error_count"]: r["n"] for r in tr["by_negative_injected_error_count"]}
    assert sum(by_ec.values()) == 7 and None not in by_ec
    # RTT complexity is a valid sampling stratum.
    strata = (summary.get("evaluation_sampling") or {}).get("triplets", {}).get("strata") or {}
    assert any("negative_complexity=rtt" in k for k in strata), list(strata)[:5]
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "By negative error count (injected errors)" in md
    assert "### By negative group (HF subset)" in md
    assert "negative_rtt" in md and "rtt_generated_pending_audit" in md
    assert "Pending-audit LLM negatives" in md
    judged, stats = build_judged_pairs(d, out)
    assert stats["triplets"] == 8 and stats["total_occurrences"] == 24
    assert judged and stats["direct_usages"] == 8


def test_validator_old_quota_metadata_without_rtt_key_and_default_rtt_zero(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=1)
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_old_quota")
    validator = _load_validator()
    assert validator.validate(out) == []
    d = tmp_path / "out_old_quota_compat"
    shutil.copytree(out, d)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"].pop("rtt_perturbation", None)
    manifest["config"].pop("rtt_negatives_per_positive", None)
    manifest["negatives"].pop("rtt_perturbation", None)
    for key in ("rtt_perturbed_total", "by_base_tier_rtt_perturbed", "rtt_negative_triplets"):
        manifest["counts"].pop(key, None)
    manifest.get("label_trust", {}).pop("rtt_generated_pending_audit", None)
    samp = manifest["sampling"]
    samp.pop("rtt_negatives_per_positive", None)
    samp["counts"].pop("rtt_negative_triplets", None)
    for key in ("rtt_filling_multi_quota", "rtt_filling_single_quota",
                "single_filling_rtt_quota", "multi_filling_rtt_quota"):
        samp["quota_fallbacks"].pop(key, None)
    for pair in samp["pairs"]:
        for combo in pair["combos"]:
            for field in ("quota", "selected", "available"):
                combo[field].pop("rtt", None)
            for key in ("rtt_filling_multi_quota", "rtt_filling_single_quota",
                        "single_filling_rtt_quota", "multi_filling_rtt_quota",
                        "fallback_rtt_for_multi", "fallback_rtt_for_single",
                        "fallback_single_for_rtt", "fallback_multi_for_rtt"):
                combo.pop(key, None)
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert errs == [], errs[:10]


def test_validator_rtt_tamper_cases(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=1)
    patch = {
        "rtt_perturbation": _rtt_cfg(base_tier="better", count=2)["rtt_perturbation"],
        "triplets": {
            "negatives_per_positive": 3, "multi_negatives_per_positive": 1,
            "rtt_negatives_per_positive": 1,
        },
    }
    monkeypatch.setattr(rtt_perturb, "ArgosTranslator", lambda packages_dir=None: FakeRttTranslator())
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_rtt_tamper", patch=patch)
    validator = _load_validator()
    assert validator.validate(out) == []

    def _copy(name):
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    # 1) group / negative_family mismatch
    d = _copy("rtt_group")
    rows = _jsonl(d / "candidates.jsonl")
    rrow = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed")
    rrow["group"] = "negative_llm"
    rrow["negative_family"] = "llm"
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("group 'negative_llm' != expected 'negative_rtt'" in e for e in errs), errs[:5]
    assert any("negative_family 'llm' != expected 'rtt'" in e for e in errs), errs[:5]

    # 2) base_tier eligibility tamper (non-en better-base row switched to human; English row switched to better)
    d = _copy("rtt_base_ineligible")
    rows = _jsonl(d / "candidates.jsonl")
    rrow = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed" and r["lang"] == "fr")
    rrow["base_tier"] = "human"
    rrow["base_record_id"] = f"{rrow['anchor_id']}:fr:human"
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("ineligible under rtt_perturbation.base_tier='better'" in e for e in errs), errs[:5]

    d = _copy("rtt_en_better")
    rows = _jsonl(d / "candidates.jsonl")
    rrow = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed" and r["lang"] == "en")
    rrow["base_tier"] = "better"
    rrow["base_record_id"] = f"{rrow['anchor_id']}:en:better"
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("better-base RTT negative row must NOT exist for English" in e for e in errs), errs[:5]

    # 3) replay invariant tamper (candidate text, segment, source sentence)
    d = _copy("rtt_replay_candidate")
    rows = _jsonl(d / "candidates.jsonl")
    rrow = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed")
    rrow["candidate_text"] = rrow["candidate_text"] + " TAMPER"
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("candidate_text != base_text[:segment_start]" in e for e in errs), errs[:5]

    d = _copy("rtt_replay_segment")
    rows = _jsonl(d / "candidates.jsonl")
    rrow = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed")
    rrow["annotations"]["rtt"]["segment_start"] += 1
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("base_text[segment_start:segment_end] != source_sentence" in e for e in errs), errs[:5]

    # 4) ratio / similarity / threshold tamper
    d = _copy("rtt_ratio")
    rows = _jsonl(d / "candidates.jsonl")
    rrow = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed")
    rrow["annotations"]["rtt"]["levenshtein_ratio"] = 0.123456
    rrow["annotations"]["rtt"]["word_length_ratio"] = 9.9
    rrow["annotations"]["rtt"]["similarity"] = 0.0
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("RTT levenshtein_ratio" in e and "!= recomputed" in e for e in errs), errs[:5]
    assert any("RTT word_length_ratio" in e and "!= recomputed" in e for e in errs), errs[:5]
    assert any("RTT similarity" in e and "!= recomputed" in e for e in errs), errs[:5]

    d = _copy("rtt_ratio_threshold")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["rtt_perturbation"]["max_levenshtein_ratio"] = 0.0001
    manifest["negatives"]["rtt_perturbation"]["config"]["max_levenshtein_ratio"] = 0.0001
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("outside configured [0.01, 0.0001]" in e for e in errs), errs[:5]

    # 5) gold claim / pending-label tamper
    d = _copy("rtt_gold_claim")
    rows = _jsonl(d / "candidates.jsonl")
    rrow = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed")
    rrow["annotations"]["label_status"] = "gold_by_construction"
    rrow["annotations"]["errors"] = [{"severity": "minor"}]
    rrow["annotations"]["scores"] = {"penalty_total": 1.0}
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("label_status must be 'rtt_generated_pending_audit'" in e for e in errs), errs[:5]
    assert any("annotations.errors must be []" in e for e in errs), errs[:5]
    assert any("annotations.scores must be null" in e for e in errs), errs[:5]

    # 6) triplet payload tamper
    d = _copy("rtt_trip_gold")
    trips = _jsonl(d / "triplets.jsonl")
    rt = next(t for t in trips if isinstance(t.get("rtt_negative"), dict))
    rt["gold_negative"] = {"penalty_total": 0.0, "error_count": 1, "errors": [], "scores": {}}
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("RTT negative triplet must not contain gold_negative" in e for e in errs), errs[:5]

    d = _copy("rtt_trip_missing")
    trips = _jsonl(d / "triplets.jsonl")
    rt = next(t for t in trips if isinstance(t.get("rtt_negative"), dict))
    del rt["rtt_negative"]
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("RTT negative triplet missing rtt_negative payload" in e for e in errs), errs[:5]

    d = _copy("rtt_trip_error_count")
    trips = _jsonl(d / "triplets.jsonl")
    rt = next(t for t in trips if isinstance(t.get("rtt_negative"), dict))
    rt["negative_injected_error_count"] = 1
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("negative_injected_error_count must be null" in e for e in errs), errs[:5]

    # 7) manifest counts / negatives block / document counts / document_groups / subset / quota metadata
    d = _copy("rtt_manifest_counts")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["counts"]["rtt_perturbed_total"] = 999
    manifest["negatives"]["rtt_perturbation"]["total_generated"] = 999
    manifest["negatives"]["rtt_perturbation"]["per_doc"]["en:test-article:fr"]["generated"] = 999
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("manifest counts.rtt_perturbed_total != actual" in e for e in errs), errs[:5]
    assert any("negatives.rtt_perturbation.total_generated != actual RTT rows" in e for e in errs), errs[:5]
    assert any("rtt per_doc[en:test-article:fr].generated" in e for e in errs), errs[:5]

    d = _copy("rtt_doc_counts")
    docs = _jsonl(d / "documents.jsonl")
    en_doc = next(x for x in docs if x["lang"] == "en")
    en_doc["group_counts"]["negative_rtt"] = 1
    _write_jsonl(d / "documents.jsonl", docs)
    errs = validator.validate(d)
    assert any("group_counts['negative_rtt'] 1 != actual 2" in e for e in errs), errs[:5]

    d = _copy("rtt_doc_groups")
    dg = _jsonl(d / "subsets" / "document_groups.jsonl")
    dg[0]["group_record_ids"]["negative_rtt"] = ["wrong:record:id"]
    _write_jsonl(d / "subsets" / "document_groups.jsonl", dg)
    errs = validator.validate(d)
    assert any("group_record_ids != actual candidate rows" in e for e in errs), errs[:5]

    d = _copy("rtt_subset_tamper")
    sub = _jsonl(d / "subsets" / "negative_rtt.jsonl")
    sub[0]["candidate_text"] = sub[0]["candidate_text"] + " TAMPER"
    _write_jsonl(d / "subsets" / "negative_rtt.jsonl", sub)
    errs = validator.validate(d)
    assert any("group subset subsets/negative_rtt.jsonl is not an exact" in e for e in errs), errs[:5]

    d = _copy("rtt_quota_tamper")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    combo = next(
        c for p in manifest["sampling"]["pairs"] for c in p["combos"]
        if (c.get("quota") or {}).get("rtt") == 1
    )
    combo["quota"]["rtt"] = 0
    combo["selected"]["rtt"] = 0
    combo["fallback_single_for_rtt"] = 0
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("quota multi+single+rtt" in e or "quota.rtt" in e for e in errs), errs[:5]


def test_rtt_e2e_groups_subsets_triplets_report_reader_and_no_llm(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=1)
    patch = {
        "rtt_perturbation": _rtt_cfg(base_tier="better", count=2)["rtt_perturbation"],
        "triplets": {
            "negatives_per_positive": 3, "multi_negatives_per_positive": 1,
            "rtt_negatives_per_positive": 1,
        },
    }
    monkeypatch.setattr(rtt_perturb, "ArgosTranslator", lambda packages_dir=None: FakeRttTranslator())
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_rtt", patch=patch)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    docs = _jsonl(out / "documents.jsonl")
    rtt_rows = [r for r in rows if r["candidate_kind"] == "rtt_perturbed"]
    # 8 docs (1 anchor x 8 langs) x count 2 (English and ja use human base; others better) = 16 rows
    assert len(rtt_rows) == 16
    assert all(r["group"] == "negative_rtt" and r["negative_family"] == "rtt" for r in rtt_rows)
    assert all(r["annotations"]["label_status"] == "rtt_generated_pending_audit" for r in rtt_rows)
    assert all(r["annotations"]["errors"] == [] and r["annotations"]["scores"] is None for r in rtt_rows)
    assert all("gold_negative" not in r and "gold_positive" not in r for r in rtt_rows)
    assert {r["lang"] for r in rtt_rows} == set(LANGS)
    assert all(r["base_tier"] == "human" for r in rtt_rows if r["lang"] in ("en", "ja"))
    assert all(r["base_tier"] == "better" for r in rtt_rows if r["lang"] not in ("en", "ja"))

    gb = manifest["groups"]
    assert gb["order"] == ["positive", "better", "negative_rule_based", "negative_llm", "negative_rtt"]
    assert gb["counts"]["negative_rtt"] == 16 and gb["docs_with_items"]["negative_rtt"] == 8
    assert gb["subset_files"]["negative_rtt"] == "subsets/negative_rtt.jsonl"
    assert "negative_translation_model" not in gb["definitions"]
    assert manifest["counts"]["by_group"]["negative_rtt"] == 16
    assert manifest["counts"]["by_negative_family"]["rtt"] == 16
    assert manifest["counts"]["rtt_perturbed_total"] == 16
    assert manifest["negatives"]["rtt_perturbation"]["total_generated"] == 16
    assert manifest["negatives"]["rtt_perturbation"]["total_requested"] == 16
    assert manifest["negatives"]["rtt_perturbation"]["base_tier"] == "better"
    assert manifest["negatives"]["rtt_perturbation"]["provider"] == "argos"
    assert manifest["negatives"]["rtt_perturbation"]["per_doc"]["en:test-article:en"]["generated"] == 2
    assert "rtt_generated_pending_audit" in manifest["label_trust"]
    assert "not gold" in manifest["label_trust"]["rtt_generated_pending_audit"].lower()
    assert _jsonl(out / "subsets" / "negative_rtt.jsonl") == rtt_rows
    assert not (out / "subsets" / "negative_translation_model.jsonl").exists()
    assert "negative_translation_model" not in json.dumps(manifest)

    # Every document (incl. English) has group_counts.negative_rtt == 2; English has 0 better.
    for d in docs:
        assert set(d["group_counts"]) == {
            "positive", "better", "negative_rule_based", "negative_llm", "negative_rtt",
        }
        assert d["group_counts"]["negative_rtt"] == 2
        if d["lang"] == "en":
            assert d["group_counts"]["better"] == 0
    dg = _jsonl(out / "subsets" / "document_groups.jsonl")
    assert len(dg) == len(docs)
    for doc, g in zip(docs, dg, strict=True):
        assert g["group_counts"] == doc["group_counts"]
        assert len(g["group_record_ids"]["negative_rtt"]) == 2
    assert manifest["files"]["subsets/negative_rtt.jsonl"]["rows"] == 16
    assert manifest["files"]["subsets/negative_rtt.jsonl"]["sha256"] == hashlib.sha256(
        (out / "subsets" / "negative_rtt.jsonl").read_bytes()
    ).hexdigest()

    # Triplets: 3 negatives per combo (multi/single/RTT quotas) with honest RTT fallbacks;
    # RTT triplets carry rtt_negative only, deterministic carry gold_negative only.
    rtt_trips = [t for t in trips if isinstance(t.get("rtt_negative"), dict)]
    gold_trips = [t for t in trips if isinstance(t.get("gold_negative"), dict)]
    llm_trips = [t for t in trips if isinstance(t.get("llm_negative"), dict)]
    assert rtt_trips and gold_trips and not llm_trips
    assert all("gold_negative" not in t and "llm_negative" not in t for t in rtt_trips)
    assert all("rtt_negative" not in t and "llm_negative" not in t for t in gold_trips)
    row_by_id = {r["record_id"]: r for r in rows}
    for t in trips:
        nrow = row_by_id[t["negative_record_id"]]
        assert t["negative_group"] == nrow["group"]
        assert t["negative_complexity"] == nrow["complexity"]
        if isinstance(t.get("rtt_negative"), dict):
            assert set(t["rtt_negative"]) == {"label_status", "errors", "scores", "pivot"}
            assert t["rtt_negative"]["label_status"] == "rtt_generated_pending_audit"
            assert t["rtt_negative"]["errors"] == [] and t["rtt_negative"]["scores"] is None
            assert t["rtt_negative"]["pivot"] == nrow["annotations"]["rtt"]["pivot"]
            assert t["negative_complexity"] == "rtt"
            assert t["negative_injected_error_count"] is None
            assert t["negative_ops"] == [f"rtt_{t['rtt_negative']['pivot']}"]
    assert manifest["counts"]["by_triplet_negative_kind"].get("rtt_pending_audit") == len(rtt_trips)
    assert manifest["sampling"]["counts"]["rtt_negative_triplets"] == len(rtt_trips)
    assert manifest["sampling"]["rtt_negatives_per_positive"] == 1
    assert "rtt_filling_multi_quota" in manifest["sampling"]["quota_fallbacks"]
    assert manifest["sampling"]["quota_fallbacks"]["rtt_filling_multi_quota"] == 0

    report = (out / "REPORT.md").read_text(encoding="utf-8")
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    assert "Round-trip-translation (RTT) negatives" in report
    assert "rtt_generated_pending_audit" in report and "negative_rtt" in report
    assert "negative_translation_model" not in report
    assert "Round-trip-translation (RTT) negatives" in html_text
    assert "rtt_generated_pending_audit" in html_text and "negative_rtt" in html_text
    assert "negative_translation_model" not in html_text
    validator = _load_validator()
    errs = validator.validate(out)
    assert errs == [], errs[:10]

    # --no-llm skips BETTER/LLM but does NOT disable local RTT; RTT falls back to human bases.
    out_nollm = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=None, no_llm=True,
                           build_dir="out_rtt_nollm", patch=patch)
    m_nollm = json.loads((out_nollm / "manifest.json").read_text(encoding="utf-8"))
    rows_nollm = _jsonl(out_nollm / "candidates.jsonl")
    rtt_nollm = [r for r in rows_nollm if r["candidate_kind"] == "rtt_perturbed"]
    assert m_nollm["config"]["no_llm"] is True
    assert len(rtt_nollm) == 16
    assert all(r["base_tier"] == "human" for r in rtt_nollm)
    assert not any(r["candidate_kind"] in ("better", "llm_perturbed") for r in rows_nollm)
    assert validator.validate(out_nollm) == [], validator.validate(out_nollm)[:10]
# ------------------------------------------------------------------------------------------------
# Typed RTT (single_round / multi_hop / low_resource) tests (offline fake translator / replay)
# ------------------------------------------------------------------------------------------------


def _typed_rtt_cfg():
    return {
        "enabled": True, "base_tier": "better", "provider": "argos",
        "types": {
            "single": {
                "enabled": True, "type": "single_round", "count": 2, "pivots": ["en", "fr"],
            },
            "multi_hop": {
                "enabled": True, "type": "multi_hop",
                "hops": {"2": 1, "3": 1, "4": 1},
                "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"],
            },
            "low_resource": {
                "enabled": True, "type": "low_resource", "count": 2, "hops": [1],
                "pivots": ["hi", "sw", "bn", "id"],
            },
        },
        "max_attempts_per_row": 24,
        "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
        "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7,
        "seed": 13,
    }


def _long_typed_bases():
    anchors, base_rows, langs = _llm_unit_fixture()
    for b in base_rows:
        tag = b["record_id"]
        b["candidate_text"] = " ".join(
            f"Sentence {i} for {tag} describes a careful experiment with several measured values and clear notes."
            for i in range(1, 26)
        )
    return anchors, base_rows, langs


def _assert_typed_rtt_row_replays(row, base_rows, *, rcfg):
    base = next(b for b in base_rows if b["record_id"] == row["base_record_id"])
    assert row["candidate_kind"] == "rtt_perturbed" and row["group"] == "negative_rtt"
    assert row["negative_family"] == "rtt" and row["role"] == "perturbed"
    assert row["complexity"] == "rtt" and row["n_injected_errors"] is None
    assert row["base_text"] == base["candidate_text"]
    ann = row["annotations"]
    assert ann["label_status"] == "rtt_generated_pending_audit"
    assert ann["errors"] == [] and ann["scores"] is None
    assert "pending" in ann["note"].lower() and "not gold" in ann["note"].lower()
    blk = ann["rtt"]
    for key in (
        "source_sentence", "pivot_text", "back_translated_sentence", "segment_start", "segment_end",
        "pivot", "rtt_type", "hops", "pivot_chain", "hop_directions", "hop_outputs",
        "provider", "models", "levenshtein_ratio", "similarity", "word_length_ratio",
        "input_words", "output_words", "attempt",
    ):
        assert key in blk, key
    rtt_type = blk["rtt_type"]
    hops = blk["hops"]
    chain = blk["pivot_chain"]
    dirs = blk["hop_directions"]
    outputs = blk["hop_outputs"]
    assert rtt_type in rtt_perturb.RTT_TYPES
    assert isinstance(hops, int) and hops in rtt_perturb.RTT_ALLOWED_HOPS[rtt_type]
    assert isinstance(chain, list) and len(chain) == hops and len(set(chain)) == hops
    assert row["lang"] not in chain
    assert blk["pivot"] == chain[0] and blk["pivot_text"] == outputs[0]
    assert blk["back_translated_sentence"] == outputs[-1]
    assert len(dirs) == hops + 1 and len(outputs) == hops + 1
    exp_dirs = (
        [f"{row['lang']}->{chain[0]}"]
        + [f"{chain[k]}->{chain[k + 1]}" for k in range(len(chain) - 1)]
        + [f"{chain[-1]}->{row['lang']}"]
    )
    assert dirs == exp_dirs
    assert all(isinstance(x, str) and x and "\n" not in x and "\r" not in x for x in outputs)
    assert set(blk["models"]) == set(exp_dirs)
    assert all(isinstance(v, str) and v for v in blk["models"].values())
    src = blk["source_sentence"]
    back = blk["back_translated_sentence"]
    s, e = blk["segment_start"], blk["segment_end"]
    assert row["base_text"][s:e] == src
    assert row["candidate_text"] == row["base_text"][:s] + back + row["base_text"][e:]
    assert base["candidate_text"].count(src) == 1 and src != back
    exp_ratio = round(float(levenshtein_ratio(src, back)), 6)
    assert blk["levenshtein_ratio"] == exp_ratio
    assert rcfg["min_levenshtein_ratio"] <= exp_ratio <= rcfg["max_levenshtein_ratio"]
    in_w = max(1, int(word_count(src)))
    out_w = max(1, int(word_count(back)))
    assert blk["input_words"] == in_w and blk["output_words"] == out_w
    exp_wlr = round(out_w / in_w, 6)
    assert blk["word_length_ratio"] == exp_wlr
    assert rcfg["min_word_length_ratio"] <= exp_wlr <= rcfg["max_word_length_ratio"]
    exp_pert = f"rtt_{chain[0]}"
    assert row["perturbation"] == exp_pert and row["perturbation_ops"] == [exp_pert]
    assert row["record_id"].startswith(f"{row['anchor_id']}:{row['lang']}:{row['base_tier']}:rtt_")
    seq, _, rest = row["record_id"].split(":rtt_", 1)[1].partition("_")
    assert seq.isdigit() and int(seq) >= 1 and rest == chain[0]
    prov = row["provenance"]
    assert prov["generator"] == "rtt" and prov["provider"] == "argos"
    assert prov["rtt_type"] == rtt_type and prov["hops"] == hops
    assert prov["pivot_chain"] == chain and prov["pivots"] == chain
    assert prov["hop_directions"] == dirs and prov["hop_outputs"] == outputs
    assert prov["models"] == blk["models"] and prov["base_record_id"] == row["base_record_id"]
    assert prov["seed"] == rcfg["seed"]


def test_rtt_typed_config_validation_hop_counts_alias_and_random_hops():
    raw = _typed_rtt_cfg()
    norm = rtt_perturb.validate_rtt_config(raw, config_seed=13)
    assert norm["max_attempts_per_row"] == 24 and set(norm["types"]) == {"single", "multi_hop", "low_resource"}
    assert norm["types"]["single"]["count"] == 2 and norm["types"]["single"]["hops"] == [1]
    assert norm["types"]["multi_hop"]["count"] == 3
    assert norm["types"]["multi_hop"]["hops"] == {"2": 1, "3": 1, "4": 1}
    assert norm["types"]["low_resource"]["count"] == 2 and norm["types"]["low_resource"]["hops"] == [1]
    slots = rtt_perturb.plan_rtt_slots(norm, "en:doc:fr")
    assert len(slots) == 7 and [s["slot_index"] for s in slots] == list(range(7))
    assert [s["hops"] for s in slots] == [1, 1, 2, 3, 4, 1, 1]
    assert [s["rtt_type"] for s in slots] == [
        "single_round", "single_round", "multi_hop", "multi_hop", "multi_hop", "low_resource", "low_resource",
    ]

    # hop_counts alias with count omitted: total = sum of per-hop counts.
    alias = json.loads(json.dumps(raw))
    mh = alias["types"]["multi_hop"]
    mh.pop("hops")
    mh["hop_counts"] = {"4": 1, "2": 2}
    norm_a = rtt_perturb.validate_rtt_config(alias, config_seed=13)
    assert norm_a["types"]["multi_hop"]["count"] == 3
    assert norm_a["types"]["multi_hop"]["hops"] == {"2": 2, "4": 1}
    assert "hop_counts" not in norm_a["types"]["multi_hop"]

    # count + hops object must agree when both present.
    bad_alias = json.loads(json.dumps(raw))
    bad_alias["types"]["multi_hop"]["count"] = 4
    with pytest.raises(ValueError, match="!= sum of hops counts"):
        rtt_perturb.validate_rtt_config(bad_alias, config_seed=13)

    # hops list + count: each doc slot deterministically picks a seeded-random allowed hop.
    rnd = json.loads(json.dumps(raw))
    rnd["types"] = {
        "mh": {"type": "multi_hop", "count": 6, "hops": [2, 3, 4],
               "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]},
    }
    norm_r = rtt_perturb.validate_rtt_config(rnd, config_seed=13)
    assert norm_r["types"]["mh"]["count"] == 6 and norm_r["types"]["mh"]["hops"] == [2, 3, 4]
    plan1 = rtt_perturb.plan_rtt_slots(norm_r, "en:doc:fr")
    plan2 = rtt_perturb.plan_rtt_slots(norm_r, "en:doc:fr")
    assert plan1 == plan2 and len(plan1) == 6
    assert all(s["hops"] in (2, 3, 4) for s in plan1)
    assert max(s["hops"] for s in plan1) >= 2

    # Multi_hop count only defaults hops to [2, 3, 4]; max_attempts defaults to 12.
    mh_only = {"enabled": True, "base_tier": "better", "provider": "argos",
               "types": {"mh": {"type": "multi_hop", "count": 3,
                                "pivots": ["en", "fr", "de", "pt"]}}}
    norm_mh = rtt_perturb.validate_rtt_config(mh_only, config_seed=13)
    assert norm_mh["types"]["mh"]["hops"] == [2, 3, 4]
    assert norm_mh["max_attempts_per_row"] == 12

    # invalid typed cases
    def _expect_bad(block, match):
        with pytest.raises(ValueError, match=match):
            rtt_perturb.validate_rtt_config(block, config_seed=13)

    def _with_type_entry(entry):
        b = json.loads(json.dumps(raw))
        b["types"] = {"x": entry}
        return b

    _expect_bad(_with_type_entry({"type": "bogus", "count": 1, "pivots": ["en"]}), "type must be one of")
    _expect_bad(_with_type_entry({"type": "single_round", "count": 1, "hops": [2], "pivots": ["en"]}), "invalid hop")
    _expect_bad(_with_type_entry({"type": "multi_hop", "count": 1, "hops": [1], "pivots": ["en", "fr"]}), "invalid hop")
    _expect_bad(_with_type_entry({"type": "multi_hop", "count": 1, "hops": [5], "pivots": ["en", "fr"]}), "invalid hop")
    _expect_bad(_with_type_entry({"type": "multi_hop", "count": 2, "hops": {"2": 1, "4": 1, "5": 1},
                                  "pivots": ["en", "fr"]}), "not allowed")
    _expect_bad(_with_type_entry({"type": "single_round", "count": 1, "hops": [1, 1], "pivots": ["en"]}), "duplicate hop")
    _expect_bad(_with_type_entry({"type": "single_round", "count": 1, "hops": [1], "pivots": ["en", "en"]}),
                "pivots contains duplicates")
    _expect_bad(_with_type_entry({"type": "low_resource", "count": 1, "pivots": ["en", "hi"]}),
                "low_resource pivot")
    _expect_bad(_with_type_entry({"type": "low_resource", "count": 1, "pivots": []}),
                "pivots must be a non-empty list")
    _expect_bad(_with_type_entry({"type": "single_round", "count": -1, "pivots": ["en"]}), "count must be an integer >= 0")
    _expect_bad(_with_type_entry({"type": "single_round", "count": True, "pivots": ["en"]}), "count must be an integer >= 0")
    _expect_bad(_with_type_entry({"type": "single_round", "count": 1, "hops": [1], "pivots": ["en"],
                                  "bogus": 1}), "unknown rtt_perturbation.types")
    _expect_bad(_with_type_entry({"type": "single_round", "pivots": ["en"]}), "requires count and/or hops")
    _expect_bad(_with_type_entry({"type": "multi_hop", "hops": [2], "pivots": ["en", "fr"]}), "hops list requires count")
    _expect_bad(_with_type_entry({"type": "multi_hop", "count": 1, "hops": {"2": 1}, "hop_counts": {"2": 1},
                                  "pivots": ["en", "fr"]}), "both 'hops' and alias 'hop_counts'")
    _expect_bad(_with_type_entry({"type": "multi_hop", "count": 1, "hops": {"02": 1},
                                  "pivots": ["en", "fr"]}), "canonical positive integer")
    _expect_bad(_with_type_entry({"type": "multi_hop", "count": 1, "hops": {"2": -1},
                                  "pivots": ["en", "fr"]}), "integer >= 0")
    _expect_bad(_with_type_entry({"type": "multi_hop", "count": 1, "hops": [],
                                  "pivots": ["en", "fr"]}), "hops list must be non-empty")
    bad_top = json.loads(json.dumps(raw))
    bad_top["max_attempts_per_row"] = 0
    _expect_bad(bad_top, "max_attempts_per_row must be an integer >= 1")
    bad_top2 = json.loads(json.dumps(raw))
    bad_top2["count"] = 2
    _expect_bad(bad_top2, "cannot be combined with rtt_perturbation.types")
    _expect_bad({"enabled": True, "base_tier": "better", "provider": "argos", "types": {}},
                "types must be a non-empty")


def test_argos_translator_composite_descriptor_without_importing_argos():
    tr = rtt_perturb.ArgosTranslator.__new__(rtt_perturb.ArgosTranslator)
    tr._versions = {
        "fr->en": "1.9", "en->hi": "1.1", "hi->en": "1.1", "en->fr": "1.9",
        "en->de": "1.3", "de->en": "1.3", "en->ja": "1.1", "ja->en": "1.1",
    }
    tr._loaded = {}
    assert tr.is_available("fr", "hi") is True
    assert tr.model_version("fr", "hi") == "composite:fr->en@1.9+en->hi@1.1"
    assert tr.model_version("hi", "fr") == "composite:hi->en@1.1+en->fr@1.9"
    assert tr.is_available("en", "hi") is True and tr.model_version("en", "hi") == "1.1"
    assert tr.is_available("fr", "de") is True
    assert tr.model_version("fr", "de") == "composite:fr->en@1.9+en->de@1.3"
    assert tr.is_available("fr", "ru") is False and tr.model_version("fr", "ru") is None
    # direct installed pair takes precedence over composite descriptor.
    tr._versions["fr->hi"] = "9.9-direct"
    assert tr.model_version("fr", "hi") == "9.9-direct"
    assert tr.is_available("fr", "hi") is True


def test_argos_translator_lru_model_eviction_and_bad_allocation_retry():
    # Unit-level fakes avoid importing argostranslate; each direct package holds a fake native
    # model handle on its PackageTranslation, mirroring Argos's global installed translations.
    class _PkgTr:
        def __init__(self, src, tgt):
            self.pkg = object()
            self.from_lang = SimpleNamespace(code=src)
            self.to_lang = SimpleNamespace(code=tgt)
            self.translator = object()
            self.sentencizer = SimpleNamespace(detector=object())
            self.load_count = 0

    class _Direct:
        def __init__(self, pkg_tr, *, fail_bad_alloc_once=False, error=None):
            self.underlying = pkg_tr
            self.fail_bad_alloc_once = fail_bad_alloc_once
            self.error = error
            self.calls = 0

        def translate(self, text):
            self.calls += 1
            if self.pkg.translator is None:
                self.pkg.translator = object()
                self.pkg.load_count += 1
            if self.error is not None:
                raise self.error
            if self.fail_bad_alloc_once and self.calls == 1:
                raise MemoryError("bad allocation")
            return f"translated:{text}"

        @property
        def pkg(self):
            return self.underlying

    class _Composite:
        def __init__(self, t1, t2, *, fail_bad_alloc_once=False):
            self.t1 = t1
            self.t2 = t2
            self.fail_bad_alloc_once = fail_bad_alloc_once
            self.calls = 0

        def translate(self, text):
            self.calls += 1
            if self.fail_bad_alloc_once and self.calls == 1:
                raise MemoryError("bad allocation")
            return self.t2.translate(self.t1.translate(text))

    pkg_fr_en = _PkgTr("fr", "en")
    pkg_en_hi = _PkgTr("en", "hi")
    pkg_en_de = _PkgTr("en", "de")
    direct_fr_en = _Direct(pkg_fr_en)
    direct_en_hi = _Direct(pkg_en_hi)
    direct_en_de = _Direct(pkg_en_de)
    composite = _Composite(direct_fr_en, direct_en_hi)
    assert rtt_perturb.ArgosTranslator._direct_package_keys(composite) == ["fr-en", "en-hi"]
    assert rtt_perturb.ArgosTranslator._direct_package_keys(direct_en_de) == ["en-de"]

    tr_fake = _Composite(direct_fr_en, direct_en_hi, fail_bad_alloc_once=True)
    installed = [
        SimpleNamespace(package_key="fr-en", cached_translation=direct_fr_en),
        SimpleNamespace(package_key="en-hi", cached_translation=direct_en_hi),
        SimpleNamespace(package_key="en-de", cached_translation=direct_en_de),
    ]
    fake_mod = SimpleNamespace(
        installed_translates=installed,
        get_translation_from_codes=lambda s, t: tr_fake if (s, t) == ("fr", "hi") else None,
    )
    tr = rtt_perturb.ArgosTranslator.__new__(rtt_perturb.ArgosTranslator)
    tr._translate = fake_mod
    tr._loaded = {}
    tr._recent_packages = {}
    tr.max_loaded_models = 2
    # First call hits a bad allocation -> all models released and retried once successfully.
    assert tr.translate("fr", "hi", "texte") == "translated:translated:texte"
    assert tr_fake.calls == 2
    assert pkg_fr_en.translator is not None and pkg_en_hi.translator is not None
    assert pkg_en_de.translator is None  # evicted to honor the cap of 2
    assert "fr-en" in tr._recent_packages and "en-hi" in tr._recent_packages
    # Now translate direct en->de: the LRU limit is 2, so one of fr-en/en-hi is evicted
    # (translator + MiniSBD detector released) while the current direction stays loaded.
    tr._loaded[("en", "de")] = direct_en_de
    assert tr.translate("en", "de", "word") == "translated:word"
    assert pkg_en_de.translator is not None
    loaded = [k for k, p in (("fr-en", pkg_fr_en), ("en-hi", pkg_en_hi), ("en-de", pkg_en_de))
              if p.translator is not None]
    assert len(loaded) <= 2
    evicted = [p for p in (pkg_fr_en, pkg_en_hi) if p.translator is None]
    assert len(evicted) == 1
    assert evicted[0].sentencizer.detector is None
    # A non-allocation provider error is wrapped as RttProviderError without retry.
    bad = _Direct(pkg_en_de, error=ValueError("provider exploded"))
    tr._loaded[("en", "de")] = bad
    with pytest.raises(rtt_perturb.RttProviderError, match="provider exploded"):
        tr.translate("en", "de", "word")
    assert bad.calls == 1


def test_rtt_typed_generation_all_types_hops_low_resource_composite_replay_and_stats(tmp_path):
    anchors, base_rows, langs = _long_typed_bases()
    cfg = {"rtt_perturbation": _typed_rtt_cfg()}
    fake = FakeRttTranslator(include_low_resource=True)
    cache_dir = tmp_path / "cache_typed"
    rows, info = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13, translator=fake, cache_dir=cache_dir,
    )
    assert len(rows) == 21 and info["total_requested"] == 21 and info["total_generated"] == 21
    assert info["total_shortfall"] == 0 and info["docs_covered"] == 3
    assert info["by_type"] == {"low_resource": 6, "multi_hop": 9, "single_round": 6}
    assert info["by_hops"] == {"1": 12, "2": 3, "3": 3, "4": 3}
    assert sum(info["by_pivot_chain"].values()) == 21
    assert info["by_lang"] == {"de": 7, "en": 7, "fr": 7}
    assert info["by_base_tier"] == {"better": 7, "human": 14}
    assert info["type_stats"]["single_round"]["requested"] == 6
    assert info["type_stats"]["multi_hop"]["requested"] == 9
    assert info["type_stats"]["low_resource"]["requested"] == 6
    assert info["hop_stats"]["1"]["requested"] == 12
    assert info["hop_stats"]["2"]["requested"] == 3
    assert info["max_attempts_per_row"] == 24
    rcfg = rtt_perturb.validate_rtt_config(cfg["rtt_perturbation"], config_seed=13)
    for r in rows:
        _assert_typed_rtt_row_replays(r, base_rows, rcfg=rcfg)
        blk = r["annotations"]["rtt"]
        if blk["rtt_type"] == "multi_hop":
            assert blk["hops"] in (2, 3, 4) and len(blk["pivot_chain"]) == blk["hops"]
        elif blk["rtt_type"] == "low_resource":
            assert blk["hops"] == 1 and blk["pivot_chain"][0] in rtt_perturb.RTT_LOW_RESOURCE_LANGS
        else:
            assert blk["rtt_type"] == "single_round" and blk["hops"] == 1
    # Composite Argos directions appear in models (non-English pairs via en) with deterministic descriptors.
    comp_vals = [v for r in rows for v in r["annotations"]["rtt"]["models"].values() if v.startswith("composite:")]
    assert comp_vals and all(re.fullmatch(
        r"composite:[a-z]{2}->en@fake-[a-z]{2}-en-v1\+en->[a-z]{2}@fake-en-[a-z]{2}-v1", v
    ) for v in comp_vals)
    # Per-doc type/hop requested/generated/attempts detail.
    for _did, st in info["per_doc"].items():
        assert st["requested"] == st["generated"] == 7 and st["shortfall"] == 0
        assert set(st["by_type"]) == {"single_round", "multi_hop", "low_resource"}
        assert {k: v["requested"] for k, v in st["by_type"].items()} == {
            "single_round": 2, "multi_hop": 3, "low_resource": 2,
        }
        assert {k: v["generated"] for k, v in st["by_type"].items()} == {
            "single_round": 2, "multi_hop": 3, "low_resource": 2,
        }
        assert {k: v["requested"] for k, v in st["by_hops"].items()} == {"1": 4, "2": 1, "3": 1, "4": 1}
        assert sum(st["pivot_counts"].values()) == 7
        assert sum(st["pivot_chain_counts"].values()) == 7
    # Deterministic rerun + cache hits (fresh fake translator receives zero calls/identical rows).
    fake2 = FakeRttTranslator(include_low_resource=True)
    rows2, info2 = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13, translator=fake2, cache_dir=cache_dir,
    )
    assert rows2 == rows and fake2.calls == []
    assert info2["cache"]["misses"] == 0 and info2["cache"]["hits"] == len(fake.calls)


def test_rtt_typed_low_resource_filter_shortfall_and_hops_list(tmp_path):
    anchors, base_rows, langs = _long_typed_bases()
    cfg = {"rtt_perturbation": _typed_rtt_cfg()}

    def _fail_low(src, tgt, text):
        if src in rtt_perturb.RTT_LOW_RESOURCE_LANGS or tgt in rtt_perturb.RTT_LOW_RESOURCE_LANGS:
            return text
        n = max(1, len(text) // 40)
        return text + " " + "x" * n

    rows, info = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, cfg, 13,
        translator=FakeRttTranslator(include_low_resource=True, handler=_fail_low),
        cache_dir=tmp_path / "cache_fail_low",
    )
    assert info["by_type"].get("low_resource", 0) == 0
    assert info["by_type"].get("single_round") == 6 and info["by_type"].get("multi_hop") == 9
    assert info["total_generated"] == 15 and info["total_requested"] == 21 and info["total_shortfall"] == 6
    assert info["type_stats"]["low_resource"]["requested"] == 6
    assert info["type_stats"]["low_resource"]["generated"] == 0
    assert info["type_stats"]["low_resource"]["shortfall"] == 6
    assert info["type_stats"]["low_resource"]["skip_counts"].get("noop", 0) == info["type_stats"]["low_resource"]["attempts_total"]
    for st in info["per_doc"].values():
        assert st["by_type"]["low_resource"]["requested"] == 2
        assert st["by_type"]["low_resource"]["generated"] == 0
        assert st["by_type"]["low_resource"]["shortfall"] == 2
        assert st["shortfall"] == 2 and st["generated"] == 5

    # Random hops list + configurable max_attempts_per_row bounds per-slot sentence retries.
    rnd = {
        "enabled": True, "base_tier": "better", "provider": "argos",
        "types": {"mh": {"type": "multi_hop", "count": 4, "hops": [2, 3, 4],
                         "pivots": ["en", "fr", "de", "pt", "es"]}},
        "max_attempts_per_row": 1,
        "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
        "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7, "seed": 13,
    }
    rows_r, info_r = rtt_perturb.build_rtt_rows(
        anchors, base_rows, langs, {"rtt_perturbation": rnd}, 13,
        translator=FakeRttTranslator(include_low_resource=True),
        cache_dir=tmp_path / "cache_random_hops",
    )
    assert info_r["total_requested"] == 12 and len(rows_r) == 12
    assert all(r["annotations"]["rtt"]["rtt_type"] == "multi_hop" for r in rows_r)
    assert all(r["annotations"]["rtt"]["hops"] in (2, 3, 4) for r in rows_r)
    assert info_r["max_attempts_per_row"] == 1
    assert info_r["by_type"] == {"multi_hop": 12}
    assert all(r["annotations"]["rtt"]["attempt"] == 0 for r in rows_r)
    assert sum(info_r["by_hops"].values()) == 12
    # One attempt per slot under max_attempts_per_row=1 -> attempts_total equals generated (all accepted first try).
    assert info_r["attempts_total"] == 12


def _typed_e2e_patch():
    return {
        "rtt_perturbation": _typed_rtt_cfg(),
        "triplets": {
            "negatives_per_positive": 3, "multi_negatives_per_positive": 1,
            "rtt_negatives_per_positive": 1,
        },
    }


def test_rtt_typed_e2e_triplets_report_reader_validator_and_tamper(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=1)
    monkeypatch.setattr(
        rtt_perturb, "ArgosTranslator",
        lambda packages_dir=None: FakeRttTranslator(include_low_resource=True),
    )
    out = _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_rtt_typed", patch=_typed_e2e_patch(),
    )
    validator = _load_validator()
    errs = validator.validate(out)
    assert errs == [], errs[:10]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    rtt_rows = [r for r in rows if r["candidate_kind"] == "rtt_perturbed"]
    assert rtt_rows and all(
        r["annotations"]["rtt"].get("rtt_type") in rtt_perturb.RTT_TYPES for r in rtt_rows
    )
    ri = manifest["negatives"]["rtt_perturbation"]
    assert ri["config"] == manifest["config"]["rtt_perturbation"]
    assert ri["max_attempts_per_row"] == 24
    assert ri["total_generated"] == len(rtt_rows)
    assert ri["total_requested"] == 7 * 8
    assert ri["total_shortfall"] == 7 * 8 - len(rtt_rows)
    assert ri["by_type"] == dict(sorted(
        Counter(r["annotations"]["rtt"]["rtt_type"] for r in rtt_rows).items()
    ))
    assert manifest["counts"]["by_rtt_type"] == ri["by_type"]
    assert manifest["counts"]["by_rtt_hops"] == ri["by_hops"]
    assert manifest["sampling"]["counts"]["by_rtt_type"] == dict(sorted(
        Counter(t["rtt_type"] for t in trips if t.get("rtt_type") is not None).items()
    ))
    assert manifest["sampling"]["counts"]["by_rtt_hops"] == {
        k: v for k, v in sorted(
            Counter(str(t["hops"]) for t in trips if t.get("hops") is not None).items(),
            key=lambda kv: int(kv[0]),
        )
    }
    assert manifest["counts"]["rtt_perturbed_total"] == len(rtt_rows)
    # Typed triplet metadata copied only onto RTT triplets.
    rtt_trips = [t for t in trips if isinstance(t.get("rtt_negative"), dict)]
    assert rtt_trips
    row_by_id = {r["record_id"]: r for r in rtt_rows}
    for t in rtt_trips:
        blk = row_by_id[t["negative_record_id"]]["annotations"]["rtt"]
        assert t["rtt_type"] == blk["rtt_type"] == t["rtt_negative"]["rtt_type"]
        assert t["hops"] == blk["hops"] == t["rtt_negative"]["hops"]
        assert t["pivot_chain"] == blk["pivot_chain"] == t["rtt_negative"]["pivot_chain"]
        assert set(t["rtt_negative"]) == {
            "label_status", "errors", "scores", "pivot", "rtt_type", "hops", "pivot_chain",
        }
    for t in trips:
        if not isinstance(t.get("rtt_negative"), dict):
            assert "rtt_type" not in t and "hops" not in t and "pivot_chain" not in t
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    for token in ("multi_hop", "low_resource", "pivot_chain", "rtt_type", "hop_outputs"):
        assert token in report
    for token in ("multi_hop", "low_resource", "pivot_chain", "rtt_type", "hop_outputs"):
        assert token in html_text

    def _copy(name):
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    # Tamper: hop_directions mismatch.
    d = _copy("rtt_typed_hop_dirs")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    rr["annotations"]["rtt"]["hop_directions"][0] = "xx->yy"
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("hop_directions" in e or "RTT models" in e for e in errs), errs[:10]

    # Tamper: duplicate / target-language pivot chain.
    d = _copy("rtt_typed_chain")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed" and r["annotations"]["rtt"]["hops"] >= 2)
    blk = rr["annotations"]["rtt"]
    blk["pivot_chain"][1] = blk["pivot_chain"][0]
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("pivot_chain pivots must be distinct" in e for e in errs), errs[:10]

    # Tamper: missing per-hop model version.
    d = _copy("rtt_typed_models")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    blk = rr["annotations"]["rtt"]
    blk["models"].pop(next(iter(blk["models"])))
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("RTT models keys" in e for e in errs), errs[:10]

    # Tamper: triplet rtt_negative missing new metadata.
    d = _copy("rtt_typed_trip_meta")
    trs = _jsonl(d / "triplets.jsonl")
    rt = next(t for t in trs if isinstance(t.get("rtt_negative"), dict))
    rt["rtt_negative"].pop("rtt_type")
    _write_jsonl(d / "triplets.jsonl", trs)
    errs = validator.validate(d)
    assert any("rtt_negative keys" in e or "rtt_negative.rtt_type" in e for e in errs), errs[:10]

    # Tamper: manifest by_type / per_doc by_type / counts by_rtt_type.
    d = _copy("rtt_typed_manifest")
    manifest_bad = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest_bad["negatives"]["rtt_perturbation"]["by_type"] = {"wrong": 999}
    did0 = next(iter(manifest_bad["negatives"]["rtt_perturbation"]["per_doc"]))
    manifest_bad["negatives"]["rtt_perturbation"]["per_doc"][did0]["by_type"]["single_round"]["generated"] = 999
    manifest_bad["counts"]["by_rtt_type"] = {"wrong": 999}
    (d / "manifest.json").write_text(json.dumps(manifest_bad, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("negatives.rtt_perturbation.by_type != actual" in e for e in errs), errs[:10]
    assert any("per_doc[" in e and "by_type[single_round].generated" in e for e in errs), errs[:10]
    assert any("manifest counts.by_rtt_type != actual" in e for e in errs), errs[:10]

    # Tamper: row loses typed metadata under typed config.
    d = _copy("rtt_typed_missing_meta")
    rws = _jsonl(d / "candidates.jsonl")
    rr = next(r for r in rws if r["candidate_kind"] == "rtt_perturbed")
    for k in ("rtt_type", "hops", "pivot_chain", "hop_directions", "hop_outputs"):
        rr["annotations"]["rtt"].pop(k, None)
    _write_jsonl(d / "candidates.jsonl", rws)
    errs = validator.validate(d)
    assert any("typed RTT config requires row metadata" in e for e in errs), errs[:10]


def test_evaluate_rtt_types_offline_replay_dedupe_metrics_tables_and_rankings(tmp_path):
    d = tmp_path / "tiny-rtt-types"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({
        "name": "tiny-rtt-types", "dataset_type": "triplets", "languages": ["en", "fr", "de"],
    }), encoding="utf-8")

    def _row(rid, lang, tier, rtt_type, hops, chain, src, back):
        return {
            "record_id": rid, "anchor_id": "en:a1", "lang": lang, "doc_id": f"en:a1:{lang}",
            "candidate_kind": "rtt_perturbed", "group": "negative_rtt", "negative_family": "rtt",
            "base_tier": tier, "complexity": "rtt", "n_injected_errors": None,
            "candidate_text": "candidate", "base_text": "base",
            "annotations": {
                "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None,
                "rtt": {
                    "source_sentence": src, "back_translated_sentence": back,
                    "pivot_text": "p", "segment_start": 0, "segment_end": 1,
                    "pivot": chain[0], "rtt_type": rtt_type, "hops": hops,
                    "pivot_chain": chain, "hop_directions": [],
                    "hop_outputs": ["p"] * (hops + 1), "provider": "argos", "models": {},
                },
            },
        }

    FR_SRC, FR_BAD = "Le chat dort sur le tapis.", "Le chat dort sur le tapis xx."
    FR_CLEAN_SRC, FR_CLEAN = "Un autre chat regarde la fenêtre.", "Un autre chat regarde la fenêtre xx."
    DE_SRC, DE_MINOR = "Die Katze schläft auf dem Sofa.", "Die Katze schläft auf dem Sofa xx."
    rows = [
        _row("a1:fr:better:rtt_1_en", "fr", "better", "single_round", 1, ["en"], FR_SRC, FR_BAD),
        _row("a1:fr:better:rtt_2_hi", "fr", "better", "low_resource", 1, ["hi"], FR_CLEAN_SRC, FR_CLEAN),
        _row("a1:de:human:rtt_1_en", "de", "human", "multi_hop", 2, ["en", "fr"], DE_SRC, DE_MINOR),
        # identical judge input as row 1 -> deduped judge input, separate result row
        _row("a1:fr:better:rtt_3_en", "fr", "better", "multi_hop", 2, ["en", "de"], FR_SRC, FR_BAD),
    ]
    with (d / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    prep = evaluate_rtt_types.prepare_rtt_type_evaluation(evaluate_rtt_types.load_rtt_dataset(d))
    assert prep["inputs_meta"]["rtt_rows"] == 4
    assert prep["inputs_meta"]["total_occurrences"] == 4
    assert prep["inputs_meta"]["unique_judge_inputs"] == 3
    assert prep["inputs_meta"]["duplicates_collapsed"] == 1
    # Blindness: prompts contain language names + SOURCE/TARGET only (no ids/types/pivots/labels).
    for u in prep["unique_inputs"].values():
        prompt = u["user_prompt"]
        assert "Source language: French" in prompt or "Source language: German" in prompt
        for forbidden in ("rtt_type", "single_round", "multi_hop", "low_resource", "pivot", "a1:fr", "rtt_1"):
            assert forbidden not in prompt

    replay_path = tmp_path / "rtt-replay.jsonl"
    entries = []
    for lang, src, back, errs in (
        ("fr", FR_SRC, FR_BAD, [_err("major", "accuracy/omission")]),
        ("fr", FR_CLEAN_SRC, FR_CLEAN, []),
        ("de", DE_SRC, DE_MINOR, [_err("minor", "fluency/grammar")]),
    ):
        key = evaluate.judge_input_key(lang, lang, src, back)
        entries.append({
            "request_id": evaluate.judge_request_id(key),
            "response": {"errors": errs},
        })
    replay_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    backend = ReplayBackend.from_file(replay_path, model="replay-test", default_provider="replay")
    out = tmp_path / "eval-rtt-types"
    summary = evaluate_rtt_types.evaluate_rtt_type_dataset(
        d, backend, model="replay-test", concurrency=2, out_dir=out, max_attempts=1,
    )
    assert summary["blind"] is True and summary["judge_prompt_version"] == "judge-v1"
    assert summary["inputs"]["unique_judge_inputs"] == 3 and summary["inputs"]["rtt_rows"] == 4
    u = summary["usage"]
    assert u["requests"] == 3 and u["accepted"] == 3 and u["failed"] == 0
    assert u["cached_hits"] == 0 and u["cost_usd"] == 0.0 and u["cost_complete"] is True
    ov = summary["overall"]
    assert ov["n"] == 4 and ov["judged"] == 4 and ov["failed"] == 0
    assert ov["mean_penalty_total"] == 2.75
    assert ov["flagged"] == 3 and ov["flagged_pct"] == 75.0
    assert ov["any_major_critical"] == 2 and ov["any_major_critical_pct"] == 50.0
    assert ov["any_accuracy_terminology"] == 2 and ov["any_accuracy_terminology_pct"] == 50.0
    assert ov["major_plus_accuracy_terminology"] == 2 and ov["major_plus_accuracy_terminology_pct"] == 50.0
    assert ov["fluency_only"] == 1 and ov["fluency_only_pct"] == 25.0
    assert ov["clean"] == 1 and ov["clean_pct"] == 25.0
    assert ov["mean_meaning_penalty"] == 2.5 and ov["mean_accuracy_penalty"] == 2.5
    assert ov["mean_fluency_penalty"] == 0.25
    by_type = {r["rtt_type"]: r for r in summary["by_rtt_type"]}
    assert set(by_type) == {"single_round", "low_resource", "multi_hop"}
    assert by_type["low_resource"]["mean_penalty_total"] == 0.0 and by_type["low_resource"]["clean_pct"] == 100.0
    assert by_type["single_round"]["mean_penalty_total"] == 5.0
    assert by_type["multi_hop"]["n"] == 2 and by_type["multi_hop"]["mean_penalty_total"] == 3.0
    by_hops = {r["hops"]: r for r in summary["by_hops"]}
    assert by_hops[1]["n"] == 2 and by_hops[2]["n"] == 2
    assert summary["by_rtt_type_x_hops"]
    assert {r["pivot"] for r in summary["by_pivot"]} == {"en", "hi"}
    assert {r["lang"] for r in summary["by_lang"]} == {"fr", "de"}
    assert {r["base_tier"] for r in summary["by_base_tier"]} == {"better", "human"}
    rk = summary["rankings"]
    assert [r["rtt_type"] for r in rk["by_rtt_type_mean_penalty_asc"]] == [
        "low_resource", "multi_hop", "single_round",
    ]
    assert [r["rtt_type"] for r in rk["by_rtt_type_meaning_error_rate_asc"]] == [
        "low_resource", "multi_hop", "single_round",
    ]
    assert summary["pending_audit_note"] and "pending" in summary["pending_audit_note"].lower()
    # artifacts
    assert (out / "results" / "rtt_rows.jsonl").exists()
    result_rows = _jsonl(out / "results" / "rtt_rows.jsonl")
    assert len(result_rows) == 4
    assert all(r["pending_audit"] is True and r["label_status"] == "rtt_generated_pending_audit" for r in result_rows)
    assert all("judge_score" in r and "judge_errors" in r and "rtt_type" in r for r in result_rows)
    assert (out / "summary.json").exists() and (out / "usage.json").exists()
    assert (out / "judge_calls.jsonl").exists()
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    for token in ("Overall RTT judge-proxy metrics", "By RTT type", "By hops", "By RTT type × hops",
                  "By pivot", "By language", "By base tier", "Explicit rankings",
                  "pending audit", "NOT human gold", "low_resource", "multi_hop"):
        assert token in md


def test_evaluate_triplets_rtt_typed_metadata_breakdowns_and_strata(tmp_path):
    from synth_mqm.evaluate_triplets import normalize_evaluation_config

    cfg = normalize_evaluation_config({"stratify_by": ["rtt_type", "rtt_hops"]})
    assert cfg["stratify_by"] == ["rtt_type", "rtt_hops"]
    assert _triplet_stratum_value({
        "rtt_negative": {"rtt_type": "multi_hop", "hops": 3, "pivot": "en"},
    }, "rtt_type") == "multi_hop"
    assert _triplet_stratum_value({
        "rtt_negative": {"rtt_type": "multi_hop", "hops": 3, "pivot": "en"},
    }, "rtt_hops") == "3"
    assert _triplet_stratum_value({"rtt_negative": {"pivot": "en"}}, "rtt_type") == "n/a"

    d = _make_tiny_dataset(tmp_path)

    def _read(name):
        return _jsonl(d / name)

    def _write(name, rows_):
        with (d / name).open("w", encoding="utf-8") as fh:
            for r in rows_:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    trips = _read("triplets.jsonl")
    t1 = next(t for t in trips if t["triplet_id"] == "t1")
    t1.pop("gold_negative", None)
    t1["negative_group"] = "negative_rtt"
    t1["negative_complexity"] = "rtt"
    t1["negative_ops"] = ["rtt_fr"]
    t1["negative_op"] = "rtt_fr"
    t1["negative_injected_error_count"] = None
    t1["rtt_type"] = "multi_hop"
    t1["hops"] = 2
    t1["pivot_chain"] = ["en", "fr"]
    t1["rtt_negative"] = {
        "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None, "pivot": "en",
        "rtt_type": "multi_hop", "hops": 2, "pivot_chain": ["en", "fr"],
    }
    rows = _read("candidates.jsonl")
    nrow = next(r for r in rows if r["record_id"] == t1["negative_record_id"])
    nrow["candidate_kind"] = "rtt_perturbed"
    nrow["group"] = "negative_rtt"
    nrow["negative_family"] = "rtt"
    nrow["complexity"] = "rtt"
    nrow["n_injected_errors"] = None
    nrow["perturbation"] = "rtt_en"
    nrow["perturbation_ops"] = ["rtt_en"]
    nrow["annotations"] = {
        "label_status": "rtt_generated_pending_audit", "errors": [], "scores": None,
        "rtt": {"pivot": "en", "rtt_type": "multi_hop", "hops": 2, "pivot_chain": ["en", "fr"]},
    }
    _write("triplets.jsonl", trips)
    _write("candidates.jsonl", rows)
    out = tmp_path / "eval_rtt_typed"
    summary = evaluate_triplet_dataset(
        d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out,
        evaluation_config={"sample_triplets": None, "sample_direct_pairs": None,
                           "sample_seed": 13, "stratify_by": ["rtt_type", "rtt_hops"]},
    )
    tr = summary["triplets"]
    assert len(tr["by_rtt_type"]) == 1 and tr["by_rtt_type"][0]["rtt_type"] == "multi_hop"
    assert tr["by_rtt_type"][0]["n"] == 1
    assert tr["by_rtt_hops"][0]["rtt_hops"] == 2 and tr["by_rtt_hops"][0]["n"] == 1
    assert len(tr["by_rtt_pivot"]) == 1 and tr["by_rtt_pivot"][0]["rtt_pivot"] == "en"
    trip_rows = _jsonl(out / "results" / "triplets.jsonl")
    t1r = next(r for r in trip_rows if r["triplet_id"] == "t1")
    assert t1r["rtt_type"] == "multi_hop" and t1r["rtt_hops"] == 2
    assert t1r["rtt_pivot_chain"] == ["en", "fr"] and t1r["rtt_pivot"] == "en"
    strata = summary["evaluation_sampling"]["triplets"]["strata"]
    assert any("rtt_type=multi_hop" in k and "rtt_hops=2" in k for k in strata), list(strata)[:10]
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "RTT triplets by RTT type / hops / pivot" in md and "multi_hop" in md
