"""Offline tests for the round-trip-translation (RTT) negative tier (fake translator; no network)."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_perturbation_triplets import _llm_unit_fixture  # noqa: E402
from test_triplet_eval import _make_tiny_dataset, _replay_backend  # noqa: E402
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
    rtt_perturb,
    triplets,
)
from synth_mqm.evaluate_triplets import build_judged_pairs, evaluate_triplet_dataset  # noqa: E402
from synth_mqm.llm_perturb import levenshtein_ratio  # noqa: E402
from synth_mqm.perturb import word_count  # noqa: E402


class FakeRttTranslator:
    """Deterministic local translator fake.

    Default translation appends a small deterministic token proportional to the input length
    on each direction, so target->pivot->target yields a bounded non-noop edit that passes the
    configured RTT filters for any supported target script.
    """

    provider = "argos"

    def __init__(self, *, pairs=None, handler=None, version_suffix="v1"):
        if pairs is None:
            pairs = []
            for lg in LANGS:
                if lg == "en":
                    continue
                pairs.extend([(lg, "en"), ("en", lg)])
        self.versions = {f"{s}->{t}": f"fake-{s}-{t}-{version_suffix}" for s, t in pairs}
        self.handler = handler
        self.calls: list[tuple[str, str, str]] = []

    def installed_versions(self):
        return dict(self.versions)

    def is_available(self, src, tgt):
        return f"{src}->{tgt}" in self.versions

    def model_version(self, src, tgt):
        return self.versions.get(f"{src}->{tgt}")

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
