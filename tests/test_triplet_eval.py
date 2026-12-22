"""Offline tests for the blind MQM-judge evaluation of triplet datasets (no network)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from synth_mqm import evaluate
from synth_mqm.evaluate_triplets import (
    DEFAULT_EVALUATION_CONFIG,
    _direct_stratum_value,
    _triplet_stratum_value,
    build_blind_judge_input,
    build_judged_pairs,
    evaluate_triplet_dataset,
    is_triplet_dataset,
    load_triplet_dataset,
    normalize_evaluation_config,
    prepare_triplet_evaluation,
    resolve_evaluation_config,
    select_stratified,
    source_role_comparison,
    summarize_direct_rows,
    summarize_triplet_rows,
    triplet_summary_to_markdown,
    write_judged_pairs,
)
from synth_mqm.llm import ChatResponse, LLMError, ReplayBackend

REPO = Path(__file__).resolve().parents[1]


def _rid(sl: str, tl: str, src: str, tgt: str) -> str:
    return evaluate.judge_request_id(evaluate.judge_input_key(sl, tl, src, tgt))


def _err(severity: str, type_: str = "fluency/grammar", span: str = "", note: str = "test error") -> dict:
    return {"type": type_, "severity": severity, "span_text": span, "note": note}


# Texts (tiny, no metadata-like words so blindness checks are meaningful)
T_EN1, T_EN2 = "Alpha source one.", "Beta source two."
T_FR_H1, T_FR_B1 = "H alpha un.", "B alpha un."
T_DE_H1, T_DE_B1 = "H alpha eins.", "H alpha eins."  # 0-edit BETTER (identical text)
T_FR_H2, T_FR_B2 = "H beta deux.", "B beta deux."
T_DE_H2, T_DE_B2 = "H beta zwei.", "B beta zwei."

GOLD_MAJOR = {"penalty_total": 5.0, "error_count": 1, "words": 3, "wmt_mqm_like_score": -5.0,
              "penalty_per_1k_words": 1666.667, "raw_quality_score_0_100": -66.67, "raw_quality_score_0_100_clipped": 0.0}
GOLD_MINOR = {"penalty_total": 1.0, "error_count": 1, "words": 3, "wmt_mqm_like_score": -1.0,
              "penalty_per_1k_words": 333.333, "raw_quality_score_0_100": 66.67, "raw_quality_score_0_100_clipped": 66.67}


def _gold(severity: str) -> dict:
    scores = GOLD_MAJOR if severity == "major" else GOLD_MINOR
    return {"penalty_total": scores["penalty_total"], "error_count": 1,
            "errors": [{"type": "accuracy/omission", "severity": severity, "weight": scores["penalty_total"],
                        "span_text": "", "removed_text": "x"}], "scores": scores}


def _make_tiny_dataset(base: Path) -> Path:
    d = base / "tiny-triplets"
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({
        "name": "tiny-triplets", "dataset_type": "triplets", "languages": ["en", "fr", "de"],
        "anchor_lang": "en", "source_lang": "en",
    }), encoding="utf-8")

    def doc(aid, lang, text):
        return {"doc_id": f"{aid}:{lang}", "anchor_id": aid, "lang": lang, "title": f"{aid}-{lang}",
                "url": f"https://{lang}.wikipedia.org/wiki/{aid}", "revision_id": 1, "timestamp": "2026-01-01T00:00:00Z",
                "text": text, "stats": {"words": 3, "chars": len(text)}, "is_anchor_lang": lang == "en", "topic": aid}

    docs = [
        doc("en:a1", "en", T_EN1), doc("en:a1", "fr", T_FR_H1), doc("en:a1", "de", T_DE_H1),
        doc("en:a2", "en", T_EN2), doc("en:a2", "fr", T_FR_H2), doc("en:a2", "de", T_DE_H2),
    ]
    anchors = [
        {"anchor_id": "en:a1", "anchor_lang": "en", "source_title": "a1", "topic": "a1", "languages": ["en", "fr", "de"],
         "missing_languages": [], "docs": {}},
        {"anchor_id": "en:a2", "anchor_lang": "en", "source_title": "a2", "topic": "a2", "languages": ["en", "fr", "de"],
         "missing_languages": [], "docs": {}},
    ]

    def cand(aid, lang, kind, text):
        return {"record_id": f"{aid}:{lang}:{kind}", "anchor_id": aid, "lang": lang, "topic": aid,
                "doc_id": f"{aid}:{lang}", "candidate_kind": kind, "candidate_text": text,
                "title": f"{aid}-{lang}", "url": f"https://{lang}.wikipedia.org/wiki/{aid}", "revision_id": 1,
                "timestamp": "2026-01-01T00:00:00Z"}

    candidates = [
        cand("en:a1", "en", "human", T_EN1), cand("en:a1", "fr", "human", T_FR_H1), cand("en:a1", "fr", "better", T_FR_B1),
        cand("en:a1", "de", "human", T_DE_H1), cand("en:a1", "de", "better", T_DE_B1),
        cand("en:a2", "en", "human", T_EN2), cand("en:a2", "fr", "human", T_FR_H2), cand("en:a2", "fr", "better", T_FR_B2),
        cand("en:a2", "de", "human", T_DE_H2), cand("en:a2", "de", "better", T_DE_B2),
    ]

    def trip(tid, aid, s, g, role, tier, op, src, pos, neg, gold_sev="major"):
        neg_id = f"{aid}:{g}:{tier}:neg_{op}"
        return {
            "triplet_id": tid, "anchor_id": aid, "topic": aid, "source_lang": s, "target_lang": g,
            "source_role": role, "positive_tier": tier, "negative_op": op, "negative_record_id": neg_id,
            "source_record_id": f"{aid}:{s}:{role if role != 'anchor' else 'human'}",
            "positive_record_id": f"{aid}:{g}:{tier}",
            "source_text": src, "positive_text": pos, "negative_text": neg,
            "gold_negative": _gold(gold_sev),
        }

    triplets = [
        # anchor a1: fr -> de, human positive tier; matched human/better source roles for op char_typo
        trip("t1", "en:a1", "fr", "de", "human", "human", "char_typo", T_FR_H1, T_DE_H1, "H alpha eins"),
        trip("t1b", "en:a1", "fr", "de", "better", "human", "char_typo", T_FR_B1, T_DE_H1, "H alpha eins"),
        # anchor a1: fr -> de, better positive tier; matched human/better source roles for op word_drop
        trip("t2", "en:a1", "fr", "de", "human", "better", "word_drop", T_FR_H1, T_DE_B1, "H alpha"),
        trip("t2b", "en:a1", "fr", "de", "better", "better", "word_drop", T_FR_B1, T_DE_B1, "H alpha"),
        # anchor a2: en -> de / en -> fr with anchor source role
        trip("t3", "en:a2", "en", "de", "anchor", "better", "num_swap", T_EN2, T_DE_B2, "B beta zwei"),
        trip("t4", "en:a2", "en", "fr", "anchor", "human", "char_typo", T_EN2, T_FR_H2, "H beta deux"),
        # anchor a2: de -> en (non_en -> en), human tier; gold severity minor to exercise correlation
        trip("t5", "en:a2", "de", "en", "human", "human", "word_drop", T_DE_H2, T_EN2, "Beta source two", gold_sev="minor"),
        # anchor a1: en -> fr, anchor + human tier, tie (both major)
        trip("t6", "en:a1", "en", "fr", "anchor", "human", "punct_delete", T_EN1, T_FR_H1, "H alpha un"),
    ]
    # Perturbed negative candidate rows referenced by the triplets (one per unique negative record id).
    neg_by_id: dict[str, dict] = {}
    for t in triplets:
        nid = t["negative_record_id"]
        if nid not in neg_by_id:
            neg_by_id[nid] = {
                "record_id": nid, "anchor_id": t["anchor_id"], "lang": t["target_lang"], "topic": t["anchor_id"],
                "doc_id": f"{t['anchor_id']}:{t['target_lang']}", "candidate_kind": "perturbed",
                "base_tier": t["positive_tier"], "perturbation": t["negative_op"],
                "candidate_text": t["negative_text"], "annotations": {"label_status": "gold_by_construction"},
            }
        assert neg_by_id[nid]["candidate_text"] == t["negative_text"]
    candidates.extend(neg_by_id[nid] for nid in sorted(neg_by_id))
    for name, rows in (("documents.jsonl", docs), ("anchors.jsonl", anchors), ("candidates.jsonl", candidates),
                       ("triplets.jsonl", triplets)):
        with (d / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return d


# Judge responses keyed by (source_lang, target_lang, source_text, target_text) -> raw errors
JUDGE_RESPONSES: dict[tuple[str, str, str, str], list[dict]] = {
    ("fr", "de", T_FR_H1, T_DE_H1): [],                 # t1/t2 positive (human source)
    ("fr", "de", T_FR_H1, "H alpha eins"): [_err("major")],   # t1 negative -> margin 5
    ("fr", "de", T_FR_B1, T_DE_H1): [_err("minor")],    # t1b/t2b positive (better source)
    ("fr", "de", T_FR_B1, "H alpha eins"): [_err("critical")],  # t1b negative -> margin 24
    ("fr", "de", T_FR_H1, "H alpha"): [_err("major")],  # t2 negative -> margin 5
    ("fr", "de", T_FR_B1, "H alpha"): [_err("major")],  # t2b negative -> margin 4
    ("en", "de", T_EN2, T_DE_B2): [],                   # t3 positive + direct a2/de better
    ("en", "de", T_EN2, "B beta zwei"): [_err("major")],  # t3 negative
    ("en", "fr", T_EN2, T_FR_H2): [_err("minor")],      # t4 positive + direct a2/fr human
    ("en", "fr", T_EN2, "H beta deux"): [_err("major")],  # t4 negative
    ("de", "en", T_DE_H2, T_EN2): [],                   # t5 positive
    ("de", "en", T_DE_H2, "Beta source two"): [_err("major")],  # t5 negative (judge major vs gold minor)
    ("en", "fr", T_EN1, T_FR_H1): [_err("major")],      # t6 positive + direct a1/fr human
    ("en", "fr", T_EN1, "H alpha un"): [_err("major")],  # t6 negative -> tie
    ("en", "de", T_EN1, T_DE_H1): [_err("minor")],      # direct a1/de human & better (same key, 0-edit)
    ("en", "fr", T_EN1, T_FR_B1): [],                   # direct a1/fr better
    ("en", "de", T_EN2, T_DE_H2): [_err("major")],      # direct a2/de human
    ("en", "fr", T_EN2, T_FR_B2): [_err("major")],      # direct a2/fr better
}


def _write_replay(base: Path, responses: dict[tuple[str, str, str, str], list[dict]] | None = None) -> Path:
    responses = JUDGE_RESPONSES if responses is None else responses
    lines = []
    for (sl, tl, src, tgt), errors in responses.items():
        rid = _rid(sl, tl, src, tgt)
        lines.append(json.dumps({"request_id": rid, "response": {"errors": errors}}, ensure_ascii=False))
    p = base / "judge_replay.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _replay_backend(base: Path, responses=None) -> ReplayBackend:
    return ReplayBackend.from_file(_write_replay(base, responses), model="replay-test", default_provider="replay")


# ------------------------------------------------------------------------------------------------
# Blindness / language names / dedupe
# ------------------------------------------------------------------------------------------------


def test_triplet_eval_lang_names_and_blind_prompts():
    for code, name in (("fr", "French"), ("de", "German"), ("pt", "Portuguese"), ("es", "Spanish"),
                       ("zh", "Chinese"), ("ja", "Japanese"), ("ru", "Russian"), ("en", "English")):
        assert evaluate.LANG_NAMES[code] == name
    src, tgt = "Alpha source one.", "H alpha un."
    user = evaluate.build_judge_user_prompt(src, tgt, "fr", "de")
    assert "Source language: French" in user and "Target language: German" in user
    assert "=== SOURCE (French, authoritative) ===" in user and "=== TARGET (German, evaluate against SOURCE) ===" in user
    assert src in user and tgt in user

    sub = build_blind_judge_input("fr", "de", src, tgt, kind="triplet_positive", occurrence_id="en:a1:fr>de:human>human:neg_char_typo|positive")
    prompt = sub["user_prompt"]
    assert prompt == evaluate.build_judge_user_prompt(src, tgt, "fr", "de")
    # no metadata tokens from the occurrence id / dataset labels in the prompt
    for forbidden in ("en:a1", "triplet", "human>human", "neg_char_typo", "positive", "char_typo", "gold", "record"):
        assert forbidden not in prompt
    assert sub["judge_key"] == evaluate.judge_input_key("fr", "de", src, tgt)
    assert sub["request_id"] == evaluate.judge_request_id(sub["judge_key"])
    # same input in different roles/kinds maps to the same key (dedupe by language + source + target)
    sub2 = build_blind_judge_input("fr", "de", src, tgt, kind="direct_human", occurrence_id="other")
    assert sub2["judge_key"] == sub["judge_key"] and sub2["request_id"] == sub["request_id"]
    # CJK-aware judge scoring: words count CJK characters individually (same as pipeline word_count)
    from synth_mqm.perturb import word_count

    zh = "边际成本是总成本随产量增加一个单位而发生的变化。"
    _, sc = evaluate.score_judge_errors([_err("major", "accuracy/mistranslation")], zh)
    assert sc["words"] == word_count(zh) and sc["words"] > len(zh.split())
    assert sc["penalty_total"] == 5.0


def test_prepare_triplet_evaluation_dedupe_and_auto_detect(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    assert is_triplet_dataset(d) is True
    # Hermetic auto-detection checks (no dependency on gitignored data/ artifacts):
    # (a) manifest.json with dataset_type == "triplets" only, (b) triplets.jsonl only,
    # (c) a non-triplet manifest/empty folder -> False.
    manifest_only = tmp_path / "manifest-only-triplets"
    manifest_only.mkdir()
    (manifest_only / "manifest.json").write_text(json.dumps({"dataset_type": "triplets"}), encoding="utf-8")
    assert is_triplet_dataset(manifest_only) is True
    triplets_only = tmp_path / "triplets-file-only"
    triplets_only.mkdir()
    (triplets_only / "triplets.jsonl").write_text("", encoding="utf-8")
    assert is_triplet_dataset(triplets_only) is True
    plain = tmp_path / "plain-dataset"
    plain.mkdir()
    (plain / "manifest.json").write_text(json.dumps({"dataset_type": "anchored"}), encoding="utf-8")
    assert is_triplet_dataset(plain) is False
    empty = tmp_path / "empty-dir"
    empty.mkdir()
    assert is_triplet_dataset(empty) is False
    data = load_triplet_dataset(d)
    prep = prepare_triplet_evaluation(data)
    meta = prep["inputs_meta"]
    assert len(prep["triplet_entries"]) == 8 and len(prep["direct_entries"]) == 4
    assert meta["triplet_positive_occurrences"] == 8 and meta["triplet_negative_occurrences"] == 8
    assert meta["direct_human_occurrences"] == 4 and meta["direct_better_occurrences"] == 4
    assert meta["total_occurrences"] == 24
    assert meta["unique_triplet_inputs"] == 14
    assert meta["unique_direct_inputs"] == 7
    assert meta["unique_shared_between_triplet_and_direct"] == 3
    assert meta["unique_judge_inputs"] == 18
    assert meta["duplicates_collapsed"] == 6
    assert meta["triplet_occurrences_collapsed_within"] == 2
    assert meta["direct_occurrences_collapsed_within"] == 1
    assert meta["direct_identical_text_pairs"] == 1
    assert meta["direct_identical_text_collapsed_inputs"] == 1
    assert meta["blind"] is True
    # every unique prompt has only the blind judge structure (language names + SOURCE/TARGET text)
    for u in prep["unique_inputs"].values():
        header = (f"Source language: {evaluate.LANG_NAMES[u['source_lang']]}\n"
                  f"Target language: {evaluate.LANG_NAMES[u['target_lang']]}\n\n=== SOURCE (")
        assert u["user_prompt"].startswith(header)
        assert "=== END SOURCE ===" in u["user_prompt"] and "=== END TARGET ===" in u["user_prompt"]
        for forbidden in ("triplet_id", "gold", "source_role", "positive_tier", "negative_op", "record_id"):
            assert forbidden not in u["user_prompt"]


# ------------------------------------------------------------------------------------------------
# Full replay evaluation: metrics, breakdowns, paired source-role comparison, human vs better
# ------------------------------------------------------------------------------------------------


def test_full_triplet_eval_replay_metrics(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval"
    backend = _replay_backend(tmp_path)
    summary = evaluate_triplet_dataset(d, backend, model="replay-test", reasoning_effort="low", concurrency=2, out_dir=out)

    # prompt / blindness / usage
    assert summary["judge_prompt_version"] == "judge-v1"
    assert summary["judge_system_prompt_sha256"] == hashlib.sha256(evaluate.build_judge_system_prompt().encode("utf-8")).hexdigest()
    assert summary["blind"] is True
    u = summary["usage"]
    assert u["requests"] == 18 and u["accepted"] == 18 and u["failed"] == 0 and u["cached_hits"] == 0
    assert u["cost_usd"] == 0.0 and u["cost_complete"] is True and u["live_requests"] == 18
    assert u["providers"] == ["replay"] and u["models"] == ["replay-test"]
    assert summary["inputs"]["total_occurrences"] == 24
    assert summary["inputs"]["unique_judge_inputs"] == 18
    assert summary["inputs"]["duplicates_collapsed"] == 6
    assert summary["failures"] == []
    assert summary["budget"]["stopped"] is False and summary["budget"]["unexecuted_keys"] == 0

    tr = summary["triplets"]
    assert tr["rows"] == 8 and tr["judged"] == 8 and tr["failed"] == 0
    o = tr["overall"]
    assert o["positive_wins"] == 7 and o["ties"] == 1 and o["positive_worse"] == 0
    assert o["positive_win_rate_pct"] == 87.5 and o["tie_pct"] == 12.5 and o["positive_worse_pct"] == 0.0
    assert o["mean_positive_penalty_total"] == 1.0 and o["median_positive_penalty_total"] == 0.5
    assert o["mean_negative_penalty_total"] == 7.5 and o["median_negative_penalty_total"] == 5.0
    assert o["mean_margin"] == 6.5 and o["median_margin"] == 5.0
    assert o["mean_positive_error_count"] == 0.5 and o["mean_negative_error_count"] == 1.0
    assert o["positive_flagged"] == 4 and o["positive_flagged_pct"] == 50.0
    assert o["negative_flagged"] == 8 and o["negative_detection_rate_pct"] == 100.0

    # breakdowns
    by_role = {r["source_role"]: r for r in tr["by_source_role"]}
    assert set(by_role) == {"anchor", "human", "better"}
    assert by_role["anchor"]["n"] == 3 and by_role["anchor"]["positive_wins"] == 2 and by_role["anchor"]["ties"] == 1
    assert by_role["anchor"]["positive_win_rate_pct"] == 66.67
    assert by_role["human"]["n"] == 3 and by_role["human"]["positive_wins"] == 3 and by_role["human"]["positive_win_rate_pct"] == 100.0
    assert by_role["human"]["mean_margin"] == 5.0
    assert by_role["better"]["n"] == 2 and by_role["better"]["positive_wins"] == 2 and by_role["better"]["mean_margin"] == 14.0
    by_tier = {r["positive_tier"]: r for r in tr["by_positive_tier"]}
    assert by_tier["human"]["n"] == 5 and by_tier["human"]["positive_wins"] == 4 and by_tier["human"]["ties"] == 1
    assert by_tier["human"]["positive_win_rate_pct"] == 80.0 and by_tier["human"]["mean_margin"] == round((5 + 24 + 4 + 5 + 0) / 5, 4)
    assert by_tier["better"]["n"] == 3 and by_tier["better"]["positive_wins"] == 3 and by_tier["better"]["positive_win_rate_pct"] == 100.0
    assert by_tier["better"]["mean_margin"] == round((5 + 4 + 5) / 3, 4)
    by_dir = {r["direction"]: r for r in tr["by_direction"]}
    assert by_dir["en->non_en"]["n"] == 3 and by_dir["non_en->en"]["n"] == 1 and by_dir["non_en->non_en"]["n"] == 4
    assert by_dir["non_en->non_en"]["positive_wins"] == 4 and by_dir["non_en->en"]["positive_wins"] == 1
    by_op = {r["negative_op"]: r for r in tr["by_negative_op"]}
    assert by_op["char_typo"]["n"] == 3 and by_op["word_drop"]["n"] == 3 and by_op["num_swap"]["n"] == 1 and by_op["punct_delete"]["n"] == 1
    assert by_op["char_typo"]["positive_wins"] == 3 and by_op["word_drop"]["positive_wins"] == 3
    by_src = {r["source_lang"]: r for r in tr["by_source_lang"]}
    assert by_src["fr"]["n"] == 4 and by_src["en"]["n"] == 3 and by_src["de"]["n"] == 1
    by_tgt = {r["target_lang"]: r for r in tr["by_target_lang"]}
    assert by_tgt["de"]["n"] == 5 and by_tgt["fr"]["n"] == 2 and by_tgt["en"]["n"] == 1
    rt = {(r["source_role"], r["positive_tier"]): r for r in tr["by_source_role_x_positive_tier"]}
    assert rt[("human", "human")]["n"] == 2 and rt[("better", "human")]["n"] == 1 and rt[("anchor", "human")]["n"] == 2
    assert rt[("human", "better")]["n"] == 1 and rt[("better", "better")]["n"] == 1 and rt[("anchor", "better")]["n"] == 1

    # paired source-role comparison (human source vs better source on the same target positive/negative)
    rc = tr["source_role_comparison"]
    ro = rc["overall"]
    assert ro["n_pairs"] == 2
    assert ro["human_source_win_rate_pct"] == 100.0 and ro["better_source_win_rate_pct"] == 100.0
    assert ro["both_win"] == 2 and ro["human_only_win"] == 0 and ro["better_only_win"] == 0 and ro["neither_win"] == 0
    assert ro["mean_margin_human_source"] == 5.0 and ro["mean_margin_better_source"] == 14.0
    assert ro["mean_margin_diff_better_minus_human"] == 9.0
    assert ro["better_margin_higher"] == 1 and ro["human_margin_higher"] == 1 and ro["equal_margin"] == 0
    assert list(rc["by_source_lang"]) == ["fr"]
    assert rc["by_source_lang"]["fr"]["n_pairs"] == 2 and rc["by_source_lang"]["fr"]["mean_margin_diff_better_minus_human"] == 9.0
    assert rc["excluded_anchor_rows"] == 3 and rc["unmatched_human_only_groups"] == 1 and rc["unmatched_better_only_groups"] == 0
    assert rc["unjudged_pair_groups"] == 0

    # direct human vs BETTER
    hv = summary["human_vs_better"]
    assert hv["rows"] == 4 and hv["judged"] == 4 and hv["failed"] == 0
    ho = hv["overall"]
    assert ho["mean_human_penalty_total"] == 3.0 and ho["mean_better_penalty_total"] == 1.5
    assert ho["mean_delta_better_minus_human"] == -1.5 and ho["median_delta_better_minus_human"] == -2.5
    assert ho["better_wins"] == 2 and ho["ties"] == 1 and ho["better_losses"] == 1 and ho["human_wins"] == 1
    assert ho["better_win_rate_pct"] == 50.0 and ho["tie_pct"] == 25.0 and ho["better_loss_pct"] == 25.0
    assert ho["mean_human_error_count"] == 1.0 and ho["mean_better_error_count"] == 0.5
    assert ho["human_flagged_pct"] == 100.0 and ho["better_flagged_pct"] == 50.0
    assert ho["identical_text_pairs"] == 1 and ho["identical_text_ties"] == 1
    assert ho["non_identical_pairs"] == 3 and ho["non_identical_ties"] == 0
    by_lang = {r["lang"]: r for r in hv["by_lang"]}
    assert set(by_lang) == {"fr", "de"}
    assert by_lang["fr"]["n"] == 2 and by_lang["fr"]["mean_human_penalty_total"] == 3.0 and by_lang["fr"]["mean_better_penalty_total"] == 2.5
    assert by_lang["fr"]["mean_delta_better_minus_human"] == -0.5 and by_lang["fr"]["better_wins"] == 1 and by_lang["fr"]["better_losses"] == 1
    assert by_lang["de"]["n"] == 2 and by_lang["de"]["mean_human_penalty_total"] == 3.0 and by_lang["de"]["mean_better_penalty_total"] == 0.5
    assert by_lang["de"]["mean_delta_better_minus_human"] == -2.5 and by_lang["de"]["better_wins"] == 1 and by_lang["de"]["ties"] == 1
    assert by_lang["de"]["identical_text_pairs"] == 1
    assert hv["identical_text_docs"] == ["en:a1:de"]

    # judge vs gold on perturbed negatives
    g = tr["gold_agreement"]
    go = g["overall"]
    assert go["n_gold_error"] == 8 and go["n_flagged"] == 8 and go["detection_rate_pct"] == 100.0
    assert go["mean_gold_penalty_total"] == 4.5 and go["mean_judge_penalty_total"] == 7.5
    assert go["spearman_penalty"] is not None
    assert go["severity_exact_agreement_pct"] == 75.0 and go["severity_within_one_level_pct"] == 100.0
    assert {r["negative_op"] for r in g["by_negative_op"]} == {"char_typo", "word_drop", "num_swap", "punct_delete"}
    assert {r["target_lang"] for r in g["by_target_lang"]} == {"de", "fr", "en"}
    assert sum(r["n_gold_error"] for r in g["by_target_lang"]) == 8

    # positive clean FPR
    fpr = tr["positive_clean_fpr"]
    assert fpr["n"] == 8 and fpr["flagged"] == 4 and fpr["flagged_pct"] == 50.0
    fpr_tier = {r["positive_tier"]: r for r in fpr["by_positive_tier"]}
    assert fpr_tier["human"]["n"] == 5 and fpr_tier["human"]["flagged"] == 3 and fpr_tier["human"]["flagged_pct"] == 60.0
    assert fpr_tier["better"]["n"] == 3 and fpr_tier["better"]["flagged"] == 1 and fpr_tier["better"]["flagged_pct"] == 33.33

    # artifacts
    for name in ("summary.json", "usage.json", "summary_tables.md", "results/triplets.jsonl", "results/direct_human_vs_better.jsonl"):
        assert (out / name).exists(), name
    trip_rows = [json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8")]
    direct_rows = [json.loads(line) for line in (out / "results" / "direct_human_vs_better.jsonl").open(encoding="utf-8")]
    assert len(trip_rows) == 8 and len(direct_rows) == 4
    by_tid = {r["triplet_id"]: r for r in trip_rows}
    assert by_tid["t1"]["outcome"] == "positive_win" and by_tid["t1"]["margin"] == 5.0
    assert by_tid["t1b"]["margin"] == 24.0
    assert by_tid["t6"]["outcome"] == "tie" and by_tid["t6"]["margin"] == 0.0
    assert by_tid["t5"]["negative_judge_score"]["penalty_total"] == 5.0 and by_tid["t5"]["gold_penalty_total"] == 1.0
    assert by_tid["t1"]["positive_provenance"]["provider"] == "replay"
    assert all(r["judged"] for r in direct_rows)
    a1de = next(r for r in direct_rows if r["anchor_id"] == "en:a1" and r["lang"] == "de")
    assert a1de["same_text"] is True and a1de["same_judge_key"] is True and a1de["outcome"] == "tie"
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    for heading in ("## Triplet evaluation", "### By source role", "## Source-role comparison", "## Direct human vs BETTER", "## Judge vs construction gold"):
        assert heading in md
    summary_md = triplet_summary_to_markdown(summary)
    assert md == summary_md
    usage_doc = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert usage_doc["usage"]["requests"] == 18 and usage_doc["inputs"]["unique_judge_inputs"] == 18


# ------------------------------------------------------------------------------------------------
# Failure handling / budget guard / cost accounting
# ------------------------------------------------------------------------------------------------


class _AlwaysFailBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self):
        self.calls = 0

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None, max_semantic_retries=None, max_output_tokens=None):
        self.calls += 1
        raise LLMError("simulated judge failure (context length exceeded)")


def test_failure_handling_stops_after_consecutive_failures_and_records_everything(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval_fail"
    backend = _AlwaysFailBackend()
    summary = evaluate_triplet_dataset(
        d, backend, model="fake-model", concurrency=1, out_dir=out, max_attempts=1,
        max_cost_usd=2.0, max_consecutive_failures=1,
    )
    assert backend.calls == 1  # stopped submitting after consecutive failures
    u = summary["usage"]
    assert u["requests"] == 18 and u["accepted"] == 0 and u["failed"] == 18
    assert len(summary["failures"]) == 18
    assert summary["budget"]["stopped"] is True
    assert "consecutive failed judge calls" in summary["budget"]["stopped_reason"]
    assert summary["budget"]["executed_keys"] == 1 and summary["budget"]["unexecuted_keys"] == 17
    assert any("simulated judge failure" in str(f["error"]) for f in summary["failures"])
    assert sum(1 for f in summary["failures"] if "not executed" in str(f["error"])) == 17
    # nothing silently dropped: every triplet/direct row exists, marked failed with a failure reason
    tr = summary["triplets"]
    assert tr["rows"] == 8 and tr["judged"] == 0 and tr["failed"] == 8
    assert tr["overall"]["positive_win_rate_pct"] is None
    hv = summary["human_vs_better"]
    assert hv["rows"] == 4 and hv["judged"] == 0 and hv["failed"] == 4
    trip_rows = [json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8")]
    assert len(trip_rows) == 8 and all(not r["judged"] and (r["positive_failure"] or r["negative_failure"]) for r in trip_rows)
    direct_rows = [json.loads(line) for line in (out / "results" / "direct_human_vs_better.jsonl").open(encoding="utf-8")]
    assert len(direct_rows) == 4 and all(not r["judged"] and (r["human_failure"] or r["better_failure"]) for r in direct_rows)
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "**Failures: 18**" in md
    ledger = [json.loads(line) for line in (out / "judge_calls.jsonl").open(encoding="utf-8") if line.strip()]
    assert len(ledger) == 1 and ledger[0]["status"] == "failed"
    assert summary["cumulative_usage"]["billed_calls"] == 1


class _SingleFailureReplayBackend:
    """Replay backend that fails one specific judge input with a validation-style error."""

    name = "replay"
    model = "replay-test"

    def __init__(self, responses: dict[str, dict], fail_rid: str):
        self.inner = ReplayBackend(responses, model="replay-test", default_provider="replay")
        self.fail_rid = fail_rid

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None, max_semantic_retries=None, max_output_tokens=None):
        if request_id == self.fail_rid:
            raise LLMError("simulated single judge failure")
        return self.inner.complete_json(request_id, system, user, schema_name=schema_name, schema=schema,
                                        validator=validator, max_output_tokens=max_output_tokens)


def test_single_failed_judge_input_not_silently_dropped(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval_one_fail"
    responses = {_rid(sl, tl, src, tgt): {"errors": errs} for (sl, tl, src, tgt), errs in JUDGE_RESPONSES.items()}
    fail_rid = _rid("fr", "de", T_FR_H1, T_DE_H1)  # positive target used by t1 (human source) and t2 (human source)
    backend = _SingleFailureReplayBackend(responses, fail_rid)
    summary = evaluate_triplet_dataset(d, backend, model="replay-test", concurrency=2, out_dir=out, max_attempts=1)
    u = summary["usage"]
    assert u["requests"] == 18 and u["accepted"] == 17 and u["failed"] == 1
    assert len(summary["failures"]) == 1 and "simulated single judge failure" in summary["failures"][0]["error"]
    assert summary["failures"][0]["kind"] == "triplet_positive"
    assert summary["budget"]["stopped"] is False
    # t1 and t2 lose their shared positive call -> unjudged; all other triplets remain judged
    tr = summary["triplets"]
    assert tr["rows"] == 8 and tr["judged"] == 6 and tr["failed"] == 2
    by_tid = {r["triplet_id"]: r for r in (json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8"))}
    assert by_tid["t1"]["judged"] is False and "simulated single judge failure" in by_tid["t1"]["positive_failure"]
    assert by_tid["t2"]["judged"] is False and by_tid["t1b"]["judged"] is True and by_tid["t3"]["judged"] is True
    # direct human-vs-better: none of its inputs share that key -> all judged
    hv = summary["human_vs_better"]
    assert hv["rows"] == 4 and hv["judged"] == 4 and hv["failed"] == 0


class _CostBackend:
    """Fake openai-like backend returning empty errors with a fixed billed cost per call."""

    name = "openai"
    model = "gpt-6-luna"

    def __init__(self, cost_usd: float = 1.0):
        self.cost_usd = cost_usd
        self.calls = 0

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None, max_semantic_retries=None, max_output_tokens=None):
        self.calls += 1
        usage = {"input_tokens": 1000, "output_tokens": 10, "total_tokens": 1010, "cached_input_tokens": 0,
                 "cache_write_tokens": 990, "reasoning_tokens": 0}
        return ChatResponse(request_id=request_id, text='{"errors": []}', parsed={"errors": []}, model="gpt-6-luna",
                            usage=usage, cost_usd=self.cost_usd, cached=False, attempts=1, latency_sec=0.0, provider="openai")


def test_cost_accounting_ledger_and_budget_stop(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval_cost"
    backend = _CostBackend(cost_usd=1.0)
    summary = evaluate_triplet_dataset(
        d, backend, model="gpt-6-luna", concurrency=1, out_dir=out, max_attempts=1,
        max_cost_usd=0.5, max_consecutive_failures=None,
    )
    assert backend.calls == 1
    u = summary["usage"]
    assert u["requests"] == 18 and u["accepted"] == 1 and u["failed"] == 17
    assert u["input_tokens"] == 1000 and u["output_tokens"] == 10 and u["total_tokens"] == 1010
    assert u["cost_usd"] == 1.0 and u["cost_complete"] is True and u["cached_hits"] == 0
    b = summary["budget"]
    assert b["stopped"] is True and "exceeded cap" in b["stopped_reason"]
    assert b["live_cost_usd"] == 1.0 and b["executed_keys"] == 1 and b["unexecuted_keys"] == 17
    ledger = [json.loads(line) for line in (out / "judge_calls.jsonl").open(encoding="utf-8") if line.strip()]
    assert len(ledger) == 1 and ledger[0]["status"] == "accepted" and ledger[0]["cost_usd"] == 1.0
    assert ledger[0]["usage"]["total_tokens"] == 1010
    assert summary["cumulative_usage"]["billed_calls"] == 1 and summary["cumulative_usage"]["cost_usd"] == 1.0
    assert summary["triplets"]["judged"] == 0  # the single accepted call is t1 positive; t1 negative was not executed
    assert sum(1 for f in summary["failures"] if f.get("stopped")) == 17


# ------------------------------------------------------------------------------------------------
# Pure metric unit tests + CLI/dataset guard
# ------------------------------------------------------------------------------------------------


def _trip_row(margin: float, outcome: str, role: str = "human", tier: str = "human") -> dict:
    pos, neg = 5.0, 5.0 + margin
    return {"judged": True, "positive_penalty_total": pos, "negative_penalty_total": neg, "margin": margin,
            "outcome": outcome, "positive_error_count": 1 if pos else 0, "negative_error_count": 1,
            "positive_flagged": pos > 0, "negative_flagged": True,
            "anchor_id": "a", "source_lang": "fr", "target_lang": "de", "positive_tier": tier, "negative_record_id": "n",
            "source_role": role}


def test_summary_metrics_handle_ties_losses_and_empty():
    rows = [
        _trip_row(5.0, "positive_win", "human", "human"),
        _trip_row(-5.0, "positive_worse", "human", "human"),
        _trip_row(0.0, "tie", "human", "human"),
    ]
    s = summarize_triplet_rows(rows)
    assert s["positive_wins"] == 1 and s["positive_worse"] == 1 and s["ties"] == 1
    assert s["positive_win_rate_pct"] == 33.33 and s["positive_worse_pct"] == 33.33 and s["tie_pct"] == 33.33
    assert s["mean_margin"] == 0.0 and s["mean_positive_penalty_total"] == 5.0
    assert s["mean_negative_penalty_total"] == 5.0
    empty = summarize_triplet_rows([{"judged": False}])
    assert empty["n"] == 1 and empty["judged"] == 0 and empty["positive_win_rate_pct"] is None
    d = summarize_direct_rows([{"judged": False}])
    assert d["n"] == 1 and d["judged"] == 0 and d["better_win_rate_pct"] is None


def test_source_role_comparison_empty_and_unmatched():
    rc = source_role_comparison([
        {**_trip_row(5.0, "positive_win", "human"), "negative_record_id": "n1"},
        {**_trip_row(3.0, "positive_win", "better"), "negative_record_id": "n2"},
    ])
    assert rc["overall"]["n_pairs"] == 0 and rc["unmatched_human_only_groups"] == 1 and rc["unmatched_better_only_groups"] == 1
    assert rc["overall"]["mean_margin_human_source"] is None
    rc2 = source_role_comparison([
        {**_trip_row(5.0, "positive_win", "human"), "negative_record_id": "n1"},
        {**_trip_row(10.0, "positive_win", "better"), "negative_record_id": "n1"},
    ])
    assert rc2["overall"]["n_pairs"] == 1 and rc2["overall"]["mean_margin_diff_better_minus_human"] == 5.0
    assert rc2["overall"]["better_margin_higher"] == 1 and rc2["overall"]["human_margin_higher"] == 0
    assert rc2["by_source_lang"]["fr"]["n_pairs"] == 1


def test_evaluate_datasets_rejects_triplet_dataset(tmp_path, monkeypatch):
    d = _make_tiny_dataset(tmp_path)
    sys.path.insert(0, str(REPO / "scripts"))
    import evaluate_datasets as ed

    with pytest.raises(SystemExit) as exc:
        ed.main(["--datasets", str(d), "--backend", "replay", "--replay-file", "nonexistent.jsonl"])
    assert exc.value.code == 2


def test_judged_pairs_export_dedupe_fields_and_cli(tmp_path, capsys):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval"
    backend = _replay_backend(tmp_path)
    evaluate_triplet_dataset(d, backend, model="replay-test", concurrency=2, out_dir=out)

    rows, stats = build_judged_pairs(d, out)
    assert stats["total_occurrences"] == 24
    assert stats["triplet_positive_occurrences"] == 8 and stats["triplet_negative_occurrences"] == 8
    assert stats["direct_human_occurrences"] == 4 and stats["direct_better_occurrences"] == 4
    assert stats["unique_judged_pairs"] == 18
    assert stats["duplicates_collapsed"] == 6
    assert stats["triplet_usages"] == 16 and stats["direct_usages"] == 8
    assert stats["multi_usage_pairs"] == 6 and stats["max_usages_per_pair"] == 2
    assert stats["judge_prompt_version"] == "judge-v1"
    assert stats["judge_system_prompt_sha256"] == hashlib.sha256(evaluate.build_judge_system_prompt().encode("utf-8")).hexdigest()

    # rows sorted by judge_key; all evaluation judge keys present exactly once
    keys = [r["judge_key"] for r in rows]
    assert keys == sorted(keys) and len(set(keys)) == 18
    trip_results = [json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8")]
    direct_results = [json.loads(line) for line in (out / "results" / "direct_human_vs_better.jsonl").open(encoding="utf-8")]
    eval_keys = {k for r in trip_results for k in (r["positive_judge_key"], r["negative_judge_key"])}
    eval_keys |= {k for r in direct_results for k in (r["human_judge_key"], r["better_judge_key"])}
    assert set(keys) == eval_keys
    by_key = {r["judge_key"]: r for r in rows}
    assert sum(len(r["usages"]) for r in rows) == 24
    required = {"judge_key", "judge_prompt_version", "schema_version", "source_lang", "target_lang", "source_text",
                "target_text", "source_record_ids", "candidate_record_ids", "usages", "judge_score", "judge_errors",
                "judge_provenance"}
    for r in rows:
        assert required <= set(r)
        assert r["judge_prompt_version"] == "judge-v1" and r["schema_version"] == "1.0"
        assert r["source_lang"] != r["target_lang"]  # direct/triplet inputs never have s == t
        assert r["source_record_ids"] == sorted(set(r["source_record_ids"]))
        assert r["candidate_record_ids"] == sorted(set(r["candidate_record_ids"]))
        assert isinstance(r["judge_score"], dict) and isinstance(r["judge_errors"], list)
        for e in r["judge_errors"]:
            assert {"type", "severity", "weight", "span_text", "note"} <= set(e)
        prov = r["judge_provenance"]
        assert {"request_id", "provider", "model", "cached", "attempts", "cost_usd", "usage"} <= set(prov)
        assert prov["provider"] == "replay" and prov["model"] == "replay-test"
        assert "user_prompt" not in r and "prompt" not in prov

    # triplet positive target shared by t1 (human tier) and t2 (better tier; identical text in the tiny fixture)
    k_t12 = evaluate.judge_input_key("fr", "de", T_FR_H1, T_DE_H1)
    r_t12 = by_key[k_t12]
    assert r_t12["usages"] == [{"triplet_id": "t1", "side": "positive"}, {"triplet_id": "t2", "side": "positive"}]
    assert r_t12["source_record_ids"] == ["en:a1:fr:human"]
    assert r_t12["candidate_record_ids"] == ["en:a1:de:better", "en:a1:de:human"]
    assert r_t12["judge_score"]["penalty_total"] == 0.0 and r_t12["judge_errors"] == []
    assert r_t12["judge_provenance"]["request_id"] == _rid("fr", "de", T_FR_H1, T_DE_H1)
    assert r_t12["judge_provenance"]["cached"] is False

    # identical-text direct pair: human and better collapse to one judged pair with both usages/record ids
    k_a1de = evaluate.judge_input_key("en", "de", T_EN1, T_DE_H1)
    r_a1de = by_key[k_a1de]
    assert r_a1de["usages"] == [{"direct_anchor_id": "en:a1", "target_lang": "de", "tier": "better"},
                                {"direct_anchor_id": "en:a1", "target_lang": "de", "tier": "human"}]
    assert r_a1de["source_record_ids"] == ["en:a1:en:human"]
    assert r_a1de["candidate_record_ids"] == ["en:a1:de:better", "en:a1:de:human"]
    assert r_a1de["judge_score"]["penalty_total"] == 1.0 and len(r_a1de["judge_errors"]) == 1
    assert r_a1de["judge_errors"][0]["severity"] == "minor" and r_a1de["judge_errors"][0]["weight"] == 1.0

    # triplet positive shared with a direct human/better input (t3 positive == direct a2/de better)
    k_t3 = evaluate.judge_input_key("en", "de", T_EN2, T_DE_B2)
    r_t3 = by_key[k_t3]
    assert r_t3["usages"] == [{"direct_anchor_id": "en:a2", "target_lang": "de", "tier": "better"},
                              {"triplet_id": "t3", "side": "positive"}]
    assert r_t3["source_record_ids"] == ["en:a2:en:human"]
    assert r_t3["candidate_record_ids"] == ["en:a2:de:better"]
    assert r_t3["judge_score"]["penalty_total"] == 0.0

    # deterministic writer: LF newlines, sorted, byte-identical across runs
    p1 = tmp_path / "judged1.jsonl"
    p2 = tmp_path / "judged2.jsonl"
    write_judged_pairs(rows, p1)
    rows2, _ = build_judged_pairs(d, out)
    write_judged_pairs(rows2, p2)
    b1, b2 = p1.read_bytes(), p2.read_bytes()
    assert b1 == b2 and b"\r\n" not in b1
    parsed = [json.loads(line) for line in b1.decode("utf-8").splitlines()]
    assert [r["judge_key"] for r in parsed] == sorted(r["judge_key"] for r in parsed)
    assert len(parsed) == 18

    # CLI end-to-end
    sys.path.insert(0, str(REPO / "scripts"))
    import export_judged_pairs as ejp

    cli_out = tmp_path / "cli_judged.jsonl"
    rc = ejp.main(["--dataset", str(d), "--evaluation", str(out), "--out", str(cli_out)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "18 unique judged pairs from 24 occurrences" in stdout
    assert cli_out.read_bytes() == b1


def test_judged_pairs_rejects_stale_or_unjudged_evaluation(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval"
    evaluate_triplet_dataset(d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out)

    # (a) evaluation judge key not matching dataset texts (stale/mismatched evaluation)
    stale = tmp_path / "eval_stale"
    shutil.copytree(out, stale)
    trips = [json.loads(line) for line in (stale / "results" / "triplets.jsonl").open(encoding="utf-8")]
    trips[0]["positive_judge_key"] = "0" * 64
    with (stale / "results" / "triplets.jsonl").open("w", encoding="utf-8") as fh:
        for r in trips:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with pytest.raises(ValueError, match="does not match dataset texts"):
        build_judged_pairs(d, stale)

    # (b) unjudged occurrence (failure) must raise, never be silently dropped
    failed = tmp_path / "eval_failed"
    shutil.copytree(out, failed)
    trips = [json.loads(line) for line in (failed / "results" / "triplets.jsonl").open(encoding="utf-8")]
    trips[0]["judged"] = False
    trips[0]["positive_judge_score"] = None
    trips[0]["positive_failure"] = "simulated judge failure"
    with (failed / "results" / "triplets.jsonl").open("w", encoding="utf-8") as fh:
        for r in trips:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with pytest.raises(ValueError, match="was not judged successfully"):
        build_judged_pairs(d, failed)

    # (c) changed dataset target text -> evaluation stale, target record check / key mismatch raises
    d2 = _make_tiny_dataset(tmp_path / "changed")
    # _make_tiny_dataset creates <base>/tiny-triplets; overwrite one direct human candidate text consistently
    cands = [json.loads(line) for line in (d2 / "candidates.jsonl").open(encoding="utf-8")]
    h = next(r for r in cands if r["record_id"] == "en:a1:fr:human")
    h["candidate_text"] = h["candidate_text"] + " CHANGED"
    with (d2 / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in cands:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with pytest.raises(ValueError, match="does not match"):
        build_judged_pairs(d2, out)


def test_evaluate_triplets_cli_replay_end_to_end(tmp_path, capsys):
    d = _make_tiny_dataset(tmp_path)
    fixture = _write_replay(tmp_path)
    out = tmp_path / "cli_eval"
    sys.path.insert(0, str(REPO / "scripts"))
    import evaluate_triplets as cli_mod

    rc = cli_mod.main([
        "--dataset", str(d), "--backend", "replay", "--replay-file", str(fixture),
        "--model", "replay-test", "--concurrency", "2", "--out-dir", str(out),
        "--data-dir", str(tmp_path / "data"),
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "[done] occurrences=24 unique_inputs=18" in stdout
    assert "[triplets] rows=8 judged=8 failed=0 positive_wins=7 ties=1 worse=0" in stdout
    assert "[human_vs_better] docs=4 judged=4 failed=0" in stdout
    assert (out / "summary_tables.md").exists() and (out / "summary.json").exists()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["dataset"] == "tiny-triplets" and summary["usage"]["cost_usd"] == 0.0
    assert summary["usage"]["cost_complete"] is True


# ------------------------------------------------------------------------------------------------
# Evaluation subset sampling (config resolution, stratified selection, sampled replay, partial pairs)
# ------------------------------------------------------------------------------------------------


def test_resolve_evaluation_config_precedence_and_validation(tmp_path):
    # defaults (evaluate all)
    d = resolve_evaluation_config(None)
    assert d == {**DEFAULT_EVALUATION_CONFIG, "stratify_by": list(DEFAULT_EVALUATION_CONFIG["stratify_by"])}
    assert d["sample_triplets"] is None and d["sample_direct_pairs"] is None and d["sample_seed"] == 13

    # manifest config.evaluation supplies defaults
    manifest = {"config": {"evaluation": {
        "sample_triplets": 5, "sample_direct_pairs": 3, "sample_seed": 7,
        "stratify_by": ["source_role", "negative_complexity"],
    }}}
    cfg_m = resolve_evaluation_config(manifest)
    assert cfg_m == {"sample_triplets": 5, "sample_direct_pairs": 3, "sample_seed": 7,
                     "stratify_by": ["source_role", "negative_complexity"]}

    # config file evaluation block overrides manifest; partial file block keeps manifest values for missing keys
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps({"name": "x", "evaluation": {
        "sample_triplets": 2, "sample_seed": 9, "stratify_by": [],
    }}), encoding="utf-8")
    cfg_f = resolve_evaluation_config(manifest, config_path=cfg_file)
    assert cfg_f["sample_triplets"] == 2 and cfg_f["sample_direct_pairs"] == 3
    assert cfg_f["sample_seed"] == 9 and cfg_f["stratify_by"] == []
    no_eval_file = tmp_path / "no_eval.json"
    no_eval_file.write_text(json.dumps({"name": "x", "evaluation": None}), encoding="utf-8")
    assert resolve_evaluation_config(manifest, config_path=no_eval_file)["sample_triplets"] == 5

    # CLI overrides config file (0 / negative sample sizes mean all; --no-stratify disables strata)
    cfg_o = resolve_evaluation_config(
        manifest, config_path=cfg_file, sample_triplets=0, sample_direct_pairs=-1, sample_seed=11, no_stratify=True,
    )
    assert cfg_o == {"sample_triplets": None, "sample_direct_pairs": None, "sample_seed": 11, "stratify_by": []}
    assert resolve_evaluation_config(manifest, sample_triplets=4)["sample_triplets"] == 4

    # normalize + error cases
    assert normalize_evaluation_config({"sample_triplets": -5, "sample_direct_pairs": 0})["sample_triplets"] is None
    assert normalize_evaluation_config({"sample_triplets": 3})["sample_triplets"] == 3
    with pytest.raises(ValueError, match="config file not found"):
        resolve_evaluation_config(None, config_path=tmp_path / "missing.json")
    for raw, pat in (
        ({"evaluation": []}, "evaluation config must be a JSON object"),
        ({"evaluation": {"bogus": 1}}, "unknown evaluation config key"),
        ({"evaluation": {"sample_triplets": "3"}}, "sample_triplets must be null or an integer"),
        ({"evaluation": {"sample_triplets": True}}, "sample_triplets must be null or an integer"),
        ({"evaluation": {"sample_direct_pairs": 1.5}}, "sample_direct_pairs must be null or an integer"),
        ({"evaluation": {"sample_seed": "x"}}, "sample_seed must be an integer"),
        ({"evaluation": {"stratify_by": "source_role"}}, "stratify_by must be a list"),
        ({"evaluation": {"stratify_by": ["source_role", "source_role"]}}, "stratify_by contains duplicates"),
        ({"evaluation": {"stratify_by": ["nope"]}}, "stratify_by unknown key"),
    ):
        bad = tmp_path / f"bad-{len(list(tmp_path.glob('bad-*.json')))}.json"
        bad.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            resolve_evaluation_config(None, config_path=bad)
    with pytest.raises(ValueError, match="unknown evaluation config key"):
        resolve_evaluation_config({"config": {"evaluation": {"nope": 1}}})
    with pytest.raises(ValueError, match="sample_triplets must be null or an integer"):
        resolve_evaluation_config(None, sample_triplets="x")  # type: ignore[arg-type]


def test_select_stratified_determinism_coverage_and_no_strata():
    items = []
    for role in ("human", "better", "anchor"):
        for cx in ("single", "multi"):
            for i in range(20):
                items.append({"id": f"{role}:{cx}:{i:02d}", "source_role": role, "negative_complexity": cx})
    def getter(it, k):
        return _triplet_stratum_value(it, k)

    def id_fn(it):
        return it["id"]
    idx1, meta1 = select_stratified(items, sample_n=18, seed=13, strata_keys=["source_role", "negative_complexity"],
                                    getter=getter, id_fn=id_fn, collection="triplets")
    idx2, meta2 = select_stratified(items, sample_n=18, seed=13, strata_keys=["source_role", "negative_complexity"],
                                    getter=getter, id_fn=id_fn, collection="triplets")
    assert idx1 == idx2 and meta1 == meta2
    assert idx1 == sorted(idx1) and len(idx1) == 18 and len(set(idx1)) == 18
    assert meta1["total"] == 120 and meta1["selected"] == 18 and meta1["excluded"] == 102
    assert meta1["subset"] is True and meta1["all_selected"] is False and meta1["seed"] == 13
    assert meta1["stratum_count"] == 6 and meta1["stratify_by"] == ["source_role", "negative_complexity"]
    assert sum(v["total"] for v in meta1["strata"].values()) == 120
    assert sum(v["selected"] for v in meta1["strata"].values()) == 18
    sel_counts = [v["selected"] for v in meta1["strata"].values()]
    assert max(sel_counts) - min(sel_counts) <= 1  # round-robin across strata
    assert meta1["selected_ids"] == [items[i]["id"] for i in idx1]
    # different seed -> different subset (deterministic per seed)
    idx3, meta3 = select_stratified(items, sample_n=18, seed=14, strata_keys=["source_role", "negative_complexity"],
                                    getter=getter, id_fn=id_fn, collection="triplets")
    assert meta3["seed"] == 14 and set(meta3["selected_ids"]) != set(meta1["selected_ids"])
    # selection depends on ids, not on input order: reversing input picks the same ids
    rev = list(reversed(items))
    idx_rev, meta_rev = select_stratified(rev, sample_n=18, seed=13, strata_keys=["source_role", "negative_complexity"],
                                          getter=getter, id_fn=id_fn, collection="triplets")
    assert set(meta_rev["selected_ids"]) == set(meta1["selected_ids"])
    assert [rev[i]["id"] for i in idx_rev] == meta_rev["selected_ids"]
    # empty stratify_by -> single "all" stratum, seeded shuffle
    idx_ns, meta_ns = select_stratified(items, sample_n=10, seed=13, strata_keys=[],
                                        getter=getter, id_fn=id_fn, collection="triplets")
    assert meta_ns["stratify_by"] == [] and meta_ns["stratum_count"] == 1 and list(meta_ns["strata"]) == ["all"]
    assert meta_ns["strata"]["all"] == {"total": 120, "selected": 10}
    assert len(idx_ns) == 10
    # None / larger than total -> all selected
    idx_all, meta_all = select_stratified(items, sample_n=None, seed=13, strata_keys=["source_role"],
                                          getter=getter, id_fn=id_fn, collection="triplets")
    assert idx_all == list(range(120)) and meta_all["selected"] == 120 and meta_all["excluded"] == 0
    assert meta_all["subset"] is False and meta_all["all_selected"] is True
    assert len(meta_all["selected_ids"]) == 120
    idx_big, meta_big = select_stratified(items, sample_n=999, seed=13, strata_keys=[],
                                          getter=getter, id_fn=id_fn, collection="triplets")
    assert idx_big == list(range(120)) and meta_big["excluded"] == 0
    assert meta_big["configured_sample"] == 999 and meta_big["requested_more_than_total"] is True
    # direct doc strata key mapping: target_lang -> lang, anchor_id -> anchor_id
    spec = {"anchor_id": "en:a1", "lang": "fr"}
    assert _direct_stratum_value(spec, "target_lang") == "fr"
    assert _direct_stratum_value(spec, "anchor_id") == "en:a1"
    assert _direct_stratum_value(spec, "source_lang") == "en" and _direct_stratum_value(spec, "direction") == "en->non_en"
    assert _direct_stratum_value(spec, "negative_complexity") == "n/a"


def _sampled_replay_eval(d: Path, out: Path, backend: ReplayBackend, **kwargs) -> dict:
    params = dict(model="replay-test", reasoning_effort="low", concurrency=2, out_dir=out)
    params.update(kwargs)
    return evaluate_triplet_dataset(d, backend, **params)


def test_sampled_triplet_eval_replay_metadata_and_partial_judged_pairs(tmp_path, capsys):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval_sampled"
    backend = _replay_backend(tmp_path)
    summary = _sampled_replay_eval(d, out, backend, sample_triplets=4, sample_direct_pairs=2, sample_seed=13)

    es = summary["evaluation_sampling"]
    assert es["config"] == {"sample_triplets": 4, "sample_direct_pairs": 2, "sample_seed": 13,
                            "stratify_by": ["source_role", "positive_tier", "negative_complexity", "target_lang"]}
    et, ed = es["triplets"], es["direct_pairs"]
    assert et["total"] == 8 and et["selected"] == 4 and et["excluded"] == 4 and et["subset"] is True
    assert ed["total"] == 4 and ed["selected"] == 2 and ed["excluded"] == 2 and ed["subset"] is True
    assert es["subset"] is True and es["total_triplets_available"] == 8 and es["excluded_triplets"] == 4
    assert es["total_direct_docs_available"] == 4 and es["excluded_direct_docs"] == 2
    assert len(et["selected_ids"]) == 4 and len(set(et["selected_ids"])) == 4
    assert len(ed["selected_ids"]) == 2 and len(set(ed["selected_ids"])) == 2
    assert all("=" in label and "negative_complexity=" in label for label in et["strata"])
    # total/excluded reflected in inputs metadata
    inp = summary["inputs"]
    assert inp["triplets"] == 4 and inp["direct_docs"] == 2
    assert inp["total_occurrences"] == 2 * 4 + 2 * 2 == 12
    assert inp["unique_judge_inputs"] <= 12
    assert inp["excluded_triplets"] == 4 and inp["excluded_direct_docs"] == 2
    assert inp["total_triplets_available"] == 8 and inp["total_direct_docs_available"] == 4
    assert inp["evaluation_sampling"] == es
    # only sampled inputs were judged (far fewer than the full 18 unique judge inputs)
    assert summary["failures"] == []
    assert summary["usage"]["requests"] == inp["unique_judge_inputs"] < 18
    assert summary["usage"]["accepted"] == inp["unique_judge_inputs"]
    assert summary["triplets"]["rows"] == 4 and summary["triplets"]["judged"] == 4
    assert summary["triplets"]["by_negative_complexity"] and summary["triplets"]["by_negative_complexity"][0]["negative_complexity"] == "single"
    assert summary["human_vs_better"]["rows"] == 2 and summary["human_vs_better"]["judged"] == 2
    # result rows only cover sampled ids and embed sampling total/selected/excluded metadata
    trip_results = [json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8")]
    direct_results = [json.loads(line) for line in (out / "results" / "direct_human_vs_better.jsonl").open(encoding="utf-8")]
    assert {r["triplet_id"] for r in trip_results} == set(et["selected_ids"])
    assert {f"{r['anchor_id']}:{r['lang']}" for r in direct_results} == set(ed["selected_ids"])
    for r in trip_results:
        assert r["evaluation_sampling"]["collection"] == "triplets"
        assert (r["evaluation_sampling"]["total"], r["evaluation_sampling"]["selected"], r["evaluation_sampling"]["excluded"]) == (8, 4, 4)
        assert r["evaluation_sampling"]["subset"] is True
    for r in direct_results:
        assert r["evaluation_sampling"]["collection"] == "direct_pairs"
        assert (r["evaluation_sampling"]["total"], r["evaluation_sampling"]["selected"], r["evaluation_sampling"]["excluded"]) == (4, 2, 2)
    # summary/usage/tables all record sampling metadata + total/excluded counts
    summary_disk = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    usage_disk = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert summary_disk["evaluation_sampling"] == es and usage_disk["evaluation_sampling"] == es
    assert usage_disk["inputs"]["evaluation_sampling"] == es
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "## Evaluation sampling (seeded stratified subset)" in md
    assert "4/8 selected (4 excluded)" in md and "2/4 selected (2 excluded)" in md
    assert "### By negative complexity" in md
    assert triplet_summary_to_markdown(summary_disk) == md

    # deterministic selection across identical reruns
    out_b = tmp_path / "eval_sampled_b"
    summary_b = _sampled_replay_eval(d, out_b, _replay_backend(tmp_path), sample_triplets=4,
                                     sample_direct_pairs=2, sample_seed=13)
    assert summary_b["evaluation_sampling"]["triplets"]["selected_ids"] == et["selected_ids"]
    assert summary_b["evaluation_sampling"]["direct_pairs"]["selected_ids"] == ed["selected_ids"]

    # partial judged pairs export: only sampled occurrences, stats include totals/excluded/partial
    rows, stats = build_judged_pairs(d, out)
    assert stats["partial"] is True
    assert stats["dataset_triplets_total"] == 8 and stats["triplets"] == 4 and stats["excluded_dataset_triplets"] == 4
    assert stats["dataset_direct_docs_total"] == 4 and stats["direct_docs"] == 2 and stats["excluded_dataset_direct_docs"] == 2
    assert stats["total_occurrences"] == 12
    assert stats["unique_judged_pairs"] == summary["inputs"]["unique_judge_inputs"]
    assert stats["duplicates_collapsed"] == 12 - stats["unique_judged_pairs"]
    assert stats["evaluation_sampling"]["subset"] is True
    assert stats["evaluation_sampling"]["triplets_total"] == 8 and stats["evaluation_sampling"]["direct_docs_total"] == 4
    used_trip_ids = {u["triplet_id"] for r in rows for u in r["usages"] if "triplet_id" in u}
    used_direct = {f"{u['direct_anchor_id']}:{u['target_lang']}" for r in rows for u in r["usages"] if "direct_anchor_id" in u}
    assert used_trip_ids == set(et["selected_ids"]) and used_direct == set(ed["selected_ids"])
    assert sum(len(r["usages"]) for r in rows) == 12
    trip_keys = {k for r in trip_results for k in (r["positive_judge_key"], r["negative_judge_key"])}
    direct_keys = {k for r in direct_results for k in (r["human_judge_key"], r["better_judge_key"])}
    assert {r["judge_key"] for r in rows} == trip_keys | direct_keys
    # CLI succeeds on partial results and reports partial counts
    sys.path.insert(0, str(REPO / "scripts"))
    import export_judged_pairs as ejp
    cli_out = tmp_path / "partial_cli.jsonl"
    rc = ejp.main(["--dataset", str(d), "--evaluation", str(out), "--out", str(cli_out)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert f"{stats['unique_judged_pairs']} unique judged pairs from 12 occurrences" in stdout
    assert "partial sampled evaluation: 4/8 triplets, 2/4 direct docs" in stdout
    assert cli_out.exists()


def test_sampled_eval_cli_config_overrides_and_no_stratify(tmp_path, capsys):
    d = _make_tiny_dataset(tmp_path)
    fixture = _write_replay(tmp_path)
    cfg_path = tmp_path / "eval-config.json"
    cfg_path.write_text(json.dumps({
        "name": "cfg", "evaluation": {
            "sample_triplets": 3, "sample_direct_pairs": 2, "sample_seed": 13,
            "stratify_by": ["source_role", "target_lang"],
        },
    }), encoding="utf-8")
    sys.path.insert(0, str(REPO / "scripts"))
    import evaluate_triplets as cli_mod

    out = tmp_path / "cli_sampled"
    rc = cli_mod.main([
        "--dataset", str(d), "--config", str(cfg_path), "--backend", "replay", "--replay-file", str(fixture),
        "--model", "replay-test", "--concurrency", "2", "--out-dir", str(out), "--data-dir", str(tmp_path / "data"),
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "[sampling]" in stdout
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    es = s["evaluation_sampling"]
    assert es["config"]["sample_triplets"] == 3 and es["config"]["sample_direct_pairs"] == 2
    assert es["config"]["stratify_by"] == ["source_role", "target_lang"]
    assert es["triplets"]["total"] == 8 and es["triplets"]["selected"] == 3 and es["triplets"]["excluded"] == 5
    assert es["direct_pairs"]["total"] == 4 and es["direct_pairs"]["selected"] == 2
    assert s["inputs"]["total_occurrences"] == 2 * 3 + 2 * 2 == 10
    # target_lang strata for direct docs: 2 selected across fr/de -> one per language
    assert {x.rsplit(":", 1)[-1] for x in es["direct_pairs"]["selected_ids"]} == {"fr", "de"}

    # CLI overrides: --sample-triplets 0 => all (None); seed/stratify overridden; no-stratify -> []
    out2 = tmp_path / "cli_overrides"
    rc2 = cli_mod.main([
        "--dataset", str(d), "--config", str(cfg_path), "--backend", "replay", "--replay-file", str(fixture),
        "--model", "replay-test", "--concurrency", "2", "--out-dir", str(out2), "--data-dir", str(tmp_path / "data"),
        "--sample-triplets", "0", "--sample-direct-pairs", "1", "--sample-seed", "14", "--no-stratify",
    ])
    assert rc2 == 0
    stdout2 = capsys.readouterr().out
    assert "triplets=8/8 direct_docs=1/4" in stdout2
    es2 = json.loads((out2 / "summary.json").read_text(encoding="utf-8"))["evaluation_sampling"]
    assert es2["config"] == {"sample_triplets": None, "sample_direct_pairs": 1, "sample_seed": 14, "stratify_by": []}
    assert es2["triplets"]["total"] == 8 and es2["triplets"]["selected"] == 8 and es2["triplets"]["excluded"] == 0
    assert es2["triplets"]["subset"] is False and es2["direct_pairs"]["subset"] is True
    assert es2["direct_pairs"]["total"] == 4 and es2["direct_pairs"]["selected"] == 1
    # one stratum ("all") with no stratification
    assert es2["direct_pairs"]["stratum_count"] == 1 and list(es2["direct_pairs"]["strata"]) == ["all"]
    assert es2["triplets"]["stratum_count"] == 1 and list(es2["triplets"]["strata"]) == ["all"]


def test_sampled_eval_negative_complexity_stratification_and_direct_mapping(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    # mark two triplets as multi-error negatives so the negative_complexity stratum is non-trivial
    trips = [json.loads(line) for line in (d / "triplets.jsonl").open(encoding="utf-8")]
    for t in trips:
        if t["triplet_id"] in ("t1", "t1b"):
            t["negative_complexity"] = "multi"
            t["negative_ops"] = ["char_typo", "word_drop"]
    with (d / "triplets.jsonl").open("w", encoding="utf-8") as fh:
        for t in trips:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    data = load_triplet_dataset(d)
    prep = prepare_triplet_evaluation(data, evaluation_config={
        "sample_triplets": 2, "sample_direct_pairs": None, "sample_seed": 13,
        "stratify_by": ["negative_complexity"],
    })
    es = prep["evaluation_sampling"]
    et = es["triplets"]
    assert et["total"] == 8 and et["selected"] == 2 and et["excluded"] == 6
    assert et["strata"]["negative_complexity=multi"] == {"total": 2, "selected": 1}
    assert et["strata"]["negative_complexity=single"] == {"total": 6, "selected": 1}
    sel_ids = {e["triplet"]["triplet_id"] for e in prep["triplet_entries"]}
    assert sel_ids == set(et["selected_ids"]) and len(sel_ids) == 2
    assert sel_ids & {"t1", "t1b"} and sel_ids - {"t1", "t1b"}
    # direct docs: target_lang -> lang, anchor_id -> anchor_id stratum mapping
    prep2 = prepare_triplet_evaluation(data, evaluation_config={
        "sample_triplets": 8, "sample_direct_pairs": 3, "sample_seed": 13,
        "stratify_by": ["target_lang", "anchor_id"],
    })
    ed = prep2["evaluation_sampling"]["direct_pairs"]
    assert ed["total"] == 4 and ed["selected"] == 3 and ed["excluded"] == 1
    assert set(ed["strata"]) == {
        "target_lang=de | anchor_id=en:a1", "target_lang=fr | anchor_id=en:a1",
        "target_lang=de | anchor_id=en:a2", "target_lang=fr | anchor_id=en:a2",
    }
    assert all(v["total"] == 1 for v in ed["strata"].values())
    assert sorted(v["selected"] for v in ed["strata"].values()) == [0, 1, 1, 1]
    assert {f"{e['anchor_id']}:{e['lang']}" for e in prep2["direct_entries"]} == set(ed["selected_ids"])


def test_judged_pairs_partial_rejects_stale_unknown_and_missing(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval_sampled"
    summary = _sampled_replay_eval(d, out, _replay_backend(tmp_path), sample_triplets=4, sample_direct_pairs=2, sample_seed=13)
    sel_trip = set(summary["evaluation_sampling"]["triplets"]["selected_ids"])
    assert len(sel_trip) == 4

    def _copy(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    def _rewrite_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # (a) unknown triplet result row (stale/foreign triplet id)
    e = _copy("bad_unknown_trip")
    trs = [json.loads(line) for line in (e / "results" / "triplets.jsonl").open(encoding="utf-8")]
    extra = dict(trs[0])
    extra["triplet_id"] = "unknown_triplet_id"
    trs.append(extra)
    _rewrite_jsonl(e / "results" / "triplets.jsonl", trs)
    with pytest.raises(ValueError, match="unknown triplet_id rows not in dataset"):
        build_judged_pairs(d, e)

    # (b) sampled summary selected_ids tampered (includes an unselected/unknown triplet)
    e = _copy("bad_selected_ids")
    summ = json.loads((e / "summary.json").read_text(encoding="utf-8"))
    summ["evaluation_sampling"]["triplets"]["selected_ids"].append("unknown_triplet_id")
    summ["inputs"]["evaluation_sampling"]["triplets"]["selected_ids"].append("unknown_triplet_id")
    (e / "summary.json").write_text(json.dumps(summ, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation_sampling selected triplet ids"):
        build_judged_pairs(d, e)
    # top-level vs inputs sampling metadata inconsistency is rejected too
    e_mm = _copy("bad_sampling_meta_mismatch")
    summ = json.loads((e_mm / "summary.json").read_text(encoding="utf-8"))
    summ["evaluation_sampling"]["triplets"]["selected_ids"].append("unknown_triplet_id")
    (e_mm / "summary.json").write_text(json.dumps(summ, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation_sampling metadata mismatch"):
        build_judged_pairs(d, e_mm)

    # (c) missing sampled triplet result row
    e = _copy("bad_missing_trip")
    trs = [json.loads(line) for line in (e / "results" / "triplets.jsonl").open(encoding="utf-8")]
    _rewrite_jsonl(e / "results" / "triplets.jsonl", trs[:-1])
    with pytest.raises(ValueError, match="evaluation_sampling selected triplet ids"):
        build_judged_pairs(d, e)

    # (d) stale judge key on a sampled result row
    e = _copy("bad_stale_key")
    trs = [json.loads(line) for line in (e / "results" / "triplets.jsonl").open(encoding="utf-8")]
    trs[0]["negative_judge_key"] = "0" * 64
    _rewrite_jsonl(e / "results" / "triplets.jsonl", trs)
    with pytest.raises(ValueError, match="does not match dataset texts|was not judged successfully"):
        build_judged_pairs(d, e)

    # (e) missing sampled direct result row
    e = _copy("bad_missing_direct")
    drs = [json.loads(line) for line in (e / "results" / "direct_human_vs_better.jsonl").open(encoding="utf-8")]
    _rewrite_jsonl(e / "results" / "direct_human_vs_better.jsonl", drs[:-1])
    with pytest.raises(ValueError, match="evaluation_sampling selected direct docs"):
        build_judged_pairs(d, e)

    # (f) unknown direct result row (stale/foreign anchor x lang)
    e = _copy("bad_unknown_direct")
    drs = [json.loads(line) for line in (e / "results" / "direct_human_vs_better.jsonl").open(encoding="utf-8")]
    extra = dict(drs[0])
    extra["anchor_id"] = "en:zzz"
    extra["lang"] = "es"
    drs.append(extra)
    _rewrite_jsonl(e / "results" / "direct_human_vs_better.jsonl", drs)
    with pytest.raises(ValueError, match="unknown direct docs not in dataset"):
        build_judged_pairs(d, e)

    # (g) summary selected direct ids tampered
    e = _copy("bad_direct_selected")
    summ = json.loads((e / "summary.json").read_text(encoding="utf-8"))
    summ["evaluation_sampling"]["direct_pairs"]["selected_ids"].append("en:a1:es")
    summ["inputs"]["evaluation_sampling"]["direct_pairs"]["selected_ids"].append("en:a1:es")
    (e / "summary.json").write_text(json.dumps(summ, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation_sampling selected direct docs"):
        build_judged_pairs(d, e)


def test_eval_negative_injected_error_count_breakdowns(tmp_path):
    """Result rows + summary triplet/gold breakdowns include injected-error-count groups."""
    d = _make_tiny_dataset(tmp_path)
    # Turn t1 into a 2-error and t2 into a 3-error multi negative (texts unchanged -> same replay keys).
    trips = [json.loads(line) for line in (d / "triplets.jsonl").open(encoding="utf-8")]
    for t in trips:
        if t["triplet_id"] == "t1":
            t["negative_complexity"] = "multi"
            t["negative_ops"] = ["char_typo", "word_drop"]
            t["n_injected_errors"] = 2
            t["negative_op"] = "char_typo+word_drop"
        elif t["triplet_id"] == "t2":
            t["negative_complexity"] = "multi"
            t["negative_ops"] = ["char_typo", "word_drop", "num_swap"]
            t["n_injected_errors"] = 3
            t["negative_op"] = "char_typo+word_drop+num_swap"
    with (d / "triplets.jsonl").open("w", encoding="utf-8") as fh:
        for t in trips:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    out = tmp_path / "eval_ec"
    summary = evaluate_triplet_dataset(d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out)
    trip_rows = [json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8")]
    by_tid = {r["triplet_id"]: r for r in trip_rows}
    assert by_tid["t1"]["negative_injected_error_count"] == 2
    assert by_tid["t2"]["negative_injected_error_count"] == 3
    assert by_tid["t6"]["negative_injected_error_count"] == 1
    assert all(r["negative_injected_error_count"] == len(r["negative_ops"]) for r in trip_rows)

    tr = summary["triplets"]
    by_ec = {r["negative_injected_error_count"]: r for r in tr["by_negative_injected_error_count"]}
    assert set(by_ec) == {1, 2, 3}
    assert (by_ec[1]["n"], by_ec[2]["n"], by_ec[3]["n"]) == (6, 1, 1)
    assert sum(r["n"] for r in by_ec.values()) == tr["rows"] == 8
    assert sum(r["judged"] for r in by_ec.values()) == tr["judged"] == 8
    assert sum(r["positive_wins"] for r in by_ec.values()) == tr["overall"]["positive_wins"] == 7
    assert sum(r["ties"] for r in by_ec.values()) == tr["overall"]["ties"] == 1
    assert by_ec[2]["positive_wins"] == 1 and by_ec[3]["positive_wins"] == 1
    assert by_ec[1]["n"] == 6 and by_ec[1]["judged"] == 6

    gold_ec = {r["negative_injected_error_count"]: r for r in tr["gold_agreement"]["by_negative_injected_error_count"]}
    assert set(gold_ec) == {1, 2, 3}
    assert (gold_ec[1]["n_gold_error"], gold_ec[2]["n_gold_error"], gold_ec[3]["n_gold_error"]) == (6, 1, 1)
    assert sum(r["n_gold_error"] for r in gold_ec.values()) == tr["gold_agreement"]["n_occurrences"] == 8
    assert tr["gold_agreement"]["n_judged"] == 8
    assert gold_ec[1]["n_flagged"] == 6 and gold_ec[2]["n_flagged"] == 1 and gold_ec[3]["n_flagged"] == 1
    assert all(r["detection_rate_pct"] == 100.0 for r in gold_ec.values())

    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "### By negative error count (injected errors)" in md
    assert "### By negative complexity (single vs multi)" in md
    assert "### By negative error count\n" in md
    assert md == triplet_summary_to_markdown(summary)
    usage = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert usage["inputs"]["unique_judge_inputs"] == summary["inputs"]["unique_judge_inputs"]


def test_eval_mixed_gold_and_llm_pending_negative_triplets(tmp_path):
    d = _make_tiny_dataset(tmp_path)

    def _read(name):
        return [json.loads(line) for line in (d / name).open(encoding="utf-8") if line.strip()]

    def _write(name, rows):
        with (d / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    trips = _read("triplets.jsonl")
    rows = _read("candidates.jsonl")
    t1 = next(t for t in trips if t["triplet_id"] == "t1")
    gold = t1.pop("gold_negative")
    t1["llm_negative"] = {
        "label_status": "llm_generated_pending_audit",
        "errors": gold["errors"], "scores": gold["scores"],
        "penalty_total": gold["penalty_total"], "error_count": gold["error_count"],
    }
    neg_row = next(r for r in rows if r["record_id"] == t1["negative_record_id"])
    neg_row["candidate_kind"] = "llm_perturbed"
    neg_row["annotations"] = {"label_status": "llm_generated_pending_audit", "errors": gold["errors"], "scores": gold["scores"]}
    _write("triplets.jsonl", trips)
    _write("candidates.jsonl", rows)

    out = tmp_path / "eval_mixed"
    summary = evaluate_triplet_dataset(d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out)
    trip_rows = [json.loads(line) for line in (out / "results" / "triplets.jsonl").open(encoding="utf-8")]
    by_tid = {r["triplet_id"]: r for r in trip_rows}
    assert by_tid["t1"]["label_status"] == "llm_generated_pending_audit"
    assert by_tid["t1"]["negative_kind"] == "llm_pending_audit"
    assert by_tid["t1"]["negative_group"] == "negative_llm"
    assert by_tid["t1"]["gold_scores"] is None and by_tid["t1"]["gold_errors"] == []
    assert by_tid["t1"]["gold_penalty_total"] is None and by_tid["t1"]["gold_error_count"] is None
    assert by_tid["t1b"]["label_status"] == "gold_by_construction"
    assert by_tid["t1b"]["negative_kind"] == "deterministic_gold"
    assert by_tid["t1b"]["negative_group"] == "negative_rule_based"
    tr = summary["triplets"]
    assert tr["rows"] == 8 and tr["judged"] == 8
    assert {r["negative_group"]: r["n"] for r in tr["by_negative_group"]} == {
        "negative_llm": 1, "negative_rule_based": 7
    }
    assert tr["pending_audit_negatives"]["n"] == 1 and tr["pending_audit_negatives"]["judged"] == 1
    g = tr["gold_agreement"]
    assert g["n_pending_audit_excluded"] == 1 and g["excluded_pending_audit_negatives"] == 1
    # construction-gold agreement only over the 7 deterministic-gold triplets (no zip misalignment)
    assert g["n_occurrences"] == 7 and g["n_judged"] == 7
    assert g["overall"]["n_gold_error"] == 7
    assert sum(r["n"] for r in tr["by_negative_op"]) == 8
    assert sum(r["n_gold_error"] for r in g["by_negative_op"]) == 7
    assert sum(r["n_gold_error"] for r in g["by_negative_complexity"]) == 7
    assert sum(r["n_gold_error"] for r in g["by_negative_injected_error_count"]) == 7
    assert sum(r["n_gold_error"] for r in g["by_target_lang"]) == 7
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "Pending-audit LLM negatives" in md and "llm_generated_pending_audit" in md
    assert "By negative group (HF subset)" in md
    # judged-pairs export still works on the mixed dataset/evaluation
    judged, stats = build_judged_pairs(d, out)
    assert stats["triplets"] == 8 and stats["total_occurrences"] == 24
    assert judged and stats["direct_usages"] == 8
    assert all(row["judge_key"] and row["judge_score"] for row in judged)


def test_source_role_comparison_table_includes_n_pairs_column(tmp_path):
    d = _make_tiny_dataset(tmp_path)
    out = tmp_path / "eval_role_cmp"
    summary = evaluate_triplet_dataset(
        d, _replay_backend(tmp_path), model="replay-test", concurrency=2, out_dir=out,
    )
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert md == triplet_summary_to_markdown(summary)
    lines = md.splitlines()
    heading_idx = lines.index(
        "## Source-role comparison: human translation vs BETTER as non-English source"
    )
    table_lines = []
    for line in lines[heading_idx + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            table_lines.append(line)
    assert table_lines, "source-role comparison table missing"
    header = [c.strip() for c in table_lines[0].strip("|").split("|")]
    assert header[0] == "scope" and header[1] == "n_pairs"
    assert "human_src_win%" in header and "better_src_win%" in header
    rows = {}
    for line in table_lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert len(cells) == len(header), (header, cells)
        rows[cells[0]] = cells
    rc = summary["triplets"]["source_role_comparison"]
    assert rc["overall"]["n_pairs"] == 2
    assert rows["overall"][1] == "2"
    assert rows["overall"][header.index("human_src_win%")] == "100.00"
    assert rows["overall"][header.index("better_src_win%")] == "100.00"
    assert rows["overall"][header.index("both_win")] == "2"
    assert rows["src=fr"][1] == "2"
    assert rows["src=fr"][header.index("human_src_win%")] == "100.00"
    assert rows["src=fr"][header.index("better_src_win%")] == "100.00"


def test_limitations_identical_better_bullet_is_data_driven(tmp_path):
    d = _make_tiny_dataset(tmp_path / "with_ident")
    out = tmp_path / "eval_with_ident"
    summary = evaluate_triplet_dataset(
        d, _replay_backend(tmp_path / "with_ident"), model="replay-test", concurrency=2, out_dir=out,
    )
    assert summary["inputs"]["direct_identical_text_pairs"] == 1
    bullets = [x for x in summary["limitations"] if "claimed 0 edits" in x]
    assert len(bullets) == 1
    assert bullets[0].startswith("1 accepted BETTER docs claimed 0 edits (identical text")

    # Dataset with no identical-text direct pair: the stale 0-edit limitation must be omitted.
    d0 = _make_tiny_dataset(tmp_path / "no_ident")
    cands = [json.loads(line) for line in (d0 / "candidates.jsonl").open(encoding="utf-8") if line.strip()]
    target = next(r for r in cands if r["record_id"] == "en:a1:de:better")
    target["candidate_text"] = "B alpha eins."
    with (d0 / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in cands:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    responses = dict(JUDGE_RESPONSES)
    responses[("en", "de", T_EN1, "B alpha eins.")] = [_err("minor")]
    out0 = tmp_path / "eval_no_ident"
    summary0 = evaluate_triplet_dataset(
        d0, _replay_backend(tmp_path / "no_ident", responses), model="replay-test",
        concurrency=2, out_dir=out0,
    )
    assert summary0["inputs"]["direct_identical_text_pairs"] == 0
    assert summary0["human_vs_better"]["identical_text_docs"] == []
    assert not any("claimed 0 edits" in x for x in summary0["limitations"])
    assert summary0["limitations"] == summary["limitations"][:7] + summary["limitations"][8:]
