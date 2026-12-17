"""Offline tests for the blind MQM-judge evaluation tooling (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from synth_mqm.evaluate import (
    JUDGE_PROMPT_VERSION,
    build_judge_system_prompt,
    build_judge_user_prompt,
    clean_seed_stats,
    compare_live_vs_replay,
    evaluate_datasets,
    gold_agreement,
    judge_input_key,
    judge_request_id,
    normalize_judge_errors,
    paired_tier_effect,
    score_judge_errors,
    spearman_correlation,
    summarize_rows,
    summary_to_markdown,
    validate_judge_payload,
)
from synth_mqm.improve import ALLOWED_CATEGORIES
from synth_mqm.llm import ChatResponse, LLMError, LLMValidationError, ReplayBackend

# -- helpers ---------------------------------------------------------------------------------------

def _make_dataset(root: Path, name: str, docs: list[dict], rows: list[dict]) -> Path:
    ddir = root / "datasets" / name
    ddir.mkdir(parents=True, exist_ok=True)
    (ddir / "documents.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8"
    )
    (ddir / "candidates.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    return ddir


def _row(record_id: str, doc_id: str, tier: str, target: str, *, perturbation: str | None = None,
         label_status: str | None = "gold_by_construction", penalty: float | None = 0.0,
         error_count: int = 0, lang: str = "is", source_lang: str = "en", target_lang: str = "is",
         anchor_scope: str | None = None, gold_severity: str | None = None) -> dict:
    ann: dict = {"label_status": label_status, "errors": []}
    if penalty is not None:
        ann["scores"] = {"error_count": error_count, "penalty_total": penalty,
                         "wmt_mqm_like_score": -penalty, "penalty_per_1k_words": 0.0,
                         "raw_quality_score_0_100": 100.0, "raw_quality_score_0_100_clipped": 100.0,
                         "words": max(1, len(target.split()))}
    if gold_severity:
        ann["errors"] = [{"category": "accuracy", "subcategory": "mistranslation", "severity": gold_severity}]
    r = {
        "record_id": record_id, "doc_id": doc_id, "candidate_kind": tier, "candidate_text": target,
        "source_lang": source_lang, "target_lang": target_lang, "perturbation": perturbation,
        "annotations": ann, "lang": lang,
    }
    if anchor_scope is not None:
        r["anchor_scope"] = anchor_scope
    return r


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self, responses: dict[str, dict | Exception], *, cost_usd: float = 0.001):
        self.responses = responses
        self.cost_usd = cost_usd
        self.calls: list[str] = []

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None,
                      max_semantic_retries=None, max_output_tokens=None) -> ChatResponse:
        self.calls.append(request_id)
        item = self.responses[request_id]
        if isinstance(item, Exception):
            raise item
        if validator is not None:
            ok, info = validator(item)
            if not ok:
                raise LLMValidationError(f"invalid judge payload: {info}", problems=info)
        usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                 "cached_input_tokens": 0, "cache_write_tokens": 0, "reasoning_tokens": 5}
        return ChatResponse(
            request_id=request_id, text=json.dumps(item), parsed=item, model=self.model,
            usage=usage, cost_usd=self.cost_usd, cached=False, attempts=1, provider="fake",
        )


def _rid(source: str, target: str, source_lang: str = "en", target_lang: str = "is") -> str:
    return judge_request_id(judge_input_key(source_lang, target_lang, source, target))


# -- prompt / schema / validator -------------------------------------------------------------------

def test_system_prompt_defines_typology_severity_and_is_blind():
    p = build_judge_system_prompt()
    assert JUDGE_PROMPT_VERSION in p
    for cat in ALLOWED_CATEGORIES:
        assert cat in p
    assert "critical (25" in p and "major (5" in p and "minor (1" in p and "0.1" in p
    assert "blind" in p.lower() and "verbatim" in p.lower()
    # No candidate metadata / tier / gold leakage vocabulary in the system prompt.
    low = p.lower()
    for forbidden in ("perturb", "candidate_kind", "record_id", "gold", "agent_improved", "cx_pe", "cx_mt",
                      "doc_stress", "llm_perturbed", "anchor_clean", "default_text", "plan_id", "annotation"):
        assert forbidden not in low, forbidden


def test_user_prompt_contains_only_languages_and_texts():
    user = build_judge_user_prompt("Hello world.", "Hæ heimur.", "en", "is")
    assert "English" in user and "Icelandic" in user
    assert "Hello world." in user and "Hæ heimur." in user
    assert "=== SOURCE" in user and "=== TARGET" in user
    # Same-language (anchored English) wording works without special cases.
    same = build_judge_user_prompt("Hello.", "Hello!", "en", "en")
    assert "Source language: English" in same and "Target language: English" in same
    # Blindness: per-row metadata can never enter the prompt builder (it accepts only text + langs).
    import inspect
    params = list(inspect.signature(build_judge_user_prompt).parameters)
    assert params == ["source_text", "target_text", "source_lang", "target_lang"]


def test_judge_validator_accepts_valid_and_rejects_structural_problems():
    ok_payload = {"errors": [
        {"type": "accuracy/mistranslation", "severity": "major", "span_text": "foo", "note": "wrong meaning"},
        {"type": "fluency/punctuation", "severity": "minor", "span_text": ",", "note": "comma issue"},
    ]}
    assert validate_judge_payload({"errors": []}) == (True, None)
    assert validate_judge_payload(ok_payload) == (True, None)
    bad_cases = [
        [],
        {},
        {"errors": [], "score": 100},
        {"errors": "none"},
        {"errors": [{"type": "accuracy/mistranslation", "severity": "major", "span_text": "x"}]},
        {"errors": [{"type": "accuracy/mistranslation", "severity": "major", "span_text": "x", "note": "n", "extra": 1}]},
        {"errors": [{"type": "accuracy/unknown", "severity": "major", "span_text": "x", "note": "n"}]},
        {"errors": [{"type": "accuracy/omission", "severity": "fatal", "span_text": "", "note": "n"}]},
        {"errors": [{"type": "accuracy/omission", "severity": "minor", "span_text": 3, "note": "n"}]},
        {"errors": [{"type": "accuracy/omission", "severity": "minor", "span_text": "", "note": "  "}]},
        {"errors": ["not an object"]},
    ]
    for bad in bad_cases:
        ok, info = validate_judge_payload(bad)
        assert not ok, bad
        assert info


# -- scoring ---------------------------------------------------------------------------------------

def test_normalize_and_score_judge_errors_weights_and_empty_target():
    raw = [
        {"type": "fluency/punctuation", "severity": "minor", "span_text": ",", "note": "punct"},
        {"type": "accuracy/mistranslation", "severity": "minor", "span_text": "x", "note": "minor meaning"},
        {"type": "accuracy/omission", "severity": "major", "span_text": "", "note": "missing"},
        {"type": "accuracy/mistranslation", "severity": "critical", "span_text": "y", "note": "garbled"},
    ]
    errs = normalize_judge_errors(raw)
    assert [e["weight"] for e in errs] == [0.1, 1.0, 5.0, 25.0]
    assert errs[0]["category"] == "fluency" and errs[0]["subcategory"] == "punctuation"
    assert errs[3]["category"] == "accuracy" and errs[3]["subcategory"] == "mistranslation"
    errors, scores = score_judge_errors(raw, "one two three four")  # 4 words
    assert len(errors) == 4
    assert scores["error_count"] == 4
    assert scores["penalty_total"] == 31.1
    assert scores["wmt_mqm_like_score"] == -31.1
    assert scores["penalty_per_1k_words"] == round(31.1 / 4 * 1000, 3)
    assert scores["raw_quality_score_0_100"] == round(100 * (1 - 31.1 / 4), 2)
    assert scores["raw_quality_score_0_100_clipped"] == 0.0
    assert scores["words"] == 4
    # Empty target: single critical omission over the minimum one-word denominator.
    _, escores = score_judge_errors([{"type": "accuracy/omission", "severity": "critical", "span_text": "", "note": "empty"}], "")
    assert escores["penalty_total"] == 25.0
    assert escores["raw_quality_score_0_100_clipped"] == 0.0
    # Clean text -> zero penalty and perfect clipped score.
    _, cscores = score_judge_errors([], "a b c")
    assert cscores["penalty_total"] == 0.0 and cscores["raw_quality_score_0_100_clipped"] == 100.0


# -- metrics ---------------------------------------------------------------------------------------

def _mk_result(record_id: str, doc_id: str, tier: str, penalty: float, errors: list[dict], *, lang: str = "is",
               op: str | None = None, scope: str | None = None, gold_penalty: float | None = None,
               gold_errors: int | None = None, label_status: str | None = None,
               gold_max_severity: str | None = None, judged: bool = True) -> dict:
    return {
        "record_id": record_id, "doc_id": doc_id, "tier": tier, "lang": lang, "op": op,
        "anchor_scope": scope, "judged": judged,
        "judge_errors": errors,
        "judge_score": {"error_count": len(errors), "penalty_total": penalty, "penalty_per_1k_words": penalty / 10.0,
                        "raw_quality_score_0_100": 100 - penalty, "raw_quality_score_0_100_clipped": max(0.0, 100 - penalty),
                        "words": 10} if judged else None,
        "gold_scores": {"penalty_total": gold_penalty, "error_count": gold_errors} if gold_penalty is not None else None,
        "gold_penalty_total": gold_penalty, "gold_error_count": gold_errors,
        "gold_max_severity": gold_max_severity, "label_status": label_status,
    }


def test_summarize_rows_known_values():
    err = {"severity": "major", "type": "accuracy/mistranslation"}
    rows = [
        _mk_result("a", "d1", "perturbed", 5.0, [err]),
        _mk_result("b", "d1", "perturbed", 1.0, [{"severity": "minor", "type": "fluency/spelling"}]),
        _mk_result("c", "d1", "perturbed", 0.0, []),
        _mk_result("x", "d2", "perturbed", 0.0, [], judged=False),
    ]
    s = summarize_rows(rows)
    assert s["n"] == 4 and s["judged"] == 3 and s["failed"] == 1
    assert s["mean_penalty_total"] == 2.0
    assert s["median_penalty_total"] == 1.0
    assert s["mean_error_count"] == round(2 / 3, 4)
    assert s["flagged"] == 2 and s["flagged_pct"] == round(200 / 3, 2)
    assert s["severity_mix"] == {"minor": 1, "major": 1, "critical": 0}
    assert summarize_rows([_mk_result("x", "d", "t", 0.0, [], judged=False)])["judged"] == 0


def test_spearman_known_cases():
    assert spearman_correlation([1, 2, 3], [10, 20, 30]) == 1.0
    assert spearman_correlation([1, 2, 3], [30, 20, 10]) == -1.0
    assert spearman_correlation([1, 2, 3, 4], [1, 3, 2, 4]) == round(0.8, 4)
    # Ties use average ranks.
    assert spearman_correlation([1, 1, 2], [1, 2, 3]) == round(0.866, 4)
    assert spearman_correlation([1, 1, 1], [1, 2, 3]) is None
    assert spearman_correlation([1], [1]) is None


def test_paired_effect_wins_ties_losses_and_sign():
    base = [_mk_result(f"b{i}", f"d{i}", "cx_pe", 10.0, []) for i in range(3)]
    other = [
        _mk_result("o0", "d0", "agent_improved", 4.0, []),   # better (delta -6)
        _mk_result("o1", "d1", "agent_improved", 10.0, []),  # tie
        _mk_result("o2", "d2", "agent_improved", 15.0, []),  # worse (delta +5)
        _mk_result("o3", "d9", "agent_improved", 1.0, []),   # no matching base doc -> ignored
    ]
    eff = paired_tier_effect(base + other, "cx_pe", "agent_improved")
    assert eff["n_pairs"] == 3 and eff["n_docs"] == 3
    assert eff["wins_other_better"] == 1 and eff["ties"] == 1 and eff["losses_other_worse"] == 1
    assert eff["mean_delta_other_minus_base"] == round((-6 + 0 + 5) / 3, 4)
    assert eff["median_delta_other_minus_base"] == 0.0
    assert eff["mean_base_penalty_total"] == 10.0 and eff["mean_other_penalty_total"] == round(29 / 3, 4)
    assert paired_tier_effect(base, "cx_pe", "missing") is None


def test_clean_seed_fpr_and_gold_agreement_detection():
    clean = [
        _mk_result("c1", "d1", "cx_pe", 0.0, [], label_status="clean_seed_assumed", gold_penalty=0.0, gold_errors=0),
        _mk_result("c2", "d2", "cx_pe", 1.0, [{"severity": "minor"}], label_status="clean_seed_assumed",
                   gold_penalty=0.0, gold_errors=0),
    ]
    fpr = clean_seed_stats(clean, "cx_pe")
    assert fpr["n"] == 2 and fpr["flagged"] == 1 and fpr["false_positive_rate_pct"] == 50.0
    gold_rows = [
        _mk_result("g1", "d1", "perturbed", 5.0, [{"severity": "major"}], label_status="gold_by_construction",
                   gold_penalty=5.0, gold_errors=1, gold_max_severity="major"),
        _mk_result("g2", "d2", "perturbed", 25.0, [{"severity": "critical"}], label_status="gold_by_construction",
                   gold_penalty=25.0, gold_errors=1, gold_max_severity="major"),
        _mk_result("g3", "d3", "perturbed", 0.0, [], label_status="gold_by_construction",
                   gold_penalty=1.0, gold_errors=1, gold_max_severity="minor"),
        # llm rows count too; clean seeds do not.
        _mk_result("g4", "d4", "llm_perturbed", 1.0, [{"severity": "minor"}], label_status="llm_generated_pending_audit",
                   gold_penalty=1.0, gold_errors=1, gold_max_severity="minor"),
        _mk_result("c1", "d0", "cx_pe", 0.0, [], label_status="clean_seed_assumed", gold_penalty=0.0, gold_errors=0),
    ]
    g = gold_agreement(clean + gold_rows)
    assert g["n_gold_error"] == 4 and g["n_flagged"] == 3
    assert g["detection_rate_pct"] == 75.0
    assert g["mean_gold_penalty_total"] == round(32 / 4, 4)
    assert g["mean_judge_penalty_total"] == round(31 / 4, 4)
    assert g["severity_exact_agreement_pct"] == round(200 / 3, 2)  # g1 exact, g2 off by one, g4 exact
    assert g["severity_within_one_level_pct"] == 100.0
    assert g["spearman_penalty"] is not None


def test_compare_live_vs_replay_identical_and_changed_rows():
    live = [
        _mk_result("en2is-1-cx_pe", "1", "cx_pe", 0.0, []),
        _mk_result("en2is-1-better", "1", "agent_improved", 2.0, []),
        _mk_result("en2is-1-llm_negation", "1", "llm_perturbed", 5.0, [], op="llm_negation"),
        _mk_result("en2is-1-llm_aspect", "1", "llm_perturbed", 5.0, [], op="llm_aspect"),
    ]
    replay = [
        _mk_result("en2is-1-cx_pe", "1", "cx_pe", 0.0, []),
        _mk_result("en2is-1-better", "1", "agent_improved", 7.0, []),
        _mk_result("en2is-1-llm_negation", "1", "llm_perturbed", 1.0, [], op="llm_negation"),
        _mk_result("en2is-1-llm_gender", "1", "llm_perturbed", 3.0, [], op="llm_gender"),
    ]
    live[0]["judge_key"] = replay[0]["judge_key"] = "k0"
    live[1]["judge_key"], replay[1]["judge_key"] = "k1", "k1b"
    live[2]["judge_key"], replay[2]["judge_key"] = "k2", "k2b"
    avg = {r["record_id"]: r for r in live}
    rep = {r["record_id"]: r for r in replay}
    for r in live:
        if r["judge_score"]:
            r["judge_key"] = r.get("judge_key") or f"live-{r['record_id']}"
    for r in replay:
        if r["judge_score"]:
            r["judge_key"] = r.get("judge_key") or f"rep-{r['record_id']}"
    comp = compare_live_vs_replay(live, replay)
    tiers = {t["tier"]: t for t in comp["tiers"]}
    assert tiers["cx_pe"]["identical_judge_key"] == 1 and tiers["cx_pe"]["mean_delta_replay_minus_live"] == 0.0
    assert tiers["agent_improved"]["mean_delta_replay_minus_live"] == 5.0
    assert tiers["llm_perturbed"]["only_live"] == 1 and tiers["llm_perturbed"]["only_replay"] == 1
    assert comp["better_per_doc"][0]["delta_replay_minus_live"] == 5.0
    assert comp["llm_perturbed"]["matched_doc_op"] == 1
    assert comp["llm_perturbed"]["mean_delta_replay_minus_live"] == -4.0
    assert comp["llm_perturbed"]["only_live"] == ["1:llm_aspect"]
    assert comp["llm_perturbed"]["only_replay"] == ["1:llm_gender"]
    assert avg and rep  # keep both referenced


# -- end-to-end with fake backend / dedupe / failures / artifacts ---------------------------------

def test_evaluate_datasets_dedupes_maps_rows_and_writes_artifacts(tmp_path):
    docs = [{"doc_id": "d1", "source_text": "Source one.", "source_lang": "en", "target_lang": "is"}]
    rows_a = [
        _row("a-cx", "d1", "cx_pe", "Hreinn texti.", label_status="clean_seed_assumed", penalty=0.0, error_count=0),
        _row("a-better", "d1", "agent_improved", "Betri texti.", label_status="agent_claimed_improvement", penalty=None),
        _row("a-pert", "d1", "perturbed", "Rangur texti.", perturbation="word_swap", penalty=5.0,
             error_count=1, gold_severity="major"),
    ]
    # Second dataset shares the clean row text and adds a new target.
    rows_b = [
        dict(rows_a[0], record_id="b-cx"),
        _row("b-worse", "d1", "perturbed", "Alveg rangur texti.", perturbation="sentence_delete", penalty=25.0,
             error_count=1, gold_severity="critical"),
    ]
    ddir_a = _make_dataset(tmp_path, "live", docs, rows_a)
    ddir_b = _make_dataset(tmp_path, "replay", docs, rows_b)
    responses = {
        _rid("Source one.", "Hreinn texti."): {"errors": []},
        _rid("Source one.", "Betri texti."): {"errors": [
            {"type": "accuracy/mistranslation", "severity": "major", "span_text": "Betri", "note": "changed meaning"}]},
        _rid("Source one.", "Rangur texti."): {"errors": [
            {"type": "accuracy/mistranslation", "severity": "minor", "span_text": "Rangur", "note": "minor issue"}]},
        _rid("Source one.", "Alveg rangur texti."): {"errors": [
            {"type": "accuracy/omission", "severity": "critical", "span_text": "", "note": "missing content"}]},
    }
    backend = FakeBackend(responses)
    out_dir = tmp_path / "evaluations"
    summary = evaluate_datasets([ddir_a, ddir_b], backend, concurrency=4, out_dir=out_dir, max_attempts=1)
    # 4 unique inputs across 5 rows -> one duplicate collapsed, backend called once per unique input.
    assert len(backend.calls) == 4
    assert summary["dedupe"]["total_rows"] == 5
    assert summary["dedupe"]["unique_judge_inputs"] == 4
    assert summary["dedupe"]["duplicate_rows_collapsed"] == 1
    u = summary["usage"]
    assert u["requests"] == 4 and u["accepted"] == 4 and u["failed"] == 0 and u["cached_hits"] == 0
    assert u["cost_usd"] == round(4 * 0.001, 8) and u["cost_complete"] is True
    assert u["input_tokens"] == 400 and u["output_tokens"] == 40 and u["reasoning_tokens"] == 20
    live = summary["results"]["live"]
    assert live["rows"] == 3 and live["judged"] == 3
    tiers = {t["tier"]: t for t in live["tiers"]}
    assert tiers["cx_pe"]["mean_penalty_total"] == 0.0
    assert tiers["agent_improved"]["mean_penalty_total"] == 5.0
    assert tiers["perturbed"]["mean_penalty_total"] == 1.0
    better = live["effects"]["default_vs_better"]
    assert better["mean_delta_other_minus_base"] == 5.0 and better["losses_other_worse"] == 1
    worse = live["effects"]["default_vs_worse"]["perturbed"]
    assert worse["mean_delta_other_minus_base"] == 1.0 and worse["losses_other_worse"] == 1
    g = live["gold"]
    assert g["n_gold_error"] == 1 and g["detection_rate_pct"] == 100.0
    assert live["clean_seeds"]["cx_pe"]["n"] == 1 and live["clean_seeds"]["cx_pe"]["false_positive_rate_pct"] == 0.0
    # Duplicate row in replay dataset is flagged as reused; its result matches the live row.
    replay_rows = [json.loads(line) for line in (out_dir / "results" / "replay.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(replay_rows) == 2
    dup = next(r for r in replay_rows if r["record_id"] == "b-cx")
    assert dup["reused_in_run"] is True and dup["judge_score"]["penalty_total"] == 0.0
    assert next(r for r in replay_rows if r["record_id"] == "b-worse")["judge_score"]["penalty_total"] == 25.0
    assert (out_dir / "summary.json").exists() and (out_dir / "usage.json").exists()
    ledger = [json.loads(line) for line in (out_dir / "judge_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ledger) == 4 and summary["cumulative_usage"]["billed_calls"] == 4
    assert summary["limitations"] and summary["judge_prompt_version"] == JUDGE_PROMPT_VERSION
    md = summary_to_markdown(summary)
    assert "### live" in md and "Judge vs construction gold" in md


def test_llm_perturbation_is_within_tier_compared(tmp_path):
    docs = [{"doc_id": "d1", "source_text": "S.", "source_lang": "en", "target_lang": "is"}]
    rows = [
        _row("a-cx", "d1", "cx_pe", "T0", label_status="clean_seed_assumed", penalty=0.0, error_count=0),
        _row("a-mt", "d1", "cx_mt", "T1", label_status="unlabeled_proxy_only", penalty=None),
        _row("a-pert", "d1", "perturbed", "T2", perturbation="p1", penalty=5.0, error_count=1, gold_severity="major"),
        _row("a-llm", "d1", "llm_perturbed", "T3", perturbation="llm_negation", penalty=25.0, error_count=1,
             label_status="llm_generated_pending_audit", gold_severity="critical"),
        _row("a-stress", "d1", "doc_stress", "T4", perturbation="doc_empty", penalty=25.0, error_count=1, gold_severity="critical"),
    ]
    ddir = _make_dataset(tmp_path, "ds", docs, rows)
    responses = {
        _rid("S.", t): {"errors": errs}
        for t, errs in [
            ("T0", []),
            ("T1", [{"type": "fluency/grammar", "severity": "major", "span_text": "T1", "note": "grammar"}]),
            ("T2", [{"type": "accuracy/mistranslation", "severity": "minor", "span_text": "T2", "note": "meaning"}]),
            ("T3", [{"type": "accuracy/mistranslation", "severity": "critical", "span_text": "T3", "note": "negated"}]),
            ("T4", [{"type": "accuracy/omission", "severity": "critical", "span_text": "", "note": "empty"}]),
        ]
    }
    backend = FakeBackend(responses)
    summary = evaluate_datasets([ddir], backend, concurrency=2, out_dir=None, max_attempts=1)
    assert summary["results"]["ds"]["rows"] == 5
    eff = summary["results"]["ds"]["effects"]
    assert eff["default_vs_cx_mt"]["mean_delta_other_minus_base"] == 5.0
    assert set(eff["default_vs_worse"]) == {"perturbed", "llm_perturbed", "doc_stress"}
    assert eff["default_vs_worse"]["llm_perturbed"]["mean_delta_other_minus_base"] == 25.0
    g = summary["results"]["ds"]["gold"]
    assert g["n_gold_error"] == 3 and g["detection_rate_pct"] == 100.0


def test_failures_are_recorded_not_dropped(tmp_path):
    docs = [{"doc_id": "d1", "source_text": "S.", "source_lang": "en", "target_lang": "is"}]
    rows = [
        _row("ok", "d1", "cx_pe", "Good.", label_status="clean_seed_assumed", penalty=0.0, error_count=0),
        _row("bad", "d1", "perturbed", "Broken.", perturbation="p", penalty=5.0, error_count=1, gold_severity="major"),
    ]
    ddir = _make_dataset(tmp_path, "ds", docs, rows)
    responses = {
        _rid("S.", "Good."): {"errors": []},
        _rid("S.", "Broken."): LLMError("transport failed after retries"),
    }
    backend = FakeBackend(responses)
    out_dir = tmp_path / "out"
    summary = evaluate_datasets([ddir], backend, concurrency=1, out_dir=out_dir, max_attempts=1)
    u = summary["usage"]
    assert u["requests"] == 2 and u["accepted"] == 1 and u["failed"] == 1
    assert len(summary["failures"]) == 1
    f = summary["failures"][0]
    assert f["record_id"] == "bad" and "transport failed" in f["error"]
    ds = summary["results"]["ds"]
    assert ds["rows"] == 2 and ds["judged"] == 1 and ds["failed"] == 1
    rows_out = [json.loads(line) for line in (out_dir / "results" / "ds.jsonl").read_text(encoding="utf-8").splitlines()]
    bad_row = next(r for r in rows_out if r["record_id"] == "bad")
    assert bad_row["judged"] is False and bad_row["judge_score"] is None and "transport failed" in bad_row["failure"]
    # Failed row is excluded from judged metrics; gold status reports only judged rows.
    assert next(t for t in ds["tiers"] if t["tier"] == "perturbed")["judged"] == 0
    assert ds["gold"]["n_gold_error"] == 0


# -- replay backend + CLI script smoke -------------------------------------------------------------

def test_replay_backend_and_cli_script_end_to_end(tmp_path, capsys):
    docs = [{"doc_id": "d1", "source_text": "The cat sat.", "source_lang": "en", "target_lang": "is"}]
    rows = [
        _row("r-cx", "d1", "cx_pe", "Kötturinn sat.", label_status="clean_seed_assumed", penalty=0.0, error_count=0),
        _row("r-pert", "d1", "perturbed", "Kötturinn stóð.", perturbation="word_swap", penalty=5.0,
             error_count=1, gold_severity="major"),
    ]
    safe = _make_dataset(tmp_path, "mini", docs, rows)
    replay_file = tmp_path / "replay.jsonl"
    entries = [
        {"request_id": _rid("The cat sat.", "Kötturinn sat."), "errors": []},
        {"request_id": _rid("The cat sat.", "Kötturinn stóð."), "errors": [
            {"type": "accuracy/mistranslation", "severity": "major", "span_text": "stóð", "note": "sat -> stood"}]},
    ]
    replay_file.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")

    # Direct API with ReplayBackend.
    backend = ReplayBackend.from_file(replay_file, model="replay-test")
    summary = evaluate_datasets([safe], backend, out_dir=None, concurrency=2, max_attempts=1)
    ds = summary["results"]["mini"]
    assert ds["judged"] == 2
    assert {t["tier"]: t["mean_penalty_total"] for t in ds["tiers"]} == {"cx_pe": 0.0, "perturbed": 5.0}
    assert summary["usage"]["cost_usd"] == 0.0 and summary["usage"]["cost_complete"] is True
    assert summary["backend"] == "replay"

    # CLI script smoke through the replay flag.
    import scripts.evaluate_datasets as eval_script
    out_dir = tmp_path / "evals"
    md_path = tmp_path / "tables.md"
    rc = eval_script.main([
        "--data-dir", str(tmp_path), "--datasets", "mini", "--backend", "replay",
        "--replay-file", str(replay_file), "--out-dir", str(out_dir), "--concurrency", "2",
        "--render-markdown", str(md_path),
    ])
    assert rc == 0
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "results" / "mini.jsonl").exists()
    assert (out_dir / "usage.json").exists()
    assert md_path.exists() and "### mini" in md_path.read_text(encoding="utf-8")
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["results"]["mini"]["judged"] == 2
    assert saved["usage"]["cost_usd"] == 0.0
    assert "requests=2" in capsys.readouterr().out


def test_evaluate_requires_known_dataset_for_script(tmp_path):
    import scripts.evaluate_datasets as eval_script
    with pytest.raises(SystemExit):
        eval_script.main(["--data-dir", str(tmp_path), "--datasets", "does-not-exist", "--backend", "replay",
                          "--replay-file", str(tmp_path / "none.jsonl")])
