"""Offline tests for the blind perturbation-tier MQM-judge evaluator (no network)."""

from __future__ import annotations

import json
from pathlib import Path

from synth_mqm import evaluate, triplets
from synth_mqm import evaluate_perturbation_tiers as ept
from synth_mqm.llm import ChatResponse, LLMError, ReplayBackend

LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"


def _err(severity: str, type_: str = "fluency/grammar", span: str = "", note: str = "test error") -> dict:
    return {"type": type_, "severity": severity, "span_text": span, "note": note}


def _rid(lang: str, base: str, cand: str) -> str:
    return evaluate.judge_request_id(evaluate.judge_input_key(lang, lang, base, cand))


def _row(
    rid: str,
    lang: str,
    kind: str,
    family: str,
    tier: str,
    base: str,
    cand: str,
    op: str,
    *,
    ops: list[str] | None = None,
    n_errors: int = 1,
) -> dict:
    status = "gold_by_construction" if kind == "perturbed" else "llm_generated_pending_audit"
    return {
        "record_id": rid,
        "doc_id": f"en:a1:{lang}",
        "anchor_id": "en:a1",
        "topic": "a1-topic",
        "lang": lang,
        "candidate_kind": kind,
        "group": "negative_rule_based" if kind == "perturbed" else "negative_llm",
        "negative_family": family,
        "role": "perturbed",
        "base_tier": "human",
        "base_record_id": f"base:{rid}",
        "base_text": base,
        "candidate_text": cand,
        "perturbation": op,
        "perturbation_ops": list(ops) if ops is not None else [op],
        "n_injected_errors": n_errors,
        "complexity": "multi" if n_errors > 1 else "single",
        "perturbation_tier": tier,
        "annotations": {
            "label_status": status,
            "errors": [],
            "scores": None,
        },
    }


def _fixture_rows() -> list[dict]:
    return [
        _row(
            "a1:fr:human:rule_sparse_1", "fr", "perturbed", "rule_based", "sparse",
            "Le chat dort.", "Le chat dort x.", "char_typo",
        ),
        # Identical (lang, base_text, candidate_text) as the previous row -> deduped judge input.
        _row(
            "a1:fr:human:rule_sparse_2_dup", "fr", "perturbed", "rule_based", "sparse",
            "Le chat dort.", "Le chat dort x.", "char_typo",
        ),
        _row(
            "a1:fr:human:rule_medium", "fr", "perturbed", "rule_based", "medium",
            "Un chien court.", "Un chien x.", "word_drop+char_typo",
            ops=["word_drop", "char_typo"], n_errors=2,
        ),
        _row(
            "a1:de:human:rule_heavy", "de", "perturbed", "rule_based", "heavy",
            "Die Katze schlaft.", "Die Katze x.", "word_drop+char_typo+case_error",
            ops=["word_drop", "char_typo", "case_error"], n_errors=3,
        ),
        _row(
            "a1:fr:human:llm_sparse", "fr", "llm_perturbed", "llm", "sparse",
            "Le train part.", "le train part.", "llm_case",
        ),
        _row(
            "a1:en:human:llm_medium", "en", "llm_perturbed", "llm", "medium",
            "The river flows.", "The river x.", "llm_word_drop+llm_typo",
            ops=["llm_word_drop", "llm_typo"], n_errors=2,
        ),
        _row(
            "a1:es:human:llm_heavy", "es", "llm_perturbed", "llm", "heavy",
            "El sol brilla.", "El sol x.", "llm_case+llm_typo+llm_punct",
            ops=["llm_case", "llm_typo", "llm_punct"], n_errors=3,
        ),
    ]


def _dataset(base: Path, rows: list[dict], name: str = "tiny-perturb-tiers") -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(
        json.dumps({
            "name": name, "dataset_type": "triplets", "languages": ["en", "fr", "de", "es"],
        }),
        encoding="utf-8",
    )
    with (d / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return d


def _replay_backend(base: Path) -> ReplayBackend:
    responses = [
        ("fr", "Le chat dort.", "Le chat dort x.", []),
        ("fr", "Un chien court.", "Un chien x.", [_err("minor", "fluency/grammar")]),
        ("de", "Die Katze schlaft.", "Die Katze x.", [_err("major", "accuracy/omission")]),
        ("fr", "Le train part.", "le train part.", []),
        ("en", "The river flows.", "The river x.", [_err("minor", "fluency/grammar")]),
        ("es", "El sol brilla.", "El sol x.", [_err("critical", "accuracy/mistranslation")]),
    ]
    p = base / "perturbation-judge-replay.jsonl"
    lines = [
        json.dumps({
            "request_id": _rid(lang, src, tgt),
            "response": {"errors": errors},
        }, ensure_ascii=False)
        for lang, src, tgt, errors in responses
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ReplayBackend.from_file(p, model="replay-test", default_provider="replay")


def test_v4_config_preserves_v3_policies_and_applies_v4_deltas():
    v3 = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json").read_text(encoding="utf-8"))
    v4 = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v4.json").read_text(encoding="utf-8"))
    assert v4["name"] == "triplets-8lang-5docs-v4"
    assert v4["languages"] == v3["languages"] and v4["seed"] == 13
    assert v4["acquisition"] == v3["acquisition"]
    assert v4["llm"] == {**v3["llm"], "concurrency": 6}
    assert v4["multi_perturbation"] == v3["multi_perturbation"]
    assert v4["multi_perturbation"]["ne_swap_policy"] == "strict_v1"
    assert v4["multi_perturbation"]["text_policy"] == "strict_v1"
    assert v4["multi_perturbation"]["strength_tiers"] == {
        "sparse": {"errors": [1, 2], "count": 1000},
        "medium": {"errors": [3, 5], "count": 600, "distinct_sentences": True},
        "heavy": {"errors": [6, 8], "count": 300, "distinct_sentences": True},
    }
    assert v4["llm_perturbation"] == v3["llm_perturbation"]
    assert v4["llm_perturbation"]["strength_tiers"] == {
        "sparse": {"edits": [1, 2], "count": 80},
        "medium": {"edits": [3, 5], "count": 40},
        "heavy": {"edits": [6, 8], "count": 20},
    }
    rtt = v4["rtt_perturbation"]
    assert rtt["selection"]["density_tiers"] == {
        "light": {"fraction": [0.02, 0.05], "count": 1},
        "medium": {"fraction": [0.05, 0.1], "count": 1},
        "heavy": {"fraction": [0.1, 0.2], "count": 1},
    }
    assert rtt["types"]["single"]["count"] == 3
    assert rtt["types"]["low_resource"]["count"] == 3
    assert rtt["types"]["multi_hop"]["hops"] == [3, 4]
    assert rtt["types"] == v3["rtt_perturbation"]["types"] | {
        "single": {**v3["rtt_perturbation"]["types"]["single"], "count": 3},
        "low_resource": {**v3["rtt_perturbation"]["types"]["low_resource"], "count": 3},
    }
    assert v4["triplets"] == v3["triplets"]
    assert v4["triplets"]["exclude_noop_better"] is True
    assert v4["evaluation"] == {
        "sample_triplets": None,
        "sample_direct_pairs": None,
        "sample_seed": 13,
        "stratify_by": [
            "source_role", "positive_tier", "negative_complexity", "target_lang",
            "perturbation_tier", "rtt_type", "rtt_density_tier",
        ],
    }
    loaded = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang-5docs-v4.json")
    assert loaded["name"] == "triplets-8lang-5docs-v4"
    assert loaded["llm"]["concurrency"] == 6
    assert loaded["triplets"]["exclude_noop_better"] is True
    assert loaded["evaluation"]["stratify_by"] == v4["evaluation"]["stratify_by"]


def _minimal_row(rid: str, family: str, tier: str) -> dict:
    kind = "perturbed" if family == "rule_based" else "llm_perturbed"
    return {
        "record_id": rid,
        "lang": "fr",
        "candidate_kind": kind,
        "negative_family": family,
        "perturbation_tier": tier,
        "base_text": f"base {rid}",
        "candidate_text": f"cand {rid}",
    }


def test_perturbation_tier_sampling_stratified_caps_fewer_and_deterministic():
    specs = [
        ("rule_based", "sparse", 30),
        ("rule_based", "medium", 10),
        ("rule_based", "heavy", 5),
        ("llm", "sparse", 12),
        ("llm", "medium", 3),
        ("llm", "heavy", 2),
    ]
    rows = [
        _minimal_row(f"{family}:{tier}:r{i:03d}", family, tier)
        for family, tier, count in specs
        for i in range(count)
    ]
    selected, meta = ept.select_perturbation_sample(rows, per_stratum=25, max_rows=150, seed=13)
    assert meta["total_candidate_rows"] == len(rows)
    assert meta["selected_rows"] == 57 and meta["excluded_rows"] == len(rows) - 57
    assert meta["stratum_count"] == 6 and meta["per_stratum"] == 25 and meta["max_rows"] == 150
    counts: dict[str, int] = {}
    for row in selected:
        key = f"{row['negative_family']}:{row['perturbation_tier']}"
        counts[key] = counts.get(key, 0) + 1
    assert counts == {
        "rule_based:sparse": 25, "rule_based:medium": 10, "rule_based:heavy": 5,
        "llm:sparse": 12, "llm:medium": 3, "llm:heavy": 2,
    }
    assert meta["strata"]["rule_based:sparse"]["total"] == 30
    assert meta["strata"]["rule_based:sparse"]["selected_pre_cap"] == 25
    assert meta["strata"]["rule_based:sparse"]["selected"] == 25
    assert meta["strata"]["llm:heavy"]["selected"] == 2  # fewer than per_stratum -> all
    assert meta["selected_record_ids"] == [r["record_id"] for r in selected]
    # Dataset order is preserved after sampling.
    order = {r["record_id"]: i for i, r in enumerate(rows)}
    pos = [order[r["record_id"]] for r in selected]
    assert pos == sorted(pos)
    # Deterministic for the same seed; metadata is family/tier keyed.
    selected2, meta2 = ept.select_perturbation_sample(list(rows), per_stratum=25, max_rows=150, seed=13)
    assert [r["record_id"] for r in selected2] == [r["record_id"] for r in selected]
    assert meta2["selected_record_ids"] == meta["selected_record_ids"]
    assert meta2["strata"] == meta["strata"]
    assert "rule_based:sparse" in meta["strata"] and "llm:heavy" in meta["strata"]

    capped, cap_meta = ept.select_perturbation_sample(rows, per_stratum=25, max_rows=20, seed=13)
    assert len(capped) == 20 and cap_meta["selected_rows"] == 20
    assert sum(s["selected"] for s in cap_meta["strata"].values()) == 20
    # Round-robin across sorted strata: smaller strata are exhausted before larger ones.
    assert all(s["selected"] <= s["selected_pre_cap"] for s in cap_meta["strata"].values())
    assert cap_meta["strata"]["llm:heavy"]["selected"] == 2
    assert cap_meta["strata"]["llm:medium"]["selected"] == 3


def test_perturbation_prepare_blind_dedupe_and_metadata(tmp_path):
    rows = _fixture_rows()
    # Add non-eligible candidates to verify only perturbed/llm_perturbed rows are sampled.
    human = {
        "record_id": "a1:fr:human", "lang": "fr", "candidate_kind": "human",
        "negative_family": None, "base_text": "Le chat dort.", "candidate_text": "Le chat dort.",
    }
    rtt = {
        "record_id": "a1:fr:rtt", "lang": "fr", "candidate_kind": "rtt_perturbed",
        "negative_family": "rtt", "base_text": "Le chat dort.", "candidate_text": "Le chat dort y.",
        "perturbation_tier": "sparse",
    }
    d = _dataset(tmp_path, rows + [human, rtt])
    data = ept.load_perturbation_dataset(d)
    assert len(data["rows"]) == 9 and len(data["eval_rows"]) == 7
    prep = ept.prepare_perturbation_tier_evaluation(data)
    inp = prep["inputs_meta"]
    assert inp["candidate_rows_total"] == 9
    assert inp["eligible_perturbation_rows"] == 7
    assert inp["selected_rows"] == 7
    assert inp["total_occurrences"] == 7
    assert inp["unique_judge_inputs"] == 6
    assert inp["duplicates_collapsed"] == 1
    assert inp["blind"] is True and inp["sampling"]["selected_rows"] == 7
    assert prep["manifest"]["dataset_type"] == "triplets"
    # Prompt blindness: language names + SOURCE/TARGET only; metadata tokens never leak.
    for entry in prep["unique_inputs"].values():
        prompt = entry["user_prompt"]
        lang_name = evaluate.LANG_NAMES[entry["source_lang"]]
        assert f"Source language: {lang_name}" in prompt and f"Target language: {lang_name}" in prompt
        assert entry["source_lang"] == entry["target_lang"]
        assert entry["kind"] == "perturbation_tier"
        assert entry["request_id"] == evaluate.judge_request_id(entry["key"])
        for forbidden in (
            "rule_based", "llm_perturbed", "perturbation_tier", "sparse", "medium", "heavy",
            "char_typo", "llm_case", "gold", "pending", "a1:fr", "record_id", "negative_family",
        ):
            assert forbidden not in prompt, (forbidden, prompt)
    # Dedupe: the two identical rows collapse to one unique input carrying both occurrence ids.
    dup_key = evaluate.judge_input_key("fr", "fr", "Le chat dort.", "Le chat dort x.")
    assert dup_key in prep["unique_inputs"]
    assert prep["unique_inputs"][dup_key]["occurrences"] == 2
    assert set(prep["unique_inputs"][dup_key]["occurrence_ids"]) == {
        "a1:fr:human:rule_sparse_1", "a1:fr:human:rule_sparse_2_dup",
    }
    entries = [e for e in prep["entries"] if e["sub"]["judge_key"] == dup_key]
    assert len(entries) == 2
    assert all(e["negative_family"] == "rule_based" and e["perturbation_tier"] == "sparse" for e in entries)
    heavy = next(e for e in prep["entries"] if e["row"]["record_id"] == "a1:de:human:rule_heavy")
    assert heavy["op"] == "word_drop+char_typo+case_error"
    assert heavy["ops"] == ["word_drop", "char_typo", "case_error"]
    assert heavy["n_errors"] == 3 and heavy["negative_family"] == "rule_based"
    llm_heavy = next(e for e in prep["entries"] if e["row"]["record_id"] == "a1:es:human:llm_heavy")
    assert llm_heavy["n_errors"] == 3 and llm_heavy["negative_family"] == "llm"


def test_evaluate_perturbation_tiers_replay_metrics_artifacts_and_separation(tmp_path):
    rows = _fixture_rows()
    d = _dataset(tmp_path, rows)
    backend = _replay_backend(tmp_path)
    out = tmp_path / "eval-perturb-tiers"
    summary = ept.evaluate_perturbation_tier_dataset(
        d, backend, model="replay-test", concurrency=2, out_dir=out, max_attempts=1,
        cache_dir=tmp_path / "judge-cache", per_stratum=25, max_rows=150, sample_seed=13,
    )
    assert summary["blind"] is True and summary["judge_prompt_version"] == "judge-v1"
    assert summary["evaluation_scope"] == "stratified_candidate_perturbation_tiers"
    assert summary["sample_per_stratum"] == 25 and summary["sample_max_rows"] == 150
    assert summary["sample_seed"] == 13
    assert summary["inputs"]["selected_rows"] == 7 and summary["inputs"]["unique_judge_inputs"] == 6
    assert summary["inputs"]["duplicates_collapsed"] == 1
    assert summary["inputs"]["sampling"]["strata"]["rule_based:sparse"]["total"] == 2
    assert summary["blind_note"] and "no record id" in summary["blind_note"]
    u = summary["usage"]
    assert u["requests"] == 6 and u["accepted"] == 6 and u["failed"] == 0
    assert u["cached_hits"] == 0 and u["live_requests"] == 6
    assert u["cost_usd"] == 0.0 and u["cost_complete"] is True
    assert u["providers"] == ["replay"] and u["models"] == ["replay-test"]

    ov = summary["overall"]
    assert ov["n"] == 7 and ov["judged"] == 7 and ov["failed"] == 0
    assert ov["mean_penalty_total"] == 4.5714 and ov["median_penalty_total"] == 1.0
    assert ov["mean_error_count"] == 0.5714
    assert ov["flagged"] == 4 and ov["flagged_pct"] == 57.14
    assert ov["any_major_critical"] == 2 and ov["any_major_critical_pct"] == 28.57
    assert ov["major_rows"] == 2 and ov["major_pct"] == 28.57
    assert ov["any_accuracy_terminology"] == 2 and ov["any_accuracy_terminology_pct"] == 28.57
    assert ov["meaning_rows"] == 2 and ov["meaning_pct"] == 28.57
    assert ov["meaning_error_rate_pct"] == 28.57
    assert ov["major_plus_accuracy_terminology"] == 2
    assert ov["fluency_only"] == 2 and ov["fluency_only_pct"] == 28.57
    assert ov["clean"] == 3 and ov["clean_pct"] == 42.86
    assert ov["mean_accuracy_penalty"] == 4.2857
    assert ov["mean_fluency_penalty"] == 0.2857
    assert ov["mean_meaning_penalty"] == 4.2857

    by_family = {r["family"]: r for r in summary["by_family"]}
    assert set(by_family) == {"rule_based", "llm"}
    assert by_family["rule_based"]["n"] == 4 and by_family["rule_based"]["judged"] == 4
    assert by_family["rule_based"]["mean_penalty_total"] == 1.5
    assert by_family["rule_based"]["meaning_rows"] == 1
    assert by_family["rule_based"]["major_rows"] == 1
    assert by_family["rule_based"]["clean"] == 2
    assert by_family["llm"]["n"] == 3 and by_family["llm"]["mean_penalty_total"] == 8.6667
    assert by_family["llm"]["meaning_rows"] == 1 and by_family["llm"]["clean"] == 1

    by_tier = {r["perturbation_tier"]: r for r in summary["by_tier"]}
    assert set(by_tier) == {"sparse", "medium", "heavy"}
    assert by_tier["sparse"]["n"] == 3 and by_tier["sparse"]["mean_penalty_total"] == 0.0
    assert by_tier["medium"]["n"] == 2 and by_tier["medium"]["mean_penalty_total"] == 1.0
    assert by_tier["heavy"]["n"] == 2 and by_tier["heavy"]["mean_penalty_total"] == 15.0

    by_ft = {(r["family"], r["perturbation_tier"]): r for r in summary["by_family_tier"]}
    assert set(by_ft) == {
        ("rule_based", "sparse"), ("rule_based", "medium"), ("rule_based", "heavy"),
        ("llm", "sparse"), ("llm", "medium"), ("llm", "heavy"),
    }
    assert by_ft[("rule_based", "sparse")]["n"] == 2
    assert by_ft[("rule_based", "heavy")]["mean_penalty_total"] == 5.0
    assert by_ft[("llm", "heavy")]["mean_penalty_total"] == 25.0

    by_op = {r["op"]: r for r in summary["by_op"]}
    assert by_op["char_typo"]["n"] == 2
    assert by_op["word_drop+char_typo"]["n"] == 1
    assert by_op["llm_case"]["n"] == 1
    by_n = {r["n_errors"]: r for r in summary["by_n_errors"]}
    assert by_n[1]["n"] == 3 and by_n[2]["n"] == 2 and by_n[3]["n"] == 2
    by_lang = {r["lang"]: r for r in summary["by_lang"]}
    assert set(by_lang) == {"fr", "de", "en", "es"}
    by_status = {r["label_status"]: r for r in summary["by_label_status"]}
    assert by_status["gold_by_construction"]["n"] == 4
    assert by_status["llm_generated_pending_audit"]["n"] == 3
    assert "negative_family='rule_based'" in summary["gold_vs_pending_note"]
    assert "NOT human gold" in summary["gold_vs_pending_note"]

    # Artifacts and per-row metadata.
    assert (out / "results" / "perturbation_tiers.jsonl").exists()
    result_rows = [
        json.loads(line) for line in (out / "results" / "perturbation_tiers.jsonl")
        .read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(result_rows) == 7
    by_id = {r["record_id"]: r for r in result_rows}
    dup1, dup2 = by_id["a1:fr:human:rule_sparse_1"], by_id["a1:fr:human:rule_sparse_2_dup"]
    assert dup1["judge_key"] == dup2["judge_key"] and dup1["request_id"] == dup2["request_id"]
    assert dup1["judged"] is True and dup2["judged"] is True
    assert dup1["penalty_total"] == 0.0 and dup1["clean"] is True
    assert all(r["judged"] for r in result_rows)
    assert all(
        r["gold_by_construction"] is (r["candidate_kind"] == "perturbed")
        and r["pending_audit"] is (r["candidate_kind"] == "llm_perturbed")
        for r in result_rows
    )
    heavy = by_id["a1:de:human:rule_heavy"]
    assert heavy["negative_family"] == "rule_based" and heavy["perturbation_tier"] == "heavy"
    assert heavy["op"] == "word_drop+char_typo+case_error"
    assert heavy["ops"] == ["word_drop", "char_typo", "case_error"]
    assert heavy["n_errors"] == 3
    assert heavy["judge_score"]["penalty_total"] == 5.0
    assert heavy["any_major_critical"] is True and heavy["any_accuracy_terminology"] is True
    heavy_llm = by_id["a1:es:human:llm_heavy"]
    assert heavy_llm["negative_family"] == "llm"
    assert heavy_llm["label_status"] == "llm_generated_pending_audit"
    assert heavy_llm["pending_audit"] is True and heavy_llm["gold_by_construction"] is False
    assert heavy_llm["judge_score"]["penalty_total"] == 25.0
    assert heavy_llm["source_lang"] == "es" and heavy_llm["target_lang"] == "es"
    assert heavy_llm["source_text"] == "El sol brilla." and heavy_llm["target_text"] == "El sol x."
    assert heavy_llm["provenance"]["provider"] == "replay"

    usage_doc = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert usage_doc["usage"]["requests"] == 6 and usage_doc["inputs"]["selected_rows"] == 7
    assert usage_doc["budget"]["stopped"] is False
    assert (out / "summary.json").exists() and (out / "judge_calls.jsonl").exists()
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    for token in (
        "Overall perturbation-tier judge-proxy metrics", "By family",
        "By perturbation tier", "By family x perturbation tier", "By perturbation op",
        "By injected error count", "By language", "By label status",
        "rule_based", "llm", "NOT human gold", "Stratified sample",
    ):
        assert token in md, token
    assert summary["cumulative_usage"]["billed_calls"] == 0


class _CostBackend:
    name = "openai"
    model = "gpt-6-luna"

    def __init__(self, cost_usd: float = 1.0, *, cached: bool = False):
        self.cost_usd = cost_usd
        self.cached = cached
        self.calls = 0

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None,
                      max_semantic_retries=None, max_output_tokens=None):
        self.calls += 1
        usage = (
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0,
             "cache_write_tokens": 0, "reasoning_tokens": 0}
            if self.cached else
            {"input_tokens": 1000, "output_tokens": 10, "total_tokens": 1010, "cached_input_tokens": 0,
             "cache_write_tokens": 990, "reasoning_tokens": 0}
        )
        return ChatResponse(
            request_id=request_id, text='{"errors": []}', parsed={"errors": []}, model="gpt-6-luna",
            usage=usage, cost_usd=0.0 if self.cached else self.cost_usd, cached=self.cached,
            attempts=0 if self.cached else 1, latency_sec=0.0, provider="openai",
        )


class _AlwaysFailBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self):
        self.calls = 0

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None,
                      max_semantic_retries=None, max_output_tokens=None):
        self.calls += 1
        raise LLMError("simulated perturbation judge failure")


def test_perturbation_tier_budget_guard_records_unexecuted_honestly(tmp_path):
    d = _dataset(tmp_path, _fixture_rows())
    out = tmp_path / "eval-budget"
    backend = _CostBackend(cost_usd=1.0)
    summary = ept.evaluate_perturbation_tier_dataset(
        d, backend, model="gpt-6-luna", concurrency=1, out_dir=out, max_attempts=1,
        max_cost_usd=0.5, max_consecutive_failures=None,
    )
    assert backend.calls == 1
    u = summary["usage"]
    assert u["requests"] == 6 and u["accepted"] == 1 and u["failed"] == 5
    assert u["input_tokens"] == 1000 and u["output_tokens"] == 10 and u["total_tokens"] == 1010
    assert u["cost_usd"] == 1.0 and u["cost_complete"] is True and u["cached_hits"] == 0
    b = summary["budget"]
    assert b["stopped"] is True and "exceeded cap" in b["stopped_reason"]
    assert b["live_cost_usd"] == 1.0 and b["executed_keys"] == 1 and b["unexecuted_keys"] == 5
    assert sum(1 for f in summary["failures"] if f.get("stopped")) == 5
    # Both rows sharing the executed deduped judge key are judged; the other five rows are not.
    assert summary["overall"]["n"] == 7 and summary["overall"]["judged"] == 2 and summary["overall"]["failed"] == 5
    ledger = [
        json.loads(line) for line in (out / "judge_calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger) == 1 and ledger[0]["status"] == "accepted" and ledger[0]["cost_usd"] == 1.0
    assert ledger[0]["usage"]["total_tokens"] == 1010
    assert summary["cumulative_usage"]["billed_calls"] == 1
    assert summary["cumulative_usage"]["cost_usd"] == 1.0
    md = (out / "summary_tables.md").read_text(encoding="utf-8")
    assert "**Failures: 5**" in md and "stopped=True" in md


def test_perturbation_tier_failure_guard_stops_submissions_and_records_rows(tmp_path):
    d = _dataset(tmp_path, _fixture_rows())
    out = tmp_path / "eval-fail"
    backend = _AlwaysFailBackend()
    summary = ept.evaluate_perturbation_tier_dataset(
        d, backend, model="fake-model", concurrency=1, out_dir=out, max_attempts=1,
        max_cost_usd=2.0, max_consecutive_failures=1,
    )
    assert backend.calls == 1
    u = summary["usage"]
    assert u["requests"] == 6 and u["accepted"] == 0 and u["failed"] == 6
    assert summary["overall"]["n"] == 7 and summary["overall"]["judged"] == 0 and summary["overall"]["failed"] == 7
    assert len(summary["failures"]) == 6
    b = summary["budget"]
    assert b["stopped"] is True and "consecutive failed judge calls" in b["stopped_reason"]
    assert b["executed_keys"] == 1 and b["unexecuted_keys"] == 5
    assert sum(1 for f in summary["failures"] if f.get("stopped")) == 5
    assert sum(1 for f in summary["failures"] if "simulated perturbation judge failure" in str(f["error"])) == 1
    result_rows = [
        json.loads(line) for line in (out / "results" / "perturbation_tiers.jsonl")
        .read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(result_rows) == 7
    assert all(not r["judged"] and (r["failure"] or r["stopped"]) for r in result_rows)


def test_perturbation_tier_cached_hits_accounted_without_live_billing_or_ledger(tmp_path):
    d = _dataset(tmp_path, _fixture_rows())
    out = tmp_path / "eval-cache"
    backend = _CostBackend(cost_usd=1.0, cached=True)
    summary = ept.evaluate_perturbation_tier_dataset(
        d, backend, model="gpt-6-luna", concurrency=1, out_dir=out, max_attempts=1,
        max_cost_usd=0.5, max_consecutive_failures=None,
    )
    assert backend.calls == 6
    u = summary["usage"]
    assert u["requests"] == 6 and u["accepted"] == 6 and u["failed"] == 0
    assert u["cached_hits"] == 6 and u["live_requests"] == 0
    assert u["cost_usd"] == 0.0 and u["cost_complete"] is True
    assert summary["overall"]["judged"] == 7
    b = summary["budget"]
    assert b["stopped"] is False and b["live_cost_usd"] == 0.0
    assert b["executed_keys"] == 6 and b["unexecuted_keys"] == 0
    assert (out / "judge_calls.jsonl").read_text(encoding="utf-8").strip() == ""
    assert summary["cumulative_usage"]["billed_calls"] == 0
