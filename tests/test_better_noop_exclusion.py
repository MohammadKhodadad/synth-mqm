"""Offline tests for P1-5 no-op BETTER rejection, human fallback and validator policy."""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_perturbation_triplets import _FakeLLMBackend, _llm_cfg  # noqa: E402
from test_perturbation_strength_tiers import _resync  # noqa: E402
from test_triplets import (  # noqa: E402
    LANGS,
    TEXTS,
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
)

from synth_mqm import triplets  # noqa: E402
from synth_mqm.improve import (  # noqa: E402
    build_improved_row,
    is_eligible_better_row,
    validate_improve_payload,
)
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION  # noqa: E402
from synth_mqm.rtt_perturb import _eligible_rtt_bases  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _write_mixed_improve_fixture(
    tmp_path: Path,
    *,
    titles: tuple[str, ...] = ("Test Article",),
    zero_langs: set[str] | None = None,
) -> Path:
    """Replay improve responses: effective minimal edit for most docs, zero edits for zero_langs."""
    zero = set(zero_langs or ())
    entries = []
    for title in titles:
        slug = title.lower().replace(" ", "-")
        aid = f"en:{slug}"
        for lg in LANGS:
            if lg == "en":
                continue
            did = f"{aid}:{lg}"
            rid = f"improve:en2{lg}:{did}:{IMPROVE_PROMPT_VERSION}"
            target = TEXTS[title][lg]
            if lg in zero:
                payload = {"doc_id": did, "improved_text": target, "edits": []}
            else:
                orig = target[:12]
                new = orig + " "
                payload = {
                    "doc_id": did, "improved_text": target.replace(orig, new, 1),
                    "edits": [{
                        "original": orig, "improved": new, "category": "fluency/grammar",
                        "severity": "minor", "reason": "test minimal edit",
                    }],
                }
            entries.append({"request_id": rid, "response": payload})
    fixture = tmp_path / "noop_replay.jsonl"
    fixture.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8"
    )
    return fixture


def _policy_patch() -> dict:
    ops = ["char_typo", "word_drop", "num_swap", "punct_add"]
    return {
        "multi_perturbation": {
            "enabled": True, "counts": {"1": "all"}, "ops": ops, "seed": 13,
        },
        "triplets": {
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 12, "negatives_per_positive": 2,
            "negative_ops": ops,
        },
    }


def _build_noop_policy_toy(tmp_path: Path, monkeypatch, build_dir: str = "out_noop_policy") -> Path:
    fixture = _write_mixed_improve_fixture(tmp_path, zero_langs={"de", "fr"})
    return _build_toy(
        tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir=build_dir,
        patch=_policy_patch(),
    )


def test_improve_noop_validator_eligibility_helper_and_config(tmp_path):
    target = "The cost was 25 in 1990.\n\nThe second paragraph stays here."
    doc = {
        "doc_id": "d1", "source_lang": "en", "target_lang": "is", "source_text": "src",
        "target_text": target, "meta": {"sourceTitle": "S", "targetTitle": "T"}, "stats": {},
    }
    valid_payload = {
        "doc_id": "d1", "improved_text": target.replace("25", "30", 1),
        "edits": [{
            "original": "25", "improved": "30", "category": "accuracy/mistranslation",
            "severity": "major", "reason": "source says 30",
        }],
    }
    ok, problems, info = validate_improve_payload(valid_payload, target, "d1")
    assert ok, problems and info["no_op_better"] is False
    row = build_improved_row("en2is", doc, valid_payload, info, provenance={
        "provider": "replay", "model": "replay", "request_id": "r", "cached": False,
    })
    assert row["no_op_better"] is False and is_eligible_better_row(row) is True

    for zero_payload in (
        {"doc_id": "d1", "improved_text": target, "edits": []},
        {"doc_id": "d1", "edits": []},
        {"doc_id": "d1", "edits": [{
            "original": "25", "improved": "25", "category": "accuracy/mistranslation",
            "severity": "major", "reason": "keep",
        }]},
    ):
        okz, probsz, infoz = validate_improve_payload(zero_payload, target, "d1")
        assert not okz and any(
            "no_effective_edits" in p or "no_op_better_rejected" in p for p in probsz
        ), probsz
        assert infoz["no_op_better"] is True
        assert infoz["rejection_reason"] == "no_op_better_rejected"
    ok_legacy, probs_legacy, info_legacy = validate_improve_payload(
        {"doc_id": "d1", "improved_text": target, "edits": []}, target, "d1",
        exclude_noop_better=False,
    )
    assert ok_legacy, probs_legacy and info_legacy["no_op_better"] is True
    zero_row = build_improved_row("en2is", doc, {
        "doc_id": "d1", "improved_text": target, "edits": [],
    }, info_legacy, provenance={"provider": "replay"})
    assert zero_row["no_op_better"] is True and is_eligible_better_row(zero_row) is False

    for bad_row in (
        {**row, "no_op_better": True},
        {**row, "no_op_better": "no"},
        {**row, "edits": []},
        {**row, "edits": [{"original": "25", "improved": "25"}]},
        {**row, "candidate_text": row["default_text"]},
        {**row, "validation": {"n_edits": 0}},
        {**row, "validation": {"valid_edits_applied": 0}},
    ):
        assert is_eligible_better_row(bad_row) is False, bad_row
    assert is_eligible_better_row(row, human_text=row["candidate_text"] + "x") is True
    assert is_eligible_better_row(row, human_text=row["candidate_text"]) is False
    legacy_valid = {
        "record_id": "a1:fr:better", "candidate_kind": "better",
        "candidate_text": "BFR", "default_text": "HFR",
    }
    assert is_eligible_better_row(legacy_valid) is True
    assert is_eligible_better_row({**legacy_valid, "candidate_text": "HFR"}) is False
    assert is_eligible_better_row({**legacy_valid, "base_text": "BFR"}) is False

    # Config: default true, v3 explicit true, v1/v2 raw unchanged, false allowed, bad values rejected.
    v3_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json").read_text(encoding="utf-8"))
    v2_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang.json").read_text(encoding="utf-8"))
    v1_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v1.json").read_text(encoding="utf-8"))
    assert v3_raw["triplets"]["exclude_noop_better"] is True
    assert "exclude_noop_better" not in v2_raw["triplets"]
    assert "exclude_noop_better" not in v1_raw["triplets"]
    default_cfg = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang.json")
    assert default_cfg["triplets"]["exclude_noop_better"] is True
    v3_cfg = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json")
    assert v3_cfg["triplets"]["exclude_noop_better"] is True
    raw = {
        "name": "cfg", "languages": list(LANGS), "seed": 13,
        "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
        "triplets": {
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "negatives_per_positive": 2,
            "negative_ops": ["char_typo", "word_drop"],
        },
        "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    assert triplets.load_triplets_config(p)["triplets"]["exclude_noop_better"] is True
    raw_false = copy.deepcopy(raw)
    raw_false["triplets"]["exclude_noop_better"] = False
    p.write_text(json.dumps(raw_false), encoding="utf-8")
    assert triplets.load_triplets_config(p)["triplets"]["exclude_noop_better"] is False
    for bad in ("yes", 1, None, []):
        raw_bad = copy.deepcopy(raw)
        raw_bad["triplets"]["exclude_noop_better"] = bad
        p.write_text(json.dumps(raw_bad), encoding="utf-8")
        with pytest.raises(ValueError, match="exclude_noop_better"):
            triplets.load_triplets_config(p)


def test_triplet_build_rejects_zero_edit_better_and_falls_back_to_human(tmp_path, monkeypatch):
    validator = _load_validator()
    out = _build_noop_policy_toy(tmp_path, monkeypatch)
    assert validator.validate(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    triplets_rows = _jsonl(out / "triplets.jsonl")
    failures = _jsonl(out / "failures.jsonl")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    zero_ids = {"en:test-article:de:better", "en:test-article:fr:better"}
    better_rows = [r for r in rows if r.get("candidate_kind") == "better"]
    assert {r["record_id"] for r in better_rows}.isdisjoint(zero_ids)
    assert len(better_rows) == 5
    assert all(r.get("no_op_better") is False for r in better_rows)
    zero_fail = [
        f for f in failures if f.get("kind") == "improve" and f.get("status") == "rejected"
    ]
    assert len(zero_fail) == 2
    assert all(f.get("reason") == "no_op_better_rejected" and f.get("no_op_better") is True for f in zero_fail)
    assert {f["doc_id"] for f in zero_fail} == {
        "en:test-article:de", "en:test-article:fr",
    }

    assert manifest["config"]["exclude_noop_better"] is True
    b = manifest["better"]
    assert b["expected"] == 7 and b["accepted"] == 5 and b["rejected"] == 2
    assert b["exclude_noop_better"] is True
    assert b["no_op_rejected"] == 2
    assert b["no_op_rejected_by_lang"] == {"de": 1, "fr": 1}
    assert b["accepted_by_lang"] == {"pt": 1, "es": 1, "zh": 1, "ja": 1, "ru": 1}
    assert "no_op_better_rejected" in manifest["better"]["note"]
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    reader = (out / "reader.html").read_text(encoding="utf-8")
    assert "triplets.exclude_noop_better=true" in report and "no_op_better_rejected" in report
    assert "triplets.exclude_noop_better=true" in reader and "no_op_better_rejected" in reader

    # Zero-edit docs have no better base negatives; human negatives remain.
    neg_rows = [
        r for r in rows if r.get("candidate_kind") in ("perturbed", "llm_perturbed", "rtt_perturbed")
    ]
    zero_langs = {"de", "fr"}
    assert not [
        r for r in neg_rows
        if r.get("lang") in zero_langs and r.get("base_tier") == "better"
    ]
    assert not [
        r for r in neg_rows if str(r.get("base_record_id")) in zero_ids
    ]
    for lg in zero_langs:
        assert [r for r in neg_rows if r.get("lang") == lg and r.get("base_tier") == "human"], lg

    # Triplets fallback to human role/tier for zero-edit docs and never reference no-op better IDs.
    for t in triplets_rows:
        if t.get("source_lang") in zero_langs:
            assert t.get("source_role") != "better", t["triplet_id"]
        if t.get("target_lang") in zero_langs:
            assert t.get("positive_tier") != "better", t["triplet_id"]
        assert t.get("source_record_id") not in zero_ids
        assert t.get("positive_record_id") not in zero_ids
    used_pairs = {(t["source_lang"], t["target_lang"]) for t in triplets_rows}
    assert any(s in zero_langs or t in zero_langs for s, t in used_pairs)


def test_unit_human_fallback_for_triplet_llm_rtt_and_deterministic_bases():
    langs = ["en", "fr", "de"]
    aid = "a1"

    def _doc(lg: str) -> dict:
        return {
            "doc_id": f"{aid}:{lg}", "title": f"{lg}-title",
            "url": f"https://{lg}.wikipedia.org/wiki/{aid}",
            "revision_id": 1, "timestamp": "2026-01-01T00:00:00Z",
        }

    anchors = [{"anchor_id": aid, "topic": "t", "docs": {lg: _doc(lg) for lg in langs}}]
    human_text = {"en": "EN", "fr": "HFR", "de": "HDE"}
    human_by_id = {
        f"{aid}:{lg}:human": {
            "record_id": f"{aid}:{lg}:human", "candidate_text": human_text[lg],
            "candidate_kind": "human", "base_tier": "human", "lang": lg,
        }
        for lg in langs
    }
    valid_better_fr = {
        "record_id": f"{aid}:fr:better", "candidate_text": "BFR", "default_text": "HFR",
        "base_text": "HFR", "candidate_kind": "better", "base_tier": "better",
        "no_op_better": False, "edits": [{"original": "H", "improved": "B"}],
        "validation": {"n_edits": 1, "valid_edits_applied": 1},
    }
    noop_better_de = {
        "record_id": f"{aid}:de:better", "candidate_text": "HDE", "default_text": "HDE",
        "base_text": "HDE", "candidate_kind": "better", "base_tier": "better",
        "no_op_better": True, "edits": [],
        "validation": {"n_edits": 0, "valid_edits_applied": 0},
    }
    better_by_id = {
        valid_better_fr["record_id"]: valid_better_fr,
        noop_better_de["record_id"]: noop_better_de,
    }

    # Triplets: no better source/positive for de; fr better still available; human remains.
    cfg_trip = {"triplets": {
        "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
        "pairs_per_anchor": 4, "negatives_per_positive": 2,
        "multi_negatives_per_positive": 0, "rtt_negatives_per_positive": 0,
        "negative_ops": ["char_typo", "word_drop"],
    }}
    pairs = [
        {"anchor_id": aid, "source_lang": "fr", "target_lang": "de"},
        {"anchor_id": aid, "source_lang": "de", "target_lang": "fr"},
    ]
    trips, pairs_meta, _ = triplets.build_triplets(
        anchors, langs, pairs, human_by_id, better_by_id, [], cfg_trip, 13,
    )
    assert trips == []
    by_pair = {(p["source_lang"], p["target_lang"]): p for p in pairs_meta}
    fr_de = by_pair[("fr", "de")]
    assert fr_de["source_roles"] == ["human", "better"]
    assert fr_de["positive_tiers"] == ["human"]  # de better is no-op/missing
    de_fr = by_pair[("de", "fr")]
    assert de_fr["source_roles"] == ["human"]  # de better is no-op/missing
    assert de_fr["positive_tiers"] == ["human", "better"]
    assert all(c["source_record_id"] != noop_better_de["record_id"] for p in pairs_meta for c in p["combos"])
    assert all(c["positive_record_id"] != noop_better_de["record_id"] for p in pairs_meta for c in p["combos"])

    # LLM perturbation bases: better tier uses valid fr better, de falls back to human de.
    docs = {lg: {"doc_id": f"en:test-article:{lg}", "text": TEXTS["Test Article"][lg], "title": "Test Article",
                 "url": _doc(lg)["url"], "revision_id": 1, "timestamp": _doc(lg)["timestamp"]}
            for lg in langs}
    llm_anchors = [{"anchor_id": "en:test-article", "topic": "t", "docs": docs}]
    llm_base_rows = []
    for lg in langs:
        llm_base_rows.append({
            "record_id": f"en:test-article:{lg}:human", "anchor_id": "en:test-article",
            "lang": lg, "base_tier": "human", "doc_id": f"en:test-article:{lg}",
            "candidate_kind": "human", "candidate_text": docs[lg]["text"],
            "topic": "t", "title": "Test Article", "url": docs[lg]["url"],
            "revision_id": 1, "timestamp": docs[lg]["timestamp"],
        })
    fr_text = TEXTS["Second Article"]["fr"]
    llm_base_rows.append({
        **llm_base_rows[1], "record_id": "en:test-article:fr:better", "base_tier": "better",
        "candidate_kind": "better", "candidate_text": fr_text, "default_text": docs["fr"]["text"],
        "base_text": docs["fr"]["text"], "edits": [{"original": "x", "improved": "y"}],
        "validation": {"n_edits": 1, "valid_edits_applied": 1}, "no_op_better": False,
    })
    llm_base_rows.append({
        **llm_base_rows[2], "record_id": "en:test-article:de:better", "base_tier": "better",
        "candidate_kind": "better", "candidate_text": docs["de"]["text"],
        "default_text": docs["de"]["text"], "base_text": docs["de"]["text"],
        "edits": [], "validation": {"n_edits": 0, "valid_edits_applied": 0},
        "no_op_better": True,
    })
    llm_rows, llm_info = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), llm_anchors, llm_base_rows, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": "all"}, verify=False, base_tier="better")},
        13,
    )
    assert llm_info["base_rows_total"] == 3
    assert {r["base_record_id"] for r in llm_rows} == {
        "en:test-article:en:human", "en:test-article:fr:better", "en:test-article:de:human",
    }
    assert all(r["base_record_id"] not in ("en:test-article:fr:human", "en:test-article:de:better")
               for r in llm_rows)
    # both base_tier excludes no-op better too
    _, llm_info_both = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), llm_anchors, llm_base_rows, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": 0}, base_tier="both")},
        13, no_llm=True,
    )
    assert llm_info_both["base_rows_total"] == 4  # 3 human + valid fr better (no de no-op)

    # RTT bases: same human fallback; both excludes no-op better.
    rtt_better = {d["doc_id"]: d for d in _eligible_rtt_bases(llm_base_rows, "better")}
    assert [b["record_id"] for b in rtt_better["en:test-article:fr"]["bases"]] == [
        "en:test-article:fr:better"
    ]
    assert [b["record_id"] for b in rtt_better["en:test-article:de"]["bases"]] == [
        "en:test-article:de:human"
    ]
    rtt_both = {d["doc_id"]: d for d in _eligible_rtt_bases(llm_base_rows, "both")}
    assert [b["record_id"] for b in rtt_both["en:test-article:de"]["bases"]] == [
        "en:test-article:de:human"
    ]
    rtt_human = {d["doc_id"]: d for d in _eligible_rtt_bases(llm_base_rows, "human")}
    assert all(
        all(b["base_tier"] == "human" for b in d["bases"]) for d in rtt_human.values()
    )

    # Deterministic negatives: no negatives generated from no-op better base; human negatives remain.
    det_anchors, det_base_rows = llm_anchors, llm_base_rows
    det_rows, det_info = triplets.build_negative_rows(
        det_anchors, det_base_rows, langs,
        {"triplets": {"negative_ops": ["char_typo", "word_drop", "num_swap"]}}, 13,
    )
    assert det_rows
    assert all(r["base_record_id"] != "en:test-article:de:better" for r in det_rows)
    assert not [r for r in det_rows if r.get("lang") == "de" and r.get("base_tier") == "better"]
    assert [r for r in det_rows if r.get("lang") == "de" and r.get("base_tier") == "human"]
    assert [r for r in det_rows if r.get("lang") == "fr" and r.get("base_tier") == "better"]


def test_validator_policy_tamper_report_and_legacy_compatibility(tmp_path, monkeypatch):
    validator = _load_validator()
    out = _build_noop_policy_toy(tmp_path, monkeypatch, build_dir="out_policy_base")
    assert validator.validate(out) == []
    valid_better_id = "en:test-article:es:better"

    def _mut_rows(d: Path, mutate) -> None:
        rs = _jsonl(d / "candidates.jsonl")
        mutate(rs)
        _write_jsonl(d / "candidates.jsonl", rs)
        _resync(d)

    def _zero_better(r: dict) -> None:
        r["candidate_text"] = r["default_text"]
        r["edits"] = []
        if isinstance(r.get("validation"), dict):
            r["validation"]["n_edits"] = 0
            r["validation"]["valid_edits_applied"] = 0

    # 1) zero-edit better row in a policy dataset (marker still false) -> ineligible row error.
    d1 = _copy(out, tmp_path / "tamper_zero_better")
    _mut_rows(d1, lambda rs: _zero_better(next(r for r in rs if r["record_id"] == valid_better_id)))
    e1 = validator.validate(d1)
    assert any("ineligible/no-op better row" in e for e in e1), e1[:12]

    # 2) marker true / wrong type / missing marker.
    d2 = _copy(out, tmp_path / "tamper_marker_true")
    _mut_rows(d2, lambda rs: next(
        r for r in rs if r["record_id"] == valid_better_id
    ).update({"no_op_better": True}))
    e2 = validator.validate(d2)
    assert any("ineligible/no-op better row" in e for e in e2), e2[:12]

    d3 = _copy(out, tmp_path / "tamper_marker_type")
    _mut_rows(d3, lambda rs: next(
        r for r in rs if r["record_id"] == valid_better_id
    ).update({"no_op_better": "yes"}))
    e3 = validator.validate(d3)
    assert any("no_op_better must be boolean" in e for e in e3), e3[:12]

    d4 = _copy(out, tmp_path / "tamper_marker_missing")
    _mut_rows(d4, lambda rs: next(
        r for r in rs if r["record_id"] == valid_better_id
    ).pop("no_op_better", None))
    e4 = validator.validate(d4)
    assert any("missing boolean no_op_better marker" in e for e in e4), e4[:12]

    # 3) triplet positive/source pointing at a no-op/ineligible better row.
    d5 = _copy(out, tmp_path / "tamper_triplet_refs")
    _mut_rows(d5, lambda rs: _zero_better(next(r for r in rs if r["record_id"] == valid_better_id)))
    ts = _jsonl(d5 / "triplets.jsonl")
    ts[0]["positive_record_id"] = valid_better_id
    ts[0]["source_record_id"] = valid_better_id
    _write_jsonl(d5 / "triplets.jsonl", ts)
    _resync(d5)
    e5 = validator.validate(d5)
    assert any("positive_record_id" in e and "ineligible/no-op better row" in e for e in e5), e5[:20]
    assert any("source_record_id" in e and "ineligible/no-op better row" in e for e in e5), e5[:20]

    # 4) negative row whose base_record_id references a no-op/ineligible better row.
    d6 = _copy(out, tmp_path / "tamper_negative_base")
    _mut_rows(d6, lambda rs: _zero_better(next(r for r in rs if r["record_id"] == valid_better_id)))
    rs6 = _jsonl(d6 / "candidates.jsonl")
    neg6 = next(
        (r for r in rs6 if r.get("base_record_id") == valid_better_id),
        next(r for r in rs6 if r.get("candidate_kind") == "perturbed"),
    )
    neg6["base_record_id"] = valid_better_id
    _write_jsonl(d6 / "candidates.jsonl", rs6)
    _resync(d6)
    e6 = validator.validate(d6)
    assert any("negative row references ineligible/no-op better base" in e for e in e6), e6[:20]

    # 5) manifest policy mismatch / extra / missing and no_op count mismatch.
    def _tamper_manifest(name: str, mutate) -> list[str]:
        dm = _copy(out, tmp_path / name)
        m = json.loads((dm / "manifest.json").read_text(encoding="utf-8"))
        mutate(m)
        (dm / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        return validator.validate(dm)

    em = _tamper_manifest("tamper_manifest_missing_cfg", lambda m: m["config"].pop("exclude_noop_better", None))
    assert any("manifest better.exclude_noop_better" in e or "config.exclude_noop_better" in e for e in em), em[:12]
    em = _tamper_manifest("tamper_manifest_bad_cfg", lambda m: m["config"].update({"exclude_noop_better": "yes"}))
    assert any("config.exclude_noop_better invalid" in e for e in em), em[:12]
    em = _tamper_manifest("tamper_manifest_missing_better", lambda m: m["better"].pop("exclude_noop_better", None))
    assert any("manifest better.exclude_noop_better missing" in e for e in em), em[:12]
    em = _tamper_manifest("tamper_manifest_mismatch", lambda m: m["better"].update({"exclude_noop_better": False}))
    assert any("manifest better.exclude_noop_better" in e and "!=" in e for e in em), em[:12]
    em = _tamper_manifest("tamper_manifest_count", lambda m: m["better"].update({"no_op_rejected": 1}))
    assert any("manifest better.no_op_rejected" in e and "!=" in e for e in em), em[:12]
    em = _tamper_manifest("tamper_manifest_bylang", lambda m: m["better"].update({"no_op_rejected_by_lang": {}}))
    assert any("manifest better.no_op_rejected_by_lang" in e for e in em), em[:12]

    # 6) report/reader policy note tamper.
    dr = _copy(out, tmp_path / "tamper_report_note")
    p = dr / "REPORT.md"
    p.write_text(p.read_text(encoding="utf-8").replace("triplets.exclude_noop_better=true", "policy-off"), encoding="utf-8")
    er = validator.validate(dr)
    assert any("REPORT.md missing no-op BETTER exclusion policy note" in e for e in er), er[:12]
    drd = _copy(out, tmp_path / "tamper_reader_note")
    p = drd / "reader.html"
    p.write_text(p.read_text(encoding="utf-8").replace("triplets.exclude_noop_better=true", "policy-off"), encoding="utf-8")
    erd = validator.validate(drd)
    assert any("reader.html missing no-op BETTER exclusion policy note" in e for e in erd), erd[:12]

    # 7) legacy compatibility: stripping policy/markers/counts yields a valid legacy dataset and
    # accepts legacy zero-edit better rows; extra manifest policy key is rejected.
    dl = _copy(out, tmp_path / "legacy_strip")
    rsl = _jsonl(dl / "candidates.jsonl")
    for r in rsl:
        if r.get("candidate_kind") == "better":
            r.pop("no_op_better", None)
    _write_jsonl(dl / "candidates.jsonl", rsl)
    _resync(dl)
    ml = json.loads((dl / "manifest.json").read_text(encoding="utf-8"))
    ml["config"].pop("exclude_noop_better", None)
    for key in ("exclude_noop_better", "no_op_rejected", "no_op_rejected_by_lang"):
        ml["better"].pop(key, None)
    (dl / "manifest.json").write_text(json.dumps(ml, ensure_ascii=False, indent=2), encoding="utf-8")
    assert validator.validate(dl) == []
    # Existing legacy v2 dataset (no policy key/markers, 5 zero-edit better rows, legacy triplets
    # referencing them) remains accepted unchanged when present locally.
    v2_dir = REPO / "data" / "datasets" / "triplets-8lang-5docs-v2"
    if v2_dir.exists():
        assert validator.validate(v2_dir) == []
    dlextra = _copy(dl, tmp_path / "legacy_extra_policy")
    me = json.loads((dlextra / "manifest.json").read_text(encoding="utf-8"))
    me["better"]["exclude_noop_better"] = True
    (dlextra / "manifest.json").write_text(json.dumps(me, ensure_ascii=False, indent=2), encoding="utf-8")
    ee = validator.validate(dlextra)
    assert any("manifest better.exclude_noop_better present but config.exclude_noop_better absent" in e for e in ee), ee[:12]
