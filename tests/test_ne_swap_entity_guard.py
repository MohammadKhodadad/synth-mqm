"""Offline tests for deterministic ne_swap strict entity guard (P1-3; no network/API)."""

from __future__ import annotations

import copy
import json
import random
import shutil
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_perturbation_strength_tiers import _base_cfg, _load_cfg, _resync  # noqa: E402
from test_triplets import (  # noqa: E402
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
)

from synth_mqm import triplets  # noqa: E402
from synth_mqm.perturb import (  # noqa: E402
    NE_SWAP_STRICT_NOTE,
    NE_SWAP_STRICT_POLICY,
    apply_perturbation,
    entities_comparable,
    extract_entities,
    is_strict_named_entity,
    op_ne_swap,
    strict_ne_swap_problems,
)
from synth_mqm.scoring import error_weight  # noqa: E402

LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"

VALID_ENTITIES = [
    # en
    "United States of America", "Bank of America", "Albert Einstein", "NASA", "DVD",
    "University of Oxford", "Federal Reserve System", "O'Brien", "Wyn-Harris",
    "Timothy David Snyder", "Percy Wyn-Harris", "Marginal Cost", "Incremental Cost",
    # fr / de / pt / es
    "Jeremy Rifkin", "Académie Française", "Rio de la Plata", "Yale University Press",
    "Alpine Railway", "Europa Central", "Universidade de Yale", "Tony Judt",
    "Jeanne d'Arc", "États-Unis d'Amérique", "São Paulo",
    # ru (Cyrillic proper names / acronym)
    "Иосиф Сталин", "Москва", "Лев Троцкий", "США", "Сагарматха", "Ростов-на-Дону",
    # Other scripts / punctuation / acronym+digits / leading noble particle
    "Sagarmāthā", "H1N1", "Von Neumann",
]

INVALID_ENTITIES = [
    # P1-3 explicit bad classes
    "Blinder and", "Thus the", "Production of", "While the", "No Brasil",
    "Préparer la", "Figura 1", "Figura", "Febre", "Lei",
    # other function-word / trailing-connector / leading-article phrases
    "Quand la de", "Dans la", "Der Aufbau de", "The de", "In the", "On the",
    "Este and", "Form von Investitionen", "Chinese and Russian",
    "The Making of Modern", "May", "Of America", "America Of",
    # sentence-initial / multiword function-word/adjective/adverb phrases from v2 audit
    "Among the COVID-19", "Dès le XVIIIe", "Through the Institute", "Average", "Contrary",
    "Known", "Similar", "Therefore", "Primera", "Normalmente", "Posible",
    "Primera División", "Normalmente la gente",
    # Roman ordinal forms (with lowercase French/Spanish suffix)
    "XIXe", "XVIIIe", "XVIIe", "XVIe", "XXIe", "Xe", "Ier", "XVIIIème",
    # lowercase / bad shape / dots / symbols
    "united states", "lowercase name", "D.Phil.", "U-laga", "Mið-", "XVe", "CMg",
    "TCn", "Ilechukwu and", "  Albert Einstein", "Albert  Einstein",
    # coordination conjunctions are not entity particles (separate names, never merged)
    "Paris and Berlin", "Berlin and Niels Bohr", "Cruz and Hawley", "India and China",
    "DTaP and Tdap", "Snyder and Mark Hamill", "Albert Einstein and Niels Bohr",
    "Simon and Schuster", "Paris et Berlin", "Paris y Berlin",
    # CJK / mixed-CJK / mixed-script / unknown-script acronyms
    "東京", "日本", "U字型の費用曲線の右半分となるが", "МоскваCity", "Tokyo東京",
    "ΔL", "ΔLΔQ", "СССРΔ",
    # uppercase/internal particles must be lowercase
    "Bank OF America", "United States OF America", "Bank Of America", "Bank THE America",
    # long clauses (>4 tokens or >45 chars)
    "Alexander Hamilton George Washington Thomas Jefferson James Madison",
    "Abcdefghijklmnopqrstuvwxyz Abcdefghijklmnopqrstuvwxyz",
    "Министерство иностранных дел Российской Федерации",
    "Иосиф и Сталин",
    # numeric / Roman-numeral notation
    "XVI", "IX", "Figura 1",
]


def test_strict_named_entity_multilingual_matrix():
    for entity in VALID_ENTITIES:
        assert is_strict_named_entity(entity), (entity, strict_ne_swap_problems(entity, "Albert Einstein"))
    for entity in INVALID_ENTITIES:
        assert not is_strict_named_entity(entity), entity
    # Internal particles are accepted only between capitalized name tokens.
    assert is_strict_named_entity("Bank of America")
    assert is_strict_named_entity("Rio de la Plata")
    assert is_strict_named_entity("Иосиф Сталин")
    assert is_strict_named_entity("Москва")
    assert is_strict_named_entity("NASA")
    assert is_strict_named_entity("DVD")
    # CJK / mixed-script / long / trailing particles are rejected with explicit reasons.
    assert any("CJK" in p for p in strict_ne_swap_problems("東京", "Albert Einstein"))
    assert any("too many tokens" in p or "too long" in p for p in strict_ne_swap_problems(
        "Alexander Hamilton George Washington Thomas Jefferson James Madison", "Albert Einstein"
    ))
    blinder_probs = strict_ne_swap_problems("Blinder and", "Albert Einstein")
    assert any(
        "leading/trailing particle" in p or "not proper-name shape" in p for p in blinder_probs
    ), blinder_probs
    assert any("common" in p or "substantive" in p for p in strict_ne_swap_problems("Febre", "Albert Einstein"))


def test_entities_comparable_shapes_shared_tokens_and_scripts():
    # Valid comparable pairs: same shape class, similar token count/length/script, no shared token.
    for a, b in (
        ("Albert Einstein", "Isaac Newton"),
        ("Timothy Snyder", "Ray Brandon"),
        ("NASA", "DVD"),
        ("Иосиф Сталин", "Лев Троцкий"),
        ("Percy Wyn-Harris", "Timothy David Snyder"),
        ("United States of America", "Federal Reserve System"),
    ):
        assert entities_comparable(a, b), (a, b, strict_ne_swap_problems(a, b))
        assert entities_comparable(b, a), (b, a, strict_ne_swap_problems(b, a))
    # Shared normalized token rejects the gloss-synonym pair and any overlap.
    for a, b in (
        ("Marginal Cost", "Incremental Cost"),
        ("Bank of America", "Bank of China"),
        ("Albert Einstein", "Albert Schweitzer"),
    ):
        assert not entities_comparable(a, b), (a, b)
        assert any("shared normalized token" in p for p in strict_ne_swap_problems(a, b)), strict_ne_swap_problems(a, b)
    # Case variant/equal, substring, shape/token-count/length/script mismatches.
    for a, b in (
        ("Albert Einstein", "albert einstein"),
        ("NASA", "Albert Einstein"),
        ("Albert Einstein", "NASA"),
        ("Snyder", "Timothy Snyder"),
        ("United States of America", "Isaac Newton"),
        ("Li", "Snyder"),
        ("Москва", "Moscow"),
        ("Albert Einstein", "Albert Einstein"),
    ):
        assert not entities_comparable(a, b), (a, b)
    assert any("case-variant/equal" in p for p in strict_ne_swap_problems("Albert Einstein", "Albert Einstein"))
    assert any("not comparable shape" in p for p in strict_ne_swap_problems("NASA", "Albert Einstein"))
    assert any("cross-script" in p for p in strict_ne_swap_problems("Москва", "Moscow"))
    yale_problems = strict_ne_swap_problems("Yale", "Yale University")
    assert any("substring pair" in p for p in yale_problems), yale_problems
    assert any("not comparable shape" in p for p in yale_problems), yale_problems
    assert any("mixed" in p or "not strict" in p for p in strict_ne_swap_problems("ΔL", "Albert Einstein"))


def test_extract_entities_sentence_initial_cjk_common_and_valid_multilingual():
    # Valid proper names (including Russian and internal particles) are extracted.
    en = "In 1998 Albert Einstein visited Berlin and met Niels Bohr near the United States of America."
    ents = extract_entities(en)
    for expected in ("Albert Einstein", "Berlin", "Niels Bohr", "United States of America"):
        assert expected in ents, (expected, ents)
    ru = "В 1998 году Иосиф Сталин встретился с Львом Троцким в Москве и посетил Берлин."
    ru_ents = extract_entities(ru)
    assert "Иосиф Сталин" in ru_ents and "Москве" in ru_ents, ru_ents
    # P1-1: sentence-level CJK skip (not whole-document short-circuit). Pure-CJK sentences and
    # mixed-CJK sentences are skipped; valid non-CJK sentences in the same doc are still kept.
    assert extract_entities("東京は日本の首都です。") == []
    assert extract_entities("U字型の費用曲線の右半分となるので、Valmiki は比較された。") == []
    mixed_doc = (
        "東京は日本の首都です。Albert Einstein visited Berlin in 1998 and met Niels Bohr. "
        "京都は古い都市です。Marie Curie worked in Paris for many years."
    )
    mixed_ents = extract_entities(mixed_doc)
    for expected in ("Albert Einstein", "Berlin", "Niels Bohr", "Marie Curie", "Paris"):
        assert expected in mixed_ents, (expected, mixed_ents)
    assert "東京" not in mixed_ents and "京都" not in mixed_ents
    # Regression for docs with only a few CJK sentences among valid prose.
    few_cjk = (
        "The Oxford committee published a detailed report in 1998. 東京は日本の首都です。"
        "Albert Einstein visited Berlin and met Niels Bohr in the city. 京都は古い都市です。"
        "Marie Curie worked in Paris for many years."
    )
    assert "Albert Einstein" in extract_entities(few_cjk)
    assert "Niels Bohr" in extract_entities(few_cjk)
    assert "Marie Curie" in extract_entities(few_cjk)
    # Sentence-initial single capitalized word is not treated as an entity.
    sent = extract_entities("Snyder visited Paris and later London during the long summer holiday.")
    assert "Snyder" not in sent and "Paris" in sent and "London" in sent, sent
    # Sentence-initial acronyms and strong hyphen/apostrophe names are allowed.
    assert "NASA" in extract_entities("NASA launched a new satellite into orbit around the Earth in 1998.")
    assert "DVD" in extract_entities("DVD is a digital optical disc storage format used for video.")
    # Valid names with elision / hyphenated lowercase particles / leading particles.
    assert "Jeanne d'Arc" in extract_entities(
        "Jeanne d'Arc was a French heroine who led an army in the fifteenth century."
    )
    assert "États-Unis d'Amérique" in extract_entities(
        "Les États-Unis d'Amérique ont signé ce traité au dix-huitième siècle."
    )
    assert "São Paulo" in extract_entities("São Paulo is a large city in Brazil with many cultural institutions.")
    assert "Ростов-на-Дону" in extract_entities(
        "Ростов-на-Дону является крупным городом на юге России и важным центром."
    )
    assert "Von Neumann" in extract_entities(
        "Von Neumann worked on the mathematical foundations of quantum mechanics."
    )
    # P1-2 actual v2 false-accept phrases are rejected as entities and not extracted.
    for bad in (
        "Among the COVID-19", "Dès le XVIIIe", "Through the Institute", "Average", "Contrary",
        "Known", "Similar", "Therefore", "Primera", "Normalmente", "Posible",
        "XIXe", "XVIIIe", "XVIIe", "XVIe", "XXIe", "Xe",
    ):
        assert not is_strict_named_entity(bad), bad
    for text, bad in (
        ("La Figura 1 muestra el coste marginal en este modelo económico.", "Figura"),
        ("No Brasil, a Febre do vale do Rift foi estudada por muitos pesquisadores.", "No Brasil"),
        ("No Brasil, a Febre do vale do Rift foi estudada por muitos pesquisadores.", "Febre"),
        ("Thus the cost of producing the marginal unit has two components in this model.", "Thus the"),
        ("Préparer la salade prend quinze minutes dans cette cuisine.", "Préparer la"),
        ("Among the COVID-19 vaccines are several highly effective products.", "Among the COVID-19"),
        ("Dès le XVIIIe siècle, la poésie a connu de nombreux changements.", "Dès le XVIIIe"),
        ("Through the Institute many students found work in the city.", "Through the Institute"),
        ("Average cost changes when production increases in this simple model.", "Average"),
        ("Contrary to the report the committee did not mention the older factory.", "Contrary"),
        ("Known cases were discussed by the researchers during the long lecture.", "Known"),
        ("Similar results appeared in the second study of this market.", "Similar"),
        ("Therefore the economists compared the long and short decisions.", "Therefore"),
        ("Primera parte del informe describe los costes de producción.", "Primera"),
        ("Normalmente los economistas comparan las decisiones de largo plazo.", "Normalmente"),
        ("Posible mejora del modelo fue discutida durante la conferencia.", "Posible"),
    ):
        got = extract_entities(text)
        assert bad not in got, (bad, text, got)
    # Coordination conjunctions never merge separate names into one entity span.
    coord_ents = extract_entities(
        "Albert Einstein and Niels Bohr visited Berlin and Paris during the long summer."
    )
    for expected in ("Albert Einstein", "Niels Bohr", "Berlin", "Paris"):
        assert expected in coord_ents, (expected, coord_ents)
    assert "Albert Einstein and Niels Bohr" not in coord_ents
    assert "Berlin and Paris" not in coord_ents
    for bad_coord in (
        "Paris and Berlin", "Berlin and Niels Bohr", "Cruz and Hawley", "India and China",
        "DTaP and Tdap", "Snyder and Mark Hamill",
    ):
        assert not is_strict_named_entity(bad_coord), bad_coord


def test_op_ne_swap_strict_seeded_pool_rejection_and_no_same_doc_fallback():
    text = "In 1998 Albert Einstein visited the city of Berlin with several close colleagues."
    ctx = {"entity_pool": ["Isaac Newton", "Blinder and", "Figura 1", "Febre", "東京"]}
    out1 = op_ne_swap(text, random.Random("seed-1"), ctx)
    out2 = op_ne_swap(text, random.Random("seed-1"), ctx)
    assert out1 is not None and out2 is not None
    assert out1[0] == out2[0] and out1[1]["span_text"] == out2[1]["span_text"]
    new_text, err = out1
    assert err["perturbation"] == "ne_swap"
    assert err["category"] == "accuracy" and err["subcategory"] == "mistranslation"
    assert err["type"] == "accuracy/mistranslation" and err["severity"] == "major"
    assert err["note"] == NE_SWAP_STRICT_NOTE
    assert err["original_span_text"] == "Albert Einstein"
    assert err["span_text"] == "Isaac Newton"
    s, e = err["span_start"], err["span_end"]
    assert new_text[s:e] == "Isaac Newton"
    assert new_text == text[:s] + "Isaac Newton" + text[s + len("Albert Einstein"):]
    assert abs(float(err["weight"]) - float(error_weight("accuracy", "mistranslation", "major"))) < 1e-9
    # Bad/incomparable pool candidates are ignored; no valid pair -> None.
    for bad_pool in (
        ["Blinder and", "Figura 1", "Febre", "東京"],
        ["Incremental Cost"],
        ["Albert Einstein"],
        ["albert einstein"],
        ["NASA"],
        [],
    ):
        bad_text = "Marginal Cost changes when production increases in this simple economic model." \
            if "Incremental Cost" in bad_pool else text
        assert op_ne_swap(bad_text, random.Random("s"), {"entity_pool": bad_pool}) is None, bad_pool
    # Shared-token gloss pair is rejected explicitly.
    shared_text = "Marginal Cost changes when production increases in this simple economic model."
    assert op_ne_swap(shared_text, random.Random("s"), {"entity_pool": ["Incremental Cost"]}) is None
    # No same-document fallback (same-doc names are not used) when no cross-doc pool exists.
    assert op_ne_swap("Albert Einstein met Niels Bohr in Paris during the long summer.", random.Random("s"), {}) is None
    assert op_ne_swap("Albert Einstein met Niels Bohr in Paris during the long summer.", random.Random("s"),
                      {"entity_pool": []}) is None
    # CJK target text/sentence is skipped.
    assert op_ne_swap("東京は日本の首都です。", random.Random("s"), {"entity_pool": ["Berlin"]}) is None
    # Scans past a non-matching first entity to a comparable later entity.
    mixed = "United States of America, and Niels Bohr attended a long conference in Berlin."
    out = op_ne_swap(mixed, random.Random("scan"), {"entity_pool": ["Isaac Newton"]})
    assert out is not None and out[1]["original_span_text"] == "Niels Bohr"
    assert out[1]["span_text"] == "Isaac Newton"
    # apply_perturbation routes through the same strict op (and skips CJK).
    res = apply_perturbation(text, "ne_swap", random.Random("seed-1"), ctx)
    assert res is not None and res["error"]["perturbation"] == "ne_swap"
    assert apply_perturbation("東京は日本の首都です。", "ne_swap", random.Random("s"), {"entity_pool": ["Berlin"]}) is None


def test_ne_swap_policy_config_validation_and_v3_snapshot(tmp_path):
    # v3 config carries explicit strict_v1; v1/v2 config snapshots do not gain the key.
    v3_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json").read_text(encoding="utf-8"))
    v2_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang.json").read_text(encoding="utf-8"))
    v1_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v1.json").read_text(encoding="utf-8"))
    assert v3_raw["multi_perturbation"]["ne_swap_policy"] == "strict_v1"
    assert "ne_swap_policy" not in v2_raw["multi_perturbation"]
    assert "ne_swap_policy" not in v1_raw["multi_perturbation"]
    v3 = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json")
    assert v3["multi_perturbation"]["ne_swap_policy"] == "strict_v1"
    assert triplets.is_strength_tiers_mode(v3)

    # Optional policy accepted in legacy/counts/strength modes; old configs unchanged without key.
    base = _base_cfg()
    raw = copy.deepcopy(base)
    raw["multi_perturbation"] = {
        "enabled": True, "count": 4, "min_errors": 2, "max_errors": 3,
        "ops": list(triplets.DEFAULT_NEGATIVE_OPS[:4]), "seed": 13,
        "ne_swap_policy": "strict_v1",
    }
    raw["triplets"]["negative_ops"] = list(raw["multi_perturbation"]["ops"])
    cfg = _load_cfg(tmp_path, raw, "legacy-policy.json")
    assert cfg["multi_perturbation"]["ne_swap_policy"] == "strict_v1"
    legacy = _load_cfg(tmp_path, _base_cfg(multi_perturbation={
        "enabled": True, "count": 4, "min_errors": 2, "max_errors": 3,
        "ops": list(raw["multi_perturbation"]["ops"]), "seed": 13,
    }), "legacy-no-policy.json")
    assert "ne_swap_policy" not in legacy["multi_perturbation"]
    counts_raw = copy.deepcopy(raw)
    counts_raw["multi_perturbation"] = {
        "enabled": True, "counts": {"1": "all", "2": 1},
        "ops": list(raw["multi_perturbation"]["ops"]), "seed": 13, "ne_swap_policy": "strict_v1",
    }
    counts = _load_cfg(tmp_path, counts_raw, "counts-policy.json")
    assert counts["multi_perturbation"]["ne_swap_policy"] == "strict_v1"
    # Bad values rejected (including non-string/None/other policy names).
    for bad in ("loose", "strict_v2", "", None, 1, True, ["strict_v1"]):
        bad_raw = copy.deepcopy(raw)
        bad_raw["multi_perturbation"]["ne_swap_policy"] = bad
        with pytest.raises(ValueError, match="ne_swap_policy"):
            _load_cfg(tmp_path, bad_raw, "bad-policy.json")


def _strict_toy_patch(*, policy: str | None = "strict_v1"):
    ops = ["punct_delete", "ne_swap", "num_swap", "word_drop", "case_error", "sentence_delete", "sentence_duplicate"]
    mp: dict = {"enabled": True, "counts": {"1": "all", "2": "all"}, "ops": ops, "seed": 13}
    if policy is not None:
        mp["ne_swap_policy"] = policy
    return {
        "multi_perturbation": mp,
        "triplets": {
            "negative_ops": ops, "negatives_per_positive": 2,
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "multi_negatives_per_positive": 1, "rtt_negatives_per_positive": 0,
        },
    }


def test_ne_swap_toy_generation_provenance_validator_manifest_report_reader(tmp_path, monkeypatch):
    validator = _load_validator()
    out = _build_toy(
        tmp_path, monkeypatch, anchors_n=2, no_llm=True, build_dir="out_strict_toy",
        patch=_strict_toy_patch(),
    )
    assert validator.validate(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    pert = [r for r in rows if r.get("candidate_kind") == "perturbed"]
    ne_rows = [r for r in pert if "ne_swap" in (r.get("perturbation_ops") or [])]
    single_ne = [r for r in ne_rows if r.get("complexity") == "single"]
    multi_ne = [r for r in ne_rows if r.get("complexity") == "multi"]
    assert single_ne and multi_ne, (len(single_ne), len(multi_ne))
    # Policy marker only on deterministic rows containing ne_swap; every such row has it.
    assert all(r["provenance"].get("ne_swap_policy") == NE_SWAP_STRICT_POLICY for r in ne_rows)
    other_pert = [r for r in pert if "ne_swap" not in (r.get("perturbation_ops") or [])]
    assert all("ne_swap_policy" not in (r.get("provenance") or {}) for r in other_pert)
    assert all("ne_swap_policy" not in (r.get("provenance") or {}) for r in rows if r.get("candidate_kind") != "perturbed")
    # Every ne_swap gold error is strict/comparable with exact candidate span, note/type/severity/score.
    for row in ne_rows:
        for err in row["annotations"]["errors"]:
            if err.get("perturbation") != "ne_swap":
                continue
            s, e = err["span_start"], err["span_end"]
            repl = err["span_text"]
            orig = err["original_span_text"]
            assert row["candidate_text"][s:e] == repl
            assert is_strict_named_entity(orig) and is_strict_named_entity(repl)
            assert entities_comparable(orig, repl), (orig, repl, strict_ne_swap_problems(orig, repl))
            assert err["note"] == NE_SWAP_STRICT_NOTE
            assert err["type"] == "accuracy/mistranslation" and err["severity"] == "major"
            assert abs(float(err["weight"]) - float(error_weight("accuracy", "mistranslation", "major"))) < 1e-9
            if row["complexity"] == "single":
                assert row["perturbation_ops"] == ["ne_swap"]
                base = row["base_text"]
                assert base[s:s + len(orig)] == orig
                assert row["candidate_text"] == base[:s] + repl + base[s + len(orig):]
                assert row["annotations"]["scores"]["error_count"] == 1
            else:
                assert row["perturbation_ops"] == [e2.get("perturbation") for e2 in row["annotations"]["errors"]]
                assert row["annotations"]["scores"]["error_count"] == len(row["annotations"]["errors"])
    # Manifest config/negatives info and human-facing REPORT/reader mention the policy.
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["multi_perturbation"]["ne_swap_policy"] == NE_SWAP_STRICT_POLICY
    assert manifest["negatives"]["ne_swap_policy"] == NE_SWAP_STRICT_POLICY
    assert manifest["negatives"]["multi_perturbation"]["config"]["ne_swap_policy"] == NE_SWAP_STRICT_POLICY
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert f"Strict `ne_swap` policy (`{NE_SWAP_STRICT_POLICY}`)" in report
    assert "ne_swap_policy" in report
    reader = (out / "reader.html").read_text(encoding="utf-8")
    assert "Strict <code>ne_swap</code> policy" in reader and NE_SWAP_STRICT_POLICY in reader
    # Triplets referencing ne_swap rows copy exact gold errors/note unchanged.
    triplets_rows = _jsonl(out / "triplets.jsonl")
    ne_ids = {r["record_id"] for r in ne_rows}
    for t in triplets_rows:
        if t.get("negative_record_id") in ne_ids:
            neg_row = next(r for r in ne_rows if r["record_id"] == t["negative_record_id"])
            assert t["gold_negative"]["errors"] == neg_row["annotations"]["errors"]
            assert "llm_negative" not in t and "rtt_negative" not in t


def test_ne_swap_validator_tamper_and_legacy_compat(tmp_path, monkeypatch):
    validator = _load_validator()
    out = _build_toy(
        tmp_path, monkeypatch, anchors_n=2, no_llm=True, build_dir="out_strict_tamper",
        patch=_strict_toy_patch(),
    )
    assert validator.validate(out) == []
    base_rows = _jsonl(out / "candidates.jsonl")
    ne_rows = [r for r in base_rows if r.get("candidate_kind") == "perturbed"
               and "ne_swap" in (r.get("perturbation_ops") or [])]
    single_ne_id = next(r["record_id"] for r in ne_rows if r.get("complexity") == "single")
    multi_ne_id = next(r["record_id"] for r in ne_rows if r.get("complexity") == "multi")
    other_pert_id = next(r["record_id"] for r in base_rows if r.get("candidate_kind") == "perturbed"
                         and "ne_swap" not in (r.get("perturbation_ops") or []))
    non_pert_id = next(r["record_id"] for r in base_rows if r.get("candidate_kind") != "perturbed")

    def _copy(name: str) -> Path:
        d = tmp_path / name
        shutil.copytree(out, d)
        return d

    def _copy_from(src: Path, name: str) -> Path:
        d = tmp_path / name
        shutil.copytree(src, d)
        return d

    def _mut_row(d: Path, rid: str, mutate) -> None:
        rows = _jsonl(d / "candidates.jsonl")
        for r in rows:
            if r["record_id"] == rid:
                mutate(r)
                break
        _write_jsonl(d / "candidates.jsonl", rows)
        _resync(d)

    def _first_ne_err(row: dict) -> dict:
        return next(e for e in row["annotations"]["errors"] if e.get("perturbation") == "ne_swap")

    def _expect_strict(name: str, rid: str, mutate, needle: str):
        d = _copy(name)
        _mut_row(d, rid, mutate)
        errs = validator.validate(d)
        assert errs, (name, needle)
        assert any(needle in e for e in errs), (name, needle, errs[:15])
        # Hash resync must not hide the tamper as a stale manifest hash.
        assert not any("sha256" in e.lower() or "hash mismatch" in e.lower() for e in errs), errs[:15]

    # Non-entity original, invalid replacement, shared-token gloss, long/CJK span.
    _expect_strict("tamper_ne_nonentity_orig", single_ne_id,
                   lambda r: _first_ne_err(r).update({"original_span_text": "Blinder and"}),
                   "strict ne_swap original_span_text")
    _expect_strict("tamper_ne_nonentity_repl", single_ne_id,
                   lambda r: _first_ne_err(r).update({"span_text": "Febre"}),
                   "not a strict proper-name entity")
    _expect_strict("tamper_ne_shared_token", single_ne_id,
                   lambda r: _first_ne_err(r).update(
                       {"original_span_text": "Marginal Cost", "span_text": "Incremental Cost"}),
                   "shared normalized token")
    _expect_strict("tamper_ne_long_clause", single_ne_id,
                   lambda r: _first_ne_err(r).update(
                       {"original_span_text": "Alexander Hamilton George Washington Thomas Jefferson James Madison"}),
                   "strict ne_swap original_span_text")
    _expect_strict("tamper_ne_cjk_span", single_ne_id,
                   lambda r: _first_ne_err(r).update({"original_span_text": "東京"}),
                   "strict ne_swap original_span_text")
    def _inject_cjk_sentence(r):
        err = _first_ne_err(r)
        s, e = err["span_start"], err["span_end"]
        r["candidate_text"] = r["candidate_text"][:s] + "東京 " + r["candidate_text"][s:]
        err["span_start"], err["span_end"] = s + 3, e + 3

    _expect_strict("tamper_ne_cjk_sentence", single_ne_id, _inject_cjk_sentence,
                   "strict ne_swap target sentence contains CJK")
    # Wrong note / type / severity.
    _expect_strict("tamper_ne_note", single_ne_id,
                   lambda r: _first_ne_err(r).update({"note": "named entity replaced by a different entity"}),
                   "strict ne_swap note")
    _expect_strict("tamper_ne_type_severity", single_ne_id,
                   lambda r: _first_ne_err(r).update({"type": "accuracy/omission", "severity": "minor"}),
                   "strict ne_swap type/severity")
    # Missing marker on single and multi ne_swap rows; bad marker value; marker on wrong op.
    _expect_strict("tamper_ne_missing_marker_single", single_ne_id,
                   lambda r: r["provenance"].pop("ne_swap_policy", None),
                   "provenance.ne_swap_policy != 'strict_v1'")
    _expect_strict("tamper_ne_missing_marker_multi", multi_ne_id,
                   lambda r: r["provenance"].pop("ne_swap_policy", None),
                   "provenance.ne_swap_policy != 'strict_v1'")
    _expect_strict("tamper_ne_bad_marker_value", single_ne_id,
                   lambda r: r["provenance"].update({"ne_swap_policy": "loose"}),
                   "provenance.ne_swap_policy invalid")
    _expect_strict("tamper_ne_marker_wrong_op", other_pert_id,
                   lambda r: r.setdefault("provenance", {}).update({"ne_swap_policy": "strict_v1"}),
                   "row without ne_swap")
    _expect_strict("tamper_ne_marker_non_perturbed", non_pert_id,
                   lambda r: r.setdefault("provenance", {}).update({"ne_swap_policy": "strict_v1"}),
                   "only allowed on deterministic ne_swap rows")
    # Manifest negatives.ne_swap_policy must match config policy (and cannot be an extra key).
    for tamper_name, mutate_policy in (
        ("tamper_neg_policy_wrong", lambda m: m["negatives"].update({"ne_swap_policy": "strict_v2"})),
        ("tamper_neg_policy_missing", lambda m: m["negatives"].pop("ne_swap_policy", None)),
    ):
        d_neg_pol = _copy(tamper_name)
        m_pol = json.loads((d_neg_pol / "manifest.json").read_text(encoding="utf-8"))
        mutate_policy(m_pol)
        (d_neg_pol / "manifest.json").write_text(
            json.dumps(m_pol, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        errs_pol = validator.validate(d_neg_pol)
        assert any(
            "manifest negatives.ne_swap_policy != config.multi_perturbation.ne_swap_policy" in e
            for e in errs_pol
        ), (tamper_name, errs_pol[:10])
    # Bad config policy (manifest config tamper; no JSONL edit needed).
    d_cfg = _copy("tamper_ne_bad_config_policy")
    manifest = json.loads((d_cfg / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["multi_perturbation"]["ne_swap_policy"] = "loose"
    (d_cfg / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    errs_cfg = validator.validate(d_cfg)
    assert any("config.multi_perturbation.ne_swap_policy invalid" in e for e in errs_cfg), errs_cfg[:10]

    # Backward compatibility: old config (no policy key) still loads/builds; generated rows carry
    # strict markers and validate. Removing policy markers too yields a legacy-style dataset that
    # the validator still accepts (no policy/marker = historical legacy).
    legacy_out = _build_toy(
        tmp_path, monkeypatch, anchors_n=2, no_llm=True, build_dir="out_legacy_no_policy",
        patch=_strict_toy_patch(policy=None),
    )
    assert validator.validate(legacy_out) == []
    legacy_rows = _jsonl(legacy_out / "candidates.jsonl")
    legacy_ne = [r for r in legacy_rows if r.get("candidate_kind") == "perturbed"
                 and "ne_swap" in (r.get("perturbation_ops") or [])]
    assert legacy_ne and all(r["provenance"].get("ne_swap_policy") == "strict_v1" for r in legacy_ne)
    legacy_manifest = json.loads((legacy_out / "manifest.json").read_text(encoding="utf-8"))
    assert "ne_swap_policy" not in legacy_manifest["config"]["multi_perturbation"]
    # Extra manifest negatives.ne_swap_policy key when config has no policy key is rejected too.
    d_extra = _copy_from(legacy_out, "tamper_neg_policy_extra")
    m_extra = json.loads((d_extra / "manifest.json").read_text(encoding="utf-8"))
    m_extra["negatives"]["ne_swap_policy"] = "strict_v1"
    (d_extra / "manifest.json").write_text(
        json.dumps(m_extra, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    errs_extra = validator.validate(d_extra)
    assert any(
        "manifest negatives.ne_swap_policy present but config.multi_perturbation.ne_swap_policy absent" in e
        for e in errs_extra
    ), errs_extra[:10]
    d_legacy = _copy_from(legacy_out, "legacy_stripped_markers")
    rows_l = _jsonl(d_legacy / "candidates.jsonl")
    for r in rows_l:
        if isinstance(r.get("provenance"), dict):
            r["provenance"].pop("ne_swap_policy", None)
    _write_jsonl(d_legacy / "candidates.jsonl", rows_l)
    _resync(d_legacy)
    assert validator.validate(d_legacy) == []

    # Legacy single/multi rows without marker are accepted even when policy key absent and an
    # existing old-style note is present (historical v1/v2 contract).
    d_old_note = _copy_from(legacy_out, "legacy_old_note")
    rows_o = _jsonl(d_old_note / "candidates.jsonl")
    for r in rows_o:
        if isinstance(r.get("provenance"), dict):
            r["provenance"].pop("ne_swap_policy", None)
        for e in (r.get("annotations") or {}).get("errors") or []:
            if isinstance(e, dict) and e.get("perturbation") == "ne_swap":
                e["note"] = "named entity replaced by a different entity"
    _write_jsonl(d_old_note / "candidates.jsonl", rows_o)
    triplets_o = _jsonl(d_old_note / "triplets.jsonl")
    for t in triplets_o:
        gold = t.get("gold_negative")
        if isinstance(gold, dict):
            for e in gold.get("errors") or []:
                if isinstance(e, dict) and e.get("perturbation") == "ne_swap":
                    e["note"] = "named entity replaced by a different entity"
    _write_jsonl(d_old_note / "triplets.jsonl", triplets_o)
    _resync(d_old_note)
    assert validator.validate(d_old_note) == []
