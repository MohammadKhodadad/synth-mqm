"""Offline tests for prompt-v2 severe semantic LLM perturbations and the LLM-only rerun script."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_perturbation_triplets import (  # noqa: E402
    _extract_target_sentence,
    _FakeLLMBackend,
    _llm_cfg,
    _llm_unit_fixture,
    _toy_llm_edit,
)
from test_triplets import (  # noqa: E402
    ANCHOR_TITLES,
    LANGS,
    REJECTED_LANG,
    TEXTS,
    _build_toy,
    _jsonl,
)

from synth_mqm import triplets  # noqa: E402
from synth_mqm.evaluate_perturbation_tiers import load_perturbation_dataset, select_perturbation_sample  # noqa: E402
from synth_mqm.llm import ChatResponse, LLMBudgetExceeded  # noqa: E402
from synth_mqm.llm_perturb import (  # noqa: E402
    LLM_OPS,
    LLM_V2_OPS,
    PERTURB_PROMPT_VERSION_V1,
    PERTURB_PROMPT_VERSION_V2,
    PERTURB_V2_SCHEMA,
    PERTURB_VERIFY_PROMPT_VERSION,
    PERTURB_VERIFY_PROMPT_VERSION_V2,
    PERTURB_VERIFY_V2_SCHEMA,
    build_perturb_system_prompt,
    build_perturb_user_prompt,
    build_perturb_verify_system_prompt,
    build_perturb_verify_user_prompt,
    normalize_prompt_version_id,
    resolve_perturb_prompt_version,
    validate_llm_perturb_payload,
    validate_perturb_verify_payload,
    verify_prompt_version_for,
)
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION, PERTURB_PROMPT_VERSION  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"
V2_CONFIG = LEGACY_CONFIGS / "triplets-8lang-5docs-v4-llm-v2.json"


def _load_rerun_module():
    path = REPO / "scripts" / "rerun_llm_perturb.py"
    spec = importlib.util.spec_from_file_location("rerun_llm_perturb_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _strength_cfg(ops=None, tiers=None, *, prompt_version="v2", verify=True):
    return {
        "llm_perturbation": {
            "enabled": True,
            "strength_tiers": copy.deepcopy(tiers or {"sparse": {"edits": [1, 2], "count": 2}}),
            "ops": list(ops if ops is not None else ["negation", "num_swap"]),
            "seed": 13,
            "verify": verify,
            "base_tier": "better",
            "prompt_version": prompt_version,
        }
    }


def _v2_edit_payload(op, sentence, rid, *, severity_score=None, semantic_effect="test meaning change"):
    score = severity_score if severity_score is not None else (5 if LLM_OPS[op]["severity"] == "critical" else 4)
    return {
        "edited_sentence": _toy_llm_edit(sentence, rid, op),
        "note": f"test {op}",
        "severity_score": score,
        "semantic_effect": semantic_effect,
        "skip": False,
        "reason": None,
    }


def _v2_verify_payload(op, *, valid=True, reason="test verifier ok"):
    score = 5 if LLM_OPS[op]["severity"] == "critical" else 4
    return {
        "valid": valid, "reason": reason,
        "type_ok": valid, "severity_ok": valid, "naturalness_ok": valid,
        "severity_score": score if valid else 2,
    }


class _V2FakeBackend(_FakeLLMBackend):
    """Fake backend returning prompt-v2 generator/verifier payloads."""

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None, max_output_tokens=None):
        self.calls.append(request_id)
        is_verify = request_id.endswith(":verify")
        base_rid = request_id[:-len(":verify")] if is_verify else request_id
        info = self._parse_rid(base_rid)
        if is_verify:
            payload = _v2_verify_payload(info["op"])
        else:
            sentence = _extract_target_sentence(user)
            payload = _v2_edit_payload(info["op"], sentence, request_id)
        if validator is not None:
            ok, probs = validator(payload)
            if not ok:
                from synth_mqm.llm import LLMValidationError

                raise LLMValidationError(
                    f"validation failed for {request_id}", problems=probs,
                    usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                    cost_usd=0.0, attempts=1,
                )
        usage = {"input_tokens": 1, "cached_input_tokens": 0, "cache_write_tokens": 0,
                 "output_tokens": 1, "reasoning_tokens": 0, "total_tokens": 2}
        return ChatResponse(request_id=request_id, text=json.dumps(payload, ensure_ascii=False), parsed=payload,
                            model=self.model, usage=usage, cost_usd=0.0, cached=False, attempts=1, provider="test")

    @staticmethod
    def _parse_rid(rid):
        import re

        m = re.match(
            r"^perturb:llm:(?P<base>.+):n(?P<n>\d+):(?P<combo>[^:]+):step(?P<step>\d+):(?P<op>[^:]+):"
            r"attempt(?P<attempt>\d+):(?P<pv>[^:]+)$", rid,
        )
        assert m, f"unexpected LLM request id: {rid}"
        return m.groupdict()


class _CountingV2Backend:
    name = "openai"
    model = "gpt-6-luna"

    def __init__(self, cost_usd=0.0005):
        self.calls = []
        self.cost_usd = cost_usd

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None,
                      max_semantic_retries=None, max_output_tokens=None):
        self.calls.append(request_id)
        payload = {"valid": True, "reason": "ok"}
        if validator is not None:
            validator(payload)
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cached_input_tokens": 0,
                 "cache_write_tokens": 0, "reasoning_tokens": 0}
        return ChatResponse(request_id=request_id, text=json.dumps(payload), parsed=payload, model=self.model,
                            usage=usage, cost_usd=self.cost_usd, cached=False, attempts=1, provider="test")


# ---------------------------------------------------------------------------------------------
# Catalogue / config / prompt version
# ---------------------------------------------------------------------------------------------

def test_prompt_version_helpers_and_config_selection():
    assert PERTURB_PROMPT_VERSION == PERTURB_PROMPT_VERSION_V1 == "perturb-v1"
    assert PERTURB_VERIFY_PROMPT_VERSION == "perturb-verify-v1"
    assert PERTURB_PROMPT_VERSION_V2 == "perturb-v2-severe"
    assert PERTURB_VERIFY_PROMPT_VERSION_V2 == "perturb-verify-v2"
    assert normalize_prompt_version_id(None) == "v1"
    assert normalize_prompt_version_id("perturb-v1") == "v1"
    assert normalize_prompt_version_id("v2") == "v2"
    assert normalize_prompt_version_id("perturb-v2-severe") == "v2"
    assert resolve_perturb_prompt_version(None) == PERTURB_PROMPT_VERSION_V1
    assert resolve_perturb_prompt_version("v2") == PERTURB_PROMPT_VERSION_V2
    assert verify_prompt_version_for(PERTURB_PROMPT_VERSION_V1) == PERTURB_VERIFY_PROMPT_VERSION
    assert verify_prompt_version_for(PERTURB_PROMPT_VERSION_V2) == PERTURB_VERIFY_PROMPT_VERSION_V2
    with pytest.raises(ValueError, match="unknown llm_perturbation.prompt_version"):
        normalize_prompt_version_id("v9")

    assert LLM_V2_OPS == (
        "negation", "antonym", "omit_ne", "plausible_insert", "mask_infill",
        "unit_substitution", "modality_change", "num_swap",
    )
    assert all(op in LLM_OPS for op in LLM_V2_OPS)
    for op in LLM_V2_OPS:
        spec = LLM_OPS[op]
        assert spec["v2_instruction"] and spec["v2_avoid"]
        assert spec["v2_example_good"] and spec["v2_example_weak"]
    num = LLM_OPS["num_swap"]
    assert num["category"] == "accuracy" and num["subcategory"] == "mistranslation"
    assert num["severity"] == "critical" and num["edit_shape"] == "any"
    assert num["max_levenshtein_ratio"] == 0.20
    assert num["instruction"] and num["v2_instruction"]

    v4 = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang-5docs-v4.json")
    assert "prompt_version" not in v4["llm_perturbation"]
    assert len(v4["llm_perturbation"]["ops"]) == 21
    assert v4["llm_perturbation"]["strength_tiers"]["heavy"]["edits"] == [6, 8]
    no_single = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang-5docs-v4-no-single.json")
    assert "prompt_version" not in no_single["llm_perturbation"]

    cfg = triplets.load_triplets_config(V2_CONFIG)
    lcfg = cfg["llm_perturbation"]
    assert cfg["name"] == "triplets-8lang-5docs-v4-llm-v2"
    assert cfg["output"]["out_dir"] == "data/experiments/v4-llm-v2/dataset"
    assert lcfg["prompt_version"] == "v2"
    assert lcfg["ops"] == list(LLM_V2_OPS)
    assert lcfg["strength_tiers"] == {
        "sparse": {"edits": [1, 2], "count": 80},
        "medium": {"edits": [3, 4], "count": 40},
        "heavy": {"edits": [5, 5], "count": 20},
    }
    assert lcfg["verify"] is True and lcfg["base_tier"] == "better"
    # Same documents/setup/other stages as v4.
    v4_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v4.json").read_text(encoding="utf-8"))
    v2_raw = json.loads(V2_CONFIG.read_text(encoding="utf-8"))
    for key in ("languages", "seed", "acquisition", "multi_perturbation", "rtt_perturbation", "triplets", "evaluation", "llm"):
        assert v2_raw[key] == v4_raw[key], key


def test_prompt_v2_config_validation_rejects_unknown_and_non_v2_ops(tmp_path):
    base = {
        "name": "v2-cfg", "languages": ["en", "fr"], "seed": 13,
        "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
        "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                     "pairs_per_anchor": 2, "negatives_per_positive": 2,
                     "negative_ops": ["char_typo", "word_drop"]},
        "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
    }

    def write(block, i):
        p = tmp_path / f"cfg-{i}.json"
        obj = copy.deepcopy(base)
        obj["llm_perturbation"] = block
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    good = {"enabled": True, "counts": {"1": "all"}, "ops": ["negation", "num_swap"], "prompt_version": "v2"}
    cfg = triplets.load_triplets_config(write(good, 0))
    assert cfg["llm_perturbation"]["prompt_version"] == "v2"
    with pytest.raises(ValueError, match="prompt_version 'v2'.*supports only the semantic ops"):
        triplets.load_triplets_config(write({**good, "ops": ["negation", "tense"]}, 1))
    with pytest.raises(ValueError, match="unknown llm_perturbation.prompt_version"):
        triplets.load_triplets_config(write({**good, "prompt_version": "v3"}, 2))


# ---------------------------------------------------------------------------------------------
# Prompt content / schemas / validators
# ---------------------------------------------------------------------------------------------

def test_prompt_v2_rubric_prohibitions_guidance_and_v1_unchanged():
    sys_v2 = build_perturb_system_prompt("en", "fr", prompt_version=PERTURB_PROMPT_VERSION_V2)
    low = sys_v2.lower()
    for token in (
        "severity rubric", "critical", "major", "minor", "5 = critical", "4 = major",
        "reverses truth/polarity", "number, unit, date or named entity", "false claim",
        "substantive proposition, relation or scope error",
        "punctuation-only", "pro-drop subject deletion", "near-synonym", "register",
        "reject", "skip", "minimal contiguous edit", "natural target-language", "fluent",
        "no english glosses", "severity_score", "semantic_effect",
    ):
        assert token in low, token
    for op in LLM_V2_OPS:
        user_v2 = build_perturb_user_prompt(op, "Bonjour le monde.", "fr", prompt_version=PERTURB_PROMPT_VERSION_V2)
        assert "Prompt-v2 instruction" in user_v2 and "Prompt-v2 avoid" in user_v2
        assert "Positive example" in user_v2 and "Weak edit to avoid" in user_v2
        assert LLM_OPS[op]["v2_instruction"] in user_v2
        vsys2 = build_perturb_verify_system_prompt("fr", prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2)
        assert "type_ok" in vsys2 and "severity_ok" in vsys2 and "naturalness_ok" in vsys2
        assert "non-empty reason" in vsys2
        vuser2 = build_perturb_verify_user_prompt(
            op, "Bonjour le monde.", "Bonjour le monde.", "fr", prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2,
        )
        assert "type_ok" in vuser2 and "severity_ok" in vuser2 and "naturalness_ok" in vuser2
    pi = build_perturb_user_prompt("plausible_insert", "Bonjour le monde.", "fr",
                                   prompt_version=PERTURB_PROMPT_VERSION_V2).lower()
    assert "negation, polarity or restrictive particles" in pi
    assert "substantive false condition" in pi
    mi = build_perturb_user_prompt("mask_infill", "Bonjour le monde.", "fr",
                                   prompt_version=PERTURB_PROMPT_VERSION_V2).lower()
    assert "antonym-only swaps" in mi and "weak synonyms" in mi
    on = build_perturb_user_prompt("omit_ne", "Bonjour le monde.", "fr",
                                   prompt_version=PERTURB_PROMPT_VERSION_V2).lower()
    assert "real named entity" in on and "pro-drop" in on
    ns = build_perturb_user_prompt("num_swap", "En 1998, 420 millions.", "fr",
                                   prompt_version=PERTURB_PROMPT_VERSION_V2).lower()
    assert "number, year/date, percentage or quantity" in ns
    with pytest.raises(ValueError, match="no v2 instructions"):
        build_perturb_user_prompt("tense", "Bonjour.", "fr", prompt_version=PERTURB_PROMPT_VERSION_V2)

    sys_v1 = build_perturb_system_prompt("en", "fr")
    assert "SEVERE SEMANTIC PERTURBATION" not in sys_v1
    assert sys_v1.startswith("You are a professional linguist and English->French")
    assert "severity_score" not in build_perturb_user_prompt("negation", "Bonjour.", "fr")
    assert "type_ok" not in build_perturb_verify_system_prompt("fr")
    # Prompt strings are stable/deterministic for cache keys.
    assert sys_v2 == build_perturb_system_prompt("en", "fr", prompt_version=PERTURB_PROMPT_VERSION_V2)
    assert sys_v1 == build_perturb_system_prompt("en", "fr", prompt_version=PERTURB_PROMPT_VERSION_V1)


def test_v2_schemas_and_payload_validation():
    assert set(PERTURB_V2_SCHEMA["required"]) == {
        "edited_sentence", "note", "severity_score", "semantic_effect", "skip", "reason",
    }
    assert set(PERTURB_VERIFY_V2_SCHEMA["required"]) == {
        "valid", "reason", "type_ok", "severity_ok", "naturalness_ok", "severity_score",
    }
    orig = "Le comité a publié un rapport détaillé sur les coûts de production."
    edited = "Le comité n'a pas publié un rapport détaillé sur les coûts de production."
    good = {
        "edited_sentence": edited, "note": "negated verb", "severity_score": 5,
        "semantic_effect": "the committee's publication is denied", "skip": False, "reason": None,
    }
    ok, probs, info = validate_llm_perturb_payload(
        "negation", orig, good, prompt_version=PERTURB_PROMPT_VERSION_V2,
    )
    assert ok, probs
    assert info["severity_score"] == 5 and info["semantic_effect"] == "the committee's publication is denied"
    for patch, match in (
        ({"severity_score": 3}, "rejects weak/minor edit"),
        ({"severity_score": 4}, "rejects weak/minor edit"),
        ({"severity_score": None}, "integer severity_score 1-5"),
        ({"severity_score": True}, "integer severity_score 1-5"),
        ({"semantic_effect": ""}, "non-empty semantic_effect"),
        ({"semantic_effect": None}, "non-empty semantic_effect"),
    ):
        bad = {**good, **patch}
        ok_b, probs_b, _ = validate_llm_perturb_payload(
            "negation", orig, bad, prompt_version=PERTURB_PROMPT_VERSION_V2,
        )
        assert not ok_b and any(match in str(p) for p in probs_b), (patch, probs_b)
    # Major op accepts 4 or 5, rejects 3.
    maj_op = "mask_infill"
    maj_good = {
        "edited_sentence": "Le comité a détruit un rapport détaillé sur les coûts de production.",
        "note": "replaced span", "severity_score": 4,
        "semantic_effect": "publication becomes destruction", "skip": False, "reason": None,
    }
    ok_m, probs_m, _ = validate_llm_perturb_payload(
        maj_op, orig, maj_good, prompt_version=PERTURB_PROMPT_VERSION_V2,
    )
    # May fail shape/ratio; force a clearly valid replacement crafted from the toy editor if so.
    if not ok_m:
        rid = "v2-major-test"
        maj_good["edited_sentence"] = _toy_llm_edit(orig, rid, maj_op)
        ok_m, probs_m, _ = validate_llm_perturb_payload(
            maj_op, orig, maj_good, prompt_version=PERTURB_PROMPT_VERSION_V2,
        )
    assert ok_m, probs_m
    ok_m3, probs_m3, _ = validate_llm_perturb_payload(
        maj_op, orig, {**maj_good, "severity_score": 3}, prompt_version=PERTURB_PROMPT_VERSION_V2,
    )
    assert not ok_m3 and any("rejects weak/minor edit" in str(p) for p in probs_m3)
    # v1 payload compatibility is unchanged (no severity evidence required; reason may be null).
    ok_v1, probs_v1, _ = validate_llm_perturb_payload(
        "negation", orig, {"edited_sentence": edited, "note": "v1", "skip": False, "reason": None},
    )
    assert ok_v1, probs_v1
    # v2 skips still require a reason; unsupported ops are rejected in v2.
    ok_skip, probs_skip, _ = validate_llm_perturb_payload(
        "negation", orig, {"skip": True, "reason": "no major edit possible", "edited_sentence": None},
        prompt_version=PERTURB_PROMPT_VERSION_V2,
    )
    assert ok_skip
    ok_bad_op, probs_bad_op, _ = validate_llm_perturb_payload(
        "tense", orig, good, prompt_version=PERTURB_PROMPT_VERSION_V2,
    )
    assert not ok_bad_op and any("does not support op" in str(p) for p in probs_bad_op)
    # num_swap works under both v1 (legacy op shape) and v2 (severity required).
    ns_orig = "La population était de 8 millions en 2010."
    ns_edit = "La population était de 18 millions en 2010."
    assert validate_llm_perturb_payload("num_swap", ns_orig, {
        "edited_sentence": ns_edit, "note": "8->18", "skip": False, "reason": None,
    })[0]
    ok_ns2, probs_ns2, info_ns2 = validate_llm_perturb_payload("num_swap", ns_orig, {
        "edited_sentence": ns_edit, "note": "8->18", "severity_score": 5,
        "semantic_effect": "population is ten million higher", "skip": False, "reason": None,
    }, prompt_version=PERTURB_PROMPT_VERSION_V2)
    assert ok_ns2, probs_ns2
    assert info_ns2["severity_score"] == 5


def test_v2_verifier_requires_reason_and_rejects_type_severity_naturalness_failures():
    base = {"valid": True, "reason": "edit passes all checks", "type_ok": True, "severity_ok": True,
            "naturalness_ok": True, "severity_score": 5}
    ok, probs, info = validate_perturb_verify_payload(
        base, prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2, op="negation",
    )
    assert ok, probs
    assert info["valid"] is True and info["reason"] and info["type_ok"] is True and info["severity_score"] == 5
    for patch, match in (
        ({"reason": ""}, "non-empty reason"),
        ({"reason": "   "}, "non-empty reason"),
        ({"reason": None}, "non-empty reason"),
        ({"type_ok": False}, "inconsistent with failed check"),
        ({"severity_ok": False}, "inconsistent with failed check"),
        ({"naturalness_ok": False}, "inconsistent with failed check"),
        ({"severity_score": 3}, "severity_score 3 < required 5"),
        ({"severity_score": 4}, "severity_score 4 < required 5"),
        ({"severity_score": 6}, "integer severity_score 1-5"),
        ({"type_ok": "yes"}, "boolean type_ok"),
    ):
        ok_b, probs_b, _ = validate_perturb_verify_payload(
            {**base, **patch}, prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2, op="negation",
        )
        assert not ok_b and any(match in str(p) for p in probs_b), (patch, probs_b)
    # Major op accepts 4; valid=false with flags false + non-empty reason is accepted.
    ok_m, probs_m, _ = validate_perturb_verify_payload(
        {**base, "severity_score": 4}, prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2, op="mask_infill",
    )
    assert ok_m, probs_m
    fail_payload = {"valid": False, "reason": "naturalness failure: unnatural target phrasing",
                    "type_ok": True, "severity_ok": True, "naturalness_ok": False, "severity_score": 4}
    ok_f, probs_f, info_f = validate_perturb_verify_payload(
        fail_payload, prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2, op="mask_infill",
    )
    assert ok_f, probs_f
    assert info_f["valid"] is False and info_f["naturalness_ok"] is False
    ok_f2, probs_f2, _ = validate_perturb_verify_payload(
        {**fail_payload, "reason": ""}, prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2, op="mask_infill",
    )
    assert not ok_f2 and any("non-empty reason" in str(p) for p in probs_f2)
    ok_f3, probs_f3, _ = validate_perturb_verify_payload(
        {**fail_payload, "valid": False, "type_ok": True, "severity_ok": True, "naturalness_ok": True,
         "severity_score": 5, "reason": "reject with no failing check"},
        prompt_version=PERTURB_VERIFY_PROMPT_VERSION_V2, op="mask_infill",
    )
    assert not ok_f3 and any("inconsistent with all checks true" in str(p) for p in probs_f3)
    # v1 legacy verifier compatibility: valid=true with null/empty reason still accepted.
    assert validate_perturb_verify_payload({"valid": True, "reason": None})[0]
    assert validate_perturb_verify_payload({"valid": False, "reason": "drift"})[0]
    assert not validate_perturb_verify_payload({"valid": False, "reason": ""})[0]


def test_v2_builder_offline_rows_have_prompt_version_severity_and_verifier_evidence():
    anchors, base_rows, langs = _llm_unit_fixture()
    cfg = _strength_cfg(ops=["negation", "num_swap"], tiers={"sparse": {"edits": [1, 1], "count": 2}})
    calls, failures = [], []
    rows, info = triplets.build_llm_perturb_rows(
        _V2FakeBackend(), anchors, base_rows, langs, cfg, 13,
        calls=calls, failures=failures, concurrency=1,
    )
    assert len(rows) == 2 and failures == []
    assert info["config"]["prompt_version"] == "v2"
    assert info["per_tier"]["sparse"]["generated"] == 2
    for r in rows:
        llm = r["annotations"]["llm"]
        assert llm["prompt_version"] == PERTURB_PROMPT_VERSION_V2
        assert llm["verify_prompt_version"] == PERTURB_VERIFY_PROMPT_VERSION_V2
        assert llm["quality_control"]["prompt_version"] == PERTURB_PROMPT_VERSION_V2
        assert llm["quality_control"]["verify_prompt_version"] == PERTURB_VERIFY_PROMPT_VERSION_V2
        assert r["provenance"]["prompt_version"] == PERTURB_PROMPT_VERSION_V2
        assert r["provenance"]["verify_prompt_version"] == PERTURB_VERIFY_PROMPT_VERSION_V2
        for ed in llm["edits"]:
            assert ed["provenance"]["request_id"].endswith(f":{PERTURB_PROMPT_VERSION_V2}")
            assert isinstance(ed["severity_score"], int) and ed["severity_score"] == 5
            assert ed["semantic_effect"] == "test meaning change"
            ver = ed["verifier"]
            assert ver["valid"] is True and ver["reason"] == "test verifier ok"
            assert ver["type_ok"] is True and ver["severity_ok"] is True and ver["naturalness_ok"] is True
            assert ver["severity_score"] == 5
        for err in r["annotations"]["errors"]:
            assert "severity 5/5" in err["note"] and "| effect: test meaning change" in err["note"]
    # v1 request ids keep the legacy suffix / v1 rows keep no v2-only fields.
    v1_calls, _ = [], []
    v1_rows, v1_info = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": 1})}, 13, calls=v1_calls, concurrency=1,
    )
    assert v1_info["config"].get("prompt_version") is None
    assert v1_rows and all(
        ed["provenance"]["request_id"].endswith(f":{PERTURB_PROMPT_VERSION_V1}")
        and "severity_score" not in ed and set(ed["verifier"]) == {
            "provider", "model", "request_id", "cached", "valid", "reason",
        }
        for r in v1_rows for ed in r["annotations"]["llm"]["edits"]
    )


# ---------------------------------------------------------------------------------------------
# Validator v2 e2e (offline replay)
# ---------------------------------------------------------------------------------------------

def _write_v2_replay_fixture(tmp_path: Path):
    ops = ["negation", "num_swap"]
    entries = []
    all_bases = []
    for title in ANCHOR_TITLES[:1]:
        slug = title.lower().replace(" ", "-")
        aid = f"en:{slug}"
        for lg in LANGS:
            if lg == "en":
                all_bases.append((f"{aid}:en:human", TEXTS[title]["en"]))
                continue
            doc_id = f"{aid}:{lg}"
            rid = f"improve:en2{lg}:{doc_id}:{IMPROVE_PROMPT_VERSION}"
            target = TEXTS[title][lg]
            if lg == REJECTED_LANG:
                payload = {"doc_id": doc_id, "edits": [{
                    "original": "zzzz-not-present-zzzz", "improved": "x", "category": "fluency/grammar",
                    "severity": "minor", "reason": "test rejection",
                }]}
            else:
                original = target[:12]
                better_text = target.replace(original, original + " ", 1)
                payload = {"doc_id": doc_id, "edits": [{
                    "original": original, "improved": original + " ", "category": "fluency/grammar",
                    "severity": "minor", "reason": "test minimal edit",
                }]}
                all_bases.append((f"{aid}:{lg}:better", better_text))
            entries.append({"request_id": rid, "response": payload})
            all_bases.append((f"{aid}:{lg}:human", target))
    for base_id, base_text in all_bases:
        for op in ops:
            seed_key = f"13:{base_id}:n1:{op}:step0"
            order = triplets._llm_sentence_order(base_text, seed_key, [])
            if not order:
                continue
            orig = str(order[0].text)
            rid = triplets.llm_perturb_request_id(
                base_id, 1, op, 0, op, 0, prompt_version=PERTURB_PROMPT_VERSION_V2,
            )
            entries.append({"request_id": rid, "response": _v2_edit_payload(op, orig, rid)})
            entries.append({"request_id": rid + ":verify", "response": _v2_verify_payload(op)})
    fixture = tmp_path / "v2_replay.jsonl"
    fixture.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    return fixture


def test_validator_accepts_v2_manifest_and_rows_and_rejects_v2_tamper(tmp_path, monkeypatch):
    from test_llm_perturbation_triplets import _resync_manifest_files
    from test_triplets import _load_validator, _write_jsonl

    fixture = _write_v2_replay_fixture(tmp_path)
    patch = {
        "llm_perturbation": {**_llm_cfg(["negation", "num_swap"], {"1": "all"}, enabled=True, seed=13),
                             "prompt_version": "v2"},
        "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                     "pairs_per_anchor": 4, "negatives_per_positive": 2,
                     "multi_negatives_per_positive": 1,
                     "negative_ops": ["char_typo", "word_drop"]},
    }
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, patch=patch)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    llm_rows = [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    assert manifest["prompt_versions"]["perturb"] == PERTURB_PROMPT_VERSION_V2
    assert manifest["prompt_versions"]["perturb_verify"] == PERTURB_VERIFY_PROMPT_VERSION_V2
    assert manifest["config"]["llm_perturbation"]["prompt_version"] == "v2"
    assert len(llm_rows) == 16
    assert all(
        ed["severity_score"] == 5 and ed["semantic_effect"] and ed["verifier"]["reason"]
        and ed["verifier"]["type_ok"] is True for r in llm_rows for ed in r["annotations"]["llm"]["edits"]
    )
    validator = _load_validator()
    assert validator.validate(out) == []

    def copy_and_patch(name, mutate):
        import shutil

        d = tmp_path / name
        shutil.copytree(out, d)
        cands = _jsonl(d / "candidates.jsonl")
        mutate(cands)
        _write_jsonl(d / "candidates.jsonl", cands)
        _write_jsonl(d / "subsets" / "negative_llm.jsonl",
                     [r for r in cands if r.get("group") == "negative_llm"])
        _resync_manifest_files(d)
        return d, validator.validate(d)

    _, errs = copy_and_patch(
        "v2_verifier_empty_reason",
        lambda cands: next(r for r in cands if r["candidate_kind"] == "llm_perturbed")["annotations"]["llm"]
        ["edits"][0]["verifier"].__setitem__("reason", ""),
    )
    assert any("verifier.reason must be non-empty for v2" in e for e in errs), errs[:10]

    _, errs = copy_and_patch(
        "v2_edit_low_severity",
        lambda cands: next(r for r in cands if r["candidate_kind"] == "llm_perturbed")["annotations"]["llm"]
        ["edits"][0].__setitem__("severity_score", 3),
    )
    assert any("not a valid single-edit payload" in e or "severity_score" in e for e in errs), errs[:10]

    _, errs = copy_and_patch(
        "v2_verifier_flag_false",
        lambda cands: next(r for r in cands if r["candidate_kind"] == "llm_perturbed")["annotations"]["llm"]
        ["edits"][0]["verifier"].__setitem__("severity_ok", False),
    )
    assert any("failed v2 checks" in e or "inconsistent" in e for e in errs), errs[:10]

    # Manifest prompt version mismatch with config prompt_version=v2.
    d = tmp_path / "v2_manifest_pv_mismatch"
    import shutil

    shutil.copytree(out, d)
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["prompt_versions"]["perturb"] = PERTURB_PROMPT_VERSION_V1
    m["prompt_versions"]["perturb_verify"] = PERTURB_VERIFY_PROMPT_VERSION
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("prompt_versions.perturb" in e for e in errs), errs[:10]
    assert any("prompt_versions.perturb_verify" in e for e in errs), errs[:10]


# ---------------------------------------------------------------------------------------------
# Script / budget guard / bundle tests
# ---------------------------------------------------------------------------------------------

def test_rerun_script_parse_args():
    mod = _load_rerun_module()
    args = mod.parse_args(["--config", str(V2_CONFIG)])
    assert args.config == str(V2_CONFIG)
    assert args.backend == "openai" and args.max_cost_usd == 3.0
    assert args.concurrency is None and args.reasoning_effort is None and args.model is None
    assert args.resume is False and args.no_checkpoint is False
    args2 = mod.parse_args([
        "--config", "x.json", "--backend", "openai", "--model", "gpt-6-luna",
        "--reasoning-effort", "low", "--concurrency", "6", "--max-cost-usd", "0.75",
        "--out-dir", "tmp/out", "--max-semantic-retries", "2", "--resume",
    ])
    assert (args2.model, args2.reasoning_effort, args2.concurrency, args2.max_cost_usd) == ("gpt-6-luna", "low", 6, 0.75)
    assert args2.out_dir == "tmp/out" and args2.max_semantic_retries == 2 and args2.resume is True
    with pytest.raises(SystemExit):
        mod.parse_args(["--config", "x.json", "--backend", "bogus"])


def test_budget_guard_denies_before_call_accounts_cost_and_persists(tmp_path):
    mod = _load_rerun_module()
    backend = _CountingV2Backend(cost_usd=0.0005)
    state = tmp_path / "budget_state.json"
    guard = mod.BudgetGuard(backend, max_cost_usd=0.0, state_path=state, max_semantic_retries=0,
                            max_output_tokens=16)
    with pytest.raises(LLMBudgetExceeded, match="would exceed cap"):
        guard.complete_json("req-1", "system", "user", schema_name="s", schema={"type": "object"})
    assert backend.calls == [] and guard.stopped is True and guard.denied_calls == 1
    assert guard.spent_usd == 0.0
    persisted = json.loads(state.read_text(encoding="utf-8"))
    assert persisted["spent_usd"] == 0.0 and persisted["denied_calls"] == 1 and persisted["stopped"] is True

    backend2 = _CountingV2Backend(cost_usd=0.0005)
    state2 = tmp_path / "budget_state_ok.json"
    guard2 = mod.BudgetGuard(backend2, max_cost_usd=1.0, state_path=state2, max_semantic_retries=0,
                             max_output_tokens=16)
    resp = guard2.complete_json("req-2", "system", "user", schema_name="s", schema={"type": "object"})
    assert resp.request_id == "req-2" and backend2.calls == ["req-2"]
    assert guard2.spent_usd == pytest.approx(0.0005)
    assert guard2.remaining_usd() < 1.0 and guard2.remaining_usd() > 0.99
    # Resume loads cumulative spend from state.
    guard_resume = mod.BudgetGuard(backend2, max_cost_usd=1.0, state_path=state2, max_semantic_retries=0,
                                   max_output_tokens=16, resume=True)
    assert guard_resume.spent_usd == pytest.approx(0.0005)
    # Upper bound grows with retries and max_output_tokens.
    lo = guard2._call_upper_bound("sys", "user", {}, 16, 0)
    hi = guard2._call_upper_bound("sys", "user", {}, 16, 2)
    hi_tokens = guard2._call_upper_bound("sys", "user", {}, 1024, 2)
    assert 0 < lo < hi < hi_tokens


def test_builder_budget_stop_is_graceful_and_reports_shortfall():
    mod = _load_rerun_module()
    anchors, base_rows, langs = _llm_unit_fixture()
    backend = _CountingV2Backend()
    guard = mod.BudgetGuard(backend, max_cost_usd=0.0, max_semantic_retries=2, max_output_tokens=1024)
    calls, failures = [], []
    cfg = _strength_cfg(tiers={"sparse": {"edits": [1, 1], "count": 2}})
    rows, info = triplets.build_llm_strength_tier_rows(
        guard, anchors, base_rows, langs, cfg, 13, calls=calls, failures=failures, concurrency=2,
    )
    assert rows == [] and calls == [] and failures == []
    assert info["total_generated"] == 0 and info["total_shortfall"] == 2
    assert info.get("budget_stopped") is True
    assert backend.calls == []  # guard refuses before any backend call
    st = info["per_tier"]["sparse"]
    assert st["generated"] == 0 and st["shortfall"] == 2 and st["exhausted"] is True
    assert st["by_n"]["1"]["budget_stopped"] is True and st["by_n"]["1"]["shortfall"] == 2


def test_rerun_script_load_source_and_build_bundle(tmp_path):
    mod = _load_rerun_module()
    src = tmp_path / "src_dataset"
    src.mkdir()
    anchors = [{"anchor_id": "en:test-article", "source_title": "Test Article", "topic": "t",
                "languages": ["en", "fr"], "docs": {}}]
    (src / "anchors.jsonl").write_text(json.dumps(anchors[0], ensure_ascii=False) + "\n", encoding="utf-8")
    cands = [
        {"record_id": "en:test-article:en:human", "candidate_kind": "human", "candidate_text": "A B C " * 20,
         "base_record_id": None, "lang": "en", "base_tier": "human"},
        {"record_id": "en:test-article:fr:better", "candidate_kind": "better", "candidate_text": "D E F " * 20,
         "base_record_id": None, "lang": "fr", "base_tier": "better", "no_op_better": False,
         "edits": [{"original": "x", "improved": "y"}]},
        {"record_id": "en:test-article:fr:perturbed", "candidate_kind": "perturbed",
         "candidate_text": "rule text", "base_record_id": "en:test-article:fr:better", "lang": "fr",
         "base_tier": "better", "huge_unused_field": "x" * 100},
        {"record_id": "en:test-article:fr:rtt", "candidate_kind": "rtt_perturbed",
         "candidate_text": "rtt text", "base_record_id": "en:test-article:fr:better", "lang": "fr"},
        {"record_id": "en:test-article:fr:oldllm", "candidate_kind": "llm_perturbed",
         "candidate_text": "old llm text", "base_record_id": "en:test-article:fr:better", "lang": "fr"},
    ]
    cand_path = src / "candidates.jsonl"
    with cand_path.open("w", encoding="utf-8") as fh:
        for c in cands:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    manifest = {
        "name": "mini-src", "dataset_type": "triplets",
        "files": {"candidates.jsonl": {"rows": len(cands), "bytes": cand_path.stat().st_size,
                                       "sha256": mod._sha256_file(cand_path)}},
    }
    (src / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    loaded = mod.load_source_dataset(src)
    assert loaded["counts_by_kind"] == {"better": 1, "human": 1, "llm_perturbed": 1, "perturbed": 1, "rtt_perturbed": 1}
    assert {r["record_id"] for r in loaded["base_rows"]} == {
        "en:test-article:en:human", "en:test-article:fr:better",
    }
    assert loaded["rule_rows"] == [{"base_record_id": "en:test-article:fr:better", "candidate_text": "rule text"}]
    assert len(loaded["anchors"]) == 1

    # Build a minimal experiment bundle and verify evaluator compatibility.
    cfg = triplets.load_triplets_config(V2_CONFIG)
    row = {
        "record_id": "en:test-article:fr:better:llm_negation", "anchor_id": "en:test-article",
        "lang": "fr", "base_tier": "better", "base_record_id": "en:test-article:fr:better",
        "doc_id": "en:test-article:fr", "candidate_kind": "llm_perturbed", "group": "negative_llm",
        "negative_family": "llm", "role": "perturbed", "complexity": "single",
        "perturbation": "llm_negation", "perturbation_ops": ["llm_negation"],
        "perturbation_tier": "sparse", "n_injected_errors": 1,
        "base_text": "Le comité a publié un rapport.", "candidate_text": "Le comité n'a pas publié un rapport.",
        "annotations": {"label_status": "llm_generated_pending_audit", "errors": [], "scores": None,
                        "llm": {"prompt_version": PERTURB_PROMPT_VERSION_V2, "edits": []}},
        "provenance": {"ops": ["negation"], "prompt_version": PERTURB_PROMPT_VERSION_V2},
    }
    info = {
        "total_requested": 80, "total_generated": 1, "total_shortfall": 79,
        "base_rows_total": 2, "attempts_total": 1, "verify_attempts_total": 1,
        "orphaned_accepted_calls": 0, "verify_orphaned_accepted_calls": 0,
        "call_summary": {"requests": 1, "accepted": 1, "skipped": 0, "rejected": 0},
        "per_tier": {
            "sparse": {"requested": 80, "generated": 1, "shortfall": 79, "exhausted": True,
                       "edits_range": [1, 2], "requested_by_n": {"1": 40, "2": 40},
                       "generated_by_n": {"1": 1, "2": 0}, "shortfall_by_n": {"1": 39, "2": 40},
                       "attempts_total": 1, "verify_attempts_total": 1, "skip_counts": {},
                       "sentence_attempt_outcomes": {"accepted": 1},
                       "llm_calls": {"requests": 1, "accepted": 1, "skipped": 0, "rejected": 0},
                       "verify_calls": {"requests": 1, "accepted": 1, "skipped": 0, "rejected": 0},
                       "orphaned_accepted_calls": 0, "verify_orphaned_accepted_calls": 0,
                       "by_lang": {"fr": {"better": 1}}, "ops_distribution": {"negation": 1}},
            "medium": {"requested": 40, "generated": 0, "shortfall": 40, "exhausted": True,
                       "edits_range": [3, 4], "requested_by_n": {"3": 20, "4": 20},
                       "generated_by_n": {"3": 0, "4": 0}, "shortfall_by_n": {"3": 20, "4": 20},
                       "attempts_total": 0, "verify_attempts_total": 0, "skip_counts": {},
                       "sentence_attempt_outcomes": {}, "llm_calls": {}, "verify_calls": {},
                       "orphaned_accepted_calls": 0, "verify_orphaned_accepted_calls": 0,
                       "by_lang": {}, "ops_distribution": {}},
            "heavy": {"requested": 20, "generated": 0, "shortfall": 20, "exhausted": True,
                      "edits_range": [5, 5], "requested_by_n": {"5": 20},
                      "generated_by_n": {"5": 0}, "shortfall_by_n": {"5": 20},
                      "attempts_total": 0, "verify_attempts_total": 0, "skip_counts": {},
                      "sentence_attempt_outcomes": {}, "llm_calls": {}, "verify_calls": {},
                      "orphaned_accepted_calls": 0, "verify_orphaned_accepted_calls": 0,
                      "by_lang": {}, "ops_distribution": {}},
        },
    }
    call = {"request_id": "r1", "kind": "llm_perturb", "status": "accepted", "cost_usd": 0.001,
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}
    out_dir = tmp_path / "bundle"
    guard = mod.BudgetGuard(_CountingV2Backend(), max_cost_usd=3.0, state_path=out_dir / "budget_state.json")
    summary = mod.build_experiment_outputs(
        out_dir=out_dir, cfg=cfg, cfg_path=str(V2_CONFIG), source=loaded, source_dir=src, rows=[row],
        info=info, calls=[call], failures=[], guard=guard,
        runtime={"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low",
                 "concurrency": 6, "checkpoint_dir": None},
        elapsed_sec=1.5, created_utc="2026-12-22T00:00:00Z",
    )
    assert summary["experiment"]["status"] == "completed"
    assert summary["experiment"]["gold"] is False
    assert summary["experiment"]["label_status"] == "llm_generated_pending_audit"
    assert summary["generation"]["generated"] == 1 and summary["generation"]["edits_total"] == 0
    assert summary["generation"]["by_op"] == {"negation": 1}
    assert summary["cost_tokens"]["gen_plus_verify_cost_usd"] == pytest.approx(0.001)
    assert summary["config"]["prompt_version"] == PERTURB_PROMPT_VERSION_V2
    assert summary["outputs"]["dataset_manifest"].endswith("dataset\\manifest.json") or \
        summary["outputs"]["dataset_manifest"].endswith("dataset/manifest.json")
    for name in ("candidates.jsonl", "calls.jsonl", "failures.jsonl", "usage.json", "experiment_summary.json",
                 "dataset/manifest.json", "dataset/candidates.jsonl", "budget_state.json"):
        assert (out_dir / name).exists(), name
    manifest = json.loads((out_dir / "dataset" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_type"] == "triplets"
    assert manifest["prompt_versions"]["perturb"] == PERTURB_PROMPT_VERSION_V2
    assert manifest["prompt_versions"]["perturb_verify"] == PERTURB_VERIFY_PROMPT_VERSION_V2
    data = load_perturbation_dataset(out_dir / "dataset")
    assert len(data["eval_rows"]) == 1
    selected, meta = select_perturbation_sample(data["eval_rows"])
    assert len(selected) == 1 and meta["strata"]["llm:sparse"]["selected"] == 1
