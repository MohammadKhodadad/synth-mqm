"""Offline tests for LLM single/multi perturbation in the triplet pipeline (no network/live calls)."""

from __future__ import annotations

import difflib
import hashlib
import itertools
import json
import math
import re
import shutil
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_triplets import (  # noqa: E402
    ANCHOR_TITLES,
    LANGS,
    REJECTED_LANG,
    TEXTS,
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
)

from synth_mqm import triplets  # noqa: E402
from synth_mqm.llm import ChatResponse, LLMValidationError  # noqa: E402
from synth_mqm.llm_perturb import (  # noqa: E402
    LLM_OPS,
    PERTURB_QC_VERSION,
    PERTURB_VERIFY_PROMPT_VERSION,
    levenshtein_ratio,
    llm_edit_region,
    minimal_edit_region,
    single_edit_region,
)
from synth_mqm.llm_perturb import lang_name as llm_lang_name  # noqa: E402
from synth_mqm.perturb import word_count  # noqa: E402
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION, PERTURB_PROMPT_VERSION  # noqa: E402
from synth_mqm.scoring import error_weight, score_errors  # noqa: E402

LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"
LLM_TEST_OPS = ["negation", "unit_substitution", "terminology_substitution", "modality_change"]


def _llm_cfg(ops=None, counts=None, *, enabled=True, seed=13, verify=True, base_tier="better"):
    return {
        "enabled": enabled,
        "counts": dict(counts if counts is not None else {"1": "all", "2": "all"}),
        "ops": list(ops if ops is not None else LLM_TEST_OPS),
        "seed": seed,
        "verify": verify,
        "base_tier": base_tier,
    }


def _llm_unit_fixture():
    langs = ["en", "fr", "de"]
    aid = "en:test-article"
    title = "Test Article"
    docs = {}
    for lg in langs:
        docs[lg] = {"doc_id": f"{aid}:{lg}", "text": TEXTS[title][lg], "title": title,
                    "url": f"https://{lg}.wikipedia.org/wiki/{title}", "revision_id": 1,
                    "timestamp": "2026-12-16T12:00:00Z"}
    anchors = [{"anchor_id": aid, "topic": "t", "docs": docs}]
    base_rows = []

    def _base(lang, tier, text, doc_id=None):
        return {
            "record_id": f"{aid}:{lang}:{tier}", "anchor_id": aid, "lang": lang, "base_tier": tier,
            "doc_id": doc_id or f"{aid}:{lang}", "topic": "t", "title": title,
            "url": f"https://{lang}.wikipedia.org/wiki/{title}", "revision_id": 1,
            "timestamp": "2026-12-16T12:00:00Z", "candidate_text": text,
        }

    base_rows.append(_base("en", "human", TEXTS[title]["en"]))
    base_rows.append(_base("fr", "human", TEXTS[title]["fr"]))
    base_rows.append(_base("de", "human", TEXTS[title]["de"]))
    base_rows.append(_base("fr", "better", TEXTS["Second Article"]["fr"]))
    return anchors, base_rows, langs


def _toy_llm_edit(sentence, request_id, op="any"):
    spec = LLM_OPS.get(op) if op else None
    shape = str(spec.get("edit_shape") or "any") if spec else "any"
    token = "t" + hashlib.md5(request_id.encode("utf-8")).hexdigest()[:4]
    if shape == "replacement":
        # Replace one word/character with a same-length mutated token so QC shape+Levenshtein pass.
        letters = "abcdefghijklmnopqrstuvwxyz"
        digest = hashlib.md5(request_id.encode("utf-8")).hexdigest()
        m = re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", sentence)
        if m:
            word = m.group()
            repl = "".join(letters[int(digest[i % len(digest)], 16) % 26] for i in range(len(word)))
            if word[0].isupper():
                repl = repl[0].upper() + repl[1:]
            if repl.lower() == word.lower():
                repl = letters[(int(digest[:2], 16) + 1) % 26] + repl[1:]
                if word[0].isupper():
                    repl = repl[0].upper() + repl[1:]
            return sentence[:m.start()] + repl + sentence[m.end():]
        alpha_idx = [i for i, ch in enumerate(sentence) if ch.isalpha()]
        idx = alpha_idx[int(digest[:4], 16) % len(alpha_idx)] if alpha_idx else len(sentence) // 2
        ch = sentence[idx] if sentence else "a"
        repl_char = letters[int(digest[4:8], 16) % 26]
        if repl_char == ch.lower():
            repl_char = letters[(int(digest[4:8], 16) + 1) % 26]
        return sentence[:idx] + repl_char + sentence[idx + 1:]
    if shape == "deletion":
        m = re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", sentence)
        if m and len(sentence) > len(m.group()) + 2:
            return sentence[:m.start()] + sentence[m.end():]
        return sentence[:-2] if len(sentence) > 2 else sentence[:-1]
    sp = sentence.find(" ")
    if 0 < sp < len(sentence) - 2:
        return sentence[:sp + 1] + token + " " + sentence[sp + 1:]
    return sentence[:-1] + " " + token + sentence[-1:]


def _extract_target_sentence(user_prompt):
    for line in user_prompt.splitlines():
        if line.startswith("Target sentence ("):
            q1, q2 = line.find('"'), line.rfind('"')
            if 0 <= q1 < q2:
                return line[q1 + 1:q2]
    first_line = user_prompt.split("\n", 1)[0]
    q1, q2 = first_line.find('"'), first_line.rfind('"')
    return first_line[q1 + 1:q2] if 0 <= q1 < q2 else ""


def _parse_llm_rid(rid):
    m = re.match(
        r"^perturb:llm:(?P<base>.+):n(?P<n>\d+):(?P<combo>[^:]+):step(?P<step>\d+):(?P<op>[^:]+):"
        r"attempt(?P<attempt>\d+):(?P<pv>[^:]+)$", rid,
    )
    assert m, f"unexpected LLM request id: {rid}"
    return m.groupdict()


def _resync_manifest_files(d):
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for fname in ("documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl"):
        p = d / fname
        with p.open(encoding="utf-8") as fh:
            n_rows = sum(1 for _ in fh)
        manifest["files"][fname] = {
            "rows": n_rows, "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


class _FakeLLMBackend:
    name = "test-backend"
    model = "test-model"

    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None, max_output_tokens=None):
        self.calls.append(request_id)
        is_verify = request_id.endswith(":verify")
        base_rid = request_id[:-len(":verify")] if is_verify else request_id
        info = _parse_llm_rid(base_rid)
        info["verify"] = is_verify
        info["rid"] = request_id
        if is_verify:
            info["sentence"] = ""
            outcome = self.handler(info, request_id) if self.handler else None
            if isinstance(outcome, Exception):
                raise outcome
            payload = {"valid": True, "reason": "ok"} if outcome is None else outcome
        else:
            info["sentence"] = _extract_target_sentence(user)
            outcome = self.handler(info, request_id) if self.handler else None
            if isinstance(outcome, Exception):
                raise outcome
            if outcome is None:
                payload = {"edited_sentence": _toy_llm_edit(info["sentence"], request_id, info["op"]),
                           "note": f"test {info['op']}", "skip": False, "reason": None}
            else:
                payload = outcome
        if validator is not None:
            ok, probs = validator(payload)
            if not ok:
                raise LLMValidationError(
                    f"validation failed for {request_id}", problems=probs,
                    usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                    cost_usd=0.0, attempts=1,
                )
        usage = {"input_tokens": 1, "cached_input_tokens": 0, "cache_write_tokens": 0,
                 "output_tokens": 1, "reasoning_tokens": 0, "total_tokens": 2}
        return ChatResponse(request_id=request_id, text=json.dumps(payload, ensure_ascii=False), parsed=payload,
                            model=self.model, usage=usage, cost_usd=0.0, cached=False, attempts=1, provider="test")


def test_llm_perturbation_config_and_catalogue(tmp_path):
    cfg = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang.json")
    lcfg = cfg["llm_perturbation"]
    assert lcfg["enabled"] is True
    assert lcfg["counts"] == {"1": 140, "2": 70}
    legacy_ops = [o for o in LLM_OPS if o != "num_swap"]
    assert lcfg["ops"] == legacy_ops and len(lcfg["ops"]) == 21
    assert "num_swap" in LLM_OPS and len(LLM_OPS) == 22
    assert lcfg["seed"] == 13
    assert lcfg["verify"] is True
    assert lcfg["base_tier"] == "better"
    for op in ("unit_substitution", "terminology_substitution", "modality_change",
               "lexical_consistency", "tense_consistency", "conjunction_substitution"):
        assert op in LLM_OPS
        spec = LLM_OPS[op]
        assert set(spec) >= {"category", "subcategory", "severity", "description", "instruction", "research",
                             "max_levenshtein_ratio", "edit_shape"}
        assert spec["description"] and spec["instruction"] and spec["research"]
    assert LLM_OPS["lexical_consistency"]["subcategory"] == "terminology"
    assert LLM_OPS["tense_consistency"]["severity"] == "major"
    assert "MetaDocEval" in LLM_OPS["lexical_consistency"]["research"]
    assert "MetaDocEval" in LLM_OPS["tense_consistency"]["research"]
    assert "MetaDocEval" in LLM_OPS["conjunction_substitution"]["research"]
    assert "MetaDocEval PRO" in LLM_OPS["gender_pronoun"]["research"]
    # every op declares an explicit MetaDocEval Levenshtein threshold / shape
    expected_ratios = {
        "tense": 0.30, "aspect": 0.30, "tense_consistency": 0.30, "interrogative": 0.30,
        "plausible_insert": 0.35, "mask_infill": 0.35, "omit_subject": 0.25, "omit_ne": 0.25,
    }
    for op, spec in LLM_OPS.items():
        assert isinstance(spec.get("max_levenshtein_ratio"), float)
        assert spec["max_levenshtein_ratio"] == expected_ratios.get(op, 0.20), op
        assert spec.get("edit_shape") in ("any", "insertion", "deletion", "replacement"), op
    assert LLM_OPS["negation"]["severity"] == "critical"
    assert LLM_OPS["mask_infill"]["research"].startswith("SMAUG")
    for code, name in (("en", "English"), ("is", "Icelandic"), ("fr", "French"), ("de", "German"),
                       ("pt", "Portuguese"), ("es", "Spanish"), ("zh", "Chinese"), ("ja", "Japanese"),
                       ("ru", "Russian")):
        assert llm_lang_name(code) == name

    def _base(**patch):
        base = {
            "name": "llm-cfg", "languages": list(LANGS), "seed": 13,
            "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
            "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                         "pairs_per_anchor": 4, "negatives_per_positive": 2,
                         "negative_ops": ["char_typo", "word_drop"]},
            "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
        }
        for k, v in patch.items():
            base[k] = v
        p = tmp_path / f"llm-cfg-{len(list(tmp_path.glob('llm-cfg-*.json')))}.json"
        p.write_text(json.dumps(base), encoding="utf-8")
        return p

    c0 = triplets.load_triplets_config(_base())
    assert c0["llm_perturbation"] == {
        "enabled": False, "counts": {}, "ops": list(LLM_OPS.keys()), "seed": 13, "verify": True,
        "base_tier": "better",
    }
    for counts in ({"1": 0, "2": 0}, {}, None):
        c = triplets.load_triplets_config(_base(llm_perturbation={
            "enabled": False, "counts": counts, "ops": list(LLM_OPS.keys()), "seed": None}))
        assert c["llm_perturbation"]["enabled"] is False and c["llm_perturbation"]["verify"] is True
        assert c["llm_perturbation"]["base_tier"] == "better"
    for bt in ("better", "human", "both"):
        c = triplets.load_triplets_config(_base(llm_perturbation={
            "enabled": False, "counts": {"1": 0}, "ops": list(LLM_TEST_OPS), "seed": 13, "base_tier": bt}))
        assert c["llm_perturbation"]["base_tier"] == bt
    for mcfg in ({"enabled": True, "count": 3, "min_errors": 2, "max_errors": 2, "ops": ["char_typo", "word_drop"]},
                 {"enabled": True, "counts": {"1": "all", "2": 1}, "ops": ["char_typo", "word_drop"]}):
        c = triplets.load_triplets_config(_base(
            multi_perturbation=mcfg,
            triplets={"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                      "pairs_per_anchor": 4, "negatives_per_positive": 2,
                      "negative_ops": ["char_typo", "word_drop"]},
            llm_perturbation={"enabled": True, "counts": {"1": "all", "2": 2, "3": 0},
                              "ops": ["negation", "unit_substitution", "modality_change"], "seed": 7,
                              "verify": False},
        ))
        assert c["llm_perturbation"]["counts"] == {"1": "all", "2": 2, "3": 0}
        assert c["llm_perturbation"]["seed"] == 7 and c["llm_perturbation"]["enabled"] is True
        assert c["llm_perturbation"]["verify"] is False

    bad_cases = [
        ({"enabled": "yes"}, "enabled must be a boolean"),
        ({"bogus": 1}, "unknown llm_perturbation config key"),
        ({"ops": []}, "ops must be a non-empty list"),
        ({"ops": ["negation", "negation"]}, "ops contains duplicates"),
        ({"ops": ["negation", "bogus"]}, "unknown llm_perturbation.ops"),
        ({"ops": ["llm_negation"]}, "unknown llm_perturbation.ops"),
        ({"enabled": True, "counts": {}}, "requires a non-empty llm_perturbation.counts"),
        ({"enabled": True, "counts": None}, "requires a non-empty llm_perturbation.counts"),
        ({"counts": []}, "counts must be a JSON object"),
        ({"counts": {"0": 1}}, "key '0' invalid"),
        ({"counts": {"01": 1}}, "key '01' invalid"),
        ({"counts": {"x": 1}}, "invalid"),
        ({"counts": {"5": 1}}, "error count 5 exceeds len"),
        ({"counts": {"1": -1}}, "non-negative integer"),
        ({"counts": {"1": True}}, "non-negative integer"),
        ({"counts": {"1": "ALL"}}, "non-negative integer"),
        ({"seed": True}, "seed must be an integer or null"),
        ({"seed": "13"}, "seed must be an integer or null"),
        ({"verify": "yes"}, "verify must be a boolean"),
        ({"verify": 1}, "verify must be a boolean"),
        ({"base_tier": "all"}, "base_tier must be one of 'better', 'human', 'both'"),
        ({"base_tier": None}, "base_tier must be one of 'better', 'human', 'both'"),
        ({"base_tier": 1}, "base_tier must be one of 'better', 'human', 'both'"),
    ]
    for patch, match in bad_cases:
        block = {"enabled": False, "counts": {"1": 0}, "ops": list(LLM_TEST_OPS), "seed": 13, "verify": True}
        block.update(patch)
        with pytest.raises(ValueError, match=match):
            triplets.load_triplets_config(_base(llm_perturbation=block))


def _assert_llm_row_replays(row, base_rows):
    base = next(b for b in base_rows if b["record_id"] == row["base_record_id"])
    assert row["candidate_kind"] == "llm_perturbed" and row["role"] == "perturbed"
    assert row["base_text"] == base["candidate_text"]
    assert row["annotations"]["label_status"] == "llm_generated_pending_audit"
    llm = row["annotations"]["llm"]
    assert llm["prompt_version"] == PERTURB_PROMPT_VERSION
    qc_summary = llm["quality_control"]
    assert qc_summary["qc_version"] == PERTURB_QC_VERSION
    assert qc_summary["verified"] == qc_summary["verify"]
    assert qc_summary["ops"] == row["provenance"]["ops"]
    edits = llm["edits"]
    ops_full = row["perturbation_ops"]
    assert len(edits) == len(ops_full) == row["n_injected_errors"]
    assert [e["perturbation"] for e in edits] == ops_full
    assert [e["op"] for e in edits] == [p[4:] for p in ops_full]
    cur = row["base_text"]
    for ed, op_full in zip(edits, ops_full, strict=True):
        raw_op = op_full[4:]
        s, e = ed["orig_start"], ed["orig_end"]
        assert cur[s:e] == ed["original_sentence"]
        assert ed["provenance"]["request_id"] and not ed["provenance"]["cached"]
        assert set(ed["provenance"]) == {"provider", "model", "request_id", "cached"}
        sim = round(difflib.SequenceMatcher(None, ed["original_sentence"], ed["edited_sentence"], autojunk=False).ratio(), 4)
        assert ed["similarity"] == sim
        qc = ed["qc"]
        assert set(qc) == {"similarity", "levenshtein_ratio", "threshold", "checks"}
        assert qc["similarity"] == sim
        assert qc["threshold"] == LLM_OPS[raw_op]["max_levenshtein_ratio"]
        assert qc["levenshtein_ratio"] == round(
            levenshtein_ratio(ed["original_sentence"], ed["edited_sentence"]), 6
        )
        assert qc["levenshtein_ratio"] <= qc["threshold"]
        assert qc["checks"]["levenshtein_ok"] is True and qc["checks"]["shape_ok"] is True
        assert qc["checks"]["single_edit_region"] is True
        if qc_summary["verified"]:
            ver = ed["verifier"]
            assert isinstance(ver, dict)
            assert set(ver) == {"provider", "model", "request_id", "cached", "valid", "reason"}
            assert ver["valid"] is True
            assert ver["provider"] and ver["model"] and isinstance(ver["cached"], bool)
            assert ver["request_id"] == ed["provenance"]["request_id"] + ":verify"
            assert qc_summary["verify_prompt_version"] == PERTURB_VERIFY_PROMPT_VERSION
        else:
            assert ed["verifier"] is None
        cur = cur[:s] + ed["edited_sentence"] + cur[e:]
    assert cur == row["candidate_text"]
    errs = row["annotations"]["errors"]
    assert [e["perturbation"] for e in errs] == ops_full
    assert len(errs) == row["n_injected_errors"]
    for err, op_full in zip(errs, ops_full, strict=True):
        spec = LLM_OPS[op_full[4:]]
        assert err["category"] == spec["category"] and err["subcategory"] == spec["subcategory"]
        assert err["type"] == f"{spec['category']}/{spec['subcategory']}"
        assert err["severity"] == spec["severity"]
        assert err["weight"] == error_weight(spec["category"], spec["subcategory"], spec["severity"])
        s, e = err["span_start"], err["span_end"]
        assert 0 <= s <= e <= len(row["candidate_text"])
        assert row["candidate_text"][s:e] == err["span_text"]
        if e == s:
            assert err["removed_text"] and err["original_span_text"] is None
        else:
            assert err["removed_text"] is None
    spans = sorted((e["span_start"], e["span_end"]) for e in errs)
    for a, b in zip(spans, spans[1:], strict=False):
        assert not triplets.spans_conflict(a[0], a[1], b[0], b[1])
    assert row["annotations"]["scores"] == score_errors(errs, max(1, word_count(row["candidate_text"])))
    assert row["annotations"]["scores"]["error_count"] == row["n_injected_errors"]


def test_llm_perturbation_single_multi_all_numeric_shortfall():
    anchors, base_rows, langs = _llm_unit_fixture()
    cfg = {"llm_perturbation": _llm_cfg(LLM_TEST_OPS, {"1": "all", "2": "all", "3": 99})}
    calls, failures = [], []
    rows, info = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs, cfg, 13, calls=calls, failures=failures, concurrency=1,
    )
    calls_b, failures_b = [], []
    rows_b, info_b = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs, cfg, 13, calls=calls_b, failures=failures_b, concurrency=1,
    )
    assert rows == rows_b and info == info_b
    assert len({r["record_id"] for r in rows}) == len(rows)
    assert failures == [] and all(c["status"] == "accepted" for c in calls)
    # Default base_tier="better": one base per doc — better where available else human; English uses human.
    assert info["base_rows_total"] == 3 and info["base_tier"] == "better"
    assert info["config"]["base_tier"] == "better"
    assert all(r["candidate_kind"] == "llm_perturbed" and r["group"] == "negative_llm" for r in rows)
    assert {r["base_record_id"] for r in rows} == {
        "en:test-article:en:human", "en:test-article:fr:better", "en:test-article:de:human"}
    assert any(r["lang"] == "en" and r["base_tier"] == "human" for r in rows)
    assert any(r["lang"] == "fr" and r["base_tier"] == "better" for r in rows)
    assert any(r["lang"] == "de" and r["base_tier"] == "human" for r in rows)
    per = info["per_n"]
    n_base = 3  # better mode: en human + fr better + de human fallback
    assert per["1"]["generated"] == n_base * len(LLM_TEST_OPS) == 12 and per["1"]["mode"] == "all"
    assert per["1"]["total_possible_combinations"] == 12 and per["1"]["combinations_attempted"] == 12
    assert per["1"]["shortfall"] == 0 and per["1"]["exhausted"] is True
    assert per["2"]["generated"] == n_base * math.comb(len(LLM_TEST_OPS), 2) == 18
    assert per["2"]["total_possible_combinations"] == 18 and per["2"]["combinations_attempted"] == 18
    assert per["3"]["mode"] == "numeric" and per["3"]["requested"] == 99
    assert per["3"]["total_possible_combinations"] == n_base * math.comb(len(LLM_TEST_OPS), 3) == 12
    assert per["3"]["generated"] <= 12 and per["3"]["shortfall"] == 99 - per["3"]["generated"]
    assert per["3"]["exhausted"] is True
    assert per["3"]["generated"] == 12 and per["3"]["combinations_attempted"] == 12
    for n_key, st in per.items():
        assert sum(st["skip_counts"].values()) == st["combinations_attempted"] - st["generated"]
        assert st["orphaned_accepted_calls"] == 0
        assert st["verify_orphaned_accepted_calls"] == 0
        assert st["llm_calls"]["requests"] == st["attempts_total"]
        assert st["verify_calls"]["requests"] == st["verify_attempts_total"] == st["attempts_total"]
        assert st["verify_calls"]["accepted"] == st["llm_calls"]["accepted"]
        assert sum(st["sentence_attempt_outcomes"].values()) == st["attempts_total"]
        assert st["k_distribution"] == ({n_key: st["generated"]} if st["generated"] else {})
        assert sum(st["per_base_counts"].values()) == st["generated"]
    assert info["verify"] is True and info["config"]["verify"] is True
    assert info["call_summary"]["accepted"] == sum(len(r["annotations"]["llm"]["edits"]) for r in rows)
    assert info["call_summary"]["verification"]["accepted"] == sum(
        len(r["annotations"]["llm"]["edits"]) for r in rows
    )
    assert info["orphaned_accepted_calls"] == 0 and info["orphaned_request_ids"] == []
    assert info["verify_orphaned_accepted_calls"] == 0 and info["verify_orphaned_request_ids"] == []
    seen_raw_ops = {o[4:] for r in rows for o in r["perturbation_ops"]}
    assert {"unit_substitution", "terminology_substitution", "modality_change"} <= seen_raw_ops
    seen_texts: dict[str, set[str]] = {}
    seen_subsets = set()
    for r in rows:
        _assert_llm_row_replays(r, base_rows)
        n = r["n_injected_errors"]
        assert r["complexity"] == ("single" if n == 1 else "multi")
        raw = [o[4:] for o in r["perturbation_ops"]]
        assert raw == sorted(raw, key=LLM_TEST_OPS.index)
        assert len(set(raw)) == len(raw) == n
        if n == 1:
            assert r["perturbation"] == r["perturbation_ops"][0] == "llm_" + raw[0]
            assert r["record_id"] == f"{r['anchor_id']}:{r['lang']}:{r['base_tier']}:llm_{raw[0]}"
        else:
            assert r["perturbation"] == "+".join(r["perturbation_ops"])
            prefix = f"{r['anchor_id']}:{r['lang']}:{r['base_tier']}:llm_multi_"
            assert r["record_id"].startswith(prefix)
            seq, rest = r["record_id"][len(prefix):].split("_", 1)
            assert seq.isdigit() and int(seq) >= 1
            assert rest == r["perturbation"] == "+".join(r["perturbation_ops"])
        key = (r["base_record_id"], tuple(raw))
        assert key not in seen_subsets
        seen_subsets.add(key)
        ts = seen_texts.setdefault(r["base_record_id"], {r["base_text"]})
        assert r["candidate_text"] not in ts
        ts.add(r["candidate_text"])
        prov = r["provenance"]
        assert prov["generator"] == ("llm" if n == 1 else "llm_multi")
        assert prov["ops"] == raw and prov["n_injected_errors"] == n and prov["seed"] == 13
        assert prov["prompt_version"] == PERTURB_PROMPT_VERSION
        assert prov["base_tier"] == r["base_tier"] and prov["base_record_id"] == r["base_record_id"]
    by_base_multi: dict[str, list[int]] = {}
    for r in rows:
        if r["n_injected_errors"] >= 2:
            seq = int(r["record_id"].rsplit(":llm_multi_", 1)[1].split("_", 1)[0])
            by_base_multi.setdefault(r["base_record_id"], []).append(seq)
    for seqs in by_base_multi.values():
        assert sorted(seqs) == list(range(1, len(seqs) + 1))


def test_llm_base_tier_modes_english_fallback_and_invalid():
    anchors, base_rows, langs = _llm_unit_fixture()
    all_ids = {
        "en:test-article:en:human", "en:test-article:fr:human",
        "en:test-article:de:human", "en:test-article:fr:better",
    }

    def _run(base_tier, rows=base_rows, *, omit=False):
        lcfg = _llm_cfg(["negation"], {"1": "all"}, verify=False, base_tier=base_tier)
        if omit:
            del lcfg["base_tier"]
        calls, failures = [], []
        out_rows, info = triplets.build_llm_perturb_rows(
            _FakeLLMBackend(), anchors, rows, langs, {"llm_perturbation": lcfg}, 13,
            calls=calls, failures=failures, concurrency=1,
        )
        return out_rows, info

    r_b, i_b = _run("better")
    assert i_b["base_tier"] == "better" and i_b["config"]["base_tier"] == "better"
    assert i_b["base_rows_total"] == 3
    assert {r["base_record_id"] for r in r_b} == {
        "en:test-article:en:human", "en:test-article:fr:better", "en:test-article:de:human"
    }
    assert any(r["lang"] == "en" and r["base_tier"] == "human" for r in r_b)
    assert all(r["group"] == "negative_llm" and r["negative_family"] == "llm" for r in r_b)
    # Missing base_tier defaults to "better".
    r_d, i_d = _run("better", omit=True)
    assert i_d["base_tier"] == "better" and i_d["config"]["base_tier"] == "better"
    assert {r["base_record_id"] for r in r_d} == {r["base_record_id"] for r in r_b}
    # "human": only human base rows (all languages incl. English), no fr better.
    r_h, i_h = _run("human")
    assert i_h["base_tier"] == "human" and i_h["base_rows_total"] == 3
    assert {r["base_record_id"] for r in r_h} == all_ids - {"en:test-article:fr:better"}
    assert any(r["lang"] == "en" and r["base_tier"] == "human" for r in r_h)
    # "both": human + better base rows (previous behavior).
    r_bo, i_bo = _run("both")
    assert i_bo["base_tier"] == "both" and i_bo["base_rows_total"] == 4
    assert {r["base_record_id"] for r in r_bo} == all_ids
    assert any(r["lang"] == "fr" and r["base_tier"] == "human" for r in r_bo)
    assert any(r["lang"] == "fr" and r["base_tier"] == "better" for r in r_bo)
    # Better-mode fallback to human when a non-English doc has no better row.
    no_better = [b for b in base_rows if b["record_id"] != "en:test-article:fr:better"]
    r_fb, i_fb = _run("better", no_better)
    assert i_fb["base_rows_total"] == 3
    assert {r["base_record_id"] for r in r_fb} == all_ids - {"en:test-article:fr:better"}
    with pytest.raises(ValueError, match="base_tier must be one of"):
        _run("bogus")


def test_llm_perturbation_skip_reject_retry_shortfall_no_sentence_and_orphans():
    anchors, base_rows, langs = _llm_unit_fixture()
    # Deterministically target one scheduled base: fr human only.
    bases_fr = [next(b for b in base_rows if b["record_id"] == "en:test-article:fr:human")]

    def _skip_then_reject(info, rid):
        if info["base"] != "en:test-article:fr:human":
            raise AssertionError(f"unexpected base {info['base']!r}")
        if info["attempt"] == "0":
            return {"edited_sentence": None, "note": None, "skip": True, "reason": "no locus here"}
        if info["attempt"] == "1":
            return {"edited_sentence": info["sentence"], "note": "noop", "skip": False, "reason": None}
        return None

    calls, failures = [], []
    cfg = {"llm_perturbation": _llm_cfg(["negation"], {"1": 1})}
    rows, info = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(_skip_then_reject), anchors, bases_fr, langs, cfg, 13,
        calls=calls, failures=failures, concurrency=1,
    )
    assert len(rows) == 1
    assert rows[0]["base_record_id"] == "en:test-article:fr:human"
    edits = rows[0]["annotations"]["llm"]["edits"]
    assert edits[0]["provenance"]["request_id"].endswith(
        f":negation:attempt2:{PERTURB_PROMPT_VERSION}")
    st = info["per_n"]["1"]
    assert st["llm_calls"] == {"requests": 3, "accepted": 1, "skipped": 1, "rejected": 1}
    assert st["verify_calls"] == {"requests": 1, "accepted": 1, "skipped": 0, "rejected": 0}
    assert st["verify_attempts_total"] == 1
    assert st["sentence_attempt_outcomes"].get("skipped") == 1
    assert st["sentence_attempt_outcomes"].get("rejected") == 1
    assert len(failures) == 2 and {f["status"] for f in failures} == {"skipped", "rejected"}
    assert all(f["request_id"] and f["op"] == "negation" and f["base_record_id"] for f in failures)
    assert info["orphaned_accepted_calls"] == 0 and info["verify_orphaned_accepted_calls"] == 0

    calls2, failures2 = [], []
    cfg2 = {"llm_perturbation": _llm_cfg(["negation", "unit_substitution"], {"2": "all"})}
    bases2 = [next(b for b in base_rows if b["record_id"] == "en:test-article:fr:human")]

    def _fail_step1(info, rid):
        if info["step"] == "1":
            return {"edited_sentence": None, "note": None, "skip": True, "reason": "step 1 unavailable"}
        return None

    rows2, info2 = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(_fail_step1), anchors, bases2, langs, cfg2, 13,
        calls=calls2, failures=failures2, concurrency=1,
    )
    assert rows2 == []
    st2 = info2["per_n"]["2"]
    assert st2["generated"] == 0 and st2["combinations_attempted"] == 1
    assert st2["mode"] == "all" and st2["exhausted"] is True and st2["shortfall"] == 0
    assert st2["skip_counts"].get("skipped") == 1
    assert st2["llm_calls"]["accepted"] == 1 and st2["llm_calls"]["skipped"] >= 2
    assert st2["verify_calls"] == {"requests": 1, "accepted": 1, "skipped": 0, "rejected": 0}
    assert st2["orphaned_accepted_calls"] == 1 and st2["verify_orphaned_accepted_calls"] == 1
    assert info2["orphaned_accepted_calls"] == 1 and len(info2["orphaned_request_ids"]) == 1
    assert info2["verify_orphaned_accepted_calls"] == 1 and len(info2["verify_orphaned_request_ids"]) == 1
    assert any(c["kind"] == "llm_perturb" and c["status"] == "accepted" for c in calls2)
    assert any(c["kind"] == "llm_perturb_verify" and c["status"] == "accepted" for c in calls2)
    assert all(f["request_id"] and f["op"] == "unit_substitution" and f["status"] == "skipped" for f in failures2)
    assert info2["call_summary"]["accepted_row_edits"] == 0
    assert info2["call_summary"]["accepted"] == 1
    assert info2["call_summary"]["verification"]["accepted_row_verifications"] == 0
    assert info2["call_summary"]["verification"]["accepted"] == 1

    # No eligible sentence: manifest-only skip stats; no failures with request_id=None.
    short_rows = [dict(next(b for b in base_rows if b["record_id"] == "en:test-article:fr:human"))]
    short_rows[0]["candidate_text"] = "Trop court."
    calls3, failures3 = [], []
    rows3, info3 = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, short_rows, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": "all"})}, 13,
        calls=calls3, failures=failures3, concurrency=1,
    )
    assert rows3 == [] and calls3 == [] and failures3 == []
    st3 = info3["per_n"]["1"]
    assert st3["skip_counts"].get("skipped_no_sentence") == 1 and st3["attempts_total"] == 0
    assert st3["generated"] == 0 and st3["combinations_attempted"] == 1

    calls4, failures4 = [], []
    rows4, info4 = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, bases2, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": 99})}, 13,
        calls=calls4, failures=failures4, concurrency=1,
    )
    st4 = info4["per_n"]["1"]
    assert len(rows4) == 1 and st4["total_possible_combinations"] == 1
    assert st4["generated"] == 1 and st4["shortfall"] == 98 and st4["exhausted"] is True
    assert st4["combinations_attempted"] == 1 and st4["unattempted_combinations"] == 0


def test_llm_perturbation_zero_disabled_and_no_llm():
    anchors, base_rows, langs = _llm_unit_fixture()
    backend = _FakeLLMBackend()
    calls, failures = [], []
    rows, info = triplets.build_llm_perturb_rows(
        backend, anchors, base_rows, langs,
        {"llm_perturbation": _llm_cfg(["negation", "unit_substitution"], {"1": 0, "2": 1})}, 13,
        calls=calls, failures=failures, concurrency=1,
    )
    assert info["per_n"]["1"]["generated"] == 0 and info["per_n"]["1"]["attempts_total"] == 0
    assert info["per_n"]["1"]["combinations_attempted"] == 0 and info["per_n"]["1"]["exhausted"] is False
    assert info["per_n"]["2"]["generated"] == 1 and info["per_n"]["2"]["shortfall"] == 0
    assert len(rows) == 1 and rows[0]["n_injected_errors"] == 2
    assert all(":n2:" in c["request_id"] for c in calls)
    assert any(c["kind"] == "llm_perturb" for c in calls)
    assert any(c["kind"] == "llm_perturb_verify" for c in calls)
    backend_off = _FakeLLMBackend()
    calls_off, failures_off = [], []
    rows_off, info_off = triplets.build_llm_perturb_rows(
        backend_off, anchors, base_rows, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": "all"}, enabled=False)}, 13,
        calls=calls_off, failures=failures_off, concurrency=1,
    )
    assert rows_off == [] and calls_off == [] and failures_off == [] and backend_off.calls == []
    assert info_off["enabled"] is False and info_off["total_generated"] == 0
    assert info_off["per_n"]["1"]["generated"] == 0 and info_off["per_n"]["1"]["disabled"] is True
    backend_no = _FakeLLMBackend()
    calls_no, failures_no = [], []
    rows_no, info_no = triplets.build_llm_perturb_rows(
        backend_no, anchors, base_rows, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": "all"}, enabled=True)}, 13,
        calls=calls_no, failures=failures_no, concurrency=1, no_llm=True,
    )
    assert rows_no == [] and calls_no == [] and failures_no == [] and backend_no.calls == []
    assert info_no["no_llm"] is True and info_no["total_generated"] == 0
    assert info_no["per_n"]["1"]["disabled"] is True and info_no["per_n"]["1"]["no_llm"] is True


def test_llm_perturbation_metadoceval_new_ops_and_qc():
    anchors, base_rows, langs = _llm_unit_fixture()
    ops = ["lexical_consistency", "tense_consistency", "conjunction_substitution", "gender_pronoun"]
    calls, failures = [], []
    rows, info = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs,
        {"llm_perturbation": _llm_cfg(ops, {"1": "all", "2": 1}, verify=True)}, 13,
        calls=calls, failures=failures, concurrency=1,
    )
    assert failures == []
    st = info["per_n"]
    assert st["1"]["generated"] == 3 * len(ops) == 12
    assert st["2"]["generated"] == 1
    assert st["1"]["verify_calls"]["accepted"] == 12
    assert st["2"]["verify_calls"]["accepted"] == 2  # two sequential edits for the multi row
    seen = {o[4:] for r in rows for o in r["perturbation_ops"]}
    assert seen == set(ops)
    for r in rows:
        _assert_llm_row_replays(r, base_rows)
        assert r["annotations"]["llm"]["quality_control"]["verified"] is True
        for ed in r["annotations"]["llm"]["edits"]:
            assert ed["qc"]["checks"]["shape_ok"] is True
            assert ed["qc"]["checks"]["levenshtein_ok"] is True
            assert ed["qc"]["threshold"] == LLM_OPS[ed["op"]]["max_levenshtein_ratio"]
            assert ed["verifier"]["valid"] is True
            assert ed["verifier"]["request_id"] == ed["provenance"]["request_id"] + ":verify"
    assert info["verify_orphaned_accepted_calls"] == 0
    assert info["call_summary"]["verification"]["accepted_row_verifications"] == sum(
        r["n_injected_errors"] for r in rows
    )


def test_llm_perturbation_verifier_reject_invalid_payload_retry_and_orphans():
    anchors, base_rows, langs = _llm_unit_fixture()
    bases_fr = [next(b for b in base_rows if b["record_id"] == "en:test-article:fr:human")]

    def _handler(info, rid):
        if not info["verify"]:
            return None  # generation always succeeds (default shape-aware edit)
        if info["attempt"] == "0":
            return {"valid": "maybe", "reason": ""}  # invalid verifier payload
        if info["attempt"] == "1":
            return {"valid": False, "reason": "unrelated drift in edit"}
        return {"valid": True, "reason": "ok"}

    calls, failures = [], []
    rows, info = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(_handler), anchors, bases_fr, langs,
        {"llm_perturbation": _llm_cfg(["negation"], {"1": 1}, verify=True)}, 13,
        calls=calls, failures=failures, concurrency=1,
    )
    assert len(rows) == 1
    edits = rows[0]["annotations"]["llm"]["edits"]
    assert edits[0]["provenance"]["request_id"].endswith(f":negation:attempt2:{PERTURB_PROMPT_VERSION}")
    assert edits[0]["verifier"]["request_id"] == edits[0]["provenance"]["request_id"] + ":verify"
    assert edits[0]["verifier"]["valid"] is True
    st = info["per_n"]["1"]
    assert st["attempts_total"] == 3 and st["verify_attempts_total"] == 3
    assert st["llm_calls"] == {"requests": 3, "accepted": 3, "skipped": 0, "rejected": 0}
    assert st["verify_calls"] == {"requests": 3, "accepted": 1, "skipped": 0, "rejected": 2}
    assert st["sentence_attempt_outcomes"].get("accepted") == 1
    assert st["sentence_attempt_outcomes"].get("verifier_rejected") == 2
    assert st["orphaned_accepted_calls"] == 2 and st["verify_orphaned_accepted_calls"] == 0
    assert info["orphaned_accepted_calls"] == 2 and len(info["orphaned_request_ids"]) == 2
    assert info["verify_orphaned_accepted_calls"] == 0 and info["verify_orphaned_request_ids"] == []
    assert len(failures) == 2
    assert all(f["kind"] == "llm_perturb_verify" and f["status"] == "rejected"
               and f["request_id"] and f["op"] == "negation" for f in failures)
    assert any(c["kind"] == "llm_perturb_verify" and c["status"] == "rejected" for c in calls)
    assert info["call_summary"]["verification"]["accepted"] == 1
    assert info["call_summary"]["verification"]["accepted_row_verifications"] == 1
    assert info["call_summary"]["verification"]["rejected"] == 2
    _assert_llm_row_replays(rows[0], base_rows)


def _write_llm_replay_fixture(tmp_path, *, anchors_n=2, ops=None, counts=None, seed=13, reject=None,
                              verify=True):
    reject = {REJECTED_LANG} if reject is None else reject
    ops = list(ops if ops is not None else LLM_TEST_OPS)
    counts = dict(counts if counts is not None else {"1": "all", "2": "all"})
    entries = []
    all_bases = []
    for title in ANCHOR_TITLES[:anchors_n]:
        slug = title.lower().replace(" ", "-")
        aid = f"en:{slug}"
        for lg in LANGS:
            if lg == "en":
                # English docs have no BETTER row; their human/anchor row is LLM-perturbation eligible.
                all_bases.append((f"{aid}:en:human", TEXTS[title]["en"]))
                continue
            doc_id = f"{aid}:{lg}"
            rid = f"improve:en2{lg}:{doc_id}:{IMPROVE_PROMPT_VERSION}"
            target = TEXTS[title][lg]
            if lg in reject:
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
        for n_key, value in sorted(counts.items(), key=lambda kv: int(kv[0])):
            n = int(n_key)
            if value != "all" and int(value) == 0:
                continue
            for combo in itertools.combinations(ops, n):
                combo_label = "+".join(combo)
                cur = base_text
                regions = []
                for step, op in enumerate(combo):
                    excluded = list(regions)
                    seed_key = f"{seed}:{base_id}:n{n}:{combo_label}:step{step}"
                    order = triplets._llm_sentence_order(cur, seed_key, excluded)
                    if not order:
                        break
                    sent = order[0]
                    orig = str(sent.text)
                    s, e = int(sent.start), int(sent.end)
                    rid = triplets.llm_perturb_request_id(base_id, n, combo_label, step, op, 0)
                    edited = _toy_llm_edit(orig, rid, op)
                    entries.append({"request_id": rid, "response": {
                        "edited_sentence": edited, "note": f"test {op}", "skip": False, "reason": None}})
                    if verify:
                        entries.append({"request_id": rid + ":verify", "response": {
                            "valid": True, "reason": "test verifier ok"}})
                    delta = len(edited) - len(orig)
                    regions = [
                        (rs + (delta if rs >= e else 0), re_ + (delta if re_ >= e else 0))
                        for rs, re_ in regions
                    ]
                    regions.append((s, s + len(edited)))
                    cur = cur[:s] + edited + cur[e:]
    fixture = tmp_path / "llm_replay.jsonl"
    fixture.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    return fixture


def _llm_e2e_patch():
    return {
        "llm_perturbation": _llm_cfg(LLM_TEST_OPS, {"1": "all", "2": "all"}, enabled=True, seed=13),
        "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                     "pairs_per_anchor": 4, "negatives_per_positive": 2,
                     "multi_negatives_per_positive": 1,
                     "negative_ops": ["char_typo", "word_drop"]},
    }


def test_triplets_build_e2e_llm_perturbation_replay_and_validator(tmp_path, monkeypatch):
    fixture = _write_llm_replay_fixture(tmp_path, anchors_n=1)
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, patch=_llm_e2e_patch())
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    usage = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert manifest["config"]["llm_perturbation"] == _llm_e2e_patch()["llm_perturbation"]
    assert manifest["config"]["llm_perturbation"]["verify"] is True
    assert manifest["prompt_versions"]["perturb"] == PERTURB_PROMPT_VERSION
    assert manifest["prompt_versions"]["perturb_verify"] == PERTURB_VERIFY_PROMPT_VERSION
    assert "llm_generated_pending_audit" in manifest["label_trust"]
    assert "not gold" in manifest["label_trust"]["llm_generated_pending_audit"].lower()
    assert "metadoceval" in manifest["label_trust"]["llm_generated_pending_audit"].lower()
    llm_rows = [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    docs = _jsonl(out / "documents.jsonl")
    # base_tier="better": one base per doc — 6 non-EN better + ja human fallback (BETTER rejected) + en human.
    eligible_n = 8
    assert len(llm_rows) == eligible_n * len(LLM_TEST_OPS) + eligible_n * math.comb(len(LLM_TEST_OPS), 2)
    expected_tier = {lg: ("human" if lg in ("en", REJECTED_LANG) else "better") for lg in LANGS}
    assert {r["lang"] for r in llm_rows} == set(LANGS)
    assert all(r["base_tier"] == expected_tier[r["lang"]] for r in llm_rows)
    assert all(r["group"] == "negative_llm" and r["negative_family"] == "llm" for r in llm_rows)
    assert all(r["annotations"]["label_status"] == "llm_generated_pending_audit" for r in llm_rows)
    en_llm = [r for r in llm_rows if r["lang"] == "en"]
    assert en_llm and all(r["base_tier"] == "human" for r in en_llm)
    # English docs get LLM negatives (group_counts.negative_llm > 0) and still have no better/better-group row.
    for d in docs:
        if d["lang"] == "en":
            assert d["group_counts"]["better"] == 0 and d["group_counts"]["negative_llm"] > 0
        assert d["group_counts"]["negative_llm"] > 0
    assert manifest["groups"]["docs_with_items"]["negative_llm"] == len(docs)
    assert manifest["groups"]["counts"]["negative_llm"] == len(llm_rows)
    assert _jsonl(out / "subsets" / "negative_llm.jsonl") == llm_rows
    lneg = manifest["negatives"]["llm_perturbation"]
    assert lneg["enabled"] is True and lneg["no_llm"] is False and lneg["verify"] is True
    assert lneg["base_tier"] == "better" and lneg["base_rows_total"] == eligible_n
    assert lneg["config"]["base_tier"] == "better"
    assert lneg["total_generated"] == len(llm_rows)
    assert lneg["per_n"]["1"]["generated"] == eligible_n * len(LLM_TEST_OPS)
    assert lneg["per_n"]["2"]["generated"] == eligible_n * math.comb(len(LLM_TEST_OPS), 2)
    assert lneg["per_n"]["1"]["base_rows_total"] == eligible_n
    assert lneg["per_n"]["2"]["base_rows_total"] == eligible_n
    generated_raw_ops = {o[4:] for r in llm_rows for o in r["perturbation_ops"]}
    assert {"unit_substitution", "terminology_substitution", "modality_change"} <= generated_raw_ops
    assert lneg["orphaned_accepted_calls"] == 0 and lneg["verify_orphaned_accepted_calls"] == 0
    assert lneg["call_summary"]["accepted"] == sum(len(r["annotations"]["llm"]["edits"]) for r in llm_rows)
    assert lneg["call_summary"]["verification"]["accepted"] == sum(
        len(r["annotations"]["llm"]["edits"]) for r in llm_rows
    )
    assert lneg["call_summary"]["verification"]["accepted_row_verifications"] == len(
        [ed for r in llm_rows for ed in r["annotations"]["llm"]["edits"]]
    )
    assert all(r["annotations"]["llm"]["quality_control"]["verified"] is True for r in llm_rows)
    assert all(r["annotations"]["llm"]["quality_control"]["qc_version"] == PERTURB_QC_VERSION for r in llm_rows)
    assert all(ed["qc"]["checks"]["shape_ok"] and ed["qc"]["checks"]["levenshtein_ok"]
               for r in llm_rows for ed in r["annotations"]["llm"]["edits"])
    assert all(ed["verifier"]["valid"] is True and ed["verifier"]["request_id"].endswith(":verify")
               for r in llm_rows for ed in r["annotations"]["llm"]["edits"])
    calls = usage["calls"]
    assert {c["kind"] for c in calls} <= {"improve", "llm_perturb", "llm_perturb_verify"}
    acc_llm = [c for c in calls if c["kind"] == "llm_perturb" and c["status"] == "accepted"]
    acc_verify = [c for c in calls if c["kind"] == "llm_perturb_verify" and c["status"] == "accepted"]
    edit_rids = {ed["provenance"]["request_id"] for r in llm_rows for ed in r["annotations"]["llm"]["edits"]}
    verify_rids = {ed["verifier"]["request_id"] for r in llm_rows for ed in r["annotations"]["llm"]["edits"]}
    assert {c["request_id"] for c in acc_llm} == edit_rids
    assert {c["request_id"] for c in acc_verify} == verify_rids == {rid + ":verify" for rid in edit_rids}
    n_improve_calls = len([c for c in calls if c["kind"] == "improve"])
    assert usage["summary"]["by_kind"]["llm_perturb"]["requests"] == len(calls) - n_improve_calls - len(acc_verify)
    assert usage["summary"]["by_kind"]["llm_perturb_verify"]["requests"] == len(acc_verify)
    assert manifest["llm"]["llm_perturb_requests"] == len(acc_llm)
    assert manifest["llm"]["llm_perturb_verify_requests"] == len(acc_verify)
    assert manifest["llm"]["llm_perturb_orphaned_accepted_calls"] == 0
    assert manifest["llm"]["llm_perturb_verify_orphaned_accepted_calls"] == 0
    assert manifest["llm"]["stages"] == ["improve", "llm_perturb", "llm_perturb_verify"]
    counts = manifest["counts"]
    assert counts["by_candidate_kind"].get("llm_perturbed") == len(llm_rows)
    assert counts["llm_perturbed_total"] == len(llm_rows)
    assert counts["negatives_total"] == counts["perturbed_total"] + len(llm_rows)
    assert counts["by_label_status"]["llm_generated_pending_audit"] == len(llm_rows)
    assert any(k.startswith("llm_") for k in counts["by_perturbation"])
    llm_single = sum(1 for r in llm_rows if r["complexity"] == "single")
    llm_multi = sum(1 for r in llm_rows if r["complexity"] == "multi")
    assert counts["by_complexity"]["single"] == counts["perturbed_total"] + llm_single
    assert counts["by_complexity"]["multi"] == llm_multi
    row_by_id = {r["record_id"]: r for r in rows}
    llm_trips = [t for t in trips if "llm_negative" in t]
    gold_trips = [t for t in trips if "gold_negative" in t]
    assert llm_trips and gold_trips
    assert all("gold_negative" not in t and "gold_positive" not in t for t in llm_trips)
    assert all("llm_negative" not in t and "gold_positive" not in t for t in gold_trips)
    for t in trips:
        nrow = row_by_id[t["negative_record_id"]]
        assert t["negative_op"] == nrow["perturbation"]
        assert t["negative_ops"] == nrow["perturbation_ops"]
        assert t["negative_complexity"] == nrow["complexity"]
        assert t["negative_injected_error_count"] == nrow["n_injected_errors"]
        if nrow["candidate_kind"] == "llm_perturbed":
            ln = t["llm_negative"]
            assert ln["label_status"] == "llm_generated_pending_audit"
            assert ln["errors"] == nrow["annotations"]["errors"]
            assert ln["scores"] == nrow["annotations"]["scores"]
            assert ln["penalty_total"] == nrow["annotations"]["scores"]["penalty_total"]
            assert ln["error_count"] == nrow["n_injected_errors"]
        else:
            gn = t["gold_negative"]
            assert gn["errors"] == nrow["annotations"]["errors"]
            assert gn["scores"] == nrow["annotations"]["scores"]
    assert manifest["sampling"]["counts"]["llm_negative_triplets"] == len(llm_trips)
    assert manifest["sampling"]["counts"]["by_negative_kind"]["llm_pending_audit"] == len(llm_trips)
    assert manifest["counts"]["by_triplet_negative_kind"]["llm_pending_audit"] == len(llm_trips)
    assert manifest["counts"]["llm_negative_triplets"] == len(llm_trips)
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "LLM perturbation negatives (pending audit, NOT gold)" in report
    assert "NOT gold" in report and "llm_generated_pending_audit" in report and "llm_negative" in report
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    assert "LLM perturbation negatives (pending audit, NOT gold)" in html_text
    assert "LLM pending audit (NOT gold)" in html_text
    assert "llm_negative" in html_text and "pending audit" in html_text.lower()
    license_text = (out / "LICENSE-DATA.md").read_text(encoding="utf-8")
    assert "llm_generated_pending_audit" in license_text and "not gold" in license_text.lower()
    validator = _load_validator()
    errs = validator.validate(out)
    assert errs == [], errs[:10]

    # verify=false: no verifier calls; rows store quality_control.verified=false and verifier=None.
    patch_nv = _llm_e2e_patch()
    patch_nv["llm_perturbation"] = _llm_cfg(
        LLM_TEST_OPS, {"1": "all", "2": "all"}, enabled=True, seed=13, verify=False,
    )
    out_nv = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_no_verify",
                        patch=patch_nv)
    m_nv = json.loads((out_nv / "manifest.json").read_text(encoding="utf-8"))
    rows_nv = _jsonl(out_nv / "candidates.jsonl")
    usage_nv = json.loads((out_nv / "usage.json").read_text(encoding="utf-8"))
    llm_nv = [r for r in rows_nv if r["candidate_kind"] == "llm_perturbed"]
    assert llm_nv and m_nv["config"]["llm_perturbation"]["verify"] is False
    assert not any(c["kind"] == "llm_perturb_verify" for c in usage_nv["calls"])
    assert all(r["annotations"]["llm"]["quality_control"]["verified"] is False for r in llm_nv)
    assert all(r["annotations"]["llm"]["quality_control"]["verify"] is False for r in llm_nv)
    assert all(ed["verifier"] is None for r in llm_nv for ed in r["annotations"]["llm"]["edits"])
    assert all(ed["qc"]["checks"]["shape_ok"] and ed["qc"]["checks"]["levenshtein_ok"]
               for r in llm_nv for ed in r["annotations"]["llm"]["edits"])
    lnv = m_nv["negatives"]["llm_perturbation"]
    assert lnv["verify"] is False and lnv["verify_orphaned_accepted_calls"] == 0
    assert all(st["verify_calls"]["requests"] == 0 and st["verify_attempts_total"] == 0
               for st in lnv["per_n"].values())
    assert m_nv["llm"]["stages"] == ["improve", "llm_perturb"]
    assert validator.validate(out_nv) == []
    # Explicit verify:false is stricter than legacy absent-verify rows: QC/shape metadata is still required.
    d_nv_legacy = tmp_path / "llm_verify_false_missing_qc"
    shutil.copytree(out_nv, d_nv_legacy)
    rows_nv_bad = _jsonl(d_nv_legacy / "candidates.jsonl")
    lrow_nv = next(r for r in rows_nv_bad if r["candidate_kind"] == "llm_perturbed")
    del lrow_nv["annotations"]["llm"]["edits"][0]["qc"]
    del lrow_nv["annotations"]["llm"]["quality_control"]
    _write_jsonl(d_nv_legacy / "candidates.jsonl", rows_nv_bad)
    _resync_manifest_files(d_nv_legacy)
    verrs_nv = validator.validate(d_nv_legacy)
    assert not any("sha256 mismatch" in e for e in verrs_nv), verrs_nv[:5]
    assert any(".qc missing/invalid" in e for e in verrs_nv), verrs_nv[:10]
    assert any("quality_control missing/invalid" in e for e in verrs_nv), verrs_nv[:10]

    out_no = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=None, no_llm=True, build_dir="out_no_llm",
                        patch={"llm_perturbation": _llm_cfg(LLM_TEST_OPS, {"1": "all", "2": "all"}, enabled=True)})
    m_no = json.loads((out_no / "manifest.json").read_text(encoding="utf-8"))
    rows_no = _jsonl(out_no / "candidates.jsonl")
    usage_no = json.loads((out_no / "usage.json").read_text(encoding="utf-8"))
    assert m_no["config"]["no_llm"] is True and m_no["config"]["llm_perturbation"]["enabled"] is True
    assert not any(r["candidate_kind"] == "llm_perturbed" for r in rows_no)
    assert usage_no["calls"] == [] and usage_no["failures"] == []
    lno = m_no["negatives"]["llm_perturbation"]
    assert lno["no_llm"] is True and lno["total_generated"] == 0
    assert all(st["generated"] == 0 and st["disabled"] is True for st in lno["per_n"].values())
    assert validator.validate(out_no) == []


def test_validator_llm_perturbation_tamper_cases(tmp_path, monkeypatch):
    fixture = _write_llm_replay_fixture(tmp_path, anchors_n=1)
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, patch=_llm_e2e_patch())
    validator = _load_validator()
    assert validator.validate(out) == []

    def _copy(name):
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    d = _copy("llm_label_gold")
    rows = _jsonl(d / "candidates.jsonl")
    next(r for r in rows if r["candidate_kind"] == "llm_perturbed")["annotations"]["label_status"] = "gold_by_construction"
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("label_status must be 'llm_generated_pending_audit'" in e for e in verrs), verrs[:5]

    d = _copy("llm_edit_tamper")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["complexity"] == "single")
    lrow["annotations"]["llm"]["edits"][0]["edited_sentence"] = "TAMPERED SENTENCE."
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("does not reproduce candidate_text" in e or "not a valid single-edit payload" in e for e in verrs), verrs[:5]

    d = _copy("llm_error_tamper")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["errors"][0]["severity"] = "minor"
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("LLM error severity" in e for e in verrs), verrs[:5]

    d = _copy("llm_trip_gold")
    trips = _jsonl(d / "triplets.jsonl")
    lt = next(t for t in trips if "llm_negative" in t)
    lt["gold_negative"] = {"penalty_total": 1.0, "error_count": 1, "errors": [], "scores": {}}
    _write_jsonl(d / "triplets.jsonl", trips)
    verrs = validator.validate(d)
    assert any("LLM negative triplet must not contain gold_negative" in e for e in verrs), verrs[:5]

    d = _copy("llm_trip_label")
    trips = _jsonl(d / "triplets.jsonl")
    lt = next(t for t in trips if "llm_negative" in t)
    lt["llm_negative"]["label_status"] = "gold_by_construction"
    _write_jsonl(d / "triplets.jsonl", trips)
    verrs = validator.validate(d)
    assert any("llm_negative.label_status must be 'llm_generated_pending_audit'" in e for e in verrs), verrs[:5]

    d = _copy("llm_trip_missing")
    trips = _jsonl(d / "triplets.jsonl")
    lt = next(t for t in trips if "llm_negative" in t)
    del lt["llm_negative"]
    _write_jsonl(d / "triplets.jsonl", trips)
    verrs = validator.validate(d)
    assert any("LLM negative triplet missing llm_negative payload" in e for e in verrs), verrs[:5]

    d = _copy("gold_trip_llm")
    trips = _jsonl(d / "triplets.jsonl")
    gt = next(t for t in trips if "gold_negative" in t)
    gt["llm_negative"] = {"label_status": "llm_generated_pending_audit", "errors": [], "scores": None}
    _write_jsonl(d / "triplets.jsonl", trips)
    verrs = validator.validate(d)
    assert any("deterministic-gold triplet must not contain llm_negative" in e for e in verrs), verrs[:5]

    d = _copy("llm_manifest_stats")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    ln = manifest["negatives"]["llm_perturbation"]
    ln["per_n"]["2"]["generated"] = 999
    ln["total_generated"] = 123
    ln["orphaned_accepted_calls"] = 7
    manifest["prompt_versions"]["perturb"] = "perturb-vX"
    del manifest["label_trust"]["llm_generated_pending_audit"]
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("llm per_n[2].generated" in e for e in verrs)
    assert any("total_generated != actual LLM rows" in e for e in verrs)
    assert any("orphaned_accepted_calls" in e for e in verrs)
    assert any("prompt_versions.perturb" in e for e in verrs)
    assert any("label_trust missing llm_generated_pending_audit" in e for e in verrs)

    d = _copy("llm_usage_tamper")
    usage = json.loads((d / "usage.json").read_text(encoding="utf-8"))
    llm_call = next(c for c in usage["calls"] if c["kind"] == "llm_perturb" and c["status"] == "accepted")
    llm_call["request_id"] = str(llm_call["request_id"]).rsplit(":", 1)[0] + ":wrong-version"
    (d / "usage.json").write_text(json.dumps(usage, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("llm_perturb prompt version mismatch" in e for e in verrs), verrs[:10]
    assert any("does not correspond to an accepted llm_perturb call" in e for e in verrs), verrs[:10]

    d = _copy("llm_usage_kind")
    usage = json.loads((d / "usage.json").read_text(encoding="utf-8"))
    usage["calls"][0]["kind"] = "bogus_kind"
    (d / "usage.json").write_text(json.dumps(usage, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("outside allowed kinds" in e for e in verrs), verrs[:5]

    d = _copy("llm_usage_fail")
    usage = json.loads((d / "usage.json").read_text(encoding="utf-8"))
    usage["failures"].append({"request_id": None, "kind": "llm_perturb", "op": "negation", "status": "skipped"})
    (d / "usage.json").write_text(json.dumps(usage, ensure_ascii=False), encoding="utf-8")
    (d / "failures.jsonl").write_text(json.dumps(usage["failures"][-1]) + "\n", encoding="utf-8")
    verrs = validator.validate(d)
    assert any("failure without request_id" in e for e in verrs), verrs[:5]

    d = _copy("llm_cfg_tamper")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["llm_perturbation"]["counts"]["2"] = -3
    manifest["config"]["llm_perturbation"]["ops"].append("negation")
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("llm_perturbation.ops contains duplicates" in e for e in verrs)
    assert any("llm_perturbation.counts['2'] value invalid" in e for e in verrs)

    d = _copy("llm_dup_text")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    drow = next(r for r in rows if r["candidate_kind"] == "perturbed" and r["base_record_id"] == lrow["base_record_id"])
    lrow["candidate_text"] = drow["candidate_text"]
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("duplicate candidate_text for base" in e for e in verrs), verrs[:5]

    d = _copy("llm_disabled_but_rows")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["llm_perturbation"]["enabled"] = False
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("is false" in e for e in verrs), verrs[:5]

    d = _copy("llm_cfg_bad_base_tier")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["llm_perturbation"]["base_tier"] = "english_only"
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("llm_perturbation.base_tier invalid" in e for e in verrs), verrs[:5]

    d = _copy("llm_lneg_base_tier_stats")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    ln = manifest["negatives"]["llm_perturbation"]
    ln["base_tier"] = "both"
    ln["base_rows_total"] = 99
    ln["per_n"]["1"]["base_rows_total"] = 98
    ln["per_n"]["1"]["per_base_counts"]["en:unknown:xx:human"] = 0
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("negatives.llm_perturbation.base_tier" in e for e in verrs), verrs[:5]
    assert any("negatives.llm_perturbation.base_rows_total != eligible base rows" in e for e in verrs), verrs[:5]
    assert any("per_n[1].base_rows_total" in e for e in verrs), verrs[:5]
    assert any("ineligible base(s) under base_tier='better'" in e for e in verrs), verrs[:5]

    d = _copy("llm_row_ineligible_base_tier")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["base_tier"] == "better")
    lrow["base_tier"] = "human"
    lrow["base_record_id"] = f"{lrow['anchor_id']}:{lrow['lang']}:human"
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("ineligible under llm_perturbation.base_tier='better'" in e for e in verrs), verrs[:5]

    d = _copy("llm_row_en_better")
    rows = _jsonl(d / "candidates.jsonl")
    en_row = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["lang"] == "en")
    en_row["base_tier"] = "better"
    en_row["base_record_id"] = f"{en_row['anchor_id']}:en:better"
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("better-base LLM negative row must NOT exist for English" in e for e in verrs), verrs[:5]
    assert any("ineligible under llm_perturbation.base_tier='better'" in e for e in verrs), verrs[:5]

    # ---- MetaDocEval QC / verifier tamper cases ---------------------------------------------
    d = _copy("llm_qc_ratio_tamper")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["complexity"] == "single")
    lrow["annotations"]["llm"]["edits"][0]["qc"]["levenshtein_ratio"] = 0.01
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("qc.levenshtein_ratio != recomputed QC" in e for e in verrs), verrs[:5]

    d = _copy("llm_qc_threshold_tamper")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["llm"]["edits"][0]["qc"]["threshold"] = 0.99
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("qc.threshold" in e for e in verrs), verrs[:5]

    d = _copy("llm_qc_shape_tamper")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["complexity"] == "single")
    op_raw = lrow["perturbation_ops"][0][4:]
    if LLM_OPS[op_raw]["edit_shape"] == "replacement":
        # craft an edit with a shape not allowed for a replacement op (pure insertion)
        sent = lrow["annotations"]["llm"]["edits"][0]["original_sentence"]
        bad_edit = sent.replace(" ", " extra ", 1)
        lrow["annotations"]["llm"]["edits"][0]["edited_sentence"] = bad_edit
    else:
        lrow["annotations"]["llm"]["edits"][0]["qc"]["checks"]["shape_ok"] = False
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any(
        "not a valid single-edit payload" in e or "qc.checks != recomputed QC" in e
        or "replay" in e.lower() for e in verrs
    ), verrs[:5]

    d = _copy("llm_verifier_missing")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["llm"]["edits"][0]["verifier"] = None
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("verifier missing when verify=true" in e for e in verrs), verrs[:5]

    d = _copy("llm_verifier_invalid_true")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["llm"]["edits"][0]["verifier"]["valid"] = False
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("verifier.valid must be True" in e for e in verrs), verrs[:5]

    d = _copy("llm_verifier_bad_rid")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["llm"]["edits"][0]["verifier"]["request_id"] = "wrong:verify"
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("verifier.request_id must equal <generation_rid>:verify" in e for e in verrs), verrs[:5]

    d = _copy("llm_qc_summary_tamper")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["llm"]["quality_control"]["verified"] = False
    lrow["annotations"]["llm"]["quality_control"]["thresholds"][lrow["perturbation_ops"][0][4:]] = 0.99
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("quality_control.verified != config verify" in e for e in verrs), verrs[:5]
    assert any("quality_control.thresholds != per-op LLM_OPS thresholds" in e for e in verrs), verrs[:5]

    d = _copy("llm_usage_verify_tamper")
    usage = json.loads((d / "usage.json").read_text(encoding="utf-8"))
    vcall = next(c for c in usage["calls"] if c["kind"] == "llm_perturb_verify" and c["status"] == "accepted")
    vcall["status"] = "rejected"
    (d / "usage.json").write_text(json.dumps(usage, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("llm_perturb_verify rejected call" in e and "missing from failures" in e for e in verrs), verrs[:10]
    assert any("verifier request_id" in e and "does not correspond to an accepted" in e for e in verrs), verrs[:10]

    d = _copy("llm_manifest_verify_stats")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    ln = manifest["negatives"]["llm_perturbation"]
    ln["verify_orphaned_accepted_calls"] = 5
    ln["per_n"]["1"]["verify_calls"]["accepted"] = 999
    ln["call_summary"]["verification"]["accepted"] = 999
    manifest["prompt_versions"]["perturb_verify"] = "bad-verify-version"
    manifest["config"]["llm_perturbation"]["verify"] = "yes"
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("llm_perturbation.verify must be boolean" in e for e in verrs), verrs[:5]
    assert any("prompt_versions.perturb_verify" in e for e in verrs), verrs[:5]
    assert any("verify_orphaned_accepted_calls" in e for e in verrs), verrs[:10]
    assert any("verify_calls.accepted != actual usage calls" in e for e in verrs), verrs[:10]
    assert any("call_summary.verification.accepted != actual" in e for e in verrs), verrs[:10]

    # ---- P1: row provenance/verifier provenance must equal accepted calls (hash-resynced) ----
    for field, value in (("provider", "tampered-provider"), ("model", "tampered-model"), ("cached", True)):
        d = _copy(f"llm_gen_prov_{field}")
        rows = _jsonl(d / "candidates.jsonl")
        lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["complexity"] == "single")
        lrow["annotations"]["llm"]["edits"][0]["provenance"][field] = value
        _write_jsonl(d / "candidates.jsonl", rows)
        _resync_manifest_files(d)
        verrs = validator.validate(d)
        assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
        assert any(
            f"provenance.{field}" in e and "accepted llm_perturb call" in e for e in verrs
        ), verrs[:10]

    for field, value in (("provider", "tampered-verifier"), ("model", "tampered-model"), ("cached", True)):
        d = _copy(f"llm_verify_prov_{field}")
        rows = _jsonl(d / "candidates.jsonl")
        lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
        lrow["annotations"]["llm"]["edits"][0]["verifier"][field] = value
        _write_jsonl(d / "candidates.jsonl", rows)
        _resync_manifest_files(d)
        verrs = validator.validate(d)
        assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
        assert any(
            f"verifier.{field}" in e and "accepted llm_perturb_verify call" in e for e in verrs
        ), verrs[:10]

    # ---- P2 #1: strict quality_control/qc/verifier key+value enforcement (hash-resynced) ----
    d = _copy("llm_qc_missing_edit_shapes")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    del lrow["annotations"]["llm"]["quality_control"]["edit_shapes"]
    _write_jsonl(d / "candidates.jsonl", rows)
    _resync_manifest_files(d)
    verrs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
    assert any("quality_control keys" in e for e in verrs), verrs[:5]
    assert any("quality_control.edit_shapes" in e for e in verrs), verrs[:5]

    d = _copy("llm_qc_wrong_edit_shapes")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    qc = lrow["annotations"]["llm"]["quality_control"]
    op0 = lrow["perturbation_ops"][0][4:]
    qc["edit_shapes"][op0] = "insertion" if LLM_OPS[op0]["edit_shape"] != "insertion" else "deletion"
    _write_jsonl(d / "candidates.jsonl", rows)
    _resync_manifest_files(d)
    verrs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
    assert any("quality_control.edit_shapes != per-op LLM_OPS edit shapes" in e for e in verrs), verrs[:5]

    d = _copy("llm_qc_wrong_prompt_version")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["llm"]["quality_control"]["prompt_version"] = "wrong-prompt-version"
    _write_jsonl(d / "candidates.jsonl", rows)
    _resync_manifest_files(d)
    verrs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
    assert any("quality_control.prompt_version" in e for e in verrs), verrs[:5]

    d = _copy("llm_qc_keys_extra")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "llm_perturbed")
    lrow["annotations"]["llm"]["edits"][0]["qc"]["extra_key"] = 1
    del lrow["annotations"]["llm"]["edits"][0]["qc"]["checks"]
    lrow["annotations"]["llm"]["edits"][0]["verifier"]["extra_key"] = 1
    lrow["annotations"]["llm"]["quality_control"]["extra_key"] = 1
    _write_jsonl(d / "candidates.jsonl", rows)
    _resync_manifest_files(d)
    verrs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
    assert any(".qc keys" in e for e in verrs), verrs[:5]
    assert any(".verifier keys" in e for e in verrs), verrs[:5]
    assert any("quality_control keys" in e for e in verrs), verrs[:5]


def test_validator_llm_replay_rejects_reediting_previously_edited_sentence(tmp_path, monkeypatch):
    fixture = _write_llm_replay_fixture(tmp_path, anchors_n=1)
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, patch=_llm_e2e_patch())
    validator = _load_validator()
    # Baseline: all rows valid, including multi-edit LLM rows on distinct sentences.
    assert validator.validate(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    multi = next(
        r for r in rows
        if r["candidate_kind"] == "llm_perturbed" and r["complexity"] == "multi"
        and len(r["annotations"]["llm"]["edits"]) == 2
    )
    e0, e1 = multi["annotations"]["llm"]["edits"]
    base = multi["base_text"]
    current1 = base[:e0["orig_start"]] + e0["edited_sentence"] + base[e0["orig_end"]:]
    interval0 = (e0["orig_start"], e0["orig_start"] + len(e0["edited_sentence"]))
    assert current1[e1["orig_start"]:e1["orig_end"]] == e1["original_sentence"]
    assert e1["original_sentence"] != e0["original_sentence"]
    assert not (e1["orig_start"] < interval0[1] and interval0[0] < e1["orig_end"])

    # Tamper: second edit targets the whole previously edited sentence interval (re-edit inside it).
    d = tmp_path / "llm_reedit_overlap"
    shutil.copytree(out, d)
    rows = _jsonl(d / "candidates.jsonl")
    multi = next(
        r for r in rows
        if r["candidate_kind"] == "llm_perturbed" and r["complexity"] == "multi"
        and len(r["annotations"]["llm"]["edits"]) == 2
    )
    e0, e1 = multi["annotations"]["llm"]["edits"]
    base = multi["base_text"]
    current1 = base[:e0["orig_start"]] + e0["edited_sentence"] + base[e0["orig_end"]:]
    s0 = e0["orig_start"]
    edited0 = e0["edited_sentence"]
    interval0 = (s0, s0 + len(edited0))
    assert current1[s0:interval0[1]] == edited0
    reedited = _toy_llm_edit(edited0, "reedit-overlap")
    e1_t = dict(e1)
    e1_t.update({
        "original_sentence": edited0,
        "edited_sentence": reedited,
        "orig_start": interval0[0],
        "orig_end": interval0[1],
        "similarity": round(difflib.SequenceMatcher(None, edited0, reedited, autojunk=False).ratio(), 4),
        "provenance": dict(e1["provenance"]),
    })
    multi["annotations"]["llm"]["edits"][1] = e1_t
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("overlaps previously edited sentence interval" in e for e in verrs), verrs[:10]


def test_llm_edit_region_and_error_deletion_conventions():
    # Pure deletions: zero-length point span in edited text, exact raw deleted substring,
    # empty span_text, no original_span_text — including word-expansion and CJK cases.
    cases = [
        ("omit_ne", "The committee approved the plan today.", "The committee approved plan today.", "the "),
        ("omit_subject", "This is a test.", "This is a .", "test"),
        ("omit_ne", "这是一个测试句子。", "这是一个句子。", "测试"),
        ("omit_conjunction", "这些都随着产出而直接变化。", "这些都随着产出直接变化。", "而"),
        ("omit_subject", "Algunos acompañaban los trabajos.", "Acompañaban los trabajos.", "lgunos a"),
    ]
    for op, orig, edited, removed in cases:
        raw_os, raw_oe, raw_es, raw_ee = minimal_edit_region(orig, edited)
        assert orig[raw_os:raw_oe] == removed and edited[raw_es:raw_ee] == "" and raw_es == raw_ee
        region = llm_edit_region(orig, edited)
        assert region == (raw_os, raw_oe, raw_es, raw_ee)
        # Deleting the raw removed substring at the edited point reproduces the edited sentence.
        assert edited[:raw_es] == orig[:raw_os] and edited[raw_ee:] == orig[raw_oe:]
        edit_start = 1000
        err, o_s, o_e, e_s, e_e, orig_mid, span_text = triplets._llm_edit_error(
            op, orig, edited, edit_start, "delete note",
        )
        assert (o_s, o_e, e_s, e_e) == region
        assert orig_mid == removed and span_text == ""
        assert err["span_start"] == err["span_end"] == edit_start + e_s
        assert err["span_text"] == "" and err["removed_text"] == removed
        assert err["original_span_text"] is None and err["weight"] > 0
        assert "| model note: delete note" in err["note"]
    # Non-deletion edits keep the existing single_edit_region convention/fields unchanged.
    for op, orig, edited in [
        ("negation", "Le chat dort.", "Le chien dort."),
        ("plausible_insert", "Le chat dort.", "Le petit chat dort."),
    ]:
        old_region = single_edit_region(orig, edited)
        assert llm_edit_region(orig, edited) == old_region
        o_s, o_e, e_s, e_e = old_region
        old_orig_mid, old_span = orig[o_s:o_e], edited[e_s:e_e]
        assert old_span  # non-deletion spans are non-empty
        err, _o_s, _o_e, nes, nee, _orig_mid, span = triplets._llm_edit_error(op, orig, edited, 50, "")
        assert (nes, nee) == (e_s, e_e) and span == old_span
        assert err["span_start"] == 50 + e_s and err["span_end"] == 50 + e_e
        assert err["span_text"] == old_span
        assert err["original_span_text"] == (old_orig_mid if old_span and old_orig_mid else None)
        assert err["removed_text"] is None


def _deletion_fixture_and_patch(tmp_path, ops=None, counts=None):
    ops = list(ops if ops is not None else ["negation", "omit_ne", "plausible_insert"])
    counts = dict(counts if counts is not None else {"1": "all", "2": "all"})
    fixture = _write_llm_replay_fixture(tmp_path, anchors_n=1, ops=ops, counts=counts)
    patch = _llm_e2e_patch()
    patch["llm_perturbation"] = _llm_cfg(ops, counts, enabled=True, seed=13)
    return fixture, patch


def test_triplets_llm_deletion_single_multi_replay_and_validator(tmp_path, monkeypatch):
    fixture, patch = _deletion_fixture_and_patch(tmp_path)
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, patch=patch)
    validator = _load_validator()
    assert validator.validate(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    llm_rows = [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    assert llm_rows
    single_del = multi_del = 0
    for row in llm_rows:
        _assert_llm_row_replays(row, rows)
        edits = row["annotations"]["llm"]["edits"]
        errs = row["annotations"]["errors"]
        cur = row["base_text"]
        expected = []
        for edit, err in zip(edits, errs, strict=True):
            orig_sent, edited_sent = edit["original_sentence"], edit["edited_sentence"]
            s, e = edit["orig_start"], edit["orig_end"]
            assert cur[s:e] == orig_sent
            delta = len(edited_sent) - len(orig_sent)
            mapped = []
            for pe in expected:
                ps, pe_end = pe["span_start"], pe["span_end"]
                if pe_end <= s:
                    ms, me = ps, pe_end
                elif ps >= e:
                    ms, me = ps + delta, pe_end + delta
                else:
                    raise AssertionError(f"unexpected edit overlap in {row['record_id']}")
                mapped.append({**pe, "span_start": ms, "span_end": me})
            o_s, o_e, e_s, e_e = llm_edit_region(orig_sent, edited_sent)
            orig_mid, edit_mid = orig_sent[o_s:o_e], edited_sent[e_s:e_e]
            is_del = bool(o_s < o_e and e_s == e_e)
            if is_del:
                if row["complexity"] == "single":
                    single_del += 1
                else:
                    multi_del += 1
                assert err["span_start"] == err["span_end"]
                assert err["span_text"] == "" and err["removed_text"] == orig_mid
                assert err["original_span_text"] is None
            else:
                assert err["removed_text"] is None
            expected = mapped + [{
                "span_start": s + e_s, "span_end": s + e_e, "span_text": edit_mid,
                "original_span_text": orig_mid if (edit_mid and orig_mid) else None,
                "removed_text": orig_mid if (not edit_mid and orig_mid) else None,
            }]
            cur = cur[:s] + edited_sent + cur[e:]
        assert cur == row["candidate_text"]
        assert [
            (e["span_start"], e["span_end"], e["span_text"], e["original_span_text"], e["removed_text"])
            for e in errs
        ] == [
            (x["span_start"], x["span_end"], x["span_text"], x["original_span_text"], x["removed_text"])
            for x in expected
        ]
        assert row["annotations"]["scores"] == score_errors(errs, max(1, word_count(row["candidate_text"])))
    assert single_del > 0 and multi_del > 0
    # A row may not include its base; re-run replay helper against its base_text is covered by validator;
    # validate also checks triplet llm_negative copies and subsets.
    trips = _jsonl(out / "triplets.jsonl")
    by_id = {r["record_id"]: r for r in llm_rows}
    for t in trips:
        if "llm_negative" in t:
            nrow = by_id[t["negative_record_id"]]
            assert t["llm_negative"]["errors"] == nrow["annotations"]["errors"]
            assert t["llm_negative"]["scores"] == nrow["annotations"]["scores"]


def _resync_llm_tamper_files(d: Path) -> None:
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for rel in ("candidates.jsonl", "subsets/negative_llm.jsonl", "triplets.jsonl"):
        p = d / rel
        if p.exists():
            manifest["files"][rel] = {
                "rows": sum(1 for _ in p.open(encoding="utf-8")),
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def test_validator_llm_deletion_span_tamper_cases(tmp_path, monkeypatch):
    fixture, patch = _deletion_fixture_and_patch(tmp_path, ops=["negation", "omit_ne"], counts={"1": "all"})
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, patch=patch)
    validator = _load_validator()
    assert validator.validate(out) == []
    # Pick a single-deletion LLM candidate not referenced by a triplet (so candidate-only tamper is isolated).
    referenced = {t["negative_record_id"] for t in _jsonl(out / "triplets.jsonl") if "llm_negative" in t}

    def _copy_and_patch(name, mutate):
        d = tmp_path / name
        shutil.copytree(out, d)
        rows = _jsonl(d / "candidates.jsonl")
        target = None
        for r in rows:
            if r["candidate_kind"] == "llm_perturbed" and r["record_id"] not in referenced:
                if any(
                    e["span_start"] == e["span_end"] and e["span_text"] == "" and e.get("removed_text")
                    for e in r["annotations"]["errors"]
                ):
                    target = r
                    break
        assert target is not None
        mutate(target)
        _write_jsonl(d / "candidates.jsonl", rows)
        llm_rows = [r for r in rows if r.get("group") == "negative_llm"]
        _write_jsonl(d / "subsets" / "negative_llm.jsonl", llm_rows)
        _resync_llm_tamper_files(d)
        return d, target

    # 1) Old malformed legacy pattern: nonzero span pointing at retained following char + original_span_text.
    def _legacy_malformed(row):
        err = next(e for e in row["annotations"]["errors"] if e["span_start"] == e["span_end"])
        text = row["candidate_text"]
        point = err["span_start"]
        assert point < len(text) and text[point]
        ch = text[point]
        err["span_end"] = point + 1
        err["span_text"] = ch
        err["original_span_text"] = (err["removed_text"] or "") + ch
        err["removed_text"] = None

    d, _ = _copy_and_patch("llm_deletion_legacy_malformed", _legacy_malformed)
    verrs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
    assert any("does not match replayed edit region" in e for e in verrs), verrs[:10]
    assert any("removed_text does not match replayed edit" in e for e in verrs), verrs[:10]
    assert any("original_span_text does not match replayed edit" in e for e in verrs), verrs[:10]

    # 2) Zero-length span but missing removed_text.
    def _missing_removed(row):
        err = next(e for e in row["annotations"]["errors"] if e["span_start"] == e["span_end"])
        err["removed_text"] = None

    d, _ = _copy_and_patch("llm_deletion_missing_removed", _missing_removed)
    verrs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
    assert any("LLM deletion span requires non-empty removed_text" in e for e in verrs), verrs[:10]
    assert any("removed_text does not match replayed edit" in e for e in verrs), verrs[:10]

    # 3) Zero-length span with non-empty original_span_text.
    def _original_on_deletion(row):
        err = next(e for e in row["annotations"]["errors"] if e["span_start"] == e["span_end"])
        err["original_span_text"] = "retained-original"

    d, _ = _copy_and_patch("llm_deletion_has_original", _original_on_deletion)
    verrs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in verrs), verrs[:5]
    assert any("LLM deletion span must not carry original_span_text" in e for e in verrs), verrs[:10]
    assert any("original_span_text does not match replayed edit" in e for e in verrs), verrs[:10]

    # 4) Repaired deletion payload accepted (hash-resynced).
    def _noop(_row):
        return None

    d, target = _copy_and_patch("llm_deletion_valid_repaired", _noop)
    assert validator.validate(d) == []
    assert any(e["removed_text"] for e in target["annotations"]["errors"])


def test_llm_base_tier_both_and_human_full_datasets_validate(tmp_path, monkeypatch):
    ops = ["negation", "unit_substitution"]
    counts = {"1": "all", "2": "all"}
    fixture = _write_llm_replay_fixture(tmp_path, anchors_n=1, ops=ops, counts=counts)

    def _patch(base_tier):
        patched = _llm_e2e_patch()
        patched["llm_perturbation"] = _llm_cfg(ops, counts, enabled=True, seed=13, base_tier=base_tier)
        return patched

    validator = _load_validator()

    # base_tier="both": non-English docs may (and do) use both human and better bases.
    out_both = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_both",
                          patch=_patch("both"))
    m_both = json.loads((out_both / "manifest.json").read_text(encoding="utf-8"))
    rows_both = _jsonl(out_both / "candidates.jsonl")
    llm_both = [r for r in rows_both if r["candidate_kind"] == "llm_perturbed"]
    assert m_both["config"]["llm_perturbation"]["base_tier"] == "both"
    assert m_both["negatives"]["llm_perturbation"]["base_tier"] == "both"
    # 8 human bases (all languages incl. en) + 6 accepted non-English better bases (ja rejected) = 14
    assert m_both["negatives"]["llm_perturbation"]["base_rows_total"] == 14
    aid = llm_both[0]["anchor_id"]
    used_both = {(r["lang"], r["base_tier"]) for r in llm_both}
    assert ("en", "human") in used_both
    assert ("fr", "human") in used_both and ("fr", "better") in used_both
    assert not any(lg == "en" and tier == "better" for lg, tier in used_both)
    assert {r["base_record_id"] for r in llm_both if r["lang"] == "fr"} == {
        f"{aid}:fr:human", f"{aid}:fr:better"
    }
    assert validator.validate(out_both) == [], validator.validate(out_both)[:10]

    # base_tier="human": only human bases (all 8 languages incl. English), no better-base rows.
    out_human = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_human",
                           patch=_patch("human"))
    m_human = json.loads((out_human / "manifest.json").read_text(encoding="utf-8"))
    rows_human = _jsonl(out_human / "candidates.jsonl")
    llm_human = [r for r in rows_human if r["candidate_kind"] == "llm_perturbed"]
    assert m_human["config"]["llm_perturbation"]["base_tier"] == "human"
    assert m_human["negatives"]["llm_perturbation"]["base_rows_total"] == 8
    assert llm_human and all(r["base_tier"] == "human" for r in llm_human)
    assert {r["lang"] for r in llm_human} == set(LANGS)
    assert validator.validate(out_human) == [], validator.validate(out_human)[:10]

    # Tamper both: English row switched to an ineligible better base.
    d = tmp_path / "both_en_better_tamper"
    shutil.copytree(out_both, d)
    rows = _jsonl(d / "candidates.jsonl")
    en_row = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["lang"] == "en")
    en_row["base_tier"] = "better"
    en_row["base_record_id"] = f"{en_row['anchor_id']}:en:better"
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("better-base LLM negative row must NOT exist for English" in e for e in errs), errs[:5]
    assert any("ineligible under llm_perturbation.base_tier='both'" in e for e in errs), errs[:5]

    # Tamper human: non-English row switched to a better base (ineligible under "human").
    d = tmp_path / "human_row_better_tamper"
    shutil.copytree(out_human, d)
    rows = _jsonl(d / "candidates.jsonl")
    row = next(r for r in rows if r["candidate_kind"] == "llm_perturbed" and r["lang"] == "fr")
    row["base_tier"] = "better"
    row["base_record_id"] = f"{row['anchor_id']}:fr:better"
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("ineligible under llm_perturbation.base_tier='human'" in e for e in errs), errs[:5]


def test_validator_pre_group_llm_dataset_without_groups_validates(tmp_path, monkeypatch):
    ops = ["negation", "unit_substitution"]
    counts = {"1": "all", "2": "all"}
    fixture = _write_llm_replay_fixture(tmp_path, anchors_n=1, ops=ops, counts=counts)
    patch = _llm_e2e_patch()
    patch["llm_perturbation"] = _llm_cfg(ops, counts, enabled=True, seed=13, base_tier="better")
    out = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out_grouped_llm",
                     patch=patch)
    validator = _load_validator()
    assert validator.validate(out) == []

    pre = tmp_path / "out_pregroup_llm"
    shutil.copytree(out, pre)
    rows = _jsonl(pre / "candidates.jsonl")
    for r in rows:
        r.pop("group", None)
        r.pop("negative_family", None)
    _write_jsonl(pre / "candidates.jsonl", rows)
    trips = _jsonl(pre / "triplets.jsonl")
    for t in trips:
        t.pop("negative_group", None)
    _write_jsonl(pre / "triplets.jsonl", trips)
    docs = _jsonl(pre / "documents.jsonl")
    for d in docs:
        d.pop("group_counts", None)
    _write_jsonl(pre / "documents.jsonl", docs)
    shutil.rmtree(pre / "subsets")
    manifest = json.loads((pre / "manifest.json").read_text(encoding="utf-8"))
    manifest.pop("groups", None)
    for key in ("by_group", "by_triplet_negative_group", "by_negative_family"):
        manifest["counts"].pop(key, None)
    for d in manifest["docs"]:
        d.pop("group_counts", None)
    for rel in [k for k in manifest["files"] if k.startswith("subsets/")]:
        manifest["files"].pop(rel)
    (pre / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    _resync_manifest_files(pre)

    errs = validator.validate(pre)
    assert errs == [], errs[:10]

    # Prior new_llm_schema count keys remain required when llm_perturbation is configured.
    bad = tmp_path / "out_pregroup_missing_llm_key"
    shutil.copytree(pre, bad)
    manifest_bad = json.loads((bad / "manifest.json").read_text(encoding="utf-8"))
    manifest_bad["counts"].pop("llm_perturbed_total")
    (bad / "manifest.json").write_text(json.dumps(manifest_bad, ensure_ascii=False), encoding="utf-8")
    errs_bad = validator.validate(bad)
    assert any("manifest counts.llm_perturbed_total != actual" in e for e in errs_bad), errs_bad[:5]
