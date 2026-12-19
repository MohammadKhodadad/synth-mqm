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
from synth_mqm.llm_perturb import LLM_OPS  # noqa: E402
from synth_mqm.llm_perturb import lang_name as llm_lang_name  # noqa: E402
from synth_mqm.perturb import word_count  # noqa: E402
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION, PERTURB_PROMPT_VERSION  # noqa: E402
from synth_mqm.scoring import error_weight, score_errors  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LLM_TEST_OPS = ["negation", "unit_substitution", "terminology_substitution", "modality_change"]


def _llm_cfg(ops=None, counts=None, *, enabled=True, seed=13):
    return {
        "enabled": enabled,
        "counts": dict(counts if counts is not None else {"1": "all", "2": "all"}),
        "ops": list(ops if ops is not None else LLM_TEST_OPS),
        "seed": seed,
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


def _toy_llm_edit(sentence, request_id):
    token = "t" + hashlib.md5(request_id.encode("utf-8")).hexdigest()[:4]
    sp = sentence.find(" ")
    if 0 < sp < len(sentence) - 2:
        return sentence[:sp + 1] + token + " " + sentence[sp + 1:]
    return sentence[:-1] + " " + token + sentence[-1:]


def _parse_llm_rid(rid):
    m = re.match(
        r"^perturb:llm:(?P<base>.+):n(?P<n>\d+):(?P<combo>[^:]+):step(?P<step>\d+):(?P<op>[^:]+):"
        r"attempt(?P<attempt>\d+):(?P<pv>[^:]+)$", rid,
    )
    assert m, f"unexpected LLM request id: {rid}"
    return m.groupdict()


class _FakeLLMBackend:
    name = "test-backend"
    model = "test-model"

    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None, max_output_tokens=None):
        self.calls.append(request_id)
        info = _parse_llm_rid(request_id)
        first_line = user.split("\n", 1)[0]
        q1, q2 = first_line.find('"'), first_line.rfind('"')
        info["sentence"] = first_line[q1 + 1:q2] if 0 <= q1 < q2 else ""
        info["rid"] = request_id
        outcome = self.handler(info, request_id) if self.handler else None
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            payload = {"edited_sentence": _toy_llm_edit(info["sentence"], request_id),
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
    cfg = triplets.load_triplets_config(REPO / "configs" / "triplets-8lang.json")
    lcfg = cfg["llm_perturbation"]
    assert lcfg["enabled"] is False
    assert lcfg["counts"] == {"1": 0, "2": 0}
    assert lcfg["ops"] == list(LLM_OPS.keys()) and len(lcfg["ops"]) == 18
    assert lcfg["seed"] == 13
    for op in ("unit_substitution", "terminology_substitution", "modality_change"):
        assert op in LLM_OPS
        spec = LLM_OPS[op]
        assert set(spec) >= {"category", "subcategory", "severity", "description", "instruction", "research"}
        assert spec["category"] == "accuracy" and spec["subcategory"] == "mistranslation"
        assert spec["severity"] == "major"
        assert spec["description"] and spec["instruction"] and spec["research"]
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
    assert c0["llm_perturbation"] == {"enabled": False, "counts": {}, "ops": list(LLM_OPS.keys()), "seed": 13}
    for counts in ({"1": 0, "2": 0}, {}, None):
        c = triplets.load_triplets_config(_base(llm_perturbation={
            "enabled": False, "counts": counts, "ops": list(LLM_OPS.keys()), "seed": None}))
        assert c["llm_perturbation"]["enabled"] is False
    for mcfg in ({"enabled": True, "count": 3, "min_errors": 2, "max_errors": 2, "ops": ["char_typo", "word_drop"]},
                 {"enabled": True, "counts": {"1": "all", "2": 1}, "ops": ["char_typo", "word_drop"]}):
        c = triplets.load_triplets_config(_base(
            multi_perturbation=mcfg,
            triplets={"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                      "pairs_per_anchor": 4, "negatives_per_positive": 2,
                      "negative_ops": ["char_typo", "word_drop"]},
            llm_perturbation={"enabled": True, "counts": {"1": "all", "2": 2, "3": 0},
                              "ops": ["negation", "unit_substitution", "modality_change"], "seed": 7},
        ))
        assert c["llm_perturbation"]["counts"] == {"1": "all", "2": 2, "3": 0}
        assert c["llm_perturbation"]["seed"] == 7 and c["llm_perturbation"]["enabled"] is True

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
    ]
    for patch, match in bad_cases:
        block = {"enabled": False, "counts": {"1": 0}, "ops": list(LLM_TEST_OPS), "seed": 13}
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
    edits = llm["edits"]
    ops_full = row["perturbation_ops"]
    assert len(edits) == len(ops_full) == row["n_injected_errors"]
    assert [e["perturbation"] for e in edits] == ops_full
    assert [e["op"] for e in edits] == [p[4:] for p in ops_full]
    cur = row["base_text"]
    for ed in edits:
        s, e = ed["orig_start"], ed["orig_end"]
        assert cur[s:e] == ed["original_sentence"]
        assert ed["provenance"]["request_id"] and not ed["provenance"]["cached"]
        assert set(ed["provenance"]) == {"provider", "model", "request_id", "cached"}
        sim = round(difflib.SequenceMatcher(None, ed["original_sentence"], ed["edited_sentence"], autojunk=False).ratio(), 4)
        assert ed["similarity"] == sim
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
    assert info["base_rows_total"] == 3
    assert all(r["lang"] != "en" for r in rows)
    assert {r["base_record_id"] for r in rows} <= {
        "en:test-article:fr:human", "en:test-article:de:human", "en:test-article:fr:better"}
    per = info["per_n"]
    n_base = 3  # non-English bases: fr human, de human, fr better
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
        assert st["llm_calls"]["requests"] == st["attempts_total"]
        assert sum(st["sentence_attempt_outcomes"].values()) == st["attempts_total"]
        assert st["k_distribution"] == ({n_key: st["generated"]} if st["generated"] else {})
        assert sum(st["per_base_counts"].values()) == st["generated"]
    assert info["call_summary"]["accepted"] == sum(len(r["annotations"]["llm"]["edits"]) for r in rows)
    assert info["orphaned_accepted_calls"] == 0 and info["orphaned_request_ids"] == []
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
    assert st["sentence_attempt_outcomes"].get("skipped") == 1
    assert st["sentence_attempt_outcomes"].get("rejected") == 1
    assert len(failures) == 2 and {f["status"] for f in failures} == {"skipped", "rejected"}
    assert all(f["request_id"] and f["op"] == "negation" and f["base_record_id"] for f in failures)
    assert info["orphaned_accepted_calls"] == 0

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
    assert st2["orphaned_accepted_calls"] == 1
    assert info2["orphaned_accepted_calls"] == 1 and len(info2["orphaned_request_ids"]) == 1
    assert any(c["kind"] == "llm_perturb" and c["status"] == "accepted" for c in calls2)
    assert all(f["request_id"] and f["op"] == "unit_substitution" and f["status"] == "skipped" for f in failures2)
    assert info2["call_summary"]["accepted_row_edits"] == 0
    assert info2["call_summary"]["accepted"] == 1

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


def _write_llm_replay_fixture(tmp_path, *, anchors_n=2, ops=None, counts=None, seed=13, reject=None):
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
                payload = {"doc_id": doc_id, "edits": [{
                    "original": original, "improved": original + " ", "category": "fluency/grammar",
                    "severity": "minor", "reason": "test minimal edit",
                }]}
                all_bases.append((f"{aid}:{lg}:better", target))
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
                    edited = _toy_llm_edit(orig, rid)
                    entries.append({"request_id": rid, "response": {
                        "edited_sentence": edited, "note": f"test {op}", "skip": False, "reason": None}})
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
    assert manifest["prompt_versions"]["perturb"] == PERTURB_PROMPT_VERSION
    assert "llm_generated_pending_audit" in manifest["label_trust"]
    assert "not gold" in manifest["label_trust"]["llm_generated_pending_audit"].lower()
    llm_rows = [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    eligible_n = 13  # 7 non-EN human + 6 non-EN better (ja BETTER rejected)
    assert len(llm_rows) == eligible_n * len(LLM_TEST_OPS) + eligible_n * math.comb(len(LLM_TEST_OPS), 2)
    assert all(r["lang"] != "en" and r["base_tier"] in ("human", "better") for r in llm_rows)
    assert all(r["annotations"]["label_status"] == "llm_generated_pending_audit" for r in llm_rows)
    assert all(r["candidate_kind"] != "llm_perturbed" for r in rows if r["lang"] == "en")
    lneg = manifest["negatives"]["llm_perturbation"]
    assert lneg["enabled"] is True and lneg["no_llm"] is False
    assert lneg["total_generated"] == len(llm_rows)
    assert lneg["per_n"]["1"]["generated"] == eligible_n * len(LLM_TEST_OPS)
    assert lneg["per_n"]["2"]["generated"] == eligible_n * math.comb(len(LLM_TEST_OPS), 2)
    generated_raw_ops = {o[4:] for r in llm_rows for o in r["perturbation_ops"]}
    assert {"unit_substitution", "terminology_substitution", "modality_change"} <= generated_raw_ops
    assert lneg["orphaned_accepted_calls"] == 0
    assert lneg["call_summary"]["accepted"] == sum(len(r["annotations"]["llm"]["edits"]) for r in llm_rows)
    calls = usage["calls"]
    assert {c["kind"] for c in calls} <= {"improve", "llm_perturb"}
    acc_llm = [c for c in calls if c["kind"] == "llm_perturb" and c["status"] == "accepted"]
    edit_rids = {ed["provenance"]["request_id"] for r in llm_rows for ed in r["annotations"]["llm"]["edits"]}
    assert {c["request_id"] for c in acc_llm} == edit_rids
    n_improve_calls = len([c for c in calls if c["kind"] == "improve"])
    assert usage["summary"]["by_kind"]["llm_perturb"]["requests"] == len(calls) - n_improve_calls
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
