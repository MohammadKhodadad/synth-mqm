"""LLM backend helper tests (no network)."""

from __future__ import annotations

import json

import pytest

from synth_mqm import llm
from synth_mqm.llm import (
    LLMConfigError,
    LLMValidationError,
    OpenAIJSONBackend,
    ReplayBackend,
    _extract_json,
    _normalize_usage,
    estimate_cost_usd,
    resolve_model_name,
)


def test_model_alias_and_extract_json():
    assert resolve_model_name(None) == "gpt-6-luna"
    assert resolve_model_name("luna") == "gpt-6-luna"
    assert resolve_model_name("gpt-6-luna") == "gpt-6-luna"
    assert _extract_json('{"a": 1}') == {"a": 1}
    assert _extract_json('```json\n{"a": 2}\n```') == {"a": 2}
    assert _extract_json('prefix text {"a": {"b": 3}} suffix') == {"a": {"b": 3}}
    with pytest.raises(ValueError):
        _extract_json("not json at all")
    with pytest.raises(ValueError):
        _extract_json("")


def test_usage_normalisation_and_cost_math():
    raw = {
        "prompt_tokens": 1_000_000, "completion_tokens": 1_000_000, "total_tokens": 2_000_000,
        "prompt_tokens_details": {"cached_tokens": 200_000},
        "completion_tokens_details": {"reasoning_tokens": 100_000},
    }
    u = _normalize_usage(raw)
    assert u == {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "total_tokens": 2_000_000,
                 "cached_input_tokens": 200_000, "reasoning_tokens": 100_000}
    # 800k uncached input * $0.10 + 200k cached * $0.01 + 1M output * $0.50 = 0.08 + 0.002 + 0.50
    assert estimate_cost_usd("gpt-6-luna", u) == pytest.approx(0.582)
    assert estimate_cost_usd("unknown-model", u) is None
    assert estimate_cost_usd("gpt-6-luna", {}) is None
    # responses-style keys
    u2 = _normalize_usage({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "input_tokens_details": {"cached_tokens": 2}})
    assert u2["input_tokens"] == 10 and u2["output_tokens"] == 5 and u2["cached_input_tokens"] == 2


def test_replay_backend_contract(tmp_path):
    fixture = tmp_path / "replay.jsonl"
    rows = [
        {"request_id": "improve:en2is:d1:improve-v1", "response": {"doc_id": "d1", "improved_text": "abc", "edits": [], "_provider": "subagent_fallback", "_model": "subagent"}},
        {"task_id": "t1", "edited_sentence": "abc", "note": "n", "_provider": "p2"},
        {"request_id": "skip-req", "skip": True, "reason": "no locus"},
    ]
    fixture.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    backend = ReplayBackend.from_file(fixture, model="replay-model")
    assert backend.name == "replay"
    assert backend.model == "replay-model"

    # request_id keyed entry, wrapped with response, provider/model labels
    seen = {}
    def validator(p):
        seen["p"] = p
        return True, None
    resp = backend.complete_json("improve:en2is:d1:improve-v1", "sys", "user", schema_name="s", schema={}, validator=validator)
    assert resp.parsed == {"doc_id": "d1", "improved_text": "abc", "edits": []}
    assert resp.provider == "subagent_fallback" and resp.model == "subagent"
    assert resp.usage["total_tokens"] == 0 and resp.cost_usd == 0.0
    assert seen["p"] == resp.parsed

    # task_id-keyed list entries can be looked up by their task_id, keeping their provider label
    resp_t = backend.complete_json("t1", "sys", "user", schema_name="s", schema={})
    assert resp_t.parsed == {"edited_sentence": "abc", "note": "n"} and resp_t.provider == "p2"

    # unknown request id -> non-retryable config error
    with pytest.raises(LLMConfigError):
        backend.complete_json("does-not-exist", "sys", "user", schema_name="s", schema={})

    # skip payload
    resp2 = backend.complete_json("skip-req", "sys", "user", schema_name="s", schema={})
    assert resp2.parsed["skip"] is True

    # validator failure raises LLMValidationError
    with pytest.raises(LLMValidationError):
        backend.complete_json("skip-req", "sys", "user", schema_name="s", schema={}, validator=lambda p: (False, ["bad"]))


def test_missing_key_is_config_error(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # ensure load_env cannot pick up a real repo .env: give a temp repo_root whose parent has none
    root = tmp_path / "repo"
    root.mkdir()
    with pytest.raises(LLMConfigError):
        OpenAIJSONBackend(api_key=None, repo_root=root)


def test_json_schema_shapes_are_strict_objects():
    from synth_mqm.improve import IMPROVE_SCHEMA
    from synth_mqm.llm_perturb import PERTURB_SCHEMA
    for schema in (IMPROVE_SCHEMA, PERTURB_SCHEMA):
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"].keys())
    assert "skip" in PERTURB_SCHEMA["required"]
    assert llm.DEFAULT_MODEL == "gpt-6-luna"
