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


# ---- mocked OpenAI client tests (no network) --------------------------------------------------

from types import SimpleNamespace  # noqa: E402

import httpx2 as httpx  # noqa: E402  (HTTP client vendored with openai 3.x)
import openai  # noqa: E402

from synth_mqm.llm import LLMAuthError, _cache_key  # noqa: E402


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class _FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _resp(content, *, finish="stop", refusal=None, prompt=1000, completion=400, cached=0, reasoning=0):
    msg = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(message=msg, finish_reason=finish)
    usage = {
        "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }
    return SimpleNamespace(choices=[choice], usage=usage)


def _api_error(cls, status, message):
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(status, request=req)
    return cls(message, response=resp, body=None)


def _mock_backend(tmp_path, responses, **kwargs):
    b = OpenAIJSONBackend(api_key="test-key", repo_root=tmp_path, **kwargs)
    b.client = _FakeClient(responses)
    return b


def test_json_object_fallback_embeds_schema_in_system_prompt(tmp_path):
    err = _api_error(openai.BadRequestError, 400, "Invalid parameter: 'response_format' json_schema not supported")
    b = _mock_backend(tmp_path, [err, _resp('{"a": 1}')], max_retries=3)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    resp = b.complete_json("r1", "SYS PROMPT", "USER PROMPT", schema_name="my_schema", schema=schema)
    assert resp.parsed == {"a": 1}
    calls = b.client.chat.completions.calls
    assert len(calls) == 2
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"] == {"type": "json_object"}
    sys_msg = calls[1]["messages"][0]["content"]
    assert sys_msg.startswith("SYS PROMPT") and "JSON Schema" in sys_msg and '"a"' in sys_msg
    assert "temperature" not in calls[1]  # omitted while reasoning effort is enabled


def test_auth_error_is_not_retried(tmp_path):
    b = _mock_backend(tmp_path, [_api_error(openai.AuthenticationError, 401, "expired key")], max_retries=4)
    with pytest.raises(LLMAuthError):
        b.complete_json("r1", "s", "u", schema_name="x", schema={"type": "object"})
    assert len(b.client.chat.completions.calls) == 1


def test_rate_limit_retry_and_cost_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    ok = _resp('{"a": 2}', prompt=1_000_000, completion=100_000, cached=500_000, reasoning=20_000)
    b = _mock_backend(tmp_path, [_api_error(openai.RateLimitError, 429, "slow down"), ok], max_retries=3)
    resp = b.complete_json("r1", "s", "u", schema_name="x", schema={"type": "object"})
    assert resp.parsed == {"a": 2} and resp.attempts == 2 and resp.cached is False
    assert resp.usage["input_tokens"] == 1_000_000 and resp.usage["cached_input_tokens"] == 500_000
    assert resp.usage["output_tokens"] == 100_000 and resp.usage["reasoning_tokens"] == 20_000
    # (500k uncached * 0.10 + 500k cached * 0.01 + 100k output * 0.50) / 1e6
    assert resp.cost_usd == pytest.approx(0.105)
    assert len(b.client.chat.completions.calls) == 2


def test_validation_rejection_carries_usage_cost_and_attempts(tmp_path):
    b = _mock_backend(tmp_path, [_resp('{"wrong": true}', prompt=1000, completion=200),
                                 _resp("not json at all", prompt=1000, completion=100)], max_semantic_retries=1)
    with pytest.raises(LLMValidationError) as ei:
        b.complete_json("r1", "s", "u", schema_name="x", schema={"type": "object"},
                        validator=lambda p: (False, ["missing a"]))
    exc = ei.value
    assert exc.attempts == 2
    assert exc.usage["input_tokens"] == 2000 and exc.usage["output_tokens"] == 300
    assert exc.cost_usd == pytest.approx((2000 * 0.10 + 300 * 0.50) / 1e6)
    assert "missing a" in str(exc) or "invalid JSON" in str(exc)


def test_truncation_and_refusal_raise_with_billing_and_zero_semantic_retries(tmp_path):
    b = _mock_backend(tmp_path, [_resp('{"a": 1', finish="length", prompt=500, completion=1024)], max_semantic_retries=0)
    with pytest.raises(LLMValidationError) as ei:
        b.complete_json("r1", "s", "u", schema_name="x", schema={"type": "object"})
    assert ei.value.attempts == 1 and ei.value.usage["output_tokens"] == 1024
    assert ei.value.cost_usd == pytest.approx((500 * 0.10 + 1024 * 0.50) / 1e6)
    assert "truncated" in str(ei.value)

    b2 = _mock_backend(tmp_path, [_resp("", refusal="I can't help with that.", prompt=100, completion=10)])
    with pytest.raises(LLMValidationError) as ei2:
        b2.complete_json("r2", "s", "u", schema_name="x", schema={"type": "object"})
    assert ei2.value.usage["input_tokens"] == 100 and ei2.value.cost_usd is not None and ei2.value.cost_usd > 0


def test_cache_hit_and_cache_key_includes_max_output_tokens(tmp_path):
    cache = tmp_path / "cache"
    b = _mock_backend(tmp_path, [_resp('{"a": 5}')], cache_dir=cache)
    r1 = b.complete_json("r1", "s", "u", schema_name="x", schema={"type": "object"})
    r2 = b.complete_json("r1", "s", "u", schema_name="x", schema={"type": "object"})
    assert r1.cached is False and r2.cached is True and r2.attempts == 0 and r2.cost_usd == 0.0
    assert r2.parsed == {"a": 5} and len(b.client.chat.completions.calls) == 1
    k1 = _cache_key("gpt-6-luna", "s", "u", "x", {"type": "object"}, 0.0, "low", 1024)
    k2 = _cache_key("gpt-6-luna", "s", "u", "x", {"type": "object"}, 0.0, "low", 8000)
    assert k1 != k2
