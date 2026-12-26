"""LLM backend helper tests (no network)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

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
                 "cached_input_tokens": 200_000, "cache_write_tokens": 0, "reasoning_tokens": 100_000}
    # 800k uncached input * $0.10 + 200k cached * $0.01 + 1M output * $0.50 = 0.08 + 0.002 + 0.50
    assert estimate_cost_usd("gpt-6-luna", u) == pytest.approx(0.582)
    # Batch API is 50% cheaper on all token rates
    assert estimate_cost_usd("gpt-6-luna", u, batch=True) == pytest.approx(0.291)
    assert estimate_cost_usd("unknown-model", u) is None
    assert estimate_cost_usd("unknown-model", u, batch=True) is None
    # cache writes are billed at 1.25x the input rate: 1M input (200k cached, 300k write, 500k regular)
    # + 1M output => 500k*0.10 + 200k*0.01 + 300k*0.10*1.25 + 1M*0.50 = 0.05+0.002+0.0375+0.5 = 0.5895
    w = _normalize_usage({
        "prompt_tokens": 1_000_000, "completion_tokens": 1_000_000, "total_tokens": 2_000_000,
        "prompt_tokens_details": {"cached_tokens": 200_000, "cache_write_tokens": 300_000},
    })
    assert w["cache_write_tokens"] == 300_000 and w["cached_input_tokens"] == 200_000
    assert estimate_cost_usd("gpt-6-luna", w) == pytest.approx(0.5895)
    assert estimate_cost_usd("gpt-6-luna", w, batch=True) == pytest.approx(0.29475)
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
    # the BETTER schema is edit-only; improved_text is reconstructed mechanically from edits
    assert "improved_text" not in IMPROVE_SCHEMA["properties"] and "edits" in IMPROVE_SCHEMA["required"]
    assert "skip" in PERTURB_SCHEMA["required"]
    assert llm.DEFAULT_MODEL == "gpt-6-luna"


# ---- mocked OpenAI client tests (no network) --------------------------------------------------

from types import SimpleNamespace  # noqa: E402

import httpx2 as httpx  # noqa: E402  (HTTP client vendored with openai 3.x)
import openai  # noqa: E402

from synth_mqm.llm import ChatResponse, JSONRequest, LLMAuthError, OpenAIBatchBackend, _cache_key, run_json_requests  # noqa: E402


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


def _api_error(cls, status, message, *, body=None):
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(status, request=req)
    return cls(message, response=resp, body=body)


def _mock_backend(tmp_path, responses, **kwargs):
    b = OpenAIJSONBackend(api_key="test-key", repo_root=tmp_path, **kwargs)
    b.client = _FakeClient(responses)
    return b


_LEGACY_REJECTION = ("Unsupported parameter: 'max_tokens' is not supported with this model. "
                     "Use 'max_completion_tokens' instead.")


@pytest.mark.parametrize("error", [
    pytest.param({
        "message": _LEGACY_REJECTION,
        "param": "max_tokens", "code": "unsupported_parameter",
    }, id="legacy-rejected"),
    pytest.param({"message": _LEGACY_REJECTION}, id="legacy-rejected-text"),
    pytest.param({
        "message": "Invalid value for 'max_completion_tokens': must be between 1 and 16384.",
        "param": "max_completion_tokens", "code": "integer_above_max_value",
    }, id="range"),
    pytest.param({
        "message": "The model only supports 8192 tokens; reduce reasoning or max_completion_tokens.",
        "code": "context_length_exceeded",
    }, id="context"),
    pytest.param({
        "message": "Unsupported parameter value: 'max_completion_tokens' must be between 1 and 16384.",
    }, id="unstructured-range"),
    pytest.param({
        "message": "Unknown parameter: 'max_completion_tokens'.",
        "param": "max_completion_tokens", "code": "invalid_value",
    }, id="structured-code-overrides-text"),
])
def test_token_limit_400_does_not_change_luna_style(tmp_path, error):
    err = _api_error(openai.BadRequestError, 400, error["message"], body=error if "code" in error else None)
    b = _mock_backend(tmp_path, [err, _resp('{"ok": true}')], model="luna")
    with pytest.raises(llm.LLMError) as exc:
        b.complete_json("bad", "SYS", "bad", schema_name="s", schema={})
    assert exc.value.__cause__ is err
    assert b.complete_json("good", "SYS", "good", schema_name="s", schema={}).parsed == {"ok": True}
    assert [c.get("max_completion_tokens") for c in b.client.chat.completions.calls] == [4096, 4096]
    assert all(c["reasoning_effort"] == "low" and "max_tokens" not in c for c in b.client.chat.completions.calls)


@pytest.mark.parametrize("body,message", [
    ({"param": "max_completion_tokens", "code": "unsupported_parameter"}, "Parameter unavailable."),
    (None, "Unsupported parameter: 'max_completion_tokens' is not supported with this model. "
           "Use 'max_tokens' instead."),
    ("Unknown parameter: 'max_completion_tokens'.", "Error code: 400"),
])
def test_sync_token_limit_legacy_fallback(tmp_path, body, message):
    err = _api_error(openai.BadRequestError, 400, message, body=body)
    b = _mock_backend(tmp_path, [err, _resp('{"ok": true}')], model="legacy-model", max_retries=1)
    out = b.complete_json("r", "SYS", "USER", schema_name="s", schema={}, max_output_tokens=123)
    assert out.parsed == {"ok": True} and out.attempts == 1
    first, second = b.client.chat.completions.calls
    assert first["max_completion_tokens"] == second["max_tokens"] == 123
    assert "max_tokens" not in first and "max_completion_tokens" not in second


def test_parallel_legacy_token_errors_apply_to_the_parameter_actually_sent(tmp_path):
    both_sent = Barrier(2, timeout=5)
    b = _mock_backend(tmp_path, [], model="legacy-model", max_retries=1)

    def create(**kwargs):
        if "max_completion_tokens" in kwargs:
            both_sent.wait()
            raise _api_error(openai.BadRequestError, 400, "Unknown parameter: 'max_completion_tokens'.")
        assert kwargs["max_tokens"] == 4096
        return _resp('{"ok": true}')

    b.client.chat.completions.create = create
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(b.complete_json, rid, "SYS", rid, schema_name="s", schema={}) for rid in ("a", "b")]
        assert [call.result().parsed for call in calls] == [{"ok": True}, {"ok": True}]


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


# ---- mocked Batch API tests (no network) ------------------------------------------------------

def _batch_ok(payload, *, prompt=1_000_000, completion=100_000, cached=0, reasoning=0, finish="stop", refusal=None):
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return 200, {
        "choices": [{"message": {"content": content, "refusal": refusal}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
                  "prompt_tokens_details": {"cached_tokens": cached},
                  "completion_tokens_details": {"reasoning_tokens": reasoning}},
    }


class _FakeBatchClient:
    """Minimal stand-in for client.files + client.batches (Batch API)."""

    def __init__(self, responder, *, polls_before_done=1, hold_in_progress=False):
        self.responder = responder
        self.polls_before_done = polls_before_done
        self.hold_in_progress = hold_in_progress
        self.uploads: dict[str, str] = {}
        self.outputs: dict[str, str] = {}
        self.inputs: list[list[dict]] = []
        self._batch_objs: dict[str, SimpleNamespace] = {}
        self._polls: dict[str, int] = {}
        self._n = 0
        self.files = SimpleNamespace(create=self._files_create, content=self._files_content)
        self.batches = SimpleNamespace(create=self._batches_create, retrieve=self._batches_retrieve)

    def _files_create(self, *, file, purpose):
        _name, data, _ctype = file
        self._n += 1
        fid = f"file_in_{self._n}"
        text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else str(data)
        self.uploads[fid] = text
        self.inputs.append([json.loads(line) for line in text.splitlines() if line.strip()])
        return SimpleNamespace(id=fid, purpose=purpose)

    def _files_content(self, fid, **_kw):
        return SimpleNamespace(text=self.outputs[fid], content=self.outputs[fid].encode("utf-8"))

    def _batches_create(self, *, input_file_id, endpoint, completion_window, **_kw):
        assert endpoint == "/v1/chat/completions" and completion_window == "24h"
        self._n += 1
        bid = f"batch_{self._n}"
        lines = [json.loads(line) for line in self.uploads[input_file_id].splitlines() if line.strip()]
        out_lines, err_lines = [], []
        for line in lines:
            cid, body = line["custom_id"], line["body"]
            res = self.responder(cid, body)
            if res is None:
                continue
            status, payload = res
            if status == 200:
                out_lines.append(json.dumps({"id": f"r_{cid}", "custom_id": cid,
                                             "response": {"status_code": 200, "body": payload}, "error": None}))
            elif status == "error_file":
                err_lines.append(json.dumps({"id": f"e_{cid}", "custom_id": cid, "error": payload}))
            else:
                out_lines.append(json.dumps({"id": f"r_{cid}", "custom_id": cid,
                                             "response": {"status_code": status, "body": payload}, "error": None}))
        out_fid = err_fid = None
        if out_lines:
            self._n += 1
            out_fid = f"file_out_{self._n}"
            self.outputs[out_fid] = "\n".join(out_lines) + "\n"
        if err_lines:
            self._n += 1
            err_fid = f"file_err_{self._n}"
            self.outputs[err_fid] = "\n".join(err_lines) + "\n"
        obj = SimpleNamespace(id=bid, status="in_progress", output_file_id=out_fid, error_file_id=err_fid,
                              input_file_id=input_file_id, errors=None,
                              request_counts=SimpleNamespace(total=len(lines), completed=0, failed=0))
        self._batch_objs[bid] = obj
        self._polls[bid] = 0
        return obj

    def _batches_retrieve(self, bid, **_kw):
        obj = self._batch_objs[bid]
        self._polls[bid] += 1
        if not self.hold_in_progress and self._polls[bid] >= self.polls_before_done:
            obj.status = "completed"
        return obj


def _batch_backend(tmp_path, responder, **kwargs):
    b = OpenAIBatchBackend(api_key="test-key", repo_root=tmp_path, poll_interval=0.0, **kwargs)
    b.client = _FakeBatchClient(responder)
    return b


def test_batch_backend_pricing_artifacts_and_cache(tmp_path):
    def responder(cid, body):
        if cid == "r1":
            return _batch_ok({"a": 1}, prompt=1_000_000, completion=100_000, cached=500_000, reasoning=20_000)
        return _batch_ok({"b": 2}, prompt=1000, completion=500)

    client = _FakeBatchClient(responder, polls_before_done=2)
    b = OpenAIBatchBackend(api_key="test-key", repo_root=tmp_path, cache_dir=tmp_path / "cache",
                           batch_dir=tmp_path / "batches", poll_interval=0.0, batch_timeout=60.0)
    b.client = client
    reqs = [
        JSONRequest("r1", "SYS", "USER1", "s1", {"type": "object"},
                    validator=lambda p: (p.get("a") == 1, ["bad a"])),
        JSONRequest("r2", "SYS", "USER2", "s2", {"type": "object"}),
    ]
    res = run_json_requests(b, reqs)
    r1 = res["r1"]
    assert isinstance(r1, ChatResponse) and r1.parsed == {"a": 1}
    assert r1.batch is True and r1.batch_id == b.batch_history[0]["batch_id"] and r1.provider == "openai-batch"
    assert r1.attempts == 1
    # batch cost = 50% of standard: (500k uncached*0.10 + 500k cached*0.01 + 100k out*0.50)/1e6 * 0.5
    assert r1.cost_usd == pytest.approx(0.0525)
    assert r1.usage["input_tokens"] == 1_000_000 and r1.usage["output_tokens"] == 100_000
    r2 = res["r2"]
    assert isinstance(r2, ChatResponse) and r2.cost_usd == pytest.approx((1000 * 0.10 + 500 * 0.50) / 1e6 * 0.5)
    # uploaded JSONL request bodies
    line1 = client.inputs[0][0]
    body1 = line1["body"]
    assert line1["custom_id"] == "r1" and line1["url"] == "/v1/chat/completions" and line1["method"] == "POST"
    assert body1["model"] == "gpt-6-luna" and body1["max_completion_tokens"] == 4096
    assert body1["reasoning_effort"] == "low" and "temperature" not in body1
    assert body1["response_format"]["type"] == "json_schema" and body1["response_format"]["json_schema"]["strict"] is True
    # batch history + saved artifacts (input/output JSONL under batch_dir)
    assert len(b.batch_history) == 1 and b.batch_history[0]["requests"] == 2
    assert b.batch_history[0]["status"] == "completed" and b.batch_history[0]["batch_id"] == r1.batch_id
    assert list((tmp_path / "batches").glob("*.input.jsonl"))
    assert (tmp_path / "batches" / f"{r1.batch_id}.output.jsonl").exists()
    # second run is served from the cache (no new batch, zero cost)
    res2 = run_json_requests(b, reqs)
    assert res2["r1"].cached is True and res2["r1"].cost_usd == 0.0 and res2["r1"].attempts == 0
    assert len(b.batch_history) == 1 and len(client.inputs) == 1
    # the batch backend refuses the synchronous interface
    with pytest.raises(LLMConfigError):
        b.complete_json("r1", "s", "u", schema_name="x", schema={})


def test_batch_backend_semantic_retries_and_rejected_usage(tmp_path):
    def responder(cid, body):
        if cid == "retry-me":
            user_text = body["messages"][1]["content"]
            if "failed validation" in user_text or "could not be parsed" in user_text:
                return _batch_ok({"ok": True}, prompt=1_000_000, completion=100_000)
            return _batch_ok({"ok": False}, prompt=1_000_000, completion=100_000)
        return _batch_ok({"ok": False}, prompt=1_000_000, completion=100_000)

    b = _batch_backend(tmp_path, responder, max_semantic_retries=1)
    reqs = [
        JSONRequest("retry-me", "SYS", "U1", "s", {"type": "object"}, validator=lambda p: (p.get("ok") is True, ["ok must be true"])),
        JSONRequest("always-bad", "SYS", "U2", "s", {"type": "object"}, validator=lambda p: (False, ["nope"])),
    ]
    res = run_json_requests(b, reqs)
    good = res["retry-me"]
    assert isinstance(good, ChatResponse) and good.attempts == 2
    per_attempt = (1_000_000 * 0.10 + 100_000 * 0.50) / 1e6 * 0.5
    assert good.cost_usd == pytest.approx(2 * per_attempt)
    assert len(b.batch_history) == 2  # initial round + semantic-retry round
    bad = res["always-bad"]
    assert isinstance(bad, LLMValidationError) and bad.attempts == 2
    assert bad.usage["input_tokens"] == 2_000_000 and bad.usage["output_tokens"] == 200_000
    assert bad.cost_usd == pytest.approx(2 * per_attempt)  # rejected calls keep their billed batch usage


def test_batch_backend_style_fallback_refusal_truncation_and_error_file(tmp_path):
    schema_modes = []

    def responder(cid, body):
        if cid == "style":
            schema_modes.append(body["response_format"]["type"])
            if body["response_format"]["type"] == "json_schema":
                return 400, {"error": {"message": "Invalid parameter: 'response_format' json_schema is not supported"}}
            assert "JSON Schema" in body["messages"][0]["content"]
            return _batch_ok({"a": 7}, prompt=100, completion=10)
        if cid == "refuse":
            return 200, {"choices": [{"message": {"content": "", "refusal": "Sorry, I can't help."}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 200, "completion_tokens": 20}}
        if cid == "long":
            return _batch_ok('{"a": 1', prompt=200, completion=1024, finish="length")
        if cid == "errfile":
            return "error_file", {"code": "invalid_request_error", "message": "bad prompt"}
        raise AssertionError(cid)

    b = _batch_backend(tmp_path, responder)
    reqs = [JSONRequest("style", "SYS", "U", "s", {"type": "object"}),
            JSONRequest("refuse", "SYS", "U", "s", {}),
            JSONRequest("long", "SYS", "U", "s", {})]
    res = run_json_requests(b, reqs)
    good = res["style"]
    assert isinstance(good, ChatResponse) and good.parsed == {"a": 7} and good.attempts == 1
    assert schema_modes == ["json_schema", "json_object"]
    assert len(b.batch_history) == 2
    refused, trunc = res["refuse"], res["long"]
    assert isinstance(refused, LLMValidationError) and "refused" in str(refused) and refused.cost_usd > 0
    assert refused.cost_usd == pytest.approx((200 * 0.10 + 20 * 0.50) / 1e6 * 0.5)
    assert isinstance(trunc, LLMValidationError) and "truncated" in str(trunc)
    assert trunc.usage["output_tokens"] == 1024
    assert trunc.cost_usd == pytest.approx((200 * 0.10 + 1024 * 0.50) / 1e6 * 0.5)
    # a non-retryable per-request error reported in the error file becomes a rejected outcome
    # (build continues; batch provenance is kept) instead of aborting the whole build
    b2 = _batch_backend(tmp_path, responder)
    res_err = run_json_requests(b2, [JSONRequest("errfile", "SYS", "U", "s", {})])
    err = res_err["errfile"]
    assert isinstance(err, LLMValidationError) and "failed" in str(err) and "bad prompt" in str(err)
    assert err.batch is True and err.batch_id == b2.batch_history[0]["batch_id"]
    assert str(err.problems).startswith("request_error")


def test_batch_backend_timeout_journal_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)

    def responder(cid, body):
        return _batch_ok({"a": 1}, prompt=1000, completion=200)

    client = _FakeBatchClient(responder, hold_in_progress=True)
    batch_dir = tmp_path / "batch"
    b1 = OpenAIBatchBackend(api_key="test-key", repo_root=tmp_path, batch_dir=batch_dir,
                            poll_interval=0.0, batch_timeout=0.0)
    b1.client = client
    reqs = [JSONRequest("r1", "SYS", "U", "s", {"type": "object"})]
    with pytest.raises(llm.LLMTransportError) as ei:
        run_json_requests(b1, reqs)
    msg = str(ei.value)
    assert "--batch-resume" in msg and "batch_" in msg
    assert b1.batch_history == []  # not completed yet
    # the batch id + request ids were journaled BEFORE waiting (timeout/crash safe)
    journal = [json.loads(line) for line in (batch_dir / "batch_journal.jsonl").read_text(encoding="utf-8").splitlines()]
    created = next(j for j in journal if j.get("custom_ids") == ["r1"] and j.get("requests") == 1)
    bid = created["batch_id"]
    assert created["custom_ids"] == ["r1"] and created["requests"] == 1
    assert bid in msg
    assert any(j.get("status") == "wait_failed" for j in journal)

    # resume by batch id: the batch has completed server-side; results are fetched without re-uploading
    client.hold_in_progress = False
    client._batch_objs[bid].status = "completed"
    b2 = OpenAIBatchBackend(api_key="test-key", repo_root=tmp_path, batch_dir=batch_dir,
                            poll_interval=0.0, batch_timeout=60.0, resume_batch_ids=[bid])
    b2.client = client
    res = run_json_requests(b2, reqs)
    r1 = res["r1"]
    assert isinstance(r1, ChatResponse) and r1.parsed == {"a": 1}
    assert r1.batch is True and r1.batch_id == bid
    assert b2._resumed_ids == [bid] and b2.batch_history[0]["resumed"] is True
    assert b2.batch_history[0]["status"] == "completed"
    assert len(client.inputs) == 1  # no new batch uploaded


def test_batch_backend_failed_status_and_partial_output(tmp_path):
    def responder(cid, body):
        if cid == "ok":
            return _batch_ok({"a": 1}, prompt=100, completion=10)
        return None  # no output line for this request

    client = _FakeBatchClient(responder)
    orig_create = client._batches_create

    def failing_create(*, input_file_id, endpoint, completion_window, **kw):
        obj = orig_create(input_file_id=input_file_id, endpoint=endpoint, completion_window=completion_window, **kw)
        obj.status = "failed"
        return obj

    client.batches.create = failing_create
    client.hold_in_progress = True  # keep the terminal "failed" status instead of flipping to completed
    b = OpenAIBatchBackend(api_key="test-key", repo_root=tmp_path, poll_interval=0.0)
    b.client = client
    res = run_json_requests(b, [JSONRequest("ok", "SYS", "U", "s", {"type": "object"}),
                                JSONRequest("missing", "SYS", "U", "s", {"type": "object"})])
    good, missing = res["ok"], res["missing"]
    assert isinstance(good, ChatResponse) and good.parsed == {"a": 1} and good.batch is True
    assert isinstance(missing, LLMValidationError) and "batch_status:failed" in str(missing.problems)
    assert missing.batch is True and missing.batch_id == good.batch_id
    assert b.batch_history[0]["status"] == "failed"


def test_batch_backend_transient_upload_and_poll_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)

    class _FlakyBatchClient(_FakeBatchClient):
        def __init__(self, responder):
            super().__init__(responder)
            self.upload_attempts = 0
            self.poll_attempts = 0
            self.fail_upload = 1
            self.fail_poll = 1

        def _files_create(self, *, file, purpose):
            self.upload_attempts += 1
            if self.fail_upload > 0:
                self.fail_upload -= 1
                raise _api_error(openai.RateLimitError, 429, "rate limited upload")
            return super()._files_create(file=file, purpose=purpose)

        def _batches_retrieve(self, bid, **kw):
            self.poll_attempts += 1
            if self.fail_poll > 0:
                self.fail_poll -= 1
                raise _api_error(openai.RateLimitError, 429, "rate limited poll")
            return super()._batches_retrieve(bid, **kw)

    client = _FlakyBatchClient(lambda cid, body: _batch_ok({"ok": True}, prompt=10, completion=5))
    b = OpenAIBatchBackend(api_key="test-key", repo_root=tmp_path, poll_interval=0.0, max_retries=3)
    b.client = client
    res = run_json_requests(b, [JSONRequest("r1", "SYS", "U", "s", {"type": "object"})])
    assert isinstance(res["r1"], ChatResponse)
    assert client.upload_attempts == 2 and client.poll_attempts == 2


def test_batch_backend_style_value_error_does_not_flip_style(tmp_path):
    def responder(cid, body):
        return 400, {"error": {"message": "Invalid value for 'temperature': must be between 0 and 2"}}

    b = _batch_backend(tmp_path, responder, max_semantic_retries=0)
    b._style["use_temperature"] = True
    res = run_json_requests(b, [JSONRequest("r1", "SYS", "U", "s", {"type": "object"})])
    err = res["r1"]
    assert isinstance(err, LLMValidationError) and "bad_request" in str(err.problems)
    assert b._style["use_temperature"] is True and b._style["schema_mode"] == "json_schema"


def test_batch_token_errors_retry_only_positive_legacy_rejections(tmp_path):
    errors = {
        "legacy-code": {"param": "max_completion_tokens", "code": "unsupported_parameter"},
        "legacy-text": {"message": "Unrecognized request argument supplied: max_completion_tokens"},
        "wrong-param": {
            "param": "max_tokens", "code": "unsupported_parameter",
            "message": _LEGACY_REJECTION,
        },
        "range": {"message": "Invalid parameter: 'max_completion_tokens' must be between 1 and 16384."},
        "context": {"message": "The model only supports 8192 tokens; reduce max_completion_tokens.",
                    "code": "context_length_exceeded"},
    }

    def responder(cid, body):
        if cid.startswith("legacy-") and "max_tokens" in body:
            assert body["max_tokens"] == 123 and "max_completion_tokens" not in body
            return _batch_ok({"ok": True})
        assert body["max_completion_tokens"] == 123 and "max_tokens" not in body
        return 400, {"error": errors[cid]}

    b = _batch_backend(tmp_path, responder, model="legacy-model")
    out = run_json_requests(b, [JSONRequest(cid, "SYS", cid, "s", {}, max_output_tokens=123) for cid in errors])
    for cid in ("legacy-code", "legacy-text"):
        assert isinstance(out[cid], ChatResponse) and out[cid].parsed == {"ok": True} and out[cid].attempts == 1
    for cid in ("wrong-param", "range", "context"):
        assert isinstance(out[cid], LLMValidationError) and errors[cid]["message"] in str(out[cid])
    assert len(b.client.inputs) == 2
    assert {line["custom_id"] for line in b.client.inputs[1]} == {"legacy-code", "legacy-text"}
