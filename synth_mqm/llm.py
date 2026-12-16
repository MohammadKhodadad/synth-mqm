"""LLM backends for synth-mqm.

Two interchangeable backends implement `complete_json(...)`:
* `OpenAIJSONBackend` — calls OpenAI Chat Completions with a low-cost model (default `gpt-6-luna`),
  preferring Structured Outputs (`response_format` json_schema, strict), with prompt caching, usage
  accounting, retries with exponential backoff and semantic validation retries.
* `ReplayBackend` — offline/deterministic backend keyed by `request_id`, used by tests and for
  reproducing runs without API cost. Unknown request ids raise `LLMConfigError`.

Secrets are read from `.env` (repo root or its parent) or the environment and are never logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "gpt-6-luna"
MODEL_ALIASES = {"luna": "gpt-6-luna", "gpt6-luna": "gpt-6-luna"}

# USD per 1M tokens (Standard tier, https://developers.openai.com/api/docs/pricing, checked 2026-12-16)
MODEL_PRICES_PER_MTOK: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
}

Validator = Callable[[dict[str, Any]], tuple[bool, Any]]
# Validator signature: (parsed_json) -> (ok, info)  where info is None or a list/dict of problems.
# Backends call `validator(parsed)` after JSON parsing; when ok is False they append the returned
# problems to the prompt and retry (up to `max_semantic_retries`).


class LLMError(RuntimeError):
    """Base error for LLM failures."""


class LLMConfigError(LLMError):
    """Missing key / unknown model / missing replay entry — not retryable."""


class LLMAuthError(LLMError):
    """Authentication/permission failure (invalid or expired key) — not retryable."""


class LLMTransportError(LLMError):
    """Network / rate-limit / server error after retries."""


class LLMValidationError(LLMError):
    """Model output failed JSON parsing or semantic validation after retries.

    Carries the token usage / cost / attempt count of the failed call(s) so billed tokens are
    still accounted for in `usage.json` even when a response is rejected, refused or truncated.
    """

    def __init__(self, message: str, problems: Any = None, *, usage: dict[str, int] | None = None,
                 cost_usd: float | None = None, attempts: int = 0):
        super().__init__(message)
        self.problems = problems
        self.usage = usage
        self.cost_usd = cost_usd
        self.attempts = attempts


@dataclass
class ChatResponse:
    request_id: str
    text: str
    parsed: dict[str, Any]
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float | None = None
    cached: bool = False
    attempts: int = 1
    latency_sec: float = 0.0
    provider: str = "openai"


def resolve_model_name(model: str | None) -> str:
    if not model:
        return DEFAULT_MODEL
    m = model.strip()
    return MODEL_ALIASES.get(m.lower(), m)


def load_env(repo_root: Path | None = None) -> None:
    """Load .env from the repo root (and parent) without overriding existing environment variables."""
    try:
        from dotenv import load_dotenv
    except Exception:  # pragma: no cover - dotenv is a declared dependency
        return
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    for candidate in (root / ".env", root.parent / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


def _extract_json(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty model output")
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t).strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(t[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("could not parse a JSON object from model output")


def _problems_text(problems: Any) -> str:
    if problems is None:
        return ""
    if isinstance(problems, str):
        return problems
    if isinstance(problems, (list, tuple)):
        return "; ".join(str(p) for p in problems)
    if isinstance(problems, dict):
        return "; ".join(f"{k}: {v}" for k, v in problems.items())
    return str(problems)


def _normalize_usage(raw: Any) -> dict[str, int]:
    """Normalise OpenAI usage objects across chat.completions / responses shapes."""
    if raw is None:
        return {}
    d: dict[str, Any] = {}
    if isinstance(raw, dict):
        d = raw
    else:
        for attr in ("model_dump", "to_dict", "dict"):
            fn = getattr(raw, attr, None)
            if callable(fn):
                try:
                    d = fn()
                    break
                except Exception:
                    pass
        if not d:
            d = {k: getattr(raw, k) for k in ("prompt_tokens", "completion_tokens", "total_tokens",
                                               "input_tokens", "output_tokens") if hasattr(raw, k)}
    inp = d.get("prompt_tokens", d.get("input_tokens", 0)) or 0
    out = d.get("completion_tokens", d.get("output_tokens", 0)) or 0
    total = d.get("total_tokens", inp + out) or (inp + out)
    cached = 0
    details = d.get("prompt_tokens_details") or d.get("input_tokens_details") or {}
    if isinstance(details, dict):
        cached = details.get("cached_tokens", 0) or 0
    elif details is not None:
        cached = getattr(details, "cached_tokens", 0) or 0
    reasoning = 0
    cdetails = d.get("completion_tokens_details") or d.get("output_tokens_details") or {}
    if isinstance(cdetails, dict):
        reasoning = cdetails.get("reasoning_tokens", 0) or 0
    elif cdetails is not None:
        reasoning = getattr(cdetails, "reasoning_tokens", 0) or 0
    return {"input_tokens": int(inp), "output_tokens": int(out), "total_tokens": int(total),
            "cached_input_tokens": int(cached), "reasoning_tokens": int(reasoning)}


def estimate_cost_usd(model: str, usage: dict[str, int]) -> float | None:
    price = MODEL_PRICES_PER_MTOK.get(model)
    if not price or not usage:
        return None
    inp = usage.get("input_tokens", 0)
    cached = min(usage.get("cached_input_tokens", 0), inp)
    out = usage.get("output_tokens", 0)
    cost = (inp - cached) * price["input"] / 1e6 + cached * price["cached_input"] / 1e6 + out * price["output"] / 1e6
    return round(cost, 8)


def _cache_key(model: str, system: str, user: str, schema_name: str, schema: dict[str, Any],
               temperature: float, reasoning_effort: str | None, max_output_tokens: int | None = None) -> str:
    payload = json.dumps(
        {"v": 2, "model": model, "system": system, "user": user, "schema_name": schema_name,
         "schema": schema, "temperature": temperature, "reasoning_effort": reasoning_effort,
         "max_output_tokens": max_output_tokens},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class OpenAIJSONBackend:
    """OpenAI Chat Completions backend with Structured Outputs, caching and retries."""

    name = "openai"

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_dir: Path | None = None,
        repo_root: Path | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = "low",
        max_output_tokens: int = 4096,
        max_retries: int = 4,
        max_semantic_retries: int = 2,
        timeout: float = 240.0,
    ):
        load_env(repo_root)
        self.model = resolve_model_name(model)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
        if not self.api_key:
            raise LLMConfigError("OPENAI_API_KEY is not set (put it in .env at the repo root or the environment)")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.max_semantic_retries = max_semantic_retries
        self.timeout = timeout
        # Adaptive request style, learned once if the API rejects a parameter (e.g. reasoning_effort).
        # gpt-6-luna only accepts temperature/top_p/logprobs with reasoning_effort="none"; we omit
        # temperature whenever reasoning is enabled and fall back if a model rejects a parameter.
        self._style = {
            "schema_mode": "json_schema",
            "max_param": "max_completion_tokens",
            "use_reasoning": reasoning_effort is not None,
            "use_temperature": (reasoning_effort in (None, "none")),
        }
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover
            raise LLMConfigError(f"openai package is not available: {exc}") from exc
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout, max_retries=0)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- cache helpers -------------------------------------------------------------------------
    def _read_cache(self, key: str) -> dict[str, Any] | None:
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{key}.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_cache(self, key: str, data: dict[str, Any]) -> None:
        if not self.cache_dir:
            return
        p = self.cache_dir / f"{key}.json"
        # Unique temp file per write so concurrent processes cannot clobber each other's .tmp
        tmp = p.with_name(f"{key}.{os.getpid()}.{random.randrange(1 << 48):012x}.tmp")
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(p)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    # -- one API call ---------------------------------------------------------------------------
    def _chat_once(self, system: str, user: str, schema_name: str, schema: dict[str, Any],
                   max_output_tokens: int | None = None) -> tuple[str, dict[str, int], int]:
        """Single chat completion with transport retries and parameter-style fallbacks.
        Returns (content, usage, attempts)."""
        max_tokens = max_output_tokens or self.max_output_tokens
        try:
            import openai
        except Exception as exc:  # pragma: no cover
            raise LLMConfigError(f"openai package unavailable: {exc}") from exc

        attempts = 0
        last_err: Exception | None = None
        style_error: Exception | None = None
        while attempts < self.max_retries:
            attempts += 1
            # NOTE: in json_object fallback mode the schema has to be embedded in the system prompt
            # sent on THIS request (Structured Outputs json_schema enforces it server-side instead).
            schema_text = ""
            if self._style["schema_mode"] != "json_schema":
                schema_text = ("\n\nReturn ONLY a JSON object matching this JSON Schema (no markdown):\n"
                               + json.dumps(schema, ensure_ascii=False))
            messages = [{"role": "system", "content": system + schema_text}, {"role": "user", "content": user}]
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                self._style["max_param"]: max_tokens,
            }
            if self._style.get("use_temperature", True):
                kwargs["temperature"] = self.temperature
            if self._style["use_reasoning"] and self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            if self._style["schema_mode"] == "json_schema":
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "strict": True, "schema": schema},
                }
            else:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self.client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                content = getattr(choice.message, "content", None) or ""
                refusal = getattr(choice.message, "refusal", None)
                finish_reason = getattr(choice, "finish_reason", None)
                usage = _normalize_usage(getattr(resp, "usage", None))
                if refusal and not content:
                    raise LLMValidationError(
                        f"model refused the request: {str(refusal)[:200]}", problems=f"refusal: {str(refusal)[:300]}",
                        usage=usage, cost_usd=estimate_cost_usd(self.model, usage), attempts=attempts,
                    )
                if finish_reason == "length":
                    raise LLMValidationError(
                        "model output was truncated (finish_reason=length); increase max_output_tokens or shorten the request",
                        problems="truncated (finish_reason=length)",
                        usage=usage, cost_usd=estimate_cost_usd(self.model, usage), attempts=attempts,
                    )
                return content, usage, attempts
            except LLMError:
                raise
            except openai.AuthenticationError as exc:
                raise LLMAuthError(f"OpenAI authentication failed for model {self.model!r}: {exc}") from exc
            except openai.PermissionDeniedError as exc:
                raise LLMAuthError(f"OpenAI permission denied for model {self.model!r}: {exc}") from exc
            except openai.NotFoundError as exc:
                raise LLMConfigError(f"Model {self.model!r} not found or not accessible: {exc}") from exc
            except openai.BadRequestError as exc:
                msg = str(exc)
                low = msg.lower()
                if "reasoning" in low and self._style["use_reasoning"]:
                    self._style["use_reasoning"] = False
                    style_error = exc
                    attempts = max(0, attempts - 1)
                    continue
                if ("response_format" in low or "json_schema" in low or "schema" in low) and self._style["schema_mode"] == "json_schema":
                    self._style["schema_mode"] = "json_object"
                    style_error = exc
                    attempts = max(0, attempts - 1)
                    continue
                if ("max_completion_tokens" in low or "max_tokens" in low) and self._style["max_param"] == "max_completion_tokens":
                    self._style["max_param"] = "max_tokens"
                    style_error = exc
                    attempts = max(0, attempts - 1)
                    continue
                if ("temperature" in low or "top_p" in low) and self._style.get("use_temperature", True):
                    self._style["use_temperature"] = False  # some models only accept temperature with reasoning none
                    style_error = exc
                    attempts = max(0, attempts - 1)
                    continue
                raise LLMError(f"OpenAI bad request for model {self.model!r}: {msg}") from exc
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as exc:
                last_err = exc
            except openai.APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status in (408, 409, 429, 500, 502, 503, 504):
                    last_err = exc
                else:
                    raise LLMError(f"OpenAI API error ({status}) for model {self.model!r}: {exc}") from exc
            except Exception as exc:  # noqa: BLE001
                if style_error is not None:
                    raise LLMError(f"OpenAI request failed after style fallback: {exc}") from exc
                last_err = exc
            if attempts < self.max_retries:
                time.sleep(min(30.0, (2 ** (attempts - 1)) + random.uniform(0, 0.5)))
        raise LLMTransportError(
            f"OpenAI request failed for model {self.model!r} after {attempts} attempts: {last_err or style_error}"
        )

    # -- public API -----------------------------------------------------------------------------
    def complete_json(
        self,
        request_id: str,
        system: str,
        user: str,
        *,
        schema_name: str,
        schema: dict[str, Any],
        validator: Validator | None = None,
        max_semantic_retries: int | None = None,
        max_output_tokens: int | None = None,
    ) -> ChatResponse:
        """Request a JSON object; verify with `validator(parsed) -> (ok, problems)` and retry with
        feedback on semantic failures. Successful results are cached by request content."""
        sem_retries = self.max_semantic_retries if max_semantic_retries is None else max_semantic_retries
        effective_max_output = max_output_tokens or self.max_output_tokens
        key = _cache_key(self.model, system, user, schema_name, schema, self.temperature, self.reasoning_effort,
                         effective_max_output)
        cached_entry = self._read_cache(key)
        if cached_entry is not None:
            parsed = cached_entry.get("parsed")
            if isinstance(parsed, dict):
                ok = True
                if validator is not None:
                    try:
                        ok, _ = validator(parsed)
                    except Exception:
                        ok = False
                if ok:
                    return ChatResponse(
                        request_id=request_id,
                        text=cached_entry.get("text") or json.dumps(parsed, ensure_ascii=False),
                        parsed=parsed,
                        model=self.model,
                        usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0, "reasoning_tokens": 0},
                        cost_usd=0.0,
                        cached=True,
                        attempts=0,
                        latency_sec=0.0,
                        provider=self.name,
                    )

        total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0, "reasoning_tokens": 0}
        total_attempts = 0
        t0 = time.time()
        feedback = ""
        problems: Any = None
        user_current = user
        for _ in range(sem_retries + 1):
            try:
                content, usage, attempts = self._chat_once(system, user_current, schema_name, schema, max_output_tokens=max_output_tokens)
            except LLMValidationError as exc:
                # Refusal / truncation: bill and report the tokens spent, then abort (not retryable).
                total_attempts += exc.attempts
                if exc.usage:
                    for k in total_usage:
                        total_usage[k] += int(exc.usage.get(k, 0))
                raise LLMValidationError(
                    str(exc), problems=exc.problems, usage=total_usage,
                    cost_usd=estimate_cost_usd(self.model, total_usage), attempts=total_attempts,
                ) from exc
            total_attempts += attempts
            for k in total_usage:
                total_usage[k] += int(usage.get(k, 0))
            try:
                parsed = _extract_json(content)
            except Exception as exc:
                problems = f"invalid JSON: {exc}"
                feedback = (
                    f"\n\nYour previous response could not be parsed as a JSON object ({exc}). "
                    "Return ONLY one valid JSON object matching the required schema."
                )
                user_current = user + feedback
                continue
            if validator is not None:
                try:
                    ok, info = validator(parsed)
                except Exception as exc:  # validator crashed
                    ok, info = False, f"validator raised {type(exc).__name__}: {exc}"
                if not ok:
                    problems = info
                    feedback = (
                        "\n\nYour previous JSON response failed validation: "
                        f"{_problems_text(info)}. Fix these issues and return a corrected JSON object only."
                    )
                    user_current = user + feedback
                    continue
            cost = estimate_cost_usd(self.model, total_usage)
            text_final = json.dumps(parsed, ensure_ascii=False)
            self._write_cache(key, {"parsed": parsed, "text": text_final, "request_id": request_id,
                                    "model": self.model, "schema_name": schema_name})
            return ChatResponse(
                request_id=request_id,
                text=text_final,
                parsed=parsed,
                model=self.model,
                usage=total_usage,
                cost_usd=cost,
                cached=False,
                attempts=total_attempts,
                latency_sec=round(time.time() - t0, 3),
                provider=self.name,
            )
        raise LLMValidationError(
            f"model output failed validation for request {request_id!r} after {sem_retries + 1} attempt(s): "
            f"{_problems_text(problems)}",
            problems=problems, usage=total_usage,
            cost_usd=estimate_cost_usd(self.model, total_usage), attempts=total_attempts,
        )


class ReplayBackend:
    """Offline backend: returns pre-recorded responses keyed by request_id.

    Response dicts can be either a raw payload (e.g. {"edited_sentence": ..., "note": ...}) or a
    wrapper {"response": {...}} / {"parsed": {...}}. A `provider`/`model` label can be attached per
    response (e.g. to record that results came from a subagent fallback) via keys "_provider"/"_model".
    """

    name = "replay"

    def __init__(self, responses: dict[str, Any], *, source: str | None = None, model: str = "replay",
                 default_provider: str = "replay"):
        self.responses = responses
        self.source = source
        self.model = model
        self.default_provider = default_provider

    @classmethod
    def from_file(cls, path: Path, *, model: str = "replay", default_provider: str = "replay") -> ReplayBackend:
        data: dict[str, Any] = {}
        p = Path(path)
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rid = obj.get("request_id") or obj.get("task_id")
                if not rid:
                    raise LLMConfigError(f"Replay entry without request_id/task_id in {p}")
                data[str(rid)] = obj
        else:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "responses" in raw and isinstance(raw["responses"], (dict, list)):
                raw = raw["responses"]
            if isinstance(raw, list):
                for obj in raw:
                    rid = obj.get("request_id") or obj.get("task_id")
                    if not rid:
                        raise LLMConfigError(f"Replay entry without request_id/task_id in {p}")
                    data[str(rid)] = obj
            elif isinstance(raw, dict):
                data = {str(k): v for k, v in raw.items()}
            else:
                raise LLMConfigError(f"Unsupported replay file format: {p}")
        return cls(data, source=str(p), model=model, default_provider=default_provider)

    @staticmethod
    def _unwrap(entry: Any) -> dict[str, Any]:
        if not isinstance(entry, dict):
            raise LLMConfigError("Replay response must be a JSON object")
        if "response" in entry and isinstance(entry["response"], dict) and "edited_sentence" not in entry and "improved_text" not in entry:
            inner = dict(entry["response"])
            for k in ("_provider", "_model", "request_id", "task_id"):
                if k in entry and k not in inner:
                    inner[k] = entry[k]
            return inner
        if "parsed" in entry and isinstance(entry["parsed"], dict) and not ({"edited_sentence", "skip", "improved_text"} & set(entry)):
            inner = dict(entry["parsed"])
            for k in ("_provider", "_model", "request_id", "task_id"):
                if k in entry and k not in inner:
                    inner[k] = entry[k]
            return inner
        return entry

    def complete_json(
        self,
        request_id: str,
        system: str,
        user: str,
        *,
        schema_name: str,
        schema: dict[str, Any],
        validator: Validator | None = None,
        max_semantic_retries: int | None = None,
        max_output_tokens: int | None = None,
    ) -> ChatResponse:
        if request_id not in self.responses:
            raise LLMConfigError(
                f"ReplayBackend has no response for request_id {request_id!r} "
                f"(source={self.source or 'in-memory'}). Add it to the replay file or run with the OpenAI backend."
            )
        raw = self._unwrap(self.responses[request_id])
        provider = str(raw.get("_provider") or self.default_provider)
        model = str(raw.get("_model") or self.model)
        # Keep only response keys visible to validators (drop _provider/_model/request_id/task_id wrappers)
        parsed = {k: v for k, v in raw.items() if k not in ("_provider", "_model", "request_id", "task_id")}
        if validator is not None:
            try:
                ok, info = validator(parsed)
            except Exception as exc:
                ok, info = False, f"validator raised {type(exc).__name__}: {exc}"
            if not ok:
                raise LLMValidationError(
                    f"replay response for {request_id!r} failed validation: {_problems_text(info)}", problems=info
                )
        return ChatResponse(
            request_id=request_id,
            text=json.dumps(parsed, ensure_ascii=False),
            parsed=parsed,
            model=model,
            usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0, "reasoning_tokens": 0},
            cost_usd=0.0,
            cached=False,
            attempts=1,
            latency_sec=0.0,
            provider=provider,
        )
