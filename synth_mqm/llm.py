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

_MODERN_TOKEN_PARAM = "max_completion_tokens"
_LEGACY_TOKEN_PARAM = "max_tokens"
_UNSUPPORTED_PARAM_CODES = ("unsupported_parameter", "unknown_parameter", "unrecognized_parameter")
_UNSUPPORTED_MODERN_TOKEN_MESSAGE = re.compile(
    r"""(?:
        (?:unsupported|unknown)\s+parameter\s*:?\s*['"`]?max_completion_tokens['"`]?
        |unrecognized\s+request\s+argument\s+supplied:\s*['"`]?max_completion_tokens['"`]?
        |(?:(?:unsupported|invalid)\s+parameter:\s*)?['"`]?max_completion_tokens['"`]?
            \s+is\s+not\s+supported(?:\s+(?:with|by|for)\s+this\s+model)?
        |this\s+model\s+does\s+not\s+support\s+['"`]?max_completion_tokens['"`]?
    )\.?(?:\s+use\s+['"`]?max_tokens['"`]?\s+instead\.?)?""",
    re.IGNORECASE | re.VERBOSE,
)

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
                 cost_usd: float | None = None, attempts: int = 0, response_text: str | None = None,
                 batch: bool = False, batch_id: str | None = None):
        super().__init__(message)
        self.problems = problems
        self.usage = usage
        self.cost_usd = cost_usd
        self.attempts = attempts
        # Raw last model output (debugging/audit; logged as response_excerpt in failures.jsonl)
        self.response_text = response_text
        # Batch API provenance for rejected/refused/truncated/errored batch calls
        self.batch = batch
        self.batch_id = batch_id


class LLMBudgetExceeded(LLMError):
    """A budget guard refused to start a live LLM call before exceeding the configured cap.

    Raised before any API request is sent, so it never represents a billed call; callers should
    stop gracefully, persist partial progress and report the shortfall.
    """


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
    batch: bool = False
    batch_id: str | None = None


@dataclass
class JSONRequest:
    """One validated JSON completion request (used by both single-call and batch backends)."""

    request_id: str
    system: str
    user: str
    schema_name: str
    schema: dict[str, Any]
    validator: Validator | None = None
    max_output_tokens: int | None = None


def _zero_usage() -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0,
            "cache_write_tokens": 0, "reasoning_tokens": 0}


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
    cache_write = 0
    details = d.get("prompt_tokens_details") or d.get("input_tokens_details") or {}
    if isinstance(details, dict):
        cached = details.get("cached_tokens", 0) or 0
        cache_write = details.get("cache_write_tokens", 0) or 0
    elif details is not None:
        cached = getattr(details, "cached_tokens", 0) or 0
        cache_write = getattr(details, "cache_write_tokens", 0) or 0
    reasoning = 0
    cdetails = d.get("completion_tokens_details") or d.get("output_tokens_details") or {}
    if isinstance(cdetails, dict):
        reasoning = cdetails.get("reasoning_tokens", 0) or 0
    elif cdetails is not None:
        reasoning = getattr(cdetails, "reasoning_tokens", 0) or 0
    return {"input_tokens": int(inp), "output_tokens": int(out), "total_tokens": int(total),
            "cached_input_tokens": int(cached), "cache_write_tokens": int(cache_write),
            "reasoning_tokens": int(reasoning)}


# Batch API applies a 50% discount to all token rates (input, cached input, cache writes and output).
BATCH_DISCOUNT = 0.5
# Prompt-cache writes are billed at 1.25x the standard input rate (research/06).
CACHE_WRITE_MULTIPLIER = 1.25


def estimate_cost_usd(model: str, usage: dict[str, int], *, batch: bool = False) -> float | None:
    price = MODEL_PRICES_PER_MTOK.get(model)
    if not price or not usage:
        return None
    inp = usage.get("input_tokens", 0)
    cached = min(usage.get("cached_input_tokens", 0), inp)
    write = min(usage.get("cache_write_tokens", 0), max(0, inp - cached))
    regular = max(0, inp - cached - write)
    out = usage.get("output_tokens", 0)
    cost = (
        regular * price["input"]
        + cached * price["cached_input"]
        + write * price["input"] * CACHE_WRITE_MULTIPLIER
        + out * price["output"]
    ) / 1e6
    if batch:
        cost *= BATCH_DISCOUNT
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
            "max_param": _MODERN_TOKEN_PARAM,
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
    def _maybe_adapt_token_limit(self, sent_param: str | None, body: Any, msg: str) -> bool | None:
        """Return whether to retry a token/context 400, or None for an unrelated error."""
        error = body if isinstance(body, dict) else {}
        if isinstance(error.get("error"), dict):
            error = error["error"]
        param, code = error.get("param"), error.get("code")
        detail = error.get("message")
        if not isinstance(detail, str) or not detail:
            detail = body if isinstance(body, str) else msg
        if code == "context_length_exceeded":
            return False
        if param not in (_MODERN_TOKEN_PARAM, _LEGACY_TOKEN_PARAM):
            if param or not re.search(r"\b(?:max_completion_tokens|max_tokens)\b", detail, re.IGNORECASE):
                return None
        if sent_param == _LEGACY_TOKEN_PARAM or param == _LEGACY_TOKEN_PARAM:
            return False
        if code in _UNSUPPORTED_PARAM_CODES and param == _MODERN_TOKEN_PARAM:
            unsupported = True
        elif not code or code == "invalid_request_error" or code in _UNSUPPORTED_PARAM_CODES:
            unsupported = bool(_UNSUPPORTED_MODERN_TOKEN_MESSAGE.fullmatch(detail.strip()))
        else:
            unsupported = False
        if unsupported:
            # This is a one-way transition; another in-flight modern request may have learned it already.
            self._style["max_param"] = _LEGACY_TOKEN_PARAM
        return unsupported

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
            sent_max_param = self._style["max_param"]
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                sent_max_param: max_tokens,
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
                        response_text=f"[refusal] {refusal}",
                    )
                if finish_reason == "length":
                    raise LLMValidationError(
                        "model output was truncated (finish_reason=length); increase max_output_tokens or shorten the request",
                        problems="truncated (finish_reason=length)",
                        usage=usage, cost_usd=estimate_cost_usd(self.model, usage), attempts=attempts,
                        response_text=(content or "")[:8000],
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
                token_retry = self._maybe_adapt_token_limit(sent_max_param, exc.body, exc.message)
                if token_retry is True:
                    style_error = exc
                    attempts = max(0, attempts - 1)
                    continue
                if token_retry is False:
                    raise LLMError(f"OpenAI bad request for model {self.model!r}: {msg}") from exc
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
                        usage=_zero_usage(),
                        cost_usd=0.0,
                        cached=True,
                        attempts=0,
                        latency_sec=0.0,
                        provider=self.name,
                    )

        total_usage = _zero_usage()
        total_attempts = 0
        t0 = time.time()
        feedback = ""
        problems: Any = None
        user_current = user
        last_content: str | None = None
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
                    response_text=exc.response_text,
                ) from exc
            total_attempts += attempts
            last_content = content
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
            response_text=(last_content or "")[:8000],
        )


def _error_message(body: Any) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)[:400]
        if err:
            return str(err)[:400]
        return json.dumps(body, ensure_ascii=False)[:400]
    return str(body)[:400]


class OpenAIBatchBackend(OpenAIJSONBackend):
    """OpenAI **Batch API** backend (50% cheaper, separate queue, 24h completion window).

    Requests are collected per pipeline stage, uploaded as JSONL files of Chat Completions
    requests (`custom_id` = request_id), polled until completion, and the output/error files are
    parsed with the same validation, semantic-retry, style-fallback and caching rules as the
    synchronous backend. Batch ids, request ids, input/output artifacts and a resumable journal are
    persisted under `batch_dir` before/while polling, and usage is billed at the 50%-discounted
    batch rates. Per-request failures become logged rejected outcomes instead of aborting the
    build; a batch that times out can be resumed by id (`resume_batch_ids` / `--batch-resume`).
    """

    name = "openai-batch"
    MAX_REQUESTS_PER_BATCH = 50_000
    MAX_BATCH_FILE_BYTES = 200 * 1024 * 1024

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
        batch_dir: Path | None = None,
        poll_interval: float = 10.0,
        batch_timeout: float = 86400.0,
        resume_batch_ids: list[str] | None = None,
    ):
        super().__init__(
            model=model, api_key=api_key, base_url=base_url, cache_dir=cache_dir, repo_root=repo_root,
            temperature=temperature, reasoning_effort=reasoning_effort, max_output_tokens=max_output_tokens,
            max_retries=max_retries, max_semantic_retries=max_semantic_retries, timeout=timeout,
        )
        self.batch_dir = Path(batch_dir) if batch_dir else None
        self.poll_interval = poll_interval
        self.batch_timeout = batch_timeout
        self.resume_batch_ids: list[str] = list(resume_batch_ids or [])
        self.batch_history: list[dict[str, Any]] = []
        self._resumed_ids: list[str] = []

    def complete_json(self, *args: Any, **kwargs: Any) -> ChatResponse:  # type: ignore[override]
        raise LLMConfigError("OpenAIBatchBackend executes requests only via run_json_requests(backend, requests)")

    # -- journal / artifacts ---------------------------------------------------------------------
    def _journal_update(self, rec: dict[str, Any]) -> None:
        if not self.batch_dir:
            return
        try:
            self.batch_dir.mkdir(parents=True, exist_ok=True)
            with (self.batch_dir / "batch_journal.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # pragma: no cover - journal logging must never break a run
            pass

    def _journal_get(self, batch_id: str) -> dict[str, Any] | None:
        if not self.batch_dir:
            return None
        p = self.batch_dir / "batch_journal.jsonl"
        if not p.exists():
            return None
        merged: dict[str, Any] = {}
        found = False
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("batch_id") == batch_id:
                    merged.update(obj)
                    found = True
        except Exception:
            return None
        return merged if found else None

    def _save_batch_artifact(self, name: str, text: str) -> None:
        if not self.batch_dir:
            return
        try:
            self.batch_dir.mkdir(parents=True, exist_ok=True)
            (self.batch_dir / name).write_text(text, encoding="utf-8")
        except Exception:  # pragma: no cover - artifact logging must never break a run
            pass

    @staticmethod
    def _read_content(obj: Any) -> str:
        text = getattr(obj, "text", None)
        if isinstance(text, str):
            return text
        content = getattr(obj, "content", None)
        if isinstance(content, (bytes, bytearray)):
            return bytes(content).decode("utf-8")
        read = getattr(obj, "read", None)
        if callable(read):
            data = read()
            return data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else str(data)
        return str(text or "")

    # -- error mapping / retries -----------------------------------------------------------------
    def _raise_mapped(self, label: str, exc: Exception) -> None:
        import openai
        if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
            raise LLMAuthError(f"OpenAI authentication/permission failed for model {self.model!r} ({label}): {exc}") from exc
        if isinstance(exc, openai.NotFoundError):
            raise LLMConfigError(f"Model {self.model!r} not found or not accessible ({label}): {exc}") from exc
        if isinstance(exc, openai.BadRequestError):
            raise LLMError(f"OpenAI bad request for model {self.model!r} ({label}): {exc}") from exc
        status = getattr(exc, "status_code", None)
        raise LLMError(f"OpenAI API error ({status}) for model {self.model!r} ({label}): {exc}") from exc

    def _call_with_retries(self, label: str, fn: Any) -> Any:
        """Call an OpenAI SDK batch operation with retries/backoff for transient failures."""
        import openai
        transient_types = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)
        last: Exception | None = None
        attempts = max(1, int(self.max_retries))
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError, openai.BadRequestError):
                raise
            except transient_types as exc:
                last = exc
            except openai.APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status in (408, 409, 429, 500, 502, 503, 504):
                    last = exc
                else:
                    raise
            if attempt < attempts:
                time.sleep(min(30.0, (2 ** (attempt - 1)) + random.uniform(0, 0.5)))
        raise LLMTransportError(f"{label} failed after {attempts} attempts: {last}")

    def _download_file(self, file_id: str) -> str:
        import openai
        try:
            return self._call_with_retries(
                f"download file {file_id}", lambda: self._read_content(self.client.files.content(file_id))
            )
        except openai.OpenAIError as exc:
            self._raise_mapped(f"download file {file_id}", exc)
            raise  # pragma: no cover

    # -- style / request body --------------------------------------------------------------------
    def _maybe_adapt_style(self, msg: str, body: Any, sent_max_param: str | None) -> bool:
        """Mirror the synchronous backend's parameter-style fallbacks after a 400 error.

        Matching is deliberately narrow (unsupported / not supported / invalid parameter ...) so a
        value error such as "temperature must be between 0 and 2" does not flip the request style.
        """
        token_retry = self._maybe_adapt_token_limit(sent_max_param, body, msg)
        if token_retry is not None:
            return token_retry
        low = msg.lower()
        hints = ("unsupported", "not supported", "does not support", "not allowed", "unrecognized",
                 "unknown parameter", "invalid parameter")

        def unsupported_param(name: str) -> bool:
            return name in low and (any(h in low for h in hints) or "only" in low)

        if unsupported_param("reasoning") and self._style["use_reasoning"]:
            self._style["use_reasoning"] = False
            return True
        if ("response_format" in low or "json_schema" in low or "schema" in low) and self._style["schema_mode"] == "json_schema":
            if unsupported_param("schema") or unsupported_param("response_format") or unsupported_param("json_schema"):
                self._style["schema_mode"] = "json_object"
                return True
        if ("temperature" in low or "top_p" in low) and self._style.get("use_temperature", True):
            if unsupported_param("temperature") or unsupported_param("top_p"):
                self._style["use_temperature"] = False
                return True
        return False

    def _batch_body(self, system: str, user: str, schema_name: str, schema: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        schema_text = ""
        if self._style["schema_mode"] != "json_schema":
            schema_text = ("\n\nReturn ONLY a JSON object matching this JSON Schema (no markdown):\n"
                           + json.dumps(schema, ensure_ascii=False))
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system + schema_text}, {"role": "user", "content": user}],
            self._style["max_param"]: max_tokens,
        }
        if self._style.get("use_temperature", True):
            body["temperature"] = self.temperature
        if self._style["use_reasoning"] and self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self._style["schema_mode"] == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        else:
            body["response_format"] = {"type": "json_object"}
        return body

    def _wait_batch(self, batch_id: str) -> Any:
        import openai
        t0 = time.time()
        while True:
            try:
                batch = self._call_with_retries(f"poll batch {batch_id}", lambda: self.client.batches.retrieve(batch_id))
            except openai.OpenAIError as exc:
                self._raise_mapped(f"poll batch {batch_id}", exc)
                raise  # pragma: no cover
            status = getattr(batch, "status", None)
            if status in ("completed", "failed", "expired", "cancelled", "cancelling"):
                return batch
            if time.time() - t0 > self.batch_timeout:
                raise LLMTransportError(
                    f"batch {batch_id} did not finish within {self.batch_timeout:.0f}s (last status {status!r}); "
                    f"it may still complete server-side — rerun with --batch-resume {batch_id} to resume it "
                    f"(journal: {self.batch_dir})"
                )
            time.sleep(self.poll_interval)

    def _submit_batch(self, pending: dict[str, dict[str, Any]], round_no: int) -> tuple[str, dict[str, Any]]:
        import openai
        lines = []
        for rid in sorted(pending):
            st = pending[rid]
            req: JSONRequest = st["req"]
            body = self._batch_body(req.system, st["user_current"], req.schema_name, req.schema, st["max_tokens"])
            st["sent_max_param"] = _MODERN_TOKEN_PARAM if _MODERN_TOKEN_PARAM in body else _LEGACY_TOKEN_PARAM
            lines.append(json.dumps({"custom_id": rid, "method": "POST", "url": "/v1/chat/completions", "body": body},
                                    ensure_ascii=False))
        data = ("\n".join(lines) + "\n").encode("utf-8")
        if len(pending) > self.MAX_REQUESTS_PER_BATCH:
            raise LLMConfigError(f"batch would contain {len(pending)} requests (limit {self.MAX_REQUESTS_PER_BATCH}); split the build")
        if len(data) > self.MAX_BATCH_FILE_BYTES:
            raise LLMConfigError(f"batch input would be {len(data)} bytes (limit {self.MAX_BATCH_FILE_BYTES}); split the build")
        try:
            uploaded = self._call_with_retries(
                "upload batch input file",
                lambda: self.client.files.create(
                    file=(f"synth-mqm-batch-input-{round_no}.jsonl", data, "application/jsonl"), purpose="batch"
                ),
            )
            batch = self._call_with_retries(
                "create batch",
                lambda: self.client.batches.create(
                    input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h"
                ),
            )
        except openai.OpenAIError as exc:
            self._raise_mapped(f"submit batch round {round_no}", exc)
            raise  # pragma: no cover
        self._save_batch_artifact(f"{uploaded.id}.input.jsonl", data.decode("utf-8"))
        batch_id = str(batch.id)
        rec: dict[str, Any] = {
            "batch_id": batch_id,
            "input_file_id": getattr(batch, "input_file_id", uploaded.id),
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "status": getattr(batch, "status", "created"),
            "requests": len(pending),
            "round": round_no,
            "model": self.model,
            "custom_ids": sorted(pending),
        }
        self._journal_update(rec)  # persist batch id + request ids BEFORE waiting (timeout/crash safe)
        try:
            final = self._wait_batch(batch_id)
        except LLMTransportError as exc:
            self._journal_update({**rec, "status": "wait_failed", "error": str(exc)[:400]})
            raise
        status = getattr(final, "status", None)
        rec.update({
            "input_file_id": getattr(final, "input_file_id", rec["input_file_id"]),
            "output_file_id": getattr(final, "output_file_id", None),
            "error_file_id": getattr(final, "error_file_id", None),
            "status": status,
        })
        self._journal_update(rec)
        self.batch_history.append(rec)
        return batch_id, rec

    def _collect_batch_outcomes(self, rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
        outcomes: dict[str, dict[str, Any]] = {}

        def _add(cid: str, outcome: dict[str, Any]) -> None:
            if cid in outcomes:
                raise LLMError(f"duplicate custom_id {cid!r} in batch {rec.get('batch_id')} output/error files")
            outcomes[cid] = outcome

        out_id = rec.get("output_file_id")
        if out_id:
            text = self._download_file(str(out_id))
            self._save_batch_artifact(f"{rec['batch_id']}.output.jsonl", text)
            malformed = 0
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    malformed += 1
                    continue
                cid = obj.get("custom_id")
                if not cid:
                    malformed += 1
                    continue
                resp = obj.get("response") or {}
                _add(str(cid), {"status_code": resp.get("status_code"), "body": resp.get("body"), "error": obj.get("error")})
            if malformed:
                rec["malformed_output_lines"] = rec.get("malformed_output_lines", 0) + malformed
        err_id = rec.get("error_file_id")
        if err_id:
            text = self._download_file(str(err_id))
            self._save_batch_artifact(f"{rec['batch_id']}.errors.jsonl", text)
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    rec["malformed_output_lines"] = rec.get("malformed_output_lines", 0) + 1
                    continue
                cid = obj.get("custom_id")
                if not cid:
                    continue
                existing = outcomes.get(str(cid))
                if existing is not None and existing.get("status_code") == 200:
                    continue
                err = obj.get("error")
                if err is None and isinstance(obj.get("response"), dict):
                    err = {"code": "request_failed",
                           "message": f"status {obj['response'].get('status_code')}: {_error_message(obj['response'].get('body'))}"}
                if not isinstance(err, dict):
                    err = {"code": "request_failed", "message": str(err)}
                outcomes.pop(str(cid), None)  # error-file entry overrides a non-200 output entry
                _add(str(cid), {"status_code": None, "body": None, "error": err})
        return outcomes

    @staticmethod
    def _is_transient_error(code: str, msg: str) -> bool:
        low = f"{code} {msg}".lower()
        return any(t in low for t in ("rate_limit", "rate limit", "server_error", "timeout", "temporarily", "overloaded"))

    # -- outcome processing ----------------------------------------------------------------------
    def _process_outcomes(
        self, pending: dict[str, dict[str, Any]], outcomes: dict[str, dict[str, Any]], batch_id: str, rec: dict[str, Any]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, ChatResponse | LLMValidationError]]:
        next_pending: dict[str, dict[str, Any]] = {}
        out: dict[str, ChatResponse | LLMValidationError] = {}
        status = rec.get("status")
        for rid, st in pending.items():
            req: JSONRequest = st["req"]

            def _cost(_st: dict[str, Any] = st) -> float | None:
                return estimate_cost_usd(self.model, _st["usage"], batch=True) if _st["attempts"] else None

            outcome = outcomes.get(rid)
            if outcome is None:
                if status != "completed":
                    out[rid] = LLMValidationError(
                        f"batch {batch_id} ended with status {status!r} without a response for request {rid!r}",
                        problems=f"batch_status:{status}", usage=dict(st["usage"]), cost_usd=_cost(),
                        attempts=st["attempts"], batch=True, batch_id=batch_id,
                    )
                    continue
                st["transport_failures"] += 1
                if st["transport_failures"] > self.max_retries:
                    out[rid] = LLMValidationError(
                        f"batch request {rid!r} produced no output in batch {batch_id} after retries",
                        problems="missing_batch_output", usage=dict(st["usage"]), cost_usd=_cost(),
                        attempts=st["attempts"], batch=True, batch_id=batch_id,
                    )
                else:
                    next_pending[rid] = st
                continue
            status_code = outcome.get("status_code")
            body = outcome.get("body")
            err_obj = outcome.get("error")
            if err_obj or status_code is None:
                err = err_obj if isinstance(err_obj, dict) else {"code": "error", "message": str(err_obj)}
                code, msg = str(err.get("code") or ""), str(err.get("message") or "")
                if self._is_transient_error(code, msg):
                    st["transport_failures"] += 1
                    if st["transport_failures"] > self.max_retries:
                        out[rid] = LLMValidationError(
                            f"batch request {rid!r} failed after retries: {code or 'error'}: {msg}",
                            problems=f"transport_error: {code or 'error'}: {msg}", usage=dict(st["usage"]),
                            cost_usd=_cost(), attempts=st["attempts"], batch=True, batch_id=batch_id,
                        )
                    else:
                        next_pending[rid] = st
                    continue
                out[rid] = LLMValidationError(
                    f"batch request {rid!r} failed: {code or 'error'}: {msg}",
                    problems=f"request_error: {code or 'error'}: {msg}", usage=dict(st["usage"]),
                    cost_usd=_cost(), attempts=st["attempts"], batch=True, batch_id=batch_id,
                )
                continue
            if status_code == 400:
                emsg = _error_message(body)
                if self._maybe_adapt_style(emsg, body, st.get("sent_max_param")):
                    next_pending[rid] = st  # parameter-style retry, not counted as an attempt
                    continue
                out[rid] = LLMValidationError(
                    f"OpenAI bad request for model {self.model!r} (batch request {rid!r}): {emsg}",
                    problems=f"bad_request: {emsg[:300]}", usage=dict(st["usage"]), cost_usd=_cost(),
                    attempts=st["attempts"], batch=True, batch_id=batch_id,
                )
                continue
            if status_code in (401, 403):
                raise LLMAuthError(f"OpenAI authentication/permission failed for model {self.model!r}: {_error_message(body)}")
            if status_code == 404:
                raise LLMConfigError(f"Model {self.model!r} not found or not accessible: {_error_message(body)}")
            if status_code in (408, 409, 429) or (isinstance(status_code, int) and status_code >= 500):
                st["transport_failures"] += 1
                if st["transport_failures"] > self.max_retries:
                    out[rid] = LLMValidationError(
                        f"batch request {rid!r} failed after retries (status {status_code}): {_error_message(body)}",
                        problems=f"transport_error: status {status_code}", usage=dict(st["usage"]),
                        cost_usd=_cost(), attempts=st["attempts"], batch=True, batch_id=batch_id,
                    )
                else:
                    next_pending[rid] = st
                continue
            if status_code != 200:
                out[rid] = LLMValidationError(
                    f"OpenAI API error ({status_code}) for model {self.model!r} (batch request {rid!r}): {_error_message(body)}",
                    problems=f"api_error: status {status_code}", usage=dict(st["usage"]),
                    cost_usd=_cost(), attempts=st["attempts"], batch=True, batch_id=batch_id,
                )
                continue
            body = body if isinstance(body, dict) else {}
            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content") or ""
            refusal = message.get("refusal")
            finish_reason = choice.get("finish_reason")
            usage = _normalize_usage(body.get("usage"))
            st["attempts"] += 1
            st["last_content"] = (content or (f"[refusal] {refusal}" if refusal else "")
                                  or ("[content_filter]" if finish_reason == "content_filter" else ""))[:8000]
            for k in st["usage"]:
                st["usage"][k] += int(usage.get(k, 0))
            cost = estimate_cost_usd(self.model, st["usage"], batch=True)
            err_kwargs: dict[str, Any] = dict(usage=dict(st["usage"]), cost_usd=cost, attempts=st["attempts"],
                                              batch=True, batch_id=batch_id, response_text=st["last_content"])
            if refusal and not content:
                out[rid] = LLMValidationError(
                    f"model refused the request: {str(refusal)[:200]}", problems=f"refusal: {str(refusal)[:300]}", **err_kwargs
                )
                continue
            if finish_reason == "length":
                out[rid] = LLMValidationError(
                    "model output was truncated (finish_reason=length); increase max_output_tokens or shorten the request",
                    problems="truncated (finish_reason=length)", **err_kwargs,
                )
                continue
            if finish_reason == "content_filter":
                out[rid] = LLMValidationError(
                    "model output was blocked by the content filter (finish_reason=content_filter)",
                    problems="content_filter", **err_kwargs,
                )
                continue

            parsed: dict[str, Any] | None = None
            problems: Any = None
            feedback = ""
            try:
                parsed = _extract_json(content)
            except Exception as exc:
                problems = f"invalid JSON: {exc}"
                feedback = (f"\n\nYour previous response could not be parsed as a JSON object ({exc}). "
                            "Return ONLY one valid JSON object matching the required schema.")
            if problems is None and req.validator is not None:
                try:
                    ok, info = req.validator(parsed)  # type: ignore[arg-type]
                except Exception as exc:
                    ok, info = False, f"validator raised {type(exc).__name__}: {exc}"
                if not ok:
                    problems = info
                    feedback = ("\n\nYour previous JSON response failed validation: " + _problems_text(info)
                                + ". Fix these issues and return a corrected JSON object only.")
            if problems is not None:
                st["sem_failures"] += 1
                if st["sem_failures"] > self.max_semantic_retries:
                    out[rid] = LLMValidationError(
                        f"model output failed validation for request {rid!r} after {st['attempts']} attempt(s): "
                        f"{_problems_text(problems)}",
                        problems=problems, **err_kwargs,
                    )
                else:
                    st["user_current"] = req.user + feedback
                    next_pending[rid] = st
                continue
            assert parsed is not None
            text_final = json.dumps(parsed, ensure_ascii=False)
            self._write_cache(st["key"], {"parsed": parsed, "text": text_final, "request_id": rid,
                                          "model": self.model, "schema_name": req.schema_name, "batch": True})
            out[rid] = ChatResponse(
                request_id=rid, text=text_final, parsed=parsed, model=self.model, usage=dict(st["usage"]),
                cost_usd=cost, cached=False, attempts=st["attempts"],
                latency_sec=round(time.time() - st["started"], 3), provider=self.name, batch=True, batch_id=batch_id,
            )
        return next_pending, out

    # -- resume ----------------------------------------------------------------------------------
    def _try_resume_batch(
        self, batch_id: str, pending: dict[str, dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]] | None:
        """Attach an already-submitted batch (by id) to `pending`; None if it belongs to another stage."""
        import openai
        rec = self._journal_get(batch_id) or {}
        custom_ids = rec.get("custom_ids")
        try:
            batch = self._call_with_retries(f"retrieve batch {batch_id}", lambda: self.client.batches.retrieve(batch_id))
        except openai.OpenAIError as exc:
            self._raise_mapped(f"retrieve batch {batch_id}", exc)
            raise  # pragma: no cover
        if not custom_ids:
            inp_id = getattr(batch, "input_file_id", None) or rec.get("input_file_id")
            if inp_id:
                try:
                    text = self._download_file(str(inp_id))
                except Exception:
                    text = None
                if text:
                    ids: list[str] = []
                    for line in text.splitlines():
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        cid = obj.get("custom_id")
                        if cid:
                            ids.append(str(cid))
                    custom_ids = ids
        if not custom_ids:
            raise LLMConfigError(f"cannot determine the request ids of batch {batch_id} (journal/input file missing)")
        if not (set(custom_ids) & set(pending)):
            return None  # belongs to a different stage / dataset
        status = getattr(batch, "status", None)
        if status not in ("completed", "failed", "expired", "cancelled", "cancelling"):
            try:
                batch = self._wait_batch(batch_id)
                status = getattr(batch, "status", None)
            except LLMTransportError as exc:
                self._journal_update({**rec, "batch_id": batch_id, "status": "wait_failed", "error": str(exc)[:400]})
                raise
        rec2: dict[str, Any] = {
            "batch_id": batch_id,
            "input_file_id": getattr(batch, "input_file_id", rec.get("input_file_id")),
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "status": status,
            "requests": len(custom_ids),
            "round": 0,
            "model": self.model,
            "custom_ids": custom_ids,
            "resumed": True,
        }
        self._journal_update(rec2)
        self.batch_history.append(rec2)
        outcomes = self._collect_batch_outcomes(rec2)
        return rec2, outcomes

    # -- public batch API ------------------------------------------------------------------------
    def complete_requests(self, requests: list[JSONRequest]) -> dict[str, ChatResponse | LLMValidationError]:
        """Run all requests as Batch API jobs (with semantic/style retry rounds and caching).

        Returns request_id -> ChatResponse or LLMValidationError (semantic/validation failure,
        refusal, truncation, or a per-request API error, carrying billed usage and batch
        provenance). Fatal batch-level failures (auth, missing key, timeout) raise LLMError.
        """
        results: dict[str, ChatResponse | LLMValidationError] = {}
        pending: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        for req in requests:
            if req.request_id in seen:
                raise LLMConfigError(f"duplicate request_id {req.request_id!r} in batch")
            seen.add(req.request_id)
            max_tok = req.max_output_tokens or self.max_output_tokens
            key = _cache_key(self.model, req.system, req.user, req.schema_name, req.schema,
                             self.temperature, self.reasoning_effort, max_tok)
            cached = self._read_cache(key)
            if cached is not None and isinstance(cached.get("parsed"), dict):
                parsed = cached["parsed"]
                ok = True
                if req.validator is not None:
                    try:
                        ok, _ = req.validator(parsed)
                    except Exception:
                        ok = False
                if ok:
                    results[req.request_id] = ChatResponse(
                        request_id=req.request_id,
                        text=cached.get("text") or json.dumps(parsed, ensure_ascii=False),
                        parsed=parsed, model=self.model, usage=_zero_usage(), cost_usd=0.0, cached=True,
                        attempts=0, latency_sec=0.0, provider=self.name,
                    )
                    continue
            pending[req.request_id] = {
                "req": req, "user_current": req.user, "usage": _zero_usage(), "attempts": 0,
                "sem_failures": 0, "transport_failures": 0, "key": key, "max_tokens": max_tok,
                "started": time.time(), "last_content": None,
            }

        # Resume explicitly requested batches (matching this stage's pending request ids).
        for bid in list(self.resume_batch_ids):
            resumed = self._try_resume_batch(bid, pending)
            if resumed is None:
                continue
            self.resume_batch_ids = [x for x in self.resume_batch_ids if x != bid]
            self._resumed_ids.append(bid)
            rec, outcomes = resumed
            matched = {rid: st for rid, st in pending.items()
                       if rid in outcomes or rid in set(rec.get("custom_ids") or [])}
            if not matched:
                continue
            next_pending, out = self._process_outcomes(matched, outcomes, bid, rec)
            results.update(out)
            for rid in matched:
                pending.pop(rid, None)
            pending.update(next_pending)

        round_no = 0
        while pending:
            round_no += 1
            batch_id, rec = self._submit_batch(pending, round_no)
            outcomes = self._collect_batch_outcomes(rec)
            next_pending, out = self._process_outcomes(pending, outcomes, batch_id, rec)
            results.update(out)
            pending = next_pending
        return results

def run_json_requests(backend: Any, requests: list[JSONRequest]) -> dict[str, ChatResponse | LLMValidationError]:
    """Execute JSON requests on any backend (batch backends submit one Batch API job; others loop)."""
    if hasattr(backend, "complete_requests"):
        return backend.complete_requests(requests)
    out: dict[str, ChatResponse | LLMValidationError] = {}
    for req in requests:
        try:
            out[req.request_id] = backend.complete_json(
                req.request_id, req.system, req.user, schema_name=req.schema_name, schema=req.schema,
                validator=req.validator, max_output_tokens=req.max_output_tokens,
            )
        except LLMValidationError as exc:
            out[req.request_id] = exc
    return out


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
            usage=_zero_usage(),
            cost_usd=0.0,
            cached=False,
            attempts=1,
            latency_sec=0.0,
            provider=provider,
        )
