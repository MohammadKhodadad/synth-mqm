"""Hard USD cost-cap guard around an LLM JSON backend.

Shared by the LLM-only rerun script (``scripts/rerun_llm_perturb.py``) and the config-driven
pipeline orchestrator (``synth_mqm.orchestrator``).  The guard is backend-agnostic: it reserves a
conservative worst-case upper bound before every live call, refuses calls that would exceed the
configured cap *before* they are sent, accumulates billed cost from responses / validation errors,
and persists cumulative spend so resumed runs keep counting against the same cap.
"""

from __future__ import annotations

import inspect
import json
import math
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .llm import (
    CACHE_WRITE_MULTIPLIER,
    DEFAULT_MODEL,
    MODEL_PRICES_PER_MTOK,
    LLMBudgetExceeded,
    LLMConfigError,
    LLMError,
    resolve_model_name,
)


class BudgetGuard:
    """Hard cost-cap guard around an LLM backend.

    Before every live call it reserves a conservative worst-case upper bound (all input chars
    as tokens at the prompt-cache-write rate, max_output_tokens per semantic attempt for up to
    `max_semantic_retries + 1` attempts). A call is refused with `LLMBudgetExceeded` BEFORE any
    API request if `spent + reserved_in_flight + estimate` would exceed the cap. Actual billed
    cost is accumulated when calls finish (including LLMValidationError usage), and cumulative
    state is persisted for resume.
    """

    def __init__(
        self,
        backend: Any,
        *,
        max_cost_usd: float | None,
        state_path: Path | None = None,
        max_semantic_retries: int = 2,
        max_output_tokens: int = 1024,
        resume: bool = False,
    ):
        self.backend = backend
        self.name = str(getattr(backend, "name", "openai"))
        self.model = str(getattr(backend, "model", "openai"))
        if max_cost_usd is not None:
            if (
                isinstance(max_cost_usd, bool)
                or not isinstance(max_cost_usd, (int, float))
                or not math.isfinite(float(max_cost_usd))
                or float(max_cost_usd) < 0
            ):
                raise ValueError("BudgetGuard max_cost_usd must be a finite number >= 0 or None")
            self.max_cost_usd: float | None = float(max_cost_usd)
        else:
            self.max_cost_usd = None
        self.state_path = Path(state_path) if state_path is not None else None
        if isinstance(max_semantic_retries, bool) or int(max_semantic_retries) < 0:
            raise ValueError("BudgetGuard max_semantic_retries must be an integer >= 0")
        self.max_semantic_retries = int(max_semantic_retries)
        if isinstance(max_output_tokens, bool) or int(max_output_tokens) < 1:
            raise ValueError("BudgetGuard max_output_tokens must be an integer >= 1")
        self.max_output_tokens = int(max_output_tokens)
        # Fail closed up front for any unpriced live model: never estimate a $0 upper bound.
        # Explicit offline replay (backend.name == "replay") makes no billed calls; still reserve
        # against the default table price so the cap and concurrency accounting stay meaningful.
        resolved_model = resolve_model_name(self.model)
        price = MODEL_PRICES_PER_MTOK.get(resolved_model)
        if price is None:
            if self.name == "replay":
                resolved_model = DEFAULT_MODEL
                price = MODEL_PRICES_PER_MTOK.get(resolved_model)
            if not price:
                raise LLMConfigError(
                    f"BudgetGuard refuses unpriced model {self.model!r}: model must be present in "
                    "MODEL_PRICES_PER_MTOK so a conservative pre-call cost upper bound can be reserved "
                    "(unpriced models can never bypass the hard cap)"
                )
        self.price_model = resolved_model
        self._price = dict(price)
        self._lock = threading.RLock()
        self._spent = 0.0
        self._reserved = 0.0
        self.denied_calls = 0
        self.stopped = False
        self.stop_reason: str | None = None
        self.calls_made = 0
        self.cached_hits = 0
        self.call_log: list[dict[str, Any]] = []
        if resume and self.state_path is not None and self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
                self._spent = float(state.get("spent_usd") or 0.0)
                self.calls_made = int(state.get("calls_made") or 0)
                self.cached_hits = int(state.get("cached_hits") or 0)
            except Exception:  # noqa: BLE001 - corrupted budget state is treated as zero
                self._spent = 0.0
        self._persist()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return round(self._spent, 8)

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return round(self._reserved, 8)

    def remaining_usd(self) -> float | None:
        with self._lock:
            if self.max_cost_usd is None:
                return None
            return round(max(0.0, self.max_cost_usd - self._spent - self._reserved), 8)

    def _persist(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "max_cost_usd": self.max_cost_usd,
            "spent_usd": round(self._spent, 8),
            "reserved_inflight_usd": round(self._reserved, 8),
            "calls_made": self.calls_made,
            "cached_hits": self.cached_hits,
            "denied_calls": self.denied_calls,
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
        }
        tmp = self.state_path.with_name(self.state_path.name + f".tmp-{threading.get_ident()}")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def _call_upper_bound(
        self, system: str, user: str, schema: dict[str, Any], max_output_tokens: int | None, retries: int,
    ) -> float:
        price = self._price
        if not price or self.price_model not in MODEL_PRICES_PER_MTOK:
            raise LLMConfigError(
                f"BudgetGuard has no price for model {self.model!r}/{self.price_model!r}; refusing call"
            )
        attempts = max(1, int(retries) + 1)
        out_tokens = max(1, int(max_output_tokens or self.max_output_tokens))
        # Conservative token upper bounds: 2 tokens per character for prompt/schema/feedback
        # (covers CJK/rare-script byte-level BPE tokenization) and max_output_tokens per attempt
        # (includes reasoning tokens under max_completion_tokens).
        base_chars = len(system) + len(user) + len(json.dumps(schema, ensure_ascii=False)) + 512
        input_tokens = 2 * base_chars * attempts + 1000 * (attempts - 1)
        cost_in = input_tokens * price["input"] * CACHE_WRITE_MULTIPLIER / 1e6
        cost_out = out_tokens * attempts * price["output"] / 1e6
        return float(cost_in + cost_out)

    def complete_json(
        self, request_id: str, system: str, user: str, *, schema_name: str, schema: dict[str, Any],
        validator: Any = None, max_semantic_retries: int | None = None,
        max_output_tokens: int | None = None,
    ) -> Any:
        retries = self.max_semantic_retries if max_semantic_retries is None else int(max_semantic_retries)
        est = self._call_upper_bound(system, user, schema, max_output_tokens, retries)
        with self._lock:
            projected = self._spent + self._reserved + est
            if self.max_cost_usd is not None and projected > self.max_cost_usd + 1e-12:
                self.stopped = True
                self.denied_calls += 1
                self.stop_reason = (
                    f"projected live spend ${projected:.6f} (spent ${self._spent:.6f} + reserved "
                    f"${self._reserved:.6f} + call upper bound ${est:.6f}) would exceed cap "
                    f"${self.max_cost_usd:.2f}"
                )
                self._persist()
                raise LLMBudgetExceeded(self.stop_reason)
            self._reserved += est
        cost: float | None = None
        cached = False
        try:
            call_kwargs: dict[str, Any] = {
                "schema_name": schema_name, "schema": schema, "validator": validator,
                "max_semantic_retries": max_semantic_retries, "max_output_tokens": max_output_tokens,
            }
            # Third-party/test backends may implement the smaller historical signature.
            try:
                params = inspect.signature(self.backend.complete_json).parameters
                if "max_semantic_retries" not in params and not any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    call_kwargs.pop("max_semantic_retries", None)
            except (TypeError, ValueError):
                pass
            resp = self.backend.complete_json(request_id, system, user, **call_kwargs)
            cost = float(getattr(resp, "cost_usd", 0.0) or 0.0)
            cached = bool(getattr(resp, "cached", False))
            return resp
        except LLMError as exc:
            cost = float(getattr(exc, "cost_usd", None) or 0.0)
            raise
        finally:
            with self._lock:
                self._reserved = max(0.0, self._reserved - est)
                if cost is not None:
                    self._spent += cost
                    self.calls_made += 1
                    if cached:
                        self.cached_hits += 1
                    self.call_log.append({
                        "request_id": request_id,
                        "cost_usd": round(cost, 8),
                        "cached": cached,
                        "spent_after_usd": round(self._spent, 8),
                    })
                self._persist()
