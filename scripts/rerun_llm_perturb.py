"""LLM-only rerun of the LLM perturbation strength-tier stage (prompt v2 experiment).

Loads the existing v4 dataset's anchors, eligible human/better base rows and deterministic
rule rows (for candidate-text uniqueness only), then runs ONLY
`build_llm_strength_tier_rows` with the selected config/prompt version. It never calls
deterministic, RTT or BETTER generation and never modifies the source dataset.

Output bundle (`--out-dir`, default `data/experiments/v4-llm-v2`):
- `candidates.jsonl`: new LLM-perturbed candidate rows (pending audit, never gold)
- `dataset/manifest.json` + `dataset/candidates.jsonl`: evaluator-compatible triplet view
  containing only the new LLM rows (`dataset_type: "triplets"`)
- `calls.jsonl`, `failures.jsonl`, `usage.json`
- `experiment_summary.json`: counts, shortfall, op/tier/lang distributions, cost/tokens,
  budget guard state and build provenance
- `progress.jsonl`: BuildProgress log + heartbeat; `checkpoint/`: unit checkpoint for resume
- `budget_state.json`: cumulative live spend for the hard cost cap (loaded with `--resume`)

Example:
  uv run --env-file .env python scripts/rerun_llm_perturb.py \
      --config configs/triplets-8lang-5docs-v4-llm-v2.json \
      --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 \
      --max-cost-usd 3.0 --out-dir data/experiments/v4-llm-v2
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm import __version__  # noqa: E402
from synth_mqm.build_progress import (  # noqa: E402
    BuildProgress,
    StageCheckpoint,
    compute_build_key,
    hash_payload,
    utc_now,
)
from synth_mqm.llm import (  # noqa: E402
    CACHE_WRITE_MULTIPLIER,
    MODEL_PRICES_PER_MTOK,
    LLMBudgetExceeded,
    LLMError,
    OpenAIJSONBackend,
    ReplayBackend,
    load_env,
    resolve_model_name,
)
from synth_mqm.llm_perturb import (  # noqa: E402
    build_perturb_system_prompt,
    build_perturb_verify_system_prompt,
)
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION, PRICE_TABLE_DATE, SCHEMA_VERSION  # noqa: E402
from synth_mqm.triplets import (  # noqa: E402
    ANCHOR_LANG,
    _llm_prompt_versions_from_cfg,
    _usage_summary,
    build_llm_strength_tier_rows,
    load_triplets_config,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_source_dataset(source_dir: Path) -> dict[str, Any]:
    """Load anchors, eligible human/better base rows and rule rows (for uniqueness) from a dataset."""
    source_dir = Path(source_dir)
    manifest_path = source_dir / "manifest.json"
    candidates_path = source_dir / "candidates.jsonl"
    anchors_path = source_dir / "anchors.jsonl"
    for p in (manifest_path, candidates_path, anchors_path):
        if not p.exists():
            raise ValueError(f"source dataset missing required file: {p}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    anchors = _read_jsonl(anchors_path)
    base_rows: list[dict[str, Any]] = []
    rule_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    with candidates_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            kind = str(row.get("candidate_kind") or "")
            counts[kind] += 1
            if kind in ("human", "better"):
                base_rows.append(row)
            elif kind == "perturbed":
                # The LLM strength-tier builder only reads base_record_id + candidate_text for
                # deterministic-rule rows when enforcing duplicate-candidate-text exclusion.
                rule_rows.append({
                    "base_record_id": row.get("base_record_id"),
                    "candidate_text": row.get("candidate_text"),
                })
    files_info = manifest.get("files") or {}
    cand_meta = files_info.get("candidates.jsonl") or {}
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha256": _sha256_file(manifest_path),
        "anchors": anchors,
        "base_rows": base_rows,
        "rule_rows": rule_rows,
        "counts_by_kind": dict(sorted(counts.items())),
        "candidates_file_sha256": cand_meta.get("sha256") or _sha256_file(candidates_path),
        "candidates_bytes": candidates_path.stat().st_size,
    }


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
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None and max_cost_usd >= 0 else None
        self.state_path = Path(state_path) if state_path is not None else None
        self.max_semantic_retries = max(0, int(max_semantic_retries))
        self.max_output_tokens = int(max_output_tokens)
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
        price = MODEL_PRICES_PER_MTOK.get(self.model)
        if not price:
            return 0.0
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
            resp = self.backend.complete_json(
                request_id, system, user, schema_name=schema_name, schema=schema,
                validator=validator, max_semantic_retries=max_semantic_retries,
                max_output_tokens=max_output_tokens,
            )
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="LLM-only rerun of LLM perturbation strength tiers (prompt v2 experiment bundle)."
    )
    ap.add_argument("--config", required=True, help="triplets config JSON (e.g. v4-llm-v2 config)")
    ap.add_argument(
        "--source-dataset", default=str(REPO_ROOT / "data" / "datasets" / "triplets-8lang-5docs-v4"),
        help="existing dataset providing anchors + human/better bases + rule rows (read-only)",
    )
    ap.add_argument(
        "--out-dir", default=str(REPO_ROOT / "data" / "experiments" / "v4-llm-v2"),
        help="experiment bundle output directory",
    )
    ap.add_argument("--backend", choices=["openai", "replay"], default="openai")
    ap.add_argument("--model", default=None, help="model (default: config llm.model / gpt-6-luna)")
    ap.add_argument("--reasoning-effort", default=None, help="reasoning effort (default: config / low)")
    ap.add_argument("--concurrency", type=int, default=None, help="concurrent sync jobs (default: config / 6)")
    ap.add_argument("--max-cost-usd", type=float, default=3.0, help="hard generation+verifier live cost cap")
    ap.add_argument(
        "--max-semantic-retries", type=int, default=None,
        help="semantic retry budget per call (default: config llm.max_semantic_retries / 2)",
    )
    ap.add_argument("--max-output-tokens", type=int, default=1024)
    ap.add_argument("--cache-dir", default=None, help="LLM response cache dir (default: data/cache/llm)")
    ap.add_argument("--replay-file", default=None, help="replay fixture (required for --backend replay)")
    ap.add_argument("--replay-provider", default="replay")
    ap.add_argument("--progress-tick-seconds", type=float, default=10.0)
    ap.add_argument("--no-checkpoint", action="store_true", help="disable unit checkpoint/resume")
    ap.add_argument("--resume", action="store_true", help="resume from checkpoint + cumulative budget state")
    ap.add_argument("--quiet", action="store_true", help="suppress progress echo to stdout")
    return ap.parse_args(argv)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _distributions(rows: list[dict[str, Any]], tiers: list[str]) -> dict[str, Any]:
    edits_total = sum(len((r.get("annotations") or {}).get("llm", {}).get("edits", []) or []) for r in rows)
    by_tier: dict[str, dict[str, Any]] = {}
    for tier in tiers:
        t_rows = [r for r in rows if str(r.get("perturbation_tier")) == tier]
        t_ops: Counter[str] = Counter()
        for r in t_rows:
            t_ops.update(str(o) for o in ((r.get("provenance") or {}).get("ops") or []))
        by_tier[tier] = {
            "rows": len(t_rows),
            "edits": sum(len((r.get("annotations") or {}).get("llm", {}).get("edits", []) or []) for r in t_rows),
            "by_op": dict(sorted(t_ops.items())),
            "by_lang": dict(sorted(Counter(str(r.get("lang")) for r in t_rows).items())),
            "by_n_edits": dict(sorted(Counter(str(r.get("n_injected_errors")) for r in t_rows).items())),
        }
    ops: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    base_tiers: Counter[str] = Counter()
    complexities: Counter[str] = Counter()
    n_edits: Counter[str] = Counter()
    for r in rows:
        ops.update(str(o) for o in ((r.get("provenance") or {}).get("ops") or []))
        langs[str(r.get("lang"))] += 1
        base_tiers[str(r.get("base_tier"))] += 1
        complexities[str(r.get("complexity"))] += 1
        n_edits[str(r.get("n_injected_errors"))] += 1
    return {
        "edits_total": edits_total,
        "by_op": dict(sorted(ops.items())),
        "by_tier": by_tier,
        "by_lang": dict(sorted(langs.items())),
        "by_base_tier": dict(sorted(base_tiers.items())),
        "by_complexity": dict(sorted(complexities.items())),
        "by_n_edits": dict(sorted(n_edits.items())),
        "rows_covered_bases": len({str(r.get("base_record_id")) for r in rows}),
    }


def build_experiment_outputs(
    *,
    out_dir: Path,
    cfg: dict[str, Any],
    cfg_path: str,
    source: dict[str, Any],
    source_dir: Path,
    rows: list[dict[str, Any]],
    info: dict[str, Any],
    calls: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    guard: BudgetGuard,
    runtime: dict[str, Any],
    elapsed_sec: float,
    created_utc: str,
) -> dict[str, Any]:
    """Write the experiment bundle (candidates, eval-compatible dataset view, usage, summary)."""
    out_dir = Path(out_dir)
    dataset_dir = out_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    lcfg = cfg["llm_perturbation"]
    tiers = list(lcfg.get("strength_tiers", {}).keys())
    prompt_version, verify_prompt_version, prompt_version_id = _llm_prompt_versions_from_cfg(lcfg)
    usage_summary = _usage_summary(calls, failures)
    dist = _distributions(rows, tiers)

    cand_path = out_dir / "candidates.jsonl"
    ds_cand_path = dataset_dir / "candidates.jsonl"
    _write_jsonl(cand_path, rows)
    _write_jsonl(ds_cand_path, rows)
    _write_jsonl(out_dir / "calls.jsonl", calls)
    _write_jsonl(out_dir / "failures.jsonl", failures)
    budget = {
        "max_cost_usd": guard.max_cost_usd,
        "spent_usd": guard.spent_usd,
        "remaining_usd": guard.remaining_usd(),
        "reserved_inflight_usd": guard.reserved_usd,
        "recorded_calls_cost_usd": usage_summary["cost_usd"],
        "budget_stopped": bool(guard.stopped or info.get("budget_stopped")),
        "stop_reason": guard.stop_reason or info.get("budget_stop_reason"),
        "denied_calls": guard.denied_calls,
        "calls_made_via_guard": guard.calls_made,
        "cached_hits_via_guard": guard.cached_hits,
        "note": (
            "Hard guard: a live call is refused before submission when spent + reserved in-flight + "
            "conservative call upper bound would exceed max_cost_usd. spent_usd is cumulative live "
            "cost through the guard (persisted in budget_state.json for --resume); recorded_calls_cost_usd "
            "is the sum of costs in calls.jsonl (includes checkpoint-restored calls on resume)."
        ),
    }
    gen_plus_verify_cost = usage_summary["cost_usd"]
    cost_per_row = round(gen_plus_verify_cost / len(rows), 10) if rows else None
    cost_per_edit = round(gen_plus_verify_cost / dist["edits_total"], 10) if dist["edits_total"] else None

    per_tier_summary: dict[str, Any] = {}
    for tname in tiers:
        st = (info.get("per_tier") or {}).get(tname) or {}
        td = dist["by_tier"].get(tname) or {}
        per_tier_summary[tname] = {
            "edits_range": list((lcfg.get("strength_tiers") or {}).get(tname, {}).get("edits", [])),
            "requested": st.get("requested"),
            "generated": st.get("generated"),
            "shortfall": st.get("shortfall"),
            "exhausted": st.get("exhausted"),
            "budget_stopped": st.get("budget_stopped", False),
            "requested_by_n": st.get("requested_by_n"),
            "generated_by_n": st.get("generated_by_n"),
            "shortfall_by_n": st.get("shortfall_by_n"),
            "attempts_total": st.get("attempts_total"),
            "verify_attempts_total": st.get("verify_attempts_total"),
            "skip_counts": st.get("skip_counts"),
            "sentence_attempt_outcomes": st.get("sentence_attempt_outcomes"),
            "llm_calls": st.get("llm_calls"),
            "verify_calls": st.get("verify_calls"),
            "orphaned_accepted_calls": st.get("orphaned_accepted_calls"),
            "verify_orphaned_accepted_calls": st.get("verify_orphaned_accepted_calls"),
            "by_lang": td.get("by_lang") or st.get("by_lang"),
            "ops_distribution": td.get("by_op") or st.get("ops_distribution"),
            "edits": td.get("edits"),
            "rows": td.get("rows"),
        }

    system_hashes = {
        lg: _sha256_text(build_perturb_system_prompt(ANCHOR_LANG, lg, prompt_version=prompt_version))
        for lg in cfg.get("languages", [])
    }
    verify_hash = _sha256_text(build_perturb_verify_system_prompt(prompt_version=verify_prompt_version))
    prompt_info = {
        "version_id": prompt_version_id,
        "perturb": prompt_version,
        "perturb_verify": verify_prompt_version,
        "system_prompt_sha256_by_lang": system_hashes,
        "verify_system_prompt_sha256": verify_hash,
        "ops": list(lcfg.get("ops") or []),
        "tiers": copy.deepcopy(lcfg.get("strength_tiers") or {}),
    }

    usage_doc = {
        "generated_utc": created_utc,
        "experiment": cfg["name"],
        "prompt_versions": {"perturb": prompt_version, "perturb_verify": verify_prompt_version},
        "backend": runtime.get("backend"),
        "model": runtime.get("model"),
        "reasoning_effort": runtime.get("reasoning_effort"),
        "summary": usage_summary,
        "budget": budget,
        "calls": calls,
        "failures": failures,
    }
    _write_json(out_dir / "usage.json", usage_doc)

    summary = {
        "experiment": {
            "name": cfg["name"],
            "kind": "llm_only_rerun_prompt_v2",
            "created_utc": created_utc,
            "elapsed_sec": round(float(elapsed_sec), 2),
            "status": "budget_stopped" if budget["budget_stopped"] else "completed",
            "label_status": "llm_generated_pending_audit",
            "gold": False,
            "note": (
                "LLM-only rerun of the LLM perturbation strength-tier stage with prompt v2. New rows are "
                "pending independent audit and are NOT gold_by_construction; no deterministic/RTT/BETTER "
                "stages were run and the source v4 dataset was not modified."
            ),
        },
        "source": {
            "dataset_dir": str(source_dir),
            "dataset_name": (source.get("manifest") or {}).get("name"),
            "manifest_sha256": source.get("manifest_sha256"),
            "candidates_file_sha256": source.get("candidates_file_sha256"),
            "counts_by_kind": source.get("counts_by_kind"),
            "anchors": len(source.get("anchors") or []),
            "base_rows_loaded": len(source.get("base_rows") or []),
            "rule_rows_loaded_for_uniqueness": len(source.get("rule_rows") or []),
        },
        "config": {
            "path": str(cfg_path),
            "name": cfg["name"],
            "seed": int(cfg["seed"]),
            "languages": list(cfg["languages"]),
            "llm_perturbation": copy.deepcopy(lcfg),
            "prompt_version_id": prompt_version_id,
            "prompt_version": prompt_version,
            "verify_prompt_version": verify_prompt_version,
            "prompt_hashes": {
                "system_prompt_sha256_by_lang": system_hashes,
                "verify_system_prompt_sha256": verify_hash,
            },
        },
        "runtime": {
            **runtime,
            "pipeline_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "price_table_date": PRICE_TABLE_DATE,
            "label_status": "llm_generated_pending_audit",
        },
        "budget": budget,
        "generation": {
            "requested": info.get("total_requested"),
            "generated": len(rows),
            "shortfall": info.get("total_shortfall"),
            "shortfall_by_tier": {t: per_tier_summary[t]["shortfall"] for t in tiers},
            "generated_by_tier": {t: per_tier_summary[t]["generated"] for t in tiers},
            "requested_by_tier": {t: per_tier_summary[t]["requested"] for t in tiers},
            "per_tier": per_tier_summary,
            "edits_total": dist["edits_total"],
            "by_op": dist["by_op"],
            "by_lang": dist["by_lang"],
            "by_base_tier": dist["by_base_tier"],
            "by_complexity": dist["by_complexity"],
            "by_n_edits": dist["by_n_edits"],
            "rows_covered_bases": dist["rows_covered_bases"],
            "base_rows_total": info.get("base_rows_total"),
            "attempts_total": info.get("attempts_total"),
            "verify_attempts_total": info.get("verify_attempts_total"),
            "orphaned_accepted_calls": info.get("orphaned_accepted_calls"),
            "verify_orphaned_accepted_calls": info.get("verify_orphaned_accepted_calls"),
            "call_summary": info.get("call_summary"),
            "batch": False,
        },
        "cost_tokens": {
            "gen_plus_verify_cost_usd": gen_plus_verify_cost,
            "cost_per_generated_row_usd": cost_per_row,
            "cost_per_edit_usd": cost_per_edit,
            "usage": usage_summary,
            "usage_by_kind": usage_summary.get("by_kind"),
            "budget": budget,
            "note": (
                "Generation+verification only (no judge evaluation). usage_summary costs sum calls.jsonl; "
                "on a resumed run cumulative live spend is budget.spent_usd."
            ),
        },
        "prompt": prompt_info,
        "outputs": {
            "candidates": str(cand_path),
            "dataset_manifest": str(dataset_dir / "manifest.json"),
            "dataset_candidates": str(ds_cand_path),
            "calls": str(out_dir / "calls.jsonl"),
            "failures": str(out_dir / "failures.jsonl"),
            "usage": str(out_dir / "usage.json"),
            "progress": str(out_dir / "progress.jsonl"),
            "checkpoint_dir": runtime.get("checkpoint_dir"),
            "budget_state": str(out_dir / "budget_state.json"),
        },
    }
    _write_json(out_dir / "experiment_summary.json", summary)

    manifest = {
        "name": cfg["name"],
        "dataset_type": "triplets",
        "pipeline_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "created_utc": created_utc,
        "experiment": {
            "kind": "llm_only_rerun_prompt_v2",
            "source_dataset": str(source_dir),
            "out_dir": str(out_dir),
            "eval_view_note": (
                "Evaluator-compatible dataset view containing ONLY the new pending-audit llm_perturbed rows "
                "(no positives/rule/RTT rows or triplets). Not a full triplet dataset; ds_manifest is for "
                "scripts/evaluate_perturbation_tiers.py. Rows are NOT gold."
            ),
        },
        "languages": list(cfg["languages"]),
        "anchor_lang": ANCHOR_LANG,
        "source_lang": ANCHOR_LANG,
        "seed": int(cfg["seed"]),
        "config": {
            "backend": runtime.get("backend"),
            "model": runtime.get("model"),
            "reasoning_effort": runtime.get("reasoning_effort"),
            "concurrency": runtime.get("concurrency"),
            "no_llm": False,
            "languages": list(cfg["languages"]),
            "seed": int(cfg["seed"]),
            "llm_perturbation": copy.deepcopy(lcfg),
            "prompt_version_id": prompt_version_id,
        },
        "prompt_versions": {
            "improve": IMPROVE_PROMPT_VERSION,
            "perturb": prompt_version,
            "perturb_verify": verify_prompt_version,
            "judge": None,
            "note": "LLM-only v2 experiment view: improve/BETTER was not run; rows carry prompt-v2 pending-audit labels.",
        },
        "negatives": {"llm_perturbation": copy.deepcopy(info)},
        "llm": {
            "backend": runtime.get("backend"),
            "model": runtime.get("model"),
            "provider": "openai" if runtime.get("backend") == "openai" else runtime.get("backend"),
            "requests": usage_summary.get("requests"),
            "accepted": usage_summary.get("accepted"),
            "skipped": usage_summary.get("skipped"),
            "rejected": usage_summary.get("rejected"),
            "cached_hits": usage_summary.get("cached_hits"),
            "input_tokens": usage_summary.get("input_tokens"),
            "output_tokens": usage_summary.get("output_tokens"),
            "reasoning_tokens": usage_summary.get("reasoning_tokens"),
            "total_tokens": usage_summary.get("total_tokens"),
            "cost_usd": usage_summary.get("cost_usd"),
            "cost_complete": usage_summary.get("cost_complete"),
            "unpriced_calls": usage_summary.get("unpriced_calls"),
            "batch": False,
            "stages": ["llm_perturb", "llm_perturb_verify"] if lcfg.get("verify", True) else ["llm_perturb"],
            "llm_perturb_requests": (usage_summary.get("by_kind") or {}).get("llm_perturb", {}).get("requests", 0),
            "llm_perturb_verify_requests": (
                (usage_summary.get("by_kind") or {}).get("llm_perturb_verify", {}).get("requests", 0)
            ),
            "llm_perturb_orphaned_accepted_calls": info.get("orphaned_accepted_calls"),
            "llm_perturb_verify_orphaned_accepted_calls": info.get("verify_orphaned_accepted_calls"),
        },
        "label_trust": {
            "llm_generated_pending_audit": (
                "LLM-generated prompt-v2 perturbations (pending audit; NEVER gold_by_construction). Requested "
                "LLM_OPS labels + deterministic MetaDocEval-inspired QC + prompt-v2 structured severity evidence "
                "(severity_score/semantic_effect) + independent verifier v2 non-empty reason/check flags; whether "
                "the model truly introduced the requested major/critical error is pending independent audit."
            ),
        },
        "counts": {
            "total_candidates": len(rows),
            "by_candidate_kind": {"llm_perturbed": len(rows)},
            "by_label_status": {"llm_generated_pending_audit": len(rows)} if rows else {},
            "by_lang": dist["by_lang"],
            "by_perturbation_tier": {t: (per_tier_summary[t]["generated"] or 0) for t in tiers},
            "by_op": dist["by_op"],
            "llm_perturbed_total": len(rows),
            "edits_total": dist["edits_total"],
        },
        "files": {
            "candidates.jsonl": {
                "rows": len(rows),
                "bytes": ds_cand_path.stat().st_size,
                "sha256": _sha256_file(ds_cand_path),
            },
        },
    }
    _write_json(dataset_dir / "manifest.json", manifest)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    created_utc = utc_now()
    cfg_path = Path(args.config)
    out_dir = Path(args.out_dir)
    source_dir = Path(args.source_dataset)
    if not args.resume and (out_dir / "experiment_summary.json").exists():
        raise SystemExit(
            f"{out_dir} already contains an experiment bundle; pass --resume to continue it or choose a new --out-dir"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_triplets_config(cfg_path)
    lcfg = cfg["llm_perturbation"]
    if not isinstance(lcfg.get("strength_tiers"), dict):
        raise SystemExit("rerun_llm_perturb.py requires llm_perturbation.strength_tiers config mode")
    if not lcfg.get("enabled", False):
        raise SystemExit("config llm_perturbation.enabled must be true")
    prompt_version, verify_prompt_version, prompt_version_id = _llm_prompt_versions_from_cfg(lcfg)
    source = load_source_dataset(source_dir)
    anchors = source["anchors"]
    base_rows = source["base_rows"]
    rule_rows = source["rule_rows"]
    langs = list(cfg["languages"])
    seed = int(cfg["seed"])
    concurrency = int(args.concurrency or cfg["llm"].get("concurrency") or 6)
    backend_kind = str(args.backend)
    model = resolve_model_name(args.model or cfg["llm"].get("model") or "gpt-6-luna")
    effort = str(args.reasoning_effort or cfg["llm"].get("reasoning_effort") or "low")
    max_semantic_retries = (
        int(args.max_semantic_retries) if args.max_semantic_retries is not None
        else int(cfg["llm"].get("max_semantic_retries", 2))
    )
    cache_dir = Path(args.cache_dir) if args.cache_dir else (REPO_ROOT / "data" / "cache" / "llm")
    max_cost_usd = args.max_cost_usd if args.max_cost_usd is not None and args.max_cost_usd >= 0 else None

    progress = BuildProgress(
        out_dir / "progress.jsonl", echo=not args.quiet, tick_interval=float(args.progress_tick_seconds),
    )
    progress.emit(
        "llm_rerun", "start",
        experiment=cfg["name"], config=str(cfg_path), source_dataset=str(source_dir),
        source_manifest_sha256=source["manifest_sha256"], prompt_version=prompt_version,
        verify_prompt_version=verify_prompt_version, ops=list(lcfg.get("ops") or []),
        tiers={k: v for k, v in (lcfg.get("strength_tiers") or {}).items()},
        backend=backend_kind, model=model, reasoning_effort=effort, concurrency=concurrency,
        max_cost_usd=max_cost_usd, max_semantic_retries=max_semantic_retries,
        base_rows_loaded=len(base_rows), rule_rows_loaded=len(rule_rows), anchors_loaded=len(anchors),
        resume=bool(args.resume),
    )
    print(
        f"[rerun] experiment={cfg['name']} config={cfg_path} source={source_dir} bases={len(base_rows)} "
        f"rule_rows={len(rule_rows)} prompt={prompt_version}/{verify_prompt_version} "
        f"ops={len(lcfg.get('ops') or [])} backend={backend_kind} model={model} effort={effort} "
        f"concurrency={concurrency} max_cost_usd={max_cost_usd} out={out_dir}",
        flush=True,
    )

    load_env(REPO_ROOT)
    if backend_kind == "openai":
        raw_backend: Any = OpenAIJSONBackend(
            model=model, cache_dir=cache_dir, repo_root=REPO_ROOT, reasoning_effort=effort,
            max_output_tokens=int(args.max_output_tokens), max_semantic_retries=max_semantic_retries,
        )
        cache_label = str(cache_dir)
    else:
        if not args.replay_file:
            raise SystemExit("--backend replay requires --replay-file")
        raw_backend = ReplayBackend.from_file(
            Path(args.replay_file), model=args.model or "replay", default_provider=args.replay_provider,
        )
        cache_label = None
    guard = BudgetGuard(
        raw_backend, max_cost_usd=max_cost_usd, state_path=out_dir / "budget_state.json",
        max_semantic_retries=max_semantic_retries, max_output_tokens=int(args.max_output_tokens),
        resume=bool(args.resume),
    )

    build_key = compute_build_key(
        cfg, seed, backend=backend_kind, model=model, reasoning_effort=effort, no_llm=False,
        code_root=REPO_ROOT,
    )
    deps_hash = hash_payload({
        "source_dataset": str(source_dir.resolve()),
        "source_manifest_sha256": source.get("manifest_sha256"),
        "source_candidates_sha256": source.get("candidates_file_sha256"),
        "base_rows": hash_payload([
            (r.get("record_id"), r.get("candidate_text"), r.get("base_tier")) for r in base_rows
        ]),
        "rule_rows": hash_payload([(r.get("base_record_id"), r.get("candidate_text")) for r in rule_rows]),
        "prompt_version": prompt_version,
        "verify_prompt_version": verify_prompt_version,
        "llm_perturbation": lcfg,
    })
    ckpt = StageCheckpoint(
        out_dir / "checkpoint", build_key, "llm_strength", deps_hash=deps_hash, progress=progress,
        enabled=not args.no_checkpoint,
    )
    progress.emit(
        "llm_rerun", "checkpoint_ready", build_key=build_key, deps_hash=deps_hash[:16],
        checkpoint_dir=str(ckpt.directory) if ckpt.directory else None, checkpoints_enabled=ckpt.enabled,
        budget_spent_usd=guard.spent_usd, cache_dir=cache_label,
    )

    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    try:
        rows, info = build_llm_strength_tier_rows(
            guard, anchors, base_rows, langs, cfg, seed,
            deterministic_neg_rows=rule_rows, calls=calls, failures=failures,
            concurrency=concurrency, no_llm=False, max_output_tokens=int(args.max_output_tokens),
            progress=progress, checkpoint=ckpt,
        )
    finally:
        progress.close()

    runtime = {
        "backend": backend_kind,
        "model": raw_backend.model,
        "reasoning_effort": effort if backend_kind == "openai" else None,
        "concurrency": concurrency,
        "max_semantic_retries": max_semantic_retries,
        "max_output_tokens": int(args.max_output_tokens),
        "cache_dir": cache_label,
        "build_key": build_key,
        "deps_hash": deps_hash,
        "checkpoint_dir": str(ckpt.directory) if ckpt.directory else None,
        "checkpointed": bool(ckpt.enabled),
        "resume": bool(args.resume),
        "source_dataset": str(source_dir),
    }
    elapsed = time.time() - t0
    summary = build_experiment_outputs(
        out_dir=out_dir, cfg=cfg, cfg_path=str(cfg_path), source=source, source_dir=source_dir,
        rows=rows, info=info, calls=calls, failures=failures, guard=guard, runtime=runtime,
        elapsed_sec=elapsed, created_utc=created_utc,
    )
    g = summary["generation"]
    b = summary["budget"]
    u = summary["cost_tokens"]["gen_plus_verify_cost_usd"]
    print(
        f"[rerun] done status={summary['experiment']['status']} rows={g['generated']}/{g['requested']} "
        f"(shortfall {g['shortfall']}) edits={g['edits_total']} calls={len(calls)} failures={len(failures)} "
        f"cost_usd={u:.8f} budget_spent_usd={b['spent_usd']:.8f} max_cost_usd={b['max_cost_usd']} "
        f"budget_stopped={b['budget_stopped']} elapsed={elapsed:.1f}s out={out_dir}",
        flush=True,
    )
    if b["budget_stopped"]:
        print(f"[rerun] budget stop: {b['stop_reason']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
