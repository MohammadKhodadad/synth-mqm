"""Config-driven end-to-end triplet dataset pipeline orchestrator.

This module implements a single generic entry point (``scripts/run_pipeline.py``) that reads one
JSON config file and runs every stage with shared structured logs, checkpoints and resume:

1. ``base``: topic-balanced Wikipedia base-corpus acquisition (reuses
   :mod:`synth_mqm.base_corpus`; MediaWiki raw cache + per-candidate checkpoints + resume).
2. ``convert``: convert base-corpus ``anchors.jsonl``/``documents.jsonl`` into the anchor/doc
   structures + human base rows used by the triplet builders.
3. ``better``: intentionally skipped (human-only pipeline: no BETTER/improve calls or rows).
4. ``deterministic``: strength-tier deterministic negatives
   (:func:`synth_mqm.triplets.build_strength_tier_negative_rows`) with per-unit checkpoints.
5. ``llm``: prompt-versioned LLM strength-tier negatives
   (:func:`synth_mqm.triplets.build_llm_strength_tier_rows`) behind the shared hard USD
   :class:`synth_mqm.budget.BudgetGuard` with persisted cumulative state.
6. ``rtt``: local Argos RTT negatives driven one document at a time through
   :func:`synth_mqm.rtt_perturb.build_rtt_rows`, with a per-document checkpoint/resume journal
   and a configurable wall-time cap that stops gracefully with logged partial rows/shortfall.
7. ``finalize``: human-only triplets/subsets/manifest/report/license/reader/eval-plan + optional
   deterministic zip export, pilot-specific offline validation, and explicit output-conflict
   protection.

Everything is driven by the config file + explicit CLI overrides; nothing is hardcoded to a
particular corpus size, language set, tier layout, prompt version, budget or time cap.

Resume / extension semantics
----------------------------
* Stage checkpoint directories are keyed by a stage-specific config hash + content dependency
  fingerprints (base rows / deterministic rows / LLM rows). Changing a stage's own counts, tiers,
  ops, prompt version, verify flag or model invalidates that stage's checkpoints (a new key
  directory) instead of silently mixing old/new rows. Unchanged stages keep their checkpoints.
* The base corpus reuses its per-candidate checkpoints + raw page cache keyed by the pool hash.
* The LLM response cache (configured ``llm_cache_dir``) is content-addressed by request id and is
  reused across runs/config changes where request ids match, so extending an LLM tier mostly
  replays cached responses instead of paying again. Cumulative live spend for one ``run_id`` is
  tracked in ``<run_dir>/budget_state.json``; a new ``run_id`` starts fresh budget state.
* RTT completed documents are checkpointed individually; resuming the same ``run_id`` (or a new
  run id with the same stage inputs) restores them and continues remaining documents. The
  wall-time cap applies to each invocation (a resumed invocation gets a fresh cap).
* Final artifacts are always regenerated in full into a staging directory and published
  atomically. Existing artifacts at the target output dir are only replaced when the manifest
  belongs to the same ``run_id`` + same config/dataset signature (idempotent resume) or when
  ``--overwrite`` is passed explicitly. A changed config/count requires a new ``--out-dir`` (or
  ``config.output.out_dir``/``pilot.out_dir``) or explicit ``--overwrite``; old artifacts are
  never modified in place and old/new rows are never mixed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, base_corpus, wikipages
from .budget import BudgetGuard
from .build_progress import BuildProgress, compute_build_key, hash_payload, utc_now
from .llm import OpenAIJSONBackend, ReplayBackend, load_env
from .llm_perturb import normalize_prompt_version_id, resolve_perturb_prompt_version
from .pipeline import PRICE_TABLE_DATE, SCHEMA_VERSION, _finalize_staging
from .rtt_perturb import (
    ArgosTranslator,
    _eligible_rtt_bases,
    build_rtt_rows,
    rtt_typed_requested_per_doc,
    selection_plan_defs,
)
from .triplets import (
    ANCHOR_LANG,
    CANDIDATE_GROUP_BY_KIND,
    CANDIDATE_GROUPS,
    DOCUMENT_GROUPS_FILE,
    GROUP_DEFINITIONS,
    KIND_ORDER,
    SUBSET_DIR,
    _anchor_public,
    _document_public,
    _llm_prompt_versions_from_cfg,
    _triplet_pools,
    _usage_summary,
    build_human_rows,
    build_llm_strength_tier_rows,
    build_sampling_manifest,
    build_strength_tier_negative_rows,
    build_triplets,
    is_llm_strength_tiers_mode,
    is_strength_tiers_mode,
    load_triplets_config,
    order_triplets_for_output,
    sample_pairs,
)

RUNNER_NAME = "run_pipeline.py"
RUNNER_SCHEMA_VERSION = 1
STAGE_ORDER = ("base", "convert", "better", "deterministic", "llm", "rtt", "finalize")
CHECKPOINT_SCHEMA_VERSION = 1
DEFAULT_HEARTBEAT_SEC = 15.0
MAX_HEARTBEAT_SEC = 30.0
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_REQUIRED_OUTPUT_FILES = (
    "documents.jsonl",
    "anchors.jsonl",
    "candidates.jsonl",
    "triplets.jsonl",
    "manifest.json",
    "usage.json",
    "failures.jsonl",
    "LICENSE-DATA.md",
    "REPORT.md",
    "reader.html",
    "eval_plan.json",
    DOCUMENT_GROUPS_FILE,
)
_FIXED_ZIP_DT = (2020, 1, 1, 0, 0, 0)


class OrchestratorError(RuntimeError):
    """Fatal orchestrator/config/output error with a user-facing message."""


class OutputConflictError(OrchestratorError):
    """Existing dataset output belongs to a different run/config and overwrite was not requested."""


# ------------------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_config_path(value: str | Path, root: Path) -> Path:
    q = Path(value).expanduser()
    return q.resolve() if q.is_absolute() else (root / q).resolve()


def _resolve_cli_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _rows_fingerprint(rows: list[dict[str, Any]]) -> str:
    """Order-sensitive fingerprint of (record_id, candidate_text) row content."""
    h = hashlib.sha256()
    for r in rows:
        h.update(str(r.get("record_id") or "").encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(str(r.get("candidate_text") or "").encode("utf-8")).digest())
        h.update(b"\n")
    return h.hexdigest()


def _stage_build_key(stage: str, stage_cfg: Any, seed: int, *, backend: str = "", model: str = "",
                     reasoning_effort: str = "", no_llm: bool = False, code_root: Path | None = None) -> str:
    payload = {
        "orchestrator_schema": RUNNER_SCHEMA_VERSION,
        "stage": stage,
        "config": stage_cfg,
        "seed": int(seed),
        "backend": str(backend or ""),
        "model": str(model or ""),
        "reasoning_effort": str(reasoning_effort or ""),
        "no_llm": bool(no_llm),
        "code": compute_build_key(
            {"stage": stage}, int(seed), backend=backend, model=model,
            reasoning_effort=reasoning_effort, no_llm=no_llm,
            code_root=code_root or Path(__file__).resolve().parents[1],
        ),
    }
    return hash_payload(payload)


# ------------------------------------------------------------------------------------------------
# Progress logging (shared BuildProgress-compatible JSONL + console + per-stage logs)
# ------------------------------------------------------------------------------------------------


class RunProgress(BuildProgress):
    """BuildProgress with ``run_id``, console log mirror and per-stage JSONL logs.

    All three sinks share one JSONL schema: ``progress.jsonl`` (everything), ``console.log``
    (flushed human lines, same format as base-corpus logs) and ``stages/<stage>.jsonl``.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        run_id: str,
        console_log_path: Path | str | None = None,
        stage_dir: Path | str | None = None,
        echo: bool = True,
        tick_interval: float = 10.0,
        stream: Any = None,
        clock: Any = None,
        start_ticker: bool = True,
    ):
        self.run_id = str(run_id)
        self.console_log_path = Path(console_log_path) if console_log_path is not None else None
        self.stage_dir = Path(stage_dir) if stage_dir is not None else None
        if self.console_log_path is not None:
            self.console_log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.stage_dir is not None:
            self.stage_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(path, echo=echo, tick_interval=tick_interval, stream=stream, clock=clock,
                         start_ticker=start_ticker)

    def _append(self, path: Path, line: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.write("\n")
            fh.flush()

    def _write(self, rec: dict[str, Any]) -> None:
        rec.setdefault("run_id", self.run_id)
        rec.setdefault("schema_version", 1)
        super()._write(rec)
        json_line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), default=str)
        if self.stage_dir is not None:
            stage = str(rec.get("stage") or "misc")
            safe_stage = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in stage) or "misc"
            self._append(self.stage_dir / f"{safe_stage}.jsonl", json_line)
        if self.console_log_path is not None:
            self._append(self.console_log_path, base_corpus.format_console_line(rec))


def _write_jsonl_atomic(path: Path, items: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False))
            fh.write("\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------
# Hashed per-unit checkpoint (same payload schema as StageCheckpoint, collision-safe filenames)
# ------------------------------------------------------------------------------------------------


class HashedCheckpoint:
    """Per-unit atomic checkpoint directory keyed by build key + dependency hash.

    API-compatible with :class:`synth_mqm.build_progress.StageCheckpoint` (``load_unit`` /
    ``save_unit`` / ``directory``) but hashes unit names into the filename so arbitrary unit ids
    (e.g. ``anchor:lang`` doc ids or non-ASCII titles) cannot collide after sanitisation.
    """

    def __init__(
        self,
        root: Path | str,
        build_key: str,
        stage: str,
        *,
        deps_hash: str | None = None,
        progress: BuildProgress | None = None,
        enabled: bool = True,
    ):
        self.build_key = str(build_key)
        self.stage = str(stage)
        self.deps_hash = deps_hash
        self.progress = progress
        self.enabled = bool(enabled) and root is not None
        if not self.enabled:
            self.directory: Path | None = None
        else:
            sub = f"{self.stage}-{deps_hash[:16]}" if deps_hash else self.stage
            self.directory = Path(root) / self.build_key / sub

    def _path(self, unit: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(unit))[:60] or "unit"
        digest = hashlib.sha1(str(unit).encode("utf-8")).hexdigest()[:12]
        assert self.directory is not None
        return self.directory / f"{safe}-{digest}.json"

    def load_unit(self, unit: str) -> dict[str, Any] | None:
        if not self.enabled or self.directory is None:
            return None
        path = self._path(unit)
        if not path.exists():
            return None
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - corrupted checkpoint is a miss
            return None
        if not isinstance(obj, dict):
            return None
        if (
            obj.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
            or obj.get("build_key") != self.build_key
            or obj.get("stage") != self.stage
            or obj.get("deps_hash") != self.deps_hash
            or obj.get("unit") != str(unit)
            or not isinstance(obj.get("data"), dict)
        ):
            return None
        return obj["data"]

    def save_unit(self, unit: str, data: dict[str, Any]) -> Path | None:
        if not self.enabled or self.directory is None:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(unit)
        tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "build_key": self.build_key,
            "stage": self.stage,
            "deps_hash": self.deps_hash,
            "unit": str(unit),
            "saved_utc": utc_now(),
            "data": data,
        }
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        if self.progress is not None:
            self.progress.emit(
                self.stage, "checkpoint_saved", unit=str(unit), checkpoint_file=str(path),
                **{k: v for k, v in data.items() if k in ("rows_count", "doc_id", "lang")},
            )
        return path


# ------------------------------------------------------------------------------------------------
# Config validation / normalization
# ------------------------------------------------------------------------------------------------


def _clean_title(value: str) -> str:
    return " ".join(str(value).split())


def derive_base_config(cfg: dict[str, Any], pilot_raw: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Build + validate the base-corpus config from the master config's acquisition block.

    Self-contained master configs carry ``acquisition.target_anchors`` / ``per_topic`` and either
    topic->titles lists (base-corpus shape) or ordered ``acquisition.titles`` + a title->topic
    ``acquisition.topics`` mapping (triplets shape).  A config without inline acquisition settings
    may instead point ``pilot.base_corpus_config`` at a base-corpus config file.
    """
    acq = cfg.get("acquisition") or {}
    has_inline = (
        "target_anchors" in acq
        or "per_topic" in acq
        or (isinstance(acq.get("topics"), dict) and acq["topics"] and all(isinstance(v, list) for v in acq["topics"].values()))
    )
    if not has_inline and pilot_raw.get("base_corpus_config"):
        base_path = _resolve_config_path(str(pilot_raw["base_corpus_config"]), repo_root)
        if not base_path.exists():
            raise ValueError(f"pilot.base_corpus_config not found: {base_path}")
        raw = json.loads(base_path.read_text(encoding="utf-8"), object_pairs_hook=base_corpus._no_duplicate_json_keys)
        base_cfg = base_corpus.validate_base_config(raw)
        if base_cfg["languages"] != list(cfg["languages"]):
            raise ValueError(
                f"base corpus config languages {base_cfg['languages']} != master config languages {cfg['languages']}"
            )
        return base_cfg

    topics_raw = acq.get("topics")
    titles_raw = acq.get("titles") or []
    if isinstance(topics_raw, dict) and topics_raw and all(isinstance(v, list) for v in topics_raw.values()):
        topics = {
            str(k).strip(): [_clean_title(t) for t in v if str(t).strip()]
            for k, v in topics_raw.items()
        }
    elif isinstance(topics_raw, dict) and topics_raw and all(isinstance(v, str) for v in topics_raw.values()):
        mapping = {_clean_title(k): str(v).strip() for k, v in topics_raw.items()}
        titles = [_clean_title(t) for t in titles_raw if str(t).strip()]
        topics = {}
        seen_topics: list[str] = []
        for title in titles:
            topic = mapping.get(title)
            if not topic:
                raise ValueError(
                    f"acquisition.topics must map every acquisition.titles entry to a topic; missing {title!r}"
                )
            if topic not in topics:
                topics[topic] = []
                seen_topics.append(topic)
            topics[topic].append(title)
    else:
        raise ValueError(
            "config.acquisition must define topics as topic->titles lists or acquisition.titles + title->topic topics"
        )
    if not topics:
        raise ValueError("config.acquisition.topics is empty")

    target = acq.get("target_anchors", pilot_raw.get("target_anchors"))
    if target is None:
        target = sum(len(v) for v in topics.values())
    if not _is_int(target) or int(target) < 1:
        raise ValueError("acquisition.target_anchors must be an integer >= 1")
    per_topic = acq.get("per_topic", pilot_raw.get("per_topic"))

    user_agent = acq.get("user_agent") or wikipages.USER_AGENT
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise ValueError("acquisition.user_agent must be a non-empty string when configured")
    acq_out: dict[str, Any] = {
        "source": "wikipedia_pages",
        "fetch_missing": bool(acq.get("fetch_missing", True)),
        "min_words": acq.get("min_words", 200),
        "max_words": acq.get("max_words", 8000),
        "min_interval_sec": acq.get("min_interval_sec", 2.0),
        "user_agent": user_agent,
        "batched_langlinks": bool(acq.get("batched_langlinks", pilot_raw.get("batched_langlinks", False))),
    }
    heartbeat = (cfg.get("logging") or {}).get("heartbeat_sec", pilot_raw.get("heartbeat_sec", DEFAULT_HEARTBEAT_SEC))
    seed_source = acq.get("seed_source") or pilot_raw.get("seed_source") or {
        "type": "config_acquisition_titles",
        "note": "Derived from the master config acquisition.titles/topics.",
    }
    base_raw: dict[str, Any] = {
        "name": str(acq.get("base_corpus_name") or pilot_raw.get("base_corpus_name") or f"{cfg['name']}-base"),
        "description": str(pilot_raw.get("base_corpus_description") or cfg.get("description") or ""),
        "seed": int(cfg["seed"]),
        "languages": list(cfg["languages"]),
        "target_anchors": int(target),
        "seed_source": copy.deepcopy(seed_source),
        "topics": topics,
        "acquisition": acq_out,
        "logging": {"heartbeat_sec": heartbeat},
    }
    if per_topic is not None:
        base_raw["per_topic"] = per_topic
    return base_corpus.validate_base_config(base_raw)


def validate_orchestrator_config(cfg: dict[str, Any], *, raw: dict[str, Any] | None = None,
                                 repo_root: Path | None = None) -> dict[str, Any]:
    """Validate the normalized triplets config for orchestrated human-only pipeline execution."""
    root = repo_root or Path(__file__).resolve().parents[1]
    pilot_raw = raw.get("pilot") if isinstance(raw, dict) else cfg.get("pilot")
    if pilot_raw is None:
        pilot_raw = {}
    if not isinstance(pilot_raw, dict):
        raise ValueError("config.pilot must be a JSON object")

    skip_better = pilot_raw.get("skip_better", True)
    if not isinstance(skip_better, bool):
        raise ValueError("pilot.skip_better must be a boolean")
    if not skip_better:
        raise ValueError("the orchestrated pipeline is human-only and always skips BETTER; pilot.skip_better cannot be false")
    for key in ("source_roles", "positive_tiers"):
        vals = list(cfg["triplets"].get(key) or [])
        if vals != ["human"]:
            raise ValueError(
                f"human-only orchestration requires triplets.{key} == ['human'], got {vals!r}; "
                "BETTER is intentionally skipped (not a supported stage)"
            )
    if str(cfg["llm_perturbation"].get("base_tier", "better")) == "better":
        raise ValueError("human-only orchestration requires llm_perturbation.base_tier in ('human', 'both'), got 'better'")
    if str(cfg["rtt_perturbation"].get("base_tier", "better")) == "better":
        raise ValueError("human-only orchestration requires rtt_perturbation.base_tier in ('human', 'both'), got 'better'")
    if cfg["multi_perturbation"].get("enabled") and not is_strength_tiers_mode(cfg):
        raise ValueError("orchestrator requires multi_perturbation.strength_tiers when deterministic generation is enabled")
    if cfg["llm_perturbation"].get("enabled") and not is_llm_strength_tiers_mode(cfg):
        raise ValueError("orchestrator requires llm_perturbation.strength_tiers when LLM generation is enabled")

    budget_raw = pilot_raw.get("llm_max_cost_usd", pilot_raw.get("llm_perturbation_budget_cap_usd_target"))
    if budget_raw is not None:
        if not _is_num(budget_raw) or float(budget_raw) < 0:
            raise ValueError("pilot.llm_max_cost_usd (or legacy llm_perturbation_budget_cap_usd_target) must be a number >= 0")
        budget_raw = float(budget_raw)
    rtt_cap_raw = pilot_raw.get("rtt_wall_time_cap_hours")
    if rtt_cap_raw is not None:
        if not _is_num(rtt_cap_raw) or float(rtt_cap_raw) < 0:
            raise ValueError("pilot.rtt_wall_time_cap_hours must be a number >= 0")
        rtt_cap_raw = float(rtt_cap_raw)
    max_tokens = pilot_raw.get("llm_max_output_tokens", 1024)
    if not _is_int(max_tokens) or int(max_tokens) < 1:
        raise ValueError("pilot.llm_max_output_tokens must be an integer >= 1")
    run_id = pilot_raw.get("run_id")
    if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
        raise ValueError("pilot.run_id must be null or a non-empty string")
    export_enabled = pilot_raw.get("export_enabled", True)
    if not isinstance(export_enabled, bool):
        raise ValueError("pilot.export_enabled must be a boolean")
    export_name = pilot_raw.get("export_name")
    if export_name is not None and (not isinstance(export_name, str) or not export_name.strip()):
        raise ValueError("pilot.export_name must be null or a non-empty string")
    hook_raw = pilot_raw.get("evaluation_hook")
    if hook_raw is None:
        hook_raw = {}
    if not isinstance(hook_raw, dict):
        raise ValueError("pilot.evaluation_hook must be a JSON object")
    hook_enabled = hook_raw.get("enabled", False)
    if not isinstance(hook_enabled, bool):
        raise ValueError("pilot.evaluation_hook.enabled must be a boolean")
    hook = {
        "enabled": hook_enabled,
        "sample_triplets": hook_raw.get("sample_triplets", cfg["evaluation"].get("sample_triplets")),
        "sample_direct_pairs": hook_raw.get("sample_direct_pairs", cfg["evaluation"].get("sample_direct_pairs")),
        "sample_seed": hook_raw.get("sample_seed", cfg["evaluation"].get("sample_seed")),
        "stratify_by": hook_raw.get("stratify_by", cfg["evaluation"].get("stratify_by")),
        "note": str(hook_raw.get("note") or (
            "Optional sampled-evaluation hook: when enabled, finalization writes eval_plan.json with the "
            "configured sampling parameters and logs eval_hook_prepared; it never starts network/paid calls."
        )),
    }
    for key in ("sample_triplets", "sample_direct_pairs"):
        val = hook.get(key)
        if val is not None and (not _is_int(val) or int(val) < 1):
            raise ValueError(f"pilot.evaluation_hook.{key} must be null or an integer >= 1")
    if not _is_int(hook.get("sample_seed")):
        raise ValueError("pilot.evaluation_hook.sample_seed must be an integer")
    if not isinstance(hook.get("stratify_by"), list):
        raise ValueError("pilot.evaluation_hook.stratify_by must be a list")

    paths_cfg = cfg.get("paths") if isinstance(cfg.get("paths"), dict) else {}
    logging_cfg = cfg.get("logging") if isinstance(cfg.get("logging"), dict) else {}
    hb = logging_cfg.get("heartbeat_sec", pilot_raw.get("heartbeat_sec", DEFAULT_HEARTBEAT_SEC))
    if not _is_num(hb) or not (0 < float(hb) <= MAX_HEARTBEAT_SEC):
        raise ValueError(
            f"logging.heartbeat_sec must be a number in (0, {MAX_HEARTBEAT_SEC}] seconds "
            "(progress JSONL is refreshed at least every 30 s)"
        )

    def _cfg_text(*keys: str, source: dict[str, Any] | None = None) -> str | None:
        for key in keys:
            val = (source or {}).get(key)
            if isinstance(val, str) and val.strip():
                return val
        return None

    base_cfg = derive_base_config(cfg, pilot_raw, root)
    baseline_heartbeat = float(base_cfg["logging"]["heartbeat_sec"])

    return {
        "skip_better": True,
        "llm_budget_cap_usd": budget_raw,
        "rtt_cap_hours": rtt_cap_raw,
        "heartbeat_sec": baseline_heartbeat,
        "llm_max_output_tokens": int(max_tokens),
        "default_run_id": str(run_id).strip() if isinstance(run_id, str) else None,
        "out_dir": _cfg_text("out_dir", source=pilot_raw) or _cfg_text("dataset_out_dir", source=paths_cfg),
        "base_corpus_output_dir": (
            _cfg_text("base_corpus_output_dir", source=pilot_raw)
            or _cfg_text("base_corpus_output_dir", "output_dir", source=paths_cfg)
        ),
        "raw_cache_dir": _cfg_text("raw_cache_dir", source=pilot_raw) or _cfg_text("raw_cache_dir", source=paths_cfg),
        "log_dir": _cfg_text("log_dir", source=pilot_raw) or _cfg_text("log_dir", source=paths_cfg),
        "checkpoint_dir": _cfg_text("checkpoint_dir", source=pilot_raw) or _cfg_text("checkpoint_dir", source=paths_cfg),
        "stage_checkpoint_dir": (
            _cfg_text("stage_checkpoint_dir", source=pilot_raw) or _cfg_text("stage_checkpoint_dir", source=paths_cfg)
        ),
        "runs_dir": _cfg_text("runs_dir", source=pilot_raw) or _cfg_text("runs_dir", source=paths_cfg),
        "rtt_cache_dir": _cfg_text("rtt_cache_dir", source=pilot_raw) or _cfg_text("rtt_cache_dir", source=paths_cfg),
        "argos_packages_dir": (
            _cfg_text("argos_packages_dir", source=pilot_raw) or _cfg_text("argos_packages_dir", source=paths_cfg)
        ),
        "llm_cache_dir": _cfg_text("llm_cache_dir", source=pilot_raw) or _cfg_text("llm_cache_dir", source=paths_cfg),
        "exports_dir": _cfg_text("exports_dir", source=pilot_raw) or _cfg_text("exports_dir", source=paths_cfg),
        "export_enabled": export_enabled,
        "export_name": export_name,
        "evaluation_hook": hook,
        "base_cfg": base_cfg,
        "pilot_raw": copy.deepcopy(pilot_raw),
    }


def load_orchestrator_config(config_path: str | Path, *, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Load + validate one config file for orchestration; returns ``{cfg, pilot, base_cfg, ...}``."""
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
    p = Path(config_path)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve() if (Path.cwd() / p).exists() else (root / p).resolve()
    if not p.exists():
        raise ValueError(f"config not found: {config_path}")
    raw = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_json_keys)
    if not isinstance(raw, dict):
        raise ValueError("config must be a JSON object")
    cfg = load_triplets_config(p)
    pilot = validate_orchestrator_config(cfg, raw=raw, repo_root=root)
    return {
        "config_path": str(p),
        "config_sha256": _sha256_file(p),
        "cfg": cfg,
        "pilot": pilot,
        "base_cfg": pilot["base_cfg"],
        "raw": raw,
    }


def _no_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key in config: {key!r}")
        out[key] = value
    return out


def resolve_run_paths(
    spec: dict[str, Any],
    *,
    repo_root: Path,
    run_id: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Resolve config paths + explicit CLI overrides (config paths are relative to repo root)."""
    ov = overrides or {}
    cfg = spec["cfg"]
    pilot = spec["pilot"]
    name = str(cfg["name"])

    def _cfg_or_default(value: str | None, default: Path) -> Path:
        return _resolve_config_path(value, repo_root) if value else default.resolve()

    out_dir = (
        _resolve_cli_path(ov["out_dir"]) if ov.get("out_dir") else
        _cfg_or_default(pilot.get("out_dir") or (cfg.get("output") or {}).get("out_dir"),
                        repo_root / "data" / "datasets" / name)
    )
    base_out = (
        _resolve_cli_path(ov["base_out_dir"]) if ov.get("base_out_dir") else
        _cfg_or_default(pilot.get("base_corpus_output_dir"), repo_root / "data" / "base_corpus" / name)
    )
    raw_cache = (
        _resolve_cli_path(ov["raw_cache_dir"]) if ov.get("raw_cache_dir") else
        _cfg_or_default(pilot.get("raw_cache_dir"), repo_root / "data" / "raw" / "wikipedia_pages")
    )
    log_base = (
        _resolve_cli_path(ov["log_dir"]) if ov.get("log_dir") else
        _cfg_or_default(pilot.get("log_dir"), repo_root / "data" / "cache" / name / "logs")
    )
    run_log_dir = (
        _resolve_cli_path(ov["run_log_dir"]) if ov.get("run_log_dir") else (log_base / run_id).resolve()
    )
    checkpoint_dir = (
        _resolve_cli_path(ov["checkpoint_dir"]) if ov.get("checkpoint_dir") else
        _cfg_or_default(pilot.get("checkpoint_dir"), repo_root / "data" / "cache" / name / "checkpoints")
    )
    stage_ckpt = (
        _resolve_cli_path(ov["stage_checkpoint_dir"]) if ov.get("stage_checkpoint_dir") else
        (_cfg_or_default(pilot.get("stage_checkpoint_dir"), checkpoint_dir / "pipeline")
         if pilot.get("stage_checkpoint_dir") else (checkpoint_dir / "pipeline").resolve())
    )
    if ov.get("run_dir"):
        run_dir = _resolve_cli_path(ov["run_dir"])
    else:
        runs_root = (
            _cfg_or_default(pilot.get("runs_dir"), log_base.parent / "runs")
        )
        run_dir = (runs_root / run_id).resolve()
    llm_cache = (
        _resolve_cli_path(ov["llm_cache_dir"]) if ov.get("llm_cache_dir") else
        _cfg_or_default(pilot.get("llm_cache_dir"), repo_root / "data" / "cache" / "llm")
    )
    rtt_cache = (
        _resolve_cli_path(ov["rtt_cache_dir"]) if ov.get("rtt_cache_dir") else
        _cfg_or_default(pilot.get("rtt_cache_dir"), repo_root / "data" / "cache" / "rtt")
    )
    argos_packages = (
        _resolve_cli_path(ov["argos_packages_dir"]) if ov.get("argos_packages_dir") else
        _cfg_or_default(pilot.get("argos_packages_dir"), repo_root / "data" / "cache" / "argos" / "packages")
    )
    exports_dir = (
        _resolve_cli_path(ov["export_dir"]) if ov.get("export_dir") else
        _cfg_or_default(pilot.get("exports_dir"), out_dir.parents[1] / "exports" if len(out_dir.parents) > 1 else repo_root / "data" / "exports")
    )
    return {
        "out_dir": out_dir,
        "base_out_dir": base_out,
        "raw_cache_dir": raw_cache,
        "log_dir": log_base,
        "run_log_dir": run_log_dir,
        "progress_file": run_log_dir / "progress.jsonl",
        "console_log": run_log_dir / "console.log",
        "stage_dir": run_log_dir / "stages",
        "checkpoint_dir": checkpoint_dir,
        "stage_checkpoint_dir": stage_ckpt,
        "run_dir": run_dir,
        "stage_status_file": run_dir / "stage_status.json",
        "llm_cache_dir": llm_cache,
        "rtt_cache_dir": rtt_cache,
        "argos_packages_dir": argos_packages,
        "exports_dir": exports_dir,
        "export_name": str(pilot.get("export_name") or out_dir.name),
    }


# ------------------------------------------------------------------------------------------------
# Stage status bookkeeping
# ------------------------------------------------------------------------------------------------


class StageStatus:
    """Maintains ``stage_status.json`` for one run (atomic rewrite after every transition)."""

    def __init__(self, path: Path, *, run_id: str, config_path: str, config_sha256: str, name: str):
        self.path = Path(path)
        self.run_id = run_id
        self.data: dict[str, Any] = {
            "schema_version": 1,
            "runner": RUNNER_NAME,
            "run_id": run_id,
            "config_path": config_path,
            "config_sha256": config_sha256,
            "name": name,
            "started_utc": _utc_now_iso(),
            "updated_utc": _utc_now_iso(),
            "finished_utc": None,
            "status": "running",
            "stages": [],
        }
        self._flush()

    def _flush(self) -> None:
        self.data["updated_utc"] = _utc_now_iso()
        _atomic_write_json(self.path, self.data)

    def start(self, stage: str) -> None:
        entry = next((s for s in self.data["stages"] if s["stage"] == stage), None)
        if entry is None:
            entry = {"stage": stage}
            self.data["stages"].append(entry)
        entry.update({"status": "running", "started_utc": _utc_now_iso(), "finished_utc": None, "elapsed_sec": None})
        self._flush()

    def finish(self, stage: str, status: str, *, elapsed_sec: float, **fields: Any) -> None:
        entry = next((s for s in self.data["stages"] if s["stage"] == stage), None)
        if entry is None:
            entry = {"stage": stage}
            self.data["stages"].append(entry)
        entry.update({
            "status": str(status),
            "finished_utc": _utc_now_iso(),
            "elapsed_sec": round(float(elapsed_sec), 3),
            **fields,
        })
        self._flush()

    def snapshot(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self.data["stages"])

    def finalize_run(self, status: str) -> None:
        self.data["status"] = status
        self.data["finished_utc"] = _utc_now_iso()
        self._flush()


# ------------------------------------------------------------------------------------------------
# Base corpus stage + conversion
# ------------------------------------------------------------------------------------------------


def _build_anchor_structures(base_out: Path, langs: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Convert base-corpus ``anchors.jsonl`` + ``documents.jsonl`` into builder anchor/doc dicts."""
    anchor_rows = _read_jsonl(base_out / "anchors.jsonl")
    doc_rows = _read_jsonl(base_out / "documents.jsonl")
    docs_by_id = {str(d["doc_id"]): d for d in doc_rows}
    anchors: list[dict[str, Any]] = []
    for a in anchor_rows:
        aid = str(a["anchor_id"])
        docs: dict[str, dict[str, Any]] = {}
        for lang in langs:
            did = f"{aid}:{lang}"
            d = docs_by_id.get(did)
            if d is None:
                raise OrchestratorError(f"base corpus missing document {did} for anchor {aid}")
            docs[lang] = {
                "doc_id": str(d["doc_id"]),
                "title": str(d["title"]),
                "url": str(d["url"]),
                "revision_id": d["revision_id"],
                "timestamp": d.get("timestamp"),
                "retrieved_at": d.get("retrieved_at"),
                "pageid": d.get("pageid"),
                "text": str(d["text"]),
                "stats": {"words": int(d["stats"]["words"]), "chars": int(d["stats"]["chars"])},
                "is_anchor_lang": bool(d.get("is_anchor_lang", lang == ANCHOR_LANG)),
            }
        anchors.append({
            "anchor_id": aid,
            "anchor_index": a.get("anchor_index"),
            "anchor_lang": ANCHOR_LANG,
            "source_title": str(a["source_title"]),
            "en_title_resolved": a.get("en_title_resolved"),
            "topic": str(a["topic"]),
            "languages": list(langs),
            "missing_languages": list(a.get("missing_languages") or []),
            "docs": docs,
            "doc_ids": [docs[lg]["doc_id"] for lg in langs],
            "en_url": a.get("en_url"),
            "en_revision_id": a.get("en_revision_id"),
            "en_timestamp": a.get("en_timestamp"),
            "license": a.get("license"),
        })
    for d in doc_rows:
        if str(d["doc_id"]) not in docs_by_id:
            raise OrchestratorError(f"base corpus document not indexed: {d['doc_id']}")
    expected_docs = len(anchors) * len(langs)
    if len(doc_rows) != expected_docs:
        raise OrchestratorError(
            f"base corpus documents {len(doc_rows)} != anchors {len(anchors)} x languages {len(langs)}"
        )
    return anchors, doc_rows, {"anchors": len(anchors), "documents": len(doc_rows), "languages": len(langs)}


def _base_manifest_compatibility(base_manifest: dict[str, Any], base_cfg: dict[str, Any],
                                 pool_hash: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    sel = base_manifest.get("selection") or {}
    cfg = base_manifest.get("config") or {}
    target = base_manifest.get("target") or {}
    counts = base_manifest.get("counts") or {}
    if sel.get("pool_hash") != pool_hash:
        reasons.append(f"pool_hash {sel.get('pool_hash')!r} != expected {pool_hash!r}")
    if cfg.get("languages") != list(base_cfg["languages"]):
        reasons.append(f"languages {cfg.get('languages')!r} != {base_cfg['languages']!r}")
    if int(base_manifest.get("target_anchors", 0) or target.get("anchors") or 0) != int(base_cfg["target_anchors"]):
        reasons.append(f"target anchors {target.get('anchors')!r} != {base_cfg['target_anchors']}")
    acq = base_cfg["acquisition"]
    acfg = cfg.get("acquisition") or {}
    for key in ("min_words", "max_words"):
        if acfg.get(key) is not None and int(acfg[key]) != int(acq[key]):
            reasons.append(f"{key} {acfg.get(key)!r} != {acq[key]}")
    if int(counts.get("anchors", 0) or 0) != int(base_cfg["target_anchors"]) or (
        target.get("anchors") is not None and int(target["anchors"]) != int(base_cfg["target_anchors"])
    ):
        reasons.append(
            f"existing counts.anchors {counts.get('anchors')!r} != target {base_cfg['target_anchors']}"
        )
    n_langs = len(base_cfg["languages"])
    if int(counts.get("documents", 0) or 0) != int(base_cfg["target_anchors"]) * n_langs:
        reasons.append(
            f"existing counts.documents {counts.get('documents')!r} != target "
            f"{int(base_cfg['target_anchors']) * n_langs}"
        )
    return (not reasons), reasons


def _stage_base(
    spec: dict[str, Any], paths: dict[str, Path], *, progress: RunProgress, stage_status: StageStatus,
    run_id: str, repo_root: Path, refresh_pages: bool, offline: bool, overwrite: bool,
    base_session: Any, echo: bool, start_ticker: bool, heartbeat_sec: float,
) -> dict[str, Any]:
    stage = "base"
    base_cfg = spec["base_cfg"]
    base_out = paths["base_out_dir"]
    stage_status.start(stage)
    t0 = time.time()
    plan, duplicates = base_corpus.build_candidate_plan(base_cfg)
    pool_hash = base_corpus.compute_pool_hash(base_cfg, plan)
    n_langs = len(base_cfg["languages"])
    target = int(base_cfg["target_anchors"])
    progress.emit(
        stage, "stage_start", message="base-corpus acquisition/resume (MediaWiki API; no LLM calls)",
        config_name=base_cfg["name"], target_anchors=target, target_docs=target * n_langs,
        pool_candidates=len(plan), pool_duplicates=len(duplicates), pool_hash=pool_hash,
        output_dir=str(base_out), refresh_pages=bool(refresh_pages), offline=bool(offline),
        cost_usd=0.0, llm_calls=0,
    )
    manifest_path = base_out / "manifest.json"
    existing: dict[str, Any] | None = None
    if manifest_path.exists():
        try:
            obj = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                existing = obj
        except Exception:  # noqa: BLE001
            existing = None
    if existing is not None and not refresh_pages:
        compatible, reasons = _base_manifest_compatibility(existing, base_cfg, pool_hash)
        if compatible and existing.get("status") == "complete" and existing.get("complete") is True:
            val = base_corpus.validate_base_corpus(base_out, require_complete=True)
            if val["ok"]:
                progress.emit(
                    stage, "stage_reused", message="existing complete base corpus matches config; acquisition skipped",
                    anchors=int((existing.get("counts") or {}).get("anchors", 0)),
                    docs=int((existing.get("counts") or {}).get("documents", 0)),
                    pool_hash=pool_hash, manifest_sha256=_sha256_file(manifest_path),
                    cost_usd=0.0, llm_calls=0,
                )
                stage_status.finish(
                    stage, "reused", elapsed_sec=time.time() - t0, anchors=int((existing["counts"]).get("anchors", 0)),
                    docs=int((existing["counts"]).get("documents", 0)), pool_hash=pool_hash,
                    output_dir=str(base_out), manifest_sha256=_sha256_file(manifest_path), reused=True,
                )
                return {"manifest": existing, "manifest_sha256": _sha256_file(manifest_path), "reused": True,
                        "pool_hash": pool_hash, "base_out_dir": str(base_out)}
        if not compatible:
            if not overwrite:
                msg = (
                    f"existing base corpus at {base_out} is incompatible with the current config ({'; '.join(reasons[:4])}); "
                    "pass --overwrite to replace it or choose another --base-out-dir"
                )
                progress.emit(stage, "stage_failed", message=msg, error="incompatible_existing_base_corpus")
                stage_status.finish(stage, "failed", elapsed_sec=time.time() - t0, error=msg)
                raise OutputConflictError(msg)
            progress.emit(
                stage, "overwrite_existing", message="existing incompatible base corpus will be re-acquired (--overwrite)",
                reasons=reasons[:8],
            )
    elif existing is not None and refresh_pages:
        progress.emit(stage, "refresh_existing", message="--refresh-pages: bypassing existing checkpoints/raw pages")

    result = base_corpus.run_base_corpus(
        base_cfg, root=repo_root, output_dir=base_out, raw_cache_dir=paths["raw_cache_dir"],
        log_dir=paths["run_log_dir"], progress_file=paths["progress_file"],
        console_log=paths["console_log"], checkpoint_dir=paths["checkpoint_dir"],
        refresh=bool(refresh_pages), offline=bool(offline), heartbeat_sec=float(heartbeat_sec),
        session=base_session, echo=echo, start_ticker=start_ticker, run_id=run_id,
    )
    elapsed = time.time() - t0
    ok = bool(result.get("complete")) and bool((result.get("validation") or {}).get("ok"))
    if not ok:
        errors = list((result.get("validation") or {}).get("errors") or [])[:8]
        msg = f"base corpus acquisition did not complete/validate (status={result.get('status')}): {errors}"
        progress.emit(
            stage, "stage_failed", message=msg, status=result.get("status"),
            anchors=result.get("anchors"), docs=result.get("documents"), errors=errors[:4],
        )
        stage_status.finish(
            stage, "failed", elapsed_sec=elapsed, error=msg, status=result.get("status"),
            anchors=result.get("anchors"), docs=result.get("documents"),
        )
        raise OrchestratorError(msg)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    done_fields = {
        "anchors": int(result["anchors"]), "docs": int(result["documents"]),
        "target_anchors": int(result["target_anchors"]), "target_docs": int(result["target_documents"]),
        "attempts": int(result["attempts"]), "rejected": int(result["rejected"]),
        "failures": int(result["failures"]), "checkpoint_hits": int(result["checkpoint_hits"]),
        "pool_hash": pool_hash, "output_dir": str(base_out),
        "manifest_sha256": str(result["manifest_sha256"]), "cost_usd": 0.0, "llm_calls": 0,
    }
    progress.emit(stage, "stage_done", message="base corpus complete and validated", **done_fields)
    stage_status.finish(stage, "done", elapsed_sec=elapsed, **done_fields, reused=False)
    return {"manifest": manifest, "manifest_sha256": str(result["manifest_sha256"]), "reused": False,
            "pool_hash": pool_hash, "base_out_dir": str(base_out)}


def _stage_convert(spec: dict[str, Any], base_info: dict[str, Any], *, progress: RunProgress,
                   stage_status: StageStatus) -> dict[str, Any]:
    stage = "convert"
    stage_status.start(stage)
    t0 = time.time()
    langs = list(spec["cfg"]["languages"])
    base_out = Path(base_info["base_out_dir"])
    progress.emit(stage, "stage_start", message="convert base-corpus artifacts into human base rows",
                  base_out_dir=str(base_out), languages=len(langs))
    anchors, doc_rows, conv = _build_anchor_structures(base_out, langs)
    human_rows = build_human_rows(anchors)
    progress.emit(
        stage, "stage_done", anchors=len(anchors), docs=len(doc_rows), human_rows=len(human_rows),
        languages=len(langs), elapsed_sec=round(time.time() - t0, 3),
    )
    stage_status.finish(stage, "done", elapsed_sec=time.time() - t0, anchors=len(anchors), docs=len(doc_rows),
                        human_rows=len(human_rows))
    return {"anchors": anchors, "doc_rows": doc_rows, "human_rows": human_rows,
            "base_manifest": base_info["manifest"], "base_manifest_sha256": base_info["manifest_sha256"]}


# ------------------------------------------------------------------------------------------------
# Deterministic stage
# ------------------------------------------------------------------------------------------------


def _stage_deterministic(
    spec: dict[str, Any], conv: dict[str, Any], *, progress: RunProgress, stage_status: StageStatus,
    paths: dict[str, Path], repo_root: Path, seed: int, base_fp: str,
) -> dict[str, Any]:
    stage = "deterministic"
    cfg = spec["cfg"]
    anchors = conv["anchors"]
    base_rows = conv["human_rows"]
    langs = list(cfg["languages"])
    stage_status.start(stage)
    t0 = time.time()
    mcfg = cfg["multi_perturbation"]
    enabled = bool(mcfg.get("enabled")) and is_strength_tiers_mode(cfg)
    requested_hint = sum(int(t["count"]) for t in (mcfg.get("strength_tiers") or {}).values()) if enabled else 0
    progress.emit(
        stage, "stage_start", message="deterministic strength-tier negatives",
        enabled=enabled, base_rows=len(base_rows), requested=requested_hint,
        tiers={str(k): int(v["count"]) for k, v in (mcfg.get("strength_tiers") or {}).items()},
        checkpoint_root=str(paths["stage_checkpoint_dir"]),
    )
    if not is_strength_tiers_mode(cfg):
        info: dict[str, Any] = {
            "mode": "strength_tiers", "ops_config": list(mcfg.get("ops") or []),
            "per_tier": {}, "per_n": {}, "total_requested": 0, "total_generated": 0,
            "total_shortfall": 0, "attempts_total": 0, "skip_counts": {},
            "multi_perturbation": {"enabled": False, "note": "deterministic strength_tiers not configured"},
            "note": "multi_perturbation.strength_tiers not configured; deterministic stage skipped.",
        }
        rows: list[dict[str, Any]] = []
        ckpt = None
    else:
        stage_cfg = {"multi_perturbation": mcfg, "triplets_negative_ops": cfg["triplets"]["negative_ops"]}
        build_key = _stage_build_key("deterministic", stage_cfg, seed, code_root=repo_root)
        deps = hash_payload({"base_rows": base_fp})
        ckpt = HashedCheckpoint(paths["stage_checkpoint_dir"], build_key, "deterministic",
                                deps_hash=deps, progress=progress, enabled=True)
        progress.emit(
            stage, "checkpoint_ready", build_key=build_key, deps_hash=deps[:16],
            checkpoint_dir=str(ckpt.directory), checkpointed=True,
        )
        pools = None
        if enabled:
            progress.emit(stage, "pools_start", base_rows=len(base_rows), languages=len(langs))
            tp = time.time()
            pools = _triplet_pools(anchors, langs, seed)
            progress.emit(stage, "pools_done", elapsed_sec=round(time.time() - tp, 3),
                          languages=len(pools))
        rows, info = build_strength_tier_negative_rows(
            anchors, base_rows, langs, cfg, seed, pools_by_lang=pools,
            progress=progress, checkpoint=ckpt,
        )
        info = copy.deepcopy(info)
    elapsed = time.time() - t0
    requested = int(info.get("total_requested", 0) or 0)
    shortfall = int(info.get("total_shortfall", 0) or 0)
    stage_name_extra = {"requested": requested, "generated": len(rows), "shortfall": shortfall}
    rows_per_sec = round(len(rows) / elapsed, 2) if elapsed > 0 else None
    summary = {
        "stage": stage, "enabled": enabled, "requested": requested, "generated": len(rows),
        "shortfall": shortfall, "attempts_total": int(info.get("attempts_total", 0) or 0),
        "checkpoint_dir": str(ckpt.directory) if ckpt is not None and ckpt.directory else None,
        "build_key": build_key if is_strength_tiers_mode(cfg) else None,
        "rows_per_sec": rows_per_sec,
        "info": info,
    }
    _atomic_write_json(paths["run_dir"] / "stages" / "deterministic_summary.json", summary)
    progress.emit(
        stage, "stage_done", message="deterministic stage complete",
        **stage_name_extra, attempts=summary["attempts_total"], elapsed_sec=round(elapsed, 3),
        rows_per_sec=rows_per_sec, checkpoint_dir=summary["checkpoint_dir"],
    )
    stage_status.finish(stage, "done" if enabled else "skipped", elapsed_sec=elapsed, **stage_name_extra,
                        attempts=summary["attempts_total"], checkpoint_dir=summary["checkpoint_dir"],
                        rows_per_sec=rows_per_sec)
    return {"rows": rows, "info": info, "summary": summary}


# ------------------------------------------------------------------------------------------------
# LLM stage
# ------------------------------------------------------------------------------------------------


def _make_llm_backend(
    spec: dict[str, Any], paths: dict[str, Path], *, repo_root: Path, backend_kind: str, model: str,
    reasoning_effort: str, replay_file: str | None, replay_provider: str | None, replay_model: str | None,
    max_output_tokens: int, llm_backend: Any = None,
) -> Any:
    if llm_backend is not None:
        return llm_backend
    cfg = spec["cfg"]
    llm_cfg = cfg["llm"]
    max_retries = int(llm_cfg.get("max_semantic_retries", 2))
    if backend_kind == "openai":
        load_env(repo_root)
        return OpenAIJSONBackend(
            model=model, cache_dir=paths["llm_cache_dir"], repo_root=repo_root,
            reasoning_effort=reasoning_effort, max_output_tokens=int(max_output_tokens),
            max_semantic_retries=max_retries,
        )
    if backend_kind == "replay":
        rf = replay_file or llm_cfg.get("replay_file")
        if not rf:
            raise ValueError("--backend replay requires --replay-file (or llm.replay_file in config)")
        rf_path = _resolve_config_path(str(rf), repo_root)
        return ReplayBackend.from_file(
            rf_path, model=replay_model or str(llm_cfg.get("replay_model") or "replay"),
            default_provider=replay_provider or str(llm_cfg.get("replay_provider") or "replay"),
        )
    raise ValueError(f"unknown LLM backend: {backend_kind!r} (expected 'openai' or 'replay')")


def _stage_llm(
    spec: dict[str, Any], conv: dict[str, Any], det: dict[str, Any], *, progress: RunProgress,
    stage_status: StageStatus, paths: dict[str, Path], repo_root: Path, seed: int,
    base_fp: str, det_fp: str, overrides: dict[str, Any],
) -> dict[str, Any]:
    stage = "llm"
    cfg = spec["cfg"]
    pilot = spec["pilot"]
    anchors = conv["anchors"]
    base_rows = conv["human_rows"]
    langs = list(cfg["languages"])
    det_rows = det["rows"]
    stage_status.start(stage)
    t0 = time.time()
    lcfg = cfg["llm_perturbation"]
    llm_cfg = cfg["llm"]
    no_llm = bool(overrides.get("no_llm"))
    active = bool(lcfg.get("enabled")) and not no_llm
    provider_label = str(overrides.get("backend") or llm_cfg.get("backend") or "openai")
    if provider_label in ("openai-batch", "batch"):
        raise ValueError("Batch API is not supported: use 'openai' or 'replay'")
    eff_model = str(overrides.get("model") or llm_cfg.get("model") or "gpt-6-luna")
    eff_effort = str(overrides.get("reasoning_effort") or llm_cfg.get("reasoning_effort") or "low")
    concurrency = int(overrides.get("concurrency") or llm_cfg.get("concurrency") or 4)
    max_tokens = int(overrides.get("max_output_tokens") or pilot["llm_max_output_tokens"])
    max_retries = int(llm_cfg.get("max_semantic_retries", 2))
    prompt_version, verify_prompt_version, prompt_version_id = _llm_prompt_versions_from_cfg(lcfg)
    requested_hint = int(sum(int(t["count"]) for t in (lcfg.get("strength_tiers") or {}).values())) if is_llm_strength_tiers_mode(cfg) else 0

    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    guard: BudgetGuard | None = None
    raw_backend: Any = None
    llm_runtime: dict[str, Any] = {
        "backend": provider_label if active else "none", "model": eff_model if active else None,
        "reasoning_effort": eff_effort if (active and provider_label == "openai") else None,
        "concurrency": concurrency, "max_output_tokens": max_tokens, "max_semantic_retries": max_retries,
    }
    if not active:
        reason = "llm_perturbation.enabled=false" if not lcfg.get("enabled") else "--no-llm override"
        progress.emit(stage, "stage_start", message="LLM perturbation stage skipped", enabled=False,
                      reason=reason, requested=0, base_tier=lcfg.get("base_tier"))
        if is_llm_strength_tiers_mode(cfg):
            rows, info = build_llm_strength_tier_rows(
                None, anchors, base_rows, langs, cfg, seed, deterministic_neg_rows=det_rows,
                calls=calls, failures=failures, concurrency=1, no_llm=no_llm,
                max_output_tokens=max_tokens, progress=progress, checkpoint=None,
            )
        else:
            rows = []
            info = {
                "enabled": False, "no_llm": bool(no_llm), "mode": "counts", "total_requested": 0,
                "total_generated": 0, "total_generated_single": 0, "total_generated_multi": 0,
                "total_shortfall": 0, "attempts_total": 0, "verify_attempts_total": 0,
                "base_tier": lcfg.get("base_tier"), "ops_config": list(lcfg.get("ops") or []),
                "per_tier": {}, "per_n": {}, "budget_stopped": False,
                "note": f"LLM perturbation skipped ({reason}); no LLM calls or rows.",
            }
        usage_summary = _usage_summary(calls, failures)
        budget = {
            "configured": False, "max_cost_usd": None, "spent_usd": 0.0, "remaining_usd": None,
            "reserved_inflight_usd": 0.0, "recorded_calls_cost_usd": 0.0, "budget_stopped": False,
            "stop_reason": None, "denied_calls": 0, "calls_made_via_guard": 0, "cached_hits_via_guard": 0,
            "budget_state": None,
        }
        elapsed = time.time() - t0
        summary = {
            "stage": stage, "enabled": False, "reason": reason, "requested": 0, "generated": 0,
            "shortfall": 0, "info": info, "usage": usage_summary, "budget": budget,
            "runtime": llm_runtime, "checkpoint_dir": None, "build_key": None,
        }
        _atomic_write_json(paths["run_dir"] / "stages" / "llm_summary.json", summary)
        progress.emit(stage, "stage_done", message=f"LLM stage skipped ({reason})", requested=0, generated=0,
                      shortfall=0, cost_usd=0.0, llm_calls=0, elapsed_sec=round(elapsed, 3))
        stage_status.finish(stage, "skipped", elapsed_sec=elapsed, requested=0, generated=0, shortfall=0,
                            cost_usd=0.0, reason=reason)
        return {"rows": rows, "info": info, "usage": usage_summary, "budget": budget, "runtime": llm_runtime,
                "calls": calls, "failures": failures, "summary": summary}

    max_cost_usd = overrides.get("max_cost_usd")
    if max_cost_usd is None:
        max_cost_usd = pilot.get("llm_budget_cap_usd")
    if max_cost_usd is None:
        raise ValueError(
            "LLM stage is enabled but no hard cost cap is configured; set pilot.llm_max_cost_usd "
            "(or --max-cost-usd) to a finite USD amount"
        )
    if not _is_num(max_cost_usd) or float(max_cost_usd) < 0:
        raise ValueError("LLM max cost cap must be a number >= 0")
    max_cost_usd = float(max_cost_usd)

    progress.emit(
        stage, "stage_start", message="LLM strength-tier perturbations behind hard cost guard",
        enabled=True, requested=requested_hint, base_rows=len(base_rows), base_tier=lcfg.get("base_tier"),
        ops=list(lcfg.get("ops") or []), prompt_version=prompt_version, verify=bool(lcfg.get("verify", True)),
        backend=provider_label, model=eff_model, reasoning_effort=eff_effort if provider_label == "openai" else None,
        concurrency=concurrency, max_cost_usd=max_cost_usd, max_output_tokens=max_tokens,
        budget_state=str(paths["run_dir"] / "budget_state.json"),
    )

    raw_backend = _make_llm_backend(
        spec, paths, repo_root=repo_root, backend_kind=provider_label, model=eff_model,
        reasoning_effort=eff_effort, replay_file=overrides.get("replay_file"),
        replay_provider=overrides.get("replay_provider"), replay_model=overrides.get("replay_model"),
        max_output_tokens=max_tokens, llm_backend=overrides.get("llm_backend"),
    )
    llm_runtime = {
        "backend": provider_label, "model": str(getattr(raw_backend, "model", eff_model)),
        "reasoning_effort": eff_effort if provider_label == "openai" else None,
        "concurrency": concurrency, "max_output_tokens": max_tokens, "max_semantic_retries": max_retries,
    }
    guard = BudgetGuard(
        raw_backend, max_cost_usd=max_cost_usd, state_path=paths["run_dir"] / "budget_state.json",
        max_semantic_retries=max_retries, max_output_tokens=max_tokens, resume=True,
    )
    progress.emit(stage, "budget_guard_ready", max_cost_usd=guard.max_cost_usd, spent_usd=guard.spent_usd,
                  remaining_usd=guard.remaining_usd(), backend=llm_runtime["backend"], model=llm_runtime["model"])

    stage_cfg = {"llm_perturbation": lcfg}
    replay_sha = None
    if provider_label == "replay":
        rf = overrides.get("replay_file") or llm_cfg.get("replay_file")
        if rf:
            rf_path = _resolve_config_path(str(rf), repo_root)
            if rf_path.exists():
                replay_sha = _sha256_file(rf_path)
    backend_name = str(getattr(raw_backend, "name", provider_label))
    build_key = _stage_build_key(
        "llm", stage_cfg, seed, backend=backend_name, model=llm_runtime["model"] or "",
        reasoning_effort=llm_runtime["reasoning_effort"] or "", no_llm=False, code_root=repo_root,
    )
    deps = hash_payload({
        "base_rows": base_fp, "deterministic_rows": det_fp,
        "prompt_version": prompt_version, "verify_prompt_version": verify_prompt_version,
        "replay_file_sha256": replay_sha,
    })
    ckpt = HashedCheckpoint(paths["stage_checkpoint_dir"], build_key, "llm_strength",
                            deps_hash=deps, progress=progress, enabled=True)
    progress.emit(
        stage, "checkpoint_ready", build_key=build_key, deps_hash=deps[:16],
        checkpoint_dir=str(ckpt.directory), checkpointed=True,
        prompt_version=prompt_version, verify_prompt_version=verify_prompt_version,
    )

    rows, info = build_llm_strength_tier_rows(
        guard, anchors, base_rows, langs, cfg, seed, deterministic_neg_rows=det_rows,
        calls=calls, failures=failures, concurrency=concurrency, no_llm=False,
        max_output_tokens=max_tokens, progress=progress, checkpoint=ckpt,
    )
    info = copy.deepcopy(info)
    usage_summary = _usage_summary(calls, failures)
    budget_stopped = bool(guard.stopped or info.get("budget_stopped"))
    stop_reason = guard.stop_reason or info.get("budget_stop_reason")
    budget = {
        "configured": True,
        "max_cost_usd": guard.max_cost_usd,
        "spent_usd": guard.spent_usd,
        "remaining_usd": guard.remaining_usd(),
        "reserved_inflight_usd": guard.reserved_usd,
        "recorded_calls_cost_usd": usage_summary["cost_usd"],
        "budget_stopped": budget_stopped,
        "stop_reason": stop_reason,
        "denied_calls": guard.denied_calls,
        "calls_made_via_guard": guard.calls_made,
        "cached_hits_via_guard": guard.cached_hits,
        "budget_state": str(paths["run_dir"] / "budget_state.json"),
        "note": (
            "Hard guard: a live call is refused before submission when spent + reserved in-flight + conservative "
            "call upper bound would exceed max_cost_usd. spent_usd is cumulative live cost for this run_id "
            "(persisted in budget_state.json, loaded on resume); recorded_calls_cost_usd sums usage.json calls "
            "(including checkpoint-restored calls; cached responses cost 0). Partial budget stop preserves all "
            "generated rows and logs shortfall; resume with the same run_id (and a sufficient cap) via the LLM "
            "response cache/checkpoints or rerun with a new run_id/new output dir."
        ),
    }
    elapsed = time.time() - t0
    requested = int(info.get("total_requested", 0) or 0)
    generated = len(rows)
    shortfall = int(info.get("total_shortfall", 0) or 0)
    rows_per_sec = round(generated / elapsed, 3) if elapsed > 0 else None
    stage_state = "partial_budget_stop" if budget_stopped else "done"
    if budget_stopped:
        progress.emit(
            stage, "budget_stop", message="LLM generation stopped gracefully at the cost cap",
            reason=stop_reason, requested=requested, generated=generated, shortfall=shortfall,
            spent_usd=budget["spent_usd"], max_cost_usd=budget["max_cost_usd"], denied_calls=guard.denied_calls,
            recorded_calls_cost_usd=budget["recorded_calls_cost_usd"], calls=len(calls), failures=len(failures),
        )
    summary = {
        "stage": stage, "enabled": True, "requested": requested, "generated": generated,
        "shortfall": shortfall, "status": stage_state, "info": info, "usage": usage_summary,
        "budget": budget, "runtime": llm_runtime,
        "checkpoint_dir": str(ckpt.directory), "build_key": build_key, "deps_hash": deps,
        "prompt_version": prompt_version, "verify_prompt_version": verify_prompt_version,
        "replay_file_sha256": replay_sha, "rows_per_sec": rows_per_sec,
        "calls_file": str(paths["run_dir"] / "stages" / "llm_calls.jsonl"),
        "failures_file": str(paths["run_dir"] / "stages" / "llm_failures.jsonl"),
    }
    _write_jsonl(paths["run_dir"] / "stages" / "llm_calls.jsonl", calls)
    _write_jsonl(paths["run_dir"] / "stages" / "llm_failures.jsonl", failures)
    _atomic_write_json(paths["run_dir"] / "stages" / "llm_summary.json", summary)
    progress.emit(
        stage, "stage_done", message="LLM stage complete" if not budget_stopped else "LLM stage partially complete (budget stop)",
        requested=requested, generated=generated, shortfall=shortfall, calls=len(calls),
        failures=len(failures), cost_usd=usage_summary["cost_usd"], budget_spent_usd=budget["spent_usd"],
        max_cost_usd=budget["max_cost_usd"], budget_stopped=budget_stopped,
        llm_calls=len(calls), elapsed_sec=round(elapsed, 3), rows_per_sec=rows_per_sec,
    )
    stage_status.finish(
        stage, stage_state, elapsed_sec=elapsed, requested=requested, generated=generated,
        shortfall=shortfall, cost_usd=usage_summary["cost_usd"], budget_spent_usd=budget["spent_usd"],
        max_cost_usd=budget["max_cost_usd"], budget_stopped=budget_stopped,
        calls=len(calls), failures=len(failures), checkpoint_dir=str(ckpt.directory),
        rows_per_sec=rows_per_sec,
    )
    return {"rows": rows, "info": info, "usage": usage_summary, "budget": budget, "runtime": llm_runtime,
            "calls": calls, "failures": failures, "summary": summary,
            "prompt_version": prompt_version, "verify_prompt_version": verify_prompt_version}


# ------------------------------------------------------------------------------------------------
# RTT stage (per-document checkpointing + wall-time cap)
# ------------------------------------------------------------------------------------------------


def _rtt_requested_per_doc(rcfg: dict[str, Any]) -> int:
    if isinstance(rcfg.get("types"), dict):
        return int(rtt_typed_requested_per_doc(rcfg))
    return int(rcfg.get("count", 0) or 0)


def _rtt_pivots_list(rcfg: dict[str, Any]) -> list[str]:
    pivots: list[str] = []
    if isinstance(rcfg.get("types"), dict):
        for _name, entry in rcfg["types"].items():
            if not entry.get("enabled", True):
                continue
            for p in entry.get("pivots") or []:
                if p not in pivots:
                    pivots.append(str(p))
    else:
        pivots = [str(p) for p in (rcfg.get("pivots") or [])]
    return pivots


def _agg_rtt_detail(field: str, doc_infos: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    agg: dict[str, dict[str, Any]] = {}
    for st in doc_infos.values():
        for k, det in (st.get(field) or {}).items():
            if not isinstance(det, dict):
                continue
            ag = agg.setdefault(k, {
                "requested": 0, "generated": 0, "shortfall": 0, "attempts_total": 0,
                "skip_counts": {}, "segments_generated": 0,
            })
            for f in ("requested", "generated", "shortfall", "attempts_total", "segments_generated"):
                if _is_int(det.get(f)):
                    ag[f] += int(det[f])
            for sk, sv in (det.get("skip_counts") or {}).items():
                if _is_int(sv):
                    ag["skip_counts"][str(sk)] = int(ag["skip_counts"].get(str(sk), 0)) + int(sv)
    for ag in agg.values():
        ag["skip_counts"] = dict(sorted(ag["skip_counts"].items()))
    return {k: agg[k] for k in sorted(agg)}


def _merge_rtt_infos(
    cfg: dict[str, Any], rcfg: dict[str, Any], docs_plan: list[dict[str, Any]], doc_infos: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]], *, requested_per_doc: int, cache_dir: Path, cap_sec: float | None,
    elapsed_sec: float, skipped_doc_ids: list[str], resumed_docs: int, processed_this_run: int,
    active: bool,
) -> dict[str, Any]:
    """Aggregate per-document RTT builder outputs into one stage info object."""
    total_docs = len(docs_plan)
    overall_requested = (requested_per_doc * total_docs) if active else 0
    pivots = _rtt_pivots_list(rcfg)
    info: dict[str, Any] = {
        "enabled": bool(rcfg["enabled"]),
        "count": requested_per_doc,
        "base_tier": rcfg["base_tier"],
        "provider": rcfg["provider"],
        "pivots": pivots,
        "config": dict(rcfg),
        "docs_total": total_docs,
        "docs_covered": sum(1 for st in doc_infos.values() if int(st.get("generated", 0) or 0) > 0),
        "total_requested": overall_requested if active else 0,
        "total_generated": len(rows),
        "total_shortfall": max(0, (overall_requested if active else 0) - len(rows)),
        "attempts_total": sum(int(st.get("attempts_total", 0) or 0) for st in doc_infos.values()),
        "skip_counts": {},
        "by_pivot": {},
        "by_lang": {},
        "by_base_tier": {},
        "model_versions": {},
        "cache": {"hits": 0, "misses": 0, "dir": str(cache_dir)},
        "per_doc": {},
        "cost_usd": 0.0,
        "note": "",
        "docs_processed_this_run": int(processed_this_run),
        "docs_resumed_from_checkpoint": int(resumed_docs),
        "docs_skipped_time_cap": len(skipped_doc_ids),
        "skipped_doc_ids_time_cap": list(skipped_doc_ids[:50]),
        "wall_time_cap_sec": cap_sec,
        "wall_time_cap_hours": (round(cap_sec / 3600.0, 6) if cap_sec is not None else None),
        "time_cap_reached": bool(skipped_doc_ids),
        "elapsed_sec": round(float(elapsed_sec), 3),
    }
    selection = rcfg.get("selection") if isinstance(rcfg.get("selection"), dict) else None
    typed = isinstance(rcfg.get("types"), dict)
    if selection is not None:
        enabled_types = [str(e["type"]) for _n, e in rcfg["types"].items() if e.get("enabled", True)]
        p_count = sum(int(t["count"]) for t in selection["density_tiers"].values())
        info.update({
            "selection": True, "selection_config": dict(selection), "plans_per_doc": p_count,
            "enabled_types": enabled_types, "max_attempts_per_row": int(rcfg.get("max_attempts_per_row", 12)),
            "by_type": {}, "by_hops": {}, "by_pivot_chain": {}, "by_density_tier": {},
            "by_segment_count": {}, "type_stats": {}, "hop_stats": {}, "tier_stats": {},
            "segment_stats": {}, "plan_pairing": {},
        })
    elif typed:
        info.update({
            "max_attempts_per_row": int(rcfg.get("max_attempts_per_row", 12)),
            "by_type": {}, "by_hops": {}, "by_pivot_chain": {}, "type_stats": {}, "hop_stats": {},
        })
    elif "max_attempts_per_row" in rcfg:
        info["max_attempts_per_row"] = int(rcfg["max_attempts_per_row"])

    by_pivot: Counter[str] = Counter()
    by_lang: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_type_c: Counter[str] = Counter()
    by_hops_c: Counter[str] = Counter()
    by_chain_c: Counter[str] = Counter()
    by_density_c: Counter[str] = Counter()
    by_segment_c: Counter[str] = Counter()
    for r in rows:
        rblk = (r.get("annotations") or {}).get("rtt") or {}
        by_pivot[str(rblk.get("pivot"))] += 1
        by_lang[str(r.get("lang"))] += 1
        by_tier[str(r.get("base_tier"))] += 1
        by_type_c[str(rblk.get("rtt_type"))] += 1
        by_hops_c[str(rblk.get("hops"))] += 1
        by_chain_c["->".join(str(p) for p in (rblk.get("pivot_chain") or []))] += 1
        by_density_c[str(rblk.get("density_tier"))] += 1
        by_segment_c[str(rblk.get("segment_count"))] += 1
    info["by_pivot"] = dict(sorted(by_pivot.items()))
    info["by_lang"] = dict(sorted(by_lang.items()))
    info["by_base_tier"] = dict(sorted(by_tier.items()))
    if selection is not None or typed:
        info["by_type"] = dict(sorted(by_type_c.items()))
        info["by_hops"] = dict(sorted(by_hops_c.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0))
        info["by_pivot_chain"] = dict(sorted(by_chain_c.items()))
        info["type_stats"] = _agg_rtt_detail("by_type", doc_infos)
        info["hop_stats"] = _agg_rtt_detail("by_hops", doc_infos)
    if selection is not None:
        info["by_density_tier"] = dict(sorted(by_density_c.items()))
        info["by_segment_count"] = {
            k: by_segment_c[k] for k in sorted(by_segment_c, key=lambda x: int(x) if x.isdigit() else 0)
        }
        info["tier_stats"] = _agg_rtt_detail("by_density_tier", doc_infos)
        info["segment_stats"] = _agg_rtt_detail("by_segment_count", doc_infos)
        # Plan pairing / exact-plan coverage across all expected doc plans (partial included).
        expected_types = Counter(str(e["type"]) for _n, e in rcfg["types"].items() if e.get("enabled", True))
        rows_by_doc_plan: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in rows:
            rblk = (r.get("annotations") or {}).get("rtt") or {}
            rows_by_doc_plan.setdefault((str(r.get("doc_id")), str(rblk.get("selection_plan_id"))), []).append(r)
        plans_total = plans_complete = plans_partial = plans_missing = 0
        rows_per_plan_counts: Counter[str] = Counter()
        type_plan_expected: Counter[str] = Counter()
        type_plan_present: Counter[str] = Counter()
        for dp in docs_plan:
            did = str(dp["doc_id"])
            for pdef in selection_plan_defs(rcfg, did):
                plans_total += 1
                pid = str(pdef["selection_plan_id"])
                prows = rows_by_doc_plan.get((did, pid), [])
                rows_per_plan_counts[str(len(prows))] += 1
                actual_types = Counter(
                    str(((r.get("annotations") or {}).get("rtt") or {}).get("rtt_type")) for r in prows
                )
                for t in expected_types:
                    type_plan_expected[t] += 1
                for t in actual_types:
                    type_plan_present[t] += 1
                if not prows:
                    plans_missing += 1
                elif actual_types == expected_types:
                    plans_complete += 1
                else:
                    plans_partial += 1
        info["plan_pairing"] = {
            "plans_total": plans_total, "plans_complete": plans_complete,
            "plans_partial": plans_partial, "plans_missing": plans_missing,
            "exact_plan_coverage": round(plans_complete / plans_total, 6) if plans_total else 0.0,
            "enabled_types": [str(e["type"]) for _n, e in rcfg["types"].items() if e.get("enabled", True)],
            "by_plan_generated_rows": dict(sorted(rows_per_plan_counts.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0)),
            "by_type_plan_coverage": {
                t: {
                    "plans_total": int(type_plan_expected[t]),
                    "plans_with_row": int(type_plan_present[t]),
                    "coverage": round(type_plan_present[t] / type_plan_expected[t], 6) if type_plan_expected[t] else 0.0,
                }
                for t in sorted(expected_types)
            },
        }

    agg_skip: Counter[str] = Counter()
    model_versions: dict[str, str] = {}
    cache_hits = cache_misses = 0
    clean_per_doc: dict[str, dict[str, Any]] = {}
    for dp in docs_plan:
        did = str(dp["doc_id"])
        if did not in doc_infos:
            continue
        st = copy.deepcopy(doc_infos[did])
        stage_models = st.pop("_stage_models", None) or {}
        stage_cache = st.pop("_stage_cache", None) or {}
        clean_per_doc[did] = st
        agg_skip.update({str(k): int(v) for k, v in (st.get("skip_counts") or {}).items()})
        for k, v in {**(st.get("models") or {}), **stage_models}.items():
            model_versions.setdefault(str(k), str(v))
        cinfo = {**(st.get("cache") or {}), **stage_cache}
        cache_hits += int(cinfo.get("hits", 0) or 0)
        cache_misses += int(cinfo.get("misses", 0) or 0)
    info["per_doc"] = clean_per_doc
    for r in rows:
        for k, v in (((r.get("annotations") or {}).get("rtt") or {}).get("models") or {}).items():
            model_versions.setdefault(str(k), str(v))
    info["skip_counts"] = dict(sorted(agg_skip.items()))
    info["model_versions"] = dict(sorted(model_versions.items()))
    info["cache"] = {"hits": cache_hits, "misses": cache_misses, "dir": str(cache_dir)}

    note = (
        "Local round-trip-translation negatives generated one document at a time with per-document checkpoints. "
        "Rows are pending audit (rtt_generated_pending_audit), carry no typed MQM errors/scores and are never gold. "
    )
    if not active:
        note = "rtt_perturbation disabled/zero: 0 RTT rows generated, no local Argos calls."
    elif skipped_doc_ids:
        note += (
            f" Wall-time cap reached: {len(skipped_doc_ids)} of {total_docs} documents were not started in this "
            "invocation; completed documents are checkpointed for resume."
        )
    info["note"] = note
    return info


def _stage_rtt(
    spec: dict[str, Any], conv: dict[str, Any], det: dict[str, Any], llm: dict[str, Any], *,
    progress: RunProgress, stage_status: StageStatus, paths: dict[str, Path], repo_root: Path, seed: int,
    base_fp: str, det_fp: str, llm_fp: str, overrides: dict[str, Any],
) -> dict[str, Any]:
    stage = "rtt"
    cfg = spec["cfg"]
    pilot = spec["pilot"]
    anchors = conv["anchors"]
    base_rows = conv["human_rows"]
    langs = list(cfg["languages"])
    det_rows = det["rows"]
    llm_rows = llm["rows"]
    rcfg = cfg["rtt_perturbation"]
    stage_status.start(stage)
    t0 = time.time()
    docs_plan = _eligible_rtt_bases(base_rows, str(rcfg.get("base_tier", "better")))
    requested_per_doc = _rtt_requested_per_doc(rcfg)
    active = bool(rcfg.get("enabled")) and requested_per_doc > 0 and bool(docs_plan)
    overall_requested = requested_per_doc * len(docs_plan) if active else 0

    cap_sec: float | None
    if overrides.get("rtt_time_cap_sec") is not None:
        cap_sec = float(overrides["rtt_time_cap_sec"])
    elif overrides.get("rtt_max_hours") is not None:
        cap_sec = float(overrides["rtt_max_hours"]) * 3600.0
    elif pilot.get("rtt_cap_hours") is not None:
        cap_sec = float(pilot["rtt_cap_hours"]) * 3600.0
    else:
        cap_sec = None
    if cap_sec is not None and cap_sec < 0:
        raise ValueError("RTT wall-time cap must be >= 0")

    types_desc = {
        str(k): {"type": str(v.get("type")), "enabled": bool(v.get("enabled", True))}
        for k, v in (rcfg.get("types") or {}).items()
    } if isinstance(rcfg.get("types"), dict) else {}
    progress.emit(
        stage, "stage_start", message="local RTT negatives (per-document checkpoints)",
        enabled=bool(rcfg.get("enabled")), active=active, base_tier=rcfg.get("base_tier"),
        provider=rcfg.get("provider"), types=types_desc,
        requested_per_doc=requested_per_doc, docs_total=len(docs_plan), requested=overall_requested,
        wall_time_cap_sec=cap_sec,
        wall_time_cap_hours=(round(cap_sec / 3600.0, 6) if cap_sec is not None else None),
        cache_dir=str(paths["rtt_cache_dir"]), cost_usd=0.0,
    )

    if not active:
        reason = (
            "rtt_perturbation.enabled=false" if not rcfg.get("enabled") else
            "rtt requested_per_doc=0" if requested_per_doc <= 0 else "no eligible RTT documents"
        )
        rows, info = build_rtt_rows(
            anchors, base_rows, langs, cfg, seed, deterministic_neg_rows=det_rows, llm_neg_rows=llm_rows,
            translator=None, cache_dir=paths["rtt_cache_dir"], argos_packages_dir=paths["argos_packages_dir"],
            progress=progress,
        )
        info = copy.deepcopy(info)
        info.setdefault("docs_total", len(docs_plan))
        info.setdefault("docs_processed_this_run", 0)
        info.setdefault("docs_resumed_from_checkpoint", 0)
        info.setdefault("docs_skipped_time_cap", 0)
        info.setdefault("time_cap_reached", False)
        info["wall_time_cap_sec"] = cap_sec
        info["wall_time_cap_hours"] = round(cap_sec / 3600.0, 6) if cap_sec is not None else None
        info["elapsed_sec"] = round(time.time() - t0, 3)
        elapsed = time.time() - t0
        summary = {
            "stage": stage, "active": False, "reason": reason, "requested": 0, "generated": 0,
            "shortfall": 0, "wall_time_cap_sec": cap_sec, "time_cap_reached": False, "info": info,
            "checkpoint_dir": None, "build_key": None,
        }
        _atomic_write_json(paths["run_dir"] / "stages" / "rtt_summary.json", summary)
        progress.emit(stage, "stage_done", message=f"RTT stage skipped ({reason})", requested=0, generated=0,
                      shortfall=0, elapsed_sec=round(elapsed, 3), cost_usd=0.0)
        stage_status.finish(stage, "skipped", elapsed_sec=elapsed, requested=0, generated=0, shortfall=0,
                            reason=reason)
        return {"rows": rows, "info": info, "summary": summary}

    stage_cfg = {"rtt_perturbation": rcfg, "triplets_rtt_negatives_per_positive": cfg["triplets"].get("rtt_negatives_per_positive")}
    build_key = _stage_build_key("rtt", stage_cfg, seed, code_root=repo_root)
    deps = hash_payload({"base_rows": base_fp, "deterministic_rows": det_fp, "llm_rows": llm_fp})
    ckpt = HashedCheckpoint(paths["stage_checkpoint_dir"], build_key, "rtt",
                            deps_hash=deps, progress=progress, enabled=True)
    progress.emit(stage, "checkpoint_ready", build_key=build_key, deps_hash=deps[:16],
                  checkpoint_dir=str(ckpt.directory), checkpointed=True)

    # Index deterministic/LLM rows by base record id so per-document builder calls receive only the
    # rows that can contribute to that document's per-base uniqueness set (keeps per-doc calls cheap).
    det_by_base: dict[str, list[dict[str, Any]]] = {}
    for r in det_rows:
        det_by_base.setdefault(str(r.get("base_record_id")), []).append(r)
    llm_by_base: dict[str, list[dict[str, Any]]] = {}
    for r in llm_rows:
        llm_by_base.setdefault(str(r.get("base_record_id")), []).append(r)

    clock = overrides.get("rtt_clock") or overrides.get("clock") or time.time
    deadline_start = float(clock())
    translator = overrides.get("rtt_translator")
    translator_factory = overrides.get("rtt_translator_factory")
    rows: list[dict[str, Any]] = []
    doc_infos: dict[str, dict[str, Any]] = {}
    skipped_doc_ids: list[str] = []
    resumed_docs = 0
    processed_this_run = 0
    t_cap_event_emitted = False

    for doc_idx, doc_plan in enumerate(docs_plan):
        if cap_sec is not None:
            now_elapsed = float(clock()) - deadline_start
            if now_elapsed >= cap_sec:
                skipped_doc_ids = [str(dp["doc_id"]) for dp in docs_plan[doc_idx:]]
                if not t_cap_event_emitted:
                    t_cap_event_emitted = True
                    progress.emit(
                        stage, "time_cap_reached", message="RTT wall-time cap reached; stopping gracefully with partial rows",
                        doc_index=doc_idx + 1, docs_total=len(docs_plan), docs_processed=doc_idx,
                        generated_total=len(rows), requested_total=overall_requested,
                        percent=round(100.0 * len(rows) / overall_requested, 2) if overall_requested else 0.0,
                        shortfall_total=max(0, overall_requested - len(rows)),
                        elapsed_sec=round(now_elapsed, 3), cap_sec=cap_sec,
                        docs_skipped=len(skipped_doc_ids),
                    )
                progress.emit(
                    stage, "doc_skipped_time_cap", doc_id=doc_plan["doc_id"], lang=doc_plan["lang"],
                    doc_index=doc_idx + 1, docs_total=len(docs_plan),
                    docs_skipped=len(skipped_doc_ids), generated_total=len(rows),
                    requested_total=overall_requested,
                )
                break
        did = str(doc_plan["doc_id"])
        lang = str(doc_plan["lang"])
        base_ids_doc = [str(b["record_id"]) for b in doc_plan["bases"]]
        doc_det_rows = [r for bid in base_ids_doc for r in det_by_base.get(bid, [])]
        doc_llm_rows = [r for bid in base_ids_doc for r in llm_by_base.get(bid, [])]
        saved = ckpt.load_unit(did)
        if saved is not None and isinstance(saved.get("rows"), list) and isinstance(saved.get("doc_info"), dict):
            done_rows = copy.deepcopy(saved["rows"])
            doc_rows = done_rows
            rows.extend(done_rows)
            resume_info = copy.deepcopy(saved["doc_info"])
            doc_infos[did] = resume_info
            resumed_docs += 1
            progress.emit(
                stage, "checkpoint_hit", doc_id=did, lang=lang, doc_index=doc_idx + 1,
                docs_total=len(docs_plan), rows_doc=len(doc_rows), generated_total=len(rows),
                requested_total=overall_requested,
                percent=round(100.0 * len(rows) / overall_requested, 2) if overall_requested else 0.0,
            )
            continue
        if translator is None:
            if translator_factory is not None:
                translator = translator_factory()
            else:
                translator = ArgosTranslator(packages_dir=paths["argos_packages_dir"])
        progress.emit(
            stage, "doc_work_start", doc_id=did, lang=lang, doc_index=doc_idx + 1,
            docs_total=len(docs_plan), generated_total=len(rows), requested_total=overall_requested,
            percent=round(100.0 * len(rows) / overall_requested, 2) if overall_requested else 0.0,
            docs_resumed=resumed_docs,
        )
        doc_rows, doc_full_info = build_rtt_rows(
            anchors, doc_plan["bases"], langs, cfg, seed,
            deterministic_neg_rows=doc_det_rows, llm_neg_rows=doc_llm_rows,
            translator=translator, cache_dir=paths["rtt_cache_dir"],
            argos_packages_dir=paths["argos_packages_dir"], progress=progress,
        )
        doc_info = copy.deepcopy((doc_full_info.get("per_doc") or {}).get(did) or {})
        doc_info["_stage_models"] = copy.deepcopy(doc_full_info.get("model_versions") or {})
        doc_info["_stage_cache"] = copy.deepcopy(doc_full_info.get("cache") or {})
        ckpt.save_unit(did, {
            "rows_count": len(doc_rows), "rows": doc_rows, "doc_info": doc_info,
            "doc_id": did, "lang": lang,
        })
        rows.extend(doc_rows)
        doc_infos[did] = doc_info
        processed_this_run += 1
        progress.emit(
            stage, "doc_done", doc_id=did, lang=lang, doc_index=doc_idx + 1, docs_total=len(docs_plan),
            rows_doc=len(doc_rows), generated_total=len(rows), requested_total=overall_requested,
            shortfall_total=max(0, overall_requested - len(rows)),
            percent=round(100.0 * len(rows) / overall_requested, 2) if overall_requested else 0.0,
        )

    elapsed = time.time() - t0
    info = _merge_rtt_infos(
        cfg, rcfg, docs_plan, doc_infos, rows, requested_per_doc=requested_per_doc,
        cache_dir=paths["rtt_cache_dir"], cap_sec=cap_sec, elapsed_sec=elapsed,
        skipped_doc_ids=skipped_doc_ids, resumed_docs=resumed_docs,
        processed_this_run=processed_this_run, active=active,
    )
    generated = len(rows)
    shortfall = int(info["total_shortfall"])
    rows_per_sec = round(generated / elapsed, 3) if elapsed > 0 else None
    status = "partial_time_cap" if skipped_doc_ids else "done"
    summary = {
        "stage": stage, "active": True, "requested": overall_requested, "generated": generated,
        "rows_per_sec": rows_per_sec,
        "shortfall": shortfall, "status": status, "docs_total": len(docs_plan),
        "docs_processed_this_run": processed_this_run, "docs_resumed_from_checkpoint": resumed_docs,
        "docs_skipped_time_cap": len(skipped_doc_ids),
        "wall_time_cap_sec": cap_sec,
        "wall_time_cap_hours": (round(cap_sec / 3600.0, 6) if cap_sec is not None else None),
        "time_cap_reached": bool(skipped_doc_ids), "info": info,
        "checkpoint_dir": str(ckpt.directory), "build_key": build_key, "deps_hash": deps,
    }
    _atomic_write_json(paths["run_dir"] / "stages" / "rtt_summary.json", summary)
    if skipped_doc_ids:
        progress.emit(
            stage, "partial_stop", message="RTT stage stopped at wall-time cap; partial rows preserved and checkpointed",
            requested=overall_requested, generated=generated, shortfall=shortfall,
            docs_total=len(docs_plan), docs_processed=len(doc_infos),
            docs_skipped=len(skipped_doc_ids), docs_resumed=resumed_docs,
            wall_time_cap_sec=cap_sec, time_cap_reached=True, elapsed_sec=round(elapsed, 3),
        )
    progress.emit(
        stage, "stage_done", message="RTT stage complete" if not skipped_doc_ids else "RTT stage partial (time cap)",
        requested=overall_requested, generated=generated, shortfall=shortfall,
        docs_total=len(docs_plan), docs_covered=info["docs_covered"],
        docs_processed=processed_this_run, docs_resumed=resumed_docs, docs_skipped=len(skipped_doc_ids),
        time_cap_reached=bool(skipped_doc_ids), wall_time_cap_sec=cap_sec,
        checkpoint_dir=str(ckpt.directory), elapsed_sec=round(elapsed, 3), cost_usd=0.0,
        rows_per_sec=rows_per_sec,
    )
    stage_status.finish(
        stage, status, elapsed_sec=elapsed, requested=overall_requested, generated=generated,
        shortfall=shortfall, docs_total=len(docs_plan), docs_covered=info["docs_covered"],
        docs_processed=processed_this_run, docs_resumed=resumed_docs, docs_skipped=len(skipped_doc_ids),
        time_cap_reached=bool(skipped_doc_ids), wall_time_cap_sec=cap_sec,
        checkpoint_dir=str(ckpt.directory), rows_per_sec=rows_per_sec,
    )
    return {"rows": rows, "info": info, "summary": summary}


# ------------------------------------------------------------------------------------------------
# Finalization (pilot-specific, human-only, standard artifact layout)
# ------------------------------------------------------------------------------------------------


def _dataset_signature(spec: dict[str, Any], base_info: dict[str, Any], base_cfg: dict[str, Any],
                       llm_stage: dict[str, Any]) -> str:
    cfg = spec["cfg"]
    base_manifest = base_info["manifest"]
    payload = {
        "schema": "orchestrated_pipeline_signature_v1",
        "name": cfg["name"],
        "languages": list(cfg["languages"]),
        "seed": int(cfg["seed"]),
        "base": {
            "pool_hash": (base_manifest.get("selection") or {}).get("pool_hash"),
            "target_anchors": int(base_cfg["target_anchors"]),
            "languages": list(base_cfg["languages"]),
            "min_words": int(base_cfg["acquisition"]["min_words"]),
            "max_words": int(base_cfg["acquisition"]["max_words"]),
        },
        "multi_perturbation": cfg["multi_perturbation"],
        "llm_perturbation": cfg["llm_perturbation"],
        "llm_runtime": {
            "enabled": bool(llm_stage.get("runtime", {}).get("backend") not in (None, "none")),
            "backend": llm_stage.get("runtime", {}).get("backend"),
            "model": llm_stage.get("runtime", {}).get("model"),
            "reasoning_effort": llm_stage.get("runtime", {}).get("reasoning_effort"),
            "max_output_tokens": llm_stage.get("runtime", {}).get("max_output_tokens"),
            "prompt_version": llm_stage.get("prompt_version"),
            "verify_prompt_version": llm_stage.get("verify_prompt_version"),
            "replay_file_sha256": (llm_stage.get("summary") or {}).get("replay_file_sha256"),
        },
        "rtt_perturbation": cfg["rtt_perturbation"],
        "triplets": cfg["triplets"],
        "evaluation": cfg["evaluation"],
    }
    return hash_payload(payload)


def _build_groups_block(rows: list[dict[str, Any]], docs_out: list[dict[str, Any]],
                        doc_group_ids: dict[str, dict[str, list[str]]]) -> dict[str, Any]:
    group_counts = {g: 0 for g in CANDIDATE_GROUPS}
    for r in rows:
        g = r.get("group") or CANDIDATE_GROUP_BY_KIND.get(str(r.get("candidate_kind")))
        if g in CANDIDATE_GROUPS:
            group_counts[g] += 1
    per_doc_counts = {g: [len(doc_group_ids[str(d["doc_id"])][g]) for d in docs_out] for g in CANDIDATE_GROUPS}

    def _count_stats(vals: list[int]) -> dict[str, Any]:
        ss = sorted(int(v) for v in vals)
        if not ss:
            return {"min": 0, "median": 0, "max": 0, "total": 0, "mean": 0.0, "docs": 0}
        return {
            "min": ss[0], "median": ss[len(ss) // 2], "max": ss[-1], "total": sum(ss),
            "mean": round(sum(ss) / len(ss), 4), "docs": len(ss),
        }

    subset_files = {
        g: f"{SUBSET_DIR}/{g}.jsonl" for g in CANDIDATE_GROUPS if group_counts[g] > 0
    }
    docs_with = {g: sum(1 for c in per_doc_counts[g] if c > 0) for g in CANDIDATE_GROUPS}
    return {
        "order": list(CANDIDATE_GROUPS),
        "definitions": copy.deepcopy(GROUP_DEFINITIONS),
        "counts": group_counts,
        "docs_with_items": docs_with,
        "per_doc_count_stats": {g: _count_stats(per_doc_counts[g]) for g in CANDIDATE_GROUPS},
        "subset_files": subset_files,
        "document_groups_file": DOCUMENT_GROUPS_FILE,
        "empty_groups": [g for g in CANDIDATE_GROUPS if group_counts[g] == 0],
        "note": (
            "Each non-empty group is written as subsets/<group>.jsonl and is an exact deterministic-order "
            "partition of candidates.jsonl. This orchestrated pipeline is human-only: BETTER is skipped, so the "
            "canonical 'better' group is always empty and has no subset file; triplets use human sources/positives only."
        ),
    }


def _artifact_file_entry(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    if rows is not None:
        entry["rows"] = int(rows)
    return entry


def _count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def _render_pilot_license(manifest: dict[str, Any]) -> str:
    langs = ", ".join(manifest["languages"])
    return (
        "# Data license and attribution\n\n"
        f"The documents, candidates and triplets in this dataset are derived from Wikipedia articles in these language "
        f"editions ({langs}), licensed under **Creative Commons Attribution-ShareAlike 4.0 International "
        "(CC BY-SA 4.0)** (https://creativecommons.org/licenses/by-sa/4.0/).\n\n"
        "Attribution: Wikipedia contributors; per-language article titles, URLs and revision IDs are recorded in "
        "`anchors.jsonl`, `documents.jsonl`, `manifest.json` and on every triplet (`source_url`, `source_revision_id`, "
        "`target_url`, `target_revision_id`). Human translations are the current Wikipedia article revisions at "
        "acquisition time (plain-text extracts via the MediaWiki API), not CX raw-MT pairs. Changes: candidate texts "
        "were perturbed by this pipeline to create negative candidates. Positive/source candidates are unmodified "
        "human Wikipedia translations (plus the English anchor reference). The BETTER/improve stage was skipped: this "
        "dataset is human-only and contains no LLM-improved positive rows.\n\n"
        "Negative candidates include deterministic rule-based perturbations (gold_by_construction MQM errors/scores) "
        "and, when generated, LLM-perturbed rows (label_status=llm_generated_pending_audit; requested labels are "
        "mechanically verified and pending independent audit, NOT gold) and local Argos round-trip-translation rows "
        "(candidate_kind=rtt_perturbed, label_status=rtt_generated_pending_audit; exact replayable segment "
        "replacements, no typed MQM errors/scores, pending audit, NOT gold).\n\n"
        "Any redistribution of the text (including `reader.html` excerpts) must preserve attribution and the "
        "CC BY-SA 4.0 license.\n"
    )


def _render_pilot_report(manifest: dict[str, Any], files_info: dict[str, Any], base_info: dict[str, Any]) -> str:
    counts = manifest["counts"]
    cfg = manifest["config"]
    pilot = manifest["pilot"]
    negs = manifest["negatives"]
    det_info = negs.get("multi_perturbation") or {}
    llm_info = negs.get("llm_perturbation") or {}
    rtt_info = negs.get("rtt_perturbation") or {}
    lines: list[str] = []
    lines.append(f"# Triplet dataset report - {manifest['name']}")
    lines.append("")
    lines.append(
        f"- Created: {manifest['created_utc']} - pipeline v{manifest['pipeline_version']} - schema "
        f"{manifest['schema_version']} - seed {manifest['seed']} - runner `{RUNNER_NAME}` (run id `{pilot['run_id']}`)"
    )
    lines.append(f"- **Languages:** {', '.join('`' + lg + '`' for lg in manifest['languages'])} (anchor language `en`; ordered pairs `s->t`, `s!=t`)")
    lines.append(
        f"- **Anchors:** {counts['total_anchors']} - **documents:** {counts['total_documents']} (anchor x language) - "
        f"**candidate rows:** {counts['total_candidates']} - **triplets:** {counts['total_triplets']}"
    )
    lines.append(
        "- **Human-only / BETTER skipped:** `triplets.source_roles` and `triplets.positive_tiers` are `['human']`; the "
        "BETTER improvement stage was intentionally skipped (no improve calls, no `better` rows, no `better` subset, "
        "no BETTER triplets). English anchor docs are reference/source rows (`role='anchor'`), non-English human rows "
        "are `role='human'`; triplets use human positives/sources only."
    )
    lines.append("")
    lines.append("## Candidate groups / subsets")
    lines.append("")
    groups = manifest.get("groups") or {}
    gc = groups.get("counts") or {}
    lines.append("| group | rows | docs with items | subset file |")
    lines.append("|---|---:|---:|---|")
    for g in groups.get("order") or []:
        sub = (groups.get("subset_files") or {}).get(g, "-")
        lines.append(f"| `{g}` | {gc.get(g, 0)} | {(groups.get('docs_with_items') or {}).get(g, 0)} | `{sub}` |")
    lines.append("")
    lines.append("## Negatives")
    lines.append("")
    det_tiers = det_info.get("per_tier") or {}
    lines.append(
        f"- **Deterministic (gold_by_construction):** {det_info.get('total_generated', 0)}/"
        f"{det_info.get('total_requested', 0)} rows (shortfall {det_info.get('total_shortfall', 0)}, "
        f"attempts {det_info.get('attempts_total', 0)})."
    )
    for tname, st in det_tiers.items():
        lines.append(
            f"  - `{tname}`: errors {st.get('errors_range')}, {st.get('generated')}/{st.get('requested')} "
            f"(shortfall {st.get('shortfall')}, distinct_sentences={st.get('distinct_sentences')})"
        )
    lcfg = cfg.get("llm_perturbation") or {}
    lines.append(
        f"- **LLM perturbations (pending audit, not gold):** {llm_info.get('total_generated', 0)}/"
        f"{llm_info.get('total_requested', 0)} rows (shortfall {llm_info.get('total_shortfall', 0)}, "
        f"base_tier={llm_info.get('base_tier')}, prompt_version={pilot.get('prompt_versions', {}).get('perturb')}, "
        f"verify={lcfg.get('verify')})."
    )
    budget = pilot.get("llm_budget") or {}
    if llm_info.get("enabled") and not llm_info.get("no_llm"):
        lines.append(
            f"  - Budget: max `${budget.get('max_cost_usd')}`, cumulative live spent `${budget.get('spent_usd')}`, "
            f"remaining `${budget.get('remaining_usd')}`, stopped={budget.get('budget_stopped')}"
            + (f", reason: {budget.get('stop_reason')}" if budget.get("stop_reason") else "")
        )
    else:
        lines.append(f"  - LLM stage not active: `{llm_info.get('note', 'skipped')}`")
    cap = pilot.get("rtt_time_cap") or {}
    lines.append(
        f"- **RTT (pending audit, not gold):** {rtt_info.get('total_generated', 0)}/"
        f"{rtt_info.get('total_requested', 0)} rows (shortfall {rtt_info.get('total_shortfall', 0)}, "
        f"docs covered {rtt_info.get('docs_covered', 0)}/{rtt_info.get('docs_total', 0)}, "
        f"types={list((rtt_info.get('by_type') or {}).keys())}, "
        f"wall-time cap={cap.get('cap_hours')}h, reached={rtt_info.get('time_cap_reached')}, "
        f"documents skipped by cap={rtt_info.get('docs_skipped_time_cap', 0)})."
    )
    lines.append("")
    lines.append("## Stages and resume")
    lines.append("")
    lines.append("| stage | status | details |")
    lines.append("|---|---|---|")
    for st in pilot.get("stages") or []:
        details = {k: v for k, v in st.items() if k not in ("stage", "status") and v is not None}
        text = ", ".join(
            f"{k}={v}" for k, v in sorted(details.items()) if not isinstance(v, (dict, list))
        )
        lines.append(f"| `{st.get('stage')}` | `{st.get('status')}` | {text} |")
    lines.append("")
    lines.append(
        "- Base corpus: "
        + (
            f"reused existing complete corpus `{base_info.get('base_out_dir')}` (manifest sha256 "
            f"`{base_info.get('manifest_sha256')}`, pool hash `{base_info.get('pool_hash')}`)."
            if base_info.get("reused") else
            f"acquired/validated `{base_info.get('base_out_dir')}` (manifest sha256 `{base_info.get('manifest_sha256')}`, "
            f"pool hash `{base_info.get('pool_hash')}`)."
        )
    )
    lines.append(
        f"- Run artifacts: logs `{pilot.get('log_dir')}` (progress.jsonl, console.log, stages/), run dir "
        f"`{pilot.get('run_dir')}` (stage_status.json, budget_state.json, stage summaries), stage checkpoints "
        f"`{pilot.get('stage_checkpoint_dir')}`."
    )
    lines.append(
        "- Resume/extension: rerun the same command/run-id to resume from checkpoints/caches. Changing stage counts/"
        "tiers/ops/prompt version keys that stage's checkpoints differently (no silent mixing of old/new rows); "
        "existing final artifacts are replaced only for the same run-id + same config signature or with explicit "
        "`--overwrite`."
    )
    lines.append("")
    lines.append("## Triplets")
    lines.append("")
    samp = manifest.get("sampling") or {}
    lines.append(
        f"- sampled ordered pairs: {samp.get('n_pairs_sampled')} - triplets: {counts['total_triplets']} - "
        f"skipped combos: {len(samp.get('skipped_combos') or [])}"
    )
    lines.append(
        f"- triplets by negative group: {counts.get('by_triplet_negative_group')} - by complexity: "
        f"{counts.get('by_triplet_negative_complexity')}"
    )
    lines.append(
        "- Triple guards: deterministic negatives carry `gold_negative`; LLM and RTT negatives carry `llm_negative` / "
        "`rtt_negative` with pending-audit labels and never `gold_negative`."
    )
    lines.append("")
    lines.append("## Files and hashes")
    lines.append("")
    lines.append("| File | Rows | Bytes | SHA-256 |")
    lines.append("|---|---:|---:|---|")
    for fname, entry in files_info.items():
        lines.append(f"| `{fname}` | {entry.get('rows', '-')} | {entry['bytes']} | `{entry['sha256']}` |")
    lines.append("")
    lines.append("`manifest.json` and `REPORT.md` do not embed their own hashes; every other file in the dataset folder is listed in `manifest.files` and verified by `validate_pilot_output`.")
    lines.append("")
    lines.append("## Validation")
    lines.append("")
    lines.append("- Offline pilot validator: `synth_mqm.orchestrator.validate_pilot_output` (structural, counts, groups/subsets partition, labels/prefixes, triplet quotas, manifest file hashes, no BETTER rows/calls, no gold on LLM/RTT negatives).")
    lines.append(f"- Evaluation hook: `{pilot.get('evaluation_hook', {}).get('enabled')}` (plan written to `eval_plan.json`; no automatic network/paid calls).")
    lines.append("")
    return "\n".join(lines)


def _render_pilot_reader(manifest: dict[str, Any], triplets: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    from .reader import CSS, esc

    counts = manifest["counts"]
    pilot = manifest["pilot"]
    parts: list[str] = []
    parts.append("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    parts.append(f"<title>synth-mqm triplet dataset reader - {esc(manifest['name'])}</title><style>{CSS}</style></head><body>")
    parts.append("<header class='top'>")
    parts.append(f"<h1>synth-mqm triplet dataset reader - {esc(manifest['name'])}</h1>")
    parts.append(
        f"<p>Human-only orchestrated dataset - languages {esc(', '.join(manifest['languages']))} - "
        f"CC BY-SA 4.0 - created {esc(manifest['created_utc'])} - run id {esc(str(pilot.get('run_id')))}</p>"
    )
    parts.append(
        f"<p>BETTER stage: <b>skipped</b> (human-only sources/positives; no improve calls, no better rows) - "
        f"LLM negatives pending audit: {counts.get('llm_perturbed_total', 0)} - "
        f"RTT negatives pending audit: {counts.get('rtt_perturbed_total', 0)} - "
        f"deterministic negatives gold_by_construction: {counts.get('perturbed_total', 0)} - "
        f"triplets: {counts.get('total_triplets', 0)}</p>"
    )
    parts.append("</header><main>")
    parts.append("<section><h2>Summary</h2><ul>")
    parts.append(f"<li>Anchors: {counts['total_anchors']} - Documents: {counts['total_documents']}</li>")
    parts.append(f"<li>Candidates: {counts['total_candidates']} - Triplets: {counts['total_triplets']}</li>")
    for st in pilot.get("stages") or []:
        parts.append(f"<li>Stage <b>{esc(str(st.get('stage')))}</b>: {esc(str(st.get('status')))}</li>")
    parts.append("</ul></section>")
    parts.append("<section><h2>Sampled triplets</h2>")
    if not triplets:
        parts.append("<p>No triplets were emitted (see manifest sampling.skipped_combos).</p>")
    else:
        step = max(1, len(triplets) // 12)
        for t in triplets[::step][:12]:
            parts.append("<article class='doc'>")
            parts.append(
                f"<h3>{esc(str(t.get('triplet_id')))}</h3>"
                f"<p class='meta'>{esc(str(t.get('source_lang')))}-&gt;{esc(str(t.get('target_lang')))} - "
                f"source_role={esc(str(t.get('source_role')))} - positive_tier={esc(str(t.get('positive_tier')))} - "
                f"negative={esc(str(t.get('negative_op')))} ({esc(str(t.get('negative_group')))})</p>"
            )
            for label, key in (("Source", "source_text"), ("Positive", "positive_text"), ("Negative", "negative_text")):
                text = str(t.get(key) or "")
                parts.append(f"<p><b>{label}:</b></p><pre>{esc(text[:1600])}</pre>")
        parts.append("</article>")
    parts.append("</section>")
    parts.append(f"<section><h2>Rows</h2><p>{len(rows)} candidate rows (see candidates.jsonl and subsets/).</p></section>")
    parts.append("</main></body></html>")
    return "\n".join(parts)


def _export_dataset_zip(dataset_dir: Path, exports_dir: Path, stem: str) -> tuple[Path, str, list[str]]:
    """Deterministic zip + sha256 sidecar (same format as scripts/export_dataset.py) + verification."""
    exports_dir = Path(exports_dir)
    exports_dir.mkdir(parents=True, exist_ok=True)
    zip_path = exports_dir / f"{stem}.zip"
    files = sorted((p for p in dataset_dir.rglob("*") if p.is_file()),
                   key=lambda p: p.relative_to(dataset_dir).as_posix())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            arcname = p.relative_to(dataset_dir).as_posix()
            zi = zipfile.ZipInfo(arcname, date_time=_FIXED_ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(arcname, p.read_bytes())
    sha = _sha256_file(zip_path)
    (exports_dir / f"{stem}.zip.sha256").write_text(f"{sha}  {zip_path.name}\n", encoding="ascii")
    problems: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
        expected = sorted(p.relative_to(dataset_dir).as_posix() for p in files)
        if names != expected:
            problems.append(f"zip entries {names} != dataset files {expected}")
        for name in names:
            if name in expected and zf.read(name) != (dataset_dir / name).read_bytes():
                problems.append(f"zip entry differs from dataset file: {name}")
    return zip_path, sha, problems


def finalize_pilot_dataset(
    spec: dict[str, Any], conv: dict[str, Any], det_stage: dict[str, Any], llm_stage: dict[str, Any],
    rtt_stage: dict[str, Any], *, base_info: dict[str, Any], paths: dict[str, Path], run_id: str,
    stage_snapshot: list[dict[str, Any]], stage_status: StageStatus, progress: RunProgress,
    run_elapsed_sec: float, overwrite: bool, export_enabled: bool, run_eval_hook: bool,
) -> dict[str, Any]:
    stage = "finalize"
    cfg = spec["cfg"]
    pilot_cfg = spec["pilot"]
    anchors = conv["anchors"]
    base_rows = conv["human_rows"]
    langs = list(cfg["languages"])
    seed = int(cfg["seed"])
    det_rows = det_stage["rows"]
    llm_rows = llm_stage["rows"]
    rtt_rows = rtt_stage["rows"]
    neg_rows = [*det_rows, *llm_rows, *rtt_rows]
    calls = list(llm_stage.get("calls") or [])
    failures = list(llm_stage.get("failures") or [])
    out_dir = paths["out_dir"]
    stage_status.start(stage)
    t0 = time.time()
    progress.emit(stage, "stage_start", message="build triplets, subsets, manifest, report, reader and export",
                  out_dir=str(out_dir), candidate_rows=len(base_rows) + len(neg_rows),
                  negative_rows=len(neg_rows), triplets_seed=seed)

    human_by_id = {r["record_id"]: r for r in base_rows}
    sampled_pairs = sample_pairs(anchors, langs, int(cfg["triplets"]["pairs_per_anchor"]), seed)
    triplets, pairs_meta, skipped_combos = build_triplets(
        anchors, langs, sampled_pairs, human_by_id, {}, neg_rows, cfg, seed,
    )
    triplets = order_triplets_for_output(triplets, pairs_meta, cfg)
    sampling_info = build_sampling_manifest(anchors, langs, pairs_meta, skipped_combos, triplets, cfg, seed)
    progress.emit(
        stage, "triplets_built", sampled_pairs=len(sampled_pairs), triplets=len(triplets),
        skipped_combos=len(skipped_combos),
        by_negative_complexity=sampling_info["counts"].get("by_negative_complexity"),
        by_negative_kind=sampling_info["counts"].get("by_negative_kind"),
    )

    lang_order = {lg: i for i, lg in enumerate(langs)}
    anchor_order = {a["anchor_id"]: i for i, a in enumerate(anchors)}
    op_order = {op: i for i, op in enumerate(cfg["triplets"]["negative_ops"])}
    complexity_order = {"single": 0, "multi": 1, "rtt": 2}

    def cand_sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            anchor_order.get(r.get("anchor_id"), 9999),
            lang_order.get(r.get("lang"), 99),
            KIND_ORDER.get(r.get("candidate_kind"), 99),
            0,
            complexity_order.get(r.get("complexity"), 0),
            op_order.get(r.get("perturbation"), 99),
            str(r.get("record_id") or ""),
        )

    all_rows = sorted([*base_rows, *neg_rows], key=cand_sort_key)

    # Group membership / per-doc counts.
    doc_group_ids: dict[str, dict[str, list[str]]] = {
        str(_document_public(a, lg)["doc_id"]): {g: [] for g in CANDIDATE_GROUPS}
        for a in anchors for lg in langs
    }
    for r in all_rows:
        g = r.get("group") or CANDIDATE_GROUP_BY_KIND.get(str(r.get("candidate_kind")))
        if g in CANDIDATE_GROUPS and str(r.get("doc_id")) in doc_group_ids:
            doc_group_ids[str(r["doc_id"])][g].append(str(r.get("record_id")))
    docs_out: list[dict[str, Any]] = []
    for a in anchors:
        for lg in langs:
            d = _document_public(a, lg)
            d["group_counts"] = {g: len(doc_group_ids[str(d["doc_id"])][g]) for g in CANDIDATE_GROUPS}
            docs_out.append(d)
    anchors_public = [_anchor_public(a) for a in anchors]
    groups_block = _build_groups_block(all_rows, docs_out, doc_group_ids)

    signature = _dataset_signature(spec, base_info, spec["base_cfg"], llm_stage)

    # Output conflict protection: never overwrite old artifacts unless same run+signature or explicit --overwrite.
    existing_manifest: dict[str, Any] | None = None
    existing_pilot: dict[str, Any] = {}
    if (out_dir / "manifest.json").exists():
        try:
            obj = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                existing_manifest = obj
                existing_pilot = obj.get("pilot") or {}
        except Exception:  # noqa: BLE001
            existing_manifest = None
    out_exists_nonempty = out_dir.exists() and any(out_dir.iterdir())
    same_run_sig = (
        existing_manifest is not None
        and existing_pilot.get("signature") == signature
        and existing_pilot.get("run_id") == run_id
    )
    if out_exists_nonempty and not same_run_sig and not overwrite:
        existing_desc = (
            f"run_id={existing_pilot.get('run_id')!r}, signature={str(existing_pilot.get('signature'))[:16]}"
            if existing_manifest is not None else "non-manifest/foreign directory"
        )
        msg = (
            f"output directory {out_dir} already contains artifacts ({existing_desc}); current run is "
            f"run_id={run_id!r}, signature={signature[:16]}. Old artifacts are never overwritten implicitly. "
            "Use a different --out-dir (or config output.out_dir/pilot.out_dir), or pass --overwrite explicitly."
        )
        progress.emit(stage, "output_conflict", message=msg, out_dir=str(out_dir), existing=existing_desc,
                      signature=signature, run_id=run_id)
        stage_status.finish(stage, "blocked_output_conflict", elapsed_sec=time.time() - t0, error=msg,
                            out_dir=str(out_dir))
        raise OutputConflictError(msg)
    if export_enabled:
        export_zip_guess = paths["exports_dir"] / f"{paths['export_name']}.zip"
        if export_zip_guess.exists() and not same_run_sig and not overwrite:
            msg = (
                f"export archive {export_zip_guess} already exists and belongs to another run/config; choose another "
                "--export-dir/--export-name/output dir, pass --no-export, or pass --overwrite explicitly"
            )
            progress.emit(stage, "output_conflict", message=msg, export_zip=str(export_zip_guess))
            stage_status.finish(stage, "blocked_output_conflict", elapsed_sec=time.time() - t0, error=msg,
                                out_dir=str(out_dir))
            raise OutputConflictError(msg)
    if out_exists_nonempty and overwrite and not same_run_sig:
        progress.emit(stage, "overwrite_existing", message="--overwrite: existing output directory will be replaced atomically",
                      out_dir=str(out_dir))
    elif same_run_sig:
        progress.emit(stage, "output_resume_replace", message="same run_id + config signature: replacing this run's previous output",
                      out_dir=str(out_dir))

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-", dir=str(out_dir.parent)))
    try:
        (staging / SUBSET_DIR).mkdir(parents=True, exist_ok=True)
        _write_jsonl(staging / "documents.jsonl", docs_out)
        _write_jsonl(staging / "anchors.jsonl", anchors_public)
        _write_jsonl(staging / "candidates.jsonl", all_rows)
        _write_jsonl(staging / "triplets.jsonl", triplets)
        for g in CANDIDATE_GROUPS:
            g_rows = [r for r in all_rows if r.get("group") == g]
            if g_rows:
                _write_jsonl(staging / SUBSET_DIR / f"{g}.jsonl", g_rows)
        doc_group_rows: list[dict[str, Any]] = []
        for d in docs_out:
            rec = dict(d)
            rec["group_record_ids"] = {g: list(doc_group_ids[str(d["doc_id"])][g]) for g in CANDIDATE_GROUPS}
            doc_group_rows.append(rec)
        _write_jsonl(staging / DOCUMENT_GROUPS_FILE, doc_group_rows)
        usage = {"summary": _usage_summary(calls, failures), "calls": calls, "failures": failures}
        _atomic_write_json(staging / "usage.json", usage)
        _write_jsonl(staging / "failures.jsonl", failures)

        eval_hook = copy.deepcopy(pilot_cfg["evaluation_hook"])
        eval_hook["requested_via_cli"] = bool(run_eval_hook)
        if run_eval_hook:
            eval_hook["enabled"] = True
        eval_plan = {
            "schema": "pilot_eval_hook_v1",
            "dataset_name": cfg["name"],
            "enabled": bool(eval_hook.get("enabled")),
            "note": eval_hook.get("note"),
            "evaluation_config": copy.deepcopy(cfg["evaluation"]),
            "hook": eval_hook,
            "available_counts": {"triplets": len(triplets), "direct_pairs": 0, "candidates": len(all_rows)},
            "sampling_plan": {
                "sample_triplets": eval_hook.get("sample_triplets"),
                "sample_direct_pairs": eval_hook.get("sample_direct_pairs"),
                "sample_seed": eval_hook.get("sample_seed"),
                "stratify_by": list(eval_hook.get("stratify_by") or []),
                "effective_triplets": (
                    min(int(eval_hook["sample_triplets"]), len(triplets))
                    if eval_hook.get("sample_triplets") else len(triplets)
                ),
                "effective_direct_pairs": 0,
            },
            "network_or_paid_calls": False,
        }
        _atomic_write_json(staging / "eval_plan.json", eval_plan)
        (staging / "LICENSE-DATA.md").write_text(_render_pilot_license_preview(cfg["languages"]), encoding="utf-8")

        usage_summary = usage["summary"]
        llm_info = llm_stage["info"]
        det_info = det_stage["info"]
        rtt_info = rtt_stage["info"]
        llm_runtime = llm_stage.get("runtime") or {}
        lcfg = cfg["llm_perturbation"]
        prompt_version, verify_prompt_version, prompt_version_id = _llm_prompt_versions_from_cfg(lcfg)
        det_requested = int(det_info.get("total_requested", 0) or 0)
        det_generated = len(det_rows)
        llm_requested = int(llm_info.get("total_requested", 0) or 0)
        llm_generated = len(llm_rows)
        rtt_requested = int(rtt_info.get("total_requested", 0) or 0)
        rtt_generated = len(rtt_rows)
        det_strong = is_strength_tiers_mode(cfg)
        llm_strong = is_llm_strength_tiers_mode(cfg)

        by_kind = dict(Counter(r.get("candidate_kind") for r in all_rows))
        by_status = dict(Counter((r.get("annotations") or {}).get("label_status", "?") for r in all_rows))
        by_lang = dict(Counter(r.get("lang") for r in all_rows))
        by_anchor = dict(Counter(r.get("anchor_id") for r in all_rows))
        pert_rows_all = [r for r in all_rows if r.get("candidate_kind") == "perturbed"]
        llm_rows_all = [r for r in all_rows if r.get("candidate_kind") == "llm_perturbed"]
        rtt_rows_all = [r for r in all_rows if r.get("candidate_kind") == "rtt_perturbed"]
        neg_rows_all = [*pert_rows_all, *llm_rows_all, *rtt_rows_all]
        rtt_cfg = cfg["rtt_perturbation"]
        rtt_typed_cfg = "types" in rtt_cfg
        rtt_selection_cfg = isinstance(rtt_cfg.get("selection"), dict)
        by_base_tier_neg = dict(Counter(r.get("base_tier") for r in neg_rows_all))
        by_base_tier_llm = dict(Counter(r.get("base_tier") for r in llm_rows_all))
        by_base_tier_rtt = dict(Counter(r.get("base_tier") for r in rtt_rows_all))
        by_rule_strength_tier = dict(sorted(Counter(
            str(r.get("perturbation_tier")) for r in pert_rows_all if r.get("perturbation_tier") is not None
        ).items()))
        by_llm_strength_tier = dict(sorted(Counter(
            str(r.get("perturbation_tier")) for r in llm_rows_all if r.get("perturbation_tier") is not None
        ).items()))
        by_perturbation_tier = dict(sorted(Counter(
            str(r.get("perturbation_tier")) for r in neg_rows_all if r.get("perturbation_tier") is not None
        ).items()))

        def _rtt_field_counts(field: str, *, numeric: bool = False) -> dict[str, int]:
            c = Counter(
                str(((r.get("annotations") or {}).get("rtt") or {}).get(field))
                for r in rtt_rows_all
                if field in ((r.get("annotations") or {}).get("rtt") or {})
            )
            if numeric:
                return {k: c[k] for k in sorted(c, key=lambda x: int(x) if str(x).isdigit() else 0)}
            return dict(sorted(c.items()))

        trip_src = dict(Counter(t["source_lang"] for t in triplets))
        trip_tgt = dict(Counter(t["target_lang"] for t in triplets))
        trip_role = dict(Counter(t["source_role"] for t in triplets))
        trip_tier = dict(Counter(t["positive_tier"] for t in triplets))
        trip_op = dict(Counter(t["negative_op"] for t in triplets))
        trip_pair = {f"{s}->{t}": n for (s, t), n in sorted(Counter(
            (x["source_lang"], x["target_lang"]) for x in triplets).items())}
        trip_dir = dict(Counter(
            "en->non_en" if x["source_lang"] == ANCHOR_LANG else (
                "non_en->en" if x["target_lang"] == ANCHOR_LANG else "non_en->non_en"
            ) for x in triplets
        ))
        trip_complexity = dict(Counter(t.get("negative_complexity", "single") for t in triplets))
        trip_neg_error_count = {
            str(k): v for k, v in sorted(Counter(
                int(t["negative_injected_error_count"]) for t in triplets
                if _is_int(t.get("negative_injected_error_count"))
            ).items())
        }
        trip_neg_kind = dict(Counter(
            "llm_pending_audit" if isinstance(t.get("llm_negative"), dict)
            else ("rtt_pending_audit" if isinstance(t.get("rtt_negative"), dict) else "deterministic_gold")
            for t in triplets
        ))
        trip_neg_group = dict(Counter(t.get("negative_group") for t in triplets))

        acq_block = {
            "source": "wikipedia_pages",
            "titles": [a["source_title"] for a in anchors],
            "topics": {a["anchor_id"]: a["topic"] for a in anchors},
            "fallback_titles": [],
            "pages": [
                {
                    "anchor_id": a["anchor_id"], "source_title": a["source_title"], "topic": a["topic"],
                    "languages": {
                        lg: {
                            "doc_id": a["docs"][lg]["doc_id"], "title": a["docs"][lg]["title"],
                            "url": a["docs"][lg]["url"], "revision_id": a["docs"][lg]["revision_id"],
                            "timestamp": a["docs"][lg]["timestamp"],
                            "retrieved_at": a["docs"][lg].get("retrieved_at"),
                            "pageid": a["docs"][lg].get("pageid"),
                            "words": a["docs"][lg]["stats"]["words"],
                            "chars": a["docs"][lg]["stats"]["chars"],
                        } for lg in langs
                    },
                }
                for a in anchors
            ],
            "rejected": list((base_info.get("manifest") or {}).get("rejected") or []),
            "base_corpus": {
                "name": spec["base_cfg"]["name"],
                "output_dir": str(base_info.get("base_out_dir")),
                "manifest_sha256": base_info.get("manifest_sha256"),
                "pool_hash": base_info.get("pool_hash"),
                "target_anchors": int(spec["base_cfg"]["target_anchors"]),
                "reused": bool(base_info.get("reused")),
                "checkpoint_dir": str(paths["checkpoint_dir"]),
                "raw_cache_dir": str(paths["raw_cache_dir"]),
            },
            "min_words": int(spec["base_cfg"]["acquisition"]["min_words"]),
            "max_words": int(spec["base_cfg"]["acquisition"]["max_words"]),
            "min_interval_sec": float(spec["base_cfg"]["acquisition"]["min_interval_sec"]),
            "human_translation_source": (
                "Current Wikipedia article revisions fetched via the MediaWiki API, plain-text extracts "
                "(reused from the base-corpus stage; not CX raw-MT pairs)."
            ),
            "license": "CC BY-SA 4.0",
        }
        backend_name = str(llm_runtime.get("backend") or "none")
        manifest_pilot_stages = copy.deepcopy(stage_snapshot)
        manifest_pilot_stages.append({
            "stage": "finalize", "status": "done", "output_dir": str(out_dir),
        })
        partial_stages = [s["stage"] for s in manifest_pilot_stages if str(s.get("status", "")).startswith("partial_")]
        budget_block = copy.deepcopy(llm_stage.get("budget") or {})
        rtt_cap_block = {
            "cap_hours": (round(float(rtt_stage["summary"]["wall_time_cap_sec"]) / 3600.0, 6)
                          if rtt_stage["summary"].get("wall_time_cap_sec") is not None else None),
            "cap_sec": rtt_stage["summary"].get("wall_time_cap_sec"),
            "time_cap_reached": bool(rtt_stage["summary"].get("time_cap_reached")),
            "docs_total": int(rtt_stage["summary"].get("docs_total", 0) or 0),
            "docs_covered": int(rtt_stage["summary"].get("docs_processed_this_run", 0) or 0)
            + int(rtt_stage["summary"].get("docs_resumed_from_checkpoint", 0) or 0),
            "docs_skipped_time_cap": int(rtt_stage["summary"].get("docs_skipped_time_cap", 0) or 0),
            "scope": "per invocation; resumed runs get a fresh cap and restore completed document checkpoints",
        }
        manifest: dict[str, Any] = {
            "name": cfg["name"],
            "dataset_type": "triplets",
            "pipeline_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "created_utc": _utc_now_iso(),
            "elapsed_sec": round(float(run_elapsed_sec + (time.time() - t0)), 2),
            "languages": langs,
            "anchor_lang": ANCHOR_LANG,
            "source_lang": ANCHOR_LANG,
            "anchor_language_note": (
                "English documents are clean anchor references (role='anchor') and can be ordered-pair sources/targets; "
                "non-English documents are human Wikipedia translations (role='human'). BETTER is skipped in this "
                "human-only orchestrated pipeline."
            ),
            "seed": seed,
            "config_path": spec["config_path"],
            "config": {
                "backend": backend_name,
                "model": llm_runtime.get("model"),
                "reasoning_effort": llm_runtime.get("reasoning_effort"),
                "no_llm": bool(llm_info.get("no_llm")),
                "concurrency": llm_runtime.get("concurrency"),
                "source_roles": list(cfg["triplets"]["source_roles"]),
                "positive_tiers": list(cfg["triplets"]["positive_tiers"]),
                "exclude_noop_better": bool(cfg["triplets"].get("exclude_noop_better", True)),
                "pairs_per_anchor": int(cfg["triplets"]["pairs_per_anchor"]),
                "negatives_per_positive": int(cfg["triplets"]["negatives_per_positive"]),
                "multi_negatives_per_positive": int(cfg["triplets"].get("multi_negatives_per_positive", 0)),
                "rtt_negatives_per_positive": int(cfg["triplets"].get("rtt_negatives_per_positive", 0)),
                "negative_ops": list(cfg["triplets"]["negative_ops"]),
                "multi_perturbation": copy.deepcopy(cfg["multi_perturbation"]),
                "llm_perturbation": copy.deepcopy(cfg["llm_perturbation"]),
                "rtt_perturbation": copy.deepcopy(cfg["rtt_perturbation"]),
                "evaluation": copy.deepcopy(cfg["evaluation"]),
                "languages": langs, "anchor_lang": ANCHOR_LANG, "source_lang": ANCHOR_LANG,
                "anchor_role": "anchor", "no_better_for_en": True, "seed": seed, "batch": False,
                "data_dir": str(paths["run_dir"]),
                "out_dir": str(out_dir),
            },
            "runner": {
                "name": RUNNER_NAME, "schema_version": RUNNER_SCHEMA_VERSION, "run_id": run_id,
                "config_path": spec["config_path"], "config_sha256": spec["config_sha256"],
                "signature": signature, "stage_order": list(STAGE_ORDER),
            },
            "pilot": {
                "run_id": run_id,
                "status": "partial" if partial_stages else "complete",
                "partial_stages": partial_stages,
                "signature": signature,
                "config_path": spec["config_path"],
                "config_sha256": spec["config_sha256"],
                "run_dir": str(paths["run_dir"]),
                "log_dir": str(paths["run_log_dir"]),
                "progress_file": str(paths["progress_file"]),
                "console_log": str(paths["console_log"]),
                "stage_status_file": str(paths["stage_status_file"]),
                "checkpoint_dir": str(paths["checkpoint_dir"]),
                "stage_checkpoint_dir": str(paths["stage_checkpoint_dir"]),
                "out_dir": str(out_dir),
                "better_stage": "skipped (human-only; no improve calls/rows)",
                "llm_budget": budget_block,
                "rtt_time_cap": rtt_cap_block,
                "prompt_versions": {
                    "perturb": prompt_version, "perturb_verify": verify_prompt_version,
                    "prompt_version_id": prompt_version_id, "improve": None,
                    "judge": None,
                },
                "stages": manifest_pilot_stages,
                "evaluation_hook": eval_hook,
                "resume": {
                    "same_run_id": "reuses stage checkpoints, base corpus cache/checkpoints, RTT doc checkpoints and the LLM response cache; budget state is cumulative per run_id",
                    "config_or_count_change": "stage checkpoints are keyed by stage config + dependency fingerprints; changed stages use a new checkpoint key (no silent mixing); unchanged stages are reused; LLM responses are reused through the content-addressed response cache",
                    "output_conflict": "existing output dir artifacts are only replaced for the same run_id + signature or with explicit --overwrite; otherwise use a new --out-dir",
                },
            },
            "acquisition": acq_block,
            "anchors": anchors_public,
            "docs": [
                {
                    "doc_id": d["doc_id"], "anchor_id": d["anchor_id"], "lang": d["lang"], "title": d["title"],
                    "url": d["url"], "revision_id": d["revision_id"], "timestamp": d["timestamp"],
                    "words": d["stats"]["words"], "chars": d["stats"]["chars"],
                    "is_anchor_lang": d["is_anchor_lang"], "group_counts": copy.deepcopy(d["group_counts"]),
                }
                for d in docs_out
            ],
            "sampling": sampling_info,
            "negatives": {
                "mode": "strength_tiers",
                "ops_config": list(cfg["triplets"]["negative_ops"]),
                "multi_perturbation": det_info,
                "llm_perturbation": llm_info,
                "rtt_perturbation": rtt_info,
                "stage_summaries": {
                    "deterministic": {k: v for k, v in det_stage["summary"].items() if k != "info"},
                    "llm": {k: v for k, v in llm_stage["summary"].items() if k not in ("info", "usage")},
                    "rtt": {k: v for k, v in rtt_stage["summary"].items() if k != "info"},
                },
                "note": (
                    "Deterministic negatives are gold_by_construction. LLM negatives are pending audit "
                    "(llm_generated_pending_audit; prompt version + verify per config) and RTT negatives are pending "
                    "audit (rtt_generated_pending_audit) with no typed MQM errors/scores. Neither LLM nor RTT rows are gold."
                ),
            },
            "groups": groups_block,
            "better": {
                "enabled": False,
                "skipped": True,
                "reason": "human_only_orchestrated_pipeline",
                "expected": 0,
                "accepted": 0,
                "rejected": 0,
                "rows": 0,
                "subset_written": False,
                "no_better_for_en": True,
                "note": (
                    "BETTER/improve is intentionally skipped by this orchestrated pipeline: no improve calls, no better "
                    "candidate rows, no better subset file and no triplets with source_role/positive_tier 'better'."
                ),
            },
            "prompt_versions": {
                "improve": None,
                "perturb": prompt_version,
                "perturb_verify": verify_prompt_version,
                "judge": None,
                "note": (
                    "Human-only orchestrated pipeline: improve/BETTER was not run (improve=None). prompt versions "
                    "below refer to LLM perturbation generation/verification on human bases."
                ),
            },
            "llm": {
                "backend": backend_name,
                "model": llm_runtime.get("model") or "none",
                "provider": "openai" if backend_name == "openai" else (backend_name if backend_name != "none" else None),
                "price_table_date": PRICE_TABLE_DATE,
                "requests": usage_summary["requests"],
                "accepted": usage_summary["accepted"],
                "skipped": usage_summary["skipped"],
                "rejected": usage_summary["rejected"],
                "cached_hits": usage_summary["cached_hits"],
                "input_tokens": usage_summary["input_tokens"],
                "cached_input_tokens": usage_summary["cached_input_tokens"],
                "cache_write_tokens": usage_summary["cache_write_tokens"],
                "output_tokens": usage_summary["output_tokens"],
                "reasoning_tokens": usage_summary["reasoning_tokens"],
                "total_tokens": usage_summary["total_tokens"],
                "cost_usd": usage_summary["cost_usd"],
                "cost_complete": usage_summary["cost_complete"],
                "unpriced_calls": usage_summary["unpriced_calls"],
                "batch": False,
                "batch_ids": [],
                "batch_requests": usage_summary["batch_requests"],
                "stages": (
                    ["llm_perturb"] if llm_rows or llm_info.get("enabled")
                    else []
                ) + (
                    ["llm_perturb_verify"] if (llm_info.get("enabled") and cfg["llm_perturbation"].get("verify", True)) else []
                ),
                "no_improve_stage": True,
                "llm_perturb_requests": sum(1 for c in calls if c.get("kind") == "llm_perturb"),
                "llm_perturb_verify_requests": sum(1 for c in calls if c.get("kind") == "llm_perturb_verify"),
                "budget": budget_block,
                "note": (
                    "No BETTER/improve calls. LLM stage (if active) ran perturb + verify on human bases behind the hard "
                    "budget guard; cost_usd sums usage.json calls and cumulative live spend is pilot.llm_budget.spent_usd."
                ),
            },
            "label_trust": {
                "anchor_reference": "English anchor article (assumed-clean reference; role 'anchor'; no constructed gold MQM score).",
                "clean_seed_assumed": "Human Wikipedia article revision (human translation); assumed-clean positive/source with no constructed gold MQM score.",
                "gold_by_construction": "Deterministic rule-based strength-tier perturbations (negatives only): MQM error type/severity/spans/score fixed by construction.",
                "llm_generated_pending_audit": "LLM prompt-versioned perturbations (negatives only, human bases): mechanically verified replayable edits and requested labels; pending independent audit, NOT gold.",
                "rtt_generated_pending_audit": "Local Argos round-trip-translation negatives (negatives only, human bases): exact replayable segment replacements, no typed MQM labels/scores; pending independent audit, NOT gold.",
            },
            "license": "CC BY-SA 4.0 (Wikipedia article revisions; attribution via per-record URLs/revision ids)",
            "counts": {
                "total_anchors": len(anchors),
                "total_documents": len(docs_out),
                "total_candidates": len(all_rows),
                "total_triplets": len(triplets),
                "by_candidate_kind": by_kind,
                "by_label_status": by_status,
                "by_lang": by_lang,
                "by_anchor": by_anchor,
                "by_group": dict(groups_block["counts"]),
                "by_negative_family": dict(Counter(r.get("negative_family") for r in all_rows if r.get("negative_family"))),
                "by_triplet_negative_group": trip_neg_group,
                "perturbed_total": len(pert_rows_all),
                "llm_perturbed_total": len(llm_rows_all),
                "rtt_perturbed_total": len(rtt_rows_all),
                "negatives_total": len(neg_rows_all),
                "by_base_tier_negatives": by_base_tier_neg,
                "by_base_tier_llm_perturbed": by_base_tier_llm,
                "by_base_tier_rtt_perturbed": by_base_tier_rtt,
                **({
                    "by_rtt_type": _rtt_field_counts("rtt_type"),
                    "by_rtt_hops": _rtt_field_counts("hops", numeric=True),
                } if rtt_typed_cfg else {}),
                **({
                    "by_density_tier": _rtt_field_counts("density_tier"),
                    "by_segment_count": _rtt_field_counts("segment_count", numeric=True),
                } if rtt_selection_cfg else {}),
                **({
                    "by_rule_strength_tier": by_rule_strength_tier,
                    "by_llm_strength_tier": by_llm_strength_tier,
                    "by_perturbation_tier": by_perturbation_tier,
                } if (det_strong or llm_strong) else {}),
                "by_perturbation": dict(Counter(r.get("perturbation") for r in neg_rows_all)),
                "by_complexity": dict(Counter(r.get("complexity", "single") for r in neg_rows_all)),
                "by_error_count": {
                    str(k): v for k, v in sorted(Counter(
                        int(r["n_injected_errors"]) for r in neg_rows_all
                        if _is_int(r.get("n_injected_errors"))
                    ).items())
                },
                "by_triplet_source_lang": trip_src,
                "by_triplet_target_lang": trip_tgt,
                "by_source_role": trip_role,
                "by_positive_tier": trip_tier,
                "by_negative_op": trip_op,
                "by_pair": trip_pair,
                "by_direction": trip_dir,
                "by_triplet_negative_complexity": trip_complexity,
                "by_triplet_negative_error_count": trip_neg_error_count,
                "by_triplet_negative_kind": trip_neg_kind,
                "llm_negative_triplets": sum(1 for t in triplets if isinstance(t.get("llm_negative"), dict)),
                "rtt_negative_triplets": sum(1 for t in triplets if isinstance(t.get("rtt_negative"), dict)),
            },
            "stages": {
                "deterministic": {
                    "enabled": bool(det_info.get("multi_perturbation", {}).get("enabled", det_stage["summary"].get("enabled"))),
                    "requested": det_requested, "generated": det_generated,
                    "shortfall": int(det_info.get("total_shortfall", 0) or 0),
                },
                "llm": {
                    "enabled": bool(llm_info.get("enabled")),
                    "no_llm": bool(llm_info.get("no_llm")),
                    "requested": llm_requested, "generated": llm_generated,
                    "shortfall": int(llm_info.get("total_shortfall", 0) or 0),
                    "budget_stopped": bool(budget_block.get("budget_stopped")),
                },
                "rtt": {
                    "enabled": bool(rtt_info.get("enabled")),
                    "requested": rtt_requested, "generated": rtt_generated,
                    "shortfall": int(rtt_info.get("total_shortfall", 0) or 0),
                    "time_cap_reached": bool(rtt_info.get("time_cap_reached")),
                },
            },
        }
        if manifest["pilot"]["status"] == "partial":
            manifest["pilot"]["note"] = (
                "One or more stages stopped partially (budget cap or wall-time cap); rows produced so far are included, "
                "shortfalls are recorded in manifest.stages/negatives, and resume state is preserved."
            )
        _atomic_write_json(staging / "manifest.json", manifest)
        (staging / "LICENSE-DATA.md").write_text(_render_pilot_license(manifest), encoding="utf-8")
        # Hash data/usage/etc files before report so report shows them; report/reader themselves listed later.
        pre_files: dict[str, Any] = {}
        for p in sorted(staging.rglob("*"), key=lambda x: x.relative_to(staging).as_posix()):
            if not p.is_file() or p.name in ("manifest.json", "REPORT.md", "reader.html"):
                continue
            rel = p.relative_to(staging).as_posix()
            pre_files[rel] = _artifact_file_entry(p, rows=(_count_lines(p) if p.suffix == ".jsonl" else None))
        (staging / "REPORT.md").write_text(_render_pilot_report(manifest, pre_files, base_info), encoding="utf-8")
        (staging / "reader.html").write_text(_render_pilot_reader(manifest, triplets, all_rows), encoding="utf-8")
        files_info: dict[str, Any] = {}
        for p in sorted(staging.rglob("*"), key=lambda x: x.relative_to(staging).as_posix()):
            if not p.is_file() or p.name == "manifest.json":
                continue
            rel = p.relative_to(staging).as_posix()
            files_info[rel] = _artifact_file_entry(p, rows=(_count_lines(p) if p.suffix == ".jsonl" else None))
        manifest["files"] = files_info
        _atomic_write_json(staging / "manifest.json", manifest)

        validation_errors = validate_pilot_output(staging)
        _atomic_write_json(paths["run_dir"] / "final_validation.json", {
            "ok": not validation_errors, "errors": validation_errors[:100], "checked_utc": _utc_now_iso(),
        })
        if validation_errors:
            msg = f"pilot output validation failed before publish: {validation_errors[:8]}"
            progress.emit(stage, "validation_failed", message=msg, errors=validation_errors[:12],
                          staging_dir=str(staging))
            stage_status.finish(stage, "failed", elapsed_sec=time.time() - t0, error=msg,
                                staging_dir=str(staging))
            raise OrchestratorError(msg)
        progress.emit(stage, "validation_ok", message="pilot output validation passed on staging directory",
                      files=len(files_info), triplets=len(triplets), candidates=len(all_rows))

        _finalize_staging(staging, out_dir)
        staging = out_dir  # ownership moved; finally block must not delete published dir
        manifest_sha = _sha256_file(out_dir / "manifest.json")

        export_info: dict[str, Any] = {"enabled": bool(export_enabled)}
        if export_enabled:
            export_stem = paths["export_name"]
            zip_path, zip_sha, problems = _export_dataset_zip(out_dir, paths["exports_dir"], export_stem)
            export_info.update({
                "enabled": True, "zip_path": str(zip_path), "sha256": zip_sha,
                "sidecar": str(paths["exports_dir"] / f"{export_stem}.zip.sha256"),
                "bytes": zip_path.stat().st_size, "verified": not problems, "problems": problems[:10],
            })
            if problems:
                msg = f"export verification failed for {zip_path}: {problems[:5]}"
                progress.emit(stage, "export_failed", message=msg, problems=problems[:10])
                stage_status.finish(stage, "failed", elapsed_sec=time.time() - t0, error=msg,
                                    out_dir=str(out_dir), manifest_sha256=manifest_sha, export=export_info)
                raise OrchestratorError(msg)
            progress.emit(stage, "exported", message="deterministic dataset zip exported and verified",
                          zip_path=str(zip_path), sha256=zip_sha, bytes=export_info["bytes"])
        else:
            progress.emit(stage, "export_skipped", message="export disabled by config/CLI")

        if eval_plan.get("enabled"):
            progress.emit(
                stage, "eval_hook_prepared",
                message="optional evaluation hook prepared eval_plan.json (no automatic network/paid calls)",
                eval_plan=str(out_dir / "eval_plan.json"),
                sample_triplets=eval_plan["sampling_plan"]["sample_triplets"],
                sample_seed=eval_plan["sampling_plan"]["sample_seed"],
            )
        else:
            progress.emit(stage, "eval_hook_skipped", message="optional evaluation hook disabled (eval_plan.json written)",
                          eval_plan=str(out_dir / "eval_plan.json"))

        elapsed = time.time() - t0
        final_status = "partial" if partial_stages else "done"
        done_fields = {
            "output_dir": str(out_dir), "manifest_sha256": manifest_sha,
            "anchors": len(anchors), "docs": len(docs_out), "candidates": len(all_rows),
            "triplets": len(triplets), "validation_ok": True,
            "partial_stages": partial_stages,
            "export_zip": export_info.get("zip_path"), "export_sha256": export_info.get("sha256"),
        }
        _atomic_write_json(paths["run_dir"] / "run_summary.json", {
            "run_id": run_id, "status": final_status, "output_dir": str(out_dir),
            "manifest_sha256": manifest_sha, "signature": signature, "partial_stages": partial_stages,
            "export": export_info, "finished_utc": _utc_now_iso(),
        })
        progress.emit(stage, "stage_done", message="finalization complete", **done_fields,
                      elapsed_sec=round(elapsed, 3))
        stage_status.finish(stage, final_status, elapsed_sec=elapsed, **done_fields, export=export_info)
        return {"out_dir": out_dir, "manifest": manifest, "manifest_sha256": manifest_sha,
                "signature": signature, "partial_stages": partial_stages, "export": export_info,
                "validation_ok": True}
    finally:
        if staging != out_dir and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _render_pilot_license_preview(langs: list[str]) -> str:
    return (
        "# Data license and attribution\n\n"
        f"Derived from Wikipedia articles in these language editions ({', '.join(langs)}), licensed under "
        "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). See the final LICENSE-DATA.md for full "
        "attribution and modification notes.\n"
    )


# ------------------------------------------------------------------------------------------------
# Offline pilot output validator
# ------------------------------------------------------------------------------------------------


def validate_pilot_output(dataset_dir: str | Path) -> list[str]:
    """Offline pilot-specific validator for orchestrated human-only datasets.

    Checks the standard artifact layout (documents/anchors/candidates/triplets/subsets/document_groups,
    usage/failures/LICENSE/REPORT/reader/eval_plan/manifest), manifest file hashes/rows/bytes,
    human-only invariants (no BETTER rows/triplets/improve calls), negative labels/prefixes, group
    subset partition consistency, triplet quotas/negative references and stage-status presence.
    Partial stages (budget/time-cap) are allowed with recorded shortfalls.
    """
    errors: list[str] = []
    d = Path(dataset_dir)
    if not (d / "manifest.json").exists():
        return [f"manifest.json missing in {d}"]
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"manifest.json unreadable: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest.json is not an object"]
    for fname in _REQUIRED_OUTPUT_FILES:
        if not (d / fname).exists():
            errors.append(f"missing required file: {fname}")
    for fname in ("documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl", "usage.json"):
        if not (d / fname).exists():
            return errors
    if manifest.get("dataset_type") != "triplets":
        errors.append(f"manifest.dataset_type is {manifest.get('dataset_type')!r}, expected 'triplets'")
    runner = manifest.get("runner") or {}
    pilot = manifest.get("pilot") or {}
    cfgm = manifest.get("config") or {}
    if runner.get("name") != RUNNER_NAME:
        errors.append(f"manifest.runner.name must be {RUNNER_NAME!r}")
    if not pilot.get("run_id") or not pilot.get("signature"):
        errors.append("manifest.pilot.run_id/signature missing")
    langs = manifest.get("languages") or []
    if not langs or ANCHOR_LANG not in langs or len(set(langs)) != len(langs):
        errors.append("manifest.languages must be a non-empty unique list including 'en'")
    if cfgm.get("languages") != langs:
        errors.append("manifest config.languages != manifest.languages")
    if cfgm.get("no_better_for_en") is not True or cfgm.get("batch") is not False:
        errors.append("manifest config.no_better_for_en must be true and config.batch false")
    if cfgm.get("source_roles") != ["human"] or cfgm.get("positive_tiers") != ["human"]:
        errors.append(
            f"human-only invariant violated: source_roles={cfgm.get('source_roles')!r}, "
            f"positive_tiers={cfgm.get('positive_tiers')!r}"
        )
    better = manifest.get("better") or {}
    if not (better.get("skipped") is True and better.get("accepted") == 0 and better.get("rows") == 0
            and better.get("expected") == 0 and better.get("subset_written") is False):
        errors.append(f"manifest.better must record skipped human-only BETTER with zero rows: {better!r}")
    pv = manifest.get("prompt_versions") or {}
    if pv.get("improve") is not None:
        errors.append("manifest.prompt_versions.improve must be null (BETTER skipped)")
    llm_block = manifest.get("llm") or {}
    if llm_block.get("no_improve_stage") is not True:
        errors.append("manifest.llm.no_improve_stage must be true")
    if llm_block.get("backend") == "openai-batch" or llm_block.get("batch") is not False:
        errors.append("manifest.llm batch must be false")
    if pilot.get("status") not in ("complete", "partial"):
        errors.append(f"manifest.pilot.status invalid: {pilot.get('status')!r}")
    stages = pilot.get("stages") or []
    stage_names = {s.get("stage") for s in stages if isinstance(s, dict)}
    for required_stage in STAGE_ORDER:
        if required_stage not in stage_names:
            errors.append(f"manifest.pilot.stages missing stage {required_stage!r}")
    for st in stages:
        if not isinstance(st, dict):
            errors.append("manifest.pilot.stages entry is not an object")
            continue
        if st.get("status") not in ("done", "reused", "skipped", "partial", "partial_budget_stop", "partial_time_cap"):
            errors.append(f"stage {st.get('stage')!r} has unexpected status {st.get('status')!r}")

    def _read_jsonl(p: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    errors.append(f"{p.name} line {lineno} is not an object")
                    break
                out.append(obj)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"cannot parse {p.name}: {exc}")
        return out

    docs = _read_jsonl(d / "documents.jsonl")
    anchors = _read_jsonl(d / "anchors.jsonl")
    rows = _read_jsonl(d / "candidates.jsonl")
    triplets = _read_jsonl(d / "triplets.jsonl")
    try:
        usage = json.loads((d / "usage.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"usage.json unreadable: {exc}")
        usage = {}
    failures_file = _read_jsonl(d / "failures.jsonl") if (d / "failures.jsonl").exists() else []

    # Manifest file entries cover all files (except manifest) and match hashes/bytes/rows.
    files_info = manifest.get("files")
    if not isinstance(files_info, dict) or not files_info:
        errors.append("manifest.files missing/empty")
        files_info = {}
    actual_files = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - {"manifest.json"}
    listed = set(files_info)
    for rel in sorted(listed - actual_files):
        errors.append(f"manifest.files entry {rel!r} has no file")
    for rel in sorted(actual_files - listed):
        errors.append(f"manifest.files missing entry for {rel}")
    for rel, entry in sorted(files_info.items()):
        p = d / rel
        if not p.is_file() or not isinstance(entry, dict):
            continue
        if entry.get("bytes") != p.stat().st_size:
            errors.append(f"manifest bytes mismatch for {rel}")
        if entry.get("sha256") != _sha256_file(p):
            errors.append(f"manifest sha256 mismatch for {rel}")
        if rel.endswith(".jsonl"):
            if entry.get("rows") != _count_lines(p):
                errors.append(f"manifest rows mismatch for {rel}")
    for rel in ("documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl", "usage.json", "failures.jsonl"):
        if rel not in files_info:
            errors.append(f"manifest.files missing entry for required file {rel}")

    # Anchors / docs coverage.
    anchor_by_id: dict[str, dict[str, Any]] = {}
    for a in anchors:
        aid = str(a.get("anchor_id"))
        if aid in anchor_by_id:
            errors.append(f"duplicate anchor_id {aid!r}")
        anchor_by_id[aid] = a
    doc_by_id: dict[str, dict[str, Any]] = {}
    for doc in docs:
        did = str(doc.get("doc_id"))
        if did in doc_by_id:
            errors.append(f"duplicate doc_id {did!r}")
        doc_by_id[did] = doc
        aid, lg = doc.get("anchor_id"), doc.get("lang")
        if did != f"{aid}:{lg}":
            errors.append(f"doc_id {did!r} != anchor_id:lang")
        if aid not in anchor_by_id:
            errors.append(f"doc {did}: unknown anchor_id")
            continue
        a = anchor_by_id[aid]
        ad = (a.get("docs") or {}).get(lg) or {}
        if not ad or ad.get("doc_id") != did or ad.get("url") != doc.get("url") or ad.get("title") != doc.get("title") \
                or str(ad.get("revision_id")) != str(doc.get("revision_id")) \
                or ad.get("word_count") != (doc.get("stats") or {}).get("words"):
            errors.append(f"doc {did}: anchor entry differs from documents.jsonl")
        gc = doc.get("group_counts")
        if not isinstance(gc, dict) or set(gc) != set(CANDIDATE_GROUPS):
            errors.append(f"doc {did}: group_counts missing/invalid")
        elif gc.get("better") != 0:
            errors.append(f"doc {did}: better group count must be 0")
        text = doc.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"doc {did}: empty text")
    for aid, _a in anchor_by_id.items():
        for lg in langs:
            if f"{aid}:{lg}" not in doc_by_id:
                errors.append(f"missing document {aid}:{lg}")
    if len(docs) != len(anchors) * len(langs):
        errors.append(f"documents {len(docs)} != anchors {len(anchors)} x languages {len(langs)}")

    # Candidate rows: human-only, labels, prefixes, groups.
    row_by_id: dict[str, dict[str, Any]] = {}
    human_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    expected_human = {(str(doc["anchor_id"]), str(doc["lang"])) for doc in docs}
    seen_human: set[tuple[str, str]] = set()
    llm_pv_cfg = (cfgm.get("llm_perturbation") or {}).get("prompt_version")
    llm_pv_expected = resolve_perturb_prompt_version(normalize_prompt_version_id(llm_pv_cfg))
    rtt_cfg = cfgm.get("rtt_perturbation") or {}
    rtt_allowed_types = {
        str(e.get("type")) for e in (rtt_cfg.get("types") or {}).values()
        if isinstance(e, dict) and e.get("enabled", True)
    } if isinstance(rtt_cfg.get("types"), dict) else set()
    for i, r in enumerate(rows):
        rid = str(r.get("record_id") or f"row[{i}]")
        if rid in row_by_id:
            errors.append(f"duplicate record_id {rid!r}")
        row_by_id[rid] = r
        aid, lg, kind = r.get("anchor_id"), r.get("lang"), r.get("candidate_kind")
        if aid not in anchor_by_id:
            errors.append(f"{rid}: unknown anchor_id")
            continue
        if lg not in langs:
            errors.append(f"{rid}: unknown lang {lg!r}")
            continue
        if r.get("topic") != anchor_by_id[aid].get("topic"):
            errors.append(f"{rid}: topic mismatch")
        doc = doc_by_id.get(str(r.get("doc_id")))
        if doc is None or doc.get("anchor_id") != aid or doc.get("lang") != lg:
            errors.append(f"{rid}: doc_id does not match anchor/lang")
        ann = r.get("annotations")
        if not isinstance(ann, dict):
            errors.append(f"{rid}: annotations missing")
            continue
        status = ann.get("label_status")
        errs = ann.get("errors")
        scores = ann.get("scores")
        if kind == "better":
            errors.append(f"{rid}: candidate_kind 'better' is forbidden in human-only output")
            continue
        if kind not in ("human", "perturbed", "llm_perturbed", "rtt_perturbed"):
            errors.append(f"{rid}: unexpected candidate_kind {kind!r}")
            continue
        expected_group = CANDIDATE_GROUP_BY_KIND[kind]
        if r.get("group") != expected_group:
            errors.append(f"{rid}: group {r.get('group')!r} != {expected_group!r}")
        if kind == "human":
            key = (str(aid), str(lg))
            if key in seen_human:
                errors.append(f"{rid}: duplicate human row for {key}")
            seen_human.add(key)
            human_by_key[key] = r
            if rid != f"{aid}:{lg}:human":
                errors.append(f"{rid}: human record_id must be '{aid}:{lg}:human'")
            if r.get("base_tier") != "human" or r.get("role") not in ("anchor", "human"):
                errors.append(f"{rid}: human row base_tier/role invalid")
            exp_status = "anchor_reference" if lg == ANCHOR_LANG else "clean_seed_assumed"
            if status != exp_status:
                errors.append(f"{rid}: human label_status {status!r} != {exp_status!r}")
            if errs != [] or scores is not None:
                errors.append(f"{rid}: human positive must have errors=[] and scores=null")
            if r.get("negative_family") is not None:
                errors.append(f"{rid}: positive row must not carry negative_family")
        elif kind == "perturbed":
            if r.get("negative_family") != "rule_based":
                errors.append(f"{rid}: deterministic negative_family must be 'rule_based'")
            if status != "gold_by_construction":
                errors.append(f"{rid}: perturbed label_status must be 'gold_by_construction'")
            if not isinstance(errs, list) or not errs or not isinstance(scores, dict):
                errors.append(f"{rid}: perturbed row must carry gold errors/scores")
            suffix = rid.rsplit(":", 1)[-1]
            if not (suffix.startswith("neg_") or suffix.startswith("multi_") or ":neg_" in rid or ":multi_" in rid):
                errors.append(f"{rid}: deterministic record_id prefix/suffix invalid")
            if r.get("base_tier") != "human":
                errors.append(f"{rid}: deterministic negative base_tier must be human")
            if not isinstance(r.get("n_injected_errors"), int) or isinstance(r.get("n_injected_errors"), bool):
                errors.append(f"{rid}: n_injected_errors must be int")
        elif kind == "llm_perturbed":
            if r.get("negative_family") != "llm":
                errors.append(f"{rid}: LLM negative_family must be 'llm'")
            if status != "llm_generated_pending_audit":
                errors.append(f"{rid}: llm_perturbed label_status must be 'llm_generated_pending_audit'")
            if not str(r.get("perturbation") or "").startswith("llm_"):
                errors.append(f"{rid}: LLM perturbation prefix must be 'llm_'")
            if ":llm_" not in rid:
                errors.append(f"{rid}: LLM record_id must contain ':llm_'")
            if r.get("base_tier") != "human":
                errors.append(f"{rid}: LLM negative base_tier must be human")
            if not isinstance(r.get("n_injected_errors"), int) or isinstance(r.get("n_injected_errors"), bool) or r["n_injected_errors"] < 1:
                errors.append(f"{rid}: LLM n_injected_errors invalid")
            ann_llm = ann.get("llm")
            if not isinstance(ann_llm, dict):
                errors.append(f"{rid}: LLM annotations.llm missing")
            else:
                if ann_llm.get("prompt_version") != llm_pv_expected:
                    errors.append(
                        f"{rid}: LLM prompt_version {ann_llm.get('prompt_version')!r} != config {llm_pv_expected!r}"
                    )
            for forbidden in ("gold_negative", "gold_positive"):
                if forbidden in r:
                    errors.append(f"{rid}: forbidden field {forbidden!r} on LLM negative")
        elif kind == "rtt_perturbed":
            if r.get("negative_family") != "rtt":
                errors.append(f"{rid}: RTT negative_family must be 'rtt'")
            if status != "rtt_generated_pending_audit":
                errors.append(f"{rid}: rtt_perturbed label_status must be 'rtt_generated_pending_audit'")
            if not str(r.get("perturbation") or "").startswith("rtt_"):
                errors.append(f"{rid}: RTT perturbation prefix must be 'rtt_'")
            if ":rtt_" not in rid:
                errors.append(f"{rid}: RTT record_id must contain ':rtt_'")
            if r.get("complexity") != "rtt" or r.get("n_injected_errors") is not None:
                errors.append(f"{rid}: RTT complexity must be 'rtt' and n_injected_errors null")
            if errs != [] or scores is not None:
                errors.append(f"{rid}: RTT row must have errors=[] and scores=null")
            if r.get("base_tier") != "human":
                errors.append(f"{rid}: RTT negative base_tier must be human")
            rblk = ann.get("rtt")
            if not isinstance(rblk, dict):
                errors.append(f"{rid}: RTT annotations.rtt missing")
            elif rtt_allowed_types and str(rblk.get("rtt_type")) not in rtt_allowed_types:
                errors.append(f"{rid}: RTT type {rblk.get('rtt_type')!r} not enabled in config {sorted(rtt_allowed_types)}")
            for forbidden in ("gold_negative", "gold_positive", "llm_negative"):
                if forbidden in r:
                    errors.append(f"{rid}: forbidden field {forbidden!r} on RTT negative")
    for key in expected_human - seen_human:
        errors.append(f"missing human positive row for {key}")
    extra_human = seen_human - expected_human
    if extra_human:
        errors.append(f"human rows for unknown doc keys: {sorted(extra_human)[:5]}")

    # Subsets / groups consistency.
    groups_block = manifest.get("groups") or {}
    if groups_block.get("order") != list(CANDIDATE_GROUPS):
        errors.append("manifest.groups.order mismatch")
    defs = groups_block.get("definitions") or {}
    if set(defs) != set(CANDIDATE_GROUPS):
        errors.append("manifest.groups.definitions must define canonical groups")
    actual_counts = {g: 0 for g in CANDIDATE_GROUPS}
    exp_doc_group_ids: dict[str, dict[str, list[str]]] = {
        str(doc["doc_id"]): {g: [] for g in CANDIDATE_GROUPS} for doc in docs
    }
    for r in rows:
        g = r.get("group")
        if g not in actual_counts:
            continue
        actual_counts[g] += 1
        exp_doc_group_ids.setdefault(str(r.get("doc_id")), {k: [] for k in CANDIDATE_GROUPS})[g].append(str(r.get("record_id")))
    if groups_block.get("counts") != actual_counts:
        errors.append(f"manifest.groups.counts {groups_block.get('counts')!r} != actual {actual_counts!r}")
    if actual_counts["better"] != 0:
        errors.append("better group must be empty")
    exp_subset_files = {g: f"{SUBSET_DIR}/{g}.jsonl" for g in CANDIDATE_GROUPS if actual_counts[g] > 0}
    if groups_block.get("subset_files") != exp_subset_files:
        errors.append(f"manifest.groups.subset_files {groups_block.get('subset_files')!r} != {exp_subset_files!r}")
    if "better" in exp_subset_files:
        errors.append("better subset file must not exist")
    actual_subset_files = {
        p.relative_to(d).as_posix() for p in (d / SUBSET_DIR).glob("*.jsonl")
    } if (d / SUBSET_DIR).exists() else set()
    exp_all_subsets = set(exp_subset_files.values()) | {DOCUMENT_GROUPS_FILE}
    for rel in sorted(actual_subset_files - exp_all_subsets):
        errors.append(f"unexpected subset file {rel}")
    for g, rel in exp_subset_files.items():
        p = d / rel
        if not p.exists():
            errors.append(f"missing subset file {rel}")
            continue
        sub_rows = _read_jsonl(p)
        exp_rows = [r for r in rows if r.get("group") == g]
        if sub_rows != exp_rows:
            errors.append(f"subset {rel} is not an exact deterministic-order partition of candidates group {g!r}")
    dg_rows = _read_jsonl(d / DOCUMENT_GROUPS_FILE) if (d / DOCUMENT_GROUPS_FILE).exists() else []
    if len(dg_rows) != len(docs):
        errors.append(f"document_groups rows {len(dg_rows)} != documents {len(docs)}")
    dg_by_id = {str(x.get("doc_id")): x for x in dg_rows}
    for doc in docs:
        did = str(doc["doc_id"])
        dg = dg_by_id.get(did)
        if dg is None:
            errors.append(f"document_groups missing {did}")
            continue
        exp_gc = {g: len(exp_doc_group_ids.get(did, {}).get(g, [])) for g in CANDIDATE_GROUPS}
        if dg.get("group_counts") != exp_gc:
            errors.append(f"document_groups[{did}] group_counts mismatch")
        if dg.get("group_record_ids") != {g: exp_doc_group_ids.get(did, {}).get(g, []) for g in CANDIDATE_GROUPS}:
            errors.append(f"document_groups[{did}] group_record_ids mismatch")
        if doc.get("group_counts") != exp_gc:
            errors.append(f"documents[{did}] group_counts mismatch")
    exp_docs_with = {g: sum(1 for did in exp_doc_group_ids if exp_doc_group_ids[did][g]) for g in CANDIDATE_GROUPS}
    if groups_block.get("docs_with_items") != exp_docs_with:
        errors.append("manifest.groups.docs_with_items mismatch")

    # Sampling + triplets quotas/references.
    negpp = int(cfgm.get("negatives_per_positive") or 0)
    mnegpp = int(cfgm.get("multi_negatives_per_positive") or 0)
    rttnegpp = int(cfgm.get("rtt_negatives_per_positive") or 0)
    samp = manifest.get("sampling") or {}
    pairs = samp.get("pairs") or []
    if samp.get("n_pairs_sampled") != len(pairs):
        errors.append("sampling.n_pairs_sampled != len(pairs)")
    triplet_by_id: dict[str, dict[str, Any]] = {}
    trip_by_pair: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for t in triplets:
        tid = str(t.get("triplet_id"))
        if tid in triplet_by_id:
            errors.append(f"duplicate triplet_id {tid!r}")
        triplet_by_id[tid] = t
        trip_by_pair.setdefault((str(t.get("anchor_id")), str(t.get("source_lang")), str(t.get("target_lang"))), []).append(t)
        s_lang, t_lang = t.get("source_lang"), t.get("target_lang")
        s_role, p_tier = t.get("source_role"), t.get("positive_tier")
        if s_lang not in langs or t_lang not in langs or s_lang == t_lang:
            errors.append(f"triplet {tid}: invalid language pair {s_lang!r}->{t_lang!r}")
        if s_role not in ("anchor", "human"):
            errors.append(f"triplet {tid}: source_role must be anchor/human (human-only), got {s_role!r}")
        if p_tier != "human":
            errors.append(f"triplet {tid}: positive_tier must be 'human', got {p_tier!r}")
        if s_lang == ANCHOR_LANG and s_role != "anchor":
            errors.append(f"triplet {tid}: English source_role must be 'anchor'")
        if s_role == "human" and s_lang == ANCHOR_LANG:
            errors.append(f"triplet {tid}: English source must use anchor role")
        src_row = row_by_id.get(str(t.get("source_record_id")))
        pos_row = row_by_id.get(str(t.get("positive_record_id")))
        neg_row = row_by_id.get(str(t.get("negative_record_id")))
        if src_row is None or src_row.get("candidate_kind") != "human" or src_row.get("lang") != s_lang:
            errors.append(f"triplet {tid}: source_record_id is not a human row in source lang")
        if pos_row is None or pos_row.get("candidate_kind") != "human" or pos_row.get("lang") != t_lang:
            errors.append(f"triplet {tid}: positive_record_id is not a human row in target lang")
        if neg_row is None:
            errors.append(f"triplet {tid}: negative_record_id unknown")
            continue
        if neg_row.get("candidate_kind") not in ("perturbed", "llm_perturbed", "rtt_perturbed"):
            errors.append(f"triplet {tid}: negative is not a negative candidate row")
        if neg_row.get("lang") != t_lang or neg_row.get("base_tier") != p_tier:
            errors.append(f"triplet {tid}: negative lang/base_tier mismatch")
        if t.get("negative_group") != neg_row.get("group"):
            errors.append(f"triplet {tid}: negative_group mismatch")
        if neg_row.get("candidate_kind") == "llm_perturbed":
            if not isinstance(t.get("llm_negative"), dict):
                errors.append(f"triplet {tid}: LLM negative triplet missing llm_negative payload")
            if "gold_negative" in t:
                errors.append(f"triplet {tid}: LLM negative triplet must not carry gold_negative")
        elif neg_row.get("candidate_kind") == "rtt_perturbed":
            if not isinstance(t.get("rtt_negative"), dict):
                errors.append(f"triplet {tid}: RTT negative triplet missing rtt_negative payload")
            for forbidden in ("gold_negative", "llm_negative"):
                if forbidden in t:
                    errors.append(f"triplet {tid}: RTT negative triplet must not carry {forbidden}")
        else:
            if not isinstance(t.get("gold_negative"), dict):
                errors.append(f"triplet {tid}: deterministic negative triplet missing gold_negative")
            if t.get("gold_negative", {}).get("errors") != (neg_row.get("annotations") or {}).get("errors"):
                errors.append(f"triplet {tid}: gold_negative errors differ from negative row")
    # Per-pair combo quotas.
    for p in pairs:
        aid, s_lang, t_lang = str(p.get("anchor_id")), p.get("source_lang"), p.get("target_lang")
        ptrips = trip_by_pair.get((aid, str(s_lang), str(t_lang)), [])
        if len(ptrips) != int(p.get("n_triplets", -1) or 0):
            errors.append(f"sampling pair {aid} {s_lang}->{t_lang}: n_triplets mismatch")
        for c in p.get("combos") or []:
            if c.get("skipped"):
                if c.get("negative_record_ids") or c.get("n_triplets") not in (0, None):
                    errors.append(f"sampling skipped combo {aid} {s_lang}->{t_lang}: has triplets/negatives")
                continue
            neg_ids = list(c.get("negative_record_ids") or [])
            role, tier = c.get("source_role"), c.get("positive_tier")
            if role not in ("anchor", "human") or tier != "human":
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: non-human-only role/tier {role!r}/{tier!r}")
            if len(neg_ids) != negpp or len(set(neg_ids)) != len(neg_ids):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: negatives count {len(neg_ids)} != {negpp} or duplicates")
            combo_trips = [
                t for t in ptrips
                if t.get("source_role") == role and t.get("positive_tier") == tier
            ]
            if len(combo_trips) != len(neg_ids):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: triplet count != negatives count")
            if sorted(str(t.get("negative_record_id")) for t in combo_trips) != sorted(str(x) for x in neg_ids):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: triplet negative ids != combo negative ids")
            sel = c.get("selected") or {}
            if int(sel.get("multi", 0)) + int(sel.get("single", 0)) + int(sel.get("rtt", 0)) != negpp:
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: selected quotas do not sum to {negpp}")
            quota = c.get("quota") or {}
            if int(quota.get("multi", 0)) != min(mnegpp, negpp):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: multi quota mismatch")
            if int(quota.get("rtt", 0)) != min(rttnegpp, max(0, negpp - min(mnegpp, negpp))):
                errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: rtt quota mismatch")
            # Target negative pool kind sanity: selected multi/rtt entries must be those kinds.
            sel_ids = list(sel.get("multi_record_ids") or []) if isinstance(sel, dict) else []
            if "quota" in c and isinstance(quota, dict):
                avail = c.get("available") or {}
                for pool_key in ("multi", "single", "rtt"):
                    if int(quota.get(pool_key, 0)) > int(avail.get(pool_key, 0)) and not (
                        sum(int(c.get(f"fallback_{donor}_for_{pool_key}", 0)) for donor in ("single", "multi", "rtt") if donor != pool_key)
                    ):
                        errors.append(f"sampling combo {aid} {s_lang}->{t_lang}: quota {pool_key} > available without fallback record")
            del sel_ids
    # Manifest counts consistency.
    counts = manifest.get("counts") or {}
    if counts.get("total_anchors") != len(anchors):
        errors.append("manifest.counts.total_anchors mismatch")
    if counts.get("total_documents") != len(docs):
        errors.append("manifest.counts.total_documents mismatch")
    if counts.get("total_candidates") != len(rows):
        errors.append("manifest.counts.total_candidates mismatch")
    if counts.get("total_triplets") != len(triplets):
        errors.append("manifest.counts.total_triplets mismatch")
    if counts.get("by_candidate_kind") != dict(Counter(r.get("candidate_kind") for r in rows)):
        errors.append("manifest.counts.by_candidate_kind mismatch")
    if counts.get("by_group") != actual_counts:
        errors.append("manifest.counts.by_group mismatch")
    if counts.get("by_triplet_negative_group") != dict(Counter(t.get("negative_group") for t in triplets)):
        errors.append("manifest.counts.by_triplet_negative_group mismatch")
    if "better" in (counts.get("by_candidate_kind") or {}):
        errors.append("manifest.counts.by_candidate_kind must not include better rows")
    # Negatives stage blocks present + no improve calls in usage.
    negs = manifest.get("negatives") or {}
    for key in ("multi_perturbation", "llm_perturbation", "rtt_perturbation"):
        if not isinstance(negs.get(key), dict):
            errors.append(f"manifest.negatives.{key} missing/invalid")
    calls = usage.get("calls") if isinstance(usage, dict) else []
    if not isinstance(calls, list):
        errors.append("usage.calls must be a list")
        calls = []
    for c in calls:
        if c.get("kind") == "improve":
            errors.append(f"usage.calls contains forbidden improve/BETTER call {c.get('request_id')!r}")
    if isinstance(usage, dict) and isinstance(usage.get("failures"), list):
        if len(failures_file) != len(usage["failures"]):
            errors.append("failures.jsonl rows != usage.failures")
    llm_info = negs.get("llm_perturbation") or {}
    if llm_info.get("no_llm") and (
        int(llm_info.get("total_generated", 0) or 0) != 0
        or any(r.get("candidate_kind") == "llm_perturbed" for r in rows)
    ):
        errors.append("negatives.llm_perturbation.no_llm is true but LLM rows were generated")
    if len(triplets) and isinstance(usage, dict):
        pass
    # No BETTER word in report/license claims? At least ensure they exist and mention skipped.
    for fname in ("REPORT.md", "LICENSE-DATA.md"):
        p = d / fname
        if p.exists() and "BETTER" not in p.read_text(encoding="utf-8"):
            errors.append(f"{fname} does not document the skipped BETTER stage")
    # Secret scan (never log the key).
    env_key = os.environ.get("OPENAI_API_KEY")
    if env_key and len(env_key) >= 12:
        kb = env_key.encode("utf-8")
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".html", ".txt"):
                try:
                    if kb in p.read_bytes():
                        errors.append(f"API key value found in output file {p.name}")
                except Exception:  # noqa: BLE001
                    pass
    return errors


# ------------------------------------------------------------------------------------------------
# Top-level runner
# ------------------------------------------------------------------------------------------------


def run_pipeline(
    config_path: str | Path,
    *,
    run_id: str | None = None,
    overrides: dict[str, Any] | None = None,
    base_session: Any = None,
    llm_backend: Any = None,
    rtt_translator: Any = None,
    rtt_translator_factory: Callable[[], Any] | None = None,
    repo_root: str | Path | None = None,
    echo: bool = True,
    start_ticker: bool = True,
    tick_interval: float | None = None,
) -> dict[str, Any]:
    """Run (or resume) the full config-driven pipeline.

    ``overrides`` accepts CLI-style values: out_dir, base_out_dir, raw_cache_dir, log_dir, run_log_dir,
    checkpoint_dir, stage_checkpoint_dir, run_dir, llm_cache_dir, rtt_cache_dir, argos_packages_dir,
    export_dir, backend, model, reasoning_effort, concurrency, replay_file, replay_provider,
    replay_model, max_cost_usd, rtt_max_hours, rtt_time_cap_sec, max_output_tokens, no_llm,
    refresh_pages, offline, overwrite, export_enabled, run_eval_hook, llm_backend, clock, rtt_clock.
    """
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
    ov = dict(overrides or {})
    if llm_backend is not None:
        ov["llm_backend"] = llm_backend
    if rtt_translator is not None:
        ov["rtt_translator"] = rtt_translator
    if rtt_translator_factory is not None:
        ov["rtt_translator_factory"] = rtt_translator_factory
    spec = load_orchestrator_config(config_path, repo_root=root)
    cfg = spec["cfg"]
    pilot = spec["pilot"]
    eff_run_id = str(run_id or pilot.get("default_run_id") or f"{cfg['name']}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}")
    if not _RUN_ID_RE.match(eff_run_id):
        raise ValueError(f"run_id must match {_RUN_ID_RE.pattern}: got {eff_run_id!r}")
    paths = resolve_run_paths(spec, repo_root=root, run_id=eff_run_id, overrides=ov)
    for key in ("run_log_dir", "run_dir", "stage_dir", "stage_checkpoint_dir", "checkpoint_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    tick = float(tick_interval if tick_interval is not None else 10.0)
    if tick <= 0:
        tick = 10.0
    progress = RunProgress(
        paths["progress_file"], run_id=eff_run_id, console_log_path=paths["console_log"],
        stage_dir=paths["stage_dir"], echo=echo, tick_interval=tick, start_ticker=start_ticker,
    )
    stage_status = StageStatus(
        paths["stage_status_file"], run_id=eff_run_id, config_path=spec["config_path"],
        config_sha256=spec["config_sha256"], name=str(cfg["name"]),
    )
    t_start = time.time()
    progress.emit(
        "pipeline", "run_start", message=f"orchestrated pipeline {cfg['name']} run_id={eff_run_id}",
        config_path=spec["config_path"], config_sha256=spec["config_sha256"], run_id=eff_run_id,
        name=cfg["name"], languages=list(cfg["languages"]), seed=int(cfg["seed"]),
        stage_order=list(STAGE_ORDER), out_dir=str(paths["out_dir"]),
        base_out_dir=str(paths["base_out_dir"]), run_dir=str(paths["run_dir"]),
        log_dir=str(paths["run_log_dir"]), progress_file=str(paths["progress_file"]),
        console_log=str(paths["console_log"]), stage_checkpoint_dir=str(paths["stage_checkpoint_dir"]),
        checkpoint_dir=str(paths["checkpoint_dir"]), llm_cache_dir=str(paths["llm_cache_dir"]),
        rtt_cache_dir=str(paths["rtt_cache_dir"]),
        llm_max_cost_usd=ov.get("max_cost_usd", pilot.get("llm_budget_cap_usd")),
        rtt_wall_time_cap_hours=ov.get("rtt_max_hours", pilot.get("rtt_cap_hours")),
        overwrite=bool(ov.get("overwrite")),
    )
    try:
        base_info = _stage_base(
            spec, paths, progress=progress, stage_status=stage_status, run_id=eff_run_id,
            repo_root=root, refresh_pages=bool(ov.get("refresh_pages")), offline=bool(ov.get("offline")),
            overwrite=bool(ov.get("overwrite")), base_session=base_session, echo=echo,
            start_ticker=start_ticker, heartbeat_sec=float(pilot["heartbeat_sec"]),
        )
        conv = _stage_convert(spec, base_info, progress=progress, stage_status=stage_status)
        # BETTER is intentionally skipped.
        stage_status.start("better")
        tb = time.time()
        progress.emit(
            "better", "stage_skipped", message="BETTER/improve skipped by design (human-only pipeline)",
            reason="human_only_orchestrated_pipeline", improve_calls=0, rows=0,
            source_roles=list(cfg["triplets"]["source_roles"]),
            positive_tiers=list(cfg["triplets"]["positive_tiers"]),
        )
        stage_status.finish("better", "skipped", elapsed_sec=time.time() - tb, improve_calls=0, rows=0,
                            reason="human_only_orchestrated_pipeline")

        base_fp = _rows_fingerprint(conv["human_rows"])
        det_stage = _stage_deterministic(
            spec, conv, progress=progress, stage_status=stage_status, paths=paths,
            repo_root=root, seed=int(cfg["seed"]), base_fp=base_fp,
        )
        det_fp = _rows_fingerprint(det_stage["rows"])
        llm_stage = _stage_llm(
            spec, conv, det_stage, progress=progress, stage_status=stage_status, paths=paths,
            repo_root=root, seed=int(cfg["seed"]), base_fp=base_fp, det_fp=det_fp, overrides=ov,
        )
        llm_fp = _rows_fingerprint(llm_stage["rows"])
        rtt_stage = _stage_rtt(
            spec, conv, det_stage, llm_stage, progress=progress, stage_status=stage_status, paths=paths,
            repo_root=root, seed=int(cfg["seed"]), base_fp=base_fp, det_fp=det_fp, llm_fp=llm_fp,
            overrides=ov,
        )
        stage_snapshot = stage_status.snapshot()
        export_enabled = bool(pilot["export_enabled"]) if ov.get("export_enabled") is None else bool(ov.get("export_enabled"))
        final = finalize_pilot_dataset(
            spec, conv, det_stage, llm_stage, rtt_stage, base_info=base_info, paths=paths,
            run_id=eff_run_id, stage_snapshot=stage_snapshot, stage_status=stage_status,
            progress=progress, run_elapsed_sec=time.time() - t_start, overwrite=bool(ov.get("overwrite")),
            export_enabled=export_enabled, run_eval_hook=bool(ov.get("run_eval_hook")),
        )
        final_run_status = "completed_with_partial_stages" if final["partial_stages"] else "completed"
        stage_status.finalize_run(final_run_status)
        progress.emit(
            "pipeline", "run_done", message="orchestrated pipeline finished",
            status=final_run_status, out_dir=str(final["out_dir"]),
            manifest_sha256=final["manifest_sha256"], anchors=len(conv["anchors"]),
            docs=len(conv["doc_rows"]), triplets=int((final["manifest"].get("counts") or {}).get("total_triplets", 0)),
            candidate_rows=int((final["manifest"].get("counts") or {}).get("total_candidates", 0)),
            partial_stages=final["partial_stages"],
            deterministic_rows=len(det_stage["rows"]), llm_rows=len(llm_stage["rows"]),
            rtt_rows=len(rtt_stage["rows"]),
            budget_spent_usd=(llm_stage.get("budget") or {}).get("spent_usd"),
            budget_max_usd=(llm_stage.get("budget") or {}).get("max_cost_usd"),
            rtt_time_cap_reached=bool(rtt_stage["summary"].get("time_cap_reached")),
            elapsed_sec=round(time.time() - t_start, 2), cost_usd=(llm_stage.get("usage") or {}).get("cost_usd", 0.0),
        )
        return {
            "ok": True,
            "status": final_run_status,
            "run_id": eff_run_id,
            "out_dir": str(final["out_dir"]),
            "manifest_sha256": final["manifest_sha256"],
            "signature": final["signature"],
            "partial_stages": final["partial_stages"],
            "export": final["export"],
            "paths": {k: str(v) for k, v in paths.items()},
            "stages": stage_status.snapshot(),
            "deterministic_rows": len(det_stage["rows"]),
            "llm_rows": len(llm_stage["rows"]),
            "rtt_rows": len(rtt_stage["rows"]),
            "budget": llm_stage.get("budget"),
            "rtt_summary": {k: v for k, v in rtt_stage["summary"].items() if k != "info"},
            "base_reused": bool(base_info.get("reused")),
            "manifest": final["manifest"],
        }
    except Exception as exc:
        try:
            progress.emit("pipeline", "run_failed", message=f"orchestrated pipeline failed: {type(exc).__name__}: {exc}",
                          error=str(exc)[:500])
        except Exception:  # noqa: BLE001
            pass
        try:
            stage_status.finalize_run("failed")
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        progress.close()
