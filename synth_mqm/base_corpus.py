"""Base-corpus pilot: topic-balanced English Wikipedia anchors x 8 languages.

Builds the pilot base corpus (default ``configs/pilot100.json``: 100 English Wikipedia anchors x 8
languages = 800 plain-text documents) using only free MediaWiki API acquisition (no LLM / paid API
calls, no perturbations).  The module provides:

* deterministic, topic-balanced seed planning from a checked-in candidate pool with ~2x
  over-acquisition headroom and round-robin topic interleaving;
* MediaWiki acquisition via :mod:`synth_mqm.wikipages` (shared langlinks + page raw JSON cache,
  polite rate limiter, 429/5xx backoff, per-page validation with ``min_words`` / ``max_words`` and
  disambiguation/list guards);
* resume-safe per-candidate checkpoints plus the shared raw page cache;
* :class:`PilotProgress`: flushed timestamped console lines, structured JSONL progress records with
  heartbeat ticks (default every 15 s), per-stage JSONL logs and counts / percent / elapsed / ETA /
  failure fields;
* artifact writers (``anchors.jsonl``, ``documents.jsonl``, ``manifest.json``, ``REPORT.md``,
  ``README.md``, ``LICENSE-DATA.md``) and a strict offline validator
  (:func:`validate_base_corpus`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from . import wikipages
from .perturb import word_count

SCHEMA_VERSION = "base_corpus_pilot_v1"
CHECKPOINT_SCHEMA_VERSION = 1
PROGRESS_SCHEMA_VERSION = 1
ANCHOR_LANG = "en"
LICENSE_NAME = "CC BY-SA 4.0"
TARGET_LANGS: tuple[str, ...] = ("en", "fr", "de", "pt", "es", "zh", "ja", "ru")

DEFAULT_PATHS: dict[str, str] = {
    "output_dir": "data/base_corpus/pilot100",
    "raw_cache_dir": "data/raw/wikipedia_pages",
    "log_dir": "data/cache/pilot100/logs",
    "checkpoint_dir": "data/cache/pilot100/checkpoints",
}
DEFAULT_ACQUISITION: dict[str, Any] = {
    "source": "wikipedia_pages",
    "fetch_missing": True,
    "min_words": 100,
    "max_words": 26000,
    "min_interval_sec": 2.0,
    "user_agent": wikipages.USER_AGENT,
    "batched_langlinks": False,
}
DEFAULT_HEARTBEAT_SEC = 15.0
MAX_HEARTBEAT_SEC = 30.0
LANGLLINKS_BATCH_SIZE = 50

ANCHOR_FIELDS: tuple[str, ...] = (
    "anchor_id", "anchor_index", "anchor_lang", "source_title", "en_title_resolved", "topic",
    "languages", "missing_languages", "doc_ids", "en_url", "en_revision_id", "en_timestamp",
    "total_words", "total_chars", "words_by_lang", "chars_by_lang", "license",
)
DOC_FIELDS: tuple[str, ...] = (
    "doc_id", "anchor_id", "anchor_index", "doc_index", "lang", "lang_index", "source_title",
    "en_title_resolved", "topic", "title", "url", "revision_id", "timestamp", "retrieved_at",
    "pageid", "text", "stats", "is_anchor_lang", "license",
)
MANIFEST_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version", "name", "status", "complete", "created_utc", "finished_utc", "elapsed_sec",
    "target", "config", "counts", "selection", "attrition", "acquisition", "run", "files",
    "rejected", "failures", "llm_calls", "paid_api_calls", "cost_usd", "validation",
)
REQUIRED_OUTPUT_FILES: tuple[str, ...] = (
    "anchors.jsonl", "documents.jsonl", "README.md", "REPORT.md", "LICENSE-DATA.md",
)

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_CONSOLE_SKIP = {
    "schema_version", "ts", "elapsed_sec", "run_id", "stage", "event", "message", "last_event",
}
_HEARTBEAT_FIELDS: tuple[str, ...] = (
    "candidate_index", "candidates_total", "round", "attempt", "topic", "title", "lang",
    "lang_index", "n_langs", "anchor_index", "anchor_target", "doc_index", "doc_target",
    "docs", "accepted", "target", "rejected", "errors", "failures", "percent", "percent_docs",
    "eta_sec", "eta_utc", "checkpoint_hits", "checkpoint_saves", "checkpoint_hit",
    "batch_index", "batches_total", "titles_batch", "written", "http_requests", "rate_limit_429",
)


# ------------------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------------------


def utc_now_iso() -> str:
    return wikipages.utc_now_iso()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False))
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _file_entry(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    if rows is not None:
        entry["rows"] = int(rows)
    return entry


def _rel_path(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return str(path)


def compute_eta(elapsed: float, accepted: int, target: int) -> float | None:
    """Simple accepted-anchor throughput ETA (seconds); None until the first anchor is accepted."""
    if accepted <= 0 or target <= 0:
        return None
    if accepted >= target:
        return 0.0
    return round(max(0.0, float(elapsed) / accepted * (target - accepted)), 1)


# ------------------------------------------------------------------------------------------------
# Config, topic quotas, candidate plan
# ------------------------------------------------------------------------------------------------


def _no_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key in base-corpus config: {key!r}")
        out[key] = value
    return out


def validate_base_config(raw: Any) -> dict[str, Any]:
    """Validate and normalize a base-corpus config dict (returns a deep copy)."""
    if not isinstance(raw, dict):
        raise ValueError("base-corpus config must be a JSON object")
    cfg = copy.deepcopy(raw)
    name = cfg.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("config.name is required (non-empty string)")
    cfg["name"] = name.strip()
    cfg["description"] = str(cfg.get("description") or "")
    seed = cfg.get("seed", 13)
    if not _is_int(seed):
        raise ValueError("config.seed must be an integer")
    cfg["seed"] = int(seed)

    langs_raw = cfg.get("languages")
    if not isinstance(langs_raw, list) or not langs_raw:
        raise ValueError("config.languages must be a non-empty list")
    langs: list[str] = []
    for item in langs_raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"config.languages entries must be non-empty strings, got {item!r}")
        code = item.strip().lower()
        if code in langs:
            raise ValueError(f"config.languages contains duplicate language {code!r}")
        langs.append(code)
    if ANCHOR_LANG not in langs:
        raise ValueError("config.languages must include 'en' (English anchor source)")
    cfg["languages"] = langs

    target = cfg.get("target_anchors")
    if not _is_int(target) or int(target) < 1:
        raise ValueError("config.target_anchors must be an integer >= 1")
    cfg["target_anchors"] = int(target)

    topics_raw = cfg.get("topics")
    if not isinstance(topics_raw, dict) or not topics_raw:
        raise ValueError("config.topics must be a non-empty object mapping topic -> list of English titles")
    topics: dict[str, list[str]] = {}
    for topic, titles in topics_raw.items():
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(f"config.topics keys must be non-empty strings, got {topic!r}")
        if not isinstance(titles, list) or not titles:
            raise ValueError(f"config.topics[{topic!r}] must be a non-empty list of titles")
        cleaned: list[str] = []
        for title in titles:
            if not isinstance(title, str) or not title.strip():
                raise ValueError(f"config.topics[{topic!r}] contains an empty/non-string title: {title!r}")
            cleaned.append(" ".join(title.split()))
        topics[topic.strip()] = cleaned
    cfg["topics"] = topics
    n_topics = len(topics)

    per_topic = cfg.get("per_topic")
    if per_topic is not None:
        if not _is_int(per_topic) or int(per_topic) < 0:
            raise ValueError("config.per_topic must be an integer >= 0")
        if int(per_topic) * n_topics != cfg["target_anchors"]:
            raise ValueError(
                f"config.per_topic ({per_topic}) x {n_topics} topics must equal target_anchors "
                f"({cfg['target_anchors']})"
            )
        cfg["per_topic"] = int(per_topic)
    else:
        base, rem = divmod(cfg["target_anchors"], n_topics)
        if base == 0:
            raise ValueError("config.target_anchors must be >= number of topics when per_topic is omitted")
        cfg["per_topic"] = None

    acq_raw = cfg.get("acquisition")
    if acq_raw is None:
        acq_raw = {}
    if not isinstance(acq_raw, dict):
        raise ValueError("config.acquisition must be a JSON object")
    allowed_acq = set(DEFAULT_ACQUISITION)
    bad_acq = sorted(set(acq_raw) - allowed_acq)
    if bad_acq:
        raise ValueError(f"unknown acquisition config key(s): {bad_acq}")
    acq = dict(DEFAULT_ACQUISITION)
    acq.update(acq_raw)
    if acq.get("source") != "wikipedia_pages":
        raise ValueError("acquisition.source must be 'wikipedia_pages'")
    if not isinstance(acq.get("fetch_missing"), bool):
        raise ValueError("acquisition.fetch_missing must be a boolean")
    for key in ("min_words", "max_words"):
        if not _is_int(acq.get(key)) or int(acq[key]) < 1:
            raise ValueError(f"acquisition.{key} must be an integer >= 1")
    if int(acq["max_words"]) <= int(acq["min_words"]):
        raise ValueError("acquisition.max_words must be > acquisition.min_words")
    interval = acq.get("min_interval_sec")
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or float(interval) < 0:
        raise ValueError("acquisition.min_interval_sec must be a number >= 0")
    acq["min_interval_sec"] = float(interval)
    acq["min_words"] = int(acq["min_words"])
    acq["max_words"] = int(acq["max_words"])
    if not isinstance(acq.get("user_agent"), str) or not acq["user_agent"].strip():
        raise ValueError("acquisition.user_agent must be a non-empty string")
    if not isinstance(acq.get("batched_langlinks"), bool):
        raise ValueError("acquisition.batched_langlinks must be a boolean")
    cfg["acquisition"] = acq

    for key in ("paths", "logging", "seed_source"):
        if key in cfg and cfg[key] is not None and not isinstance(cfg[key], dict):
            raise ValueError(f"config.{key} must be a JSON object")
    log_cfg = cfg.get("logging") or {}
    hb = log_cfg.get("heartbeat_sec", DEFAULT_HEARTBEAT_SEC)
    if isinstance(hb, bool) or not isinstance(hb, (int, float)) or not (0 < float(hb) <= MAX_HEARTBEAT_SEC):
        raise ValueError(
            f"logging.heartbeat_sec must be a number in (0, {MAX_HEARTBEAT_SEC}] seconds "
            "(progress JSONL must be refreshed at least every 30 s)"
        )
    cfg["logging"] = {"heartbeat_sec": float(hb)}
    cfg["seed_source"] = dict(cfg.get("seed_source") or {})
    return cfg


def load_base_config(path: str | Path) -> dict[str, Any]:
    """Load + validate a base-corpus config JSON file."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"base-corpus config not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_json_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in base-corpus config {p}: {exc}") from exc
    cfg = validate_base_config(raw)
    cfg["_config_path"] = str(p)
    return cfg


def topic_quotas(cfg: dict[str, Any]) -> dict[str, int]:
    """Per-topic accepted-anchor quotas (sum == target_anchors)."""
    topics = list(cfg["topics"].keys())
    n = len(topics)
    per_topic = cfg.get("per_topic")
    if per_topic is not None:
        return {t: int(per_topic) for t in topics}
    base, rem = divmod(int(cfg["target_anchors"]), n)
    return {t: base + (1 if i < rem else 0) for i, t in enumerate(topics)}


def build_candidate_plan(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Round-robin, topic-balanced candidate plan with duplicates removed.

    Returns ``(plan, duplicates)``.  Each plan entry has ``candidate_index`` (1-based),
    ``round`` (1-based), ``topic``, ``title``, ``topic_quota``.  Titles repeated across (or inside)
    topics are kept at their first occurrence; later duplicates are reported in ``duplicates``.
    """
    topics = cfg["topics"]
    quotas = topic_quotas(cfg)
    seen: dict[str, str] = {}
    dedup: dict[str, list[str]] = {}
    duplicates: list[dict[str, Any]] = []
    for topic in topics:
        dedup[topic] = []
        for title in topics[topic]:
            if title in seen:
                duplicates.append({"topic": topic, "title": title, "first_topic": seen[title]})
                continue
            seen[title] = topic
            dedup[topic].append(title)
    max_len = max((len(v) for v in dedup.values()), default=0)
    plan: list[dict[str, Any]] = []
    idx = 0
    for rnd in range(max_len):
        for topic in topics:
            if int(quotas.get(topic, 0)) <= 0:
                continue
            titles = dedup[topic]
            if rnd < len(titles):
                idx += 1
                plan.append({
                    "candidate_index": idx,
                    "round": rnd + 1,
                    "topic": topic,
                    "title": titles[rnd],
                    "topic_quota": int(quotas[topic]),
                })
    return plan, duplicates


def compute_pool_hash(cfg: dict[str, Any], plan: list[dict[str, Any]]) -> str:
    """Content hash of the effective acquisition identity (languages, filters, ordered plan)."""
    payload = {
        "schema": SCHEMA_VERSION,
        "languages": list(cfg["languages"]),
        "min_words": int(cfg["acquisition"]["min_words"]),
        "max_words": int(cfg["acquisition"]["max_words"]),
        "plan": [[c["title"], c["topic"]] for c in plan],
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def resolve_paths(
    cfg: dict[str, Any],
    *,
    root: str | Path | None = None,
    output_dir: str | Path | None = None,
    raw_cache_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    progress_file: str | Path | None = None,
    console_log: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Resolve config/CLI paths (config paths are relative to ``root``; CLI paths to cwd)."""
    root_path = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    pcfg = cfg.get("paths") or {}

    def _config_path(value: str) -> Path:
        q = Path(value).expanduser()
        return q.resolve() if q.is_absolute() else (root_path / q).resolve()

    def _cli_path(value: str | Path) -> Path:
        return Path(value).expanduser().resolve()

    out = _cli_path(output_dir) if output_dir is not None else _config_path(str(pcfg.get("output_dir") or DEFAULT_PATHS["output_dir"]))
    raw = _cli_path(raw_cache_dir) if raw_cache_dir is not None else _config_path(str(pcfg.get("raw_cache_dir") or DEFAULT_PATHS["raw_cache_dir"]))
    logs = _cli_path(log_dir) if log_dir is not None else _config_path(str(pcfg.get("log_dir") or DEFAULT_PATHS["log_dir"]))
    ckpt = _cli_path(checkpoint_dir) if checkpoint_dir is not None else _config_path(str(pcfg.get("checkpoint_dir") or DEFAULT_PATHS["checkpoint_dir"]))
    if progress_file is not None:
        prog = _cli_path(progress_file)
    elif pcfg.get("progress_file"):
        prog = _config_path(str(pcfg["progress_file"]))
    else:
        prog = logs / "progress.jsonl"
    if console_log is not None:
        con = _cli_path(console_log)
    elif pcfg.get("console_log"):
        con = _config_path(str(pcfg["console_log"]))
    else:
        con = logs / "console.log"
    return {
        "output_dir": out,
        "raw_cache_dir": raw,
        "log_dir": logs,
        "progress_file": prog,
        "console_log": con,
        "stage_dir": logs / "stages",
        "checkpoint_dir": ckpt,
    }


# ------------------------------------------------------------------------------------------------
# Progress logging (flushed console + structured JSONL + heartbeat + per-stage logs)
# ------------------------------------------------------------------------------------------------


def _fmt_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = f"{value:.3f}".rstrip("0").rstrip(".")
        return text or "0"
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)
        return text if len(text) <= 200 else text[:197] + "..."
    return str(value)


def format_console_line(rec: dict[str, Any]) -> str:
    """Format one progress record as a single console line (timestamp, stage, event, fields)."""
    line = f"[{rec.get('ts', '')}] [+{float(rec.get('elapsed_sec', 0.0)):.1f}s] [{rec.get('stage', '')}] {rec.get('event', '')}"
    message = rec.get("message")
    if message:
        line = f"{line}: {message}"
    extras: list[str] = []
    for key, value in rec.items():
        if key in _CONSOLE_SKIP or value is None:
            continue
        extras.append(f"{key}={_fmt_value(value)}")
    if extras:
        line = f"{line} " + " ".join(extras)
    return line


class PilotProgress:
    """Timestamped flushed console progress + structured JSONL + heartbeat ticker.

    * JSONL records are appended (UTF-8, one JSON object per line) to ``jsonl_path`` and flushed
      immediately; the same record is mirrored to ``stage_dir/<stage>.jsonl`` when ``stage_dir``
      is set.
    * Console lines (``[UTC] [+elapsed] [stage] event key=value ...``) are printed to ``stream``
      (flushed) and appended to ``console_log_path`` when configured.
    * A daemon ticker writes a ``heartbeat`` record at most every ``heartbeat_sec`` seconds since
      the last record, so monitoring sees at least one update every <= 30 s even during long
      rate-limit sleeps.  Never reads or logs secrets; this stage makes no paid API calls.
    """

    def __init__(
        self,
        *,
        jsonl_path: Path | str | None = None,
        console_log_path: Path | str | None = None,
        stage_dir: Path | str | None = None,
        echo: bool = True,
        stream: Any = None,
        heartbeat_sec: float = DEFAULT_HEARTBEAT_SEC,
        start_ticker: bool = True,
        clock: Callable[[], float] = time.time,
        run_id: str | None = None,
    ):
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.console_log_path = Path(console_log_path) if console_log_path is not None else None
        self.stage_dir = Path(stage_dir) if stage_dir is not None else None
        self.echo = bool(echo)
        self._stream = stream if stream is not None else sys.stdout
        self.heartbeat_sec = float(heartbeat_sec)
        self._clock = clock
        self._start = float(self._clock())
        self.run_id = run_id or f"{utc_now_iso()}-{os.getpid()}"
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_mono = time.monotonic()
        self._last_record: dict[str, Any] = {}
        self._records_written = 0
        for path in (self.jsonl_path, self.console_log_path):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        if self.stage_dir is not None:
            self.stage_dir.mkdir(parents=True, exist_ok=True)
        if start_ticker and self.heartbeat_sec > 0:
            self._thread = threading.Thread(target=self._ticker_loop, name="pilot-progress-ticker", daemon=True)
            self._thread.start()

    @property
    def elapsed(self) -> float:
        return float(self._clock()) - self._start

    @property
    def records_written(self) -> int:
        return self._records_written

    def _console_safe(self, text: str) -> str:
        encoding = getattr(self._stream, "encoding", None) or "utf-8"
        try:
            text.encode(encoding)
            return text
        except (UnicodeEncodeError, LookupError):
            return text.encode("ascii", "backslashreplace").decode("ascii")

    def _append_line(self, path: Path, line: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.write("\n")
            fh.flush()

    def _write(self, rec: dict[str, Any]) -> None:
        json_line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), default=str)
        if self.jsonl_path is not None:
            self._append_line(self.jsonl_path, json_line)
        if self.stage_dir is not None:
            stage = str(rec.get("stage") or "misc")
            safe_stage = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in stage) or "misc"
            self._append_line(self.stage_dir / f"{safe_stage}.jsonl", json_line)
        console_line = self._console_safe(format_console_line(rec))
        if self.console_log_path is not None:
            self._append_line(self.console_log_path, console_line)
        if self.echo:
            try:
                print(console_line, file=self._stream, flush=True)
            except Exception:  # noqa: BLE001 - progress logging must never kill a run
                pass
        self._last_record = rec
        self._last_mono = time.monotonic()
        self._records_written += 1

    def emit(
        self,
        stage: str,
        event: str,
        *,
        message: str | None = None,
        echo: bool = True,
        **fields: Any,
    ) -> dict[str, Any]:
        """Write one progress record to JSONL (and stage log / console); flushed immediately."""
        del echo
        with self._lock:
            rec: dict[str, Any] = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "ts": utc_now_iso(),
                "elapsed_sec": round(self.elapsed, 2),
                "run_id": self.run_id,
                "stage": str(stage),
                "event": str(event),
            }
            if message is not None:
                rec["message"] = str(message)
            rec.update(fields)
            self._write(rec)
            return rec

    def _ticker_loop(self) -> None:
        interval = max(0.01, self.heartbeat_sec)
        while not self._stop.wait(interval):
            try:
                with self._lock:
                    idle = time.monotonic() - self._last_mono
                    if idle < interval * 0.9:
                        continue
                    last = dict(self._last_record)
                    rec: dict[str, Any] = {
                        "schema_version": PROGRESS_SCHEMA_VERSION,
                        "ts": utc_now_iso(),
                        "elapsed_sec": round(self.elapsed, 2),
                        "run_id": self.run_id,
                        "stage": last.get("stage", "init"),
                        "event": "heartbeat",
                        "message": f"still running (no new event for {idle:.1f}s)",
                        "last_event": last.get("event"),
                        "since_last_event_sec": round(idle, 2),
                    }
                    for key in _HEARTBEAT_FIELDS:
                        if key in last and last[key] is not None:
                            rec[key] = last[key]
                    self._write(rec)
            except Exception:  # noqa: BLE001 - never kill a run from the heartbeat thread
                continue

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def __enter__(self) -> PilotProgress:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ------------------------------------------------------------------------------------------------
# Resume-safe candidate checkpoints
# ------------------------------------------------------------------------------------------------


class CandidateCheckpoint:
    """Per-candidate atomic checkpoint directory keyed by pool hash + safe title filename."""

    def __init__(self, root: Path | str, pool_hash: str, *, enabled: bool = True):
        self.root = Path(root)
        self.pool_hash = str(pool_hash)
        self.enabled = bool(enabled)
        self.directory = self.root / self.pool_hash[:16]

    def _path(self, title: str) -> Path:
        return self.directory / wikipages._safe_filename(title)

    def load(self, title: str) -> dict[str, Any] | None:
        """Return the checkpointed outcome for ``title`` or None if absent/invalid/stale."""
        if not self.enabled:
            return None
        path = self._path(title)
        if not path.exists():
            return None
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - corrupted checkpoint is a miss (raw cache still intact)
            return None
        if not isinstance(obj, dict):
            return None
        if (
            obj.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
            or obj.get("pool_hash") != self.pool_hash
            or obj.get("title") != title
            or not isinstance(obj.get("outcome"), dict)
        ):
            return None
        outcome = obj["outcome"]
        if outcome.get("status") not in ("ok", "rejected"):
            return None
        return outcome

    def save(self, title: str, outcome: dict[str, Any]) -> Path:
        """Atomically persist a candidate outcome (tmp + fsync + replace)."""
        path = self._path(title)
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "pool_hash": self.pool_hash,
            "title": title,
            "saved_utc": utc_now_iso(),
            "outcome": outcome,
        }
        wikipages._write_json_atomic(path, payload)
        return path


# ------------------------------------------------------------------------------------------------
# Candidate acquisition (uses synth_mqm.wikipages raw cache + validation)
# ------------------------------------------------------------------------------------------------


def _norm_revision_id(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def evaluate_candidate(
    title: str,
    *,
    langs: list[str],
    session: Any,
    limiter: wikipages.RateLimiter | None,
    raw_root: Path,
    refresh: bool = False,
    fetch_missing: bool = True,
    min_words: int = 100,
    max_words: int = 26000,
    stats: dict[str, int] | None = None,
    on_lang_done: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Acquire + validate one candidate title across all ``langs``.

    Returns ``{"status": "ok", "en_title_resolved", "pages": {lang: metadata}}`` or
    ``{"status": "rejected", "en_title_resolved", "reasons": {lang: reason}}``.  Raw JSON pages and
    langlinks are cached under ``raw_root`` by :mod:`synth_mqm.wikipages`; network/transport
    failures raise :class:`synth_mqm.wikipages.WikipediaAcquisitionError` (not a rejection).
    ``on_lang_done`` is called once per acquired/skipped language with progress details.  Page
    fetching stops at the first failing language (a candidate must pass in every language).
    """
    n_langs = len(langs)
    raw_root = Path(raw_root)

    def _notify(ev: dict[str, Any]) -> None:
        if on_lang_done is not None:
            on_lang_done(ev)

    ll = wikipages.resolve_langlinks(
        title, session=session, limiter=limiter, raw_root=raw_root, refresh=refresh, stats=stats,
    )
    resolved_en = str(ll.get("resolved_en_title") or title)
    if ll.get("missing"):
        _notify({
            "lang": ANCHOR_LANG, "lang_index": langs.index(ANCHOR_LANG) + 1 if ANCHOR_LANG in langs else 1,
            "n_langs": n_langs, "ok": False, "reason": "missing_en_page", "words": None, "chars": None,
            "cached": False, "skipped": True, "title": resolved_en,
        })
        return {"status": "rejected", "en_title_resolved": resolved_en, "reasons": {ANCHOR_LANG: "missing_en_page"}, "pages_count": 0}

    langlinks = ll.get("langlinks") or {}
    titles: dict[str, str | None] = {}
    for lang in langs:
        titles[lang] = resolved_en if lang == ANCHOR_LANG else langlinks.get(lang)
    missing_links = [lang for lang in langs if not titles.get(lang)]
    if missing_links:
        for lang in missing_links:
            _notify({
                "lang": lang, "lang_index": langs.index(lang) + 1, "n_langs": n_langs, "ok": False,
                "reason": "missing_langlink", "words": None, "chars": None, "cached": False,
                "skipped": True, "title": None,
            })
        return {
            "status": "rejected", "en_title_resolved": resolved_en,
            "reasons": {lang: "missing_langlink" for lang in missing_links}, "pages_count": 0,
        }

    pages_meta: dict[str, dict[str, Any]] = {}
    reasons: dict[str, str] = {}
    for lang in langs:
        requested = str(titles[lang])
        # NOTE: loop short-circuits on the first failing language (see below) to avoid wasting
        # rate-limited MediaWiki requests on a candidate that will be rejected anyway.
        cache_path = raw_root / lang / wikipages._safe_filename(requested)
        had_cache = cache_path.exists() and not refresh
        page = wikipages.fetch_page(
            lang, requested, session=session, limiter=limiter, raw_root=raw_root,
            refresh=refresh, fetch_missing=fetch_missing, stats=stats,
        )
        ok, why = wikipages.validate_page(page, min_words=min_words, max_words=max_words)
        extract = page.get("extract") if isinstance(page.get("extract"), str) else ""
        words = word_count(extract)
        chars = len(extract)
        rev_id = _norm_revision_id(page.get("revision_id"))
        meta = {
            "requested_title": requested,
            "resolved_title": str(page.get("resolved_title") or requested),
            "pageid": page.get("pageid"),
            "revision_id": rev_id,
            "revision_timestamp": page.get("revision_timestamp"),
            "retrieved_at": page.get("retrieved_at"),
            "url": str(page.get("url") or ""),
            "words": int(words),
            "chars": int(chars),
        }
        pages_meta[lang] = meta
        if not ok:
            reasons[lang] = why
        _notify({
            "lang": lang, "lang_index": langs.index(lang) + 1, "n_langs": n_langs, "ok": bool(ok),
            "reason": "ok" if ok else why, "words": int(words), "chars": int(chars),
            "cached": bool(had_cache), "skipped": False, "title": meta["resolved_title"],
        })
        if not ok:
            break  # one failing language rejects the candidate; skip remaining languages
    if reasons:
        return {
            "status": "rejected", "en_title_resolved": resolved_en, "reasons": reasons,
            "pages_count": len(pages_meta),
        }
    return {
        "status": "ok", "en_title_resolved": resolved_en, "pages": pages_meta,
        "langs": list(langs),
    }


def _follow_redirect_chain(title: str, normalized: dict[str, str], redirects: dict[str, str]) -> str:
    """Follow MediaWiki ``normalized`` + ``redirects`` mappings from a requested title to its target."""
    current = title
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        nxt = normalized.get(current)
        if nxt is not None and nxt != current:
            current = nxt
            continue
        nxt = redirects.get(current)
        if nxt is not None and nxt != current:
            current = nxt
            continue
        break
    return current


def _merge_langlinks_parts(existing: dict[str, Any] | None, part: dict[str, Any]) -> dict[str, Any]:
    """Merge continuation parts of one MediaWiki page object (e.g. split langlinks lists)."""
    if existing is None:
        return copy.deepcopy(part)
    merged = copy.deepcopy(existing)
    links = [ll for ll in (merged.get("langlinks") or []) if isinstance(ll, dict)]
    seen = {str(ll.get("lang")) for ll in links}
    for ll in part.get("langlinks") or []:
        if isinstance(ll, dict) and ll.get("lang") and str(ll.get("lang")) not in seen:
            links.append(copy.deepcopy(ll))
            seen.add(str(ll.get("lang")))
    merged["langlinks"] = links
    if part.get("missing"):
        merged["missing"] = True
    if merged.get("pageid") is None and part.get("pageid") is not None:
        merged["pageid"] = part.get("pageid")
    if part.get("title"):
        merged["title"] = part.get("title")
    return merged


def prefetch_langlinks(
    titles: list[str],
    *,
    session: Any,
    limiter: wikipages.RateLimiter | None,
    raw_root: Path,
    refresh: bool = False,
    stats: dict[str, int] | None = None,
    batch_size: int = LANGLLINKS_BATCH_SIZE,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Fill the langlinks raw cache for many English titles using batched MediaWiki queries.

    ``action=query&prop=langlinks`` accepts multiple titles per request (up to 50 for anonymous
    clients; full-text ``prop=extracts`` does not), which cuts langlink requests from one per
    candidate to a handful for the whole pool.  Cache files match the schema/location written by
    :func:`synth_mqm.wikipages.resolve_langlinks`; existing entries are left untouched unless
    ``refresh``.  Implements ``normalized``/``redirects`` mapping and ``continue`` continuation.
    HTTP failures propagate as :class:`synth_mqm.wikipages.WikipediaAcquisitionError`; the runner
    treats them as non-fatal (candidates fall back to per-candidate resolution).
    """
    raw_root = Path(raw_root)
    unique_titles = list(dict.fromkeys(titles))
    pending = [
        t for t in unique_titles
        if refresh or not (raw_root / "_langlinks" / wikipages._safe_filename(t)).exists()
    ]
    skipped_cached = len(unique_titles) - len(pending)
    step = max(1, int(batch_size))
    batches = [pending[i:i + step] for i in range(0, len(pending), step)]
    url = wikipages.API_TEMPLATE.format(lang="en")
    written = 0
    for batch_index, chunk in enumerate(batches, start=1):
        params: dict[str, Any] = {
            "action": "query", "format": "json", "formatversion": "2", "titles": "|".join(chunk),
            "prop": "langlinks", "lllimit": "max", "redirects": "1",
        }
        normalized: dict[str, str] = {}
        redirects: dict[str, str] = {}
        pages_by_title: dict[str, dict[str, Any]] = {}
        requests_used = 0
        while True:
            data = wikipages._get_json(session, url, params, limiter=limiter, stats=stats)
            requests_used += 1
            query = data.get("query") or {}
            for item in query.get("normalized") or []:
                if isinstance(item, dict) and item.get("from") and item.get("to"):
                    normalized[str(item["from"])] = str(item["to"])
            for item in query.get("redirects") or []:
                if isinstance(item, dict) and item.get("from") and item.get("to"):
                    redirects[str(item["from"])] = str(item["to"])
            for page in query.get("pages") or []:
                if isinstance(page, dict) and page.get("title") is not None:
                    key = str(page["title"])
                    pages_by_title[key] = _merge_langlinks_parts(pages_by_title.get(key), page)
            cont = data.get("continue")
            if not isinstance(cont, dict) or not cont:
                break
            params = {**params, **{str(k): str(v) for k, v in cont.items()}}
        retrieved_at = utc_now_iso()
        for requested in chunk:
            final_title = _follow_redirect_chain(requested, normalized, redirects)
            page = pages_by_title.get(final_title) or pages_by_title.get(requested) or {}
            langlinks: dict[str, str] = {}
            for ll in page.get("langlinks") or []:
                if isinstance(ll, dict) and ll.get("lang") and ll.get("title"):
                    langlinks[str(ll["lang"])] = str(ll["title"])
            missing = bool(page.get("missing")) or not bool(page)
            out = {
                "retrieved_at": retrieved_at,
                "en_title": requested,
                "resolved_en_title": requested if missing else str(page.get("title") or final_title or requested),
                "pageid": page.get("pageid"),
                "missing": missing,
                "langlinks": langlinks,
            }
            wikipages._write_json_atomic(raw_root / "_langlinks" / wikipages._safe_filename(requested), out)
            written += 1
        if stats is not None:
            stats["langlinks_fetched"] = stats.get("langlinks_fetched", 0) + len(chunk)
        if on_event is not None:
            on_event("batch_done", {
                "batch_index": batch_index, "batches_total": len(batches), "titles_batch": len(chunk),
                "requests": requests_used, "written": written, "skipped_cached": skipped_cached,
            })
    return {
        "pending": len(pending), "skipped_cached": skipped_cached, "written": written,
        "batches": len(batches), "batch_size": step,
    }


def summarize_rejections(rejected: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate rejected candidates by reason family / language / topic / exact detail."""
    by_reason: Counter[str] = Counter()
    by_language: Counter[str] = Counter()
    detail: Counter[str] = Counter()
    by_topic: Counter[str] = Counter()
    for rej in rejected:
        by_topic[str(rej.get("topic") or "?")] += 1
        for lang, reason in (rej.get("reasons") or {}).items():
            family = str(reason).split(":", 1)[0]
            by_reason[family] += 1
            by_language[str(lang)] += 1
            detail[f"{lang}:{reason}"] += 1
    return {
        "by_reason": dict(sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_language": {k: by_language[k] for k in sorted(by_language)},
        "by_topic": dict(by_topic),
        "detail": dict(sorted(detail.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


# ------------------------------------------------------------------------------------------------
# Rows, stats, reports
# ------------------------------------------------------------------------------------------------


def compute_language_stats(docs: list[dict[str, Any]], langs: list[str]) -> dict[str, dict[str, Any]]:
    """Per-language doc counts + word/char stats (used by writer and validator)."""
    out: dict[str, dict[str, Any]] = {}
    for lang in langs:
        lang_docs = [d for d in docs if d.get("lang") == lang]
        words = [int(d["stats"]["words"]) for d in lang_docs]
        chars = [int(d["stats"]["chars"]) for d in lang_docs]
        out[lang] = {
            "docs": len(lang_docs),
            "anchors": len({d["anchor_id"] for d in lang_docs}),
            "words_total": sum(words),
            "words_min": min(words) if words else 0,
            "words_median": float(statistics.median(words)) if words else 0.0,
            "words_mean": round(sum(words) / len(words), 2) if words else 0.0,
            "words_max": max(words) if words else 0,
            "chars_total": sum(chars),
        }
    return out


def compute_topic_stats(
    docs: list[dict[str, Any]], topics: list[str], quotas: dict[str, int],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for topic in topics:
        t_docs = [d for d in docs if d.get("topic") == topic]
        anchors = len({d["anchor_id"] for d in t_docs})
        out[topic] = {
            "quota": int(quotas.get(topic, 0)),
            "anchors": anchors,
            "documents": len(t_docs),
            "words_total": sum(int(d["stats"]["words"]) for d in t_docs),
        }
    return out


def _assign_anchor_id(source_title: str, used_ids: set[str]) -> str:
    base = f"{ANCHOR_LANG}:{wikipages._slug(source_title)}"
    anchor_id = base
    n = 2
    while anchor_id in used_ids:
        anchor_id = f"{base}-{n}"
        n += 1
    used_ids.add(anchor_id)
    return anchor_id


def _load_extract(outcome: dict[str, Any], lang: str, *, raw_root: Path, session: Any) -> tuple[dict[str, Any], str]:
    """Read the cached raw page text for an accepted candidate and verify revision metadata."""
    pm = outcome["pages"][lang]
    requested = str(pm["requested_title"])
    try:
        page = wikipages.fetch_page(
            lang, requested, session=session, limiter=None, raw_root=raw_root, refresh=False,
            fetch_missing=False, stats=None,
        )
    except wikipages.WikipediaAcquisitionError as exc:
        raise wikipages.WikipediaAcquisitionError(
            f"raw cache page missing for accepted checkpoint ({lang}:{requested}); "
            "restore the raw cache or rerun with --refresh-pages"
        ) from exc
    resolved = str(page.get("resolved_title") or requested)
    rev_id = _norm_revision_id(page.get("revision_id"))
    if resolved != pm.get("resolved_title") or rev_id != pm.get("revision_id"):
        raise wikipages.WikipediaAcquisitionError(
            f"raw cache page changed since checkpoint for {lang}:{requested} "
            f"(checkpoint revision {pm.get('revision_id')}, cache revision {rev_id}); "
            "rerun with --refresh-pages to re-acquire"
        )
    extract = page.get("extract") if isinstance(page.get("extract"), str) else ""
    return page, extract


def build_rows(
    accepted: list[dict[str, Any]], langs: list[str], *, raw_root: Path, session: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build anchor rows (one per anchor) and document rows (one per anchor x language)."""
    anchor_rows: list[dict[str, Any]] = []
    doc_rows: list[dict[str, Any]] = []
    doc_index = 0
    for anchor in accepted:
        anchor_index = int(anchor["anchor_index"])
        anchor_id = str(anchor["anchor_id"])
        source_title = str(anchor["source_title"])
        resolved_en = str(anchor["en_title_resolved"])
        topic = str(anchor["topic"])
        doc_ids: list[str] = []
        words_by_lang: dict[str, int] = {}
        chars_by_lang: dict[str, int] = {}
        en_doc: dict[str, Any] | None = None
        for lang_pos, lang in enumerate(langs, start=1):
            page, extract = _load_extract(anchor, lang, raw_root=raw_root, session=session)
            pm = anchor["pages"][lang]
            words = int(word_count(extract))
            chars = int(len(extract))
            doc_index += 1
            doc_id = f"{anchor_id}:{lang}"
            doc_ids.append(doc_id)
            words_by_lang[lang] = words
            chars_by_lang[lang] = chars
            doc = {
                "doc_id": doc_id,
                "anchor_id": anchor_id,
                "anchor_index": anchor_index,
                "doc_index": doc_index,
                "lang": lang,
                "lang_index": lang_pos,
                "source_title": source_title,
                "en_title_resolved": resolved_en,
                "topic": topic,
                "title": str(page.get("resolved_title") or pm["resolved_title"]),
                "url": str(page.get("url") or pm["url"]),
                "revision_id": _norm_revision_id(page.get("revision_id")),
                "timestamp": page.get("revision_timestamp"),
                "retrieved_at": page.get("retrieved_at") or pm.get("retrieved_at"),
                "pageid": page.get("pageid") if page.get("pageid") is not None else pm.get("pageid"),
                "text": extract,
                "stats": {"words": words, "chars": chars},
                "is_anchor_lang": lang == ANCHOR_LANG,
                "license": LICENSE_NAME,
            }
            doc_rows.append(doc)
            if lang == ANCHOR_LANG:
                en_doc = doc
        if en_doc is None:
            raise wikipages.WikipediaAcquisitionError(f"anchor {anchor_id} has no English anchor document")
        anchor_rows.append({
            "anchor_id": anchor_id,
            "anchor_index": anchor_index,
            "anchor_lang": ANCHOR_LANG,
            "source_title": source_title,
            "en_title_resolved": resolved_en,
            "topic": topic,
            "languages": list(langs),
            "missing_languages": [],
            "doc_ids": doc_ids,
            "en_url": en_doc["url"],
            "en_revision_id": en_doc["revision_id"],
            "en_timestamp": en_doc["timestamp"],
            "total_words": sum(words_by_lang.values()),
            "total_chars": sum(chars_by_lang.values()),
            "words_by_lang": words_by_lang,
            "chars_by_lang": chars_by_lang,
            "license": LICENSE_NAME,
        })
    return anchor_rows, doc_rows


def render_license() -> str:
    return (
        "# Data license and attribution\n\n"
        "The documents in this base corpus are plain-text extracts of Wikipedia articles in eight language\n"
        "editions (`en`, `fr`, `de`, `pt`, `es`, `zh`, `ja`, `ru`), licensed under **Creative Commons\n"
        "Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**\n"
        "(https://creativecommons.org/licenses/by-sa/4.0/).\n\n"
        "Attribution: Wikipedia contributors. Per-language article titles, URLs, revision IDs and revision\n"
        "timestamps are recorded in `anchors.jsonl`, `documents.jsonl` and `manifest.json`, and on every\n"
        "document row (`url`, `revision_id`, `timestamp`, `retrieved_at`, `pageid`, `license`).\n\n"
        "Changes: none to the article text itself. Texts are the current Wikipedia article revisions at\n"
        "acquisition time retrieved as MediaWiki plain-text extracts (`action=query&prop=extracts|revisions`,\n"
        "`explaintext=1`, `exsectionformat=plain`); wiki markup, images, templates, tables and reference\n"
        "lists are omitted by that extract format. No LLM calls, translations, perturbations or synthetic\n"
        "rows were generated for this corpus.\n\n"
        "Any redistribution of the text must preserve attribution and the CC BY-SA 4.0 license.\n"
    )


def _md_cell(value: Any) -> str:
    text = _fmt_value(value) if not isinstance(value, str) else value
    return text.replace("|", "\\|").replace("\n", " ")


def render_readme(manifest: dict[str, Any]) -> str:
    cfg = manifest["config"]
    target = manifest["target"]
    ls = manifest["selection"]
    src = cfg.get("seed_source") or {}
    lines: list[str] = []
    lines.append(f"# Base corpus pilot — `{manifest['name']}`")
    lines.append("")
    lines.append(
        f"**{manifest['counts']['anchors']} English Wikipedia anchors × {len(cfg['languages'])} languages = "
        f"{manifest['counts']['documents']} documents** (target {target['anchors']} anchors / "
        f"{target['documents']} documents; status `{manifest['status']}`)."
    )
    lines.append("")
    lines.append(
        "Plain-text Wikipedia article revisions (CC BY-SA 4.0) acquired with the MediaWiki API only. This is a "
        "**base corpus**: no LLM calls, no paid API calls, no perturbations, no candidate/triplet rows. "
        "Attribution (URL, revision id, revision timestamp, retrieved_at, pageid) is stored on every document row."
    )
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("| File | Rows | Bytes | SHA-256 | Description |")
    lines.append("|---|---:|---:|---|---|")
    descriptions = {
        "anchors.jsonl": "one row per accepted anchor (100 rows): topic, 8-language doc ids, per-language word/char stats, English attribution",
        "documents.jsonl": "one row per anchor × language (800 rows): resolved title, attribution URL/revision/timestamp, text, stats {words, chars}",
        "manifest.json": "counts, per-language/per-topic stats, selection + attrition/failures, acquisition/checkpoint metadata, file hashes/rows/bytes, validation, timestamps/elapsed",
        "REPORT.md": "human-readable run report (summary, tables, attrition, hashes, validation)",
        "README.md": "this file (schema, provenance, resume/checkpoint, server runbook, license)",
        "LICENSE-DATA.md": "CC BY-SA 4.0 attribution and modifications statement",
    }
    for name in ("anchors.jsonl", "documents.jsonl", "manifest.json", "REPORT.md", "README.md", "LICENSE-DATA.md"):
        entry = manifest.get("files", {}).get(name)
        if entry:
            lines.append(
                f"| `{name}` | {entry.get('rows', '—')} | {entry['bytes']} | `{entry['sha256']}` | {descriptions.get(name, '')} |"
            )
        elif name == "manifest.json":
            lines.append(f"| `{name}` | — | — | (not self-embedded; see run summary/log) | {descriptions.get(name, '')} |")
    lines.append("")
    lines.append("## Seed selection and over-acquisition")
    lines.append("")
    lines.append("- Config: `configs/pilot100.json` (checked-in candidate pool; deterministic).")
    lines.append(f"- Seed source type: `{src.get('type', 'curated_topic_balanced_pool')}`")
    if src.get("reference"):
        lines.append(f"- Reference: {src['reference']}")
    if src.get("note"):
        lines.append(f"- Note: {src['note']}")
    lines.append(
        f"- Pool: {ls['pool_candidates']} unique candidates across {len(manifest['counts']['by_topic'])} topics; "
        f"quotas: {json.dumps(ls['topic_quotas'], ensure_ascii=False)}; pool hash `{ls['pool_hash']}`."
    )
    lines.append(
        f"- Attempted {ls['candidates_attempted']} candidates → accepted {manifest['counts']['anchors']} / rejected "
        f"{manifest['attrition']['rejected']} / transient errors {manifest['attrition']['errors']}. "
        f"Unattempted pool candidates: {len(ls['unattempted_candidates'])}."
    )
    lines.append("")
    lines.append("## Quality filters")
    lines.append("")
    acq_cfg = cfg["acquisition"]
    lines.append(
        f"Every document passes the existing Wikipedia page validator (`synth_mqm.wikipages.validate_page`): "
        f"not missing, non-empty plain-text extract, not a disambiguation/list title or disambiguation lead, "
        f"`min_words={acq_cfg['min_words']}` and `max_words={acq_cfg['max_words']}` (whitespace tokens with CJK "
        "characters counted individually, `synth_mqm.perturb.word_count`), revision id, revision timestamp and URL present. "
        "A candidate is accepted only when **all** configured languages pass; otherwise it is rejected and recorded "
        "in `manifest.rejected` / `manifest.attrition` (no partial anchors)."
    )
    lines.append("")
    lines.append("## Schemas")
    lines.append("")
    lines.append("- `anchors.jsonl`: " + ", ".join(f"`{k}`" for k in ANCHOR_FIELDS))
    lines.append("- `documents.jsonl`: " + ", ".join(f"`{k}`" for k in DOC_FIELDS))
    lines.append(
        "- `doc_id = <anchor_id>:<lang>`, `anchor_id = en:<slug>` (unique; numeric suffix on slug collisions), "
        "`doc_index` 1..N in anchor-major, language-config order. `stats.words`/`stats.chars` are computed from "
        "the stored `text` at write time."
    )
    lines.append("")
    lines.append("## Resume / checkpoint behavior")
    lines.append("")
    lines.append(
        "- With `acquisition.batched_langlinks=true` the runner first fills the English langlinks cache for the "
        "whole candidate pool with multi-title `action=query&prop=langlinks` requests (<= 50 titles per request; "
        "normalized/redirects/continue handled). Full plain-text extracts (`prop=extracts`) are one page per request "
        "in MediaWiki, so pages are fetched per candidate x language; the runner stops fetching a candidate's "
        "remaining languages at the first validation failure and honors HTTP 429 `Retry-After`/5xx backoff."
    )
    lines.append(
        "- Raw langlinks + page JSON are cached per `(lang, title)` under `paths.raw_cache_dir` "
        f"(`{_rel_path(Path(manifest['acquisition']['raw_cache_dir']), None)}` in the pilot config; shared with the "
        "existing triplet pipeline's standard `data/raw/wikipedia_pages/` cache). Existing cache entries are read "
        "without being rewritten; new pages are written atomically. Cached responses are reused on resume, so no "
        "duplicate HTTP requests are made."
    )
    lines.append(
        "- Each attempted candidate (accepted or rejected) is checkpointed atomically under `paths.checkpoint_dir` "
        f"(`{_rel_path(Path(manifest['acquisition']['checkpoint_dir']), None)}` for the pilot), keyed by a pool hash "
        "computed from languages + `min_words`/`max_words` + the ordered candidate plan. On restart the plan is "
        "replayed in order from checkpoints (no network for checkpointed candidates); the first missing checkpoint is "
        "acquired live. Changing the pool, languages or filters changes the pool hash and re-validates from the raw "
        "cache (still no HTTP unless pages are missing)."
    )
    lines.append(
        "- Transient network/API errors (after the client's retries) are not checkpointed; the run stops with "
        "`status=error`, prints/writes exact progress, and resumes at the failed candidate on the next run. "
        "`--refresh-pages` bypasses both checkpoints and raw cache to re-acquire fresh revisions."
    )
    lines.append(
        "- Artifacts (`anchors.jsonl`, `documents.jsonl`, `manifest.json`, reports) are always rewritten atomically "
        "from the accepted checkpoints + raw cache text; an interrupted run therefore leaves a consistent (possibly "
        "incomplete, `status=incomplete|error`) output folder that the validator accepts only with `--allow-incomplete`."
    )
    lines.append("")
    lines.append("## Progress logging and monitoring")
    lines.append("")
    lines.append(
        "- Console lines: flushed, timestamped `[UTC] [+elapsed] [stage] event key=value ...` with candidate/anchor/doc "
        "index, language, accepted/target counts, percent, elapsed, ETA, failures and HTTP retry stats."
    )
    lines.append(
        "- Structured JSONL: `progress.jsonl` (or `--progress-file`), one JSON object per event, flushed on every write; "
        "a heartbeat ticker writes a `heartbeat` record whenever no event occurred for `heartbeat_sec` (default 15 s, "
        "config-validated ≤ 30 s), copying the latest progress fields. Written to both `progress.jsonl` and "
        "`stages/<stage>.jsonl`."
    )
    lines.append(
        "- Log files: `--log-dir` sets defaults for `progress.jsonl`, `console.log` and `stages/*.jsonl`; "
        "`--progress-file` / `--console-log` override individually. Logs contain no secrets (no `.env`/API key is "
        "read; only public MediaWiki URLs/titles and acquisition metadata are logged)."
    )
    lines.append(
        "- Cost placeholder: this acquisition stage makes zero LLM/paid API calls; `cost_usd=0.0`, `llm_calls=0` are "
        "recorded in the session start and final progress records (`manifest.llm_calls=0`, `manifest.cost_usd=0.0`)."
    )
    lines.append("")
    lines.append("## Server runbook")
    lines.append("")
    lines.append("```bash")
    lines.append("# from the repository root (Linux server, uv environment synced with `uv sync`)")
    lines.append("# base acquisition is stage 1 of the unified config-driven entry point main.py")
    lines.append("mkdir -p data/cache/pilot100/logs")
    lines.append("PYTHONUNBUFFERED=1 nohup uv run python main.py \\")
    lines.append("  --config configs/triplets-8lang-pilot1000.json \\")
    lines.append("  --run-id pilot1000-server-1 \\")
    lines.append("  > data/cache/pilot100/logs/nohup.out 2>&1 &")
    lines.append("echo $! > data/cache/pilot100/logs/runner.pid")
    lines.append("")
    lines.append("# watch structured progress (JSONL, heartbeat every <=15 s):")
    lines.append("tail -f data/cache/pilot1000/logs/pilot1000-server-1/progress.jsonl")
    lines.append("# watch flushed human console log / raw stdout:")
    lines.append("tail -f data/cache/pilot1000/logs/pilot1000-server-1/console.log")
    lines.append("tail -f data/cache/pilot100/logs/nohup.out")
    lines.append("# per-stage logs: data/cache/pilot1000/logs/pilot1000-server-1/stages/*.jsonl")
    lines.append("")
    lines.append("# or inside tmux with tee:")
    lines.append("PYTHONUNBUFFERED=1 uv run python main.py --config configs/triplets-8lang-pilot1000.json --run-id pilot1000-server-1 \\")
    lines.append("  2>&1 | tee data/cache/pilot100/logs/run.log")
    lines.append("")
    lines.append("# resume after interruption/network error (same command; reuses raw cache + checkpoints):")
    lines.append("PYTHONUNBUFFERED=1 uv run python main.py --config configs/triplets-8lang-pilot1000.json --run-id pilot1000-server-1")
    lines.append("")
    lines.append("# custom log locations (run logs go to <log-dir>/<run-id>/):")
    lines.append("PYTHONUNBUFFERED=1 uv run python main.py --config configs/triplets-8lang-pilot1000.json --run-id pilot1000-server-1 \\")
    lines.append("  --log-dir /var/log/synth-mqm/pilot100 / --base-out-dir data/base_corpus/pilot1000")
    lines.append("")
    lines.append("# validate the finished corpus:")
    lines.append("uv run python scripts/validate_base_corpus.py data/base_corpus/pilot100")
    lines.append("```")
    lines.append("")
    lines.append("## Attribution and license")
    lines.append("")
    lines.append(
        "Texts are Wikipedia article revisions licensed **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/). "
        "See `LICENSE-DATA.md`; per-record attribution (`url`, `revision_id`, `timestamp`, `retrieved_at`, `pageid`) "
        "is preserved in `anchors.jsonl`, `documents.jsonl` and `manifest.json`."
    )
    lines.append("")
    return "\n".join(lines)


def render_report(manifest: dict[str, Any]) -> str:
    counts = manifest["counts"]
    target = manifest["target"]
    att = manifest["attrition"]
    run = manifest["run"]
    acq = manifest["acquisition"]
    stats_run = acq.get("stats_this_run") or {}
    lines: list[str] = []
    lines.append(f"# Base corpus pilot report — `{manifest['name']}`")
    lines.append("")
    lines.append(f"- **Status:** `{manifest['status']}` (complete={str(bool(manifest['complete'])).lower()})")
    lines.append(f"- **Created / finished (UTC):** {manifest['created_utc']} → {manifest['finished_utc']} · elapsed {manifest['elapsed_sec']} s")
    lines.append(
        f"- **Corpus:** {counts['anchors']}/{target['anchors']} anchors · {counts['documents']}/{target['documents']} documents · "
        f"languages `{', '.join(manifest['config']['languages'])}` · topics {counts['topics']}"
    )
    lines.append(
        f"- **Selection:** {manifest['selection']['candidates_attempted']} candidates attempted · {counts['anchors']} accepted · "
        f"{att['rejected']} rejected · {att['errors']} transient errors · {len(manifest['selection']['unattempted_candidates'])} pool candidates unattempted"
    )
    lines.append(
        f"- **Resume/checkpoint:** pool hash `{manifest['selection']['pool_hash']}` · checkpoints reused this run "
        f"{manifest['run']['checkpoint_hits_this_run']} · saved this run {manifest['run']['checkpoint_saves_this_run']} · "
        f"resumed={str(bool(manifest['run']['resumed'])).lower()}"
    )
    lines.append(
        f"- **MediaWiki HTTP this run:** requests {stats_run.get('http_requests', 0)} · 429s {stats_run.get('rate_limit_429', 0)} · "
        f"errors {stats_run.get('http_errors', 0)} · langlinks fetched/cached {stats_run.get('langlinks_fetched', 0)}/"
        f"{stats_run.get('langlinks_cache_hits', 0)} · pages fetched/cached {stats_run.get('pages_fetched', 0)}/"
        f"{stats_run.get('pages_cache_hits', 0)}"
    )
    lines.append(
        f"- **Cost:** `${manifest['cost_usd']}` · LLM calls {manifest['llm_calls']} · paid API calls {manifest['paid_api_calls']} "
        "(acquisition-only: Wikipedia MediaWiki API, no LLM/perturbation generation)"
    )
    lines.append(f"- **Raw cache:** `{manifest['acquisition']['raw_cache_dir']}` · **checkpoint dir:** `{manifest['acquisition']['checkpoint_dir']}`")
    lines.append(f"- **Logs:** `{manifest['paths']['progress_file']}` · console `{manifest['paths']['console_log']}`")
    lines.append(f"- **Run id:** `{run['run_id']}`")
    lines.append("")
    if not manifest["complete"]:
        lines.append("## Incomplete run")
        lines.append("")
        lines.append(f"- Error: `{manifest.get('error') or 'target not reached (pool exhausted or interrupted)'}`")
        lines.append(f"- Remaining needed by topic: `{json.dumps(manifest['selection']['remaining_needed_by_topic'], ensure_ascii=False)}`")
        lines.append(f"- Unattempted candidates: {len(manifest['selection']['unattempted_candidates'])}")
        lines.append("- Resume with the same command; checkpointed candidates and cached raw pages are reused.")
        lines.append("")
    lines.append("## Per-topic selection")
    lines.append("")
    lines.append("| Topic | Quota | Accepted | Documents | Words | Rejected candidates |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    rej_by_topic = manifest["attrition"].get("by_topic") or {}
    for topic, st in counts["by_topic"].items():
        lines.append(
            f"| {_md_cell(topic)} | {st['quota']} | {st['anchors']} | {st['documents']} | {st['words_total']} | {rej_by_topic.get(topic, 0)} |"
        )
    lines.append("")
    lines.append("## Per-language statistics")
    lines.append("")
    lines.append("| Lang | Docs | Anchors | Words total | Min | Median | Mean | Max | Chars total |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lang, st in counts["by_language"].items():
        lines.append(
            f"| {lang} | {st['docs']} | {st['anchors']} | {st['words_total']} | {st['words_min']} | "
            f"{_fmt_value(st['words_median'])} | {_fmt_value(st['words_mean'])} | {st['words_max']} | {st['chars_total']} |"
        )
    lines.append("")
    lines.append(
        f"Totals: {counts['totals']['words']} words · {counts['totals']['chars']} chars. "
        f"Min words per document across the corpus: {min((st['words_min'] for st in counts['by_language'].values()), default=0)} "
        f"(filter `min_words={manifest['config']['acquisition']['min_words']}`, `max_words={manifest['config']['acquisition']['max_words']}`)."
    )
    lines.append("")
    lines.append("## Attrition / rejected candidates")
    lines.append("")
    if manifest["rejected"]:
        lines.append("| Reason family | Count |")
        lines.append("|---|---:|")
        for reason, n in (manifest["attrition"].get("by_reason") or {}).items():
            lines.append(f"| {_md_cell(reason)} | {n} |")
        lines.append("")
        lines.append("| # | Topic | Candidate (en) | Rejection reasons (lang: reason) |")
        lines.append("|---:|---|---|---|")
        for rej in manifest["rejected"]:
            reasons = ", ".join(f"{lg}: {rs}" for lg, rs in (rej.get("reasons") or {}).items())
            lines.append(
                f"| {rej.get('candidate_index')} | {_md_cell(rej.get('topic', ''))} | {_md_cell(rej.get('title', ''))} | {_md_cell(reasons)} |"
            )
    else:
        lines.append("No rejected candidates.")
    lines.append("")
    if manifest["failures"]:
        lines.append("### Transient errors")
        lines.append("")
        lines.append("| # | Topic | Candidate (en) | Error |")
        lines.append("|---:|---|---|---|")
        for err in manifest["failures"]:
            lines.append(
                f"| {err.get('candidate_index')} | {_md_cell(err.get('topic', ''))} | {_md_cell(err.get('title', ''))} | {_md_cell(err.get('error', ''))} |"
            )
        lines.append("")
    lines.append("## Files and hashes")
    lines.append("")
    lines.append("| File | Rows | Bytes | SHA-256 |")
    lines.append("|---|---:|---:|---|")
    for name, entry in manifest["files"].items():
        lines.append(f"| `{name}` | {entry.get('rows', '—')} | {entry['bytes']} | `{entry['sha256']}` |")
    lines.append("")
    lines.append(
        "`manifest.json` and `REPORT.md` do not embed their own hashes (self-reference is impossible); every other "
        "output file is listed in `manifest.files` with size, SHA-256 and row count, and the validator recomputes them."
    )
    lines.append("")
    lines.append("## Validation")
    lines.append("")
    val = manifest.get("validation") or {}
    lines.append(f"- ok: `{str(bool(val.get('ok'))).lower()}` · checked {val.get('checked_utc', '—')}")
    if val.get("errors"):
        for err in val["errors"]:
            lines.append(f"- ERROR: {_md_cell(err)}")
    lines.append(
        "- Checks: manifest file hashes/bytes/rows; 100 anchors × 8 languages; all 8 languages per anchor; unique "
        "anchor ids/titles and per-language doc titles; min/max word filters recomputed from text; attribution "
        "URL/revision/timestamp; strict document/anchor field allow-lists (no perturbed/LLM rows or files); "
        "no LLM/paid calls."
    )
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("uv run python main.py --config configs/triplets-8lang-pilot1000.json --run-id pilot1000-server-1")
    lines.append("uv run python scripts/validate_base_corpus.py data/base_corpus/pilot100")
    lines.append("```")
    lines.append("")
    lines.append("Seed provenance: " + str((manifest["config"].get("seed_source") or {}).get("reference", "curated list")))
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------
# Offline validator
# ------------------------------------------------------------------------------------------------


def _read_jsonl(path: Path, errors: list[str], label: str) -> list[dict[str, Any]] | None:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    errors.append(f"{label}: blank line at line {lineno}")
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"{label}: invalid JSON at line {lineno}: {exc}")
                    return None
                if not isinstance(obj, dict):
                    errors.append(f"{label}: line {lineno} is not a JSON object")
                    return None
                rows.append(obj)
    except OSError as exc:
        errors.append(f"{label}: cannot read: {exc}")
        return None
    return rows


def validate_base_corpus(out_dir: str | Path, *, require_complete: bool = True) -> dict[str, Any]:
    """Validate a base-corpus output folder offline.

    Returns ``{"ok": bool, "errors": [str], "checks": {...}, "summary": {...}}``.  With
    ``require_complete=True`` (default) the corpus must have ``status=complete`` and reach its target
    anchor/doc counts; ``require_complete=False`` validates structural/manifest integrity of an
    incomplete (interrupted) run.
    """
    out = Path(out_dir)
    errors: list[str] = []
    checks: dict[str, Any] = {}

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            errors.append(f"{name}: {detail}" if detail else name)
        return bool(ok)

    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        errors.append(f"manifest.json missing in {out}")
        return {"ok": False, "errors": errors, "checks": checks, "summary": {}}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"manifest.json unreadable: {exc}")
        return {"ok": False, "errors": errors, "checks": checks, "summary": {}}
    if not isinstance(manifest, dict):
        errors.append("manifest.json is not a JSON object")
        return {"ok": False, "errors": errors, "checks": checks, "summary": {}}

    missing_keys = [k for k in MANIFEST_REQUIRED_KEYS if k not in manifest]
    if not check("manifest_required_keys", not missing_keys, f"missing keys: {missing_keys}"):
        return {"ok": False, "errors": errors, "checks": checks, "summary": {}}
    check("schema_version", manifest.get("schema_version") == SCHEMA_VERSION, f"got {manifest.get('schema_version')!r}")
    check("name", isinstance(manifest.get("name"), str) and bool(manifest["name"]), "manifest.name must be non-empty")

    cfg = manifest.get("config") or {}
    target = manifest.get("target") or {}
    langs = cfg.get("languages")
    langs_ok = isinstance(langs, list) and bool(langs) and all(isinstance(x, str) and x for x in langs) and len(set(langs)) == len(langs) and ANCHOR_LANG in langs
    check("config_languages", bool(langs_ok), f"invalid config.languages: {langs!r}")
    if not langs_ok:
        langs = []
    n_langs = len(langs)
    acq_cfg = cfg.get("acquisition") or {}
    cx_source = acq_cfg.get("source") == "wikimedia_cx"
    min_words = acq_cfg.get("min_words")
    max_words = acq_cfg.get("max_words")
    filters_ok = _is_int(min_words) and _is_int(max_words) and 1 <= int(min_words) < int(max_words)
    check("config_filters", bool(filters_ok), f"min_words={min_words!r}, max_words={max_words!r}")
    min_words_i = int(min_words) if _is_int(min_words) else 1
    max_words_i = int(max_words) if _is_int(max_words) else 10**9

    # -- zero-cost / no-LLM invariants ---------------------------------------------------------
    check("no_llm_calls", manifest.get("llm_calls") == 0, f"llm_calls={manifest.get('llm_calls')!r}")
    check("no_paid_api_calls", manifest.get("paid_api_calls") == 0, f"paid_api_calls={manifest.get('paid_api_calls')!r}")
    check("zero_cost", manifest.get("cost_usd") == 0.0, f"cost_usd={manifest.get('cost_usd')!r}")

    status = manifest.get("status")
    complete = manifest.get("complete")
    check("status_value", status in ("complete", "incomplete", "error"), f"status={status!r}")
    check("complete_flag", isinstance(complete, bool), f"complete={complete!r}")
    check("status_matches_complete", (status == "complete") == bool(complete), f"status={status!r}, complete={complete!r}")
    if require_complete:
        check("corpus_complete", complete is True and status == "complete", f"status={status!r}, complete={complete!r}")
    for key in ("created_utc", "finished_utc"):
        val = manifest.get(key)
        check(f"timestamp_{key}", isinstance(val, str) and bool(_TS_RE.match(val)), f"{key}={val!r}")
    elapsed = manifest.get("elapsed_sec")
    check("elapsed_sec", isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and elapsed >= 0, f"elapsed_sec={elapsed!r}")

    # -- files: hashes / bytes / rows + no unexpected files -------------------------------------
    files = manifest.get("files")
    files_ok = isinstance(files, dict) and all(k in files for k in REQUIRED_OUTPUT_FILES)
    if not check("manifest_files_present", files_ok, f"files keys: {sorted(files) if isinstance(files, dict) else files!r}"):
        files = files if isinstance(files, dict) else {}
    actual_files = {p.name for p in out.iterdir() if p.is_file()} if out.is_dir() else set()
    actual_dirs = {p.name for p in out.iterdir() if p.is_dir()} if out.is_dir() else set()
    expected_files = set(files) | {"manifest.json"}
    unexpected = sorted(actual_files - expected_files)
    missing_files = sorted(expected_files - actual_files)
    check("no_unexpected_files", not unexpected, f"unexpected files (e.g. perturbed/LLM artifacts are not allowed): {unexpected}")
    check("expected_files_exist", not missing_files, f"missing files: {missing_files}")
    check("no_subdirectories", not actual_dirs, f"unexpected subdirectories: {sorted(actual_dirs)}")
    for name, entry in sorted(files.items()):
        path = out / name
        if not path.is_file() or not isinstance(entry, dict):
            check(f"file:{name}", False, "missing file or invalid manifest entry")
            continue
        actual_bytes = path.stat().st_size
        actual_sha = _sha256_file(path)
        ok = entry.get("bytes") == actual_bytes and entry.get("sha256") == actual_sha
        if name.endswith(".jsonl"):
            ok = ok and isinstance(entry.get("rows"), int)
        check(f"file:{name}", bool(ok), f"manifest bytes/sha256 {(entry.get('bytes'), entry.get('sha256'))} != actual {(actual_bytes, actual_sha)}")

    # -- load rows ------------------------------------------------------------------------------
    anchor_rows = _read_jsonl(out / "anchors.jsonl", errors, "anchors.jsonl") if (out / "anchors.jsonl").is_file() else None
    doc_rows = _read_jsonl(out / "documents.jsonl", errors, "documents.jsonl") if (out / "documents.jsonl").is_file() else None
    if anchor_rows is None or doc_rows is None:
        return {"ok": False, "errors": errors, "checks": checks, "summary": {}}
    if isinstance(files.get("anchors.jsonl"), dict):
        check("anchors_rows_manifest", files["anchors.jsonl"].get("rows") == len(anchor_rows), f"manifest rows={files['anchors.jsonl'].get('rows')!r}, actual={len(anchor_rows)}")
    if isinstance(files.get("documents.jsonl"), dict):
        check("documents_rows_manifest", files["documents.jsonl"].get("rows") == len(doc_rows), f"manifest rows={files['documents.jsonl'].get('rows')!r}, actual={len(doc_rows)}")

    counts = manifest.get("counts") or {}
    selection = manifest.get("selection") or {}
    target_anchors = target.get("anchors")
    target_docs = target.get("documents")
    expected_docs = target_anchors * n_langs if _is_int(target_anchors) else None
    if cx_source:
        expected_docs = len(doc_rows)
    target_ok = _is_int(target_anchors) and _is_int(target_docs) and target_anchors >= 1 and target_docs == expected_docs
    check("target_counts", bool(target_ok), f"target={target!r}, n_langs={n_langs}")
    if cx_source:
        check("cx_anchor_target", target_ok and manifest.get("target_anchors") == cfg.get("target_anchors") == target_anchors
              and len(anchor_rows) <= target_anchors and (len(anchor_rows) == target_anchors) == complete)

    # -- anchor rows ----------------------------------------------------------------------------
    anchor_field_errors: list[str] = []
    anchor_ids: list[str] = []
    anchor_titles: list[str] = []
    anchor_resolved: list[str] = []
    anchor_indexes: list[int] = []
    anchor_by_id: dict[str, dict[str, Any]] = {}
    for i, row in enumerate(anchor_rows, start=1):
        label = f"anchors[{i}]"
        if set(row.keys()) != set(ANCHOR_FIELDS):
            missing = sorted(set(ANCHOR_FIELDS) - set(row.keys()))
            extra = sorted(set(row.keys()) - set(ANCHOR_FIELDS))
            anchor_field_errors.append(f"{label}: missing={missing} extra={extra}")
            continue
        anchor_ids.append(row["anchor_id"])
        anchor_titles.append(row["source_title"])
        anchor_resolved.append(row["en_title_resolved"])
        if not _is_int(row["anchor_index"]):
            anchor_field_errors.append(f"{label}: anchor_index must be int")
        else:
            anchor_indexes.append(row["anchor_index"])
        if row["anchor_lang"] != ANCHOR_LANG:
            anchor_field_errors.append(f"{label}: anchor_lang must be '{ANCHOR_LANG}'")
        if not cx_source and row["languages"] != langs:
            anchor_field_errors.append(f"{label}: languages {row['languages']!r} != config languages {langs!r}")
        if not cx_source and row["missing_languages"] != []:
            anchor_field_errors.append(f"{label}: missing_languages must be []")
        if row["license"] != LICENSE_NAME:
            anchor_field_errors.append(f"{label}: license must be '{LICENSE_NAME}'")
        if not isinstance(row["anchor_id"], str) or not row["anchor_id"]:
            anchor_field_errors.append(f"{label}: empty anchor_id")
        if not isinstance(row["source_title"], str) or not row["source_title"]:
            anchor_field_errors.append(f"{label}: empty source_title")
        if not isinstance(row["en_title_resolved"], str) or not row["en_title_resolved"]:
            anchor_field_errors.append(f"{label}: empty en_title_resolved")
        if not cx_source and (not isinstance(row["doc_ids"], list)
                              or len(row["doc_ids"]) != n_langs or len(set(row["doc_ids"])) != n_langs):
            anchor_field_errors.append(f"{label}: doc_ids must list {n_langs} unique ids")
        if not isinstance(row["en_url"], str) or not row["en_url"].startswith(f"https://{ANCHOR_LANG}.wikipedia.org/wiki/"):
            anchor_field_errors.append(f"{label}: invalid en_url")
        if not _is_int(row["en_revision_id"]) or row["en_revision_id"] <= 0:
            anchor_field_errors.append(f"{label}: invalid en_revision_id")
        if not isinstance(row["en_timestamp"], str) or not _TS_RE.match(row["en_timestamp"]):
            anchor_field_errors.append(f"{label}: invalid en_timestamp")
        anchor_by_id[str(row["anchor_id"])] = row
    check("anchor_fields", not anchor_field_errors, "; ".join(anchor_field_errors[:8]))
    check("anchor_ids_unique", len(set(anchor_ids)) == len(anchor_ids) and len(anchor_ids) == len(anchor_rows), "duplicate or missing anchor_id")
    check("anchor_source_titles_unique", len(set(anchor_titles)) == len(anchor_titles), "duplicate source_title")
    check("anchor_resolved_en_titles_unique", len(set(anchor_resolved)) == len(anchor_resolved), "duplicate resolved English title")
    check("anchor_index_sequence", anchor_indexes == list(range(1, len(anchor_rows) + 1)), f"anchor_index values: {anchor_indexes[:5]}... (n={len(anchor_indexes)})")

    # -- document rows --------------------------------------------------------------------------
    doc_field_errors: list[str] = []
    doc_ids: list[str] = []
    doc_indexes: list[int] = []
    pair_seen: set[tuple[str, str]] = set()
    per_lang_titles: dict[str, set[str]] = {lg: set() for lg in langs}
    per_anchor_langs: dict[str, list[str]] = {}
    min_observed_words: int | None = None
    max_observed_words: int | None = None
    for i, row in enumerate(doc_rows, start=1):
        label = f"documents[{i}]"
        doc_fields = set(DOC_FIELDS) | ({"cx"} if cx_source else set())
        if set(row.keys()) != doc_fields:
            missing = sorted(doc_fields - set(row.keys()))
            extra = sorted(set(row.keys()) - doc_fields)
            doc_field_errors.append(f"{label}: missing={missing} extra={extra}")
            continue
        doc_id = row["doc_id"]
        anchor_id = row["anchor_id"]
        lang = row["lang"]
        title = row["title"]
        doc_ids.append(str(doc_id))
        if not _is_int(row["doc_index"]):
            doc_field_errors.append(f"{label}: doc_index must be int")
        else:
            doc_indexes.append(row["doc_index"])
        if doc_id != f"{anchor_id}:{lang}":
            doc_field_errors.append(f"{label}: doc_id {doc_id!r} != anchor_id:lang")
        if (anchor_id, lang) in pair_seen:
            doc_field_errors.append(f"{label}: duplicate (anchor_id, lang)=({anchor_id!r}, {lang!r})")
        pair_seen.add((anchor_id, lang))
        per_anchor_langs.setdefault(str(anchor_id), []).append(str(lang))
        if lang not in langs:
            doc_field_errors.append(f"{label}: unknown lang {lang!r}")
        elif isinstance(title, str) and title:
            if title in per_lang_titles[lang]:
                doc_field_errors.append(f"{label}: duplicate title for lang {lang}: {title!r}")
            per_lang_titles[lang].add(title)
        if lang in langs and row["lang_index"] != langs.index(lang) + 1:
            doc_field_errors.append(f"{label}: lang_index {row['lang_index']!r} != {langs.index(lang) + 1}")
        anchor = anchor_by_id.get(str(anchor_id))
        if anchor is None:
            doc_field_errors.append(f"{label}: unknown anchor_id {anchor_id!r}")
        else:
            if row["anchor_index"] != anchor["anchor_index"]:
                doc_field_errors.append(f"{label}: anchor_index mismatch")
            if row["topic"] != anchor["topic"]:
                doc_field_errors.append(f"{label}: topic mismatch")
            if row["source_title"] != anchor["source_title"]:
                doc_field_errors.append(f"{label}: source_title mismatch")
            if row["en_title_resolved"] != anchor["en_title_resolved"]:
                doc_field_errors.append(f"{label}: en_title_resolved mismatch")
            if isinstance(row["doc_id"], str) and isinstance(anchor.get("doc_ids"), list) and row["doc_id"] not in anchor["doc_ids"]:
                doc_field_errors.append(f"{label}: doc_id not listed in anchor.doc_ids")
        if not isinstance(title, str) or not title:
            doc_field_errors.append(f"{label}: empty title")
        url = row["url"]
        if not isinstance(url, str) or not url.startswith(f"https://{lang}.wikipedia.org/wiki/") or len(url) <= len(f"https://{lang}.wikipedia.org/wiki/"):
            doc_field_errors.append(f"{label}: invalid attribution url {url!r}")
        rev = row["revision_id"]
        if not _is_int(rev) or rev <= 0:
            doc_field_errors.append(f"{label}: invalid revision_id {rev!r}")
        for tkey in ("timestamp", "retrieved_at"):
            tval = row[tkey]
            if cx_source and tkey == "retrieved_at" and tval is None:
                continue
            if not isinstance(tval, str) or not _TS_RE.match(tval):
                doc_field_errors.append(f"{label}: invalid {tkey} {tval!r}")
        text = row["text"]
        stats = row["stats"]
        if not isinstance(text, str) or not text.strip():
            doc_field_errors.append(f"{label}: empty text")
            continue
        if not isinstance(stats, dict) or set(stats.keys()) != {"words", "chars"}:
            doc_field_errors.append(f"{label}: stats must be {{'words','chars'}}")
            continue
        actual_words = int(word_count(text))
        actual_chars = len(text)
        if stats["words"] != actual_words or stats["chars"] != actual_chars:
            doc_field_errors.append(f"{label}: stats {stats!r} != recomputed ({actual_words}, {actual_chars})")
        if actual_words < min_words_i:
            doc_field_errors.append(f"{label}: words {actual_words} < min_words {min_words_i}")
        if actual_words > max_words_i:
            doc_field_errors.append(f"{label}: words {actual_words} > max_words {max_words_i}")
        min_observed_words = actual_words if min_observed_words is None else min(min_observed_words, actual_words)
        max_observed_words = actual_words if max_observed_words is None else max(max_observed_words, actual_words)
        if row["is_anchor_lang"] is not (lang == ANCHOR_LANG):
            doc_field_errors.append(f"{label}: is_anchor_lang inconsistent")
        if row["license"] != LICENSE_NAME:
            doc_field_errors.append(f"{label}: license must be '{LICENSE_NAME}'")
    check("document_fields", not doc_field_errors, "; ".join(doc_field_errors[:8]))
    if cx_source:
        from .cx_training import ALIGNMENT, MIN_LONG_WORDS, SOURCE, coverage_errors, coverage_stats, evidence_errors

        acq = manifest.get("acquisition") or {}
        check("cx_acquisition", acq.get("source") == SOURCE and acq.get("alignment") == ALIGNMENT)
        check("cx_min_words", min_words_i >= MIN_LONG_WORDS)
        coverage = coverage_errors(anchor_rows, doc_rows, langs, acq_cfg.get("min_target_languages"), acq.get("inputs"))
        check("cx_language_coverage", not coverage, "; ".join(coverage[:8]))
        inputs = acq.get("inputs")
        paths = acq_cfg.get("cx_jsonl")
        check("cx_input_presence", isinstance(inputs, dict) and isinstance(paths, dict)
              and inputs.keys() == paths.keys() and all(
                  (value is None) == (inputs[lg] == {"status": "absent"}) for lg, value in paths.items()))
        cx_errors = evidence_errors(doc_rows, langs, acq_cfg.get("min_sections"))
        check("cx_provenance", not cx_errors, "; ".join(cx_errors[:8]))
        check("cx_coverage_stats", acq.get("coverage") == coverage_stats(doc_rows, langs))
        by_pair = {(d.get("anchor_id"), d.get("lang")): d for d in doc_rows}
        anchor_errors = []
        for aid, row in anchor_by_id.items():
            present = [by_pair[(aid, lg)] for lg in langs if (aid, lg) in by_pair]
            ref = by_pair.get((aid, "en"), {})
            if (row["doc_ids"] != [d.get("doc_id") for d in present]
                    or (row["en_url"], row["en_revision_id"], row["en_timestamp"], row["en_title_resolved"])
                    != (ref.get("url"), ref.get("revision_id"), ref.get("timestamp"), ref.get("title"))):
                anchor_errors.append(f"{aid}: CX anchor document or attribution mismatch")
            for key in ("words", "chars"):
                values = {d["lang"]: d.get("stats", {}).get(key) for d in present}
                if (not all(_is_int(v) for v in values.values()) or row[f"{key}_by_lang"] != values
                        or row[f"total_{key}"] != sum(values.values())):
                    anchor_errors.append(f"{aid}: CX anchor {key} statistics mismatch")
        check("cx_anchor_document_claims", not anchor_errors, "; ".join(anchor_errors[:8]))
    check("doc_ids_unique", len(set(doc_ids)) == len(doc_ids), "duplicate doc_id")
    check("doc_index_sequence", doc_indexes == list(range(1, len(doc_rows) + 1)), f"doc_index not 1..{len(doc_rows)} in order")
    cov_errors: list[str] = []
    if not cx_source:
        for anchor_id in anchor_by_id:
            got = per_anchor_langs.get(anchor_id, [])
            if sorted(got) != sorted(langs) or len(got) != n_langs:
                cov_errors.append(f"{anchor_id}: languages={got}")
        extra_docs = sorted(set(per_anchor_langs) - set(anchor_by_id))
        if extra_docs:
            cov_errors.append(f"docs for unknown anchors: {extra_docs[:5]}")
        check("all_languages_per_anchor", not cov_errors and len(pair_seen) == len(anchor_rows) * n_langs, "; ".join(cov_errors[:8]))
        check("documents_equal_anchors_x_languages", len(doc_rows) == len(anchor_rows) * n_langs, f"docs={len(doc_rows)}, anchors={len(anchor_rows)}, langs={n_langs}")
    check("min_words_filter", all(int(d["stats"]["words"]) >= min_words_i for d in doc_rows if isinstance(d.get("stats"), dict) and "words" in d["stats"]), f"min_words={min_words_i}")

    # -- counts consistency ---------------------------------------------------------------------
    by_language = compute_language_stats(doc_rows, langs)
    by_topic = compute_topic_stats(doc_rows, list((cfg.get("topics") or {}).keys()), selection.get("topic_quotas") or {})
    totals = {"words": sum(int(d["stats"]["words"]) for d in doc_rows), "chars": sum(int(d["stats"]["chars"]) for d in doc_rows)}
    check("counts_anchors", counts.get("anchors") == len(anchor_rows), f"manifest={counts.get('anchors')!r}, actual={len(anchor_rows)}")
    check("counts_documents", counts.get("documents") == len(doc_rows), f"manifest={counts.get('documents')!r}, actual={len(doc_rows)}")
    check("counts_languages", counts.get("languages") == n_langs, f"manifest={counts.get('languages')!r}, actual={n_langs}")
    check("counts_topics", counts.get("topics") == len(cfg.get("topics") or {}), f"manifest={counts.get('topics')!r}, actual={len(cfg.get('topics') or {})}")
    check("by_language_stats", counts.get("by_language") == by_language, "manifest.counts.by_language does not match recomputed document stats")
    check("by_topic_stats", counts.get("by_topic") == by_topic, "manifest.counts.by_topic does not match recomputed document stats")
    check("totals", counts.get("totals") == totals, f"manifest={counts.get('totals')!r}, recomputed={totals!r}")
    if not cx_source:
        for lang, st in by_language.items():
            if st["docs"] != len(anchor_rows) or st["anchors"] != len(anchor_rows):
                check(f"language_coverage:{lang}", False, f"docs={st['docs']}, anchors={st['anchors']} (expected {len(anchor_rows)})")
        check("all_languages_have_all_anchors", all(st["docs"] == len(anchor_rows) for st in by_language.values()), "not every language has one doc per anchor")

    # -- selection / attrition / completeness ---------------------------------------------------
    quotas = selection.get("topic_quotas") or {}
    accepted_by_topic = selection.get("accepted_by_topic") or {}
    selection_errors: list[str] = []
    if selection.get("pool_hash") != manifest.get("acquisition", {}).get("pool_hash"):
        selection_errors.append("pool_hash mismatch between selection and acquisition")
    if cx_source:
        if selection.get("selected_anchors") != anchor_ids:
            selection_errors.append("selected_anchors differs from anchor IDs/order")
    elif len(selection.get("selected_anchors") or []) != len(anchor_rows):
        selection_errors.append("selected_anchors length mismatch")
    if cx_source and (not isinstance(quotas, dict) or not quotas or quotas.keys() != by_topic.keys()
                      or any(not _is_int(q) or q < by_topic[t]["anchors"] for t, q in quotas.items())
                      or sum(quotas.values()) != target_anchors):
        selection_errors.append("CX topic quotas do not cover requested and selected anchors")
    for t in quotas:
        actual_n = by_topic.get(t, {}).get("anchors", 0)
        if accepted_by_topic.get(t, 0) != actual_n:
            selection_errors.append(f"accepted_by_topic[{t!r}]={accepted_by_topic.get(t)!r} != actual {actual_n}")
    check("selection_consistency", not selection_errors, "; ".join(selection_errors[:8]))

    rejected = manifest.get("rejected")
    failures = manifest.get("failures")
    att = manifest.get("attrition") or {}
    att_errors: list[str] = []
    if not isinstance(rejected, list) or not isinstance(failures, list):
        att_errors.append("rejected/failures must be lists")
        rejected = rejected if isinstance(rejected, list) else []
        failures = failures if isinstance(failures, list) else []
    if att.get("accepted") != len(anchor_rows):
        att_errors.append(f"attrition.accepted {att.get('accepted')!r} != {len(anchor_rows)}")
    if att.get("rejected") != len(rejected):
        att_errors.append(f"attrition.rejected {att.get('rejected')!r} != {len(rejected)}")
    if att.get("errors") != len(failures):
        att_errors.append(f"attrition.errors {att.get('errors')!r} != {len(failures)}")
    if att.get("attempted") != len(anchor_rows) + len(rejected):
        att_errors.append(f"attrition.attempted {att.get('attempted')!r} != accepted+rejected {len(anchor_rows) + len(rejected)}")
    if selection.get("candidates_attempted") != len(anchor_rows) + len(rejected):
        att_errors.append(f"selection.candidates_attempted {selection.get('candidates_attempted')!r} != {len(anchor_rows) + len(rejected)}")
    recomputed_att = summarize_rejections(rejected)
    for key in ("by_reason", "by_language", "by_topic", "detail"):
        if att.get(key) != recomputed_att[key]:
            att_errors.append(f"attrition.{key} mismatch")
    for rej in rejected:
        if not isinstance(rej, dict) or not isinstance(rej.get("reasons"), dict) or not rej.get("title"):
            att_errors.append(f"malformed rejected entry: {str(rej)[:120]}")
            break
    check("attrition_consistency", not att_errors, "; ".join(att_errors[:8]))

    if complete:
        comp_errors: list[str] = []
        if not target_ok:
            comp_errors.append("invalid target")
        else:
            if len(anchor_rows) != target_anchors:
                comp_errors.append(f"anchors {len(anchor_rows)} != target {target_anchors}")
            if len(doc_rows) != target_docs:
                comp_errors.append(f"documents {len(doc_rows)} != target {target_docs}")
        for t, q in quotas.items():
            if accepted_by_topic.get(t) != q or by_topic.get(t, {}).get("anchors", 0) != q:
                comp_errors.append(f"topic {t!r}: accepted {by_topic.get(t, {}).get('anchors', 0)} != quota {q}")
        if selection.get("unfilled_topics"):
            comp_errors.append(f"unfilled_topics non-empty: {selection.get('unfilled_topics')}")
        if failures:
            comp_errors.append(f"failures non-empty in complete run: {len(failures)}")
        if manifest.get("error"):
            comp_errors.append(f"manifest.error set in complete run: {manifest.get('error')!r}")
        check("complete_targets_and_quotas", not comp_errors, "; ".join(comp_errors[:8]))
    remaining = selection.get("remaining_needed_by_topic")
    if cx_source and not selection_errors:
        observed_remaining = {t: q - by_topic[t]["anchors"] for t, q in quotas.items()}
        check("cx_remaining_topics", remaining == observed_remaining
              and isinstance(selection.get("unfilled_topics"), list)
              and sorted(selection["unfilled_topics"]) == sorted(t for t, n in observed_remaining.items() if n))
    if complete:
        check("remaining_needed_zero", isinstance(remaining, dict) and all(v == 0 for v in remaining.values()), f"remaining_needed_by_topic={remaining!r}")

    validation = manifest.get("validation")
    check("manifest_validation_record", isinstance(validation, dict), "manifest.validation must be an object")

    ok = not errors
    summary = {
        "status": status,
        "complete": bool(complete),
        "anchors": len(anchor_rows),
        "documents": len(doc_rows),
        "languages": n_langs,
        "topics": len(by_topic),
        "rejected": len(rejected),
        "failures": len(failures),
        "min_words": min_observed_words,
        "max_words": max_observed_words,
        "totals": totals,
        "manifest_sha256": _sha256_file(manifest_path),
        "files": {name: (files.get(name) or {}).get("sha256") for name in sorted(files)},
    }
    return {"ok": ok, "errors": errors, "checks": checks, "summary": summary}


# ------------------------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------------------------


def run_base_corpus(
    cfg: dict[str, Any],
    *,
    root: str | Path | None = None,
    output_dir: str | Path | None = None,
    raw_cache_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    progress_file: str | Path | None = None,
    console_log: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    refresh: bool = False,
    offline: bool = False,
    heartbeat_sec: float | None = None,
    session: Any | None = None,
    echo: bool = True,
    stream: Any | None = None,
    start_ticker: bool = True,
    clock: Callable[[], float] = time.time,
    run_id: str | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Acquire (or resume) the base corpus and write/validate its artifacts.

    An existing progress emitter (e.g. the orchestrator's ``RunProgress``) may be injected via
    ``progress``; it then owns the single ticker/writer and is not closed by this function.

    Returns a summary dict; ``status`` is ``complete`` | ``incomplete`` | ``error`` and
    ``validation`` is the :func:`validate_base_corpus` result.  Never raises for acquisition
    failures (they are recorded as transient ``failures``); raises ``ValueError`` only for invalid
    config/paths.
    """
    cfg = validate_base_config(cfg)
    paths = resolve_paths(
        cfg, root=root, output_dir=output_dir, raw_cache_dir=raw_cache_dir, log_dir=log_dir,
        progress_file=progress_file, console_log=console_log, checkpoint_dir=checkpoint_dir,
    )
    out = paths["output_dir"]
    raw_root = paths["raw_cache_dir"]
    cfg_log = cfg["logging"]
    hb = float(cfg_log["heartbeat_sec"]) if heartbeat_sec is None else float(heartbeat_sec)
    if not (0 < hb <= MAX_HEARTBEAT_SEC):
        raise ValueError(f"heartbeat_sec must be in (0, {MAX_HEARTBEAT_SEC}] seconds")
    langs = list(cfg["languages"])
    n_langs = len(langs)
    target = int(cfg["target_anchors"])
    doc_target = target * n_langs
    quotas = topic_quotas(cfg)
    plan, pool_duplicates = build_candidate_plan(cfg)
    pool_hash = compute_pool_hash(cfg, plan)
    acq_cfg = cfg["acquisition"]
    min_words = int(acq_cfg["min_words"])
    max_words = int(acq_cfg["max_words"])
    fetch_missing = bool(acq_cfg["fetch_missing"]) and not offline
    started_utc = utc_now_iso()
    wall_start = float(clock())
    root_path = Path(root).resolve() if root is not None else None

    raw_root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for parent in (paths["checkpoint_dir"], paths["progress_file"].parent, paths["console_log"].parent, paths["stage_dir"]):
        parent.mkdir(parents=True, exist_ok=True)

    limiter = wikipages.RateLimiter(float(acq_cfg["min_interval_sec"]))
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": str(acq_cfg["user_agent"])})
    stats: dict[str, int] = {
        "http_requests": 0, "rate_limit_429": 0, "http_errors": 0,
        "langlinks_fetched": 0, "langlinks_cache_hits": 0, "pages_fetched": 0, "pages_cache_hits": 0,
    }
    checkpoint = CandidateCheckpoint(paths["checkpoint_dir"], pool_hash, enabled=not refresh)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    accepted_by_topic: Counter[str] = Counter()
    used_titles: dict[str, set[str]] = {lg: set() for lg in langs}
    used_anchor_ids: set[str] = set()
    attempts_total = 0
    attempts_this_run = 0
    checkpoint_hits = 0
    checkpoint_saves = 0
    run_error: str | None = None
    prefetch_summary: dict[str, Any] | None = None

    owns_progress = progress is None
    if owns_progress:
        progress = PilotProgress(
            jsonl_path=paths["progress_file"], console_log_path=paths["console_log"],
            stage_dir=paths["stage_dir"], echo=echo, stream=stream, heartbeat_sec=hb,
            start_ticker=start_ticker, clock=clock, run_id=run_id,
        )
    try:
        progress.emit(
            "init", "session_start",
            message=f"base-corpus pilot {cfg['name']}: {len(plan)} pool candidates, target {target} anchors x {n_langs} languages = {doc_target} docs",
            run_id=progress.run_id, pid=os.getpid(), name=cfg["name"], seed=cfg["seed"],
            languages=langs, target_anchors=target, target_docs=doc_target,
            pool_candidates=len(plan), pool_duplicates=len(pool_duplicates), pool_hash=pool_hash,
            raw_cache_dir=_rel_path(raw_root, root_path), checkpoint_dir=_rel_path(paths["checkpoint_dir"], root_path),
            output_dir=_rel_path(out, root_path), progress_file=_rel_path(paths["progress_file"], root_path),
            console_log=_rel_path(paths["console_log"], root_path), heartbeat_sec=hb,
            min_words=min_words, max_words=max_words, min_interval_sec=float(acq_cfg["min_interval_sec"]),
            batched_langlinks=bool(acq_cfg.get("batched_langlinks", False)),
            refresh=bool(refresh), offline=bool(offline), fetch_missing=fetch_missing,
            cost_usd=0.0, budget_usd=0.0, llm_calls=0, paid_api_calls=0,
        )
        progress.emit(
            "acquire", "stage_start",
            message="acquiring topic-balanced anchors (Wikipedia MediaWiki API only; no LLM calls)",
            accepted=0, target=target, docs=0, doc_target=doc_target, rejected=0, errors=0, failures=0,
            percent=0.0, percent_docs=0.0, eta_sec=None, candidates_total=len(plan),
        )

        if bool(acq_cfg.get("batched_langlinks", False)):
            pending_titles = [
                c["title"] for c in plan
                if refresh or not (raw_root / "_langlinks" / wikipages._safe_filename(c["title"])).exists()
            ]
            if pending_titles:
                batches_total = (len(pending_titles) + LANGLLINKS_BATCH_SIZE - 1) // LANGLLINKS_BATCH_SIZE
                progress.emit(
                    "prefetch", "stage_start",
                    message=f"batched langlinks prefetch (multi-title MediaWiki query, up to {LANGLLINKS_BATCH_SIZE} titles/request)",
                    titles_pending=len(pending_titles), batches_total=batches_total,
                    batch_size=LANGLLINKS_BATCH_SIZE, http_requests=stats["http_requests"],
                )

                def _on_prefetch(event: str, ev: dict[str, Any]) -> None:
                    if event != "batch_done":
                        return
                    elapsed_now = float(clock()) - wall_start
                    done = int(ev["batch_index"])
                    total = max(1, int(ev["batches_total"]))
                    frac = done / total
                    eta = round(elapsed_now / frac * (1.0 - frac), 1) if frac > 0 else None
                    progress.emit(
                        "prefetch", "batch_done",
                        batch_index=done, batches_total=total, titles_batch=ev["titles_batch"],
                        requests=ev["requests"], written=ev["written"], skipped_cached=ev["skipped_cached"],
                        percent=round(100.0 * frac, 1), elapsed_sec=round(elapsed_now, 2),
                        eta_sec=eta, http_requests=stats["http_requests"],
                        rate_limit_429=stats["rate_limit_429"], http_errors=stats["http_errors"],
                    )

                try:
                    prefetch_summary = prefetch_langlinks(
                        pending_titles, session=session, limiter=limiter, raw_root=raw_root,
                        refresh=refresh, stats=stats, on_event=_on_prefetch,
                    )
                    progress.emit(
                        "prefetch", "stage_done",
                        written=prefetch_summary["written"], skipped_cached=prefetch_summary["skipped_cached"],
                        pending=prefetch_summary["pending"], batches=prefetch_summary["batches"],
                        http_requests=stats["http_requests"], rate_limit_429=stats["rate_limit_429"],
                        http_errors=stats["http_errors"],
                    )
                except wikipages.WikipediaAcquisitionError as exc:
                    progress.emit(
                        "prefetch", "stage_failed",
                        message="batched langlinks prefetch failed; falling back to per-candidate langlink resolution",
                        error=str(exc)[:300], http_requests=stats["http_requests"],
                        rate_limit_429=stats["rate_limit_429"], http_errors=stats["http_errors"],
                    )

        def _count_fields() -> dict[str, Any]:
            docs_done = len(accepted) * n_langs
            elapsed_now = float(clock()) - wall_start
            eta = compute_eta(elapsed_now, len(accepted), target)
            fields: dict[str, Any] = {
                "accepted": len(accepted), "target": target, "docs": docs_done, "doc_target": doc_target,
                "rejected": len(rejected), "errors": len(errors), "failures": len(rejected) + len(errors),
                "percent": round(100.0 * len(accepted) / target, 1) if target else 0.0,
                "percent_docs": round(100.0 * docs_done / doc_target, 1) if doc_target else 0.0,
                "eta_sec": eta,
            }
            if eta is not None:
                fields["eta_utc"] = (datetime.now(UTC) + timedelta(seconds=float(eta))).strftime("%Y-%m-%dT%H:%M:%SZ")
            return fields

        for cand in plan:
            if all(accepted_by_topic[t] >= q for t, q in quotas.items() if q > 0):
                break
            topic = cand["topic"]
            title = cand["title"]
            if accepted_by_topic[topic] >= quotas[topic]:
                continue
            live_attempt = attempts_total + 1
            outcome: dict[str, Any] | None = None
            from_checkpoint = False
            if checkpoint.enabled:
                outcome = checkpoint.load(title)
                if outcome is not None:
                    from_checkpoint = True
                    checkpoint_hits += 1
            if outcome is None:
                attempts_this_run += 1
                progress.emit(
                    "acquire", "candidate_start",
                    candidate_index=cand["candidate_index"], candidates_total=len(plan), round=cand["round"],
                    topic=topic, title=title, attempt=live_attempt,
                    anchor_index=len(accepted) + 1, doc_index=len(accepted) * n_langs + 1,
                    checkpoint_hit=False, checkpoint_hits=checkpoint_hits, checkpoint_saves=checkpoint_saves,
                    **_count_fields(),
                )

                def _on_lang_done(
                    ev: dict[str, Any], *, _cand: dict[str, Any] = cand, _attempt: int = live_attempt,
                    _saves: int = checkpoint_saves,
                ) -> None:
                    progress.emit(
                        "acquire", "lang_done",
                        candidate_index=_cand["candidate_index"], candidates_total=len(plan), attempt=_attempt,
                        round=_cand["round"], topic=_cand["topic"], title=_cand["title"],
                        anchor_index=len(accepted) + 1,
                        doc_index=len(accepted) * n_langs + int(ev["lang_index"]),
                        lang=ev["lang"], lang_index=ev["lang_index"], n_langs=ev["n_langs"],
                        outcome="ok" if ev["ok"] else "rejected", reason=ev.get("reason"),
                        words=ev.get("words"), chars=ev.get("chars"), cached=ev.get("cached"),
                        skipped=bool(ev.get("skipped")), resolved_title=ev.get("title"),
                        checkpoint_hit=False, checkpoint_saves=_saves,
                        **_count_fields(),
                    )

                try:
                    outcome = evaluate_candidate(
                        title, langs=langs, session=session, limiter=limiter, raw_root=raw_root,
                        refresh=refresh, fetch_missing=fetch_missing, min_words=min_words, max_words=max_words,
                        stats=stats, on_lang_done=_on_lang_done,
                    )
                except wikipages.WikipediaAcquisitionError as exc:
                    msg = str(exc)
                    errors.append({
                        "candidate_index": cand["candidate_index"], "attempt": live_attempt,
                        "round": cand["round"], "topic": topic, "title": title,
                        "error": msg[:1000], "ts": utc_now_iso(),
                    })
                    run_error = msg
                    progress.emit(
                        "acquire", "candidate_error",
                        message="acquisition stopped on a transient error; prior candidates are checkpointed and resume-safe",
                        candidate_index=cand["candidate_index"], candidates_total=len(plan), round=cand["round"],
                        topic=topic, title=title, attempt=live_attempt, error=msg[:300],
                        checkpoint_hit=False, checkpoint_hits=checkpoint_hits, checkpoint_saves=checkpoint_saves,
                        **_count_fields(),
                    )
                    break
                outcome = dict(outcome)
                outcome.update({"source_title": title, "topic": topic, "evaluated_utc": utc_now_iso()})
                if outcome.get("status") == "ok":
                    dup_lang = next(
                        (lg for lg in langs if outcome["pages"][lg]["resolved_title"] in used_titles[lg]), None,
                    )
                    if dup_lang is not None:
                        outcome = {
                            "status": "rejected", "source_title": title,
                            "en_title_resolved": outcome.get("en_title_resolved"), "topic": topic,
                            "reasons": {dup_lang: "duplicate_resolved_title"},
                            "evaluated_utc": utc_now_iso(),
                        }
                checkpoint.save(title, outcome)
                checkpoint_saves += 1
            # -- apply outcome (fresh or checkpointed) -------------------------------------------
            attempts_total += 1
            if outcome.get("status") == "ok":
                anchor_index = len(accepted) + 1
                anchor_id = _assign_anchor_id(title, used_anchor_ids)
                rec = dict(outcome)
                rec["anchor_index"] = anchor_index
                rec["anchor_id"] = anchor_id
                rec["candidate_index"] = cand["candidate_index"]
                rec["attempt"] = attempts_total
                for lg in langs:
                    used_titles[lg].add(rec["pages"][lg]["resolved_title"])
                accepted.append(rec)
                accepted_by_topic[topic] += 1
                progress.emit(
                    "acquire", "candidate_accept",
                    candidate_index=cand["candidate_index"], candidates_total=len(plan), attempt=attempts_total,
                    round=cand["round"], topic=topic, title=title, anchor_id=anchor_id,
                    anchor_index=anchor_index, anchor_target=target,
                    doc_index=len(accepted) * n_langs,
                    words_total=sum(int(p["words"]) for p in rec["pages"].values()),
                    checkpoint_hit=from_checkpoint, checkpoint_hits=checkpoint_hits, checkpoint_saves=checkpoint_saves,
                    **_count_fields(),
                )
            else:
                reasons = outcome.get("reasons") or {}
                rejected.append({
                    "candidate_index": cand["candidate_index"], "attempt": attempts_total, "round": cand["round"],
                    "topic": topic, "title": title, "en_title_resolved": outcome.get("en_title_resolved"),
                    "reasons": reasons, "checkpoint_hit": from_checkpoint, "ts": utc_now_iso(),
                })
                progress.emit(
                    "acquire", "candidate_reject",
                    candidate_index=cand["candidate_index"], candidates_total=len(plan), attempt=attempts_total,
                    round=cand["round"], topic=topic, title=title, reasons=reasons,
                    anchor_index=len(accepted) + 1, doc_index=len(accepted) * n_langs + 1,
                    checkpoint_hit=from_checkpoint, checkpoint_hits=checkpoint_hits, checkpoint_saves=checkpoint_saves,
                    **_count_fields(),
                )

        unfilled = {
            t: int(q - accepted_by_topic[t]) for t, q in quotas.items() if q > 0 and accepted_by_topic[t] < q
        }
        remaining_needed = {t: max(0, int(q - accepted_by_topic[t])) for t, q in quotas.items()}
        complete = len(accepted) == target and not unfilled and run_error is None
        status = "complete" if complete else ("error" if run_error else "incomplete")
        attempted_titles = {a["source_title"] for a in accepted} | {r["title"] for r in rejected} | {e["title"] for e in errors}
        unattempted = [
            {"candidate_index": c["candidate_index"], "round": c["round"], "topic": c["topic"], "title": c["title"]}
            for c in plan if c["title"] not in attempted_titles
        ]
        unattempted_by_topic: Counter[str] = Counter(c["topic"] for c in unattempted)
        progress.emit(
            "acquire", "stage_done" if complete else "stage_incomplete",
            message=(
                f"acquisition finished: {len(accepted)}/{target} anchors, {len(accepted) * n_langs}/{doc_target} docs"
                if complete else
                f"acquisition incomplete ({status}): {len(accepted)}/{target} anchors; remaining by topic {remaining_needed}; "
                f"{len(unattempted)} pool candidates unattempted"
            ),
            accepted=len(accepted), target=target, docs=len(accepted) * n_langs, doc_target=doc_target,
            rejected=len(rejected), errors=len(errors), failures=len(rejected) + len(errors),
            percent=round(100.0 * len(accepted) / target, 1) if target else 0.0,
            percent_docs=round(100.0 * len(accepted) * n_langs / doc_target, 1) if doc_target else 0.0,
            eta_sec=0.0 if complete else None, attempts=attempts_total,
            attempts_this_run=attempts_this_run, checkpoint_hits=checkpoint_hits, checkpoint_saves=checkpoint_saves,
            unfilled_topics=unfilled, remaining_needed_by_topic=remaining_needed,
            error=(run_error[:500] if run_error else None),
        )

        # -- write artifacts -------------------------------------------------------------------
        progress.emit(
            "write", "stage_start",
            message="writing base-corpus artifacts", anchors=len(accepted), docs=len(accepted) * n_langs,
            output_dir=_rel_path(out, root_path),
        )
        anchor_rows, doc_rows = build_rows(accepted, langs, raw_root=raw_root, session=session)
        anchors_path = out / "anchors.jsonl"
        docs_path = out / "documents.jsonl"
        _write_jsonl_atomic(anchors_path, anchor_rows)
        _write_jsonl_atomic(docs_path, doc_rows)
        files: dict[str, dict[str, Any]] = {
            "anchors.jsonl": _file_entry(anchors_path, rows=len(anchor_rows)),
            "documents.jsonl": _file_entry(docs_path, rows=len(doc_rows)),
        }
        by_language = compute_language_stats(doc_rows, langs)
        topic_names = list(cfg["topics"].keys())
        by_topic = compute_topic_stats(doc_rows, topic_names, quotas)
        totals = {
            "words": sum(int(d["stats"]["words"]) for d in doc_rows),
            "chars": sum(int(d["stats"]["chars"]) for d in doc_rows),
        }
        finished_utc = utc_now_iso()
        elapsed_sec = round(float(clock()) - wall_start, 2)
        att_summary = summarize_rejections(rejected)
        att_summary.update({
            "attempted": len(accepted) + len(rejected), "accepted": len(accepted), "rejected": len(rejected),
            "errors": len(errors),
        })
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "name": cfg["name"],
            "description": cfg["description"],
            "status": status,
            "complete": bool(complete),
            "error": run_error,
            "created_utc": started_utc,
            "finished_utc": finished_utc,
            "elapsed_sec": elapsed_sec,
            "target": {
                "anchors": target, "documents": doc_target, "languages": langs, "docs_per_anchor": n_langs,
                "per_topic": cfg.get("per_topic"),
            },
            "config": {
                "name": cfg["name"], "seed": cfg["seed"], "languages": langs, "target_anchors": target,
                "per_topic": cfg.get("per_topic"), "topics": cfg["topics"], "seed_source": cfg.get("seed_source") or {},
                "acquisition": acq_cfg, "config_path": cfg.get("_config_path"),
            },
            "counts": {
                "anchors": len(anchor_rows), "documents": len(doc_rows), "languages": n_langs,
                "topics": len(topic_names), "by_language": by_language, "by_topic": by_topic, "totals": totals,
            },
            "selection": {
                "method": "round_robin_topic_quota_with_over_acquire_pool",
                "seed_source": cfg.get("seed_source") or {},
                "pool_hash": pool_hash,
                "topic_quotas": quotas,
                "accepted_by_topic": {t: int(accepted_by_topic[t]) for t in topic_names},
                "unfilled_topics": [t for t, v in unfilled.items() if v > 0],
                "remaining_needed_by_topic": remaining_needed,
                "pool_candidates": len(plan),
                "pool_duplicates_removed": pool_duplicates,
                "candidates_attempted": len(accepted) + len(rejected),
                "unattempted_candidates": unattempted,
                "unattempted_by_topic": {t: int(unattempted_by_topic[t]) for t in topic_names},
                "selected_anchors": [
                    {
                        "anchor_index": a["anchor_index"], "anchor_id": a["anchor_id"],
                        "source_title": a["source_title"], "en_title_resolved": a["en_title_resolved"],
                        "topic": a["topic"], "candidate_index": a.get("candidate_index"),
                        "attempt": a.get("attempt"),
                    }
                    for a in accepted
                ],
            },
            "attrition": att_summary,
            "rejected": rejected,
            "failures": errors,
            "acquisition": {
                "source": "Wikipedia MediaWiki API plain-text extracts (action=query&prop=extracts|revisions) + langlinks",
                "raw_cache_dir": _rel_path(raw_root, root_path),
                "checkpoint_dir": _rel_path(paths["checkpoint_dir"], root_path),
                "pool_hash": pool_hash,
                "refresh": bool(refresh),
                "offline": bool(offline),
                "fetch_missing": fetch_missing,
                "batched_langlinks": bool(acq_cfg.get("batched_langlinks", False)),
                "langlinks_prefetch": prefetch_summary,
                "stats_this_run": dict(stats),
                "checkpoint": {
                    "hits_this_run": checkpoint_hits, "saves_this_run": checkpoint_saves,
                    "reused_outcomes": checkpoint_hits, "schema_version": CHECKPOINT_SCHEMA_VERSION,
                },
                "totals": {
                    "attempted": len(accepted) + len(rejected), "accepted": len(accepted),
                    "rejected": len(rejected), "transient_errors": len(errors),
                },
            },
            "run": {
                "run_id": progress.run_id, "started_utc": started_utc, "finished_utc": finished_utc,
                "elapsed_sec": elapsed_sec, "resumed": checkpoint_hits > 0,
                "attempts_this_run": attempts_this_run, "checkpoint_hits_this_run": checkpoint_hits,
                "checkpoint_saves_this_run": checkpoint_saves, "heartbeat_sec": hb,
                "validation_ok": None,
            },
            "llm_calls": 0,
            "paid_api_calls": 0,
            "cost_usd": 0.0,
            "paths": {
                "output_dir": _rel_path(out, root_path), "raw_cache_dir": _rel_path(raw_root, root_path),
                "log_dir": _rel_path(paths["log_dir"], root_path),
                "progress_file": _rel_path(paths["progress_file"], root_path),
                "console_log": _rel_path(paths["console_log"], root_path),
                "stage_dir": _rel_path(paths["stage_dir"], root_path),
                "checkpoint_dir": _rel_path(paths["checkpoint_dir"], root_path),
            },
            "files": files,
            "validation": {"ok": None, "errors": [], "checked_utc": None},
        }

        # README + LICENSE + REPORT (rendered from the manifest shell before self-hash finalization).
        readme_path = out / "README.md"
        license_path = out / "LICENSE-DATA.md"
        report_path = out / "REPORT.md"
        _atomic_write_text(license_path, render_license())
        files["LICENSE-DATA.md"] = _file_entry(license_path)
        _atomic_write_text(readme_path, render_readme(manifest))
        files["README.md"] = _file_entry(readme_path)
        _atomic_write_text(report_path, render_report(manifest))
        files["REPORT.md"] = _file_entry(report_path)
        manifest["files"] = files

        manifest_path = out / "manifest.json"
        _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        progress.emit(
            "write", "stage_done",
            anchors=len(anchor_rows), docs=len(doc_rows), bytes=sum(int(e["bytes"]) for e in files.values()),
            files={k: {"bytes": v["bytes"], "rows": v.get("rows"), "sha256": v["sha256"]} for k, v in files.items()},
        )

        # -- validate --------------------------------------------------------------------------
        progress.emit("validate", "stage_start", require_complete=bool(complete))
        validation = validate_base_corpus(out, require_complete=bool(complete))
        manifest["validation"] = {
            "ok": bool(validation["ok"]), "errors": list(validation["errors"]),
            "checked_utc": utc_now_iso(), "checks_passed": sum(1 for c in validation["checks"].values() if c["ok"]),
            "checks_total": len(validation["checks"]),
        }
        manifest["run"]["validation_ok"] = bool(validation["ok"])
        _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        manifest_sha = _sha256_file(manifest_path)
        progress.emit(
            "validate", "stage_done" if validation["ok"] else "stage_failed",
            ok=bool(validation["ok"]), errors_count=len(validation["errors"]),
            checks_passed=manifest["validation"]["checks_passed"], checks_total=manifest["validation"]["checks_total"],
            errors=(validation["errors"][:10] if validation["errors"] else None),
            manifest_sha256=manifest_sha,
        )
        final_event = "run_complete" if (complete and validation["ok"]) else ("run_error" if status == "error" else "run_incomplete")
        progress.emit(
            "done", final_event,
            message=f"base corpus {cfg['name']}: status={status}, validation_ok={validation['ok']}",
            status=status, complete=bool(complete), validation_ok=bool(validation["ok"]),
            accepted=len(accepted), target=target, docs=len(doc_rows), doc_target=doc_target,
            rejected=len(rejected), errors=len(errors), failures=len(rejected) + len(errors),
            percent=round(100.0 * len(accepted) / target, 1) if target else 0.0,
            percent_docs=round(100.0 * len(doc_rows) / doc_target, 1) if doc_target else 0.0,
            elapsed_sec=round(float(clock()) - wall_start, 2), eta_sec=0.0 if complete else None,
            attempts=attempts_total, attempts_this_run=attempts_this_run,
            checkpoint_hits=checkpoint_hits, checkpoint_saves=checkpoint_saves,
            output_dir=_rel_path(out, root_path), manifest_sha256=manifest_sha,
            cost_usd=0.0, budget_usd=0.0, llm_calls=0, paid_api_calls=0,
            unfilled_topics=unfilled if unfilled else None,
        )
        return {
            "status": status,
            "complete": bool(complete),
            "validation": validation,
            "output_dir": str(out),
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha,
            "anchors": len(anchor_rows),
            "documents": len(doc_rows),
            "target_anchors": target,
            "target_documents": doc_target,
            "attempts": attempts_total,
            "attempts_this_run": attempts_this_run,
            "rejected": len(rejected),
            "failures": len(errors),
            "checkpoint_hits": checkpoint_hits,
            "checkpoint_saves": checkpoint_saves,
            "remaining_needed_by_topic": remaining_needed,
            "unattempted_candidates": len(unattempted),
            "unfilled_topics": [t for t, v in unfilled.items() if v > 0],
            "elapsed_sec": round(float(clock()) - wall_start, 2),
            "progress_file": str(paths["progress_file"]),
            "console_log": str(paths["console_log"]),
            "stats": dict(stats),
            "error": run_error,
        }
    finally:
        if owns_progress:
            progress.close()
