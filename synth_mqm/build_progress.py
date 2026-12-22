"""Progress heartbeat + stage checkpoint/resume helpers for long triplet builds.

The triplet build has three long stages (deterministic strength tiers, LLM strength tiers,
local Argos RTT).  This module provides:

* :class:`BuildProgress` -- appends flushed JSONL progress records to a file and prints
  concise timestamped lines to stdout.  A daemon ticker guarantees at least one visible
  record every ``tick_interval`` seconds even while a single long call is running.
* :class:`StageCheckpoint` -- atomic per-unit JSON checkpoint files keyed by a build key
  that hashes the effective config, seed, resolved LLM backend/model/effort and the
  source files that determine generation output.  Any config/seed/code change produces a
  new directory, so stale checkpoints are never silently reused.
* :func:`compute_build_key` / :func:`hash_payload` -- stable content hashing helpers.

Everything here is offline, stdlib-only and safe for toy configs/tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHECKPOINT_SCHEMA_VERSION = 1
PROGRESS_SCHEMA_VERSION = 1

# Source files whose behavior determines generated stage output.  If any of these change,
# previously written checkpoints are invalidated (new key directory).
CHECKPOINT_CODE_FILES = (
    "synth_mqm/triplets.py",
    "synth_mqm/rtt_perturb.py",
    "synth_mqm/llm_perturb.py",
    "synth_mqm/perturb.py",
    "synth_mqm/llm.py",
    "synth_mqm/pipeline.py",
    "synth_mqm/build_progress.py",
)

# Fields that are printed inline on the console line (JSONL keeps everything).
_PRINT_SKIP = {"ts", "elapsed_sec", "stage", "event", "message", "schema_version", "pid"}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    if isinstance(obj, Counter):
        return dict(obj)
    if isinstance(obj, tuple):
        return list(obj)
    return str(obj)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default)


def hash_payload(obj: Any) -> str:
    """Stable sha256 of a JSON-serializable object (rows, base rows, deps)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def compute_build_key(
    cfg: dict[str, Any],
    seed: int,
    *,
    backend: str = "",
    model: str = "",
    reasoning_effort: str = "",
    no_llm: bool = False,
    code_root: str | Path | None = None,
    code_files: tuple[str, ...] | list[str] = CHECKPOINT_CODE_FILES,
) -> str:
    """Content/config-code key for checkpoint directories.

    Includes the full effective config (after CLI overrides), seed, resolved LLM
    backend/model/effort/no_llm flags and sha256 hashes of the generation source files.
    """
    root = Path(code_root) if code_root is not None else Path(__file__).resolve().parents[1]
    code_hashes = {rel: _file_sha256(root / rel) for rel in code_files}
    payload = {
        "schema": CHECKPOINT_SCHEMA_VERSION,
        "config": cfg,
        "seed": int(seed),
        "backend": str(backend or ""),
        "model": str(model or ""),
        "reasoning_effort": str(reasoning_effort or ""),
        "no_llm": bool(no_llm),
        "code": code_hashes,
    }
    return hash_payload(payload)


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clock_stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


class BuildProgress:
    """Append-only JSONL progress log + printed heartbeat lines, with a ticker thread."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        echo: bool = True,
        tick_interval: float = 10.0,
        stream: Any = None,
        clock: Any = None,
        start_ticker: bool = True,
    ):
        self.path = Path(path) if path is not None else None
        self.echo = bool(echo)
        self.tick_interval = float(tick_interval)
        self._stream = stream if stream is not None else sys.stdout
        self._clock = clock if clock is not None else time.time
        self._start = float(self._clock())
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_record_mono = time.monotonic()
        self._last_stage: str = "build"
        self._last_event: str = "start"
        self._last_fields: dict[str, Any] = {}
        self._records_written = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Start each process run with a marker so `tail -f` clearly shows restarts.
            self.emit(
                "build", "progress_session_start",
                force=True, echo=True,
                schema_version=PROGRESS_SCHEMA_VERSION, pid=os.getpid(),
                progress_file=str(self.path), tick_interval=self.tick_interval,
            )
        if start_ticker and self.tick_interval > 0:
            self._thread = threading.Thread(
                target=self._ticker_loop, name="build-progress-ticker", daemon=True,
            )
            self._thread.start()

    @property
    def elapsed(self) -> float:
        return float(self._clock()) - self._start

    @property
    def records_written(self) -> int:
        return self._records_written

    def _format_line(self, rec: dict[str, Any]) -> str:
        head = f"[{_clock_stamp()} +{rec['elapsed_sec']:.1f}s] [{rec['stage']}] {rec['event']}"
        msg = rec.get("message")
        if msg:
            head = f"{head}: {msg}"
        extras: list[str] = []
        for k, v in rec.items():
            if k in _PRINT_SKIP or v is None:
                continue
            if isinstance(v, float):
                extras.append(f"{k}={v:.3f}".rstrip("0").rstrip("."))
            elif isinstance(v, (dict, list)):
                text = canonical_json(v)
                if len(text) > 160:
                    text = text[:157] + "..."
                extras.append(f"{k}={text}")
            else:
                extras.append(f"{k}={v}")
        if extras:
            head = f"{head} " + " ".join(extras)
        return head

    def _write(self, rec: dict[str, Any]) -> None:
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(canonical_json(rec) + "\n")
                fh.flush()
        if self.echo:
            try:
                print(self._format_line(rec), file=self._stream, flush=True)
            except Exception:  # noqa: BLE001 - progress must never break a build
                pass
        self._records_written += 1
        self._last_record_mono = time.monotonic()

    def emit(
        self,
        stage: str,
        event: str,
        *,
        force: bool = True,
        echo: bool = True,
        min_interval: float = 0.0,
        message: str | None = None,
        **fields: Any,
    ) -> bool:
        """Write one progress record (JSONL + console).  ``min_interval`` throttles."""
        del force, echo  # kept for API clarity; emit always writes
        now_mono = time.monotonic()
        with self._lock:
            if min_interval > 0 and (now_mono - self._last_record_mono) < min_interval:
                return False
            rec: dict[str, Any] = {
                "ts": utc_now(),
                "elapsed_sec": round(self.elapsed, 2),
                "stage": str(stage),
                "event": str(event),
            }
            if message is not None:
                rec["message"] = str(message)
            rec.update(fields)
            self._last_stage = str(stage)
            self._last_event = str(event)
            self._last_fields = {k: v for k, v in fields.items() if k in (
                "tier", "n", "generated", "requested", "attempts", "doc_id", "lang",
                "rtt_type", "density_tier", "hops", "percent", "cache_hits", "cache_misses",
            )}
            self._write(rec)
            return True

    def heartbeat(
        self,
        stage: str,
        *,
        event: str = "heartbeat",
        force: bool = False,
        min_interval: float | None = None,
        message: str | None = None,
        **fields: Any,
    ) -> bool:
        """Throttled progress record: writes at most once per ``min_interval`` seconds.

        ``force=True`` always writes (stage boundaries, unit completion, etc.).
        """
        interval = self.tick_interval if min_interval is None else float(min_interval)
        now_mono = time.monotonic()
        with self._lock:
            if not force and interval > 0 and (now_mono - self._last_record_mono) < interval:
                return False
            rec: dict[str, Any] = {
                "ts": utc_now(),
                "elapsed_sec": round(self.elapsed, 2),
                "stage": str(stage),
                "event": str(event),
            }
            if message is not None:
                rec["message"] = str(message)
            rec.update(fields)
            self._last_stage = str(stage)
            self._last_event = str(event)
            self._last_fields = {k: v for k, v in fields.items() if k in (
                "tier", "n", "generated", "requested", "attempts", "doc_id", "lang",
                "rtt_type", "density_tier", "hops", "percent", "cache_hits", "cache_misses",
            )}
            self._write(rec)
            return True

    def _ticker_loop(self) -> None:
        interval = max(0.01, self.tick_interval)
        while not self._stop.wait(interval):
            try:
                with self._lock:
                    idle = time.monotonic() - self._last_record_mono
                    if idle < interval * 0.9:
                        continue
                    rec: dict[str, Any] = {
                        "ts": utc_now(),
                        "elapsed_sec": round(self.elapsed, 2),
                        "stage": self._last_stage,
                        "event": "tick",
                        "message": "still running (no new event yet)",
                        "last_event": self._last_event,
                        "since_last_event_sec": round(idle, 1),
                        **self._last_fields,
                    }
                    self._write(rec)
            except Exception:  # noqa: BLE001 - never kill the build from the ticker
                continue

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def __enter__(self) -> BuildProgress:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class StageCheckpoint:
    """Per-unit atomic checkpoint directory for one build stage + dependency hash."""

    def __init__(
        self,
        directory: Path | str | None,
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
        self.enabled = bool(enabled) and directory is not None
        if not self.enabled:
            self.directory: Path | None = None
        else:
            sub = f"{self.stage}-{deps_hash[:16]}" if deps_hash else self.stage
            self.directory = Path(directory) / self.build_key / sub  # type: ignore[arg-type]

    def _path(self, unit: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(unit))
        assert self.directory is not None
        return self.directory / f"{safe}.json"

    def load_unit(self, unit: str) -> dict[str, Any] | None:
        """Return checkpointed payload for ``unit`` or None if absent/invalid/stale."""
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
        """Atomically persist a completed unit (tmp file + os.replace)."""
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
            # Preserve dict insertion order (unlike canonical hashing JSON) so resumed rows
            # serialize byte-identically to a fresh build.
            fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=_json_default))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        if self.progress is not None:
            self.progress.emit(
                self.stage, "checkpoint_saved", unit=str(unit),
                checkpoint_file=str(path),
                **{k: v for k, v in data.items() if k in ("rows_count",)},
            )
        return path
