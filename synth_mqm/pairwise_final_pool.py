"""Private, unscored candidate generation for an already frozen pairwise cohort."""

import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sqlite3
import sys
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from random import Random
from time import monotonic_ns
from unicodedata import decimal
from uuid import uuid4

from .pairwise_final_bundles import check_bundle_edit, render_in_member
from .pairwise_negatives import (
    INTERNAL,
    Checkpoint,
    Jsonl,
    StageError,
    _canonical_text,
    _finalize,
    _policy_digest,
    _prepare_out,
    _private_open,
    _rule_result,
    _sync_directory,
    encode,
    fingerprint,
)
from .pairwise_rtt import PIVOT, LocalRtt, file_digest, pinned_splitter, render_rtt
from .perturb import apply_perturbation

STAGE = "pairwise-final-pool-v1"
NSEC = 10**9
MAX_RTT_SECONDS = 20 * 3600
MAX_STARTUP_SECONDS = 120
PR_SET_PDEATHSIG = 1
RTT_RETRY_PENDING = {"rtt_attempt_interrupted", "rtt_translation_retry_pending"}
FAMILIES = {
    "sentence_delete": "omission", "sentence_duplicate": "repetition", "sentence_truncate": "omission",
    "num_swap": "numeric", "word_drop": "omission", "span_repeat": "repetition",
    "punct_delete": "punctuation", "punct_add": "punctuation", "char_typo": "spelling",
}
RTT_OPTIONS = {
    "light": ((2, 2), 0.04, 8, (0.01, 0.18)),
    "medium": ((3, 5), 0.08, 16, (0.04, 0.28)),
    "heavy": ((5, 8), 0.15, 24, (0.08, 0.35)),
}


@dataclass(frozen=True)
class PoolPolicy:
    seed: int = 0
    rule_slots: tuple[tuple[str, int], ...] = (
        ("sentence_delete", 2), ("sentence_duplicate", 2), ("sentence_truncate", 1), ("num_swap", 1),
        ("word_drop", 2), ("span_repeat", 2), ("punct_delete", 1), ("char_typo", 1),
    )
    rule_attempts: int = 8
    strengths: tuple[str, ...] = ("light", "medium", "heavy")
    rtt_budget_seconds: int = MAX_RTT_SECONDS
    rtt_lease_seconds: int = 90
    rtt_max_attempts: int = 2

    def __post_init__(self):
        if (type(self.seed) is not int or not 0 <= self.seed < 2**64
                or type(self.rule_attempts) is not int or not 1 <= self.rule_attempts <= 32
                or type(self.rtt_budget_seconds) is not int or not 0 <= self.rtt_budget_seconds <= MAX_RTT_SECONDS
                or type(self.rtt_lease_seconds) is not int or not 1 <= self.rtt_lease_seconds <= 600
                or type(self.rtt_max_attempts) is not int or not 1 <= self.rtt_max_attempts <= 4):
            raise StageError("invalid candidate pool limits")
        try:
            slots = tuple((op, count) for op, count in self.rule_slots)
            strengths = tuple(self.strengths)
            if (not slots or len(dict(slots)) != len(slots)
                    or any(op not in FAMILIES or type(n) is not int or not 1 <= n <= 8 for op, n in slots)
                    or sum(n for _, n in slots) > 32
                    or len(set(strengths)) != len(strengths) or any(s not in RTT_OPTIONS for s in strengths)):
                raise StageError("invalid candidate pool methods")
        except (TypeError, ValueError) as exc:
            raise StageError("invalid candidate pool methods") from exc
        object.__setattr__(self, "rule_slots", slots)
        object.__setattr__(self, "strengths", strengths)


def _validate_pairs(pairs):
    targets = set()
    digest = hashlib.sha256()
    row_digests = {}
    expected = len(pairs)
    for pair in pairs:
        try:
            source, positive = pair["source_side"], pair["positive_side"]
            source_lang, target = source["language"], positive["language"]
            work = pair["work_fingerprint"]
            valid = (all(isinstance(pair[key], str) and pair[key].strip() for key in ("pair_id", "pair", "split"))
                     and (work is None or isinstance(work, str) and work.strip())
                     and pair["tier"] in {"short", "medium", "long"} and isinstance(pair["provenance"], dict)
                     and all(isinstance(lang, str) and lang.strip() for lang in (source_lang, target))
                     and source_lang != target
                     and all(isinstance(side["text"], str) and side["text"].strip() for side in (source, positive))
                     and not {"negatives", "slot_results"} & pair.keys())
            pair_id = pair["pair_id"]
        except (KeyError, TypeError):
            valid = False
        if not valid or pair_id in row_digests:
            raise StageError("invalid or duplicate frozen normalized pair")
        targets.add(target)
        payload = _encoded_pair(pair)
        digest.update(payload)
        row_digests[pair_id] = hashlib.sha256(payload).digest()
    if not row_digests:
        raise StageError("empty frozen cohort")
    if len(row_digests) != expected:
        raise StageError("frozen cohort iterator length mismatch")
    return digest.hexdigest(), targets, row_digests


def _encoded_pair(pair):
    try:
        return encode(pair).encode("utf-8") + b"\n"
    except (TypeError, ValueError):
        raise StageError("frozen pair is not canonical JSON") from None


def _checked_pairs(pairs, row_digests):
    index = 0
    for index, pair in enumerate(pairs, 1):
        payload = _encoded_pair(pair)
        if index > len(row_digests) or hashlib.sha256(payload).digest() != row_digests[index - 1]:
            raise StageError("frozen cohort changed between passes")
        yield json.loads(payload)
    if index != len(row_digests):
        raise StageError("frozen cohort changed between passes")


def _validate_rtt_order(pairs, frozen):
    order = {}
    for pair in pairs:
        try:
            pair_id = pair["pair_id"]
            digest = frozen.get(pair_id)
            if pair_id in order or digest is None or hashlib.sha256(_encoded_pair(pair)).digest() != digest:
                raise StageError("RTT order must contain each frozen pair exactly once")
        except (KeyError, TypeError):
            raise StageError("RTT order must contain each frozen pair exactly once") from None
        order[pair_id] = digest
    if len(order) != len(frozen):
        raise StageError("RTT order must contain each frozen pair exactly once")
    return order


def _render_rule(base, method, seed):
    if method in ("sentence_delete", "sentence_duplicate"):
        return _rule_result(base, method, seed)
    result = apply_perturbation(base, method, Random(seed))
    if result is None:
        return {"status": "no_candidate", "reason": "no_eligible_rule_span"}
    text, error = result["text"], result["error"]
    start, end = error["span_start"], error["span_end"]
    original = error["original_span_text"]
    removed = error["removed_text"]
    if method == "sentence_truncate":
        # The renderer rstrips the kept prefix (including Unicode spaces) before inserting the period.
        start -= 1
        stop = end + len(base) - len(text)
        replacement = text[start:end]
        tail = base[start:stop].rstrip(" ,;:—–-")
        prefix = tail[:-len(removed)]
        grounded = (replacement == "." and base[stop - len(original):stop] == original
                    and bool(removed) and tail.endswith(removed)
                    and any(ch in ",;:—–" for ch in prefix)
                    and all(ch.isspace() or ch in ",;:—–-" for ch in prefix))
    elif removed is not None:
        stop, replacement = start + len(base) - len(text), ""
        grounded = base[start:stop].strip() == removed
    else:
        stop, replacement = start + len(original), text[start:end]
        grounded = base[start:stop] == original
    if not grounded:
        raise StageError("rule evidence does not match its original span")
    if method == "num_swap":
        changed = [i for i, (a, b) in enumerate(zip(original, replacement, strict=True)) if a != b]
        if len(changed) != 1:
            raise StageError("numeric rule changed more than one character")
        i = changed[0]
        old, new = decimal(original[i], None), decimal(replacement[i], None)
        if old is None or new is None or old == new:
            return {"status": "no_candidate", "reason": "no_decimal_value_change"}
        replacement = replacement[:i] + chr(ord(original[i]) - old + new) + replacement[i + 1:]
        text = text[:start] + replacement + text[end:]
    return {
        "status": "generated", "text": text, "edits": [{"start": start, "end": stop, "replacement": replacement}],
        "rule_evidence": {"operation": method, "span_start": error["span_start"], "span_end": end,
                          "span_text": text[error["span_start"]:end], "removed_text": removed},
    }


def _seed(policy, pair_id, slot, attempt=0):
    return int(fingerprint([STAGE, policy.seed, pair_id, slot, attempt]), 16)


def _legacy_seed(seed, pair_id, method):
    return int(fingerprint([seed, pair_id, method]), 16)


def _candidate(pair, slot, op, result):
    is_rtt = slot.startswith("argos_rtt:")
    return {key: result[key] for key in ("text", "edits", "rule_evidence", "rtt", "bundle_member_id") if key in result} | {
        "negative_id": fingerprint([STAGE, pair["pair_id"], slot, result["text"]]),
        "method": slot if is_rtt else op, "slot": slot,
        "family": "roundtrip" if is_rtt else FAMILIES[op], "language": pair["positive_side"]["language"],
        "label_status": "pending_audit", "preference_eligible": False,
    } | ({"strength": op} if is_rtt else {})


def baseline_rule_candidates(pair, seed):
    """Return the strict legacy seeded candidates for preflight coverage/quotes, with pool IDs."""
    base, existing = _pair_text(pair)
    candidates = []
    for method in ("sentence_delete", "sentence_duplicate"):
        rng_seed = _legacy_seed(seed, pair["pair_id"], method)
        result = _finalize(base, render_in_member(pair, rng_seed, partial(_render_rule, method=method, seed=rng_seed)), existing)
        if result["status"] == "generated":
            candidates.append(_candidate(pair, f"{method}:1", method, result))
            existing.add(_canonical_text(result["text"]))
    return candidates


def _rules_for_slot(pair, base, existing, policy, slot, method):
    pair_id = pair["pair_id"]
    reasons = Counter()
    for attempt in range(policy.rule_attempts):
        seed = (_legacy_seed(policy.seed, pair_id, method)
                if not attempt and slot in ("sentence_delete:1", "sentence_duplicate:1")
                else _seed(policy, pair_id, slot, attempt))
        try:
            result = _finalize(base, render_in_member(pair, seed, partial(_render_rule, method=method, seed=seed)), existing)
        except AssertionError:
            raise StageError("rule renderer produced invalid offsets") from None
        if result["status"] == "generated":
            return result | {"attempts": attempt + 1}
        reasons[result["reason"]] += 1
    return {"status": "no_candidate", "reason": "rule_attempts_exhausted",
            "attempts": policy.rule_attempts, "attempt_reasons": dict(reasons)}


def _translation_worker(conn, packages, languages, parent_pid, startup_deadline):
    # A parent SIGKILL must not leave native Argos running outside the durable lease.
    if ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent_pid:
        return
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    with conn:
        startup_seconds = (startup_deadline - monotonic_ns()) / NSEC
        if startup_seconds <= 0:
            return
        signal.setitimer(signal.ITIMER_REAL, startup_seconds)
        backend = LocalRtt(packages, languages)
        conn.send(backend.identity)
        signal.setitimer(signal.ITIMER_REAL, 0)
        while True:
            try:
                source, target, text, deadline = conn.recv()
            except EOFError:
                return
            seconds = (deadline - monotonic_ns()) / NSEC
            if seconds <= 0:
                return
            signal.setitimer(signal.ITIMER_REAL, seconds)
            try:
                try:
                    translated = backend.translate(source, target, text)
                except Exception:  # noqa: BLE001 — never serialize backend exception details
                    translated = None
                conn.send(translated)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)


class _RttTimeout(BaseException):
    """Unwind the legacy renderer without treating deadline expiry as a translation failure."""


class _RttInterrupted(BaseException):
    """Stop scheduling and leave the current slot resumable."""


class _RttStartupFailed(Exception):
    """The worker did not supply a verified identity."""


class _LocalWorker:
    """Terminate a blocked native Argos call at the lease deadline."""

    def __init__(self, packages, languages, deadline, remaining):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_translation_worker,
                                   args=(child, packages, languages, os.getpid(), deadline), daemon=True)
        try:
            remaining()
            self.process.start()
            child.close()
            self.identity = self._receive(remaining)
        except (EOFError, OSError):
            self.close()
            remaining()
            raise _RttStartupFailed from None
        except BaseException:
            self.close()
            raise
        finally:
            child.close()

    def status(self, lang):
        return self.identity["lanes"][lang]["status"]

    def _receive(self, remaining):
        while not self.conn.poll(min(0.5, remaining())):
            pass
        return self.conn.recv()

    def translate(self, source, target, text, remaining, deadline):
        self.conn.send((source, target, text, deadline))
        try:
            translated = self._receive(remaining)
        except (_RttTimeout, _RttInterrupted):
            self.close()
            raise
        except EOFError:
            remaining()  # The worker may have reached its own hard deadline first.
            raise StageError("offline RTT worker stopped") from None
        if translated is None:
            raise StageError("offline RTT translation failed")
        return translated

    def close(self):
        self.conn.close()
        if self.process.pid is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join()


class _LeaseBackend:
    def __init__(self, backend, remaining, deadline):
        self.backend, self.remaining, self.deadline = backend, remaining, deadline

    def status(self, lang):
        return self.backend.status(lang)

    def translate(self, source, target, text):
        if (source == PIVOT) == (target == PIVOT):
            raise StageError("offline RTT must use the English pivot")
        self.remaining()
        if isinstance(self.backend, _LocalWorker):
            result = self.backend.translate(source, target, text, self.remaining, self.deadline)
        else:
            result = self.backend.translate(source, target, text)
        self.remaining()
        return result


class _RttBudget:
    def __init__(self, db, policy):
        self.db = db
        self.cap = policy.rtt_budget_seconds * NSEC
        self.lease = policy.rtt_lease_seconds * NSEC
        db.execute("CREATE TABLE IF NOT EXISTS rtt_budget (id INTEGER PRIMARY KEY CHECK(id=1), "
                   "charged_ns INTEGER NOT NULL, reserved_ns INTEGER NOT NULL, interrupted INTEGER NOT NULL)")
        db.execute("INSERT OR IGNORE INTO rtt_budget VALUES (1, 0, 0, 0)")
        self.charged, pending, self.interrupted = db.execute(
            "SELECT charged_ns, reserved_ns, interrupted FROM rtt_budget WHERE id=1").fetchone()
        if not 0 <= pending <= self.charged <= self.cap:
            raise StageError("invalid persisted RTT budget")
        self.interrupted += int(pending > 0)
        self._write(0)
        db.commit()

    def _write(self, pending):
        self.db.execute("UPDATE rtt_budget SET charged_ns=?, reserved_ns=?, interrupted=? WHERE id=1",
                        (self.charged, pending, self.interrupted))

    def reserve(self, limit=None):
        reserved = min(self.lease if limit is None else limit, self.cap - self.charged)
        self.charged += reserved
        self._write(reserved)
        return reserved

    def settle(self, reserved, elapsed, *, interrupted=False):
        self.charged -= reserved - min(reserved, elapsed)
        self.interrupted += int(interrupted)
        self._write(0)


def _read_slot(checkpoint, pair, slot, base, existing):
    result = checkpoint.load(pair["pair_id"], slot)
    if result is not None and result["status"] == "generated":
        # Store only local edit evidence in SQLite; reconstruct one pair's texts at a time.
        chunks, pos = [], 0
        for edit in result["edits"]:
            chunks.extend((base[pos:edit["start"]], edit["replacement"]))
            pos = edit["end"]
        text = "".join((*chunks, base[pos:]))
        if fingerprint(text) != result["text_sha256"]:
            raise StageError("checkpoint candidate replay digest mismatch")
        result["text"] = text
        if _finalize(base, result, existing)["status"] != "generated":
            raise StageError("checkpoint contains an unchanged or duplicate candidate")
        check_bundle_edit(pair, result)
        existing.add(_canonical_text(result["text"]))
    return result


def _save_slot(checkpoint, pair_id, slot, result):
    if result["status"] == "generated":
        result = {key: value for key, value in result.items() if key != "text"} | {
            "text_sha256": fingerprint(result["text"]),
        }
    checkpoint.save(pair_id, slot, result)


def _pair_text(pair):
    base = pair["positive_side"]["text"]
    return base, {_canonical_text(base), _canonical_text(pair["source_side"]["text"])}


def _remaining(deadline, clock, should_stop):
    def remaining():
        if should_stop():
            raise _RttInterrupted
        left = deadline - clock()
        if left <= 0:
            raise _RttTimeout
        return left / NSEC

    return remaining


def _start_rtt(packages, languages, budget, clock, should_stop):
    reserved = budget.reserve(MAX_STARTUP_SECONDS * NSEC)
    budget.db.commit()
    started = clock()
    deadline = started + reserved
    remaining = _remaining(deadline, clock, should_stop)
    worker = None
    failure = None
    try:
        worker = _LocalWorker(packages, languages, deadline, remaining)
        remaining()
    except _RttTimeout:
        failure = "rtt_preflight_timeout"
    except _RttInterrupted:
        failure = "rtt_preflight_interrupted"
    except _RttStartupFailed:
        failure = "rtt_preflight_failed"
    if failure:
        if worker is not None:
            worker.close()
        # Without an on-time identity, no portion of the startup lease is refundable.
        budget.settle(reserved, reserved, interrupted=True)
        worker = None
    else:
        budget.settle(reserved, max(0, clock() - started))
    budget.db.commit()
    return worker, failure


def _argos_language(lang):
    code = lang.lower()
    if code == "zh":
        return None
    return "zh" if code == "zh-hans" else code


def _run_rtt(checkpoint, budget, pair, slot, strength, seed, backend, clock, should_stop, existing, attempt, max_slot_attempts):
    reserved = budget.reserve()
    # Checkpoint.save commits both the ordinal and the lease in the same SQLite transaction.
    checkpoint.save(pair["pair_id"], slot, {"status": "no_candidate", "reason": "rtt_attempt_interrupted",
                                           "attempts": attempt})
    started = clock()
    remaining = _remaining(started + reserved, clock, should_stop)
    segments, fraction, max_attempts, edit_ratio = RTT_OPTIONS[strength]
    options = {"segments": segments, "sentence_fraction": fraction, "max_attempts": max_attempts,
               "edit_ratio": edit_ratio, "word_length_ratio": (0.6, 1.7)}
    base, lang = pair["positive_side"]["text"], _argos_language(pair["positive_side"]["language"])
    try:
        remaining()
        leased = _LeaseBackend(backend, remaining, started + reserved)
        result = render_in_member(pair, seed, lambda text: render_rtt(text, lang, leased, options, seed))
        result = _finalize(base, result, existing)
        remaining()
    except _RttTimeout:
        budget.settle(reserved, reserved)
        checkpoint.save(pair["pair_id"], slot, {"status": "no_candidate", "reason": "rtt_variant_timeout",
                                               "attempts": attempt})
        return "timeout"
    except _RttInterrupted:
        budget.settle(reserved, max(0, clock() - started), interrupted=True)
        checkpoint.db.commit()
        return "interrupted"
    retry = result["status"] == "backend_error" and attempt < max_slot_attempts
    if result["status"] == "backend_error":
        # Store attempt count in a legacy-compatible terminal payload; only the explicit pending reason retries.
        reason = "rtt_translation_retry_pending" if retry else "rtt_translation_retries_exhausted"
        result = result | {"status": "no_candidate", "reason": reason}
    budget.settle(reserved, max(0, clock() - started))
    _save_slot(checkpoint, pair["pair_id"], slot, result | {"attempts": attempt})
    if result["status"] == "generated":
        existing.add(_canonical_text(result["text"]))
    return "retry" if retry else "done"


def _log(event, **counts):
    print(encode({"stage": STAGE, "event": event, **counts}), flush=True)


def _never_stop():
    return False


def _rtt_lanes(targets, backend, pinned, exhausted):
    persisted = pinned.get("lanes", {}) if pinned else {}
    known = {"ready", "missing_direct_pack", "invalid_pack_or_splitter", "backend_unavailable",
             "missing_packages_directory"}
    lanes = {}
    for lang in sorted(targets):
        code = _argos_language(lang)
        if code is None:
            status = "ambiguous_chinese_script"
        elif code == PIVOT:
            status = "english_target_cannot_relay"
        elif pinned_splitter(code) is None:
            status = "no_pinned_splitter"
        elif backend is not None:
            status = backend.status(code)
            status = status if status in known else "offline_lane_unavailable"
        else:
            status = persisted.get(code, {}).get("status", "budget_exhausted" if exhausted else "missing_offline_backend")
        lanes[lang] = status
    return lanes


def build_pool(pairs, out_dir, *, policy=None, packages=None, expected_rtt_identity=None, backend=None, rtt_pairs=None,
               reporter=_log, clock=monotonic_ns, should_stop=_never_stop):
    """Write a private grouped JSONL and manifest; resume in the same dedicated output directory.

    ``pairs`` is a sized, repeatable frozen iterable of normalized dictionaries, emitted in its given order.
    The caller chooses orientation. Optional ``rtt_pairs`` is a repeatable ordering of the same exact rows;
    freeze and use the same ordering for preview and resume. ``backend`` and
    nanosecond ``clock`` are test hooks; real RTT uses spawned offline Argos on Linux with preinstalled packs.
    Entrypoints using real Argos must be spawn-safe (guard their main with ``if __name__ == "__main__"``).
    ``should_stop`` permits a partial publication; an external kill instead leaves the durable checkpoint.
    """
    policy = policy if policy is not None else PoolPolicy()
    cohort_sha256, targets, frozen = _validate_pairs(pairs)
    row_digests = tuple(frozen.values())
    schedule = frozen if rtt_pairs is None else _validate_rtt_order(rtt_pairs, frozen)
    rtt_schedule_sha256 = fingerprint(tuple(schedule))
    rtt_digests = tuple(schedule.values())
    rtt_pairs = pairs if rtt_pairs is None else rtt_pairs
    del schedule, frozen
    out_dir = Path(out_dir)
    if out_dir.is_symlink():
        raise StageError("output directory must not be a symbolic link")
    _prepare_out(out_dir)
    manifest_path = out_dir / "manifest.json"
    db_path = out_dir / "checkpoint.sqlite"
    if db_path.is_symlink():
        raise StageError("checkpoint path must not be a symbolic link")
    if manifest_path.exists() and not db_path.exists():
        raise StageError("existing pool manifest is missing its budget checkpoint")
    try:
        _private_open(db_path).close()
    except FileExistsError:
        pass
    rules = tuple((f"{op}:{n + 1}", op) for op, count in policy.rule_slots for n in range(count))
    first = ("sentence_delete:1", "sentence_duplicate:1")
    rules = tuple(sorted(rules, key=lambda slot: first.index(slot[0]) if slot[0] in first else len(first)))
    rtt = tuple((f"argos_rtt:{s}", s) for s in policy.strengths)
    policy_sha256 = fingerprint([_policy_digest(asdict(policy)), file_digest(Path(__file__)),
                                 file_digest(Path(__file__).with_name("pairwise_final_bundles.py"))])
    with ExitStack() as stack:
        db = stack.enter_context(closing(sqlite3.connect(db_path, timeout=0)))
        checkpoint = Checkpoint(db, fingerprint([STAGE, cohort_sha256, policy_sha256, rtt_schedule_sha256]))
        budget = _RttBudget(db, policy)
        stopped = False
        for index, pair in enumerate(_checked_pairs(pairs, row_digests), 1):
            base, existing = _pair_text(pair)
            for slot, method in rules:
                if should_stop():
                    stopped = True
                    break
                result = _read_slot(checkpoint, pair, slot, base, existing)
                if result is None:
                    result = _rules_for_slot(pair, base, existing, policy, slot, method)
                    _save_slot(checkpoint, pair["pair_id"], slot, result)
                    if result["status"] == "generated":
                        existing.add(_canonical_text(result["text"]))
            if stopped:
                break
            if index % 25 == 0 or index == len(pairs):
                reporter("rules_progress", done=index, pairs=len(pairs))

        db.execute("CREATE TABLE IF NOT EXISTS rtt_identity (identity TEXT NOT NULL)")
        pinned = db.execute("SELECT identity FROM rtt_identity").fetchall()
        if expected_rtt_identity is not None and pinned and pinned != [(encode(expected_rtt_identity),)]:
            raise StageError("pinned RTT runtime or assets changed")
        rtt_identity = json.loads(pinned[0][0]) if pinned else None
        if rtt and should_stop():
            stopped = True
        rtt_deferred = "interrupted" if stopped else "budget_exhausted"
        languages = sorted({code for lang in targets
                            if (code := _argos_language(lang)) is not None and code != PIVOT and pinned_splitter(code)})
        if rtt and languages and not stopped and budget.charged < budget.cap:
            startup_failed = None
            if backend is None and packages is not None and Path(packages).is_dir():
                if clock is not monotonic_ns:
                    raise StageError("production Argos RTT requires the system monotonic clock")
                if sys.platform != "linux":
                    raise StageError("production Argos RTT requires Linux parent-death containment")
                backend, startup_failed = _start_rtt(Path(packages), languages, budget, clock, should_stop)
                if backend is not None:
                    stack.callback(backend.close)
            if startup_failed:
                stopped = budget.charged < budget.cap
                rtt_deferred = startup_failed
            else:
                rtt_identity = backend.identity if backend is not None else None
                if expected_rtt_identity is not None and encode(expected_rtt_identity) != encode(rtt_identity):
                    raise StageError("RTT runtime or assets do not match expected identity")
                if pinned and pinned != [(encode(rtt_identity),)]:
                    raise StageError("pinned RTT runtime or assets changed")
                if backend is not None and not pinned:
                    db.execute("INSERT INTO rtt_identity VALUES (?)", (encode(rtt_identity),))
                    db.commit()
                rtt_deferred = "missing_offline_backend" if backend is None else "budget_exhausted"
            if backend is not None and budget.charged < budget.cap:
                lanes = _rtt_lanes(targets, backend, rtt_identity, False)
                # Try light coverage across the cohort before spending the remaining budget on deeper tiers.
                for strength_index, (slot, strength) in enumerate(rtt):
                    for index, pair in enumerate(_checked_pairs(rtt_pairs, rtt_digests), 1):
                        if should_stop():
                            stopped = True
                            break
                        if budget.charged >= budget.cap:
                            break
                        if lanes[pair["positive_side"]["language"]] != "ready":
                            continue
                        pair_id = pair["pair_id"]
                        base, existing = _pair_text(pair)
                        for checked, _ in (*rules, *rtt[:strength_index]):
                            _read_slot(checkpoint, pair, checked, base, existing)
                        prior = _read_slot(checkpoint, pair, slot, base, existing)
                        if prior is None or (prior.get("reason") in RTT_RETRY_PENDING
                                             and prior["attempts"] < policy.rtt_max_attempts):
                            attempt = 1 if prior is None else prior["attempts"] + 1
                            outcome = _run_rtt(checkpoint, budget, pair, slot, strength,
                                               _seed(policy, pair_id, slot), backend, clock, should_stop,
                                               existing, attempt, policy.rtt_max_attempts)
                            stopped = outcome == "interrupted" or (budget.charged < budget.cap and (
                                outcome == "retry" or isinstance(backend, _LocalWorker) and not backend.process.is_alive()
                            ))
                        if index % 25 == 0 or index == len(pairs) or stopped or budget.charged >= budget.cap:
                            reporter("rtt_progress", strength=strength, done=index, pairs=len(pairs),
                                     charged_ns=budget.charged)
                        if stopped:
                            break
                    if stopped or budget.charged >= budget.cap:
                        break
        if rtt:
            live_backend = backend if not stopped and budget.charged < budget.cap and rtt_identity else None
            lanes = _rtt_lanes(targets, live_backend, rtt_identity, budget.charged >= budget.cap)
        else:
            lanes = {}
        return _publish(stack, checkpoint, out_dir, manifest_path, pairs, rules, rtt, budget, reporter,
                        stopped, rtt_deferred, rtt_identity, lanes, cohort_sha256, policy_sha256, policy, row_digests,
                        rtt_schedule_sha256)


def _publish(stack, checkpoint, directory, manifest_path, pairs, rules, rtt, budget, reporter,
             stopped, rtt_deferred, rtt_identity, lanes, cohort_sha256, policy_sha256, policy, row_digests,
             rtt_schedule_sha256):
    group_part, manifest_part = (directory / f".{kind}.{uuid4().hex}.part" for kind in ("pool", "manifest"))
    # ExitStack closes the stream before cleanup, including Windows failure paths.
    stack.callback(group_part.unlink, missing_ok=True)
    stack.callback(manifest_part.unlink, missing_ok=True)
    grouped = Jsonl(stack, group_part)
    counts = {}
    by_lane = {}
    by_source = {}
    no_candidates = 0
    for pair in _checked_pairs(pairs, row_digests):
        base, existing = _pair_text(pair)
        negatives, slots = [], []
        source = pair.get("source_kind")
        groups = (by_lane.setdefault(pair["pair"], Counter()),
                  by_source.setdefault(source if isinstance(source, str) else "unspecified", Counter()))
        for counters in groups:
            counters["pairs"] += 1
        for slot, op in (*rules, *rtt):
            is_rtt = slot.startswith("argos_rtt:")
            method = slot if is_rtt else op
            result = _read_slot(checkpoint, pair, slot, base, existing)
            if result is None:
                reason = "interrupted" if stopped and not rtt_deferred.startswith("rtt_preflight_") else rtt_deferred
                result = {"status": "pending" if stopped else "not_generated", "reason": reason}
                lane_status = lanes.get(pair["positive_side"]["language"])
                if is_rtt and lane_status not in {"ready", "budget_exhausted", "missing_offline_backend"}:
                    result = {"status": "unsupported", "reason": lane_status}
            elif result.get("reason") in RTT_RETRY_PENDING:
                if result["attempts"] >= policy.rtt_max_attempts:
                    result = result | {"reason": "rtt_attempts_exhausted_after_interruption"}
                elif budget.charged >= budget.cap:
                    result = result | {"status": "not_generated", "reason": "budget_exhausted"}
                else:
                    result = result | {"status": "pending"}
            status = result["status"]
            counts.setdefault(method, Counter())[status] += 1
            for counters in groups:
                counters[f"{'rtt' if is_rtt else 'rules'}:{status}"] += 1
            receipt = {"slot": slot, "method": method, "status": status}
            if status == "generated":
                candidate = _candidate(pair, slot, op, result)
                receipt["negative_id"] = candidate["negative_id"]
                negatives.append(candidate)
            else:
                counts[method]["shortfall"] += 1
                counts[method][f"reason:{result['reason']}"] += 1
                if is_rtt:
                    for counters in groups:
                        counters[f"rtt:reason:{result['reason']}"] += 1
                receipt.update({key: result[key] for key in ("reason", "attempt_reasons", "rtt") if key in result})
            if "attempts" in result:
                receipt["attempts"] = result["attempts"]
            slots.append(receipt)
        no_candidates += not negatives
        grouped.write(pair | {"negatives": negatives, "slot_results": slots})
    shortfall = sum(counter["shortfall"] for counter in counts.values())
    status = "interrupted" if stopped else "complete_with_shortfalls" if shortfall else "complete"
    manifest = {
        "stage": STAGE, "schema_version": 1, "status": status, "release_status": INTERNAL,
        "cohort_sha256": cohort_sha256, "policy_sha256": policy_sha256, "policy": asdict(policy),
        "artifacts": {"grouped": grouped.publish(directory, "pool")},
        "counts": {"pairs": len(pairs), "pairs_without_candidates": no_candidates, "shortfall": shortfall,
                   "candidates": sum(counter["generated"] for counter in counts.values()),
                   "by_method": {method: dict(counter) for method, counter in counts.items()},
                   "by_lane": {lane: dict(counter) for lane, counter in by_lane.items()},
                   "by_source": {source: dict(counter) for source, counter in by_source.items()}},
        "rtt": {"backend": rtt_identity, "pivot": PIVOT, "cap_ns": budget.cap, "charged_ns": budget.charged,
                "interrupted_leases": budget.interrupted, "by_target_language": lanes,
                "schedule_sha256": rtt_schedule_sha256},
        "paid_calls": 0, "cost_usd": 0,
    }
    with _private_open(manifest_part) as dest:
        dest.write((encode(manifest) + "\n").encode("utf-8"))
        dest.flush()
        os.fsync(dest.fileno())
    _sync_directory(directory)
    manifest_part.replace(manifest_path)
    _sync_directory(directory)
    reporter("summary", status=status, candidates=manifest["counts"]["candidates"], pairs=len(pairs),
             shortfall=shortfall, charged_ns=budget.charged, manifest_sha256=file_digest(manifest_path))
    return manifest
