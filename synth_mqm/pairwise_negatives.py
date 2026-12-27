"""Generate internal ranked and audit-pending negatives from a pinned pairwise Base."""

import argparse
import hashlib
import json
import os
import platform
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from random import Random
from uuid import uuid4

from .pairwise_rtt import LocalRtt, file_digest, render_rtt
from .perturb import apply_perturbation

STAGE = "pairwise-negatives-v1"
INTERNAL = "internal_only_not_cleared_for_release"
RULES = ("sentence_delete", "sentence_duplicate")
LANGUAGES = ("de", "es", "fr", "pt")
STRATEGY = "multi_eurlex_native_full_act_en_query"
EVIDENCE = "same_release_row_matching_legal_structure"
DIGEST = re.compile("[0-9a-f]{64}")
STATUSES = {"generated", "no_candidate", "duplicate", "unsupported", "backend_error"}


class StageError(ValueError):
    """An aggregate-safe error suitable for CLI logs."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode("utf-8")).hexdigest()


def log(event, **fields):
    print(encode({"stage": STAGE, "event": event, **fields}), flush=True)


def _keys(value, *required):
    return isinstance(value, dict) and value.keys() == set(required)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _range(value, low, high):
    return (isinstance(value, list) and len(value) == 2 and all(type(x) in (int, float) for x in value)
            and low <= value[0] <= value[1] <= high)


def read_policy(config):
    policy = json.loads(config.read_bytes()).get("pairwise_negatives")
    if not _keys(policy, "base", "pilot", "deterministic", "rtt", "llm"):
        raise StageError("missing or invalid pairwise_negatives config section")
    base, pilot, deterministic, rtt, llm = (policy[key] for key in ("base", "pilot", "deterministic", "rtt", "llm"))
    if (not _keys(base, "manifest_sha256", "rows_sha256", "rows", "bytes")
            or not all(isinstance(base[x], str) and DIGEST.fullmatch(base[x])
                       for x in ("manifest_sha256", "rows_sha256"))
            or not _integer(base["rows"], 1, 100_000)
            or not _integer(base["bytes"], 1, 1_000_000_000)):
        raise StageError("invalid Base pins")
    if (not _keys(pilot, "strategy", "query_language", "lanes", "target_per_lane", "seed", "max_side_chars")
            or pilot["strategy"] != STRATEGY or pilot["query_language"] != "en" or pilot["lanes"] != list(LANGUAGES)
            or not _integer(pilot["target_per_lane"], 1, 25) or not _integer(pilot["seed"], 0, 2**32 - 1)
            or not _integer(pilot["max_side_chars"], 1_000, 150_000)):
        raise StageError("invalid legal pilot selection policy")
    if not _keys(deterministic, "ops") or deterministic["ops"] != list(RULES):
        raise StageError("invalid legal pilot deterministic policy")
    if (not _keys(rtt, "provider", "pivot", "segments", "sentence_fraction", "max_attempts", "edit_ratio",
                  "word_length_ratio") or rtt["provider"] != "argos" or rtt["pivot"] != "en"
            or not _range(rtt["segments"], 2, 10) or not all(type(s) is int for s in rtt["segments"])
            or type(rtt["sentence_fraction"]) not in (int, float) or not 0 < rtt["sentence_fraction"] <= 0.2
            or not _integer(rtt["max_attempts"], rtt["segments"][1], 24)
            or not _range(rtt["edit_ratio"], 0.01, 0.35) or not _range(rtt["word_length_ratio"], 0.6, 1.7)):
        raise StageError("invalid legal pilot RTT policy")
    if (not _keys(llm, "enabled", "max_variants", "max_cost_usd") or llm["enabled"] is not False
            or type(llm["max_variants"]) is not int or llm["max_variants"] != 0
            or type(llm["max_cost_usd"]) not in (int, float) or llm["max_cost_usd"] != 0):
        raise StageError("pairwise LLM generation is not implemented; all budgets must be zero")
    return policy


def _policy_digest(policy):
    code = Path(__file__).parent
    helpers = ("pairwise_negatives.py", "pairwise_rtt.py", "perturb.py", "scoring.py",
               "rtt_perturb.py", "argos_models.py", "anchored.py", "llm_perturb.py")
    return fingerprint({
        "policy": policy, "python": platform.python_version(),
        "code": {name: file_digest(code / name) for name in helpers},
    })


def _pilot_side(row, pilot):
    if row.get("source") != "multi_eurlex":
        return "excluded_source", None
    if row.get("tier") != "long":
        return "excluded_tier", None
    if row.get("origin") != "full_document" or row.get("merged") is not False:
        return "not_native_full_act", None
    if row.get("split") != "train":
        return "excluded_split", None
    if row.get("alignment_evidence") != EVIDENCE:
        return "missing_legal_structure_evidence", None
    provenance = row["provenance"]
    if provenance["raw_location"].get("member") != "train.jsonl":
        return "excluded_upstream_split", None
    work = provenance["work_fingerprint"]
    if not isinstance(work, str) or not DIGEST.fullmatch(work):
        return "unknown_work", None
    sides = row["sides"]
    if len(sides) != 2 or any(side.get("role") != "official_version" for side in sides):
        return "excluded_roles", None
    by_language = {side["language"]: side for side in sides}
    if pilot["query_language"] not in by_language or len(by_language) != 2:
        return "excluded_orientation", None
    lang, = by_language.keys() - {pilot["query_language"]}
    if lang not in pilot["lanes"] or row["pair"] != f"en-{lang}":
        return "excluded_lane", None
    texts = [side["text"] for side in sides]
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        return "empty_side", None
    if any(len(text) > pilot["max_side_chars"] for text in texts):
        return "oversize_side", None
    return "eligible", (lang, work, by_language)


def read_base(path, policy):
    base, pilot = policy["base"], policy["pilot"]
    manifest_bytes = path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != base["manifest_sha256"]:
        raise StageError("Base manifest SHA-256 does not match the configured approval pin")
    manifest = json.loads(manifest_bytes)
    output = manifest.get("output", {})
    expected = {"file": f"pairs-{base['rows_sha256']}.jsonl", "rows": base["rows"],
                "bytes": base["bytes"], "sha256": base["rows_sha256"]}
    if (manifest.get("stage") != "clean_merge" or manifest.get("schema_version") != 2
            or manifest.get("release_status") != INTERNAL or output != expected):
        raise StageError("Base manifest stage, release status, or output metadata do not match")
    rows = (path.parent / expected["file"]).resolve(strict=True)
    if rows.parent != path.parent.resolve():
        raise StageError("Base JSONL resolves outside the manifest directory")
    if rows.stat().st_size != base["bytes"]:
        raise StageError("Base JSONL byte size does not match the configured approval pin")
    digest = hashlib.sha256()
    count = size = 0
    seen = set()
    rejected = Counter()
    pools = {lang: [] for lang in pilot["lanes"]}
    # Verify the very bytes read during selection, not a separate pass that might race.
    with rows.open("rb") as src:
        for line in src:
            count += 1
            size += len(line)
            if count > base["rows"] or size > base["bytes"]:
                raise StageError("Base JSONL exceeds pinned row or byte count")
            digest.update(line)
            row = json.loads(line)
            pair_id = row["id"]
            if not isinstance(pair_id, str) or not DIGEST.fullmatch(pair_id) or pair_id in seen:
                raise StageError("invalid or duplicate Base pair ID")
            seen.add(pair_id)
            status, selected = _pilot_side(row, pilot)
            if selected is None:
                rejected[status] += 1
                continue
            lang, work, sides = selected
            if pair_id != fingerprint(([row["source"], row["pair"]],
                                       sorted((code, side["text"]) for code, side in sides.items()))):
                raise StageError("eligible Base pair ID does not match its fixed sides")
            pools[lang].append({
                "pair_id": pair_id, "pair": row["pair"], "split": row["split"],
                "source_kind": row["source"], "work_fingerprint": work, "source_side": sides["en"],
                "positive_side": sides[lang], "provenance": row["provenance"], "alignment_evidence": EVIDENCE,
            })
    if (size, count, digest.hexdigest()) != (base["bytes"], base["rows"], base["rows_sha256"]):
        raise StageError("Base JSONL byte count, row count or SHA-256 mismatch")
    selected = _select(pools, pilot)
    eligible = {lang: len(pool) for lang, pool in pools.items()}
    return selected, eligible, dict(rejected)


def _select(pools, pilot):
    # Round-robin in scarcity order, taking at most one pair per known act across lanes.
    order = sorted(pools, key=lambda lang: (len({r["work_fingerprint"] for r in pools[lang]}), lang))
    lanes = {lang: iter(sorted(pools[lang], key=lambda row: fingerprint([pilot["seed"], row["pair_id"]])))
             for lang in order}
    selected = []
    works = set()
    for _ in range(pilot["target_per_lane"]):
        for lang in order:
            for row in lanes[lang]:
                if row["work_fingerprint"] not in works:
                    works.add(row["work_fingerprint"])
                    selected.append(row)
                    break
    return selected


def _canonical_text(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _rule_result(positive, op, seed):
    result = apply_perturbation(positive, op, Random(seed))
    if result is None:
        return {"status": "no_candidate", "reason": "no_eligible_rule_span"}
    text, err = result["text"], result["error"]
    start, end = err["span_start"], err["span_end"]
    if op == "sentence_delete":
        base_end = start + len(positive) - len(text)
        removed = positive[start:base_end]
        if (base_end <= start or removed.strip() != err["removed_text"]
                or positive.count(err["removed_text"]) != 1 or err["removed_text"] in text):
            return {"status": "no_candidate", "reason": "omission_not_unambiguous"}
        base_start = start
        replacement = ""
    else:
        base_start = base_end = start - 1
        replacement = text[base_start:end]
        if base_start < 0 or not positive[:base_start].endswith(err["span_text"]):
            return {"status": "no_candidate", "reason": "duplication_not_adjacent"}
    return {
        "status": "generated", "text": text,
        "edits": [{"start": base_start, "end": base_end, "replacement": replacement}],
        "rule_evidence": {"operation": op, "span_start": start, "span_end": end, "span_text": err["span_text"],
                          "removed_text": err["removed_text"]},
    }


def _check_edits(positive, result):
    edits = result.get("edits")
    if not isinstance(edits, list) or not edits:
        raise StageError("generated negative has no replayable edit evidence")
    end = 0
    chunks = []
    for edit in edits:
        start, stop, replacement = edit["start"], edit["end"], edit["replacement"]
        if not (end <= start <= stop <= len(positive)) or positive[start:stop] == replacement:
            raise StageError("negative edit is unchanged or has invalid bounds")
        chunks += [positive[end:start], replacement]
        end = stop
    if "".join((*chunks, positive[end:])) != result["text"]:
        raise StageError("generated negative does not replay from the fixed positive")


def _finalize(positive, result, existing):
    if result["status"] != "generated":
        return result
    canonical = _canonical_text(result["text"])
    if not canonical or canonical in existing:
        skip = {key: result[key] for key in ("rtt",) if key in result}
        return skip | {"status": "duplicate", "reason": "empty_unchanged_or_duplicate"}
    _check_edits(positive, result)
    return result


class Checkpoint:
    """Commit each terminal variant before processing the next one."""

    def __init__(self, db, identity):
        self.db = db
        # The connection keeps SQLite's exclusive lock even across per-variant commits.
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN EXCLUSIVE")
        db.execute("CREATE TABLE IF NOT EXISTS identity (digest TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS variants ("
                   "pair_id TEXT NOT NULL, slot TEXT NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL,"
                   "PRIMARY KEY (pair_id, slot))")
        existing = db.execute("SELECT digest FROM identity").fetchall()
        if not existing:
            db.execute("INSERT INTO identity VALUES (?)", (identity,))
        elif existing != [(identity,)]:
            raise StageError("stale checkpoint: Base, policy, implementation, selection or RTT assets changed")
        db.commit()

    def load(self, pair_id, slot):
        row = self.db.execute("SELECT payload, digest FROM variants WHERE pair_id=? AND slot=?",
                              (pair_id, slot)).fetchone()
        if row is None:
            return None
        payload, digest = row
        result = json.loads(payload)
        if fingerprint([pair_id, slot, result]) != digest or result["status"] not in STATUSES:
            raise StageError("checkpoint variant checksum or status mismatch")
        # Do not fossilize transient failures when the same approved resources are healthy again.
        return result if result["status"] != "backend_error" else None

    def save(self, pair_id, slot, result):
        self.db.execute("INSERT OR REPLACE INTO variants VALUES (?, ?, ?, ?)",
                        (pair_id, slot, encode(result), fingerprint([pair_id, slot, result])))
        self.db.commit()


def _private_open(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(fd, "wb")


def _prepare_out(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and directory.stat().st_mode & 0o077:
        raise StageError("output directory must be private (mode 0700)")


def _matches_jsonl(path, expected):
    if path.is_symlink() or path.stat().st_size != expected["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        rows = 0
        for line in src:
            digest.update(line)
            rows += 1
    return rows == expected["rows"] and digest.hexdigest() == expected["sha256"]


class Jsonl:
    def __init__(self, stack, path):
        self.path = path
        self.handle = stack.enter_context(_private_open(path))
        self.size = self.count = 0
        self.digest = hashlib.sha256()

    def write(self, row):
        payload = (encode(row) + "\n").encode("utf-8")
        self.handle.write(payload)
        self.digest.update(payload)
        self.size += len(payload)
        self.count += 1

    def publish(self, directory, prefix):
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        digest = self.digest.hexdigest()
        path = directory / f"{prefix}-{digest}.jsonl"
        metadata = {"file": path.name, "sha256": digest, "bytes": self.size, "rows": self.count}
        if not _matches_jsonl(self.path, metadata):
            raise StageError("staged output did not match its calculated row count, bytes and SHA-256")
        if path.exists() or path.is_symlink():
            if not _matches_jsonl(path, metadata):
                raise StageError("existing digest-addressed output failed verification")
        else:
            self.path.replace(path)
        return metadata


def _sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _variants(pair, policy, backend, checkpoint, counters):
    pair_id = pair["pair_id"]
    positive = pair["positive_side"]["text"]
    lang = pair["positive_side"]["language"]
    existing = {_canonical_text(positive), _canonical_text(pair["source_side"]["text"])}
    negatives = []
    for slot in (*RULES, "argos_rtt"):
        result = checkpoint.load(pair_id, slot)
        if result is None:
            seed = int(fingerprint([policy["pilot"]["seed"], pair_id, slot]), 16)
            result = (render_rtt(positive, lang, backend, policy["rtt"], seed) if slot == "argos_rtt"
                      else _rule_result(positive, slot, seed))
            result = _finalize(positive, result, existing)
            checkpoint.save(pair_id, slot, result)
            counters["run"]["checkpoint_written"] += 1
        else:
            counters["run"]["checkpoint_reused"] += 1
            if result["status"] == "generated" and _finalize(positive, result, existing)["status"] != "generated":
                raise StageError("checkpoint replays a duplicate or unchanged negative")
        status = result["status"]
        counters[lang][f"{slot}.{status}"] += 1
        if status != "generated":
            counters[lang][f"{slot}.reason.{result['reason']}"] += 1
        if "rtt" in result:
            for key, value in result["rtt"].items():
                counters[lang][f"argos_rtt.{key}"] += value
        if status == "generated":
            existing.add(_canonical_text(result["text"]))
            rule = slot != "argos_rtt"
            negatives.append({
                "negative_id": fingerprint([STAGE, pair_id, slot, result["text"]]),
                "method": slot, "language": lang, "text": result["text"], "edits": result["edits"],
                "label_status": "synthetic_rule_evidenced" if rule else "pending_audit",
                "preference_eligible": rule,
            } | ({"rule_evidence": result["rule_evidence"]} if rule else {"rtt": result["rtt"]}))
    return negatives


def _emit(pair, negatives, grouped, triplets):
    if not negatives:
        return
    grouped.write(pair | {"orientation": "english_comparison_query_not_original_direction", "negatives": negatives})
    for negative in negatives:
        if negative["preference_eligible"]:
            triplets.write({
                "triplet_id": fingerprint([STAGE, pair["pair_id"], negative["negative_id"]]),
                "pair_id": pair["pair_id"], "negative_id": negative["negative_id"],
                "pair": pair["pair"], "split": pair["split"], "work_fingerprint": pair["work_fingerprint"],
                "source": pair["source_side"], "positive": pair["positive_side"],
                "negative": {"language": negative["language"], "text": negative["text"]},
                "label_status": negative["label_status"],
            })


def build(config, base_manifest, out_dir, packages=None, *, backend=None, reporter=log):
    policy = read_policy(config)
    digest = _policy_digest(policy)
    if out_dir.resolve().is_relative_to(base_manifest.resolve().parent):
        raise StageError("output directory must be outside the approved Base directory")
    reporter("validating_base", expected_rows=policy["base"]["rows"])
    selected, eligible, excluded = read_base(base_manifest, policy)
    selection = Counter(row["positive_side"]["language"] for row in selected)
    target = policy["pilot"]["target_per_lane"]
    reporter("selection", selected=len(selected), eligible=eligible, excluded=excluded, by_lane=dict(selection),
             target_per_lane=target)
    backend = backend if backend is not None else LocalRtt(packages, policy["pilot"]["lanes"])
    reporter("rtt_preflight", by_lane={lang: backend.status(lang) for lang in LANGUAGES})
    identity = fingerprint([STAGE, digest, backend.identity, [row["pair_id"] for row in selected]])
    _prepare_out(out_dir)
    counters = {lang: Counter() for lang in (*LANGUAGES, "run")}
    nonce = uuid4().hex
    group_part, triplet_part, manifest_part = (out_dir / f".{kind}.{nonce}.part"
                                               for kind in ("grouped", "triplets", "manifest"))
    db_path = out_dir / "checkpoint.sqlite"
    if db_path.is_symlink():
        raise StageError("checkpoint path must not be a symbolic link")
    if not db_path.exists():
        try:
            _private_open(db_path).close()
        except FileExistsError:
            pass
    try:
        with closing(sqlite3.connect(db_path, timeout=0)) as db, ExitStack() as stack:
            checkpoint = Checkpoint(db, identity)
            grouped = Jsonl(stack, group_part)
            triplets = Jsonl(stack, triplet_part)
            for index, pair in enumerate(selected, 1):
                negatives = _variants(pair, policy, backend, checkpoint, counters)
                _emit(pair, negatives, grouped, triplets)
                if index % 5 == 0 or index == len(selected):
                    reporter("progress", done=index, selected=len(selected), grouped=grouped.count,
                             triplets=triplets.count, **counters["run"])
            failures = sum(c["argos_rtt.unsupported"] + c["argos_rtt.backend_error"] for c in counters.values())
            generated = {lang: sum(counters[lang][f"{slot}.generated"] for slot in (*RULES, "argos_rtt"))
                         for lang in LANGUAGES}
            eligible_triplets = sum(counters[lang][f"{slot}.generated"] for lang in LANGUAGES for slot in RULES)
            if triplets.count != eligible_triplets or not grouped.count <= sum(generated.values()):
                raise StageError("output count reconciliation failed")
            shortfall = len(selected) * (len(RULES) + 1) - sum(generated.values())
            if failures or not triplets.count:
                status = "incomplete"
            elif shortfall or len(selected) < target * len(LANGUAGES):
                status = "complete_with_shortfalls"
            else:
                status = "complete"
            artifacts = {"grouped": grouped.publish(out_dir, "grouped"), "triplets": triplets.publish(out_dir, "triplets")}
            manifest = {
                "schema_version": 1, "stage": STAGE, "status": status, "release_status": INTERNAL,
                "base": policy["base"], "policy": policy, "policy_sha256": digest, "checkpoint_identity": identity,
                "rtt_backend": backend.identity, "paid_calls": 0, "cost_usd": 0,
                "selection": {"eligible_by_lane": eligible, "excluded": excluded, "selected": len(selected),
                              "selected_by_lane": {lang: selection[lang] for lang in LANGUAGES},
                              "shortfall_by_lane": {lang: target - selection[lang] for lang in LANGUAGES}},
                "counts": {"variant_results_by_lane": {lang: dict(counters[lang]) for lang in LANGUAGES},
                           "variant_shortfall": shortfall,
                           "negatives": sum(generated.values()), "backend_failed_variants": failures,
                           "preference_eligible_negatives": eligible_triplets,
                           "selected_without_negatives": len(selected) - grouped.count},
                "artifacts": artifacts,
            }
            with _private_open(manifest_part) as dest:
                dest.write((encode(manifest) + "\n").encode("utf-8"))
                dest.flush()
                os.fsync(dest.fileno())
            _sync_directory(out_dir)
            manifest_part.replace(out_dir / "manifest.json")
            _sync_directory(out_dir)
            reporter("summary", status=status, artifacts=artifacts, counts=manifest["counts"],
                     manifest_sha256=file_digest(out_dir / "manifest.json"), **counters["run"])
            return manifest
    finally:
        for part in (group_part, triplet_part, manifest_part):
            part.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Separate private directory; repeat to resume")
    parser.add_argument("--argos-packages-dir", type=Path, help="Explicit offline Argos packages directory")
    args = parser.parse_args(argv)
    # SQLite may create a temporary rollback journal; keep it private as well.
    previous_umask = os.umask(0o077)
    try:
        manifest = build(args.config, args.base_manifest, args.out_dir, args.argos_packages_dir)
    except StageError as exc:
        log("aborted", reason=str(exc))
        return 1
    except KeyboardInterrupt:
        log("interrupted", reason="rerun_same_command_to_resume")
        return 130
    except Exception as exc:  # noqa: BLE001 — never print raw parser/provider errors or document text
        log("aborted", reason=type(exc).__name__)
        return 1
    finally:
        os.umask(previous_umask)
    return 2 if manifest["status"] == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
