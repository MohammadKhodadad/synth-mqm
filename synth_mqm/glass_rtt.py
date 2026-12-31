"""Private, offline GLASS typed RTT generation. No preferences or gold labels."""

import json
import multiprocessing as mp
import sqlite3
from collections import defaultdict, deque
from contextlib import ExitStack, closing
from pathlib import Path
from random import Random
from time import monotonic_ns
from typing import NamedTuple

from . import rtt_perturb as typed
from .pairwise_final_pool import MAX_RTT_SECONDS, NSEC, _RttBudget
from .pairwise_negatives import encode, fingerprint
from .pairwise_rtt import LocalRtt
from .pairwise_token_base import BUNDLE, LEGACY_SEPARATOR, SEPARATOR, _progress
from .pairwise_token_lengths import bundle_passages


class BudgetLimits(NamedTuple):
    rtt_budget_seconds: int
    rtt_lease_seconds: int


def budget_limits(config):
    options = config["rtt_perturbation"]
    seconds, lease = options["budget_seconds"], options["lease_seconds"]
    maximum = {"glass-v1": MAX_RTT_SECONDS, "glass-v2": 40 * 3600}.get(config["name"], 0)
    if type(seconds) is not int or not 0 < seconds <= maximum or type(lease) is not int or not 1 <= lease <= 600:
        raise ValueError("invalid GLASS RTT budget or lease")
    return BudgetLimits(seconds, lease)


def _plans(options, seed):
    """Adapt GLASS weights to a single typed slot and a single density plan per pair."""
    plans = {}
    controls = {"target_candidates", "max_candidates_per_pair", "budget_seconds", "lease_seconds"}
    common = {k: v for k, v in options.items() if k not in controls}
    for name, entry in options["types"].items():
        if name not in {"multi_hop", "low_resource"} or entry["type"] != name:
            raise ValueError("unsupported GLASS RTT type")
        if not entry["enabled"]:
            continue
        for tier, spec in options["selection"]["density_tiers"].items():
            selection = options["selection"] | {"density_tiers": {tier: {"fraction": spec["fraction"], "count": 1}}}
            slot = common | {"selection": selection, "base_tier": "human",
                             "types": {name: {k: v for k, v in entry.items() if k != "weight"}}}
            typed.validate_rtt_config(slot, config_seed=seed)
            plans[name, tier] = {"rtt_perturbation": slot}
    if not plans or options["max_candidates_per_pair"] != 1 or options["target_candidates"] < 0:
        raise ValueError("invalid GLASS RTT limits")
    return plans


def _schedule(db, rows, seed):
    # Keep only IDs in memory; the selected long documents can be many GiB.
    db.execute("CREATE TABLE IF NOT EXISTS inputs (id TEXT PRIMARY KEY, payload TEXT)")
    db.execute("DELETE FROM inputs")
    buckets = defaultdict(list)
    languages = set()
    digests = {}
    for row in rows:
        key = row["id"]
        if key in digests or row["split"] not in {"train", "validation", "test"}:
            raise ValueError("duplicate GLASS pair or invalid split")
        digests[key] = fingerprint(row)
        db.execute("INSERT INTO inputs VALUES (?,?)", (key, encode(row)))
        buckets[row["source"], row["pair"], row["tier"]].append(key)
        languages.add(_language(row))
    rng = Random(seed)
    groups = sorted(buckets)
    rng.shuffle(groups)
    for ids in buckets.values():
        ids.sort()
        rng.shuffle(ids)
    queue = deque(groups)
    order = []
    while queue:
        group = queue.popleft()
        order.append(buckets[group].pop())
        if buckets[group]:
            queue.append(group)
    return order, languages, fingerprint(digests)


def _language(row):
    code = row["sides"][1]["language"].lower()
    return "zh" if code == "zh-hans" else code


def _selection_text(row):
    """Build a selection-only view; never splice that view into the actual document."""
    text = row["sides"][1]["text"]
    spans = [(0, len(text))]
    provenance = row["provenance"]
    if row["origin"] == BUNDLE or "members" in provenance:
        separator = provenance.get("separator", SEPARATOR)
        if separator not in (SEPARATOR, LEGACY_SEPARATOR):
            raise ValueError("invalid GLASS bundle separator")
        bundle_passages(row["sides"], provenance["members"], separator)
        spans = [m["output_char_spans"][1] for m in provenance["members"]]
    groups = defaultdict(list)
    locations = {}
    flat = 0
    for index, (start, end) in enumerate(spans):
        member = text[start:end]
        paras = typed.paragraph_spans(member)
        flattened = len(paras) <= 1
        flat += int(flattened)
        for sent in typed.eligible_rtt_sentences(member):
            if text.count(sent.text) != 1:
                continue
            para = typed.sentence_paragraph_index(sent.start, paras)
            if para is None or sent.end > paras[para][1]:
                continue
            groups[index, sent.start if flattened else para].append(sent.text)
            locations[sent.text] = (start + sent.start, start + sent.end, index, para)
    mode = "natural_paragraphs" if not flat else "flattened_sentences" if flat == len(spans) else "mixed"
    return "\n\n".join(" ".join(group) for group in groups.values()), locations, mode


class _Relay:
    """Expose only preflighted English legs, including explicit composite versions."""

    def __init__(self, backend):
        self.backend = backend
        self.versions = {}
        for lane in backend.identity["lanes"].values():
            if lane["status"] == "ready":
                self.versions.update(lane["versions"])

    def installed_versions(self):
        return self.versions

    model_version = typed.ArgosTranslator.model_version
    is_available = typed.ArgosTranslator.is_available

    def translate(self, source, target, text):
        if "en" not in (source, target):
            text = self.backend.translate(source, "en", text)
            source = "en"
        return self.backend.translate(source, target, text)


def _worker(pipe, packages, languages):
    with pipe:
        backend = LocalRtt(packages, languages)
        relay = _Relay(backend)
        pipe.send(backend.identity)
        while True:
            try:
                base, plan, seed = pipe.recv()
            except EOFError:
                return
            try:
                results, info = typed.build_rtt_rows([], [base], [], plan, seed, translator=relay)
                pipe.send((results[0]["annotations"]["rtt"] if results else None, info["skip_counts"]))
            except typed.RttProviderError:
                pipe.send((None, {"translation_failed": 1}))


def _receive(pipe, deadline):
    remaining = deadline - monotonic_ns()
    if remaining <= 0 or not pipe.poll(remaining / NSEC):
        raise TimeoutError
    return pipe.recv()


def _stop(process):
    if process.is_alive():
        process.kill()
    process.join()
    process.close()


def _start(stack, packages, languages, deadline):
    # The older pool worker depends on Linux prctl/SIGALRM. Keep the native
    # backend in a killable spawned process on Windows as well.
    ctx = mp.get_context("spawn")
    pipe, child = ctx.Pipe()
    stack.enter_context(pipe)
    with child:
        process = ctx.Process(target=_worker, args=(child, packages, sorted(languages)), daemon=True)
        process.start()
        stack.callback(_stop, process)
    return pipe, _receive(pipe, deadline)


def _generate(row, plan, config, counter, pipe, deadline):
    view, locations, mode = _selection_text(row)
    base = dict.fromkeys(("doc_id", "anchor_id", "record_id"), row["id"])
    base.update(lang=_language(row), candidate_text=view, base_tier="human")
    if monotonic_ns() >= deadline:
        raise TimeoutError
    pipe.send((base, plan, config["seed"]))
    block, skips = _receive(pipe, deadline)
    meta = {"selection_mode": mode, "reasons": skips}
    if not block:
        return meta | {"reason": next(iter(skips), "no_candidate")}
    text = row["sides"][1]["text"]
    replacements = []
    for segment in block["segments"]:
        sentence = segment["source_sentence"]
        start, end, member, para = locations[sentence]
        replacement = segment["back_translated_sentence"]
        if text[start:end] != sentence or SEPARATOR in replacement or LEGACY_SEPARATOR.strip() in replacement:
            raise ValueError("invalid GLASS RTT segment")
        segment.update(segment_start=start, segment_end=end, member_index=member, member_paragraph_index=para)
        replacements.append((start, end, replacement))
    candidate, edits = typed._splice_segments(text, replacements)
    tokens = counter(candidate)
    if tokens > config["validation"]["max_tokens_per_side"]:
        return meta | {"reason": "token_limit"}
    if candidate in {side["text"] for side in row["sides"]}:
        return meta | {"reason": "unchanged_or_source_copy"}
    return meta | {"status": "ok", "text": candidate, "token_count": tokens, "edits": edits,
                   "label_status": typed.RTT_LABEL_STATUS, "preference_eligible": False,
                   "actual_density": len(edits) / block["eligible_sentences"], "rtt": block}


def _bind(db, name, value):
    db.execute("INSERT OR IGNORE INTO pins VALUES (?,?)", (name, encode(value)))
    if db.execute("SELECT value FROM pins WHERE name=?", (name,)).fetchone()[0] != encode(value):
        raise ValueError(f"GLASS RTT checkpoint mismatch: {name}")


def run_rtt(rows, config, counter, out, packages) -> Path:
    """Resume an identical private cohort; each completed pair has one terminal outcome."""
    options, seed = config["rtt_perturbation"], config["seed"]
    plans = _plans(options, seed)
    limits = budget_limits(config)
    limit = options["target_candidates"] if options["enabled"] else 0
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rtt.jsonl"
    with closing(sqlite3.connect(out / "rtt.sqlite3")) as db, ExitStack() as stack:
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("CREATE TABLE IF NOT EXISTS pins (name TEXT PRIMARY KEY, value TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS outcomes (id TEXT PRIMARY KEY, payload TEXT)")
        order, languages, digest = _schedule(db, rows, seed)
        _bind(db, "run", [digest, config, str(packages.resolve()) if packages else None])
        budget = _RttBudget(db, limits)
        for entry in options["types"].values():
            languages.update(entry["pivots"])
        languages.discard("en")
        keys = sorted(plans)
        weights = [options["types"][kind]["weight"] * options["selection"]["density_tiers"][tier]["weight"]
                   for kind, tier in keys]
        slots = Random(f"glass-rtt:{seed}").choices(keys, weights=weights, k=len(order))
        pipe = None
        generated = 0
        for i, (key, (kind, tier)) in enumerate(zip(order, slots, strict=True)):
            if i % 100 == 0:
                _progress("rtt", completed=i, generated=generated, charged_seconds=budget.charged // NSEC)
            previous = db.execute("SELECT payload FROM outcomes WHERE id=?", (key,)).fetchone()
            if previous:
                generated += int(json.loads(previous[0])["status"] == "ok")
                continue
            result = {"pair_id": key, "method": f"rtt_{kind}", "density_tier": tier,
                      "status": "no_candidate", "actual_density": 0.0}
            if generated >= limit:
                result["reason"] = "target_reached" if options["enabled"] else "disabled"
            elif budget.charged >= budget.cap:
                result["reason"] = "budget_exhausted"
            elif not packages or not packages.is_dir():
                result["reason"] = "missing_packages_directory"
            else:
                row = json.loads(db.execute("SELECT payload FROM inputs WHERE id=?", (key,)).fetchone()[0])
                reserved = budget.reserve()
                db.commit()
                started = monotonic_ns()
                deadline = started + reserved
                try:
                    if pipe is None:
                        pipe, identity = _start(stack, packages, languages, deadline)
                        _bind(db, "backend", identity)
                        _progress("argos", lanes={k: v["status"] for k, v in identity["lanes"].items()})
                    lang = _language(row)
                    if lang != "en" and identity["lanes"][lang]["status"] != "ready":
                        result["reason"] = identity["lanes"][lang]["status"]
                    else:
                        candidate = _generate(row, plans[kind, tier], config, counter, pipe, deadline)
                        if monotonic_ns() >= deadline:
                            raise TimeoutError
                        result.update(candidate)
                except TimeoutError:
                    stack.close()
                    pipe = None
                    result["reason"] = "lease_timeout"
                budget.settle(reserved, monotonic_ns() - started)
            if "reason" in result:
                result.setdefault("reasons", {}).setdefault(result["reason"], 1)
            generated += int(result["status"] == "ok")
            db.execute("INSERT INTO outcomes VALUES (?,?)", (key, encode(result)))
            db.commit()
        stage = path.with_suffix(".partial")
        with stage.open("w", encoding="utf-8", newline="\n") as handle:
            for payload, in db.execute("SELECT payload FROM outcomes ORDER BY rowid"):
                handle.write(payload + "\n")
        stage.replace(path)
    return path
