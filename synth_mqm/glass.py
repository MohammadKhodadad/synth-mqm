"""Build private, offline GLASS groups from an approved, replay-verified token Base."""

import argparse
import os
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import file_digest, sha256
from itertools import islice
from pathlib import Path
from uuid import uuid4

from . import pairwise_token_base as base
from . import pairwise_wikimedia as cx
from .glass_mqm import plan_mqm
from .glass_rtt import budget_limits, run_rtt
from .glass_rules import generate_rules
from .pairwise_adapters import round_robin
from .pairwise_final_leakage import _content, work_aliases
from .pairwise_final_pipeline import pinned_json
from .pairwise_negatives import StageError, _private_open, _sync_directory, encode, fingerprint
from .pairwise_token_lengths import BOUNDS, bundle_passages


def read_config(path):
    config = cx._load(path.read_bytes())
    sample, splits = config["sampling"], config["splits"]
    rules, rtt, mqm = config["rule_perturbation"], config["rtt_perturbation"], config["mqm"]
    if (config["name"] not in {"glass-v1", "glass-v2"} or config["base"]["contract"] != base.CONTRACT
            or config["base"]["require_verified_base"] is not True
            or config["llm_perturbation"]["enabled"] is not False or config["better"]["enabled"] is not False
            or sample["sources"] != "all" or sample["language_pairs"] != "from_base"
            or not sample["preserve_direction"] or not sample["prefer_genuine"]
            or sample["tiers"].keys() != BOUNDS.keys() or sum(sample["tiers"].values()) != sample["target_pairs"]
            or any(type(n) is not int or n < 1 for n in sample["tiers"].values())
            or not splits["group_by_work"] or not splits["preserve_bundle_lineage"]
            or any(not 0 < splits[k] < 1 for k in ("train", "validation", "test"))
            or abs(sum(splits[k] for k in ("train", "validation", "test")) - 1) > 1e-9):
        raise StageError("invalid GLASS sampling, split or offline policy")
    budget_limits(config)
    if (type(mqm["enabled"]) is not bool or not rules["enabled"]
            or not rules["record_error_spans"] or not rules["reject_duplicate_candidates"]
            or rules["candidates_per_pair"] != 3 or rtt["provider"] != "argos"
            or set(rtt["types"]) != {"multi_hop", "low_resource"} or rtt["max_candidates_per_pair"] != 1
            or rtt["types"]["multi_hop"]["hops"] != [3, 4] or rtt["types"]["low_resource"]["hops"] != [1]
            or not 0 <= rtt["target_candidates"] <= sample["target_pairs"]
            or (mqm["enabled"] and (
                mqm["source"] != "multi_eurlex" or mqm["split"] != "train" or mqm["allow_bundles"]
                or mqm["quotas"] != {"short": 100, "medium": 200, "long": 300}
                or sum(mqm["candidate_quotas"].values()) != 600 or not mqm["require_approval"]
                or not mqm["blind"] or not 0 <= mqm["max_cost_usd"] <= 5
            ))
            or config["validation"] != {"verify_token_lengths": True, "max_tokens_per_side": 8192,
                                         "allow_truncation": False, "verify_error_spans": True,
                                         "verify_split_isolation": True, "verify_bundle_lineage": True,
                                         "reject_unchanged_candidates": True}):
        raise StageError("invalid GLASS perturbation, validation or MQM policy")
    for name in BOUNDS:
        last = 0
        for strength in ("sparse", "medium", "heavy"):
            lo, hi = rules["strength_tiers"][name][strength]
            if not last < lo <= hi <= len(rules["operations"]):
                raise StageError("invalid GLASS strength ranges")
            last = hi
    return config


def _aliases(row):
    def identities(sides, prov):
        yield from work_aliases(prov)
        yield from _content(sides)
        for side in sides:
            text = " ".join(unicodedata.normalize("NFC", side["text"]).casefold().split())
            # Common headings should not connect entire corpora.
            if len(text) >= 64:
                yield "passage:" + fingerprint(text)

    prov = row["provenance"]
    yield from identities(row["sides"], prov)
    if row["origin"] == base.BUNDLE:
        members = prov["members"]
        passages = bundle_passages(row["sides"], members, prov["separator"])
        for member, sides in zip(members, passages, strict=True):
            yield from identities(sides, member["provenance"])


def select(rows, config):
    """Join work and passage identities before sampling, including unsampled bridges."""
    sample, seed = config["sampling"], config["seed"]
    parent, owners = {}, {}
    buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        key = row["id"]
        if key in parent:
            raise StageError("duplicate GLASS input pair")
        parent[key] = key
        for alias in _aliases(row):
            a, b = root(key), root(owners.setdefault(alias, key))
            parent[max(a, b)] = min(a, b)
        bundle = row["origin"] == base.BUNDLE
        if not bundle or sample["allow_bundles"]:
            buckets[row["tier"], bundle][row["source"]][row["pair"]].append(key)

    def balanced(by_source):
        for source in sorted(by_source):
            lanes = by_source[source]
            yield round_robin([sorted(lanes[lane], key=lambda key: fingerprint((seed, key))) for lane in sorted(lanes)])

    chosen = {}
    for tier, target in sample["tiers"].items():
        pending = target
        for bundle in (False, True):
            for key in islice(round_robin(balanced(buckets[tier, bundle])), pending):
                chosen[key] = (root(key), tier)
                pending -= 1

    groups = defaultdict(Counter)
    for group, tier in chosen.values():
        groups[group][tier] += 1
    total = sum(groups.values(), Counter())
    remaining = {split: {tier: n * config["splits"][split] for tier, n in total.items()}
                 for split in ("train", "validation", "test")}
    allocation = {}
    for group in sorted(groups, key=lambda g: (-groups[g].total(), fingerprint((seed, g)))):
        sizes = groups[group]
        split = max(remaining, key=lambda s: sum(n * remaining[s][tier] / total[tier] for tier, n in sizes.items()))
        for tier, n in sizes.items():
            remaining[split][tier] -= n
        allocation[group] = split
    return {key: (group, allocation[group]) for key, (group, _) in chosen.items()}


def _inputs(config, base_path, receipt_path):
    settings = config["base"]
    digest = settings["manifest_sha256"]
    if not settings["manifest"] or not cx._sha(digest):
        raise StageError("pin the reviewed token Base manifest and SHA-256 before generation")
    path = Path(settings["manifest"])
    cx.private_workspace(path.parent)
    manifest = cx._load(pinned_json(path, digest))
    cfg, cfg_sha = base.config_settings(base_path)
    if (manifest["schema"] != base.CONTRACT or manifest["config_sha256"] != cfg_sha
            or Path(cfg["out"]).resolve() != path.parent.resolve() or path.name != base.MANIFEST
            or manifest["holdout"]["final_selected_overlaps"] != 0
            or set(manifest["training_sources"]) != set(base.SOURCES)):
        raise StageError("GLASS requires a matching seven-source Base without holdout overlaps")
    receipt = cx._load(receipt_path.read_bytes())
    if receipt != {"action": "verify", "manifest_sha256": digest, "output": manifest["output"]}:
        raise StageError("missing or mismatched replay verification receipt")
    counter, tokenizer = base.tokenizer_input(cfg)
    path = path.parent / base.ROWS
    if tokenizer != manifest["tokenizer"] or base._row_pin(base._read_rows(path), counter) != manifest["output"]:
        raise StageError("tokenizer or Base artifact differs from the reviewed manifest")
    return path, counter


def _write(path, values):
    temp = path.parent / f".{uuid4().hex}.partial"
    digest = sha256()
    size = count = 0
    with _private_open(temp) as dest:
        for value in values:
            line = (encode(value) + "\n").encode()
            dest.write(line)
            digest.update(line)
            size += len(line)
            count += 1
        dest.flush()
        os.fsync(dest.fileno())
    with temp.open("rb") as src:
        if file_digest(src, "sha256").digest() != digest.digest():
            raise StageError("GLASS artifact round-trip mismatch")
    temp.replace(path)
    _sync_directory(path.parent)
    return {"file": path.name, "sha256": digest.hexdigest(), "bytes": size, "rows": count}


def _triplets(pool):
    with pool.open("rb") as source:
        for line in source:
            group = cx._load(line)
            row = group["base"]
            left, right = row["sides"]
            for candidate in group["candidates"]:
                if candidate["status"] != "ok":
                    continue
                yield {
                    "pair_id": row["id"], "group_id": row["group_id"], "split": row["split"],
                    "source": row["source"], "pair": row["pair"], "tier": row["tier"],
                    "source_text": left["text"], "original_text": right["text"],
                    "candidate_text": candidate["text"], "method": candidate["method"],
                    "positive_status": row["positive_status"], "status": "provisional",
                    "label_status": candidate.get("label_status", "synthetic_rule"),
                    "preference_eligible": False,
                }


def run(config_path, base_path, receipt, out, packages=None):
    config = read_config(config_path)
    path, counter = _inputs(config, base_path, receipt)
    if config["rtt_perturbation"]["enabled"] and (not packages or not packages.is_dir()):
        raise StageError("provide a local Argos package directory or explicitly disable RTT")
    cx.private_workspace(out, create=True)
    if (out / "manifest.json").exists():
        raise StageError("GLASS output is complete; use a new private directory")
    chosen = select((row for row, _ in base._read_rows(path)), config)
    if not chosen:
        raise StageError("GLASS selection is empty")
    by_lane = defaultdict(list)
    counts, outcomes = Counter(), Counter()
    with closing(sqlite3.connect(out / "glass.sqlite")) as db:
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, binding TEXT)")
        modules = ("glass", "glass_rules", "glass_rtt", "glass_mqm", "triplets", "perturb", "rtt_perturb")
        code = {m: sha256(Path(__file__).with_name(m + ".py").read_bytes()).hexdigest() for m in modules}
        binding = fingerprint([config, code, chosen])
        db.execute("INSERT OR IGNORE INTO state VALUES (1,?)", (binding,))
        if db.execute("SELECT binding FROM state WHERE id=1").fetchone()[0] != binding:
            raise StageError("GLASS checkpoint differs from this configuration, code or sample")
        db.execute("CREATE TABLE IF NOT EXISTS rules(id TEXT PRIMARY KEY, payload TEXT)")
        db.execute("CREATE TEMP TABLE inputs(id TEXT PRIMARY KEY, payload TEXT)")
        db.execute("CREATE TEMP TABLE rtt(id TEXT PRIMARY KEY, payload TEXT)")
        for row, _ in base._read_rows(path):
            key = row["id"]
            if key not in chosen:
                continue
            group, split = chosen[key]
            row.update(split=split, group_id=group, positive_status="assumed_original")
            db.execute("INSERT INTO inputs VALUES (?,?)", (key, encode(row)))
            counts[split, row["tier"]] += 1
            by_lane[split, row["sides"][1]["language"]].append(key)
        db.commit()

        def rows():
            for payload, in db.execute("SELECT payload FROM inputs ORDER BY id"):
                yield cx._load(payload)

        for i, row in enumerate(rows(), 1):
            key = row["id"]
            if db.execute("SELECT 1 FROM rules WHERE id=?", (key,)).fetchone():
                continue
            lane = by_lane[row["split"], row["sides"][1]["language"]]
            start = int(key[:8], 16) % len(lane)
            donor_ids = (lane[(start + j) % len(lane)] for j in range(len(lane)))
            donors = []
            for donor in islice((d for d in donor_ids if chosen[d][0] != row["group_id"]), 3):
                payload, = db.execute("SELECT payload FROM inputs WHERE id=?", (donor,)).fetchone()
                donors.append(cx._load(payload)["sides"][1]["text"])
            rules = generate_rules(row, config, counter, donors)
            db.execute("INSERT INTO rules VALUES (?,?)", (key, encode(rules)))
            if i % 50 == 0:
                db.commit()
                base._progress("rules", completed=i, total=len(chosen))
        db.commit()
        rtt_path = run_rtt(rows(), config, counter, out, packages)
        with rtt_path.open("rb") as src:
            for line in src:
                result = cx._load(line)
                db.execute("INSERT INTO rtt VALUES (?,?)", (result["pair_id"], encode(result)))
        if db.execute("SELECT count(*) FROM rtt").fetchone()[0] != len(chosen):
            raise StageError("incomplete RTT outcomes")

        def groups():
            query = """SELECT inputs.payload,rules.payload,rtt.payload FROM inputs
                       LEFT JOIN rules USING(id) LEFT JOIN rtt USING(id) ORDER BY inputs.id"""
            for raw, rules, rtt in db.execute(query):
                if not rules or not rtt:
                    raise StageError("incomplete GLASS group")
                row = cx._load(raw)
                candidates = [*cx._load(rules), cx._load(rtt)]
                seen = {side["text"] for side in row["sides"]}
                for index, candidate in enumerate(candidates):
                    if candidate["status"] != "ok":
                        continue
                    text = candidate["text"]
                    if text in seen:
                        candidates[index] = {"pair_id": row["id"], "method": candidate["method"],
                                             "status": "no_candidate", "reason": "duplicate_or_source_copy"}
                        continue
                    seen.add(text)
                    if not text.strip() or counter(text) != candidate["token_count"] or candidate["token_count"] > 8192:
                        raise StageError("invalid GLASS target length")
                yield row, candidates

        def grouped():
            for row, candidates in groups():
                for candidate in candidates:
                    outcomes[candidate["method"], candidate.get("reason", candidate["status"])] += 1
                yield {"base": row, "candidates": candidates}

        pool = _write(out / "groups.jsonl", grouped())
        plan = blocked = None
        if config["mqm"]["enabled"]:
            mqm = plan_mqm(groups(), config)
            plan = _write(out / "mqm-plan.json", [mqm])
            blocked = mqm["blocked"]
    manifest = {
        "status": "offline_not_approved", "config": config, "implementation_sha256": code,
        "pool": pool, "mqm_plan": plan, "mqm_blocked": blocked,
        "splits": {s: {t: counts[s, t] for t in BOUNDS} for s in ("train", "validation", "test")},
        "shortfalls": {t: n - sum(v for (_, tier), v in counts.items() if tier == t)
                       for t, n in config["sampling"]["tiers"].items()},
        "outcomes": {f"{method}:{reason}": n for (method, reason), n in outcomes.items()},
    }
    if config["name"] == "glass-v2":
        triplets = _write(out / "triplets.jsonl", _triplets(out / "groups.jsonl"))
        if triplets["rows"] != sum(n for (_, status), n in outcomes.items() if status == "ok"):
            raise StageError("GLASS triplet count differs from successful outcomes")
        if not triplets["rows"]:
            raise StageError("GLASS v2 produced no triplets")
        manifest["triplets"] = triplets
    return _write(out / "manifest.json", [manifest])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "base-config", "verification", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--packages", type=Path)
    args = parser.parse_args()
    print(encode(run(args.config, args.base_config, args.verification, args.out, args.packages)))


if __name__ == "__main__":
    main()
