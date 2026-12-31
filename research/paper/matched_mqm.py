"""Prepare a private, offline matched GLASS calibration plan. Never submit texts."""

import argparse
import json
from collections import Counter, defaultdict
from decimal import Decimal
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from synth_mqm import pairwise_mqm_judge as judge
from synth_mqm.pairwise_mqm_cohort import APPROVED_BASE_MANIFEST
from synth_mqm.pairwise_negatives import fingerprint

from .analyze import METHODS, RTT, RULES, TIERS, checked_rows, edits


def options(groups, excluded):
    for group in groups:
        row = group["base"]
        if row["split"] != "train":
            excluded["not_train"] += 1
            continue
        source, target = row["sides"]
        if not row["group_id"] or row["pair"] != f"{source['language']}-{target['language']}":
            raise ValueError("invalid work group or language pair")
        variants = {v["method"]: v for v in group["candidates"] if v["status"] == "ok"}
        arms = [arm for arm in (RULES, RTT[:1], RTT[1:]) if variants.keys() >= set(arm)]
        if not arms:
            excluded["no_complete_arm"] += 1
            continue

        request = partial(judge.Request, source["language"], target["language"], source["text"])
        original = request(target["text"])
        cost = original.estimate()["reserve_nanousd"]
        if cost is None:
            excluded["original_input_limit"] += 1
            continue
        for arm in arms:
            items = {}
            for method in arm:
                v = variants[method]
                if not v["text"].strip() or v["text"] == target["text"]:
                    raise ValueError("empty or unchanged variant")
                candidate = request(v["text"])
                reserve = candidate.estimate()["reserve_nanousd"]
                if reserve is None:
                    excluded["arm_input_limit"] += 1
                    break
                items[method] = {"key": candidate.key, "reserve": reserve,
                                 "edits": len(edits(v, target["text"]))}
            else:
                yield {k: row[k] for k in ("id", "group_id", "tier", "source", "pair", "origin")} | {
                    "target_tokens": row["length"]["sides"][1], "original": original.key,
                    "reserve": cost, "variants": items}


def select(pool, quotas, seed):
    """Balance sources and ordered pairs within cells; reserve scarce arms first."""
    cells = defaultdict(list)
    for item in pool:
        cells[item["tier"], next(iter(item["variants"]))].append(item)
    support = {f"{t}:{m}": len(rows) for (t, m), rows in cells.items()}
    used, selected, missing = set(), [], {}
    totals = Counter()
    keys = [(t, m) for t in TIERS for m in (*RTT, RULES[0])]
    for tier, method in sorted(keys, key=lambda k: len(cells[k]) / quotas[k[0]]):
        lanes = defaultdict(list)
        for item in cells[tier, method]:
            lanes[item["source"], item["pair"]].append(item)
        for rows in lanes.values():
            rows.sort(key=lambda r: fingerprint([seed, r["id"], method]))
        counts = Counter()
        for i in range(quotas[tier]):
            for lane, rows in list(lanes.items()):
                while rows and rows[-1]["group_id"] in used:
                    rows.pop()
                if not rows:
                    del lanes[lane]
            if not lanes:
                missing[f"{tier}:{method}"] = quotas[tier] - i
                break
            lane = min(lanes, key=lambda k: (counts[k[0]], totals[k[0]], counts[k[1]], totals[k[1]],
                                             fingerprint([seed, method, tier, i, k])))
            item = lanes[lane].pop()
            selected.append(item)
            used.add(item["group_id"])
            counts.update(lane)
            totals.update(lane)
    return selected, missing, support


def summarize(rows):
    requests, sources, pairs, origins = {}, Counter(), Counter(), Counter()
    density = defaultdict(list)
    ordered = 0
    for row in rows:
        requests[row["original"]] = row["reserve"]
        variants = row["variants"]
        for method, v in variants.items():
            requests[v["key"]] = v["reserve"]
            sources[row["source"]] += 1
            pairs[row["pair"]] += 1
            origins[row["origin"]] += 1
            density[method].append(1000 * v["edits"] / row["target_tokens"])
        if set(variants) == set(RULES):
            a, b, c = (variants[m]["edits"] for m in RULES)
            ordered += a < b < c
    if len(requests) != len(rows) + sources.total():
        raise ValueError("duplicate blind request")
    return {"originals": len(rows), "comparisons": sources.total(), "requests": len(requests),
            "reserve_usd": judge.usd(sum(requests.values())), "sources": sources, "pairs": pairs,
            "origins": origins, "strict_edit_order": ordered,
            "mean_edits_per_1k": {k: round(mean(v), 3) for k, v in density.items()},
            "methods": {k: len(density[k]) for k in METHODS}}


def run(config):
    root = Path(config["run_dir"])
    policy = config["mqm_validation"]
    out = root / policy["out"]
    if out.exists():
        raise FileExistsError(out)
    quotas = policy["per_method"]
    cap = Decimal(str(policy["max_cost_usd"]))
    if (not 0 < cap <= 8 or set(quotas) != set(TIERS)
            or any(type(q) is not int or q < 1 for q in quotas.values())):
        raise ValueError("invalid cap or tier quotas")
    folder = root / config["generation"]
    receipt = json.loads((root / config["receipt"]).read_bytes())
    manifest, = checked_rows(folder / "manifest.json", receipt)
    verification = json.loads((root / config["verification"]).read_bytes())
    if (receipt["sha256"] != policy["generation_sha256"] or verification["action"] != "verify"
            or manifest["config"]["base"]["manifest_sha256"] != config["base_sha256"]
            or verification["manifest_sha256"] != config["base_sha256"]):
        raise ValueError("snapshot mismatch")
    excluded = Counter()
    pool = options(checked_rows(folder / "groups.jsonl", manifest["pool"]), excluded)
    rows, missing, support = select(pool, quotas, policy["seed"])
    report = summarize(rows)
    blockers = ["offline_only", "multi_source_disclosure_not_cleared"]
    if config["base_sha256"] != APPROVED_BASE_MANIFEST:
        blockers.append("base_not_approved_for_live_disclosure")
    if missing:
        blockers.append("sample_shortfall")
    if Decimal(report["reserve_usd"]) > cap:
        blockers.append("over_budget")
    report.update(policy=policy, base_sha256=config["base_sha256"], judge=judge.policy_receipt(),
                  excluded=excluded, eligible_arms=support, shortfalls=missing, live_blockers=blockers,
                  sample_sha256=fingerprint(rows))
    with TemporaryDirectory(dir=out.parent) as tmp:
        for name, data in (("sample", rows), ("report", report)):
            (Path(tmp) / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        Path(tmp).rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.config.read_bytes()))))
