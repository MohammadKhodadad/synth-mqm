"""Reproduce the GLASS paper's aggregate tables without printing any corpus text."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

MANIFEST = "7e9dbf0370d771baf9237897ada2028c6f87584a52401a72aa0ee5b3ae4afd94"


def shuffled_capacity(strata, repetitions=1000):
    """Keep the bundle count and joint length histogram fixed in each source/pair."""
    rng = random.Random(13)
    totals = [0] * repetitions
    expectation = 0.0
    for key in sorted(strata):
        rows = strata[key]
        sizes = Counter(cell for cell, _ in rows)
        minority = min(sum(b for _, b in rows), sum(not b for _, b in rows))
        if not minority:
            continue
        for size in sizes.values():
            expectation += sum(
                min(k, size - k) * comb(minority, k) * comb(len(rows) - minority, size - k)
                for k in range(size + 1)
            ) / comb(len(rows), size)
        for i in range(repetitions):
            counts = Counter(cell for cell, _ in rng.sample(rows, minority))
            totals[i] += sum(min(n, sizes[cell] - n) for cell, n in counts.items())
    return expectation, sorted(totals)


def audit(root):
    raw = (root / "token-base-manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("not the manuscript snapshot")
    manifest = json.loads(raw)
    pin = manifest["output"]
    digest = hashlib.sha256()
    ids, lanes = set(), set()
    tier_lanes = defaultdict(set)
    composition, origins, lengths, both, single = Counter(), Counter(), defaultdict(list), Counter(), Counter()
    cells = defaultdict(lambda: defaultdict(Counter))
    strata_rows = defaultdict(list)
    with (root / pin["file"]).open("rb") as rows:
        for line in rows:
            digest.update(line)
            row = json.loads(line)
            source, pair, origin = row["source"], row["pair"], row["origin"]
            ids.add(row["id"])
            lanes.add(pair)
            x, y = row["length"]["sides"]
            hi, lo = max(x, y), min(x, y)
            tier = "short" if hi <= 512 else "medium" if hi <= 2048 else "long"
            members = row["provenance"].get("members", [])
            bundle = bool(members)
            if tier != row["tier"] or not 1 <= lo <= hi <= 8192 or bundle != (origin == "token_base_noncontiguous_bundle"):
                raise ValueError("inconsistent tier or lineage")
            composition[source, tier, bundle] += 1
            tier_lanes[tier, bundle].add(pair)
            lengths[tier, bundle].append(hi)
            if tier != "long":
                continue
            origins[origin] += 1
            both[source, bundle] += lo > 2048
            works = {m["provenance"]["work_fingerprint"] for m in members}
            single[source] += len(works) == 1 and None not in works
            strata = {"none": (), "source": (source,), "pair": (source, pair),
                      "max512": (source, pair, (hi - 1) // 512),
                      "sorted512": (source, pair, (hi - 1) // 512, (lo - 1) // 512)}
            for width in (256, 512, 1024):
                strata[f"ordered{width}"] = (source, pair, (x - 1) // width, (y - 1) // width)
            strata_rows[source, pair].append((strata["ordered512"], bundle))
            for name, cell in strata.items():
                cells["either", name][cell][bundle] += 1
                if lo > 2048:
                    cells["both", name][cell][bundle] += 1
    if digest.hexdigest() != pin["sha256"] or len(ids) != pin["rows"] or composition.total() != len(ids):
        raise ValueError("artifact or identity count mismatch")
    print("rows, ordered pairs, overlaps:", len(ids), len(lanes), manifest["holdout"]["final_selected_overlaps"])
    print("ordered pairs per tier and bundle status:", {k: len(v) for k, v in sorted(tier_lanes.items())})
    print("source: short/medium/long native,bundle; both long native,bundle; single-key long bundles")
    for source in sorted(manifest["training_sources"]):
        print(source, *[(composition[source, t, False], composition[source, t, True])
                        for t in ("short", "medium", "long")], (both[source, False], both[source, True]), single[source])
    print("long origins:", dict(origins))
    for key, values in sorted(lengths.items()):
        values.sort()
        print(key, "count, nearest-rank quartiles, >4096, >6144:", len(values),
              [values[(q * len(values) - 1) // 4] for q in (1, 2, 3)],
              sum(n > 4096 for n in values), sum(n > 6144 for n in values))
    for key, groups in cells.items():
        matches = {k: min(v[False], v[True]) for k, v in groups.items()}
        print(key, "all, CX-stratified:", sum(matches.values()),
              sum(n for k, n in matches.items() if k and k[0] == "wikimedia_cx") if key[1] != "none" else "NA")
    expectation, draws = shuffled_capacity(strata_rows)
    print("expected capacity:", expectation)
    print("shuffled mean, nearest-rank 2.5%, 50%, 97.5%:", sum(draws) / len(draws), draws[24], draws[499], draws[974])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    audit(parser.parse_args().base)
