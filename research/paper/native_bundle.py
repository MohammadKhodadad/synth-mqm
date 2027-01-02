"""Plan a balanced native--bundle experiment without changing the frozen benchmark."""

from collections import defaultdict
from random import Random

PERTURBATIONS = ("local_number", "cross_sentence_consistency")


def plan(records, policy):
    width, budget, seed = (policy[k] for k in ("bin_width", "comparison_budget", "seed"))
    perturbations = policy["perturbations"]
    if (type(width) is not int or width < 1 or type(budget) is not int or budget < 1 or type(seed) is not int
            or not isinstance(perturbations, list) or tuple(perturbations) != PERTURBATIONS
            or budget % (2 * len(PERTURBATIONS))):
        raise ValueError("invalid native--bundle sampling policy or unbalanced comparison budget")
    per_pair = 2 * len(perturbations)
    target = budget // per_pair
    rng = Random(seed)
    cells = defaultdict(lambda: ([], []))
    coverage = defaultdict(lambda: {"native_records": 0, "bundle_records": 0,
                                    "candidate_matches": 0, "selected_matches": 0})
    for source, pair, bundle, key, lengths in records:
        x, y = ((n - 1) // width for n in lengths)
        cells[source, pair, x, y][bundle].append((key, lengths))
        coverage[source, pair]["bundle_records" if bundle else "native_records"] += 1
    lanes = defaultdict(list)
    for (source, pair, x, y), (native, bundle) in sorted(cells.items()):
        native, bundle = sorted(native), sorted(bundle)
        rng.shuffle(native)
        rng.shuffle(bundle)
        lanes[source, pair].extend({
            "source": source, "pair": pair, "side_bins": [x, y],
            "native_id": n, "bundle_id": b, "native_lengths": nl, "bundle_lengths": bl,
        } for (n, nl), (b, bl) in zip(native, bundle, strict=False))
    active = sorted(key for key, matches in lanes.items() if matches)
    rng.shuffle(active)
    for key in active:
        rng.shuffle(lanes[key])
    ranked = []
    while active:
        ranked.extend(lanes[key].pop() for key in active)
        active = [key for key in active if lanes[key]]
    selected = ranked[:target]
    reserve = ranked[target:]
    for row in ranked:
        coverage[row["source"], row["pair"]]["candidate_matches"] += 1
    for row in selected:
        coverage[row["source"], row["pair"]]["selected_matches"] += 1
    return {
        "status": "candidates_only_perturbation_eligibility_unverified",
        "policy": policy, "target_matches": target, "candidate_matches": len(ranked),
        "selected_matches": len(selected), "shortfall_matches": target - len(selected),
        "planned_comparisons": len(selected) * per_pair,
        "selected": selected, "reserve": reserve,
        "coverage": [{"source": s, "pair": p, **counts} for (s, p), counts in sorted(coverage.items())],
    }
