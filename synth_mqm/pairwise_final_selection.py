"""Select exact native training pairs under shared act and tier constraints."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush

from . import pairwise_mqm_cohort as cohort
from . import pairwise_mqm_judge as judge
from .pairwise_final_bundles import ORIGIN
from .pairwise_final_pool import baseline_rule_candidates
from .pairwise_negatives import fingerprint


@dataclass
class Arc:
    end: int
    reverse: int
    capacity: int
    cost: int


class Flow:
    def __init__(self):
        self.nodes = {}
        self.graph = []

    def node(self, key):
        if key not in self.nodes:
            self.nodes[key] = len(self.graph)
            self.graph.append([])
        return self.nodes[key]

    def add(self, origin, target, capacity, cost=0):
        a, b = self.node(origin), self.node(target)
        edge = Arc(b, len(self.graph[b]), capacity, cost)
        self.graph[b].append(Arc(a, len(self.graph[a]), 0, -cost))
        self.graph[a].append(edge)
        return edge

    def solve(self, source, sink, goal):
        # Successive shortest augmenting paths allow reassignment across tiers and lanes.
        start, end = self.node(source), self.node(sink)
        potentials = [0] * len(self.graph)
        for _ in range(goal):
            distances = {start: 0}
            parents = {}
            queue = [(0, start)]
            while queue:
                distance, a = heappop(queue)
                if distance != distances[a]:
                    continue
                for i, edge in enumerate(self.graph[a]):
                    b = edge.end
                    current = distance + edge.cost + potentials[a] - potentials[b]
                    if edge.capacity and (b not in distances or current < distances[b]):
                        distances[b] = current
                        parents[b] = a, i
                        heappush(queue, (current, b))
            if end not in distances:
                break
            for a, distance in distances.items():
                potentials[a] += distance
            cursor = end
            while cursor != start:
                a, i = parents[cursor]
                edge = self.graph[a][i]
                edge.capacity -= 1
                self.graph[cursor][edge.reverse].capacity += 1
                cursor = a


def match(pairs, quotes, quotas, caps, global_cap, lanes, seed, *, diversity):
    flow = Flow()
    for tier in cohort.TIERS:
        flow.add("source", tier, quotas[tier])
        for lane in lanes:
            if diversity:
                step = max(1, quotas[tier] // len(lanes) // 4)
                if quotas[tier]:
                    flow.add(tier, (tier, lane), 1)
                for start in range(1, quotas[tier], step):
                    flow.add(tier, (tier, lane), min(step, quotas[tier] - start), 10_000_000 + (start // step) * 32_000)
            else:
                flow.add(tier, (tier, lane), quotas[tier])
    arcs, tier_works, works = [], set(), set()
    for row in sorted(pairs, key=lambda p: (fingerprint([seed, p["pair_id"]]), p["pair_id"])):
        tier, lane, work = row["tier"], row["positive_side"]["language"], row["work_fingerprint"]
        tier_work = ("work", tier, work)
        if tier_work not in tier_works:
            flow.add(tier_work, ("work", work), caps[tier])
            tier_works.add(tier_work)
        if work not in works:
            if diversity:
                for use in range(global_cap):
                    flow.add(("work", work), "sink", 1, use * 16_000)
            else:
                flow.add(("work", work), "sink", global_cap)
            works.add(work)
        arcs.append((row, flow.add((tier, lane), tier_work, 1, quotes[row["pair_id"]])))
    flow.solve("source", "sink", sum(quotas.values()))
    return sorted((pair for pair, arc in arcs if arc.capacity == 0),
                  key=lambda p: (cohort.TIERS.index(p["tier"]), p["pair_id"]))


def _legacy_quote(pair, seed):
    source, target = pair["source_side"]["text"], pair["positive_side"]["text"]
    lang = pair["positive_side"]["language"]
    positive = judge.Request("en", lang, source, target).estimate()["reserve_nanousd"]
    if positive is None:
        return "unchanged_context_bound", None
    rules = baseline_rule_candidates(pair, seed)
    viable = [quote for rule in rules
              if (quote := judge.Request("en", lang, source, rule["text"]).estimate()["reserve_nanousd"]) is not None]
    if not viable:
        return ("all_rule_context_bounds" if rules else "no_usable_rule"), None
    return "viable", positive + min(viable)


def _census(rows, lanes):
    counts = Counter(row["tier"] for row in rows)
    works = defaultdict(set)
    by_lane = Counter((row["tier"], row["positive_side"]["language"]) for row in rows)
    by_lane_work = defaultdict(set)
    for row in rows:
        tier, lane, work = row["tier"], row["positive_side"]["language"], row["work_fingerprint"]
        works[tier].add(work)
        by_lane_work[tier, lane].add(work)
    return {tier: {"pairs": counts[tier], "works": len(works[tier]),
                   "lanes": {lane: {"pairs": by_lane[tier, lane], "works": len(by_lane_work[tier, lane])}
                             for lane in lanes}} for tier in cohort.TIERS}


def _individual_capacities(rows, caps):
    by_tier = {tier: Counter(row["work_fingerprint"] for row in rows if row["tier"] == tier) for tier in cohort.TIERS}
    return {str(cap): {tier: sum(min(n, cap) for n in by_tier[tier].values()) for tier in cohort.TIERS} for cap in caps}


def select(base_path, policy):
    source, lanes, quotas, seed = (policy[k] for k in ("source", "lanes", "quotas", "seed"))
    raw, within_bytes, test_works, rejected, screened = [], [], set(), Counter(), []
    max_bytes = policy["max_pair_utf8_bytes"]
    for row in cohort._verified_rows(base_path, policy["base"]):
        if row["origin"] == ORIGIN:
            rejected["not_native_bundle"] += 1
            continue
        if row["source"] == source and row["split"] != "train":
            provenance = row["provenance"]
            test_works.add(provenance.get("work_fingerprint"))
            test_works.update(member.get("work_fingerprint") for member in provenance.get("members", []))
        status, pair = cohort._screen(row, source, lanes, quotas, 2**31)
        if pair is None:
            rejected[status] += 1
        else:
            size = sum(len(pair[side]["text"].encode("utf-8")) for side in ("source_side", "positive_side"))
            status, quote = ("pair_utf8_byte_limit", None) if size > max_bytes else _legacy_quote(pair, seed)
            thin = {k: pair[k] for k in ("pair_id", "tier", "pair", "origin", "work_fingerprint")}
            thin["positive_side"] = {"language": pair["positive_side"]["language"]}
            raw.append(thin)
            screened.append((thin, size, status, quote))
    quotes, viable = {}, []
    for pair, size, status, quote in screened:
        tier = pair["tier"]
        if pair["work_fingerprint"] in test_works:
            rejected[f"{tier}:held_out_work"] += 1
        elif size > max_bytes:
            rejected[f"{tier}:pair_utf8_byte_limit"] += 1
        else:
            within_bytes.append(pair)
            if quote is None:
                rejected[f"{tier}:{status}"] += 1
            else:
                viable.append(pair)
                quotes[pair["pair_id"]] = quote

    global_cap = policy["global_work_cap"]
    attempts, best, best_caps, best_key = [], [], None, None
    for caps in policy["tier_work_caps"]:
        for diversity in (True, False):
            selected = match(viable, quotes, quotas, caps, global_cap, lanes, seed, diversity=diversity)
            total = sum(quotes[pair["pair_id"]] for pair in selected)
            counts = Counter(pair["tier"] for pair in selected)
            attempts.append({"tier_work_caps": caps, "prefer_diversity": diversity,
                             "selected_by_tier": {t: counts[t] for t in cohort.TIERS},
                             "legacy_rule_reserve_nanousd": total})
            key = len(selected), -total
            if best_key is None or best_key < key:
                best, best_caps, best_key = selected, caps, key
            if len(selected) != sum(quotas.values()):
                break  # The cost objective cannot change maximum feasible flow.
            if total <= policy["judge_cap_nanousd"]:
                best, best_caps = selected, caps
                break
        else:
            continue
        if len(selected) == sum(quotas.values()) and total <= policy["judge_cap_nanousd"]:
            break

    counts = Counter(pair["tier"] for pair in best)
    use = Counter(pair["work_fingerprint"] for pair in best)
    ids = {pair["pair_id"] for pair in best}
    # Only the frozen cohort is materialized. A second pass verifies the stream again.
    materialized = {}
    for row in cohort._verified_rows(base_path, policy["base"]):
        if row["id"] in ids:
            _, pair = cohort._screen(row, source, lanes, quotas, 2**31)
            materialized[row["id"]] = pair
    return [materialized[pair["pair_id"]] for pair in best], {
        "policy": "native_train_act_capped_flow_v1", "source": source, "split": "train", "lanes": lanes,
        "seed": seed, "quotas": quotas, "global_work_cap": global_cap, "tier_work_caps": best_caps,
        "max_pair_utf8_bytes": max_bytes, "raw_native": _census(raw, lanes), "viable": _census(viable, lanes),
        "within_byte_and_split_limits": _census(within_bytes, lanes),
        "per_tier_capacity_ignoring_other_tiers": {
            "before_rule_context_screen": _individual_capacities(within_bytes, (global_cap - 1, global_cap)),
            "after_rule_context_screen": _individual_capacities(viable, (global_cap - 1, global_cap)),
        },
        "rejected": dict(rejected), "eligible_not_selected": len(viable) - len(best),
        "attempts": attempts, "selected_census": _census(best, lanes), "uses_per_work": dict(use),
        "shortfall_by_tier": {t: quotas[t] - counts[t] for t in cohort.TIERS},
        "selected_pair_utf8_bytes": sum(size for pair, size, _, _ in screened if pair["pair_id"] in ids),
        "complete": all(counts[t] == quotas[t] for t in cohort.TIERS),
        "selected": [{k: row[k] for k in ("pair_id", "tier", "pair", "origin", "work_fingerprint")} for row in best],
    }
