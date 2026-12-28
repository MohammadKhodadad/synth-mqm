"""Offline GLASS allocation. No judge transport, credentials or submission."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from decimal import Decimal

from . import pairwise_mqm_judge as judge
from . import pairwise_token_base as base
from .pairwise_mqm_cohort import _public_legal
from .pairwise_negatives import StageError
from .pairwise_token_lengths import BOUNDS, tier

METHODS = {"rule_sparse", "rule_medium", "rule_heavy", "rtt_multi_hop", "rtt_low_resource"}


def _exclusion(row, lanes):
    if row["source"] != "multi_eurlex":
        return "source"
    if row["split"] != "train":
        return "split"
    if row.get("candidate_only") is not None or row.get("production_eligible") is not None:
        return "non_base"
    if row["pair"] not in lanes:
        return "lane"
    if (row["origin"] not in {"excerpt", "full_document"} or row["merged"] is not False
            or "members" in row["provenance"] or (row["tier"] == "long" and row["origin"] != "full_document")):
        return "not_native_legal_unit"
    sides = row["sides"]
    if ([s["language"] for s in sides] != row["pair"].split("-")
            or any(s["role"] != "official_version" or not isinstance(s["text"], str) or not s["text"].strip()
                   for s in sides)):
        return "invalid_sides"
    try:
        if not _public_legal(row):
            return "legal_provenance"
    except (KeyError, TypeError, AttributeError):
        return "legal_provenance"
    length = row["length"]
    counts = length.get("sides")
    if (row.get("base_contract") != base.CONTRACT or length.get("unit") != base.LENGTH_UNIT
            or not isinstance(counts, list) or len(counts) != 2 or any(type(n) is not int or n < 1 for n in counts)
            or type(length.get("count")) is not int or length["count"] != max(counts)
            or row["tier"] not in BOUNDS or tier(max(counts)) != row["tier"]):
        raise StageError("GLASS MQM requires token Base XLM-R side counts and matching token tier")
    if row["id"] != base._identity(row["source"], sides):
        raise StageError("GLASS MQM pair ID differs from token Base sides")
    return None


def _options(row, candidates, methods, rejected):
    source, target = row["sides"]

    def request(text):
        return judge.Request("en", target["language"], source["text"], text)

    original = request(target["text"])
    original_cost = original.estimate()["reserve_nanousd"]
    if original_cost is None:
        return [], "original_input_limit"
    original_key = original.key
    options = []
    for candidate in candidates:
        method = candidate["method"]
        if not methods.get(method):
            rejected["method"] += 1
            continue
        if candidate["status"] != "ok":
            rejected["no_candidate"] += 1
            continue
        text = candidate.get("text")
        if not isinstance(text, str) or not text.strip() or text.strip() == target["text"].strip():
            rejected["empty_or_unchanged"] += 1
            continue
        variant = request(text)
        cost = variant.estimate()["reserve_nanousd"]
        if cost is None:
            rejected["candidate_input_limit"] += 1
            continue
        options.append({
            "pair_id": row["id"], "tier": row["tier"], "pair": row["pair"], "method": method,
            "work_fingerprint": row["provenance"]["work_fingerprint"],
            "original_request_key": original_key, "candidate_request_key": variant.key,
            "reserve_nanousd": original_cost + cost,
        })
    return options, None if options else "no_usable_candidate"


@dataclass
class _Edge:
    to: str
    capacity: int
    cost: int
    reverse: int


def _allocate(pool, quotas, methods):
    """Minimum-cost maximum flow: source -> tier -> pair -> method -> sink."""
    graph = defaultdict(list)

    def connect(a, b, capacity, cost=0):
        edge = _Edge(b, capacity, cost, len(graph[b]))
        graph[b].append(_Edge(a, 0, -cost, len(graph[a])))
        graph[a].append(edge)
        return edge

    for name, quota in sorted(quotas.items()):
        connect("source", name, quota)
    for method, quota in sorted(methods.items()):
        connect(method, "sink", quota)
    choices = []
    for pair_id, options in sorted(pool.items()):
        connect(options[0]["tier"], pair_id, 1)
        for option in sorted(options, key=lambda o: (o["method"], o["candidate_request_key"])):
            edge = connect(pair_id, option["method"], 1, option["reserve_nanousd"])
            choices.append((edge, option))

    # Queue-based Bellman-Ford: reverse arcs have negative cost and can undo
    # earlier choices to free a scarce method or move it to another tier.
    while True:
        queue = deque(["source"])
        queued = {"source"}
        distance = {"source": 0}
        path = {}
        while queue:
            node = queue.popleft()
            queued.remove(node)
            for edge in graph[node]:
                if not edge.capacity:
                    continue
                cost = distance[node] + edge.cost
                if edge.to in distance and distance[edge.to] <= cost:
                    continue
                distance[edge.to] = cost
                path[edge.to] = node, edge
                if edge.to != "sink" and edge.to not in queued:
                    queue.append(edge.to)
                    queued.add(edge.to)
        if "sink" not in path:
            return [option for edge, option in choices if not edge.capacity]
        node = "sink"
        while node != "source":
            previous, edge = path[node]
            edge.capacity -= 1
            graph[node][edge.reverse].capacity += 1
            node = previous


def plan_mqm(groups, config):
    """Plan blind original + variant requests over a single pass of verified token Base groups.

    Blocked plans retain the best partial or over-budget allocation for diagnostics.
    Neither an unblocked plan nor a request hash grants approval to run judging.
    """
    policy = config["mqm"]
    quotas, methods = policy["quotas"], policy["candidate_quotas"]
    cap = Decimal(str(policy["max_cost_usd"]))
    if (not policy["enabled"] or policy["split"] != "train" or policy["source"] != "multi_eurlex"
            or not policy["lanes"] or not set(policy["lanes"]) <= {"de", "es", "fr", "pt"}
            or policy["allow_bundles"] or not policy["blind"] or not policy["score_original"]
            or not policy["require_approval"] or not cap.is_finite() or not 0 <= cap <= 5):
        raise StageError("invalid GLASS MQM policy or budget (maximum $5)")
    if (not quotas.keys() <= BOUNDS.keys() or not methods.keys() <= METHODS
            or any(type(n) is not int or n < 0 for n in (*quotas.values(), *methods.values()))
            or not sum(quotas.values()) or not sum(methods.values())):
        raise StageError("invalid GLASS MQM quotas")
    lanes = {f"en-{lang}" for lang in policy["lanes"]}
    pool, seen = {}, set()
    excluded, rejected = Counter(), Counter()
    for row, candidates in groups:
        reason = _exclusion(row, lanes)
        if reason:
            excluded[reason] += 1
            continue
        if row["id"] in seen:
            raise StageError("duplicate GLASS MQM pair ID")
        seen.add(row["id"])
        if not quotas.get(row["tier"]):
            excluded["tier"] += 1
            continue
        options, reason = _options(row, candidates, methods, rejected)
        if reason:
            excluded[reason] += 1
        else:
            pool[row["id"]] = options

    assignments = _allocate(pool, quotas, methods)
    tiers = Counter(a["tier"] for a in assignments)
    counts = Counter(a["method"] for a in assignments)
    shortfalls = {
        "tiers": {k: n - tiers[k] for k, n in quotas.items() if tiers[k] < n},
        "methods": {k: n - counts[k] for k, n in methods.items() if counts[k] < n},
    }
    reserve = sum(a["reserve_nanousd"] for a in assignments)
    over_budget = reserve > cap * 1_000_000_000
    return {
        "blocked": over_budget or any(shortfalls.values()), "assignments": assignments,
        "quotas": quotas, "candidate_quotas": methods, "shortfalls": shortfalls,
        "exclusions": dict(excluded), "candidate_exclusions": dict(rejected),
        "budget": {"requests": 2 * len(assignments), "reserve_nanousd": reserve,
                   "reserve_usd": judge.usd(reserve), "max_cost_usd": policy["max_cost_usd"],
                   "over_budget": over_budget, "judge_policy": judge.policy_receipt()},
    }
