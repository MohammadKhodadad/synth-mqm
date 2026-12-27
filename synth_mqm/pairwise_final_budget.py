"""Reserve judge coverage before allocating optional negative judgments."""

from collections import Counter, defaultdict, deque

from . import pairwise_mqm_judge as judge
from .pairwise_final_pool import FAMILIES
from .pairwise_negatives import StageError, fingerprint


def allocate(groups, cap, seed):
    quotes, links = {}, {}
    positives, mandatory_negatives, extras = [], [], []
    unpriceable, missing = [], []

    def quote(group, candidate):
        source, target = group["source_side"], group["positive_side"]
        request = judge.Request(source["language"], target["language"], source["text"], candidate["text"])
        key = request.key
        if key not in quotes:
            quotes[key] = (request, request.estimate(), group["length"]["count"])
        reservation = quotes[key][1]["reserve_nanousd"]
        return key, reservation

    ordered = sorted(groups, key=lambda g: (fingerprint([seed, g["pair_id"]]), g["pair_id"]))
    for group in ordered:
        clean, *negatives = group["candidates"]
        tier, lane = group["tier"], group["positive_side"]["language"]
        if clean["role"] != "unchanged_target":
            raise StageError("candidate pool must contain its unchanged target first")
        key, reservation = quote(group, clean)
        if reservation is None:
            unpriceable.append([group["pair_id"], clean["candidate_id"]])
        else:
            positives.append((group["pair_id"], clean["candidate_id"], key))
        options = []
        for candidate in negatives:
            key, reserve = quote(group, candidate)
            if reserve is None:
                unpriceable.append([group["pair_id"], candidate["candidate_id"]])
                continue
            options.append((reserve, fingerprint([seed, candidate["candidate_id"]]), candidate["candidate_id"],
                            key, candidate["method"], tier, lane))
        if not options:
            missing.append(group["pair_id"])
            continue
        best, *rest = sorted(options)
        mandatory_negatives.append((group["pair_id"], *best))
        extras.extend((group["pair_id"], *option) for option in rest)

    def total(reservations):
        return sum(quotes[key][1]["reserve_nanousd"] for key in reservations)

    mandatory_keys = {key for _, _, key in positives} | {entry[4] for entry in mandatory_negatives}
    minimum = total(mandatory_keys)
    coverable = not missing and len(positives) == len(ordered)
    # Reserve for every candidate even when the transport can reuse an identical request.
    gross_minimum = (total(key for _, _, key in positives)
                     + sum(entry[1] for entry in mandatory_negatives))
    blocked = not coverable or gross_minimum > cap
    disposition = Counter()
    families = Counter()
    judge_order = {}
    reserved = gross_minimum

    def admit(pair_id, candidate_id, key):
        judge_order[key] = quotes[key]
        links[pair_id, candidate_id] = key

    if not blocked:
        for pair_id, candidate_id, key in positives:
            admit(pair_id, candidate_id, key)

        def is_rtt(entry):
            return entry[5].startswith("argos_rtt")

        def bucket_for(entry):
            method, tier, lane = entry[5:]
            return ("roundtrip" if is_rtt(entry) else FAMILIES.get(method, method), tier, lane)

        if mandatory_negatives and not any(map(is_rtt, mandatory_negatives)):
            if not any(is_rtt(entry) and entry[1] <= cap - reserved for entry in extras):
                by_group = {entry[0]: entry for entry in mandatory_negatives}
                affordable = [(entry[1] - by_group[entry[0]][1], entry) for entry in extras if is_rtt(entry)]
                if affordable:
                    difference, chosen = min(affordable)
                    if reserved + difference <= cap:
                        old = by_group[chosen[0]]
                        mandatory_negatives[mandatory_negatives.index(old)] = chosen
                        extras.remove(chosen)
                        extras.append(old)
                        reserved += difference

        for entry in mandatory_negatives:
            pair_id, _, _, candidate_id, key, method, tier, lane = entry
            admit(pair_id, candidate_id, key)
            disposition[method, tier, lane] += 1
            families[bucket_for(entry)] += 1
        buckets = defaultdict(deque)
        for entry in sorted(extras, key=lambda x: (x[2], x[0], x[3])):
            buckets[bucket_for(entry)].append(entry)
        bucket_order = list(buckets)
        while bucket_order:
            remaining = []
            for bucket in sorted(bucket_order, key=lambda b: (
                families[b], b[0] != "roundtrip", fingerprint([seed, b]), b
            )):
                pair_id, reserve, _, candidate_id, key, method, tier, lane = buckets[bucket].popleft()
                if reserved + reserve <= cap:
                    admit(pair_id, candidate_id, key)
                    reserved += reserve
                    disposition[method, tier, lane] += 1
                    families[bucket] += 1
                if buckets[bucket]:
                    remaining.append(bucket)
            bucket_order = remaining

    receipt = {
        "required_candidate_judgments": 2 * len(ordered),
        "priceable_unchanged_targets": len(positives), "priceable_groups_with_negative": len(mandatory_negatives),
        "pairs_without_priceable_negative": sorted(missing), "unpriceable_candidates": sorted(unpriceable),
        "minimum_candidate_reserve_nanousd": gross_minimum if coverable else None,
        "minimum_unique_request_reserve_nanousd": minimum if coverable else None,
        "priceable_partial_reserve_nanousd": gross_minimum,
        "selected_candidate_judgments": len(links), "selected_unique_requests": len(judge_order),
        "selected_candidate_reserve_nanousd": reserved if not blocked else 0,
        "selected_unique_request_reserve_nanousd": total(judge_order),
        "negative_judgments": [{"method": m, "tier": t, "lane": lang, "count": count}
                               for (m, t, lang), count in sorted(disposition.items())],
        "negative_families": [{"family": m, "tier": t, "lane": lang, "count": count}
                              for (m, t, lang), count in sorted(families.items())],
        "mandatory_coverage_priceable": coverable, "mandatory_coverage_fits_cap": not blocked,
    }
    return judge_order, links, receipt
