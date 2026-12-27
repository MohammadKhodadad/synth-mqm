"""Exact, work-disjoint selections from the pinned pairwise Base."""

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256

from .pairwise_negatives import (
    DIGEST,
    EVIDENCE,
    INTERNAL,
    RULES,
    StageError,
    _canonical_text,
    _finalize,
    _rule_result,
    fingerprint,
)

TIERS = ("short", "medium", "long")
PILOT_QUOTAS = dict(zip(TIERS, (5, 10, 15), strict=True))
PUBLIC_SNAPSHOT = ("coastalcph/multi_eurlex", "d0318b7f68f43f7d77797437ce172d899254cd0f",
                   "data/multi_eurlex.tar.gz")
APPROVED_BASE_MANIFEST = "31e02a9cf8d813fe207cffc03562eddf1c0cce609ca86e29e0209d0173d57ff7"
SELECTION_POLICY = "native_work_disjoint_rule_feasible_v1"
# The Base's English word policy; the published negatives branch does not ship the assembly tools.
ENGLISH_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")


def _verified_rows(path, pins):
    # Verify the selected stream itself. Legacy code bytes are part of its own checkpoint identity.
    data = path.read_bytes()
    if sha256(data).hexdigest() != pins["manifest_sha256"]:
        raise StageError("Base manifest SHA-256 does not match the approval pin")
    manifest = json.loads(data)
    output = {"file": f"pairs-{pins['rows_sha256']}.jsonl", "sha256": pins["rows_sha256"],
              "bytes": pins["bytes"], "rows": pins["rows"]}
    if (manifest.get("stage") != "clean_merge" or manifest.get("schema_version") != 2
            or manifest.get("release_status") != INTERNAL or manifest.get("output") != output):
        raise StageError("Base manifest does not match the approved schema or output metadata")
    rows = (path.parent / output["file"]).resolve(strict=True)
    if rows.parent != path.parent.resolve() or rows.stat().st_size != pins["bytes"]:
        raise StageError("Base rows resolve outside the approved directory or do not match the expected size")
    seen, digest, size = set(), sha256(), 0
    with rows.open("rb") as handle:
        for line in handle:
            size += len(line)
            if len(seen) >= pins["rows"] or size > pins["bytes"]:
                raise StageError("Base rows exceed the pinned row or byte count")
            digest.update(line)
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not DIGEST.fullmatch(key) or key in seen:
                raise StageError("invalid or duplicate Base pair ID")
            seen.add(key)
            yield row
    if (size, len(seen), digest.hexdigest()) != (pins["bytes"], pins["rows"], pins["rows_sha256"]):
        raise StageError("Base rows do not match the pinned SHA-256, bytes and row count")


def _public_legal(row):
    prov = row["provenance"]
    detail = prov.get("source_detail", {})
    location = prov.get("raw_location", {})
    parts = prov.get("constituents", [])
    celex = detail.get("celex_id")
    return (row["alignment_evidence"] == EVIDENCE
            and (prov.get("repo"), prov.get("revision"), prov.get("path")) == PUBLIC_SNAPSHOT
            and location.get("member") == "train.jsonl" and detail.get("coordinate") == "raw_line"
            and isinstance(celex, str) and bool(celex.strip())
            and prov["work_fingerprint"] == fingerprint(("multi_eurlex", celex))
            and len(parts) == 1 and type(parts[0].get("key")) is int
            and (parts[0]["key"] > 0 if row["origin"] == "excerpt" else parts[0]["key"] == 0))


def _screen(row, source, lanes, quotas, max_chars):
    if row["source"] != source:
        return "excluded_source", None
    if row["tier"] not in quotas or not quotas[row["tier"]]:
        return "excluded_tier", None
    if row["split"] != "train":
        return "excluded_split", None
    if row["origin"] == "topical_bundle" or row["merged"] is not False:
        return "not_native", None
    if row["pair"] not in {f"en-{lang}" for lang in lanes}:
        return "excluded_lane", None
    lang = row["pair"][3:]
    work = row["provenance"].get("work_fingerprint")
    if not isinstance(work, str) or not DIGEST.fullmatch(work):
        return "unknown_work", None
    if len(row["sides"]) != 2:
        return "excluded_orientation", None
    sides = {side["language"]: side for side in row["sides"]}
    if sides.keys() != {"en", lang}:
        return "excluded_orientation", None
    if source == "multi_eurlex":
        allowed = {"full_document"} if row["tier"] == "long" else {"excerpt", "full_document"}
        if row["origin"] not in allowed or not _public_legal(row):
            return "not_screened_native_legal_unit", None
        if any(side["role"] != "official_version" for side in sides.values()):
            return "excluded_roles", None
    texts = {code: side["text"] for code, side in sides.items()}
    if any(not isinstance(text, str) or not text.strip() for text in texts.values()):
        return "empty_side", None
    if any(len(text) > max_chars for text in texts.values()):
        return "oversize_side", None
    words = sum(1 for _ in ENGLISH_WORD.finditer(texts["en"]))
    tier = "long" if words >= 1000 else "medium" if words >= 500 else "short"
    if not words or row["tier"] != tier or row["length"] != {"side": "en", "unit": "english_words", "count": words}:
        raise StageError("eligible Base length metadata does not match its fixed English side")
    if row["id"] != fingerprint(([source, row["pair"]], sorted(texts.items()))):
        raise StageError("eligible Base pair ID does not match its fixed sides")
    return "eligible", {
        "pair_id": row["id"], "pair": row["pair"], "tier": tier, "split": row["split"],
        "origin": row["origin"], "source_kind": source, "work_fingerprint": work,
        "source_side": sides["en"], "positive_side": sides[lang], "provenance": row["provenance"],
        "alignment_evidence": row["alignment_evidence"], "length": row["length"],
    }


def _any_rule(pair, seed):
    text = pair["positive_side"]["text"]
    existing = {_canonical_text(text), _canonical_text(pair["source_side"]["text"])}
    for op in RULES:
        variant_seed = int(fingerprint([seed, pair["pair_id"], op]), 16)
        result = _finalize(text, _rule_result(text, op, variant_seed), existing)
        if result["status"] == "generated":
            return True
    return False


def _match(by_tier, quotas, seed):
    # Augmenting paths prevent a scarce work needed in one tier being consumed by another.
    edges = {}
    for tier, pool in by_tier.items():
        groups = defaultdict(list)
        for pair in sorted(pool, key=lambda row: (fingerprint([seed, row["pair_id"]]), row["pair_id"])):
            groups[pair["work_fingerprint"]].append(pair)
        edges[tier] = groups
    checked = {tier: Counter() for tier in TIERS}
    memo = {}
    owners, assignment = {}, {}

    def variant(tier, work):
        key = tier, work
        if key not in memo:
            memo[key] = None
            for pair in edges[tier][work]:
                usable = _any_rule(pair, seed)
                checked[tier]["feasible" if usable else "no_usable_rule"] += 1
                if usable:
                    memo[key] = pair
                    break
        return memo[key]

    def assign(slot, visited):
        tier = slot[0]
        # Free works first: changing an existing assignment is only necessary under scarcity.
        for occupied in (False, True):
            for work in edges[tier]:
                if work in visited or (work in owners) != occupied:
                    continue
                pair = variant(tier, work)
                if pair is None:
                    continue
                visited.add(work)
                if work not in owners or assign(owners[work], visited):
                    owners[work] = slot
                    assignment[slot] = pair
                    return True
        return False

    order = sorted(TIERS, key=lambda t: (len(edges[t]), TIERS.index(t)))
    for tier in order:
        for index in range(quotas[tier]):
            assign((tier, index), set())
    return [assignment[key] for key in sorted(assignment, key=lambda k: (TIERS.index(k[0]), k[1]))], checked


def select(base_path, policy, source, lanes, quotas, seed, pair_ids=()):
    if (not re.fullmatch("[a-z][a-z0-9_]{1,30}", source) or not lanes or len(set(lanes)) != len(lanes)
            or not all(re.fullmatch("[a-z]{2}", lang) and lang != "en" for lang in lanes)):
        raise StageError("select exactly one Base source and nonrepeated English comparison lanes")
    if (set(quotas) != set(TIERS) or not all(type(n) is int and 0 <= n <= 30 for n in quotas.values())
            or not 1 <= sum(quotas.values()) <= 30 or type(seed) is not int or not 0 <= seed < 2**32):
        raise StageError("invalid quota (1–30 total pairs) or seed")
    ids = set(pair_ids)
    if (len(ids) != len(pair_ids) or (ids and len(ids) != sum(quotas.values()))
            or any(not isinstance(i, str) or not DIGEST.fullmatch(i) for i in ids)):
        raise StageError("exact pair IDs must be unique SHA-256 IDs totaling the requested quotas")
    rejected = Counter()
    found_ids = {}
    eligible = {tier: [] for tier in TIERS}
    for row in _verified_rows(base_path, policy["base"]):
        status, pair = _screen(row, source, lanes, quotas, policy["pilot"]["max_side_chars"])
        if pair is not None:
            eligible[pair["tier"]].append(pair)
        else:
            rejected[status] += 1
        if row["id"] in ids:
            found_ids[row["id"]] = (status, pair)
    problems = {}
    if ids:
        selected, works = [], set()
        for pair_id in sorted(ids):
            status, pair = found_ids.get(pair_id, ("not_in_base", None))
            if pair is None:
                problems[pair_id] = status
            elif pair["work_fingerprint"] in works:
                problems[pair_id] = "exact_ids_share_work"
            else:
                selected.append(pair)
                works.add(pair["work_fingerprint"])
        checked = {tier: {} for tier in TIERS}
        selected.sort(key=lambda row: (TIERS.index(row["tier"]), row["pair_id"]))
    else:
        selected, checked = _match(eligible, quotas, seed)
    counts = Counter(row["tier"] for row in selected)
    by_lane = Counter((row["tier"], row["positive_side"]["language"]) for row in selected)
    receipt = {
        "policy": SELECTION_POLICY, "source": source, "query_language": "en", "lanes": sorted(lanes),
        "seed": seed, "quotas": quotas, "requested_pair_ids": sorted(ids),
        "eligible_before_rule_screen": {tier: len(pool) for tier, pool in eligible.items()},
        "rule_screen": checked, "excluded": dict(rejected), "exact_id_problems": problems,
        "selected_by_tier": {t: counts[t] for t in TIERS},
        "selected_by_tier_and_lane": {t: {lang: by_lane[t, lang] for lang in sorted(lanes)} for t in TIERS},
        "shortfall_by_tier": {t: max(0, quotas[t] - counts[t]) for t in TIERS},
        "overage_by_tier": {t: max(0, counts[t] - quotas[t]) for t in TIERS},
        "selected": [{key: row[key] for key in ("pair_id", "tier", "pair", "origin", "work_fingerprint")}
                     for row in selected],
        "complete": not problems and all(counts[t] == quotas[t] for t in TIERS),
    }
    return selected, receipt
